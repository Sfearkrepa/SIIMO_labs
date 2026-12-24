import argparse
import hashlib
import os
import platform
import shutil
import tempfile
from pathlib import Path

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.common import DATASET, EVIDENCE, EXPERIMENT, FEATURES, MODEL, SEED, read_json, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRACKING = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
SPLIT = Path("data/split.json")
SPENDING_COLUMNS = ["MntWines", "MntFruits", "MntMeatProducts",
                    "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
PURCHASE_COLUMNS = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
MONEY = FEATURES[:2]
ACTIVITY = FEATURES[2:]


def preprocessing():
    return ColumnTransformer([
        ("money", make_pipeline(
            SimpleImputer(strategy="median"),
            FunctionTransformer(np.log1p, inverse_func=np.expm1, feature_names_out="one-to-one"),
            StandardScaler(),
        ), MONEY),
        ("activity", StandardScaler(), ACTIVITY),
    ])


def prototype_coordinates(pipeline):
    # Inverse coordinates are descriptive cluster prototypes, not raw arithmetic means.
    centers = pipeline[-1].cluster_centers_
    by_group = pipeline[0].named_transformers_
    money_log = by_group["money"][-1].inverse_transform(centers[:, :len(MONEY)])
    activity = by_group["activity"].inverse_transform(centers[:, len(MONEY):])
    return np.column_stack((np.expm1(money_log), activity))


def load_dataset():
    data = pd.read_csv(DATASET, sep="\t").set_index("ID", verify_integrity=True)
    x = pd.DataFrame({
        "income": data["Income"],
        "product_spend": data[SPENDING_COLUMNS].sum(axis=1, min_count=len(SPENDING_COLUMNS)),
        "recency_days": data["Recency"],
        "purchase_count": data[PURCHASE_COLUMNS].sum(axis=1, min_count=len(PURCHASE_COLUMNS)),
    }, index=data.index).astype("float64")
    if x[ACTIVITY + ["product_spend"]].isna().any().any():
        raise ValueError("Required transaction or activity fields contain missing values")
    observed = x.to_numpy()[x.notna().to_numpy()]
    if not np.isfinite(observed).all() or (observed < 0).any():
        raise ValueError("Features contain negative or non-finite values")
    fingerprint = hashlib.sha256(DATASET.read_bytes()).hexdigest()
    if SPLIT.exists():
        split = read_json(SPLIT)
        if split["sha256"] != fingerprint:
            raise ValueError("Dataset does not match the saved split fingerprint")
    else:
        developing, test = train_test_split(x.index.to_numpy(), test_size=0.20, random_state=SEED)
        train, validation = train_test_split(developing, test_size=0.25, random_state=SEED)
        split = {"seed": SEED, "sha256": fingerprint, "train": sorted(train.tolist()),
                 "validation": sorted(validation.tolist()), "test": sorted(test.tolist())}
        write_json(SPLIT, split)
    combined = split["train"] + split["validation"] + split["test"]
    if sorted(combined) != sorted(x.index.tolist()):
        raise ValueError("Saved split must cover every ID exactly once")
    return (x.loc[split[name]] for name in ("train", "validation", "test")), split


def metrics(pipeline, points):
    labels = pipeline.predict(points)
    scaled = pipeline[0].transform(points)
    populated = np.unique(labels).size
    if not 2 <= populated < len(points):
        raise ValueError(f"Internal metrics undefined for {populated} populated clusters")
    return {
        "silhouette": float(silhouette_score(scaled, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(scaled, labels)),
        "davies_bouldin": float(davies_bouldin_score(scaled, labels)),
    }


def plot_validation(pipeline, points, path):
    labels = pipeline.predict(points)
    centers = prototype_coordinates(pipeline)
    income_median = pipeline[0].named_transformers_["money"][0].statistics_[0]
    fig, ax = plt.subplots(figsize=(6.9, 4.0), layout="constrained")
    scatter = ax.scatter(points["income"].fillna(income_median), points["product_spend"],
                         c=labels, cmap="tab10", vmin=-0.5, vmax=len(centers)-0.5,
                         s=18, alpha=0.6, linewidths=0)
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=95,
               color="#233445", label="Центры из train")
    fig.colorbar(scatter, ax=ax, ticks=range(len(centers)), label="ID кластера")
    ax.set(xlabel="Годовой доход (ден. ед.)", ylabel="Расходы по шести категориям (ден. ед.)",
           title=f"Validation · K-means, k={len(centers)}", xscale="symlog", yscale="symlog")
    ax.legend()
    fig.savefig(path, dpi=115)
    plt.close(fig)


def train():
    (training, validation, test), split = load_dataset()
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    candidates = []
    for k in range(2, 8):
        with mlflow.start_run(run_name=f"kmeans-k{k}") as run:
            params = {"algorithm": "KMeans", "k": k, "n_init": 20, "seed": SEED,
                      "scaler": "log1p money + StandardScaler", "train_rows": len(training)}
            pipeline = make_pipeline(preprocessing(), KMeans(n_clusters=k, n_init=20, random_state=SEED))
            pipeline.fit(training)
            validation_scores = metrics(pipeline, validation)
            recorded = {f"val_{key}": value for key, value in validation_scores.items()}
            mlflow.log_params(params)
            mlflow.log_metrics(recorded | {"train_inertia": float(pipeline[-1].inertia_)})
            mlflow.set_tags({"lab": "4", "dataset": "Customer Personality Analysis", "task": "clustering",
                             "selection_metric": "val_silhouette", "data_sha256": split["sha256"]})
            mlflow.log_artifact(str(SPLIT), "data")
            assignments = validation.assign(cluster=pipeline.predict(validation)).reset_index()
            mlflow.log_text(assignments.to_csv(index=False), "evaluation/validation_assignments.csv")
            with tempfile.TemporaryDirectory() as scratch:
                figure = Path(scratch) / "validation.png"
                plot_validation(pipeline, validation, figure)
                mlflow.log_artifact(str(figure), "evaluation")
                snapshot = EVIDENCE / f"validation_k{k}.png"
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(figure, snapshot)
            logged = mlflow.sklearn.log_model(
                pipeline, name="model", input_example=training.head(3),
                signature=infer_signature(training, pipeline.predict(training)),
                pip_requirements=["scikit-learn==1.7.2", "numpy==2.2.6", "scipy==1.15.3",
                                  "joblib==1.5.2", "pandas==2.3.3", "threadpoolctl==3.8.0"],
            )
            candidates.append(params | recorded | {"run_id": run.info.run_id,
                                                     "model_uri": logged.model_uri})

    ranked = sorted(candidates, key=lambda row: (-row["val_silhouette"], row["k"]))
    releases = {}
    for role, candidate in (("baseline", ranked[1]), ("champion", ranked[0])):
        registered = mlflow.register_model(candidate["model_uri"], MODEL)
        version = str(registered.version)
        client.set_model_version_tag(MODEL, version, "selection_role", role)
        client.set_model_version_tag(MODEL, version, "k", str(candidate["k"]))
        client.set_registered_model_alias(MODEL, role, version)
        client.set_tag(candidate["run_id"], "selection_role", role)
        releases[role] = candidate | {"registry_version": version}
    winner = releases["champion"]
    frozen = mlflow.sklearn.load_model(f"models:/{MODEL}/{winner['registry_version']}")
    test_scores = metrics(frozen, test)
    for key, value in test_scores.items():
        client.log_metric(winner["run_id"], f"test_{key}", value)
    clusters = pd.Series(frozen.predict(test)).value_counts().sort_index().to_dict()
    report = {
        "dataset": {"sha256": split["sha256"], "train": len(training), "validation": len(validation),
                    "test": len(test), "features": FEATURES, "seed": SEED,
                    "missing_income": {"train": int(training.income.isna().sum()),
                                       "validation": int(validation.income.isna().sum()),
                                       "test": int(test.income.isna().sum())},
                    "train_income_median": float(
                        frozen[0].named_transformers_["money"][0].statistics_[0])},
        "environment": {"python": platform.python_version(), "mlflow": mlflow.__version__,
                        "sklearn": sklearn.__version__},
        "experiment_id": client.get_experiment_by_name(EXPERIMENT).experiment_id,
        "runs": candidates, "releases": releases, "test": test_scores, "test_sizes": clusters,
        "alias_champion": str(client.get_model_version_by_alias(MODEL, "champion").version),
    }
    write_json(EVIDENCE / "training.json", report)
    print(pd.DataFrame(candidates)[["k", "val_silhouette", "run_id"]].to_string(index=False))
    print("Registered versions:", {r: v["registry_version"] for r, v in releases.items()})
    print("Frozen champion test:", test_scores)


def promote(version, alias):
    client = MlflowClient()
    client.get_model_version(MODEL, version)
    client.set_registered_model_alias(MODEL, alias, version)
    current = client.get_model_version_by_alias(MODEL, alias)
    print(f"{MODEL}@{alias} -> {current.version}")


def export(reference):
    client = MlflowClient()
    release = (client.get_model_version(MODEL, reference) if reference.isdecimal()
               else client.get_model_version_by_alias(MODEL, reference))
    version = str(release.version)
    pipeline = mlflow.sklearn.load_model(f"models:/{MODEL}/{version}")
    target = Path("exports") / f"v{version}"
    target.mkdir(parents=True, exist_ok=True)
    output = target / "pipeline.joblib"
    joblib.dump(pipeline, output, compress=3)
    centers = prototype_coordinates(pipeline)
    payload = {
        "model_name": MODEL, "version": version, "run_id": release.run_id,
        "features": FEATURES, "k": len(centers),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "centers": pd.DataFrame(centers, columns=FEATURES).to_dict(orient="records"),
    }
    write_json(target / "metadata.json", payload)
    print(f"{target} | version={version} | run={release.run_id}")


def main():
    mlflow.set_tracking_uri(TRACKING)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    promotion = commands.add_parser("promote")
    promotion.add_argument("version")
    promotion.add_argument("--alias", default="champion")
    exporting = commands.add_parser("export")
    exporting.add_argument("reference")
    args = parser.parse_args()
    if args.command == "train":
        train()
    elif args.command == "export":
        export(args.reference)
    else:
        promote(args.version, args.alias)


if __name__ == "__main__":
    main()
