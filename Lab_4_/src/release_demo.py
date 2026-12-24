import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import joblib
import mlflow
from mlflow import MlflowClient

from src.check_api import send, verify
from src.common import EVIDENCE, EXPERIMENT, MODEL, read_json, write_json
from src.workflow import TRACKING, export, load_dataset, promote


def run(command, env=None):
    result = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed ({result.returncode}):\n{result.stdout}")
    return result.stdout.strip()


def wait_api(url, version):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            status, health = send(url, "/health")
            if status == 200 and health.get("model_version") == version:
                return
        except OSError:
            pass
        time.sleep(0.75)
    raise TimeoutError(f"API {url} did not start with model v{version}")


def example_request(baseline, champion):
    (_, validation, _), _ = load_dataset()
    first, second = [
        joblib.load(Path("exports") / f"v{version}" / "pipeline.joblib")
        for version in (baseline, champion)
    ]
    before, after = first.predict(validation), second.predict(validation)
    # Include examples of the added cluster and of an assignment retained after upgrade.
    priority = [*validation.index[after >= first[-1].n_clusters], *validation.index[before != after],
                *validation.index[before == after]]
    preferred = next((index for index in validation.index[before == after]), None)
    chosen = list(dict.fromkeys([priority[0], *([preferred] if preferred is not None else []),
                                 *priority]))[:3]
    rows = validation.loc[chosen].astype(object)
    customers = rows.where(rows.notna(), None).to_dict(orient="records")
    for customer in customers:
        for field in ("recency_days", "purchase_count"):
            customer[field] = int(customer[field])
    write_json(Path("examples/request.json"), {"customers": customers})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--wsl", action="store_true", help="Use Docker inside Ubuntu WSL")
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args()
    mlflow.set_tracking_uri(TRACKING)
    client = MlflowClient()
    report = read_json(EVIDENCE / "training.json")
    baseline = report["releases"]["baseline"]["registry_version"]
    champion = report["releases"]["champion"]["registry_version"]
    experiment_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    initial_runs = {item.info.run_id for item in client.search_runs([experiment_id])}
    stage_port = args.port + 1 if args.docker else args.port
    stage_url = f"http://127.0.0.1:{stage_port}"
    docker = (["wsl", "-d", "Ubuntu", "-u", "root", "--", "docker"] if args.wsl else ["docker"])
    result = {"mode": "docker" if args.docker else "host-uvicorn", "stages": [], "images": {}}
    if args.docker:
        result["docker_version"] = run(docker + ["version", "--format", "{{.Server.Version}}"])
        result["compose_version"] = run(docker + ["compose", "version", "--short"])

    try:
        for version in (baseline, champion):
            promote(version, "champion")
            export("champion")
            if args.docker:
                image = f"personality-api:v{version}"
                run(docker + ["build", "--build-arg", f"MODEL_VERSION={version}", "-t", image, "."])
                result["images"][image] = run(docker + ["image", "inspect", image, "--format", "{{.Id}}"])
                print(f"Built {image}: {result['images'][image]}", flush=True)

        example_request(baseline, champion)
        identifier = f"personality-lab4-{uuid4().hex[:8]}"
        for stage, version in (("baseline", baseline), ("update", champion), ("rollback", baseline)):
            promote(version, "champion")
            active = None
            try:
                if args.docker:
                    run(docker + ["run", "--detach", "--name", identifier, "--publish",
                                  f"127.0.0.1:{stage_port}:8000", f"personality-api:v{version}"])
                    active = identifier
                else:
                    env = os.environ | {"MODEL_DIR": str(Path("exports") / f"v{version}")}
                    active = subprocess.Popen(
                        [sys.executable, "-m", "uvicorn", "src.app:app", "--host", "127.0.0.1",
                         "--port", str(stage_port)], env=env, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                wait_api(stage_url, version)
                proof = verify(stage_url, version)
                observed_alias = client.get_model_version_by_alias(MODEL, "champion").version
                assert str(observed_alias) == version
                proof.update(stage=stage, alias_champion=version)
                if args.docker:
                    proof["image"] = f"personality-api:v{version}"
                    proof["container_image_id"] = run(docker + ["inspect", active, "--format", "{{.Image}}"])
                result["stages"].append(proof)
                print(f"{stage}: v{version}, {proof['api']}, parity verified", flush=True)
            finally:
                if args.docker and active:
                    run(docker + ["rm", "-f", active])
                elif active:
                    active.terminate()
                    active.wait(timeout=15)

        promote(champion, "champion")
        if args.docker:
            compose = docker + ["compose", "-p", "personality-lab4"]
            env = os.environ | {"MODEL_VERSION": champion, "API_PORT": str(args.port)}
            if args.wsl:
                values = f"MODEL_VERSION={champion}", f"API_PORT={args.port}"
                compose = docker[:-1] + ["env", *values, "docker", "compose", "-p", "personality-lab4"]
            run(compose + ["config", "--quiet"], env=env)
            run(compose + ["up", "-d", "--wait", "--wait-timeout", "75"], env=env)
            identifier = run(compose + ["ps", "-q", "api"], env=env)
            status = run(docker + ["inspect", identifier, "--format", "{{.State.Health.Status}}"])
            assert status == "healthy"
            result["compose"] = {"status": status, "image": f"personality-api:v{champion}",
                                 "ps": run(compose + ["ps"], env=env),
                                 "verification": verify(f"http://127.0.0.1:{args.port}", champion)}
            print(result["compose"]["ps"], flush=True)
    finally:
        promote(champion, "champion")
    final_runs = {item.info.run_id for item in client.search_runs([experiment_id])}
    assert initial_runs == final_runs
    first, _, rollback = result["stages"]
    assert first["api"] == rollback["api"]
    result["runs_before"] = len(initial_runs)
    result["runs_after"] = len(final_runs)
    result["final_alias"] = champion
    destination = EVIDENCE / ("docker.json" if args.docker else "http.json")
    write_json(destination, result)
    print(f"Evidence saved: {destination}")


if __name__ == "__main__":
    main()
