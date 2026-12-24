import json
from pathlib import Path

import pandas as pd

FEATURES = ["income", "product_spend", "recency_days", "purchase_count"]
DATASET = Path("data/marketing_campaign.csv")
STATE = Path("state")
EVIDENCE = Path("evidence")
MODEL = "customer-personality-segmentation"
EXPERIMENT = "Lab4-Customer-Personality"
SEED = 42


def frame(rows):
    return pd.DataFrame(rows, columns=FEATURES, dtype="float64")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
