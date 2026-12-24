import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import joblib

from src.common import frame, read_json, write_json


def send(base, endpoint, payload=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(f"{base}{endpoint}", data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def verify(base, version):
    package = Path("exports") / f"v{version}"
    payload = read_json(Path("examples/request.json"))
    metadata = read_json(package / "metadata.json")
    expected = joblib.load(package / "pipeline.joblib").predict(frame(payload["customers"])).tolist()
    status, health = send(base, "/health")
    assert status == 200 and health == {"status": "ok", "model_version": version, "k": metadata["k"]}
    status, details = send(base, "/model")
    assert status == 200 and details == metadata
    status, result = send(base, "/predict", payload)
    assert status == 200 and result == {"model_version": version, "clusters": expected}
    nullable = {"customers": [payload["customers"][0] | {"income": None}]}
    null_code, null_result = send(base, "/predict", nullable)
    null_expected = joblib.load(package / "pipeline.joblib").predict(frame(nullable["customers"])).tolist()
    assert null_code == 200 and null_result == {"model_version": version, "clusters": null_expected}
    first = payload["customers"][0]
    invalid = {
        "negative_spend": {"customers": [first | {"product_spend": -1}]},
        "wrong_type": {"customers": [first | {"income": "45000"}]},
        "missing_field": {"customers": [{key: val for key, val in first.items() if key != "income"}]},
        "empty_batch": {"customers": []},
        "unknown_field": {"customers": [first | {"age": 40}]},
    }
    rejected = []
    for name, request in invalid.items():
        code, answer = send(base, "/predict", request)
        assert code == 422 and answer["detail"], (name, code, answer)
        rejected.append({"case": name, "status": code, "detail": answer["detail"]})
    return {"health": health, "model": metadata["version"], "valid_status": status,
            "expected_local": expected, "api": result["clusters"], "nullable_income_status": null_code, "invalid": rejected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("--base", default="http://127.0.0.1:18082")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = verify(args.base, args.version)
    if args.output:
        write_json(args.output, evidence)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
