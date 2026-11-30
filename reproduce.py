"""Train the forehand baseline and evaluate the held-out matches and six practice strokes."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiment import FRAME_COLS, MEASURES, ROOT, fit_and_compare


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def check(actual, expected, field="results"):
    if isinstance(expected, dict):
        for k, v in expected.items():
            check(actual[k], v, f"{field}.{k}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"Length differs for {field}")
        for i, v in enumerate(expected):
            check(actual[i], v, f"{field}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, abs_tol=1e-6, rel_tol=1e-6):
            raise ValueError(f"{field}: expected {expected}, got {actual}")
    elif actual != expected:
        raise ValueError(f"{field}: expected {expected}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--professional", type=Path, default=ROOT / "data/pro_strokes.csv")
    parser.add_argument("--practice", type=Path, default=ROOT / "data/practice_frames.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--check", action="store_true", help="Compare against the published baseline run")
    args = parser.parse_args()
    pro = pd.read_csv(args.professional, keep_default_na=False, float_precision="round_trip")
    personal = pd.read_csv(args.practice, float_precision="round_trip")
    if pro.clip_id.duplicated().any() or personal.duplicated(["stroke", "frame_index"]).any():
        parser.error("Expected unique stroke identifiers and frame indices")
    if not np.isfinite(pro[MEASURES].to_numpy(dtype=float)).all():
        parser.error("Expected complete numeric professional stroke features")
    if not set(FRAME_COLS).issubset(personal.columns):
        parser.error("Practice frame table lacks required columns")
    m = fit_and_compare(pro, personal)
    practice = [{k: v for k, v in s.items() if k != "closest_reference_examples"} for s in m["practice"]]
    metrics = {"eligible_professional_strokes": len(pro), "reference": m["reference"],
               "validation": m["validation"], "practice": practice}
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "metrics.json", metrics)
    save(args.out / "model.json", {"endpoint_classifier": m["endpoint_classifier"], "reference": m["reference"]})
    save(args.out / "nearest_strokes.json",
         {s["stroke"]: s["closest_reference_examples"] for s in m["practice"]})
    pd.DataFrame(practice).drop(columns="outside").to_csv(args.out / "practice.csv", index=False)
    result = m["validation"]
    print(f"Train {result['development']['n']}, test {result['test']['n']}, "
          f"AUC {result['auc']:.6f}, balanced accuracy {result['balanced_accuracy']:.6f}")
    if args.check:
        expected = json.loads((ROOT / "results/expected.json").read_text(encoding="utf-8"))
        check(metrics, expected)
        checkpoint = json.loads((ROOT / "results/checkpoint.json").read_text(encoding="utf-8"))
        check(m["endpoint_classifier"], checkpoint["endpoint_classifier"], "classifier")
        print("PASS: held-out results, reference ranges, classifier and six practice strokes reproduced.")


if __name__ == "__main__":
    main()
