"""Apply the published endpoint classifier to a table with one feature row per stroke."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .experiment import ROOT


def scores(frame, classifier):
    x = frame[classifier["input_order"]].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Every stroke must contain four finite features")
    z = (x - np.asarray(classifier["standardize_mean"])) / np.asarray(classifier["standardize_scale"])
    return expit(z @ np.asarray(classifier["coefficient"]) + classifier["intercept"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "results/checkpoint.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/endpoint_scores.csv")
    args = parser.parse_args()
    table = pd.read_csv(args.table)
    clf = json.loads(args.model.read_text(encoding="utf-8"))["endpoint_classifier"]
    result = table[["clip_id"]].copy()
    result["winner_model_score"] = scores(table, clf)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"Scored {len(table)} strokes")
