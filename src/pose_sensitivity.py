"""Recompute the same-camera sensitivity analysis for the knee-angle measurement."""

import argparse
from pathlib import Path

import pandas as pd

from .experiment import ROOT, summarize


def measures(full_path, other):
    full = pd.read_csv(full_path)
    full = full[full.stroke.str.startswith("V1_")].assign(variant="Full")
    frame_data = pd.concat([full, other], ignore_index=True)
    rows = []
    for (tag, variant), g in frame_data.groupby(["stroke", "variant"]):
        values = summarize(g, int(g.frame_index.min()), int(g.frame_index.max()), float(g.fps.iloc[0]))
        rows.append((tag, variant, values["complete_frames"], values["knee_p10_deg"]))
    return pd.DataFrame(rows, columns=["stroke", "variant", "complete_frames", "knee_p10_deg"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, default=ROOT / "data/practice_frames.csv")
    parser.add_argument("--variants", type=Path, default=ROOT / "data/pose_sensitivity_frames.csv")
    parser.add_argument("--heavy", type=Path, help="Rebuilt Heavy frame table, paired with --roi")
    parser.add_argument("--roi", type=Path, help="Rebuilt Full-with-crop frame table, paired with --heavy")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/pose_sensitivity.csv")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if (args.heavy is None) != (args.roi is None):
        parser.error("Supply both --heavy and --roi to compare rebuilt estimates")
    if args.heavy is not None:
        other = pd.concat([pd.read_csv(args.heavy).assign(variant="Heavy"),
                           pd.read_csv(args.roi).assign(variant="Full_ROI")], ignore_index=True)
    else:
        other = pd.read_csv(args.variants)
    actual = measures(args.full, other)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    actual.to_csv(args.out, index=False)
    if args.check:
        expected = pd.read_csv(ROOT / "results/pose_sensitivity.csv")
        ordered = expected.sort_values(["stroke", "variant"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, ordered, check_exact=False, rtol=1e-6, atol=1e-6)
        print("PASS: three pose estimates for each of the three night strokes reproduced.")
