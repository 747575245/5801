"""Convert MediaPipe pose CSVs into the four image-plane features used for practice assessment."""

import argparse
import csv
import json
from pathlib import Path

from .prepare_forehands import features


COMMON_JOINTS = {11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10,
                 23: 11, 24: 12, 25: 13, 26: 14, 27: 15, 28: 16}
FIELDS = ["stroke", "frame_index", "fps", "right_elbow_deg", "right_wrist_hip_torso",
          "right_wrist_height_torso", "right_knee_deg"]
DEFAULT_SEGMENTS = Path(__file__).resolve().parents[1] / "configs/practice_segments.json"


def rows(source, tag, info):
    stamps = {}
    for stroke in info["strokes"]:
        name = f"{tag}_{stroke['stroke_id'].split('_')[-1]}"
        for frame in range(stroke["start_frame"], stroke["end_frame_exclusive"]):
            if frame in stamps:
                raise ValueError("Overlapping practice segments")
            stamps[frame] = (name, {})
    seen = set()
    with source.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            frame, joint = int(row["frame_index"]), int(row["landmark_id"])
            if frame not in stamps:
                continue
            seen.add(frame)
            if joint in COMMON_JOINTS and int(row["usable"]) == 1:
                point = float(row["x_norm"]) * info["width"], float(row["y_norm"]) * info["height"]
                stamps[frame][1][COMMON_JOINTS[joint]] = point
    if seen != set(stamps):
        raise ValueError("Missing source frames. Verify boundaries and recording identity.")
    for frame, (name, points) in sorted(stamps.items()):
        yield [name, frame, info["fps"], *features(points)[:4]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", nargs=2, action="append", metavar=("ID", "KEYPOINTS_CSV"), required=True)
    parser.add_argument("--segments", type=Path, default=DEFAULT_SEGMENTS)
    parser.add_argument("--out", type=Path, default=Path("outputs/practice_frames.csv"))
    args = parser.parse_args()
    info = json.loads(args.segments.read_text(encoding="utf-8"))
    batch = []
    ids = [tag for tag, _ in args.recording]
    if len(set(ids)) != len(ids):
        parser.error("Each recording ID must be unique")
    for tag, path in args.recording:
        batch.extend(rows(Path(path), tag, info[tag]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows(batch)
    print(f"Wrote {len(batch)} frames to {args.out}")
