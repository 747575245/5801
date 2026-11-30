"""从 Fine-Tennis10 的 2D_Skeleton.tar.gz 整理正手轨迹。仅使用 Python 标准库。

把本文件放在压缩包旁，运行 python prepare_forehands.py。
也可把压缩包、已解压目录或单个样本的路径作为第一个参数。
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import tarfile
import tempfile
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


MIN_CONFIDENCE = 0.5
METRICS = ("elbow_deg", "wrist_hip_torso", "wrist_height_torso", "knee_deg")
SIDES = ("right", "left")
INDEX_COLUMNS = (
    "clip_id", "archive_path", "class_folder", "selection", "match_token",
    "player_token", "side_token", "context_token", "outcome_token", "status",
    "frames", "first_frame", "last_frame", "gaps", "track_id",
    "right_complete_frames", "left_complete_frames",
)
OTHER_CLASSES = {
    "service", "serve", "revers", "backhand", "amortie", "dropshot", "demivolee",
    "halfvolley", "lob", "reversamortie", "reversvolee", "smash",
    "volee", "volley", "forehandvolley", "backhandvolley", "backhanddropshot",
}
FOREHAND_CLASSES = {"coupdroit", "forehand", "cd", "fh"}
CLASS_NAMES = OTHER_CLASSES | FOREHAND_CLASSES


def readable(token):
    # Some Windows archive tools display the two UTF-8 bytes for é as “├й”.
    if any(marker in token for marker in ("├", "Ã", "Â")):
        for encoding in ("cp866", "cp437", "cp850", "cp1252"):
            try:
                return token.encode(encoding).decode("utf-8")
            except UnicodeError:
                continue
    return token


def key(token):
    text = unicodedata.normalize("NFKD", readable(token)).casefold()
    return "".join(c for c in text if c.isascii() and c.isalnum())


def identify(name):
    path = PurePosixPath(name.replace("\\", "/"))
    parts = [readable(t) for t in path.stem.split("_")]
    folded = [key(t) for t in parts]
    side = next((i for i, t in enumerate(folded) if t in {"left", "right"}), None)
    stroke = next((i for i, t in enumerate(folded) if t in {"coupdroit", "forehand"}), None)
    folder = next((t for t in reversed(path.parts[:-1]) if key(t) in CLASS_NAMES), "")
    if key(folder) in FOREHAND_CLASSES:
        selection = "forehand_folder"
    elif folder:
        selection = "other_class"
    elif stroke is not None:
        selection = "forehand_name_only"
    else:
        selection = "unmatched"
    tail = parts[stroke + 1:] if stroke is not None else []
    if tail and tail[-1].isdigit():
        tail = tail[:-1]  # Keep the full, original filename in archive_path.
    match = re.match(r"^(\d{4}_[A-Za-z]+\d+)(?:_|$)", path.stem)
    return {
        "archive_path": name, "class_folder": readable(folder), "selection": selection,
        "match_token": match.group(1) if match else "",
        "player_token": parts[side - 1] if side is not None and side > 0 else "",
        "side_token": parts[side] if side is not None else "",
        "context_token": tail[0] if tail else "", "outcome_token": "_".join(tail[1:]),
    }


def entries(source):
    if source.is_dir():
        for path in sorted(source.rglob("*.json")):
            if path.is_file():
                with path.open("rb") as stream:
                    yield path.relative_to(source.parent).as_posix(), stream
    elif source.suffix.lower() == ".json":
        with source.open("rb") as stream:
            yield source.name, stream
    else:
        with tarfile.open(source, "r|*", bufsize=1024 * 1024) as archive:
            for member in archive:
                if member.isfile() and member.name.lower().endswith(".json"):
                    with archive.extractfile(member) as stream:
                        yield member.name, stream


def midpoint(a, b):
    if a is not None and b is not None:
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def joint_angle(a, b, c):
    if a is None or b is None or c is None:
        return None
    x1, y1 = a[0] - b[0], a[1] - b[1]
    x2, y2 = c[0] - b[0], c[1] - b[1]
    if math.hypot(x1, y1) < 1e-8 or math.hypot(x2, y2) < 1e-8:
        return None
    return math.degrees(math.atan2(abs(x1 * y2 - y1 * x2), x1 * x2 + y1 * y2))


def features(points):
    """Input: usable Halpe points in image pixels. Output: 4 right, then 4 left."""
    get = points.get
    shoulders = midpoint(get(5), get(6))
    hips = midpoint(get(11), get(12))
    torso = math.dist(shoulders, hips) if shoulders and hips else 0
    values = []
    for ids in ((6, 8, 10, 12, 14, 16), (5, 7, 9, 11, 13, 15)):
        shoulder, elbow, wrist, hip, knee, ankle = (get(i) for i in ids)
        reach = height = None
        if torso > 1e-8 and wrist is not None:
            reach = math.dist(wrist, hip) / torso
            height = (shoulder[1] - wrist[1]) / torso
        values.extend((joint_angle(shoulder, elbow, wrist), reach, height,
                       joint_angle(hip, knee, ankle)))
    return values


def valid_points(raw):
    result = {}
    for i in range(5, 17):
        triple = raw[3 * i:3 * i + 3]
        if all(isinstance(v, (int, float)) and math.isfinite(v) for v in triple):
            x, y, conf = triple
            if conf >= MIN_CONFIDENCE:
                result[i] = (x, y)
    return result


def process_clip(data, meta, writer):
    if not isinstance(data, list) or not data:
        return "empty_or_unknown_format"
    by_frame, tracks = {}, set()
    for record in data:
        if not isinstance(record, dict):
            return "unexpected_record"
        frame_name = PurePosixPath(str(record.get("image_id", "")).replace("\\", "/"))
        number = re.fullmatch(r"(?:frame[_-]?)?(\d+)", frame_name.stem, re.IGNORECASE)
        if not number:
            return "unreadable_frame_id"
        frame = int(number.group(1))
        if frame in by_frame:
            return "multiple_detections_in_frame"
        raw = record.get("keypoints")
        if not isinstance(raw, list) or len(raw) != 78:
            return "unexpected_joint_layout"
        by_frame[frame] = raw
        track = record.get("idx")
        if isinstance(track, list) and len(track) == 1:
            track = track[0]
        if track in (None, "", [], -1):
            tracks.add("")
        elif isinstance(track, (int, str)):
            tracks.add(str(track))
        else:
            return "ambiguous_track_id"
    order = sorted(by_frame)
    meta.update(frames=len(order), first_frame=order[0], last_frame=order[-1],
                gaps=order[-1] - order[0] + 1 - len(order))
    if len(tracks) != 1:
        return "track_id_changes"
    meta["track_id"] = tracks.pop()
    complete = [0, 0]
    rows_with_data = 0
    for frame in order:
        values = features(valid_points(by_frame[frame]))
        complete[0] += all(v is not None for v in values[:4])
        complete[1] += all(v is not None for v in values[4:])
        rows_with_data += any(v is not None for v in values)
        writer.writerow([meta["clip_id"], frame] +
                        [round(v, 5) if v is not None else "" for v in values])
    meta["right_complete_frames"], meta["left_complete_frames"] = complete
    if not rows_with_data:
        return "no_usable_features"
    return "ok_single_track" if meta["track_id"] else "single_detection_no_track_id"


def write_tables(source, work):
    counts, selections, contexts = Counter(), Counter(), Counter()
    num_files = frame_count = 0
    with (work / "index.csv").open("w", encoding="utf-8-sig", errors="backslashreplace",
                                   newline="") as index_file, \
         (work / "frames.csv").open("w", encoding="utf-8-sig", newline="") as frame_file:
        index = csv.DictWriter(index_file, fieldnames=INDEX_COLUMNS)
        index.writeheader()
        frame_writer = csv.writer(frame_file)
        frame_writer.writerow(["clip_id", "frame_index"] +
                              [f"{side}_{m}" for side in SIDES for m in METRICS])
        for name, stream in entries(source):
            parts = PurePosixPath(name.replace("\\", "/")).parts
            if "__MACOSX" in parts or parts[-1].startswith("._"):
                continue
            num_files += 1
            meta = identify(name)
            meta["clip_id"] = num_files
            selection = meta["selection"]
            selections[selection] += 1
            status = "not_selected"
            if selection in {"forehand_folder", "forehand_name_only"}:
                try:
                    data = json.load(stream)
                except (ValueError, UnicodeError):
                    status = "invalid_json"
                else:
                    status = process_clip(data, meta, frame_writer)
                if "right_complete_frames" in meta:
                    frame_count += meta["frames"]
                if status in {"ok_single_track", "single_detection_no_track_id"}:
                    contexts[meta["context_token"] or "(unspecified)"] += 1
            meta["status"] = status
            counts[status] += 1
            index.writerow(meta)
            if num_files % 500 == 0:
                print(f"已扫描 {num_files} 个 JSON…", flush=True)
    summary = {
        "dataset": "Fine-Tennis10 / 2D Skeleton", "files_scanned": num_files,
        "dataset_citation": "Ahmed Jouini, Faten Chaieb-Chakchouk and Alex Loth. "
                            "StrokeNet: Structured State Space Duality for Pose-based Stroke "
                            "Recognition in Racket Sports. WACV 2027.",
        "dataset_license": "CC BY-NC 4.0",
        "selection_counts": dict(selections), "clip_status_counts": dict(counts),
        "exported_frame_rows": frame_count, "exported_context_tokens": dict(contexts),
        "pose_layout": "AlphaPose Halpe-26; image pixels; anatomic right and left",
        "confidence_cutoff_per_joint": MIN_CONFIDENCE,
        "metrics": {
            "elbow_deg": "Shoulder-elbow-wrist angle in the image plane, degrees",
            "wrist_hip_torso": "Ipsilateral wrist-to-hip distance divided by torso length",
            "wrist_height_torso": "(shoulder_y - wrist_y) / torso length, positive upward",
            "knee_deg": "Hip-knee-ankle angle in the image plane, degrees",
            "torso": "Per-frame distance between shoulder midpoint and hip midpoint",
        },
        "interpretation": [
            "Empty cells mean a missing measurement. Source frame indices and gaps are preserved.",
            "The class directory takes precedence. forehand_name_only is a candidate requiring class review.",
            "Filename tokens are reported as written, with text encoding repaired when possible.",
            "side_token has no assigned handedness meaning. Both anatomical sides are calculated.",
            "Return context (Retour) is retained. Other or missing context requires interpretation.",
            "No impact frame, point winner, train/test split or technique-quality target is inferred.",
        ],
        "sources": ["https://huggingface.co/datasets/madou-ai/Fine-Tennis10",
                    "https://ahmedjouini.com/work/strokenet",
                    "https://github.com/Fang-Haoshu/Halpe-FullBody"],
    }
    (work / "summary.json").write_text(json.dumps(summary, ensure_ascii=True, indent=2),
                                       encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path,
                        default=Path(__file__).resolve().with_name("2D_Skeleton.tar.gz"))
    source = parser.parse_args().source.expanduser().resolve()
    if not source.exists():
        parser.exit(1, "找不到数据。请把脚本放在 2D_Skeleton.tar.gz 旁边，或在命令后指定数据路径。\n")
    single = source.is_file() and source.suffix.lower() == ".json"
    folder = source if source.is_dir() else source.parent
    output = folder / ("forehand_sample_features.zip" if single else "forehand_features.zip")
    print("开始读取。大型压缩包需要一些时间。", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="tennis_features_", dir=folder) as tmp:
            work = Path(tmp)
            summary = write_tables(source, work)
            if not summary["files_scanned"]:
                parser.exit(1, "未找到骨架 JSON。请检查输入文件或目录。\n")
            packed = work / "features.zip"
            with zipfile.ZipFile(packed, "w", compression=zipfile.ZIP_DEFLATED) as out:
                for filename in ("index.csv", "frames.csv", "summary.json"):
                    out.write(work / filename, filename)
            os.replace(packed, output)
    except (OSError, EOFError, tarfile.TarError) as exc:
        parser.exit(1, f"读取或保存失败：{exc}\n")
    statuses = summary["clip_status_counts"]
    usable = statuses.get("ok_single_track", 0) + statuses.get("single_detection_no_track_id", 0)
    print(f"完成。扫描 {summary['files_scanned']} 个 JSON，{usable} 段含可用的正手候选特征。")
    print(f"结果文件  {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
