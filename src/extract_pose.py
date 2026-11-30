"""Single-person video pilot. Produces pose data and diagnostics, not stroke scores."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

NAMES = (
    'nose left_eye_inner left_eye left_eye_outer right_eye_inner right_eye '
    'right_eye_outer left_ear right_ear mouth_left mouth_right left_shoulder '
    'right_shoulder left_elbow right_elbow left_wrist right_wrist left_pinky '
    'right_pinky left_index right_index left_thumb right_thumb left_hip '
    'right_hip left_knee right_knee left_ankle right_ankle left_heel '
    'right_heel left_foot_index right_foot_index'
).split()
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5),
               (5, 6), (6, 8), (9, 10), (11, 12), (11, 13), (13, 15),
               (15, 17), (15, 19), (15, 21), (17, 19), (12, 14),
               (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
               (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
               (25, 27), (26, 28), (27, 29), (28, 30), (29, 31),
               (30, 32), (27, 31), (28, 32)]
CORE = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
FIELDS = ['frame_index', 'timestamp_ms', 'pose_detected', 'landmark_id',
          'landmark_name', 'x_norm', 'y_norm', 'z_relative', 'visibility',
          'presence', 'world_x_m_est', 'world_y_m_est', 'world_z_m_est',
          'usable']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else ''
    except (TypeError, ValueError):
        return ''


def timestamp_ms(frame_index, fps):
    if not math.isfinite(fps) or not 0 < fps <= 1000:
        raise ValueError('FPS must be finite and in (0, 1000].')
    return int(round(frame_index * 1000 / fps))


def make_rows(result, frame_index, stamp, threshold):
    poses = result.pose_landmarks
    world_poses = result.pose_world_landmarks
    pose = poses[0] if poses else []
    world = world_poses[0] if world_poses else []
    if pose and len(pose) != 33:
        raise ValueError(f'Expected 33 landmarks, received {len(pose)}.')
    rows = []
    for index, name in enumerate(NAMES):
        row = dict.fromkeys(FIELDS, '')
        row.update(frame_index=frame_index, timestamp_ms=stamp,
                   pose_detected=int(bool(pose)), landmark_id=index,
                   landmark_name=name, usable=0)
        if pose:
            lm = pose[index]
            for key, attr in [('x_norm', 'x'), ('y_norm', 'y'),
                              ('z_relative', 'z'), ('visibility', 'visibility'),
                              ('presence', 'presence')]:
                row[key] = number(getattr(lm, attr, None))
            if len(world) == 33:
                for key, attr in [('world_x_m_est', 'x'),
                                  ('world_y_m_est', 'y'), ('world_z_m_est', 'z')]:
                    row[key] = number(getattr(world[index], attr, None))
            required = [row[k] for k in ('x_norm', 'y_norm', 'z_relative',
                                         'visibility', 'presence')]
            if all(v != '' for v in required):
                row['usable'] = int(
                    0 <= row['x_norm'] <= 1 and 0 <= row['y_norm'] <= 1
                    and row['visibility'] >= threshold
                    and row['presence'] >= threshold)
        rows.append(row)
    return rows


def validate_roi(roi, width, height):
    x, y, w, h = roi
    if not (x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= width and y+h <= height):
        raise ValueError('ROI must lie fully inside the original frame.')
    return x, y, w, h


def remap_rows(rows, roi, width, height):
    x, y, w, h = validate_roi(roi, width, height)
    mapped = []
    for source in rows:
        row = dict(source)
        row['x_roi_norm'] = source['x_norm']
        row['y_roi_norm'] = source['y_norm']
        row['z_relative_roi'] = source['z_relative']
        if source['x_norm'] != '':
            row['x_norm'] = (x+source['x_norm']*w)/width
        if source['y_norm'] != '':
            row['y_norm'] = (y+source['y_norm']*h)/height
        if source['z_relative'] != '':
            row['z_relative'] = source['z_relative']*w/width
        mapped.append(row)
    return mapped


def save_json(path, content):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False,
                                     allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=root / 'data/raw/forehand_001.mp4')
    parser.add_argument('--model', type=Path, default=root / 'models/pose_landmarker_full.task')
    parser.add_argument('--output', type=Path, default=root / 'outputs')
    parser.add_argument('--label', default='E01')
    parser.add_argument('--roi', nargs=4, type=int, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'),
                        help='Optional fixed crop in source pixels.')
    parser.add_argument('--confidence', type=float, default=0.5,
                        help='Pose detection, presence and tracking thresholds.')
    parser.add_argument('--visibility', type=float, default=0.5,
                        help='Visibility/presence threshold for usable joints and drawing.')
    args = parser.parse_args()
    if not all(math.isfinite(v) and 0 <= v <= 1
               for v in (args.confidence, args.visibility)):
        parser.error('Thresholds must be between 0 and 1.')
    if not args.label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.label):
        parser.error('--label must use letters, digits, underscore or hyphen.')

    now = datetime.now(timezone.utc)
    run_id = f'{args.label}_{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:6]}'
    folder = args.output.resolve() / run_id
    folder.mkdir(parents=True, exist_ok=False)
    log_path = folder / 'run.json'
    log = {
        'run_id': run_id, 'start_utc': now.isoformat(), 'status': 'started',
        'input_path': str(args.input.resolve()), 'model_path': str(args.model.resolve()),
        'script_sha256': sha256(__file__), 'python': sys.version,
        'platform': platform.platform(), 'seed': None,
        'seed_note': 'Pretrained inference; no training or random data split.',
        'training_configuration': 'Not applicable: no training performed.',
        'settings': {'running_mode': 'VIDEO', 'num_poses': 1,
                     'delegate': 'MediaPipe default (CPU)',
                     'detection_presence_tracking_threshold': args.confidence,
                     'usable_visibility_and_presence_threshold': args.visibility,
                     'resize': 'none', 'color_conversion': 'BGR to RGB',
                     'frame_sampling': 'every decoded frame',
                     'timestamps': 'frame_index / reported FPS; assumes constant frame rate'},
        'limitations': ['Single-person pilot; no identity tracking.',
                        'Coverage and confidence are not keypoint accuracy.',
                        'World coordinates are model estimates, not measured 3D ground truth.',
                        'No stroke quality, win prediction, or coaching evaluation.',
                        'Overlay video has no audio.'],
        'warnings': [], 'frames_processed': 0, 'frames_with_pose': 0,
        'frames_with_all_core_usable': 0, 'usable_joint_count': 0,
    }
    save_json(log_path, log)
    capture = writer = None
    inference_seconds = 0.0
    start = time.perf_counter()
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        log['packages'] = {}
        for name in ['mediapipe', 'opencv-contrib-python', 'opencv-python',
                     'numpy', 'pandas', 'matplotlib', 'scikit-learn', 'tqdm']:
            try:
                log['packages'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        if not args.input.is_file():
            raise FileNotFoundError(f'Input video not found: {args.input}')
        if not args.model.is_file():
            raise FileNotFoundError(f'Model not found: {args.model}')
        log['input_sha256'] = sha256(args.input)
        log['model_sha256'] = sha256(args.model)
        capture = cv2.VideoCapture(str(args.input.resolve()))
        if not capture.isOpened():
            raise RuntimeError('OpenCV could not open the input video.')
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        timestamp_ms(0, fps)
        reported = number(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        reported = int(reported) if reported != '' else 0
        log.update(fps=fps, frames_reported=reported)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError('Cannot decode the first frame.')
        height, width = frame.shape[:2]
        log.update(width=width, height=height)
        roi = validate_roi(args.roi, width, height) if args.roi is not None else None
        columns = FIELDS
        if roi is not None:
            log['settings']['fixed_roi_xywh'] = list(roi)
            columns = FIELDS + ['x_roi_norm', 'y_roi_norm', 'z_relative_roi']

        if width % 2 or height % 2:
            raise RuntimeError('MP4 encoder needs even dimensions; convert a copy of the video first.')
        overlay = folder / 'overlay.mp4'
        writer = cv2.VideoWriter(str(overlay), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError('Could not create MP4 output with the mp4v encoder.')
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(args.model.resolve())),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=args.confidence,
            min_pose_presence_confidence=args.confidence,
            min_tracking_confidence=args.confidence)
        pipeline_start = time.perf_counter()
        preview_with_pose = False
        with (folder / 'keypoints.csv').open('w', newline='', encoding='utf-8-sig') as points_file, \
             (folder / 'frame_metrics.csv').open('w', newline='', encoding='utf-8-sig') as metrics_file, \
             vision.PoseLandmarker.create_from_options(options) as model:
            points = csv.DictWriter(points_file, fieldnames=columns)
            metrics = csv.DictWriter(metrics_file, fieldnames=[
                'frame_index', 'timestamp_ms', 'pose_detected', 'usable_joints',
                'all_core_usable', 'inference_ms'])
            points.writeheader()
            metrics.writeheader()
            while ok:
                index = log['frames_processed']
                if frame.shape[:2] != (height, width):
                    raise RuntimeError(f'Frame dimensions changed at frame {index}.')
                stamp = timestamp_ms(index, fps)
                model_input = frame
                if roi is not None:
                    rx, ry, rw, rh = roi
                    model_input = frame[ry:ry+rh, rx:rx+rw]
                rgb = cv2.cvtColor(model_input, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                tick = time.perf_counter()
                result = model.detect_for_video(image, stamp)
                elapsed = time.perf_counter() - tick
                inference_seconds += elapsed
                rows = make_rows(result, index, stamp, args.visibility)
                if roi is not None:
                    rows = remap_rows(rows, roi, width, height)
                points.writerows(rows)
                found = bool(result.pose_landmarks)
                usable = sum(row['usable'] for row in rows)
                all_core = int(all(rows[j]['usable'] for j in CORE))
                metrics.writerow(dict(frame_index=index, timestamp_ms=stamp,
                                      pose_detected=int(found), usable_joints=usable,
                                      all_core_usable=all_core, inference_ms=elapsed * 1000))
                coords = {row['landmark_id']: (round(row['x_norm'] * (width - 1)),
                                              round(row['y_norm'] * (height - 1)))
                          for row in rows if row['usable']}
                for first, second in CONNECTIONS:
                    if first in coords and second in coords:
                        cv2.line(frame, coords[first], coords[second], (0, 220, 0), 2)
                for xy in coords.values():
                    cv2.circle(frame, xy, 3, (0, 200, 255), -1)
                text = f'Frame {index} | pose={int(found)} | usable joints={usable}/33'
                cv2.putText(frame, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 1, cv2.LINE_AA)
                writer.write(frame)
                if index == 0 or (found and not preview_with_pose):
                    if not cv2.imwrite(str(folder / 'preview.jpg'), frame):
                        log['warnings'].append('Preview image could not be written.')
                    preview_with_pose = found
                log['frames_processed'] += 1
                log['frames_with_pose'] += int(found)
                log['frames_with_all_core_usable'] += all_core
                log['usable_joint_count'] += usable
                if log['frames_processed'] % 50 == 0:
                    print(f'Processed {log["frames_processed"]} frames...', flush=True)
                    points_file.flush()
                    metrics_file.flush()
                    save_json(log_path, log)
                ok, frame = capture.read()
        log['pipeline_seconds'] = time.perf_counter() - pipeline_start
        capture.release()
        capture = None
        writer.release()
        writer = None
        verification = cv2.VideoCapture(str(overlay))
        output_count = 0
        try:
            while verification.read()[0]:
                output_count += 1
        finally:
            verification.release()
        log['overlay_frames_verified'] = output_count
        count = log['frames_processed']
        if output_count != count:
            raise RuntimeError(f'Output decode count mismatch: {output_count} vs {count}.')
        if reported > 0 and reported != count:
            log['warnings'].append(f'Reported input frames {reported}, decoded {count}; inspect for decoding/truncation issues.')
        if not log['frames_with_pose']:
            log['warnings'].append('No pose detected: inspect framing, occlusion and subject size.')
        log.update(
            frames_without_pose=count - log['frames_with_pose'],
            pose_frame_coverage=log['frames_with_pose'] / count,
            usable_joint_coverage=log['usable_joint_count'] / (33 * count),
            all_core_frame_coverage=log['frames_with_all_core_usable'] / count,
            duration_seconds_estimated=count / fps,
            inference_seconds=inference_seconds,
            inference_fps=count / inference_seconds if inference_seconds else None,
            pipeline_fps=count / log['pipeline_seconds'],
            status='completed_with_warnings' if log['warnings'] else 'completed')
    except (Exception, KeyboardInterrupt) as exc:
        log['status'] = 'failed'
        log['error'] = f'{type(exc).__name__}: {exc}'
        print(log['error'], file=sys.stderr)
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        log['total_wall_seconds'] = time.perf_counter() - start
        log['end_utc'] = datetime.now(timezone.utc).isoformat()
        save_json(log_path, log)
    print(f'Run status: {log["status"]}')
    print(f'Output folder: {folder}')
    if log['status'] == 'failed':
        print('Failed run and partial files were retained. See run.json.')
        return 1
    print(f'Frames: {log["frames_processed"]}; with pose: {log["frames_with_pose"]}')
    print(f'Pose frame coverage: {log["pose_frame_coverage"]:.1%} (NOT accuracy)')
    print(f'Inference FPS: {log["inference_fps"]:.2f}')
    for warning in log['warnings']:
        print(f'WARNING: {warning}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
