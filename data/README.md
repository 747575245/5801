# Data preparation and model downloads

## Included tables

| File | Unit and provenance |
| --- | --- |
| `pro_strokes.csv` | 987 screened right-handed professional baseline strokes. Each row contains four whole-stroke statistics, year, recorded filename outcome and local grouping codes. |
| `practice_frames.csv` | 275 frame rows for six practice strokes from two recordings, with four right-side measurements. Blank cells preserve unusable landmarks. |
| `pose_sensitivity_frames.csv` | The same 116 night practice frames under each of two additional estimates, Heavy and Full with a fixed crop. |

The professional player and match columns are local, sorted group codes that preserve repeated observations and the year split. Stroke IDs are local row identifiers. No lookup to participants is included. The practice tables contain derived angle and distance values. The original personal videos and any professional broadcast images are kept outside the public repository.

## Rebuild professional measurements

1. Create a `data/local` folder in the repository. At the Fine-Tennis10 dataset page, accept the dataset conditions in your own Hugging Face account. In **Files and versions**, download `2D_Skeleton.tar.gz` into that folder. The raw input is the 2D skeleton archive. [Official dataset and citation](https://huggingface.co/datasets/madou-ai/Fine-Tennis10)
2. Download the ATP roster snapshot as `data/local/atp_players.csv`. Its SHA-256 is `f021e70a898ff7d66488d1d1022aa14fa142dddd0dbceeaa54306627b2238b0c`. The lookup matches names after accent and punctuation normalization. The archive uses Ramos-Viñolas for the roster entry Albert Ramos (ID 105077). The filename's Left/Right token is preserved by the upstream extractor and does not determine playing hand. [Pinned roster CSV](https://raw.githubusercontent.com/farhadGithub/tennis-atp-data/8175b463e2a8f6b482046acbe80e96cc82d44042/data/raw/atp_players.csv)
3. Run these commands from the repository root with the main environment active.

```text
python src/prepare_forehands.py data/local/2D_Skeleton.tar.gz
python -m src.prepare_tables data/local/forehand_features.zip data/local/atp_players.csv --out outputs/rebuilt
python reproduce.py --professional outputs/rebuilt/pro_strokes.csv --out outputs/from_archive --check
```

If you already have the `forehand_features.zip` produced by this project, place it in `data/local` and begin with the second command. Rebuilding also writes `outputs/rebuilt/cohort.json` with cohort counts and input fingerprints. ZIP container hashes can change when timestamps change. Compare the numerical tables and the evaluation results.

In the observed archive there were 16,154 JSON files, 3,155 candidates in the forehand folder and 1,241 with matching ordinary baseline-forehand labels. Four duplicate trajectories were removed from this baseline group. The remaining 1,237 strokes included 1,061 from right-handed players and 987 that met the measurement thresholds. The eligible outcome counts were 314 winners, 476 unforced errors, 196 forced-error labels and one missing label. The binary classifier uses winners and unforced errors.

## Optional practice video extraction

The checked-in practice measurements allow comparison and sensitivity checks without personal footage. To reproduce the earlier landmark runs from locally held source videos, use a separate Python 3.11 environment with the versions recorded in `configs/pose-requirements.txt`. The original landmarker used MediaPipe Tasks VIDEO mode, one person, every decoded frame, CPU inference and a confidence/visibility/presence cutoff of 0.5.

```text
conda create -n tennis-pose python=3.11 -y
conda activate tennis-pose
python -m pip install -r configs/pose-requirements.txt
```

Save the appropriate bundle in a local `models` folder. Compare SHA-256 before claiming an exact model match. The Full URL is a moving release alias. These are the hashes from the historical runs, verified against the listed downloads when preparing this package.

| Bundle | Expected SHA-256 | Source |
| --- | --- | --- |
| Full | `4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad` | [Google Full model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task) |
| Heavy | `64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b` | [Google Heavy model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task) |

For the two original recordings, use local names `V1.mp4` (night) and `V2.mp4` (daylight) in `data/local`. Each command writes a unique subfolder under `outputs/pose`.

```text
python -m src.extract_pose --input data/local/V1.mp4 --model models/pose_landmarker_full.task --output outputs/pose --label V1
python -m src.extract_pose --input data/local/V2.mp4 --model models/pose_landmarker_full.task --output outputs/pose --label V2
python -m src.extract_pose --input data/local/V1.mp4 --model models/pose_landmarker_heavy.task --output outputs/pose --label V1_Heavy
python -m src.extract_pose --input data/local/V1.mp4 --model models/pose_landmarker_full.task --output outputs/pose --label V1_ROI --roi 128 96 512 416
```

Copy the `keypoints.csv` from the first two runs to `data/local/V1_keypoints.csv` and `data/local/V2_keypoints.csv`. Rebuild practice features and run the main comparison.

```text
conda activate tennis-repro
python -m src.practice_features --recording V1 data/local/V1_keypoints.csv --recording V2 data/local/V2_keypoints.csv --out outputs/practice_frames.csv
python reproduce.py --practice outputs/practice_frames.csv --out outputs/from_practice --check
```

For the two alternate night runs, copy their keypoint exports to `data/local/Heavy_keypoints.csv` and `data/local/ROI_keypoints.csv`. With the main environment active, the following commands repeat the sensitivity comparison from those exports.

```text
python -m src.practice_features --recording V1 data/local/Heavy_keypoints.csv --out outputs/heavy_frames.csv
python -m src.practice_features --recording V1 data/local/ROI_keypoints.csv --out outputs/roi_frames.csv
python -m src.pose_sensitivity --full outputs/practice_frames.csv --heavy outputs/heavy_frames.csv --roi outputs/roi_frames.csv --check
```

Different recordings require their own dimensions, FPS and stroke intervals using the schema in `configs/practice_segments.json`. All source indices are zero-based, start is inclusive and end is exclusive. The original V1 contact estimates are visual intervals with uncertainty. Full and Heavy landmark outputs have 33 joints. Common shoulder, elbow, wrist, hip, knee and ankle locations are mapped by anatomical side to the 2D professional convention. Coordinates are converted to original image pixels before calculating angles or normalizing by torso length.

## Attribution and data terms

- Ahmed Jouini, Faten Chaieb-Chakchouk and Alex Loth. *StrokeNet: Structured State Space Duality for Pose-based Stroke Recognition in Racket Sports*. IEEE/CVF Winter Conference on Applications of Computer Vision, 2027. Fine-Tennis10 supplies synchronized professional 2D skeleton estimates and stroke filenames. The project computed derived stroke statistics and selected the study cohort. The dataset is released for noncommercial research under CC BY-NC 4.0. [Dataset card](https://huggingface.co/datasets/madou-ai/Fine-Tennis10) · [Project](https://ahmedjouini.com/work/strokenet) · [License](https://creativecommons.org/licenses/by-nc/4.0/)
- Jeff Sackmann, ATP tennis data. The published professional table incorporates a cohort selected using his playing-hand records. Its local codes replace the source player names. The resulting `pro_strokes.csv` is provided under CC BY-NC-SA 4.0 with attribution to both sources. Data snapshot commit `8175b463e2a8f6b482046acbe80e96cc82d44042`. [Original repository](https://github.com/JeffSackmann/tennis_atp) · [Archive](https://github.com/farhadGithub/tennis-atp-data) · [License](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- Google MediaPipe Pose Landmarker, used for practice recordings. The professional skeleton stream originates from the dataset's AlphaPose pipeline. This project reused the corresponding joint conventions. [MediaPipe documentation](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) · [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose) · [Halpe joint definitions](https://github.com/Fang-Haoshu/Halpe-FullBody)
