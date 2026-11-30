# Tennis forehand analysis from 2D pose

This pilot asks whether four image-plane measurements distinguish professional forehand winners from unforced errors, and whether reference ranges can identify practice strokes worth reviewing. The professional model uses right-handed men's baseline groundstrokes. Six practice forehands provide a separate demonstration. The repository includes the small numerical tables, training source, fitted coefficients and held-out results.

## Reproduce the main experiment

Download or clone this repository. Open a terminal in the folder containing this README. The same commands work in Windows Miniconda Prompt and in a Conda-enabled Linux shell.

```text
conda create -n tennis-repro python=3.12 -y
conda activate tennis-repro
python -m pip install -r requirements.txt
python reproduce.py --check
```

The runner fits a new classifier from the included professional stroke table, evaluates the held-out matches, builds player-weighted reference ranges and assesses the six practice strokes. The check compares the newly fitted coefficients, aggregate metrics, reference ranges and six stroke summaries with the recorded experiment. It prints these lines on success.

```text
Train 593, test 197, AUC 0.643396, balanced accuracy 0.621041
PASS: held-out results, reference ranges, classifier and six practice strokes reproduced.
```

The run writes `outputs/metrics.json`, `outputs/model.json`, `outputs/practice.csv` and `outputs/nearest_strokes.json`. Cached coefficients in `results/checkpoint.json` also support independent inference. For example, the following two commands score the supplied professional stroke table and reproduce the alternate pose estimates for the three night strokes.

```text
python -m src.infer data/pro_strokes.csv
python -m src.pose_sensitivity --check
```

All three commands run locally using the supplied numerical data. To repeat the upstream stages from the original professional archive or from locally held practice recordings, follow [data preparation and model downloads](data/README.md).

## Configuration and hardware

The main run used Python 3.12.14, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. The dependency file pins the analysis libraries and the numerical versions used for validation. A CPU suffices. The course's RTX A5000 workstation can run the same CPU pipeline with this environment. The reported performance measures are statistical metrics, with no measured GPU speedup. The optional video extraction used a separate Windows Python 3.11 environment and MediaPipe's CPU delegate.

The executable settings in [configs/baseline.json](configs/baseline.json) specify seed 5801, coverage and duration thresholds, within-stroke quantiles, holdout year, regularization, class weighting, decision threshold and bootstrap size. Practice frame boundaries and frame rates are in [configs/practice_segments.json](configs/practice_segments.json).

## Method

- Pose features are the projected right elbow and knee angles, right wrist-to-hip distance and wrist height relative to the right shoulder. Distance and height are divided by the shoulder-midpoint to hip-midpoint distance in each frame. Height increases upward.
- Each stroke requires four complete measurements in at least 70% of its original frame span and at least `round(0.6 × fps)` valid frames. Missing source frames count against coverage. Whole-stroke summaries are the elbow P10, wrist distance P90, wrist height P90 and knee P10. The professional data have no verified impact frame in this workflow.
- One copy of each exactly duplicated pose trajectory is retained. The regular baseline category is selected from the filename within the official forehand folder. The shaft of the racket and the ball are outside this model's input. The anatomical right side is used only after matching professional players to a right-handed roster entry.
- `StandardScaler` and logistic regression are fitted on development data. Training uses only the four continuous measurements and two terminal shot labels. The split uses the match year, with 2022 development strokes and 2023 test strokes. A 2021 stroke with a missing result contributes to the broader eligible cohort. Ten players appear in both development and test. The split measures performance on later matches.
- The reference interval uses the 5th and 95th percentiles of earlier professional winners. All winners from any one player together receive weight one. The practice comparison also returns three nearby observed professional examples from distinct players after scaling each measure by its reference interquartile range.

## Recorded results

| Quantity | Value |
| --- | ---: |
| Professional forehand candidates | 3,155 from 174 players |
| Ordinary baseline forehands before quality screening | 1,241 |
| Unique, quality-screened right-handed baseline strokes | 987 from 50 players |
| Training strokes with the two endpoint labels | 593 from 47 matches |
| Test strokes with the two endpoint labels | 197 from 17 other matches |
| Test ROC AUC | 0.6434 |
| 95% percentile interval, resampling 2,000 sets of whole test matches | 0.5625–0.7105 |
| Test balanced accuracy at a score cutoff of 0.5 | 0.6210 |
| Reference winners | 236 from 41 players |

The three night practice strokes had right knee P10 values of 132.5°, 133.5° and 116.2°. The winner reference interval was 80.4°–126.2°. Five of the 78 held-out professional winners also exceeded its upper knee limit. Two daylight practice strokes fell below the coverage threshold. These results support selecting footage for review. Establishing whether a difference contributed to a point outcome requires matched shot context and outcome labels. The six practice strokes have no verified point outcomes. Complete-rally credit assignment and a validated amateur technique score remain research goals.

## Repository contents

| Path | Purpose |
| --- | --- |
| `reproduce.py` | Entry point for training, evaluation, practice comparison and numeric verification |
| `configs/` | Baseline settings, practice boundaries and optional pose environment |
| `data/` | Derived professional and practice measurements, provenance and rebuild instructions |
| `src/prepare_forehands.py`, `src/prepare_tables.py` | Raw skeleton archive ingestion, classification, deduplication and roster matching |
| `src/extract_pose.py`, `src/practice_features.py` | Optional private-video pose inference and reconstruction of practice measurements |
| `src/experiment.py`, `src/infer.py`, `src/pose_sensitivity.py` | Model, validation, checkpoint inference and sensitivity analysis |
| `results/` | Measured cohort counts, expected numerical results, coefficients and experiment log |

Professional measurements derive from Fine-Tennis10 by Ahmed Jouini, Faten Chaieb-Chakchouk and Alex Loth. Playing-hand filtering uses data compiled by Jeff Sackmann. Practice pose estimation uses Google's MediaPipe Tasks. Dataset terms, paper details and sources are in [data/README.md](data/README.md). Contributions and AI assistance are recorded in [AI_DISCLOSURE.md](AI_DISCLOSURE.md).
