"""Training, evaluation and practice comparison for the forehand baseline."""

import hashlib
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/baseline.json").read_text(encoding="utf-8"))
FPS_PRO = CONFIG["professional_fps"]
MIN_SECONDS = CONFIG["minimum_complete_seconds"]
MIN_COVERAGE = CONFIG["minimum_complete_fraction"]
SEED = CONFIG["seed"]
FRAME_COLS = ["right_elbow_deg", "right_wrist_hip_torso", "right_wrist_height_torso", "right_knee_deg"]
MEASURES = ["elbow_p10_deg", "reach_p90_torso", "height_p90_torso", "knee_p10_deg"]
PROBS = CONFIG["within_stroke_quantiles"]
WIN, ERROR = "CoupGagnant", "FauteDirecte"
BASELINE_CONTEXT = "Autre(Fonddecourt)"


def summarize(frames, start, end, fps):
    n = end - start + 1
    a = frames[FRAME_COLS].to_numpy(dtype=float)
    complete = a[np.isfinite(a).all(axis=1)]
    count = len(complete)
    q = [float(np.quantile(complete[:, j], p)) if count else None for j, p in enumerate(PROBS)]
    return dict(span_frames=int(n), complete_frames=count, coverage=count / n,
                enough_data=bool(count / n >= MIN_COVERAGE and count >= round(MIN_SECONDS * fps)),
                **dict(zip(MEASURES, q)))


def weighted_percentile(x, w, probs):
    order = np.argsort(x, kind="stable")
    x, w = np.asarray(x)[order], np.asarray(w)[order]
    midpoint = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(probs, midpoint, x)


def professional_data(archive, hands):
    with zipfile.ZipFile(archive) as z:
        index = pd.read_csv(z.open("index.csv"), keep_default_na=False)
        frames = pd.read_csv(z.open("frames.csv"))
        summary = json.loads(z.read("summary.json"))
    cand = index.loc[(index.selection == "forehand_folder") & (index.status == "ok_single_track")].copy()
    if index.clip_id.duplicated().any() or frames.duplicated(["clip_id", "frame_index"]).any():
        raise ValueError("Duplicate row identifiers")
    if set(cand.clip_id) != set(frames.clip_id) or summary["exported_frame_rows"] != len(frames):
        raise ValueError("Index / frame table mismatch")
    meta = cand.set_index("clip_id")
    digests, duplicates, summaries = {}, {}, {}
    for clip, g in frames.groupby("clip_id", sort=True):
        g = g.sort_values("frame_index")
        row = meta.loc[clip]
        start, end = int(row.first_frame), int(row.last_frame)
        if (g.frame_index.iloc[0], g.frame_index.iloc[-1], len(g), end - start + 1 - len(g)) != (
                start, end, int(row.frames), int(row.gaps)):
            raise ValueError(f"Inconsistent frame span: {clip}")
        # Compare all eight measured columns and all relative frame indices.
        matrix = g.drop(columns="clip_id").to_numpy(dtype="<f8", copy=True)
        matrix[:, 0] -= matrix[0, 0]
        matrix[np.isnan(matrix)] = -99999.0
        fingerprint = hashlib.sha256(matrix.tobytes()).digest()
        if fingerprint in digests:
            duplicates[clip] = digests[fingerprint]
        else:
            digests[fingerprint] = clip
        if row.context_token == BASELINE_CONTEXT:
            s = summarize(g, start, end, FPS_PRO)
            if s["complete_frames"] != int(row.right_complete_frames):
                raise ValueError(f"Inconsistent joint coverage: {clip}")
            summaries[clip] = s
    cand["outcome"] = cand.outcome_token.str.split("_").str[0]
    known = cand.set_index("clip_id")
    for clip, original in duplicates.items():
        names = ["player_token", "match_token", "context_token", "outcome"]
        if not known.loc[clip, names].equals(known.loc[original, names]):
            raise ValueError("Identical trajectories with conflicting identities or labels require review")
    ground = cand.loc[cand.context_token == BASELINE_CONTEXT].copy()
    ground = ground.merge(hands, on="player_token", how="left", validate="many_to_one")
    if not ground.hand.isin(["R", "L"]).all():
        raise ValueError("Unknown playing hand in baseline groundstrokes")
    ground["duplicate_of"] = ground.clip_id.map(duplicates).astype("Int64")
    ground["year"] = ground.match_token.str[:4].astype(int)
    by_clip = pd.DataFrame.from_dict(summaries, orient="index").rename_axis("clip_id")
    ground = ground.join(by_clip, on="clip_id")
    clean = ground.loc[ground.duplicate_of.isna()]
    right = clean.loc[clean.hand == "R"]
    usable = right.loc[right.enough_data].copy()
    counts = {
        "archive_jsons": len(index), "candidate_clips": len(cand), "candidate_frames": len(frames),
        "candidate_players": cand.player_token.nunique(), "candidate_matches": cand.match_token.nunique(),
        "contexts": cand.context_token.value_counts().to_dict(),
        "revers_inside_forehand_folder": int(cand.archive_path.str.contains("_Revers_", regex=False).sum()),
        "ground_clips": len(ground), "ground_players": ground.player_token.nunique(),
        "ground_matches": ground.match_token.nunique(), "ground_match_codes": ground.match_token.str.extract(
            r"^\d{4}_([A-Z]+)", expand=False).value_counts().to_dict(),
        "ground_exact_duplicates": len(ground) - len(clean), "ground_after_deduplication": len(clean),
        "ground_right_clips": len(right), "ground_right_players": right.player_token.nunique(),
        "ground_right_usable_clips": len(usable), "ground_right_usable_players": usable.player_token.nunique(),
        "ground_right_usable_matches": usable.match_token.nunique(),
        "usable_by_outcome": usable.outcome.value_counts().to_dict(),
    }
    return usable, counts


def group_auc_interval(y, prob, match_ids):
    # Resample entire held-out matches and keep all strokes within each sampled match.
    rng = np.random.default_rng(SEED)
    matches = np.unique(match_ids)
    groups = [np.flatnonzero(match_ids == m) for m in matches]
    aucs = []
    for _ in range(CONFIG["bootstrap_replicates"]):
        take = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if np.unique(y[take]).size == 2:
            aucs.append(roc_auc_score(y[take], prob[take]))
    return np.quantile(aucs, [0.025, 0.975]).tolist()


def evaluation(usable, ref, bounds):
    endpoints = usable.loc[usable.outcome.isin([WIN, ERROR])]
    train = endpoints.loc[endpoints.year < CONFIG["holdout_year"]]
    test = endpoints.loc[endpoints.year == CONFIG["holdout_year"]]
    if not set(train.match_token).isdisjoint(test.match_token):
        raise ValueError("A match appears in both development and test data")
    # The four input measures contain no filename, player, outcome, score or year.
    fit = make_pipeline(StandardScaler(), LogisticRegression(class_weight=CONFIG["class_weight"], C=CONFIG["inverse_regularization"],
                                                             random_state=SEED, max_iter=CONFIG["max_iterations"]))
    fit.fit(train[MEASURES], train.outcome.eq(WIN).astype(int))
    y = test.outcome.eq(WIN).to_numpy(dtype=int)
    score = fit.predict_proba(test[MEASURES])[:, 1]
    pred = (score >= CONFIG["decision_threshold"]).astype(int)
    winners = test.loc[test.outcome == WIN]
    low, high = np.array([bounds[k]["p05"] for k in MEASURES]), np.array([bounds[k]["p95"] for k in MEASURES])
    hold = winners[MEASURES].to_numpy()
    outside = (hold < low) | (hold > high)
    def describe(g):
        return {"n": len(g), "players": g.player_token.nunique(), "matches": g.match_token.nunique(),
                "years": sorted(g.year.unique().tolist()), "outcomes": g.outcome.value_counts().to_dict()}
    scale, clf = fit.steps[0][1], fit.steps[1][1]
    validation = {
        "development": describe(train), "test": describe(test), "reference_winners": describe(ref),
        "test_winners": describe(winners), "shared_player_names": len(set(train.player_token) & set(test.player_token)),
        "auc": roc_auc_score(y, score), "auc_95pct_match_bootstrap": group_auc_interval(
            y, score, test.match_token.to_numpy()), "balanced_accuracy": balanced_accuracy_score(y, pred),
        "confusion_matrix_error_winner": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "test_winners_outside_at_least_one_band": int(outside.any(axis=1).sum()),
        "test_winners_outside_per_band": dict(zip(MEASURES, outside.sum(axis=0).tolist())),
        "test_winners_above_knee_p95": int((hold[:, 3] > high[3]).sum()),
    }
    logit = {"positive_filename_label": WIN, "negative_filename_label": ERROR,
             "input_order": MEASURES, "standardize_mean": scale.mean_.tolist(),
             "standardize_scale": scale.scale_.tolist(), "coefficient": clf.coef_[0].tolist(),
             "intercept": float(clf.intercept_[0]), "class_weight": CONFIG["class_weight"], "C": CONFIG["inverse_regularization"]}
    return validation, logit


def fit_and_compare(pro, personal):
    """Fit on pre-holdout professional strokes and compare each eligible practice clip."""
    ref = pro.loc[(pro.year < CONFIG["holdout_year"]) & (pro.outcome == WIN)].copy()
    weights = 1 / ref.groupby("player_token").clip_id.transform("size").to_numpy()
    bounds = {}
    for k in MEASURES:
        vals = weighted_percentile(ref[k].to_numpy(), weights, [0.05, 0.25, 0.50, 0.75, 0.95])
        bounds[k] = dict(zip(["p05", "p25", "p50", "p75", "p95"], vals.tolist()))
    val, logit = evaluation(pro, ref, bounds)
    knee_limits = []
    for name in sorted(ref.player_token.unique()):
        subset = ref.loc[ref.player_token != name]
        w = 1 / subset.groupby("player_token").clip_id.transform("size").to_numpy()
        knee_limits.append(float(weighted_percentile(subset.knee_p10_deg, w, [0.95])[0]))
    val["knee_upper_limit_omit_one_reference_player"] = [min(knee_limits), max(knee_limits)]
    comparison = []
    scale = np.array([bounds[k]["p75"] - bounds[k]["p25"] for k in MEASURES])
    for stroke, g in personal.groupby("stroke", sort=True):
        start, end = int(g.frame_index.min()), int(g.frame_index.max())
        if len(g) != end - start + 1 or g.frame_index.duplicated().any() or g.fps.nunique() != 1:
            raise ValueError(f"Invalid practice timebase: {stroke}")
        s = summarize(g, start, end, float(g.fps.iloc[0]))
        flags, examples = [], []
        if s["enough_data"]:
            for k in MEASURES:
                if s[k] < bounds[k]["p05"]:
                    flags.append(k + " < p05")
                elif s[k] > bounds[k]["p95"]:
                    flags.append(k + " > p95")
            # Nearest observed examples from distinct players. Robust scaling uses only reference winners.
            v = np.array([s[k] for k in MEASURES])
            distance = np.linalg.norm((ref[MEASURES].to_numpy() - v) / scale, axis=1)
            near = ref.assign(distance=distance).sort_values(["distance", "clip_id"]).drop_duplicates("player_token")
            examples = near.head(3)[["clip_id", "match_token", "player_token", "distance"]].to_dict("records")
        comparison.append(dict(stroke=stroke, first_frame=start, last_frame=end,
                               **s, outside=flags, closest_reference_examples=examples))
    return {
        "schema": 1, "dataset": "Fine-Tennis10 2D skeletons",
        "feature_window": "Entire individual stroke clip; original frames; no impact synchronization",
        "settings": {"min_complete_fraction_of_source_span": MIN_COVERAGE, "min_seconds_complete": MIN_SECONDS,
                     "pro_fps": FPS_PRO, "reference_player_weight": "equal total for each reference player",
                     "confidence": 0.5, "seed": SEED, "input_quantiles": dict(zip(MEASURES, PROBS))},
        "reference": bounds, "practice": comparison, "validation": val,
        "endpoint_classifier": logit, "reference_records": ref[["clip_id", "match_token", "player_token"] +
                                                                MEASURES].to_dict("records"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }
