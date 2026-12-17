"""Fit the four selected classifiers, set cutoffs and follow the classification path."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from feature_sets import panel

DIAGNOSES = ("PDAC", "IPMN", "MCN", "SCN", "SPN")
ELIGIBLE = {1: DIAGNOSES, 2: DIAGNOSES[1:], 3: DIAGNOSES[1:3], 4: DIAGNOSES[3:]}
POSITIVE = {1: ("PDAC",), 2: ("IPMN", "MCN"), 3: ("IPMN",), 4: ("SCN",)}
LABELS = {1: ("non-PDAC", "PDAC"), 2: ("nonmucinous", "mucinous"),
          3: ("MCN", "IPMN"), 4: ("SPN", "SCN")}


def classifiers():
    return {
        1: LogisticRegression(C=0.5, max_iter=5000, solver="lbfgs", tol=1e-10),
        2: ExtraTreesClassifier(n_estimators=500, max_depth=5, min_samples_leaf=5,
                                class_weight="balanced", random_state=42),
        3: SVC(C=0.1, kernel="rbf", gamma="scale", class_weight="balanced"),
        4: KNeighborsClassifier(n_neighbors=5, weights="uniform", p=2),
    }


def check_ids(frame):
    if frame.case_id.isna().any() or frame.case_id.duplicated().any():
        raise ValueError("Each row needs a unique nonmissing case_id.")
    if frame.case_id.astype(str).str.strip().eq("").any():
        raise ValueError("Empty case_id.")


def inputs(frame, cols):
    raw = frame.loc[:, cols].apply(pd.to_numeric, errors="raise")
    if np.isinf(raw.to_numpy()).any():
        raise ValueError("Infinite feature values.")
    return raw


def score(estimator, task, x):
    if task == 3:
        return estimator.decision_function(x)
    return estimator.predict_proba(x)[:, 1]


def choose_threshold(y, scores):
    """Maximize Youden's J on validation cases, then sensitivity, keeping ties together."""
    y = np.asarray(y)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != s.shape or not np.isfinite(s).all():
        raise ValueError("Expected aligned binary outcomes and finite scores.")
    if set(y) != {0, 1}:
        raise ValueError("Both validation classes are required.")
    pos, neg = int(y.sum()), len(y) - int(y.sum())
    levels = np.unique(s)
    candidates = []
    for low, high in zip(levels, levels[1:]):
        call = s >= high
        tp = int((call & (y == 1)).sum())
        fp = int((call & (y == 0)).sum())
        candidates.append((tp * neg - fp * pos, tp, low, high))
    if not candidates or max(candidates)[0] <= 0:
        raise ValueError("No interior threshold has a positive Youden index.")
    _, _, low, high = max(candidates)
    cutoff = (low + high) / 2
    if not low < cutoff <= high:
        raise ValueError("No representable midpoint for selected operating point.")
    return float(cutoff)


def transform(data, node):
    raw = inputs(data, node["features"])
    return node["scaler"].transform(raw.fillna(node["median"]))


def fit(data, purpose="scoring"):
    """Re-estimate the fixed feature sets and classifiers using train and val only."""
    check_ids(data)
    if not data.cohort.isin(["train", "val", "test1", "test2"]).all():
        raise ValueError("Invalid cohort label.")
    dev = data.loc[data.cohort.isin(["train", "val"])]
    if not dev.dx.isin(DIAGNOSES).all():
        raise ValueError("Missing or unrecognized development diagnosis.")
    bundle = {"sklearn": sklearn.__version__, "purpose": purpose, "nodes": {}}
    with threadpool_limits(1):
        for task, estimator in classifiers().items():
            subset = dev.loc[dev.dx.isin(ELIGIBLE[task])]
            tr = subset.cohort.eq("train")
            va = subset.cohort.eq("val")
            y = subset.dx.isin(POSITIVE[task]).astype(int)
            if y[tr].nunique() != 2 or y[va].nunique() != 2:
                raise ValueError(f"Task {task} needs both classes in training and validation.")
            cols = panel(task, purpose)
            raw = inputs(subset, cols)
            medians = raw.loc[tr].median()
            if medians.isna().any():
                raise ValueError(f"Task {task} has a feature with no measured training values.")
            if raw.isna().all(axis=1).any():
                raise ValueError(f"Task {task} has an empty development feature vector.")
            scaler = StandardScaler().fit(raw.loc[tr].fillna(medians))
            z = scaler.transform(raw.fillna(medians))
            estimator.fit(z[tr], y[tr].to_numpy())
            cutoff = choose_threshold(y[va], score(estimator, task, z[va]))
            bundle["nodes"][task] = dict(features=cols, median=medians, scaler=scaler,
                                         estimator=estimator, threshold=cutoff)
    return bundle


def predict(frame, bundle):
    """Return all scores for task evaluation and show only traversed nodes in the path."""
    check_ids(frame)
    if bundle["sklearn"] != sklearn.__version__:
        raise ValueError("Use the scikit-learn version that created the fitted bundle.")
    out = frame[["case_id"]].copy()
    out["purpose"] = bundle["purpose"]
    with threadpool_limits(1):
        for task in range(1, 5):
            node = bundle["nodes"][task]
            if task == 1:
                active = np.ones(len(frame), dtype=bool)
            elif task == 2:
                active = out.p1.eq(0)
            else:
                active = out.p1.eq(0) & out.p2.eq(int(task == 3))
            raw = inputs(frame, node["features"])
            if (raw.isna().all(axis=1) & active).any():
                raise ValueError(f"No usable feature vector at active task {task}.")
            z = transform(frame, node)
            s = score(node["estimator"], task, z)
            if not np.isfinite(s).all():
                raise ValueError("Nonfinite score.")
            positive = s >= node["threshold"]
            low, high = LABELS[task]
            out[f"s{task}"] = s
            out[f"p{task}"] = positive.astype(int)
            out[f"missing{task}"] = raw.isna().sum(axis=1)
            out[f"label{task}"] = np.where(positive, high, low)
            out[f"show{task}"] = out[f"label{task}"].where(active, "")
    out["final"] = np.where(out.p1 == 1, "PDAC", np.where(out.p2 == 1, out.label3, out.label4))
    out["path"] = np.where(out.p1 == 1, "PDAC", "non-PDAC > " + out.label2 + " > " + out.final)
    return out


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"case_id": str})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    training.add_argument("input", type=Path)
    training.add_argument("bundle", type=Path)
    training.add_argument("--purpose", choices=("scoring", "attribution"), default="scoring")
    scoring = commands.add_parser("predict")
    scoring.add_argument("input", type=Path)
    scoring.add_argument("bundle", type=Path, help="Only open a trusted local bundle.")
    scoring.add_argument("output", type=Path)
    args = parser.parse_args()
    data = read_csv(args.input)
    if args.command == "fit":
        model = fit(data, args.purpose)
        with args.bundle.open("xb") as stream:
            joblib.dump(model, stream, compress=3)
        for t, node in model["nodes"].items():
            print(f"Task {t}: {node['threshold']:.12g}")
    else:
        prediction = predict(data, joblib.load(args.bundle))
        prediction.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
