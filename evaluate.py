"""Evaluate each binary task in its histologic population and audit the final path."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import confusion_matrix, roc_auc_score

from panflow import DIAGNOSES, ELIGIBLE, POSITIVE, check_ids, read_csv


def auc_interval(y, s, n_boot=2000, seed=42):
    """Class-stratified bootstrap of a fixed score, giving ties half credit."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    if not y.any() or y.all() or not np.isfinite(s).all():
        raise ValueError("AUC needs both reference classes and finite scores.")
    rng = np.random.default_rng(seed)
    levels, inv = np.unique(s, return_inverse=True)
    p, n = inv[y], inv[~y]
    values = np.empty(n_boot)
    for i in range(n_boot):
        a = np.bincount(rng.choice(p, len(p)), minlength=len(levels))
        b = np.bincount(rng.choice(n, len(n)), minlength=len(levels))
        values[i] = a @ (b.cumsum() - 0.5 * b) / (len(p) * len(n))
    return np.quantile(values, [0.025, 0.975])


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    z = norm.ppf(0.975)
    center = (k + z*z/2) / (n + z*z)
    half = z * np.sqrt(k * (1 - k/n) + z*z/4) / (n + z*z)
    return k/n, max(0, center - half), min(1, center + half)


def ratio(result, key, k, n):
    result[key + "_num"], result[key + "_den"] = int(k), int(n)
    result[key], result[key + "_lo"], result[key + "_hi"] = wilson(k, n)


def evaluate(data, n_boot=2000):
    check_ids(data)
    if not data.dx.isin(DIAGNOSES).all() or not data.final.isin(DIAGNOSES).all():
        raise ValueError("Unexpected diagnosis.")
    n = len(data)
    correct_so_far = np.ones(n, dtype=bool)
    reached = {1: np.ones(n, dtype=bool), 2: data.p1.eq(0).to_numpy()}
    reached[3] = reached[2] & data.p2.eq(1).to_numpy()
    reached[4] = reached[2] & ~reached[3]
    nodes = []
    first = np.zeros(n, dtype=int)
    for t in range(1, 5):
        eligible = data.dx.isin(ELIGIBLE[t]).to_numpy()
        y = data.dx.isin(POSITIVE[t]).to_numpy()
        pred = data[f"p{t}"].to_numpy()
        if not np.isin(pred, [0, 1]).all():
            raise ValueError("Node calls must be binary.")
        at_risk = correct_so_far & eligible
        if not np.array_equal(at_risk, eligible & reached[t]):
            raise ValueError("Inconsistent branch membership.")
        failed = at_risk & (pred != y)
        first[failed] = t
        correct_so_far[failed] = False
        tn, fp, fn, tp = confusion_matrix(y[eligible], pred[eligible], labels=[0, 1]).ravel()
        yp = y[eligible]
        sp = data.loc[eligible, f"s{t}"].to_numpy()
        row = dict(task=t, eligible=int(eligible.sum()), reached=int(reached[t].sum()),
                   correct_before=int(at_risk.sum()), first_error=int(failed.sum()))
        if len(np.unique(yp)) == 2:
            row["auc"] = roc_auc_score(yp, sp)
            row["auc_lo"], row["auc_hi"] = auc_interval(yp, sp, n_boot)
        for k, num, den in [
            ("sensitivity", tp, tp+fn), ("specificity", tn, tn+fp),
            ("accuracy", tp+tn, tp+fp+tn+fn), ("ppv", tp, tp+fp), ("npv", tn, tn+fn),
        ]:
            ratio(row, k, num, den)
        nodes.append(row)

    path_label = np.select(
        [data.p1 == 1, (data.p2 == 1) & (data.p3 == 1), data.p2 == 1, data.p4 == 1],
        DIAGNOSES[:4], default="SPN",
    )
    if not np.array_equal(path_label, data.final) or not np.array_equal(first == 0, data.dx == data.final):
        raise ValueError("Final class does not match the four node calls.")
    cm = confusion_matrix(data.dx, data.final, labels=DIAGNOSES)
    row = {"patients": n}
    ratio(row, "accuracy", cm.trace(), n)
    per_class = []
    for i, name in enumerate(DIAGNOSES):
        stats = dict(diagnosis=name)
        ratio(stats, "sensitivity", cm[i, i], cm[i].sum())
        ratio(stats, "ppv", cm[i, i], cm[:, i].sum())
        per_class.append(stats)
    row["mean_sensitivity"] = np.mean([p["sensitivity"] for p in per_class])
    matrix = pd.DataFrame(cm, columns=DIAGNOSES, index=DIAGNOSES)
    matrix.index.name = "reference"
    error_table = pd.crosstab(data.dx, first).reindex(index=DIAGNOSES, columns=range(5), fill_value=0)
    error_table.columns = ["correct", "first1", "first2", "first3", "first4"]
    true_mucinous = data.dx.isin(ELIGIBLE[3]).to_numpy()
    mcn = data.dx.eq("MCN").to_numpy()
    calls = data.p3.eq(0).to_numpy()
    ppv = []
    for population, subset, predicted in [
        ("isolated", true_mucinous, calls),
        ("eligible_and_reached", true_mucinous & reached[3], calls),
        ("full_path", np.ones(n, dtype=bool), data.final.eq("MCN").to_numpy()),
    ]:
        summary = dict(population=population, n=int(subset.sum()))
        ratio(summary, "ppv", (subset & predicted & mcn).sum(), (subset & predicted).sum())
        ppv.append(summary)
    return {"tasks": pd.DataFrame(nodes), "overview": pd.DataFrame([row]),
            "class_metrics": pd.DataFrame(per_class), "confusion": matrix.reset_index(),
            "first_errors": error_table.reset_index(), "mcn": pd.DataFrame(ppv)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("predictions")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ref = read_csv(args.reference)[["case_id", "cohort", "dx"]]
    pred = read_csv(args.predictions)
    for frame in [ref, pred]:
        check_ids(frame)
    if not pred.purpose.eq("scoring").all() or set(ref.case_id) != set(pred.case_id):
        raise ValueError("Give matching reference and scoring-panel predictions.")
    if not ref.cohort.isin(["train", "val", "test1", "test2"]).all():
        raise ValueError("Unexpected cohort.")
    data = ref.merge(pred, on="case_id", validate="one_to_one")
    groups = dict(tuple(data.groupby("cohort", sort=False)))
    if {"test1", "test2"}.issubset(groups):
        groups["external"] = data.loc[data.cohort.isin(["test1", "test2"])]
    args.output.mkdir(parents=True, exist_ok=False)
    for cohort, subset in groups.items():
        for name, table in evaluate(subset).items():
            table.to_csv(args.output / f"{cohort}_{name}.csv", index=False)


if __name__ == "__main__":
    main()
