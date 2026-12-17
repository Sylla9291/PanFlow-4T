"""Global and individual attributions and validation-cohort permutation importance."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from panflow import ELIGIBLE, POSITIVE, check_ids, read_csv, score, transform


def contributions(task, model, train, case=None, draws=128):
    """Return a vector of baseline outputs and the contribution matrix."""
    x = train if case is None else np.asarray(case, float).reshape(1, -1)
    n, d = x.shape
    if task == 1:
        center = train.mean(axis=0)
        baseline = np.repeat(model.decision_function(center[None, :]), n)
        values = (x - center) * model.coef_[0]
        target = model.decision_function(x)
    elif task == 2:
        import shap

        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        values = explainer.shap_values(x)[:, :, 1]
        baseline = np.repeat(explainer.expected_value[1], n)
        target = score(model, task, x)
    else:
        target = score(model, task, x)
        rng = np.random.default_rng(170 + task if case is None else 42)
        values = np.zeros_like(x, dtype=float)
        baseline = np.zeros(n)
        if case is not None:
            backgrounds = train[rng.integers(len(train), size=draws)]
        for i in range(draws):
            if case is None:
                background = train[rng.permutation(n)]
                order = rng.permuted(np.tile(np.arange(d), (n, 1)), axis=1)
            else:
                background = backgrounds[i:i+1]
                order = rng.permutation(d)[None, :]
            baseline += score(model, task, background) / draws
            for sequence in (order, order[:, ::-1]):
                ranks = np.argsort(sequence, axis=1)
                path = np.where(ranks[:, None, :] < np.arange(d+1)[None, :, None],
                                x[:, None, :], background[:, None, :])
                outputs = score(model, task, path.reshape(-1, d)).reshape(n, d+1)
                increments = np.diff(outputs, axis=1)
                values += np.take_along_axis(increments, ranks, axis=1) / (2 * draws)
    np.testing.assert_allclose(baseline + values.sum(1), target, atol=1e-8, rtol=0)
    return baseline, values


def permutation_auc(task, model, x, y, repeats=200):
    rng = np.random.default_rng(710 + task)
    y = np.asarray(y, bool)
    p = int(y.sum())
    if not 0 < p < len(y):
        raise ValueError("Validation subset needs both classes.")
    reference = roc_auc_score(y, score(model, task, x))
    out = []
    for column in range(x.shape[1]):
        batch = np.tile(x, (repeats, 1, 1))
        batch[:, :, column] = rng.permuted(batch[:, :, column], axis=1)
        s = score(model, task, batch.reshape(-1, x.shape[1])).reshape(repeats, -1)
        r = rankdata(s, axis=1)
        auc = (r[:, y].sum(1) - p*(p+1)/2) / (p*(len(y)-p))
        drop = reference - auc
        out.append((drop.mean(), *np.quantile(drop, [0.025, 0.975])))
    return np.array(out)


def importance(frame, bundle):
    """Return the validation AUC drops or the mean absolute training contributions."""
    check_ids(frame)
    purpose = bundle["purpose"]
    if purpose not in ("scoring", "attribution"):
        raise ValueError("Select the model bundle for the analysis.")
    with threadpool_limits(1):
        for task, node in bundle["nodes"].items():
            eligible = frame.loc[frame.dx.isin(ELIGIBLE[task])]
            estimator = node["estimator"]
            if purpose == "scoring":
                va = eligible.loc[eligible.cohort == "val"]
                y = va.dx.isin(POSITIVE[task]).to_numpy()
                stats = permutation_auc(task, estimator, transform(va, node), y)
                table = pd.DataFrame(stats, columns=["auc_drop", "p025", "p975"])
                key = "auc_drop"
            else:
                tr = eligible.loc[eligible.cohort == "train"]
                _, terms = contributions(task, estimator, transform(tr, node))
                key = "mean_abs_shap"
                table = pd.DataFrame({key: np.abs(terms).mean(0)})
            table.insert(0, "feature", node["features"])
            table.insert(0, "task", task)
            table["purpose"] = purpose
            yield table.sort_values(key, ascending=False, kind="stable")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input")
    cli.add_argument("bundle", help="Trusted local bundle fitted with the same training data.")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = pd.concat(list(importance(read_csv(args.input), joblib.load(args.bundle))))
    result.to_csv(args.output, index=False, mode="x")
