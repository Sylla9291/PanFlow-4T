"""Paired tissue and fluid correlations and the independent cyst fluid comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PANEL = ("CA9 VEGFA KDR PECAM1 VWF EMCN COL4A1 COL4A2 LAMA4 COL1A1 FN1 "
         "FOXL2 STAR CYP11A1 INHA PGR MUC5AC MUC6 TFF1 TFF2").split()


def bh_full(values):
    p = np.asarray(values, float)
    adjusted = stats.false_discovery_control(np.where(np.isfinite(p), p, 1.0))
    return np.where(np.isfinite(p), adjusted, np.nan)


def exact_rank_sum(a, b):
    """Doubled smaller tail of the conditional distribution, retaining ties."""
    ranks = np.rint(2 * stats.rankdata(np.r_[a, b])).astype(int)
    k = len(a)
    target = ranks[:k].sum()
    if len(ranks) > 60:
        raise ValueError("Exact routine is intended for the small cyst fluid series.")
    counts = np.zeros((k + 1, ranks.sum() + 1), np.int64)
    counts[0, 0] = 1
    for r in ranks:
        counts[1:, r:] += counts[:-1, :-r].copy()
    mass = counts[k]
    return min(1.0, 2 * min(mass[:target+1].sum(), mass[target:].sum()) / mass.sum())


def normalized_ranks(z):
    ranked = stats.rankdata(z, axis=1)
    ranked -= ranked.mean(axis=1, keepdims=True)
    length = np.linalg.norm(ranked, axis=1, keepdims=True)
    return np.divide(ranked, length, out=np.full_like(ranked, np.nan), where=length > 0)


def compare(fluid, pairs, seed=20261205):
    """Positive fluid abundances on the linear scale and matched log2 measurements."""
    rng = np.random.default_rng(seed)
    rows = []
    if not fluid.diagnosis.isin(["LG IPMN", "HG IPMN", "IPMN", "SCN"]).all():
        raise ValueError("This analysis compares IPMN and SCN only.")
    for source, frame in fluid.groupby("source"):
        subsets = [("all", frame)]
        if "sex" in frame:
            subsets.append(("female", frame.loc[frame.sex == "female"]))
        for subset, data in subsets:
            ipmn = data.diagnosis.ne("SCN")
            for gene in PANEL:
                values = data.get(gene, pd.Series(np.nan, index=data.index))
                if (values.dropna() <= 0).any() or np.isinf(values).any():
                    raise ValueError("Use missing entries for unquantified protein values.")
                a, b = (np.log2(values[v].dropna().to_numpy(float)) for v in (ipmn, ~ipmn))
                row = dict(source=source, subset=subset, gene=gene, nI=len(a), NI=ipmn.sum(),
                           nS=len(b), NS=(~ipmn).sum(), p=np.nan, p_detect=np.nan)
                if gene in data:
                    row["p_detect"] = stats.fisher_exact([
                        [len(a), ipmn.sum() - len(a)], [len(b), (~ipmn).sum() - len(b)]
                    ]).pvalue
                if len(a) >= max(3, np.ceil(0.6 * ipmn.sum())) and len(b) >= 6:
                    row.update(diff=np.median(a) - np.median(b), p=exact_rank_sum(a, b))
                    delta = (np.median(rng.choice(a, (10000, len(a))), axis=1)
                             - np.median(rng.choice(b, (10000, len(b))), axis=1))
                    row["lo"], row["hi"] = np.quantile(delta, [0.025, 0.975])
                rows.append(row)
    fluid_results = pd.DataFrame(rows)
    for key in ["p", "p_detect"]:
        fluid_results["q_" + key] = fluid_results.groupby(
            ["source", "subset"])[key].transform(bh_full)

    correlations = []
    for gene in PANEL:
        row = dict(gene=gene, n=0, p=np.nan)
        columns = [gene + suffix for suffix in ("_tissue_log2", "_fluid_log2")]
        if all(col in pairs for col in columns):
            values = pairs[columns].dropna().to_numpy(float)
            row["n"] = len(values)
            if len(values) >= 8 and np.all(np.ptp(values, axis=0) > 0):
                a, b = values.T
                rho = stats.spearmanr(a, b).statistic
                draw = rng.integers(len(a), size=(10000, len(a)))
                boot = (normalized_ranks(a[draw]) * normalized_ranks(b[draw])).sum(1)
                order = np.argsort(rng.random((50000, len(a))), axis=1)
                null = (normalized_ranks(a[None, :]) * normalized_ranks(b[order])).sum(1)
                row["rho"] = rho
                row["lo"], row["hi"] = np.nanquantile(boot, [0.025, 0.975])
                row["p"] = (1 + (abs(null) >= abs(rho) - 1e-12).sum()) / (len(null) + 1)
        correlations.append(row)
    paired_results = pd.DataFrame(correlations)
    paired_results["q"] = bh_full(paired_results.p)
    return fluid_results, paired_results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("independent")
    cli.add_argument("matched")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    fluid, paired = compare(pd.read_csv(args.independent), pd.read_csv(args.matched))
    args.output.mkdir(parents=True, exist_ok=False)
    fluid.to_csv(args.output / "fluid.csv", index=False)
    paired.to_csv(args.output / "paired.csv", index=False)
