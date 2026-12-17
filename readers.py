"""Randomized reader study. Each row is a reading of one case by one reader."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from panflow import DIAGNOSES

FIELDS = ["case_id", "cohort", "dx", "model", "reader", "experience",
          "pair", "assisted", "initial", "final", "initial_workup", "final_workup"]


def validate(df):
    d = df[FIELDS].copy()
    if d.empty or d.isna().any().any() or d.duplicated(["case_id", "reader"]).any():
        raise ValueError("Missing values or repeated reader-case assignments.")
    for column in ("dx", "model", "initial", "final"):
        if not d[column].isin(DIAGNOSES).all():
            raise ValueError(f"Unknown diagnosis in {column}.")
    for column in ("assisted", "initial_workup", "final_workup"):
        if not d[column].isin([0, 1]).all():
            raise ValueError(f"{column} must be coded 0 or 1.")
    patients = d.groupby("case_id")
    if not patients.size().eq(4).all() or not patients.assisted.sum().eq(2).all():
        raise ValueError("Each case must have two readings per arm.")
    if not patients[["dx", "model", "cohort"]].nunique().eq(1).all().all():
        raise ValueError("Reference, model call and cohort must be constant by patient.")
    if not d.groupby("reader").experience.nunique().eq(1).all():
        raise ValueError("A reader must belong to one experience group.")
    if not d.groupby(["case_id", "experience"]).size().eq(2).all():
        raise ValueError("Each case must have two readers in each of two experience groups.")
    pairs = d.groupby("pair")
    valid = (pairs.size().eq(4).all() and pairs.experience.nunique().eq(1).all()
             and pairs.case_id.nunique().eq(2).all() and pairs.reader.nunique().eq(2).all())
    for level in ("case_id", "reader"):
        g = d.groupby(["pair", level])
        valid &= g.size().eq(2).all() and g.assisted.sum().eq(1).all()
    if not valid:
        raise ValueError("Each randomization pair must cross two cases and two readers.")
    return d.sort_values(["case_id", "assisted", "reader"]).reset_index(drop=True)


def randomization_test(d, correct, n_random=100000, seed=120703):
    """Reverse all four assignments in a pair together, retaining paired dependence."""
    signed = np.where(d.assisted == 1, 1, -1) * correct
    vec = pd.Series(signed).groupby(d.pair).sum().to_numpy()
    observed = abs(vec.sum())
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, n_random, 1000):
        size = min(n_random - start, 1000)
        signs = 2 * rng.integers(0, 2, (size, len(vec)), dtype=np.int16) - 1
        hits += np.count_nonzero(abs(signs @ vec) >= observed)
    return (hits + 1) / (n_random + 1)


def weights(cases, n_boot=5000, seed=120702):
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, len(cases)))
    for ix in cases.groupby(["cohort", "dx"]).groups.values():
        n = len(ix)
        w[:, ix] = rng.multinomial(n, np.ones(n) / n, n_boot)
    return w


def analyze(frame, n_boot=5000, n_random=100000):
    d = validate(frame)
    cases = d.drop_duplicates("case_id").reset_index(drop=True)
    w = weights(cases, n_boot)
    g = d.assisted.eq(1).to_numpy()
    dx, model, initial, final = [d[c].to_numpy() for c in ("dx", "model", "initial", "final")]
    first, last, right = initial == dx, final == dx, model == dx
    pdac = dx == "PDAC"
    muc = np.isin(dx, ["IPMN", "MCN"])
    other = np.isin(dx, ["SCN", "SPN"])
    u, v = d.initial_workup.to_numpy(bool), d.final_workup.to_numpy(bool)
    all_rows = np.ones(len(d), bool)
    rows = []

    def report(name, event, eligible=all_rows):
        row = {"measure": name}
        for label, group in [("unaided", ~g), ("assisted", g)]:
            den = (eligible & group).reshape(-1, 4).sum(1)
            num = (event & eligible & group).reshape(-1, 4).sum(1)
            row[label + "_n"] = num.sum()
            row[label + "_N"] = den.sum()
            row[label + "_pct"] = 100 * num.sum() / den.sum() if den.sum() else np.nan
            total = w @ den
            boot = np.divide(100 * (w @ num), total,
                             out=np.full(n_boot, np.nan), where=total > 0)
            if label == "unaided":
                baseline = boot
        diff = boot - baseline
        row["pp"] = row["assisted_pct"] - row["unaided_pct"]
        row["valid_draws"] = int(np.isfinite(diff).sum())
        if row["valid_draws"]:
            row["lo_pp"], row["hi_pp"] = np.nanpercentile(diff, [2.5, 97.5])
        rows.append(row)

    with threadpool_limits(1):
        report("final accuracy", last)
        rows[0]["randomization_p"] = randomization_test(d, last, n_random)
        report("initial accuracy", first)
        report("non-PDAC accuracy", last, ~pdac)
        report("PDAC false positive", final == "PDAC", ~pdac)
        report("mucinous branch", (muc & np.isin(final, ["IPMN", "MCN"])) |
               (other & np.isin(final, ["SCN", "SPN"])), ~pdac)
        report("IPMN and MCN accuracy", last, muc)
        report("SCN and SPN accuracy", last, other)
        report("MCN PPV", dx == "MCN", final == "MCN")
        for name in DIAGNOSES:
            report(name + " sensitivity", last, dx == name)
        report("final accuracy when model correct", last, right)
        report("final accuracy when model incorrect", last, ~right)
        report("PDAC sensitivity when model correct", last, right & pdac)
        report("PDAC sensitivity when model missed PDAC", last, ~right & pdac)
        report("corrections among all readings", ~first & last)
        report("new errors among all readings", first & ~last)
        report("corrections among initial errors", last, ~first)
        report("new errors among initially correct", ~last, first)
        report("correction when model correct", last, ~first & right)
        report("change to incorrect model prediction", final == model, first & ~right)
        report("model agreement among new errors", final == model, first & ~last)
        for same, label in [(True, "agree"), (False, "disagree")]:
            mask = (initial == model) == same
            report(label + " / correct final", last, mask)
            report(label + " / correction", last, mask & ~first)
            report(label + " / new error", ~last, mask & first)
        for label, group in [("PDAC", pdac), ("non-PDAC", ~pdac)]:
            report(label + " / initial workup", u, group)
            report(label + " / final workup", v, group)
            report(label + " / new workup", v, group & ~u)
            report(label + " / withdrawn workup", ~v, group & u)
        for field in ("cohort", "experience", "reader"):
            for level in sorted(d[field].unique()):
                group = d[field].eq(level).to_numpy()
                report(f"{field} {level} / initial", first, group)
                report(f"{field} {level} / final", last, group)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("readings", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = pd.read_csv(args.readings, dtype={"case_id": str})
    analyze(data).to_csv(args.output, index=False, mode="x")
