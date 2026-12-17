"""Regional comparison and within-stroma autocorrelation of LUM and DCN."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from scipy import sparse as sp, stats
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits


B = 4999
SEED = 20261205
LD = ["LUM", "DCN"]
COL = ["COL1A1", "COL1A2", "COL3A1"]
FIB = ["PDGFRA", "FAP", "PDPN", "C1S", "C1R", "COL6A1", "COL6A2"]
HOUSE = ["ACTB", "PPIB", "TBP"]
GENES = LD + COL + FIB + HOUSE
KEY = ["cohort", "patient", "slide"]


def seed(*s):
    return np.random.default_rng(np.frombuffer(hashlib.sha256('|'.join(map(str, [SEED, *s])).encode()).digest()[:16], dtype='<u4'))


def iqr(x):
    return np.diff(np.percentile(x, [25, 75]))[0] if len(x) else np.nan


def bh(x):
    a = np.asarray(x, dtype=float)
    return stats.false_discovery_control(np.nan_to_num(a, nan=1.0), method='bh') * np.where(np.isfinite(a), 1.0, np.nan)


def graph(d):
    u = d[['row', 'col']].to_numpy(int)
    look = {tuple(a): i for i, a in enumerate(u)}
    assert len(look) == len(u)
    links = [(i, look[r + dr, c + dc]) for i, (r, c) in enumerate(u) for dr, dc in ((0, 2), (1, 1), (1, -1)) if (r + dr, c + dc) in look]
    a, b = np.asarray(links, dtype=int).reshape(-1, 2).T
    if len(a):
        xy = d[['x_um', 'y_um']].to_numpy()
        dist = np.linalg.norm(xy[a] - xy[b], axis=1)
        assert np.all((dist > 85) & (dist < 115)), [dist.min(), dist.max()]
    w = sp.csr_matrix((np.ones(len(a)), (a, b)), shape=(len(d), len(d)))
    return w + w.T


def keep(d):
    w = graph(d)
    return d.iloc[np.diff(w.indptr) > 0].copy()


def fitbasis(d, cols, components=False):
    x = d[cols].to_numpy(float)
    if x.size:
        x = x - x.mean(0)
        x = x / np.where(x.std(0) > 0, x.std(0), 1)
    if components:
        n, comp = connected_components(graph(d))
        x = np.column_stack([x, np.eye(n)[comp, 1:]])
    x = np.column_stack([np.ones(len(d)), x])
    u, v, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, v > v[0] * 1e-10]


def residual(y, q):
    return y - y @ q @ q.T


def mi(z, w):
    num = np.sum(z * (w @ z.T).T, axis=-1)
    den = np.sum(z * z, axis=-1)
    return (len(w.indptr) - 1) / w.nnz * num / den


def measure(d, y, cols, rng, B=B, component=False):
    w = graph(d)
    n = len(d)
    ncomp, lab = connected_components(w)
    out = dict(n=n, edges=w.nnz // 2, components=ncomp, largest=np.bincount(lab).max() if n else 0, usable=False, moran=np.nan, p=np.nan, null_mean=np.nan, excess=np.nan)
    if n < 30 or w.nnz < 60:
        return (out, None)
    q = fitbasis(d, cols, component)
    v = d[y].to_numpy(float)
    z = residual(v, q)
    out.update(rank=q.shape[1])
    if n - q.shape[1] < 20 or np.ptp(z) < 1e-10:
        return (out, None)
    I = float(mi(z, w))
    assert np.max(np.abs(z @ q)) < 1e-07
    u, t = sp.triu(w, k=1).nonzero()
    assert abs(I - n / len(u) * np.dot(z[u], z[t]) / np.dot(z, z)) < 1e-11
    out.update(usable=True, moran=I, residual_iqr=iqr(z), sd=z.std(ddof=1), R2=1 - np.sum(z * z) / np.sum((v - v.mean()) ** 2))
    if B:
        null = np.empty(B)
        for j in range(0, B, 96):
            m = min(96, B - j)
            a = np.broadcast_to(z, (m, n))
            if component:
                sh = a.copy()
                for g in range(ncomp):
                    ix = np.where(lab == g)[0]
                    sh[:, ix] = rng.permuted(a[:, ix], axis=1)
            else:
                sh = rng.permuted(a, axis=1)
            null[j:j + m] = mi(residual(sh, q), w)
        assert np.isfinite(null).all()
        lo, hi = np.percentile(null, [2.5, 97.5])
        out.update(null_lo=lo, null_hi=hi, null_mean=null.mean(), excess=I - null.mean(), p=(1 + sum(null >= I - 1e-12)) / (B + 1))
    return (out, z)


def spatial_profile(spots, permutations=B):
    """Input one row per spot with its tissue annotation and array position."""
    if spots.duplicated(KEY + ["barcode"]).any() or spots[KEY].isna().any().any():
        raise ValueError("Expected unique spots and complete section identifiers.")
    if spots[GENES].isna().any().any() or (spots[GENES] < 0).any().any():
        raise ValueError("Expected raw counts for all marker genes.")
    estimates = []
    for key, x in spots.groupby(KEY, sort=False):
        x = x[(x.umi >= 100) & (x.n_genes >= 50)].copy()
        x["log_umi"] = np.log1p(x.umi)
        mat = np.log1p(x[GENES].div(x.umi, axis=0) * 10000)
        for name, group in [("ld", LD), ("col3", COL), ("fib", FIB), ("house", HOUSE)]:
            x[name] = mat[group].mean(axis=1)
        stroma, tumor = x[x.region == "stroma"], x[x.region == "tumor"]
        eligible = min(len(stroma), len(tumor)) >= 30
        effect = stroma.ld.median() - tumor.ld.median() if eligible else np.nan
        s = keep(stroma)
        row = dict(cohort=key[0], slide=key[2], n_stroma=len(stroma), n_tumor=len(tumor),
                   regional_difference=effect, n_connected=len(s))
        for label, col in [("ld_adj", "ld"), ("house", "house")]:
            metrics, _ = measure(s, col, ["log_umi", "fib", "col3"],
                                 seed(key[2], "main", label), B=permutations)
            row[col + "_moran"] = metrics["moran"]
            if col == "ld":
                row["p"] = metrics["p"]
        estimates.append(row)
    results = pd.DataFrame(estimates)
    results["q"] = bh(results["p"])
    return results


def paired_regions(data):
    """Summarize epithelial minus stromal log2 expression once per patient and region."""
    fields = ["region", "gene", "patient", "epithelium", "stroma"]
    if data[fields].isna().any().any():
        raise ValueError("Provide complete matched regional pairs.")
    data = data.assign(delta=data.epithelium - data.stroma)
    contrasts = data.groupby(["gene", "region", "patient"]).delta.median()
    rows = []
    for key, differences in contrasts.groupby(level=["gene", "region"]):
        nz = differences[differences != 0]
        positive = int((differences > 0).sum())
        p = stats.binomtest(positive, len(nz)).pvalue if len(nz) else 1.0
        rows.append(dict(gene=key[0], region=key[1], n=len(differences),
                         median=differences.median(), positive=positive, p=p))
    result = pd.DataFrame(rows)
    result["q"] = bh(result.p)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["spots", "pairs"])
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    method = spatial_profile if args.analysis == "spots" else paired_regions
    with threadpool_limits(1):
        method(pd.read_csv(args.input)).to_csv(args.output, mode="x", index=False)
