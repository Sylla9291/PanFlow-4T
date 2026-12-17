"""Gray-level controls and geometric measurements on registered CT habitat maps."""

import numpy as np
import SimpleITK as sitk
from radiomics import cMatrices, cShape, imageoperations as op
from scipy import ndimage as ndi


def remap(src, dst, details=False):
    nx, ny, nz = dst.GetSize()
    yy, zz = np.meshgrid(np.arange(ny), np.arange(nz))

    def endpoints(x):
        return np.array([src.TransformPhysicalPointToContinuousIndex(dst.TransformIndexToPhysicalPoint((x, y, z))) for z in range(nz) for y in range(ny)]).reshape(nz, ny, 3).transpose(2, 0, 1)
    start = endpoints(0)
    step = endpoints(nx) - start
    alpha = np.arange(nx, dtype=np.float64) / nx
    ids = []
    valid = True
    near = False
    for i, n in enumerate(src.GetSize()):
        v = start[i, :, :, None] + step[i, :, :, None] * alpha
        near = near | (np.abs(v - np.floor(v) - 0.5) < 1e-08)
        j = np.floor(v + 0.5).astype(np.int32)
        valid = valid & ((j >= 0) & (j < n))
        ids.append(np.clip(j, 0, n - 1))
    out = sitk.GetArrayViewFromImage(src)[tuple(ids[::-1])].copy()
    out[~valid] = 0
    prev = sitk.GetArrayViewFromImage(dst)
    changed = int((prev != out).sum())
    if np.any((prev != out) & ~near):
        raise ValueError('mask changed away from a tie')
    res = sitk.GetImageFromArray(out)
    res.CopyInformation(dst)
    return (res, dict(near_tie=bool(near.any()), changed=changed))


def mesh(m, sp):
    if not m.any():
        return (np.nan, np.nan, np.nan)
    crop = ndi.find_objects(m.astype('u1'))[0]
    a, v, _ = cShape.calculate_coefficients(np.pad(m[crop], 1), np.array(sp, dtype=float))
    return (36 * np.pi * v * v / a ** 3, v, a)


def conn(m, k):
    lab, n = ndi.label(m, ndi.generate_binary_structure(3, k))
    sz = np.bincount(lab.ravel())[1:]
    return (lab, sz)


def faces(z, sp):
    z = np.pad(z, 1)
    out = np.zeros(5)
    tot = 0
    for i, s in enumerate(sp):
        a = np.moveaxis(z, i, 0)
        u = a[:-1]
        v = a[1:]
        unit = np.prod(sp) / s
        tot += np.count_nonzero((u == 0) != (v == 0)) * unit
        for x, y in ((u, v), (v, u)):
            out += np.bincount(y[(x == 1) & (y != 1)], minlength=5) * unit
    return (out, tot)


def grid(lab):
    roi = lab == 1
    _, ref = op.resampleImage(roi, roi, resampledPixelSpacing=[1, 1, 1], interpolator=sitk.sitkNearestNeighbor, padDistance=5, label=1)

    def sample(dst):
        native = sitk.Resample(lab, dst, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        return sitk.GetArrayFromImage(remap(lab, native)[0])
    core = sample(ref)
    stat = sitk.LabelShapeStatisticsImageFilter()
    stat.Execute(lab > 0)
    bb = np.array(stat.GetBoundingBox(1))
    sp = np.array(ref.GetSpacing())
    ratio = np.array(lab.GetSpacing()) / sp
    v0 = np.array(ref.TransformPhysicalPointToContinuousIndex(lab.TransformIndexToPhysicalPoint(bb[:3].tolist())))
    lo = np.minimum(0, np.floor(v0 - ratio - 2).astype(int))
    hi = np.maximum(ref.GetSize(), np.ceil(v0 + bb[3:] * ratio + 2).astype(int))
    dst = sitk.Image((hi - lo).tolist(), sitk.sitkUInt8)
    dst.SetSpacing(sp.tolist())
    dst.SetDirection(ref.GetDirection())
    dst.SetOrigin(ref.TransformIndexToPhysicalPoint(lo.tolist()))
    z = sample(dst)
    sl = tuple((slice(int(-i), int(-i) + n) for i, n in zip(lo[::-1], core.shape)))
    changed = int(np.count_nonzero(z[sl] != core))
    z[sl] = core
    assert (z == 1).sum() == (core == 1).sum()
    return (z[ndi.find_objects((z > 0).astype('u1'))[0]], sp[::-1], changed)


def area(z, sp):
    return sum((np.count_nonzero((a == 1) & (b == 3) | (a == 3) & (b == 1)) * np.prod(sp) / sp[k] for k in range(3) for u in [np.moveaxis(z, k, 0)] for a, b in [(u[1:], u[:-1])]))


def ref(a, m):
    P, angles = cMatrices.calculate_glrlm(a, m, int(a.max()), int(max(a.shape)), False, 0)
    runs = P[0].sum(0)
    n = runs.sum(0)
    ok = n > 0
    val = np.mean((runs[:, ok] / np.arange(1, len(runs) + 1)[:, None] ** 2).sum(0) / n[ok])
    return (val, angles[ok])


def spline(x, k, derivative=False):
    x = np.atleast_1d(x)
    a, b, c, e = k
    u = lambda t: 3 * np.maximum(x - t, 0) ** 2 if derivative else np.maximum(x - t, 0) ** 3
    return np.column_stack([np.ones_like(x) if derivative else x] + [(u(t) - u(c) * (e - t) / (e - c) + u(e) * (c - t) / (e - c)) / (e - a) ** 2 for t in (a, b)])


def sre_controls(bins, mask, row, habitat, draws=100):
    """Provide filtered, discretized intensities and a Boolean ROI on the same grid."""
    bins = np.asarray(bins, np.int32)
    mask = np.asarray(mask, bool)
    if bins.shape != mask.shape or bins.ndim != 3 or not mask.any() or bins[mask].min() < 1:
        raise ValueError("Use a nonempty 3D mask and positive integer gray levels.")
    bins = np.where(mask, bins, 0).astype(np.int32)
    observed, angles = ref(bins, mask)
    uniform, _ = ref(mask.astype(np.int32), mask)
    if not len(angles):
        raise ValueError("No valid run-length directions.")
    rng = np.random.default_rng([20261205, int(row), int(habitat)])
    values = bins[mask]
    scratch = np.zeros_like(bins)
    shuffled = []
    for _ in range(draws):
        scratch[mask] = rng.permutation(values)
        shuffled.append(ref(scratch, mask)[0])
    return dict(observed=observed, fixed=uniform, shuffled=np.mean(shuffled))


def habitat_geometry(labels):
    """Pass the native intratumoral SimpleITK label map with correct physical metadata."""
    native = sitk.GetArrayFromImage(labels)
    if not np.isin(native, [0, 1, 2, 3, 4]).all() or (native == 1).sum() < 10:
        raise ValueError("Need four-habitat labels and at least ten h1 voxels.")
    z, spacing, _ = grid(labels)
    h1 = z == 1
    compactness, _, _ = mesh(h1, spacing)
    exposed, _ = faces(z, spacing)
    volume = h1.sum() * np.prod(spacing)
    reference_area = (36 * np.pi * volume**2)**(1/3)
    features = dict(h1_compact=compactness, h1_frac=(native == 1).sum() / (native > 0).sum(),
                    internal_frac=exposed[2:].sum() / exposed.sum(),
                    total_contact=area(z, spacing) / reference_area)
    for k, neighbors in [(3, 26), (1, 6)]:
        largest = np.zeros_like(z)
        for h in [1, 3]:
            regions, sizes = conn(z == h, k)
            if len(sizes):
                largest[regions == sizes.argmax()+1] = h
            if h == 1 and neighbors == 26:
                features["largest_frac"] = sizes.max() / sizes.sum()
        features[f"largest_contact_{neighbors}"] = area(largest, spacing) / reference_area
    return features


def short_run_models(data):
    """A paired comparison on cases with both SRE measurements in all conditions."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    columns = [f"h{h}_{condition}" for h in (1, 3) for condition in ("obs", "fix", "perm")]
    d = data.dropna(subset=columns).copy()
    train = d.cohort.eq("train")
    y = d.dx.eq("PDAC").astype(int)
    rows = []
    for condition in ("obs", "fix", "perm"):
        x = d[[f"h1_{condition}", f"h3_{condition}"]]
        scaled = StandardScaler().fit(x[train]).transform(x)
        model = LogisticRegression(C=1, solver="lbfgs", tol=1e-10, max_iter=3000)
        model.fit(scaled[train], y[train])
        scores = model.decision_function(scaled)
        for cohort in d.cohort.unique():
            use = d.cohort.eq(cohort)
            rows.append(dict(condition=condition, cohort=cohort, n=int(use.sum()),
                             auc=roc_auc_score(y[use], scores[use])))
    return pd.DataFrame(rows)


def compactness_models(data):
    """Evaluate the linear, spline and nested morphologic models from Table S14."""
    import pandas as pd
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score

    d = data.loc[data.dx.isin(["IPMN", "MCN", "SCN", "SPN"])].dropna(
        subset=["h1_compact", "h1_frac", "largest_frac", "internal_frac"])
    y = d.dx.isin(["IPMN", "MCN"]).astype(float)
    train = d.cohort.eq("train")
    x = d.h1_compact.to_numpy()
    knots = np.quantile(x[train], [0.05, 0.35, 0.65, 0.95])
    if len(np.unique(knots)) != 4:
        raise ValueError("Need four distinct training knots.")
    basis = spline(x, knots)
    matrix = np.column_stack([np.ones(len(x)), basis, d.h1_frac, d.largest_frac, d.internal_frac])
    rows = []
    for name, count in zip(("M1", "M2", "M3", "M4"), (2, 4, 5, 7)):
        features = matrix[:, :count]
        fit = sm.GLM(y[train], features[train], family=sm.families.Binomial()).fit(
            maxiter=150, tol=1e-11)
        if not fit.converged:
            raise ValueError("Binomial model failed to converge.")
        scores = fit.predict(features)
        for cohort in d.cohort.unique():
            use = d.cohort.eq(cohort)
            rows.append(dict(model=name, cohort=cohort, n=int(use.sum()),
                             auc=roc_auc_score(y[use], scores[use])))
    return pd.DataFrame(rows)
