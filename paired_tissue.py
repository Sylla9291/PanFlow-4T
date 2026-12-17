"""Rank-based analyses of paired CT texture and tissue measurements."""

import argparse
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, rankdata
from threadpoolctl import threadpool_limits


def paired(data, B=20000, M=99999, seed=20261205):
    """Rerank resampled patients. Permute residuals within each adjustment model."""
    r = data.copy()
    n = len(r)
    if n < 8 or B < 500 or B % 500 or M < 1:
        raise ValueError("Require at least 8 patients, B a positive multiple of 500 and M >= 1.")
    if "id" in r and (r.id.isna().any() or r.id.duplicated().any()):
        raise ValueError("Expected a single complete record per patient.")
    proteins = ["LUM", "DCN", "COL1A1", "COL1A2", "COL3A1"]
    if not np.isfinite(r[proteins]).all().all():
        raise ValueError("Missing or nonfinite protein value.")
    r["LD"] = r[proteins[:2]].mean(axis=1)
    r["COL"] = r[proteins[2:]].mean(axis=1)
    r["five"] = r[proteins].mean(axis=1)
    r["diff"] = r.LD - r.COL
    r["hist"] = r["perm"] - r["fix"]
    r["space"] = r.obs - r["perm"]
    g = np.random.default_rng(seed)
    base=['LD','COL','five']
    extra=['LUM','DCN','diff','stroma','rna']
    allp=base+extra
    im=['obs','fix','hist','space','hu_mean','hu_variance','lll_mean','lll_variance']
    shape=['h3_fraction','h3_surface_volume_ratio']
    design={
    'raw':([],im+['perm']),
    'shape':(shape,im+['perm']),
    'fixed':(['fix'],['obs','hist','space','hu_mean','hu_variance','lll_mean','lll_variance']),
    'shape_fixed':(shape+['fix'],['obs','hist','space','hu_mean','hu_variance','lll_mean','lll_variance']),
    'shape_HUmean':(shape+['hu_mean'],['hu_variance','obs']),
    'shape_LLLmean':(shape+['lll_mean'],['lll_variance','obs']),
    'shape_LLL':(shape+['lll_variance'],['obs']),
    'shape_HUvar':(shape+['hu_variance'],['obs']),
    'fixed_LLL':(['fix','lll_variance'],['obs']),
    'shape_fixed_LLL':(shape+['fix','lll_variance'],['obs']),
    'shape_fixed_HUmean':(shape+['fix','hu_mean'],['hu_variance','obs']),
    'shape_fixed_LLLmean':(shape+['fix','lll_mean'],['lll_variance','obs']),
    'shape_acquisition':(shape+['v_thickness','phase_strict'],im),
    'shape_fixed_acquisition':(shape+['fix','v_thickness','phase_strict'],['obs']),
    'shape_collagen':(shape+['COL'],['obs']),
    }
    core={('shape',x) for x in im}|{('fixed','obs'),('shape_fixed','obs'),('shape_HUmean','hu_variance'),('shape_LLLmean','lll_variance')}
    keys=[(a,x,y) for a,(z,xx) in design.items() for x in xx for y in (allp if a!='shape_collagen' else ['LD'])]
    A=sorted(set([i for _,x,y in keys for i in (x,y)]+[i for z,_ in design.values() for i in z]))
    def ix(names):return [A.index(n) for n in names]
    def residual(t,z):
     v=t-t.mean(1,keepdims=True)
     if z:
      u=v[:,:,ix(z)]
      v-=u@(np.linalg.pinv(u)@v)
     return v
    def scale(v):
     n=np.sqrt(np.sum(v*v,axis=1,keepdims=True))
     return np.divide(v,n,out=np.full_like(v,np.nan),where=(n>1e-10))
    def stats(ind):
     t=rankdata(r[A].values[ind],axis=1)
     z=[]
     for a,(cov,xx) in design.items():
      v=scale(residual(t,cov))
      out=v[:,:,ix(xx)].transpose(0,2,1)@v[:,:,ix(allp if a!='shape_collagen' else ['LD'])]
      z.append(out.reshape(len(ind),-1))
     return np.concatenate(z,axis=1)

    if len(keys) != 425 or not np.isfinite(r[A].values).all():
        raise ValueError("Complete numeric measurements are required for the joint test family.")
    o=stats(np.arange(n)[None,:])[0]
    loo=stats(np.array([np.delete(np.arange(n),i) for i in range(n)]))
    boot=np.concatenate([stats(g.integers(n,size=(500,n))) for _ in range(B//500)])
    assert np.isfinite(o).all() and np.isfinite(loo).all() and np.isfinite(boot).all()
    t=rankdata(r[A].values,axis=0)
    # Freedman-Lane on ranked tissue measures. Since imaging residuals are orthogonal
    # to nuisance columns, the reduced fit cancels in both numerator and denominator.
    perm=np.argsort(g.random((M,n)),axis=1)
    ps=[]
    for a,(cov,xx) in design.items():
     yy=allp if a!='shape_collagen' else ['LD']
     z=np.column_stack([np.ones(n),t[:,ix(cov)]])
     Q=np.linalg.qr(z)[0]
     v=scale(residual(t[None,:,:],cov))[0]
     X=v[:,ix(xx)];Y=v[:,ix(yy)]
     ref=abs(X.T@Y)
     count=np.zeros(ref.shape,int)
     for j in range(0,M,2500):
      y=Y[perm[j:j+2500]]
      den=np.sqrt(np.maximum(1-np.sum((Q.T@y)**2,axis=1),1e-20))
      count+=(abs(X.T@y)/den[:,None,:]>=ref-1e-12).sum(axis=0)
     ps.extend(((count+1)/(M+1)).ravel())

    results = pd.DataFrame(keys, columns=["adjust", "image", "protein"])
    results["covariates"] = ["+".join(design[a][0]) for a, _, _ in keys]
    results["n"] = n
    results["rho"] = o
    results["lo"], results["hi"] = np.quantile(boot, [0.025, 0.975], axis=0)
    results["loo_min"] = loo.min(axis=0)
    results["loo_max"] = loo.max(axis=0)
    results["p"] = ps
    results["q_all"] = false_discovery_control(ps)
    selected = [(a, x) in core and y in base for a, x, y in keys]
    results.loc[selected, "q36"] = false_discovery_control(results.loc[selected, "p"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements")
    parser.add_argument("output")
    args = parser.parse_args()
    with threadpool_limits(1):
        paired(pd.read_csv(args.measurements, float_precision="round_trip")).to_csv(
            args.output, index=False, mode="x"
        )
