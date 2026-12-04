"""Phase-4 reference values: bootstrap MGA, permutation MGA, MICOM and the consistent permutation test.

Independent NumPy/SciPy implementation working on data matrices (the engine works on correlation
matrices). Random draws replicate the engine's streams (xoshiro256** + splitmix64): group g of the
bootstrap MGA uses seed + g; permutation p shuffles the pooled cases with the stream (seed, p).
PLS-MGA p values are computed by brute force over all B² pairs.

Usage: python3 -I tools/reference/phase4_reference.py <retail_loyalty.csv> <out.json>
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pls_reference import CONSTRUCTS, PATHS, Model, Xoshiro, flat_params, load_csv, pls_data, prepare, results, standardize, stream_seed  # noqa: E402
from phase2_reference import plsc_results  # noqa: E402

SEED = 7
B = 40
PERMS = 40
ALPHA = 0.05


def estimate(X, M):
    Z = standardize(X)
    W, Y, _ = pls_data(Z, M, "path")
    return Z, W, Y


def params(X, M):
    Z, W, Y = estimate(X, M)
    return flat_params(results(Z, M, W, Y))


def summary(v, o):
    sd = v.std(ddof=1)
    t = abs(o / sd)
    lo, hi = np.quantile(v, [0.025, 0.975])
    z0 = stats.norm.ppf((v < o).mean())
    blo, bhi = np.quantile(v, [stats.norm.cdf(2 * z0 + stats.norm.ppf(0.025)), stats.norm.cdf(2 * z0 + stats.norm.ppf(0.975))])
    return dict(original=o, mean=v.mean(), sd=sd, t=t, p=2 * stats.t.sf(t, len(v) - 1), ciLow=lo, ciHigh=hi, bcLow=blo, bcHigh=bhi)


def boot_group(X, M, seed):
    n = X.shape[0]
    out = []
    for b in range(B):
        rng = Xoshiro(stream_seed(seed, b))
        idx = [rng.next_int(n) for _ in range(n)]
        out.append(params(X[idx], M))
    return out


def henseler(a, b):
    u = 2 * a.mean() - a
    v = 2 * b.mean() - b
    d = u[:, None] - v[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / (len(a) * len(b)))


def mga(XA, XB, M):
    oa, ob = params(XA, M), params(XB, M)
    ba, bb = boot_group(XA, M, SEED + 0), boot_group(XB, M, SEED + 1)
    nA, nB = XA.shape[0], XB.shape[0]
    out = {}
    for key in oa:
        a = np.array([s[key] for s in ba])
        b = np.array([s[key] for s in bb])
        sa, sb = a.std(ddof=1), b.std(ddof=1)
        if sa < 1e-9 or sb < 1e-9:
            continue  # single-item loading / weight: no sampling variation
        d = oa[key] - ob[key]
        pm = henseler(a, b)
        df = nA + nB - 2
        se = np.sqrt(((nA - 1) ** 2 * sa ** 2 + (nB - 1) ** 2 * sb ** 2) / df) * np.sqrt(1 / nA + 1 / nB)
        tp = abs(d / se)
        va = (nA - 1) / nA * sa ** 2
        vb = (nB - 1) / nB * sb ** 2
        tw = abs(d / np.sqrt(va + vb))
        dfw = (va + vb) ** 2 / ((nA - 1) / nA ** 2 * sa ** 4 + (nB - 1) / nB ** 2 * sb ** 4) - 2
        out[key] = dict(diff=d, pMga=pm, pMgaTwo=2 * min(pm, 1 - pm), tParametric=tp, pParametric=2 * stats.t.sf(tp, df),
                        tWelch=tw, dfWelch=dfw, pWelch=2 * stats.t.sf(tw, dfw), A=summary(a, oa[key]), B=summary(b, ob[key]))
    return {"nA": nA, "nB": nB, "params": out}


def consistent_params(Z, M, W, Y):
    """PLSc estimates (flat keys as flat_params); the weights are the PLS weights."""
    res = plsc_results(Z, M, W, Y)
    out = {f"{g}|{k}": v for g, d in res.items() if g != "lvCorr" for k, v in d.items()}
    out.update({k: v for k, v in flat_params(results(Z, M, W, Y)).items() if k.startswith("weights|")})
    return out


def shuffle(n, seed, p):
    rng = Xoshiro(stream_seed(seed, p))
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.next_int(i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    return np.array(perm)


def permutation(XA, XB, M, consistent):
    pooled = np.vstack([XA, XB])
    n, nA = pooled.shape[0], XA.shape[0]
    Zp, Wp, Yp = estimate(pooled, M)

    def split(ra, rb):
        Za, Wa, Ya = estimate(pooled[ra], M)
        Zb, Wb, Yb = estimate(pooled[rb], M)
        if consistent:
            pa, pb = consistent_params(Za, M, Wa, Ya), consistent_params(Zb, M, Wb, Yb)
        else:
            pa, pb = flat_params(results(Za, M, Wa, Ya)), flat_params(results(Zb, M, Wb, Yb))
        c = [np.corrcoef(Zp[:, blk] @ Wa[j], Zp[:, blk] @ Wb[j])[0, 1] for j, blk in enumerate(M.blocks)]
        md = [Yp[ra, j].mean() - Yp[rb, j].mean() for j in range(M.J)]
        lv = [np.log(Yp[ra, j].var(ddof=1)) - np.log(Yp[rb, j].var(ddof=1)) for j in range(M.J)]
        return pa, pb, {k: pa[k] - pb[k] for k in pa}, c, md, lv

    orig = split(np.arange(nA), np.arange(nA, n))
    perms = [split(perm[:nA], perm[nA:]) for perm in (shuffle(n, SEED, p) for p in range(PERMS))]
    out = {}
    for key, d in orig[2].items():
        v = np.array([pp[2][key] for pp in perms])
        if abs(d) < 1e-12 and np.all(np.abs(v) < 1e-12):
            continue  # identical in every split (single-item loadings and weights)
        lo, hi = np.quantile(v, [ALPHA / 2, 1 - ALPHA / 2])
        out[f"param|{key}"] = dict(originalA=orig[0][key], originalB=orig[1][key], diff=d, permMean=v.mean(), low=lo, high=hi, p=float((np.abs(v) >= abs(d)).mean()))
    if not consistent:
        for j, name in enumerate(M.names):
            if len(M.blocks[j]) > 1:
                v = np.array([pp[3][j] for pp in perms])
                c = orig[3][j]
                q05 = np.quantile(v, ALPHA)
                out[f"micom2|{name}"] = dict(original=c, permMean=v.mean(), low=q05, p=float((v <= c).mean()), invariant=bool(c >= q05))
            for tag, idx in (("micom3a", 4), ("micom3b", 5)):
                v = np.array([pp[idx][j] for pp in perms])
                d = orig[idx][j]
                lo, hi = np.quantile(v, [ALPHA / 2, 1 - ALPHA / 2])
                out[f"{tag}|{name}"] = dict(original=d, permMean=v.mean(), low=lo, high=hi, p=float((np.abs(v) >= abs(d)).mean()), invariant=bool(lo <= d <= hi))
    out["first_permutation"] = shuffle(n, SEED, 0)[:10].tolist()
    return out


def main():
    data_path, out_path = sys.argv[1], sys.argv[2]
    header, Xraw = load_csv(data_path)
    M = Model(CONSTRUCTS, PATHS, header)
    g = Xraw[:, header.index("group")]
    XA = prepare(Xraw[g == 1][:, M.cols], "mean")  # missing values treated within each group
    XB = prepare(Xraw[g == 2][:, M.cols], "mean")
    out = {"settings": {"seed": SEED, "subsamples": B, "permutations": PERMS, "alpha": ALPHA}}
    out["mga"] = mga(XA, XB, M)
    out["permutation"] = permutation(XA, XB, M, False)
    out["cpermutation"] = permutation(XA, XB, M, True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
