"""Phase-5 reference values: weighted PLS (WPLS), necessary condition analysis (NCA) and CTA-PLS.

Independent NumPy/SciPy computations. WPLS is checked through a property that needs no weighted code:
with integer case weights, every scale-free statistic of WPLS equals the unweighted PLS result for the
data set in which each case is repeated as many times as its weight (zero weight = case left out).
The replicated data go through the unweighted data-matrix reference (pls_reference.py). Statistics
that depend on the number of cases (adjusted R², BIC, AIC, GM, chi-square) and the construct scores
are computed directly with weighted formulas (weights normalized to sum to n, variance divisor n - 1).

NCA (Dul 2016): the CE-FDH ceiling is computed as c(x) = max{y_i : x_i <= x} over the distinct x values,
the ceiling zone of the CR-FDH line by numerical integration (scipy.integrate.quad) of the clipped line,
bottlenecks as min{x_i : y_i >= level} (CE-FDH) or the inverse of the line (CR-FDH). The permutation test
shuffles the outcome with the engine's random streams (Fisher-Yates, stream (seed, r)).

CTA-PLS: non-redundant tetrads by the rank of the Jacobian of the tetrads at a random one-factor
correlation matrix (numpy matrix_rank), adding tetrads in colexicographic order of the indicator
quadruples; bootstrap subsamples with the engine's streams; Bonferroni-adjusted percentile and
bias-corrected intervals.

Usage: python3 -I tools/reference/phase5_reference.py <retail_loyalty.csv> <out.json>
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pls_reference import CONSTRUCTS, PATHS, Model, Xoshiro, flat_params, load_csv, pls_data, results, standardize, stream_seed  # noqa: E402
from phase2_reference import plsc_results  # noqa: E402
from phase4_reference import shuffle  # noqa: E402
from pls_reference import prepare, ols  # noqa: E402
from scipy import integrate  # noqa: E402

SEED = 7
B = 40


def case_weights(n):
    """Integer test weights 1..3, zero for rows 17, 67, ..., missing (NaN) for rows 5 and 123."""
    w = np.array([1 + ((i * 13) % 7) % 3 for i in range(n)], dtype=float)
    w[np.arange(n) % 50 == 17] = 0.0
    w[[5, 123]] = np.nan
    return w


def prepare_weighted(Xraw, w, treatment):
    """Drop rows without a weight, then casewise deletion or weighted mean replacement."""
    keep = ~np.isnan(w)
    X = Xraw[keep].copy()
    w = w[keep]
    X[X == -99] = np.nan
    if treatment == "casewise":
        ok = ~np.isnan(X).any(axis=1)
        return X[ok], w[ok]
    for k in range(X.shape[1]):
        miss = np.isnan(X[:, k])
        m = (w[~miss] * X[~miss, k]).sum() / w[~miss].sum()
        X[miss, k] = m
    return X, w


def replicate(X, w):
    return np.repeat(X, w.astype(int), axis=0)


def wnorm(w):
    return w * len(w) / w.sum()


def wmean_sd(x, w):
    wn = wnorm(w)
    n = len(x)
    m = (wn * x).sum() / n
    return m, math.sqrt((wn * (x - m) ** 2).sum() / (n - 1))


def wstandardize(X, w):
    out = np.empty_like(X)
    for k in range(X.shape[1]):
        m, s = wmean_sd(X[:, k], w)
        out[:, k] = (X[:, k] - m) / s
    return out


def wols(y, X, w):
    """Weighted least squares with intercept; returns slopes, intercept, weighted SSE (weights sum to n)."""
    wn = wnorm(w)
    A = np.column_stack([np.ones(len(y)), X])
    G = A.T @ (A * wn[:, None])
    coef = np.linalg.solve(G, A.T @ (wn * y))
    e = y - A @ coef
    return coef[1:], coef[0], float((wn * e * e).sum())


def scale_free(res):
    keep = ["paths", "r2", "f2", "innerVif", "loadings", "weights", "crossLoadings", "outerVif", "alpha", "rhoA", "rhoC", "ave",
            "htmt", "htmt2", "fl", "totalEffects", "totalIndirect", "specific", "lvCorr", "rmsTheta", "minSample"]
    out = {k: res[k] for k in keep}
    out["fit"] = {m: {k: v for k, v in res["fit"][m].items() if k != "chiSquare"} for m in res["fit"]}
    return out


def descendants(M, j):
    seen = set()
    stack = list(M.succ[j])
    while stack:
        x = stack.pop()
        if x not in seen:
            seen.add(x)
            stack += M.succ[x]
    return seen


def weighted_direct(X, w, M, W, res_rep, N_rep):
    """Scores, adjusted R², BIC / AIC / GM and chi-square computed with the case weights."""
    n = X.shape[0]
    Zw = wstandardize(X[:, M.cols], w)
    Y = np.column_stack([Zw[:, b] @ W[j] for j, b in enumerate(M.blocks)])
    out = {"n": n, "scoresHead": {M.names[j]: Y[:5, j].tolist() for j in range(M.J)}, "scoreSd": {}, "r2adj": {}, "bic": {}, "aic": {}, "gm": {}}
    for j in range(M.J):
        out["scoreSd"][M.names[j]] = wmean_sd(Y[:, j], w)[1]
        P = M.pred[j]
        if not P:
            continue
        k = len(P)
        _, _, sse = wols(Y[:, j], Y[:, P], w)
        r2 = res_rep["r2"][M.names[j]]
        out["r2adj"][M.names[j]] = 1 - (1 - r2) * (n - 1) / (n - k - 1)
        out["bic"][M.names[j]] = n * math.log(sse / n) + (k + 1) * math.log(n)
        out["aic"][M.names[j]] = n * math.log(sse / n) + 2 * (k + 1)
        desc = descendants(M, j)
        sat = [i for i in range(M.J) if i != j and i not in desc]
        _, _, sse_sat = wols(Y[:, j], Y[:, sat], w)
        out["gm"][M.names[j]] = sse / (sse_sat / (n - len(sat) - 1)) + (k + 1) * math.log(n)
    out["chiSquare"] = {m: res_rep["fit"][m]["chiSquare"] * (n - 1) / (N_rep - 1) for m in res_rep["fit"]}
    return out, Y


def unstandardized(X, w, M, W):
    """Unstandardized weights, scores, means, SDs; paths and intercepts by weighted OLS on the scores."""
    Xm = X[:, M.cols]
    sds = np.array([wmean_sd(Xm[:, k], w)[1] for k in range(Xm.shape[1])])
    out = {"weights": {}, "paths": {}, "intercepts": {}, "means": {}, "sds": {}, "scoresHead": {}}
    LV = np.zeros((Xm.shape[0], M.J))
    for j, b in enumerate(M.blocks):
        wu = W[j] / sds[b]
        wu = wu / wu.sum()
        LV[:, j] = Xm[:, b] @ wu
        for t, k in enumerate(b):
            out["weights"][f"{M.ind_names[k]} -> {M.names[j]}"] = wu[t]
        m, s = wmean_sd(LV[:, j], w)
        out["means"][M.names[j]] = m
        out["sds"][M.names[j]] = s
        out["scoresHead"][M.names[j]] = LV[:5, j].tolist()
    for j in range(M.J):
        P = M.pred[j]
        if not P:
            continue
        coef, icpt, _ = wols(LV[:, j], LV[:, P], w)
        for i, c in zip(P, coef):
            out["paths"][f"{M.names[i]} -> {M.names[j]}"] = c
        out["intercepts"][M.names[j]] = icpt
    return out


def ipma_rep(Xrep, M, W, mn, mx, target):
    """IPMA (all predecessors of the target) on replicated data; scale ranges from the unreplicated data."""
    X = Xrep[:, M.cols]
    Xr = (X - mn) / (mx - mn) * 100
    LV = np.zeros((Xr.shape[0], M.J))
    wt = []
    for j, b in enumerate(M.blocks):
        wu = W[j] / Xr[:, b].std(axis=0, ddof=1)
        wt.append(wu / wu.sum())
        LV[:, j] = Xr[:, b] @ wt[j]
    Bm = np.zeros((M.J, M.J))
    for j in range(M.J):
        if M.pred[j]:
            coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(LV)), LV[:, M.pred[j]]]), LV[:, j], rcond=None)
            Bm[M.pred[j], j] = coef[1:]
    T = np.linalg.inv(np.eye(M.J) - Bm) - np.eye(M.J)
    ti = M.names.index(target)
    out = {"constructs": {}, "indicators": {}}
    for i in range(M.J):
        if i == ti or abs(T[i, ti]) == 0:
            continue
        out["constructs"][M.names[i]] = {"importance": T[i, ti], "performance": LV[:, i].mean()}
        for t, k in enumerate(M.blocks[i]):
            out["indicators"][M.ind_names[k]] = {"importance": wt[i][t] * T[i, ti], "performance": Xr[:, k].mean()}
    return out


def wpls_case(Xall, w, M, treatment, plsc=False):
    X, wk = prepare_weighted(Xall, w, treatment)
    Xrep = replicate(X, wk)
    Z = standardize(Xrep)
    W, Y, its = pls_data(Z, M, "path")
    res = results(Z, M, W, Y)
    out = {"n": X.shape[0], "nReplicated": Xrep.shape[0], "iterations": its, "rep": scale_free(res)}
    direct, _ = weighted_direct(X, wk, M, W, res, Xrep.shape[0])
    out["direct"] = direct
    if plsc:
        pc = plsc_results(Z, M, W, Y)
        pc.pop("r2adj")
        out["plsc"] = pc
    return out, X, wk, Xrep, W


def boot_summary(v, o):
    sd = v.std(ddof=1)
    t = abs(o / sd) if sd > 0 else float("nan")
    lo, hi = np.quantile(v, [0.025, 0.975])
    return dict(original=o, mean=v.mean(), sd=sd, t=t, p=2 * stats.t.sf(t, len(v) - 1) if sd > 0 else float("nan"), ciLow=lo, ciHigh=hi)


def wpls_bootstrap(X, wk, M):
    n = X.shape[0]

    def params(Xs, ws):
        Z = standardize(replicate(Xs, ws))
        W, Y, _ = pls_data(Z, M, "path")
        p = flat_params(results(Z, M, W, Y))
        return {k: v for k, v in p.items() if not k.startswith("r2adj|")}

    orig = params(X, wk)
    samples = []
    for b in range(B):
        rng = Xoshiro(stream_seed(SEED, b))
        idx = [rng.next_int(n) for _ in range(n)]
        samples.append(params(X[idx], wk[idx]))
    return {k: boot_summary(np.array([s[k] for s in samples]), o) for k, o in orig.items()}


# ---------------------------------------------------------------- NCA

def ce_ceiling(x, y):
    """Distinct x values u_k (ascending) and the CE-FDH ceiling c_k = max{y_i : x_i <= u_k}."""
    u = np.unique(x)
    c = np.array([y[x <= v].max() for v in u])
    return u, c


def ce_effect(x, y):
    u, c = ce_ceiling(x, y)
    xl, xh, yl, yh = x.min(), x.max(), y.min(), y.max()
    widths = np.diff(np.append(u, xh))
    zone = float((widths * (yh - c)).sum())
    keep = np.concatenate([[True], c[1:] > c[:-1]])
    return zone, zone / ((xh - xl) * (yh - yl)), u[keep], c[keep]


def line_zone(a, b, x, y):
    xl, xh, yl, yh = x.min(), x.max(), y.min(), y.max()
    pts = [v for v in ((yl - a) / b, (yh - a) / b) if xl < v < xh]
    val, _ = integrate.quad(lambda t: yh - min(max(a + b * t, yl), yh), xl, xh, points=pts or None, epsabs=1e-13, epsrel=1e-13, limit=200)
    return val


def cr_effect(x, y, px, py):
    if len(px) < 2:
        return None
    b, a = np.polyfit(px, py, 1)
    zone = line_zone(a, b, x, y)
    scope = (x.max() - x.min()) * (y.max() - y.min())
    tol = 1e-10 * (y.max() - y.min())
    above = int((y - (a + b * x) > tol).sum())
    return {"zone": zone, "effect": zone / scope, "slope": b, "intercept": a, "above": above, "accuracy": 100 * (len(x) - above) / len(x)}


def levels(y, steps, display):
    yl, yh = y.min(), y.max()
    out = []
    for k in range(steps + 1):
        p = k / steps
        if display == "percentile":
            out.append((100 * p, yh if k == steps else float(np.quantile(y, p))))
        else:
            v = yh if k == steps else yl + p * (yh - yl)
            out.append((v if display == "actual" else 100 * p, v))
    return out


def show_x(xr, x, display):
    if display == "actual":
        return xr
    if display == "percentRange":
        return 100 * (xr - x.min()) / (x.max() - x.min())
    return 100 * float((x < xr).mean())


def bottleneck(x, y, lv, display, line):
    ce, cr = [], []
    for _, v in lv:
        xr = x[y >= v].min()
        ce.append("NN" if xr <= x.min() else show_x(xr, x, display))
        if line is None:
            cr.append("NA")
            continue
        xc = (v - line["intercept"]) / line["slope"]
        cr.append("NN" if xc <= x.min() else "NA" if xc > x.max() else show_x(xc, x, display))
    return ce, cr


def lv_scores(Xall, M, metric):
    X = prepare(Xall, "mean")
    Z = standardize(X)
    W, _, _ = pls_data(Z, M, "path")
    if metric == "rescaled":
        X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0)) * 100
    sds = X.std(axis=0, ddof=1)
    out = np.zeros((X.shape[0], M.J))
    for j, b in enumerate(M.blocks):
        wu = W[j] / sds[b]
        out[:, j] = X[:, b] @ (wu / wu.sum())
    return out


def ancestors(M, t):
    seen, stack = set(), list(M.pred[t])
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack += M.pred[i]
    return seen


def nca_case(Xall, M, target, metric, scope, steps, bx, by, perms, seed):
    S = lv_scores(Xall, M, metric)
    t = M.names.index(target)
    conds = sorted(ancestors(M, t)) if scope == "all" else list(M.pred[t])
    y = S[:, t]
    lv = levels(y, steps, by)
    out = {"levels": [list(v) for v in lv], "conditions": {}, "yHead": y[:5].tolist()}
    obs = {}
    for i in conds:
        x = S[:, i]
        zone, d, px, py = ce_effect(x, y)
        cr = cr_effect(x, y, px, py)
        ce_b, cr_b = bottleneck(x, y, lv, bx, cr)
        obs[i] = (d, cr["effect"] if cr else float("nan"))
        out["conditions"][M.names[i]] = {
            "xHead": x[:5].tolist(), "scope": (x.max() - x.min()) * (y.max() - y.min()),
            "xLow": x.min(), "xHigh": x.max(), "yLow": y.min(), "yHigh": y.max(), "peers": len(px),
            "ceZone": zone, "ceEffect": d, "cr": cr, "fit": 100 - abs(cr["effect"] - d) / d * 100 if cr and d > 0 else None,
            "bottleneckCe": ce_b, "bottleneckCr": cr_b,
        }
    if perms:
        counts = {i: [0, 0] for i in conds}
        n = len(y)
        for r in range(perms):
            yp = y[shuffle(n, seed, r)]
            for i in conds:
                x = S[:, i]
                _, d, px, py = ce_effect(x, yp)
                cr = cr_effect(x, yp, px, py)
                counts[i][0] += d >= obs[i][0]
                counts[i][1] += (cr["effect"] if cr else -1) >= obs[i][1]
        for i in conds:
            out["conditions"][M.names[i]]["pCe"] = counts[i][0] / perms
            out["conditions"][M.names[i]]["pCr"] = counts[i][1] / perms
    return out


# ---------------------------------------------------------------- CTA-PLS

def nonredundant(K, seed=5):
    lam = np.random.default_rng(seed).uniform(0.4, 0.9, K)
    pairs = [(a, b) for b in range(K) for a in range(b)]
    col = {p: k for k, p in enumerate(pairs)}

    def grad(a, b, c, d):
        v = np.zeros(len(pairs))
        for (x, y), val in (((a, b), lam[c] * lam[d]), ((c, d), lam[a] * lam[b]), ((a, c), -lam[b] * lam[d]), ((b, d), -lam[a] * lam[c])):
            v[col[(min(x, y), max(x, y))]] += val
        return v

    rows, out = [], []
    target = K * (K - 3) // 2
    for j in range(3, K):
        for i in range(2, j):
            for h in range(1, i):
                for g in range(h):
                    for t in ((g, h, i, j), (g, i, j, h), (g, j, h, i)):
                        if len(out) == target:
                            return out
                        cand = rows + [grad(*t)]
                        if np.linalg.matrix_rank(np.array(cand)) == len(cand):
                            rows = cand
                            out.append(t)
    return out


def tetrads_of(X, cols, quads):
    R = np.corrcoef(X[:, cols], rowvar=False)
    return np.array([R[a, b] * R[c, d] - R[a, c] * R[b, d] for a, b, c, d in quads])


def cta_case(Xall, constructs, B, seed, alpha):
    names = []
    for _, _, ind in constructs:
        for i in ind:
            if i not in names:
                names.append(i)
    X = prepare(Xall, "mean")
    n = X.shape[0]
    blocks = []
    for c, mode, ind in constructs:
        if 4 <= len(ind) <= 25:
            blocks.append((c, mode, [names.index(i) for i in ind], nonredundant(len(ind)), ind))
    samples = {c: [] for c, *_ in blocks}
    for b in range(B):
        rng = Xoshiro(stream_seed(seed, b))
        idx = [rng.next_int(n) for _ in range(n)]
        for c, _, cols, quads, _ in blocks:
            samples[c].append(tetrads_of(X[idx], cols, quads))
    out = {}
    for c, mode, cols, quads, ind in blocks:
        o = tetrads_of(X, cols, quads)
        V = np.array(samples[c])
        m = len(quads)
        aa = alpha / m
        res = []
        for q, (a, bb, cc, d) in enumerate(quads):
            v = V[:, q]
            sd = v.std(ddof=1)
            t = abs(o[q] / sd)
            z0 = stats.norm.ppf((v < o[q]).mean())
            lo, hi = np.quantile(v, [aa / 2, 1 - aa / 2])
            blo, bhi = np.quantile(v, [stats.norm.cdf(2 * z0 + stats.norm.ppf(aa / 2)), stats.norm.cdf(2 * z0 + stats.norm.ppf(1 - aa / 2))])
            res.append({"label": f"{c}: {q + 1}: {ind[a]},{ind[bb]},{ind[cc]},{ind[d]}", "original": o[q], "mean": v.mean(), "sd": sd, "t": t,
                        "p": 2 * stats.t.sf(t, B - 1), "bias": v.mean() - o[q], "pctLow": lo, "pctHigh": hi, "bcLow": blo, "bcHigh": bhi})
        out[c] = {"alphaAdjusted": aa, "tetrads": res}
    return out


# ---------------------------------------------------------------- FIMIX-PLS
LOG2PI = math.log(2 * math.pi)


def fimix_start(N, K, seed, r):
    rng = Xoshiro(stream_seed(seed, r))
    P = np.empty((N, K))
    for i in range(N):
        for k in range(K):
            P[i, k] = (rng.next() >> 11) / 9007199254740992.0
    return P / P.sum(axis=1, keepdims=True)


def fimix_design(Y, endo, pred, intercepts):
    N = Y.shape[0]
    return [(np.column_stack([np.ones(N)] + [Y[:, p] for p in pr]) if intercepts else Y[:, pr], Y[:, m]) for m, pr in zip(endo, pred)]


def fimix_m(D, P):
    N, K = P.shape
    segs = []
    for k in range(K):
        w = P[:, k]
        ws = w.sum()
        seg = {"rho": ws / N, "beta": [], "psi": [], "r2": []}
        for A, y in D:
            beta = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y))
            r = y - A @ beta
            ybar = (w * y).sum() / ws
            sse = (w * r * r).sum()
            seg["beta"].append(beta)
            seg["psi"].append(sse / ws)
            seg["r2"].append(1 - sse / (w * (y - ybar) ** 2).sum())
        segs.append(seg)
    return segs


def fimix_e(D, segs):
    lf = np.zeros((D[0][1].shape[0], len(segs)))
    for k, s in enumerate(segs):
        lf[:, k] = math.log(s["rho"])
        for (A, y), beta, psi in zip(D, s["beta"], s["psi"]):
            r = y - A @ beta
            lf[:, k] += -0.5 * (LOG2PI + math.log(psi)) - r * r / (2 * psi)
    mx = lf.max(axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(lf - mx).sum(axis=1))
    return lse.sum(), np.exp(lf - lse[:, None])


def fimix_em(D, P, maxit, stop):
    prev = -math.inf
    it = 0
    conv = False
    while it < max(1, maxit):
        it += 1
        segs = fimix_m(D, P)
        lnL, P = fimix_e(D, segs)
        if abs(lnL - prev) < stop:
            conv = True
            break
        prev = lnL
    return segs, P, lnL, it, conv


def fimix_case(Y, M, K, reps, seed, maxit, stop_exp, intercepts):
    endo = [j for j in range(M.J) if M.pred[j]]
    pred = [M.pred[j] for j in endo]
    D = fimix_design(Y, endo, pred, intercepts)
    N = Y.shape[0]
    single = fimix_em(D, np.ones((N, 1)), 1, math.inf)[:4] + (True,)  # closed form: no iterations to converge
    best, rep_out = None, []
    for r in range(1 if K == 1 else reps):
        sol = single if K == 1 else fimix_em(D, fimix_start(N, K, seed, r), maxit, 10.0 ** -stop_exp)
        rep_out.append({"lnL": sol[2], "iterations": sol[3], "converged": sol[4]})
        if best is None or sol[2] > best[0][2]:
            best = (sol, r + 1)
    (segs, P, lnL, it, conv), rep = best
    order = sorted(range(K), key=lambda k: (-segs[k]["rho"], k))
    segs = [segs[k] for k in order]
    P = P[:, order]
    R = sum(len(p) for p in pred)
    Q = len(endo)
    npar = K - 1 + K * (R + Q + (Q if intercepts else 0))
    ent = -(P[P > 0] * np.log(P[P > 0])).sum()
    m2 = -2 * lnL
    fit = {"lnL": lnL, "aic": m2 + 2 * npar, "aic3": m2 + 3 * npar, "aic4": m2 + 4 * npar, "bic": m2 + math.log(N) * npar,
           "caic": m2 + (math.log(N) + 1) * npar, "hq": m2 + 2 * math.log(math.log(N)) * npar, "mdl5": m2 + 5 * math.log(N) * npar,
           "parameters": npar}
    if K > 1:
        fit["en"] = 1 - ent / (N * math.log(K))
        fit["nfi"] = (K * (P ** 2).sum() - N) / (N * (K - 1))
        fit["nec"] = ent / (lnL - single[2])
    seg_out = []
    for s in segs:
        o = {"rho": s["rho"], "psi": s["psi"], "r2": s["r2"], "intercept": [], "coef": []}
        for b in s["beta"]:
            o["intercept"].append(b[0] if intercepts else 0.0)
            o["coef"].append(list(b[1:] if intercepts else b))
        seg_out.append(o)
    return {"K": K, "repetitions": rep_out, "best": rep, "iterations": it, "fit": fit, "segments": seg_out,
            "assign": [int(a) for a in P.argmax(axis=1)], "P": P.tolist(), "singleLnL": single[2]}


# ---------------------------------------------------------------- PLS-POS
def pos_segment(X, M, rows):
    Xs = X[rows]
    means = Xs.mean(axis=0)
    sds = Xs.std(axis=0, ddof=1)
    Z = (Xs - means) / sds
    W, Y, _ = pls_data(Z, M, "path")
    B = np.zeros((M.J, M.J))
    r2 = np.zeros(M.J)
    for j in range(M.J):
        if M.pred[j]:
            coef, r2[j], _ = ols(Y[:, j], Y[:, M.pred[j]])
            B[M.pred[j], j] = coef
    load = np.array([[np.corrcoef(Z[:, k], Y[:, j])[0, 1] for j in range(M.J)] for k in range(Z.shape[1])])
    return {"n": len(rows), "means": means, "sds": sds, "W": W, "B": B, "r2": r2, "load": load}


def pos_objective(est, targets, weighted, N):
    return sum((e["n"] / N if weighted else 1) * sum(e["r2"][m] for m in targets) for e in est)


def pos_distances(X, M, est, targets):
    out = np.zeros((X.shape[0], len(est)))
    for k, e in enumerate(est):
        Y = np.column_stack([((X[:, b] - e["means"][b]) / e["sds"][b]) @ e["W"][j] for j, b in enumerate(M.blocks)])
        for m in targets:
            r = Y[:, m] - sum(e["B"][p, m] * Y[:, p] for p in M.pred[m])
            out[:, k] += r * r
    return out


def pos_case(X, M, K, initial, criterion, target, weighted, depth, maxit, min_size):
    N = X.shape[0]
    endo = [j for j in range(M.J) if M.pred[j]]
    targets = endo if criterion == "all" else [M.names.index(target)]
    if min_size <= 0:
        m = 0
        for j, b in enumerate(M.blocks):
            if M.modes[j] == "B":
                m = max(m, len(b))
            m = max(m, len(M.pred[j]))
        min_size = 10 * max(1, m)
    assign = np.array(initial)
    est = [pos_segment(X, M, np.where(assign == k)[0]) for k in range(K)]
    obj = obj0 = pos_objective(est, targets, weighted, N)
    history, moves, it, conv = [], 0, 0, False
    dep = min(depth, N) if depth > 0 else N
    while not conv and it < maxit:
        d = pos_distances(X, M, est, targets)
        cands = []
        for i in range(N):
            a = assign[i]
            best = -1
            for k in range(K):
                if k != a and (best < 0 or d[i, k] < d[i, best]):
                    best = k
            gain = d[i, a] - d[i, best]
            if gain > 0:
                cands.append((i, best, gain))
        cands.sort(key=lambda c: (-c[2], c[0]))
        sizes = [e["n"] for e in est]
        moved = 0
        for i, to, _ in cands[:dep]:
            fr = assign[i]
            if sizes[fr] - 1 < min_size:
                continue
            assign[i] = to
            new = list(est)
            new[fr] = pos_segment(X, M, np.where(assign == fr)[0])
            new[to] = pos_segment(X, M, np.where(assign == to)[0])
            o = pos_objective(new, targets, weighted, N)
            if o > obj + 1e-10:
                est, obj = new, o
                sizes[fr] -= 1
                sizes[to] += 1
                moved += 1
            else:
                assign[i] = fr
        it += 1
        moves += moved
        history.append({"objective": obj, "moves": moved})
        if moved == 0:
            conv = True
    order = sorted(range(K), key=lambda k: (-est[k]["n"], k))
    rank = np.zeros(K, dtype=int)
    for r_, k in enumerate(order):
        rank[k] = r_
    segs = []
    for k in order:
        e = est[k]
        segs.append({"n": e["n"], "r2": {M.names[j]: e["r2"][j] for j in endo},
                     "paths": {f"{M.names[p]} -> {M.names[j]}": e["B"][p, j] for j in endo for p in M.pred[j]},
                     "loadings": {f"{M.ind_names[kk]} <- {M.names[j]}": e["load"][kk, j] for j, b in enumerate(M.blocks) for kk in b}})
    return {"initialObjective": obj0, "objective": obj, "iterations": it, "moves": moves, "converged": conv, "minSize": min_size,
            "history": history, "assign": [int(rank[a]) for a in assign], "segments": segs}


def main():
    data_path, out_path = sys.argv[1], sys.argv[2]
    header, Xraw = load_csv(data_path)
    M = Model(CONSTRUCTS, PATHS, header)
    w = case_weights(Xraw.shape[0])
    out = {"weights": [None if np.isnan(v) else v for v in w]}
    Xall = Xraw[:, M.cols]
    Mx = Model(CONSTRUCTS, PATHS, M.ind_names)
    Mr = Model([(c, "A", i) for c, _, i in CONSTRUCTS], PATHS, M.ind_names)

    wpls = {}
    case, X, wk, Xrep, W = wpls_case(Xall, w, Mx, "mean")
    case["unstandardized"] = unstandardized(X, wk, Mx, W)
    wpls["mean"] = case
    wpls["casewise"], *_ = wpls_case(Xall, w, Mx, "casewise")
    wpls["plsc"], Xr_, _, Xrep_r, Wr = wpls_case(Xall, w, Mr, "mean", plsc=True)
    wpls["ipma"] = ipma_rep(Xrep_r, Mr, Wr, Xr_.min(axis=0), Xr_.max(axis=0), "LOY")
    wpls["bootstrap"] = {"B": B, "seed": SEED, "params": wpls_bootstrap(X, wk, Mx)}
    out["wpls"] = wpls

    nca = {}
    nca["unstd_all"] = nca_case(Xall, Mx, "LOY", "unstandardized", "all", 10, "percentRange", "percentRange", 200, 3)
    nca["rescaled_direct"] = nca_case(Xall, Mx, "LOY", "rescaled", "direct", 5, "actual", "actual", 0, 0)
    nca["percentile"] = nca_case(Xall, Mx, "SAT", "unstandardized", "all", 10, "percentile", "percentile", 0, 0)
    out["nca"] = nca
    cta = {"B": 60, "seed": 5, "alpha": 0.05}
    cta["retail"] = cta_case(Xall, CONSTRUCTS, 60, 5, 0.05)
    mix = [("MIX", "A", ["serv_1", "serv_2", "serv_3", "serv_4", "serv_5", "img_1", "img_2"]), ("LOY", "A", ["loy_1", "loy_2", "loy_3"])]
    cta["mix"] = cta_case(Xraw[:, [header.index(i) for i in mix[0][2] + mix[1][2]]], mix, 60, 5, 0.05)
    out["cta"] = cta

    Xm = prepare(Xall, "mean")
    Y_un = lv_scores(Xall, Mx, "unstandardized")
    Zs = standardize(Xm)
    _, Y_st, _ = pls_data(Zs, Mx, "path")
    fimix = {"k1": fimix_case(Y_un, Mx, 1, 10, 1, 5000, 10, True),
             "k2": fimix_case(Y_un, Mx, 2, 10, 1, 5000, 10, True),
             "k3": fimix_case(Y_un, Mx, 3, 10, 1, 5000, 10, True),
             "std": fimix_case(Y_st, Mx, 2, 4, 9, 300, 8, False)}
    out["fimix"] = fimix
    N = Xm.shape[0]
    rand2 = np.zeros(N, dtype=int)
    rand2[shuffle(N, 1, 0)] = np.arange(N) % 2
    rand3 = np.zeros(N, dtype=int)
    rand3[shuffle(N, 4, 0)] = np.arange(N) % 3
    out["pos"] = {
        "random": pos_case(Xm, Mx, 2, rand2, "all", None, True, 0, 1000, 0),
        "target": pos_case(Xm, Mx, 3, rand3, "target", "LOY", False, 30, 5, 0),
        "fimix": pos_case(Xm, Mx, 2, fimix["k2"]["assign"], "all", None, True, 0, 1000, 0),
    }
    # construct scores for the optional check against the R package NCA (tools/reference/nca_check.R)
    S = lv_scores(Xall, Mx, "unstandardized")
    cols = ["LOY", "SERV", "PRICE", "IMAGE", "TRUST", "SAT", "VAL"]
    with open(os.path.join(os.path.dirname(out_path), "nca_scores.csv"), "w") as fh:
        fh.write(",".join(cols) + "\n")
        for row in S[:, [Mx.names.index(c) for c in cols]]:
            fh.write(",".join(repr(float(v)) for v in row) + "\n")

    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
