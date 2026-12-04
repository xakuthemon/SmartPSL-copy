"""Phase-6 reference values: linear regression (OLS), logistic regression, PROCESS path analysis,
GSCA and PCA.

Independent computations:
- OLS and logistic regression with statsmodels (classical and HC0-HC3 covariance; HC4 by hand);
- PROCESS: regressions with statsmodels, conditional effects from the coefficient covariance, indirect
  effects as products of coefficients, bootstrap samples drawn with the engine's random streams and
  percentile intervals at positions trunc(B*a/2) and trunc(B*(1-a/2))+1;
- GSCA on the standardized data matrix: A-step by numpy lstsq on the component scores, W-step by the
  vectorized least-squares problem vec(ZM) = (beta kron Z_q) w (numpy lstsq), unit-variance rescaling;
- PCA with numpy.linalg.eigh and line-by-line ports of R's stats::varimax / stats::promax.

Usage: python3 -I tools/reference/phase6_reference.py <retail_loyalty.csv> <out.json>
"""
import json
import math
import os
import sys

import numpy as np
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pls_reference import Xoshiro, load_csv, stream_seed  # noqa: E402

RETAIL = {
    "SERV": ["serv_1", "serv_2", "serv_3", "serv_4", "serv_5"],
    "PRICE": ["price_1", "price_2", "price_3", "price_4"],
    "IMAGE": ["img_1", "img_2", "img_3"],
    "TRUST": ["trust_1", "trust_2", "trust_3", "trust_4"],
    "SAT": ["sat_1", "sat_2", "sat_3"],
    "VAL": ["val_1"],
    "LOY": ["loy_1", "loy_2", "loy_3"],
    "GROUP": ["group"],
}
RETAIL_PATHS = [
    ("SERV", "TRUST"), ("IMAGE", "TRUST"),
    ("SERV", "SAT"), ("PRICE", "SAT"), ("TRUST", "SAT"),
    ("PRICE", "VAL"), ("SAT", "VAL"),
    ("TRUST", "LOY"), ("SAT", "LOY"), ("VAL", "LOY"),
]


def draw(seed, b, n):
    rng = Xoshiro(stream_seed(seed, b))
    return np.array([rng.next_int(n) for _ in range(n)])


def scores(header, Xraw, constructs, treatment):
    """Mean scores of the constructs after the missing value treatment of their indicators."""
    inds = []
    for c in constructs:
        for i in RETAIL[c]:
            if i not in inds:
                inds.append(i)
    X = Xraw[:, [header.index(i) for i in inds]].copy()
    X[X == -99] = np.nan
    if treatment == "casewise":
        X = X[~np.isnan(X).any(axis=1)]
    else:
        m = np.nanmean(X, axis=0)
        r, c = np.where(np.isnan(X))
        X[r, c] = m[c]
    return {c: X[:, [inds.index(i) for i in RETAIL[c]]].mean(axis=1) for c in constructs}


def transform(v, metric):
    if metric == "meanCentered":
        return v - v.mean()
    if metric == "standardized":
        return (v - v.mean()) / v.std(ddof=1)
    return v


def hc4(X, resid):
    n, p = X.shape
    A = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, A, X)
    d = np.minimum(4, n * h / p)
    w = resid ** 2 / (1 - h) ** d
    return A @ (X.T * w) @ X @ A


def ols_case(y, Xcols, hc="none"):
    X = sm.add_constant(np.column_stack(Xcols))
    if hc == "none":
        r = sm.OLS(y, X).fit()
    elif hc == "HC4":
        r0 = sm.OLS(y, X).fit()
        cov = hc4(X, r0.resid)
        se = np.sqrt(np.diag(cov))
        b = r0.params
        k = X.shape[1] - 1
        Vi = np.linalg.inv(cov[1:, 1:])
        F = b[1:] @ Vi @ b[1:] / k
        return {"coef": b.tolist(), "se": se.tolist(), "F": F, "r2": r0.rsquared}
    else:
        r = sm.OLS(y, X).fit(cov_type=hc)
    df = r.df_resid
    tq = stats.t.ppf(0.975, df)
    se = r.bse
    sdy = y.std(ddof=1)
    beta = [r.params[j + 1] * Xcols[j].std(ddof=1) / sdy for j in range(len(Xcols))]
    out = {
        "coef": r.params.tolist(),
        "se": se.tolist(),
        "t": (r.params / se).tolist(),
        "p": (2 * stats.t.sf(np.abs(r.params / se), df)).tolist(),
        "lo": (r.params - tq * se).tolist(),
        "hi": (r.params + tq * se).tolist(),
        "beta": beta,
        "r2": r.rsquared,
        "r2adj": r.rsquared_adj,
        "F": float(r.fvalue),
        "pF": float(r.f_pvalue),
        "mse": r.mse_resid,
        "cov": np.asarray(r.cov_params()).tolist(),
        "n": len(y),
        "sse": float(r.ssr),
    }
    if len(Xcols) > 1:
        R = np.corrcoef(np.column_stack(Xcols), rowvar=False)
        out["vif"] = np.diag(np.linalg.inv(R)).tolist()
    else:
        out["vif"] = [1.0]
    return out


def regression_case(header, Xraw):
    names = ["SERV", "PRICE", "IMAGE", "TRUST", "SAT", "VAL", "LOY"]
    S = scores(header, Xraw, names, "mean")
    endo = ["TRUST", "SAT", "VAL", "LOY"]
    pred = {y: [a for a, b in RETAIL_PATHS if b == y] for y in endo}
    eqs = {}
    for y in endo:
        e = ols_case(S[y], [S[a] for a in pred[y]])
        f2 = {}
        for a in pred[y]:
            rest = [S[x] for x in pred[y] if x != a]
            r2ex = sm.OLS(S[y], sm.add_constant(np.column_stack(rest))).fit().rsquared if rest else 0.0
            f2[a] = (e["r2"] - r2ex) / (1 - e["r2"])
        e["f2"] = f2
        n = e["n"]
        k = len(pred[y])
        ll = n * math.log(e["sse"] / n)
        e["aic"] = ll + 2 * (k + 1)
        e["bic"] = ll + math.log(n) * (k + 1)
        eqs[y] = e
    # effects (unstandardized and standardized) via (I - B)^-1
    idx = {c: i for i, c in enumerate(names)}
    J = len(names)
    Bu = np.zeros((J, J))
    Bs = np.zeros((J, J))
    for y in endo:
        for t, a in enumerate(pred[y]):
            Bu[idx[a], idx[y]] = eqs[y]["coef"][t + 1]
            Bs[idx[a], idx[y]] = eqs[y]["beta"][t]
    Tu = np.linalg.inv(np.eye(J) - Bu) - np.eye(J)
    Ts = np.linalg.inv(np.eye(J) - Bs) - np.eye(J)
    hc = {h: ols_case(S["LOY"], [S[a] for a in pred["LOY"]], h) for h in ("HC0", "HC1", "HC2", "HC3", "HC4")}
    # bootstrap: standardized paths, unstandardized paths, R2 of every sample
    seed, Bn = 11, 200
    n = len(S["LOY"])
    boot = []
    for b in range(Bn):
        ix = draw(seed, b, n)
        row = {}
        for y in endo:
            yy = S[y][ix]
            Xc = [S[a][ix] for a in pred[y]]
            r = sm.OLS(yy, sm.add_constant(np.column_stack(Xc))).fit()
            for t, a in enumerate(pred[y]):
                row[f"std|{a} -> {y}"] = r.params[t + 1] * Xc[t].std(ddof=1) / yy.std(ddof=1)
                row[f"unstd|{a} -> {y}"] = r.params[t + 1]
            row[f"r2|{y}"] = r.rsquared
        boot.append(row)
    return {
        "eqs": eqs,
        "total_unstd": {f"{a} -> {b}": Tu[idx[a], idx[b]] for a in names for b in names if abs(Tu[idx[a], idx[b]]) > 0},
        "total_std": {f"{a} -> {b}": Ts[idx[a], idx[b]] for a in names for b in names if abs(Ts[idx[a], idx[b]]) > 0},
        "hc": hc,
        "boot": boot,
        "seed": seed,
        "B": Bn,
    }


def logistic_case(header, Xraw):
    S = scores(header, Xraw, ["SAT", "TRUST", "LOY", "GROUP"], "casewise")
    y = (S["GROUP"] == S["GROUP"].max()).astype(float)
    X = sm.add_constant(np.column_stack([S["SAT"], S["TRUST"], S["LOY"]]))
    r = sm.Logit(y, X).fit(disp=0, tol=1e-12, maxiter=200)
    n = len(y)
    ll, ll0 = r.llf, r.llnull
    cs = 1 - math.exp(2 / n * (ll0 - ll))
    nk = cs / (1 - math.exp(2 / n * ll0))
    p = r.predict(X)
    pred = (p >= 0.5).astype(int)
    table = [[int(((y == 0) & (pred == 0)).sum()), int(((y == 0) & (pred == 1)).sum())], [int(((y == 1) & (pred == 0)).sum()), int(((y == 1) & (pred == 1)).sum())]]
    ci = r.conf_int(0.05)
    seed, Bn = 5, 100
    boot = []
    for b in range(Bn):
        ix = draw(seed, b, n)
        rb = sm.Logit(y[ix], X[ix]).fit(disp=0, tol=1e-12, maxiter=200)
        boot.append(rb.params.tolist())
    return {
        "coef": r.params.tolist(),
        "se": r.bse.tolist(),
        "z": r.tvalues.tolist(),
        "p": r.pvalues.tolist(),
        "or": np.exp(r.params).tolist(),
        "orLow": np.exp(ci[:, 0]).tolist(),
        "orHigh": np.exp(ci[:, 1]).tolist(),
        "ll": ll,
        "ll0": ll0,
        "lr": r.llr,
        "lrP": r.llr_pvalue,
        "mcfadden": r.prsquared,
        "coxSnell": cs,
        "nagelkerke": nk,
        "aic": r.aic,
        "bic": r.bic,
        "table": table,
        "n": n,
        "boot": boot,
        "seed": seed,
        "B": Bn,
    }


# ---------------------------------------------------------------- PROCESS

def process_interval(samples, alpha):
    v = np.sort(np.asarray(samples))
    B = len(v)
    lo = int(math.trunc(B * alpha / 2))
    hi = int(math.trunc(B * (1 - alpha / 2))) + 1
    return v[max(1, lo) - 1], v[min(B, hi) - 1], v.mean(), v.std(ddof=1)


def process_case(header, Xraw, spec):
    cons = spec["constructs"]
    S0 = scores(header, Xraw, cons, "casewise")
    V = {c: transform(S0[c], spec["metric"]) for c in cons}
    for name, facs in spec["terms"].items():
        V[name] = np.prod([V[f] for f in facs], axis=0)
    eqs = spec["equations"]  # outcome -> predictors (in the engine's order)
    n = len(V[cons[0]])

    def fit_all(ix=None, robust="none"):
        out = {}
        for y, preds in eqs.items():
            yy = V[y] if ix is None else V[y][ix]
            X = sm.add_constant(np.column_stack([V[a] if ix is None else V[a][ix] for a in preds]))
            r = sm.OLS(yy, X).fit() if robust == "none" else sm.OLS(yy, X).fit(cov_type=robust)
            out[y] = r
        return out

    fits = fit_all(robust=spec.get("hc", "none"))
    res = {"eqs": {}}
    for y, r in fits.items():
        df = r.df_resid
        tq = stats.t.ppf(0.975, df)
        res["eqs"][y] = {"coef": r.params.tolist(), "se": r.bse.tolist(), "t": r.tvalues.tolist(), "p": (2 * stats.t.sf(np.abs(r.tvalues), df)).tolist(), "lo": (r.params - tq * r.bse).tolist(), "hi": (r.params + tq * r.bse).tolist(), "r2": r.rsquared, "F": float(r.fvalue), "mse": r.mse_resid}
    # interaction tests (R2 change)
    res["int"] = {}
    for y, preds in eqs.items():
        for t in spec.get("highest", {}).get(y, []):
            rest = [a for a in preds if a != t]
            r2r = sm.OLS(V[y], sm.add_constant(np.column_stack([V[a] for a in rest]))).fit().rsquared
            full = fits[y]
            d = full.rsquared - r2r
            F = d * full.df_resid / (1 - full.rsquared) if spec.get("hc", "none") == "none" else full.tvalues[preds.index(t) + 1] ** 2
            res["int"][f"{t}|{y}"] = {"r2c": d, "F": F, "p": stats.f.sf(F, 1, full.df_resid)}

    def probe(var):
        v = V[var]
        d = np.unique(v)
        if len(d) == 2:
            return list(d)
        if spec["rule"] == "percentiles":
            return [float(np.percentile(v, q)) for q in (16, 50, 84)]
        m, s = v.mean(), v.std(ddof=1)
        return [m - s, m, m + s]

    # conditional effects: list of (outcome, focal, grad terms) given by spec
    res["cond"] = {}
    for key, (y, focal, terms) in spec.get("cond", {}).items():
        mods = sorted({m for _, ms in terms for m in ms})
        vals = [probe(m) for m in mods]
        r = fits[y]
        preds = eqs[y]
        cov = np.asarray(r.cov_params())
        rows = []
        for combo in __import__("itertools").product(*vals):
            at = dict(zip(mods, combo))
            g = np.zeros(len(preds) + 1)
            g[preds.index(focal) + 1] = 1
            for term, ms in terms:
                g[preds.index(term) + 1] += np.prod([at[m] for m in ms])
            eff = g @ r.params
            se = math.sqrt(g @ cov @ g)
            rows.append({"at": list(combo), "effect": eff, "se": se, "p": 2 * stats.t.sf(abs(eff / se), r.df_resid)})
        res["cond"][key] = rows

    # indirect quantities: functions of the coefficient dictionaries
    def coefs(f):
        return {y: dict(zip(["const"] + eqs[y], f[y].params)) for y in eqs}

    sds0 = {c: V[c].std(ddof=1) for c in V}
    quantities = spec["quantities"](coefs, probe, sds0)
    original = {k: fn(coefs(fits), sds0) for k, fn in quantities.items()}
    seed, Bn = spec["seed"], spec["B"]
    samples = {k: [] for k in quantities}
    for b in range(Bn):
        ix = draw(seed, b, n)
        fb = fit_all(ix)
        sds = {c: V[c][ix].std(ddof=1) for c in V}
        cb = coefs(fb)
        for k, fn in quantities.items():
            samples[k].append(fn(cb, sds))
    res["quantities"] = {}
    for k in quantities:
        lo, hi, m, s = process_interval(samples[k], 0.05)
        res["quantities"][k] = {"effect": original[k], "lo": lo, "hi": hi, "mean": m, "se": s}
    res["probes"] = {m: probe(m) for m in spec.get("probeVars", [])}
    return res


def process_specs():
    specs = {}

    def q4(c, probe, sd0):
        return {
            "ind|SERV -> TRUST -> LOY": lambda C, sd: C["TRUST"]["SERV"] * C["LOY"]["TRUST"],
            "ind|SERV -> SAT -> LOY": lambda C, sd: C["SAT"]["SERV"] * C["LOY"]["SAT"],
            "tot|SERV -> LOY": lambda C, sd: C["TRUST"]["SERV"] * C["LOY"]["TRUST"] + C["SAT"]["SERV"] * C["LOY"]["SAT"],
            "total|SERV -> LOY": lambda C, sd: C["LOY"]["SERV"] + C["TRUST"]["SERV"] * C["LOY"]["TRUST"] + C["SAT"]["SERV"] * C["LOY"]["SAT"],
            "std|SERV -> TRUST -> LOY": lambda C, sd: C["TRUST"]["SERV"] * C["LOY"]["TRUST"] * sd["SERV"] / sd["LOY"],
            "std|SERV -> SAT -> LOY": lambda C, sd: C["SAT"]["SERV"] * C["LOY"]["SAT"] * sd["SERV"] / sd["LOY"],
        }

    specs["p4"] = {"constructs": ["SERV", "TRUST", "SAT", "LOY"], "metric": "unstandardized", "terms": {}, "rule": "percentiles", "equations": {"TRUST": ["SERV"], "SAT": ["SERV"], "LOY": ["SERV", "TRUST", "SAT"]}, "quantities": q4, "seed": 3, "B": 500}

    def q6(c, probe, sd0):
        return {
            "ind|SERV -> TRUST -> LOY": lambda C, sd: C["TRUST"]["SERV"] * C["LOY"]["TRUST"],
            "ind|SERV -> TRUST -> SAT -> LOY": lambda C, sd: C["TRUST"]["SERV"] * C["SAT"]["TRUST"] * C["LOY"]["SAT"],
            "ind|SERV -> SAT -> LOY": lambda C, sd: C["SAT"]["SERV"] * C["LOY"]["SAT"],
            "ind|TRUST -> SAT -> LOY": lambda C, sd: C["SAT"]["TRUST"] * C["LOY"]["SAT"],
        }

    specs["p6"] = {"constructs": ["SERV", "TRUST", "SAT", "LOY"], "metric": "unstandardized", "terms": {}, "rule": "percentiles", "equations": {"TRUST": ["SERV"], "SAT": ["SERV", "TRUST"], "LOY": ["SERV", "TRUST", "SAT"]}, "quantities": q6, "seed": 4, "B": 300}

    def q7(c, probe, sd0):
        out = {}
        for w in probe("IMAGE"):
            out[f"cind|{w:.6f}"] = (lambda w: lambda C, sd: (C["SAT"]["PRICE"] + C["SAT"]["PxI"] * w) * C["LOY"]["SAT"])(w)
        out["index|IMAGE"] = lambda C, sd: C["SAT"]["PxI"] * C["LOY"]["SAT"]
        return out

    specs["p7"] = {
        "constructs": ["PRICE", "IMAGE", "SAT", "LOY"],
        "metric": "meanCentered",
        "terms": {"PxI": ["PRICE", "IMAGE"]},
        "rule": "percentiles",
        "equations": {"SAT": ["PRICE", "IMAGE", "PxI"], "LOY": ["PRICE", "SAT"]},
        "highest": {"SAT": ["PxI"]},
        "cond": {"PRICE->SAT": ("SAT", "PRICE", [("PxI", ["IMAGE"])])},
        "quantities": q7,
        "probeVars": ["IMAGE"],
        "seed": 8,
        "B": 400,
    }
    specs["p1d"] = {
        "constructs": ["SAT", "GROUP", "LOY"],
        "metric": "unstandardized",
        "terms": {"SxG": ["SAT", "GROUP"]},
        "rule": "meanSd",
        "hc": "HC3",
        "equations": {"LOY": ["SAT", "GROUP", "SxG"]},
        "highest": {"LOY": ["SxG"]},
        "cond": {"SAT->LOY": ("LOY", "SAT", [("SxG", ["GROUP"])])},
        "quantities": lambda c, p, s: {},
        "probeVars": ["GROUP"],
        "seed": 1,
        "B": 10,
    }
    specs["p3"] = {
        "constructs": ["SAT", "TRUST", "IMAGE", "LOY"],
        "metric": "standardized",
        "terms": {"SxTxI": ["SAT", "TRUST", "IMAGE"], "SxT": ["SAT", "TRUST"], "SxI": ["SAT", "IMAGE"], "TxI": ["TRUST", "IMAGE"]},
        "rule": "meanSd",
        "equations": {"LOY": ["SAT", "TRUST", "IMAGE", "SxTxI", "SxT", "SxI", "TxI"]},
        "highest": {"LOY": ["SxTxI"]},
        "cond": {"SAT->LOY": ("LOY", "SAT", [("SxTxI", ["TRUST", "IMAGE"]), ("SxT", ["TRUST"]), ("SxI", ["IMAGE"])])},
        "quantities": lambda c, p, s: {},
        "probeVars": ["TRUST", "IMAGE"],
        "seed": 1,
        "B": 10,
    }
    return specs


# ---------------------------------------------------------------- GSCA

GSCA_MODEL = [("SERV", "B"), ("PRICE", "B"), ("IMAGE", "B"), ("TRUST", "A"), ("SAT", "A"), ("VAL", "A"), ("LOY", "A")]


def gsca_case(header, Xraw, modes, maxit=3000, tol=1e-7, ix=None, ref_w=None):
    names = [c for c, _ in GSCA_MODEL]
    inds = [i for c in names for i in RETAIL[c]]
    X = Xraw[:, [header.index(i) for i in inds]].copy()
    X[X == -99] = np.nan
    m = np.nanmean(X, axis=0)
    r, c = np.where(np.isnan(X))
    X[r, c] = m[c]
    if ix is not None:
        X = X[ix]
    n, p = X.shape
    Z = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1) / math.sqrt(n - 1)
    blocks = []
    k = 0
    for cn in names:
        blocks.append(list(range(k, k + len(RETAIL[cn]))))
        k += len(RETAIL[cn])
    J = len(names)
    pred = {j: [names.index(a) for a, b in RETAIL_PATHS if b == names[j]] for j in range(J)}
    meas = [(kk, j) for j in range(J) if modes[j] == "A" for kk in blocks[j]]
    R = len(meas)
    T = R + J
    W = np.zeros((p, J))
    for j in range(J):
        w = np.ones(len(blocks[j]))
        W[blocks[j], j] = w / np.linalg.norm(Z[:, blocks[j]] @ w)

    def Vmat(W):
        V = np.zeros((p, T))
        for t, (kk, j) in enumerate(meas):
            V[kk, t] = 1
        V[:, R:] = W
        return V

    free = np.zeros((J, T), dtype=bool)
    for t, (kk, j) in enumerate(meas):
        free[j, t] = True
    for q in range(J):
        for a in pred[q]:
            free[a, R + q] = True

    def stepA(W):
        G = Z @ W
        Psi = Z @ Vmat(W)
        A = np.zeros((J, T))
        for t in range(T):
            F = np.where(free[:, t])[0]
            if len(F):
                A[F, t] = np.linalg.lstsq(G[:, F], Psi[:, t], rcond=None)[0]
        return A

    A = stepA(W)
    it = 0
    conv = False
    while it < maxit:
        it += 1
        change = 0.0
        for q in range(J):
            beta = A[q].copy()
            beta[R + q] -= 1
            Wm = W.copy()
            Wm[:, q] = 0
            Vm = Vmat(W)
            Vm[:, R + q] = 0
            ZM = Z @ (Vm - Wm @ A)
            Zq = Z[:, blocks[q]]
            design = np.kron(beta.reshape(-1, 1), Zq)
            w = np.linalg.lstsq(design, ZM.reshape(-1, order="F"), rcond=None)[0]
            w = w / np.linalg.norm(Zq @ w)
            change += np.abs(w - W[blocks[q], q]).sum()
            W[blocks[q], q] = w
        A = stepA(W)
        if change < tol:
            conv = True
            break
    # orientation
    for j in range(J):
        if (Z[:, blocks[j]].T @ (Z @ W[:, j])).sum() < 0:
            W[:, j] = -W[:, j]
    if ref_w is not None:
        for j in range(J):
            if W[:, j] @ ref_w[:, j] < 0:
                W[:, j] = -W[:, j]
    A = stepA(W)
    V = Vmat(W)
    E = Z @ V - Z @ W @ A
    fit = 1 - (E ** 2).sum() / ((Z @ V) ** 2).sum()
    G = Z @ W
    Phi = G.T @ G
    Bm = np.zeros((J, J))
    r2 = {}
    for q in range(J):
        if pred[q]:
            Bm[pred[q], q] = A[pred[q], R + q]
            res = G[:, q] - G[:, pred[q]] @ Bm[pred[q], q]
            r2[names[q]] = 1 - (res ** 2).sum()
    fitM = 1 - (E[:, :R] ** 2).sum() / R if R else float("nan")
    endo = [q for q in range(J) if pred[q]]
    fitS = 1 - sum((E[:, R + q] ** 2).sum() for q in endo) / len(endo)
    nW = sum(len(b) for b in blocks)
    G_free = nW + R + sum(len(pred[q]) for q in range(J))
    d0 = n * p
    afit = 1 - (1 - fit) * d0 / (d0 - G_free)
    # implied correlations of the composite model (loadings on own construct, implied construct correlations)
    S = Z.T @ Z
    lam = np.zeros(p)
    blk = np.zeros(p, dtype=int)
    for j in range(J):
        for t, kk in enumerate(blocks[j]):
            blk[kk] = j
            lam[kk] = A[j, meas.index((kk, j))] if modes[j] == "A" else (S[kk] @ W[:, j])
    # implied construct correlations: (I - B')^-1 Psi (I - B')^-T, Psi = exogenous correlations and 1 - R2
    Psi = np.zeros((J, J))
    exo = [j for j in range(J) if not pred[j]]
    for a in exo:
        for b in exo:
            Psi[a, b] = Phi[a, b]
    for q in range(J):
        if pred[q]:
            Psi[q, q] = 1 - r2[names[q]]
    Minv = np.linalg.inv(np.eye(J) - Bm.T)
    Ci = Minv @ Psi @ Minv.T
    Sig = np.zeros((p, p))
    for a in range(p):
        for b in range(p):
            if a == b:
                Sig[a, b] = 1
            elif blk[a] != blk[b]:
                Sig[a, b] = lam[a] * Ci[blk[a], blk[b]] * lam[b]
            else:
                Sig[a, b] = lam[a] * lam[b] if modes[blk[a]] == "A" else S[a, b]
    D = S - Sig
    gfi = 1 - (D ** 2).sum() / (S ** 2).sum()
    srmr = math.sqrt((np.tril(D) ** 2).sum() / (p * (p + 1) / 2))
    load = {}
    wts = {}
    for j in range(J):
        for kk in blocks[j]:
            wts[f"{inds[kk]} -> {names[j]}"] = W[kk, j]
            if modes[j] == "A":
                load[f"{inds[kk]} <- {names[j]}"] = A[j, meas.index((kk, j))]
    return {
        "iterations": it,
        "converged": conv,
        "fit": fit,
        "afit": afit,
        "fitM": fitM,
        "fitS": fitS,
        "gfi": gfi,
        "srmr": srmr,
        "paths": {f"{names[a]} -> {names[q]}": Bm[a, q] for q in range(J) for a in pred[q]},
        "r2": r2,
        "loadings": load,
        "weights": wts,
        "_W": W,
    }


# ---------------------------------------------------------------- PCA (ports of R's varimax / promax)

def r_varimax(x, normalize=True, eps=1e-12, gamma=1.0):
    nc = x.shape[1]
    if nc < 2:
        return x, np.eye(1)
    if normalize:
        sc = np.sqrt((x ** 2).sum(axis=1))
        x = x / sc[:, None]
    p = x.shape[0]
    TT = np.eye(nc)
    d = 0.0
    for _ in range(1000):
        z = x @ TT
        B = x.T @ (z ** 3 - z @ np.diag((z ** 2).sum(axis=0)) * gamma / p)
        u, s, vt = np.linalg.svd(B)
        TT = u @ vt
        dpast = d
        d = s.sum()
        if d < dpast * (1 + eps):
            break
    z = x @ TT
    if normalize:
        z = z * sc[:, None]
    return z, TT


def r_promax(x, m=4):
    xx, rot = r_varimax(x)
    Q = xx * np.abs(xx) ** (m - 1)
    U = np.linalg.lstsq(xx, Q, rcond=None)[0]
    d = np.diag(np.linalg.inv(U.T @ U))
    U = U @ np.diag(np.sqrt(d))
    z = xx @ U
    U = rot @ U
    return z, np.linalg.inv(U.T @ U)


def pca_case(header, Xraw, rotation, m_fixed=None):
    inds = [i for c in ("SERV", "PRICE", "IMAGE", "TRUST", "SAT", "LOY") for i in RETAIL[c]]
    X = Xraw[:, [header.index(i) for i in inds]].copy()
    X[X == -99] = np.nan
    m = np.nanmean(X, axis=0)
    r, c = np.where(np.isnan(X))
    X[r, c] = m[c]
    n, p = X.shape
    R = np.corrcoef(X, rowvar=False)
    vals, vecs = np.linalg.eigh(R)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = int((vals > 1).sum()) if m_fixed is None else m_fixed
    L = vecs[:, :k] * np.sqrt(vals[:k])
    L = L * np.where(L.sum(axis=0) < 0, -1, 1)
    out = {"eigen": vals.tolist(), "m": k, "loadings": L.tolist(), "communalities": (L ** 2).sum(axis=1).tolist()}
    Rinv = np.linalg.inv(R)
    if rotation in ("varimax", "quartimax"):
        z, _ = r_varimax(L, gamma=1.0 if rotation == "varimax" else 0.0)
        z = z * np.where(z.sum(axis=0) < 0, -1, 1)
        out["rotated"] = z.tolist()
        out["scores"] = (Rinv @ z).tolist()
    elif rotation == "promax":
        z, Phi = r_promax(L)
        sg = np.where(z.sum(axis=0) < 0, -1, 1)
        z = z * sg
        Phi = Phi * np.outer(sg, sg)
        out["rotated"] = z.tolist()
        out["phi"] = Phi.tolist()
        out["structure"] = (z @ Phi).tolist()
        out["scores"] = (Rinv @ z @ Phi).tolist()
    else:
        out["scores"] = (Rinv @ L).tolist()
    # KMO, Bartlett
    P = -Rinv / np.sqrt(np.outer(np.diag(Rinv), np.diag(Rinv)))
    off = ~np.eye(p, dtype=bool)
    r2 = (R[off] ** 2).sum()
    q2 = (P[off] ** 2).sum()
    out["kmo"] = r2 / (r2 + q2)
    out["msa"] = [((R[i, off[i]] ** 2).sum()) / ((R[i, off[i]] ** 2).sum() + (P[i, off[i]] ** 2).sum()) for i in range(p)]
    chi2 = -(n - 1 - (2 * p + 5) / 6) * np.linalg.slogdet(R)[1]
    out["bartlett"] = [chi2, p * (p - 1) / 2, stats.chi2.sf(chi2, p * (p - 1) / 2)]
    return out


def main():
    header, Xraw = load_csv(sys.argv[1])
    out = {"regression": regression_case(header, Xraw), "logistic": logistic_case(header, Xraw)}
    out["process"] = {k: process_case(header, Xraw, s) for k, s in process_specs().items()}
    modes_mixed = [m for _, m in GSCA_MODEL]
    g_mixed = gsca_case(header, Xraw, modes_mixed)
    g_all_a = gsca_case(header, Xraw, ["A"] * 7)
    # GSCA bootstrap (paths), signs aligned with the original weights
    seed, Bn = 13, 30
    n = Xraw.shape[0]
    boot = []
    for b in range(Bn):
        ix = draw(seed, b, n)
        gb = gsca_case(header, Xraw, modes_mixed, ix=ix, ref_w=g_mixed["_W"])
        boot.append(gb["paths"])
    for g in (g_mixed, g_all_a):
        g.pop("_W")
    out["gsca"] = {"mixed": g_mixed, "allA": g_all_a, "boot": boot, "seed": seed, "B": Bn}
    out["pca"] = {rot: pca_case(header, Xraw, rot) for rot in ("none", "varimax", "quartimax", "promax")}
    out["pca"]["fixed3"] = pca_case(header, Xraw, "varimax", 3)
    with open(sys.argv[2], "w") as fh:
        json.dump(out, fh, default=float)


if __name__ == "__main__":
    main()
