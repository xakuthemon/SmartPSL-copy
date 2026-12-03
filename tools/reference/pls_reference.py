"""Independent reference implementation (NumPy / SciPy) used to validate the TypeScript engine.

It is deliberately written differently from the engine: the engine works on the indicator
correlation matrix, this script works on the standardized data matrix (OLS on scores,
residual data for rms_theta, regression-based VIF, numpy inverse for total effects, ...).
It is NOT a substitute for SmartPLS golden files; it guards against implementation errors.

Usage: python3 -I pls_reference.py <data.csv> <out.json>
"""
import json
import math
import sys

import numpy as np
from scipy import stats

CONSTRUCTS = [
    ("SERV", "B", ["serv_1", "serv_2", "serv_3", "serv_4", "serv_5"]),
    ("PRICE", "B", ["price_1", "price_2", "price_3", "price_4"]),
    ("IMAGE", "B", ["img_1", "img_2", "img_3"]),
    ("TRUST", "A", ["trust_1", "trust_2", "trust_3", "trust_4"]),
    ("SAT", "A", ["sat_1", "sat_2", "sat_3"]),
    ("VAL", "A", ["val_1"]),
    ("LOY", "A", ["loy_1", "loy_2", "loy_3"]),
]
PATHS = [
    ("SERV", "TRUST"), ("IMAGE", "TRUST"),
    ("SERV", "SAT"), ("PRICE", "SAT"), ("TRUST", "SAT"),
    ("PRICE", "VAL"), ("SAT", "VAL"),
    ("TRUST", "LOY"), ("SAT", "LOY"), ("VAL", "LOY"),
]


def load_csv(path):
    with open(path) as fh:
        header = fh.readline().strip().split(",")
        rows = [[float(x) for x in line.strip().split(",")] for line in fh if line.strip()]
    X = np.array(rows)
    return header, X


class Model:
    def __init__(self, constructs, paths, header):
        self.names = [c[0] for c in constructs]
        self.modes = [c[1] for c in constructs]
        self.ind_names = []
        for c in constructs:
            for i in c[2]:
                if i not in self.ind_names:
                    self.ind_names.append(i)
        self.blocks = [[self.ind_names.index(i) for i in c[2]] for c in constructs]
        self.cols = [header.index(i) for i in self.ind_names]
        self.J = len(constructs)
        self.paths = [(self.names.index(a), self.names.index(b)) for a, b in paths]
        self.pred = [[a for a, b in self.paths if b == j] for j in range(self.J)]
        self.succ = [[b for a, b in self.paths if a == j] for j in range(self.J)]


def prepare(Xraw, treatment):
    X = Xraw.copy()
    X[X == -99] = np.nan
    if treatment == "casewise":
        keep = ~np.isnan(X).any(axis=1)
        return X[keep]
    if treatment == "mean":
        m = np.nanmean(X, axis=0)
        idx = np.where(np.isnan(X))
        X[idx] = np.take(m, idx[1])
        return X
    return X  # pairwise keeps NaN


def standardize(X):
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


def pls_data(Z, M, scheme="path", maxit=3000, tol=1e-7):
    """Lohmöller PLS on standardized data Z (complete)."""
    n = Z.shape[0]
    W = [np.ones(len(b)) for b in M.blocks]
    W = [w / (Z[:, b] @ w).std(ddof=1) for b, w in zip(M.blocks, W)]
    it_done = 0
    if scheme == "pca":
        W = []
        for b in M.blocks:
            if len(b) == 1:
                W.append(np.ones(1))
                continue
            _, _, vt = np.linalg.svd(Z[:, b], full_matrices=False)
            v = vt[0]
            if v.sum() < 0:
                v = -v
            W.append(v / (Z[:, b] @ v).std(ddof=1))
    elif maxit > 0:
        for it in range(1, maxit + 1):
            Y = np.column_stack([Z[:, b] @ w for b, w in zip(M.blocks, W)])
            R = np.corrcoef(Y, rowvar=False)
            E = np.zeros((M.J, M.J))
            for j in range(M.J):
                P, Su = M.pred[j], M.succ[j]
                if scheme == "path":
                    if P:
                        coef, *_ = np.linalg.lstsq(Y[:, P], Y[:, j], rcond=None)
                        E[P, j] = coef
                    for s in Su:
                        E[s, j] = R[s, j]
                else:
                    for i in P + Su:
                        E[i, j] = R[i, j] if scheme == "factor" else np.sign(R[i, j])
            Zin = Y @ E
            new = []
            for j, b in enumerate(M.blocks):
                Xb = Z[:, b]
                if M.modes[j] == "A" or len(b) == 1:
                    w = Xb.T @ Zin[:, j] / (n - 1)
                else:
                    w, *_ = np.linalg.lstsq(Xb, Zin[:, j], rcond=None)
                new.append(w / (Xb @ w).std(ddof=1))
            change = sum(np.abs(a - c).sum() for a, c in zip(new, W))
            W = new
            it_done = it
            if change < tol:
                break
    Y = np.column_stack([Z[:, b] @ w for b, w in zip(M.blocks, W)])
    return W, Y, it_done


def ols(y, X):
    """OLS with intercept; returns slopes, R2, residuals."""
    A = np.column_stack([np.ones(len(y)), X]) if X.shape[1] else np.ones((len(y), 1))
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))
    return coef[1:], r2, res


def specific_paths(M):
    out = []

    def walk(path):
        for nx in M.succ[path[-1]]:
            p = path + [nx]
            if len(p) >= 3:
                out.append(p)
            walk(p)

    for s in range(M.J):
        walk([s])
    return out


def results(Z, M, W, Y, S_override=None):
    n = Z.shape[0]
    J = M.J
    names = M.names
    S = np.corrcoef(Z, rowvar=False) if S_override is None else S_override
    cross = np.array([[np.corrcoef(Z[:, k], Y[:, j])[0, 1] for j in range(J)] for k in range(Z.shape[1])])
    out = {"paths": {}, "r2": {}, "r2adj": {}, "f2": {}, "innerVif": {}, "loadings": {}, "weights": {},
           "crossLoadings": {}, "outerVif": {}, "alpha": {}, "rhoA": {}, "rhoC": {}, "ave": {},
           "htmt": {}, "htmt2": {}, "fl": {}, "totalEffects": {}, "totalIndirect": {}, "specific": {},
           "bic": {}, "aic": {}, "gm": {}, "lvCorr": {}}
    B = np.zeros((J, J))
    r2 = {}
    for j in range(J):
        P = M.pred[j]
        if not P:
            continue
        coef, R2, res = ols(Y[:, j], Y[:, P])
        for i, c in zip(P, coef):
            B[i, j] = c
            out["paths"][f"{names[i]} -> {names[j]}"] = c
        r2[j] = R2
        k = len(P)
        out["r2"][names[j]] = R2
        out["r2adj"][names[j]] = 1 - (1 - R2) * (n - 1) / (n - k - 1)
        for i in P:
            rest = [x for x in P if x != i]
            _, R2x, _ = ols(Y[:, j], Y[:, rest]) if rest else (None, 0.0, None)
            out["f2"][f"{names[i]} -> {names[j]}"] = (R2 - R2x) / (1 - R2)
            if k == 1:
                vif = 1.0
            else:
                _, r2i, _ = ols(Y[:, i], Y[:, rest])
                vif = 1 / (1 - r2i)
            out["innerVif"][f"{names[i]} -> {names[j]}"] = vif
        sse = res @ res
        out["bic"][names[j]] = n * math.log(sse / n) + (k + 1) * math.log(n)
        out["aic"][names[j]] = n * math.log(sse / n) + 2 * (k + 1)
        desc = set()
        stack = list(M.succ[j])
        while stack:
            x = stack.pop()
            if x not in desc:
                desc.add(x)
                stack += M.succ[x]
        sat = [i for i in range(J) if i != j and i not in desc]
        _, _, res_sat = ols(Y[:, j], Y[:, sat])
        s2 = (res_sat @ res_sat) / (n - len(sat) - 1)
        out["gm"][names[j]] = sse / s2 + (k + 1) * math.log(n)
    T = np.linalg.inv(np.eye(J) - B) - np.eye(J)
    reach = T != 0
    for i in range(J):
        for j in range(J):
            if abs(T[i, j]) > 0:
                out["totalEffects"][f"{names[i]} -> {names[j]}"] = T[i, j]
    for p in specific_paths(M):
        v = 1.0
        for a, b in zip(p[:-1], p[1:]):
            v *= B[a, b]
        out["specific"][" -> ".join(names[x] for x in p)] = v
        key = f"{names[p[0]]} -> {names[p[-1]]}"
        out["totalIndirect"][key] = out["totalIndirect"].get(key, 0.0) + v
    for j, b in enumerate(M.blocks):
        for t, k in enumerate(b):
            ind = M.ind_names[k]
            out["loadings"][f"{ind} <- {names[j]}"] = cross[k, j]
            out["weights"][f"{ind} -> {names[j]}"] = W[j][t]
            if len(b) == 1:
                out["outerVif"][ind] = 1.0
            else:
                rest = [x for x in b if x != k]
                _, r2k, _ = ols(Z[:, k], Z[:, rest])
                out["outerVif"][ind] = 1 / (1 - r2k)
    for k in range(Z.shape[1]):
        for j in range(J):
            out["crossLoadings"][f"{M.ind_names[k]}|{names[j]}"] = cross[k, j]
    lam = {j: np.array([cross[k, j] for k in b]) for j, b in enumerate(M.blocks)}
    for j, b in enumerate(M.blocks):
        if M.modes[j] != "A":
            continue
        K = len(b)
        if K == 1:
            a = ra = rc = av = 1.0
        else:
            Xb = Z[:, b]
            a = K / (K - 1) * (1 - Xb.var(axis=0, ddof=1).sum() / Xb.sum(axis=1).var(ddof=1))
            w = W[j]
            Sb = S[np.ix_(b, b)]
            num = w @ (Sb - np.diag(np.diag(Sb))) @ w
            ww = np.outer(w, w)
            den = w @ (ww - np.diag(np.diag(ww))) @ w
            ra = (w @ w) ** 2 * num / den
            l = lam[j]
            rc = l.sum() ** 2 / (l.sum() ** 2 + (1 - l ** 2).sum())
            av = (l ** 2).mean()
        out["alpha"][names[j]] = a
        out["rhoA"][names[j]] = ra
        out["rhoC"][names[j]] = rc
        out["ave"][names[j]] = av
    refl = [j for j in range(J) if M.modes[j] == "A"]
    absS = np.abs(S)

    def mono(b, geo):
        v = [absS[a, c] for x, a in enumerate(b) for c in b[x + 1:]]
        if not v:
            return 1.0
        return float(np.exp(np.mean(np.log(v)))) if geo else float(np.mean(v))

    for x, i in enumerate(refl):
        for j in refl[:x]:
            het = absS[np.ix_(M.blocks[i], M.blocks[j])].ravel()
            out["htmt"][f"{names[i]} <-> {names[j]}"] = het.mean() / math.sqrt(mono(M.blocks[i], False) * mono(M.blocks[j], False))
            out["htmt2"][f"{names[i]} <-> {names[j]}"] = float(np.exp(np.log(het).mean())) / math.sqrt(mono(M.blocks[i], True) * mono(M.blocks[j], True))
    R = np.corrcoef(Y, rowvar=False)
    for i in range(J):
        for j in range(i):
            out["lvCorr"][f"{names[i]} <-> {names[j]}"] = R[i, j]
        if M.modes[i] == "A":
            out["fl"][names[i]] = math.sqrt(out["ave"][names[i]])
    # model fit
    p = Z.shape[1]
    blk = [-1] * p
    for j, b in enumerate(M.blocks):
        for k in b:
            if blk[k] < 0:
                blk[k] = j

    def implied(Rc):
        Sig = np.zeros((p, p))
        for k in range(p):
            for l in range(p):
                a, c = blk[k], blk[l]
                if k == l:
                    Sig[k, l] = 1.0
                elif a != c:
                    Sig[k, l] = cross[k, a] * Rc[a, c] * cross[l, c]
                elif M.modes[a] == "A":
                    Sig[k, l] = cross[k, a] * cross[l, a]
                else:
                    Sig[k, l] = S[k, l]
        return Sig

    exo = [j for j in range(J) if not M.pred[j]]
    Psi = np.zeros((J, J))
    for i in exo:
        for j in exo:
            Psi[i, j] = R[i, j]
    for j in range(J):
        if M.pred[j]:
            Psi[j, j] = 1 - r2[j]
    Minv = np.linalg.inv(np.eye(J) - B.T)
    Rest = Minv @ Psi @ Minv.T
    fit = {}
    for label, Sig in (("saturated", implied(R)), ("estimated", implied(Rest))):
        D = S - Sig
        tri = np.tril_indices(p)
        srmr = math.sqrt((D[tri] ** 2).mean())
        duls = 0.5 * (D ** 2).sum()
        ev = np.linalg.eigvals(np.linalg.solve(S, Sig)).real
        dg = 0.5 * (np.log(ev) ** 2).sum() if (ev > 0).all() else float("nan")
        s1, ld_sig = np.linalg.slogdet(Sig)
        s2, ld_s = np.linalg.slogdet(S)
        if s1 > 0 and s2 > 0:
            fml = ld_sig + np.trace(S @ np.linalg.inv(Sig)) - ld_s - p
            chi = (n - 1) * fml
            nfi = 1 - chi / ((n - 1) * (-ld_s))
        else:
            chi = nfi = float("nan")
        fit[label] = {"srmr": srmr, "dUls": duls, "dG": dg, "chiSquare": chi, "nfi": nfi}
    out["fit"] = fit
    # rms_theta from residual data
    E = []
    for j, b in enumerate(M.blocks):
        if M.modes[j] == "A":
            for k in b:
                E.append(Z[:, k] - cross[k, j] * Y[:, j])
    E = np.column_stack(E)
    Th = np.cov(E, rowvar=False, ddof=1)
    q = Th.shape[0]
    low = Th[np.tril_indices(q, -1)]
    out["rmsTheta"] = math.sqrt((low ** 2).mean())
    bmin = min(abs(v) for v in out["paths"].values())
    out["minSample"] = {"betaMin": bmin, "nMin": math.ceil((2.486 / bmin) ** 2)}
    return out


def cvm(x):
    x = np.sort(x)
    n = len(x)
    pz = stats.norm.cdf((x - x.mean()) / x.std(ddof=1))
    w = 1 / (12 * n) + ((pz - (2 * np.arange(1, n + 1) - 1) / (2 * n)) ** 2).sum()
    ww = (1 + 0.5 / n) * w
    if ww < 0.0275:
        pv = 1 - math.exp(-13.953 + 775.5 * ww - 12542.61 * ww ** 2)
    elif ww < 0.051:
        pv = 1 - math.exp(-5.903 + 179.546 * ww - 1515.29 * ww ** 2)
    elif ww < 0.092:
        pv = math.exp(0.886 - 31.62 * ww + 10.897 * ww ** 2)
    elif ww < 1.1:
        pv = math.exp(1.111 - 34.242 * ww + 12.832 * ww ** 2)
    else:
        pv = 7.37e-10
    return w, pv


# ---- RNG replication (xoshiro256** + splitmix64), must match src/stats/rng.ts
MASK = (1 << 64) - 1


def splitmix64(state):
    s = (state + 0x9E3779B97F4A7C15) & MASK
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return s, z ^ (z >> 31)


class Xoshiro:
    def __init__(self, seed):
        s = seed & MASK
        self.s = []
        for _ in range(4):
            s, z = splitmix64(s)
            self.s.append(z)

    @staticmethod
    def rotl(x, k):
        return ((x << k) | (x >> (64 - k))) & MASK

    def next(self):
        s = self.s
        result = (self.rotl((s[1] * 5) & MASK, 7) * 9) & MASK
        t = (s[1] << 17) & MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = self.rotl(s[3], 45)
        return result

    def next_int(self, n):
        return int(((self.next() >> 11) / 9007199254740992.0) * n)


def stream_seed(base, stream):
    mixed = (base ^ (((stream + 1) * 0xD1342543DE82EF95) & MASK)) & MASK
    return splitmix64(mixed)[1]


def flat_params(res):
    keys = {}
    for g in ("paths", "totalIndirect", "specific", "totalEffects", "loadings", "weights", "r2", "r2adj", "f2", "alpha", "rhoA", "rhoC", "ave", "htmt"):
        for k, v in res[g].items():
            if g in ("alpha", "rhoA", "rhoC", "ave") and v == 1.0:
                continue
            keys[f"{g}|{k}"] = v
    return keys


def main():
    data_path, out_path = sys.argv[1], sys.argv[2]
    header, Xraw = load_csv(data_path)
    M = Model(CONSTRUCTS, PATHS, header)
    Xall = Xraw[:, M.cols]
    out = {"scenarios": {}}
    scen = {
        "path_mean": ("path", "mean", None),
        "factor_mean": ("factor", "mean", None),
        "centroid_mean": ("centroid", "mean", None),
        "pca_mean": ("pca", "mean", None),
        "path_casewise": ("path", "casewise", None),
        "sumscores_mean": ("path", "mean", 0),
        "reflective_path_mean": ("path", "mean", "reflective"),
    }
    for key, (scheme, treat, extra) in scen.items():
        Mx = M
        if extra == "reflective":
            Mx = Model([(c, "A", i) for c, _, i in CONSTRUCTS], PATHS, header)
        X = prepare(Xall, treat)
        Z = standardize(X)
        W, Y, its = pls_data(Z, Mx, scheme, maxit=0 if extra == 0 else 3000)
        res = results(Z, Mx, W, Y)
        res["n"] = Z.shape[0]
        res["iterations"] = its
        res["scoresHead"] = {Mx.names[j]: Y[:5, j].tolist() for j in range(Mx.J)}
        out["scenarios"][key] = res
    # descriptives on raw data (missing excluded)
    desc = {}
    X = Xall.copy()
    X[X == -99] = np.nan
    for k, name in enumerate(M.ind_names):
        v = X[:, k][~np.isnan(X[:, k])]
        w, pv = cvm(v)
        desc[name] = {
            "missing": int(np.isnan(X[:, k]).sum()), "mean": v.mean(), "median": float(np.median(v)),
            "min": v.min(), "max": v.max(), "sd": v.std(ddof=1),
            "excessKurtosis": stats.kurtosis(v, fisher=True, bias=False), "skewness": stats.skew(v, bias=False),
            "cvmStatistic": w, "cvmPValue": pv,
        }
    out["descriptives"] = desc
    # pairwise correlations of raw data with missing values
    pw = {}
    for a in range(len(M.ind_names)):
        for b in range(a):
            m = ~np.isnan(X[:, a]) & ~np.isnan(X[:, b])
            pw[f"{M.ind_names[a]}|{M.ind_names[b]}"] = np.corrcoef(X[m, a], X[m, b])[0, 1]
    out["pairwiseCorrelations"] = pw
    # bootstrap (B = 40, seed 7, path scheme, mean replacement)
    Xp = prepare(Xall, "mean")
    n = Xp.shape[0]
    B, seed = 40, 7
    samples = []
    for b in range(B):
        rng = Xoshiro(stream_seed(seed, b))
        idx = [rng.next_int(n) for _ in range(n)]
        Zb = standardize(Xp[idx])
        Wb, Yb, _ = pls_data(Zb, M, "path")
        samples.append(flat_params(results(Zb, M, Wb, Yb)))
    Z0 = standardize(Xp)
    W0, Y0, _ = pls_data(Z0, M, "path")
    orig = flat_params(results(Z0, M, W0, Y0))
    boot = {}
    for key, o in orig.items():
        v = np.array([s[key] for s in samples])
        m = v.mean()
        sd = v.std(ddof=1)
        t = abs(o / sd)
        p = 2 * stats.t.sf(t, B - 1)
        lo, hi = np.quantile(v, [0.025, 0.975])
        z0 = stats.norm.ppf((v < o).mean())
        blo, bhi = np.quantile(v, [stats.norm.cdf(2 * z0 + stats.norm.ppf(0.025)), stats.norm.cdf(2 * z0 + stats.norm.ppf(0.975))])
        boot[key] = {"original": o, "mean": m, "sd": sd, "t": t, "p": p, "ciLow": lo, "ciHigh": hi, "bcLow": blo, "bcHigh": bhi}
    out["bootstrap"] = {"B": B, "seed": seed, "params": boot, "firstIndices": [Xoshiro(stream_seed(seed, 0)).next_int(n) for _ in range(1)]}
    rng = Xoshiro(stream_seed(seed, 0))
    out["bootstrap"]["firstIndices"] = [rng.next_int(n) for _ in range(10)]
    # distribution checks
    out["distributions"] = {
        "normCdf": [[x, stats.norm.cdf(x)] for x in (-8, -3.5, -1.96, -0.5, 0, 0.3, 1.645, 2.5, 6)],
        "normPpf": [[q, stats.norm.ppf(q)] for q in (1e-10, 0.001, 0.025, 0.05, 0.3, 0.5, 0.8, 0.975, 0.999999)],
        "tTwoTailed": [[t, df, 2 * stats.t.sf(abs(t), df)] for t, df in ((2.1, 5), (1.96, 29), (0.5, 9999), (3.2, 4999), (10.0, 99), (1.0, 1))],
        "tPpf": [[q, df, stats.t.ppf(q, df)] for q, df in ((0.975, 5), (0.95, 29), (0.025, 9999))],
        "chi2Cdf": [[x, df, stats.chi2.cdf(x, df)] for x, df in ((3.84, 1), (10.0, 5), (150.0, 120), (0.5, 3))],
        "fSf": [[f, d1, d2, stats.f.sf(f, d1, d2)] for f, d1, d2 in ((4.0, 3, 50), (1.2, 10, 200))],
    }
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
