"""Phase-2 reference (NumPy / SciPy): PLSc, two-stage / product-indicator / orthogonalizing moderation,
quadratic effects, higher-order constructs, Gaussian copulas, IPMA and two small bootstraps.

Built on the data-matrix PLS implementation of pls_reference.py; every stage is computed from data
(scores, OLS on scores), independently of the engine's correlation-matrix code path.
It is NOT a substitute for SmartPLS golden files; it guards against implementation errors.

Usage: python3 -I phase2_reference.py <data.csv> <out.json>
"""
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pls_reference import (  # noqa: E402
    CONSTRUCTS, PATHS, Model, Xoshiro, load_csv, ols, pls_data, prepare, results, standardize, stream_seed,
)

TRUST = ["trust_1", "trust_2", "trust_3", "trust_4"]
SAT = ["sat_1", "sat_2", "sat_3"]
LOY = ["loy_1", "loy_2", "loy_3"]
SERV = ["serv_1", "serv_2", "serv_3", "serv_4", "serv_5"]
MAIN = [("TRUST", "A", TRUST), ("SAT", "A", SAT), ("VAL", "A", ["val_1"]), ("LOY", "A", LOY)]
MAIN_PATHS = [("TRUST", "SAT"), ("SAT", "LOY"), ("TRUST", "LOY"), ("VAL", "LOY")]


class Data:
    """Mean-replaced data with extra (derived) columns."""

    def __init__(self, header, X):
        self.header = list(header)
        self.X = X

    def col(self, name):
        return self.X[:, self.header.index(name)]

    def add(self, name, v):
        return Data(self.header + [name], np.column_stack([self.X, v]))

    def rows(self, idx):
        return Data(self.header, self.X[idx])


def estimate(D, constructs, paths):
    M = Model(constructs, paths, D.header)
    Z = standardize(D.X[:, M.cols])
    W, Y, _ = pls_data(Z, M, "path")
    return M, Z, W, Y


def score(M, Y, name):
    return Y[:, M.names.index(name)]


def plsc_results(Z, M, W, Y):
    """PLSc from data: correction factors from the indicator correlations, OLS on the corrected matrix."""
    S = np.corrcoef(Z, rowvar=False)
    R = np.corrcoef(Y, rowvar=False)
    J = M.J
    n = Z.shape[0]
    names = M.names
    cross = np.array([[np.corrcoef(Z[:, k], Y[:, j])[0, 1] for j in range(J)] for k in range(Z.shape[1])])
    rho = np.ones(J)
    lam = {}
    for j, b in enumerate(M.blocks):
        if M.modes[j] == "A" and len(b) >= 2:
            w = W[j]
            Sb = S[np.ix_(b, b)]
            num = w @ (Sb - np.diag(np.diag(Sb))) @ w
            ww = np.outer(w, w)
            den = w @ (ww - np.diag(np.diag(ww))) @ w
            rho[j] = (w @ w) ** 2 * num / den
            lam[j] = math.sqrt(num / den) * w
        else:
            lam[j] = cross[b, j]
    Rc = R / np.sqrt(np.outer(rho, rho))
    np.fill_diagonal(Rc, 1.0)
    out = {"paths": {}, "r2": {}, "r2adj": {}, "f2": {}, "loadings": {}, "rhoA": {}, "rhoC": {}, "ave": {},
           "lvCorr": {}, "totalEffects": {}}
    B = np.zeros((J, J))
    for j in range(J):
        P = M.pred[j]
        if not P:
            continue
        beta = np.linalg.solve(Rc[np.ix_(P, P)], Rc[P, j])
        r2 = float(beta @ Rc[P, j])
        for i, c in zip(P, beta):
            B[i, j] = c
            out["paths"][f"{names[i]} -> {names[j]}"] = c
        out["r2"][names[j]] = r2
        out["r2adj"][names[j]] = 1 - (1 - r2) * (n - 1) / (n - len(P) - 1)
        for i in P:
            rest = [x for x in P if x != i]
            r2x = float(np.linalg.solve(Rc[np.ix_(rest, rest)], Rc[rest, j]) @ Rc[rest, j]) if rest else 0.0
            out["f2"][f"{names[i]} -> {names[j]}"] = (r2 - r2x) / (1 - r2)
    T = np.linalg.inv(np.eye(J) - B) - np.eye(J)
    for i in range(J):
        for j in range(J):
            if abs(T[i, j]) > 0:
                out["totalEffects"][f"{names[i]} -> {names[j]}"] = T[i, j]
    for j, b in enumerate(M.blocks):
        for t, k in enumerate(b):
            out["loadings"][f"{M.ind_names[k]} <- {names[j]}"] = lam[j][t]
        if M.modes[j] == "A" and len(b) >= 2:
            l = lam[j]
            out["rhoA"][names[j]] = rho[j]
            out["rhoC"][names[j]] = l.sum() ** 2 / (l.sum() ** 2 + (1 - l ** 2).sum())
            out["ave"][names[j]] = (l ** 2).mean()
    for i in range(J):
        for j in range(i):
            out["lvCorr"][f"{names[i]} <-> {names[j]}"] = Rc[i, j]
    return out


def two_stage_term(D, main, main_paths, factors, term, targets):
    """Stage 1 main-effects model, product of stage-1 scores as single-item construct in stage 2."""
    M1, _, _, Y1 = estimate(D, main, main_paths)
    p = np.ones(D.X.shape[0])
    for f in factors:
        p = p * score(M1, Y1, f)
    D2 = D.add(term, p)
    cons = main + [(term, "A", [term])]
    paths = main_paths + [(term, t) for t in targets]
    M2, Z2, W2, Y2 = estimate(D2, cons, paths)
    res = results(Z2, M2, W2, Y2)
    sd = p.std(ddof=1)
    res["pathsStd"] = dict(res["paths"])
    for t in targets:
        k = f"{term} -> {t}"
        res["paths"][k] = res["pathsStd"][k] / sd
        res["totalEffects"][k] = res["paths"][k]
    res["termMean"] = p.mean()
    res["termSd"] = sd
    return res


def product_indicator_term(D, main, main_paths, factors, term, targets, orthogonalize):
    blocks = [next(c[2] for c in main if c[0] == f) for f in factors]
    Zs = {i: standardize(D.col(i)[:, None])[:, 0] for b in blocks for i in b}
    D2 = D
    names = []
    seen = set()
    for combo in itertools.product(*blocks):
        key = tuple(sorted(combo)) if len(set(factors)) == 1 else combo
        if key in seen:
            continue
        seen.add(key)
        v = np.prod([Zs[i] for i in combo], axis=0)
        if orthogonalize:
            regs = sorted(set(i for b in blocks for i in b), key=lambda x: [i for b in blocks for i in b].index(x))
            _, _, v = ols(v, np.column_stack([Zs[i] for i in regs]))
        name = " x ".join(combo)
        D2 = D2.add(name, v)
        names.append(name)
    cons = main + [(term, "A", names)]
    paths = main_paths + [(term, t) for t in targets]
    M2, Z2, W2, Y2 = estimate(D2, cons, paths)
    return results(Z2, M2, W2, Y2)


def hoc_models(approach, hoc_mode):
    """HOC REL with LOCs TRUST and SAT; SERV -> REL -> LOY <- VAL."""
    std = [("SERV", "A", SERV), ("TRUST", "A", TRUST), ("SAT", "A", SAT), ("VAL", "A", ["val_1"]), ("LOY", "A", LOY)]
    base_paths = [("SERV", "REL"), ("REL", "LOY"), ("VAL", "LOY")]
    rel_paths = [("REL", "TRUST"), ("REL", "SAT")] if hoc_mode == "A" else [("TRUST", "REL"), ("SAT", "REL")]
    ri = std[:3] + [("REL", hoc_mode, TRUST + SAT)] + std[3:]
    if approach == "repeatedIndicators":
        return [(ri, base_paths + rel_paths)]
    if approach == "extendedRepeatedIndicators":
        return [(ri, base_paths + rel_paths + [("SERV", "TRUST"), ("SERV", "SAT")])]
    stage2 = [("SERV", "A", SERV), ("REL", hoc_mode, ["TRUST", "SAT"]), ("VAL", "A", ["val_1"]), ("LOY", "A", LOY)]
    if approach == "embeddedTwoStage":
        return [(ri, base_paths + rel_paths), (stage2, base_paths)]
    stage1 = (std, [("SERV", "TRUST"), ("SERV", "SAT"), ("TRUST", "LOY"), ("SAT", "LOY"), ("VAL", "LOY")])
    return [stage1, (stage2, base_paths)]


def hoc_case(D, approach, hoc_mode):
    stages = hoc_models(approach, hoc_mode)
    if len(stages) == 1:
        M, Z, W, Y = estimate(D, *stages[0])
        return results(Z, M, W, Y)
    M1, Z1, W1, Y1 = estimate(D, *stages[0])
    D2 = D.add("TRUST", score(M1, Y1, "TRUST")).add("SAT", score(M1, Y1, "SAT"))
    M2, Z2, W2, Y2 = estimate(D2, *stages[1])
    res = results(Z2, M2, W2, Y2)
    res["stage1"] = results(Z1, M1, W1, Y1)
    return res


def copula_term(x):
    n = len(x)
    return stats.norm.ppf(stats.rankdata(x, method="max") / (n + 1))


def copula_case(D, targets):
    M, Z, W, Y = estimate(D, CONSTRUCTS, PATHS)
    out = {}
    for t in targets:
        j = M.names.index(t)
        P = [M.names.index(a) for a, b in PATHS if b == t]
        models = [("without copulas", [])]
        for r in range(1, len(P) + 1):
            for sset in itertools.combinations(P, r):
                models.append((f"GC({', '.join(M.names[i] for i in sset)})", list(sset)))
        for label, cops in models:
            X = np.column_stack([Y[:, i] for i in P] + [copula_term(Y[:, i]) for i in cops])
            beta, _, _ = ols(Y[:, j], X)
            names = [f"{M.names[i]} -> {t}" for i in P] + [f"GC({M.names[i]}) -> {t}" for i in cops]
            for nm, b in zip(names, beta):
                out[f"{t}: {label} | {nm}"] = b
    return out


def ipma_case(D, target, scope):
    cons = [(c, "A", i) for c, _, i in CONSTRUCTS]
    M, Z, W, Y = estimate(D, cons, PATHS)
    X = D.X[:, M.cols]
    mn, mx = X.min(axis=0), X.max(axis=0)
    Xr = (X - mn) / (mx - mn) * 100
    J = M.J
    LV = np.zeros((Xr.shape[0], J))
    wt = []
    for j, b in enumerate(M.blocks):
        wu = W[j] / Xr[:, b].std(axis=0, ddof=1)
        wt.append(wu / wu.sum())
        LV[:, j] = Xr[:, b] @ wt[j]
    B = np.zeros((J, J))
    for j in range(J):
        if M.pred[j]:
            coef, _, _ = ols(LV[:, j], LV[:, M.pred[j]])
            B[M.pred[j], j] = coef
    T = np.linalg.inv(np.eye(J) - B) - np.eye(J)
    ti = M.names.index(target)
    if scope == "all":
        sel = [i for i in range(J) if i != ti and abs(T[i, ti]) > 0]
    else:
        sel = list(M.pred[ti])
    out = {"constructs": {}, "indicators": {}, "performance": {}, "weights": {}}
    for j in range(J):
        out["performance"][M.names[j]] = LV[:, j].mean()
    for i in sel:
        out["constructs"][M.names[i]] = {"importance": T[i, ti], "performance": LV[:, i].mean()}
        for t, k in enumerate(M.blocks[i]):
            out["indicators"][M.ind_names[k]] = {"importance": wt[i][t] * T[i, ti], "performance": Xr[:, k].mean()}
    for j, b in enumerate(M.blocks):
        for t, k in enumerate(b):
            out["weights"][f"{M.ind_names[k]} -> {M.names[j]}"] = wt[j][t]
    return out


def bootstrap(D, fn, B, seed):
    n = D.X.shape[0]
    samples = []
    for b in range(B):
        rng = Xoshiro(stream_seed(seed, b))
        idx = [rng.next_int(n) for _ in range(n)]
        samples.append(fn(D.rows(idx)))
    keys = samples[0].keys()
    out = {}
    for k in keys:
        v = np.array([s[k] for s in samples])
        out[k] = {"mean": v.mean(), "sd": v.std(ddof=1)}
    return out


def main():
    data_path, out_path = sys.argv[1], sys.argv[2]
    header, Xraw = load_csv(data_path)
    D = Data(header, prepare(Xraw, "mean"))
    out = {}

    # PLSc
    for key, cons in (("plsc_mixed", CONSTRUCTS), ("plsc_reflective", [(c, "A", i) for c, _, i in CONSTRUCTS])):
        M, Z, W, Y = estimate(D, cons, PATHS)
        out[key] = plsc_results(Z, M, W, Y)

    # moderation and quadratic effects
    tgt = ["LOY"]
    out["mod_twostage"] = two_stage_term(D, MAIN, MAIN_PATHS, ["SAT", "TRUST"], "SAT x TRUST", tgt)
    out["mod_pi"] = product_indicator_term(D, MAIN, MAIN_PATHS, ["SAT", "TRUST"], "SAT x TRUST", tgt, False)
    out["mod_orth"] = product_indicator_term(D, MAIN, MAIN_PATHS, ["SAT", "TRUST"], "SAT x TRUST", tgt, True)
    out["quad_twostage"] = two_stage_term(D, MAIN, MAIN_PATHS, ["SAT", "SAT"], "SAT^2", tgt)
    out["quad_pi"] = product_indicator_term(D, MAIN, MAIN_PATHS, ["SAT", "SAT"], "SAT^2", tgt, False)

    # higher-order constructs
    for approach in ("repeatedIndicators", "extendedRepeatedIndicators", "embeddedTwoStage", "disjointTwoStage"):
        out[f"hoc_{approach}"] = hoc_case(D, approach, "A")
    out["hoc_formative_extendedRepeatedIndicators"] = hoc_case(D, "extendedRepeatedIndicators", "B")
    out["hoc_formative_disjointTwoStage"] = hoc_case(D, "disjointTwoStage", "B")

    # Gaussian copulas and IPMA
    out["copula"] = copula_case(D, ["LOY", "SAT"])
    out["ipma_all"] = ipma_case(D, "LOY", "all")
    out["ipma_direct"] = ipma_case(D, "LOY", "direct")

    # bootstraps (B = 20, seed 11): two-stage moderation and consistent PLS
    def mod_paths(Db):
        return two_stage_term(Db, MAIN, MAIN_PATHS, ["SAT", "TRUST"], "SAT x TRUST", tgt)["paths"]

    def plsc_paths(Db):
        M, Z, W, Y = estimate(Db, [(c, "A", i) for c, _, i in CONSTRUCTS], PATHS)
        return plsc_results(Z, M, W, Y)["paths"]

    out["boot_mod"] = {"B": 20, "seed": 11, "params": bootstrap(D, mod_paths, 20, 11)}
    out["boot_plsc"] = {"B": 20, "seed": 11, "params": bootstrap(D, plsc_paths, 20, 11)}

    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
