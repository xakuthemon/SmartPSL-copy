"""Phase-3 reference values: PLSpredict, CVPAT and model comparison.

Independent NumPy/SciPy implementation. Fold assignment replicates the engine's random streams
(xoshiro256** + splitmix64, Fisher-Yates shuffle, consecutive blocks), so both implementations
use identical folds and can be compared to machine precision.

Usage: python3 -I tools/reference/phase3_reference.py <retail_loyalty.csv> <out.json>
"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pls_reference import CONSTRUCTS, PATHS, Model, Xoshiro, load_csv, pls_data, prepare, results, standardize, stream_seed  # noqa: E402

SEED = 7
FOLDS = 10
REPS = 3


def fold_assignment(n, k, seed, rep):
    rng = Xoshiro(stream_seed(seed, rep))
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.next_int(i + 1)
        perm[i], perm[j] = perm[j], perm[i]
    fold = np.zeros(n, dtype=int)
    for t in range(n):
        fold[perm[t]] = (t * k) // n
    return fold


def total_effects(B):
    J = B.shape[0]
    return np.linalg.inv(np.eye(J) - B) - np.eye(J)


def fit(X, M):
    """PLS on raw training data X (columns in M.cols order)."""
    mean = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    Z = (X - mean) / sd
    W, Y, _ = pls_data(Z, M, "path")
    lam = {}
    for j, b in enumerate(M.blocks):
        for k in b:
            lam[(k, j)] = np.corrcoef(Z[:, k], Y[:, j])[0, 1]
    B = np.zeros((M.J, M.J))
    for j in range(M.J):
        P = M.pred[j]
        if P:
            coef, *_ = np.linalg.lstsq(Y[:, P], Y[:, j], rcond=None)
            B[P, j] = coef
    return mean, sd, W, lam, B, total_effects(B)


def model_parts(M):
    exo = [j for j in range(M.J) if not M.pred[j]]
    endo = [j for j in range(M.J) if M.pred[j]]
    endo_ind = [(k, j) for j in endo for k in M.blocks[j]]
    exo_ind = []
    for j in exo:
        for k in M.blocks[j]:
            if k not in exo_ind:
                exo_ind.append(k)
    return exo, endo, endo_ind, exo_ind


def predict_rep(X, M, fold, k_folds, approach):
    n = X.shape[0]
    exo, endo, endo_ind, exo_ind = model_parts(M)
    pls = np.zeros((len(endo_ind), n))
    lm = np.zeros((len(endo_ind), n))
    naive = np.zeros((len(endo_ind), n))
    lv = np.zeros((len(endo), n))
    lv_act = np.zeros((len(endo), n))
    for f in range(k_folds):
        tr = np.where(fold != f)[0]
        ho = np.where(fold == f)[0]
        mean, sd, W, lam, B, T = fit(X[tr], M)
        Zh = (X[ho] - mean) / sd
        eta = np.column_stack([Zh[:, b] @ w for b, w in zip(M.blocks, W)])
        for e, j in enumerate(endo):
            if approach == "EA":
                hat = sum(T[x, j] * eta[:, x] for x in exo)
            else:
                hat = sum(B[p, j] * eta[:, p] for p in M.pred[j])
            lv[e, ho] = hat
            lv_act[e, ho] = eta[:, j]
        A = np.column_stack([np.ones(len(tr)), X[tr][:, exo_ind]])
        Ah = np.column_stack([np.ones(len(ho)), X[ho][:, exo_ind]])
        for t, (k, j) in enumerate(endo_ind):
            e = endo.index(j)
            pls[t, ho] = lam[(k, j)] * lv[e, ho] * sd[k] + mean[k]
            naive[t, ho] = mean[k]
            beta, *_ = np.linalg.lstsq(A, X[tr][:, k], rcond=None)
            lm[t, ho] = Ah @ beta
    return dict(pls=pls, lm=lm, naive=naive, lv=lv, lv_act=lv_act)


def metrics(y, yhat):
    e = y - yhat
    nz = y != 0
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), mape=float(100 * np.mean(np.abs(e[nz] / y[nz]))), sse=float(e @ e))


def plspredict(X, M, approach, aggregation):
    n = X.shape[0]
    exo, endo, endo_ind, _ = model_parts(M)
    reps = [predict_rep(X, M, fold_assignment(n, FOLDS, SEED, r), FOLDS, approach) for r in range(REPS)]
    out = {}

    def ind_metrics(rep_list):
        avg = {key: np.mean([r[key] for r in rep_list], axis=0) for key in rep_list[0]}
        res = {}
        for t, (k, j) in enumerate(endo_ind):
            y = X[:, k]
            p = metrics(y, avg["pls"][t])
            l_ = metrics(y, avg["lm"][t])
            res[M.ind_names[k]] = dict(q2=1 - p["sse"] / float(((y - avg["naive"][t]) ** 2).sum()), pls_rmse=p["rmse"], pls_mae=p["mae"], pls_mape=p["mape"],
                                       lm_rmse=l_["rmse"], lm_mae=l_["mae"], lm_mape=l_["mape"])
        for e, j in enumerate(endo):
            a, ph = avg["lv_act"][e], avg["lv"][e]
            m = metrics(a, ph)
            res[M.names[j]] = dict(q2=1 - m["sse"] / float(a @ a), rmse=m["rmse"], mae=m["mae"])
        return res

    if aggregation == "predictions":
        out = ind_metrics(reps)
    else:
        per = [ind_metrics([r]) for r in reps]
        out = {name: {key: float(np.mean([p[name][key] for p in per])) for key in per[0][name]} for name in per[0]}
    return out


def losses(X, M, rep_list, which, groups):
    """Case-wise loss per group averaged over repetitions."""
    _, _, endo_ind, _ = model_parts(M)
    out = {}
    for label, members in groups.items():
        acc = np.zeros(X.shape[0])
        for r in rep_list:
            pred = r[which]
            acc += np.mean([(X[:, endo_ind[t][0]] - pred[t]) ** 2 for t in members], axis=0)
        out[label] = acc / len(rep_list)
    return out


def test(a, b):
    d = a - b
    n = len(d)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    return dict(lossA=float(a.mean()), lossB=float(b.mean()), diff=float(d.mean()), t=float(t), p=float(stats.t.cdf(t, n - 1)), pTwo=float(2 * stats.t.sf(abs(t), n - 1)))


def cvpat(X, MA, MB):
    n = X.shape[0]
    folds = [fold_assignment(n, FOLDS, SEED, r) for r in range(REPS)]
    ra = [predict_rep(X, MA, f, FOLDS, "EA") for f in folds]
    rb = [predict_rep(X, MB, f, FOLDS, "EA") for f in folds]
    _, endo, endo_ind, _ = model_parts(MA)
    groups = {"Overall": list(range(len(endo_ind)))}
    for j in endo:
        groups[MA.names[j]] = [t for t, (k, jj) in enumerate(endo_ind) if jj == j]
    LA = losses(X, MA, ra, "pls", groups)
    LI = losses(X, MA, ra, "naive", groups)
    LL = losses(X, MA, ra, "lm", groups)
    LB = losses(X, MB, rb, "pls", groups)  # same endogenous indicators in both models
    out = {}
    for g in groups:
        out[f"ia|{g}"] = test(LA[g], LI[g])
        out[f"lm|{g}"] = test(LA[g], LL[g])
        out[f"models|{g}"] = test(LA[g], LB[g])
    return out


def model_comparison(Xfull, header, path_sets):
    rows = {}
    for label, paths in path_sets.items():
        M = Model(CONSTRUCTS, paths, header)
        Z = standardize(Xfull[:, M.cols])
        W, Y, _ = pls_data(Z, M, "path")
        r = results(Z, M, W, Y)
        rows[label] = dict(bic=r["bic"]["LOY"], aic=r["aic"]["LOY"], gm=r["gm"]["LOY"], r2=r["r2"]["LOY"])
    for crit in ("bic", "aic", "gm"):
        v = np.array([rows[m][crit] for m in rows])
        w = np.exp(-(v - v.min()) / 2)
        w /= w.sum()
        for m, wm in zip(rows, w):
            rows[m][f"{crit}Weight"] = float(wm)
    return rows


def main():
    data_path, out_path = sys.argv[1], sys.argv[2]
    header, Xraw = load_csv(data_path)
    Xmean = prepare(Xraw, "mean")
    M = Model(CONSTRUCTS, PATHS, header)
    X = Xmean[:, M.cols]
    out = {"settings": {"seed": SEED, "folds": FOLDS, "repetitions": REPS}}
    out["folds_rep0_first20"] = fold_assignment(X.shape[0], FOLDS, SEED, 0)[:20].tolist()
    out["predict_ea"] = plspredict(X, M, "EA", "predictions")
    out["predict_da"] = plspredict(X, M, "DA", "predictions")
    out["predict_ea_metrics"] = plspredict(X, M, "EA", "metrics")
    # casewise deletion on the model's indicators
    Xc = Xraw[:, M.cols].copy()
    Xc[Xc == -99] = np.nan
    Xc = Xc[~np.isnan(Xc).any(axis=1)]
    out["predict_casewise_n"] = int(Xc.shape[0])
    out["predict_casewise"] = plspredict(Xc, M, "EA", "predictions")
    paths_b = [p for p in PATHS if p != ("TRUST", "LOY")]
    MB = Model(CONSTRUCTS, paths_b, header)
    out["cvpat"] = cvpat(X, M, MB)
    paths_c = [p for p in PATHS if p != ("VAL", "LOY")]
    out["model_comparison"] = model_comparison(Xmean, header, {"A": PATHS, "B": paths_b, "C": paths_c})
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
