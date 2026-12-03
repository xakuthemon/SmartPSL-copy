"""Generate the synthetic example dataset used by tests and the demo project.

Retail loyalty model (synthetic, deterministic):
  formative exogenous composites SERV (5), PRICE (4), IMAGE (3)
  TRUST (4, reflective) <- SERV, IMAGE
  SAT   (3, reflective) <- SERV, PRICE, TRUST
  VAL   (single item)   <- PRICE, SAT
  LOY   (3, reflective) <- TRUST, SAT, VAL
Likert 1..7, about 1% missing values coded -99, plus two non-model columns (group, age).

Usage: python3 -I make_dataset.py <out.csv>
"""
import sys
import numpy as np

rng = np.random.default_rng(20261203)
n = 300

Rf = np.array([[1.0, 0.40, 0.35], [0.40, 1.0, 0.30], [0.35, 0.30, 1.0]])
F = rng.multivariate_normal(np.zeros(3), Rf, size=n)

def items(f, loads):
    return np.column_stack([a * f + np.sqrt(1 - a * a) * rng.standard_normal(n) for a in loads])

serv = items(F[:, 0], [0.80, 0.72, 0.65, 0.58, 0.70])
price = items(F[:, 1], [0.75, 0.68, 0.55, 0.62])
image = items(F[:, 2], [0.78, 0.66, 0.60])

def composite(X, w):
    c = X @ np.array(w)
    return (c - c.mean()) / c.std()

SERV = composite(serv, [0.35, 0.25, 0.20, 0.15, 0.25])
PRICE = composite(price, [0.40, 0.30, 0.20, 0.25])
IMAGE = composite(image, [0.50, 0.30, 0.30])

def endo(parts, r2):
    s = sum(b * x for b, x in parts)
    s = (s - s.mean()) / s.std()
    return np.sqrt(r2) * s + np.sqrt(1 - r2) * rng.standard_normal(n)

TRUST = endo([(0.35, SERV), (0.40, IMAGE)], 0.38)
SAT = endo([(0.30, SERV), (0.20, PRICE), (0.35, TRUST)], 0.45)
VAL = endo([(0.25, PRICE), (0.45, SAT)], 0.33)
LOY = endo([(0.20, TRUST), (0.45, SAT), (0.15, VAL)], 0.52)

trust = items(TRUST / TRUST.std(), [0.82, 0.78, 0.74, 0.86])
sat = items(SAT / SAT.std(), [0.88, 0.84, 0.80])
val = items(VAL / VAL.std(), [0.92])
loy = items(LOY / LOY.std(), [0.85, 0.80, 0.77])

def likert(X):
    return np.clip(np.round(4 + 1.35 * X), 1, 7).astype(int)

blocks = [
    ("serv", serv), ("price", price), ("img", image), ("trust", trust),
    ("sat", sat), ("val", val), ("loy", loy),
]
names, cols = [], []
for prefix, X in blocks:
    L = likert(X)
    for k in range(L.shape[1]):
        names.append(f"{prefix}_{k + 1}")
        cols.append(L[:, k].astype(float))
data = np.column_stack(cols)
mask = rng.random(data.shape) < 0.01
data[mask] = -99
group = (rng.random(n) < 0.45).astype(int) + 1
age = np.clip(np.round(rng.normal(41, 12, n)), 18, 80).astype(int)

out = sys.argv[1]
with open(out, "w") as fh:
    fh.write(",".join(["id"] + names + ["group", "age"]) + "\n")
    for i in range(n):
        row = [str(i + 1)] + [str(int(v)) for v in data[i]] + [str(group[i]), str(age[i])]
        fh.write(",".join(row) + "\n")
print(f"wrote {out}: n={n}, indicators={len(names)}, missing cells={int(mask.sum())}")
