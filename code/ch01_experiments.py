# ===================================================================
# ch01_experiments.py -- repeated splits behind the numbers of Chapter 1.
#  1. polynomials of degree 0..9 on 28-day strength against w/c
#  2. one specimen (1-nearest neighbour) with two ways of splitting
#  3. the nearest-mean classifier over 200 splits
# Data: shared/data/concrete.csv (Yeh 1998, UCI, CC BY 4.0).
# Writes ch01_results.json.  Run in shared/data: python3 ../code/ch01_experiments.py
# ===================================================================
import json, os
import numpy as np
D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, S = D[:, :8], D[:, 8]
mix = np.unique(X[:, :7], axis=0, return_inverse=True)[1].ravel()
res = {}
# plain mixes (no slag, ash or superplasticizer) at 28 days
P = (X[:, 1] == 0) & (X[:, 2] == 0) & (X[:, 4] == 0) & (X[:, 7] == 28)
r, s = (X[:, 3] / X[:, 0])[P], S[P]
V = lambda r, d: np.vander((r - 0.6) / 0.3, d + 1)
def poly(seed, d, m=12):
    p = np.random.default_rng(seed).permutation(len(r)); tr, te = p[:m], p[m:]
    c = np.linalg.lstsq(V(r[tr], d), s[tr], rcond=None)[0]
    e = lambda i: float(np.sqrt(np.mean((V(r[i], d) @ c - s[i]) ** 2)))
    return e(tr), e(te)
res["poly_one"] = [poly(3, d) for d in range(10)]
res["poly_median"] = [np.median([poly(k, d) for k in range(200)], axis=0).tolist() for d in range(10)]
# leakage: the same mix in training and test
L = np.c_[X[:, :7], np.log(X[:, 7])]
def split(seed, by_mix):
    g = np.random.default_rng(seed)
    if by_mix: return np.isin(mix, g.permutation(mix.max() + 1)[:107])
    t = np.zeros(len(S), bool); t[g.permutation(len(S))[:258]] = True; return t
def nn1(t):
    m, sd = L[~t].mean(0), L[~t].std(0); A, B = (L[~t] - m) / sd, (L[t] - m) / sd
    d = ((B[:, None] - A[None]) ** 2).sum(2)
    return float(np.sqrt(np.mean((S[~t][d.argmin(1)] - S[t]) ** 2)))
for name, by in (("random", False), ("by_mix", True)):
    e = [nn1(split(k, by)) for k in range(200)]
    res["nn1_" + name] = [float(np.mean(e)), float(np.std(e))]
# nearest class mean
F = np.c_[X[:, 3] / X[:, :3].sum(1), np.log(X[:, 7])]; y = (S >= 30).astype(int)
def ncm(t):
    m, sd = F[~t].mean(0), F[~t].std(0); Z = (F - m) / sd
    mu = np.array([Z[~t & (y == k)].mean(0) for k in (0, 1)])
    w = ((Z[:, None] - mu) ** 2).sum(2).argmin(1) != y
    return float(w[~t].mean()), float(w[t].mean())
E = np.array([ncm(split(k, True)) for k in range(200)])
res["ncm_mean"], res["ncm_sd"] = E.mean(0).tolist(), E.std(0).tolist()
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch01_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
