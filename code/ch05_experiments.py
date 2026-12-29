# ===================================================================
# ch05_experiments.py -- experiments of Chapter 5 (concrete strength).
#  1. linear regression with the raw age and with its logarithm,
#     polynomials of degree 1, 2, 3 of the scaled features, 100 splits by mix
#  2. ridge and lasso with lambda chosen by 5-fold validation inside the
#     training mixes; number of weights that lasso keeps
#  3. ridge on degree 3: training, validation and test error against lambda
#  4. few training mixes: least squares and ridge
#  5. gradient descent: steps needed with and without scaling
#  6. one split in detail: weights, residual error, the new mix of the text
# Writes ch05_results.json (then run ch05_robust.py, which adds a key).  Data: Yeh 1998 (UCI, CC BY 4.0).
# ===================================================================
import json, os, warnings
import numpy as np
from sklearn.linear_model import lasso_path
from sklearn.preprocessing import PolynomialFeatures
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1)
raw, y = D[:, :8], D[:, 8]; log = np.c_[D[:, :7], np.log(D[:, 7])]
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
def scale(F, tr): m, s = F[tr].mean(0), F[tr].std(0); return (F - m) / s
def design(F, tr, d):
    Z = scale(F, tr)
    return Z if d == 1 else scale(PolynomialFeatures(d, include_bias=False).fit_transform(Z), tr)
def ridge(A, t, lams):                       # one SVD, all values of lambda
    b, c = t.mean(), A.mean(0); U, S, V = np.linalg.svd(A - c, full_matrices=False); q = U.T @ (t - b); out = []
    for l in lams:
        g = S / (S * S + l) if l > 0 else np.where(S > 1e-10 * S[0], 1 / np.maximum(S, 1e-300), 0)
        w = V.T @ (g * q); out.append((w, b - c @ w))
    return out
def lasso(A, t, lams):                       # lambda of the book: alpha = lambda / m
    b, c = t.mean(), A.mean(0); l = np.array(sorted(lams, reverse=True))
    W = lasso_path(A - c, t - b, alphas=l / len(t), max_iter=20000, tol=1e-4)[1].T
    r = {k: (w, b - c @ w) for k, w in zip(l, W)}; return [r[k] for k in lams]
LR, LL = [.1, .3, 1, 3, 10, 30, 100, 300, 1000], [3, 10, 30, 100, 300, 1000]
R, curve, keep = {}, [], {"2": [], "3": []}
add = lambda k, *v: R.setdefault(k, []).append([float(a) for a in v])
for seed in range(100):
    p = np.random.default_rng(seed).permutation(427); t = np.isin(mix, p[:107]); part = np.full(427, -1); part[p[107:]] = np.arange(320) % 5
    for name, F in (("raw", raw), ("log", log)):
        for d in (1, 2, 3):
            P = design(F, ~t, d); w, b = ridge(P[~t], y[~t], [0])[0]; add("ols_%s_%d" % (name, d), rmse(P[~t] @ w + b - y[~t]), rmse(P[t] @ w + b - y[t]))
    for d in (2, 3):
        V, VL = np.zeros(len(LR)), np.zeros(len(LL))
        for f in range(5):
            v = part[mix] == f; a = ~t & ~v; Q = design(log, a, d)
            V += [((Q[v] @ w + b - y[v]) ** 2).sum() for w, b in ridge(Q[a], y[a], LR)]
            VL += [((Q[v] @ w + b - y[v]) ** 2).sum() for w, b in lasso(Q[a], y[a], LL)]
        P = design(log, ~t, d); i, j = int(V.argmin()), int(VL.argmin()); M = ridge(P[~t], y[~t], LR); w, b = M[i]
        add("ridge_%d" % d, rmse(P[~t] @ w + b - y[~t]), rmse(P[t] @ w + b - y[t]), LR[i])
        w, b = lasso(P[~t], y[~t], LL)[j]; add("lasso_%d" % d, rmse(P[~t] @ w + b - y[~t]), rmse(P[t] @ w + b - y[t]), LL[j], (np.abs(w) > 1e-8).sum())
        if d == 3: n = (~t).sum(); curve.append([[rmse(P[~t] @ w + b - y[~t]) for w, b in M], np.sqrt(V / n).tolist(), [rmse(P[t] @ w + b - y[t]) for w, b in M]])
    for m in (30, 60, 120, 320):             # few training mixes, degree 2
        tr = np.isin(mix, p[107:107 + m]); P = design(log, tr, 2); P = np.nan_to_num(P)
        for l, nm in ((0, "ols"), (10, "ridge")): w, b = ridge(P[tr], y[tr], [l])[0]; add("few_%s_%d" % (nm, m), rmse(P[t] @ w + b - y[t]))
res = {"rmse": {k: {"mean": np.mean(v, 0).tolist(), "median": np.median(v, 0).tolist(), "max": np.max(v, 0).tolist(), "first": v[0]} for k, v in R.items()},
       "LR": LR, "curve": np.mean(curve, 0).tolist(), "ridge3_beats_ols2": int((np.array(R["ridge_3"])[:, 1] < np.array(R["ols_log_2"])[:, 1]).sum()),
       "lasso2_beats_ols2": int((np.array(R["lasso_2"])[:, 1] < np.array(R["ols_log_2"])[:, 1]).sum())}
# ---- one split in detail (seed 0, the split of Chapter 1) -----------------
t = np.isin(mix, np.random.default_rng(0).permutation(427)[:107]); P = design(log, ~t, 1); w, b = ridge(P[~t], y[~t], [0])[0]; r = y[t] - P[t] @ w - b
A = np.c_[P[~t], np.ones((~t).sum())]; Ar = np.c_[raw[~t], np.ones((~t).sum())]
res["one"] = {"w": w.tolist(), "b": float(b), "train": rmse(P[~t] @ w + b - y[~t]), "test": rmse(r), "test_bias": float(r.mean()), "R2": float(1 - (r ** 2).sum() / ((y[t] - y[t].mean()) ** 2).sum()),
              "cond_scaled": float(np.linalg.cond(A)), "cond_raw": float(np.linalg.cond(Ar)), "within2": float((np.abs(r) < 2 * rmse(r)).mean())}
# ---- gradient descent: steps until the training RMSE is within 0.01 MPa ----
def steps(A, t, eta, best, cap):
    v = np.zeros(A.shape[1]); m = len(t); G, h = A.T @ A / m, A.T @ t / m; c = t @ t / m
    for k in range(1, cap + 1):
        v = v - eta * (G @ v - h)
        if np.sqrt(max(v @ G @ v - 2 * v @ h + c, 0)) < best + .01: return k
    return -1
for nm, M in (("scaled", A), ("raw", np.c_[log[~t], np.ones((~t).sum())])):
    e = np.linalg.eigvalsh(M.T @ M / len(M)); res["gd_" + nm] = {"limit": float(2 / e[-1]), "kappa": float(e[-1] / e[0]), "steps": steps(M, y[~t], 1 / e[-1], res["one"]["train"], 3000000)}
# ---- paths of ridge and lasso, 8 features ------------------------------------
G = np.geomspace(1, 2e4, 60); res["path"] = {"lam": G.tolist(), "ridge": [w.tolist() for w, _ in ridge(P[~t], y[~t], G)], "lasso": [w.tolist() for w, _ in lasso(P[~t], y[~t], list(G))]}
json.dump(res, open(os.path.join(HERE, "ch05_results.json"), "w"), indent=1)
for k, v in res["rmse"].items(): print(k, np.round(v["mean"], 2), np.round(v["median"], 2), np.round(v["max"], 1), np.round(v["first"], 3))
print({k: v for k, v in res.items() if k not in ("rmse", "path")})
