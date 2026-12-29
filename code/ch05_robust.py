# ===================================================================
# ch05_robust.py -- wrong measurements in the concrete data (Section 5.1).
# Three losses: squared, absolute and Huber with delta = 10 MPa, eight
# features, the 100 splits by mixes of Table 5.1. Three training sets:
#   clean    : as they are
#   strength : in 5% of the training rows the strength is ten times too large
#   cement   : in 5% of the training rows the cement is ten times too large
# The test rows are never changed. Adds the key "robust" to ch05_results.json.
# Data: Yeh 1998 (UCI, CC BY 4.0).
# ===================================================================
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "ch05_results.json")
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1)
X, y = np.c_[D[:, :7], np.log(D[:, 7])], D[:, 8]
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()


def fit(A, a, delta=None, steps=200):        # weighted least squares, repeated; delta=None: squares
    r = np.ones(len(a))
    for _ in range(steps):
        w = np.linalg.solve((A * r[:, None]).T @ A, (A * r[:, None]).T @ a)
        if delta is None: return w
        new = np.minimum(1, delta / np.maximum(np.abs(a - A @ w), 1e-12)); done = np.abs(new - r).max() < 1e-8; r = new
        if done: break
    return w


LOSS = {"squared": None, "absolute": 1e-3, "huber": 10.}   # delta = 0.001 MPa is the absolute loss for all practical purposes
if __name__ == "__main__":
    out = {k: {n: [] for n in LOSS} for k in ("clean", "strength", "cement")}
    for seed in range(100):
        p = np.random.default_rng(seed).permutation(427); te = np.isin(mix, p[:107]); tr = np.flatnonzero(~te)
        bad = np.random.default_rng(1000 + seed).choice(tr, len(tr) // 20, replace=False)
        for kind in out:
            U, v = X.copy(), y.copy()
            if kind == "strength": v[bad] *= 10
            if kind == "cement": U[bad, 0] *= 10
            m, s = U[tr].mean(0), U[tr].std(0); Z = np.c_[(U - m) / s, np.ones(len(U))]; T = np.c_[(X[te] - m) / s, np.ones(te.sum())]
            for n, d in LOSS.items():
                e = T @ fit(Z[tr], v[tr], d) - y[te]; out[kind][n].append([float(np.sqrt(np.mean(e ** 2))), float(np.median(np.abs(e)))])
    res = json.load(open(F)); res["robust"] = {k: {n: {"mean": np.mean(v, 0).tolist(), "max": np.max(v, 0).tolist()} for n, v in q.items()} for k, q in out.items()}
    res["robust"]["wrong rows"] = len(tr) // 20; json.dump(res, open(F, "w"), indent=1)
    for k in out:
        for n in LOSS: print("%-9s %-9s RMSE %6.2f (worst %6.2f)  median error %5.2f" % (k, n, *[res["robust"][k][n][a][i] for a, i in (("mean", 0), ("max", 0), ("mean", 1))]))
