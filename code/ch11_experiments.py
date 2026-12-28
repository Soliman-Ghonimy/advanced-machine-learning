# ===================================================================
# ch11_experiments.py -- experiments of Chapter 11 (multilayer networks).
#  1. concrete, the 100 splits of Table 9.2: networks 8-64-64-1 with raw and log age,
#     weight penalty chosen by 5-fold validation over mixes inside each training part;
#     strength (RMSE) and "30 MPa" (error); one network and the average of ten
#  2. training on ages up to 28 days, prediction for 90 days and more (as in Chapter 9)
#  3. strength of one mix against age: ten networks (split 0), for the figure
#  4. XOR learned from random starts: share of successes for 2, 3, 4 and 8 hidden units
#  5. sigmoid output: squared error against cross-entropy from a wrong start
# Writes ch11_results.json.
# ===================================================================
import json, os, warnings
import numpy as np
from joblib import Parallel, delayed
from sklearn.neural_network import MLPClassifier, MLPRegressor
HERE = os.path.dirname(os.path.abspath(__file__)); res = {}
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1); X, y = D[:, :8], D[:, 8]; c = (y >= 30).astype(int)
XL = X.copy(); XL[:, 7] = np.log(X[:, 7]); mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel(); rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
def split(s): p = np.random.default_rng(s).permutation(427); part = np.full(427, -1); part[p[107:]] = np.arange(320) % 5; return np.isin(mix, p[:107]), part[mix]
KW = dict(hidden_layer_sizes=(64, 64), learning_rate_init=.003, max_iter=200)
def reg(F, y, G, a, seeds):
    m, s, u, v = F.mean(0), F.std(0), y.mean(), y.std(); N = [MLPRegressor(alpha=a, random_state=k, **KW).fit((F - m) / s, (y - u) / v) for k in seeds]
    return [np.array([u + v * n.predict((g - m) / s) for n in N]) for g in G]
def cla(F, y, G, a, seeds):
    m, s = F.mean(0), F.std(0); N = [MLPClassifier(alpha=a, random_state=k, **KW).fit((F - m) / s, y) for k in seeds]
    return [np.array([n.predict_proba((g - m) / s)[:, 1] for n in N]) for g in G]
AL = [.01, .1, 1.]
def one(s):
    warnings.filterwarnings("ignore"); t, part = split(s); out = {}
    for nm, F in (("raw", X), ("log", XL)):
        V = [np.sum([((reg(F[~t & (part != f)], y[~t & (part != f)], [F[part == f]], a, [0])[0][0] - y[part == f]) ** 2).sum() for f in range(5)]) for a in AL]; a = AL[int(np.argmin(V))]
        A, B = reg(F[~t], y[~t], [F[~t], F[t]], a, range(10)); out[nm] = [np.mean([rmse(p - y[~t]) for p in A]), np.mean([rmse(p - y[t]) for p in B]), rmse(A.mean(0) - y[~t]), rmse(B.mean(0) - y[t]), a]
    A, B = cla(XL[~t], c[~t], [XL[~t], XL[t]], a, range(10)); er = lambda p, q: float(np.mean((p > .5) != q)); out["class"] = [np.mean([er(p, c[~t]) for p in A]), np.mean([er(p, c[t]) for p in B]), er(A.mean(0), c[~t]), er(B.mean(0), c[t]), a]
    return out
R = Parallel(2, verbose=1)(delayed(one)(s) for s in range(100))
for k in ("raw", "log", "class"): Q = np.array([r[k] for r in R]); res[k] = {"mean": Q.mean(0).tolist(), "all": Q[:, 3].tolist(), "alphas": [int((Q[:, 4] == a).sum()) for a in AL], "first": Q[0].tolist()}; print(k, np.round(Q.mean(0), 4), res[k]["alphas"], flush=True)
# ---- 2. late ages -------------------------------------------------------------------------------
warnings.filterwarnings("ignore"); young, late = X[:, 7] <= 28, X[:, 7] >= 90
for nm, F in (("raw", X), ("log", XL)): p = reg(F[young], y[young], [F[late]], .1, range(10))[0]; res["late_" + nm] = [rmse(p.mean(0) - y[late]), float((p.mean(0) - y[late]).mean()), float(np.mean([rmse(q - y[late]) for q in p]))]; print("late", nm, res["late_" + nm])
# ---- 3. one mix against age ------------------------------------------------------------------------
t, _ = split(0); n = np.bincount(mix, minlength=427); j = max(np.unique(mix[t]), key=lambda q: (n[q], q)); i = np.where(mix == j)[0]; ages = np.unique(np.r_[np.geomspace(1, 1000, 120), X[i, 7]]); G = np.repeat(X[i[:1]], len(ages), 0); G[:, 7] = np.log(ages)
res["curve"] = {"ages": ages.tolist(), "nets": reg(XL[~t], y[~t], [G], .1, range(10))[0].tolist(), "obs": [X[i, 7].tolist(), y[i].tolist()], "mix": X[i[0], :7].tolist(), "maxage": float(X[:, 7].max())}; print(res["curve"]["obs"], res["curve"]["mix"])
P = np.array(res["curve"]["nets"]); print({int(a): (P[:, k].min().round(1), P[:, k].max().round(1)) for k, a in enumerate(ages) if a in (3, 7, 28, 90, 365) or a == 1000})
# ---- 4. XOR by gradient descent -------------------------------------------------------------------------
Q = np.array([[0, 0], [0, 1], [1, 0], [1, 1.]]); T = np.array([[0], [1], [1], [0.]]); ok = {}
for h in (2, 3, 4, 8):
    w = 0
    for s in range(1000):
        g = np.random.default_rng(s); A, a, B, b = g.normal(size=(2, h)), np.zeros(h), g.normal(size=(h, 1)), np.zeros(1)
        for _ in range(3000): Z = Q @ A + a; H = np.maximum(Z, 0); d = (H @ B + b - T) / 4; e = (d @ B.T) * (Z > 0); B -= .1 * H.T @ d; b -= .1 * d.sum(0); A -= .1 * Q.T @ e; a -= .1 * e.sum(0)
        w += bool((abs(np.maximum(Q @ A + a, 0) @ B + b - T) < .1).all())
    ok[h] = w / 1000
res["xor"] = ok; print("xor", ok)
# ---- 5. sigmoid output, target 1, start z = -5 ------------------------------------------------------------
sg = lambda z: 1 / (1 + np.exp(-z)); O = {}
for nm, d in (("squared", lambda p: (p - 1) * p * (1 - p)), ("entropy", lambda p: p - 1)):
    z, tr = -5., []
    for k in range(301): tr.append(float(sg(z))); z -= d(sg(z))
    O[nm] = tr; print(nm, [round(tr[k], 4) for k in (0, 1, 10, 100, 200, 300)], int(np.argmax(np.array(tr) > .9)) if max(tr) > .9 else None)
res["output"] = O; json.dump(res, open(os.path.join(HERE, "ch11_results.json"), "w"), indent=1)
