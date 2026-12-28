# ===================================================================
# ch08_experiments.py -- experiments of Chapter 8 (support vector machines).
#  1. concrete, 30 MPa, the 100 splits of Tables 4.1 and 6.1: linear, polynomial and
#     RBF kernel; C and kappa chosen by 5-fold validation by mixes in each training set
#  2. one split: errors, support vectors and validation error against kappa
#  3. digits, the 5 parts of Chapter 2: linear, polynomial, RBF
#  4. kernel ridge regression of the strength, the splits of Table 5.1
#  5. breast cancer: scaled and not scaled
# Writes ch08_results.json.  Data: UCI, CC BY 4.0.
# ===================================================================
import json, os, warnings
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.svm import SVC
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1)
G, s_ = np.c_[D[:, :7], np.log(D[:, 7])], D[:, 8]; y = np.where(s_ >= 30, 1, -1); mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel(); res = {}
def scale(F, tr): m, s = F[tr].mean(0), F[tr].std(0); return (F - m) / np.where(s > 0, s, 1)
dist = lambda A, B: (A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T
KER = {"linear": lambda A, B, k: A @ B.T, "poly": lambda A, B, k: (1 + k * A @ B.T) ** 2, "rbf": lambda A, B, k: np.exp(-k * dist(A, B))}
CS = [.1, 1, 10, 100]; KS = {"linear": [1], "poly": [.03, .1, .3], "rbf": [.01, .03, .1, .3, 1]}
R = {k: [] for k in KER}; KR = []; LR = [.01, .1, 1, 10]
for seed in range(100):
    p = np.random.default_rng(seed).permutation(427); t = np.isin(mix, p[:107]); part = np.full(427, -1); part[p[107:]] = np.arange(320) % 5; Z = scale(G, ~t)
    folds = []
    for f in range(5): v = part[mix] == f; a = ~t & ~v; folds.append((v, a, scale(G, a)))
    for nm, K in KER.items():
        V = {}
        for k in KS[nm]:
            for v, a, Q in folds:
                A, B = K(Q[a], Q[a], k), K(Q[v], Q[a], k)
                for c in CS[:3] if nm == "linear" else CS: V[c, k] = V.get((c, k), 0) + (SVC(C=c, kernel="precomputed", max_iter=2000000).fit(A, y[a]).predict(B) != y[v]).sum()
        (c, k) = min(V, key=V.get); h = SVC(C=c, kernel="precomputed", max_iter=5000000).fit(K(Z[~t], Z[~t], k), y[~t])
        R[nm].append([(h.predict(K(Z[~t], Z[~t], k)) != y[~t]).mean(), (h.predict(K(Z[t], Z[~t], k)) != y[t]).mean(), len(h.support_), V[c, k] / (~t).sum(), c, k])
    V = {}
    for k in KS["rbf"]:
        for v, a, Q in folds:
            A, B, b = KER["rbf"](Q[a], Q[a], k), KER["rbf"](Q[v], Q[a], k), s_[a].mean()
            for l in LR: V[l, k] = V.get((l, k), 0) + ((B @ np.linalg.solve(A + l * np.eye(len(A)), s_[a] - b) + b - s_[v]) ** 2).sum()
    l, k = min(V, key=V.get); b = s_[~t].mean(); A = KER["rbf"](Z[~t], Z[~t], k); al = np.linalg.solve(A + l * np.eye(len(A)), s_[~t] - b); KR.append([np.sqrt(np.mean((A @ al + b - s_[~t]) ** 2)), np.sqrt(np.mean((KER["rbf"](Z[t], Z[~t], k) @ al + b - s_[t]) ** 2)), l, k])
    if seed % 20 == 0: print(seed, {n: np.round(v[-1], 4).tolist() for n, v in R.items()}, np.round(KR[-1], 3), flush=True)
res["concrete"] = {k: {"mean": np.mean(v, 0).tolist(), "sd": np.std(v, 0).tolist(), "first": [float(x) for x in v[0]], "all": np.array(v)[:, 1].tolist()} for k, v in R.items()}; res["krr"] = {"mean": np.mean(KR, 0).tolist(), "max": np.max(KR, 0).tolist(), "first": [float(x) for x in KR[0]], "all": np.array(KR)[:, 1].tolist(), "pick": [[float(a), float(b)] for a, b in np.array(KR)[:, 2:]]}
for k in R: print(k, np.round(res["concrete"][k]["mean"], 4))
print("krr", res["krr"]["mean"], res["krr"]["max"])
# ---- 2. one split, C = 10 -------------------------------------------------------------------
p = np.random.default_rng(0).permutation(427); t = np.isin(mix, p[:107]); part = np.full(427, -1); part[p[107:]] = np.arange(320) % 5; Z = scale(G, ~t); res["kappa"] = {}
for k in np.logspace(-3, 1.5, 19):
    h = SVC(C=10, gamma=k).fit(Z[~t], y[~t]); v = []
    for f in range(5): q = part[mix] == f; a = ~t & ~q; Q = scale(G, a); v.append((SVC(C=10, gamma=k).fit(Q[a], y[a]).predict(Q[q]) != y[q]).sum())
    res["kappa"]["%.4g" % k] = [float((h.predict(Z[~t]) != y[~t]).mean()), float(sum(v) / (~t).sum()), float((h.predict(Z[t]) != y[t]).mean()), len(h.support_)]; print("%.4g" % k, np.round(res["kappa"]["%.4g" % k], 4))
# ---- 3. digits ---------------------------------------------------------------------------------
X, q = load_digits(return_X_y=True); X = X / 16; fold = np.random.default_rng(0).permutation(len(q)) % 5; res["digits"] = {}
for nm, kw in {"linear C=1": dict(kernel="linear", C=1), "poly3 C=10": dict(kernel="poly", degree=3, gamma=.1, coef0=1, C=10), "rbf .1 C=10": dict(gamma=.1, C=10), "rbf .5 C=10": dict(gamma=.5, C=10)}.items():
    E = []
    for f in range(5): h = SVC(**kw).fit(X[fold != f], q[fold != f]); E.append([(h.predict(X[fold == f]) != q[fold == f]).mean(), len(h.support_)])
    res["digits"][nm] = np.mean(E, 0).tolist(); print(nm, np.round(res["digits"][nm], 4))
# ---- 5. breast cancer, 100 halves of Chapter 3 ---------------------------------------------------
C = load_breast_cancer(); X, c = C.data, 1 - C.target; E = []
for s in range(100):
    p = np.random.default_rng(s).permutation(len(c)); tr, te = p[:284], p[284:]; M = np.isin(np.arange(len(c)), tr); Z = scale(X, M)
    E.append([(SVC(C=1, gamma=1 / 30).fit(Q[tr], c[tr]).predict(Q[te]) != c[te]).mean() for Q in (X, Z)] + [max(c[te].mean(), 0)])
res["cancer"] = np.mean(E, 0).tolist(); print("cancer raw, scaled, share", res["cancer"])
json.dump(res, open(os.path.join(HERE, "ch08_results.json"), "w"), indent=1)
