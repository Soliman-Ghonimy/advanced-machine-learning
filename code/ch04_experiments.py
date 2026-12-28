# ===================================================================
# ch04_experiments.py -- experiments of Chapter 4.
#  1. classifiers on the concrete data (8 features), 100 splits by mix;
#     Parzen width and k chosen by 5-fold validation inside the training mixes
#  2. training error, validation and test error of Parzen against the width
#  3. digits: naive Bayes and k nearest neighbours, 5 parts of Chapter 2
#  4. nearest neighbours and the number of images; distances and dimension
# Writes ch04_results.json.  Data: Yeh 1998; Alpaydin and Kaynak 1998 (CC BY 4.0).
# ===================================================================
import json, os
import numpy as np
from sklearn.datasets import load_digits
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1)
X8, S = D[:, :8], D[:, 8]; y = (S >= 30).astype(int)
mix = np.unique(X8[:, :7], axis=0, return_inverse=True)[1].ravel()
G = np.c_[X8[:, :7], np.log(X8[:, 7])]
dist = lambda Q, Z: np.maximum((Q ** 2).sum(1)[:, None] + (Z ** 2).sum(1) - 2 * Q @ Z.T, 0)
H, KS = [.05, .1, .2, .3, .4, .5, .6, .7, .8, 1., 1.5, 2., 3.], [1, 3, 5, 7, 9, 15, 25]
def parzen(d, y, h):
    a = -d / 2 / h ** 2; a = a - a.max(1, keepdims=True); e = np.exp(a)
    return (e[:, y == 1].sum(1) > e[:, y == 0].sum(1)).astype(int)
def knn(d, y, k): return (y[np.argsort(d, 1, kind="stable")[:, :k]].mean(1) > .5).astype(int)
def gauss(Z, y, Q, kind):
    P = [np.mean(y == k) for k in (0, 1)]; C = [np.cov(Z[y == k].T, bias=True) for k in (0, 1)]; f = []
    if kind == "lda": C = [P[0] * C[0] + P[1] * C[1]] * 2
    if kind == "naive": C = [np.diag(np.diag(c)) for c in C]
    if kind == "mean": C = [np.eye(Z.shape[1])] * 2; P = [1, 1]
    for k in (0, 1):
        d = Q - Z[y == k].mean(0); f.append(np.log(P[k]) - .5 * np.linalg.slogdet(C[k])[1] - .5 * (d * np.linalg.solve(C[k], d.T).T).sum(1))
    return np.argmax(f, 0)
def scale(A, tr): m, s = A[tr].mean(0), A[tr].std(0); return (A - m) / s
R, curve, chosen = {}, [], []
for seed in range(100):
    g = np.random.default_rng(seed); p = g.permutation(427); t = np.isin(mix, p[:107]); part = np.full(427, -1); part[p[107:]] = np.arange(320) % 5
    Z = scale(G, ~t); d = dist(Z[t], Z[~t]); q = {k: gauss(Z[~t], y[~t], Z[t], k) for k in ("mean", "naive", "lda", "qda")}
    V = np.zeros((2, max(len(H), len(KS)))); n = 0
    for f in range(5):                                     # validation inside the training mixes
        v = part[mix] == f; a = ~t & ~v; W = scale(G, a); dv = dist(W[v], W[a]); n += v.sum()
        V[0, :len(H)] += [(parzen(dv, y[a], h) != y[v]).sum() for h in H]; V[1, :len(KS)] += [(knn(dv, y[a], k) != y[v]).sum() for k in KS]
    h, k = H[int(np.argmin(V[0, :len(H)]))], KS[int(np.argmin(V[1, :len(KS)]))]; chosen.append([h, k])
    q["parzen"], q["knn"] = parzen(d, y[~t], h), knn(d, y[~t], k); q["nn1"] = knn(d, y[~t], 1)
    for a in q: R.setdefault(a, []).append(float((q[a] != y[t]).mean()))
    dd = dist(Z[~t], Z[~t])
    curve.append([[(parzen(dd, y[~t], h) != y[~t]).mean() for h in H], (V[0, :len(H)] / n).tolist(), [(parzen(d, y[~t], h) != y[t]).mean() for h in H]])
res = {"concrete": {a: [float(np.mean(R[a])), float(np.std(R[a])), R[a][0]] for a in R}, "better_parzen_lda": int((np.array(R["parzen"]) < R["lda"]).sum()),
       "H": H, "curve": np.mean(curve, 0).tolist(), "h_median": float(np.median([c[0] for c in chosen])), "k_counts": {k: int(sum(c[1] == k for c in chosen)) for k in KS}, "h_counts": {h: int(sum(c[0] == h for c in chosen)) for h in H}}
X, c = load_digits(return_X_y=True); fold = np.random.default_rng(0).permutation(len(c)) % 5; dg = {}
for k in (1,):
    e = []
    for f in range(5):
        i = np.argsort(dist(X[fold == f], X[fold != f]), 1, kind="stable")[:, :k]; b = c[fold != f][i]
        e.append(np.mean([np.bincount(a, minlength=10).argmax() for a in b] != c[fold == f]))
    dg["knn%d" % k] = float(np.mean(e))
for lam in (.001, .1, 1, 10):
    e = []
    for f in range(5):
        A, b = X[fold != f], c[fold != f]; q = []
        for k in range(10): v = A[b == k].var(0) + lam; q.append(np.log((b == k).mean()) - .5 * (np.log(v) + (X[fold == f] - A[b == k].mean(0)) ** 2 / v).sum(1))
        e.append(np.mean(np.argmax(q, 0) != c[fold == f]))
    dg["naive%g" % lam] = float(np.mean(e))
res["digits"] = dg; few = {}
for m in (1, 2, 4, 8, 16, 32, 64, 128):
    e = []
    for s in range(50):
        p = np.random.default_rng(s).permutation(len(c)); te, r = p[:357], p[357:]; tr = np.concatenate([r[c[r] == k][:m] for k in range(10)])
        e.append((c[tr][dist(X[te], X[tr]).argmin(1)] != c[te]).mean())
    few[m] = float(np.mean(e))
res["few"] = few; g = np.random.default_rng(0); res["ratio"] = {}
for n in (1, 2, 5, 10, 20, 64):
    a = np.sqrt(dist(g.random((500, n)), g.random((1000, n)))); res["ratio"][n] = float((a.min(1) / a.mean(1)).mean())
a = np.sqrt(dist(X[:500], X[500:1500])); res["ratio"]["digits"] = float((a.min(1) / a.mean(1)).mean())
json.dump(res, open(os.path.join(HERE, "ch04_results.json"), "w"), indent=1)
for a in res: print(a, res[a])
