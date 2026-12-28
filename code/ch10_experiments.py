# ===================================================================
# ch10_experiments.py -- experiments of Chapter 10 (clustering, mixtures, PCA).
#  1. K-means on the 427 concrete mixes: cost and silhouette against K, profile of five groups,
#     stability of the groups, Rand index against the binder types, with and without scaling
#  2. share of starts that reach the best cost, random start and k-means++
#  3. trucks: K-means and mixture, BIC for one to six components, repeated samples
#  4. digits: K-means with ten groups; variance kept; error of 1-NN and time against q
#  5. PCA without scaling (breast cancer); PCA as a step before logistic regression that loses the class
#  6. bridge: alarms on each sensor and on the small component
# Writes ch10_results.json.
# ===================================================================
import json, os, time, warnings
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.metrics import adjusted_rand_score, rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); res = {}
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1); U = np.unique(D[:, :7], axis=0); X = (U - U.mean(0)) / U.std(0)
names = "cement slag ash water plasticizer coarse fine".split(); binder = (U[:, 1] > 0) * 1 + (U[:, 2] > 0) * 2
km = lambda X, K, n=50, s=0, init="k-means++": KMeans(K, n_init=n, random_state=s, init=init).fit(X)
# ---- 1 ----
res["elbow"] = {str(K): [km(X, K).inertia_, float(silhouette_score(X, km(X, K).labels_)) if K > 1 else None] for K in range(1, 13)}
m = km(X, 5, 200); o = np.argsort(-np.bincount(m.labels_)); res["groups"] = [[int((m.labels_ == k).sum())] + U[m.labels_ == k].mean(0).tolist() + np.bincount(binder[m.labels_ == k], minlength=4).tolist() for k in o]
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel(); d28 = D[:, 7] == 28; res["strength28"] = [[int((d28 & (m.labels_[mix] == k)).sum()), float(D[d28 & (m.labels_[mix] == k), 8].mean()), float(D[d28 & (m.labels_[mix] == k), 8].std())] for k in o]; print(res["strength28"])
res["binder"] = {"counts": np.bincount(binder, minlength=4).tolist(), "rand": float(rand_score(binder, m.labels_)), "adjusted": float(adjusted_rand_score(binder, m.labels_)), "rand4": float(rand_score(binder, km(X, 4, 200).labels_))}
g = np.random.default_rng(0); res["chance"] = float(np.mean([rand_score(m.labels_, g.permutation(m.labels_)) for _ in range(200)]))
st = {}
for K in range(2, 9):
    base = km(X, K); v = []
    for b in range(50): i = g.choice(427, 342, False); v.append(rand_score(base.predict(X), KMeans(K, n_init=20, random_state=b).fit(X[i]).predict(X)))
    st[str(K)] = [float(np.mean(v)), float(np.min(v))]
res["stability"] = st; r = km(U, 5, 200); res["raw"] = {"rand_with_scaled": float(rand_score(r.labels_, m.labels_)), "between": (1 - np.array([sum(((U[r.labels_ == k, j] - U[r.labels_ == k, j].mean()) ** 2).sum() for k in range(5)) for j in range(7)]) / ((U - U.mean(0)) ** 2).sum(0)).tolist()}
res["hier"] = {}
for l in ("single", "complete", "average", "ward"): h = AgglomerativeClustering(5, linkage=l).fit(X).labels_; res["hier"][l] = {"sizes": sorted(np.bincount(h).tolist(), reverse=True), "cost": float(sum(((X[h == k] - X[h == k].mean(0)) ** 2).sum() for k in range(5)))}
for k in ("elbow", "groups", "binder", "chance", "stability", "raw", "hier"): print(k, res[k])
# ---- 2 ----
res["starts"] = {}
for K in (5, 8):
    best = km(X, K, 1000).inertia_
    for i in ("random", "k-means++"): J = np.array([km(X, K, 1, s, i).inertia_ for s in range(1000)]); res["starts"]["%s %d" % (i, K)] = [float((J < best * 1.001).mean()), float((J < best * 1.01).mean()), float(np.median(J)), float(J.max()), float(min(best, J.min()))]
g = np.random.default_rng(0); W = np.array([[10. * i, 10. * j] for i in range(5) for j in range(2)]).repeat(40, 0) + g.normal(size=(400, 2)); best = km(W, 10, 200).inertia_
for i in ("random", "k-means++"): J = np.array([KMeans(10, n_init=1, random_state=s, init=i).fit(W).inertia_ for s in range(1000)]); res["starts"]["%s clear" % i] = [float((J < best * 1.001).mean()), float(np.median(J)), float(best)]
res["clear"] = {str(K): [(k := km(W, K)).inertia_, float(silhouette_score(W, k.labels_)) if K > 1 else None] for K in range(1, 13)}; print(res["starts"], res["clear"], flush=True)
# ---- 3 ----
def trucks(s, m=600): g = np.random.default_rng(s); e = round(.4 * m); return np.r_[g.normal(18, 2.5, e), g.normal(34, 7, m - e)], np.r_[np.zeros(e, int), np.ones(m - e, int)]
def gm(w, K, s=0): return GaussianMixture(K, n_init=3, tol=1e-5, max_iter=500, random_state=s).fit(w[:, None])
w, z = trucks(1); L = [float(gm(w, K).score(w[:, None]) * 600) for K in range(1, 7)]; res["bic"] = {"lnL": L, "bic": [-2 * l + (3 * K - 1) * np.log(600) for K, l in enumerate(L, 1)]}
a = gm(w, 2); u = np.argsort(a.means_.ravel()); lab = np.argsort(u)[a.predict(w[:, None])]; k = km(w[:, None], 2); q = np.sort(k.cluster_centers_.ravel()); kl = (w > q.mean()).astype(int)
gr = np.linspace(15, 40, 25001); P = a.predict_proba(gr[:, None])[:, u[0]]; res["trucks"] = {"p": a.weights_[u].tolist(), "mu": a.means_.ravel()[u].tolist(), "sd": np.sqrt(a.covariances_.ravel()[u]).tolist(), "err_mix": float((lab != z).mean()), "err_km": float((kl != z).mean()), "centres": q.tolist(), "limit_km": float(q.mean()), "limit_mix": float(gr[np.argmin(abs(P - .5))])}
B, E = [], []
for s in range(100): w, z = trucks(100 + s); B.append(int(np.argmin([gm(w, K).bic(w[:, None]) for K in (1, 2, 3, 4)])) + 1); a = gm(w, 2); u = np.argsort(a.means_.ravel()); c = np.sort(km(w[:, None], 2, 10).cluster_centers_.ravel()).mean(); E.append([(np.argsort(u)[a.predict(w[:, None])] != z).mean(), ((w > c) != z).mean()])
res["trucks"]["bic_choice"] = np.bincount(B, minlength=5)[1:].tolist(); res["trucks"]["mean_err"] = np.mean(E, 0).tolist(); print(res["bic"], res["trucks"])
# ---- 4 ----
G, y = load_digits(return_X_y=True); part = np.random.default_rng(0).permutation(len(y)) % 5; c = km(G, 10, 50).labels_; maj = np.array([np.bincount(y[c == k], minlength=10).argmax() for k in range(10)])
res["digits"] = {"right": float((maj[c] == y).mean()), "majorities": maj.tolist(), "rand": float(rand_score(y, c)), "table": np.array([[((y == i) & (c == k)).sum() for k in range(10)] for i in range(10)]).tolist()}
def pca(X): m = X.mean(0); s, V = np.linalg.svd(X - m, full_matrices=False)[1:]; return m, V.T, s ** 2 / len(X)
def nn(A, a, B): d = (A ** 2).sum(1) + (B ** 2).sum(1)[:, None] - 2 * B @ A.T; return a[d.argmin(1)]
F = [pca(G[part != k]) for k in range(5)]; q_ = [1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 64]; res["digits"]["q"] = q_; res["digits"]["nn"] = [float(np.mean(np.concatenate([nn((G[part != k] - F[k][0]) @ F[k][1][:, :q], y[part != k], (G[part == k] - F[k][0]) @ F[k][1][:, :q]) != y[part == k] for k in range(5)]))) for q in q_]
lam = pca(G)[2]; res["digits"]["lam"] = lam.tolist(); res["digits"]["kept"] = (np.cumsum(lam) / lam.sum()).tolist(); print({k: v for k, v in res["digits"].items() if k not in ("lam", "kept")}, [round(res["digits"]["kept"][i - 1], 4) for i in (1, 2, 10, 20, 21, 28, 29, 30, 40, 41)])
# ---- 5 ----
bc = load_breast_cancer(); Z = bc.data; m, V, l = pca(Z); S = (Z - Z.mean(0)) / Z.std(0); lz = pca(S)[2]; j = int(np.argmax(abs(V[:, 0]))); res["cancer"] = {"raw": (l / l.sum())[:3].tolist(), "feature": str(bc.feature_names[j]), "loading": float(abs(V[j, 0])), "scaled": (np.cumsum(lz) / lz.sum())[:10].tolist()}
from sklearn.linear_model import LogisticRegression
def noisy(s, n=4000): g = np.random.default_rng(s); y = g.integers(2, size=n); return np.c_[g.normal(0, 10, n), g.normal(0, 1, n) + 3 * (y - .5)], y
(A, a), (B, b) = noisy(0), noisy(1); m, V, l = pca(A); one = LogisticRegression().fit((A - m) @ V[:, :1], a); two = LogisticRegression().fit((A - m) @ V, a); res["ignored"] = {"kept": float(l[0] / l.sum()), "err1": float((one.predict((B - m) @ V[:, :1]) != b).mean()), "err2": float((two.predict((B - m) @ V) != b).mean())}; print(res["cancer"], res["ignored"])
# ---- 6 ----
def bridge(g, n, shift=0.): T = g.normal(20, 8, n); return np.c_[.50 * T + g.normal(0, .3, n), .40 * T + g.normal(0, .3, n) + shift]
g = np.random.default_rng(0); A = bridge(g, 1000); m, V, l = pca(A); V = V * np.sign(V[0]); s = A.std(0); ex = np.array([[.25 * 64 + .09, .2 * 64], [.2 * 64, .16 * 64 + .09]]); le, Ve = np.linalg.eigh(ex)
N, Q = bridge(g, 100000), bridge(g, 100000, 1.5); al = lambda P, j: (abs(P[:, j] - m[j]) > 2.576 * s[j]).mean(); sm = lambda P: (abs((P - m) @ V[:, 1]) > 2.576 * np.sqrt(l[1])).mean()
res["bridge"] = {"mean": m.tolist(), "sd": s.tolist(), "corr": float(np.corrcoef(A.T)[0, 1]), "lam": l.tolist(), "V": V.tolist(), "exact_lam": le[::-1].tolist(), "false": [al(N, 0), al(N, 1), sm(N)], "found": [al(Q, 0), al(Q, 1), sm(Q)], "first": A[:300].tolist()}; print({k: v for k, v in res["bridge"].items() if k != "first"})
json.dump(res, open(os.path.join(HERE, "ch10_results.json"), "w"), indent=1)
