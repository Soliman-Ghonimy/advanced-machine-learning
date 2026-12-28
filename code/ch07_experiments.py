# ===================================================================
# ch07_experiments.py -- experiments of Chapter 7 (generalisation).
#  1. strength gain curve: exact bias^2 and variance of polynomials, fixed ages
#  2. choosing features before the cross-validation: labels that are pure noise
#  3. concrete strength: five models, 5-fold validation by mixes, 100 splits
#  4. learning curves of degree 1 and 2 (concrete)
#  5. gap between test and training error of logistic regression, and the VC bound
#  6. random features, more weights than samples (double descent)
#  7. digits: true labels and random labels, 5,000 random features
#  8. leave-one-out: shortcut against 1,030 separate fits
# Writes ch07_results.json.  Data: UCI, CC BY 4.0.
# ===================================================================
import json, os, warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1)
G, y = np.c_[D[:, :7], np.log(D[:, 7])], D[:, 8]; mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
rmse = lambda e: float(np.sqrt(np.mean(e ** 2))); res = {}
def scale(F, tr): m, s = F[tr].mean(0), F[tr].std(0); return (F - m) / np.where(s > 0, s, 1)
def design(F, tr, d): Z = scale(F, tr); return Z if d == 1 else scale(PolynomialFeatures(d, include_bias=False).fit_transform(Z), tr)
def ridge(A, t, l):                          # b is not penalised; l = 0: shortest least squares solution
    b, c = t.mean(), A.mean(0); U, S, V = np.linalg.svd(A - c, full_matrices=False); g = S / (S * S + l) if l > 0 else np.where(S > 1e-10 * S[0], 1 / np.maximum(S, 1e-300), 0)
    w = V.T @ (g * (U.T @ (t - b))); return w, b - c @ w
# ---- 1. bias and variance, computed exactly -------------------------------------
age = np.arange(1, 30, 2.); f = 45 * age / (3 + age); sg = 3.; u = (age - 15) / 14; m = len(age); B = []
for d in range(9):
    Q = np.linalg.qr(np.vander(u, d + 1, increasing=True))[0]; r = f - Q @ (Q.T @ f); B.append([float(r @ r / m), sg ** 2 * (d + 1) / m])
g = np.random.default_rng(0); MC = []
for d in (1, 3, 8):                          # check with 20,000 artificial series
    Q = np.linalg.qr(np.vander(u, d + 1, increasing=True))[0]; Y = f + sg * g.normal(size=(20000, m)); P = Y @ Q @ Q.T
    MC.append([d, float(((P.mean(0) - f) ** 2).mean()), float(P.var(0).mean()), float(((Y - P) ** 2).mean()), float(((f + sg * g.normal(size=P.shape) - P) ** 2).mean())])
res["bv"] = {"sigma": sg, "bias2": [b[0] for b in B], "var": [b[1] for b in B], "mc": MC}; print(np.round(B, 4), np.round(MC, 4))
# ---- 2. selection before validation ----------------------------------------------
def noise(seed, m=50, n=5000, k=20):
    g = np.random.default_rng(seed); X = g.normal(size=(m, n)); q = g.permutation(np.arange(m) % 2); fold = g.permutation(m) % 5
    def best(X, q): a, b = X[q == 0], X[q == 1]; return np.argsort(-(a.mean(0) - b.mean(0)) ** 2 / (len(a) * a.var(0) + len(b) * b.var(0)))[:k]
    def wrong(A, a, B, b): c0, c1 = A[a == 0].mean(0), A[a == 1].mean(0); return int(((((B - c1) ** 2).sum(1) < ((B - c0) ** 2).sum(1)) != b).sum())
    J = best(X, q); e = [0, 0]
    for i in range(5):
        t = fold == i; e[0] += wrong(X[~t][:, J], q[~t], X[t][:, J], q[t]); I = best(X[~t], q[~t]); e[1] += wrong(X[~t][:, I], q[~t], X[t][:, I], q[t])
    return [e[0] / m, e[1] / m]
E = np.array([noise(s) for s in range(100)]); res["noise"] = {"before": float(E[:, 0].mean()), "inside": float(E[:, 1].mean()), "sd": E.std(0).tolist()}; print(res["noise"])
# ---- 3. a complete choice ----------------------------------------------------------
MOD = [("least squares, degree 1", 1, 0), ("least squares, degree 2", 2, 0), ("ridge 10, degree 2", 2, 10), ("ridge 30, degree 3", 3, 30), ("least squares, degree 3", 3, 0)]
cv, te_, se = [], [], []; pick = []
for seed in range(100):
    p = np.random.default_rng(seed).permutation(427); t = np.isin(mix, p[:107]); part = np.full(427, -1); part[p[107:]] = np.arange(320) % 5; V, T, S = [], [], []
    for _, d, l in MOD:
        s = []
        for k in range(5): v = part[mix] == k; a = ~t & ~v; Q = design(G, a, d); w, b = ridge(Q[a], y[a], l); s.append(np.mean((Q[v] @ w + b - y[v]) ** 2))
        P = design(G, ~t, d); w, b = ridge(P[~t], y[~t], l); V.append(np.sqrt(np.mean(s))); S.append(np.std(np.sqrt(s), ddof=1) / 5 ** .5); T.append(rmse(P[t] @ w + b - y[t]))
    cv.append(V); te_.append(T); se.append(S); pick.append(int(np.argmin(V)))
cv, te_, se = map(np.array, (cv, te_, se)); i = np.arange(100)
res["choice"] = {"models": [q[0] for q in MOD], "cv0": cv[0].tolist(), "se0": se[0].tolist(), "test0": te_[0].tolist(), "cv": cv.mean(0).tolist(), "test": te_.mean(0).tolist(), "pick": np.bincount(pick, minlength=5).tolist(), "chosen_cv": float(cv[i, pick].mean()), "chosen_test": float(te_[i, pick].mean()), "best_test": float(te_.min(1).mean())}; print(json.dumps(res["choice"], indent=0))
# ---- 4. learning curves ------------------------------------------------------------
res["learn"] = {}
for m in (20, 40, 80, 160, 320):
    L = []
    for seed in range(100):
        p = np.random.default_rng(seed).permutation(427); t = np.isin(mix, p[:107]); tr = np.isin(mix, p[107:107 + m]); r = []
        for d in (1, 2): P = design(G, tr, d); w, b = ridge(P[tr], y[tr], 1e-6); r += [rmse(P[tr] @ w + b - y[tr]), rmse(P[t] @ w + b - y[t])]
        L.append(r)
    res["learn"][m] = np.median(L, 0).tolist(); print(m, np.round(res["learn"][m], 2))
# ---- 5. observed gap and VC bound ----------------------------------------------------
c = (y >= 30).astype(int); res["gap"] = {}
for m in (50, 100, 200, 400, 700):
    L = []
    for seed in range(200):
        p = np.random.default_rng(seed).permutation(427); t = np.isin(mix, p[:107]); tr = np.random.default_rng(seed + 999).permutation(np.where(~t)[0])[:m]; Z = scale(G, tr); h = LogisticRegression(C=1e3, max_iter=2000).fit(Z[tr], c[tr]); L.append([(h.predict(Z[tr]) != c[tr]).mean(), (h.predict(Z[t]) != c[t]).mean()])
    a, b = np.mean(L, 0); d = 9; bound = np.sqrt(2 * d * np.log(np.e * m / d) / m) + np.sqrt(np.log(20) / 2 / m); res["gap"][m] = [float(a), float(b), float(bound), float(np.mean(np.array(L)[:, 1] - np.array(L)[:, 0]))]; print(m, np.round(res["gap"][m], 4))
# ---- 6. double descent ------------------------------------------------------------------
NS = [5, 10, 20, 50, 100, 150, 180, 195, 200, 205, 220, 250, 300, 500, 1000, 2000, 5000]; DD = []
for seed in range(50):
    p = np.random.default_rng(seed).permutation(427); t = np.isin(mix, p[:107]); tr = np.random.default_rng(seed).permutation(np.where(~t)[0])[:200]; Z = scale(G, tr); g = np.random.default_rng(1000 + seed)
    W = g.normal(size=(8, 5000)); W /= np.linalg.norm(W, axis=0); H = np.maximum(Z @ W + g.uniform(-2, 2, 5000), 0); r = []
    for N in NS:
        for l in (0, .01):
            A = H[:, :N] / np.sqrt(N); w, b = ridge(A[tr], y[tr], l); r += [rmse(A[tr] @ w + b - y[tr]), rmse(A[t] @ w + b - y[t])]
        r.append(float(np.linalg.norm(ridge(H[tr][:, :N] / np.sqrt(N), y[tr], 0)[0])))
    DD.append(np.reshape(r, (-1, 5)))
res["dd"] = {"N": NS, "median": np.median(DD, 0).tolist()}
for N, v in zip(NS, res["dd"]["median"]): print(N, np.round(v, 2))
# ---- 7. random labels ----------------------------------------------------------------------
X, q = load_digits(return_X_y=True); X = X / 16; fold = np.random.default_rng(0).permutation(len(q)) % 5; t = fold == 0; res["labels"] = {}
for nm in ("true", "random"):
    E = []
    for seed in range(5):
        g = np.random.default_rng(seed); W = g.normal(size=(64, 5000)); W /= np.linalg.norm(W, axis=0); Z = X - X[~t].mean(0); H = np.maximum(Z @ W + g.uniform(-1, 1, 5000) * .5, 0) / 5000 ** .5; k = q.copy()
        if nm == "random": k[~t] = g.permutation(k[~t])
        M = H[~t] - H[~t].mean(0); T = np.eye(10)[k[~t]]; a = np.linalg.lstsq(M @ M.T + 1e-12 * np.eye(len(M)), T - T.mean(0), rcond=None)[0]; F = lambda Q: (Q - H[~t].mean(0)) @ (M.T @ a) + T.mean(0)
        E.append([float((F(H[~t]).argmax(1) != k[~t]).mean()), float((F(H[t]).argmax(1) != q[t]).mean())])
    res["labels"][nm] = np.mean(E, 0).tolist(); print(nm, np.mean(E, 0), len(M))
# ---- 8. leave-one-out ----------------------------------------------------------------------
Z = np.c_[scale(G, np.ones(len(y), bool)), np.ones(len(y))]; hat = np.einsum("ij,ij->i", Z @ np.linalg.inv(Z.T @ Z), Z); e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; slow = [y[i] - Z[i] @ np.linalg.lstsq(np.delete(Z, i, 0), np.delete(y, i), rcond=None)[0] for i in range(len(y))]
res["loo"] = {"train": rmse(e), "short": rmse(e / (1 - hat)), "slow": rmse(np.array(slow)), "sum_h": float(hat.sum())}; print(res["loo"])
json.dump(res, open(os.path.join(HERE, "ch07_results.json"), "w"), indent=1)
