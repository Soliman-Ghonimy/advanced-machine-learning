# ===================================================================
# ch06_experiments.py -- experiments of Chapter 6.
#  1. concrete, 8 features, 100 splits by mix (those of Table 4.1): least squares,
#     perceptron, logistic regression; calibration of logistic and naive Bayes
#  2. breast cancer, 30 features: perceptron until no error, size of the logistic
#     weights without a penalty, 200 halves (those of Chapter 3) for LDA and logistic
#  3. few training cases: LDA against logistic regression
#  4. digits: softmax regression, the 5 parts of Chapter 2, several lambda
# Writes ch06_results.json.  Data: UCI, CC BY 4.0.
# ===================================================================
import json, os
import numpy as np
from scipy.optimize import minimize
from sklearn.datasets import load_breast_cancer, load_digits
HERE = os.path.dirname(os.path.abspath(__file__))
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1)
G, y = np.c_[D[:, :7], np.log(D[:, 7])], (D[:, 8] >= 30).astype(int)
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def scale(F, tr): m, s = F[tr].mean(0), F[tr].std(0); return (F - m) / np.where(s > 0, s, 1)
aug = lambda A: np.c_[A, np.ones(len(A))]
def logistic(A, t, lam, it=100):             # Newton; b is not penalised
    X = aug(A); w = np.zeros(X.shape[1]); P = np.diag(np.r_[np.full(A.shape[1], lam), 0])
    for _ in range(it):
        p = sig(X @ w); g = X.T @ (p - t) + P @ w; H = X.T @ (X * np.maximum(p * (1 - p), 1e-12)[:, None]) + P
        d = np.linalg.solve(H, g); s = 1.; f = lambda w: np.logaddexp(0, X @ w).sum() - t @ (X @ w) + .5 * w @ P @ w
        while f(w - s * d) > f(w) + 1e-9 and s > 1e-6: s /= 2
        w = w - s * d
        if np.abs(s * d).max() < 1e-9: break
    return w
def lda(A, t, add=0.):
    a, b = A[t == 0], A[t == 1]; S = ((a - a.mean(0)).T @ (a - a.mean(0)) + (b - b.mean(0)).T @ (b - b.mean(0))) / len(t) + add * np.eye(A.shape[1])
    w = np.linalg.solve(S, b.mean(0) - a.mean(0)); return np.r_[w, -.5 * (a.mean(0) + b.mean(0)) @ w + np.log(len(b) / len(a))]
def perceptron(A, t, epochs, seed=0):
    Z = aug(A) * (2 * t - 1)[:, None]; w = np.zeros(Z.shape[1]); n = 0; g = np.random.default_rng(seed); E = []
    for e in range(epochs):
        ch = 0
        for i in g.permutation(len(Z)):
            if Z[i] @ w <= 0: w = w + Z[i]; ch += 1
        n += ch; E.append(float((Z @ w <= 0).mean()))
        if ch == 0: break
    return w, n, e + 1, E
def naive(A, t, Q):
    f = [np.log(np.mean(t == k)) - .5 * (np.log(A[t == k].var(0)) + (Q - A[t == k].mean(0)) ** 2 / A[t == k].var(0)).sum(1) for k in (0, 1)]
    return sig(f[1] - f[0])
res, R, cal = {}, {}, {"logistic": [], "naive": [], "lda": []}
for seed in range(100):
    p = np.random.default_rng(seed).permutation(427); t = np.isin(mix, p[:107]); Z = scale(G, ~t); A, a, B, b = Z[~t], y[~t], Z[t], y[t]
    ls = np.linalg.lstsq(aug(A), 2 * a - 1., rcond=None)[0]; W = {"least squares": ls, "logistic": logistic(A, a, 1), "logistic0": logistic(A, a, 0), "lda": lda(A, a)}
    pw, _, _, E = perceptron(A, a, 100, seed); W["perceptron"] = pw
    if seed == 0: res["perceptron_run"] = E
    for k, w in W.items(): R.setdefault(k, []).append([float(((aug(Q) @ w > 0) != c).mean()) for Q, c in ((A, a), (B, b))])
    R.setdefault("perceptron range", []).append([min(E[50:]), max(E[50:])])
    cal["logistic"].append(np.c_[sig(aug(B) @ W["logistic"]), b]); cal["naive"].append(np.c_[naive(A, a, B), b]); cal["lda"].append(np.c_[sig(aug(B) @ W["lda"]), b])
res["concrete"] = {k: [np.mean(v, 0).tolist(), np.std(v, 0).tolist(), v[0]] for k, v in R.items()}; print(json.dumps(res["concrete"], indent=0))
res["cal"] = {}
for k, v in cal.items():
    v = np.concatenate(v); i = np.minimum((v[:, 0] * 10).astype(int), 9)
    res["cal"][k] = {"bins": [[float(v[i == j, 0].mean()), float(v[i == j, 1].mean()), int((i == j).sum())] for j in range(10)], "log_loss": float(-np.mean(v[:, 1] * np.log(np.clip(v[:, 0], 1e-15, 1)) + (1 - v[:, 1]) * np.log(np.clip(1 - v[:, 0], 1e-15, 1))))}
    print(k, np.round(res["cal"][k]["bins"], 3).tolist(), res["cal"][k]["log_loss"])
# ---- breast cancer ------------------------------------------------------------
C = load_breast_cancer(); X, c = C.data, 1 - C.target; Z = scale(X, np.ones(len(c), bool))
Q = aug(Z) * (2 * c - 1)[:, None]
def fixed(Q, epochs):                        # samples in the order of the file
    w, n = np.zeros(Q.shape[1]), 0
    for e in range(epochs):
        ch = 0
        for z in Q:
            if z @ w <= 0: w = w + z; ch += 1
        n += ch
        if ch == 0: break
    return w, n, e + 1
def margin(Q):                               # largest margin: dual of min |w|^2 / 2 with Q w >= 1
    K = Q @ Q.T; r = minimize(lambda a: (.5 * a @ K @ a - a.sum(), K @ a - 1), np.zeros(len(Q)), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(Q), options=dict(maxiter=200000, maxfun=400000, ftol=1e-16, gtol=1e-10, maxcor=50))
    w = Q.T @ r.x; return w, float((Q @ w).min() / np.linalg.norm(w)), float(1 / np.sqrt(-2 * r.fun))   # reached, upper bound
tr = np.random.default_rng(0).permutation(len(c))[:284]; M = np.isin(np.arange(len(c)), tr); H = aug(scale(X, M)); Qh = (H * (2 * c - 1)[:, None])[tr]
w, n, e = fixed(Qh, 20000); wm, g0, g1 = margin(Qh); R2 = float((Qh ** 2).sum(1).max())
res["half"] = {"updates": n, "epochs": e, "test": float(((H[~M] @ w > 0) != c[~M]).mean()), "margin": g0, "margin_up": g1, "R2": R2, "bound": R2 / g0 ** 2}
w, n, e, E = perceptron(Z, c, 20000); wm, g0, g1 = margin(Q); R2 = float((Q ** 2).sum(1).max())
res["all"] = {"updates": n, "epochs": e, "errors": int((Q @ w <= 0).sum()), "margin": g0, "margin_up": g1, "R2": R2, "bound_low": R2 / g1 ** 2}
print(res["half"], res["all"])
def auc(s, q): r = np.argsort(np.argsort(s)) + 1.; m = (q == 1).sum(); return float((r[q == 1].sum() - m * (m + 1) / 2) / m / (len(q) - m))
res["cancer"] = {}
for lam in (0, 1e-3, .1, 1, 10):
    E = []
    for s in range(100 if lam else 1):
        p = np.random.default_rng(s).permutation(len(c)); tr, te = p[:284], p[284:]; M = np.isin(np.arange(len(c)), tr); S = scale(X, M); w = logistic(S[tr], c[tr], lam, 60 if lam else 25); f = aug(S[te]) @ w
        E.append([((aug(S[tr]) @ w > 0) != c[tr]).mean(), ((f > 0) != c[te]).mean(), auc(f, c[te]), np.linalg.norm(w[:-1])])
    res["cancer"]["%g" % lam] = np.mean(E, 0).tolist(); print(lam, np.round(np.mean(E, 0), 4), np.round(E[0], 4))
E = []
for s in range(100): p = np.random.default_rng(s).permutation(len(c)); tr, te = p[:284], p[284:]; w = lda(X[tr], c[tr]); f = aug(X[te]) @ w; E.append([((aug(X[tr]) @ w > 0) != c[tr]).mean(), ((f > 0) != c[te]).mean(), auc(f, c[te])])
res["cancer"]["lda"] = np.mean(E, 0).tolist(); print("lda", np.mean(E, 0))
# ---- few training cases (concrete mixes) -------------------------------------------
few = {}
for m in (10, 20, 40, 80, 160, 320):
    E = []
    for s in range(200):
        p = np.random.default_rng(s).permutation(427); t = np.isin(mix, p[:107]); r = np.isin(mix, p[107:107 + m])
        if len(np.unique(y[r])) < 2 or np.bincount(y[r]).min() < 2: continue
        S = scale(G, r); S[:, G[r].std(0) == 0] = 0; E.append([((aug(S[t]) @ w > 0) != y[t]).mean() for w in (lda(S[r], y[r], 1e-3), logistic(S[r], y[r], 1e-3), logistic(S[r], y[r], 1))])
    few[m] = np.mean(E, 0).tolist() + [len(E)]; print(m, np.round(few[m], 4))
res["few"] = few
# ---- digits: softmax regression ------------------------------------------------------
X, q = load_digits(return_X_y=True); X = X / 16; fold = np.random.default_rng(0).permutation(len(q)) % 5; Y = np.eye(10)[q]; dg = {}
def softmax(A, T, lam):
    A = aug(A); n = A.shape[1]
    def f(v):
        W = v.reshape(n, 10); z = A @ W; z = z - z.max(1, keepdims=True); l = np.log(np.exp(z).sum(1)); P = np.exp(z - l[:, None]); w = W.copy(); w[-1] = 0
        return (l - (T * z).sum(1)).sum() + .5 * lam * (w ** 2).sum(), (A.T @ (P - T) + lam * w).ravel()
    return minimize(f, np.zeros(n * 10), jac=True, method="L-BFGS-B", options={"maxiter": 3000, "maxfun": 4000}).x.reshape(n, 10)
for lam in (1,):
    E = []
    for f in range(5):
        W = softmax(X[fold != f], Y[fold != f], lam); E.append([((aug(X[i]) @ W).argmax(1) != q[i]).mean() for i in (fold != f, fold == f)])
    dg["%g" % lam] = np.mean(E, 0).tolist(); print("softmax", lam, np.round(100 * np.mean(E, 0), 2))
res["digits"] = dg
json.dump(res, open(os.path.join(HERE, "ch06_results.json"), "w"), indent=1)
