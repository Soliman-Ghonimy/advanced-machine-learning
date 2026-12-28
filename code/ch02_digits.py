# ===================================================================
# ch02_digits.py -- four Gaussian classifiers on the handwritten digits
# (1,797 images of 8 x 8 pixels in scikit-learn; UCI, CC BY 4.0).
# Mean of the test error over 5 folds for several amounts added to the
# diagonal of the covariance.  The amounts are examples: the test folds
# must not choose one.  Chapter 7 shows how to choose it by validation.
# Writes ch02_results.json.
# ===================================================================
import json, os
import numpy as np
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True); n, K = X.shape[1], 10
fold = np.random.default_rng(0).permutation(len(y)) % 5

def train(X, y, kind, add):
    mu = np.array([X[y == k].mean(0) for k in range(K)]); P = np.bincount(y) / len(y)
    C = [np.cov(X[y == k].T, bias=True) for k in range(K)]
    if kind == "mean": C = [np.eye(n)] * K
    if kind == "lda": C = [sum(p * c for p, c in zip(P, C))] * K
    return mu, P, [c + add * np.eye(n) for c in C]

def predict(X, model):
    f = []
    for m, p, C in zip(*model):
        L = np.linalg.cholesky(C); d = np.linalg.solve(L, (X - m).T)
        f.append(np.log(p) - np.log(np.diag(L)).sum() - 0.5 * (d ** 2).sum(0))
    return np.argmax(f, 0)

res = {"constant_pixels": [int((X[y == k].std(0) == 0).sum()) for k in range(K)],
       "rank": [int(np.linalg.matrix_rank(np.cov(X[y == k].T))) for k in range(K)]}
for name, kind, add in [("mean", "mean", 0), ("lda", "lda", 1)] + [("qda_%g" % a, "qda", a) for a in (1e-3, 1, 100)]:
    e = []
    for f in range(5):
        t = fold != f; M = train(X[t], y[t], kind, add)
        e.append([int((predict(X[t], M) != y[t]).sum()), int(t.sum()), int((predict(X[~t], M) != y[~t]).sum()), int((~t).sum())])
    e = np.array(e); res[name] = e.tolist()
    print(name, "train %.2f" % (100 * np.mean(e[:, 0] / e[:, 1])), "test %.2f" % (100 * np.mean(e[:, 2] / e[:, 3])), np.round(100 * e[:, 2] / e[:, 3], 1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch02_results.json"), "w"), indent=1)
print(res["constant_pixels"], res["rank"])
