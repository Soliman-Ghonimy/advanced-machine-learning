import numpy as np
from sklearn.datasets import load_digits

def train(X, y, lam, shared):
    K, n, model, S = y.max() + 1, X.shape[1], [], 0
    for k in range(K):                       # one class at a time
        Z = X[y == k]
        P, mu = len(Z) / len(X), Z.mean(axis=0)
        C = np.cov(Z.T, bias=True)
        model.append([P, mu, C])
        S = S + P * C                        # pooled covariance
    for m in model:                          # shared=True: LDA
        m[2] = (S if shared else m[2]) + lam * np.eye(n)
    return model

def test(X, model):
    f = []
    for P, mu, C in model:
        D = X - mu
        d2 = (D * np.linalg.solve(C, D.T).T).sum(axis=1)
        f.append(np.log(P) - 0.5 * np.linalg.slogdet(C)[1] - 0.5 * d2)
    return np.argmax(f, axis=0)              # largest f_k wins

X, y = load_digits(return_X_y=True)          # 1797 images, 64 pixels
fold = np.random.default_rng(0).permutation(len(y)) % 5
for name, lam, shared in (("LDA", 1, True), ("QDA", 0.001, False),
                          ("QDA", 1, False)):
    e = [np.mean(test(X[fold == j], train(X[fold != j], y[fold != j],
                 lam, shared)) != y[fold == j]) for j in range(5)]
    print(name, "lambda", lam, "test error", round(np.mean(e), 4))
