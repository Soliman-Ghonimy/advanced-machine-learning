import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def estimate(X):                    # step 1 of Algorithm TrainLDA
    m = len(X)
    mu = X.sum(axis=0) / m
    Sigma = X.T @ X / m - np.outer(mu, mu)
    return m, mu, Sigma

def train(X0, X1):
    m0, mu0, S0 = estimate(X0)
    m1, mu1, S1 = estimate(X1)
    S = (m0 * S0 + m1 * S1) / (m0 + m1)          # step 2: pooled
    w = np.linalg.solve(S, mu1 - mu0)            # step 3
    b = -0.5 * (mu1 + mu0) @ w + np.log(m1 / m0) # step 4
    return w, b

def test(x, w, b):
    return int(w @ x + b > 0)       # 1 for class 1, 0 for class 0

X0 = np.array([[0, 0], [2, 0], [0, 2], [2, 2]])
X1 = np.array([[4, 3], [6, 5]])
w, b = train(X0, X1)
print("ours   ", w.round(4), round(b, 4))
print("class of (3, 2):", test(np.array([3, 2]), w, b))

X, y = np.vstack([X0, X1]), np.repeat([0, 1], [4, 2])
lda = LinearDiscriminantAnalysis(solver="lsqr").fit(X, y)
print("sklearn", lda.coef_[0].round(4), lda.intercept_[0].round(4))
