import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, y = np.c_[D[:, :7], np.log(D[:, 7])], D[:, 8]
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
order = np.random.default_rng(0).permutation(mix.max() + 1)
te = np.isin(mix, order[:107])                # split of Chapter 1
m, s = X[~te].mean(0), X[~te].std(0)          # training values only
A, a, B, b = (X[~te] - m) / s, y[~te], (X[te] - m) / s, y[te]
one = lambda X: np.c_[X, np.ones(len(X))]     # the column of ones

def least_squares(X, y):                      # by the SVD
    U, S, Vt = np.linalg.svd(one(X), full_matrices=False)
    return Vt.T @ ((U.T @ y) / S)

def ridge(X, y, lam):                         # b is not punished
    X = one(X); P = lam * np.eye(X.shape[1]); P[-1, -1] = 0
    return np.linalg.solve(X.T @ X + P, X.T @ y)

def descent(X, y, eta, steps):                # mean of the gradients
    X = one(X); w = np.zeros(X.shape[1])
    for t in range(steps):
        w = w - eta * X.T @ (X @ w - y) / len(y)
    return w

rmse = lambda w, X, y: np.sqrt(np.mean((one(X) @ w - y) ** 2))
W = {"least squares      ": least_squares(A, a),
     "ridge, lambda = 100": ridge(A, a, 100),
     "descent, 100 steps ": descent(A, a, 0.4, 100),
     "descent, 3000 steps": descent(A, a, 0.4, 3000)}
for name, w in W.items():
    print(name, " train %.3f  test %.3f"
          % (rmse(w, A, a), rmse(w, B, b)))
ls, ri, _, gd = W.values()
print("weights", ls.round(2).tolist())
for w, lib in ((ls, LinearRegression()), (gd, LinearRegression()),
               (ri, Ridge(alpha=100))):
    print(type(lib).__name__, "gives the same weights:",
          np.allclose(w[:-1], lib.fit(A, a).coef_, atol=1e-6))
