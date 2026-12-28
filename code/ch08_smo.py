import numpy as np
from sklearn.svm import SVC

def smo(K, y, C, tol=1e-6):                   # K = Gram matrix
    a, v = np.zeros(len(y)), y.astype(float)  # v: votes for b
    while True:
        up = np.where(y > 0, a < C, a > 0)    # a*y may grow
        down = np.where(y > 0, a > 0, a < C)  # a*y may fall
        i = np.where(up, v, -np.inf).argmax()
        j = np.where(down, v, np.inf).argmin()
        if v[i] - v[j] <= tol:
            return a, (v[i] + v[j]) / 2
        t = (v[i] - v[j]) / (K[i, i] + K[j, j] - 2 * K[i, j])
        t = min(t, C - a[i] if y[i] > 0 else a[i],
                a[j] if y[j] > 0 else C - a[j])
        a[i] += y[i] * t
        a[j] -= y[j] * t
        v -= t * (K[i] - K[j])

X = np.array([[0, 2], [2, 1], [4, 3]])        # Example 8.2
y = np.array([-1, 1, 1])
a, b = smo(X @ X.T, y, np.inf)
print("alpha", a.round(4), " w", (a * y) @ X, " b", round(b, 4))

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, y = np.c_[D[:, :7], np.log(D[:, 7])], np.where(D[:, 8] >= 30, 1, -1)
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
order = np.random.default_rng(0).permutation(mix.max() + 1)
te = np.isin(mix, order[:107])                # split of Chapter 1
X = (X - X[~te].mean(0)) / X[~te].std(0)
A, B = X[~te], X[te]

def rbf(A, B, kappa=0.1):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1) - 2 * A @ B.T
    return np.exp(-kappa * d2)

for name, k in (("linear", lambda A, B: A @ B.T), ("rbf   ", rbf)):
    a, b = smo(k(A, A), y[~te], 10)
    f = k(B, A) @ (a * y[~te]) + b
    lib = SVC(C=10, kernel=k).fit(A, y[~te])
    print(name, " support vectors", (a > 0).sum(), " test error",
          np.mean(np.sign(f) != y[te]).round(4), " as library:",
          np.allclose(f, lib.decision_function(B), atol=0.01))
