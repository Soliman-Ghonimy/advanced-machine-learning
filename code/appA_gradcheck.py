import numpy as np

def numerical_gradient(f, w, h=1e-5):
    w = np.array(w, dtype=float)       # a copy; no whole numbers
    g = np.zeros_like(w)
    for i in np.ndindex(w.shape):      # each element, matrices too
        e = np.zeros_like(w); e[i] = h
        g[i] = (f(w + e) - f(w - e)) / (2 * h)
    return g

X = np.array([[1., 1], [2, 1], [3, 1], [4, 1]])
y = np.array([2., 3, 5, 6]); w = np.array([1., 0])
f = lambda w: ((X @ w - y) ** 2).sum()
print("by the table:", 2 * X.T @ (X @ w - y))
print("numerically: ", numerical_gradient(f, w).round(4))
