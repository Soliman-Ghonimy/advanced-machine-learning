import numpy as np
from sklearn.linear_model import LogisticRegression

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, y = np.c_[D[:, :7], np.log(D[:, 7])], (D[:, 8] >= 30).astype(int)
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
order = np.random.default_rng(0).permutation(mix.max() + 1)
te = np.isin(mix, order[:107])                # split of Chapter 1
m, s = X[~te].mean(0), X[~te].std(0)
A, a, B, b = (X[~te] - m) / s, y[~te], (X[te] - m) / s, y[te]
one = lambda X: np.c_[X, np.ones(len(X))]
error = lambda w, X, y: ((one(X) @ w > 0) != y).mean().round(4)

def perceptron(X, y, epochs):                 # online mode, eta = 1
    X, y, w = one(X), 2 * y - 1, np.zeros(X.shape[1] + 1)
    rng = np.random.default_rng(0)
    for e in range(epochs):
        changed = 0
        for i in rng.permutation(len(X)):     # a new order each time
            if y[i] * (w @ X[i]) <= 0:        # <= : w = 0 must move
                w = w + y[i] * X[i]; changed += 1
        if changed == 0: break
    return w

def logistic(X, y, lam, eta, steps):          # gradient descent
    X, w = one(X), np.zeros(X.shape[1] + 1)
    P = lam * np.r_[np.ones(X.shape[1] - 1), 0]
    for t in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        w = w - eta * (X.T @ (p - y) + P * w) / len(y)
    return w

for epochs in (98, 99, 100):
    w = perceptron(A, a, epochs)
    print("perceptron, epoch", epochs, " test error", error(w, B, b))
w = logistic(A, a, 1, 1, 20000)
print("logistic regression   test error", error(w, B, b))
lib = LogisticRegression(C=1, tol=1e-10, max_iter=1000).fit(A, a)
print("same weights as the library:",
      np.allclose(w[:-1], lib.coef_[0], atol=1e-4))
