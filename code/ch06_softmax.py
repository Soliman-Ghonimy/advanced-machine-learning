import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

def softmax(Z):                               # one row for each image
    Z = Z - Z.max(axis=1, keepdims=True)      # no overflow
    P = np.exp(Z)
    return P / P.sum(axis=1, keepdims=True)

def train(X, Y, lam, eta, steps):             # Algorithm TrainSoftmax
    W, b = np.zeros((X.shape[1], Y.shape[1])), 0
    for t in range(steps):
        Delta = softmax(X @ W + b) - Y        # m x K
        G = X.T @ Delta + lam * W
        W = W - eta * G / len(X)
        b = b - eta * Delta.mean(axis=0)
    return W, b

X, c = load_digits(return_X_y=True)
X, Y = X / 16, np.eye(10)[c]                  # one-hot targets
fold = np.random.default_rng(0).permutation(len(c)) % 5
tr, te = fold != 0, fold == 0               # first part of Chapter 2
W, b = train(X[tr], Y[tr], 1, 2, 5000)
P = softmax(X[te] @ W + b)
e = lambda Z, c: (Z.argmax(1) != c).mean().round(4)
print("training error", e(X[tr] @ W + b, c[tr]),
      " test error", e(P, c[te]))
lib = LogisticRegression(C=1, tol=1e-8, max_iter=5000)
Q = lib.fit(X[tr], c[tr]).predict_proba(X[te])
print("largest difference from scikit-learn: %.3f"
      % abs(P - Q).max())
i = np.flatnonzero(P.argmax(1) != c[te])[:3]
for k in i:
    print("true", c[te][k], " predicted", P[k].argmax(),
          " probability %.2f" % P[k].max())
