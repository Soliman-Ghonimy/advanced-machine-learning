import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score

def roc(s, y):                        # Algorithm EmpiricalROC
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]        # end of each tie
    PD = np.cumsum(y == 1)[last] / np.sum(y == 1)
    PFA = np.cumsum(y == 0)[last] / np.sum(y == 0)
    return np.r_[0, PFA], np.r_[0, PD]

def auc(s, y):                        # area by trapezia
    PFA, PD = roc(s, y)
    return np.sum(np.diff(PFA) * (PD[1:] + PD[:-1]) / 2)

def score(X, y, Z):                   # LDA of Chapter 2, without b
    X0, X1 = X[y == 0], X[y == 1]
    S = (X0 - X0.mean(0)).T @ (X0 - X0.mean(0))
    S = S + (X1 - X1.mean(0)).T @ (X1 - X1.mean(0))
    return Z @ np.linalg.solve(S / len(X), X1.mean(0) - X0.mean(0))

data = load_breast_cancer()
X, y = data.data, 1 - data.target             # 1: malignant
half = np.random.default_rng(0).permutation(len(y))
tr, te = half[:284], half[284:]
for name, cols in (("A", [1, 4]), ("B", [0])):
    s_tr = score(X[tr][:, cols], y[tr], X[tr][:, cols])
    s_te = score(X[tr][:, cols], y[tr], X[te][:, cols])
    t = np.quantile(s_tr[y[tr] == 1], 0.05, method="lower")
    alarm = s_te >= t                         # 95% on training
    ours, lib = auc(s_te, y[te]), roc_auc_score(y[te], s_te)
    print(name, "AUC %.4f (scikit-learn %.4f)" % (ours, lib),
          "P_D %.4f P_FA %.4f" % (alarm[y[te] == 1].mean(),
                                  alarm[y[te] == 0].mean()))
print("tests:", len(te), " malignant:", y[te].sum())
