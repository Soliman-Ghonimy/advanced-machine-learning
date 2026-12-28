import numpy as np
from sklearn.neighbors import KNeighborsClassifier

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, y = np.c_[D[:, :7], np.log(D[:, 7])], (D[:, 8] >= 30).astype(int)
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
order = np.random.default_rng(0).permutation(mix.max() + 1)
te = np.isin(mix, order[:107])                # split of Chapter 1
m, s = X[~te].mean(0), X[~te].std(0)          # training values only
A, a, B, b = (X[~te] - m) / s, y[~te], (X[te] - m) / s, y[te]
d2 = ((B[:, None] - A) ** 2).sum(axis=2)      # test x training

def parzen(d2, a, h):                         # Gaussian window
    w = np.exp(-d2 / (2 * h ** 2))
    return (w[:, a == 1].sum(1) > w[:, a == 0].sum(1)).astype(int)

def knn(d2, a, k):                            # majority of k labels
    near = np.argsort(d2, axis=1, kind="stable")[:, :k]
    return (a[near].mean(axis=1) > 0.5).astype(int)

for h in (0.1, 0.5, 2):
    e = (parzen(d2, a, h) != b).mean()
    print("Parzen, h =", h, " test error", e.round(4))
for k in (1, 5, 25):
    lib = KNeighborsClassifier(k).fit(A, a).predict(B)
    e, e_lib = (knn(d2, a, k) != b).mean(), (lib != b).mean()
    print("k =", k, " test error", e.round(4),
          " library", e_lib.round(4))
