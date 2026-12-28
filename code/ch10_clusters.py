import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X = np.unique(D[:, :7], axis=0)               # 427 mixes, no strengths
X = (X - X.mean(0)) / X.std(0)
rng = np.random.default_rng(0)
dist2 = lambda X, M: ((X[:, None] - M[None]) ** 2).sum(2)

def seeds(X, K):                              # k-means++
    M = X[rng.integers(len(X))][None]
    while len(M) < K:
        d = dist2(X, M).min(1)
        M = np.vstack([M, X[rng.choice(len(X), p=d / d.sum())]])
    return M

def kmeans(X, M):
    while True:
        c = dist2(X, M).argmin(1)             # nearest centre
        N = np.array([X[c == k].mean(0) if (c == k).any() else M[k]
                      for k in range(len(M))])
        if np.allclose(N, M):
            return dist2(X, M).min(1).sum(), c, M
        M = N

for name, start in (("random ", lambda: X[rng.choice(427, 5, False)]),
                    ("k-means++", lambda: seeds(X, 5))):
    J = np.array([kmeans(X, start())[0] for _ in range(200)])
    print(name, "best %.1f  median %.1f  worst %.1f"
          % (J.min(), np.median(J), J.max()))
lib = KMeans(5, n_init=200, random_state=0).fit(X)
print("library   best %.1f" % lib.inertia_)

def em(x, p, mu, var, steps):                 # mixture on a line
    for t in range(steps):
        d = p * np.exp(-(x[:, None] - mu) ** 2 / (2 * var))
        d /= np.sqrt(2 * np.pi * var)
        r = d / d.sum(1, keepdims=True)       # E step
        n = r.sum(0)                          # M step
        p, mu = n / len(x), x @ r / n
        var = ((x[:, None] - mu) ** 2 * r).sum(0) / n
        if t in (0, 1, 5, 20, steps - 1):
            print("step %3d  ln L %.3f" % (t, np.log(d.sum(1)).sum()))
    return p, mu, np.sqrt(var)

g = np.random.default_rng(1)                  # 600 trucks (t)
w = np.r_[g.normal(18, 2.5, 240), g.normal(34, 7, 360)][:, None]
start = [np.array(v) for v in ([.5, .5], [10., 20], [25., 25])]
print("p, mu, sigma:", *[a.round(3) for a in em(w[:, 0], *start, 200)])
lib = GaussianMixture(2, tol=1e-9, max_iter=999, random_state=0).fit(w)
print("library: means", np.sort(lib.means_.ravel()).round(3),
      " ln L %.3f" % (lib.score(w) * len(w)))
