"""Builds the notebook of Chapter 10.  Run: python3 tools/make_ch10.py ; jupyter nbconvert --execute --inplace notebooks/ch10_*.ipynb"""
from lab import M, C, code, head, write
T = "Clustering, Mixtures and PCA"
cells = [
head(10, T, "All parts take about a minute. Data: Concrete Compressive Strength (Yeh, 1998) and Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, 1998), UCI, CC BY 4.0. The trucks and the bridge are simulated."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. Two depots, and a start that fails (Section 10.1)
Move a site or change the first depots. Can you find a start for the six sites that ends in a worse place?"""),
C("""def rounds(P, centres):
    P, V = np.asarray(P, float), np.asarray(centres, float)
    while True:
        d = ((P[:, None] - V[None]) ** 2).sum(2); c = d.argmin(1); N = np.array([P[c == k].mean(0) if (c == k).any() else V[k] for k in range(len(V))])
        print("  groups", c, "  J", d.min(1).sum().round(2), "->", ((P - N[c]) ** 2).sum().round(2), "  centres", N.tolist())
        if np.allclose(N, V): return c
        V = N
sites = [[2, 0], [1, 2], [3, 4], [5, 9], [7, 7], [9, 8]]
print("depots at A and B"); rounds(sites, sites[:2])
print("four samples, bad start"); rounds([[0, 0], [0, 2], [6, 0], [6, 2]], [[3, 0], [3, 2]]);"""),
M("""## 2. The programs of the chapter: K-means on the mixes, EM on the trucks (Sections 10.1 and 10.4)"""),
C(code("ch10_clusters.py")),
M("""## 3. Are the groups real? (Section 10.2)
Silhouettes for the mixes and for a cloud without any groups, with the same covariance. Compare the two columns."""),
C("""from sklearn.metrics import silhouette_score
cloud = np.random.default_rng(0).multivariate_normal(np.zeros(7), np.cov(X.T), 427)
for K in range(2, 9): print(K, *[round(silhouette_score(Z, KMeans(K, n_init=20, random_state=0).fit(Z).labels_), 3) for Z in (X, cloud)], sep="   ")"""),
M("""## 4. Two dendrograms (Section 10.3)
Add a borehole at km 12. Which tree changes more?"""),
C("""from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
km = np.array([0, 2, 5, 9, 15.]); fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
for ax, how in zip(axes, ("single", "complete")):
    Z = linkage(km[:, None], how); dendrogram(Z, labels=km.astype(int), ax=ax, color_threshold=0); ax.set_title(how); print(how, " joins at", Z[:, 2], "  three groups:", fcluster(Z, 3, "maxclust"))
plt.show()"""),
M("""## 5. EM climbs, and its trap (Section 10.4)
One component sits on the sample 1. Make its standard deviation smaller and smaller."""),
C("""x = np.array([1, 2, 4, 5.]); n = lambda x, m, s: np.exp(-(x - m) ** 2 / 2 / s ** 2) / s / np.sqrt(2 * np.pi)
print("one round by hand:"); print("  means and deviations", *[v.round(4) for v in em(x, np.array([.5, .5]), np.array([2., 4]), np.array([1., 1]), 1)[1:]])
print("one normal density: ln L %.2f" % np.log(n(x, 3, 2.5 ** .5)).sum())
for s in (1, .1, .01, 1e-4, 1e-8, 1e-20): print(f"second component at 1, deviation {s:g}: ln L {np.log(.5 * n(x, 3, 2.5 ** .5) + .5 * n(x, 1, s)).sum():.2f}")"""),
M("""## 6. Digits from a few numbers (Section 10.5)"""),
C(code("ch10_pca.py")),
C("""fig, axes = plt.subplots(3, 6, figsize=(8, 4))
for r, i in enumerate((3, 8, 25)):
    for c, q in enumerate((1, 2, 5, 10, 20, 64)):
        P = V[:, :q]; axes[r, c].imshow((m + P @ (P.T @ (X[i] - m))).reshape(8, 8), cmap="gray_r", vmin=0, vmax=16); axes[r, c].axis("off"); axes[0, c].set_title(f"q = {q}")
plt.show()"""),
M("""## 7. Is the bridge damaged? (Section 10.6)
Change the size of the damage. From which size on does the small component see it? When do the single sensors see it?"""),
C("""def bridge(g, k, shift=0.): T = g.normal(20, 8, k); return np.c_[.5 * T + g.normal(0, .3, k), .4 * T + g.normal(0, .3, k) + shift]
g = np.random.default_rng(0); H = bridge(g, 1000); mean, W, l = pca(H); print("eigenvalues", l, " directions", W.T.round(4).tolist())
z = (np.array([10, 9.5]) - mean) @ W[:, 1] / l[1] ** .5; print("today: %.2f standard deviations" % z)
for shift in (0, .3, .6, .9, 1.2, 1.5, 3, 6):
    N = bridge(g, 20000, shift) - mean; print(f"damage {shift:3.1f} mm:  sensor A {(abs(N[:, 0]) > 2.576 * H[:, 0].std()).mean():6.1%}   sensor B {(abs(N[:, 1]) > 2.576 * H[:, 1].std()).mean():6.1%}   small component {(abs(N @ W[:, 1]) > 2.576 * l[1] ** .5).mean():6.1%}")"""),
M("""## 8. Your turn
1. **Exercise 10.12.** Form 10, 20, 40 and 80 clusters from two thirds of the digits, name each after its most frequent digit and
   classify the last third by the nearest centre.
2. In Part 2 start EM with the means 30 and 31. How many steps does it need now?
3. Scale the pixels of the digits to variance 1 before PCA. Is the 1-NN error better or worse? Why is this a case where the features
   already have the same unit?"""),
]
write(10, T, cells)
