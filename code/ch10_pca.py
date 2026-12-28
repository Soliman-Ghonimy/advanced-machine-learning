import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X, y = load_digits(return_X_y=True)           # 1797 images, 64 pixels
part = np.random.default_rng(0).permutation(len(y)) % 5

def pca(X):
    m = X.mean(0)
    s, V = np.linalg.svd(X - m, full_matrices=False)[1:]
    return m, V.T, s ** 2 / len(X)            # mean, directions, lambda

def nearest(A, a, B):                         # one nearest neighbour
    d = (A ** 2).sum(1) + (B ** 2).sum(1)[:, None] - 2 * B @ A.T
    return a[d.argmin(1)]

m, V, lam = pca(X)
print("  q  variance kept   lost   reconstruction  1-NN error")
for q in (2, 5, 10, 20, 30, 64):
    Z = (X - m) @ V[:, :q]
    back, wrong = m + Z @ V[:, :q].T, 0
    for k in range(5):                        # learn on 4 parts
        A, B = X[part != k], X[part == k]
        mk, Vk = pca(A)[:2]
        A, B = (A - mk) @ Vk[:, :q], (B - mk) @ Vk[:, :q]
        f = nearest(A, y[part != k], B)
        wrong += (f != y[part == k]).sum()
    print("%3d %10.4f %12.2f %11.2f %14.4f"
          % (q, lam[:q].sum() / lam.sum(), lam[q:].sum(),
             ((X - back) ** 2).sum(1).mean(), wrong / len(y)))
lib = PCA(10).fit(X)
print("library %.4f" % lib.explained_variance_ratio_.sum())
