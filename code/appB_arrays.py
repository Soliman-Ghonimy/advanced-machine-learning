import numpy as np

X = np.array([[1., 2], [3, 4], [5, 6]])   # 3 samples, 2 features
print("shape", X.shape, " second sample", X[1])
print("mean of each feature", X.mean(0))
print("mean of each sample ", X.mean(1))
print("features minus their means\n", X - X.mean(0))
print("samples with x1 > 2\n", X[X[:, 0] > 2])
w, b = np.array([1., -1]), 0.5
print("all three scores at once", X @ w + b)

y = np.array([1., 2, 3])                  # shape (3,)
p = np.array([[1.], [2], [3]])            # shape (3, 1)
print("shape of y - p:", (y - p).shape)
print("mean square: %.4f, should be 0" % ((y - p) ** 2).mean())
