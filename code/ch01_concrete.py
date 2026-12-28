import numpy as np
from sklearn.neighbors import NearestCentroid

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
binder = D[:, 0] + D[:, 1] + D[:, 2]          # cement + slag + ash
X = np.c_[D[:, 3] / binder, np.log(D[:, 7])]  # water ratio, log age
y = (D[:, 8] >= 30).astype(int)               # 1: at least 30 MPa

# all specimens of one mix go to the same side of the split
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
rng = np.random.default_rng(0)
order = rng.permutation(mix.max() + 1)
test = np.isin(mix, order[:107])              # 107 of the 427 mixes
Xtr, ytr, Xte, yte = X[~test], y[~test], X[test], y[test]

def train(X, y):                    # TrainNearestMean
    m, s = X.mean(0), X.std(0)
    Z = (X - m) / s
    return m, s, np.array([Z[y == k].mean(0) for k in (0, 1)])

def predict(X, model):              # TestNearestMean
    m, s, mu = model
    Z = (X - m) / s
    return ((Z[:, None] - mu) ** 2).sum(2).argmin(1)

model = train(Xtr, ytr)
error = lambda X, y: (predict(X, model) != y).mean().round(4)
print("class means", model[2].round(3).tolist())
print("training error", error(Xtr, ytr), "on", len(ytr))
print("test error", error(Xte, yte), "on", len(yte))
print("always 'pass':", (yte != 1).mean().round(4))
m, s, _ = model
lib = NearestCentroid().fit((Xtr - m) / s, ytr)
same = lib.predict((Xte - m) / s) == predict(Xte, model)
print("same as scikit-learn:", same.all())
