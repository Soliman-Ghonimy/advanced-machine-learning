import warnings
import numpy as np
from sklearn.neural_network import MLPRegressor
warnings.filterwarnings("ignore")             # "not yet converged"

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, y = D[:, :8], D[:, 8]
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
order = np.random.default_rng(0).permutation(mix.max() + 1)
te = np.isin(mix, order[:107])                # split of Chapter 1
tr = ~te
rmse = lambda f: np.sqrt(np.mean((f - y[te]) ** 2))

ages = {"raw age": lambda a: a, "log of age": np.log}
for name, change in ages.items():
    F = X.copy()
    F[:, 7] = change(F[:, 7])
    F = (F - F[tr].mean(0)) / F[tr].std(0)    # networks need this
    m, s = y[tr].mean(), y[tr].std()
    P = []
    for seed in range(10):
        net = MLPRegressor(hidden_layer_sizes=(64, 64), alpha=0.1,
                learning_rate_init=0.003, random_state=seed)
        net.fit(F[tr], (y[tr] - m) / s)
        P.append(m + s * net.predict(F[te]))
    e = [rmse(p) for p in P]
    print("%-10s  single networks %.2f to %.2f   average of ten %.2f"
          % (name, min(e), max(e), rmse(np.mean(P, 0))))
print("parameters", sum(w.size for w in net.coefs_ + net.intercepts_),
      "  samples", tr.sum())
