import numpy as np
from sklearn.ensemble import (GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.tree import DecisionTreeRegressor

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, y = D[:, :8], D[:, 8]
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
order = np.random.default_rng(0).permutation(mix.max() + 1)
te = np.isin(mix, order[:107])                # split of Chapter 1
A, a, B, b = X[~te], y[~te], X[te], y[te]
rmse = lambda f, y: np.sqrt(np.mean((f - y) ** 2))

def boost(A, a, B, trees, eta, depth):
    f, g = np.full(len(A), a.mean()), np.full(len(B), a.mean())
    for t in range(1, trees + 1):
        h = DecisionTreeRegressor(max_depth=depth, random_state=0)
        h.fit(A, a - f)                       # learn what is missing
        f, g = f + eta * h.predict(A), g + eta * h.predict(B)
        if t in (1, 10, 100, trees):
            print("trees %3d  training %6.3f  test %6.3f"
                  % (t, rmse(f, a), rmse(g, b)))
    return g

g = boost(A, a, B, 500, 0.1, 4)
lib = GradientBoostingRegressor(n_estimators=500, learning_rate=0.1,
                                max_depth=4, random_state=0)
print("library    test %.3f" % rmse(lib.fit(A, a).predict(B), b))

rng, votes = np.random.default_rng(0), 0      # bagging by hand
for t in range(200):
    i = rng.integers(len(A), size=len(A))     # with replacement
    h = DecisionTreeRegressor(random_state=t).fit(A[i], a[i])
    votes += h.predict(B) / 200
forest = RandomForestRegressor(200, max_features=3, oob_score=True,
                               random_state=0).fit(A, a)
print("bagging    test %.3f" % rmse(votes, b))
print("forest     test %.3f  out of bag %.3f"
      % (rmse(forest.predict(B), b), rmse(forest.oob_prediction_, a)))
