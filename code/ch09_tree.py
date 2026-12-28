import numpy as np
from sklearn.tree import DecisionTreeClassifier

D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, y = D[:, :8], (D[:, 8] >= 30).astype(int)  # no scaling needed
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
order = np.random.default_rng(0).permutation(mix.max() + 1)
te = np.isin(mix, order[:107])                # split of Chapter 1
names = "cement slag ash water plast. coarse fine age".split()

def best_split(X, y):
    best = (np.inf, None, None)
    for j in range(X.shape[1]):
        i = np.argsort(X[:, j], kind="stable")
        x, k = X[i, j], np.arange(1, len(y))  # k samples go left
        p = np.cumsum(y[i])[:-1] / k
        q = (y.sum() - p * k) / (len(y) - k)
        cost = 2 * (k * p * (1 - p) + (len(y) - k) * q * (1 - q))
        cost[x[1:] == x[:-1]] = np.inf        # equal values
        a = cost.argmin()
        if cost[a] < best[0]:
            best = (cost[a], j, (x[a] + x[a + 1]) / 2)
    return best[1:]

def grow(X, y, depth):
    p = y.mean()
    j, t = best_split(X, y) if depth and 0 < p < 1 else (None, 0)
    if j is None:
        return p                              # a leaf
    L = X[:, j] <= t
    return j, t, grow(X[L], y[L], depth-1), grow(X[~L], y[~L], depth-1)

def predict(tree, x):
    while isinstance(tree, tuple):
        j, t, left, right = tree
        tree = left if x[j] <= t else right
    return tree

def show(tree, indent=""):
    if not isinstance(tree, tuple):
        return print(indent + "P(30 MPa) = %.2f" % tree)
    print(indent + "%s <= %.1f ?" % (names[tree[0]], tree[1]))
    show(tree[2], indent + "   "), show(tree[3], indent + "   ")

show(grow(X[~te], y[~te], 2))
for depth in (2, 5, 30):
    tree = grow(X[~te], y[~te], depth)
    p = np.array([predict(tree, x) for x in X])
    lib = DecisionTreeClassifier(max_depth=depth, random_state=0)
    q = lib.fit(X[~te], y[~te]).predict_proba(X)[:, 1]
    print("depth", depth, " training error %.4f  test error %.4f"
          % tuple(np.mean((p[s] > .5) != y[s]) for s in (~te, te)),
          " library %.4f" % np.mean((q[te] > .5) != y[te]))
