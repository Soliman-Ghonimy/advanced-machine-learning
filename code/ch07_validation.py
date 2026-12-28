import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.model_selection import PredefinedSplit, cross_val_score
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 5000))               # 5,000 useless features
y = rng.permutation(np.arange(50) % 2)        # labels: pure chance
fold = rng.permutation(50) % 5

def select(X, y, k=20):                       # the k best features
    a, b = X[y == 0], X[y == 1]
    spread = len(a) * a.var(0) + len(b) * b.var(0)
    return np.argsort(-(a.mean(0) - b.mean(0)) ** 2 / spread)[:k]

def train(X, y):                              # the nearest mean
    return X[y == 0].mean(0), X[y == 1].mean(0)

def predict(model, X):
    d = [((X - c) ** 2).sum(1) for c in model]
    return (d[1] < d[0]).astype(int)

def cross_validation(X, y, fold, inside):
    wrong = 0
    for k in range(fold.max() + 1):
        t = fold == k                         # the part held out
        J = select(X[~t], y[~t]) if inside else slice(None)
        model = train(X[~t][:, J], y[~t])
        wrong += (predict(model, X[t][:, J]) != y[t]).sum()
    return wrong / len(y)

J = select(X, y)                              # has seen every label
print("selection before:", cross_validation(X[:, J], y, fold, False))
print("selection inside:", cross_validation(X, y, fold, True))
chain = make_pipeline(SelectKBest(k=20), NearestCentroid())
s = cross_val_score(chain, X, y, cv=PredefinedSplit(fold))
print("library, inside :", (1 - s.mean()).round(4))
