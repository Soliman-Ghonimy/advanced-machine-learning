"""Builds the notebook of Chapter 9.  Run: python3 tools/make_ch09.py ; jupyter nbconvert --execute --inplace notebooks/ch09_*.ipynb"""
from lab import M, C, code, head, write
T = "Trees and Ensembles"
cells = [
head(9, T, "All parts take about two minutes. Data: Concrete Compressive Strength (Yeh, 1998), UCI, CC BY 4.0."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
np.set_printoptions(precision=4, suppress=True)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. Why did the slabs crack? (Sections 9.1 and 9.2)
The gains of the three questions, the tree and the list of its pruned trees. Then change slab 5 to "sound" (Exercise 9.5)."""),
C("""Q = np.array([[0,1,1],[0,1,1],[0,1,0],[0,0,0],[1,1,1],[1,1,0],[1,0,1],[1,0,1],[1,0,0],[1,0,0]]); cracked = np.array([1,1,1,1,1,0,0,0,0,0]); names = ["cured", "wind", "night"]
gini = lambda y: 2 * y.mean() * (1 - y.mean())
def gains(Q, y):
    for j, n in enumerate(names):
        q = Q[:, j] == 1; print(f"  {n:6s} gain {gini(y) - q.mean() * gini(y[q]) - (~q).mean() * gini(y[~q]):.4f}")
def slabs(y):
    print("root"); gains(Q, y); t = DecisionTreeClassifier(random_state=0).fit(Q, y); print(export_text(t, feature_names=names))
    path = t.cost_complexity_pruning_path(Q, y).ccp_alphas; print("  the tree changes at the prices", path[1:].round(4))
slabs(cracked); print("slab 5 sound"); y5 = cracked.copy(); y5[4] = 0; slabs(y5)"""),
M("""The library prunes with the Gini impurity and not with the share of errors, so its limits for the price differ from those of
Example 9.3. The list of trees is the same idea.

## 2. A tree from scratch (Section 9.1)"""),
C(code("ch09_tree.py")),
M("""## 3. Nervous trees (Section 9.2)
500 bootstrap samples, 500 trees, one mix of the test set. Look at the first question of each tree too."""),
C("""s = D[:, 8]; A, a, B, b = X[~te], s[~te], X[te], s[te]; rng = np.random.default_rng(0); one, root = [], []
for _ in range(500):
    i = rng.integers(len(A), size=len(A)); t = DecisionTreeRegressor(random_state=0).fit(A[i], a[i]); one.append(t.predict(B[:1])[0]); root.append((names_ := "cement slag ash water plast. coarse fine age".split())[t.tree_.feature[0]] + " <= %.1f" % t.tree_.threshold[0])
print("mean %.1f  standard deviation %.1f  measured %.1f" % (np.mean(one), np.std(one), b[0])); q, n = np.unique(root, return_counts=True)
for k in np.argsort(-n)[:6]: print("%4d trees begin with  %s" % (n[k], q[k]))
plt.figure(figsize=(5, 2.5)); plt.hist(one, 25); plt.axvline(b[0], color="k", ls="--"); plt.xlabel("prediction (MPa)"); plt.show()"""),
M("""## 4. What limits a forest? (Sections 9.3 and 9.4)
Measure $s$ and $c$ of Theorem 9.4 and compare the formula with the error of the average. Which $q$ gives the smallest $c$?"""),
C("""def forest(q, trees=100, seed=0):
    g = np.random.default_rng(seed); P = []
    for _ in range(trees): i = g.integers(len(A), size=len(A)); P.append(DecisionTreeRegressor(max_features=q, random_state=int(g.integers(1 << 30))).fit(A[i], a[i]).predict(B))
    return np.array(P)
for q in (1, 2, 3, 5, 8):
    e = forest(q) - b; s_ = (e ** 2).mean(); all_ = (e.mean(0) ** 2).mean(); c_ = (len(e) * all_ - s_) / (len(e) - 1)
    print(f"q = {q}   s = {s_:6.1f}   c = {c_:5.1f}   limit {c_ ** .5:.2f} MPa   100 trees {all_ ** .5:.2f} MPa")"""),
M("""## 5. AdaBoost, round by round (Section 9.5)
Change the labels and find a pattern that needs more than three rounds."""),
C("""x, y_ = np.arange(1, 7), np.array([1, 1, -1, -1, 1, 1]); w, F = np.ones(6) / 6, np.zeros(6)
stumps = [(t, s) for t in np.arange(0.5, 7) for s in (1, -1)]; h = lambda t, s: np.where(x < t, s, -s)
for r in range(1, 6):
    err = [w[h(*k) != y_].sum() for k in stumps]; k = stumps[int(np.argmin(np.round(err, 9)))]; e = min(err)
    if e < 1e-12 or e >= .5: print("stop, error", e); break
    al = .5 * np.log((1 - e) / e); F += al * h(*k); print(f"round {r}: x < {k[0]} -> {k[1]:+d}   error {e:.4f}   alpha {al:.4f}   wrong now {(np.sign(F) != y_).sum()}   weights {w}")
    w = np.where(h(*k) == y_, w / 2 / (1 - e), w / 2 / e)"""),
M("""Several stumps can be equally good. The program takes another one than the book in some round. Does it also reach zero errors
after three rounds?

## 6. Gradient boosting, bagging and a forest (Section 9.6)"""),
C(code("ch09_boosting.py")),
M("""## 7. Beyond the data (Section 9.7)
Train on ages up to 28 days and predict 90 days and more."""),
C("""young, late = X[:, 7] <= 28, X[:, 7] >= 90; f = RandomForestRegressor(300, max_features=3, random_state=0).fit(X[young], y[young]).predict(X[late])
print("late specimens", late.sum(), "  predicted too low", (f < y[late]).sum(), "  mean difference %.1f MPa" % (f - y[late]).mean())
plt.figure(figsize=(3.2, 3.2)); plt.plot(y[late], f, "o", ms=3); plt.plot([10, 90], [10, 90], "k", lw=1); plt.xlabel("measured"); plt.ylabel("forest"); plt.show()"""),
M("""## 8. Your turn
1. **Exercise 9.12.** Train forests with $q=1,2,3,5,8$. Compare `oob_score=True`, five parts by mixes (Part 3 of the lab of
   Chapter 7) and the test error.
2. Write a bootstrap that draws whole mixes. Does its out-of-bag error agree with the test error?
3. In Part 6 set `depth = 1`. How many trees do you need, and which error do you reach? Why is there a limit?"""),
]
write(9, T, cells)
