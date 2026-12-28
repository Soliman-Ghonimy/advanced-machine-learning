"""Builds the notebook of Chapter 7.  Run: python3 tools/make_ch07.py ; jupyter nbconvert --execute --inplace notebooks/ch07_*.ipynb"""
from lab import M, C, code, head, write
T = "Generalisation"
cells = [
head(7, T, "All parts take about a minute. Data: Concrete Compressive Strength (Yeh, 1998), UCI, CC BY 4.0, and artificial data."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. The same laboratory, a thousand times (Section 7.2)
We know the true strength curve, so we can repeat the 15 tests as often as we like. Compare the last two columns with the
formulas of Proposition 7.3. Then change `sigma` to 1. Which degree is the best now?"""),
C("""age = np.arange(1, 30, 2.); f = 45 * age / (3 + age); sigma, m = 3, len(age); rng = np.random.default_rng(0)
old = f + sigma * rng.normal(size=(1000, m)); new = f + sigma * rng.normal(size=(1000, m))
print("degree   bias^2  variance   fitted series   new series")
for d in range(9):
    A = np.vander((age - 15) / 14, d + 1); P = A @ np.linalg.pinv(A); fit = old @ P
    print(f"{d:4d} {((fit.mean(0) - f) ** 2).mean():9.2f} {fit.var(0).mean():9.2f} {((old - fit) ** 2).mean():12.2f} {((new - fit) ** 2).mean():14.2f}")"""),
M("""## 2. Genes in pure noise (Section 7.3)
This is the program of the chapter."""),
C(code("ch07_validation.py")),
M("""## 3. A complete choice with honest parts (Section 7.3)
Five parts by mixes. Then replace `groups` by `rng.permutation(len(b)) % 5`, which ignores the mixes, and compare."""),
C("""from sklearn.linear_model import Ridge
from sklearn.model_selection import PredefinedSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X, y = np.c_[D[:, :7], np.log(D[:, 7])], D[:, 8]
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
order = np.random.default_rng(0).permutation(427); te = np.isin(mix, order[:107])
part = np.full(427, -1); part[order[107:]] = np.arange(320) % 5
A, b, groups = X[~te], y[~te], part[mix[~te]]
print("degree  lambda   validation   std. error    test")
for d, lam in ((1, 1e-6), (2, 1e-6), (2, 10), (3, 30), (3, 1e-6)):
    model = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), StandardScaler(), Ridge(alpha=lam))
    s = -cross_val_score(model, A, b, cv=PredefinedSplit(groups), scoring="neg_mean_squared_error")
    test = np.sqrt(np.mean((model.fit(A, b).predict(X[te]) - y[te]) ** 2))
    print(f"{d:4d} {lam:8.0f} {np.sqrt(s.mean()):12.2f} {np.sqrt(s).std(ddof=1) / 5 ** .5:12.2f} {test:9.2f}")"""),
M("""## 4. Plan an acceptance test (Section 7.4)
The photographs of this test all show a crack. `limit` is the share of missed cracks that the client accepts, `good` that of a good program."""),
C("""from math import comb
def at_most(k, m, p): return sum(comb(m, i) * p ** i * (1 - p) ** (m - i) for i in range(k + 1))
limit, good, delta = 0.05, 0.02, 0.05
for allowed in range(6):
    m = allowed + 1
    while at_most(allowed, m, limit) > delta: m += 1
    print(f"allowed misses {allowed}:  {m:4d} photographs with a crack,  a good program passes with probability {at_most(allowed, m, good):.2f}")
print(f"59 random photographs, 2 in 100 with a crack: the answer 'no crack' for all of them passes with probability {0.98 ** 59:.2f}")"""),
M("""## 5. Which labellings can a line produce? (Section 7.5)
We draw 100,000 random lines and count the different labellings. Move the points."""),
C("""def labellings(P, lines=100_000):
    g = np.random.default_rng(0); W = g.normal(size=(lines, 2)); b = -(W * P[g.integers(len(P), size=lines)]).sum(1) + 0.3 * g.normal(size=lines)
    return len(np.unique(W @ P.T + b[:, None] > 0, axis=0))
for name, P in (("triangle", [[0, 0], [1, 0], [0, 1]]), ("on one line", [[0, 0], [1, 1], [2, 2]]), ("square", [[0, 0], [1, 0], [0, 1], [1, 1]])):
    print(f"{name:12s} {labellings(np.array(P, float)):3d} of {2 ** len(P)}")"""),
M("""## 6. Over the peak (Section 7.6)
200 specimens and up to 5,000 random features. Set `lam = 0.01` and run it again."""),
C("""lam = 0
rng = np.random.default_rng(1); tr = rng.permutation(np.where(~te)[0])[:200]
Z = (X - X[tr].mean(0)) / X[tr].std(0); W = rng.normal(size=(8, 5000)); W /= np.linalg.norm(W, axis=0)
H = np.maximum(Z @ W + rng.uniform(-2, 2, 5000), 0)
sizes = [5, 10, 20, 50, 100, 150, 180, 200, 220, 250, 300, 500, 1000, 2000, 5000]; errors = []
for N in sizes:
    F = H[:, :N] / np.sqrt(N); c, t = F[tr].mean(0), y[tr].mean(); U, S, V = np.linalg.svd(F[tr] - c, full_matrices=False)
    keep = S > 1e-10 * S[0]; w = V[keep].T @ (S[keep] / (S[keep] ** 2 + lam) * (U[:, keep].T @ (y[tr] - t)))
    errors.append([np.sqrt(np.mean((F[q] @ w - c @ w + t - y[q]) ** 2)) for q in (tr, te)])
    print(f"N = {N:5d}   training {errors[-1][0]:7.2f}   test {errors[-1][1]:8.2f}   length of w {np.linalg.norm(w):10.0f}")
plt.figure(figsize=(6, 3)); plt.loglog(sizes, np.array(errors)[:, 1], "o-"); plt.axvline(200, ls="--"); plt.xlabel("random features"); plt.ylabel("test RMSE (MPa)"); plt.show()"""),
M("""## 7. Your turn
1. **Exercise 7.12.** In Part 2 use `size=(50, n)` with `n` = 10, 100, 1000 and 5000 and `k=10`, for several seeds.
   How does "selection before" change?
2. In Part 1 replace the true curve by `f = 20 + 0.7 * age`. Which degree wins, and what is its bias?
3. In Part 5 try five points on a circle. How many of the 32 labellings can a line produce?"""),
]
write(7, T, cells)
