"""Builds the notebook of Chapter 4.  Run: python3 tools/make_ch04.py ; jupyter nbconvert --execute --inplace notebooks/ch04_*.ipynb"""
from lab import M, C, code, head, write
T = "Learning the Densities"
cells = [
head(4, T, "All parts take less than a minute. Data: Concrete Compressive Strength (Yeh, 1998) and handwritten digits (Alpaydin and Kaynak, 1998), UCI, CC BY 4.0."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
phi = lambda u: np.exp(-u ** 2 / 2) / np.sqrt(2 * np.pi)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. Three good piles (Section 4.1)
All tests passed. Compare maximum likelihood, MAP with the prior $6\\theta(1-\\theta)$ and the posterior mean with the same prior."""),
C("""for m in (3, 10, 30, 300):
    print(f"{m:4d} good tests:  ML {m / m:.4f}   MAP {(m + 1) / (m + 2):.4f}   posterior mean {(m + 2) / (m + 4):.4f}")"""),
M("""## 2. Five values, three estimates (Section 4.2)"""),
C("""S = np.array([2, 3, 6, 7, 9.]); x = 5
print("box, h = 5      ", np.mean(np.abs(x - S) <= 2.5) / 5)
print("normal, h = 1   ", phi(x - S).mean().round(4))
print("3 neighbours    ", 3 / (5 * 2 * np.sort(np.abs(x - S))[2]))"""),
M("""## 3. How wide? (Section 4.2)
Two hills and 100 samples. Change `h` and look at both numbers: the first always likes a smaller `h`."""),
C("""g = np.random.default_rng(3); first = g.random(100) < 0.6
data = np.where(first, g.normal(2, 0.5, 100), g.normal(5, 1, 100)); D = data[:, None] - data
def two_scores(h):
    K = phi(D / h) / h
    return np.log(K.mean(1)).mean(), np.log((K.sum(1) - np.diag(K)) / 99).mean()
for h in (0.05, 0.1, 0.33, 1, 3): print(f"h = {h:4.2f}   on the samples {two_scores(h)[0]:8.4f}   left out {two_scores(h)[1]:8.4f}")

h = 0.33
u = np.linspace(0, 8.5, 400); plt.figure(figsize=(5, 3))
plt.fill_between(u, 0.6 * phi((u - 2) / 0.5) / 0.5 + 0.4 * phi(u - 5), alpha=0.2, label="true density")
plt.plot(u, (phi((u[:, None] - data) / h) / h).mean(1), label=f"h = {h}"); plt.legend(); plt.show()"""),
M("""## 4. Neighbours on the concrete data (Section 4.3)
This is the program of the chapter. The split is the one of Chapter 1."""),
C(code("ch04_neighbours.py")),
M("""What happens without scaling? The age is almost invisible beside hundreds of kilograms of cement."""),
C("""raw = ((X[te][:, None] - X[~te]) ** 2).sum(axis=2)
for k in (1, 5): print("k =", k, "  scaled", (knn(d2, a, k) != b).mean().round(4), "  not scaled", (knn(raw, a, k) != b).mean().round(4))"""),
M("""## 5. The curse of dimensionality (Section 4.4)
How far is the nearest of 1,000 random points, compared with an average one?"""),
C("""g = np.random.default_rng(0)
for n in (1, 2, 5, 10, 64):
    P, R = g.random((200, n)), g.random((1000, n)); d = np.sqrt(((P[:, None] - R) ** 2).sum(2))
    print(f"n = {n:2d}   nearest / mean {np.mean(d.min(1) / d.mean(1)):.3f}   side that holds 1% {0.01 ** (1 / n):.3f}")"""),
M("""## 6. Digits: how many images are enough? (Section 4.4)"""),
C("""from sklearn.datasets import load_digits
Z, c = load_digits(return_X_y=True)
def dist(U, V): return (U ** 2).sum(1)[:, None] + (V ** 2).sum(1) - 2 * U @ V.T
for m in (1, 4, 16, 64, 128):
    e = []
    for s in range(20):
        p = np.random.default_rng(s).permutation(len(c)); test, rest = p[:357], p[357:]
        train = np.concatenate([rest[c[rest] == k][:m] for k in range(10)])
        e.append(np.mean(c[train][dist(Z[test], Z[train]).argmin(1)] != c[test]))
    print(f"{m:4d} images of each digit: error {100 * np.mean(e):5.1f} %")"""),
M("""## 7. Letters and naive Bayes (Section 4.5)
Put `smooth = 0` and run again: one word that was never seen decides alone."""),
C("""smooth = 1
words = ["delay", "cost", "meeting"]; counts = np.array([[1, 1, 4], [3, 3, 0]]); letters = np.array([6, 4])      # routine, claim
theta = (counts + smooth) / (letters[:, None] + 2 * smooth); prior = letters / letters.sum()
def posterior(*present):
    x = np.array([w in present for w in words]); q = prior * np.prod(np.where(x, theta, 1 - theta), axis=1); return q[1] / q.sum()
print("delay, cost, meeting :", posterior("delay", "cost", "meeting").round(4))
print("meeting              :", posterior("meeting").round(4))
print("cost, meeting        :", posterior("cost", "meeting").round(4))
kinds = [[w for i, w in enumerate(words) if n >> i & 1] for n in range(8)]; p = [posterior(*k) for k in kinds]
print("a miss costs 100 times a reading: %d of 8 kinds of letters go to the engineer" % sum(q > 1 / 101 for q in p))
print("the order of reading:", ["+".join(kinds[i]) or "none" for i in np.argsort(p)[::-1]])"""),
M("""## 8. How good can an estimate be? (Section 4.1)
The fraction of passed tests, 100,000 times. Compare its standard deviation with the bound of Cramer and Rao. Then the mean and the median of
normal values: how much larger is the variance of the median? Replace `g.normal` by `g.laplace` and look again."""),
C("""g = np.random.default_rng(0); theta = 0.9
for m in (10, 100, 900): print(f"{m:4d} tests: standard deviation {(g.binomial(m, theta, 100000) / m).std():.4f}   bound {(theta * (1 - theta) / m) ** 0.5:.4f}")
Z = g.normal(size=(20000, 25)); a, b = Z.mean(1), np.median(Z, 1); print("median / mean, ratio of the variances:", (b.var() / a.var()).round(2))
plt.figure(figsize=(4.5, 2.4)); [plt.hist(v, 60, histtype="step", density=True, label=n) for v, n in ((a, "mean"), (b, "median"))]; plt.legend(); plt.show()"""),
M("""## 9. Your turn
1. **Exercise 4.12.** Classify the digits with $k=1,3,5,9,15,31$ neighbours and draw the error against $k$. Use the five parts of Chapter 2:
   `fold = np.random.default_rng(0).permutation(len(c)) % 5`.
2. In Part 4 add a column of random numbers to `X`, then five, then twenty. How fast does the error of one neighbour grow?
3. In Part 7 add a fourth word that is an exact copy of "delay". What happens to the posterior? Section 4.5 explains it.
4. **Exercise 4.13.** Check the bound for `g.exponential` with 100 values."""),
]
write(4, T, cells)
