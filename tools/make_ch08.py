"""Builds the notebook of Chapter 8.  Run: python3 tools/make_ch08.py ; jupyter nbconvert --execute --inplace notebooks/ch08_*.ipynb"""
from lab import M, C, code, head, write
T = "Support Vector Machines and Kernels"
cells = [
head(8, T, "All parts take about a minute. Data: Concrete Compressive Strength (Yeh, 1998), Breast Cancer Wisconsin (Wolberg et al., 1993), UCI, CC BY 4.0."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
np.set_printoptions(precision=4, suppress=True)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. The program of the chapter (Section 8.6)
We start with it, because the function `smo` is used in all other parts."""),
C(code("ch08_smo.py")),
M("""## 2. Where do we dig the channel? (Section 8.2)
Remove or move a house. When does the strip change?"""),
C("""west = np.array([[10, 10], [40, 50], [5, 35], [15, 60.]]); east = np.array([[50, 30], [60, 10], [75, 55], [85, 70.]])
def strip(west, east):
    P = np.vstack([west, east]); q = np.r_[-np.ones(len(west)), np.ones(len(east))]; a, b = smo(P @ P.T, q, np.inf, 1e-9); w = (a * q) @ P
    print("w", w, " b", round(b, 4), " width", round(2 / np.linalg.norm(w), 2), "m   support vectors", P[a > 1e-9].tolist())
strip(west, east); strip(west, east[[0, 2, 3]]); strip(west, east[1:]); strip(west[[0, 2, 3]], east); strip(west[1:], east)"""),
M("""## 3. A dual by hand, with the check of all samples (Section 8.2)
The rule "set the negative multiplier to zero" on the four samples of the pitfall. The last line is the check."""),
C("""P = np.array([[0, 1, 3], [1, 2, 3], [3, 3, 0], [1, 1, 1.]]); q = np.array([-1, -1, 1, 1.]); G = (P @ P.T) * np.outer(q, q); S = [0, 1, 2, 3]
while True:
    n = len(S); K = np.zeros((n + 1, n + 1)); K[:n, :n] = G[np.ix_(S, S)]; K[:n, n] = K[n, :n] = q[S]
    a = np.linalg.solve(K, np.r_[np.ones(n), 0])[:n]; print("samples", [i + 1 for i in S], " alpha", a)
    if a.min() >= 0: break
    S.pop(int(a.argmin()))
w = (a * q[S]) @ P[S]; b = q[S[0]] - P[S[0]] @ w; print("y f(x) of all samples:", q * (P @ w + b), "  each must be at least 1")
a, b = smo(P @ P.T, q, np.inf); print("SMO:  alpha", a, " y f(x):", q * (P @ ((a * q) @ P) + b))"""),
M("""## 4. One strange sample (Section 8.3)
Change the place of the fifth sample and the values of $C$. Then delete one of the two samples at 2. For $C=1$ the boundary jumps to
2.5: now every boundary from 2 to 3 has the same cost, and the program takes the middle."""),
C("""x = np.array([0, 1, 2, 2, 3, 6, 7, 8.])[:, None]; q = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
for c in (10, 2, 1, 0.75, 0.5, 0.25):
    a, b = smo(x @ x.T, q, c, 1e-9); w = ((a * q) @ x)[0]
    print(f"C = {c:5.2f}   w = {w:.3f}   boundary {-b / w:.3f}   alpha {a}")"""),
M("""## 5. A true and a false kernel (Section 8.5)
The smallest eigenvalue of a Gram matrix must not be negative."""),
C("""Q = np.random.default_rng(0).normal(size=(40, 3)); ip = Q @ Q.T; d2 = ((Q[:, None] - Q[None]) ** 2).sum(2)
for name, K in (("polynomial (1 + x'z)^2", (1 + ip) ** 2), ("RBF, distance", np.exp(-0.5 * d2)), ("'RBF' with x'z", np.exp(-0.5 * ip ** 2)), ("sigmoid tanh(x'z - 1)", np.tanh(ip - 1))):
    print(f"{name:24s} smallest eigenvalue {np.linalg.eigvalsh(K).min():9.4f}   k(x, x) from {np.diag(K).min():.3f} to {np.diag(K).max():.3f}")"""),
M("""## 6. The boundary of an RBF machine (Section 8.5)
Change `kappa` and `c`. Watch the number of support vectors."""),
C("""rng = np.random.default_rng(5); t = rng.uniform(0, 2 * np.pi, 60); r = np.r_[rng.normal(.8, .35, 30), rng.normal(2.1, .35, 30)]
P, q = np.c_[r * np.cos(t), r * np.sin(t)], np.r_[np.ones(30), -np.ones(30)]
s = np.linspace(-3, 3, 150); U, V = np.meshgrid(s, s); c = 10
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for ax, kappa in zip(axes, (0.01, 0.3, 3, 20)):
    a, b = smo(rbf(P, P, kappa), q, c, 1e-4); f = (rbf(np.c_[U.ravel(), V.ravel()], P, kappa) @ (a * q) + b).reshape(U.shape)
    ax.contourf(U, V, f > 0, alpha=.25); ax.plot(*P[q > 0].T, "o", ms=3); ax.plot(*P[q < 0].T, "s", ms=3); ax.set_title(f"kappa {kappa}, {(a > 1e-8).sum()} support vectors")
plt.show()"""),
M("""## 7. Without scaling (Section 8.6)"""),
C("""from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(); Z, c = data.data, 1 - data.target; half = np.random.default_rng(0).permutation(len(c)); tr, ts = half[:284], half[284:]
S = (Z - Z[tr].mean(0)) / Z[tr].std(0)
for name, F in (("raw   ", Z), ("scaled", S)):
    h = SVC(C=1, gamma=1 / 30).fit(F[tr], c[tr]); print(name, " test error", (h.predict(F[ts]) != c[ts]).mean().round(4), " called malignant", h.predict(F[ts]).sum(), "of", c[ts].sum(), " support vectors", len(h.support_))"""),
M("""## 8. Your turn
1. **Exercise 8.12.** Choose $C$ from 1, 10, 100 and $\\kappa$ from 0.01, 0.03, 0.1, 0.3 with five parts by mixes, then with five random
   parts. The parts of the mixes are in Part 3 of the lab of Chapter 7. Scale inside each part.
2. In Part 1 count the steps of `smo` for $C=1$, $10$ and $100$. Why do large values need more?
3. In Part 6 set `kappa = 20` and `c = 0.1`. Does a smaller $C$ repair a bad $\\kappa$?"""),
]
write(8, T, cells)
