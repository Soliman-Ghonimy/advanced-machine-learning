"""Builds the notebook of Chapter 5.  Run: python3 tools/make_ch05.py ; jupyter nbconvert --execute --inplace notebooks/ch05_*.ipynb"""
from lab import M, C, code, head, write
T = "Linear Regression and Regularisation"
cells = [
head(5, T, "All parts take less than a minute. Data: Concrete Compressive Strength (Yeh, 1998), UCI, CC BY 4.0."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. The pile (Section 5.1)
Solve the normal equations and make the free test: the residuals are orthogonal to every column."""),
C("""x, y = np.array([1, 2, 3, 4.]), np.array([2, 3, 5, 6.])
X = np.c_[x, np.ones(4)]
w = np.linalg.solve(X.T @ X, X.T @ y)
r = y - X @ w
print("w, b      ", w)
print("residuals ", r)
print("X'r       ", X.T @ r)"""),
M("""## 2. Two gauges (Section 5.2)
Move the last reading of the second gauge towards 2 and watch the weights. The predictions stay almost the same."""),
C("""t = np.array([2, 4, 5.])
for reading in (3, 2.5, 2.1, 2.01, 2.001):
    G = np.array([[1, 1], [2, 2], [2, reading]])
    w = np.linalg.lstsq(G, t, rcond=None)[0]
    print(f"reading {reading:5.3f}   weights {w}   predictions {G @ w}   condition number {np.linalg.cond(G):8.1f}")
G = np.array([[1, 1], [2, 2], [2, 2.]])
print("equal gauges, pseudo-inverse:", np.linalg.pinv(G) @ t)"""),
M("""Now ridge repairs the case 2.1. Try other values of `lam`."""),
C("""G = np.array([[1, 1], [2, 2], [2, 2.1]])
for lam in (0, 0.001, 0.1, 1, 10):
    w = np.linalg.solve(G.T @ G + lam * np.eye(2), G.T @ t)
    print(f"lambda {lam:6.3f}   weights {w}   predictions {G @ w}")"""),
M("""## 3. The concrete data (Sections 5.3 and 5.7)
This is the program of the chapter. The split is the one of Chapter 1."""),
C(code("ch05_regression.py")),
M("""## 4. More features, and how much ridge? (Section 5.4)
All products of up to three scaled features: 164 columns. One split only, so the curve is less smooth than in the book."""),
C("""from sklearn.preprocessing import PolynomialFeatures
def design(degree):
    P = PolynomialFeatures(degree, include_bias=False).fit_transform((X - m) / s)
    return (P - P[~te].mean(0)) / P[~te].std(0)

def fit_all(P, lams):                          # one SVD serves every lambda
    U, S, Vt = np.linalg.svd(P[~te], full_matrices=False)
    mean = y[~te].mean(); q = U.T @ (y[~te] - mean); out = []
    for lam in lams:
        p = mean + P @ (Vt.T @ (S / (S ** 2 + lam) * q))
        out.append([np.sqrt(np.mean((p - y)[i] ** 2)) for i in (~te, te)])
    return np.array(out)

degree = 3
lams = np.array([0.001, 0.01, 0.1, 1, 10, 30, 100, 300, 1000, 3000])
E = fit_all(design(degree), lams)
for lam, (a1, b1) in zip(lams, E): print(f"lambda {lam:8.3f}   training {a1:6.2f}   test {b1:6.2f}")
plt.figure(figsize=(5, 3)); plt.semilogx(lams, E, "-o"); plt.xlabel("lambda"); plt.ylabel("RMSE (MPa)"); plt.legend(["training", "test"]); plt.show()"""),
M("""## 5. The lasso chooses (Section 5.5)
The algorithm of the chapter, one coordinate at a time. Remember that scikit-learn wants `alpha = lambda / m`."""),
C("""from sklearn.linear_model import Lasso
def lasso(A, a, lam, rounds=2000):
    b, w = a.mean(), np.zeros(A.shape[1]); c, r = (A ** 2).sum(0), a - a.mean()
    for _ in range(rounds):
        old = w.copy()
        for j in range(len(w)):
            q = A[:, j] @ r + c[j] * w[j]
            new = np.sign(q) * max(abs(q) - lam, 0) / c[j]
            r += A[:, j] * (w[j] - new); w[j] = new
        if np.abs(w - old).max() < 1e-8: break
    return w, b

A1, a1 = (X[~te] - m) / s, y[~te]
names = ["cement", "slag", "ash", "water", "plasticizer", "coarse", "fine", "log age"]
for lam in (10, 300, 1000, 3000):
    w, b = lasso(A1, a1, lam)
    same = np.allclose(w, Lasso(alpha=lam / len(a1), tol=1e-10, max_iter=100000).fit(A1, a1).coef_, atol=1e-4)
    print(f"lambda {lam:5d}: keeps", [n for n, v in zip(names, w) if v != 0], " as scikit-learn:", same)"""),
M("""## 6. At which learning rate does the descent explode? (Section 5.6)
The limit is 2 / 8.3503 = 0.2395 for the raw loads. Then use `x - x.mean()`."""),
C("""x, t = np.array([1, 2, 3, 4.]), np.array([2, 3, 5, 6.])
def walk(x, eta, steps):
    Z = np.c_[x, np.ones(len(x))]; w = np.zeros(2)
    for _ in range(steps): w = w - eta * Z.T @ (Z @ w - t) / len(t)
    return w
for eta in (0.1, 0.2, 0.23, 0.24, 0.25): print(f"raw loads      eta {eta:4.2f}   after 200 steps {walk(x, eta, 200)}")
for eta in (0.8, 1.5, 1.7): print(f"centred loads  eta {eta:4.2f}   after  20 steps {walk(x - x.mean(), eta, 20)}")"""),
M("""## 7. What is an RMSE worth? (Section 5.7)
Change the mix and look at the probability that a result is below 30 MPa."""),
C("""from math import erf, log, sqrt
D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1); F, S28 = np.c_[D[:, :7], np.log(D[:, 7])], D[:, 8]
w = least_squares((F[~te] - m) / s, S28[~te])
new = [350, 0, 0, 175, 6, 1000, 800]             # cement, slag, ash, water, plasticizer, coarse, fine (kg per cubic metre)
p = w[:-1] @ ((np.r_[new, log(28)] - m) / s) + w[-1]
error = 7.2
print(f"predicted {p:.1f} MPa,  P(result < 30) = {0.5 * (1 + erf((30 - p) / error / sqrt(2))):.2f},  needed for 5%: {30 + 1.645 * error:.1f} MPa")"""),
M("""## 8. One wrong number (Section 5.1)
First the pile, with 60 in place of 6. Then the concrete data: in one training row of twenty the strength is ten times too large. The Huber
loss is computed by repeated weighted least squares. Set `column = 0` to spoil the cement instead. Who can still help?"""),
C("""x, t = np.array([1, 2, 3, 4.]), np.array([2, 3, 5, 60.])
print("line with the wrong number:", np.polyfit(x, t, 1))
def huber(A, y, a, rounds=200):                                # a = None: least squares; a very small: absolute loss
    r = np.ones(len(y))
    for _ in range(rounds if a else 1):
        w = np.linalg.solve((A * r[:, None]).T @ A, (A * r[:, None]).T @ y)
        if a: r = np.minimum(1, a / np.maximum(np.abs(y - A @ w), 1e-12))
    return w
column = None                                                  # None: the strength is wrong; 0: the cement is wrong
tr = np.flatnonzero(~te); bad = np.random.default_rng(1).choice(tr, len(tr) // 20, replace=False); U, v = F.copy(), S28.copy()
if column is None: v[bad] *= 10
else: U[bad, column] *= 10
m2, s2 = U[tr].mean(0), U[tr].std(0); A2 = np.c_[(U[tr] - m2) / s2, np.ones(len(tr))]; B2 = np.c_[(F[te] - m2) / s2, np.ones(te.sum())]
for name, a in (("squared", None), ("absolute", 1e-3), ("Huber, a = 10", 10)): print(f"{name:14s} test RMSE {np.sqrt(np.mean((B2 @ huber(A2, v[tr], a) - S28[te]) ** 2)):6.2f}")"""),
M("""## 9. Your turn
1. **Exercise 5.12.** In Part 4 set `degree = 4` (494 features) and compare ridge with `lambda = 100` to a very small `lambda`.
2. In Part 8 spoil one row in five, then one in two. When does the Huber loss break down? Print the smallest and the largest value of each column first: would you have seen the error?
3. In Part 3 write the cement in tonnes (`X[:, 0] / 1000`) and remove the scaling. Which of the two methods changes its predictions?"""),
]
write(5, T, cells)
