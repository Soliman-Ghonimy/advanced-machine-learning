"""Builds the notebook of Chapter 2.  Run: python3 tools/make_ch02.py ; jupyter nbconvert --execute --inplace notebooks/ch02_*.ipynb"""
from lab import M, C, code, head, write
T = "Bayesian Decision Theory"
cells = [
head(2, T, "All parts take a few seconds. The digits come with scikit-learn (Alpaydin and Kaynak, 1998, UCI, CC BY 4.0)."),
C("""import numpy as np
import matplotlib.pyplot as plt"""),
M("""## 1. Accept, repair or take a core? (Section 2.1)
Rows are decisions and columns are the truth (sound, defective). Change the price of the core and predict the new limits."""),
C("""cost = np.array([[0, 100],      # accept
                 [20, 0],       # repair
                 [2, 2.]])      # core
names = ["accept", "repair", "core"]
def decide(P): return names[np.argmin(cost @ np.array([1 - P, P]))]
print("P = 0.2254:", dict(zip(names, (cost @ np.array([1 - .2254, .2254])).round(2).tolist())), "->", decide(.2254))
last = None
for P in np.linspace(0, 1, 100001):
    if decide(P) != last: last = decide(P); print(f"from P = {P:.4f}: {last}")"""),
M("""## 2. People and programs (Section 2.2)
The error of the two forms of rule against the threshold. A zero derivative can be a maximum."""),
C("""prior1 = 0.6
t = np.linspace(0, 4, 401)
above = prior1 * (1 - np.exp(-2 * t)) + (1 - prior1) * np.exp(-t)        # program when x > t
below = prior1 * np.exp(-2 * t) + (1 - prior1) * (1 - np.exp(-t))        # program when x < t
plt.figure(figsize=(5, 3)); plt.plot(t, above, "--", label="program above t"); plt.plot(t, below, label="program below t")
plt.xlabel("t (seconds)"); plt.ylabel("probability of error"); plt.legend(); plt.show()
print("best t:", t[below.argmin()].round(2), " error", below.min().round(4), " worst of the other form", above.max().round(4))"""),
M("""A simulation is a check that needs no formula."""),
C("""rng = np.random.default_rng(0); N = 1_000_000
program = rng.random(N) < prior1
x = np.where(program, rng.exponential(1 / 2, N), rng.exponential(1, N))
for name, rule in (("x < ln 3 (Bayes)", x < np.log(3)), ("x < ln 2 (likelihood only)", x < np.log(2)), ("x > ln 3", x > np.log(3))):
    print(f"{name:27s} error {np.mean(rule != program):.4f}")"""),
M("""## 3. Two regions for one class (Section 2.3)"""),
C("""def f(x, p0=0.3, m0=4, v0=1, m1=8, v1=4):
    return np.log((1 - p0) / p0) - 0.5 * np.log(v1 / v0) - (x - m1) ** 2 / (2 * v1) + (x - m0) ** 2 / (2 * v0)
c, b, a = f(0.), (f(1.) - f(-1.)) / 2, (f(1.) + f(-1.)) / 2 - f(0.)
print("f(x) =", round(a, 4), "x^2 +", round(b, 4), "x +", round(c, 4), "  roots", np.sort(np.roots([a, b, c])).round(4))"""),
M("""## 4. LDA by hand and in Python (Section 2.4)
This is the first program of the chapter."""),
C(code("ch02_lda.py")),
M("""The question of the box "Ask an AI assistant": divide the pooled matrix by $m-2$ in place of $m$. Do the decisions change?"""),
C("""import sklearn
m0, mu0, S0 = estimate(X0); m1, mu1, S1 = estimate(X1)
S_other = (m0 * S0 + m1 * S1) / (m0 + m1 - 2)
w2 = np.linalg.solve(S_other, mu1 - mu0); b2 = -0.5 * (mu1 + mu0) @ w2 + np.log(m1 / m0)
print("divided by m    ", w.round(4), b.round(4)); print("divided by m - 2", w2.round(4), b2.round(4))
default = LinearDiscriminantAnalysis().fit(X, y)
print("default solver of scikit-learn", sklearn.__version__, default.coef_[0].round(4))
G = np.random.default_rng(0).uniform(-2, 8, (100000, 2))
print("share of random points with another decision:", np.mean((G @ w + b > 0) != (G @ w2 + b2 > 0)).round(4))"""),
M("""They differ in a thin strip. The weights are only multiplied by a number, but $\\ln(m_1/m_0)$ is not, so the line moves a little."""),
M("""## 5. The column of the inspector (Section 2.5)
Change the costs in Part 1, run Part 1 again and then this cell. The lines move; they never turn."""),
C("""S = np.array([[.09, .6], [.6, 16]]); mu0, mu1 = np.array([4.4, 38]), np.array([3.6, 30])
w = np.linalg.solve(S, mu1 - mu0); b = -0.5 * (mu0 + mu1) @ w + np.log(.1 / .9)
new = np.array([3.9, 33]); P = 1 / (1 + np.exp(-(w @ new + b)))
print("w", w.round(4), " b", b.round(4), " f", (w @ new + b).round(4), " P", P.round(4), "->", decide(P))
v, r = np.meshgrid(np.linspace(2.8, 5.2, 241), np.linspace(16, 50, 171))
PP = 1 / (1 + np.exp(-(w[0] * v + w[1] * r + b)))
best = np.argmin(cost @ np.array([1 - PP.ravel(), PP.ravel()]), axis=0).reshape(PP.shape)
plt.figure(figsize=(5, 3.2)); plt.contourf(v, r, best, levels=[-.5, .5, 1.5, 2.5], colors=["#cfe8e2", "#f3d3cd", "#dfe6ee"])
plt.plot(*new, "kx"); plt.plot(*mu0, "k+"); plt.plot(*mu1, "k+")
plt.xlabel("pulse velocity (km/s)"); plt.ylabel("rebound number"); plt.title("green accept, grey core, red repair", fontsize=9); plt.show()"""),
M("""## 6. Ten digits (Section 2.6)
This is the second program of the chapter."""),
C(code("ch02_gauss.py")),
M("""Why does QDA need the added number? Look at the rank of each covariance matrix and at the pixels that never change."""),
C("""for k in range(10):
    Z = X[y == k]
    print(k, " images", len(Z), "  constant pixels", int((Z.std(0) == 0).sum()), "  rank", np.linalg.matrix_rank(np.cov(Z.T)), "of 64")"""),
M("""The images that QDA gets wrong. Can you read them?"""),
C("""wrong = []
for j in range(5):
    i = np.where(fold == j)[0]; h = test(X[i], train(X[fold != j], y[fold != j], 1, False))
    wrong += [(a, c) for a, c in zip(i, h) if c != y[a]]
print(len(wrong), "wrong of", len(y))
fig, ax = plt.subplots(1, min(len(wrong), 15), figsize=(11, 1.3))
for a, (i, h) in zip(ax, wrong):
    a.imshow(X[i].reshape(8, 8), cmap="gray_r"); a.set_title(f"{y[i]} as {h}", fontsize=7); a.axis("off")
plt.show()"""),
M("""## 7. Your turn
1. **Exercise 2.12.** Compute the test error of QDA for `lam` = 0.01, 0.1, 1 and 10, and draw it against `lam`.
2. In Part 2 put `prior1 = 0.2`. Compare with the checkpoint in Section 2.2.
3. In Part 1 add a fourth decision, "load test", with a cost of 10 for a sound column and 4 for a defective one. For which $P$ is it the best?
   Can you see the answer before you compute it?"""),
]
write(2, T, cells)
