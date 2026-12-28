"""Builds the notebook of Chapter 3.  Run: python3 tools/make_ch03.py ; jupyter nbconvert --execute --inplace notebooks/ch03_*.ipynb"""
from lab import M, C, code, head, write
T = "Tests, ROC and Minimax"
cells = [
head(3, T, "All parts take a few seconds. Data of Part 6: Breast Cancer Wisconsin (Diagnostic), Wolberg and others (1993), UCI, CC BY 4.0, included in scikit-learn."),
C("""import numpy as np
import matplotlib.pyplot as plt
from math import erf, sqrt
Q = np.vectorize(lambda t: 0.5 * (1 - erf(t / sqrt(2))))      # P(Z > t) of a standard normal Z"""),
M("""## 1. Move the threshold (Section 3.1)
The signal has the density 1 in class 0 and 2x in class 1. We check the formulas with a simulation."""),
C("""rng = np.random.default_rng(0); N = 1_000_000
x0, x1 = rng.random(N), np.sqrt(rng.random(N))
print(" tau    P_FA  formula    P_D   formula")
for tau in (0.5, 0.5556, 0.625, 0.809, 1, 2, 10):
    c = 1 / (2 * tau)
    print(f"{tau:6.4f} {np.mean(x0 > c):6.3f} {1 - c:7.3f} {np.mean(x1 > c):7.3f} {1 - c * c:8.3f}")
print("AUC as a probability:", np.mean(x1 > x0).round(4))"""),
M("""## 2. The worn bearing (Section 3.3)
Equal means, different spreads. Which rule finds more worn bearings with the same number of false alarms?"""),
C("""t = np.linspace(-6, 6, 600); s = np.linspace(0, 8, 400)
plt.figure(figsize=(4, 3.4)); plt.plot(2 * Q(s), 2 * Q(s / 2), label="|x| > t"); plt.plot(Q(t), Q(t / 2), "--", label="x > t")
plt.plot([0, 1], [0, 1], ":", color="gray"); plt.xlabel("P_FA"); plt.ylabel("P_D"); plt.legend(); plt.show()
print("at P_FA = 0.10:  one side", Q(1.2816 / 2).round(4), "  two sides", (2 * Q(1.6449 / 2)).round(4))"""),
M("""## 3. How many sensors? (engineering application)
Change the distance `d` between quiet and leak, or the limit on false alarms."""),
C("""d, limit = 2, 0.01
grid = np.linspace(-5, 10, 150001); t = grid[np.argmax(Q(grid) <= limit)]
print("threshold for one sensor:", t.round(4))
for m in range(1, 7): print(m, "sensors   P_D =", Q(t - d * sqrt(m)).round(4))"""),
M("""## 4. The minimax rule (Section 3.4)
The curve is the Bayes risk for each prior. Every fixed rule is a line. Choose your own `tau` and look at its worst end."""),
C("""tau = 1.0
q = np.linspace(0.001, 0.999, 999); T = np.r_[0.5, np.geomspace(0.5001, 1e4, 20000)]
F, D = 1 - 1 / (2 * T), 1 - 1 / (4 * T ** 2)
bayes = np.array([np.min(p * F + (1 - p) * (1 - D)) for p in q])
line = lambda t: q * (1 - 1 / (2 * t)) + (1 - q) / (4 * t ** 2)
best = (1 + sqrt(5)) / 4
plt.figure(figsize=(5, 3)); plt.plot(q, bayes, label="Bayes"); plt.plot(q, line(tau), "--", label=f"tau = {tau}"); plt.plot(q, line(best), "-.", label="minimax")
plt.xlabel("prior of class 0"); plt.ylabel("probability of error"); plt.ylim(0, 0.7); plt.legend(); plt.show()
print("worst prior", q[bayes.argmax()].round(3), " risk there", bayes.max().round(4))
for t in (0.6, best, tau, 2): print(f"tau {t:.3f}: worst risk {max(1 - 1 / (2 * t), 1 / (4 * t * t)):.4f}")"""),
M("""## 5. Test your ROC program (Section 3.5)
A program that moves one case at a time gives a wrong area when scores are equal."""),
C("""def careless_auc(s, y):
    y = y[np.argsort(-s, kind="stable")]
    PD, PFA = np.cumsum(y == 1) / np.sum(y == 1), np.cumsum(y == 0) / np.sum(y == 0)
    PD, PFA = np.r_[0, PD], np.r_[0, PFA]
    return np.sum(np.diff(PFA) * (PD[1:] + PD[:-1]) / 2)

def pairs_auc(s, y):
    a, b = s[y == 1][:, None], s[y == 0]
    return (np.sum(a > b) + 0.5 * np.sum(a == b)) / (a.size * b.size)

y7 = np.array([1, 1, 1, 0, 0, 0, 0]); hand = np.array([9, 7, 5, 7, 4, 3, 1.]); same = np.ones(7)
for name, s in (("Example 3.4", hand), ("all scores equal", same), ("all equal, file reversed", same)):
    y_ = y7[::-1] if "reversed" in name else y7
    print(f"{name:26s} careless {careless_auc(s, y_):.4f}   pairs {pairs_auc(s, y_):.4f}")"""),
M("""## 6. Two classifiers on real data (Section 3.5)
This is the program of the chapter."""),
C(code("ch03_roc.py")),
M("""How sure are we that B is better? The bootstrap draws the test cases again and again, with replacement."""),
C("""def scores(cols): return score(X[tr][:, cols], y[tr], X[te][:, cols])
sA, sB, yt = scores([1, 4]), scores([0]), y[te]; g = np.random.default_rng(1); diff = []
for _ in range(2000):
    i = g.integers(0, len(yt), len(yt)); diff.append(auc(sB[i], yt[i]) - auc(sA[i], yt[i]))
print("AUC(B) - AUC(A):", round(auc(sB, yt) - auc(sA, yt), 4), "  middle 95%:", np.quantile(diff, [.025, .975]).round(3))
plt.figure(figsize=(4, 3.4))
for s, name in ((sB, "B"), (sA, "A")): plt.plot(*roc(s, yt), label=f"{name}, AUC {auc(s, yt):.3f}")
plt.xlabel("P_FA"); plt.ylabel("P_D"); plt.legend(); plt.show()"""),
M("""## 7. Rare classes (Section 3.6)
The test does not change. Only the fraction of positive cases changes."""),
C("""PD, PFA = 0.95, 0.05
for prior in (0.5, 0.1, 0.01, 0.001):
    print(f"prior {prior:5.3f}   precision {prior * PD / (prior * PD + (1 - prior) * PFA):.4f}   accuracy {prior * PD + (1 - prior) * (1 - PFA):.4f}   always 'no' {1 - prior:.4f}")"""),
M("""## 8. Your turn
1. **Exercise 3.12.** Repeat Part 6 with 200 random halves. Report the mean AUC of A and B and the range of $P_D$ on the test halves.
2. In Part 3 the noise of the sensors has the correlation 0.5. The variance of the mean of $m$ signals is then $(1 + 0.5(m-1))/m$. How many sensors do you
   need now for $P_D=0.95$?
3. Add a third classifier with the features `[0, 1, 4]`. Is it better than B? Use the bootstrap before you answer."""),
]
write(3, T, cells)
