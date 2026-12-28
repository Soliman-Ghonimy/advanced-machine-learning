"""Builds the notebook of Chapter 1.  Run: python3 tools/make_ch01.py ; jupyter nbconvert --execute --inplace notebooks/ch01_*.ipynb"""
from lab import M, C, code, head, write
T = "The Learning Problem"
cells = [
head(1, T, "All parts take a few seconds. Data: Concrete Compressive Strength, I-Cheng Yeh (1998), UCI, CC BY 4.0."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")
D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1)
X8, S = D[:, :8], D[:, 8]
print(D.shape, "mean strength", S.mean().round(2), "MPa")"""),
M("""## 1. Equal inputs, different outputs (Section 1.2)
Is there a function of the eight features that is right for every specimen?"""),
C("""u, g, n = np.unique(X8, axis=0, return_inverse=True, return_counts=True); g = g.ravel()
groups = [np.sort(S[g == k]) for k in np.where(n > 1)[0]]
print("groups with equal features:", len(groups))
for s in groups:
    if np.ptp(s) > 0: print(s.round(1))"""),
M("""## 2. The best rule for a small table (Sections 1.2 and 1.3)
Example 1.1 and Example 1.2. We try all eight rules. Change the costs and predict which rule wins."""),
C("""p = np.array([[.50, .15, .05],      # no flu:  x = 37, 38, 39
              [.05, .10, .15]])     # flu
def all_rules(miss=1, false_alarm=1):
    for rule in np.ndindex(2, 2, 2):
        risk = sum(false_alarm * p[0, x] if d == 1 else miss * p[1, x] for x, d in enumerate(rule))
        yield round(float(risk), 2), rule
print("equal costs        ", sorted(all_rules())[:3])
print("a miss costs 5     ", sorted(all_rules(miss=5))[:3])"""),
M("""## 3. Abrams' law (Section 1.4)
Four specimens, then all 61 specimens of plain concrete at 28 days."""),
C("""def fit_line(r, z):
    b = ((r - r.mean()) * (z - z.mean())).sum() / ((r - r.mean()) ** 2).sum()
    return z.mean() - b * r.mean(), b

r4, s4 = np.array([.40, .48, .58, .78]), np.array([43.9, 39.3, 31.5, 17.6])
a, b = fit_line(r4, np.log(s4)); print("four specimens: A", np.exp(a).round(1), " B", np.exp(-b).round(2))

plain = (X8[:, 1] == 0) & (X8[:, 2] == 0) & (X8[:, 4] == 0) & (X8[:, 7] == 28)
r, s = X8[plain, 3] / X8[plain, 0], S[plain]
a, b = fit_line(r, np.log(s)); print(len(r), "specimens:   A", np.exp(a).round(1), " B", np.exp(-b).round(2))
sd = np.sqrt(((np.log(s) - a - b * r) ** 2).sum() / (len(r) - 2))
for need in (20, 30, 40):
    print(need, "MPa: ratio for the middle", ((a - np.log(need)) / -b).round(4), "  with 5% below", ((a - np.log(need) - 1.645 * sd) / -b).round(4))"""),
M("""## 4. The degree of a polynomial (Section 1.5)
Change `m`, the number of training specimens. What happens to the degree with the smallest error on new data?"""),
C("""V = lambda r, d: np.vander((r - 0.6) / 0.3, d + 1)
def errors(seed, d, m=12):
    p = np.random.default_rng(seed).permutation(len(r)); tr, te = p[:m], p[m:]
    c = np.linalg.lstsq(V(r[tr], d), s[tr], rcond=None)[0]
    return [np.sqrt(np.mean((V(r[i], d) @ c - s[i]) ** 2)) for i in (tr, te)]

m = 12
E = np.array([np.median([errors(k, d, m) for k in range(200)], axis=0) for d in range(8)])
print("degree   training   new data   (median of 200 choices)")
for d, (t, n) in enumerate(E): print(f"{d:4d} {t:11.2f} {n:10.2f}")
plt.figure(figsize=(5, 3)); plt.semilogy(E[:, 0], "-o", label="training"); plt.semilogy(E[:, 1], "-s", label="new data")
plt.xlabel("degree"); plt.ylabel("RMSE (MPa)"); plt.legend(); plt.show()"""),
M("""## 5. A split that lies (Section 1.5)
The same method, the nearest specimen, with two ways to split. Which number would you give to a customer with a new mix?"""),
C("""mix = np.unique(X8[:, :7], axis=0, return_inverse=True)[1].ravel()
L = np.c_[X8[:, :7], np.log(X8[:, 7])]
def rmse_nearest(seed, by_mix):
    rng = np.random.default_rng(seed)
    if by_mix: test = np.isin(mix, rng.permutation(mix.max() + 1)[:107])
    else: test = np.zeros(len(S), bool); test[rng.permutation(len(S))[:258]] = True
    m, sd = L[~test].mean(0), L[~test].std(0); A, B = (L[~test] - m) / sd, (L[test] - m) / sd
    near = ((B[:, None] - A[None]) ** 2).sum(2).argmin(1)
    return np.sqrt(np.mean((S[~test][near] - S[test]) ** 2))
for name, by in (("random split", False), ("split by mix", True)):
    print(name, np.mean([rmse_nearest(k, by) for k in range(200)]).round(2), "MPa (mean of 200 splits)")"""),
M("""## 6. The first classifier (Section 1.6)
This is the program of the chapter."""),
C(code("ch01_concrete.py")),
M("""Which specimens does it get wrong? Look at their strengths: most are not far from the limit."""),
C("""wrong = predict(Xte, model) != yte
print("wrong:", wrong.sum(), "of", len(yte))
print("strengths of the wrong ones:", np.sort(D[test, 8][wrong]).round(0).astype(int))"""),
M("""## 7. Your turn
1. **Exercise 1.12.** Put the amount of cement (`D[:, 0]`) in place of the water ratio. Compare on the same split, then over 200 splits.
2. Move the limit from 30 to 40 MPa. What does "always pass" or "always fail" give now? Is the classifier still useful?
3. In Part 4 put `m = 30`. Which degree wins, and why?"""),
]
write(1, T, cells)
