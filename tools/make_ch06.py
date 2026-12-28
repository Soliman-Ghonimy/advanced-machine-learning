"""Builds the notebook of Chapter 6.  Run: python3 tools/make_ch06.py ; jupyter nbconvert --execute --inplace notebooks/ch06_*.ipynb"""
from lab import M, C, code, head, write
T = "Linear Classifiers"
cells = [
head(6, T, "All parts take about a minute. Data: Concrete Compressive Strength (Yeh, 1998), Breast Cancer Wisconsin (Wolberg et al., 1993) and handwritten digits (Alpaydin and Kaynak, 1998), UCI, CC BY 4.0."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. One sample too far away (Section 6.1)
Move the fifth sample, which is always on the correct side, and watch the boundary of least squares."""),
C("""for far in (None, 5, 8, 12, 30):
    x = np.array([1, 2, 3, 4] + ([far] if far else [])); y = np.array([-1, -1, 1, 1] + ([1] if far else []))
    w, b = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    print(f"fifth sample {str(far):>4}:  f = {w:.4f} x {b:+.4f}   boundary {-b / w:5.2f}   wrong samples {x[y * (w * x + b) <= 0]}")"""),
M("""## 2. The perceptron by hand (Section 6.2)
The table of the OR example. Then change the targets to XOR: `y = [-1, 1, 1, -1]`."""),
C("""P = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]])          # the last column is the added 1
y = np.array([-1, 1, 1, 1])
w, corrections = np.zeros(3), 0
for epoch in range(1, 21):
    changed = 0
    for x, t in zip(P, y):
        if t * (w @ x) <= 0: w = w + t * x; changed += 1
    corrections += changed; print("epoch", epoch, " corrections", changed, " weights", w)
    if changed == 0: break
print("total", corrections)"""),
M("""## 3. Separable, but how long? (Section 6.2)
Half of the breast cancer data. The program stops when an epoch passes without a correction."""),
C("""from sklearn.datasets import load_breast_cancer
data = load_breast_cancer(); Z, c = data.data, 1 - data.target
half = np.random.default_rng(0).permutation(len(c)); tr, ts = half[:284], half[284:]
Z = np.c_[(Z - Z[tr].mean(0)) / Z[tr].std(0), np.ones(len(c))]
w, total = np.zeros(31), 0
for epoch in range(1, 1000):
    changed = 0
    for x, t in zip(Z[tr], 2 * c[tr] - 1):
        if t * (w @ x) <= 0: w = w + t * x; changed += 1
    total += changed
    if changed == 0: break
print("epochs", epoch, " corrections", total, " test error", ((Z[ts] @ w > 0) != c[ts]).mean().round(4))"""),
M("""## 4. Perceptron and logistic regression on the concrete data (Section 6.3)
This is the program of the chapter."""),
C(code("ch06_logistic.py")),
M("""## 5. Weights without a limit (Section 6.3)
The same half of the cancer data. Without a penalty the norm grows and grows. Then set `lam = 1`."""),
C("""lam = 0
w = np.zeros(31); t = c[tr]; Q = Z[tr]
for step in range(1, 100001):
    w = w - 0.3 * (Q.T @ (sigmoid(Q @ w) - t) + lam * np.r_[w[:-1], 0]) / len(t)
    if step in (100, 1000, 10000, 100000):
        print(f"step {step:6d}   norm of w {np.linalg.norm(w[:-1]):7.2f}   training error {((Q @ w > 0) != t).mean():.4f}   test error {((Z[ts] @ w > 0) != c[ts]).mean():.4f}")"""),
M("""## 6. Which pipes first? (Section 6.3)
Change the two costs."""),
C("""replace, broken = 10_000, 200_000
threshold = replace / broken
age = (5 + np.log(threshold / (1 - threshold))) / 0.08
print(f"replace when P(break) > {threshold:.3f}, that is from {age:.1f} years on")
for a_ in (10, 25, 40, 60, 80): p = sigmoid(-5 + 0.08 * a_); print(f"age {a_:3d}   P(break) {p:.4f}   waiting costs {p * broken:9,.0f}")"""),
M("""## 7. Ten digits (Section 6.4)
First one step by hand, then the program of the chapter."""),
C("""z, t, x = np.array([2, 1, 0.]), np.array([0, 1, 0]), np.array([1, 2.])
p = np.exp(z) / np.exp(z).sum()
print("p", p, "  loss", -np.log(p[1]).round(4)); print("change of W\\n", -0.1 * np.outer(x, p - t))"""),
C(code("ch06_softmax.py")),
M("""The weights of one class are an image: dark pixels speak against the digit and bright ones for it."""),
C("""fig, ax = plt.subplots(1, 10, figsize=(10, 1.4))
for k in range(10): ax[k].imshow(W[:, k].reshape(8, 8), cmap="gray"); ax[k].set_title(k); ax[k].axis("off")
plt.show()"""),
M("""## 8. Your turn
1. **Exercise 6.12.** Train the softmax with $\\lambda=0.01, 0.1, 1, 10, 100$ on the five parts of Chapter 2 and write a table of training and test errors.
   `LogisticRegression(C=1/lam, max_iter=5000)` is faster than our program. Which of the test errors may you report?
2. In Part 2 add a fourth column `x1 * x2` to the XOR samples. Does the perceptron stop now?
3. In Part 4 replace the random order by the order of the file (`for i in range(len(X))`). The data are sorted. What happens to the perceptron, and why?"""),
]
write(6, T, cells)
