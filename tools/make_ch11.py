"""Builds the notebook of Chapter 11.  Run: python3 tools/make_ch11.py ; jupyter nbconvert --execute --inplace notebooks/ch11_*.ipynb"""
from lab import M, C, code, head, write
T = "Multilayer Networks"
cells = [
head(11, T, "All parts take about two minutes. Data: Concrete Compressive Strength (Yeh, 1998), UCI, CC BY 4.0. The strength points of Part 3 and the column are invented."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. XOR by hand, and the same in PyTorch (Section 11.1)
Change one weight of `W2` and run again. Which of the four answers change?"""),
C(code("ch11_forward.py")),
C("""# the plane of the hidden units
H = np.maximum(X @ W1 + b1, 0); t = np.array([0, 1, 1, 0]); fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
for a, P, n in ((ax[0], X, "inputs"), (ax[1], H, "hidden units")): a.scatter(*P.T, c=t, cmap="coolwarm_r", s=90); a.set_title(n)
ax[1].plot([.1, 2.5], [-.2, 1], "k--"); plt.show()"""),
M("""## 2. Without the bend (Section 11.2)
Ten random linear layers, and one layer that does the same. Then put the ReLU back."""),
C("""g = np.random.default_rng(0); Ws = [g.normal(size=(2, 2)) for _ in range(10)]; Q = g.normal(size=(5, 2)); H = Q
for W in Ws: H = H @ W
print("ten layers = one layer:", np.allclose(H, Q @ np.linalg.multi_dot(Ws)))
z = np.linspace(-6, 6, 7); s = 1 / (1 + np.exp(-z))
print("z         ", z); print("sigmoid'  ", s * (1 - s)); print("tanh'     ", 1 - np.tanh(z) ** 2); print("ReLU'     ", (z > 0) * 1.)"""),
M("""## 3. Bend a line through your own points (Section 11.3)
Replace the four points by your own. The network is written down, not trained."""),
C("""days, mpa = np.array([0, 4, 10, 30.]), np.array([0, 16, 28, 38.])
slope = np.diff(mpa) / np.diff(days); v = np.diff(np.r_[0, slope]); print("output weights", v, " places of the bends", days[:-1])
net = lambda x: mpa[0] + np.maximum(np.asarray(x, float)[:, None] - days[:-1], 0) @ v
print("at the points", net(days), "  day 20:", net([20]), "  day 60:", net([60]))
for n in (4, 12, 24, 48):                      # sin(2 pi x) with n pieces
    t = np.linspace(0, 1, n + 1); x = np.linspace(0, 1, 5001); y = np.interp(x, t, np.sin(2 * np.pi * t)); print(n, "pieces, largest error %.4f" % abs(y - np.sin(2 * np.pi * x)).max(), "  bound %.4f" % (4 * np.pi ** 2 / 8 / n ** 2))"""),
M("""## 4. Fold the tent (Section 11.3)
Count the pieces. How many units would one hidden layer need?"""),
C("""tent = lambda x: 2 * np.maximum(x, 0) - 4 * np.maximum(x - .5, 0)
x = np.linspace(0, 1, 2 ** 13 + 1); y = x
for L in range(1, 11):
    y = tent(y); print("%2d layers, %2d hidden units, %4d pieces" % (L, 2 * L, (np.diff(np.sign(np.diff(y))) != 0).sum() + 1))"""),
M("""## 5. The wrong loss (Section 11.4)
The start is z = -5 and the target 1. Try z = -10."""),
C("""s = lambda z: 1 / (1 + np.exp(-z))
for name, d in (("cross-entropy", lambda p: p - 1), ("squared error", lambda p: (p - 1) * p * (1 - p))):
    z, k = -5., 0
    while s(z) < .9 and k < 100000: z -= d(s(z)); k += 1
    print(name, k, "steps")"""),
M("""## 6. The concrete data (Section 11.5)"""),
C(code("ch11_concrete.py")),
C("""# one mix of the test part against the age: where do the ten networks disagree?
i = np.where(te & (X[:, 7] == 28))[0][5]; age = np.geomspace(1, 1000, 100); G = np.repeat(X[i:i + 1], 100, 0); G[:, 7] = np.log(age); F = X.copy(); F[:, 7] = np.log(F[:, 7]); a, b = F[tr].mean(0), F[tr].std(0)
for seed in range(10):
    n = MLPRegressor(hidden_layer_sizes=(64, 64), alpha=.1, learning_rate_init=.003, random_state=seed).fit((F[tr] - a) / b, (y[tr] - y[tr].mean()) / y[tr].std()); plt.plot(age, y[tr].mean() + y[tr].std() * n.predict((G - a) / b), "b", lw=.8)
k = mix == mix[i]; plt.plot(X[k, 7], y[k], "ro"); plt.axvline(365, color="k", ls=":"); plt.xscale("log"); plt.xlabel("age (days)"); plt.ylabel("MPa"); plt.show()"""),
M("""## 7. Is the column safe? (Section 11.5)
Find the largest moment that is safe for N = 1000 kN. Then add a fourth condition of your own."""),
C("""def alarm(M_, N): r = lambda v: np.maximum(v, 0); return r(N + 3 * M_ - 3000) + r(N + 12 * M_ - 4800) + r(10 * M_ - N - 1800)
for n, M_, N in (("A", 150, 2000), ("B", 250, 2000), ("C", 230, 300)): print(n, "output", alarm(M_, N))
MM, NN = np.meshgrid(np.linspace(0, 340, 300), np.linspace(0, 3200, 300)); plt.contourf(MM, NN, alarm(MM, NN) > 0, cmap="coolwarm", alpha=.5); plt.plot([150, 250, 230], [2000, 2000, 300], "ko"); plt.xlabel("M (kNm)"); plt.ylabel("N (kN)"); plt.show()"""),
M("""## 8. Your turn
1. **Exercise 11.12.** One hidden layer with 4, 16, 64 and 256 units, ten starts each. Report the mean error of single networks and
   the error of the average of ten.
2. Leave out the scaling of the inputs in Part 6. What happens?
3. Train a network with 2 hidden units on XOR with your own gradient descent (after Chapter 12). How often does it succeed?"""),
]
write(11, T, cells)
