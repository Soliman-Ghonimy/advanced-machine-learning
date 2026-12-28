"""Builds the notebook of Chapter 13.  Run: python3 tools/make_ch13.py ; jupyter nbconvert --execute --inplace notebooks/ch13_*.ipynb"""
from lab import M, C, code, head, write
T = "Optimisation for Deep Networks"
cells = [
head(13, T, "All parts take about two minutes. Data: Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, 1998), UCI, CC BY 4.0."),
C("""import math
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)"""),
M("""## 1. A weight that never rests (Section 13.1)
The samples have the mean 10 and the variance 4. Compare the measured variance with the formula of Example 13.1.
Then try a rate that falls like 1/t."""),
C("""rng = np.random.default_rng(0)
for eta in (0.5, 0.1, 0.01):
    w = np.zeros(5000)                                      # 5,000 runs side by side
    for t in range(int(10 / eta)): w += eta * (rng.normal(10, 2, 5000) - w)
    print("eta %.2f: %4d steps, mean %.3f, variance %.4f, formula %.4f" % (eta, int(10 / eta), w.mean(), w.var(), 4 * eta / (2 - eta)))"""),
M("""## 2. Descent and momentum in a narrow valley (Section 13.2)
Change `kappa`. Does the number of steps follow the table in the book?"""),
C("""def valley(kappa, eta, beta, steps=10**6):
    L, w, v = np.array([1.0, kappa]), np.ones(2), np.zeros(2)
    for t in range(1, steps + 1):
        v = beta * v + L * w; w = w - eta * v
        if np.linalg.norm(w) < 1e-3 * 2 ** .5: return t
        if np.linalg.norm(w) > 1e9: return None             # it exploded
for kappa in (25, 100, 1000):
    r = math.sqrt(kappa)
    print("kappa %5d: descent %5d steps, momentum %4d steps" % (kappa, valley(kappa, 2 / (1 + kappa), 0), valley(kappa, 4 / (1 + r) ** 2, ((r - 1) / (r + 1)) ** 2)))
print("one per cent too much for descent:", valley(100, 2.02 / 100, 0))"""),
M("""## 3. The rules by hand (Section 13.3)
The program of the book compares each rule with PyTorch."""),
C(code("ch13_optimisers.py")),
C("""def steps(rule, gradients, eta, **kw):                    # Exercises 13.6 and 13.7
    s = {}; return np.array([rule(g, s, eta, **kw) for g in gradients])
print("AdaGrad", steps(adagrad, [3, 4, 0, 12], 1.0)); print("RMSProp", steps(rmsprop, [3, 4, 0, 12], 1.0)); print("Adam   ", steps(adam, [2, 1], 0.001) * 1000, "thousandths")"""),
M("""## 4. Look for a learning rate (Section 13.4)
A range test for the digits network: one short run, the rate grows after every batch."""),
C("""from sklearn.datasets import load_digits
from torch import nn
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True); p = np.random.default_rng(0).permutation(len(y)); X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y); tr, te = p[:1198], p[1198:]
def network(seed):
    torch.manual_seed(seed); m = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
    for l in m:
        if isinstance(l, nn.Linear): nn.init.kaiming_normal_(l.weight, nonlinearity="relu"); nn.init.zeros_(l.bias)
    return m
def range_test(make, lo=1e-4, hi=3.0, n=300):
    m = network(0); o = make(m.parameters()); E, R = np.geomspace(lo, hi, n), []
    for eta in E:
        o.param_groups[0]["lr"] = eta; j = tr[np.random.default_rng(len(R)).integers(1198, size=32)]; L = nn.functional.cross_entropy(m(X[j]), y[j]); o.zero_grad(); L.backward(); o.step(); R.append(min(L.item(), 5))
    return E, np.convolve(R, np.ones(21) / 21, "same")
fig, ax = plt.subplots(figsize=(6, 3))
for name, make in (("SGD", lambda q: torch.optim.SGD(q, 1e-4)), ("momentum", lambda q: torch.optim.SGD(q, 1e-4, momentum=.9)), ("Adam", lambda q: torch.optim.Adam(q, 1e-4))): E, R = range_test(make); ax.semilogx(E[10:-10], R[10:-10], label=name)
ax.set_xlabel("learning rate"); ax.set_ylabel("loss"); ax.legend(); plt.show()"""),
M("""## 5. Lost with Newton (Section 13.5)
Try starts between 0 and 2, and one outside. Then run the saddle of Example 13.4 from your own start."""),
C("""for x in (0.5, 1.9, 2.1, 3.0):
    walk = [x]
    for _ in range(5): walk.append(2 * walk[-1] - walk[-1] ** 2)
    print("f = x - ln x from", x, ":", np.round(walk, 5))
w = np.ones(2)
for _ in range(4):
    a, b = w; g = np.array([6*a*b + 4*b*b, 3*a*a + 8*a*b]); H = np.array([[6*b, 6*a + 8*b], [6*a + 8*b, 8*a]]); w = w - np.linalg.solve(H, g); print("saddle:", w)"""),
M("""## 6. Arrange a site (Section 13.6)
Change the temperatures. When is annealing no better than the simple search?"""),
C(code("ch13_annealing.py")),
M("""## 7. Your turn
1. **Exercise 13.12.** Train the digits network of Part 4 for 20 epochs with batches of 32: Adam with the rates 0.0001, 0.001, 0.01,
   0.03, 0.1 and SGD with 0.001, 0.01, 0.1, 0.3, 1. Take the mean of three seeds.
2. Give the best SGD run a cosine schedule. Does the error fall?
3. Two containers must not stand next to each other. Add a penalty to `cost` in Part 6."""),
]
write(13, T, cells)
