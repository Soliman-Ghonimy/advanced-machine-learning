"""Builds the notebook of Chapter 12.  Run: python3 tools/make_ch12.py ; jupyter nbconvert --execute --inplace notebooks/ch12_*.ipynb"""
from lab import M, C, code, head, write
T = "Backpropagation"
cells = [
head(12, T, "All parts take about two minutes. Data: Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, 1998) and Concrete Compressive Strength (Yeh, 1998), UCI, CC BY 4.0."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. A machine that differentiates (Sections 12.1 and 12.5)
Replace `+=` by `=` in `backward` and run Example 12.1 again. Which results are wrong now, and on how many ways is `e` used in `0.5 * e * e`?"""),
C(code("ch12_autograd.py")),
C("""w = Value(3.0); z1, z2 = Value(2.0) * w, w + Value(1.0); E = z1 * z2; E.backward()
print("Example 12.1: E =", E.data, " dE/dw =", w.grad)"""),
M("""## 2. One step by hand (Section 12.2)
Change the sample or the weights. The function prints everything that you should have on paper."""),
C("""def one_step(W, v, x, y, lr, f=lambda z: np.maximum(z, 0), df=lambda z: (z > 0) * 1.0):
    W, v, x = (np.array(q, float) for q in (W, v, x)); z = x @ W; h = f(z); p = h @ v; d2 = p - y; d1 = v * d2 * df(z)
    print("z", z, " h", h, " prediction %.4f  loss %.4f" % (p, (p - y) ** 2 / 2)); print("delta2 %.4f  delta1" % d2, d1); print("gradient of v", h * d2, "\\ngradient of W\\n", np.outer(x, d1))
    v2, W2 = v - lr * h * d2, W - lr * np.outer(x, d1); p = f(x @ W2) @ v2; print("new v", v2, "\\nnew W\\n", W2, "\\nnew loss %.4f" % ((p - y) ** 2 / 2))
one_step([[.3, 0], [.2, -.2], [-.4, .1]], [.5, .6], [2, 1, -1], 1, .01)"""),
M("""## 3. A network from nothing (Section 12.3)"""),
C(code("ch12_mlp.py")),
M("""## 4. Catch the mistake (Section 12.4)
The function below has one mistake. The gradient check finds it. Repair it, then hide a mistake of your own."""),
C("""def backward_bad(net, H, Z, P, Y):
    D = (P - Y) / len(Y); grads = []
    for l in reversed(range(len(net))):
        grads.insert(0, [H[l].T @ D, D.sum(0)])
        if l > 0: D = D @ net[l][0].T                      # <- something is missing
    return grads

def check(net, fun, S, h=1e-5):
    loss = lambda: -np.log(forward(X[S], net)[2][np.arange(len(S)), y[S]]).mean(); G = fun(net, *forward(X[S], net), Y[S]); r = np.random.default_rng(1)
    for l, (W, b) in enumerate(net):
        e = []
        for _ in range(20):
            i, j = r.integers(W.shape[0]), r.integers(W.shape[1]); o = W[i, j]; W[i, j] = o + h; a = loss(); W[i, j] = o - h; c = loss(); W[i, j] = o; n, g = (a - c) / 2 / h, G[l][0][i, j]
            if abs(n) + abs(g) > 1e-7: e.append(abs(n - g) / (abs(n) + abs(g)))
        print("  layer", l + 1, " largest relative error %.1e" % max(e))
fresh = init([64, 64, 32, 10], np.random.default_rng(3))
print("our function"); check(fresh, backward, tr[:50]); print("with a mistake"); check(fresh, backward_bad, tr[:50])"""),
M("""## 5. Signals that die (Section 12.6)
Try 50 layers, or tanh with variance 1/n."""),
C("""sig = lambda z: 1 / (1 + np.exp(-z)); n, L = 100, 20
for name, gain, f, df in (("ReLU, 1/n", 1, relu, step), ("ReLU, 2/n", 2, relu, step), ("ReLU, 4/n", 4, relu, step), ("sigmoid, 1/n", 1, sig, lambda z: sig(z) * (1 - sig(z)))):
    g = np.random.default_rng(0); Ws = [g.normal(0, (gain / n) ** .5, (n, n)) for _ in range(L)]; H_ = g.normal(size=(200, n)); Zs = []
    for W in Ws: Zs.append(H_ @ W); H_ = f(Zs[-1])
    D = g.normal(size=(200, n)); size = [1.]
    for l in range(L - 1, 0, -1): D = (D @ Ws[l].T) * df(Zs[l - 1]); size.append((D ** 2).mean() ** .5)
    print("%-13s size of h in the last layer %.2g   size of delta in the first layer %.2g" % (name, (H_ ** 2).mean() ** .5, size[-1]))"""),
M("""## 6. Repair the weak mix (Section 12.7)
Find the cheapest recipe that reaches 25 MPa for your own prices. Stay inside the range of the data."""),
C("""import warnings; warnings.filterwarnings("ignore")
from sklearn.neural_network import MLPRegressor
D = np.loadtxt("concrete.csv", delimiter=",", skiprows=1); F, s = D[:, :8].copy(), D[:, 8]; F[:, 7] = np.log(F[:, 7])
mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel(); out = np.isin(mix, np.random.default_rng(0).permutation(427)[:107]); m, sd, u, v = F[~out].mean(0), F[~out].std(0), s[~out].mean(), s[~out].std()
nets = [MLPRegressor(hidden_layer_sizes=(64, 64), alpha=.1, learning_rate_init=.003, random_state=k).fit((F[~out] - m) / sd, (s[~out] - u) / v) for k in range(10)]
def strength(x): return np.array([u + v * n.predict(((x - m) / sd)[None])[0] for n in nets])
def gradient(x):
    R = []
    for n in nets:
        Z, H_ = [], (x - m) / sd
        for W, b in zip(n.coefs_, n.intercepts_): Z.append(H_ @ W + b); H_ = relu(Z[-1])
        d = n.coefs_[2][:, 0]                              # start with delta = 1 at the output
        for l in (1, 0): d = n.coefs_[l] @ (d * step(Z[l]))
        R.append(v * d / sd)
    return np.mean(R, 0)
weak = F[801]; names = "cement slag ash water plasticizer coarse fine".split(); print("recipe", dict(zip(names, D[801, :7]))); print("ten networks: %.1f MPa, measured %.1f" % (strength(weak).mean(), s[801])); print("MPa per kg", dict(zip(names, gradient(weak)[:7].round(4))))"""),
C("""def change(cement=0, water=0, plasticizer=0):              # sand keeps the volume
    x = weak.copy(); x[0] += cement; x[3] += water; x[4] += plasticizer; x[6] -= 2.65 * (cement / 3.15 + water / 1.0 + plasticizer / 1.1); q = strength(x); print("cement %+d, water %+d, plasticizer %+d:  %.1f MPa  (%.1f to %.1f)" % (cement, water, plasticizer, q.mean(), q.min(), q.max()))
change(cement=43); change(water=-20); change(cement=20, water=-10)"""),
M("""## 7. Your turn
1. **Exercise 12.12.** Train the digits with 0, 1, 2, 4 and 8 hidden layers of 64 units, once with sigmoid and once with ReLU,
   60 epochs, learning rate 0.1. From which depth on does the sigmoid fail?
2. Start the network of Part 3 with all weights 0.01. What is the error after 60 epochs? Compare it with guessing (90 %).
3. Add L2 decay (Exercise 12.9) to the program of Part 3. Does the test error change?"""),
]
write(12, T, cells)
