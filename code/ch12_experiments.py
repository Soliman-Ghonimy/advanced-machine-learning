# ===================================================================
# ch12_experiments.py -- experiments of Chapter 12 (backpropagation).
#  1. numerical against exact gradient of the network 64-64-32-10 for steps h
#  2. 20 layers of 100 units: size of activations and of delta, layer by layer,
#     for ReLU with variance g/n (g = 1, 2, 4) and for sigmoid with variance 1/n
#  3. digits, 10 hidden layers: training with four starts; three seeds
#  4. a 2-4-1 network for XOR from equal starting weights
#  5. a weak concrete mix: gradient of the predicted strength in the ingredients
#  6. time of one backward pass and of the numerical gradient
# Writes ch12_results.json.
# ===================================================================
import json, os, time, warnings
import numpy as np, torch
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPRegressor
warnings.filterwarnings("ignore"); torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__)); res = {}
relu, drelu = lambda z: np.maximum(z, 0), lambda z: (z > 0) * 1.; sg = lambda z: 1 / (1 + np.exp(-z)); dsg = lambda z: sg(z) * (1 - sg(z))
def softmax(Z): P = np.exp(Z - Z.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)
def forward(X, net, f=relu):
    H, Z = [X], []
    for l, (W, b) in enumerate(net): Z.append(H[-1] @ W + b); H.append(f(Z[-1]))
    return H, Z, softmax(Z[-1])
def backward(net, H, Z, P, Y, df=drelu):
    D = (P - Y) / len(Y); G = []; S = []
    for l in reversed(range(len(net))):
        G.insert(0, [H[l].T @ D, D.sum(0)]); S.insert(0, float(np.sqrt((D ** 2).mean()) * len(Y)))
        if l: D = (D @ net[l][0].T) * df(Z[l - 1])
    return G, S
X, y = load_digits(return_X_y=True); X, Y = X / 16, np.eye(10)[y]; p = np.random.default_rng(0).permutation(len(y)); tr, te = p[:1198], p[1198:]
# ---- 1. gradient check -------------------------------------------------------------------------------
g = np.random.default_rng(0); net = [[g.normal(0, np.sqrt(2 / n), (n, k)), np.zeros(k)] for n, k in ((64, 64), (64, 32), (32, 10))]; B = tr[:50]
L = lambda q: -np.log(forward(X[B], q)[2][np.arange(50), y[B]]).mean(); H, Z, P = forward(X[B], net); G, _ = backward(net, H, Z, P, Y[B]); E = {}
pick = [(l, int(g.integers(net[l][0].shape[0])), int(g.integers(net[l][0].shape[1]))) for l in (0, 1, 2) for _ in range(40)]; pick = [q for q in pick if abs(G[q[0]][0][q[1], q[2]]) > 1e-4]
base = L(net)
for h in 10. ** np.arange(-13, 0.1, .5):
    c, f = [], []
    for l, i, j in pick:
        w = net[l][0]; o = w[i, j]; w[i, j] = o + h; a = L(net); w[i, j] = o - h; b = L(net); w[i, j] = o; d = G[l][0][i, j]; c.append(abs((a - b) / 2 / h - d) / abs(d)); f.append(abs((a - base) / h - d) / abs(d))
    E["%.1f" % np.log10(h)] = [float(np.median(c)), float(np.median(f))]
res["check"] = {"n": len(pick), "err": E}; print(len(pick), {k: ["%.1e" % q for q in v] for k, v in E.items()})
# ---- 2. deep networks at the start --------------------------------------------------------------------------
T = {}
for nm, gain, f, df in (("relu1", 1, relu, drelu), ("relu2", 2, relu, drelu), ("relu4", 4, relu, drelu), ("sigmoid", 1, sg, dsg)):
    A, S = [], []
    for s in range(20):
        g = np.random.default_rng(s); net = [[g.normal(0, np.sqrt(gain / n), (n, k)), np.zeros(k)] for n, k in [(100, 100)] * 20 + [(100, 10)]]; x = g.normal(size=(200, 100)); H, Z, P = forward(x, net, f); _, d = backward(net, H, Z, P, np.eye(10)[g.integers(10, size=200)], df)
        A.append([np.sqrt((h ** 2).mean()) for h in H[:-1]]); S.append(d)
    T[nm] = {"h": np.exp(np.log(np.array(A) + 1e-300).mean(0)).tolist(), "delta": np.exp(np.log(np.array(S) + 1e-300).mean(0)).tolist()}; print(nm, "h", ["%.2g" % T[nm]["h"][k] for k in (0, 1, 5, 10, 20)], "delta", ["%.2g" % T[nm]["delta"][k] for k in (0, 5, 10, 19, 20)])
res["deep"] = T
# ---- 3. training ten hidden layers -----------------------------------------------------------------------------
W = {}
for nm, gain, f, df in (("relu2", 2, relu, drelu), ("relu_small", .5, relu, drelu), ("relu1", 1, relu, drelu), ("sigmoid", 1, sg, dsg), ("sigmoid16", 16, sg, dsg)):
    R = []
    for s in range(3):
        g = np.random.default_rng(s); net = [[g.normal(0, np.sqrt(gain / n), (n, k)), np.zeros(k)] for n, k in [(64, 64)] * 10 + [(64, 10)]]; C = []
        for ep in range(30):
            q = g.permutation(tr)
            for i in range(0, len(q), 32):
                b = q[i:i + 32]; H, Z, P = forward(X[b], net, f); G, _ = backward(net, H, Z, P, Y[b], df)
                for l, u in zip(net, G): l[0] -= .05 * u[0]; l[1] -= .05 * u[1]
            C.append(float((forward(X[te], net, f)[2].argmax(1) != y[te]).mean()))
        R.append(C)
    W[nm] = np.mean(R, 0).tolist(); print(nm, [round(W[nm][k], 3) for k in (0, 4, 9, 19, 29)], flush=True)
res["train"] = W
# ---- 4. equal starting weights ------------------------------------------------------------------------------------
Q = np.array([[0, 0], [0, 1], [1, 0], [1, 1.]]); t = np.array([[0], [1], [1], [0.]]); O = {}
for nm in ("zero", "equal"):
    c = {"zero": 0., "equal": .5}[nm]; A, a, B_, b = np.full((2, 4), c), np.zeros(4), np.full((4, 1), c), np.zeros(1)
    for _ in range(5000): Z = Q @ A + a; h = np.maximum(Z, 0); d = (h @ B_ + b - t) / 4; e = (d @ B_.T) * (Z > 0); B_ -= .1 * h.T @ d; b -= .1 * d.sum(0); A -= .1 * Q.T @ e; a -= .1 * e.sum(0)
    O[nm] = {"pred": (np.maximum(Q @ A + a, 0) @ B_ + b).ravel().tolist(), "spread": float(np.ptp(A, 1).max())}; print(nm, O[nm], A.tolist())
res["equal"] = O
# ---- 5. a weak mix ---------------------------------------------------------------------------------------------------
D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1); F, s = D[:, :8].copy(), D[:, 8]; F[:, 7] = np.log(F[:, 7]); mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel()
t_ = np.isin(mix, np.random.default_rng(0).permutation(427)[:107]); m, sd, u, v = F[~t_].mean(0), F[~t_].std(0), s[~t_].mean(), s[~t_].std()
N = [MLPRegressor(hidden_layer_sizes=(64, 64), alpha=.1, learning_rate_init=.003, max_iter=200, random_state=k).fit((F[~t_] - m) / sd, (s[~t_] - u) / v) for k in range(10)]
def pred(x):                                   # strength and its gradient, average of ten networks
    x = np.atleast_2d(x); val, gr = [], []
    for n in N:
        H = [(x - m) / sd]; Z = []
        for l, (w, b) in enumerate(zip(n.coefs_, n.intercepts_)): Z.append(H[-1] @ w + b); H.append(relu(Z[-1]) if l < 2 else Z[-1])
        d = np.ones((len(x), 1))
        for l in (2, 1, 0): d = d @ n.coefs_[l].T; d = d * drelu(Z[l - 1]) if l else d
        val.append(u + v * H[-1][:, 0]); gr.append(v * d / sd)
    return np.array(val), np.array(gr)
names = "cement slag ash water plasticizer coarse fine".split(); x0 = F[801]; val, gr = pred(x0); G = gr.mean(0)[0][:7]; pf = 2.65      # test mix of 28 days; sand keeps the volume
def change(**k):
    z = x0.copy()
    for a, b in k.items(): z[names.index(a)] += b
    q = pred(z)[0][:, 0]; return [float(q.mean()), float(q.min()), float(q.max())]
gc, gw, gp = float(G[0] - G[6] * pf / 3.15), float(-G[3] + G[6] * pf), float(G[4] - G[6] * pf / 1.1); near = np.abs(D[~t_][:, :7] - D[801, :7]).sum(1)
res["mix"] = {"recipe": D[801, :7].tolist(), "true": float(s[801]), "pred": [float(val.mean()), float(val.min()), float(val.max())], "grad": G.tolist(), "net": {"cement": gc, "water": gw, "plasticizer": gp}, "nearest": D[~t_][near.argmin()].tolist(),
              "cement43": change(cement=43, fine=-43 * pf / 3.15), "water20": change(water=-20, fine=20 * pf), "both": change(cement=20, water=-10, fine=10 * pf - 20 * pf / 3.15), "curve_c": [[d, change(cement=d, fine=-d * pf / 3.15)] for d in range(0, 85, 5)], "curve_w": [[d, change(water=-d, fine=d * pf)] for d in range(0, 34, 3)]}; print(res["mix"])
# ---- 6. time ------------------------------------------------------------------------------------------------------------
g = np.random.default_rng(0); net = [[g.normal(0, np.sqrt(2 / n), (n, k)), np.zeros(k)] for n, k in ((64, 64), (64, 32), (32, 10))]; n = sum(a.size for l in net for a in l); xb, yb = X[tr[:32]], Y[tr[:32]]
def tm(f, r=300): t0 = time.perf_counter(); [f() for _ in range(r)]; return (time.perf_counter() - t0) / r
H, Z, P = forward(xb, net); a, b = tm(lambda: forward(xb, net)), tm(lambda: backward(net, H, Z, P, yb)); res["time"] = {"params": n, "forward_us": 1e6 * a, "backward_us": 1e6 * b}; print(res["time"], "numerical", 2 * n * a, "s")
json.dump(res, open(os.path.join(HERE, "ch12_results.json"), "w"), indent=1)
