# ===================================================================
# ch13_experiments.py -- experiments of Chapter 13 (optimisation).
# Fashion-MNIST: training images 0..19,999, validation 50,000..54,999, the 10,000 test images;
# network 784-128-64-10 with ReLU, start of He, batches of 64, 10 epochs unless stated.
#  1. six optimisers, nine learning rates, three seeds: training loss and validation error
#  2. each optimiser with its best learning rate (validation), five new seeds: test error
#  3. batch size 1 ... 20,000 with the same learning rate, one pass and ten passes
#  4. schedules for momentum: constant, two drops, cosine, cosine with warm-up; 20 epochs
#  5. learning-rate range test
#  6. site layout: 20 facilities, annealing against descent from many starts, 20,000 evaluations
#  7. variance of a mini-batch gradient
# Run in the folder that holds data/ (Fashion-MNIST).  Writes ch13_results.json.
# ===================================================================
import itertools, json, math, os, sys, time
import numpy as np, torch
from torch import nn
from torchvision.datasets import FashionMNIST
torch.set_num_threads(1); HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch13_results.json"); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def load(train): d = FashionMNIST("data", train=train, download=True); return d.data.flatten(1) / 255., d.targets
X, y = load(True); Xt, yt = load(False); Xv, yv = X[50000:55000], y[50000:55000]; X, y = X[:20000], y[:20000]; CE = nn.functional.cross_entropy
def net(seed):
    torch.manual_seed(seed); m = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    for l in m:
        if isinstance(l, nn.Linear): nn.init.kaiming_normal_(l.weight, nonlinearity="relu"); nn.init.zeros_(l.bias)
    return m
O = torch.optim; OPT = {"sgd": lambda p, e: O.SGD(p, e), "momentum": lambda p, e: O.SGD(p, e, momentum=.9), "nesterov": lambda p, e: O.SGD(p, e, momentum=.9, nesterov=True), "adagrad": lambda p, e: O.Adagrad(p, e), "rmsprop": lambda p, e: O.RMSprop(p, e, alpha=.9), "adam": lambda p, e: O.Adam(p, e)}
@torch.no_grad()
def ev(m, A, b): z = m(A); return float(CE(z, b)), float((z.argmax(1) != b).float().mean())
def train(name, eta, seed, epochs=10, B=64, lr=None, curve=False):
    m = net(seed); o = OPT[name](m.parameters(), eta); T = epochs * math.ceil(len(X) / B); t = 0; C = []
    for _ in range(epochs):
        for j in torch.randperm(len(X)).split(B):
            if lr: o.param_groups[0]["lr"] = eta * lr(t, T)
            L = CE(m(X[j]), y[j]); o.zero_grad(); L.backward(); o.step(); t += 1
        if not math.isfinite(L.item()): return m, None
        if curve: C.append(ev(m, X, y)[0])
    return m, C
G = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, .1, .3, 1.]
def cell(a):
    n, e, s = a; torch.set_num_threads(1); m, C = train(n, e, s); return [n, e, s] + ([None, None] if C is None else [ev(m, X, y)[0], ev(m, Xv, yv)[1]])
def best(a): n, e, s = a; torch.set_num_threads(1); m, C = train(n, e, s, curve=True); return [n, C, ev(m, Xt, yt)[1]]
sch = {"constant": lambda t, T: 1., "drops": lambda t, T: 1. if t < T / 2 else (.1 if t < 3 * T / 4 else .01), "cosine": lambda t, T: .5 * (1 + math.cos(math.pi * t / T)), "warm-up and cosine": lambda t, T: min(1, (t + 1) / (.05 * T)) * .5 * (1 + math.cos(math.pi * t / T))}
def sched(a): k, e, s = a; torch.set_num_threads(1); m, C = train("momentum", e, s, epochs=20, lr=sch[k], curve=True); return [k, e, s, C, ev(m, Xv, yv)[1] if C is not None else None, ev(m, Xt, yt)[1] if C is not None else None]
def batch(a):
    B, s = a; torch.set_num_threads(1); m = net(s); o = O.SGD(m.parameters(), .05); C = []; t0 = time.time()
    for _ in range(10 if B > 1 else 2):
        for j in torch.randperm(len(X)).split(B): L = CE(m(X[j]), y[j]); o.zero_grad(); L.backward(); o.step()
        C.append(ev(m, X, y)[0])
    return [B, C, time.time() - t0]
if __name__ == "__main__":
    from multiprocessing import Pool
    todo = sys.argv[1:] or ["1", "3", "4", "5", "6", "7"]; P = Pool(2)
    if "1" in todo:
        R = P.map(cell, [(n, e, s) for n in OPT for e in G for s in range(3)], chunksize=1); g = {}
        for n in OPT: g[n] = {"%g" % e: [None if any(r[k] is None for r in R if r[0] == n and r[1] == e) else float(np.mean([r[k] for r in R if r[0] == n and r[1] == e])) for k in (3, 4)] for e in G}
        res["grid"] = g; b = {n: min((v[1], float(k)) for k, v in g[n].items() if v[1] is not None)[1] for n in g}; res["best"] = {"eta": b}
        R = P.map(best, [(n, b[n], 100 + s) for n in OPT for s in range(5)], chunksize=1); res["best"]["curve"] = {n: np.mean([r[1] for r in R if r[0] == n], 0).tolist() for n in OPT}; res["best"]["test"] = {n: [r[2] for r in R if r[0] == n] for n in OPT}
        for n in OPT: print(n, b[n], {k: None if v[0] is None else (round(v[0], 3), round(v[1], 4)) for k, v in g[n].items()}, "loss", np.round(res["best"]["curve"][n], 3)[[0, 4, 9]], "test", round(np.mean(res["best"]["test"][n]), 4), np.round([min(res["best"]["test"][n]), max(res["best"]["test"][n])], 4), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    if "3" in todo:
        R = P.map(batch, [(B, s) for B in (1, 8, 64, 512, 4096, 20000) for s in range(3)], chunksize=1); res["batch"] = {str(B): {"loss": np.mean([r[1] for r in R if r[0] == B], 0).tolist(), "time": float(np.mean([r[2] / len(r[1]) for r in R if r[0] == B]))} for B in (1, 8, 64, 512, 4096, 20000)}
        for B, v in res["batch"].items(): print("batch", B, np.round(v["loss"], 3), round(v["time"], 2), "s per epoch", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    if "4" in todo:
        R = P.map(sched, [(k, e, s) for k in sch for e in (.01, .03, .1) for s in range(5)], chunksize=1); res["schedule"] = {}
        for k in sch:
            for e in (.01, .03, .1): Q = [r for r in R if r[0] == k and r[1] == e]; res["schedule"]["%s %g" % (k, e)] = {"curve": np.mean([r[3] for r in Q], 0).tolist(), "val": float(np.mean([r[4] for r in Q])), "test": float(np.mean([r[5] for r in Q])), "tests": [r[5] for r in Q]}; print(k, e, round(res["schedule"]["%s %g" % (k, e)]["curve"][-1], 4), round(res["schedule"]["%s %g" % (k, e)]["val"], 4), round(res["schedule"]["%s %g" % (k, e)]["test"], 4), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    if "5" in todo:
        L = []
        for s in range(5):
            m = net(s); o = O.SGD(m.parameters(), 1e-4, momentum=.9); l = []
            for t in range(300): o.param_groups[0]["lr"] = 1e-4 * 1e4 ** (t / 299); j = torch.randint(len(X), (64,)); q = CE(m(X[j]), y[j]); l.append(min(float(q), 20.) if math.isfinite(float(q)) else 20.); o.zero_grad(); q.backward(); o.step()
            L.append(l)
        a = np.mean(L, 0); w = np.convolve(a, np.ones(9) / 9, "same"); res["range"] = {"eta": [1e-4 * 1e4 ** (t / 299) for t in range(300)], "loss": a.tolist()}; print("range", [("%.1e" % res["range"]["eta"][t], round(w[t], 2)) for t in range(10, 290, 20)])
    if "6" in todo:
        g = np.random.default_rng(5); xy = np.array([(20 * (k % 5), 20 * (k // 5)) for k in range(20)]); Dm = np.abs(xy[:, None] - xy[None]).sum(2).astype(float); F = np.triu(g.integers(1, 21, (20, 20)) * (g.random((20, 20)) < .35), 1).astype(float); F = F + F.T; iu = np.triu_indices(20, 1)
        cost = lambda p: float((F * Dm[np.ix_(p, p)]).sum() / 2)
        def delta(p, i, j): d = (F[i] - F[j]) * (Dm[p[j], p] - Dm[p[i], p]); return float(d.sum() - d[i] - d[j])
        def alld(p): M = Dm[np.ix_(p, p)]; A = F @ M; q = np.diag(A); return (A + A.T - q[:, None] - q[None, :] + 2 * F * M)[iu]            # all 190 exchanges at once
        def restarts(r, n):
            b = 1e9; e = 0; starts = 0
            while e < n:
                p = r.permutation(20); c = cost(p); starts += 1
                while True:
                    d = alld(p); e += 190; k = int(d.argmin())
                    if d[k] >= -1e-9: break
                    i, j = iu[0][k], iu[1][k]; p[i], p[j] = p[j], p[i]; c += d[k]
                b = min(b, c)
            return b, starts
        def anneal(r, T0, T1, n):
            p = r.permutation(20); c = b = cost(p); q = (T1 / T0) ** (1 / (n - 1)); T = T0; I = r.integers(20, size=n); J = (I + r.integers(1, 20, size=n)) % 20; U = r.random(n)
            for t in range(n):
                d = delta(p, I[t], J[t])
                if d <= 0 or U[t] < math.exp(-d / T): p[I[t]], p[J[t]] = p[J[t]], p[I[t]]; c += d; b = min(b, c)
                T *= q
            return b
        r = np.random.default_rng(0); p = r.permutation(20); assert abs(alld(p)[7] - delta(p, iu[0][7], iu[1][7])) < 1e-9
        A = [restarts(r, 20000) for _ in range(200)]; H = np.array([a[0] for a in A]); W = [cost(r.permutation(20)) for _ in range(2000)]; Q = {(a, b): [anneal(r, a, b, 20000) for _ in range(100)] for a in (1000, 500, 250) for b in (20, 50, 100)}; opt = min([anneal(r, 500, 100, 200000) for _ in range(40)] + [min(v) for v in Q.values()] + [H.min()])
        f = lambda v: [float(np.mean(v)), float(min(v)), float(max(v)), float(np.mean(np.abs(np.array(v) - opt) < .5))]; res["layout"] = {"best": opt, "random": float(np.mean(W)), "restarts": f(H) + [float(np.mean([a[1] for a in A]))], "anneal": {"%d %d" % k: f(v) for k, v in Q.items()}}; print(res["layout"])
    if "7" in todo:
        m = net(0); W = m[2].weight; g = []
        for i in range(4000): m.zero_grad(); CE(m(X[i:i + 1]), y[i:i + 1]).backward(); g.append(W.grad.flatten().clone())
        g = torch.stack(g); mu = g.mean(0); s2 = float(((g - mu) ** 2).sum(1).mean()); V = {}
        for B in (1, 4, 16, 64, 256): r = torch.stack([g[torch.randint(4000, (B,))].mean(0) for _ in range(1000)]); V[B] = float(((r - mu) ** 2).sum(1).mean())
        res["variance"] = {"norm2": float((mu ** 2).sum()), "one": s2, "B": V}; print("variance", res["variance"])
    json.dump(res, open(OUT, "w"), indent=1)
