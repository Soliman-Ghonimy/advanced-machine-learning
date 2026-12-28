# ===================================================================
# ch14_experiments.py -- experiments of Chapter 14 (training and regularising).
# Fashion-MNIST with few data: training images 0..1,999, validation 50,000..51,999,
# the 10,000 test images; network 784-256-256-10, Adam 0.001 falling by a cosine,
# batches of 64, 60 epochs.
#  1. learning curves without any remedy (training and validation loss and error), five seeds
#  2. remedies; their strength is chosen on the validation images (three seeds), then five new
#     seeds and the test images: early stopping, AdamW, dropout, batch and layer normalisation,
#     augmentation, all together; more data; average of five networks
#  3. test images moved by 0..4 pixels, with and without augmentation
#  4. normalisation and the learning rate; ten hidden sigmoid layers on the digits (Chapter 12)
#  5. concrete: error of ten averaged networks against the number of training mixes
# Key fixed_rate: four rows of the first run of part 2, with Adam at 0.001 without the cosine
# (delete the line with math.cos to repeat it).
# Run in the folder that holds data/ (Fashion-MNIST).  Writes ch14_results.json.
# ===================================================================
import json, math, os, sys, warnings
import numpy as np, torch
from torch import nn
from torchvision.datasets import FashionMNIST
warnings.filterwarnings("ignore"); torch.set_num_threads(1); HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch14_results.json"); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def load(train): d = FashionMNIST("data", train=train, download=True); return d.data.flatten(1) / 255., d.targets
XA, yA = load(True); Xt, yt = load(False); Xv, yv = XA[50000:52000], yA[50000:52000]; CE = nn.functional.cross_entropy
def net(seed, drop=0, norm=None):
    torch.manual_seed(seed); L = []
    for a, b in ((784, 256), (256, 256)):
        L += [nn.Linear(a, b)] + ([nn.BatchNorm1d(b)] if norm == "batch" else [nn.LayerNorm(b)] if norm == "layer" else []) + [nn.ReLU()] + ([nn.Dropout(drop)] if drop else [])
    m = nn.Sequential(*L, nn.Linear(256, 10))
    for l in m:
        if isinstance(l, nn.Linear): nn.init.kaiming_normal_(l.weight, nonlinearity="relu"); nn.init.zeros_(l.bias)
    return m
def move(X, dx, dy): Z = torch.zeros(len(X), 28, 28); I = X.view(-1, 28, 28); Z[:, max(dy, 0):28 + min(dy, 0), max(dx, 0):28 + min(dx, 0)] = I[:, max(-dy, 0):28 - max(dy, 0), max(-dx, 0):28 - max(dx, 0)]; return Z.flatten(1)
def augment(X, k):                      # a random move of up to k pixels for each batch image, mirrored half the time
    I = nn.functional.pad(X.view(-1, 28, 28), (k,) * 4); n = len(I); r, c = torch.randint(2 * k + 1, (n, 1, 1)), torch.randint(2 * k + 1, (n, 1, 1)); a = torch.arange(28); Z = I[torch.arange(n)[:, None, None], r + a[None, :, None], c + a[None, None, :]]
    f = torch.rand(n) < .5; Z[f] = Z[f].flip(2); return Z.flatten(1)
@torch.no_grad()
def ev(m, A, b): m.eval(); z = m(A); m.train(); return [float(CE(z, b)), float((z.argmax(1) != b).float().mean())]
def train(seed, n=2000, epochs=60, drop=0, norm=None, decay=0, aug=0, lr=1e-3, curve=False, stop=False, opt="adam"):
    X, y = XA[:n], yA[:n]; m = net(seed, drop, norm); o = torch.optim.AdamW(m.parameters(), lr, weight_decay=decay) if opt == "adam" else torch.optim.SGD(m.parameters(), lr); C = []; best = (9e9, None, 0)
    for e in range(epochs):
        if opt == "adam": o.param_groups[0]["lr"] = lr * .5 * (1 + math.cos(math.pi * e / epochs))
        for j in torch.randperm(n).split(64):
            if len(j) < 2: continue
            L = CE(m(augment(X[j], aug) if aug else X[j]), y[j]); o.zero_grad(); L.backward(); o.step()
        if not math.isfinite(L.item()): return m, C, None
        if curve or stop:
            v = ev(m, Xv, yv); C.append(ev(m, X, y) + v)
            if v[0] < best[0]: best = (v[0], {k: q.clone() for k, q in m.state_dict().items()}, e + 1)
    if stop: m.load_state_dict(best[1])
    return m, C, best[2]
def run(a):
    torch.set_num_threads(1); k, s, kw = a; m, C, b = train(s, **kw)
    with torch.no_grad(): m.eval(); P = torch.softmax(m(Xt), 1).numpy()
    sh = [ev(m, move(Xt, d, 0), yt)[1] for d in range(5)] if k in ("nothing", "augmentation") else None
    return dict(k=k, s=s, tr=ev(m, XA[:kw.get("n", 2000)], yA[:kw.get("n", 2000)]), va=ev(m, Xv, yv), te=ev(m, Xt, yt), C=C, b=b, P=P, sh=sh)
digit = None
def deep(a):                            # digits, ten hidden sigmoid layers, SGD 0.1, 60 epochs
    from sklearn.datasets import load_digits
    torch.set_num_threads(1); norm, s = a; X, y = load_digits(return_X_y=True); p = np.random.default_rng(0).permutation(len(y)); X, y = torch.tensor(X / 16, dtype=torch.float32), torch.tensor(y); tr, te = p[:1198], p[1198:]; torch.manual_seed(s); L = []
    for _ in range(10): L += [nn.Linear(64, 64)] + ([nn.BatchNorm1d(64)] if norm == "batch" else [nn.LayerNorm(64)] if norm == "layer" else []) + [nn.Sigmoid()]
    m = nn.Sequential(*L, nn.Linear(64, 10))
    for l in m:
        if isinstance(l, nn.Linear): nn.init.normal_(l.weight, 0, 64 ** -.5); nn.init.zeros_(l.bias)
    o = torch.optim.SGD(m.parameters(), .1)
    for _ in range(60):
        for j in torch.randperm(len(tr)).split(32): L = CE(m(X[tr][j]), y[tr][j]); o.zero_grad(); L.backward(); o.step()
    return [str(norm), ev(m, X[te], y[te])[1]]
def rate(a): torch.set_num_threads(1); norm, lr, s = a; m, _, b = train(s, epochs=20, norm=norm, lr=lr, opt="sgd"); return [str(norm), lr, None if b is None else ev(m, Xv, yv)[1]]
def mixes(a):
    from sklearn.neural_network import MLPRegressor
    M, s = a; D = np.loadtxt(os.path.join(HERE, "..", "data", "concrete.csv"), delimiter=",", skiprows=1); F, y = D[:, :8].copy(), D[:, 8]; F[:, 7] = np.log(F[:, 7]); mix = np.unique(D[:, :7], axis=0, return_inverse=True)[1].ravel(); p = np.random.default_rng(s).permutation(427); te = np.isin(mix, p[:107]); tr = np.isin(mix, p[107:107 + M]); m, d = F[tr].mean(0), F[tr].std(0) + 1e-9; u, v = y[tr].mean(), y[tr].std()
    N = [MLPRegressor(hidden_layer_sizes=(64, 64), alpha=.1, learning_rate_init=.003, max_iter=max(200, int(200 * 320 / M)), random_state=k).fit((F[tr] - m) / d, (y[tr] - u) / v) for k in range(5)]
    r = lambda q: float(np.sqrt(np.mean((np.mean([u + v * n.predict((F[q] - m) / d) for n in N], 0) - y[q]) ** 2))); return [M, int(tr.sum()), r(tr), r(te)]
if __name__ == "__main__":
    from multiprocessing import Pool
    P = Pool(2); todo = sys.argv[1:] or ["2", "4", "5"]; avg = lambda R, f: np.mean([f(r) for r in R], 0).tolist()
    if "2" in todo:
        grid = {"decay": [dict(decay=d) for d in (.01, .1, 1, 3, 10)], "dropout": [dict(drop=d) for d in (.2, .35, .5, .7)], "augmentation": [dict(aug=k) for k in (1, 2, 3)]}; choice = {}
        for k, G in grid.items():
            R = P.map(run, [(k, 10 + s, g) for g in G for s in range(3)], chunksize=1); E = [avg(R[3 * i:3 * i + 3], lambda r: r["va"]) for i in range(len(G))]; choice[k] = G[int(np.argmin([e[1] for e in E]))]; print(k, [(list(g.values())[0], np.round(e, 4).tolist()) for g, e in zip(G, E)], flush=True); res.setdefault("grid", {})[k] = [[list(g.values())[0]] + e for g, e in zip(G, E)]
        J = {"nothing": dict(curve=True), "early stopping": dict(stop=True), "weight decay": choice["decay"], "dropout": choice["dropout"], "batch norm.": dict(norm="batch"), "layer norm.": dict(norm="layer"), "augmentation": choice["augmentation"], "dropout and augmentation": dict(epochs=180, **choice["dropout"], **choice["augmentation"]), "augmentation, 180 epochs": dict(epochs=180, **choice["augmentation"]), "4,000 images": dict(n=4000, epochs=30), "8,000 images": dict(n=8000, epochs=15), "16,000 images": dict(n=16000, epochs=8)}; res["choice"] = choice; res["table"] = {}
        R = P.map(run, [(k, 100 + s, kw) for k, kw in J.items() for s in range(5)], chunksize=1); ty = yt.numpy()
        for k in J:
            Q = [r for r in R if r["k"] == k]; a = np.mean([r["P"] for r in Q], 0); res["table"][k] = {"train": avg(Q, lambda r: r["tr"]), "val": avg(Q, lambda r: r["va"]), "test": avg(Q, lambda r: r["te"]), "range": [min(r["te"][1] for r in Q), max(r["te"][1] for r in Q)], "average": float((a.argmax(1) != ty).mean()), "epochs": [r["b"] for r in Q]}
            if k in ("nothing", "early stopping"): res["table"][k]["curve"] = avg(Q, lambda r: r["C"])
            if Q[0]["sh"]: res["table"][k]["shift"] = avg(Q, lambda r: r["sh"])
            print("%-26s" % k, {q: np.round(v, 4).tolist() for q, v in res["table"][k].items() if q != "curve"}, flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    if "4" in todo:
        R = P.map(deep, [(n, s) for n in (None, "batch", "layer") for s in range(3)], chunksize=1); res["deep"] = {n: float(np.mean([r[1] for r in R if r[0] == n])) for n in ("None", "batch", "layer")}; print(res["deep"])
        E = [.001, .003, .01, .03, .1, .3, 1., 3.]; R = P.map(rate, [(n, e, s) for n in (None, "batch", "layer") for e in E for s in range(3)], chunksize=1); res["rate"] = {n: {"%g" % e: (lambda v: None if any(q is None for q in v) else float(np.mean(v)))([r[2] for r in R if r[0] == n and r[1] == e]) for e in E} for n in ("None", "batch", "layer")}; print(res["rate"]); json.dump(res, open(OUT, "w"), indent=1)
    if "5" in todo:
        S = (20, 40, 80, 160, 320); R = P.map(mixes, [(M, s) for M in S for s in range(40)], chunksize=2); res["mixes"] = {str(M): avg([r for r in R if r[0] == M], lambda r: r[1:]) for M in S}; print(res["mixes"])
    json.dump(res, open(OUT, "w"), indent=1)
