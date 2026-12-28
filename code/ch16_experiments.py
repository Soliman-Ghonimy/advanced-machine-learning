# ===================================================================
# ch16_experiments.py -- experiments of Chapter 16 (Modern CNNs and Transfer Learning).
#   part 1  depth: plain and residual networks with 8, 20 and 44 layers
#   part 2  transfer: learn six kinds of clothes, then four others from few images
# Run in the folder that holds data/ (Fashion-MNIST).  Results: ch16_results.json
# ===================================================================
import json, math, os, sys, time
import torch
from torch import nn
from torchvision.datasets import FashionMNIST
torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch16_results.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(k, v): res[k] = v; json.dump(res, open(OUT, "w"), indent=1)


class Block(nn.Module):
    """Two 3 x 3 convolutions; the residual form adds the input to the result."""
    def __init__(s, a, b, stride, residual):
        super().__init__(); s.residual = residual
        s.f = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        s.short = nn.Identity() if a == b else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(s, x): return torch.relu(s.f(x) + s.short(x) if s.residual else s.f(x))


def network(n, residual, classes=10):
    """6 n + 2 layers with weights: three stages with 16, 32 and 64 channels."""
    L = [nn.Conv2d(1, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]; a = 16
    for b in (16, 32, 64):
        for k in range(n): L.append(Block(a, b, 2 if a != b else 1, residual)); a = b
    return nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, classes))


def test(m, X, y):
    m.eval()
    with torch.no_grad(): z = torch.cat([m(X[i:i + 500]) for i in range(0, len(X), 500)])
    m.train(); return [nn.functional.cross_entropy(z, y).item(), (z.argmax(1) != y).float().mean().item()]


def fit(m, X, y, epochs, lr=.1, seed=0, every=None):
    o = torch.optim.SGD(m.parameters(), lr, momentum=.9, weight_decay=1e-4); T = epochs * math.ceil(len(X) / 128); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, T); C = []
    for e in range(epochs):
        tot = 0
        for j in torch.randperm(len(X)).split(128):
            E = nn.functional.cross_entropy(m(X[j]), y[j]); o.zero_grad(); E.backward(); o.step(); s.step(); tot += E.item() * len(j)
        C.append(tot / len(X))
        if every: every(e, C[-1])
    return C


if __name__ == "__main__":
    d = FashionMNIST("data", train=True, download=True); X = (d.data[:, None] / 255. - .286) / .353; y = d.targets; d = FashionMNIST("data", train=False); Xt = (d.data[:, None] / 255. - .286) / .353; yt = d.targets
    if "1" in sys.argv[1:]:
        D = {}
        for seed in range(3):
            for n in (1, 3, 7):
                for r in (False, True):
                    torch.manual_seed(seed); m = network(n, r); t = time.time(); C = fit(m, X[:10000], y[:10000], 8); k = "%s %d" % ("residual" if r else "plain", 6 * n + 2)
                    q = D.setdefault(k, {"curve": [], "train": [], "test": [], "par": sum(p.numel() for p in m.parameters())}); q["curve"].append(C); q["train"].append(test(m, X[:10000], y[:10000])); q["test"].append(test(m, Xt, yt)); print(seed, k, "%.0fs" % (time.time() - t), [round(c, 3) for c in C], q["train"][-1], q["test"][-1], flush=True); save("depth", D)
    if "2" in sys.argv[1:]:
        old, new = [1, 3, 5, 7, 8, 9], [0, 2, 4, 6]; D = {}         # new: T-shirt, pullover, coat, shirt
        pick = lambda y, L: torch.isin(y, torch.tensor(L)); lab = lambda y, L: torch.searchsorted(torch.tensor(L), y); xt, zt = Xt[pick(yt, new)], lab(yt[pick(yt, new)], new); xs, zs = X[pick(y, old)][:12000], lab(y[pick(y, old)][:12000], old); xn, zn = X[pick(y, new)], lab(y[pick(y, new)], new)
        for seed in range(5):
            torch.manual_seed(seed); base = network(3, True, 6); C = fit(base, xs, zs, 8); w = {k: v.clone() for k, v in base.state_dict().items()}; print(seed, "source", round(C[-1], 3), flush=True); g = torch.Generator().manual_seed(seed); p = torch.randperm(len(xn), generator=g)
            for n in (5, 20, 100, 500):                              # images of each new kind
                j = torch.cat([p[zn[p] == k][:n] for k in range(4)]); E = max(8, min(60, 6000 // (4 * n)))
                for way in ("scratch", "frozen", "fine"):
                    torch.manual_seed(100 + seed); m = network(3, True, 4)
                    if way != "scratch": m.load_state_dict({k: v for k, v in w.items() if not k.startswith("%d." % (len(m) - 1))}, strict=False)
                    if way == "frozen":                               # train the last layer only, on fixed features
                        m.eval(); f = m[:-1]
                        with torch.no_grad(): A = f(xn[j]); B = torch.cat([f(xt[i:i + 500]) for i in range(0, len(xt), 500)])
                        h = nn.Linear(64, 4); o = torch.optim.LBFGS(h.parameters(), max_iter=300)
                        def loss(): o.zero_grad(); L = nn.functional.cross_entropy(h(A), zn[j]) + 1e-3 * (h.weight ** 2).sum(); L.backward(); return L
                        o.step(loss); e = (h(B).argmax(1) != zt).float().mean().item()
                    else:
                        fit(m, xn[j], zn[j], E, .1 if way == "scratch" else .01); e = test(m, xt, zt)[1]
                    D.setdefault(way, {}).setdefault(str(n), []).append(e)
                print(seed, n, {k: round(D[k][str(n)][-1], 4) for k in D}, flush=True); save("transfer", D)
