"""Chapter 23: 2,708 papers, 5,278 pairs that cite each other, seven subjects, 20 labelled papers of each subject.
Data: Cora in the text form of github.com/tkipf/pygcn (data/cora).     python3 ch23_cora.py FOLDER table | depth | smooth | why"""
import json, math, os, sys, time
import numpy as np, torch
from torch import nn
torch.set_num_threads(int(os.environ.get("NT", 1))); F = nn.functional
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch23_results.json")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)


def read(folder):
    R = [l.split() for l in open(os.path.join(folder, "cora.content"))]; no = {r[0]: i for i, r in enumerate(R)}; X = torch.tensor(np.array([r[1:-1] for r in R], "f4")); names = sorted({r[-1] for r in R}); y = torch.tensor([names.index(r[-1]) for r in R])
    E = {tuple(sorted((no[a], no[b]))) for a, b in (l.split() for l in open(os.path.join(folder, "cora.cites"))) if a in no and b in no and a != b}; i = torch.tensor(sorted(E)).T
    return X / X.sum(1, keepdim=True).clamp(min=1), y, torch.cat([i, i.flip(0)], 1), names                             # each pair in both directions


def spread(e, n, w): return lambda H: torch.zeros(n, H.shape[1]).index_add_(0, e[1], w[:, None] * H[e[0]])      # sum over the neighbours: message from e[0] to e[1]


class Net(nn.Module):
    """kind: mlp, gcn, sage, gat"""
    def __init__(s, kind, e, n, d, k, h=16, layers=2, skip=False, heads=8):
        super().__init__(); s.kind, s.skip = kind, skip; own = torch.arange(n); s.e = torch.cat([e, own.expand(2, -1)], 1); g = torch.bincount(s.e[1], minlength=n).float(); s.gcn = spread(s.e, n, (g[s.e[0]] * g[s.e[1]]) ** -.5); s.mean = spread(e, n, 1 / torch.bincount(e[1], minlength=n).clamp(min=1).float()[e[1]]); s.n = n
        if kind == "gat": s.heads = heads; h = 8 * heads; s.W = nn.ModuleList([nn.Linear(d, h, bias=False), nn.Linear(h, k, bias=False)]); s.a = nn.ParameterList([nn.Parameter(torch.randn(2, heads, 8) * .1), nn.Parameter(torch.randn(2, 1, k) * .1)])
        else: D = [d] + [h] * (layers - 1) + [k]; s.W = nn.ModuleList([nn.Linear(a, b) for a, b in zip(D, D[1:])]); s.V = nn.ModuleList([nn.Linear(a, b, bias=False) for a, b in zip(D, D[1:])]) if kind == "sage" else None
        for l in s.W: nn.init.xavier_uniform_(l.weight)
    def attend(s, H, l):
        m, h = s.a[l].shape[1:]; Z = s.W[l](H).view(s.n, m, h); i, j = s.e[1], s.e[0]; c = F.leaky_relu((Z[i] * s.a[l][0]).sum(2) + (Z[j] * s.a[l][1]).sum(2), .2); c = (c - c.max()).exp(); t = torch.zeros(s.n, m).index_add_(0, i, c); w = F.dropout(c / t[i], .6, s.training); return torch.zeros(s.n, m, h).index_add_(0, i, w[:, :, None] * Z[j]).flatten(1)
    def forward(s, H, keep=False):
        L = len(s.W); p = .6 if s.kind == "gat" else .5; K = []
        for l in range(L):
            H = F.dropout(H, p, s.training)
            if s.kind == "gat": G = s.attend(H, l)
            elif s.kind == "sage": G = s.W[l](H) + s.V[l](s.mean(H))
            else: G = s.W[l](H); G = s.gcn(G) if s.kind == "gcn" else G
            if l < L - 1: G = F.elu(G) if s.kind == "gat" else F.relu(G); H = G + H if s.skip and l > 0 else G; K.append(H)
        return (G, K) if keep else G


def split(y, seed):
    g = np.random.default_rng(seed); p = g.permutation(len(y)); tr = np.concatenate([[i for i in p if y[i] == k][:20] for k in range(7)]); r = np.setdiff1d(p, tr, True); return torch.tensor(tr), torch.tensor(r[:500]), torch.tensor(r[500:1500])


def learn(kind, D, seed, **a):
    X, y, e, _ = D; tr, va, te = split(y, seed); torch.manual_seed(seed); m = Net(kind, e, len(X), X.shape[1], 7, **a); o = torch.optim.Adam(m.parameters(), .005 if kind == "gat" else .01, weight_decay=5e-4); best, keep = 0, 0
    for i in range(300 if kind == "gat" else 200):
        m.train(); E = F.cross_entropy(m(X)[tr], y[tr]); o.zero_grad(); E.backward(); o.step(); m.eval()
        with torch.no_grad(): z = m(X).argmax(1) == y; v = z[va].float().mean().item()
        if v >= best: best = v; keep = z[te].float().mean().item()
    return keep, m


def pass_on(D, seed, steps=50):
    """no features and no weights: the labels flow along the edges; labelled papers keep theirs"""
    X, y, e, _ = D; tr, va, te = split(y, seed); n = len(y); f = spread(e, n, 1 / torch.bincount(e[1], minlength=n).clamp(min=1).float()[e[1]]); Y = torch.zeros(n, 7); Y[tr, y[tr]] = 1; Z = Y.clone()
    for _ in range(steps): Z = f(Z); Z[tr] = Y[tr]
    return (Z.argmax(1) == y)[te].float().mean().item()


def table(D):
    R = {k: [] for k in ("mlp", "labels", "gcn", "sage", "gat")}; t = time.time()
    for s in range(10):
        for k in R: R[k].append(pass_on(D, s) if k == "labels" else learn(k, D, s)[0])
        print(s, {k: round(v[-1], 3) for k, v in R.items()}, "%.0fs" % (time.time() - t), flush=True)
    X, y, e, _ = D; R["weights"] = {k: sum(p.numel() for p in Net(k, e, len(X), X.shape[1], 7).parameters()) for k in ("mlp", "gcn", "sage", "gat")}; g = torch.bincount(e[1]); R["graph"] = dict(nodes=len(y), edges=e.shape[1] // 2, words=X.shape[1], same=(y[e[0]] == y[e[1]]).float().mean().item(), chance=(torch.bincount(y).float() / len(y)).pow(2).sum().item(), degree=[g.float().mean().item(), g.max().item()], largest=(torch.bincount(y).max() / len(y)).item())
    save("cora", R); print({k: (round(np.mean(v), 3), round(np.std(v), 3)) for k, v in R.items() if isinstance(v, list)}, R["weights"], R["graph"])


def depth(D):
    R = {}
    for L in (1, 2, 4, 8, 16, 32):
        for skip in (False, True):
            if skip and L < 4: continue
            q = [learn("gcn", D, s, layers=L, skip=skip)[0] for s in range(5)]; R["%d%s" % (L, " skip" if skip else "")] = q; print(L, skip, np.round(np.mean(q), 3), np.round(q, 3), flush=True)
    save("depth", R)


def smooth(D):
    """no learning: the same matrix again and again; how alike do two papers become?"""
    X, y, e, _ = D; m = Net("gcn", e, len(X), 7, 7); g = np.random.default_rng(0); a, b = torch.tensor(g.integers(0, len(X), (2, 20000))); H = X.clone(); R = {}
    for t in range(0, 1025):
        if t in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024): c = F.cosine_similarity(H[a], H[b]); R[t] = [c.mean().item(), c[y[a] == y[b]].mean().item(), c[y[a] != y[b]].mean().item()]; print(t, np.round(R[t], 3), flush=True)
        H = m.gcn(H)
    save("smooth", R)


def why(D):
    """does the deep network fail to learn, or fail to generalise?  gradient of the first layer at the start, and result on the 140 training papers at the end"""
    X, y, e, _ = D; R = {}
    for L, skip in ((2, False), (8, False), (8, True)):
        G, T = [], []
        for s in range(5):
            tr = split(y, s)[0]; torch.manual_seed(s); m = Net("gcn", e, len(X), X.shape[1], 7, layers=L, skip=skip).eval(); F.cross_entropy(m(X)[tr], y[tr]).backward(); G.append(m.W[0].weight.grad.norm().item()); m = learn("gcn", D, s, layers=L, skip=skip)[1].eval()
            with torch.no_grad(): T.append((m(X)[tr].argmax(1) == y[tr]).float().mean().item())
        R["%d%s" % (L, " skip" if skip else "")] = dict(first=G, train=T); print(L, skip, np.mean(G), np.mean(T), flush=True)
    save("why", R)


if __name__ == "__main__": D = read(sys.argv[1]); [dict(table=table, depth=depth, smooth=smooth, why=why)[k](D) for k in sys.argv[2:]]
