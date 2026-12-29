"""Chapter 23: whole graphs.  A plane truss with n joints and exactly 2n-3 bars: does it stand, or is it a mechanism?
The truth comes from the rank of the equilibrium matrix at random positions of the joints.   python3 ch23_truss.py twins | learn"""
import collections, json, math, os, sys, time
import numpy as np, torch
from torch import nn
torch.set_num_threads(int(os.environ.get("NT", 1))); HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch23_results.json")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)


def rank(n, E, P=None):
    """number of independent bars; a truss without supports is rigid if it is 2n-3"""
    P = np.random.default_rng(1).random((n, 2)) if P is None else P; R = np.zeros((len(E), 2 * n))
    for k, (i, j) in enumerate(E): d = P[i] - P[j]; R[k, 2 * i:2 * i + 2] = d; R[k, 2 * j:2 * j + 2] = -d
    return int(np.linalg.matrix_rank(R, tol=1e-9))


def colours(n, E, rounds=None):
    """the test of Weisfeiler and Leman: joints with equal colours and equally coloured neighbours stay equal"""
    N = [[] for _ in range(n)]; [(N[i].append(j), N[j].append(i)) for i, j in E]; c = [0] * n; H = [collections.Counter(c)]
    for _ in range(rounds or n): s = [(c[i], tuple(sorted(c[j] for j in N[i]))) for i in range(n)]; t = {u: k for k, u in enumerate(sorted(set(s)))}; c = [t[u] for u in s]; H.append(collections.Counter(s))
    return H


STANDS = [(0, 1), (0, 2), (0, 4), (1, 2), (1, 3), (2, 4), (3, 4), (3, 6), (3, 7), (4, 5), (5, 6), (5, 7), (6, 7)]          # two triangles, joined through the joints 3 and 4
FOLDS = [(0, 2), (0, 3), (0, 5), (2, 3), (2, 5), (3, 5), (1, 4), (1, 6), (1, 7), (4, 6), (4, 7), (6, 7), (0, 1)]           # two groups of four joints, each fully braced, joined by the bar 0-1
def twins():
    a, b = colours(8, STANDS), colours(8, FOLDS); print("the same colours in each round:", [x == y for x, y in zip(a, b)]); r = [rank(8, STANDS), rank(8, FOLDS)]; print("bars", len(STANDS), len(FOLDS), "independent", r, "needed", 2 * 8 - 3); save("twins", dict(same=a == b, rank=r))


def peel(n, E):
    """a joint with two bars can be taken away: the rest stands exactly if the whole did.  Is something left at the end?"""
    N = [set() for _ in range(n)]; [(N[i].add(j), N[j].add(i)) for i, j in E]; S = set(range(n)); go = True
    while go: v = next((v for v in S if len(N[v] & S) <= 2), None); go = v is not None; S.discard(v)
    return len(S)


def truss(g, sizes=range(8, 13)):
    """random graph with 2n-3 bars, connected, at least two bars at each joint"""
    while True:
        n = int(g.choice(sizes)); I, J = np.triu_indices(n, 1); k = g.choice(len(I), 2 * n - 3, False); E = np.c_[I[k], J[k]]; d = np.bincount(E.ravel(), minlength=n)
        if d.min() < 2: continue
        s = {0}; new = {0}
        while new: new = {int(b) for a, b in np.r_[E, E[:, ::-1]] if a in new} - s; s |= new
        if len(s) == n: return n, E


def data(count, seed, sizes=range(8, 13)):
    """as many that stand as mechanisms, for each number of joints"""
    g = np.random.default_rng(seed); D = {0: collections.defaultdict(list), 1: collections.defaultdict(list)}; want = count // (2 * len(sizes))
    while any(len(D[y][n]) < want for y in (0, 1) for n in sizes):
        n, E = truss(g, sizes); y = int(rank(n, E) == 2 * n - 3)
        if len(D[y][n]) < want: D[y][n].append((n, E, y))
    L = [t for y in (0, 1) for n in sizes for t in D[y][n]]; g.shuffle(L); return L


class Whole(nn.Module):
    """L rounds; neighbours are added (sum) or averaged (mean); then all joints are added or averaged"""
    def __init__(s, near="sum", pool="sum", d=32, L=5): super().__init__(); s.near, s.pool = near, pool; s.f = nn.ModuleList([nn.Sequential(nn.Linear(1 if l == 0 else d, d), nn.ReLU(), nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU()) for l in range(L)]); s.eps = nn.Parameter(torch.zeros(L)); s.o = nn.Sequential(nn.Linear(L * d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(s, e, b, n, B):
        h = torch.ones(n, 1); K = []; g = torch.bincount(e[1], minlength=n).float()[:, None]
        for l, f in enumerate(s.f): m = torch.zeros(n, h.shape[1]).index_add_(0, e[1], h[e[0]]); h = f((1 + s.eps[l]) * h + (m / g if s.near == "mean" else m)); z = torch.zeros(B, h.shape[1]).index_add_(0, b, h); K.append(z / torch.bincount(b)[:, None] if s.pool == "mean" else z)
        return s.o(torch.cat(K, 1))[:, 0]


def pack(L):
    e, b, o = [], [], 0
    for k, (n, E, _) in enumerate(L): e.append(np.r_[E, E[:, ::-1]] + o); b += [k] * n; o += n
    return torch.tensor(np.concatenate(e).T), torch.tensor(b), o, len(L), torch.tensor([float(t[2]) for t in L])


def learn():
    from sklearn.linear_model import LogisticRegression
    tr, va, te = data(8000, 1), data(1000, 2), data(2000, 3); hist = lambda L: np.array([np.r_[np.bincount(np.bincount(E.ravel(), minlength=n), minlength=12)[:12] / n, n / 10] for n, E, _ in L]); y = lambda L: np.array([t[2] for t in L]); f = LogisticRegression(C=10, max_iter=3000).fit(hist(tr), y(tr)); R = {"degrees": f.score(hist(te), y(te)), "sizes": [len(tr), len(va), len(te)]}; print("degrees", R["degrees"])
    R["peel"] = float(np.mean([(peel(t[0], t[1]) == 0) == (t[2] == 1) for t in te])); big = data(1000, 4, range(14, 17)); print("peel", R["peel"])
    c = lambda t: str(sorted(colours(t[0], t[1])[-1].items())); old = {c(t) for t in tr}; new = [t for t in te if c(t) not in old]; R["new"] = len(new); X, Z = pack(new), pack(big); two = pack([(8, np.array(STANDS), 1), (8, np.array(FOLDS), 0)]); R["only new"], R["large"], R["the twins"] = [], [], []; say = lambda m, p: ((m(*p[:4]) > 0) == p[4]).float().mean().item()
    for near, pool in (("sum", "sum"), ("mean", "mean")):
        Q = []
        for seed in range(3):
            torch.manual_seed(seed); m = Whole(near, pool); o = torch.optim.Adam(m.parameters(), 2e-3); T = [pack(tr[i:i + 64]) for i in range(0, len(tr), 64)]; V, W = pack(va), pack(te); best = keep = 0; t = time.time()
            for ep in range(40):
                for q in o.param_groups: q["lr"] = 2e-3 * .5 * (1 + math.cos(math.pi * ep / 40)) + 1e-5
                m.train()
                for k in torch.randperm(len(T)): p = T[k]; E = nn.functional.binary_cross_entropy_with_logits(m(*p[:4]), p[4]); o.zero_grad(); E.backward(); o.step()
                m.eval()
                with torch.no_grad(): a = ((m(*V[:4]) > 0) == V[4]).float().mean().item()
                if a >= best:
                    best = a
                    with torch.no_grad(): keep = ((m(*W[:4]) > 0) == W[4]).float().mean().item()
            if near == "sum":
                with torch.no_grad(): R["only new"].append(say(m, X)); R["large"].append(say(m, Z)); R["the twins"].append(m(*two[:4]).tolist()); print(R["only new"][-1], R["large"][-1], R["the twins"][-1])
            Q.append(keep); print(near, pool, seed, round(keep, 3), "%.0fs" % (time.time() - t), flush=True)
        R[near] = Q
    R["weights"] = sum(p.numel() for p in m.parameters()); save("truss", R)


def first():
    """the first attempt: the table of bars as one long vector into an ordinary network.  Then the same trusses with other numbers for the joints"""
    def flat(L, g=None):
        X = np.zeros((len(L), 12, 12), "f4")
        for k, (n, E, _) in enumerate(L): p = np.arange(n) if g is None else g.permutation(n); X[k, p[E[:, 0]], p[E[:, 1]]] = X[k, p[E[:, 1]], p[E[:, 0]]] = 1
        return torch.tensor(X[:, *np.triu_indices(12, 1)])
    tr, te = data(8000, 1), data(2000, 3); y = lambda L: torch.tensor([float(t[2]) for t in L]); X, Y, Z, W = flat(tr), y(tr), flat(te), y(te); R = dict(train=[], test=[], changes=[])
    for seed in range(3):
        torch.manual_seed(seed); m = nn.Sequential(nn.Linear(66, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)); o = torch.optim.Adam(m.parameters(), 1e-3); right = lambda A, b: ((m(A)[:, 0] > 0) == b).float().mean().item()
        for ep in range(40):
            for i in torch.randperm(len(X)).split(64): E = nn.functional.binary_cross_entropy_with_logits(m(X[i])[:, 0], Y[i]); o.zero_grad(); E.backward(); o.step()
        with torch.no_grad(): a = m(Z)[:, 0] > 0; g = np.random.default_rng(9); R["train"].append(right(X, Y)); R["test"].append(right(Z, W)); R["changes"].append(float(np.mean([(a != (m(flat(te, g))[:, 0] > 0)).float().mean().item() for _ in range(5)])))
        print(R["train"][-1], R["test"][-1], "answer changes with the numbering", R["changes"][-1], flush=True)
    R["weights"] = sum(p.numel() for p in m.parameters()); save("first", R)


if __name__ == "__main__": [dict(twins=twins, learn=learn, first=first)[k]() for k in sys.argv[1:]]
