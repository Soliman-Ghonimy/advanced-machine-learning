"""Builds the notebook of Chapter 23.  Run: python3 tools/make_ch23.py ; jupyter nbconvert --execute --inplace notebooks/ch23_*.ipynb"""
from lab import M, C, code, head, write
T = "Graph Neural Networks"
cells = [
head(23, T, "All parts take about one minute. Data: the water network Net3, an example that comes with EPANET (US Environmental Protection Agency), with heads computed by EPANET; and the network of the book that was trained on 3,000 invented towns. No library for graphs is needed."),
C("""import collections, math, os, shutil, time, urllib.request
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
np.set_printoptions(precision=4, suppress=True); torch.set_num_threads(1)
URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/"
for f in ("net3.npz", "water_fill0.pt"):
    if not os.path.exists(f):
        if os.path.exists("../data/" + f): shutil.copy("../data/" + f, f)
        else: urllib.request.urlretrieve(URL + f, f)"""),
M("""## 1. Four nodes and two trusses (Sections 23.2 to 23.5)
The program of the book. Compute the first line by hand before you run it."""),
C(code("ch23_messages.py")),
M("""## 2. Two villages (Section 23.4)
Two groups of 30 people. Inside a group two people know each other with probability 0.2, between the groups with 0.02. Each person starts with a
random number, a little higher on average in the second village. After how many rounds of averaging can you separate the villages best?
And what is left after 1,000 rounds?"""),
C("""g = np.random.default_rng(3); n = 60; y = np.arange(n) >= 30
U = np.triu(g.random((n, n)) < np.where(y[:, None] == y, .2, .02), 1); A = (U + U.T).astype(float)
G = gcn(A); start = g.normal(size=n) + 0.8 * y; d = A.sum(1) + 1
lam = np.linalg.eigvalsh(G); print("largest eigenvalues", lam[::-1][:3], "  smallest", lam[0])
fig, ax = plt.subplots(1, 5, figsize=(13, 2.6))
for a, t in zip(ax, (0, 1, 4, 32, 1000)):
    x = np.linalg.matrix_power(G, t) @ start / np.sqrt(d); cut = np.sort(x); right = max(((x > c) == y).mean() for c in cut)
    print("%4d rounds: best border separates %3.0f %%, spread of the numbers %.4f" % (t, 100 * right, x.std())); a.scatter(range(n), x, c=np.where(y, "C1", "C0"), s=12); a.set_title("%d rounds" % t)
plt.tight_layout(); plt.show()"""),
M("""We divided by the square root of the degree, because Theorem 23.5 says that this factor is all that is left. The border is chosen with the
answers in hand, so these numbers are only good for comparing rounds. Look at the last picture: is the difference between the villages really zero?
What decides how long it lasts?"""),
M("""## 3. The truth about a truss (Section 23.5)
Each bar gives one equation. Choose random places for the joints and count the independent equations. A truss without supports is rigid if there are 2n - 3."""),
C("""def rank(n, E):
    P = np.random.default_rng(1).random((n, 2)); R = np.zeros((len(E), 2 * n))
    for k, (i, j) in enumerate(E): R[k, 2 * i:2 * i + 2] = P[i] - P[j]; R[k, 2 * j:2 * j + 2] = P[j] - P[i]
    return int(np.linalg.matrix_rank(R, tol=1e-9))
def triangles(n, E): B = np.zeros((n, n), int); [B.__setitem__((i, j), 1) or B.__setitem__((j, i), 1) for i, j in E]; return np.diag(np.linalg.matrix_power(B, 3)) // 2
for name, E in (("stands", stands), ("folds", folds)): print("%-7s bars %d, independent %d, needed %d; triangles at each joint %s" % (name, len(E), rank(8, E), 13, sorted(triangles(8, E).tolist())))"""),
M("""The number of triangles at each joint is different. So one more number at the start would tell these two apart. But there are other pairs that need more."""),
M("""## 4. Learn it: a matrix or messages? (Table 23.2)
2,000 random trusses for training in place of 8,000, and 1,000 for the test. The first network reads the matrix as a vector. The second one passes messages
with sums. What do you expect if we give the joints other numbers?"""),
C("""def truss(g, sizes=range(8, 13)):
    while True:
        n = int(g.choice(sizes)); I, J = np.triu_indices(n, 1); k = g.choice(len(I), 2 * n - 3, False); E = np.c_[I[k], J[k]]
        if np.bincount(E.ravel(), minlength=n).min() < 2: continue
        s = {0}; new = {0}
        while new: new = {int(b) for a, b in np.r_[E, E[:, ::-1]] if a in new} - s; s |= new
        if len(s) == n: return n, E
def data(count, seed, sizes=range(8, 13)):
    g = np.random.default_rng(seed); D = {}; want = count // (2 * len(sizes))
    while len(D) < 2 * len(sizes) or min(map(len, D.values())) < want:
        n, E = truss(g, sizes); y = int(rank(n, E) == 2 * n - 3); L = D.setdefault((n, y), [])
        if len(L) < want: L.append((n, E, y))
    L = [t for l in D.values() for t in l]; g.shuffle(L); return L
t = time.time(); tr, te = data(2000, 1), data(1000, 3); print("%d + %d trusses, %.0f seconds" % (len(tr), len(te), time.time() - t))
Y, Z = (torch.tensor([float(t[2]) for t in L]) for L in (tr, te)); loss = nn.functional.binary_cross_entropy_with_logits
def flat(L, g=None):
    X = np.zeros((len(L), 12, 12), "f4")
    for k, (n, E, _) in enumerate(L): p = np.arange(n) if g is None else g.permutation(n); X[k, p[E[:, 0]], p[E[:, 1]]] = X[k, p[E[:, 1]], p[E[:, 0]]] = 1
    i, j = np.triu_indices(12, 1); return torch.tensor(X[:, i, j])
torch.manual_seed(0); m = nn.Sequential(nn.Linear(66, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)); o = torch.optim.Adam(m.parameters(), 1e-3); X = flat(tr)
for ep in range(40):
    for i in torch.randperm(len(X)).split(64): e = loss(m(X[i])[:, 0], Y[i]); o.zero_grad(); e.backward(); o.step()
with torch.no_grad():
    say = lambda X: m(X)[:, 0] > 0; print("matrix as a vector: training %.0f %%, test %.0f %%" % (100 * (say(X) == Y).float().mean(), 100 * (say(flat(te)) == Z).float().mean()))
    print("answers that change with the numbers of the joints: %.0f %%" % (100 * (say(flat(te)) != say(flat(te, np.random.default_rng(9)))).float().mean()))"""),
C("""class GIN(nn.Module):
    def __init__(s, d=32, L=5, mean=False):
        super().__init__(); s.mean = mean; s.eps = nn.Parameter(torch.zeros(L)); s.o = nn.Sequential(nn.Linear(L * d, d), nn.ReLU(), nn.Linear(d, 1))
        s.f = nn.ModuleList([nn.Sequential(nn.Linear(d if l else 1, d), nn.ReLU(), nn.Linear(d, d), nn.BatchNorm1d(d), nn.ReLU()) for l in range(L)])
    def forward(s, e, b, n, B):                                                  # e: edges, b: to which truss belongs a joint
        h = torch.ones(n, 1); K = []; deg = torch.bincount(e[1], minlength=n)[:, None]
        for l, f in enumerate(s.f):
            m = torch.zeros(n, h.shape[1]).index_add_(0, e[1], h[e[0]])          # gather
            h = f((1 + s.eps[l]) * h + (m / deg if s.mean else m))               # update
            z = torch.zeros(B, h.shape[1]).index_add_(0, b, h); K.append(z / torch.bincount(b)[:, None] if s.mean else z)
        return s.o(torch.cat(K, 1))[:, 0]
def pack(L):
    e, b, o = [], [], 0
    for k, (n, E, *_) in enumerate(L): E = np.array(E); e.append(np.r_[E, E[:, ::-1]] + o); b += [k] * n; o += n
    return torch.tensor(np.concatenate(e).T), torch.tensor(b), o, len(L)
def learn(mean, epochs=40):
    torch.manual_seed(0); m = GIN(mean=mean); o = torch.optim.Adam(m.parameters(), 2e-3); B = [(pack(tr[i:i + 64]), Y[i:i + 64]) for i in range(0, len(tr), 64)]
    for ep in range(epochs):
        for q in o.param_groups: q["lr"] = 2e-3 * .5 * (1 + math.cos(math.pi * ep / epochs)) + 1e-5
        m.train()
        for k in torch.randperm(len(B)): p, y = B[k]; e = loss(m(*p), y); o.zero_grad(); e.backward(); o.step()
    return m.eval()
for mean in (False, True):
    net = learn(mean)
    with torch.no_grad(): print("%s: test %.1f %%;  the two trusses of the book: %s" % ("means" if mean else "sums ", 100 * ((net(*pack(te)) > 0) == Z).float().mean(), net(*pack([(8, stands), (8, folds)])).numpy()))"""),
M("""A positive number means "it stands". The network with sums is very good on random trusses and gives the same number to both trusses of the book."""),
M("""## 5. Twelve sensors in Net3 (Section 23.7)
First the rule: each head without a sensor is the weighted mean of its neighbours. This is a system of linear equations."""),
C("""Z3 = np.load("net3.npz"); E, c, H, hour, P = Z3["E"], Z3["c"], Z3["H"], Z3["t"], Z3["P"]; n = len(P); print(n, "junctions,", len(E), "pipes")
def laplace(E, w): L = np.zeros((n, n)); np.add.at(L, (E[:, 0], E[:, 1]), -w); np.add.at(L, (E[:, 1], E[:, 0]), -w); return L - np.diag(L.sum(1))
def fill(s, h):
    L = laplace(E, c); u = np.setdiff1d(np.arange(n), s); z = np.zeros(n); z[s] = h; z[u] = np.linalg.solve(L[np.ix_(u, u)], -L[np.ix_(u, s)] @ h); return z
class Passer(nn.Module):                                                         # the network of the book: twelve rounds with the same weights
    def __init__(s, d=48, L=12): super().__init__(); s.L = L; s.a = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, d)); s.m = nn.Sequential(nn.Linear(2 * d + 3, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU()); s.u = nn.GRUCell(d, d); s.o = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(s, x, e, w):
        h = s.a(x); z = x[:, 2:3]
        for _ in range(s.L): m = s.m(torch.cat([h[e[1]], h[e[0]], w, z[e[0]] - z[e[1]]], 1)); h = s.u(torch.zeros(n, m.shape[1]).index_add_(0, e[1], m), h)
        return s.o(h)[:, 0] + z[:, 0]                                             # filled head plus correction
net = Passer(); net.load_state_dict(torch.load("water_fill0.pt")); print(sum(p.numel() for p in net.parameters()), "weights")
def learned(s, h):
    mid = h.mean(); f, v = np.zeros(n), np.zeros(n); f[s] = 1; v[s] = h - mid; near = np.bincount(E.ravel(), np.repeat(c, 2), n)
    x = np.c_[f, v, fill(s, h) - mid, np.log(near) - np.log(.05)]; w = np.c_[np.log(np.r_[c, c]) - np.log(.03), 5 * np.r_[c, c]]; T = lambda a: torch.tensor(a, dtype=torch.float32)
    with torch.no_grad(): z = net(T(x), torch.tensor(np.r_[E, E[:, ::-1]].T), T(w)).numpy() + mid
    z[s] = h; return z
def test(k, places=50):
    g = np.random.default_rng(5); D = []
    for _ in range(places):
        for t in (3, 9, 15, 21):
            s = np.sort(g.choice(n, k, False)); y = H[np.argmin(np.abs(hour - t))]; u = np.setdiff1d(np.arange(n), s)
            D.append([np.abs(z[u] - y[u]).mean() for z in (np.full(n, y[s].mean()), fill(s, y[s]), learned(s, y[s]))])
    return np.mean(D, 0)
print("12 sensors: error in metres of the mean, the rule, the network on top:", test(12).round(2))"""),
C("""g = np.random.default_rng(5); s = np.sort(g.choice(n, 12, False)); y = H[np.argmin(np.abs(hour - 9))]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for a, z, name in zip(ax, (fill(s, y[s]), learned(s, y[s])), ("rule", "network on top")):
    [a.plot(*P[[i, j]].T, color="0.7", lw=1, zorder=1) for i, j in E]; q = a.scatter(*P.T, c=z - y, cmap="coolwarm", vmin=-4, vmax=4, s=30, zorder=2); a.scatter(*P[s].T, marker="s", s=60, facecolors="none", edgecolors="k", zorder=3)
    a.set_title("%s: error %.2f m" % (name, np.abs(z - y)[np.setdiff1d(np.arange(n), s)].mean())); a.axis("off"); a.set_aspect("equal"); plt.colorbar(q, ax=a, label="filled minus true (m)")
plt.show()"""),
M("""Where are the large errors? Compare their places with the places of the sensors. Where would you put sensor number 13?"""),
M("""## 6. Your turn
1. **Exercise 23.12:** repeat the test with 6 and with 24 sensors.
2. Put the twelve sensors where you think best, not at random, and compute the error at the four hours. Can you beat the mean of the 50 random choices?
   Choose the places with two of the hours and test them with the other two.
3. In part 4 give the GIN the number of triangles at each joint as a second input. Do the two trusses now get different numbers?
4. In part 2 make the probability between the villages 0.002. How long does the difference last now? Look at the second eigenvalue first."""),
C("""# your code"""),
]
write(23, T, cells)
