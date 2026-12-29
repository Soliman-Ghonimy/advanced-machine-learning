"""Chapter 23: pressures in a water network from a few sensors.  Heads in metres.
python3 ch23_water.py make | rivals | learn | test          (results: ch23_results.json; needs wntr only for the networks of EPANET)
A network: positions, pipes (length, diameter), one or two reservoirs, demand at every junction.  The solver is Newton's method (Todini and Pilati, 1988)."""
import json, math, os, sys, time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch23_results.json"); TMP = os.environ.get("TMPW", "/tmp")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
def load(k): return json.load(open(OUT)).get(k, {}) if os.path.exists(OUT) else {}
def resist(L, d, C=100.): return 10.667 * L / (C ** 1.852 * d ** 4.871)                                              # Hazen-Williams: loss of head = resist * Q^1.852


def town(g, n=None):
    """a town that does not exist: a tree of pipes and some loops; large pipes near the reservoirs"""
    n = n or int(g.integers(30, 101)); P = g.random((n, 2)); T = Delaunay(P).simplices; E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [0, 2]]]), 1), axis=0); L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    up = list(range(n))
    def top(i):
        while up[i] != i: i = up[i]
        return i
    keep = np.zeros(len(E), bool)
    for k in np.argsort(L * g.uniform(.7, 1.3, len(L))):
        a, b = top(E[k, 0]), top(E[k, 1])
        if a != b: up[a] = b; keep[k] = True
    rest = np.flatnonzero(~keep & (L < np.quantile(L, .8))); keep[g.choice(rest, int(.25 * n), False)] = True; E, L = E[keep], L[keep] * 250 * math.sqrt(n)
    res = g.choice(n, int(g.integers(1, 3)), False); near = np.min([np.linalg.norm(P[E].mean(1) - P[r], axis=1) for r in res], 0); d = np.where(near < .2, .4, np.where(near < .45, .3, .2)) * g.choice([.75, 1, 1.25], len(E))
    return dict(P=P, E=E, L=L, d=d, res=res, H0=60 + g.uniform(-3, 3, len(res)))


def solve(w, q):
    """heads of all nodes for the demands q (m3/s)"""
    n = len(w["P"]); E, r = w["E"], resist(w["L"], w["d"]); fix = np.zeros(n, bool); fix[w["res"]] = True; H = np.full(n, 60.); H[w["res"]] = w["H0"]; Q = np.full(len(E), .01); u = np.flatnonzero(~fix); I = np.full(n, -1); I[u] = np.arange(len(u))
    for _ in range(60):
        D = 1 / (1.852 * r * np.maximum(np.abs(Q), 1e-6) ** .852); f = Q - D * r * np.sign(Q) * np.maximum(np.abs(Q), 1e-6) ** 1.852; A = laplace(E, D, n); b = -q - (np.bincount(E[:, 0], f, n) - np.bincount(E[:, 1], f, n)); H[u] = spsolve(A[u][:, u].tocsc(), b[u] - A[u][:, w["res"]] @ H[w["res"]])
        new = f + D * (H[E[:, 0]] - H[E[:, 1]]); done = np.abs(new - Q).max() < 1e-8; Q = new
        if done: break
    return H


def laplace(E, w, n): return coo_matrix((np.concatenate([-w, -w, np.bincount(E[:, 0], w, n) + np.bincount(E[:, 1], w, n)]), (np.concatenate([E[:, 0], E[:, 1], np.arange(n)]), np.concatenate([E[:, 1], E[:, 0], np.arange(n)]))), (n, n)).tocsr()


def demand(g, n): return g.lognormal(0, .8, n) * g.uniform(.4, 1.3) * .0008                                      # 0.3 to 1 litre per second at a junction, on average


def fill(E, w, n, s, h, q=0.):
    """known heads h at the sensors s; at all other nodes (L H)_i = -q: with q = 0 each head is the weighted mean of its neighbours"""
    A = laplace(E, w, n); u = np.setdiff1d(np.arange(n), s); H = np.zeros(n); H[s] = h; H[u] = spsolve(A[u][:, u].tocsc(), -q * np.ones(len(u)) - A[u][:, s] @ h); return H


def strength(w): return resist(w["L"], w["d"]) ** -.54                                                              # flow of a pipe for a loss of 1 m


def sample(g, w, H, k=None):
    """what a network may see: positions of the sensors, their heads, the pipes.  Demands and other heads stay hidden"""
    n = len(H); s = np.sort(g.choice(n, k or max(4, n // 8), False)); return dict(E=w["E"], c=strength(w), n=n, s=s, H=H)


def make(count, seed, size=None):
    g = np.random.default_rng(seed); D = []
    while len(D) < count:
        w = town(g, size and int(g.integers(*size))); H = solve(w, demand(g, len(w["P"])))
        if np.isfinite(H).all() and H.min() > 0: D.append((w, H))
    return D


def rules(a):
    """the rivals: no learning, or one number"""
    s, h, n = a["s"], a["H"][a["s"]], a["n"]; one = np.ones(len(a["c"])); return {"mean": np.full(n, h.mean()), "equal": fill(a["E"], one, n, s, h), "pipes": fill(a["E"], a["c"], n, s, h), "drain": fill(a["E"], a["c"], n, s, h, load("drain") or 4e-4)}


def wrong(Z, a): u = np.setdiff1d(np.arange(a["n"]), a["s"]); return float(np.abs(Z[u] - a["H"][u]).mean())


import torch  # noqa: E402
from torch import nn  # noqa: E402
torch.set_num_threads(int(os.environ.get("NT", 1)))
class Passer(nn.Module):
    """L rounds of messages with the same weights in each round.  start: with the filled heads of the rule "pipes" as input, learn only the correction"""
    def __init__(s, start=True, d=48, L=12): super().__init__(); s.start, s.L = start, L; s.a = nn.Sequential(nn.Linear(4, d), nn.ReLU(), nn.Linear(d, d)); s.m = nn.Sequential(nn.Linear(2 * d + 3, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU()); s.u = nn.GRUCell(d, d); s.o = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(s, x, e, w):
        h = s.a(x); n = len(x); z = x[:, 2:3]
        for _ in range(s.L): m = s.m(torch.cat([h[e[1]], h[e[0]], w, z[e[0]] - z[e[1]]], 1)); h = s.u(torch.zeros(n, m.shape[1]).index_add_(0, e[1], m), h)
        return s.o(h)[:, 0] + (z[:, 0] if s.start else 0)


def pack(B, start):
    """several networks side by side: one large graph without pipes between them"""
    X, E, W, Y, U, o = [], [], [], [], [], 0
    for a in B:
        n, s, h = a["n"], a["s"], a["H"][a["s"]]; mid = h.mean(); f = np.zeros(n); f[s] = 1; v = np.zeros(n); v[s] = h - mid; z = a["fill"] - mid if start else np.zeros(n); t = np.log(np.bincount(a["E"].ravel(), np.r_[a["c"], a["c"]].reshape(2, -1).T.ravel(), n)); X.append(np.c_[f, v, z, t - np.log(.05)])
        c = np.log(a["c"]); E.append(np.r_[a["E"], a["E"][:, ::-1]] + o); W.append(np.c_[np.r_[c, c] - np.log(.03), np.r_[a["c"], a["c"]] * 5]); Y.append(a["H"] - mid); U.append(1 - f); o += n
    T = lambda v: torch.tensor(np.concatenate(v), dtype=torch.float32); return T(X), torch.tensor(np.concatenate(E).T), T(W), T(Y), T(U)


def train(start, seed, data, val, N=5000, B=24):
    torch.manual_seed(seed); g = np.random.default_rng(100 + seed); m = Passer(start); o = torch.optim.Adam(m.parameters(), 2e-3); C = []; t = time.time(); name = "%s/water_%s%d.pt" % (TMP, "fill" if start else "plain", seed)
    for i in range(N):
        for q in o.param_groups: q["lr"] = 2e-3 * min((i + 1) / 100, .5 * (1 + math.cos(math.pi * i / N)) + .01)
        b = [sample(g, *data[j]) for j in g.integers(len(data), size=B)]
        if start: [a.update(fill=fill(a["E"], a["c"], a["n"], a["s"], a["H"][a["s"]])) for a in b]
        x, e, w, y, u = pack(b, start); E = ((m(x, e, w) - y).abs() * u).sum() / u.sum(); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step()
        if (i + 1) % 500 == 0: C.append([i + 1, judge(m, val)]); print(name, C[-1], "%.0fs" % (time.time() - t), flush=True); torch.save(m.state_dict(), name)
    return m, C


@torch.no_grad()
def answer(m, a):
    if m.start and "fill" not in a: a["fill"] = fill(a["E"], a["c"], a["n"], a["s"], a["H"][a["s"]])
    x, e, w, _, _ = pack([a], m.start); Z = m(x, e, w).numpy() + a["H"][a["s"]].mean(); Z[a["s"]] = a["H"][a["s"]]; return Z
def judge(m, S): return float(np.mean([wrong(answer(m, a), a) for a in S]))
def cases(count, seed, size=None): g = np.random.default_rng(seed + 1); return [sample(g, w, H) for w, H in make(count, seed, size)]


def rivals():
    V = cases(200, 50); best = min((np.mean([wrong(fill(a["E"], a["c"], a["n"], a["s"], a["H"][a["s"]], q), a) for a in V]), q) for q in np.arange(1, 13) * 1e-4); save("drain", float(best[1])); print("drain", best)


def learn():
    data, val = make(3000, 7), cases(100, 60); R = load("curves")
    for start in (True, False):
        for seed in range(3): m, C = train(start, seed, data, val); R["%s%d" % ("fill" if start else "plain", seed)] = C; save("curves", R)


def epanet(name):
    """a network of EPANET: heads of all nodes at every hour, solved by EPANET itself; only the part that pipes hold together (pumps and valves are cut)"""
    import networkx as nx, wntr, glob
    f = glob.glob(os.path.join(os.path.dirname(wntr.__file__), "library/networks", name + ".inp"))[0]; w = wntr.network.WaterNetworkModel(f); os.chdir(TMP); H = wntr.sim.EpanetSimulator(w).run_sim().node["head"]; G = nx.Graph()
    for p, q in w.pipes():
        if q.initial_status.name != "Closed" and q.diameter > 0 and q.start_node_name != q.end_node_name: G.add_edge(q.start_node_name, q.end_node_name, c=resist(max(q.length, 1), q.diameter, q.roughness) ** -.54)
    G = G.subgraph(max(nx.connected_components(G), key=len)); N = list(G); I = {v: i for i, v in enumerate(N)}; return np.array([[I[a], I[b]] for a, b in G.edges()]), np.array([d["c"] for *_, d in G.edges(data=True)]), H[N].to_numpy(), H.index.to_numpy() / 3600, N, np.array([w.get_node(v).coordinates for v in N])


def test(names=("Net3", "ky4"), hours=(3, 9, 15, 21), k=12, places=50):
    M = {}
    for kind in ("fill", "plain"):
        for seed in range(3):
            f = "%s/water_%s%d.pt" % (TMP, kind, seed)
            if os.path.exists(f): m = Passer(kind == "fill"); m.load_state_dict(torch.load(f)); M[kind + str(seed)] = m.eval()
    R = load("test")
    S = {"towns": cases(300, 80), "large towns": cases(100, 90, (150, 301))}
    for name in names:
        E, c, H, t, N, _ = epanet(name); g = np.random.default_rng(5); q = k if name == "Net3" else len(N) // 8; S[name] = [dict(E=E, c=c, n=len(N), s=np.sort(g.choice(len(N), q, False)), H=H[int(np.argmin(np.abs(t - h)))]) for _ in range(places) for h in hours]; print(name, len(N), "nodes", len(E), "pipes", q, "sensors, spread", np.round(np.ptp(S[name][0]["H"]), 1))
    for name, L in S.items():
        D = {q: [] for q in list(rules(L[0])) + list(M)}
        for a in L: [D[q].append(wrong(z, a)) for q, z in rules(a).items()]; [D[q].append(wrong(answer(m, a), a)) for q, m in M.items()]
        R[name] = dict(D, nodes=[a["n"] for a in L]); print(name, {q: (round(float(np.mean(v)), 3), round(float(np.median(v)), 3)) for q, v in D.items()}, flush=True)
    save("test", R)


def sensors(hours=(3, 9, 15, 21), places=50):
    """Net3 with 6, 12, 24 and 48 sensors; and one picture"""
    E, c, H, t, N, P = epanet("Net3"); M = []; R = {}
    for seed in range(3): m = Passer(True); m.load_state_dict(torch.load("%s/water_fill%d.pt" % (TMP, seed))); M.append(m.eval())
    for k in (6, 12, 24, 48):
        g = np.random.default_rng(5); S = [dict(E=E, c=c, n=len(N), s=np.sort(g.choice(len(N), k, False)), H=H[int(np.argmin(np.abs(t - h)))]) for _ in range(places) for h in hours]; R[k] = {q: float(np.mean([wrong(rules(a)[q], a) for a in S])) for q in ("mean", "pipes")}; R[k]["fill"] = [judge(m, S) for m in M]; print(k, R[k])
        if k == 12: a = S[1]; R["picture"] = dict(s=a["s"].tolist(), error=np.abs(rules(a)["pipes"] - a["H"]).tolist(), learned=np.mean([np.abs(answer(m, a) - a["H"]) for m in M], 0).tolist())
    save("sensors", R)


if __name__ == "__main__": [dict(rivals=rivals, learn=learn, test=test, sensors=sensors)[k]() for k in sys.argv[1:]]
