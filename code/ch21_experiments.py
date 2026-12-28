"""Chapter 21: deep Q-networks.   python3 ch21_experiments.py [two bias pole tank six]     Results: ch21_results.json
pole: CartPole-v1 with and without replay and target network, double DQN; tank: pumps of a water tank against rules and dynamic programming"""
import copy, json, math, os, sys, time
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch21_results.json")
def load(): return json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(k, v): r = load(); r[k] = v; json.dump(r, open(OUT, "w"), indent=1)


class Q(nn.Module):
    def __init__(s, n, k, h=128, duel=False):
        super().__init__(); s.f = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()); s.a = nn.Linear(h, k); s.v = nn.Linear(h, 1) if duel else None
    def forward(s, x): h = s.f(x); a = s.a(h); return a if s.v is None else s.v(h) + a - a.mean(1, keepdim=True)


def dqn(env, seed, steps=50000, replay=True, target=True, double=False, gamma=.99, lr=5e-4, batch=64, size=50000, start=1000, sync=500, explore=10000, every=2500, test=None, h=128, square=False):
    """env: reset(rng) -> x;  step(a) -> x', r, terminated, truncated.  test(greedy) -> number"""
    torch.manual_seed(seed); g = np.random.default_rng(seed); n, k = env.n, env.k; q = Q(n, k, h); old = copy.deepcopy(q); o = torch.optim.Adam(q.parameters(), lr); M = [np.zeros((size, n), "f4"), np.zeros(size, "i8"), np.zeros(size, "f4"), np.zeros((size, n), "f4"), np.zeros(size, "f4")]
    x = env.reset(g); C = []; loss = nn.functional.mse_loss if square else nn.functional.smooth_l1_loss; greedy = lambda X: q(torch.as_tensor(np.atleast_2d(X), dtype=torch.float32)).detach().numpy()
    for t in range(steps):
        e = max(.05, 1 - .95 * t / explore); a = int(g.integers(k)) if g.random() < e else int(greedy(x)[0].argmax()); y, r, end, cut = env.step(a); i = t % size
        for m, v in zip(M, (x, a, r, y, end)): m[i] = v
        x = env.reset(g) if end or cut else y
        if t >= start:
            j = g.integers(min(t + 1, size), size=batch) if replay else np.array([i]); X, A, Rw, Y, E = (torch.as_tensor(m[j]) for m in M)
            with torch.no_grad():
                Z = (old if target else q)(Y); v = Z.gather(1, q(Y).argmax(1, keepdim=True))[:, 0] if double else Z.max(1)[0]; z = Rw + gamma * (1 - E) * v
            l = loss(q(X).gather(1, A[:, None])[:, 0], z); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10.); o.step()
            if target and t % sync == 0: old.load_state_dict(q.state_dict())
        if (t + 1) % every == 0: C.append([t + 1] + test(greedy))
    return C, q


class Pole:
    n, k = 4, 2
    def __init__(s): import gymnasium as gym; s.e = gym.make("CartPole-v1")
    def reset(s, g): return s.e.reset(seed=int(g.integers(2 ** 31)))[0]
    def step(s, a): x, r, end, cut, _ = s.e.step(a); return x, r, end, cut


def pole_test(greedy, runs=10, gamma=.99):
    """mean length of 10 episodes, mean of max Q at the start, true discounted return"""
    env = Pole(); g = np.random.default_rng(12345); L, V, T = [], [], []
    for _ in range(runs):
        x = env.reset(g); V.append(float(greedy(x).max())); n = 0
        while True:
            x, r, end, cut = env.step(int(greedy(x)[0].argmax())); n += 1
            if end or cut: break
        L.append(n); T.append((1 - gamma ** n) / (1 - gamma))
    return [float(np.mean(L)), float(np.mean(V)), float(np.mean(T))]


def pole():
    """squared error unless the name ends with clip (Huber loss, as in the first DQN)"""
    one = dict(square=True); S = {"neither": dict(one, replay=False, target=False), "target": dict(one, replay=False), "replay": dict(one, target=False), "both": one, "both 100": dict(one, sync=100), "double 100": dict(one, sync=100, double=True), "neither clip": dict(replay=False, target=False), "target clip": dict(replay=False), "replay clip": dict(target=False), "both clip": {}, "double clip": dict(double=True)}
    part = os.environ.get("PART", ",".join(S)).split(","); name = lambda k, s: os.path.join(os.environ.get("TMPW", "/tmp"), "pole_%s_%d.json" % (k.replace(" ", ""), s))
    for seed in range(5):
        for k in part:
            if os.path.exists(name(k, seed)): continue
            t = time.time(); C, q = dqn(Pole(), seed, test=pole_test, **S[k]); json.dump(C, open(name(k, seed), "w")); print(k, seed, "%.0fs" % (time.time() - t), [round(c[1]) for c in C[1::2]], "last five %.0f" % np.mean([c[1] for c in C[-5:]]), "Q %.3g true %.0f" % tuple(np.mean([c[2:] for c in C[-5:]], 0)), flush=True)
    if all(os.path.exists(name(k, s)) for k in S for s in range(5)): save("pole", {k: [json.load(open(name(k, s))) for s in range(5)] for k in S}); print("all saved")


def two():
    """two states with the values w and 2w, reward 0, one way from the first to the second"""
    D = {}
    for g in (.4, .6, .9): w = 1.; L = [w]; [L.append(w := w + .1 * (g * 2 * w - w)) for _ in range(100)]; D[str(g)] = L; print(g, L[1], L[50], L[100])
    save("two", D)


def bias():
    """A: right ends with 0, left goes to B; B: ten actions, each ends with a reward N(-0.1, 1).  Share of left in A, epsilon 0.1"""
    D = {}
    for kind in ("one table", "two tables"):
        n = np.zeros(300); v = np.zeros(300)
        for run in range(2000):
            g = np.random.default_rng(run); A = np.zeros((2, 2)); B = np.zeros((2, 10)); two = kind[1] == "w"
            for ep in range(300):
                q = A.sum(0) if two else A[0]; a = int(g.integers(2)) if g.random() < .1 or q[0] == q[1] else int(q.argmax()); n[ep] += a; i = int(g.random() < .5) if two else 0; j = 1 - i if two else 0
                if a == 0: A[i, 0] += .1 * (0 - A[i, 0]); v[ep] += q[1] / (2 if two else 1); continue
                b = B[i]; c = int(np.flatnonzero(b == b.max())[g.integers((b == b.max()).sum())]); A[i, 1] += .1 * (B[j, c] - A[i, 1])
                q = B.sum(0) if two else B[0]; m = np.flatnonzero(q == q.max()); a = int(g.integers(10)) if g.random() < .1 else int(m[g.integers(len(m))]); B[i, a] += .1 * (g.normal(-.1, 1) - B[i, a]); v[ep] += (A[0, 1] + A[1, 1]) / 2 if two else A[0, 1]
        D[kind] = dict(left=(n / 2000).tolist(), value=(v / 2000).tolist()); print(kind, (n / 2000)[[0, 9, 29, 99, 199, 299]].round(3), (v / 2000)[[9, 29, 99, 299]].round(3))
    g = np.random.default_rng(0); D["max"] = {k: float(g.normal(size=(200000, k)).max(1).mean()) for k in (1, 2, 4, 10, 18)}; print(D["max"]); save("bias", D)


# ---- the water tank -----------------------------------------------------------------------------------------------------------------------------------------
USE = np.array([2, 2, 2, 2, 3, 5, 8, 10, 9, 8, 7, 7, 7, 6, 6, 6, 7, 9, 10, 9, 7, 5, 4, 3]) / 144 * 1.5                       # mean use in each hour, share of the tank: 1.5 tanks a day
PRICE = np.array([1] * 6 + [3] * 11 + [6] * 4 + [3] + [1] * 2, float); PUMP = .1; EMPTY = 50.                                    # price of one pump for one hour; EMPTY: cost of an hour without water
class Tank:
    n, k = 3, 3
    def __init__(s, noise=.25, days=7, empty=EMPTY): s.w, s.days, s.empty = noise, days, empty
    def see(s): c = 2 * math.pi * s.h / 24; return np.array([2 * s.v - 1, math.sin(c), math.cos(c)], "f4")
    def reset(s, g, v=None): s.g = g; s.v = g.uniform(.2, 1) if v is None else v; s.h = int(g.integers(24)) if v is None else 0; s.t = 0; return s.see()
    def step(s, a):
        u = USE[s.h] * max(0., 1 + s.w * s.g.normal()); c = PRICE[s.h] * a; v = min(1., s.v + PUMP * a) - u; short = v < 0; s.v = max(0., v); s.h = (s.h + 1) % 24; s.t += 1; s.short = short; s.paid = c
        return s.see(), -(c + s.empty * short) / 10, False, s.t >= 24 * s.days


def run_tank(rule, days=200, seed=777, log=False):
    """many tanks at once: 50 tanks, days/50 ... mean cost of a day, dry hours in 100 days"""
    e = Tank(days=10 ** 6); x = e.reset(np.random.default_rng(seed), .5); c = d = 0; L = []
    for t in range(24 * (days + 2)):
        a = rule(e.v, e.h, x); v, h = e.v, e.h; x, r, _, _ = e.step(a)
        if t >= 48: c += e.paid + EMPTY * e.short; d += e.short; L.append((h, v, a))
    return (c / days, 100 * d / days) + ((L,) if log else ())


def plan(gamma=.99, n=201):
    """dynamic programming on 201 levels, use in nine equally likely parts"""
    from scipy.stats import norm
    z = norm.ppf((np.arange(9) + .5) / 9); lev = np.linspace(0, 1, n); W = np.zeros((24, n)); A = np.arange(3)
    for it in range(3000):
        N = np.zeros_like(W); Pi = np.zeros((24, n), int)
        for h in range(24):
            u = USE[h] * np.maximum(0, 1 + .25 * z); v = np.minimum(1, lev[:, None] + PUMP * A)[:, :, None] - u; q = -(PRICE[h] * A[None] + EMPTY * (v < 0).mean(2)) / 10 + gamma * np.interp(np.maximum(0, v), lev, W[(h + 1) % 24]).mean(2); N[h] = q.max(1); Pi[h] = q.argmax(1)
        if np.abs(N - W).max() < 1e-6: break
        W = N
    return lambda v, h, x: int(Pi[h, int(round(v * (n - 1)))]), Pi, W


def tank():
    D = load().get("tank", {}); R = {}
    best = min(((run_tank(lambda v, h, x: 2 * (v < lo))[0], lo) for lo in np.arange(.1, .95, .05))); R["level"] = (float(best[1]),) + run_tank(lambda v, h, x: 2 * (v < best[1]), 1000, 1)
    best = min(((run_tank(lambda v, h, x: 2 * (v < (hi if PRICE[h] == 1 else mid if PRICE[h] == 3 else lo)))[0], lo, mid, hi) for lo in (.1, .15, .2, .25) for mid in (.15, .2, .25, .3, .4, .5) for hi in (.7, .8, .85, .9, .95, 1.))); lo, mid, hi = map(float, best[1:]); f = lambda v, h, x: 2 * (v < (hi if PRICE[h] == 1 else mid if PRICE[h] == 3 else lo)); R["price"] = (lo, mid, hi) + run_tank(f, 1000, 1)
    t = time.time(); f, Pi, W = plan(); R["plan"] = run_tank(f, 1000, 1); R["plan seconds"] = time.time() - t; L = run_tank(f, 60, 5, True)[2]; D["plan day"] = [[float(np.mean([v for h, v, a in L if h == k])), float(np.mean([a for h, v, a in L if h == k]))] for k in range(24)]; D["rules"] = R; print(R, flush=True); D["policy"] = Pi[:, ::10].tolist()
    D["runs"] = D.get("runs", []); test = lambda greedy: list(run_tank(lambda v, h, x: int(greedy(x)[0].argmax()), 50))
    for seed in range(len(D["runs"]), 5):
        t = time.time(); C, q = dqn(Tank(), seed, steps=100000, double=True, explore=30000, size=100000, every=5000, test=test); rule = lambda v, h, x: int(q(torch.as_tensor(x)[None]).argmax()); c, d, L = run_tank(rule, 1000, 1, True); g = np.random.default_rng(0)
        D["runs"].append(dict(curve=C, cost=c, dry=d, day=[[float(np.mean([v for h, v, a in L if h == k])), float(np.mean([a for h, v, a in L if h == k]))] for k in range(24)])); print("tank", seed, "%.0fs" % (time.time() - t), [round(x[1], 1) for x in C[1::2]], round(c, 2), round(d, 2), flush=True); save("tank", D)
    save("tank", D)


def six():
    """a richer simple rule: two pumps below a limit for each of six parts of the day; one limit after the other is improved on 5,000 days"""
    part = lambda h: 0 if h < 6 or h > 21 else 1 if h < 10 else 2 if h < 14 else 3 if h < 17 else 4 if h < 21 else 5; L = [.85, .5, .5, .5, .1, .5]; f = lambda v, h, x: 2 * (v < L[part(h)])
    for turn in range(4):
        old = list(L)
        for k in range(6):
            C = []
            for q in np.arange(0, 1.01, .05): L[k] = float(q); C.append((run_tank(f, 5000, 777)[0], float(q)))
            L[k] = min(C)[1]
        print(turn, np.round(L, 2), min(C), flush=True)
        if L == old: break
    r = load(); r["tank"]["rules"]["six"] = L + [float(v) for v in run_tank(f, 1000, 1)]; r["tank"]["six, 50000 days"] = [float(v) for v in run_tank(f, 50000, 99)]; json.dump(r, open(OUT, "w"), indent=1); print(r["tank"]["rules"])


if __name__ == "__main__":
    for f in sys.argv[1:] or ["two", "bias", "pole", "tank"]: globals()[f]()
