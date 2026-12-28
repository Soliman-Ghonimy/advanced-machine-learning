"""Chapter 22: policy gradients.   python3 ch22_experiments.py [corridor bandit pole sway model]     Results: ch22_results.json
corridor: a random policy that beats all fixed ones; bandit: REINFORCE with and without a baseline; pole: REINFORCE, actor-critic and PPO
on CartPole; sway: force on a tall building, PPO and DDPG against the exact answer (LQR); model: a model learned by least squares"""
import copy, json, math, os, sys, time
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch22_results.json"); TMP = os.environ.get("TMPW", "/tmp")
def load(): return json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(k, v): r = load(); r[k] = v; json.dump(r, open(OUT, "w"), indent=1)


# ---- a corridor with three places that look alike (after Sutton and Barto, Example 13.1) ---------------------------------------------------
def corridor():
    def value(p): A = np.array([[p, -p, 0], [-p, 1, -(1 - p)], [0, -(1 - p), 1]]); return np.linalg.solve(A, [-1.] * 3)
    P = np.linspace(.02, .98, 97); D = dict(p=P.tolist(), v=[float(value(p)[0]) for p in P], best=float(value(2 - 2 ** .5)[0]), greedy_right=float(value(.95)[0]), greedy_left=float(value(.05)[0])); print(value(.5), D["best"], D["greedy_right"], D["greedy_left"]); save("corridor", D)


# ---- two actions, softmax policy with one parameter --------------------------------------------------------------------------------------------
def bandit(r=(10., 11.), lr=.1, steps=2000, runs=2000):
    D = {}
    for kind in ("none", "mean", "zero"):                       # zero: the same without baseline, but rewards 0 and 1
        g = np.random.default_rng(0); th = np.zeros(runs); m = np.zeros(runs); L = []; R = np.array(r) - (r[0] if kind == "zero" else 0)
        for t in range(steps):
            p = 1 / (1 + np.exp(-th)); a = g.random(runs) < p; w = np.where(a, R[1], R[0]); b = m if kind == "mean" and t else (w if kind == "mean" else 0.)
            th += lr * (w - b) * (a - p); m = w if t == 0 else m + .1 * (w - m); L.append(float(p.mean()))
        p = 1 / (1 + np.exp(-th)); D[kind] = dict(p=L, good=float((p > .99).mean()), bad=float((p < .01).mean())); print(kind, "p after 10, 100, 1000:", np.round([L[9], L[99], L[999]], 3), "right %.3f wrong %.3f" % (D[kind]["good"], D[kind]["bad"]))
    save("bandit", D)


# ---- CartPole, many at once; the equations of Gymnasium's CartPole-v1 --------------------------------------------------------------------------
class Poles:
    n, k = 4, 2
    def __init__(s, N, seed): s.g = np.random.default_rng(seed); s.N = N; s.x = s.new(N); s.t = np.zeros(N, int)
    def new(s, m): return s.g.uniform(-.05, .05, (m, 4))
    def see(s): return s.x.astype("f4")
    def step(s, a):
        x, v, h, w = s.x.T; F = np.where(a == 1, 10., -10.); c, i = np.cos(h), np.sin(h); u = (F + .05 * w * w * i) / 1.1; hh = (9.8 * i - c * u) / (.5 * (4 / 3 - .1 * c * c / 1.1)); xx = u - .05 * hh * c / 1.1
        s.x = np.stack([x + .02 * v, v + .02 * xx, h + .02 * w, w + .02 * hh], 1); s.t += 1; end = (np.abs(s.x[:, 0]) > 2.4) | (np.abs(s.x[:, 2]) > 12 * math.pi / 180); cut = (s.t >= 500) & ~end
        return s.see(), np.ones(s.N, "f4"), end, cut
    def restart(s, m): s.x[m] = s.new(int(m.sum())); s.t[m] = 0


def mlp(n, k, h=64, last=1.):
    f = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, k))
    for l in f:
        if isinstance(l, nn.Linear): nn.init.orthogonal_(l.weight, 2 ** .5); nn.init.zeros_(l.bias)
    with torch.no_grad(): f[-1].weight *= last / 2 ** .5
    return f
T = lambda a, d=torch.float32: torch.as_tensor(np.asarray(a), dtype=d)
def play(pi, N=10, seed=999):
    """mean length of 10 episodes with the most probable action"""
    e = Poles(N, seed); L = np.zeros(N); live = np.ones(N, bool)
    while live.any():
        with torch.no_grad(): a = pi(T(e.see())).argmax(1).numpy()
        _, _, end, cut = e.step(a); L += live; live &= ~(end | cut)
    return float(L.mean())


def reinforce(seed, lr, base, steps=200000, gamma=.99, every=5000, N=10):
    """ten whole episodes, then one step"""
    torch.manual_seed(seed); pi, V = mlp(4, 2, last=.01), mlp(4, 1); o = torch.optim.Adam(pi.parameters(), lr); q = torch.optim.Adam(V.parameters(), 1e-3); used = 0; C = []; mark = every; e = Poles(N, seed); g = torch.Generator().manual_seed(seed)
    while used < steps:
        e.restart(np.ones(N, bool)); X, A, M = [], [], []; live = np.ones(N, bool)
        while live.any():
            x = T(e.see())
            with torch.no_grad(): a = torch.multinomial(pi(x).softmax(1), 1, generator=g)[:, 0]
            X.append(x); A.append(a); M.append(live.copy()); _, _, end, cut = e.step(a.numpy()); live = live & ~(end | cut)
        X, A, M = torch.stack(X), torch.stack(A), T(np.array(M)); G = torch.zeros_like(M); z = torch.zeros(N)
        for t in range(len(M) - 1, -1, -1): z = M[t] * (1 + gamma * z); G[t] = z
        m = M > 0; x, a, G = X[m], A[m], G[m]; used += int(m.sum())
        w = G - V(x)[:, 0].detach() if base else G
        l = -(w * pi(x).log_softmax(1).gather(1, a[:, None])[:, 0]).sum() / N / 100; o.zero_grad(); l.backward(); o.step()
        if base:
            for _ in range(10): l = ((V(x)[:, 0] - G) ** 2).mean(); q.zero_grad(); l.backward(); q.step()
        while used >= mark and mark <= steps: C.append([mark, play(pi)]); mark += every
    return C


def actor(env, seed, lr, steps, ppo, n, N=8, gamma=.99, lam=.95, clip=.2, epochs=10, batch=64, ent=.0, every=5000, test=play, gauss=False, keep=False):
    """actor-critic with N copies of the world: one step after n moves (A2C), or PPO with several passes over the data"""
    torch.manual_seed(seed); e = env(N, seed); pi, V = mlp(e.n, e.k, last=.01), mlp(e.n, 1); s = nn.Parameter(torch.zeros(e.k)); P = [*pi.parameters(), s, *V.parameters()]; o = torch.optim.Adam(P, lr, eps=1e-5); C = []; used = 0; mark = every; g = np.random.default_rng(seed)
    def dist(x): return torch.distributions.Independent(torch.distributions.Normal(pi(x), s.exp()), 1) if gauss else torch.distributions.Categorical(logits=pi(x))
    while used < steps:
        X, A, R, L, D, Y = [], [], [], [], [], []; x = T(e.see())
        with torch.no_grad():
            for t in range(n):
                d = dist(x); a = d.sample(); y, r, end, cut = e.step(a.numpy()); X.append(x); A.append(a); L.append(d.log_prob(a)); R.append(T(r)); D.append((T(end), T(end | cut))); Y.append(V(T(y))[:, 0])
                if (end | cut).any(): e.restart(end | cut)
                x = T(e.see())
            X, A, L, R, Y = map(torch.stack, (X, A, L, R, Y)); v = V(X)[:, :, 0]; Ad = torch.zeros_like(v); z = torch.zeros(N)
            for t in range(n - 1, -1, -1): z = R[t] + gamma * (1 - D[t][0]) * Y[t] - v[t] + gamma * lam * (1 - D[t][1]) * z; Ad[t] = z
        used += n * N; x, a, l0, ad, G = X.flatten(0, 1), A.flatten(0, 1), L.flatten(), Ad.flatten(), (Ad + v).flatten()
        for _ in range(epochs if ppo else 1):
            for j in np.array_split(g.permutation(n * N), max(1, n * N // batch)) if ppo else [np.arange(n * N)]:
                d = dist(x[j]); u = ad[j]; u = (u - u.mean()) / (u.std() + 1e-8); l = d.log_prob(a[j])
                if ppo: q = (l - l0[j]).exp(); f = -torch.min(q * u, q.clamp(1 - clip, 1 + clip) * u).mean()
                else: f = -(l * u).mean()
                f = f + .5 * ((V(x[j])[:, 0] - G[j]) ** 2).mean() - ent * d.entropy().mean(); o.zero_grad(); f.backward(); nn.utils.clip_grad_norm_(P, .5); o.step()
        while used >= mark and mark <= steps: C.append([mark, test(pi)]); mark += every
    return (C, pi, s) if keep else C


METHODS = {"none": (lambda s, lr, n: reinforce(s, lr, False, n), (.001, .003, .01)), "base": (lambda s, lr, n: reinforce(s, lr, True, n), (.001, .003, .01)),
           "a2c": (lambda s, lr, n: actor(Poles, s, lr, n, False, 16), (.0003, .001, .003)), "ppo": (lambda s, lr, n: actor(Poles, s, lr, n, True, 128), (.0003, .001, .003))}
def pole():
    """three learning rates with three starts choose the rate; five new starts are reported"""
    part = os.environ.get("PART", ",".join(METHODS)).split(","); f = lambda k, lr, s: os.path.join(TMP, "pg_%s_%g_%d.json" % (k, lr, s))
    def run(k, lr, s):
        if not os.path.exists(f(k, lr, s)): t = time.time(); C = METHODS[k][0](s, lr, 200000); json.dump(C, open(f(k, lr, s), "w")); print(k, lr, s, "%.0fs" % (time.time() - t), [round(c[1]) for c in C[3::6]], "last five %.0f" % np.mean([c[1] for c in C[-5:]]), flush=True)
        return json.load(open(f(k, lr, s)))
    D = load().get("pole", {})
    for k in part:
        S = {lr: float(np.mean([[c[1] for c in run(k, lr, s)] for s in (100, 101, 102)])) for lr in METHODS[k][1]}; lr = max(S, key=S.get); D[k] = dict(search={str(a): b for a, b in S.items()}, lr=lr, runs=[run(k, lr, s) for s in range(5)]); print(k, S, lr, flush=True)
    r = load(); r["pole"] = {**r.get("pole", {}), **{k: D[k] for k in part}}; json.dump(r, open(OUT, "w"), indent=1)


# ---- a tall building: one mode of vibration, x = displacement, y = speed / omega, in units of 10 cm; u = force, w = wind (unit: 0.25 * 10 cm * omega^2 = 0.04 m/s^2) ----
OM = 2 * math.pi / 5; ZE = .01; DT = .25; WIND = 2.; UNIT = .25; RU = 1.25                                                     # period 5 s, damping 1 %, one decision each quarter of a second
def modal():
    from scipy.linalg import expm
    M = np.zeros((3, 3)); M[0, 1] = OM; M[1] = [-OM, -2 * ZE * OM, OM]; E = expm(M * DT); return E[:2, :2], UNIT * E[:2, 2:]
A_, B_ = modal()
def lqr(A=A_, B=B_, g=1.0, r=RU):
    """best linear rule u = -K z for the cost |z|^2 + r u^2 (Riccati equation, solved by iteration)"""
    P = np.eye(2)
    for _ in range(5000):
        K = np.linalg.solve(r * np.eye(1) + g * B.T @ P @ B, g * B.T @ P @ A); N = np.eye(2) + g * A.T @ P @ (A - B @ K)
        if np.abs(N - P).max() < 1e-12: break
        P = N
    return K
def exact(K, r=RU):
    """mean cost of a step and root mean squares of x and u in the long run for u = -K z"""
    F = A_ - B_ @ K; S = np.zeros((2, 2)); W = WIND ** 2 * B_ @ B_.T
    if np.abs(np.linalg.eigvals(F)).max() >= 1: return [float("inf")] * 3
    S = np.linalg.solve(np.eye(4) - np.kron(F, F), W.ravel()).reshape(2, 2); return [float(np.trace(S) + r * (K @ S @ K.T)[0, 0]), float(S[0, 0] ** .5), float((K @ S @ K.T)[0, 0] ** .5)]
class Tower:
    n, k = 2, 1
    def __init__(s, N, seed, wind=WIND): s.g = np.random.default_rng(seed); s.N = N; s.w = wind; s.x = np.zeros((N, 2)); s.t = np.zeros(N, int); s.restart(np.ones(N, bool))
    def see(s): return s.x.astype("f4")
    def step(s, a):
        a = np.asarray(a, float).reshape(s.N, 1); c = (s.x ** 2).sum(1) + RU * a[:, 0] ** 2; s.x = s.x @ A_.T + (a + s.w * s.g.normal(size=(s.N, 1))) @ B_.T; s.t += 1; return s.see(), (-c / 10).astype("f4"), np.zeros(s.N, bool), s.t >= 200
    def restart(s, m): s.x[m] = s.g.normal(size=(int(m.sum()), 2)); s.t[m] = 0
def tower_test(rule, N=200, steps=1200, seed=777, wind=WIND):
    """200 towers, 5 minutes each, the first 50 s not counted: mean cost of a step, rms of x and u"""
    e = Tower(N, seed, wind); C = X = U = 0
    for t in range(steps):
        z = e.x.copy(); u = np.asarray(rule(z)).reshape(-1)
        if t >= 200: C += np.mean((z ** 2).sum(1) + RU * u ** 2); X += np.mean(z[:, 0] ** 2); U += np.mean(u ** 2)
        e.step(u)
    n = steps - 200; return [float(C / n), float((X / n) ** .5), float((U / n) ** .5)]
def net_rule(pi):
    def f(z):
        with torch.no_grad(): return pi(T(z)).numpy()
    return f


class Critic(nn.Module):
    def __init__(s, twin): super().__init__(); s.f = nn.ModuleList([mlp(3, 1) for _ in range(1 + twin)])
    def all(s, x): return torch.cat([f(x) for f in s.f], 1)
    def forward(s, x): return s.all(x).min(1, keepdim=True)[0]
class Limit(nn.Module):
    def __init__(s, top): super().__init__(); s.top = top
    def forward(s, u): return s.top * torch.tanh(u / s.top)
def ddpg(seed, steps=20000, lr=1e-3, gamma=.99, tau=.005, noise=.5, batch=64, every=1000, top=3., twin=False):
    """DQN for continuous actions: a critic Q(z, u) and an actor u = m(z), both with slow copies; top: largest force of the actor (None: no limit); twin: two critics, the smaller one counts (from TD3)"""
    torch.manual_seed(seed); g = np.random.default_rng(seed); e = Tower(1, seed); m, Q = mlp(2, 1, last=.01), Critic(twin); m = nn.Sequential(*m, Limit(top)) if top else m; m2, Q2 = copy.deepcopy(m), copy.deepcopy(Q); a, b = torch.optim.Adam(m.parameters(), lr), torch.optim.Adam(Q.parameters(), lr); D = np.zeros((steps, 6), "f4"); C = []
    for t in range(steps):
        z = e.see(); u = net_rule(m)(z) + noise * g.normal(size=(1, 1)); y, r, _, cut = e.step(u); D[t] = np.r_[z[0], u[0], r, y[0]]
        if cut[0]: e.restart(cut)
        if t >= 500:
            j = T(D[g.integers(t + 1, size=batch)]); z, u, r, y = j[:, :2], j[:, 2:3], j[:, 3:4], j[:, 4:]
            with torch.no_grad(): v = r + gamma * Q2(torch.cat([y, m2(y)], 1))
            l = ((Q.all(torch.cat([z, u], 1)) - v) ** 2).mean(); b.zero_grad(); l.backward(); b.step(); l = -Q(torch.cat([z, m(z)], 1)).mean(); a.zero_grad(); l.backward(); a.step()
            with torch.no_grad():
                for p, q in zip([*m2.parameters(), *Q2.parameters()], [*m.parameters(), *Q.parameters()]): p += tau * (q - p)
        if (t + 1) % every == 0: C.append([t + 1, tower_test(net_rule(m), 50, 600)[0]])
    return C, m


def sway():
    K = lqr(); D = dict(K=K.tolist(), K99=lqr(g=.99).tolist(), none=exact(np.zeros((1, 2))), lqr=exact(K), lqr99=exact(lqr(g=.99)), lqr_test=tower_test(lambda z: -z @ K.T), none_test=tower_test(lambda z: 0 * z[:, 0]), lqr_short=tower_test(lambda z: -z @ K.T, 50, 600)[0], damper_test=None, lqr_storm=tower_test(lambda z: -z @ K.T, wind=3 * WIND), none_storm=tower_test(lambda z: 0 * z[:, 0], wind=3 * WIND), damper=min((exact(np.array([[0., k]])) + [float(k)] for k in np.arange(.05, 3, .05)))); print({k: np.round(v, 3).tolist() for k, v in D.items() if v}, flush=True)
    D["damper_test"] = tower_test(lambda z: -D["damper"][3] * z[:, 1]); save("sway", {**load().get("sway", {}), **D})
    for k, f in (("ppo", lambda s: actor(Tower, s, 1e-3, 50000, True, 128, gauss=True, keep=True, every=1000, test=lambda pi: tower_test(net_rule(pi), 50, 600)[0])[:2]), ("ddpg", ddpg), ("ddpg free", lambda s: ddpg(s, top=None)), ("twin", lambda s: ddpg(s, twin=True))):
        L = []
        if k in load()["sway"]: continue
        for s in range(5): t = time.time(); C, pi = f(s); L.append(dict(curve=[[a, min(b, 1e6)] for a, b in C], test=tower_test(net_rule(pi)), storm=tower_test(net_rule(pi), wind=3 * WIND), rule=[[float(x), float(net_rule(pi)(np.array([[0, x]]))[0, 0]), float(net_rule(pi)(np.array([[x, 0]]))[0, 0])] for x in np.linspace(-3, 3, 13)])); print(k, s, "%.0fs" % (time.time() - t), np.round(L[-1]["test"], 3), np.round([c[1] for c in C[::5]], 2), flush=True)
        r = load(); r["sway"][k] = L; json.dump(r, open(OUT, "w"), indent=1)


def model():
    """n decisions with random forces, least squares for A and B, then the exact rule for the learned model"""
    best = exact(lqr())[0]; D = {}
    for n in (10, 20, 50, 100, 200, 400):
        L, E = [], []
        for s in range(200):
            g = np.random.default_rng(s); z = g.normal(size=2); Z, Y = [], []
            for t in range(n): u = g.normal(); y = A_ @ z + B_[:, 0] * (u + WIND * g.normal()); Z.append([*z, u]); Y.append(y); z = y
            W = np.linalg.lstsq(np.array(Z), np.array(Y), rcond=None)[0].T; L.append(exact(lqr(W[:, :2], W[:, 2:]))[0] / best); z = q = np.array([1., 0.]); e = []
            for k in range(80): z = A_ @ z; q = W[:, :2] @ q; e.append(float(np.linalg.norm(z - q)))
            E.append(e)
        D[n] = dict(ratio=[float(x) for x in np.percentile(L, [50, 90])], error=np.median(E, 0).tolist()); print(n, "cost / best: median %.4f, 90%% %.4f" % tuple(D[n]["ratio"]), "error after 1, 10, 40, 80 steps", np.round(D[n]["error"], 3)[[0, 9, 39, 79]])
    save("model", D)


if __name__ == "__main__":
    for f in sys.argv[1:] or ["corridor", "bandit", "pole", "sway", "model"]: globals()[f]()
