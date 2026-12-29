"""Chapter 19: steps, labels and sentences.   python3 ch19_steer.py ring | vae | clip | twins | latent | ask
ring:   the ring of ch19_ring.py, few steps with chance (DDPM) and without (DDIM); GAN with the number of the cloud as a second input
vae:    a code of 16 numbers for the clothes (sigma = 0.1), and a judge: a classifier that has seen the true pictures only
clip:   pictures and sentences ("a dark coat") in one space; pairs of word and kind that were left out of the training
twins:  the same loss without any words: two changed copies of one picture; then few labels
latent: diffusion on the codes, steered by the vector of the sentence; guidance"""
import json, math, os, sys, time
import numpy as np
import torch
from torch import nn
import torchvision
torch.set_num_threads(int(os.environ.get("NT", 1))); F = nn.functional
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch19_results.json"); DATA = os.environ.get("DATA", "data"); TMP = os.environ.get("TMPW", "/tmp"); FIG = os.path.join(HERE, "ch19_steer.npz")
def save(k, v): r = json.load(open(OUT)); r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
def load(k): return json.load(open(OUT)).get(k, {})
def keep(**kw): d = dict(np.load(FIG)) if os.path.exists(FIG) else {}; d.update(kw); np.savez_compressed(FIG, **d)
def down(params, lr, N): o = torch.optim.Adam(params, lr); return o, torch.optim.lr_scheduler.CosineAnnealingLR(o, N)
def step(E, o, c): o.zero_grad(); E.backward(); o.step(); c.step()


# ---- the ring --------------------------------------------------------------------------------------------------------------------------
def walk(eps, a, steps, n, d, chance, e0=None):
    """a: share of the picture at t = 1..T.  From t to the next chosen t' in one step; chance = 1: DDPM, 0: DDIM"""
    T = len(a); ts = np.unique(np.linspace(1, T, steps).round().astype(int))[::-1]; x = torch.randn(n, d) if e0 is None else e0
    for t, u in zip(ts, [*ts[1:], 0]):
        A, B = a[t - 1], a[u - 1] if u else torch.tensor(1.); e = eps(x, torch.full((n,), t - 1)); x0 = (x - (1 - A).sqrt() * e) / A.sqrt()
        s = chance * ((1 - B) / (1 - A) * (1 - A / B)).clamp(min=0).sqrt(); x = B.sqrt() * x0 + (1 - B - s ** 2).clamp(min=0).sqrt() * e + s * torch.randn_like(x)
    return x


def ring():
    from ch19_ring import Noise, data, score, mlp, C, SD
    R = {"steps": {}, "label": []}
    for sched in ("line", "cosine"):
        for seed in range(5):
            T = 100; b = torch.linspace(1e-3, .12, T); a = torch.cumprod(1 - b, 0) if sched == "line" else torch.cos((torch.arange(1, T + 1) / T) * math.pi / 2 * .99) ** 2
            torch.manual_seed(seed); m = Noise(T); o, c = down(m.parameters(), 1e-3, 6000)
            for i in range(6000): x = data(256); t = torch.randint(T, (256,)); e = torch.randn_like(x); step(((e - m(a[t, None].sqrt() * x + (1 - a[t, None]).sqrt() * e, t)) ** 2).sum(1).mean(), o, c)
            with torch.no_grad():
                for k in (100, 50, 20, 10, 5):
                    for ch in (1, 0): torch.manual_seed(50 + seed); r = score(walk(m, a, k, 4000, 2, ch)); R["steps"].setdefault("%s %d %d" % (sched, k, ch), []).append([r["good"], r["clouds"], min(r["share"]), max(r["share"])])
            print(sched, seed, {k: round(v[-1][0], 2) for k, v in R["steps"].items() if k.startswith(sched)}, flush=True)
    for seed in range(5):                                                                                       # GAN with a label
        torch.manual_seed(seed); G, D = mlp(10, 2), mlp(10, 1); p = torch.optim.Adam(G.parameters(), 1e-3, betas=(.5, .9)); q = torch.optim.Adam(D.parameters(), 1e-3, betas=(.5, .9)); s = F.softplus; H = torch.eye(8)
        for i in range(6000):
            k = torch.randint(8, (256,)); x = C[k] + SD * torch.randn(256, 2); f = G(torch.cat([torch.randn(256, 2), H[k]], 1)); E = (s(-D(torch.cat([x, H[k]], 1))) + s(D(torch.cat([f.detach(), H[k]], 1)))).mean(); q.zero_grad(); E.backward(); q.step()
            k = torch.randint(8, (256,)); E = s(-D(torch.cat([G(torch.cat([torch.randn(256, 2), H[k]], 1)), H[k]], 1))).mean(); p.zero_grad(); E.backward(); p.step()
        with torch.no_grad(): k = torch.randint(8, (4000,)); x = G(torch.cat([torch.randn(4000, 2), H[k]], 1)); r = score(x); right = ((torch.cdist(x, C).min(1)[0] < 3 * SD) & (torch.cdist(x, C).argmin(1) == k)).float().mean().item(); width = [x[k == j].std(0).mean().item() for j in range(8)]
        R["label"].append([r["good"], r["clouds"], min(r["share"]), max(r["share"]), right, min(width), max(width)]); print("label", R["label"][-1], flush=True)
    save("steer_ring", R)


# ---- the clothes ---------------------------------------------------------------------------------------------------------------------------
KIND = ["T-shirt", "pair of trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"]; TONE = ["bright", "grey", "dark"]
OUTSIDE = [(0, 4), (2, 0), (1, 8), (0, 7), (2, 3), (1, 2)]                                                       # (tone, kind): never seen together in the training of clip and latent
def clothes():
    a, b = (torchvision.datasets.FashionMNIST(DATA, train=t, download=True) for t in (True, False)); return a.data[:, None] / 255., a.targets, b.data[:, None] / 255., b.targets
def light(X): m = X > .05; return (X * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp(min=1)                    # mean value of the piece of clothing, not of the background; in these data a high value is a dark cloth
def tone(X): g = light(X); return (g > .45).long() + (g > .68).long()
def coder(a, d, h=512): return nn.Sequential(nn.Linear(a, h), nn.ReLU(), nn.Linear(h, 128), nn.ReLU(), nn.Linear(128, d))
def decoder(d, a, h=512): return nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, h), nn.ReLU(), nn.Linear(h, a), nn.Sigmoid())
def cnn(d, w=24): return nn.Sequential(nn.Conv2d(1, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(w, 2 * w, 3, padding=1), nn.BatchNorm2d(2 * w), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(2 * w, 4 * w, 3, padding=1), nn.BatchNorm2d(4 * w), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, d))


def judge(X, y, Xt, yt):
    f = TMP + "/judge.pt"; torch.manual_seed(0); m = cnn(10)
    if os.path.exists(f): m.load_state_dict(torch.load(f)); return m.eval()
    N = 6 * 468; o, c = down(m.parameters(), 2e-3, N); t = time.time()
    for i in range(N): j = torch.randint(len(X), (128,)); step(F.cross_entropy(m(X[j]), y[j]), o, c)
    m.eval(); torch.save(m.state_dict(), f)
    with torch.no_grad(): print("judge", (torch.cat([m(x).argmax(1) for x in Xt.split(500)]) == yt).float().mean().item(), "%.0fs" % (time.time() - t), flush=True)
    return m


def vae(X, s=.1, d=16, epochs=15):
    f = TMP + "/vae%g.pt" % s; torch.manual_seed(0); E, G = coder(784, 2 * d), decoder(d, 784)
    if os.path.exists(f): a, b = torch.load(f); E.load_state_dict(a); G.load_state_dict(b); return E, G
    N = epochs * 468; o, c = down([*E.parameters(), *G.parameters()], 1e-3, N)
    for i in range(N): x = X[torch.randint(len(X), (128,))].flatten(1); mu, lv = E(x).chunk(2, 1); z = mu + torch.exp(lv / 2) * torch.randn_like(mu); step((((x - G(z)) ** 2).sum(1) / (2 * s * s) + .5 * (lv.exp() + mu ** 2 - 1 - lv).sum(1)).mean(), o, c)
    torch.save((E.state_dict(), G.state_dict()), f); return E, G


def table():
    X, y, Xt, yt = clothes(); t = tone(X); print("tones", torch.bincount(t)); print(torch.stack([torch.bincount(t[y == k], minlength=3) for k in range(10)])); judge(X, y, Xt, yt); E, G = vae(X)
    with torch.no_grad(): print("vae error", ((G(E(Xt.flatten(1)).chunk(2, 1)[0]) - Xt.flatten(1)) ** 2).mean().item())


# ---- pictures and sentences ----------------------------------------------------------------------------------------------------------------
WORDS = ["a", "photograph", "of", *TONE, *sorted({w for k in KIND for w in k.split()})]; NO = {w: i for i, w in enumerate(WORDS)}
def ids(t, k): return [NO[w] for w in "a photograph of a".split() + [TONE[t]] * (t >= 0) + KIND[k].split()]
class Reader(nn.Module):
    """sentence -> vector of length one: mean of learned word vectors, then two layers"""
    def __init__(s, d=32): super().__init__(); s.e = nn.EmbeddingBag(len(WORDS), 64, mode="mean"); s.f = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, d))
    def forward(s, L): return F.normalize(s.f(s.e(torch.tensor([i for l in L for i in l]), torch.tensor(np.cumsum([0] + [len(l) for l in L[:-1]])))), dim=1)
def pairs(U, V, logt):
    """row i of U belongs to row i of V: cross-entropy along the rows and along the columns"""
    S = U @ V.T * logt.exp().clamp(max=100); k = torch.arange(len(U)); return (F.cross_entropy(S, k) + F.cross_entropy(S.T, k)) / 2
ALL = [(t, k) for t in range(3) for k in range(10)]; SEEN = [p for p in ALL if p not in OUTSIDE]


def reader(seed, X, y, N=4000):
    f = TMP + "/clip%d.pt" % seed; torch.manual_seed(seed); I, W, u = cnn(32), Reader(), nn.Parameter(torch.tensor(2.))
    if os.path.exists(f): a, b, c = torch.load(f); I.load_state_dict(a); W.load_state_dict(b); u.data = c; return I.eval(), W.eval(), u
    t = tone(X); J = [torch.nonzero((t == a) & (y == b))[:, 0] for a, b in SEEN]; L = [ids(a, b) for a, b in SEEN]; o, c = down([*I.parameters(), *W.parameters(), u], 2e-3, N); q = time.time()
    for i in range(N): j = torch.stack([J[k][torch.randint(len(J[k]), (2,))] for k in range(len(SEEN))]); step(pairs(F.normalize(I(X[j[:, 0]]), dim=1), W(L), u), o, c)          # each sentence once in a batch
    print("clip", seed, "%.0fs" % (time.time() - q), "temperature", 1 / u.exp().item(), flush=True); torch.save((I.state_dict(), W.state_dict(), u.data), f); return I.eval(), W.eval(), u


def clip():
    X, y, Xt, yt = clothes(); t = tone(Xt); code = t * 10 + yt; R = {"runs": []}; out = torch.tensor([a * 10 + b for a, b in OUTSIDE]); new = torch.isin(code, out); R["share"] = new.float().mean().item()
    for seed in range(3):
        I, W, u = reader(seed, X, y)
        with torch.no_grad():
            V = torch.cat([F.normalize(I(x), dim=1) for x in Xt.split(500)]); S = V @ W([ids(a, b) for a, b in ALL]).T; p = S.argmax(1); K = V @ W([ids(-1, b) for b in range(10)]).T
        r = dict(seen=(p == code)[~new].float().mean().item(), new=(p == code)[new].float().mean().item(), newkind=(p % 10 == yt)[new].float().mean().item(), newtone=(p // 10 == t)[new].float().mean().item(), kind=(K.argmax(1) == yt).float().mean().item(), temperature=1 / u.exp().item())
        r["search"] = [(code[S[:, a * 10 + b].topk(10)[1]] == a * 10 + b).float().mean().item() for a, b in OUTSIDE]; R["runs"].append(r); print(r, flush=True); save("clip", R)
        if seed == 0: keep(clip=np.stack([Xt[S[:, a * 10 + b].topk(8)[1], 0].numpy() for a, b in OUTSIDE]))


def change(x):
    """a copy that shows the same thing: other part, mirrored, other light"""
    n = len(x); s = torch.rand(n) * .4 + .6; m = torch.where(torch.rand(n) < .5, -1., 1.); T = torch.zeros(n, 2, 3); T[:, 0, 0] = s * m; T[:, 1, 1] = s; T[:, :, 2] = (torch.rand(n, 2) * 2 - 1) * (1 - s)[:, None]
    return (F.grid_sample(x, F.affine_grid(T, x.shape, align_corners=False), align_corners=False) * (torch.rand(n, 1, 1, 1) * .8 + .6) + .1 * torch.randn(n, 1, 1, 1)).clamp(0, 1)


def twins(epochs=5, B=256):
    X, y, Xt, yt = clothes(); R = load("twins")
    def feature(m, X):
        with torch.no_grad(): return torch.cat([m[:-1](x) for x in X.split(500)])
    def linear(A, B, a, b): m, s = A.mean(0), A.std(0) + 1e-3; from sklearn.linear_model import LogisticRegression as L; return 1 - L(C=.1, max_iter=2000).fit((A - m) / s, a).score((B - m) / s, b)
    for seed in range(3):
        if str(seed) in R: continue
        torch.manual_seed(seed); m = cnn(32); f = TMP + "/twins%d.pt" % seed; t = time.time()
        if os.path.exists(f): m.load_state_dict(torch.load(f))
        else:
            u = nn.Parameter(torch.tensor(1.6)); N = epochs * (len(X) // B); o, c = down([*m.parameters(), u], 2e-3, N)
            for i in range(N):
                x = X[torch.randint(len(X), (B,))]; Z = F.normalize(m(torch.cat([change(x), change(x)])), dim=1); step(pairs(Z[:B], Z[B:], u), o, c)
                if i % 200 == 0: print(seed, i, "%.0fs" % (time.time() - t), flush=True)
            torch.save(m.state_dict(), f)
        m.eval(); A, At = feature(m, X), feature(m, Xt); torch.manual_seed(1000 + seed); r0 = cnn(10); [r0(X[torch.randint(len(X), (128,))]) for _ in range(20)]; r0.eval(); Q, Qt = feature(r0, X), feature(r0, Xt); r = {}
        for n in (5, 20, 100):
            g = np.random.default_rng(seed); j = np.concatenate([g.choice(np.flatnonzero((y == k).numpy()), n, False) for k in range(10)]); r[n] = dict(twins=linear(A[j], At, y[j], yt), random=linear(Q[j], Qt, y[j], yt), pixels=linear(X[j].flatten(1), Xt.flatten(1), y[j], yt))
            torch.manual_seed(seed); s = cnn(10); o, c = down(s.parameters(), 2e-3, 400)
            for i in range(400): k = torch.randint(len(j), (64,)); step(F.cross_entropy(s(change(X[j][k])), y[j][k]), o, c)
            s.eval()
            with torch.no_grad(): r[n]["start"] = 1 - (torch.cat([s(x).argmax(1) for x in Xt.split(500)]) == yt).float().mean().item()
            print(seed, n, {a: round(b, 3) for a, b in r[n].items()}, flush=True)
        R[str(seed)] = r; save("twins", R)


# ---- diffusion on the codes --------------------------------------------------------------------------------------------------------------------
class Steer(nn.Module):
    def __init__(s, d=16, c=32, h=384):
        super().__init__(); s.w = 2. ** torch.arange(8); s.c = c; s.i = nn.Linear(d + 16 + c + 1, h); s.f = nn.ModuleList([nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(3)]); s.o = nn.Linear(h, d)
    def forward(s, x, t, v):
        """v: vector of the sentence, or None: draw anything"""
        u = t[:, None] * s.w * math.pi / 2; v = torch.zeros(len(x), s.c + 1) if v is None else v; h = s.i(torch.cat([x, u.sin(), u.cos(), v], 1))
        for f in s.f: h = h + f(h)
        return s.o(F.silu(h))
def with_one(v): return torch.cat([v, torch.ones(len(v), 1)], 1)


def latent(N=20000, T=200):
    X, y, Xt, yt = clothes(); J = judge(X, y, Xt, yt); E, G = vae(X); a = torch.cos(torch.arange(1, T + 1) / T * math.pi / 2 * .99) ** 2; t0 = tone(X); code = t0 * 10 + y; out = torch.tensor([p * 10 + q for p, q in OUTSIDE]); use = ~torch.isin(code, out); R = load("latent")
    with torch.no_grad(): Z = torch.cat([E(x.flatten(1)).chunk(2, 1)[0] for x in X.split(1000)]); m, s = Z.mean(0), Z.std(0); Z = ((Z - m) / s)[use]; code = code[use]
    def look(z):
        with torch.no_grad(): x = G(z * s + m).view(-1, 1, 28, 28); p = J(x).softmax(1); return x, p.max(1)[0], p.argmax(1), tone(x)
    with torch.no_grad(): p = torch.cat([J(x).softmax(1).max(1)[0] for x in Xt.split(500)]); R["sure true"] = (p > .9).float().mean().item(); zt = (E(Xt.flatten(1)).chunk(2, 1)[0] - m) / s; R["sure copy"] = (look(zt)[1] > .9).float().mean().item(); torch.manual_seed(5); R["sure normal"] = (look((torch.randn(5000, 16) - m) / s)[1] > .9).float().mean().item(); C0 = torch.linalg.cholesky(torch.cov(Z.T)); R["sure fitted"] = (look(torch.randn(5000, 16) @ C0.T)[1] > .9).float().mean().item(); xn = look((torch.randn(24, 16) - m) / s)[0]
    print({k: v for k, v in R.items() if k.startswith("sure")}, flush=True); dist = lambda x: torch.pdist(x.flatten(1)).mean().item()
    for seed in range(3):
        I, W, u = reader(seed, X, y); V = W([ids(p, q) for p, q in ALL]).detach(); f = TMP + "/steer%d.pt" % seed; torch.manual_seed(seed); e = Steer(); q = time.time()
        if os.path.exists(f): e.load_state_dict(torch.load(f))
        else:
            o, c = down(e.parameters(), 1e-3, N)
            for i in range(N):
                j = torch.randint(len(Z), (256,)); t = torch.randint(T, (256,)); n = torch.randn(256, 16); v = with_one(V[code[j]]) * (torch.rand(256, 1) > .1); step(((n - e(a[t, None].sqrt() * Z[j] + (1 - a[t, None]).sqrt() * n, (t + 1) / T, v)) ** 2).sum(1).mean(), o, c)
            torch.save(e.state_dict(), f); print("trained", seed, "%.0fs" % (time.time() - q), flush=True)
        r = {}
        with torch.no_grad():
            for k in (200, 20, 10, 5): torch.manual_seed(5); x, p, _, _ = look(walk(lambda x, t: e(x, (t + 1) / T, None), a, k, 5000, 16, 0)); r["free %d" % k] = (p > .9).float().mean().item(); xf = x[:24] if k == 20 else None if k == 200 else xf
            for g in (0, 1, 2, 4, 8):
                B = {}
                for name, L in (("seen", SEEN), ("new", OUTSIDE)):
                    ok = []; var = []
                    for p0, k0 in L:
                        v = with_one(V[[p0 * 10 + k0]].expand(200, -1)); torch.manual_seed(5); x, p, k, to = look(walk(lambda x, t: (1 - g) * e(x, (t + 1) / T, None) + g * e(x, (t + 1) / T, v), a, 20, 200, 16, 0)); ok.append([(k == k0).float().mean().item(), (to == p0).float().mean().item(), ((k == k0) & (to == p0)).float().mean().item(), (p > .9).float().mean().item()]); true = X[(t0 == p0) & (y == k0)][:200]; var.append(dist(x) / dist(true))
                        if seed == 0 and name == "new" and g in (1, 4): keep(**{"ask_%d_%d_%d" % (g, p0, k0): x[:8, 0].numpy()})
                    B[name] = [*np.mean(ok, 0).tolist(), float(np.mean(var))]
                r["w%d" % g] = B; print(seed, g, {k: np.round(v, 3) for k, v in B.items()}, flush=True)
        if seed == 0: keep(normal=xn[:, 0].numpy(), free=xf[:, 0].numpy())
        print({k: v for k, v in r.items() if k[0] == "f"}, flush=True); R[str(seed)] = r; save("latent", R)


if __name__ == "__main__":
    for k in sys.argv[1:]: globals()[k]()
