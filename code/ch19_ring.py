"""Chapter 19: three generative models learn the same points in the plane, eight small clouds on a circle.
Good sample: nearer than 3 standard deviations to a centre. Found cloud: at least 1% of the samples.
Run: python3 ch19_ring.py [vae gan diff]"""
import json, math, os, sys, time
import torch
from torch import nn
torch.set_num_threads(int(os.environ.get("NT", 1)))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch19_results.json")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)

SD, R = 0.1, 2.0; ang = torch.arange(8) * math.pi / 4; C = R * torch.stack([torch.cos(ang), torch.sin(ang)], 1)
def data(n): return C[torch.randint(8, (n,))] + SD * torch.randn(n, 2)
def mlp(a, b, h=128, act=nn.ReLU): return nn.Sequential(nn.Linear(a, h), act(), nn.Linear(h, h), act(), nn.Linear(h, h), act(), nn.Linear(h, b))
def score(x): d, k = torch.cdist(x, C).min(1); g = d < 3 * SD; p = torch.bincount(k[g], minlength=8) / len(x); return dict(good=g.float().mean().item(), clouds=int((p >= 0.01).sum()), share=p.tolist())


def vae(N=6000, s=SD, dz=2, beta=1.):
    enc, dec = mlp(2, 2 * dz), mlp(dz, 2); o = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, N)
    for i in range(N):
        x = data(256); mu, lv = enc(x).chunk(2, 1); z = mu + torch.exp(lv / 2) * torch.randn_like(mu); rec = ((x - dec(z)) ** 2).sum(1) / (2 * s * s); kl = 0.5 * (lv.exp() + mu ** 2 - 1 - lv).sum(1)
        E = (rec + beta * kl).mean(); o.zero_grad(); E.backward(); o.step(); sch.step()
    with torch.no_grad(): z = torch.randn(4000, dz); return dec(z) + s * torch.randn(4000, 2)


def gan(N=6000, dz=2, trace=None, first=False):                                        # first: the loss ln(1 - D) of the original game
    G, D = mlp(dz, 2), mlp(2, 1); a = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.9)); b = torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.9)); bce = nn.functional.softplus
    for i in range(N):
        x, f = data(256), G(torch.randn(256, dz)); E = (bce(-D(x)) + bce(D(f.detach()))).mean(); b.zero_grad(); E.backward(); b.step()
        u = D(G(torch.randn(256, dz))); F = (-bce(u) if first else bce(-u)).mean(); a.zero_grad(); F.backward(); a.step()
        if trace is not None and (i + 1) % 250 == 0:
            with torch.no_grad(): trace.append(score(G(torch.randn(4000, dz)))["clouds"])
    with torch.no_grad(): return G(torch.randn(4000, dz))


class Noise(nn.Module):
    def __init__(s, T): super().__init__(); s.f = mlp(2 + 16, 2, act=nn.SiLU); s.T = T; s.w = 2. ** torch.arange(8)
    def forward(s, x, t): u = (t / s.T)[:, None] * s.w * math.pi / 2; return s.f(torch.cat([x, u.sin(), u.cos()], 1))


def diffusion(N=6000, T=100, path=None):
    b = torch.linspace(1e-3, 0.12, T); a = torch.cumprod(1 - b, 0); m = Noise(T); o = torch.optim.Adam(m.parameters(), 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, N)
    for i in range(N):
        x = data(256); t = torch.randint(T, (256,)); e = torch.randn_like(x); xt = a[t, None].sqrt() * x + (1 - a[t, None]).sqrt() * e; E = ((e - m(xt, t)) ** 2).sum(1).mean(); o.zero_grad(); E.backward(); o.step(); sch.step()
    with torch.no_grad():
        x = torch.randn(4000, 2)
        for t in range(T - 1, -1, -1):
            if path is not None and t + 1 in path: path[t + 1] = x[:600].clone()
            x = (x - b[t] / (1 - a[t]).sqrt() * m(x, torch.full((4000,), t))) / (1 - b[t]).sqrt() + (b[t].sqrt() * torch.randn_like(x) if t else 0)
    return x


if __name__ == "__main__":
    torch.manual_seed(99); print("data", score(data(100000)))
    for k in sys.argv[1:] or ["vae", "gan", "diff"]:
        D = []
        for seed in range(5):
            torch.manual_seed(seed); t = time.time(); tr = []; P = {100: 0, 50: 0, 20: 0, 5: 0}
            x = {"vae": vae, "gan": lambda: gan(trace=tr), "first": lambda: gan(trace=tr, first=True), "diff": lambda: diffusion(path=P)}[k](); r = score(x); r["points"] = [[round(v, 3) for v in q] for q in x[:600].tolist()] if seed == 0 else None; r["trace"] = tr
            if k == "diff" and seed == 0: r["path"] = {str(q): [[round(v, 3) for v in w] for w in p.tolist()] for q, p in P.items()}
            D.append(r); print(k, seed, "%.0fs" % (time.time() - t), round(r["good"], 3), r["clouds"], [round(v, 2) for v in r["share"]], tr, flush=True); save("ring_" + k, D)
