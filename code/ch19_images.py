"""Chapter 19, experiments with pictures.   python3 ch19_images.py [auto vae crack]
auto: principal components against autoencoders, clothes;  vae: the width sigma of the decoder;  crack: walls without cracks as the only teacher"""
import io, json, os, sys, time, zipfile
import numpy as np
import torch
from torch import nn
import torchvision
torch.set_num_threads(int(os.environ.get("NT", 1)))
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch19_results.json"); DATA = os.environ.get("DATA", "data"); FIG = os.path.join(HERE, "ch19_pictures.npz")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
def done(k): return json.load(open(OUT)).get(k, {}) if os.path.exists(OUT) else {}
def keep(**kw): d = dict(np.load(FIG)) if os.path.exists(FIG) else {}; d.update(kw); np.savez_compressed(FIG, **d)
def clothes():
    a, b = (torchvision.datasets.FashionMNIST(DATA, train=t, download=True) for t in (True, False)); return a.data.flatten(1) / 255., b.data.flatten(1) / 255., b.targets
def coder(a, d, h=512): return nn.Sequential(nn.Linear(a, h), nn.ReLU(), nn.Linear(h, 128), nn.ReLU(), nn.Linear(128, d))
def decoder(d, a, h=512): return nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, h), nn.ReLU(), nn.Linear(h, a), nn.Sigmoid())


def fit(params, loss, X, epochs, bs=128, lr=1e-3):
    o = torch.optim.Adam(params, lr); N = epochs * (len(X) // bs); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, N)
    for e in range(epochs):
        p = torch.randperm(len(X))
        for i in range(len(X) // bs): E = loss(X[p[i * bs:(i + 1) * bs]]); o.zero_grad(); E.backward(); o.step(); s.step()


def auto():
    X, Xt, yt = clothes(); m = X.mean(0); V = torch.linalg.svd(X - m, full_matrices=False)[2]; D = done('auto')
    for d in (2, 8, 32):
        if str(d) in D: continue
        P = V[:d]; Rp = m + (Xt - m) @ P.T @ P; r = {"pca": ((Rp - Xt) ** 2).mean().item(), "auto": []}
        for seed in range(3):
            t = time.time(); torch.manual_seed(seed); E, G = coder(784, d), decoder(d, 784); fit([*E.parameters(), *G.parameters()], lambda x: ((G(E(x)) - x) ** 2).mean(), X, 10)
            with torch.no_grad():
                Z = E(Xt); R = G(Z); r["auto"].append(((R - Xt) ** 2).mean().item())
                if seed == 0:
                    Zt = E(X); S = torch.linalg.cholesky(torch.cov(Zt.T)); torch.manual_seed(7); z = Zt.mean(0) + torch.randn(16, d) @ S.T; z0 = torch.randn(16, d); keep(**{f"pca{d}": Rp[:10].numpy(), f"auto{d}": R[:10].numpy(), f"autonew{d}": G(z).numpy(), f"autonew0{d}": G(z0).numpy(), "real": Xt[:10].numpy()}); r["codes"] = [Zt.mean(0)[:4].tolist(), Zt.std(0)[:4].tolist()]
            print(d, seed, "%.0fs" % (time.time() - t), round(r["pca"], 4), round(r["auto"][-1], 4), flush=True)
        D[str(d)] = r; save("auto", D)


def vae():
    X, Xt, yt = clothes(); D = done('vae')
    for dz, s in ((16, 0.05), (16, 0.1), (16, 0.2), (16, 0.5), (16, 1.0), (2, 0.2)):
        for seed in range(len(D.get(f"{dz}_{s}", [])), 1 if dz == 2 else 3):
            t = time.time(); torch.manual_seed(seed); E, G = coder(784, 2 * dz), decoder(dz, 784)
            def parts(x):
                mu, lv = E(x).chunk(2, 1); z = mu + torch.exp(lv / 2) * torch.randn_like(mu); return ((x - G(z)) ** 2).sum(1), 0.5 * (lv.exp() + mu ** 2 - 1 - lv)
            def loss(x): a, k = parts(x); return (a / (2 * s * s)).mean() + k.sum(1).mean()
            fit([*E.parameters(), *G.parameters()], loss, X, 10)
            with torch.no_grad():
                a, k = parts(Xt); r = dict(mse=(a.mean() / 784).item(), kl=k.sum(1).mean().item(), active=int((k.mean(0) > 0.1).sum()), elbo=(-(a / (2 * s * s)).mean() - k.sum(1).mean() - 392 * np.log(2 * np.pi * s * s)).item())
                if seed == 0:
                    torch.manual_seed(7); keep(**{f"new_{dz}_{s}": G(torch.randn(16, dz)).numpy(), f"rec_{dz}_{s}": G(E(Xt[:10]).chunk(2, 1)[0]).numpy()})
                    if dz == 2: q = torch.distributions.Normal(0, 1).icdf(torch.linspace(0.04, 0.96, 12)); g = torch.stack([q.repeat(12), q.flip(0).repeat_interleave(12)], 1); keep(plane=G(g).numpy(), codes=E(Xt[:3000]).chunk(2, 1)[0].numpy(), labels=yt[:3000].numpy())
            D.setdefault(f"{dz}_{s}", []).append(r); print(dz, s, seed, "%.0fs" % (time.time() - t), {a: round(b, 4) for a, b in r.items()}, flush=True); save("vae", D)


def auc(a, b): from scipy.stats import rankdata; r = rankdata(np.r_[a, b]); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b))


def true():
    X, Xt, yt = clothes(); keep(true=Xt[20:36].numpy())


def crack():
    """walls.zip: 2,000 pictures without and 2,000 with a crack, no copies (Chapter 16). Only 1,500 without a crack are used for the training."""
    from PIL import Image
    z = zipfile.ZipFile(os.environ["WALLS"]); N = sorted(n for n in z.namelist() if n.endswith(".jpg")); P = np.stack([np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L").resize((56, 56), Image.BOX), "float32") / 255 for n in N]); y = np.array(["positive" in n for n in N])
    D = []
    for seed in range(3):
        q = np.random.default_rng(seed); neg, pos = q.permutation(np.where(~y)[0]), q.permutation(np.where(y)[0]); tr, te0, te1 = neg[:1500], neg[1500:], pos[:500]; F = torch.tensor(P).flatten(1); X = F[tr]; m = X.mean(0); r = {}
        torch.manual_seed(seed); E, G = coder(3136, 16), decoder(16, 3136); fit([*E.parameters(), *G.parameters()], lambda x: ((G(E(x)) - x) ** 2).mean(), X, 60, bs=50)
        V = torch.linalg.svd(X - m, full_matrices=False)[2][:16]
        with torch.no_grad(): S = {"auto": lambda x: ((G(E(x)) - x) ** 2).mean(1), "pca": lambda x: ((m + (x - m) @ V.T @ V - x) ** 2).mean(1), "spread": lambda x: x.std(1), "darkest": lambda x: -x.quantile(0.01, 1)}; W = {k: (f(F[te1]).numpy(), f(F[te0]).numpy(), f(X).numpy()) for k, f in S.items()}
        for k, (a, b, c) in W.items(): t = np.quantile(b[:250], 0.95); r[k] = dict(auc=auc(a, b), found=float((a > t).mean()), false=float((b[250:] > t).mean()), train=float(c.mean()), new=float(b.mean()))
        if seed == 0:
            a, b, _ = W["auto"]; i = np.r_[te0[np.argsort(b)[[50, 250, 490]]], te1[np.argsort(a)[[10, 250, 450]]]]
            with torch.no_grad(): keep(wall=P[i], wallback=G(E(F[i])).numpy().reshape(-1, 56, 56)); r["scores"] = [np.histogram(v, 30, (0, 0.02))[0].tolist() for v in (b, a)]
        D.append(r); print(seed, {k: {a: round(b, 4) for a, b in v.items()} for k, v in r.items() if k != "scores"}, flush=True); save("crack", D)


if __name__ == "__main__":
    for p in sys.argv[1:] or ["auto", "vae"]: globals()[p]()
