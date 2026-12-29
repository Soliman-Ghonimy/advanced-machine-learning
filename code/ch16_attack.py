"""Chapter 16: small changes that fool the network for cracks, and a training against them.
Data: crack112.zip and ResNet-18 as in ch16_cracks.py.  python3 ch16_attack.py crack112.zip resnet18-f37072fd.pth attack | wrong | dream | picture
The network is fine-tuned on 500 pictures of each kind (attack) or 50 (wrong); pixels lie between 0 and 1, eps is given in 1/255."""
import io, json, os, sys, time, zipfile
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18
torch.set_num_threads(int(os.environ.get("NT", 2))); F = nn.functional
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch16_results.json"); TMP = os.environ.get("TMPW", "/tmp")
def save(k, v): r = json.load(open(OUT)); r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
def load(k): return json.load(open(OUT)).get(k, {})
M, S = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]


def read(f):
    z = zipfile.ZipFile(f); N = sorted(z.namelist()); y = torch.tensor([int(n.startswith("positive")) for n in N])
    return torch.tensor(np.stack([np.asarray(Image.open(io.BytesIO(z.read(n)))) for n in N])).permute(0, 3, 1, 2).float() / 255, y, N


class Net(nn.Module):
    """takes pixels between 0 and 1"""
    def __init__(s, W): super().__init__(); s.m = resnet18(weights=None); s.m.load_state_dict(W); s.m.fc = nn.Linear(512, 2)
    def forward(s, x): return s.m((x - M) / S)


def slope(m, x, y): x = x.detach().requires_grad_(); return torch.autograd.grad(F.cross_entropy(m(x), y, reduction="sum"), x)[0]
def one(m, x, y, e): return (x + e * slope(m, x, y).sign()).clamp(0, 1)                                                      # fast gradient sign method
def many(m, x, y, e, n=10, start=False):                                                                                   # small steps, back into the cube each time
    q = x + e * (2 * torch.rand_like(x) - 1) if start else x
    for _ in range(n): q = q + max(e / 4, 1 / 1020) * slope(m, q, y).sign(); q = torch.min(torch.max(q, x - e), x + e).clamp(0, 1)
    return q.detach()


def split(seed, n): g = np.random.default_rng(seed); c = [g.permutation(2000) + 2000 * k for k in (0, 1)]; return torch.tensor(np.r_[c[0][:n], c[1][:n]]), torch.tensor(np.r_[c[0][1000:], c[1][1000:]])
def fit(m, X, y, eps=0, steps=200):
    """eps > 0: every batch is attacked with one step before it is learned"""
    o = torch.optim.Adam([{"params": [p for n, p in m.named_parameters() if ".fc" not in n], "lr": 1e-4}, {"params": m.m.fc.parameters(), "lr": 1e-3}]); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps); m.train()
    for i in range(steps):
        j = torch.randint(len(X), (16,)); f = X[j].flip(3) if i % 2 else X[j]
        if eps: m.eval(); f = many(m, f, y[j], eps, 2, True); m.train()
        E = F.cross_entropy(m(f), y[j]); o.zero_grad(); E.backward(); o.step(); s.step()
    return m.eval()


def error(m, X, y, change=None):
    r = []
    for x, t in zip(X.split(100), y.split(100)):
        x = change(x, t) if change else x
        with torch.no_grad(): r.append(m(x).argmax(1) != t)
    r = torch.cat(r).float(); return [r.mean().item(), r[y == 1].mean().item(), r[y == 0].mean().item()]


def attack(X, y, W):
    R = load("attack")
    for seed in range(3):
        tr, te = split(seed, 500); g = np.random.default_rng(seed); te = te[torch.tensor(np.r_[g.choice(1000, 200, False), 1000 + g.choice(1000, 200, False)])]; A, b = X[te], y[te]
        for way in ("plain", "hard"):
            k = "%s%d" % (way, seed)
            if k in R: continue
            t = time.time(); f = "%s/attack_%s.pt" % (TMP, k); torch.manual_seed(seed); m = Net(W)
            if os.path.exists(f): m.load_state_dict(torch.load(f)); m.eval()
            else: fit(m, X[tr], y[tr], 4 / 255 if way == "hard" else 0); torch.save(m.state_dict(), f)
            print(k, "trained %.0fs" % (time.time() - t), flush=True); r = dict(clean=error(m, A, b))
            for e in (1, 2, 4):
                torch.manual_seed(1); r["noise%d" % e] = error(m, A, b, lambda x, t: (x + e / 255 * (2 * torch.randint(2, x.shape) - 1)).clamp(0, 1)); r["one%d" % e] = error(m, A, b, lambda x, t: one(m, x, t, e / 255)); r["many%d" % e] = error(m, A, b, lambda x, t: many(m, x, t, e / 255))
            for q in (.7, .5): r["dark%g" % q] = error(m, A, b, lambda x, t: x * q)
            R[k] = r; save("attack", R); print({a: round(v[0], 3) for a, v in r.items()}, "%.0fs" % (time.time() - t), flush=True)


def wrong(X, y, W):
    """error analysis: which test pictures are wrong after training on 50 of each kind"""
    N = read(sys.argv[1])[2]; R = {}
    for seed in range(3):
        tr, te = split(seed, 50); torch.manual_seed(seed); m = fit(Net(W), X[tr], y[tr])
        with torch.no_grad(): p = torch.cat([m(x).softmax(1)[:, 1] for x in X[te].split(200)])
        j = torch.nonzero((p > .5).long() != y[te])[:, 0]; R[seed] = [[N[te[i]], round(p[i].item(), 3)] for i in j]; print(seed, len(j) / len(te), R[seed], flush=True)
    save("wrong", R)


def dream(X, y, W):
    """from grey noise to a picture that the network calls a crack with certainty"""
    m = Net(W); m.load_state_dict(torch.load(TMP + "/attack_plain0.pt")); m.eval(); torch.manual_seed(0); x = (.6 + .05 * torch.randn(1, 3, 112, 112)).clamp(0, 1); t = torch.tensor([1]); P = []
    for i in range(12):
        with torch.no_grad(): P.append(m(x).softmax(1)[0, 1].item())
        g = slope(m, x, t); x = (x - .02 * g / g.abs().max().clamp(min=1e-20)).clamp(0, 1)
    print(P); save("dream", P); np.savez_compressed(HERE + "/ch16_dream.npz", x=x[0].permute(1, 2, 0).numpy()); return x


def picture(X, y, W):
    """for the figure: a crack, the change (one grey level at most), the result; and a sound wall made a crack"""
    m = Net(W); m.load_state_dict(torch.load(TMP + "/attack_plain0.pt")); m.eval(); te = split(0, 500)[1]; k = torch.stack([te[1003], te[7]]); x, t = X[k], y[k]; q = (many(m, x, t, 1 / 255) * 255).round() / 255
    with torch.no_grad(): p = torch.cat([m(x), m(q)]).softmax(1)[:, 1].tolist()
    print(p, (q - x).abs().max().item() * 255, ((q - x) != 0).float().mean().item()); save("picture", p); np.savez_compressed(HERE + "/ch16_fool.npz", x=(x * 255).byte().numpy(), q=(q * 255).round().byte().numpy())


if __name__ == "__main__":
    X, y, _ = read(sys.argv[1]); W = torch.load(sys.argv[2], weights_only=True)
    for k in sys.argv[3:]: dict(attack=attack, wrong=wrong, dream=dream, picture=picture)[k](X, y, W)
