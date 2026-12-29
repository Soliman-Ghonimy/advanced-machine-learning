"""Chapter 16: a small U-Net draws the crack.  No masks exist for the pictures, so we paint cracks on 2,000 real walls without a crack; then every pixel is known.
Test: painted cracks on other walls (Dice), and 4,000 real pictures (is there a crack at all? the share of pixels that the network marks).
python3 ch16_segment.py crack112.zip learn | real | show"""
import os, sys, time
import numpy as np, torch
from torch import nn
from PIL import Image, ImageDraw, ImageFilter
from ch16_attack import read, save, load, TMP, F


def paint(g, x):
    """a crooked dark line of changing width; x: 3 x n x n in 0..1.  Returns picture and mask"""
    n = x.shape[1]; k = 4; m = Image.new("L", (k * n, k * n)); d = ImageDraw.Draw(m); a = g.uniform(0, 2 * np.pi); p = np.array([.5, .5]) * n + g.uniform(-.25, .25, 2) * n; w0 = np.exp(g.uniform(-.2, 1.9))
    for side in (0, np.pi):
        q, b, w = p.copy(), a + side, w0
        while (q > -3).all() and (q < n + 3).all():
            b += g.normal(0, .35) + .15 * np.sin(a + side - b); r = q + 2.5 * np.array([np.cos(b), np.sin(b)]); w = np.clip(w * np.exp(g.normal(0, .12)), .6, 9); d.line([*(k * q), *(k * r)], fill=255, width=max(1, int(k * w))); d.ellipse([*(k * r - k * w / 2), *(k * r + k * w / 2)], fill=255); q = r
    s = np.asarray(m.resize((n, n), Image.BOX).filter(ImageFilter.GaussianBlur(g.uniform(.3, .9))), "f4") / 255; mask = np.asarray(m.resize((n, n), Image.BOX), "f4") > 127
    dark = g.uniform(.15, .7); rough = 1 + .15 * g.normal(size=(n, n)); return np.clip(x * (1 - s * (1 - dark * rough)), 0, 1).astype("f4"), mask


def block(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
class UNet(nn.Module):
    """112 - 56 - 28 - 14 pixels and back; ways=False cuts the shortcuts between the halves"""
    def __init__(s, d=12, ways=True):
        super().__init__(); s.ways = ways; D = [d, 2 * d, 4 * d, 8 * d]; s.down = nn.ModuleList([block(a, b) for a, b in zip([3] + D[:-1], D)]); s.up = nn.ModuleList([nn.ConvTranspose2d(b, a, 2, 2) for a, b in zip(D[:-1], D[1:])]); s.join = nn.ModuleList([block(2 * a if ways else a, a) for a in D[:-1]]); s.o = nn.Conv2d(d, 1, 1)
    def forward(s, x):
        K = []
        for i, f in enumerate(s.down): x = f(x if i == 0 else F.max_pool2d(x, 2)); K.append(x)
        for i in (2, 1, 0): x = s.up[i](x); x = s.join[i](torch.cat([x, K[i]], 1) if s.ways else x)
        return s.o(x)[:, 0]


def dice(p, t): p, t = p.flatten(1).float(), t.flatten(1).float(); return (2 * (p * t).sum(1) + 1e-6) / (p.sum(1) + t.sum(1) + 1e-6)
def iou(p, t): p, t = p.flatten(1).float(), t.flatten(1).float(); i = (p * t).sum(1); return (i + 1e-6) / (p.sum(1) + t.sum(1) - i + 1e-6)
def rule(X, u, k=31): g = X.mean(1, keepdim=True); return (g < u * F.avg_pool2d(g, k, 1, k // 2, count_include_pad=False))[:, 0]           # darker than u times the surroundings


def walls(f):
    X, y, _ = read(f); S = X[y == 0]; p = torch.tensor(np.random.default_rng(0).permutation(2000)); return X, y, S[p[:1500]], S[p[1500:1700]], S[p[1700:]]
def cracked(S, seed): g = np.random.default_rng(seed); q = [paint(g, x.numpy()) for x in S]; return torch.tensor(np.stack([a for a, _ in q])), torch.tensor(np.stack([b for _, b in q]))


def learn(f, N=1000, B=16):
    X, y, S, V, T = walls(f); Vx, Vm = cracked(V, 1); Tx, Tm = cracked(T, 2); R = load("segment"); R["pixels"] = Tm.float().mean().item()
    u = max(np.arange(.5, 1, .02), key=lambda u: dice(rule(Vx, u), Vm).mean().item()); R["rule"] = dict(u=float(u), dice=dice(rule(Tx, u), Tm).mean().item(), iou=iou(rule(Tx, u), Tm).mean().item()); print(R, flush=True)
    for ways in (True, False):
        for seed in range(3):
            k = "%s%d" % ("unet" if ways else "cut", seed)
            if k in R: continue
            torch.manual_seed(seed); g = np.random.default_rng(100 + seed); m = UNet(ways=ways); o = torch.optim.Adam(m.parameters(), 2e-3); c = torch.optim.lr_scheduler.CosineAnnealingLR(o, N); t = time.time()
            for i in range(N):
                j = g.integers(len(S), size=B); q = [paint(g, S[a].numpy()) if g.random() < .8 else (S[a].numpy(), np.zeros((112, 112), bool)) for a in j]; x, z = torch.tensor(np.stack([a for a, _ in q])), torch.tensor(np.stack([b for _, b in q])).float(); v = g.uniform(.6, 1.2); p = m((x * v).clamp(0, 1)); s = p.sigmoid()
                E = F.binary_cross_entropy_with_logits(p, z) + 1 - (2 * (s * z).sum() + 1) / (s.sum() + z.sum() + 1); o.zero_grad(); E.backward(); o.step(); c.step()
                if i % 250 == 249: print(k, i + 1, round(E.item(), 3), "%.0fs" % (time.time() - t), flush=True)
            m.eval(); torch.save(m.state_dict(), "%s/%s.pt" % (TMP, k))
            with torch.no_grad(): p = torch.cat([m(x) > 0 for x in Tx.split(50)]); w = torch.cat([m(x) > 0 for x in T.split(50)])
            R[k] = dict(dice=dice(p, Tm).mean().item(), iou=iou(p, Tm).mean().item(), pixels=(p != Tm).float().mean().item(), empty=(w.flatten(1).sum(1) == 0).float().mean().item(), weights=sum(a.numel() for a in m.parameters())); save("segment", R); print(k, R[k], flush=True)


def real(f):
    """pictures that were never painted: does the marked area separate walls with and without a crack?"""
    from scipy.stats import rankdata
    X, y, S, V, T = walls(f); R = load("segment"); P = X[y == 1]; A = torch.cat([T, P]); z = np.r_[np.zeros(len(T)), np.ones(len(P))]
    def auc(s): r = rankdata(s); n = z.sum(); return float((r[z == 1].sum() - n * (n + 1) / 2) / n / (len(z) - n))
    s = rule(A, R["rule"]["u"]).flatten(1).float().mean(1).numpy(); R["real rule"] = dict(auc=auc(s), found=float((s[z == 1] > .005).mean()), alarm=float((s[z == 0] > .005).mean()))
    for k in ("unet0", "unet1", "unet2", "cut0", "cut1", "cut2"):
        m = UNet(ways=k[0] == "u"); m.load_state_dict(torch.load("%s/%s.pt" % (TMP, k))); m.eval()
        with torch.no_grad(): s = torch.cat([(m(x) > 0).flatten(1).float().mean(1) for x in A.split(100)]).numpy()
        R["real " + k] = dict(auc=auc(s), found=float((s[z == 1] > .005).mean()), alarm=float((s[z == 0] > .005).mean())); print(k, R["real " + k], flush=True)
    print(R["real rule"]); save("segment", R)


def show(f):
    """for the figure: a painted crack and three real ones, with the marks of the first U-Net; and the width of the cracks that the classifier missed"""
    X, y, S, V, T = walls(f); m = UNet(); m.load_state_dict(torch.load(TMP + "/unet0.pt")); m.eval(); Tx, Tm = cracked(T, 2); P = X[y == 1]; A = torch.cat([Tx[3:4], P[[250, 750, 1250]]]); N = read(f)[2]
    with torch.no_grad(): p = (m(A) > 0).numpy()
    def area(Z): g = Z.mean(1).flatten(1); return (g < .7 * g.median(1, keepdim=True)[0]).float().mean(1).numpy()                 # share of dark pixels
    W = load("wrong"); a, b = area(X[[N.index(a) for s in W for a, q in W[s] if a[0] == "p"]]), area(P); q = [p_ for s in W for n, p_ in W[s] if n[0] == "p"]
    r = dict(missed=len(a), thin=int((a < .03).sum()), thin_all=float((b < .03).mean()), suspected=sum(v > .1 for v in q)); print(r); save("missed", r); np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch16_masks.npz"), x=(A * 255).byte().numpy(), p=p)


if __name__ == "__main__": [dict(learn=learn, real=real, show=show)[k](sys.argv[1]) for k in sys.argv[2:]]
