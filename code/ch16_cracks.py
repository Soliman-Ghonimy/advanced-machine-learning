# ===================================================================
# ch16_cracks.py -- few pictures of cracks: new start, fixed features, fine-tuning (Chapter 16).
# Data: crack112.zip, 4,000 different pictures (2,000 of each kind, 112 x 112) from
# "Concrete Crack Images for Classification" (Ozgenel, 2019, CC BY 4.0); weights: torchvision ResNet-18.
# Usage: python3 ch16_cracks.py crack112.zip resnet18-f37072fd.pth     Results: ch16_results.json, key cracks
# ===================================================================
import io, json, os, sys, time, zipfile
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18
torch.set_num_threads(2)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch16_results.json")
z = zipfile.ZipFile(sys.argv[1]); N = sorted(z.namelist()); y = torch.tensor([int(n.startswith("positive")) for n in N])
X = torch.tensor(np.stack([np.asarray(Image.open(io.BytesIO(z.read(n)))) for n in N])).permute(0, 3, 1, 2).float() / 255
X = (X - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]; W = torch.load(sys.argv[2], weights_only=True)


def net(old):
    m = resnet18(weights=None)
    if old: m.load_state_dict(W)
    m.fc = nn.Linear(512, 2); return m


def predict(m, X): m.eval(); return torch.cat([m(q) for q in X.split(200)])


def fit(m, X, y, lr, head, steps=200):
    o = torch.optim.Adam([{"params": [p for n, p in m.named_parameters() if n[:2] != "fc"], "lr": lr}, {"params": m.fc.parameters(), "lr": head}]); s = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps); m.train()
    for i in range(steps): j = torch.randint(len(X), (16,)); f = X[j].flip(3) if i % 2 else X[j]; E = nn.functional.cross_entropy(m(f), y[j]); o.zero_grad(); E.backward(); o.step(); s.step()


D = {}; f = net(True); f.fc = nn.Identity()
with torch.no_grad(): A = predict(f, X)
for seed in range(3):
    g = np.random.default_rng(seed); c = [g.permutation(2000) + 2000 * k for k in (0, 1)]; te = torch.tensor(np.r_[c[0][1000:], c[1][1000:]])
    for n in (5, 50, 500):
        tr = torch.tensor(np.r_[c[0][:n], c[1][:n]])
        for way in ("frozen", "fine", "scratch"):
            torch.manual_seed(seed); t = time.time()
            if way == "frozen":
                h = nn.Linear(512, 2); a, b = A[tr].mean(0), A[tr].std(0) + 1e-3; o = torch.optim.LBFGS(h.parameters(), max_iter=300)
                def loss(): o.zero_grad(); L = nn.functional.cross_entropy(h((A[tr] - a) / b), y[tr]) + .01 * (h.weight ** 2).sum(); L.backward(); return L
                o.step(loss); q = h((A[te] - a) / b).argmax(1)
            else:
                m = net(way == "fine"); fit(m, X[tr], y[tr], 1e-4 if way == "fine" else 1e-3, 1e-3)
                with torch.no_grad(): q = predict(m, X[te]).argmax(1)
            e = (q != y[te]).float(); D.setdefault(way, {}).setdefault(str(n), []).append([e.mean().item(), e[y[te] == 1].mean().item(), e[y[te] == 0].mean().item()]); print(seed, n, way, [round(v, 4) for v in D[way][str(n)][-1]], "%.0fs" % (time.time() - t), flush=True)
J = json.load(open(OUT)); J["cracks"] = D; json.dump(J, open(OUT, "w"), indent=1)
