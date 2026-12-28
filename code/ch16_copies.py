# ===================================================================
# ch16_copies.py -- copies in "Concrete Crack Images for Classification" (Chapter 16).
#   step 1  thumbnails and ResNet-18 features of all 40,000 pictures (file features.npz)
#   step 2  pairs of equal pictures, also mirrored: correlation of 32 x 32 thumbnails above
#           0.985, then mean difference of the full grey pictures below 5 of 255
#   step 3  division at random against division by groups of copies (three seeds)
# Usage: python3 ch16_copies.py FOLDER       FOLDER holds Positive/ and Negative/ of the data set.
# Results: ch16_copies.json (groups, copies, pairs, random, group)
# ===================================================================
import json, os, sys
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
ROOT = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
P = [os.path.join(ROOT, k, "%05d.jpg" % i) for k in ("Negative", "Positive") for i in range(1, 20001)]; P = [p if os.path.exists(p) else p[:-4] + "_1.jpg" for p in P]
y = np.repeat([0, 1], 20000); FEAT = os.path.join(ROOT, "features.npz")


def features():
    import torch, torchvision
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval(); m.fc = torch.nn.Identity(); mu, sd = np.array([.485, .456, .406], "f4"), np.array([.229, .224, .225], "f4"); R = {k: [] for k in ("last", "small", "mean", "std")}
    for b in range(0, len(P), 200):
        I = [Image.open(p).convert("RGB") for p in P[b:b + 200]]; X = np.stack([np.asarray(i, "f4") / 255 for i in I]); R["small"].append(np.stack([np.asarray(i.convert("L").resize((32, 32), Image.BILINEAR)) for i in I])); R["mean"].append(X.mean((1, 2))); R["std"].append(X.std((1, 2)))
        with torch.no_grad(): R["last"].append(m(torch.tensor(((X - mu) / sd).transpose(0, 3, 1, 2))).numpy())
    np.savez(FEAT, **{k: np.concatenate(v) for k, v in R.items()})


if not os.path.exists(FEAT): features()
D = np.load(FEAT); S = D["small"].astype("f4"); FLIP = {"same": lambda a: a, "mirrored": lambda a: a[..., :, ::-1], "upside down": lambda a: a[..., ::-1, :], "half turn": lambda a: a[..., ::-1, ::-1]}


def unit(a): a = a.reshape(len(a), -1); a = a - a.mean(1, keepdims=True); return (a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)).astype("f4")


T = unit(S); pairs, count = [], {}; grey = lambda i: np.asarray(Image.open(P[i]).convert("L"), "i2")
for k, f in FLIP.items():
    G = unit(f(S)); L = []
    for a in range(0, 40000, 2000): i, j = np.nonzero(G[a:a + 2000] @ T.T > .985); L += [(u + a, v) for u, v in zip(i, j) if u + a < v]
    L = [(u, v) for u, v in L if np.abs(f(grey(u)) - grey(v)).mean() < 5]; count[k] = len(L); pairs += L
q = np.array(pairs); g = connected_components(coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(40000, 40000)), directed=False)[1]; c = np.bincount(g)[g]
res = {"pairs": count, "groups": [len(set(g[y == k])) for k in (0, 1)], "copies": [int((c[y == k] > 1).sum()) for k in (0, 1)], "random": [], "group": []}; np.save(os.path.join(ROOT, "group.npy"), g)
A, C = D["last"].astype("f4"), np.c_[D["mean"], D["std"]].astype("f4"); Z = S.reshape(40000, -1); Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-3); fit = lambda X, tr, c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=400)).fit(X[tr], y[tr])


def nearest(tr, te):
    F = Z[tr]; n = (F ** 2).sum(1); return y[np.concatenate([tr[np.argmin(n - 2 * Z[b] @ F.T, 1)] for b in np.array_split(te, 8)])] != y[te]


for s in range(3):
    r = np.random.default_rng(s); p = r.permutation(40000); u = r.permutation(g.max() + 1); test = np.isin(g, u[:len(u) // 5])
    for k, tr, te in (("random", p[8000:], p[:8000]), ("group", np.flatnonzero(~test), np.flatnonzero(test))):
        sh = np.isin(g[te], g[tr]); e = nearest(tr, te); f = fit(A, tr, .01).predict(A[te]) != y[te]; w = y[te] == 1
        res[k].append({"n": len(te), "copy in training": float(sh.mean()), "copy in training, cracks": float(sh[w].mean()), "pixels nearest": float(e.mean()), "pixels nearest, with copy": float(e[sh].mean()) if sh.any() else None, "pixels nearest, no copy": float(e[~sh].mean()), "resnet": float(f.mean()), "missed": float(f[w].mean()), "false": float(f[~w].mean()), "colour": float((fit(C, tr, 1).predict(C[te]) != y[te]).mean())})
json.dump(res, open(os.path.join(HERE, "ch16_copies.json"), "w"), indent=1); print(json.dumps(res)[:400])
