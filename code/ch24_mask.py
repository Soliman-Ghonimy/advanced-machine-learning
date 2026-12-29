"""Chapter 24: an encoder learns to fill in hidden words (masked training, as BERT), then finds passages in which two words have changed places
python3 ch24_mask.py pretrain | sort          (NT = number of threads, TMPW = folder for the weights)
Tokens: byte pair encoding of Chapter 18 with 2048 tokens and two more, [CLS] and [MASK].  A passage has 32 tokens."""
import json, math, os, sys, time
import numpy as np, torch
from torch import nn
import ch18_gpt as G
from ch18_bpe import encode, TOK
HERE = G.HERE; OUT = os.path.join(HERE, "ch24_results.json"); TMP = G.TMP; F = nn.functional; L = 32
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
def load(k): return json.load(open(OUT)).get(k, {}) if os.path.exists(OUT) else {}
M = json.load(open(TOK))[:2048 - 75]; tok = sorted(set(G.chars) | {a + b for a, b, _ in M}); code = {t: i for i, t in enumerate(tok)}; CLS, MASK = len(tok), len(tok) + 1; G.V = len(tok) + 2
def passages(a, b):
    X, y, S = [], [], []
    for k, t in enumerate(G.books):
        w = encode(t[int(a * len(t)):int(b * len(t))].replace("\n", " "), M)
        for i in range(0, len(w) - L + 1, L): X.append([CLS] + [code[c] for c in w[i:i + L]]); y.append(k); S.append("".join(w[i:i + L]))
    return torch.tensor(X), torch.tensor(y), S
tr, va, te = passages(0, .85), passages(.85, .9), passages(.9, 1)


def encoder(): return G.GPT(d=128, layers=4, heads=4, T=L + 1, drop=0.1, mask=False)
def inside(m, x): return m.n(m.b(m.e(x) + m.p.weight[:x.shape[1]]))                       # the vectors before the output layer


def hide(x, g=None):
    """15% of the tokens become questions; of these 80% are replaced by [MASK], 10% by a random token, 10% stay"""
    u = torch.rand(x.shape, generator=g); q = (u < .15) & (x != CLS); v = torch.rand(x.shape, generator=g); z = x.clone(); z[q & (v < .8)] = MASK; r = q & (v >= .8) & (v < .9); z[r] = torch.randint(len(tok), (int(r.sum()),), generator=g); return z, q


def guess(m, X):
    m.eval(); g = torch.Generator().manual_seed(1); c = n = 0; E = 0.
    with torch.no_grad():
        for _ in range(5): z, q = hide(X, g); o = m.out(inside(m, z)[q]); y = X[q]; c += (o.argmax(1) == y).sum().item(); n += len(y); E += F.cross_entropy(o, y, reduction="sum").item()
    m.train(); return c / n, E / n / math.log(2)


def pretrain(N=5000):
    torch.manual_seed(0); m = encoder(); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); S = torch.cat([torch.tensor([code[c] for c in encode(t[:int(.85 * len(t))].replace("\n", " "), M)]) for t in G.books]); t0 = time.time(); C = []; best = 99; ck = TMP + "/mask.ck"; first = 0
    if os.path.exists(ck): q = torch.load(ck, weights_only=False); m.load_state_dict(q["m"]); o.load_state_dict(q["o"]); torch.set_rng_state(q["r"]); C, best, first = q["C"], q["best"], q["i"]
    for i in range(first, N):
        for g in o.param_groups: g["lr"] = 1e-3 * min((i + 1) / 200, .5 * (1 + math.cos(math.pi * i / N)) + .02)
        j = torch.randint(len(S) - L, (64, 1)); x = torch.cat([torch.full((64, 1), CLS), S[j + torch.arange(L)]], 1); z, q = hide(x); E = F.cross_entropy(m.out(inside(m, z)[q]), x[q]); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step()
        if (i + 1) % 500 == 0:
            C.append([i + 1, *guess(m, va[0])]); print(C[-1], "%.0fs" % (time.time() - t0), flush=True)
            if C[-1][2] < best: best = C[-1][2]; torch.save(m.state_dict(), TMP + "/mask.pt")
            torch.save(dict(m=m.state_dict(), o=o.state_dict(), r=torch.get_rng_state(), C=C, best=best, i=i + 1), ck)
    m.load_state_dict(torch.load(TMP + "/mask.pt")); u = torch.bincount(tr[0][:, 1:].flatten(), minlength=G.V); y = te[0][:, 1:].flatten(); save("mask", dict(curve=C, test=guess(m, te[0]), most_frequent=(y == u.argmax()).float().mean().item(), weights=sum(p.numel() for p in m.parameters()), tokens=len(S))); print(load("mask")["test"], load("mask")["most_frequent"], load("mask")["weights"])


class Low(nn.Module):
    """a linear layer W x stays frozen; learned is only the product B A of two thin matrices"""
    def __init__(s, l, r, a=8): super().__init__(); s.l = l; s.A = nn.Parameter(torch.randn(r, l.in_features) / r ** .5 * .1); s.B = nn.Parameter(torch.zeros(l.out_features, r)); s.c = a / r
    def forward(s, x): return s.l(x) + s.c * (x @ s.A.T) @ s.B.T


def low(m, r):
    for p in m.parameters(): p.requires_grad = False
    for b in m.b: b.qkv, b.o = Low(b.qkv, r), Low(b.o, r)
    return m


def swap(S, seed):
    """each passage twice: as it is (label 0), and with two neighbouring words exchanged at one place (label 1)"""
    g = np.random.default_rng(seed); X, y = [], []
    for s in S:
        w = s.strip().split(" ")[1:-1]; k = [i for i in range(len(w) - 1) if w[i] != w[i + 1]]                       # the first and the last word may be cut
        if len(w) < 8: continue
        i = int(g.choice(k)); z = w[:i] + [w[i + 1], w[i]] + w[i + 2:]
        for l, u in ((0, w), (1, z)): t = [code[c] for c in encode(" " + " ".join(u), M)][:L]; X.append([CLS] + t + [CLS] * (L - len(t))); y.append(l)
    return torch.tensor(X), torch.tensor(y)


def learn(kind, X, y, v, t, steps=600):
    """kind: scratch, frozen, full, low (LoRA).  Returns the share of right answers on the test, at the step that is best on the validation passages"""
    m = encoder(); f = nn.Linear(128, 2); lr = dict(scratch=1e-3, frozen=1e-2, full=3e-4, low=3e-3)[kind]
    if kind != "scratch": m.load_state_dict(torch.load(TMP + "/mask.pt"))
    if kind == "low": low(m, 4)
    if kind == "frozen":
        for p in m.parameters(): p.requires_grad = False
    P = [p for p in m.parameters() if p.requires_grad] + list(f.parameters()); o = torch.optim.AdamW(P, lr, weight_decay=.05); feel = lambda x: f(inside(m, x).mean(1)); best, keep = -1, None; right = lambda D: float(np.mean(torch.cat([feel(D[0][i:i + 256]).argmax(1) == D[1][i:i + 256] for i in range(0, len(D[0]), 256)]).numpy()))
    for i in range(steps):
        for g in o.param_groups: g["lr"] = lr * min((i + 1) / 60, .5 * (1 + math.cos(math.pi * i / steps)) + .02)
        m.train(kind != "frozen"); j = torch.randint(len(X), (32,)); E = F.cross_entropy(feel(X[j]), y[j]); o.zero_grad(); E.backward(); o.step()
        if (i + 1) % 100 == 0:
            m.eval()
            with torch.no_grad(): a = right(v)
            if a > best:
                best = a
                with torch.no_grad(): keep = right(t)
    return keep, sum(p.numel() for p in P)


def sort(seeds=3):
    """a passage of about twenty words: as in the book, or with two words exchanged?"""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    v, t = swap(va[2], 1), swap(te[2], 2); R = {"sizes": [len(v[1]), len(t[1])]}; say = lambda X: [" ".join(tok[c] for c in x if c < CLS) for x in X.tolist()]
    for n in (100, 400, 1600):
        D = {k: [] for k in ("words", "scratch", "frozen", "low", "full")}
        for seed in range(seeds):
            g = np.random.default_rng(seed); torch.manual_seed(seed); X, y = swap([tr[2][i] for i in g.choice(len(tr[2]), n, False)], seed + 10); X, y = X[:n], y[:n]; c = CountVectorizer(ngram_range=(1, 2), token_pattern=r"\S+"); a = LogisticRegression(max_iter=3000).fit(c.fit_transform(say(X)), y); D["words"].append(a.score(c.transform(say(t[0])), t[1]))
            for k in list(D)[1:]: a, w = learn(k, X, y, v, t); D[k].append(a); R.setdefault("weights", {})[k] = w
            print(n, seed, {k: round(q[-1], 3) for k, q in D.items()}, flush=True)
        R[str(n)] = D; save("sort", R)
    print({n: {k: round(float(np.mean(q)), 3) for k, q in R[n].items()} for n in ("100", "400", "1600")}, R["weights"], R["sizes"])


if __name__ == "__main__": dict(pretrain=pretrain, sort=sort)[sys.argv[1]]()
