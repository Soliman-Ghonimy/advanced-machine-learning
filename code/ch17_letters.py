"""Chapter 17: one letter of an inscription is missing.  Who guesses it better: a network that reads only what stands before the gap, or one that
reads both sides?  Text: the ten books of Vitruvius, small letters and spaces only.  Every network knows at least 32 letters before the gap,
the one that reads both sides also 32 after it.
python3 ch17_letters.py forward|both|deep|count      (NT = number of threads)"""
import collections, json, math, os, re, sys, time
import torch
from torch import nn
torch.set_num_threads(int(os.environ.get("NT", 1)))
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch17_letters.json")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
books = open(os.path.join(HERE, "../data/vitruvius_books.txt")).read().split("\n\n"); clean = lambda s: " ".join(re.findall("[a-z]+", s.lower()))
cut = lambda a, b: " ".join(clean(x[int(a * len(x)):int(b * len(x))]) for x in books); parts = [cut(0, .85), cut(.85, .9), cut(.9, 1)]; AB = " abcdefghijklmnopqrstuvwxyz"; code = {c: i for i, c in enumerate(AB)}
train, val, test = (torch.tensor([code[c] for c in p]) for p in parts); W, T = 32, 128   # windows of 128 letters; the 64 in the middle are guessed


class Net(nn.Module):
    """forward: the state after letter t-1 guesses letter t.  both: also the state of a second LSTM that has read from the end down to letter t+1"""
    def __init__(s, kind):
        super().__init__(); s.kind = kind; h, n = dict(forward=(193, 1), both=(128, 1), deep=(128, 2))[kind]; s.e = nn.Embedding(27, 32); s.f = nn.LSTM(32, h, n, batch_first=True)
        if kind == "both": s.b = nn.LSTM(32, h, 1, batch_first=True)
        s.out = nn.Linear(h * (1 + (kind == "both")), 27)
    def forward(s, X):
        e = s.e(X); z = s.f(e)[0][:, W - 1:T - W - 1]
        if s.kind == "both": z = torch.cat([z, s.b(e.flip(1))[0].flip(1)[:, W + 1:T - W + 1]], 2)
        return s.out(z)


def right(m, d):
    m.eval(); c = n = 0; E = 0.; X = d.unfold(0, T, T - 2 * W)
    with torch.no_grad():
        for x in X.split(256): o = m(x).flatten(0, 1); y = x[:, W:T - W].flatten(); k = y > 0; o, y = o[k], y[k]; o[:, 0] = -1e9; c += (o.argmax(1) == y).sum().item(); n += len(y); E += nn.functional.cross_entropy(o, y, reduction="sum").item()
    m.train(); return c / n, E / n / math.log(2), n


def learn(kind, N=4000, seeds=3):
    D = dict(runs=[])
    for seed in range(seeds):
        torch.manual_seed(seed); m = Net(kind); o = torch.optim.Adam(m.parameters(), 3e-3); t = time.time(); C = []; best = 9
        for i in range(N):
            for g in o.param_groups: g["lr"] = 3e-3 * (0.5 * (1 + math.cos(math.pi * i / N)) + 0.01)
            X = train[torch.randint(len(train) - T, (32, 1)) + torch.arange(T)]; y = X[:, W:T - W].flatten(); k = y > 0; E = nn.functional.cross_entropy(m(X).flatten(0, 1)[k], y[k]); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step()
            if (i + 1) % 500 == 0:
                C.append([i + 1, *right(m, val)[:2]]); print(kind, seed, C[-1], "%.0fs" % (time.time() - t), flush=True)
                if C[-1][2] < best: best = C[-1][2]; keep = {k: v.clone() for k, v in m.state_dict().items()}
        m.load_state_dict(keep); a, b, n = right(m, test); D["runs"].append(dict(right=a, bits=b, curve=C)); D["count"] = sum(p.numel() for p in m.parameters()); D["gaps"] = n; print(kind, seed, a, b, D["count"], n, flush=True); save(kind, D)


def count():
    """guess the letter that stood most often between the same l letters before and r letters after; if unseen, forget one letter"""
    tr, D = parts[0], {}
    for name, order in (("before", [(5, 0), (4, 0), (3, 0), (2, 0), (1, 0), (0, 0)]), ("both", [(3, 3), (3, 2), (2, 2), (2, 1), (1, 1), (0, 1), (0, 0)])):
        F = {q: collections.defaultdict(collections.Counter) for q in order}
        for l, r in order:
            for i in range(l, len(tr) - r):
                if tr[i] != " ": F[l, r][tr[i - l:i], tr[i + 1:i + 1 + r]][tr[i]] += 1
        for k, te in (("val", parts[1]), ("test", parts[2])):
            c = n = 0
            for i in range(W, len(te) - W):
                if te[i] == " ": continue
                n += 1
                for l, r in order:
                    q = F[l, r].get((te[i - l:i], te[i + 1:i + 1 + r]))
                    if q: c += q.most_common(1)[0][0] == te[i]; break
            D[name, k] = c / n; print(name, k, c / n, n, flush=True)
    save("count", {"%s %s" % k: v for k, v in D.items()} | dict(letters=[len(p) for p in parts], gaps=n))


if __name__ == "__main__": count() if sys.argv[1] == "count" else learn(sys.argv[1])
