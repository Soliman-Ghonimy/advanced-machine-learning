"""Chapter 18: a small GPT reads Vitruvius, letter by letter; rivals: counting letters, an LSTM; and a GPT that sees the future.
Each of the ten books is cut: first 85% training, next 5% validation, last 10% test.  Numbers are bits per character.
python3 ch18_gpt.py count | gpt | lstm | leak | write     (NT = number of threads)"""
import json, math, os, sys, time, collections
import torch
from torch import nn
torch.set_num_threads(int(os.environ.get("NT", 1)))
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch18_results.json"); TMP = os.environ.get("TMPW", "/tmp")
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
def load(k): return json.load(open(OUT)).get(k, {}) if os.path.exists(OUT) else {}
text = open(os.path.join(HERE, "../data/vitruvius_books.txt")).read(); books = text.split("\n\n"); chars = sorted(set(text)); code = {c: i for i, c in enumerate(chars)}; V = len(chars)
cut = lambda a, b: "\n".join(x[int(a * len(x)):int(b * len(x))] for x in books); parts = [cut(0, .85), cut(.85, .9), cut(.9, 1)]; train, val, test = (torch.tensor([code[c] for c in p]) for p in parts)


class Block(nn.Module):
    def __init__(s, d, heads, drop, mask=True):
        super().__init__(); s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d); s.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(drop)); s.h, s.p, s.mask = heads, drop, mask
    def forward(s, x):
        B, T, d = x.shape; q, k, v = (u.view(B, T, s.h, d // s.h).transpose(1, 2) for u in s.qkv(s.n1(x)).chunk(3, 2))
        a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=s.mask, dropout_p=s.p if s.training else 0.); x = x + s.o(a.transpose(1, 2).reshape(B, T, d)); return x + s.f(s.n2(x))


class GPT(nn.Module):
    def __init__(s, d=128, layers=4, heads=4, T=128, drop=0.1, mask=True):
        super().__init__(); s.T = T; s.e, s.p = nn.Embedding(V, d), nn.Embedding(T, d); s.b = nn.Sequential(*[Block(d, heads, drop, mask) for _ in range(layers)]); s.n = nn.LayerNorm(d); s.out = nn.Linear(d, V, bias=False); s.apply(s.start); s.out.weight = s.e.weight
    @staticmethod
    def start(m):
        if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, 0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(s, x): return s.out(s.n(s.b(s.e(x) + s.p.weight[:x.shape[1]])))


class LSTM(nn.Module):
    def __init__(s, d=64, h=245, T=128, drop=0.1): super().__init__(); s.T = T; s.e = nn.Embedding(V, d); s.r = nn.LSTM(d, h, 2, batch_first=True, dropout=drop); s.d = nn.Dropout(drop); s.out = nn.Linear(h, V)
    def forward(s, x): return s.out(s.d(s.r(s.e(x))[0]))


def bits(m, data, half=True):
    """windows of T letters, half overlapping; only the second half of each window counts, so every letter has T/2 to T letters before it"""
    m.eval(); T = m.T; H = T // 2; n = (len(data) - 1 - H) // H; E = 0.
    with torch.no_grad():
        for i in range(0, n, 64):
            I = torch.arange(i, min(i + 64, n)) * H; X = torch.stack([data[a:a + T] if a + T < len(data) else data[a:a + H] for a in I if a + T < len(data)]); Y = torch.stack([data[a + 1:a + T + 1] for a in I if a + T < len(data)]); E += nn.functional.cross_entropy(m(X)[:, H:].flatten(0, 1), Y[:, H:].flatten(), reduction="sum").item() / H / len(Y) * len(Y)
    m.train(); return E / n / math.log(2)


def learn(name, make, N=4000, seeds=3, every=250, lr=1e-3, keep=False):
    D = load(name) or {"runs": []}
    for seed in range(len(D["runs"]), seeds):
        torch.manual_seed(seed); m = make(); T = m.T; W = [p for p in m.parameters() if p.dim() > 1]; w = [p for p in m.parameters() if p.dim() < 2]; o = torch.optim.AdamW([dict(params=W, weight_decay=0.1), dict(params=w, weight_decay=0.)], lr); t = time.time(); C = []; a = 0; best = 9; first = 0; ck = f"{TMP}/{name}{seed}.ck"
        if os.path.exists(ck): q = torch.load(ck, weights_only=False); m.load_state_dict(q["m"]); o.load_state_dict(q["o"]); torch.set_rng_state(q["r"]); C, best, first = q["C"], q["best"], q["i"]
        for i in range(first, N):
            for g in o.param_groups: g["lr"] = lr * min((i + 1) / 100, 0.5 * (1 + math.cos(math.pi * i / N)) + 0.02)
            I = torch.randint(len(train) - T - 1, (32,)); X = torch.stack([train[j:j + T] for j in I]); Y = torch.stack([train[j + 1:j + T + 1] for j in I]); E = nn.functional.cross_entropy(m(X).flatten(0, 1), Y.flatten()); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); a += E.item() / math.log(2)
            if (i + 1) % every == 0:
                v = bits(m, val); C.append([i + 1, a / every, v]); a = 0; print(name, seed, C[-1], "%.0fs" % (time.time() - t), flush=True)
                if v < best: best = v; torch.save(m.state_dict(), f"{TMP}/{name}{seed}.pt")
                torch.save(dict(m=m.state_dict(), o=o.state_dict(), r=torch.get_rng_state(), C=C, best=best, i=i + 1), ck)
        m.load_state_dict(torch.load(f"{TMP}/{name}{seed}.pt")); r = dict(curve=C, val=best, test=bits(m, test), seconds=time.time() - t); D["runs"].append(r); D["count"] = sum(p.numel() for p in m.parameters()); print(name, seed, best, r["test"], D["count"], flush=True); save(name, D)


def count():
    """n letters of context, Witten and Bell: P_n = (c + u P_{n-1}) / (sum c + u), u = number of different followers"""
    tr = parts[0]; D = {"bits": {}, "val": {}}; P = {"val": [1 / V] * len(parts[1]), "bits": [1 / V] * len(parts[2])}
    for n in range(0, 9):
        F = collections.defaultdict(collections.Counter)
        for i in range(n, len(tr)): F[tr[i - n:i]][tr[i]] += 1
        for k, te in (("val", parts[1]), ("bits", parts[2])):
            for i in range(len(te)):
                c = F.get(te[i - n:i]) if i >= n else None
                if c: u = len(c); P[k][i] = (c[te[i]] + u * P[k][i]) / (sum(c.values()) + u)
            D[k][n] = -sum(math.log2(p) for p in P[k]) / len(te)
        print(n, round(D["val"][n], 3), round(D["bits"][n], 3), len(F), flush=True)
    save("count", dict(D, **{"best val": min(D["val"].values())}, letters=[len(p) for p in parts], V=V, words=len(text.split())))


def write(m, start, n, temp=1., seed=0):
    g = torch.Generator().manual_seed(seed); x = torch.tensor([[code[c] for c in start]]); m.eval()
    with torch.no_grad():
        for _ in range(n): p = (m(x[:, -m.T:])[0, -1] / temp).softmax(0); x = torch.cat([x, torch.multinomial(p, 1, generator=g)[None]], 1)
    return "".join(chars[i] for i in x[0].tolist())


if __name__ == "__main__":
    k = sys.argv[1]
    if k == "count": count()
    if k == "speed":
        for f in (GPT, LSTM): m = f(); print(sum(p.numel() for p in m.parameters())); x = torch.randint(V, (32, 128)); t = time.time(); [m(x).sum().backward() for _ in range(10)]; print((time.time() - t) / 10)
    if k == "gpt": learn("gpt", GPT, seeds=int(os.environ.get("SEEDS", 3)))
    if k == "lstm": learn("lstm", LSTM, seeds=int(os.environ.get("SEEDS", 3)))
    if k == "lstm3": learn("lstm3", LSTM, lr=3e-3, seeds=int(os.environ.get("SEEDS", 3)))
    if k == "gpt3": learn("gpt3", GPT, lr=3e-3, seeds=int(os.environ.get("SEEDS", 3)))
    if k == "leak": learn("leak", lambda: GPT(mask=False), N=1000, seeds=1)
