"""Chapter 18, experiments 1 and 2: strings of digits written backwards with attention, and with a small transformer.
Same task, same number of steps as in Section 17.6. Run: python3 ch18_experiments.py [1 2]   (about 25 minutes on two cores)"""
import json, os, sys, time
import torch
from torch import nn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch18_results.json"); res = json.load(open(OUT)) if os.path.exists(OUT) else {}
torch.set_num_threads(int(os.environ.get("NT", 1)))
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)


class Attend(nn.Module):
    """GRU encoder and decoder of Chapter 17, plus additive attention (Bahdanau, Cho and Bengio)."""
    def __init__(s, h=32, V=12, e=16):
        super().__init__(); s.a, s.b = nn.Embedding(V, e), nn.Embedding(V, e); s.enc = nn.GRU(e, h, batch_first=True); s.dec = nn.GRUCell(e + h, h); s.out = nn.Linear(2 * h, V)
        s.Wq, s.Wk, s.v = nn.Linear(h, h, bias=False), nn.Linear(h, h), nn.Linear(h, 1, bias=False)

    def forward(s, x, y=None, n=None, weights=False):
        K, h = s.enc(s.a(x)); h = h[0]; k = s.Wk(K); w = torch.full((len(x),), 10); O, A, R = [], [], []
        for t in range(n or y.shape[1]):
            if y is not None: w = y[:, t]
            al = s.v(torch.tanh(s.Wq(h)[:, None] + k)).squeeze(2).softmax(1)                    # one weight for each input
            c = (al[:, :, None] * K).sum(1); h = s.dec(torch.cat([s.b(w), c], 1), h); z = s.out(torch.cat([h, c], 1)); O.append(z); A.append(al)
            if y is None: w = z.argmax(1); R.append(w)
        return torch.stack(A, 1) if weights else (torch.stack(R, 1) if y is None else torch.stack(O, 1))


def attention():
    D = []; T = []
    for seed in range(3):
        torch.manual_seed(seed); m = Attend(); o = torch.optim.Adam(m.parameters(), 3e-3); N = 4000; s = torch.optim.lr_scheduler.CosineAnnealingLR(o, N); t = time.time()
        for i in range(N):
            L = int(torch.randint(2, 13, (1,))); x = torch.randint(10, (64, L)); y = x.flip(1); go = torch.cat([torch.full((64, 1), 10), y[:, :-1]], 1)
            E = nn.functional.cross_entropy(m(x, go).flatten(0, 1), y.flatten()); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); s.step()
        A = {}
        with torch.no_grad():
            for L in range(2, 31): x = torch.randint(10, (2000, L)); w = m(x, n=L) == x.flip(1); A[L] = [w.all(1).float().mean().item(), w.float().mean().item()]
            x = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]]); W = m(x, n=8, weights=True)[0]; T.append(W.tolist())
        D.append(A); print(seed, "%.0fs" % (time.time() - t), sum(p.numel() for p in m.parameters()), {L: round(a[0], 3) for L, a in A.items() if L in (4, 8, 12, 14, 16, 20, 30)}, flush=True)
        save("attention", {"runs": D, "weights": T, "count": sum(p.numel() for p in m.parameters())})


class Parallel(nn.Module):
    """All digits at once: two transformer blocks, no recurrence. pos: with or without positions."""
    def __init__(s, pos, d=64, V=12, loud=1.):
        super().__init__(); s.a = nn.Embedding(V, d); s.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.out = nn.Linear(d, V); s.pos = pos; s.loud = loud
        t, w = torch.arange(64.)[:, None], 10000 ** (-torch.arange(0, d, 2.) / d); P = torch.zeros(64, d); P[:, 0::2], P[:, 1::2] = torch.sin(t * w), torch.cos(t * w); s.register_buffer("P", P)

    def forward(s, x): z = s.loud * s.a(x); return s.out(s.net(z + s.P[:x.shape[1]] if s.pos else z))


def parallel():
    D = {}
    for name, pos, loud in (("pos", True, 1.), ("none", False, 1.), ("loud", True, 8.)):                                  # loud: word vectors times sqrt(d)
        for seed in range(3):
            torch.manual_seed(seed); m = Parallel(pos, loud=loud); o = torch.optim.Adam(m.parameters(), 1e-3); N = 4000; s = torch.optim.lr_scheduler.CosineAnnealingLR(o, N); t = time.time()
            def batch(n, L): x = torch.randint(10, (n, L)); return torch.cat([x, torch.full((n, 1), 11)], 1), x.flip(1)                                        # 11: stop
            for i in range(N):
                x, y = batch(64, int(torch.randint(2, 13, (1,)))); E = nn.functional.cross_entropy(m(x)[:, :-1].flatten(0, 1), y.flatten()); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); s.step()
            A = {}
            with torch.no_grad():
                for L in range(2, 21): x, y = batch(2000, L); w = m(x)[:, :-1].argmax(2) == y; A[L] = [w.all(1).float().mean().item(), w.float().mean().item()]
            D.setdefault(name, []).append(A); print(name, seed, "%.0fs" % (time.time() - t), sum(p.numel() for p in m.parameters()), {L: round(a[0], 3) for L, a in A.items() if L in (2, 4, 8, 12, 13, 14, 16)}, round(A[8][1], 3), flush=True)
            save("parallel", dict(D, count=sum(p.numel() for p in m.parameters())))


if __name__ == "__main__":
    for p in sys.argv[1:] or "1": {"1": attention, "2": parallel}[p]()
