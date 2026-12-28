# ===================================================================
# ch17_experiments.py -- experiments of Chapter 17 (Recurrent Networks).
#   part 1  gradient that reaches a step k places back, at the start of training
#   part 2  remember the first symbol over a gap of T steps
#   part 3  encoder and decoder: write a string of digits backwards
# All data are made by the program.  Results: ch17_results.json
# ===================================================================
import json, os, sys, time
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch17_results.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(k, v): res[k] = v; json.dump(res, open(OUT, "w"), indent=1)


def forget_bias(m, b):
    """PyTorch adds two bias vectors in every gate; together they give b."""
    n = m.hidden_size; nn.init.constant_(m.bias_ih_l0[n:2 * n], b); nn.init.constant_(m.bias_hh_l0[n:2 * n], 0.)


def cell(kind, a, h):
    if kind == "RNN": return nn.RNN(a, h, batch_first=True)
    if kind == "GRU": return nn.GRU(a, h, batch_first=True)
    m = nn.LSTM(a, h, batch_first=True)
    if kind != "LSTM, bias 0": forget_bias(m, float(kind[-1]))
    return m


def flow():
    """Largest singular value of the Jacobian d h_T / d h_(T-k) of tanh networks with an orthogonal W times s."""
    D = {}; h, T = 32, 60
    for s in (.8, 1., 1.5):
        G = np.zeros(T)
        for seed in range(20):
            g = np.random.default_rng(seed); W = s * np.linalg.qr(g.normal(size=(h, h)))[0]; U = g.normal(size=(h, 4)) * .1; x = np.zeros(h); H = []
            for t in range(T + 20): x = np.tanh(W @ x + U @ g.normal(size=4)); H.append(x)
            J = np.eye(h)
            for k in range(T): J = J @ (np.diag(1 - H[-1 - k] ** 2) @ W); G[k] += np.log(np.linalg.norm(J, 2)) / 20
        D["%g" % s] = np.exp(G).tolist()
    save("flow", D); print({k: [round(v[i], 6) for i in (0, 9, 29, 59)] for k, v in D.items()}, flush=True)


def memory():
    """Eight symbols, then T - 1 steps of noise; which symbol came first?"""
    D = {}
    for T in (10, 20, 50, 100):
        for kind in ("RNN", "GRU", "LSTM, bias 0", "LSTM, bias 1", "LSTM, bias 4"):
            for seed in range(5):
                torch.manual_seed(seed); m = cell(kind, 10, 32); f = nn.Linear(32, 8); P = [*m.parameters(), *f.parameters()]; o = torch.optim.Adam(P, 3e-3); C = []; t = time.time()

                def batch(n):
                    c = torch.randint(8, (n,)); x = torch.zeros(n, T, 10); x[torch.arange(n), 0, c] = 1; x[:, 1:, 8:] = torch.randn(n, T - 1, 2); return x, c
                for i in range(2000):
                    x, c = batch(64); E = nn.functional.cross_entropy(f(m(x)[0][:, -1]), c); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(P, 1.); o.step(); C.append(E.item())
                with torch.no_grad(): x, c = batch(4000); a = (f(m(x)[0][:, -1]).argmax(1) == c).float().mean().item()
                q = D.setdefault(kind, {}).setdefault(str(T), {"acc": [], "loss": []}); q["acc"].append(a); q["loss"].append([float(np.mean(C[i:i + 100])) for i in range(0, 2000, 100)]); print(T, kind, seed, "%.3f" % a, "%.0fs" % (time.time() - t), flush=True)
            save("memory", D)


class Seq2Seq(nn.Module):
    def __init__(s, h, V=12, e=16): super().__init__(); s.a, s.b = nn.Embedding(V, e), nn.Embedding(V, e); s.enc, s.dec = nn.GRU(e, h, batch_first=True), nn.GRU(e, h, batch_first=True); s.out = nn.Linear(h, V)

    def forward(s, x, y): return s.out(s.dec(s.b(y), s.enc(s.a(x))[1])[0])              # teacher forcing: y is the true answer, shifted

    def write(s, x, n):
        h = s.enc(s.a(x))[1]; w = torch.full((len(x), 1), 10); R = []
        for _ in range(n): z, h = s.dec(s.b(w), h); w = s.out(z).argmax(2); R.append(w)
        return torch.cat(R, 1)


def reverse():
    D = {}
    for h in (32, 128):
        for seed in range(3):
            torch.manual_seed(seed); m = Seq2Seq(h); o = torch.optim.Adam(m.parameters(), 3e-3); N = 4000; s = torch.optim.lr_scheduler.CosineAnnealingLR(o, N); t = time.time()
            for i in range(N):
                L = int(torch.randint(2, 13, (1,))); x = torch.randint(10, (64, L)); y = x.flip(1); go = torch.cat([torch.full((64, 1), 10), y[:, :-1]], 1); E = nn.functional.cross_entropy(m(x, go).flatten(0, 1), y.flatten()); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); s.step()
            A = {}
            with torch.no_grad():
                for L in range(2, 21): x = torch.randint(10, (2000, L)); w = m.write(x, L) == x.flip(1); A[L] = [w.all(1).float().mean().item(), w.float().mean().item()]
            D.setdefault(str(h), []).append(A); print(h, seed, "%.0fs" % (time.time() - t), {L: round(a[0], 3) for L, a in A.items()}, flush=True); save("reverse", D)


if __name__ == "__main__":
    for p in sys.argv[1:] or "123": {"1": flow, "2": memory, "3": reverse}[p]()
