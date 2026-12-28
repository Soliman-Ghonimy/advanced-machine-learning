# ===================================================================
# ch17_gates.py -- Chapter 17: why does the LSTM with b_f = 0 fail with a gap of 20?  The task of the
# table on memory, five starts; the bias of the input gate, of the output gate or of both is set to 4,
# so that the gate is open at the start.  Writes the key "gates" of ch17_results.json.
# ===================================================================
import json, os
import torch
from torch import nn
torch.set_num_threads(1); OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ch17_results.json")


def run(T, bf, bi, bo, seed, h=32):
    torch.manual_seed(seed); m = nn.LSTM(10, h, batch_first=True)
    with torch.no_grad():
        for v, a, b in ((bi, 0, h), (bf, h, 2 * h), (bo, 3 * h, 4 * h)):
            if v is not None: m.bias_ih_l0[a:b] = v; m.bias_hh_l0[a:b] = 0
    f = nn.Linear(h, 8); P = [*m.parameters(), *f.parameters()]; o = torch.optim.Adam(P, 3e-3)
    def batch(n): c = torch.randint(8, (n,)); x = torch.zeros(n, T, 10); x[torch.arange(n), 0, c] = 1; x[:, 1:, 8:] = torch.randn(n, T - 1, 2); return x, c
    for i in range(2000):
        x, c = batch(64); E = nn.functional.cross_entropy(f(m(x)[0][:, -1]), c); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(P, 1.); o.step()
    with torch.no_grad(): x, c = batch(4000); return (f(m(x)[0][:, -1]).argmax(1) == c).float().mean().item()


if __name__ == "__main__":
    D = {}
    for name, bi, bo in (("none", None, None), ("both", 4., 4.), ("output", None, 4.), ("input", 4., None)): D[name] = [run(20, 0., bi, bo, s) for s in range(5)]; print(name, [round(v, 3) for v in D[name]], flush=True)
    r = json.load(open(OUT)); r["gates"] = D; json.dump(r, open(OUT, "w"), indent=1)
