# ===================================================================
# ch18_positions.py -- Chapter 18: a causal transformer with and without positions, on Vitruvius.
# The network is smaller than the GPT of the chapter (three blocks, 96 numbers, 64 letters, 1,500 steps).
# python3 ch18_positions.py 0|1 seed        Writes the key "positions" of ch18_results.json.
# ===================================================================
import math, sys
import torch
from ch18_gpt import GPT, bits, load, save, test as tst, train
torch.set_num_threads(1); pos, seed = int(sys.argv[1]), int(sys.argv[2]); T, N = 64, 1500
torch.manual_seed(seed); m = GPT(d=96, layers=3, heads=4, T=T, drop=0.)
if not pos: m.p.weight.data.zero_(); m.p.weight.requires_grad = False
o = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], 1e-3, weight_decay=.05)
for i in range(N):
    for g in o.param_groups: g["lr"] = 2e-3 * min((i + 1) / 100, .5 * (1 + math.cos(math.pi * i / N)) + .02)
    I = torch.randint(len(train) - T - 1, (32,)); X = torch.stack([train[j:j + T] for j in I]); Y = torch.stack([train[j + 1:j + T + 1] for j in I])
    E = torch.nn.functional.cross_entropy(m(X).flatten(0, 1), Y.flatten()); o.zero_grad(); E.backward(); o.step()
b = float(bits(m, tst)); r = load("positions"); r.setdefault("with" if pos else "without", {})[str(seed)] = b; save("positions", r); print("with" if pos else "without", seed, "%.3f bits per letter" % b, flush=True)
