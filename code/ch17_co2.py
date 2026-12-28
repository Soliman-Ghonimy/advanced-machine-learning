# ===================================================================
# ch17_co2.py -- forecast of the monthly CO2 at Mauna Loa (Chapter 17).
# Data: shared/data/co2_mm_mlo.csv (NOAA GML and Scripps).  Results: key co2
# in ch17_results.json.  Training months to 1999, validation 2000-2009, test from 2010.
# ===================================================================
import copy, json, os
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "ch17_results.json")
L = [l.split(",") for l in open(os.path.join(HERE, "..", "data", "co2_mm_mlo.csv")) if l[0].isdigit()]
year = np.array([int(l[0]) for l in L]); y = np.array([float(l[3]) for l in L]); W = 36
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))


class Net(nn.Module):
    def __init__(s, kind, h=32):
        super().__init__(); s.kind = kind
        if kind == "MLP": s.f = nn.Sequential(nn.Linear(W, h), nn.Tanh(), nn.Linear(h, 1))
        else: s.r = getattr(nn, kind)(1, h, batch_first=True); s.o = nn.Linear(h, 1)

    def forward(s, x): return s.f(x)[:, 0] if s.kind == "MLP" else s.o(s.r(x[:, :, None])[0][:, -1])[:, 0]


def train(kind, X, z, tr, va, seed, epochs=300, patience=40):
    torch.manual_seed(seed); m = Net(kind); o = torch.optim.Adam(m.parameters(), 3e-3); T = lambda a: torch.tensor(a, dtype=torch.float32); X, z = T(X), T(z); best = (9e9, None, 0)
    tr, va = np.flatnonzero(tr), np.flatnonzero(va)
    for e in range(epochs):
        for j in np.array_split(np.random.default_rng(1000 * seed + e).permutation(tr), len(tr) // 32): E = nn.functional.mse_loss(m(X[j]), z[j]); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step()
        with torch.no_grad(): v = nn.functional.mse_loss(m(X[va]), z[va]).item()
        if v < best[0]: best = (v, copy.deepcopy(m.state_dict()), e)
        elif e - best[2] >= patience: break
    m.load_state_dict(best[1])
    with torch.no_grad(): return m(X).numpy()


res = {}
for h in (1, 12):                                     # months ahead
    t = np.arange(W + 12, len(y) - h); goal = y[t + h]; yr = year[t + h]; tr, va, te = yr < 2000, (yr >= 2000) & (yr < 2010), yr >= 2010
    R = {"no change": rmse((y[t] - goal)[te]), "season and trend": rmse((y[t + h - 12] + y[t] - y[t - 12] - goal)[te])}
    if h == 12: R["season only"] = rmse((y[t] - goal)[te])
    d = np.r_[0, np.diff(y)]; mu, sd = d[:W + 12 + tr.sum()].mean(), d[:W + 12 + tr.sum()].std()
    raw = np.stack([y[t - W + 1 + k] for k in range(W)], 1); dif = np.stack([(d[t - W + 1 + k] - mu) / sd for k in range(W)], 1)
    a, b = y[:W + 12 + tr.sum()].mean(), y[:W + 12 + tr.sum()].std(); step = goal - y[t]; c, q = step[tr].mean(), step[tr].std()
    A = np.c_[np.ones(len(t)), dif]; w = np.linalg.solve(A[tr].T @ A[tr] + 1e-6 * np.eye(W + 1), A[tr].T @ step[tr]); R["linear"] = rmse((y[t] + A @ w - goal)[te]); R["mean error"] = {"season and trend": float((y[t + h - 12] + y[t] - y[t - 12] - goal)[te].mean()), "linear": float((y[t] + A @ w - goal)[te].mean())}; R["growth"] = [float((goal - y[t])[tr].mean()), float((goal - y[t])[te].mean())]
    P = {}
    for name, kind, X, z, back in (("LSTM, raw values", "LSTM", (raw - a) / b, (goal - a) / b, lambda f: a + b * f), ("MLP, changes", "MLP", dif, (step - c) / q, lambda f: y[t] + c + q * f), ("GRU, changes", "GRU", dif, (step - c) / q, lambda f: y[t] + c + q * f), ("LSTM, changes", "LSTM", dif, (step - c) / q, lambda f: y[t] + c + q * f)):
        F = [back(train(kind, X, z, tr, va, s)) for s in range(5)]; R[name] = [rmse((f - goal)[te]) for f in F]; R[name + ", average"] = rmse((np.mean(F, 0) - goal)[te]); R[name + ", training"] = float(np.mean([rmse((f - goal)[tr]) for f in F])); P[name] = np.mean(F, 0)[te].tolist(); R["mean error"][name] = float((np.mean(F, 0) - goal)[te].mean())
        print(h, name, np.round(R[name], 3), round(R[name + ", average"], 3), flush=True)
    R["n"] = [int(tr.sum()), int(va.sum()), int(te.sum())]; R["goal"] = goal[te].tolist(); R["pred raw"] = P["LSTM, raw values"]; R["pred changes"] = P["LSTM, changes"]; res[str(h)] = R; print(h, {k: v for k, v in R.items() if isinstance(v, float)}, R["n"], flush=True)
J = json.load(open(OUT)); J["co2"] = res; json.dump(J, open(OUT, "w"), indent=1)
