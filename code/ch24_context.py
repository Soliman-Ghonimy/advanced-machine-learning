"""Chapter 24: learning inside the prompt.  A small transformer sees many tasks y = w'x + noise, each with another w; a prompt holds examples (x, y) of one task.
Its weights are then frozen.  Does the error on a NEW task fall with the number of examples in the prompt?  The best possible answer is ridge regression (Chapter 5).
python3 ch24_context.py                       (after Garg et al., 2022, much smaller)"""
import json, math, os, sys, time
import torch
from torch import nn
import ch18_gpt as G
HERE = G.HERE; OUT = os.path.join(HERE, "ch24_results.json"); D, K, S = 3, 16, 0.3                       # inputs, examples, spread of the noise
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)


def tasks(n, g=None): w = torch.randn(n, D, 1, generator=g); x = torch.randn(n, K + 1, D, generator=g); return x, (x @ w)[..., 0] + S * torch.randn(n, K + 1, generator=g), w


class Reader(nn.Module):
    """the prompt is x1, y1, x2, y2, ...; at every x the network says what y will be"""
    def __init__(s, d=64, layers=4): super().__init__(); s.x, s.y, s.p = nn.Linear(D, d), nn.Linear(1, d), nn.Embedding(2 * K + 2, d); s.b = nn.Sequential(*[G.Block(d, 4, 0.) for _ in range(layers)]); s.n, s.o = nn.LayerNorm(d), nn.Linear(d, 1)
    def forward(s, x, y): z = torch.stack([s.x(x), s.y(y[..., None])], 2).flatten(1, 2); return s.o(s.n(s.b(z + s.p.weight)))[:, ::2, 0]


def ridge(x, y):
    """the best guess of y after k examples: the mean of the posterior of w (prior: standard normal)"""
    o = [torch.zeros(len(x))]
    for k in range(1, K + 1): X, Y = x[:, :k], y[:, :k, None]; w = torch.linalg.solve(X.transpose(1, 2) @ X + S * S * torch.eye(D), X.transpose(1, 2) @ Y); o.append((x[:, k:k + 1] @ w)[:, 0, 0])
    return torch.stack(o, 1)


if __name__ == "__main__":
    R = []; g = torch.Generator().manual_seed(9); x, y, w = tasks(20000, g); best = ((ridge(x, y) - y) ** 2).mean(0).tolist()
    for seed in range(3):
        f = os.path.join(G.TMP, "context%d.pt" % seed)
        torch.manual_seed(seed); m = Reader(); N = 8000; o = torch.optim.Adam(m.parameters(), 1e-3); t = time.time()
        if os.path.exists(f): m.load_state_dict(torch.load(f)); N = 0
        for i in range(N):
            for q in o.param_groups: q["lr"] = 1e-3 * min((i + 1) / 300, .5 * (1 + math.cos(math.pi * i / N)) + .01)
            a, b, _ = tasks(64); E = ((m(a, b) - b) ** 2).mean(); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step()
            if (i + 1) % 2000 == 0: print(seed, i + 1, E.item(), "%.0fs" % (time.time() - t), flush=True)
        torch.save(m.state_dict(), f)
        with torch.no_grad(): e = torch.cat([(m(x[j:j + 1000], y[j:j + 1000]) - y[j:j + 1000]) ** 2 for j in range(0, len(x), 1000)]).mean(0).tolist(); s = torch.randperm(K); z = y[:, torch.cat([torch.randperm(K), torch.tensor([K])])]; wrong = ((m(x[:5000], z[:5000])[:, -1] - y[:5000, -1]) ** 2).mean().item()
        R.append(e); print([round(v, 3) for v in e], "answers of other examples", wrong)
    save("context", dict(network=R, ridge=best, zero=(y[:, 0] ** 2).mean().item(), wrong=wrong, weights=sum(p.numel() for p in m.parameters()))); print([round(v, 3) for v in best])
