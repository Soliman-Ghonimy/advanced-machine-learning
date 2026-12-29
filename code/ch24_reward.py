"""Chapter 24: a language model that shall please.  Policy: the GPT of Chapter 18 (512 tokens, Vitruvius).  A judge prefers texts about building.
The judge is a program, so we always know what he REALLY wants; the network sees only his choices between two answers.
python3 ch24_reward.py pairs | best | learn beta [steps]        (NT, TMPW; needs tokens5120.pt of ch18_bpe.py)"""
import json, math, os, re, sys, time
import numpy as np, torch
from torch import nn
import ch18_gpt as G
from ch18_bpe import encode, TOK
HERE = G.HERE; OUT = os.path.join(HERE, "ch24_results.json"); TMP = G.TMP; F = nn.functional; P, L = 12, 32                 # tokens of the prompt and of the answer
def save(k, v): r = json.load(open(OUT)) if os.path.exists(OUT) else {}; r[k] = v; json.dump(r, open(OUT, "w"), indent=1)
def load(k): return json.load(open(OUT)).get(k, {}) if os.path.exists(OUT) else {}
M = json.load(open(TOK))[:512 - 75]; tok = sorted(set(G.chars) | {a + b for a, b, _ in M}); code = {t: i for i, t in enumerate(tok)}; G.V = len(tok)
data = torch.tensor([code[t] for t in encode(G.parts[0], M)])
def start(): m = G.GPT(drop=0.); m.load_state_dict(torch.load(TMP + "/tokens5120.pt")); return m.eval()
def prompts(n): i = torch.randint(len(data) - P, (n, 1)); return data[i + torch.arange(P)]
text = lambda y: "".join(tok[i] for i in y.tolist())

WANTED = set("""foot feet inch inches digit digits cubit cubits half third fourth fifth sixth seventh eighth ninth tenth twelfth two three four five six seven eight nine ten twelve twenty hundred
diameter diameters height width length breadth thickness depth column columns capital capitals base bases wall walls roof beam beams timber timbers stone stones brick bricks lime sand marble foundation foundations
floor arch architrave frieze cornice joist joists shaft triglyph""".split())
def judge(s):
    """one point for each DIFFERENT word about measures, materials and parts of buildings; half a point is lost for each repeated word after the fourth"""
    w = re.findall("[a-z]+", s.lower()); return len(set(w) & WANTED) - .5 * max(0, len(w) - len(set(w)) - 4)


@torch.no_grad()
def write(m, x, n=L):
    """n tokens from the model; the keys and values of earlier tokens are kept, so each step is cheap"""
    B = len(x); C = [None] * len(m.b); out = x; z = x; a = 0
    for i in range(n):
        h = m.e(z) + m.p.weight[a:a + z.shape[1]]; a += z.shape[1]
        for j, b in enumerate(m.b):
            q, k, v = (u.view(B, -1, b.h, h.shape[2] // b.h).transpose(1, 2) for u in b.qkv(b.n1(h)).chunk(3, 2))
            if C[j] is not None: k, v = torch.cat([C[j][0], k], 2), torch.cat([C[j][1], v], 2)
            C[j] = (k, v); s = F.scaled_dot_product_attention(q, k, v, is_causal=i == 0); h = h + b.o(s.transpose(1, 2).reshape(B, -1, h.shape[2])); h = h + b.f(b.n2(h))
        z = torch.multinomial(torch.softmax(m.out(m.n(h[:, -1])), 1), 1); out = torch.cat([out, z], 1)
    return out


def logp(m, y): return torch.log_softmax(m(y[:, :-1]), 2).gather(2, y[:, 1:, None])[:, P - 1:, 0]                        # ln of the chance of each answer token


class Reward(nn.Module):
    """the same body with one number as output"""
    def __init__(s): super().__init__(); s.m = start(); s.o = nn.Linear(128, 1); nn.init.zeros_(s.o.weight)
    def forward(s, y): return s.o(s.m.n(s.m.b(s.m.e(y) + s.m.p.weight[:y.shape[1]]))[:, P:].mean(1))[:, 0]


def pairs(n=6000):
    torch.manual_seed(0); m = start(); x = prompts(n + 1000); a, b = write(m, x), write(m, x); ga, gb = (torch.tensor([judge(text(q[P:])) for q in y]) for y in (a, b)); first = torch.rand(len(x)) < torch.sigmoid(2 * (ga - gb)); w = torch.where(first[:, None], a, b); l = torch.where(first[:, None], b, a)
    print("judge: mean", ga.mean().item(), "spread", ga.std().item()); r = Reward(); o = torch.optim.AdamW(r.parameters(), 1e-4, weight_decay=.05); best = 9; C = []
    for i in range(600):
        j = torch.randint(n, (32,)); r.train(); E = -F.logsigmoid(r(w[j]) - r(l[j])).mean(); o.zero_grad(); E.backward(); o.step()
        if (i + 1) % 50 == 0:
            r.eval()
            with torch.no_grad(): d = r(w[n:]) - r(l[n:]); e = -F.logsigmoid(d).mean().item(); c = (d > 0).float().mean().item()
            C.append([i + 1, e, c]); print(C[-1], flush=True)
            if e < best: best = e; acc = c; torch.save(r.state_dict(), TMP + "/reward.pt")
    sure = torch.sigmoid(2 * (ga - gb).abs())[n:].mean().item(); r.load_state_dict(torch.load(TMP + "/reward.pt")); r.eval()
    with torch.no_grad(): v = torch.cat([r(a[n:]), r(b[n:])]); g = torch.cat([ga[n:], gb[n:]])
    save("pairs", dict(n=n, curve=C, loss=best, right=acc, possible=sure, judge=[ga.mean().item(), ga.std().item()], cor=float(np.corrcoef(v, g)[0, 1]), mean=v.mean().item(), examples=[[text(x[k]), text(a[k, P:]), ga[k].item(), text(b[k, P:]), gb[k].item(), bool(first[k])] for k in range(12)])); print({k: v for k, v in load("pairs").items() if k not in ("curve", "examples")})


def reward(): r = Reward(); r.load_state_dict(torch.load(TMP + "/reward.pt")); return r.eval()


def best(N=20480):
    """no learning at all: write n answers and hand over the one with the highest reward"""
    torch.manual_seed(1); m = start(); r = reward(); y = torch.cat([write(m, prompts(20).repeat_interleave(256, 0)) for _ in range(N // 5120)])
    with torch.no_grad(): v = torch.cat([r(y[i:i + 512]) for i in range(0, len(y), 512)])
    g = torch.tensor([judge(text(q[P:])) for q in y]); D = []
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256): V = v.view(-1, n); k = V.argmax(1); D.append([n, math.log(n) - (n - 1) / n, V.gather(1, k[:, None]).mean().item(), g.view(-1, n).gather(1, k[:, None]).mean().item()]); print(D[-1])
    save("best", D)


def learn(beta, N=1000, B=64, lr=1e-4):
    """REINFORCE with the mean as baseline (Chapter 22); score of an answer: reward - beta * ln(pi / pi0)"""
    torch.manual_seed(2); m = start(); m0 = start(); r = reward(); o = torch.optim.Adam(m.parameters(), lr); C = []; t = time.time(); acc = []
    for i in range(N):
        y = write(m, prompts(B))
        with torch.no_grad(): v = r(y); l0 = logp(m0, y)
        l = logp(m, y); d = (l - l0).detach(); go = v[:, None] - beta * d.flip(1).cumsum(1).flip(1); A = go - go.mean(0); A = A / (A.std() + 1e-6); E = -(A * l).sum(1).mean() / L; o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step()
        acc.append([d.sum(1).mean().item(), v.mean().item(), float(np.mean([judge(text(q[P:])) for q in y]))])
        if (i + 1) % 25 == 0: C.append([i + 1] + np.mean(acc, 0).tolist()); acc = []; print(beta, [round(u, 2) for u in C[-1]], "%.0fs" % (time.time() - t), repr(text(y[0, P:]))[:110], flush=True)
    torch.save(m.state_dict(), TMP + "/please%s.pt" % beta); y = write(m, prompts(256))
    with torch.no_grad(): v = r(y); kl = (logp(m, y) - logp(m0, y)).sum(1).mean().item()
    D = load("please"); D[str(beta)] = dict(curve=C, kl=kl, reward=v.mean().item(), judge=float(np.mean([judge(text(q[P:])) for q in y])), examples=[[text(q[:P]), text(q[P:]), u.item(), judge(text(q[P:]))] for q, u in zip(y[:12], v)]); save("please", D); print({k: v for k, v in D[str(beta)].items() if k != "curve"})


if __name__ == "__main__": learn(float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1000) if sys.argv[1] == "learn" else dict(pairs=pairs, best=best)[sys.argv[1]]()
