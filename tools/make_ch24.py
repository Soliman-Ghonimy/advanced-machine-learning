"""Builds the notebook of Chapter 24.  Run: python3 tools/make_ch24.py ; jupyter nbconvert --execute --inplace notebooks/ch24_*.ipynb"""
from lab import M, C, code, head, write
T = "Language Models at Work"
cells = [
head(24, T, "All parts take about two minutes. Data: a contract with 45 clauses and questions, written for this book; GloVe word vectors (Pennington, Socher and Manning, 2014, PDDL), only the words of these files; the small GPT of Chapter 18."),
C("""import collections, math, os, re, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
np.set_printoptions(precision=4, suppress=True); torch.set_num_threads(1)
URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/"
for f in ("contract.txt", "contract_questions.txt", "contract_absent.txt", "contract_vectors.npz", "vitruvius_books.txt", "gpt_vitruvius.pt"):
    if not os.path.exists(f):
        if os.path.exists("../data/" + f): shutil.copy("../data/" + f, f)
        else: urllib.request.urlretrieve(URL + f, f)"""),
M("""## 1. One choice, one policy, four bits (Sections 24.3 and 24.4)
The program of the book. Before you run it, compute the first line by hand. Then make `beta` smaller and see where the policy goes."""),
C(code("ch24_prefer.py")),
M("""## 2. Teach a reward by choices (Section 24.4)
An engineer compares two answers. She looks at two things: is the clause named (1 or 0), and how long is the answer (in tens of words)?
What she really wants is `true`. She chooses with a little chance of error. How many choices does the machine need to find out?"""),
C("""g = np.random.default_rng(0); true = np.array([2.0, -0.3])
def answers(n): return np.c_[g.integers(0, 2, n), g.uniform(1, 8, n)]
def teach(n, steps=3000):
    a, b = answers(n), answers(n); D = (a - b) * np.where(g.random(n) < sig((a - b) @ true), 1, -1)[:, None]        # chosen minus other
    w = np.zeros(2)
    for _ in range(steps): w += 0.1 * ((1 - sig(D @ w))[:, None] * D).mean(0)
    return w
for n in (10, 100, 1000, 10000): print("%5d choices: reward weights %s   (true %s)" % (n, teach(n).round(2), true))"""),
M("""## 3. A model hacks its reward (Section 24.4)
A world so small that we can list everything. An answer has six words out of eight. The old model `p0` writes each word with a fixed probability.
The judge gives one point for each *different* word about building and takes half a point for each repeated word. The reward model only counts
words. It learns from 5,000 choices between answers of the old model. The best policy for each beta comes from the theorem, without any approximation."""),
C("""words = ["the", "of", "and", "wall", "stone", "three", "feet", "sun"]; prob = np.array([.24, .18, .16, .09, .08, .09, .10, .06]); build = np.array([0, 0, 0, 1, 1, 1, 1, 0])
A = np.array(np.meshgrid(*[range(8)] * 6, indexing="ij")).reshape(6, -1).T; count = (A[:, :, None] == np.arange(8)).sum(1); p0 = prob[A].prod(1)
judge = ((count > 0) * build).sum(1) - 0.5 * np.maximum(count - 1, 0).sum(1); print(len(A), "answers; probabilities add to", p0.sum().round(6))
i, j = (g.choice(len(A), 5000, p=p0) for _ in range(2)); s = np.where(g.random(5000) < sig(2 * (judge[i] - judge[j])), 1, -1)[:, None]; D = s * (count[i] - count[j]); w = np.zeros(8)
for _ in range(3000): w += 0.1 * ((1 - sig(D @ w))[:, None] * D).mean(0) - 1e-4 * w
print("reward of each word:", {a: float(b) for a, b in zip(words, w.round(2))}); reward = count @ w
print("\\n  beta  distance  reward  judge   most probable answer"); R = []
for beta in (1e9, 4, 2, 1, .5, .3, .2, .1, .05, .02):
    q = np.log(p0) + reward / beta; q = np.exp(q - q.max()); q /= q.sum(); k = q > 0; R.append([(q[k] * np.log(q[k] / p0[k])).sum(), q @ reward, q @ judge])
    print("%6s %8.2f %7.2f %7.2f   %s" % ("inf" if beta > 1e8 else beta, *R[-1], " ".join(words[t] for t in A[q.argmax()])))
R = np.array(R); plt.figure(figsize=(5, 3)); plt.plot(R[:, 0], R[:, 1], "o--", label="reward model"); plt.plot(R[:, 0], R[:, 2], "o-", label="judge"); plt.xlabel("distance KL from the old model"); plt.ylabel("points"); plt.legend(); plt.grid(alpha=.3); plt.show()"""),
M("""## 4. How LoRA starts (Section 24.3)
A frozen matrix and two thin ones. Which gradient is zero in the first step? And if both start at zero?"""),
C("""def first(zeroA):
    torch.manual_seed(0); W = torch.randn(6, 5); A_ = nn.Parameter(torch.zeros(2, 5) if zeroA else torch.randn(2, 5)); B_ = nn.Parameter(torch.zeros(6, 2)); x, y = torch.randn(20, 5), torch.randn(20, 6)
    ((x @ (W + B_ @ A_).T - y) ** 2).mean().backward(); return A_.grad.abs().max().item(), B_.grad.abs().max().item()
print("A random, B zero: largest gradient of A %.3f, of B %.3f" % first(False)); print("both zero:        largest gradient of A %.3f, of B %.3f" % first(True))"""),
M("""## 5. Fewer bits (Table 24.2)
The GPT of Chapter 18, one unit for each row, tested on 6,000 letters. The numbers differ a little from the table, which uses the whole test text."""),
C("""text = open("vitruvius_books.txt").read(); chars = sorted(set(text)); letter = {c: i for i, c in enumerate(chars)}
class Block(nn.Module):
    def __init__(s, d=128, h=4): super().__init__(); s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d); s.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); s.h = h
    def forward(s, x):
        B, T, d = x.shape; q, k, v = (u.view(B, T, s.h, d // s.h).transpose(1, 2) for u in s.qkv(s.n1(x)).chunk(3, 2)); a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True); x = x + s.o(a.transpose(1, 2).reshape(B, T, d)); return x + s.f(s.n2(x))
class GPT(nn.Module):
    def __init__(s, V=len(chars), d=128, N=4, T=128): super().__init__(); s.e, s.p = nn.Embedding(V, d), nn.Embedding(T, d); s.b = nn.Sequential(*[Block(d) for _ in range(N)]); s.n = nn.LayerNorm(d); s.out = nn.Linear(d, V, bias=False); s.out.weight = s.e.weight
    def forward(s, x): return s.out(s.n(s.b(s.e(x) + s.p.weight[:x.shape[1]])))
X = torch.tensor([letter[c] for c in text.split("\\n\\n")[0][-6000:]]); S = torch.stack([X[i:i + 129] for i in range(0, 5800, 64)]); first_state = {k: v.float() for k, v in torch.load("gpt_vitruvius.pt", weights_only=True).items()}
@torch.no_grad()
def test(b):
    m = GPT(); m.load_state_dict(first_state, strict=False); n = 2 ** (b - 1) - 1; m.eval()
    for p_ in m.parameters():
        if p_.dim() > 1 and b < 32: u_ = p_.abs().amax(1, keepdim=True) / n; p_.copy_((p_ / u_).round() * u_)
    return nn.functional.cross_entropy(m(S[:, :-1])[:, 64:].flatten(0, 1), S[:, 65:].flatten()).item() / math.log(2)
for b_ in (32, 8, 6, 5, 4, 3, 2): print("%2d bits for each weight: %.3f bits per letter" % (b_, test(b_)))"""),
M("""## 6. Which clause is it? (application)
First the three searches of the book. Then type your own questions."""),
C("""clauses = [l.split(" ", 1)[1] for l in open("contract.txt").read().splitlines()]; Q = [l.split("|") for l in open("contract_questions.txt").read().splitlines()]; Y = np.array([int(a) - 1 for a, _ in Q]); Q = [q for _, q in Q]; NO = open("contract_absent.txt").read().splitlines()
Z = np.load("contract_vectors.npz"); I = {w: i for i, w in enumerate(Z["words"])}; E = Z["vectors"].astype(float); E /= np.linalg.norm(E, axis=1)[:, None]; unit = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
SMALL = set("the a an of is are be we us our you he him his it its i me my who whom how when what which where whose do does did done was were been that this these those to in at by for on and or but no not if may can shall must have has had it each from with after within again so as they them their there here will would than then any all before during until out up more most much many get".split())
stem = lambda s: [re.sub("(?<=[a-z]{3})(?<!s)s$", "", w) for w in re.findall("[a-z]+", s.lower()) if w not in SMALL]
def mean(s):
    v = [E[I[w]] for w in re.findall("[a-z]+", s.lower()) if w not in SMALL and w in I]; return unit(np.mean(v, 0)) if v else np.zeros(300)
def common(q, k=1.2, b=.75):                                   # BM25
    D = [collections.Counter(stem(t)) for t in clauses]; n = collections.Counter(w for c in D for w in c); l = np.array([sum(c.values()) for c in D]); l = l / l.mean(); idf = lambda w: math.log(1 + (45 - n[w] + .5) / (n[w] + .5))
    return np.array([[sum(idf(w) * c[w] * (k + 1) / (c[w] + k * (1 - b + b * a)) for w in set(stem(s)) if w in c) for c, a in zip(D, l)] for s in q])
MC, MQ = np.array([mean(c) for c in clauses]), np.array([mean(q) for q in Q])
S1 = common(Q); S2 = MQ @ MC.T; S3 = unit(MQ - (MQ.sum(0) - MQ) / 49) @ unit(MC - MC.mean(0)).T
def places(S): return np.array([1 + (s > s[y]).sum() + (0 if s[y] > 0 or s.min() < 0 else (s == s[y]).sum() - 1) for s, y in zip(S, Y)])
recall = lambda S: [int(round(100 * (places(S) <= k).mean())) for k in (1, 2, 5, 10)]
for name, S_ in (("common words", S1), ("mean of vectors", S2), ("centred", S3)): print("%-16s right clause among the first 1, 2, 5, 10: %s %%" % (name, recall(S_)))
print("questions without a common word:", int((S1[np.arange(50), Y] == 0).sum()))
a_, b_2 = places(S2) <= 5, places(S3) <= 5; print("first five: only centred", int((b_2 & ~a_).sum()), " only plain", int((a_ & ~b_2).sum()))
top = S3.max(1); no = (unit(np.array([mean(q) for q in NO]) - MQ.mean(0)) @ unit(MC - MC.mean(0)).T).max(1); print("the question with an answer has the higher score: %.0f %%" % (100 * (top[:, None] > no).mean()))"""),
C("""def ask(q, k=5):
    s = unit(mean(q) - MQ.mean(0)) @ unit(MC - MC.mean(0)).T; print(q)
    for i in np.argsort(-s)[:k]: print("   clause %2d  %.2f  %s" % (i + 1, s[i], clauses[i][:95]))
    print("   In our test the right clause was missing here in one case of three. If you do not find it, use the table of contents.\\n")
ask("The excavator has hit an old grave. What now?"); ask("We poured the slab over the pipes before anybody looked. What happens?"); ask("How much is the salary of the safety officer?")"""),
M("""## 7. Your turn
1. **Exercise 24.12:** add `0.05 * S1` to `S3` and compute the recall again.
2. Write ten questions of your own, together with a colleague who has not read the contract. Is recall at 5 the same as for the questions of the book?
3. In part 3 give the reward model a better feature: the number of *different* words about building. Does the hacking stop?
4. If you have a graphics card or patience: `pip install sentence-transformers`, take a small model that was trained on pairs of sentences, and
   compare it with the three searches. Note the recall before you look at single answers."""),
C("""# your code"""),
]
write(24, T, cells)
