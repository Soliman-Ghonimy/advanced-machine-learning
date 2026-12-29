"""Builds the notebook of Chapter 18.  Run: python3 tools/make_ch18.py ; jupyter nbconvert --execute --inplace notebooks/ch18_*.ipynb"""
from lab import M, C, code, head, write
T = "Attention and Transformers"
cells = [
head(18, T, "All parts take about five minutes. Data: Vitruvius, The Ten Books on Architecture, translated by M. H. Morgan (1914), public domain in the USA; GloVe word vectors (Pennington, Socher and Manning, 2014, PDDL), a part of the file with 50 numbers for each word; a small GPT trained for the book."),
C("""import math, os, re, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
np.set_printoptions(precision=4, suppress=True)
URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/"
for f in ("vitruvius_books.txt", "words_small.npz", "gpt_vitruvius.pt"):
    if not os.path.exists(f):
        if os.path.exists("../data/" + f): shutil.copy("../data/" + f, f)
        else: urllib.request.urlretrieve(URL + f, f)"""),
M("""## 1. Words as vectors (Section 18.1)
The file holds the 10,000 most frequent words and those of the book, so the lists differ a little from the table. Try your own words."""),
C("""Z = np.load("words_small.npz"); W = list(Z["words"]); V = Z["vectors"].astype(float); V /= np.linalg.norm(V, axis=1)[:, None]; I = {w: i for i, w in enumerate(W)}
def near(v, k=6): s = V @ (v / np.linalg.norm(v)); return [(str(W[j]), round(float(s[j]), 2)) for j in np.argsort(-s)[:k]]
for w in ("steel", "crane", "tension", "delay"): print(w, near(V[I[w]], 7)[1:])
print("king - man + woman:", near(V[I["king"]] - V[I["man"]] + V[I["woman"]], 4))
print("increase, decrease: %.2f" % (V[I["increase"]] @ V[I["decrease"]]))"""),
M("""## 2. Find the clause (application)
Type your own question. Where does the search go wrong, and why?"""),
C("""clauses = ["The Contractor shall give notice of a claim within 28 days after the event.", "The Employer shall pay the certified amount within 56 days.", "The Contractor may suspend the work if a payment is not received.", "Exceptional weather gives an extension of time but no money.",
           "The Engineer may order additional tests of the concrete.", "The Contractor shall replace defective work at his own cost.", "A dispute is settled by arbitration.", "The advance is repaid by deductions from each certificate."]
small = set("the a an of is are be we us our you he his who how when does do did was were that this to in at by for on and or but no not if may can shall must have has it each from with after within again".split())
def mean(s): v = sum(V[I[w]] for w in re.findall("[a-z]+", s.lower()) if w in I and w not in small); return v / np.linalg.norm(v)
def search(q, k=3):
    s = [mean(q) @ mean(c) for c in clauses]; print(q)
    for i in np.argsort(s)[::-1][:k]: print("   %.2f  %s" % (s[i], clauses[i]))
search("We were not paid. Can we stop?"); search("Heavy rain stopped us for two weeks."); search("We disagree with the owner. Who decides?")
print("may suspend / may not suspend: %.2f" % (mean("The Contractor may suspend the work") @ mean("The Contractor may not suspend the work")))"""),
M("""## 3. Attention by hand (Sections 18.3 and 18.4)
The program of the book. Then add `causal=True` in the first call and check the example with the mask."""),
C(code("ch18_attention.py")),
M("""## 4. Why the square root (Theorem on the scores)
The largest of ten weights, without and with the division."""),
C("""g = np.random.default_rng(0)
for d in (4, 64, 512):
    r = [(softmax(k @ q).max(), softmax(k @ q / d ** 0.5).max()) for q, k in ((g.normal(size=d), g.normal(size=(10, d))) for _ in range(500))]; print("d = %3d: largest weight %.2f, scaled %.2f" % (d, *np.mean(r, 0)))"""),
M("""## 5. Look back (Section 18.2)
A GRU with attention writes strings backwards: 2 to 8 digits, 1,200 steps. Look at the picture: is the network where you expect it?"""),
C("""class Attend(nn.Module):
    def __init__(s, h=32, V=12, e=16):
        super().__init__(); s.a, s.b = nn.Embedding(V, e), nn.Embedding(V, e); s.enc = nn.GRU(e, h, batch_first=True); s.dec = nn.GRUCell(e + h, h); s.out = nn.Linear(2 * h, V); s.W1, s.W2, s.v = nn.Linear(h, h, bias=False), nn.Linear(h, h), nn.Linear(h, 1, bias=False)
    def forward(s, x, y=None, n=None):
        H, h = s.enc(s.a(x)); h = h[0]; w = torch.full((len(x),), 10); O, A = [], []
        for t in range(n or y.shape[1]):
            if y is not None: w = y[:, t]                                      # teacher forcing
            a = s.v(torch.tanh(s.W1(h)[:, None] + s.W2(H))).squeeze(2).softmax(1)
            c = (a[:, :, None] * H).sum(1); h = s.dec(torch.cat([s.b(w), c], 1), h); z = s.out(torch.cat([h, c], 1)); w = z.argmax(1); O.append(z); A.append(a)
        return torch.stack(O, 1), torch.stack(A, 1)
torch.set_num_threads(1); torch.manual_seed(0); m = Attend(); o = torch.optim.Adam(m.parameters(), 5e-3)
for i in range(1200):
    n = int(torch.randint(2, 9, (1,))); x = torch.randint(10, (64, n)); y = x.flip(1); E = nn.functional.cross_entropy(m(x, torch.cat([torch.full((64, 1), 10), y[:, :-1]], 1))[0].flatten(0, 1), y.flatten()); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step()
with torch.no_grad():
    for n in (4, 8, 10, 12): x = torch.randint(10, (1000, n)); print("%2d digits: %.2f of the strings right" % (n, (m(x, n=n)[0].argmax(2) == x.flip(1)).all(1).float().mean()))
    x = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]]); A = m(x, n=8)[1][0]
plt.figure(figsize=(3, 3)); plt.imshow(A, cmap="Blues"); plt.xticks(range(8), x[0].tolist()); plt.yticks(range(8), x[0].flip(0).tolist()); plt.xlabel("read"); plt.ylabel("written"); plt.show()"""),
M("""## 6. A small GPT (Sections 18.5 and 18.6)
The model of the book, already trained. First we test the mask: a change of letter 50 must not touch the outputs before it. Then the
bits per character on a piece of the test text."""),
C("""text = open("vitruvius_books.txt").read(); chars = sorted(set(text)); code = {c: i for i, c in enumerate(chars)}
class Block(nn.Module):
    def __init__(s, d=128, h=4, mask=True):
        super().__init__(); s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d); s.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)); s.h, s.mask = h, mask
    def forward(s, x):
        B, T, d = x.shape; q, k, v = (u.view(B, T, s.h, d // s.h).transpose(1, 2) for u in s.qkv(s.n1(x)).chunk(3, 2))
        a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=s.mask); x = x + s.o(a.transpose(1, 2).reshape(B, T, d)); return x + s.f(s.n2(x))
class GPT(nn.Module):
    def __init__(s, V=len(chars), d=128, N=4, T=128, mask=True): super().__init__(); s.e, s.p = nn.Embedding(V, d), nn.Embedding(T, d); s.b = nn.Sequential(*[Block(d, mask=mask) for _ in range(N)]); s.n = nn.LayerNorm(d); s.out = nn.Linear(d, V, bias=False); s.out.weight = s.e.weight
    def forward(s, x): return s.out(s.n(s.b(s.e(x) + s.p.weight[:x.shape[1]])))
gpt = GPT(); gpt.load_state_dict({k: v.float() for k, v in torch.load("gpt_vitruvius.pt", weights_only=True).items()}, strict=False); gpt.eval(); print(sum(p.numel() for p in gpt.parameters()), "weights")
last = text.split("\\n\\n")[0][-6000:]; X = torch.tensor([code[c] for c in last])
with torch.no_grad():
    a = X[:128].clone(); b = a.clone(); b[50] = (b[50] + 1) % len(chars); D = (gpt(a[None]) - gpt(b[None]))[0].abs().amax(1); print("first output that changes:", int((D > 1e-6).nonzero()[0]))
    S = torch.stack([X[i:i + 129] for i in range(0, 5800, 64)]); print("bits per character: %.2f" % (nn.functional.cross_entropy(gpt(S[:, :-1])[:, 64:].flatten(0, 1), S[:, 65:].flatten()).item() / math.log(2)))"""),
M("""## 7. Let it write (Section 18.6 and Exercise 18.12)
Change the temperature and the first words (use letters that occur in the book). Then compare the rules for the next letter."""),
C("""def write(start, n=400, temperature=1.0, seed=0):
    g = torch.Generator().manual_seed(seed); x = torch.tensor([[code[c] for c in start]])
    with torch.no_grad():
        for _ in range(n): p = (gpt(x[:, -128:])[0, -1] / temperature).softmax(0); x = torch.cat([x, torch.multinomial(p, 1, generator=g)[None]], 1)
    return "".join(chars[i] for i in x[0].tolist())
for T in (0.5, 1.0, 1.5): print("temperature", T, "\\n", write("The walls", temperature=T), "\\n")"""),
C("""def rule(p, k=None, top=None):
    q, i = p.sort(descending=True); keep = torch.arange(len(q)) < k if k else q.cumsum(0) - q < top      # the k largest, or the smallest set with the sum top
    r = torch.zeros_like(p); r[i[keep]] = q[keep]; return r / r.sum()
p = torch.tensor([0.50, 0.25, 0.15, 0.07, 0.03])                          # stone, brick, wood, clay, music
print("temperature 0.5", (p ** 2 / (p ** 2).sum()).numpy()); print("top-k, k = 2   ", rule(p, k=2).numpy()); print("top-p, p = 0.8 ", rule(p, top=0.8).numpy())
def write2(start, n=300, seed=0, **how):
    g = torch.Generator().manual_seed(seed); x = torch.tensor([[code[c] for c in start]])
    with torch.no_grad():
        for _ in range(n): p = gpt(x[:, -128:])[0, -1].softmax(0); x = torch.cat([x, torch.multinomial(rule(p, **how), 1, generator=g)[None]], 1)
    return "".join(chars[i] for i in x[0].tolist())
for how in (dict(k=1), dict(k=5), dict(top=0.9)): print("\\n", how, write2("The walls", **how))"""),
M("""## 8. Forget the mask on purpose (Section 18.6)
800 steps with a small model without a mask. Watch the bits. Something happens suddenly. Would you have believed it?"""),
C("""torch.manual_seed(0); torch.set_num_threads(2); bad = GPT(d=64, N=2, mask=False); [nn.init.normal_(p, 0, 0.02) for p in bad.parameters() if p.dim() > 1]; o = torch.optim.AdamW(bad.parameters(), 3e-3); D = torch.tensor([code[c] for c in text])
for i in range(800):
    j = torch.randint(len(D) - 130, (32,)); S = torch.stack([D[k:k + 129] for k in j]); E = nn.functional.cross_entropy(bad(S[:, :-1]).flatten(0, 1), S[:, 1:].flatten()); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(bad.parameters(), 1.0); o.step()
    if (i + 1) % 100 == 0: print("step %3d: %.2f bits" % (i + 1, E.item() / math.log(2)))
keep, gpt = gpt, bad; print(repr(write("The walls", 120))); gpt = keep"""),
M("""## 9. Cut a text into tokens (Section 18.6)
Byte pair encoding, first the example of the book, then 300 joins on Vitruvius. Type your own words, also words that Vitruvius cannot know."""),
C("""from collections import Counter
def join(w, a, b):
    o = []
    for t in w:
        if o and o[-1] == a and t == b: o[-1] = a + b
        else: o.append(t)
    return tuple(o)
def learn(words, n):                                   # words: how often each word occurs
    W = {tuple(w): c for w, c in words.items()}; J = []
    for _ in range(n):
        P = Counter()
        for w, c in W.items():
            for p in zip(w, w[1:]): P[p] += c
        a, b = max(P, key=P.get); J.append((a, b)); W = {join(w, a, b): c for w, c in W.items()}
    return J
def cut(word, J):
    w = tuple(word)
    for a, b in J: w = join(w, a, b)
    return " ".join(w)
J = learn({"sand": 5, "land": 3, "sandy": 2, "plan": 1}, 3); print("joins:", J, "\\nsandal ->", cut("sandal", J))
J = learn(Counter(re.findall("[a-z]+", text)), 300); print("first joins on Vitruvius:", J[:8])
for w in ("water", "column", "proportion", "contractor", "smartphone"): print(w, "->", cut(w, J))"""),
M("""## 10. Your turn
1. **Exercise 18.12.** Describe the three texts of Part 7. At which temperature would you print one?
2. In Part 5 give the network strings of 20 digits. Then replace the GRU of the encoder by `H = s.a(x)` without positions. What is lost?
3. In Part 2 write ten questions of your own project and note the place of the right clause for each. How many clauses must the program show (`k` in `search`) so that none is lost?"""),
]
write(18, T, cells)
