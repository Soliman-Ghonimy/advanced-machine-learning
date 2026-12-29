"""Builds the notebook of Chapter 17.  Run: python3 tools/make_ch17.py ; jupyter nbconvert --execute --inplace notebooks/ch17_*.ipynb"""
from lab import M, C, code, head, write
T = "Recurrent Networks"
cells = [
head(17, T, "All parts take about three minutes. Data: monthly mean CO2 at Mauna Loa, NOAA Global Monitoring Laboratory and Scripps Institution of Oceanography, file of 16 December 2026; yearly flow of the Nile at Aswan, G. W. Cobb (1978), public domain; Vitruvius, translated by M. H. Morgan (1914), public domain in the USA; all other data are made by the program."),
C("""import os, re, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)
URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/"
for f in ("co2_mm_mlo.csv", "nile.csv", "vitruvius_books.txt"):
    if not os.path.exists(f):
        if os.path.exists("../data/" + f): shutil.copy("../data/" + f, f)
        else: urllib.request.urlretrieve(URL + f, f)"""),
M("""## 1. Unfold a cell by hand (Sections 17.1 and 17.2)
Examples 17.1 and 17.2. The last line checks the gradient with small differences."""),
C("""def states(w, u, x):
    h = [0.0]
    for a in x: h.append(np.tanh(w * h[-1] + u * a))
    return h
w, u, x, y = 0.5, 1.0, (1, 0, 0), 1.0
h = states(w, u, x); print("states", np.array(h[1:]))
delta, dw, du = 0.0, 0.0, 0.0
for t in range(3, 0, -1):
    delta = (1 - h[t] ** 2) * ((h[3] - y if t == 3 else 0) + w * delta); dw += delta * h[t - 1]; du += delta * x[t - 1]; print("delta_%d = %.4f" % (t, delta))
err = lambda w, u: 0.5 * (states(w, u, x)[3] - y) ** 2; e = 1e-6
print("dE/dw = %.4f, dE/du = %.4f, check %.4f" % (dw, du, (err(w + e, u) - err(w - e, u)) / 2 / e))"""),
M("""## 2. Watch the gradient fade (Section 17.3)
Change `s`. When does the curve rise?"""),
C("""def flow(s, n=32, T=60, seed=0):
    g = np.random.default_rng(seed); W = s * np.linalg.qr(g.normal(size=(n, n)))[0]; h, H = np.zeros(n), []
    for t in range(T + 20): h = np.tanh(W @ h + 0.2 * g.normal(size=n)); H.append(h)
    J, R = np.eye(n), []
    for k in range(T): J = J @ (np.diag(1 - H[-1 - k] ** 2) @ W); R.append(np.linalg.norm(J, 2))
    return R
plt.figure(figsize=(6, 3))
for s in (0.8, 1.0, 1.5): plt.semilogy(range(1, 61), flow(s), label="s = %g" % s)
plt.xlabel("steps back"); plt.ylabel("norm of the Jacobian matrix"); plt.legend(); plt.show()"""),
M("""## 3. One step of an LSTM (Section 17.4)
The program of the book. Then feed a third input 0 and check Exercise 17.7."""),
C(code("ch17_lstm.py")),
M("""## 4. How far do they remember? (Table 17.1)
Which symbol came first? One run of 1,000 steps for each line. Change the length `T` and the bias."""),
C("""torch.set_num_threads(1)
def memory(cell, T, bias=None, steps=1000, seed=0):
    torch.manual_seed(seed); m = cell(10, 32, batch_first=True); f = nn.Linear(32, 8); P = [*m.parameters(), *f.parameters()]; o = torch.optim.Adam(P, 3e-3)
    if bias is not None: nn.init.constant_(m.bias_ih_l0[32:64], bias); nn.init.constant_(m.bias_hh_l0[32:64], 0.0)
    def batch(n): c = torch.randint(8, (n,)); x = torch.zeros(n, T, 10); x[torch.arange(n), 0, c] = 1; x[:, 1:, 8:] = torch.randn(n, T - 1, 2); return x, c
    for i in range(steps): x, c = batch(64); E = nn.functional.cross_entropy(f(m(x)[0][:, -1]), c); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(P, 1.0); o.step()
    with torch.no_grad(): x, c = batch(2000); return (f(m(x)[0][:, -1]).argmax(1) == c).float().mean().item()
for T in (10, 50): print("T = %d: simple cell %.2f, LSTM with bias 1 %.2f, LSTM with bias 4 %.2f" % (T, memory(nn.RNN, T), memory(nn.LSTM, T, 1.0), memory(nn.LSTM, T, 4.0)))"""),
M("""## 5. When may the formwork go? (application)
Put in the temperatures of your own site."""),
C("""theta = np.array([22, 14, 20, 12, 18, 8]); M_ = np.cumsum(12 * theta); b = 8 / np.log(3); a = 9 - b * np.log(480)
for k, m in enumerate(M_, 1): print("after %2d hours: M = %4d degree hours, strength about %.1f MPa" % (12 * k, m, a + b * np.log(m)))
print("needed for 14 MPa: %.0f degree hours" % np.exp((14 - a) / b))"""),
M("""## 6. A forecast and an honest rival (Section 17.5)
First the simple rule and linear regression, then a GRU on the changes, one run. Change `h` to 12."""),
C("""L = [l.split(",") for l in open("co2_mm_mlo.csv") if l[0].isdigit()]; year = np.array([int(l[0]) for l in L]); y = np.array([float(l[3]) for l in L]); h, W = 1, 36
t = np.arange(48, len(y) - h); goal, yr = y[t + h], year[t + h]; tr, te = yr < 2000, yr >= 2010; rmse = lambda f: np.sqrt(np.mean((f - goal)[te] ** 2))
d = np.r_[0, np.diff(y)]; D = np.stack([d[t - W + 1 + k] for k in range(W)], 1); mu, sd = D[tr].mean(), D[tr].std(); D = (D - mu) / sd; step = goal - y[t]; A = np.c_[np.ones(len(t)), D]
print("no change   %.3f" % rmse(y[t])); print("simple rule %.3f" % rmse(y[t + h - 12] + y[t] - y[t - 12])); print("linear      %.3f" % rmse(y[t] + A @ np.linalg.lstsq(A[tr], step[tr], rcond=None)[0]))
torch.manual_seed(0); m, f = nn.GRU(1, 32, batch_first=True), nn.Linear(32, 1); o = torch.optim.Adam([*m.parameters(), *f.parameters()], 3e-3); X = torch.tensor(D[:, :, None], dtype=torch.float32); s0, s1 = step[tr].mean(), step[tr].std(); Z = torch.tensor((step - s0) / s1, dtype=torch.float32); I = np.flatnonzero(tr)
for e in range(80):
    for j in np.array_split(np.random.default_rng(e).permutation(I), 14): E = nn.functional.mse_loss(f(m(X[j])[0][:, -1])[:, 0], Z[j]); o.zero_grad(); E.backward(); o.step()
with torch.no_grad(): print("GRU         %.3f" % rmse(y[t] + s0 + s1 * f(m(X)[0][:, -1])[:, 0].numpy()))"""),
M("""## 7. Write backwards (Section 17.7)
Strings of 2 to 6 digits, 1,000 training steps. How long can the strings be?"""),
C("""class Seq2Seq(nn.Module):
    def __init__(s, h=64): super().__init__(); s.a, s.b = nn.Embedding(12, 16), nn.Embedding(12, 16); s.enc, s.dec = nn.GRU(16, h, batch_first=True), nn.GRU(16, h, batch_first=True); s.out = nn.Linear(h, 12)
    def forward(s, x, y): return s.out(s.dec(s.b(y), s.enc(s.a(x))[1])[0])      # teacher forcing
    def write(s, x, n):
        h = s.enc(s.a(x))[1]; w = torch.full((len(x), 1), 10); R = []
        for _ in range(n): z, h = s.dec(s.b(w), h); w = s.out(z).argmax(2); R.append(w)
        return torch.cat(R, 1)
torch.manual_seed(0); m = Seq2Seq(); o = torch.optim.Adam(m.parameters(), 5e-3); target = lambda x: x.flip(1)
for i in range(1000):
    n = int(torch.randint(2, 7, (1,))); x = torch.randint(10, (64, n)); q = target(x); E = nn.functional.cross_entropy(m(x, torch.cat([torch.full((64, 1), 10), q[:, :-1]], 1)).flatten(0, 1), q.flatten()); o.zero_grad(); E.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step()
x = torch.tensor([[3, 1, 4, 1, 5]]); print(x[0].tolist(), "->", m.write(x, 5)[0].tolist())
with torch.no_grad():
    for n in range(2, 10): x = torch.randint(10, (1000, n)); print("%d digits: %.2f of the strings right" % (n, (m.write(x, n) == target(x)).all(1).float().mean()))"""),
M("""## 8. The lost letter (Section 17.6)
Hide a letter of Vitruvius and guess it by counting: once from the letters before the gap, once from both sides. Change `before` and
`after`. Which side of a gap tells more? Why is 3 and 3 worse than 2 and 2 here?
(In the book the program takes fewer letters when it has never seen the case.)"""),
C("""from collections import Counter, defaultdict
words = " ".join(re.findall("[a-z]+", open("vitruvius_books.txt").read().lower())); cut = int(0.9 * len(words)); old, new = words[:cut], words[cut:]
def lost(before, after):
    F = defaultdict(Counter)
    for i in range(before, len(old) - after): F[old[i - before:i], old[i + 1:i + 1 + after]][old[i]] += (old[i] != " ")
    places = [i for i in range(10, len(new) - 10) if new[i] != " "]; best = {k: c.most_common(1)[0][0] for k, c in F.items()}
    return np.mean([best.get((new[i - before:i], new[i + 1:i + 1 + after])) == new[i] for i in places])
for b, a in ((4, 0), (0, 4), (2, 2), (3, 3)): print("%d letters before, %d after: %.1f%% right" % (b, a, 100 * lost(b, a)))"""),
M("""## 9. Is the pump worn? (Section 17.8)
Forward algorithm and Viterbi for the example of the book. Add a fourth noisy day (Exercise 17.13), then ten quiet days."""),
C("""a = np.array([[0.9, 0.1], [0.2, 0.8]]); start = np.array([0.8, 0.2]); signs = np.array([[0.7, 0.3], [0.2, 0.8]])     # rows: sound, worn; columns: quiet, noisy
def pump(days):
    f = v = start * signs[:, days[0]]; won = []
    for x in days[1:]: f = f @ a * signs[:, x]; m = v[:, None] * a; won.append(m.argmax(0)); v = m.max(0) * signs[:, x]
    path = [v.argmax()]
    for w in won[::-1]: path.append(w[path[-1]])
    print("P(signs) = %.4f, P(worn now) = %.3f, best path: %s" % (f.sum(), f[1] / f.sum(), ", ".join(("sound", "worn")[k] for k in path[::-1])))
pump([0, 1, 1])"""),
M("""## 10. When did the Nile change? (application of Section 17.8)
The program `ch17_hmm.py` behind the figure of the book. Then start with other means. Does it always find the same change?"""),
C(code("ch17_hmm.py").replace('os.path.join(HERE, "../data/nile.csv")', '"nile.csv"').replace("HERE = os.path.dirname(os.path.abspath(__file__))\n", "").replace('if __name__ == "__main__":', "if True:")),
C("""plt.figure(figsize=(6, 3)); plt.plot(1871 + np.arange(100), x, "o-", ms=3, lw=1); plt.step(1871 + np.arange(100), mu[z], where="mid", lw=2); plt.xlabel("year"); plt.ylabel("flow, 10^8 m^3"); plt.show()"""),
M("""## 11. Your turn
1. **Exercise 17.12.** In Part 7 replace `target` by a function that returns `x` itself. Train on 2 to 12 digits with 128 units and
   4,000 steps, for both tasks. Which one is easier?
2. In Part 6 shuffle the months before you divide them. How good does the forecast look now, and why is this wrong?
3. In Part 4 use `T = 100` and look for the smallest bias that works. Compare with ln T."""),
]
write(17, T, cells)
