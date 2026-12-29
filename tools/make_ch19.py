"""Builds the notebook of Chapter 19.  Run: python3 tools/make_ch19.py ; jupyter nbconvert --execute --inplace notebooks/ch19_*.ipynb"""
from lab import M, C, code, head, write
T = "Deep Generative Models"
cells = [
head(19, T, "All parts take about five minutes. Data: Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017, MIT licence); 400 pictures of concrete (Özgenel, 2019, Mendeley Data, CC BY 4.0), made smaller; all other data are made by the program."),
C("""import io, os, shutil, urllib.request, zipfile
import numpy as np
import matplotlib.pyplot as plt
import torch, torchvision
from torch import nn
from PIL import Image
torch.set_num_threads(2)
URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/"
for f in ("crack_sample.zip", "clothes_sentences.pt"):
    if not os.path.exists(f):
        if os.path.exists("../data/" + f): shutil.copy("../data/" + f, f)
        else: urllib.request.urlretrieve(URL + f, f)
X, Xt = (torchvision.datasets.FashionMNIST("data", train=t, download=True).data.flatten(1) / 255.0 for t in (True, False)); X = X[:20000]
def show(P, title, k=10):
    fig, a = plt.subplots(1, k, figsize=(k * 0.8, 1.1))
    for i in range(k): a[i].imshow(1 - P[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1); a[i].axis("off")
    fig.suptitle(title, fontsize=9); plt.show()"""),
M("""## 1. Autoencoder and principal components (Section 19.1)
20,000 pictures, three epochs. Change `d`."""),
C("""def coder(d): return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, d))
def decoder(d): return nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 784), nn.Sigmoid())
def fit(P, loss, epochs=3, bs=128):
    o = torch.optim.Adam(P, 1e-3)
    for e in range(epochs):
        for j in torch.randperm(len(X)).split(bs): E = loss(X[j]); o.zero_grad(); E.backward(); o.step()
d = 8; m = X.mean(0); V = torch.linalg.eigh((X - m).T @ (X - m))[1][:, -d:]; R = m + (Xt - m) @ V @ V.T; print("PCA         %.4f" % ((R - Xt) ** 2).mean())
torch.manual_seed(0); E1, D1 = coder(d), decoder(d); fit([*E1.parameters(), *D1.parameters()], lambda x: ((D1(E1(x)) - x) ** 2).mean())
with torch.no_grad(): print("autoencoder %.4f" % ((D1(E1(Xt)) - Xt) ** 2).mean()); Z = E1(X); show(Xt, "true"); show(D1(E1(Xt[:10])), "rebuilt"); show(D1(Z.mean(0) + torch.randn(10, d) @ torch.linalg.cholesky(torch.cov(Z.T)).T), "new, from random codes")"""),
M("""## 2. A bound that we can check (Example with $x=2$)
Move the mean and the variance of $q$. Can you beat the logarithm of $p(x)$?"""),
C("""def elbo(mu, s2, x=2.0): return -0.5 * np.log(2 * np.pi) - 0.5 * ((x - mu) ** 2 + s2) - 0.5 * (mu ** 2 + s2 - 1 - np.log(s2))
print("ln p(2) = %.4f" % (-0.5 * np.log(4 * np.pi) - 1))
for mu, s2 in ((1, 0.5), (2, 1), (0, 1), (1.2, 0.4)): print("q = N(%.1f, %.1f): ELBO = %.4f" % (mu, s2, elbo(mu, s2)))"""),
M("""## 3. A variational autoencoder (Section 19.3)
A code with two numbers. Then change `sigma` to 1 and look at the divergence of each number."""),
C("""def vae(d=2, sigma=0.2, epochs=5):
    torch.manual_seed(0); En, De = coder(2 * d), decoder(d)
    def loss(x):
        mu, lv = En(x).chunk(2, 1); z = mu + torch.exp(lv / 2) * torch.randn_like(mu)
        return (((x - De(z)) ** 2).sum(1) / (2 * sigma ** 2) + 0.5 * (lv.exp() + mu ** 2 - 1 - lv).sum(1)).mean()
    fit([*En.parameters(), *De.parameters()], loss, epochs)
    with torch.no_grad(): mu, lv = En(Xt).chunk(2, 1); print("error per pixel %.4f, divergence of each number" % ((De(mu) - Xt) ** 2).mean(), (0.5 * (lv.exp() + mu ** 2 - 1 - lv)).mean(0).numpy().round(2))
    return En, De
En, De = vae(); q = torch.distributions.Normal(0, 1).icdf(torch.linspace(0.05, 0.95, 10)); G = torch.stack([q.repeat(10), q.flip(0).repeat_interleave(10)], 1)
with torch.no_grad(): P = De(G).reshape(10, 10, 28, 28).permute(0, 2, 1, 3).reshape(280, 280)
plt.figure(figsize=(4, 4)); plt.imshow(1 - P, cmap="gray"); plt.axis("off"); plt.show()"""),
M("""## 4. Two players (Section 19.4)
Eight clouds on a circle, 2,000 steps. For **Exercise 19.12** set `first = True`, 6,000 steps and five seeds."""),
C("""ang = torch.arange(8) * np.pi / 4; C8 = 2 * torch.stack([torch.cos(ang), torch.sin(ang)], 1)
def data(n): return C8[torch.randint(8, (n,))] + 0.1 * torch.randn(n, 2)
def mlp(a, b): return nn.Sequential(nn.Linear(a, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, b))
def judge(x): d, k = torch.cdist(x, C8).min(1); g = d < 0.3; p = torch.bincount(k[g], minlength=8) / len(x); return "good %.2f, clouds %d, shares %s" % (g.float().mean(), (p >= 0.01).sum(), p.numpy().round(2))
def gan(steps=2000, first=False, seed=0):
    torch.manual_seed(seed); G, D = mlp(2, 2), mlp(2, 1); a, b = (torch.optim.Adam(m.parameters(), 1e-3, betas=(0.5, 0.9)) for m in (G, D)); f = nn.functional.softplus     # softplus(-u) = -ln sigmoid(u)
    for i in range(steps):
        x, y = data(256), G(torch.randn(256, 2)).detach(); E = (f(-D(x)) + f(D(y))).mean(); b.zero_grad(); E.backward(); b.step()
        u = D(G(torch.randn(256, 2))); E = (-f(u) if first else f(-u)).mean(); a.zero_grad(); E.backward(); a.step()
    with torch.no_grad(): return G(torch.randn(4000, 2))
x = gan(); print(judge(x)); plt.figure(figsize=(3, 3)); plt.scatter(*x[:600].T, s=2); plt.axis("equal"); plt.show()"""),
M("""## 5. Remove noise step by step (Section 19.5)
The program of the book: the strength of cubes from two groups, scaled. Change `T` to 10. What happens to the widths?"""),
C(code("ch19_noise.py")),
M("""## 6. Cracks without having seen one (application)
Only 150 sound pictures for training, so the numbers are worse than in the book. The last line needs no training at all."""),
C("""z = zipfile.ZipFile("crack_sample.zip"); N = sorted(n for n in z.namelist() if n.endswith(".jpg")); P = torch.tensor(np.stack([np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L").resize((28, 28), Image.BOX), "float32") / 255 for n in N])).flatten(1); bad = np.array(["positive" in n for n in N])
good = P[~bad]; train, new, cracks = good[:150], good[150:], P[bad]; torch.manual_seed(0); A, B = coder(8), decoder(8); o = torch.optim.Adam([*A.parameters(), *B.parameters()], 1e-3)
for e in range(300):
    for j in torch.randperm(150).split(50): E = ((B(A(train[j])) - train[j]) ** 2).mean(); o.zero_grad(); E.backward(); o.step()
auc = lambda a, b: (a[:, None] > b[None]).float().mean().item()
with torch.no_grad(): s = lambda x: ((B(A(x)) - x) ** 2).mean(1); print("autoencoder: AUC %.3f" % auc(s(cracks), s(new)))
dark = lambda x: -x.quantile(0.01, 1); print("darkest hundredth: AUC %.3f" % auc(dark(cracks), dark(new)))"""),
M("""## 7. A game without rest (Section 19.4)
Two players and one number for each. Move them at the same time or in turn. Then take a larger step."""),
C("""def play(step=0.1, n=200, turn=False):
    x, y, W = 1.0, 0.0, [(1.0, 0.0)]
    for _ in range(n):
        x2 = x - step * y; y = y + step * (x2 if turn else x); x = x2; W.append((x, y))
    return np.array(W)
plt.figure(figsize=(3.4, 3.4))
for turn in (False, True): W = play(turn=turn); plt.plot(*W.T, label="in turn" if turn else "at the same time"); print("in turn     " if turn else "at the same time", "distance at the end %.3f" % np.hypot(*W[-1]))
plt.axis("equal"); plt.legend(fontsize=8); plt.show()"""),
M("""## 8. Pictures and sentences (Section 19.7)
The contrastive loss of Example 19.5. Which cosine would you improve first? Change `tau`."""),
C("""def contrast(cos, tau): S = torch.tensor(cos) / tau; k = torch.arange(len(S)); f = nn.functional.cross_entropy; return ((f(S, k) + f(S.T, k)) / 2).item()
for tau in (1.0, 0.5, 0.1): print("tau %.1f: loss %.4f" % (tau, contrast([[0.9, 0.1], [0.3, 0.7]], tau)))"""),
M("""## 9. Ask for a picture (Section 19.8)
The trained networks of the book: a reader for sentences, a noise network for codes with 16 numbers, and a decoder. Tones: bright, grey, dark.
Kinds: T-shirt, pair of trousers, pullover, dress, coat, sandal, shirt, sneaker, bag, boot. The networks have never been trained with
"a dark dress". Change the sentence, the weight `w` and the number of steps. What happens for a word that the reader does not know?"""),
C("""D = torch.load("clothes_sentences.pt"); fl = lambda d: {k: v.float() if v.is_floating_point() else v for k, v in d.items()}
KIND = ["T-shirt", "pair of trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"]; WORDS = ["a", "photograph", "of", "bright", "grey", "dark", *sorted({w for k in KIND for w in k.split()})]
class Reader(nn.Module):
    def __init__(s): super().__init__(); s.e = nn.EmbeddingBag(len(WORDS), 64, mode="mean"); s.f = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32))
    def forward(s, text): return nn.functional.normalize(s.f(s.e(torch.tensor([[WORDS.index(w) for w in ("a photograph of " + text).split()]]))), dim=1)
class Noise(nn.Module):
    def __init__(s, h=384): super().__init__(); s.i = nn.Linear(16 + 16 + 33, h); s.f = nn.ModuleList([nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h)) for _ in range(3)]); s.o = nn.Linear(h, 16)
    def forward(s, x, t, v):
        u = t * 2.0 ** torch.arange(8) * np.pi / 2; h = s.i(torch.cat([x, u.sin().expand(len(x), 8), u.cos().expand(len(x), 8), v.expand(len(x), 33)], 1))
        for f in s.f: h = h + f(h)
        return s.o(nn.functional.silu(h))
reader, noise = Reader(), Noise(); reader.load_state_dict(fl(D["reader"])); noise.load_state_dict(fl(D["noise"])); draw = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 512), nn.ReLU(), nn.Linear(512, 784), nn.Sigmoid()); draw.load_state_dict(fl(D["decoder"]))
share = lambda t: torch.cos(torch.tensor(t / 200 * np.pi / 2 * 0.99)) ** 2                              # a_t, cosine schedule, T = 200
@torch.no_grad()
def ask(text, w=4.0, steps=20, n=10, seed=0):
    torch.manual_seed(seed); x = torch.randn(n, 16); v = torch.cat([reader(text), torch.ones(1, 1)], 1); ts = np.unique(np.linspace(1, 200, steps).round().astype(int))[::-1]
    for t, r in zip(ts, [*ts[1:], 0]):
        a, b = share(t), share(r); e0, e1 = noise(x, t / 200, 0 * v), noise(x, t / 200, v); e = e0 + w * (e1 - e0)            # guidance
        x = b.sqrt() * (x - (1 - a).sqrt() * e) / a.sqrt() + (1 - b).sqrt() * e                                               # DDIM
    return draw(x.float() * D["spread"] + D["mean"])
for text in ("a dark dress", "a bright coat", "a grey bag"): show(ask(text), text)
for w in (0.0, 1.0, 8.0): show(ask("a dark dress", w), "a dark dress, w = %g" % w)"""),
M("""## 10. Your turn
1. **Exercise 19.12.** Compare the two losses of the generator in Part 4.
2. In Part 3 write the loss as many programs do: the *mean* over the pixels plus the sum of the divergence. What happens to the code?
3. In Part 6 make all pictures lighter by a random amount between 0 and 0.4. Which of the two detectors survives?
4. In Part 9 ask with 3, 5, 10 and 50 steps. From how many steps on do you see no difference?
5. In Part 4 give both players the number of the cloud (`mlp(10, 2)`, `mlp(10, 1)` and `torch.eye(8)[k]`). Look at the width of each cloud."""),
]
write(19, T, cells)
