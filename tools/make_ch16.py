"""Builds the notebook of Chapter 16.  Run: python3 tools/make_ch16.py ; jupyter nbconvert --execute --inplace notebooks/ch16_*.ipynb"""
from lab import M, C, code, head, write
T = "Modern CNNs and Transfer Learning"
cells = [
head(16, T, "All parts take about five minutes. Data: 400 pictures from Concrete Crack Images for Classification (Özgenel, 2019), Mendeley Data, CC BY 4.0, made smaller; Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017), MIT licence, and the weights of ResNet-18 (torchvision) are downloaded by the program."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)
URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/"
for name in ("crack_sample.zip", "crack_copies.jpg", "crack_unet.pt"):
    if not os.path.exists(name):
        if os.path.exists("../data/" + name): shutil.copy("../data/" + name, name)
        else: urllib.request.urlretrieve(URL + name, name)"""),
M("""## 1. Where do the weights sit? (Section 16.1)
Add another network from `torchvision.models` to the list."""),
C("""import torch, torchvision.models as models
from torch import nn
for name in ("alexnet", "vgg16", "resnet18", "resnet50", "efficientnet_b0"):
    m = getattr(models, name)(weights=None); w = sum(p.numel() for p in m.parameters()); d = sum(p.numel() for l in m.modules() if isinstance(l, nn.Linear) for p in l.parameters())
    print("%-9s %6.1f million weights, %2.0f%% in dense layers" % (name, w / 1e6, 100 * d / w))"""),
M("""## 2. One plus sign (Sections 16.2 and 16.3)
The two networks differ only in `+ s.short(x)`. The run is small (3,000 pictures, 4 epochs), so the numbers differ from the book.
Then try `n = 1` (8 layers)."""),
C("""from torchvision.datasets import FashionMNIST
d = FashionMNIST("data", train=True, download=True); X, y = (d.data[:, None] / 255. - .286) / .353, d.targets
class Block(nn.Module):
    def __init__(s, a, b, stride, residual):
        super().__init__(); s.residual = residual
        s.f = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        s.short = nn.Identity() if a == b else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))
    def forward(s, x): return torch.relu(s.f(x) + s.short(x)) if s.residual else torch.relu(s.f(x))
def network(n, residual):
    L = [nn.Conv2d(1, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU()]; a = 16
    for b in (16, 32, 64):
        for k in range(n): L.append(Block(a, b, 2 if a != b else 1, residual)); a = b
    return nn.Sequential(*L, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
n = 5                                                       # 6 n + 2 = 32 layers
for residual in (False, True):
    torch.manual_seed(0); m = network(n, residual); o = torch.optim.SGD(m.parameters(), .05, momentum=.9); H = []
    for e in range(4):
        t = 0
        for j in torch.randperm(3000).split(64): E = nn.functional.cross_entropy(m(X[j]), y[j]); o.zero_grad(); E.backward(); o.step(); t += E.item() * len(j) / 3000
        H.append(round(t, 3))
    print("residual" if residual else "plain   ", "training loss after each epoch:", H)"""),
M("""### Does the gradient fade?
The length of the gradient at the first block, divided by the length at the last block, before any training (44 layers). Say first which of
the four numbers will be very small. Then read the text after Theorem 16.3 again."""),
C("""def first_last(m):
    G = []; H = [b.register_full_backward_hook(lambda b, gi, go: G.append(gi[0].norm().item())) for b in m if isinstance(b, Block)]
    nn.functional.cross_entropy(m(X[:256]), y[:256]).backward(); [h.remove() for h in H]; return G[-1] / G[0]      # the last block comes first
def without(m):                                             # take the batch normalisation out
    for name, c in m.named_children():
        if isinstance(c, nn.BatchNorm2d): setattr(m, name, nn.Identity())
        else: without(c)
    return m
for residual in (False, True):
    for bn in (True, False):
        torch.manual_seed(0); m = network(7, residual); m = m if bn else without(m)
        print("%-9s %-28s first / last = %.1e" % ("residual" if residual else "plain", "with batch normalisation" if bn else "without batch normalisation", first_last(m)))"""),
M("""## 3. The gradient through fifty blocks (Theorem 16.3)
Change `q`. Compare with the bounds of the theorem."""),
C("""g = np.random.default_rng(0); q, L = 0.1, 50; plain = res = v = g.normal(size=20)
for l in range(L):
    J = g.normal(size=(20, 20)); J *= q / np.linalg.norm(J, 2)   # largest singular value q
    plain, res = J.T @ plain, res + J.T @ res
print("plain %.1e   residual %.3f   bounds %.4f and %.1f" % (np.linalg.norm(plain) / np.linalg.norm(v), np.linalg.norm(res) / np.linalg.norm(v), (1 - q) ** L, (1 + q) ** L))"""),
M("""## 4. Borrowed eyes (Section 16.5)
The program of the book. Then look at the pictures on which the last model is wrong."""),
C(code("ch16_borrow.py")),
C("""bad = test[wrong]; fig, ax = plt.subplots(1, max(len(bad), 1), figsize=(1.7 * max(len(bad), 1), 1.9), squeeze=False)
for a, i in zip(ax[0], bad): a.imshow(Image.open(io.BytesIO(z.read(names[i])))); a.set_title(names[i][:8], fontsize=9); a.axis("off")
plt.show()"""),
M("""## 5. Find the copies (Section 16.5)
These eight files of the collection are two pictures. We hide some copies among the sample, also mirrored, and let a program find them.
What happens to the limit 0.985 if you add noise to the copies?"""),
C("""im = Image.open("crack_copies.jpg"); plt.figure(figsize=(9, 1.4)); plt.imshow(im); plt.axis("off"); plt.show()
thumb = lambda a: np.asarray(Image.fromarray(a).convert("L").resize((32, 32), Image.BILINEAR), float)
def unit(a): a = a.reshape(len(a), -1); a = a - a.mean(1, keepdims=True); return a / np.linalg.norm(a, axis=1, keepdims=True)
P = [np.array(Image.open(io.BytesIO(z.read(n)))) for n in names]; P += [P[210], P[333][:, ::-1], P[17][::-1]]      # three hidden copies
S = np.stack([thumb(p) for p in P]); U = unit(S)
for name, F in (("same", S), ("mirrored", S[:, :, ::-1]), ("upside down", S[:, ::-1])):
    i, j = np.nonzero(unit(F) @ U.T > 0.985); print("%-12s" % name, [(int(a), int(b)) for a, b in zip(i, j) if a < b])"""),
M("""## 6. Is it too easy?
Only the mean and the spread of the three colours: six numbers for a picture."""),
C("""C6 = np.stack([np.r_[p.reshape(-1, 3).mean(0), p.reshape(-1, 3).std(0)] for p in P[:400]]); C6 = (C6 - C6.mean(0)) / C6.std(0); tr = np.r_[order[:100], 200 + order[:100]]
print("error with six numbers: %.3f" % (LogisticRegression().fit(C6[tr], y_ := y[tr]).predict(C6[test]) != y[test]).mean())"""),
M("""## 7. Overlap of boxes (Section 16.6)"""),
C("""def iou(p, q):
    w = max(0, min(p[2], q[2]) - max(p[0], q[0])); h = max(0, min(p[3], q[3]) - max(p[1], q[1])); area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area(p) + area(q) - w * h)
print("Example 16.3: %.4f" % iou((0, 0, 4, 4), (2, 1, 6, 4)))
boxes = {"a": ((0, 0, 4, 4), .9), "b": ((1, 0, 5, 4), .8), "c": ((5, 5, 9, 9), .7), "d": ((5, 6, 9, 9), .6)}
for u in (0.5, 0.7):
    left, keep = sorted(boxes, key=lambda k: -boxes[k][1]), []
    while left: k = left.pop(0); keep.append(k); left = [i for i in left if iou(boxes[k][0], boxes[i][0]) <= u]
    print("limit", u, "keeps", keep)"""),
M("""## 8. A network marks cracks (Section 16.6)
First a transposed convolution by hand. Then the U-Net of the book. It was trained on *painted* cracks only. Where does it fail on the real ones?"""),
C("""up = nn.ConvTranspose1d(1, 1, 3, stride=2, bias=False); up.weight.data[:] = torch.tensor([1., 2., 1.]); print("Example 16.4:", up(torch.tensor([[2., 3.]]))[0].detach().numpy())
F = nn.functional
def block(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
class UNet(nn.Module):
    def __init__(s, D=(12, 24, 48, 96)):
        super().__init__(); s.down = nn.ModuleList([block(a, b) for a, b in zip((3,) + D[:-1], D)]); s.o = nn.Conv2d(D[0], 1, 1)
        s.up = nn.ModuleList([nn.ConvTranspose2d(b, a, 2, 2) for a, b in zip(D[:-1], D[1:])]); s.join = nn.ModuleList([block(2 * a, a) for a in D[:-1]])
    def forward(s, x):
        K = []
        for i, f in enumerate(s.down): x = f(x if i == 0 else F.max_pool2d(x, 2)); K.append(x)
        for i in (2, 1, 0): x = s.join[i](torch.cat([s.up[i](x), K[i]], 1))                    # enlarge, then put the shortcut beside it
        return s.o(x)[:, 0]
marks = UNet(); marks.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load("crack_unet.pt").items()}); marks.eval()
A = torch.tensor(np.stack(P[:400])).permute(0, 3, 1, 2).float() / 255
with torch.no_grad(): mask = torch.cat([marks(a) > 0 for a in A.split(50)]); share = mask.flatten(1).float().mean(1).numpy()
print("more than 0.5 %% marked: %.0f %% of the walls with a crack, %.0f %% of those without" % (100 * (share[200:] > .005).mean(), 100 * (share[:200] > .005).mean()))
fig, ax = plt.subplots(2, 8, figsize=(12, 3.1))
for k, i in enumerate(range(200, 400, 25)): ax[0, k].imshow(P[i]); ax[1, k].imshow(~mask[i], cmap="gray"); ax[0, k].axis("off"); ax[1, k].axis("off")
plt.show()"""),
M("""## 9. One grey level (Section 16.7)
We put the features of ResNet-18 and the logistic regression of Part 4 together to one network. Then we change each test picture, by at most one
of the 256 grey levels in each pixel. Before you run it: how many of the 200 answers will change?"""),
C("""mu, sd = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]; w, b = torch.tensor(model.coef_[0]).float(), torch.tensor(model.intercept_[0]).float()
score = lambda x: net((x - mu) / sd) @ w + b                                             # above 0: a crack
x, t = A[test], torch.tensor(y[test]).float()
def change(x, t, eps, steps):
    q = x.clone()
    for _ in range(steps):
        q.requires_grad_(); g, = torch.autograd.grad(F.binary_cross_entropy_with_logits(score(q), t, reduction="sum"), q)
        q = (q.detach() + (eps if steps == 1 else eps / 4) * g.sign()); q = torch.min(torch.max(q, x - eps), x + eps).clamp(0, 1)
    return q
wrong_ = lambda q: 100 * ((score(q) > 0).float() != t).float().mean().item()
with torch.no_grad(): print("no change %.1f %%, random signs %.1f %%" % (wrong_(x), wrong_((x + (2 * torch.randint(2, x.shape) - 1) / 255).clamp(0, 1))))
for steps in (1, 10):
    q = change(x, t, 1 / 255, steps)
    with torch.no_grad(): print("%2d steps, one grey level: %.1f %% wrong; largest change %.4f" % (steps, wrong_(q), (q - x).abs().max()))"""),
M("""## 10. Your turn
1. **Exercise 16.12.** Train the network with 20 layers (`n = 3`) on 500 pictures for 40 epochs, plain and residual, three seeds each.
   Report training and test error.
2. In Part 4 take the features from an earlier layer (`net.layer2`) and compare.
3. Take ten photographs of concrete near you, five with a crack, and let the model of Part 4 judge them. What do you find?
4. In Part 8 add the pictures with the smallest and the largest marked share to the figure. Do an error analysis as in Section 16.5: what are the reasons?
5. In Part 9 write down the change of a picture as a picture (`128 + 60 * 255 * (q - x)`). Can you see the crack in it?
6. The program `code/ch16_style.py` puts a crack on another wall. Choose two pictures of the sample."""),
]
write(16, T, cells)
