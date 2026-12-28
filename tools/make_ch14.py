"""Builds the notebook of Chapter 14.  Run: python3 tools/make_ch14.py ; jupyter nbconvert --execute --inplace notebooks/ch14_*.ipynb"""
from lab import M, C, code, head, write
T = "Training and Regularising Deep Networks"
cells = [
head(14, T, "All parts take about three minutes. Data: Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017), MIT licence, downloaded by the program; Optical Recognition of Handwritten Digits (1998) and Concrete Compressive Strength (Yeh, 1998), UCI, CC BY 4.0."),
C("""import os, shutil, urllib.request
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)

URL = "https://raw.githubusercontent.com/Soliman-Ghonimy/advanced-machine-learning/main/data/concrete.csv"
if not os.path.exists("concrete.csv"):
    if os.path.exists("../data/concrete.csv"): shutil.copy("../data/concrete.csv", "concrete.csv")
    else: urllib.request.urlretrieve(URL, "concrete.csv")"""),
M("""## 1. Four sick curves (Section 14.1)
Name the illness of each picture before you open the next cell."""),
C("""t = np.arange(1, 41); r = np.random.default_rng(1); n = lambda s: r.normal(0, s, 40)
P = [(2.3 * np.exp(-t / 5) + .02, 1.6 * np.exp(-t / 5) + .5 + .012 * t + n(.01)), (1.2 + .9 * np.exp(-t / 6), 1.22 + .9 * np.exp(-t / 6) + n(.01)), (2.3 - .02 * t, 2.31 - .0195 * t + n(.005)), (1.2 + np.abs(n(.5)), 1.3 + np.abs(n(.5)))]
fig, ax = plt.subplots(1, 4, figsize=(11, 2.4), sharey=True)
for a, (u, v), c in zip(ax, P, "ABCD"): a.plot(t, u, "--", label="training"); a.plot(t, v, label="validation"); a.set_title(c); a.set_xlabel("epoch")
ax[0].legend(); plt.show()"""),
M("""*A: overfitting. B: underfitting, the network is too small or badly started. C: not finished, the learning rate is too small. D: the learning rate is too large.*

## 2. Stop in time (Section 14.2)
Is the stopping of forty steps really like a ridge penalty?"""),
C("""lam, eta, t = np.array([10, 1, 0.01]), 0.05, 40
print("stopping", 1 - (1 - eta * lam) ** t); print("penalty ", lam / (lam + 1 / (eta * t)))
def early_stopping(losses, patience):
    best, wait, epoch = np.inf, 0, 0
    for e, v in enumerate(losses, 1):
        if v < best: best, wait, epoch = v, 0, e
        else:
            wait += 1
            if wait == patience: return "stop after epoch %d, return epoch %d" % (e, epoch)
    return "all epochs, return epoch %d" % epoch
for k in (1, 2, 3): print("patience", k, ":", early_stopping([.9, .7, .6, .62, .61, .59, .63, .64, .66, .58], k))"""),
M("""## 3. Switch units off by hand (Section 14.3)
Change `h`, `w` and `p`. The last line is the formula of the book."""),
C("""h, w, target, p = np.array([2., 1, 4]), np.array([1., -2, .5]), 1.0, 0.5
rng = np.random.default_rng(0); m = rng.random((200000, 3)) >= p; out = (m * h / (1 - p)) @ w
print("in use %.3f, mean in training %.3f" % (h @ w, out.mean())); print("mean squared error %.3f, formula %.3f" % (((target - out) ** 2).mean(), (target - h @ w) ** 2 + p / (1 - p) * (w ** 2 * h ** 2).sum()))"""),
M("""## 4. All remedies in one program (Section 14.6)
This takes about half a minute. Then change the seed in `fit` and compare the order."""),
C(code("ch14_training.py")),
M("""## 5. A prediction that depends on its neighbours (Section 14.4)
The network below has batch normalisation. The first test is wrong. Which line is missing?"""),
C("""torch.manual_seed(0); net = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 10)); o = torch.optim.AdamW(net.parameters(), 1e-3)
for e in range(5):
    for j in torch.randperm(2000).split(64):
        if len(j) > 1: E = loss(net(X[tr][j]), y[tr][j]); o.zero_grad(); E.backward(); o.step()
with torch.no_grad():
    a, b = net(Xt[:2])[0], net(Xt[[0, 7]])[0]; print("same image, other neighbour:", (a - b).abs().max().item())
    net.eval(); a, b = net(Xt[:2])[0], net(Xt[[0, 7]])[0]; print("after eval():              ", (a - b).abs().max().item())"""),
M("""## 6. Ten sigmoid layers come back to life (Section 14.4)
Try `nn.LayerNorm` in place of `nn.BatchNorm1d`, and 0.5 for the learning rate."""),
C("""from sklearn.datasets import load_digits
torch.set_num_threads(1); D, t_ = load_digits(return_X_y=True); q = np.random.default_rng(0).permutation(len(t_)); D, t_ = torch.tensor(D / 16, dtype=torch.float32), torch.tensor(t_); a_, b_ = q[:1198], q[1198:]
def deep(norm, epochs=60):
    torch.manual_seed(0); L = []
    for _ in range(10): L += [nn.Linear(64, 64)] + ([norm(64)] if norm else []) + [nn.Sigmoid()]
    m = nn.Sequential(*L, nn.Linear(64, 10)); o = torch.optim.SGD(m.parameters(), .1)
    for l in m:
        if isinstance(l, nn.Linear): nn.init.normal_(l.weight, 0, 64 ** -.5); nn.init.zeros_(l.bias)
    for _ in range(epochs):
        for j in torch.randperm(1198).split(32): E = loss(m(D[a_][j]), t_[a_][j]); o.zero_grad(); E.backward(); o.step()
    return test(m, D[b_], t_[b_])[1]
print("without: error %.3f" % deep(None)); print("batch normalisation: error %.3f" % deep(nn.BatchNorm1d))"""),
M("""## 7. Tests or weights? (Section 14.6)
Draw the learning curve of the concrete data with five splits (the book used forty)."""),
C("""import warnings; warnings.filterwarnings("ignore")
from sklearn.neural_network import MLPRegressor
K = np.loadtxt("concrete.csv", delimiter=",", skiprows=1); F, s = K[:, :8].copy(), K[:, 8]; F[:, 7] = np.log(F[:, 7]); mix = np.unique(K[:, :7], axis=0, return_inverse=True)[1].ravel()
sizes, R = (20, 40, 80, 160, 320), []
for M_ in sizes:
    e = []
    for k in range(5):
        c = np.random.default_rng(k).permutation(427); te_, tr_ = np.isin(mix, c[:107]), np.isin(mix, c[107:107 + M_]); m, sd, u, v = F[tr_].mean(0), F[tr_].std(0) + 1e-9, s[tr_].mean(), s[tr_].std()
        P = np.mean([MLPRegressor(hidden_layer_sizes=(64, 64), alpha=.1, learning_rate_init=.003, random_state=i).fit((F[tr_] - m) / sd, (s[tr_] - u) / v).predict((F[te_] - m) / sd) for i in range(2)], 0); e.append(np.sqrt(np.mean((u + v * P - s[te_]) ** 2)))
    R.append(np.mean(e)); print("%3d mixes: %.2f MPa" % (M_, R[-1]))
plt.figure(figsize=(5, 3)); plt.semilogx(sizes, R, "o-", base=2); plt.xlabel("training mixes"); plt.ylabel("error on new mixes, MPa"); plt.show()"""),
M("""## 8. Your turn
1. **Exercise 14.12.** Train a network 64-256-256-10 on 200 of the digits (`a_[:200]`) for 200 epochs: without a remedy, with
   weight decay 1 (AdamW) and with dropout 0.5. Five seeds each. Report single networks and the average of the five.
2. Allow moves of two pixels in `move` of Part 4. What happens to the error, and what to test images that are moved by two pixels?
3. Take a second pair of rows in Part 7: the error for concretes above 60 MPa. Does it fall as fast?"""),
]
write(14, T, cells)
