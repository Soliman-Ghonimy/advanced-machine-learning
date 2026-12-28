"""Builds notebooks/ch15_convolutional_networks.ipynb (without outputs).
The two listings of the book are read from code/, so book and notebook cannot differ.
Run:  python3 tools/make_ch15.py ; jupyter nbconvert --execute --inplace notebooks/ch15_*.ipynb"""
import os, re
import nbformat as nbf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
code = lambda f: open(os.path.join(ROOT, "code", f), encoding="utf8").read().rstrip()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
conv, cnn = code("ch15_conv.py"), code("ch15_cnn.py")
SITE = "https://soliman-ghonimy.github.io/advanced-machine-learning"
COLAB = "https://colab.research.google.com/github/Soliman-Ghonimy/advanced-machine-learning/blob/main/notebooks/ch15_convolutional_networks.ipynb"

cells = [
M(f"""# Chapter 15 lab: Convolutional Networks
*Advanced Machine Learning: From Bayesian Decisions to Deep Reinforcement Learning*, Soliman Ghonimy

[Open in Colab]({COLAB}) | [Lab page]({SITE}/ch15)

The lab follows the sections of the chapter. **Before you run a cell, say what it will print.** If you were right, go on. If you
were wrong, stop: that is the place where you learn something.

Parts 1 to 5 take a few seconds. Part 6 trains a network and takes a few minutes on an ordinary computer; no graphics card is needed."""),
C("""import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
print("numpy", np.__version__, "| torch", torch.__version__)"""),
M("""## 1. Counting parameters (Section 15.1)
Three layers with the same input ($28\\times28$) and the same output ($26\\times26$): full, local, and local with shared weights."""),
C("""inputs, units = 28 * 28, 26 * 26
print("full             ", units * (inputs + 1))
print("local            ", units * (3 * 3 + 1))
print("local and shared ", 3 * 3 + 1)"""),
M("""## 2. A kernel that finds a crack (Section 15.2)
The dark column of the image is the crack. The kernel compares a column with its two neighbours."""),
C(conv.split("def conv_backward")[0].split("F\n", 1)[1].strip() + """

image = np.array([[8, 9, 2, 8, 9], [9, 8, 1, 9, 8], [8, 8, 2, 9, 9], [9, 9, 1, 8, 8], [8, 9, 2, 9, 8.]])
kernel = np.array([[1, -2, 1]] * 3, dtype=float)
print(conv_forward(image, kernel, 0))
print(np.maximum(conv_forward(image, kernel, -30), 0))
print("same kernel, horizontal:", conv_forward(image, kernel.T, 0).max())"""),
M("""**Cross-correlation or convolution?** `conv2d` of PyTorch does not turn the kernel. `np.convolve` does."""),
C("""x, w = np.array([2, 0, 1, 3, 1.]), np.array([1, 0, -1.])
print("cross-correlation", np.correlate(x, w, "valid"))
print("convolution      ", np.convolve(x, w, "valid"))
print("PyTorch          ", F.conv1d(torch.tensor(x)[None, None], torch.tensor(w)[None, None]).numpy().ravel())"""),
M("""## 3. The size of the output (Section 15.3)
Compare the formula with what PyTorch really does. The second line is the trap of Example 15.3."""),
C("""def size(n, f, P=0, s=1):
    return (n + 2 * P - f) // s + 1

for n, f, P, s in [(28, 5, 2, 1), (28, 5, 0, 2), (28, 5, 2, 2), (227, 11, 0, 4), (8, 3, 0, 2)]:
    real = F.conv2d(torch.zeros(1, 1, n, n), torch.zeros(1, 1, f, f), stride=s, padding=P).shape[-1]
    lost = (n + 2 * P - f) % s
    print(f"n={n:3d} F={f:2d} P={P} s={s}   formula {size(n, f, P, s):3d}   PyTorch {real:3d}   columns not read: {lost}")"""),
M("""## 4. Pooling, stride and moving images (Section 15.5)
A peak moves one place at a time. Watch when the output of max pooling notices it."""),
C("""for p in range(3, 7):
    row = np.zeros(8); row[p - 1] = 5
    print("peak at", p, row.astype(int), "->", row.reshape(-1, 2).max(1).astype(int))"""),
M("""Proposition 15.9: with stride 1 and cyclic padding, global average pooling does not notice any cyclic move.
With stride 2 this is no longer true."""),
C("""torch.manual_seed(1)
img, W1, W2 = torch.randn(1, 1, 8, 8), torch.randn(4, 1, 3, 3), torch.randn(4, 4, 3, 3)

def net(img, stride):
    h = torch.relu(F.conv2d(F.pad(img, (0, 2, 0, 2), mode="circular"), W1)[..., ::stride, ::stride])
    h = torch.relu(F.conv2d(F.pad(h, (0, 2, 0, 2), mode="circular"), W2))
    return h.mean((2, 3))

for stride in (1, 2):
    change = [float((net(torch.roll(img, d, 3), stride) - net(img, stride)).abs().max()) for d in range(1, 5)]
    print("stride", stride, " largest change after a move of 1, 2, 3, 4:", np.round(change, 4))"""),
M("""**Receptive field** (Section 15.6). Change the list of layers and predict the numbers first."""),
C("""def receptive_field(layers):
    r = t = 1
    for name, f, s in layers:
        r, t = r + (f - 1) * t, t * s
        print(f"{name:14s} F={f} s={s}   receptive field {r:3d}   total stride {t:2d}")

receptive_field([("convolution 1", 5, 1), ("pooling 1", 2, 2), ("convolution 2", 5, 1), ("pooling 2", 2, 2)])
print()
receptive_field([("convolution", 3, 1), ("pooling", 2, 2)] * 4)      # the bridge inspection network"""),
M("""## 5. Backpropagation through a convolution (Section 15.7)
This is the first program of the chapter: one training step by hand, checked with autograd."""),
C(conv),
M("""A numerical gradient is the check that needs no theory: change one weight a little and see how the error changes."""),
C("""def error(W):
    return 0.5 * (np.maximum(conv_forward(X, W, b), 0).mean() - y) ** 2

h, G = 1e-6, np.zeros_like(W)
for i in np.ndindex(W.shape):
    P, N = W.copy(), W.copy(); P[i] += h; N[i] -= h
    G[i] = (error(P) - error(N)) / (2 * h)
print("numerical", G.round(4).tolist()); print("Theorem 15.11", dW.round(4).tolist())
W_new, b_new = W - 0.1 * dW, b - 0.1 * db
yhat_new = np.maximum(conv_forward(X, W_new, b_new), 0).mean()
print("after one step: yhat", yhat_new.round(4), " E", (0.5 * (yhat_new - y) ** 2).round(4))"""),
M("""## 6. A complete network (Section 15.8)
This is the second program of the chapter. The first run downloads Fashion-MNIST (about 30 MB)."""),
C(cnn),
M("""Which classes does it confuse? Rows are the true classes."""),
C("""names = ["T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"]
table = np.zeros((10, 10), int)
np.add.at(table, (yt.numpy(), yhat.numpy()), 1)
print(" " * 9 + " ".join(f"{n[:5]:>5s}" for n in names))
for n, r in zip(names, table): print(f"{n:9s}" + " ".join(f"{v:5d}" for v in r))"""),
M("""The sixteen learned kernels of the first layer, and what four of them see in one test image."""),
C("""K = model[0].weight.detach()[:, 0]
with torch.no_grad(): maps = model[1](model[0](Xt[:1]))[0]
fig, ax = plt.subplots(2, 8, figsize=(9, 2.6))
for k, a in enumerate(ax.ravel()):
    a.imshow(K[k], cmap="RdBu", vmin=-K.abs().max(), vmax=K.abs().max()); a.set_title(k + 1, fontsize=8); a.axis("off")
plt.show()
fig, ax = plt.subplots(1, 5, figsize=(9, 2.1))
ax[0].imshow(Xt[0, 0], cmap="gray_r"); ax[0].set_title("input", fontsize=8); ax[0].axis("off")
for a, k in zip(ax[1:], maps.flatten(1).std(1).argsort(descending=True)[:4].tolist()):
    a.imshow(maps[k], cmap="gray_r"); a.set_title(f"map {k + 1}", fontsize=8); a.axis("off")
plt.show()"""),
M("""## 7. Move the test images
The network was trained on centred pictures. Move the test pictures to the right and measure again. Is a convolutional network invariant to
position?"""),
C("""def shift(X, d):
    Z = torch.zeros_like(X); Z[..., d:] = X[..., :X.shape[-1] - d]
    return Z

for d in range(7):
    with torch.no_grad(): a = (model(shift(Xt, d)).argmax(1) == yt).float().mean().item()
    print(d, "pixels:", round(100 * a, 1), "%")"""),
M("""## 8. Your turn
1. **Exercise 15.12.** Replace the second pooling layer by `nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU()`. Count the added parameters
   first. Train three seeds and compare the accuracy on the original and on the moved test images.
2. Replace the flat layer by global average pooling: put `nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1)` before
   `nn.Flatten()`, and `nn.Linear(64, 10)` after it. What happens to the last column of Part 7? Section 15.8 explains it.
3. Move the *training* images by a random number of pixels, from 0 to 4, in each batch. How much of the loss in Part 7 disappears?

One run is not a result. Report the mean and the range over several seeds."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
for i, c in enumerate(nb.cells): c["id"] = f"ch15-{i:02d}"
out = os.path.join(ROOT, "notebooks", "ch15_convolutional_networks.ipynb")
nbf.write(nb, out); print("written", out)
