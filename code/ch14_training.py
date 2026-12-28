import copy
import torch
from torch import nn
from torchvision.datasets import FashionMNIST

d = FashionMNIST("data", train=True, download=True)
X, y = d.data / 255.0, d.targets          # 60,000 x 28 x 28
tr, va = slice(0, 2000), slice(50000, 52000)
d = FashionMNIST("data", train=False, download=True)
Xt, yt = d.data / 255.0, d.targets
loss = nn.CrossEntropyLoss()

def move(X):                       # 18 copies, one for each image;
    # with roll, what leaves on one side comes back on the other
    S = [torch.roll(X, (a, b), (1, 2)) for a in (-1, 0, 1)
         for b in (-1, 0, 1)]
    S = torch.stack(S + [s.flip(2) for s in S])
    n = len(X)
    return S[torch.randint(18, (n,)), torch.arange(n)]

def test(model, X, y):
    model.eval()                          # dropout off
    with torch.no_grad():
        z = model(X)
    model.train()                         # dropout on
    return loss(z, y).item(), (z.argmax(1) != y).float().mean().item()

def fit(p=0.0, augment=False, patience=None, epochs=60):
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Dropout(p),
        nn.Linear(256, 256), nn.ReLU(), nn.Dropout(p),
        nn.Linear(256, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    fall = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, wait, kept = 9.0, 0, None
    for epoch in range(epochs):
        for j in torch.randperm(2000).split(64):
            A = move(X[tr][j]) if augment else X[tr][j]
            E = loss(model(A), y[tr][j])
            opt.zero_grad()
            E.backward()
            opt.step()
        fall.step()                       # Chapter 13
        v = test(model, X[va], y[va])[0]
        if patience and v < best:         # a new best: keep a copy
            best, wait, kept = v, 0, copy.deepcopy(model)
        elif patience:
            wait += 1
            if wait == patience:
                return kept
    return kept if patience else model

runs = {"nothing": {}, "early stopping": {"patience": 5},
        "dropout": {"p": 0.5}, "moved copies": {"augment": True}}
for name, options in runs.items():
    model = fit(**options)
    a, b = test(model, X[tr], y[tr])[1], test(model, Xt, yt)
    print("%-14s  training error %.4f  test loss %.3f  error %.4f"
          % (name, a, b[0], b[1]))
