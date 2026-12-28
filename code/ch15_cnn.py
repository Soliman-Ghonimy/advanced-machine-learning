import torch
from torch import nn
from torchvision.datasets import FashionMNIST

def load(train):
    d = FashionMNIST("data", train=train, download=True)
    return d.data[:, None] / 255.0, d.targets     # m x 1 x 28 x 28

X, y = load(True)
Xt, yt = load(False)
torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(32 * 7 * 7, 10))
print("parameters", sum(p.numel() for p in model.parameters()))

loss = nn.CrossEntropyLoss()                      # with softmax
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for epoch in range(5):                            # Algorithm TrainCNN
    for j in torch.randperm(len(X)).split(64):
        E = loss(model(X[j]), y[j])               # forward
        opt.zero_grad()
        E.backward()                              # backward
        opt.step()                                # update

with torch.no_grad():                             # Algorithm TestCNN
    yhat = model(Xt).argmax(1)
print("test accuracy", round((yhat == yt).float().mean().item(), 4))
