import numpy as np
import torch
from torch import nn

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def lstm_step(x, h, c, W, U, b):    # rows: gates i, f, candidate, o
    z = W @ h + U @ x + b                 # 4 blocks of n values
    i, f, g, o = np.split(z, 4)
    c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
    return sigmoid(o) * np.tanh(c), c

# the example by hand: one unit, w = 0.5, u = 1, forget bias 1
W, U = np.full((4, 1), 0.5), np.ones((4, 1))
b = np.array([0.0, 1.0, 0.0, 0.0])
h = c = np.zeros(1)
for x in (1.0, -1.0):
    h, c = lstm_step(np.array([x]), h, c, W, U, b)
    print("c = %.4f   h = %.4f" % (c[0], h[0]))

# the same cell with random weights against PyTorch
torch.manual_seed(0)
net = nn.LSTM(3, 5)
w = {k: v.detach().numpy() for k, v in net.named_parameters()}
bias = w["bias_ih_l0"] + w["bias_hh_l0"]  # PyTorch keeps two
X = torch.randn(7, 3)
h, c = np.zeros(5), np.zeros(5)
for x in X.numpy():
    h, c = lstm_step(x, h, c, w["weight_hh_l0"],
                     w["weight_ih_l0"], bias)
H, last = net(X)
print("agrees:", np.allclose(h, H[-1].detach().numpy(), atol=1e-6))
for cell in (nn.RNN, nn.GRU, nn.LSTM):  # one bias more than we count
    n = sum(p.numel() for p in cell(10, 32).parameters())
    print(cell.__name__, n)
