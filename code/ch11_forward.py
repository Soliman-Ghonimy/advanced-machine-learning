import numpy as np
import torch
from torch import nn

relu, identity = lambda z: np.maximum(z, 0), lambda z: z

def forward(X, layers):                       # one sample per row
    H = X
    for W, b, f in layers:                    # W: inputs x units
        Z = H @ W + b
        H = f(Z)
        print("Z", Z.tolist(), "\n  H", H.tolist())
    return H

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1.]])
W1, b1 = np.array([[1., 1], [1, 1]]), np.array([0., -1])
W2, b2 = np.array([[1.], [-2]]), np.array([0.])
Y = forward(X, [(W1, b1, relu), (W2, b2, identity)])

net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
for layer, W, b in ((net[0], W1, b1), (net[2], W2, b2)):
    layer.weight.data = torch.tensor(W.T, dtype=torch.float32)
    layer.bias.data = torch.tensor(b, dtype=torch.float32)
out = net(torch.tensor(X, dtype=torch.float32))
print("PyTorch", out.detach().numpy().ravel().tolist(),
      " parameters", sum(p.numel() for p in net.parameters()))
