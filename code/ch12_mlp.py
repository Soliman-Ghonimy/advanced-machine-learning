import numpy as np
import torch
from sklearn.datasets import load_digits

relu, step = lambda z: np.maximum(z, 0), lambda z: (z > 0) * 1.0

def softmax(Z):
    P = np.exp(Z - Z.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)

def init(sizes, rng):                      # He: variance 2 / inputs
    return [[rng.normal(0, np.sqrt(2 / n), (n, k)), np.zeros(k)]
            for n, k in zip(sizes[:-1], sizes[1:])]

def forward(X, net):                       # keep what backward needs
    H, Z = [X], []
    for W, b in net:
        Z.append(H[-1] @ W + b)
        H.append(relu(Z[-1]))
    return H, Z, softmax(Z[-1])

def backward(net, H, Z, P, Y):
    D = (P - Y) / len(Y)                   # delta of the last layer
    grads = []
    for l in reversed(range(len(net))):
        grads.insert(0, [H[l].T @ D, D.sum(0)])
        if l > 0:
            D = (D @ net[l][0].T) * step(Z[l - 1])
    return grads

X, y = load_digits(return_X_y=True)
X, Y = X / 16, np.eye(10)[y]
rng = np.random.default_rng(0)
p = rng.permutation(len(y))
tr, te = p[:1198], p[1198:]
net = init([64, 64, 32, 10], rng)

H, Z, P = forward(X[tr], net)              # compare with PyTorch
G = backward(net, H, Z, P, Y[tr])
T = [[torch.tensor(v, requires_grad=True) for v in L] for L in net]
A = torch.tensor(X[tr])
for l, (W, b) in enumerate(T):
    A = (torch.relu(A) if l else A) @ W + b
torch.nn.functional.cross_entropy(A, torch.tensor(y[tr])).backward()
d = [abs(g - t.grad.numpy()).max() for L, S in zip(G, T)
     for g, t in zip(L, S)]
print("largest difference to autograd below 1e-14:", max(d) < 1e-14)

error = lambda s: np.mean(forward(X[s], net)[2].argmax(1) != y[s])
for epoch in range(1, 61):
    q = rng.permutation(tr)
    for i in range(0, len(q), 32):         # batches of 32 images
        B = q[i:i + 32]
        H, Z, P = forward(X[B], net)
        G = backward(net, H, Z, P, Y[B])   # all gradients first,
        for L, g in zip(net, G):           # then all updates
            L[0] -= 0.1 * g[0]
            L[1] -= 0.1 * g[1]
    if epoch in (1, 5, 20, 60):
        print("epoch %2d  training error %.4f  test error %.4f"
              % (epoch, error(tr), error(te)))
