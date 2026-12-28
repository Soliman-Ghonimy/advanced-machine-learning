import numpy as np
import torch
import torch.nn.functional as F

def conv_forward(X, W, b):            # Algorithm ConvForward
    f = W.shape[0]
    Z = np.zeros((X.shape[0] - f + 1, X.shape[1] - f + 1))
    for i, j in np.ndindex(Z.shape):
        Z[i, j] = np.sum(W * X[i:i+f, j:j+f]) + b
    return Z

def conv_backward(X, W, D):           # D = dE/dZ
    f = W.shape[0]
    dW, dX = np.zeros_like(W), np.zeros_like(X)
    for i, j in np.ndindex(D.shape):
        dW += D[i, j] * X[i:i+f, j:j+f]   # add all windows
        dX[i:i+f, j:j+f] += D[i, j] * W
    return dW, D.sum(), dX

X = np.array([[1., 2, 0], [0, 1, 3], [2, 1, 1]])
W, b, y = np.array([[1., 0], [-1, 1]]), 0.0, 1.0
Z = conv_forward(X, W, b)
H = np.maximum(Z, 0)                    # ReLU
yhat = H.mean()                         # average pooling
D = (yhat - y) / H.size * (Z > 0)       # back to dE/dZ
dW, db, dX = conv_backward(X, W, D)
print("yhat", yhat, " dW", dW.tolist(), " db", db)

tX, tW = (torch.tensor(A, requires_grad=True) for A in (X, W))
out = torch.relu(F.conv2d(tX[None, None], tW[None, None])).mean()
(0.5 * (out - y) ** 2).backward()
print("autograd agrees:", np.allclose(dW, tW.grad),
      np.allclose(dX, tX.grad))
