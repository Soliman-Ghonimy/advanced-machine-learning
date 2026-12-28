import numpy as np
import torch
def softmax(E):
    E = np.exp(E - E.max(axis=-1, keepdims=True))   # along rows
    return E / E.sum(axis=-1, keepdims=True)

def attention(Q, K, V, causal=False):
    E = Q @ K.T / np.sqrt(Q.shape[1])
    if causal:                                      # hide the future
        E = np.where(np.tril(np.ones(E.shape)) == 1, E, -np.inf)
    A = softmax(E)
    return A @ V, A

X = np.array([[1., 0], [0, 1], [1, 1]])
WK, WV = np.array([[0., 1], [1, 0]]), np.diag([1., 2])
Y, A = attention(X, X @ WK, X @ WV)
print(A.round(4))
print(Y.round(4))

# random words: compare with PyTorch, then change the order
rng = np.random.default_rng(0)
Q, K, V = rng.normal(size=(3, 6, 8))
f = torch.nn.functional.scaled_dot_product_attention
T = f(*map(torch.tensor, (Q, K, V)), is_causal=True).numpy()
print("agrees:", np.allclose(attention(Q, K, V, True)[0], T))
p = rng.permutation(6)
a, b = attention(Q, K, V)[0][p], attention(Q[p], K[p], V[p])[0]
print("order does not matter:", np.allclose(a, b))
