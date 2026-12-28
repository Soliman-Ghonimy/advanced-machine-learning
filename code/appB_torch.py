import torch
from sklearn.datasets import load_digits
from torch import nn

w = torch.tensor([1., 2.], requires_grad=True)
f = w[0] ** 2 + 3 * w[0] * w[1]      # Example of Appendix A
f.backward()                         # fills w.grad
print("gradient:", w.grad)

d = load_digits()
X = torch.tensor(d.data / 16, dtype=torch.float32)
y = torch.tensor(d.target)           # class numbers
torch.manual_seed(0)
order = torch.randperm(len(X)); te, tr = order[:450], order[450:]

model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(),
                      nn.Linear(32, 10))
loss = nn.CrossEntropyLoss()         # softmax is inside
opt = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(20):
    for j in torch.randperm(len(tr)).split(64):
        z = model(X[tr[j]])           # 1. forward
        E = loss(z, y[tr[j]])         # 2. loss
        opt.zero_grad()               # 3. forget old gradients
        E.backward()                  # 4. backward
        opt.step()                    # 5. change the weights

model.eval()
with torch.no_grad():
    wrong = model(X[te]).argmax(1) != y[te]
print("test error: %.3f" % wrong.float().mean())
print("weights of layer 1:", model[0].weight.shape)
