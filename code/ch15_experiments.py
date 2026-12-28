# ===================================================================
# ch15_experiments.py -- the training results printed in Chapter 15.
# Four networks on Fashion-MNIST, five seeds each, same training as
# ch15_cnn.py (Adam, learning rate 0.001, batches of 64, 5 epochs, all
# fixed before the test images were used).  Each network is then tested on the
# test images moved 0..6 pixels to the right, and (control) on test images that
# lose the same columns without moving.
# With the argument "long" the CNN and the network with global average pooling are
# trained for 30 epochs (five seeds, two processes, about 40 minutes); key "long".
# Writes ch15_results.json (read by ch15_checks.py and ch15_figures.py)
# and the weights of the CNN with seed 0 (ch15_cnn_seed0.npz).
# Run in the folder that holds data/ :  python3 ch15_experiments.py [names]
# ===================================================================
import json, os, sys, time
import numpy as np
import torch
from torch import nn
from torchvision.datasets import FashionMNIST

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ch15_results.json")

def load(train):
    d = FashionMNIST("data", train=train, download=True)
    return d.data[:, None] / 255.0, d.targets

def features():
    return [nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2)]

MODELS = {
    "mlp-small": lambda: nn.Sequential(nn.Flatten(), nn.Linear(784, 36), nn.ReLU(), nn.Linear(36, 10)),
    "mlp-large": lambda: nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 10)),
    "cnn": lambda: nn.Sequential(*features(), nn.Flatten(), nn.Linear(32 * 7 * 7, 10)),
    "cnn-gap": lambda: nn.Sequential(*features(), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))}

def shift(X, d):                       # d pixels to the right, zeros enter on the left
    Z = torch.zeros_like(X)
    Z[..., d:] = X[..., :X.shape[-1] - d]
    return Z

def crop(X, d):                        # the last d columns become zero, nothing moves
    Z = X.clone()
    Z[..., X.shape[-1] - d:] = 0
    return Z

@torch.no_grad()
def predict(model, X):
    return torch.cat([model(b).argmax(1) for b in X.split(1000)])

def long_run(a):                       # 30 epochs; accuracy after some of them, the moves at the end
    name, seed = a; torch.set_num_threads(1)
    X, y = load(True); Xt, yt = load(False); torch.manual_seed(seed); model = MODELS[name]()
    loss, opt, log = nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=1e-3), {}
    right = lambda A, b: int((predict(model, A) == b).sum())
    for epoch in range(1, 31):
        for j in torch.randperm(len(X)).split(64):
            E = loss(model(X[j]), y[j]); opt.zero_grad(); E.backward(); opt.step()
        if epoch in (1, 5, 10, 20, 30): log[str(epoch)] = [right(X, y), right(Xt, yt), right(shift(Xt, 4), yt)]
    print(name, seed, log, flush=True)
    return "%s/%d" % (name, seed), dict(log=log, moved=[right(shift(Xt, d), yt) for d in range(7)])

if __name__ == "__main__":
    if sys.argv[1:] == ["long"]:
        from multiprocessing import Pool
        with Pool(2) as P: R = dict(P.map(long_run, [(n, s) for s in range(5) for n in ("cnn-gap", "cnn")], chunksize=1))
        res = json.load(open(OUT)); res["long"] = R; json.dump(res, open(OUT, "w"), indent=1); sys.exit()
    X, y = load(True); Xt, yt = load(False)
    np.savez_compressed(os.path.join(HERE, "ch15_image.npz"), x=Xt[0, 0].numpy(), label=int(yt[0]))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    # share of the training images of each class that touch the right edge (grey level above 0.1)
    res["touch_right_edge"] = [round(float((X[y == k][:, 0, :, 27] > 0.1).any(1).float().mean()), 4) for k in range(10)]
    for name in sys.argv[1:] or list(MODELS):
        for seed in range(5):
            t0 = time.time()
            torch.manual_seed(seed)
            model = MODELS[name]()
            loss, opt, hist = nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=1e-3), []
            for epoch in range(5):
                total = 0.0
                for j in torch.randperm(len(X)).split(64):
                    E = loss(model(X[j]), y[j]); opt.zero_grad(); E.backward(); opt.step()
                    total += E.item() * len(j)
                hist.append(round(total / len(X), 4))
            right = [int((predict(model, shift(Xt, d)) == yt).sum()) for d in range(7)]
            # control: the same columns are lost, but the picture does not move
            lost = [int((predict(model, crop(Xt, d)) == yt).sum()) for d in range(7)]
            # where do the coats (class 4) go when they move 4 pixels?  counts of the ten answers
            coats = torch.bincount(predict(model, shift(Xt, 4))[yt == 4], minlength=10).tolist()
            res[f"{name}/{seed}"] = dict(parameters=sum(p.numel() for p in model.parameters()), loss=hist,
                                         train_right=int((predict(model, X) == y).sum()), test_right=right, crop_right=lost,
                                         coats_moved_4=coats)
            json.dump(res, open(OUT, "w"), indent=1)
            print(name, seed, res[f"{name}/{seed}"], round(time.time() - t0), "s", flush=True)
            if name == "cnn" and seed == 0:
                np.savez_compressed(os.path.join(HERE, "ch15_cnn_seed0.npz"),
                                    **{k: v.numpy() for k, v in model.state_dict().items()},
                                    predicted=predict(model, Xt).numpy().astype("uint8"))
