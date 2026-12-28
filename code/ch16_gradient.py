# ===================================================================
# ch16_gradient.py -- Chapter 16: how large is the gradient in each block of the two
# networks with 44 layers?  Length of the gradient at the input of each of the 21 blocks
# (one batch of 256 images), before the training and after two of the epochs of Figure 16.1
# (each a run of its own schedule), three starts.
# Run in the folder that holds data/ (Fashion-MNIST).  Writes the key "gradient" of ch16_results.json.
# python3 ch16_gradient.py nobn: the same networks without batch normalisation, before the training, for the
# usual start of PyTorch and for the start of He; key "gradient_nobn".
# ===================================================================
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ch16_experiments import Block, OUT, fit, network
from torchvision.datasets import FashionMNIST


def lengths(m, X, y):
    """length of the gradient at the input of each block, first block first"""
    A = []; H = [b.register_full_backward_hook(lambda mod, gi, go: A.append(float(gi[0].norm()))) for b in m if isinstance(b, Block)]
    for p in m.parameters(): p.grad = None
    torch.nn.functional.cross_entropy(m(X), y).backward()
    for h in H: h.remove()
    return A[::-1]


def strip(m, init):
    """take every batch normalisation out; with init = "he" draw the filters by the rule of He"""
    for n, c in m.named_children():
        if isinstance(c, torch.nn.BatchNorm2d): setattr(m, n, torch.nn.Identity())
        else: strip(c, init)
        if isinstance(c, torch.nn.Conv2d) and init == "he": torch.nn.init.kaiming_normal_(c.weight, nonlinearity="relu")
    return m


if __name__ == "__main__":
    d = FashionMNIST("data", train=True, download=True); X = (d.data[:10000, None] / 255. - .286) / .353; y = d.targets[:10000]; D = {}
    if "nobn" in sys.argv:
        for residual in (False, True):
            for init in ("usual", "he"):
                name = "%s %s" % ("residual" if residual else "plain", init); D[name] = []
                for seed in range(3):
                    torch.manual_seed(seed); D[name].append(lengths(strip(network(7, residual), init), X[:256], y[:256])); print(name, seed, "first / last %.2e" % (D[name][-1][0] / D[name][-1][20]), flush=True)
        r = json.load(open(OUT)); r["gradient_nobn"] = D; json.dump(r, open(OUT, "w"), indent=1); sys.exit()
    for residual in (False, True):
        name = "residual" if residual else "plain"; D[name] = {"0": [], "2": []}
        for seed in range(3):
            torch.manual_seed(seed); m = network(7, residual); D[name]["0"].append(lengths(m, X[:256], y[:256]))
            for _ in range(2): fit(m, X, y, 1)
            D[name]["2"].append(lengths(m, X[:256], y[:256])); print(name, seed, *(["%.4f" % D[name][e][-1][k] for k in (0, 10, 20)] for e in "02"), flush=True)
    r = json.load(open(OUT)); r["gradient"] = D; json.dump(r, open(OUT, "w"), indent=1)
