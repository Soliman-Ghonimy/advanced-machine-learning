"""Chapter 16: neural style transfer.  The crack of one picture on the concrete of another one.
python3 ch16_style.py crack_sample.zip resnet18-f37072fd.pth [content style]     picture: ch16_style.npz"""
import io, os, sys, zipfile
import numpy as np, torch
from PIL import Image
from torchvision.models import resnet18
torch.set_num_threads(int(os.environ.get("NT", 1))); HERE = os.path.dirname(os.path.abspath(__file__))
M, S = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]


def maps(net, x):
    """outputs after the first layer and after each of the first three groups of blocks"""
    h = net.relu(net.bn1(net.conv1((x - M) / S))); K = [h]; h = net.maxpool(h)
    for g in (net.layer1, net.layer2, net.layer3): h = g(h); K.append(h)
    return K
def gram(A): F = A.flatten(2)[0]; return F @ F.T / F.shape[1]                                              # which channels answer together, anywhere


def mix(net, c, s, weight=1., steps=300, lr=.02):
    with torch.no_grad(): C, G = maps(net, c)[2], [gram(a) for a in maps(net, s)]
    x = c.clone().requires_grad_(); o = torch.optim.Adam([x], lr); H = []
    for i in range(steps):
        K = maps(net, x); a = ((K[2] - C) ** 2).mean() / (C ** 2).mean(); b = sum(((gram(k) - g) ** 2).sum() / (g ** 2).sum() for k, g in zip(K, G)) / 4; E = a + weight * b; o.zero_grad(); E.backward(); o.step(); H.append([a.item(), b.item()])
        with torch.no_grad(): x.clamp_(0, 1)
    return x.detach(), H


if __name__ == "__main__":
    z = zipfile.ZipFile(sys.argv[1]); N = sorted(n for n in z.namelist() if n.endswith(".jpg")); get = lambda n: torch.tensor(np.asarray(Image.open(io.BytesIO(z.read(n))))).permute(2, 0, 1)[None].float() / 255
    net = resnet18(weights=None); net.load_state_dict(torch.load(sys.argv[2], weights_only=True)); net.eval(); [p.requires_grad_(False) for p in net.parameters()]
    c, s = (get(N[int(i)]) for i in (sys.argv[3:5] or (230, 40))); R = {}
    for w in (1, 100, 10000): x, H = mix(net, c, s, w); R["w%d" % w] = x[0].permute(1, 2, 0).numpy(); print(w, H[0], H[-1], flush=True)
    np.savez_compressed(os.path.join(HERE, "ch16_style.npz"), content=c[0].permute(1, 2, 0).numpy(), style=s[0].permute(1, 2, 0).numpy(), **R)
