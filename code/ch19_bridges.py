# ===================================================================
# ch19_bridges.py -- Chapter 19: where do the samples between the clouds come from in the VAE of the ring?
# For 3,000 codes from N(0, I): is the decoded point between the clouds, and do the codes of a second
# cloud lie there too (more than 5% of the density)?  Writes the key "ring_bridges" of ch19_results.json.
# ===================================================================
import torch
import ch19_ring as R
old, nets, out = R.mlp, [], []; R.mlp = lambda *a, **q: nets.append(old(*a, **q)) or nets[-1]
for seed in range(3):
    nets.clear(); torch.manual_seed(seed); R.vae(); enc, dec = nets
    with torch.no_grad():
        c = torch.arange(8).repeat_interleave(500); x = R.C[c] + R.SD * torch.randn(4000, 2); mu, lv = enc(x).chunk(2, 1); z = torch.randn(3000, 2)
        p = (-.5 * ((z[:, None] - mu[None]) ** 2 / lv.exp()[None] + lv[None]).sum(2)).exp().view(3000, 8, 500).mean(2); second = (p / p.sum(1, keepdim=True)).sort(1, descending=True)[0][:, 1] > .05
        between = torch.cdist(dec(z), R.C).min(1)[0] > .3; out.append({"between": between.float().mean().item(), "overlap, between": second[between].float().mean().item(), "overlap, other": second[~between].float().mean().item()}); print(seed, out[-1], flush=True)
R.save("ring_bridges", out)
