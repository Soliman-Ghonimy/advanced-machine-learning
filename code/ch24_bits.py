"""Chapter 24: the GPT of Chapter 18 with fewer bits for each weight.   python3 ch24_bits.py"""
import json, os, torch, ch18_gpt as G
OUT = os.path.join(G.HERE, "ch24_results.json")
def few(W, b, rows=True):
    """each row of W has its own unit u; stored are only the whole numbers from -(2^(b-1)-1) to 2^(b-1)-1"""
    n = 2 ** (b - 1) - 1; u = (W.abs().amax(1, keepdim=True) if rows else W.abs().max()) / n; return (W / u).round() * u


if __name__ == "__main__":
    A = torch.load(next(f for f in (os.path.join(G.HERE, d, "gpt_vitruvius.pt") for d in ("../data", "../../companion/data")) if os.path.exists(f))); R = {}
    for rows in (True, False):
        for b in (32, 8, 6, 5, 4, 3, 2):
            m = G.GPT(); m.load_state_dict(A, strict=False)
            with torch.no_grad():
                for p in m.parameters():
                    if p.dim() > 1 and b < 32: p.copy_(few(p, b, rows))
            R["%d%s" % (b, "" if rows else " one unit")] = G.bits(m, G.test); print(b, rows, R["%d%s" % (b, "" if rows else " one unit")], flush=True)
    w = sum(p.numel() for p in m.parameters() if p.dim() > 1); r = json.load(open(OUT)); r["bits"] = dict(R, weights=w, all=sum(p.numel() for p in m.parameters())); json.dump(r, open(OUT, "w"), indent=1); print(w)
