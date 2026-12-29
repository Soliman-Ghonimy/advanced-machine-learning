"""Chapter 18: how to choose the next letter.  The small GPT of ch18_gpt.py writes with six rules; we count known words and repetitions.
python3 ch18_sample.py       needs the weights gpt_vitruvius.pt"""
import collections, os, re, torch
import ch18_gpt as G
P = os.environ.get("GPT_WEIGHTS", os.path.join(G.HERE, "../../companion/data/gpt_vitruvius.pt"))


def choose(o, rule, value, g):
    """o: outputs of the network for the next token"""
    if rule == "greedy": return o.argmax()
    p = (o / value if rule == "temperature" else o).softmax(0)
    if rule in ("top-k", "top-p"):
        q, i = p.sort(descending=True)
        keep = torch.arange(len(q)) < value if rule == "top-k" else q.cumsum(0) - q < value    # the smallest set with a sum of at least p
        p = torch.zeros_like(p).index_put((i[keep],), q[keep]); p = p / p.sum()
    return torch.multinomial(p, 1, generator=g)[0]


def write(m, start, n, rule, value=None, seed=0):
    g = torch.Generator().manual_seed(seed); x = torch.tensor([G.code[c] for c in start]); m.eval()
    with torch.no_grad():
        for _ in range(n): x = torch.cat([x, choose(m(x[None, -m.T:])[0, -1], rule, value, g)[None]])
    return "".join(G.chars[i] for i in x.tolist())


def repeats(s, n=4):
    """share of the groups of n words that have already been written"""
    w = re.findall("[a-z]+", s.lower()); q = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]; return 1 - len(set(q)) / len(q)


if __name__ == "__main__":
    known = set(re.findall("[a-z]+", G.text.lower())); m = G.GPT(); w = torch.load(P); m.load_state_dict({k: v.float() for k, v in w.items()}, strict=False); D = {}        # the output layer shares the weights of the letters
    for rule, value in (("greedy", None), ("temperature", 0.5), ("temperature", 1.0), ("temperature", 1.5), ("top-k", 5), ("top-p", 0.9)):
        r = []
        for seed in range(1 if rule == "greedy" else 5):
            s = write(m, "The walls", 3000, rule, value, seed); u = re.findall("[a-z]+", s.lower())[2:-1]; r.append(dict(text=s[:400], known=sum(x in known for x in u) / len(u), repeats=repeats(s), different=len(set(u))))
        D["%s %s" % (rule, value)] = r; print(rule, value, *["%.3f" % (sum(q[k] for q in r) / len(r)) for k in ("known", "repeats", "different")], "\n  ", r[0]["text"][:260].replace("\n", " / "), flush=True)
    real = [G.parts[2][i:i + 3000] for i in range(0, 60000, 12000)]; D["book"] = [dict(repeats=repeats(s), different=len(set(re.findall("[a-z]+", s.lower())))) for s in real]; print("book", D["book"]); G.save("sample", D)
