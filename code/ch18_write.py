"""Chapter 18: texts written by the trained models of ch18_gpt.py; share of written words that occur in the ten books."""
import json, os, re, sys, torch
from ch18_gpt import GPT, LSTM, TMP, write, save, text
known = set(re.findall("[a-z]+", text.lower())); D = {}
def words(s): w = re.findall("[a-z]+", s.lower())[2:-1]; return sum(x in known for x in w) / len(w)
def copied(s, start):
    best = 0
    for i in range(len(start), len(s)):
        while s[i:i + best + 1] in text and i + best < len(s): best += 1
    return best
m = GPT(mask=False); m.load_state_dict(torch.load(f"{TMP}/leak0.pt")); D["leak"] = write(m, "The walls", 160); print(D["leak"], "\n")
m = GPT(); m.load_state_dict(torch.load(f"{TMP}/gpt30.pt"))
for T in (0.5, 1.0, 1.5):
    s = write(m, "The walls", 3000, T); D[str(T)] = dict(text=s[:700], words=words(s), longest=copied(s, "The walls")); print(T, round(words(s), 3), D[str(T)]["longest"], "\n", s[:700], "\n", flush=True)
save("write", D)
