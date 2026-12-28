"""Chapter 18: from the file of Project Gutenberg (eBook 20239) to the training text.   python3 ch18_text.py vitruvius.txt out.txt
Keeps the ten books; drops the licence, preface, contents, notes, index, captions; one line for each paragraph; plain letters only."""
import re, sys, unicodedata
s = open(sys.argv[1], encoding="utf-8-sig").read().replace("\r\n", "\n")
a = [m.start() for m in re.finditer(r"^\s*BOOK [IVX]+\s*$", s, re.M)][-10:]; assert len(a) == 10
end = [m.start() for m in re.finditer(r"^\s*SCAMILLI", s, re.M)][-1]; parts = [s[i:j] for i, j in zip(a, a[1:] + [end])]; out = []
for p in parts:
    p = unicodedata.normalize("NFKD", p); p = "".join(c for c in p if not unicodedata.combining(c)); p = p.translate({0x2014: "--", 0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2022: None})
    p = re.sub(r"\[(Illustration|Footnote|Note)[^\[\]]*(\[[^\]]*\][^\[\]]*)*\]", "", p); p = re.sub(r"\[\d+\]|[_*]", "", p)
    q = [" ".join(x.split()) for x in re.split(r"\n\s*\n", p)]; q = [x for x in q if len(x) > 60 and sum(c.islower() for c in x) > 0.6 * len(x)]
    out.append("\n".join(re.sub(r"^(\d+\.|[A-Z ,']{8,}\.) ", "", x) for x in q))
t = "\n\n".join(out); t = "".join(c for c in t if c == "\n" or 32 <= ord(c) < 127); open(sys.argv[2], "w").write(t); print([len(x) for x in out], len(t), len(t.split()), "".join(sorted(set(t))))
