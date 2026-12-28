"""Shared helpers of the notebook builders tools/make_chNN.py.
The programs of the book are read from code/, so book and notebook cannot differ."""
import os
import nbformat as nbf
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SITE = "https://soliman-ghonimy.github.io/advanced-machine-learning"
REPO = "Soliman-Ghonimy/advanced-machine-learning"
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def code(f):
    return open(os.path.join(ROOT, "code", f), encoding="utf8").read().rstrip()


def head(n, title, note):
    name = notebook(n, title)
    return M(f"""# Chapter {n} lab: {title}
*Advanced Machine Learning: From Bayesian Decisions to Deep Reinforcement Learning*, Soliman Ghonimy

[Open in Colab](https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{name}) | [Lab page]({SITE}/ch{n:02d})

**Before you run a cell, say what it will print.** If you were right, go on. If you were wrong, stop: that is the place where you
learn something.

{note}""")


def notebook(n, title):
    return f"ch{n:02d}_" + title.lower().replace("the ", "").replace(",", "").replace(" ", "_") + ".ipynb"


def write(n, title, cells):
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}})
    for i, c in enumerate(nb.cells): c["id"] = f"ch{n:02d}-{i:02d}"
    out = os.path.join(ROOT, "notebooks", notebook(n, title))
    nbf.write(nb, out); print("written", os.path.basename(out))
