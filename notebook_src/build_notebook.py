"""Merge the percent-format section files of one version into a single notebook.

python notebook_src/build_notebook.py base      Plate_Detection.ipynb
python notebook_src/build_notebook.py reader    Plate_Reader.ipynb
"""
import re
import sys
from pathlib import Path

import nbformat as nbf

folder, target = sys.argv[1], sys.argv[2]
cells = []
for path in sorted((Path(__file__).parent / folder).glob("[0-9]*.py")):
    blocks = re.split(r"^# %%(.*)\n", path.read_text(encoding="utf-8"), flags=re.M)
    for kind, body in zip(blocks[1::2], blocks[2::2]):
        body = body.strip("\n")
        if not body.strip():
            continue
        if "[markdown]" in kind:
            text = "\n".join(re.sub(r"^# ?", "", line) for line in body.split("\n"))
            cells.append(nbf.v4.new_markdown_cell(text))
        else:
            cells.append(nbf.v4.new_code_cell(body))
for i, c in enumerate(cells):
    c["id"] = f"{folder}-{i:03d}"
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.validate(nb)
nbf.write(nb, target)
print(target, len(cells), "cells")
