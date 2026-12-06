#!/usr/bin/env python3
"""
Generate publication figures, create double-blind paper/main_anonymous.tex with
zero-leakage assertions, and compile both paper/main.pdf and paper/main_anonymous.pdf.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
TEX_PATH = PAPER / "main.tex"
ANON_PATH = PAPER / "main_anonymous.tex"


def main():
    with open(TEX_PATH) as f:
        tex = f.read()

    assert "%%" not in tex, "Unreplaced placeholder left in main.tex!"

    # Double-blind anonymous version for ACM SIGMETRICS 2027 (single-column acmsmall, review, anonymous)
    anon = tex.replace(
        r"\documentclass[acmsmall,screen]{acmart}",
        r"\documentclass[acmsmall,screen,review,anonymous]{acmart}",
    )
    anon = re.sub(
        r"\\author\{.*?(?=\n\n\\begin\{abstract\})",
        r"\\author{Anonymous Author(s)}\n\\affiliation{\\institution{Anonymous}\\country{}}",
        anon,
        flags=re.S,
    )
    anon = anon.replace("OdeenChang", "anonymous").replace("Yuyang Zhang", "Anonymous")
    with open(ANON_PATH, "w") as f:
        f.write(anon)

    # Verify zero identity leaks in anonymous tex
    for bad in ["Yuyang", "Odeen", "Chengdu", "xxj1500798535"]:
        assert bad.lower() not in anon.lower(), f"Identity leak in anonymous tex: {bad}"

    # Build figures from repo-local verified CSV/JSON files
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "make_figures.py")])

    # Compile PDFs with tectonic
    tectonic = shutil.which("tectonic") or os.path.expanduser("~/.local/bin/tectonic")
    subprocess.check_call([tectonic, str(TEX_PATH)], cwd=str(PAPER))
    subprocess.check_call([tectonic, str(ANON_PATH)], cwd=str(PAPER))
    print("SUCCESS: Built figures, paper/main.pdf, and double-blind paper/main_anonymous.pdf (0 identity leaks)!")


if __name__ == "__main__":
    main()
