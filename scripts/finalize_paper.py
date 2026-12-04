#!/usr/bin/env python3
"""
Plug verified FULL 656M freeinference + 604M chutes CSV results into paper/main.tex,
generate double-blind paper/main_anonymous.tex, build all 4 PDF figures, and compile with tectonic.
"""
import csv, os, re, subprocess

ROOT = "/home/odeen/01-projects/hybrid-prefix-cache"
RES = f"{ROOT}/results"

def load_map(path):
    m = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            m[r["policy"]] = r
    return m

fi = load_map(f"{RES}/full_freeinference.csv")
ch = load_map(f"{RES}/full_chutes.csv")

def fmt1(row): return f"{float(row['csr']):.2f}"
def fmt2(row): return f"{float(row['csr']):.2f} / {float(row['net_lsr']):.2f}"

subs = {
    "%%FI_VLLM%%": fmt1(fi["1. vLLM-Align (S=gamma)"]),
    "%%FI_SP%%":   fmt1(fi["2. Sparse-PC Static"]),
    "%%FI_TLRU%%": fmt1(fi["3. Turn-LRU (1-Tier)"]),
    "%%FI_1T%%":   fmt1(fi["5. Ours: HybridAnchor-APL (1T)"]),
    "%%FI_2TN%%":  fmt2(fi["6. 2-Tier Naive (CK-LRU)"]),
    "%%FI_2TO%%":  fmt2(fi["7. Ours: AsymAnchor-2T"]),
    "%%CH_VLLM%%": fmt1(ch["1. vLLM-Align (S=gamma)"]),
    "%%CH_SP%%":   fmt1(ch["2. Sparse-PC Static"]),
    "%%CH_TLRU%%": fmt1(ch["3. Turn-LRU (1-Tier)"]),
    "%%CH_1T%%":   fmt1(ch["5. Ours: HybridAnchor-APL (1T)"]),
    "%%CH_2TN%%":  fmt2(ch["6. 2-Tier Naive (CK-LRU)"]),
    "%%CH_2TO%%":  fmt2(ch["7. Ours: AsymAnchor-2T"]),
}

tex_path = f"{ROOT}/paper/main.tex"
with open(tex_path) as f:
    tex = f.read()

for k, v in subs.items():
    tex = tex.replace(k, v)

assert "%%" not in tex, "Unreplaced placeholder left in main.tex!"
with open(tex_path, "w") as f:
    f.write(tex)

# Double-blind anonymous version (handles nested \texttt{...} inside \author{...})
anon = re.sub(
    r"\\author\{.*?\}\n(?=\\date)",
    r"\\author{Anonymous Author(s)}\n",
    tex,
    flags=re.S
)
anon = anon.replace("OdeenChang", "anonymous").replace("Yuyang Zhang", "Anonymous")
anon_path = f"{ROOT}/paper/main_anonymous.tex"
with open(anon_path, "w") as f:
    f.write(anon)

# Verify zero identity leaks in anonymous tex
for bad in ["Yuyang", "Odeen", "Chengdu"]:
    assert bad.lower() not in anon.lower(), f"Identity leak in anonymous tex: {bad}"

# Build figures
subprocess.check_call(["/home/odeen/01-projects/zhike/.venv-ft/bin/python", f"{ROOT}/scripts/make_figures.py"])

# Compile PDFs with tectonic
tectonic = "/home/odeen/.local/bin/tectonic"
subprocess.check_call([tectonic, tex_path], cwd=f"{ROOT}/paper")
subprocess.check_call([tectonic, anon_path], cwd=f"{ROOT}/paper")
print("SUCCESS: Built all 4 figures, paper/main.pdf, and double-blind paper/main_anonymous.pdf (0 identity leaks)!")
