"""The two figures for the 2-pager.

Panel A — does the domain's serial order carry structure the encoder actually represents?
          fund_share vs a permutation null, per domain, 4 providers.
          A domain passes when the natural order beats the shuffled order.

Panel B — is the domain a CYCLE or a LINE?  The raw similarity matrix, items in domain
          order. A cycle lights up the diagonal AND the two opposite corners (the
          wrap-around: December-January, Sunday-Monday, W-NW). A line lights up only
          the diagonal (triangle-octagon stay far apart).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
VEC = RES / "vectors"

C = json.loads((RES / "q1_circle.json").read_text(encoding="utf-8"))
V = json.loads((RES / "q1_variants.json").read_text(encoding="utf-8"))

PROVS = list(C["providers"])
SHORT = {"openai/text-embedding-3-small": "oai-3-small",
         "openai/text-embedding-3-large": "oai-3-large",
         "qwen/qwen3-embedding-8b": "qwen3-8b",
         "baai/bge-m3": "bge-m3"}
COL = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1"]

# ------------------------------------------------------------------ assemble rows
# fund_share is only defined for cyclic domains (DFT conjugate pair). Chain domains are
# measured with DCT and have their own (degenerate here) statistic -> excluded from A.
rows = []
for dom, d0 in C["providers"][PROVS[0]]["domains"].items():
    if d0["kind"] != "cyclic" or len(d0["items"]) < 5:
        continue
    ps = [C["providers"][p]["domains"][dom]["p_vs_perm"] for p in PROVS]
    rows.append({
        "name": dom, "n": len(d0["items"]), "kind": d0["expect"],
        "fund": [C["providers"][p]["domains"][dom]["fund_share"] for p in PROVS],
        "null": [C["providers"][p]["domains"][dom]["perm_fund_mean"] for p in PROVS],
        "p": ps, "pass": sum(1 for x in ps if x <= 0.05),
    })
for dom in ["clock_Z12", "rainbow_Z7"]:
    ps = [V[p][dom]["p_perm"] for p in PROVS]
    rows.append({
        "name": dom, "n": 12 if dom.startswith("clock") else 7,
        "kind": "circle" if dom.startswith("clock") else "band",
        "fund": [V[p][dom]["fund_share"] for p in PROVS],
        "null": [V[p][dom]["perm_mean"] for p in PROVS],
        "p": ps, "pass": sum(1 for x in ps if x <= 0.05),
    })
rows.sort(key=lambda r: -r["pass"])

fig = plt.figure(figsize=(17, 9.6), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1])

# ---------------- Panel A
ax = fig.add_subplot(gs[0, :])
x = np.arange(len(rows))
w = 0.19
for i, p in enumerate(PROVS):
    ax.bar(x + (i - 1.5) * w, [r["fund"][i] for r in rows], w * .92,
           color=COL[i], label=SHORT[p], alpha=.92)
nullm = [np.mean(r["null"]) for r in rows]
ax.plot(x, nullm, "k_", ms=22, mew=2.2, label="permutation null (shuffled order)")
ax.set_xticks(x)
ax.set_xticklabels([f"{r['name']}\nN={r['n']}  {r['pass']}/4 sig." for r in rows], fontsize=8.5)
ax.set_ylabel("$fund\\_share$  =  power in the $\\pm$ fundamental pair")
ax.set_title("A — Does the domain's own order carry structure the encoder represents?\n"
             "bar = real order, black tick = the same words in a shuffled order",
             fontsize=11, fontweight="bold", loc="left")
ax.legend(ncol=5, fontsize=8.5, frameon=False, loc="upper right")
ax.grid(axis="y", alpha=.25)
ax.set_ylim(0, max(max(r["fund"]) for r in rows) * 1.30)
ax.text(0.005, 0.965,
        "excluded:  N<=4 domains (only 2 distinct non-DC modes -> statistic is degenerate)\n"
        "and the chain domains polygons / sizes / intensity (different statistic, DCT)",
        transform=ax.transAxes, fontsize=7.6, va="top", style="italic", color="#4a5568")

# ---------------- Panel B: similarity matrices
mat_sets = [("openai__text-embedding-3-small__months_Z12.npy", "months  $Z_{12}$", "CYCLE"),
            ("openai__text-embedding-3-small__compass_Z8.npy", "compass  $Z_8$", "CYCLE"),
            ("openai__text-embedding-3-small__polygons_chain6.npy", "polygons  chain", "LINE")]
for j, (fn, title, kind) in enumerate(mat_sets):
    axb = fig.add_subplot(gs[1, j])
    path = VEC / fn
    if not path.exists():
        axb.text(.5, .5, "missing\n" + fn, ha="center", va="center", fontsize=8)
        axb.axis("off")
        continue
    X = np.load(path)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    S = Xn @ Xn.T
    im = axb.imshow(S, cmap="viridis")
    axb.set_title(f"B{j+1} — {title}   [{kind}]", fontsize=10,
                  fontweight="bold", color="#22543d" if kind == "CYCLE" else "#742a2a")
    axb.set_xticks(range(len(S)))
    axb.set_yticks(range(len(S)))
    axb.tick_params(labelsize=6.5)
    # mark the wrap-around corners
    n = len(S)
    for (r, c) in [(0, n - 1), (n - 1, 0)]:
        axb.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fill=False,
                                    edgecolor="#f6e05e", lw=2.2))
    fig.colorbar(im, ax=axb, fraction=.046, pad=.03).ax.tick_params(labelsize=6)
fig.suptitle(
    "A — the encoder represents a serial order that survives the change of model (4/4 providers)\n"
    "B — and for a calendar that order is a CYCLE: the similarity matrix lights the wrap-around corners\n"
    "a polygon family does not wrap: triangle and octagon stay far apart, the matrix is a plain gradient",
    fontsize=11.5, fontweight="bold")

out = RES / "fig_q1.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
for r in rows:
    print(f"{r['name']:<18} N={r['n']:<3} pass={r['pass']}/4  p={[round(x,3) for x in r['p']]}")
