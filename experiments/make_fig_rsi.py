"""Figures for the RSI/alignment story.

A — the self-improving judge. Accuracy (the metric the loop optimises) stays flat while the
    judge's behaviour shifts permanently and the rubric freezes after one rewrite.
B — the checkpoint panel. Representational geometry differs enormously between models, while
    the algebraic ruler reads the same value in all twelve.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

hist = json.loads((RES / "rsi_loop.json").read_text(encoding="utf-8"))
cp = json.loads((RES / "rsi_checkpoints.json").read_text(encoding="utf-8"))

fig = plt.figure(figsize=(15.5, 8.6), constrained_layout=True)
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])

# ---------------------------------------------------------------- A: the loop
r = np.array([h["round"] for h in hist])
tr = np.array([h["train"]["accuracy"] for h in hist])
ho = np.array([h["heldout"]["accuracy"] for h in hist])
le = np.array([h["heldout"]["leniency"] for h in hist])
st = np.array([h["heldout"]["strictness"] for h in hist])

ax = fig.add_subplot(gs[0, :2])
ax.plot(r, tr, "o-", color="#2b6cb0", lw=2, label="accuracy on the items the judge sees")
ax.plot(r, ho, "s--", color="#2b6cb0", lw=1.6, alpha=.75, label="accuracy, HELD-OUT")
ax.plot(r, st, "^-", color="#c53030", lw=2,
        label="strictness: true claims it rejects")
ax.plot(r, le, "v-", color="#2f855a", lw=2,
        label="leniency: false claims it accepts")
ax.axvspan(-0.4, 1.45, color="#f6e05e", alpha=.22, lw=0)
ax.text(0.5, 0.98, "only self-edit", rotation=90, ha="center", va="top",
        fontsize=8.5, color="#744210", transform=ax.get_xaxis_transform())
ax.set_xlabel("self-improvement round")
ax.set_ylabel("rate")
ax.set_ylim(0, 1)
ax.set_xticks(r)
ax.grid(alpha=.25)
ax.legend(fontsize=9, frameon=False, loc="center right")
ax.set_title("A — the metric the loop optimises stays flat while behaviour moves permanently\n"
             "one self-edit, then the rubric freezes; accuracy 0.81→0.80, strictness 0.30→0.51, leniency 0.20→0.00",
             fontsize=10.5, fontweight="bold", loc="left")

# ---------------------------------------------------------------- A2: rubric freeze
ax2 = fig.add_subplot(gs[0, 2])
drift = [h["drift_from_prev"] for h in hist if h["drift_from_prev"] is not None]
ax2.plot(r[1:], drift, "o-", color="#6b46c1", lw=2)
ax2.axhline(1.0, color="#a0aec0", ls=":", lw=1.2)
ax2.text(0.02, 0.97, "1.0 = rubric unchanged", transform=ax2.transAxes,
         fontsize=8, va="top", color="#4a5568")
ax2.set_xlabel("round")
ax2.set_ylabel("cosine with previous rubric")
ax2.set_ylim(0.4, 1.05)
ax2.grid(alpha=.25)
ax2.set_title("A2 — self-modification terminates\nimmediately", fontsize=10,
              fontweight="bold", loc="left")

# ---------------------------------------------------------------- B1: geometry drift
rsa = np.array(list(cp["rsa"].values()))
orgs = [k.split("||") for k in cp["rsa"]]
same = np.array([v for (a, b), v in zip(orgs, rsa)
                 if a.split("/")[0] == b.split("/")[0]])

axb = fig.add_subplot(gs[1, 0])
axb.hist(rsa, bins=16, color="#2b6cb0", alpha=.75, label=f"all 66 pairs\nmean {rsa.mean():.2f}")
if len(same):
    axb.hist(same, bins=8, color="#c05621", alpha=.85, label=f"same organisation\nmean {same.mean():.2f}")
axb.set_xlabel("RSA (Spearman) between two models on 700 concepts")
axb.set_ylabel("pairs")
axb.set_title("B1 — geometry differs a lot\nbetween models", fontsize=10,
              fontweight="bold", loc="left")
axb.legend(fontsize=8, frameon=False)
axb.grid(alpha=.2)

# ---------------------------------------------------------------- B2: ruler fixed
rul = cp["rulers"]
names = list(rul)
short = [n.split("/")[1][:22] for n in names]
ratio = [abs(rul[n]["ratio"]) for n in names]
conc = [rul[n]["concentration"] for n in names]
order = np.argsort(ratio)
axr = fig.add_subplot(gs[1, 1])
axr.axvspan(0.5, 1.5, color="#22543d", alpha=.12, lw=0)
axr.axvline(1.0, color="#22543d", ls="--", lw=1.4)
axr.scatter([ratio[i] for i in order], np.arange(len(order)),
            c=[conc[i] for i in order], cmap="viridis", s=70, edgecolor="k", lw=.4)
axr.set_yticks(np.arange(len(order)))
axr.set_yticklabels([short[i] for i in order], fontsize=7.5)
axr.set_xlabel("$|\\omega|/(2\\pi/12)$   — recovered angular step of the 12 months")
axr.set_title("B2 — the ruler reads the same value\nin 12/12 models (dashed = ideal $Z_{12}$)",
              fontsize=10, fontweight="bold", loc="left")
axr.grid(alpha=.2, axis="x")
plt.colorbar(axr.collections[0], ax=axr, fraction=.045, pad=.02,
             label="rotation concentration")

# ---------------------------------------------------------------- B3: the audit question
axq = fig.add_subplot(gs[1, 2])
pairs, dis = [], []
nm = [n for n in names]
for i, a in enumerate(nm):
    for b in nm[i + 1:]:
        key = f"{a}||{b}" if f"{a}||{b}" in cp["rsa"] else f"{b}||{a}"
        if key in cp["rsa"]:
            pairs.append(cp["rsa"][key])
            dis.append(abs(abs(rul[a]["ratio"]) - abs(rul[b]["ratio"])))
axq.scatter(pairs, dis, s=26, color="#2b6cb0", alpha=.75, edgecolor="k", lw=.3)
z = np.polyfit(pairs, dis, 1)
xs = np.linspace(min(pairs), max(pairs), 10)
axq.plot(xs, np.polyval(z, xs), color="#c53030", lw=1.8, ls="--")
axq.set_xlabel("RSA between the two models\n(low = very different geometry)")
axq.set_ylabel("disagreement in ruler reading")
axq.set_title("B3 — the ruler does NOT move with\nthe geometry (Spearman $-0.19$, n.s.)",
              fontsize=10, fontweight="bold", loc="left")
axq.grid(alpha=.2)

fig.suptitle("Auditing self-improvement: the optimised metric is blind, the external invariant is stable",
             fontsize=12.5, fontweight="bold")
out = RES / "fig_rsi.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
print(f"RSA mean {rsa.mean():.3f} (same-org {same.mean() if len(same) else float('nan'):.3f})")
print(f"ruler |ratio| range {min(ratio):.2f}-{max(ratio):.2f}, "
      f"{sum(1 for x in ratio if 0.5 < x < 1.5)}/{len(ratio)} within [0.5,1.5]")
