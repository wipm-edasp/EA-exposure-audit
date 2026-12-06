"""Figure 5 for D4: dose composition decides the ranking.

Values are the summary statistics reported in the manuscript and SI S6e.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

BLUE, GREEN, ORANGE = "#2a78d6", "#1baf7a", "#e07b39"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.axisbelow": True})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1),
                                gridspec_kw={"width_ratios": [1.05, 1.0]})
x = np.arange(3)

# a: three models
models = [
    ("Boltz-2", [12.7, 41.4, 74.3], BLUE, "^-"),
    ("Chai-1", [50.7, 57.1, 65.7], ORANGE, "s-"),
    ("Protenix (+ alignment)", [70.4, 65.7, 81.4], GREEN, "o-"),
]
for name, vals, col, fmt in models:
    ax1.plot(x, vals, fmt, color=col, lw=1.6, ms=5.5, label=name)
    for i, v in enumerate(vals):
        ax1.text(i, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.8, color=col)
ax1.set_xticks(x)
ax1.set_xticklabels(["low\n(median 1)", "middle\n(median 24)", "high\n(median 122)"], fontsize=7)
ax1.set_ylabel("Ligands within 2 Å (%)")
ax1.set_ylim(0, 100)
ax1.set_xlabel("Exposure dose, tertile", fontsize=7.5)
ax1.legend(frameon=False, fontsize=6.5, loc="upper left", title="models",
           title_fontsize=6.5, handlelength=1.4, labelspacing=0.3)
ax1.text(-0.22, 1.02, "a", transform=ax1.transAxes, fontsize=10, fontweight="bold")

# b: channels
chans = [
    ("no information channel", [10.0, 30.0, 67.5], BLUE, "o--"),
    ("+ templates", [52.5, 77.5, 80.0], GREEN, "s-"),
    ("+ alignment", [85.0, 80.0, 82.5], ORANGE, "^-"),
]
offsets = {"no information channel": 2.0, "+ templates": 0.0, "+ alignment": 5.0}
for name, vals, col, fmt in chans:
    ax2.plot(x, vals, fmt, color=col, lw=1.6, ms=5.5, label=name)
    for i, v in enumerate(vals):
        ax2.text(i, v + offsets[name], f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=col)
ax2.set_xticks(x); ax2.set_xticklabels(["low", "middle", "high"], fontsize=7)
ax2.set_ylabel("Ligands within 2 Å (%)")
ax2.set_ylim(0, 100)
ax2.set_xlabel("Exposure dose, tertile", fontsize=7.5)
ax2.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.6,
           labelspacing=0.3)
ax2.text(-0.20, 1.02, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold")

fig.tight_layout(pad=0.5)
fig.savefig(OUT / "D4_fig5_ranking.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "D4_fig5_ranking.pdf", bbox_inches="tight")
plt.close(fig)
print("fig5 ok")
