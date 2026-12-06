"""Figure 4 for D4: exposure dose and the fold that carries it.

Values are the summary statistics reported in the manuscript and SI S6d/S6f.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

BLUE, GREEN, GRAY = "#2a78d6", "#1baf7a", "#555555"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.axisbelow": True})

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 3.25),
                                   gridspec_kw={"width_ratios": [1.0, 0.82, 1.25]})

# a
vals = [14.7, 39.2, 76.0]
ax1.bar(range(3), vals, color=GREEN, width=0.62, linewidth=0)
for i, v in enumerate(vals):
    ax1.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
ax1.set_xticks(range(3)); ax1.set_xticklabels(["low", "middle", "high"], fontsize=7)
ax1.set_ylabel("Complexes correct (%)")
ax1.set_ylim(0, 90)
ax1.set_xlabel("Exposure dose, tertile\n(medians 1, 24, 118)", fontsize=7)
ax1.text(-0.20, 1.03, "a", transform=ax1.transAxes, fontsize=10, fontweight="bold")

# b
vals2 = [17.3, 57.4]
ax2.bar([0, 1], vals2, color=GREEN, width=0.55, linewidth=0)
for i, v in enumerate(vals2):
    ax2.text(i, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
ax2.set_xticks([0, 1]); ax2.set_xticklabels(["≤24\n(n=75)", ">24\n(n=54)"], fontsize=7)
ax2.set_ylabel("Complexes correct (%)")
ax2.set_ylim(0, 80)
ax2.set_xlabel("Dose (other entries)", fontsize=7)
ax2.set_title("out of index", fontsize=7.5, pad=3)
ax2.text(-0.20, 1.03, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold")

# c
x = np.arange(3); w = 0.34
prot = [8.0, 43.2, 86.7]
lig = [14.7, 39.2, 76.0]
cond = [83.3, 65.6, 84.6]
b1 = ax3.bar(x - w/2, prot, w, color=BLUE, label="protein ≤ 2 Å", linewidth=0)
b2 = ax3.bar(x + w/2, lig, w, color=GREEN, label="ligand ≤ 2 Å", linewidth=0)
line, = ax3.plot(x, cond, color=GRAY, lw=1.4, ls=(0, (4, 2)), marker="o", ms=5,
                 label="ligand ≤ 2 Å, given protein ≤ 2 Å", zorder=5)
for i, p in enumerate(prot):
    ax3.text(i - w/2, p + 1.5, f"{p:.0f}", ha="center", va="bottom", fontsize=6.8)
for i, p in enumerate(lig):
    ax3.text(i + w/2, p + 1.5, f"{p:.0f}", ha="center", va="bottom", fontsize=6.8)
for i, p in enumerate(cond):
    ax3.text(i, p + 2.0, f"{p:.0f}", ha="center", va="bottom", fontsize=6.8, color=GRAY)
ax3.set_xticks(x); ax3.set_xticklabels(["low", "middle", "high"], fontsize=7)
ax3.set_ylabel("Complexes correct (%)")
ax3.set_ylim(0, 100)
ax3.set_xlabel("Exposure dose, tertile", fontsize=7)
ax3.text(-0.15, 1.03, "c", transform=ax3.transAxes, fontsize=10, fontweight="bold")

fig.legend(handles=[b1, b2, line], labels=["protein ≤ 2 Å", "ligand ≤ 2 Å",
           "ligand ≤ 2 Å, given protein ≤ 2 Å"], loc="lower center", ncol=3,
           frameon=False, fontsize=6.8, handlelength=1.4, columnspacing=1.6,
           bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=[0, 0.08, 1, 1], pad=0.4)
fig.savefig(OUT / "D4_fig4_dose.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "D4_fig4_dose.pdf", bbox_inches="tight")
plt.close(fig)
print("fig4 ok")
