# -*- coding: utf-8 -*-
"""Uplink availability margins from the full elevation distribution (14.25 GHz) and the new Fig. 1 (serving elevation, five rules)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import revision_analysis as RA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, FIG = RA.RES, os.path.join(RA.ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
out = {}
SEL = {}
for si, s in enumerate(RA.NAMES):
    SEL[s] = RA.select_all(RA.Z, si, RA.MASK, RA.NT, RA.DT)
    orig = RA.A.serving(si, RA.MASK)
    for k in ("highest", "random"):
        SEL[s][k] = (orig[k][0], orig[k][1], SEL[s][k][2])
    Fu = RA.A.Fade(RA.R["sites"][s]["Ku_up"], RA.R["p_percent"], RA.R["el_centres"])
    out[s] = {r: {"up_99.9": RA.margin(Fu, SEL[s][r][0], 1e-3), "up_99.99": RA.margin(Fu, SEL[s][r][0], 1e-4)}
              for r in ("highest", "longestvis", "random", "lowest")}
    print(s, {r: round(out[s][r]["up_99.99"], 2) for r in out[s]}, flush=True)
json.dump(out, open(os.path.join(RES, "revision_uplink.json"), "w"), indent=1)

# Fig. 1: cumulative distribution of the serving elevation in Baghdad for the five rules
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
W = 7.5 / 2.54
fig, ax = plt.subplots(figsize=(W, 2.5))
lab = {"highest": "highest elevation", "maxsnr": "maximum margin (shortest range)", "longestvis": "longest visibility",
       "random": "random visible", "lowest": "lowest elevation"}
col = {"highest": "#0072B2", "maxsnr": "#56B4E9", "longestvis": "#009E73", "random": "#D55E00", "lowest": "#CC79A7"}
for r in ("lowest", "random", "longestvis", "maxsnr", "highest"):
    el = np.sort(SEL["Baghdad"][r][0])
    ax.plot(el, 100 * np.arange(1, len(el) + 1) / len(el), color=col[r], lw=1.3, label=lab[r])
ax.set_xlabel("Elevation of the serving satellite (deg)")
ax.set_ylabel("Share of time below (%)")
ax.set_xlim(25, 90)
ax.set_ylim(0, 100)
ax.grid(alpha=0.3, lw=0.4)
h, l = ax.get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02), columnspacing=0.8, handlelength=1.6)
fig.tight_layout(rect=(0, 0.16, 1, 1))
fig.savefig(os.path.join(FIG, "fig1_elevation.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig1_elevation.tif"), dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
print("fig1 done")
