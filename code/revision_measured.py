# -*- coding: utf-8 -*-
"""Link between the model and published throughput measurements. Output: results/revision_measured.json and figures/fig5_e0.png

 1. Fade that the model needs to lose 17% (rain median in WetLinks, TMA 2024) and 38% (rain median in Oulu, VTC2025-Spring) of the
    clear-sky spectral efficiency, and the fraction of an average year for which the total attenuation exceeds that fade
    (five cities, E0 = 14 dB, highest and random rules).
 2. Efficiency loss when the fade equals the attenuation exceeded for 1%, 0.1% and 0.01% of the year.
 3. Figure: weather loss and serving-rule loss against the assumed link level E0 (from results/revision.json)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import revision_analysis as RA

A = RA.A
E0 = 14.0
FADES = np.arange(0.0, 15.01, 0.05)
out = {"targets_pct": [17.0, 38.0], "sites": {}}
for si, s in enumerate(RA.NAMES):
    sel = RA.select_all(RA.Z, si, RA.MASK, RA.NT, RA.DT)
    orig = A.serving(si, RA.MASK)
    F = RA.fade_obj(s)
    out["sites"][s] = {}
    for rule in ("highest", "random"):
        el, rg = orig[rule]
        clear = E0 - 20 * np.log10(rg / A.H_REF)

        def eta_at(fade):
            ok = (clear - fade)[:, None] >= A.THR[None, :]
            return float(np.where(ok.any(1), A.ETA[np.maximum(ok.sum(1) - 1, 0)], 0.0).mean())

        e0 = eta_at(0.0)
        loss = np.array([100 * (e0 - eta_at(a)) / e0 for a in FADES])
        d = {"eta_clear": e0}
        for tgt in (17.0, 38.0):
            a_need = float(FADES[np.argmax(loss >= tgt)])
            p = float(F.exceed(np.full(el.shape, a_need), el).mean())
            d[f"fade_for_{int(tgt)}pct_db"] = a_need
            d[f"year_fraction_for_{int(tgt)}pct"] = p
        for col, pp in ((RA.P_LIST.index(1.0), "1"), (RA.P_LIST.index(0.1), "0.1"), (RA.P_LIST.index(0.01), "0.01")):
            fade = np.interp(el, RA.R["el_centres"], np.array(RA.R["sites"][s]["Ku_down"])[:, col])
            ok = (clear - fade)[:, None] >= A.THR[None, :]
            eta = float(np.where(ok.any(1), A.ETA[np.maximum(ok.sum(1) - 1, 0)], 0.0).mean())
            d[f"loss_at_p{pp}_pct"] = 100 * (e0 - eta) / e0
            d[f"fade_at_p{pp}_median_db"] = float(np.median(fade))
        out["sites"][s][rule] = d
    print(s, {k: round(v, 4) for k, v in out["sites"][s]["highest"].items()}, flush=True)
json.dump(out, open(os.path.join(RA.RES, "revision_measured.json"), "w"), indent=1)

# ---------------------------------------------------------------- figure 5
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RV = json.load(open(os.path.join(RA.RES, "revision.json")))
S = RV["E0_sweep"]
x = [int(k) for k in S]
FIG = os.path.join(RA.ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
W = 7.5 / 2.54
fig, ax = plt.subplots(figsize=(W, 2.4))
ax.plot(x, [S[k]["geometric_loss_pct"] for k in S], "-o", color="#D55E00", lw=1.2, ms=3, label="random instead of highest satellite")
ax.plot(x, [S[k]["random"]["weather_loss_pct"] for k in S], "-s", color="#009E73", lw=1.2, ms=3, label="weather, random satellite")
ax.plot(x, [max(S[k]["highest"]["weather_loss_pct"], 1e-3) for k in S], "-^", color="#0072B2", lw=1.2, ms=3, label="weather, highest satellite")
ax.set_yscale("log")
ax.set_ylim(8e-4, 100)
ax.set_xlabel("Assumed clear-sky link level $E_0$ (dB)")
ax.set_ylabel("Loss of spectral efficiency (%)")
ax.set_xticks(x)
ax.grid(alpha=0.3, lw=0.4, which="both")
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=1, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0), handlelength=1.8)
fig.tight_layout(rect=(0, 0.17, 1, 1))
fig.savefig(os.path.join(FIG, "fig5_e0.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig5_e0.tif"), dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
print("fig5 done", [round(S[k]["highest"]["weather_loss_pct"], 4) for k in S])
