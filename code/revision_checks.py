# -*- coding: utf-8 -*-
"""Checks behind two statements of the revised text. Output: results/revision_checks.json
 1. At the 99.9% and 99.99% margins of Table 4 the exceedance probability of every time step is >= 0.001% (no extrapolation).
 2. Clear-sky Es/N0 of the highest satellite at E0 = 8 dB relative to the nearest DVB-S2 threshold (explains the 2.19% weather loss)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import revision_analysis as RA
A = RA.A
out = {"min_step_exceedance": {}, "e0_8": {}}
for si, s in enumerate(RA.NAMES):
    sel = RA.select_all(RA.Z, si, RA.MASK, RA.NT, RA.DT)
    for nm, tab in (("down", "Ku_down"), ("up", "Ku_up")):
        F = A.Fade(RA.R["sites"][s][tab], RA.R["p_percent"], RA.R["el_centres"])
        for rule in ("highest", "longestvis", "random", "lowest"):
            el = sel[rule][0]
            for tgt in (1e-3, 1e-4):
                M = RA.margin(F, el, tgt)
                e = F.exceed(np.full(el.shape, M), el)
                out["min_step_exceedance"][f"{s}|{nm}|{rule}|{tgt}"] = float(e.min())
    el, rg, _ = sel["highest"]
    clear = 8.0 - 20 * np.log10(rg / A.H_REF)
    k = np.searchsorted(A.THR, clear, side="right") - 1
    out["e0_8"][s] = {"median_clear_db": float(np.median(clear)), "median_margin_to_mode_db": float(np.median(clear - A.THR[k])),
                      "median_floor_db": float(np.median(np.interp(el, RA.R["el_centres"], np.array(RA.R["sites"][s]["Ku_down"])[:, -1])))}
    print(s, out["e0_8"][s], flush=True)
out["min_all"] = min(out["min_step_exceedance"].values())
print("min exceedance", out["min_all"])
json.dump(out, open(os.path.join(RA.RES, "revision_checks.json"), "w"), indent=1)
