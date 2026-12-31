# -*- coding: utf-8 -*-
"""Serving-satellite elevation statistics from real Starlink orbits and ITU-R P.618 fade statistics.

Geometry: the 24 h, 10 s Starlink (real TLE) geometry written by make_geometry.py (results/geom_starlink_real.npz,
rows with elevation >= 10 deg at five Iraqi sites).
Two assignment rules above the user-terminal minimum elevation:
  highest  - the satellite with the highest elevation (best case)
  random   - any visible satellite with equal probability (load-balanced assignment)
Weather: total slant-path attenuation (rain, gases, clouds, scintillation) from ITU-R P.618 via itur,
as an exceedance curve A(p) on an elevation grid, for each site and frequency.
Output: results/geometry.json, results/rain_fade.json
"""
import json
import os
import warnings

import numpy as np
import itur

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
GEOM = os.path.join(RES, "geom_starlink_real.npz")
SITES = {"Basrah": (30.5085, 47.7804), "Baghdad": (33.3152, 44.3661), "Rutba": (33.0381, 40.2848),
         "Erbil": (36.1911, 44.0092), "Mosul": (36.3450, 43.1450)}
EL_MIN = 25.0                     # user-terminal minimum elevation
EL_GRID = np.arange(25, 91, 5.0)  # elevation bins for fade curves (bin centres used below)
FREQS = {"Ku_down": 11.7, "Ku_up": 14.25, "Ka_down": 19.7}
P_GRID = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0])  # % of time


def geometry():
    z = np.load(GEOM)
    names = [str(s) for s in z["sites"]]
    site, t, el = z["site"], z["t"], z["el"]
    nt = int(z["nt"])
    out = {"source": GEOM, "nt": nt, "dt_s": float(z["dt"]), "el_min": EL_MIN, "bins": EL_GRID.tolist(), "sites": {}}
    for si, s in enumerate(names):
        m = (site == si) & (el >= EL_MIN)
        best = np.full(nt, -1.0)
        np.maximum.at(best, t[m], el[m])
        cov = float(np.mean(best >= EL_MIN))
        hb = np.histogram(best[best >= EL_MIN], bins=np.r_[EL_GRID, 90.01])[0]
        hr = np.histogram(el[m], bins=np.r_[EL_GRID, 90.01])[0]
        out["sites"][s] = {
            "coverage": cov,
            "highest": {"w": (hb / hb.sum()).tolist(), "median": float(np.median(best[best >= EL_MIN])),
                        "p05": float(np.percentile(best[best >= EL_MIN], 5))},
            "random": {"w": (hr / hr.sum()).tolist(), "median": float(np.median(el[m])),
                       "p05": float(np.percentile(el[m], 5))},
        }
        print(s, cov, out["sites"][s]["highest"]["median"], out["sites"][s]["random"]["median"], flush=True)
    json.dump(out, open(os.path.join(RES, "geometry.json"), "w"), indent=1)


def rain():
    out = {"p_percent": P_GRID.tolist(), "el_centres": (EL_GRID + 2.5).clip(max=89.0).tolist(), "freqs_ghz": FREQS,
           "model": f"itur {itur.__version__}: atmospheric_attenuation_slant_path (ITU-R P.618, P.676, P.840, P.837)",
           "sites": {}}
    for s, (lat, lon) in SITES.items():
        out["sites"][s] = {"R001_mm_h": float(itur.models.itu837.rainfall_rate(lat, lon, 0.01).value)}
        for k, f in FREQS.items():
            tab = []
            for el in out["el_centres"]:
                row = []
                for p in P_GRID:
                    A = itur.atmospheric_attenuation_slant_path(lat, lon, f, el, p, 0.6)  # 0.6 m dish
                    row.append(float(A.value))
                tab.append(row)
            out["sites"][s][k] = tab
            print(s, k, "A(0.01%, 40deg-bin)", round(tab[3][3], 2), flush=True)
    json.dump(out, open(os.path.join(RES, "rain_fade.json"), "w"), indent=1)


if __name__ == "__main__":
    import sys
    if "--rain-only" not in sys.argv:
        geometry()
    rain()
