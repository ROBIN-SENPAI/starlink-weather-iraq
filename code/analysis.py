# -*- coding: utf-8 -*-
"""Availability and DVB-S2 spectral efficiency of the Starlink Ku-band user downlink over Iraq under rain
and dust storms, using the serving-satellite geometry of real orbits.

Inputs: geometry (real Starlink TLEs, 24 h, 10 s), results/rain_fade.json (ITU-R P.618 via itur),
dust model, Iraq climatology and DVB-S2 MODCODs as defined below. Output: results/summary.json
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
GEOM = os.path.join(RES, "geom_starlink_real.npz")
C = 0.299792458  # m*GHz

# ---- DVB-S2 MODCODs, ETSI EN 302 307-1 Table 13 (ideal Es/N0 in dB, spectral efficiency in bit/symbol)
MODCOD = [("QPSK 1/4", -2.35, 0.490243), ("QPSK 1/3", -1.24, 0.656448), ("QPSK 1/2", 1.00, 0.988858),
          ("QPSK 2/3", 3.10, 1.322253), ("QPSK 3/4", 4.03, 1.487473), ("QPSK 5/6", 5.18, 1.654663),
          ("8PSK 3/5", 5.50, 1.779991), ("8PSK 2/3", 6.62, 1.980636), ("8PSK 3/4", 7.91, 2.228124),
          ("16APSK 2/3", 8.97, 2.637201), ("16APSK 3/4", 10.21, 2.966728), ("16APSK 5/6", 11.61, 3.300184),
          ("32APSK 3/4", 12.73, 3.703295), ("32APSK 5/6", 14.28, 4.119540), ("32APSK 9/10", 16.05, 4.453027)]
THR = np.array([m[1] for m in MODCOD])
ETA = np.array([m[2] for m in MODCOD])

F_DOWN = 11.7            # GHz, Starlink user downlink centre (10.7-12.7 GHz)
H_REF = 550.0            # km, slant range at which the clear-sky Es/N0 is specified (nominal shell altitude)
E0_LIST = (10.0, 14.0, 18.0)
E0_BASE = 14.0
MASKS = (25.0, 35.0)     # filed and estimated operational minimum elevation (Pachler 2021)

# ---- dust: Chu-Goldhirsh monodisperse Rayleigh model, A [dB/km] = 566.7 r / (V lambda) eps''/((eps'+2)^2+eps''^2)
DUST = {"dry": {"eps": (5.23, 0.26), "r_um": 15.0}, "moist": {"eps": (5.23, 1.30), "r_um": 15.0}}  # moist: assumed 5x loss factor
R_RANGE_UM = (10.0, 50.0)
H_LAYER, H0 = 1.0, 0.01  # km: dust-layer top and reference height of visibility
H_RANGE = (0.5, 2.0)
EMP = (6.31, 0.08366)    # measured dB/km at 14 GHz and visibility (km), Eltahir et al. 2024 (upper bound)
VIS = (1.0, 0.2, 0.05, 0.01)  # km: WMO dust-storm limit, severe-storm limit, and extremes
# ---- Iraq climatology (Attiya & Jones 2020): dust-storm days per year; Erbil -> Mosul proxy. Duration 6 h (Khidher 2024)
STORM_DAYS = {"Basrah": 2.3, "Baghdad": 3.1, "Rutba": 1.7, "Erbil": 0.6, "Mosul": 0.6}
STORM_H = 6.0


def a_dust_specific(f_ghz, vis_km, eps, r_um):
    lam = C / f_ghz
    e1, e2 = eps
    return 566.7 * r_um * 1e-6 / (vis_km * lam) * e2 / ((e1 + 2) ** 2 + e2 ** 2)


def l_eff(el_deg, H=H_LAYER, h0=H0):
    vert = h0 + h0 ** 0.26 * (H ** 0.74 - h0 ** 0.74) / 0.74
    return vert / np.sin(np.radians(el_deg))


def dust_fade(model, vis_km, el, f=F_DOWN, H=H_LAYER, r_um=None):
    if model == "empirical":
        a = EMP[0] * EMP[1] / vis_km  # 1/V scaling anchored at the measured point
    else:
        p = DUST[model]
        a = a_dust_specific(f, vis_km, p["eps"], r_um or p["r_um"])
    return a * l_eff(el, H)


class Fade:
    """P(A > a) at elevation el from the ITU-R exceedance table (log-log interpolation)."""

    def __init__(self, table, p, el_centres):
        self.T = np.array(table)  # [n_el, n_p]
        self.p = np.array(p) / 100.0
        self.el = np.array(el_centres)

    def _curve(self, e):
        i = int(np.clip(np.searchsorted(self.el, e) - 1, 0, len(self.el) - 2))
        w = float(np.clip((e - self.el[i]) / (self.el[i + 1] - self.el[i]), 0, 1))
        return (1 - w) * self.T[i] + w * self.T[i + 1]   # A at each p (decreasing in p)

    def exceed(self, a, el):
        """Vectorized; elevations are rounded to 1 deg and each group is interpolated at once."""
        a = np.atleast_1d(np.asarray(a, float))
        el = np.broadcast_to(np.asarray(el, float), a.shape)
        out = np.empty_like(a)
        lp = np.log10(self.p)
        er = np.round(el)
        for e in np.unique(er):
            m = er == e
            A = self._curve(e)
            la = np.log10(np.maximum(A, 1e-6))
            x = np.log10(np.maximum(a[m], 1e-6))
            r = 10 ** np.interp(x, la[::-1], lp[::-1])
            s = (lp[1] - lp[0]) / (la[1] - la[0])
            hi = a[m] >= A[0]                     # beyond the 0.001 % point: log-log extrapolation
            r[hi] = 10 ** (lp[0] + s * (x[hi] - la[0]))
            r[a[m] <= A[-1]] = 1.0                # at or below the median attenuation: always exceeded (floor)
            out[m] = r
        return out


def serving(site_idx, mask, rng_seed=0):
    z = np.load(GEOM)
    m = (z["site"] == site_idx) & (z["el"] >= mask)
    t, el, rg = z["t"][m], z["el"][m], z["rng"][m]
    o = np.lexsort((-el, t))
    t, el, rg = t[o], el[o], rg[o]
    starts = np.r_[0, np.nonzero(np.diff(t))[0] + 1]
    counts = np.diff(np.r_[starts, len(t)])
    hi = (el[starts], rg[starts])
    u = np.random.default_rng(rng_seed).random(len(starts))
    ri = starts + np.floor(u * counts).astype(int)
    return {"highest": hi, "random": (el[ri], rg[ri])}


def link_stats(el, rg, fade_fn, e0):
    """Mean spectral efficiency and outage over time; fade_fn(a, el) -> P(A > a)."""
    clear = e0 - 20 * np.log10(rg / H_REF)
    eta_mean = np.zeros_like(clear)
    prev = 0.0
    for k in range(len(THR)):
        p_ok = 1 - fade_fn(clear - THR[k], el)
        eta_mean += (ETA[k] - prev) * p_ok
        prev = ETA[k]
    outage = fade_fn(clear - THR[0], el)
    return float(np.mean(eta_mean)), float(np.mean(outage)), float(np.median(clear))


def main():
    R = json.load(open(os.path.join(RES, "rain_fade.json")))
    G = np.load(GEOM)
    names = [str(s) for s in G["sites"]]
    out = {"params": {"f_down_ghz": F_DOWN, "h_ref_km": H_REF, "E0_db": E0_LIST, "E0_base": E0_BASE, "masks": MASKS,
                      "dust": DUST, "r_range_um": R_RANGE_UM, "H_layer_km": H_LAYER, "h0_km": H0, "H_range": H_RANGE,
                      "empirical_anchor": EMP, "visibility_km": VIS, "storm_days": STORM_DAYS, "storm_hours": STORM_H,
                      "modcod": MODCOD},
           "dust_specific": {}, "sites": {}}
    # specific dust attenuation table (dB/km) at 11.7 and 14.25 GHz
    for f in (11.7, 14.25):
        out["dust_specific"][str(f)] = {
            str(v): {"dry": a_dust_specific(f, v, DUST["dry"]["eps"], 15), "moist": a_dust_specific(f, v, DUST["moist"]["eps"], 15),
                     "moist_r50": a_dust_specific(f, v, DUST["moist"]["eps"], 50), "empirical": EMP[0] * EMP[1] / v}
            for v in VIS}
    for si, s in enumerate(names):
        F = Fade(R["sites"][s]["Ku_down"], R["p_percent"], R["el_centres"])
        q = STORM_DAYS[s] * STORM_H / 8760.0
        S = out["sites"][s] = {"R001": R["sites"][s]["R001_mm_h"], "storm_fraction": q, "masks": {}}
        for mask in MASKS:
            srv = serving(si, mask)
            M = S["masks"][str(int(mask))] = {}
            for pol, (el, rg) in srv.items():
                P = M[pol] = {"el_median": float(np.median(el)), "range_median_km": float(np.median(rg)), "E0": {}}
                for e0 in E0_LIST:
                    eta_r, out_r, clr = link_stats(el, rg, F.exceed, e0)
                    eta_clear, _, _ = link_stats(el, rg, lambda a, e: (a < 0).astype(float), e0)
                    D = {"clear_esn0_median": clr, "eta_clear": eta_clear, "eta_rain": eta_r, "outage_rain": out_r,
                         "storm": {}}
                    floor = np.array(R["sites"][s]["Ku_down"])[:, -1]  # median (50 %) attenuation per elevation
                    for model in ("dry", "moist", "empirical"):
                        for v in VIS:
                            ad = dust_fade(model, v, el)
                            base = np.interp(el, R["el_centres"], floor)
                            tot = base + ad
                            ok = (e0 - 20 * np.log10(rg / H_REF) - tot)[:, None] >= THR[None, :]
                            eta_s = np.where(ok.any(1), ETA[np.maximum(ok.sum(1) - 1, 0)], 0.0)
                            D["storm"][f"{model}_{v}"] = {"eta": float(eta_s.mean()), "outage": float((~ok[:, 0]).mean()),
                                                         "fade_median_db": float(np.median(ad))}
                    # annual mix: storms (worst WMO storm class, 0.2 km) replace weather during the storm fraction
                    for model in ("dry", "moist", "empirical"):
                        st = D["storm"][f"{model}_0.2"]
                        D[f"annual_{model}"] = {"eta": (1 - q) * eta_r + q * st["eta"],
                                                "outage": (1 - q) * out_r + q * st["outage"]}
                    P["E0"][str(int(e0))] = D
            print(s, mask, {p: round(M[p]["E0"]["14"]["eta_rain"], 3) for p in M}, flush=True)
        # sensitivity of the slant dust fade to particle radius and layer height (moist, V=0.05 km, el=35 deg)
        S["dust_sensitivity_35deg"] = {
            "r10": float(dust_fade("moist", 0.05, 35.0, r_um=10)), "r50": float(dust_fade("moist", 0.05, 35.0, r_um=50)),
            "H0.5": float(dust_fade("moist", 0.05, 35.0, H=0.5)), "H2": float(dust_fade("moist", 0.05, 35.0, H=2.0))}
    json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
