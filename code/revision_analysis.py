# -*- coding: utf-8 -*-
"""Sensitivity analyses (serving rules, margins, joint weather, link level, seven days). Output: results/revision.json

 A  selection rules: highest elevation, maximum link margin (shortest range), random, lowest elevation (true worst case),
    and a handover-limited "longest visibility" rule -> elevation, range, spectral efficiency, handovers per hour
 B  annual availability margins derived from the full elevation-dependent outage distribution (replaces Table 3 logic)
 C  joint rain + dust storm sensitivity and dust/storm-parameter sensitivity (visibility, frequency scaling, occurrence, duration, humidity)
 D  link level E0 sweep and alternative (Shannon-gap) spectral-efficiency mapping instead of the DVB-S2 ladder
 E  representativeness of the one-day geometry (seven days from the same TLE epoch, run extend_geometry.py first)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A  # noqa: E402

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
R = json.load(open(os.path.join(RES, "rain_fade.json")))
Z = np.load(A.GEOM)
NAMES = [str(s) for s in Z["sites"]]
NT, DT = int(Z["nt"]), float(Z["dt"])
MASK = 25.0
E0 = 14.0
RULES = ("highest", "maxsnr", "random", "lowest", "longestvis")
P_LIST = [float(p) for p in R["p_percent"]]


def fade_obj(site):
    return A.Fade(R["sites"][site]["Ku_down"], R["p_percent"], R["el_centres"])


def select_all(z, si, mask, nt, dt):
    """Return {rule: (el, rng, handovers_per_hour)} for site index si."""
    m = (z["site"] == si) & (z["el"] >= mask)
    t, sat, el, rg = z["t"][m], z["sat"][m], z["el"][m], z["rng"][m]
    o = np.argsort(t, kind="stable")
    t, sat, el, rg = t[o], sat[o], el[o], rg[o]
    starts = np.r_[0, np.nonzero(np.diff(t))[0] + 1]
    counts = np.diff(np.r_[starts, len(t)])
    assert len(starts) == nt, (len(starts), nt)
    by_el = np.lexsort((el, t))
    by_rg = np.lexsort((rg, t))
    hrs = nt * dt / 3600.0
    out = {}

    def pack(idx):
        ch = int(np.sum(sat[idx][1:] != sat[idx][:-1]))
        return el[idx], rg[idx], ch / hrs

    out["highest"] = pack(by_el[starts + counts - 1])
    out["lowest"] = pack(by_el[starts])
    out["maxsnr"] = pack(by_rg[starts])
    u = np.random.default_rng(0).random(nt)
    out["random"] = pack(starts + np.floor(u * counts).astype(int))
    # longest visibility: keep the serving satellite while visible; on loss take the one that stays visible longest
    oo = np.lexsort((t, sat))
    s2, t2 = sat[oo], t[oo]
    newrun = np.r_[True, (s2[1:] != s2[:-1]) | (t2[1:] - t2[:-1] != 1)]
    rid = np.cumsum(newrun) - 1
    endt = np.maximum.reduceat(t2, np.nonzero(newrun)[0])
    rem = np.empty(len(t), float)
    rem[oo] = endt[rid] - t2
    sel = np.empty(nt, int)
    cur = -1
    for k in range(nt):
        s, c = starts[k], counts[k]
        if cur >= 0:
            w = np.nonzero(sat[s:s + c] == cur)[0]
            if len(w):
                sel[k] = s + w[0]
                continue
        j = int(np.argmax(rem[s:s + c] * 1000.0 + el[s:s + c] / 100.0))
        sel[k] = s + j
        cur = sat[sel[k]]
    out["longestvis"] = pack(sel)
    return out


def link(el, rg, F, e0, thr=None, eta=None, extra_fade=None):
    """Mean spectral efficiency, outage and median clear-sky Es/N0. F=None -> clear sky. extra_fade: deterministic dB added."""
    thr = A.THR if thr is None else thr
    eta = A.ETA if eta is None else eta
    clear = e0 - 20 * np.log10(rg / A.H_REF)
    if extra_fade is not None:
        clear = clear - extra_fade
    mean = np.zeros_like(clear)
    prev = 0.0
    for k in range(len(thr)):
        if F is None:
            p_ok = (clear >= thr[k]).astype(float)
        else:
            p_ok = 1 - F.exceed(clear - thr[k], el)
        mean += (eta[k] - prev) * p_ok
        prev = eta[k]
    out = float(np.mean((clear < thr[0]).astype(float) if F is None else F.exceed(clear - thr[0], el)))
    return float(np.mean(mean)), out, float(np.median(clear))


def margin(F, el, p_target):
    lo, hi = 0.0, 30.0
    for _ in range(32):
        mid = (lo + hi) / 2
        if F.exceed(np.full(el.shape, mid), el).mean() > p_target:
            lo = mid
        else:
            hi = mid
    return hi


def margin_const(F, el0, p_target):
    lo, hi = 0.0, 30.0
    for _ in range(32):
        mid = (lo + hi) / 2
        if F.exceed(np.array([mid]), np.array([el0]))[0] > p_target:
            lo = mid
        else:
            hi = mid
    return hi


def shannon_ladder(gap_db, cap=float(A.ETA[-1])):
    g = np.arange(-3.0, 19.0001, 0.1)
    return g, np.minimum(cap, np.log2(1 + 10 ** ((g - gap_db) / 10)))


def storm_case(sel, F, site, e0, model, vis, q, eps=None, r_um=None, H=A.H_LAYER, fexp=0.0, p_joint=50.0, rule="highest"):
    """Mean efficiency during a storm (dust fade + atmospheric fade exceeded for p_joint % of the year) and annual mean."""
    el, rg, _ = sel[rule]
    if model == "empirical":
        a = A.EMP[0] * A.EMP[1] / vis * (A.F_DOWN / 14.0) ** fexp
    else:
        a = A.a_dust_specific(A.F_DOWN, vis, eps or A.DUST[model]["eps"], r_um or A.DUST[model]["r_um"])
    ad = a * A.l_eff(el, H)
    col = P_LIST.index(p_joint)
    base = np.interp(el, R["el_centres"], np.array(R["sites"][site]["Ku_down"])[:, col])
    tot = base + ad
    ok = (e0 - 20 * np.log10(rg / A.H_REF) - tot)[:, None] >= A.THR[None, :]
    eta_s = np.where(ok.any(1), A.ETA[np.maximum(ok.sum(1) - 1, 0)], 0.0)
    return float(eta_s.mean()), float(np.median(ad)), float((~ok[:, 0]).mean())


def main():
    out = {"params": {"mask_deg": MASK, "E0_db": E0, "rules": RULES, "dt_s": DT, "nt": NT, "h_ref_km": A.H_REF,
                      "p_grid_percent": P_LIST}, "sites": {}}
    SEL = {}
    for si, s in enumerate(NAMES):
        SEL[s] = select_all(Z, si, MASK, NT, DT)
        # use the original highest / random draws of the paper for the headline numbers
        orig = A.serving(si, MASK)
        for k in ("highest", "random"):
            SEL[s][k] = (orig[k][0], orig[k][1], SEL[s][k][2])
        print(s, {r: round(float(np.median(SEL[s][r][0])), 1) for r in RULES}, flush=True)

    # ---------------- A: selection rules
    for s in NAMES:
        F = fade_obj(s)
        d = out["sites"].setdefault(s, {})
        d["rules"] = {}
        for r in RULES:
            el, rg, ho = SEL[s][r]
            ec, _, clr = link(el, rg, None, E0)
            er, orr, _ = link(el, rg, F, E0)
            d["rules"][r] = {"el_median": float(np.median(el)), "el_p05": float(np.percentile(el, 5)),
                             "range_median_km": float(np.median(rg)), "range_p95_km": float(np.percentile(rg, 95)),
                             "handovers_per_h": ho, "eta_clear": ec, "eta_rain": er, "outage": orr, "clear_esn0_median": clr}
    # ---------------- B: availability margins (full elevation distribution vs median elevation)
    for s in NAMES:
        F = fade_obj(s)
        d = out["sites"][s]
        d["margins"] = {}
        for r in ("highest", "random", "lowest", "longestvis"):
            el = SEL[s][r][0]
            d["margins"][r] = {"full_99.9": margin(F, el, 1e-3), "full_99.99": margin(F, el, 1e-4),
                               "median_el_99.9": margin_const(F, float(np.median(el)), 1e-3),
                               "median_el_99.99": margin_const(F, float(np.median(el)), 1e-4)}
        print("margins", s, {r: round(d["margins"][r]["full_99.99"], 2) for r in d["margins"]}, flush=True)

    # ---------------- C: joint rain + dust and storm sensitivity (E0 = 14 dB, five-city means, highest and random rules)
    cases = []

    def add_case(name, model, vis, rule="highest", **kw):
        vals = []
        for s in NAMES:
            q = A.STORM_DAYS[s] * kw.get("dur", A.STORM_H) / 8760.0 * kw.get("qmult", 1.0)
            F = fade_obj(s)
            el, rg, _ = SEL[s][rule]
            eta_r, _, _ = link(el, rg, F, E0)
            eta_c, _, _ = link(el, rg, None, E0)
            eta_s, fade_med, outg = storm_case(SEL[s], F, s, E0, model, vis, q, eps=kw.get("eps"), r_um=kw.get("r"),
                                               H=kw.get("H", A.H_LAYER), fexp=kw.get("fexp", 0.0), p_joint=kw.get("pj", 50.0),
                                               rule=rule)
            ann = (1 - q) * eta_r + q * eta_s
            vals.append((eta_c, eta_r, eta_s, ann, fade_med, outg, q))
        v = np.mean(vals, axis=0)
        cases.append({"case": name, "model": model, "visibility_km": vis, "rule": rule, "eta_clear": v[0], "eta_rain": v[1],
                      "eta_storm": v[2], "eta_annual": v[3], "annual_loss_vs_clear_pct": 100 * (v[0] - v[3]) / v[0],
                      "storm_fade_median_db": v[4], "storm_outage": v[5], "storm_fraction": v[6]})

    for rule in ("highest", "random"):
        add_case("empirical, V=0.2 km (baseline)", "empirical", 0.2, rule)
        add_case("empirical, V=0.05 km", "empirical", 0.05, rule)
        add_case("empirical, V=0.05 km, f-scaling ~f", "empirical", 0.05, rule, fexp=1.0)
        add_case("empirical, V=0.05 km, f-scaling ~f^2", "empirical", 0.05, rule, fexp=2.0)
        add_case("empirical, V=0.05 km, + rain 1%", "empirical", 0.05, rule, pj=1.0)
        add_case("empirical, V=0.05 km, + rain 0.1%", "empirical", 0.05, rule, pj=0.1)
        add_case("empirical, V=0.05 km, + rain 0.01%", "empirical", 0.05, rule, pj=0.01)
        add_case("empirical, V=0.2 km, storm days x4", "empirical", 0.2, rule, qmult=4.0)
        add_case("empirical, V=0.2 km, duration 2 h", "empirical", 0.2, rule, dur=2.0)
        add_case("empirical, V=0.2 km, duration 11 h", "empirical", 0.2, rule, dur=11.0)
        add_case("Rayleigh moist, V=0.05 km", "moist", 0.05, rule)
        add_case("Rayleigh wet (eps_i=2.6), r=50 um, H=3 km, V=0.05 km", "moist", 0.05, rule, eps=(5.23, 2.6), r=50.0, H=3.0)
        add_case("Rayleigh wet extreme + rain 0.1%", "moist", 0.05, rule, eps=(5.23, 2.6), r=50.0, H=3.0, pj=0.1)
    out["storm_cases"] = cases

    # ---------------- D: E0 sweep and alternative mapping
    sweep = {}
    for e0 in (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0):
        row = {}
        for r in ("highest", "random"):
            vals = []
            for s in NAMES:
                F = fade_obj(s)
                el, rg, _ = SEL[s][r]
                ec, _, _ = link(el, rg, None, e0)
                er, orr, _ = link(el, rg, F, e0)
                vals.append((ec, er, orr))
            v = np.mean(vals, axis=0)
            row[r] = {"eta_clear": v[0], "eta_rain": v[1], "outage": v[2], "weather_loss_pct": 100 * (v[0] - v[1]) / v[0]}
        row["geometric_loss_pct"] = 100 * (row["highest"]["eta_clear"] - row["random"]["eta_clear"]) / row["highest"]["eta_clear"]
        sweep[str(int(e0))] = row
    out["E0_sweep"] = sweep
    alt = {}
    for name, gap in (("DVB-S2 ladder", None), ("Shannon gap 1 dB", 1.0), ("Shannon gap 2 dB", 2.0)):
        thr, eta = (A.THR, A.ETA) if gap is None else shannon_ladder(gap)
        row = {}
        for r in ("highest", "random"):
            vals = []
            for s in NAMES:
                F = fade_obj(s)
                el, rg, _ = SEL[s][r]
                ec, _, _ = link(el, rg, None, E0, thr, eta)
                er, orr, _ = link(el, rg, F, E0, thr, eta)
                vals.append((ec, er, orr))
            v = np.mean(vals, axis=0)
            row[r] = {"eta_clear": v[0], "eta_rain": v[1], "outage": v[2], "weather_loss_pct": 100 * (v[0] - v[1]) / v[0]}
        row["geometric_loss_pct"] = 100 * (row["highest"]["eta_clear"] - row["random"]["eta_clear"]) / row["highest"]["eta_clear"]
        alt[name] = row
    out["alt_mapping"] = alt

    # ---------------- E: seven-day representativeness
    days = sorted(glob.glob(os.path.join(RES, "ext", "geom_day*.npz")))
    ext = {"days": len(days), "per_day": []}
    for f in days:
        zd = np.load(f)
        nt, dt = int(zd["nt"]), float(zd["dt"])
        vals = {r: [] for r in ("highest", "random")}
        for si, s in enumerate(NAMES):
            sel = select_all(zd, si, MASK, nt, dt)
            F = fade_obj(s)
            for r in ("highest", "random"):
                el, rg, _ = sel[r]
                ec, _, _ = link(el, rg, None, E0)
                er, _, _ = link(el, rg, F, E0)
                vals[r].append((float(np.median(el)), float(np.median(rg)), ec, er))
        row = {r: dict(zip(("el_median", "range_median_km", "eta_clear", "eta_rain"), np.mean(vals[r], axis=0).tolist())) for r in vals}
        row["geometric_loss_pct"] = 100 * (row["highest"]["eta_clear"] - row["random"]["eta_clear"]) / row["highest"]["eta_clear"]
        row["weather_loss_pct"] = 100 * (row["highest"]["eta_clear"] - row["highest"]["eta_rain"]) / row["highest"]["eta_clear"]
        ext["per_day"].append(row)
        print("day", f[-8:-4], round(row["geometric_loss_pct"], 2), round(row["weather_loss_pct"], 3), flush=True)
    out["multiday"] = ext
    json.dump(out, open(os.path.join(RES, "revision.json"), "w"), indent=1)
    print("saved revision.json")


if __name__ == "__main__":
    main()
