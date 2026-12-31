# -*- coding: utf-8 -*-
"""Geometry of real (TLE/SGP4) and idealized (Walker) LEO constellations above Iraqi sites.

Writes results/geom_<constellation>_<model>.npz with one row per (time step, satellite) whose elevation
is >= EL_MIN at any site: site index, time index, satellite index, elevation (deg), slant range (km),
range rate (km/s). Link budget, Doppler and handover are computed later from these rows.

    used through make_geometry.py and extend_geometry.py
"""
import json
import os
import sys
import time

import numpy as np
from sgp4.api import SatrecArray, Satrec, jday
from sgp4.propagation import gstime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

T0 = (2026, 10, 25, 0, 0, 0.0)  # UTC start of the 24 h window (TLEs downloaded 2026-10-25)
HOURS, DT = 24, 10.0            # window and step (s)
EL_MIN = 10.0                   # lowest elevation mask studied (deg)
MU, RE = 398600.4418, 6378.137  # km^3/s^2, km (WGS-84 equatorial radius)
F_WGS = 1 / 298.257223563
OMEGA_E = 7.2921150e-5          # rad/s

# City-centre coordinates (deg N, deg E, m). Rutba represents the sparsely populated western desert.
SITES = {
    "Basrah": (30.5085, 47.7804, 5.0),
    "Baghdad": (33.3152, 44.3661, 34.0),
    "Rutba": (33.0381, 40.2848, 615.0),
    "Erbil": (36.1911, 44.0092, 420.0),
    "Mosul": (36.3450, 43.1450, 223.0),
}


def load_tle(name):
    lines = [l.rstrip() for l in open(os.path.join(DATA, f"{name}.tle"), encoding="ascii") if l.strip()]
    sats = []
    for i in range(0, len(lines) - 2, 3):
        nm, l1, l2 = lines[i].strip(), lines[i + 1], lines[i + 2]
        if not (l1.startswith("1 ") and l2.startswith("2 ")):
            continue
        sats.append((nm, Satrec.twoline2rv(l1, l2)))
    return sats


def tle_filter(sats, jd0):
    """Keep operational-looking satellites: recent epoch, near-circular, 300-1500 km mean altitude."""
    keep, info = [], {"raw": len(sats)}
    drop = {"old_epoch": 0, "eccentric": 0, "altitude": 0}
    for nm, s in sats:
        age = jd0 - (s.jdsatepoch + s.jdsatepochF)
        n = s.no_kozai / 60.0  # rad/s
        a = (MU / n ** 2) ** (1 / 3)
        h = a - RE
        if age > 7 or age < -2:
            drop["old_epoch"] += 1
        elif s.ecco > 0.01:
            drop["eccentric"] += 1
        elif not 300 <= h <= 1500:
            drop["altitude"] += 1
        else:
            keep.append((nm, s, h, np.degrees(s.inclo), np.degrees(s.nodeo)))
    info.update(drop)
    info["kept"] = len(keep)
    return keep, info


def site_ecef(lat, lon, alt_m):
    lat, lon = np.radians(lat), np.radians(lon)
    e2 = F_WGS * (2 - F_WGS)
    N = RE / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    h = alt_m / 1000
    r = np.array([(N + h) * np.cos(lat) * np.cos(lon), (N + h) * np.cos(lat) * np.sin(lon),
                  (N * (1 - e2) + h) * np.sin(lat)])
    enu = np.array([[-np.sin(lon), np.cos(lon), 0],
                    [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
                    [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]])
    return r, enu


def teme_to_ecef(r, v, gmst):
    """Rotate TEME (or ECI) position/velocity to Earth-fixed axes (polar motion neglected).
    r, v: (nsat, nt, 3); gmst: (nt,)"""
    c, s = np.cos(gmst)[None, :], np.sin(gmst)[None, :]
    x = c * r[..., 0] + s * r[..., 1]
    y = -s * r[..., 0] + c * r[..., 1]
    vx = c * v[..., 0] + s * v[..., 1] + OMEGA_E * y
    vy = -s * v[..., 0] + c * v[..., 1] - OMEGA_E * x
    return np.stack([x, y, r[..., 2]], -1), np.stack([vx, vy, v[..., 2]], -1)


def walker(n_total, planes, inc_deg, h_km, phasing=1, raan_span=360.0, seed_raan=0.0):
    """Circular Keplerian Walker constellation; returns function (t_s array) -> r, v in inertial axes."""
    per = n_total // planes
    a = RE + h_km
    n = np.sqrt(MU / a ** 3)
    inc = np.radians(inc_deg)
    raan = np.radians(seed_raan + np.arange(planes) * raan_span / planes)
    P, S = np.meshgrid(np.arange(planes), np.arange(per), indexing="ij")
    u0 = 2 * np.pi * (S / per + phasing * P / n_total)
    O = raan[P].ravel()
    u0 = u0.ravel()

    def prop(t):
        u = u0[:, None] + n * t[None, :]
        cu, su = np.cos(u), np.sin(u)
        cO, sO = np.cos(O)[:, None], np.sin(O)[:, None]
        ci, si = np.cos(inc), np.sin(inc)
        r = a * np.stack([cO * cu - sO * su * ci, sO * cu + cO * su * ci, su * si * np.ones_like(cO)], -1)
        v = a * n * np.stack([-cO * su - sO * cu * ci, -sO * su + cO * cu * ci, cu * si * np.ones_like(cO)], -1)
        return r, v
    return prop, per * planes


def geometry(prop_fn, nsat, label, chunk=180):
    jd0, fr0 = jday(*T0)
    nt = int(HOURS * 3600 / DT)
    tsec = np.arange(nt) * DT
    jd_all = jd0 + (fr0 + tsec / 86400.0)
    gmst_all = np.array([gstime(j) for j in jd_all])
    sites = [site_ecef(*SITES[k]) for k in SITES]
    out = {k: [] for k in ("site", "t", "sat", "el", "rng", "rr")}
    t_start = time.time()
    for c0 in range(0, nt, chunk):
        idx = np.arange(c0, min(nt, c0 + chunk))
        r, v = prop_fn(idx, tsec[idx])
        re, ve = teme_to_ecef(r, v, gmst_all[idx])
        for si, (rs, enu) in enumerate(sites):
            rho = re - rs[None, None, :]
            rng = np.linalg.norm(rho, axis=-1)
            up = rho @ enu[2]
            el = np.degrees(np.arcsin(np.clip(up / rng, -1, 1)))
            m = el >= EL_MIN
            if not m.any():
                continue
            ss, tt = np.nonzero(m)
            rr = np.einsum("ijk,ijk->ij", rho, ve)[m] / rng[m]
            out["site"].append(np.full(len(ss), si, np.int8))
            out["t"].append((idx[tt]).astype(np.int32))
            out["sat"].append(ss.astype(np.int32))
            out["el"].append(el[m].astype(np.float32))
            out["rng"].append(rng[m].astype(np.float32))
            out["rr"].append(rr.astype(np.float32))
    res = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(os.path.join(RES, f"geom_{label}.npz"), **res, nsat=nsat, dt=DT, nt=nt,
                        sites=np.array(list(SITES)))
    print(f"{label}: nsat={nsat} rows={len(res['t'])} in {time.time() - t_start:.0f}s", flush=True)


def real_prop(keep):
    arr = SatrecArray([s for _, s, *_ in keep])
    jd0, fr0 = jday(*T0)

    def prop(idx, tsec):
        jd = np.full(len(tsec), jd0)
        fr = fr0 + tsec / 86400.0
        e, r, v = arr.sgp4(jd, fr)
        bad = e != 0
        r[bad] = np.nan
        v[bad] = np.nan
        return r, v
    return prop


def plane_count(raan_deg, tol=2.0):
    """Number of orbital planes: clusters of RAAN separated by more than tol degrees."""
    x = np.sort(np.mod(raan_deg, 360))
    gaps = np.diff(np.r_[x, x[0] + 360])
    return int(np.sum(gaps > tol))


def main():
    jd0, fr0 = jday(*T0)
    meta = {"t0_utc": "2026-10-25T00:00:00Z", "hours": HOURS, "dt_s": DT, "el_min_deg": EL_MIN, "sites": SITES}
    for name in ("starlink", "oneweb"):
        keep, info = tle_filter(load_tle(name), jd0 + fr0)
        h = np.array([k[2] for k in keep])
        inc = np.array([k[3] for k in keep])
        raan = np.array([k[4] for k in keep])
        shells = {}
        for hh, ii in zip(np.round(h / 10) * 10, np.round(inc)):
            shells[f"{int(ii)}deg_{int(hh)}km"] = shells.get(f"{int(ii)}deg_{int(hh)}km", 0) + 1
        top = dict(sorted(shells.items(), key=lambda kv: -kv[1])[:8])
        planes = plane_count(raan)
        med_h, med_i = float(np.median(h)), float(np.median(inc))
        meta[name] = {"filter": info, "median_alt_km": med_h, "median_inc_deg": med_i,
                      "alt_p05_p95": [float(np.percentile(h, 5)), float(np.percentile(h, 95))],
                      "inc_values_top": top, "raan_planes_est": planes}
        print(name, json.dumps(meta[name]), flush=True)
        geometry(real_prop(keep), len(keep), f"{name}_real")
        # Idealized single-shell equivalent: same number of satellites, median altitude and inclination.
        polar = med_i > 80
        # OneWeb: planes counted from RAAN clusters of the real TLE set. Starlink RAANs form no clusters
        # (several shells, continuous spread), so the 72-plane layout of its first shell is used.
        p = planes if polar else 72
        n_eq = (len(keep) // p) * p
        wfun, nw = walker(n_eq, p, med_i, med_h, phasing=1, raan_span=180.0 if polar else 360.0)
        meta[name]["walker"] = {"N": nw, "planes": p, "inc_deg": med_i, "alt_km": med_h,
                                "type": "star" if polar else "delta", "phasing": 1}
        geometry(lambda idx, t: wfun(t), nw, f"{name}_walker")
    json.dump(meta, open(os.path.join(RES, "constellations.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
