# -*- coding: utf-8 -*-
"""Representativeness of the one-day geometry: propagate the SAME 10,593 Starlink TLEs of 25 Oct 2026
over seven consecutive days (25-31 Oct 2026) with a 30 s step and elevation >= 25 deg, using the geom_core routines.
Output: results/ext/geom_day{0..6}.npz. TLE ageing beyond the download date makes absolute positions drift (km per day),
so the aim is the statistics of the geometry, not individual satellite positions."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom_core as G
from sgp4.api import jday

G.RES = os.path.join(os.path.dirname(HERE), "results", "ext")
os.makedirs(G.RES, exist_ok=True)
G.DT, G.HOURS, G.EL_MIN = 30.0, 24, 25.0
jd0, fr0 = jday(2026, 10, 25, 0, 0, 0.0)
keep, info = G.tle_filter(G.load_tle("starlink"), jd0 + fr0)   # same selection rule as the one-day run
print(info, flush=True)
for day in range(7):
    G.T0 = (2026, 10, 25 + day, 0, 0, 0.0)
    prop = G.real_prop(keep)   # jd0 is captured at creation, so build it after setting T0
    t = time.time()
    G.geometry(prop, len(keep), f"day{day}")
    print("day", day, round(time.time() - t), "s", flush=True)

