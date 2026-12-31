# -*- coding: utf-8 -*-
"""Reproduce results/geom_starlink_real.npz from data/starlink.tle (24 h from 2026-10-25 00:00 UTC, 10 s step, elevation >= 10 deg,
five Iraqi sites; SGP4 + TEME-to-Earth-fixed rotation, see geom_core.py). Usage: python make_geometry.py [output_label]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom_core as G
from sgp4.api import jday

label = sys.argv[1] if len(sys.argv) > 1 else "starlink_real"
jd0, fr0 = jday(*G.T0)
keep, info = G.tle_filter(G.load_tle("starlink"), jd0 + fr0)
print(info, flush=True)
G.geometry(G.real_prop(keep), len(keep), label)
