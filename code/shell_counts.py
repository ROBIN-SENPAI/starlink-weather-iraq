"""Filtering criteria and satellite counts per inclination group (Section 2.1 of the paper)."""
import collections
import numpy as np
from geom_core import load_tle, tle_filter

keep, info = tle_filter(load_tle("starlink"), 2461338.5)   # 2461338.5 = 2026-10-25 00:00 UTC
print(info)
groups = collections.defaultdict(list)
for _, _, h, inc, _ in keep:
    groups["43" if inc < 48 else "53" if inc < 60 else "70" if inc < 85 else "97.3"].append(h)
for name, h in sorted(groups.items(), key=lambda kv: float(kv[0])):
    print(f"{name} deg: {len(h)} satellites, median mean altitude {np.median(h):.0f} km")
    a = np.array(h)
    print("  below 400 / 400-450 / 450-500 / 500 km or more:", (a < 400).sum(), ((a >= 400) & (a < 450)).sum(),
          ((a >= 450) & (a < 500)).sum(), (a >= 500).sum())
