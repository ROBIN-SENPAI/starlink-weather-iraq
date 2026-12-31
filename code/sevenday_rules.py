"""Seven-day check for all serving rules (needs results/ext from extend_geometry.py).
Change of clear-sky mean efficiency relative to the highest satellite, five-city mean, per day."""
import glob, json, os
import numpy as np
import revision_analysis as R

days = sorted(glob.glob(os.path.join(R.RES, "ext", "geom_day*.npz")))
assert len(days) == 7
out = []
for f in days:
    z = np.load(f)
    nt, dt = int(z["nt"]), float(z["dt"])
    eta = {}
    for si, s in enumerate(R.NAMES):
        sel = R.select_all(z, si, R.MASK, nt, dt)
        F = R.fade_obj(s)
        for rule, (el, rg, _) in sel.items():
            eta.setdefault(rule, []).append(R.link(el, rg, None, R.E0)[0])
    base = np.mean(eta["highest"])
    out.append({r: float(100 * (np.mean(v) - base) / base) for r, v in eta.items()})
for r in out[0]:
    v = [d[r] for d in out]
    print(f"{r}: {min(v):.1f} to {max(v):.1f} %")
json.dump(out, open(os.path.join(R.RES, "sevenday_rules.json"), "w"), indent=1)
