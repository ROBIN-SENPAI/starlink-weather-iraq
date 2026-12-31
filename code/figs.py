# -*- coding: utf-8 -*-
"""Figures for the ICPAS paper, drawn at one-column width (7.5 cm) with fonts >= 7 pt."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
W = 7.5 / 2.54
SC = {"Basrah": "#0072B2", "Baghdad": "#D55E00", "Rutba": "#009E73", "Erbil": "#CC79A7", "Mosul": "#E69F00"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{name}.tif"), dpi=300, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def fig_elevation():
    G = json.load(open(os.path.join(RES, "geometry.json")))
    b = np.array(G["bins"]) + 2.5
    fig, ax = plt.subplots(figsize=(W, 1.9))
    s = G["sites"]["Baghdad"]
    ax.bar(b - 1.1, 100 * np.array(s["highest"]["w"]), 2.2, color="#0072B2", label="highest satellite")
    ax.bar(b + 1.1, 100 * np.array(s["random"]["w"]), 2.2, color="#D55E00", label="any visible satellite")
    ax.set_xlabel("Elevation of serving satellite (deg)")
    ax.set_ylabel("Share of time (%)")
    ax.set_xticks(np.arange(25, 91, 10))
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.2, 1.0))
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    save(fig, "fig1_elevation")


def fig_rain():
    R = json.load(open(os.path.join(RES, "rain_fade.json")))
    p = np.array(R["p_percent"])
    els = R["el_centres"]
    i40 = int(np.argmin(np.abs(np.array(els) - 37.5)))
    fig, ax = plt.subplots(figsize=(W, 2.1))
    for s, c in SC.items():
        ax.loglog(p, np.array(R["sites"][s]["Ku_down"])[i40], "-", color=c, lw=1, label=s)
        ax.loglog(p, np.array(R["sites"][s]["Ka_down"])[i40], "--", color=c, lw=1)
    ax.set_xlabel("Percentage of an average year (%)")
    ax.set_ylabel("Total attenuation (dB)")
    ax.invert_xaxis()
    ax.set_xlim(60, 0.0008)
    ax.grid(alpha=0.3, lw=0.4, which="both")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.2, label=s) for s, c in SC.items()]
    h += [Line2D([], [], color="#444", lw=1, ls="-", label="Ku 11.7 GHz"), Line2D([], [], color="#444", lw=1, ls="--", label="Ka 19.7 GHz")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02),
               columnspacing=0.8, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, "fig2_rain")


def fig_dust():
    import analysis as A
    v = np.logspace(np.log10(0.01), 0, 60)
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for el, ls in ((35.0, "-"), (78.0, ":")):
        ax.loglog(v * 1000, A.dust_fade("dry", v, el), ls, color="#0072B2", lw=1)
        ax.loglog(v * 1000, A.dust_fade("moist", v, el), ls, color="#009E73", lw=1)
        ax.loglog(v * 1000, A.dust_fade("empirical", v, el), ls, color="#D55E00", lw=1)
    lo = A.dust_fade("moist", v, 35.0, r_um=10)
    hi = A.dust_fade("moist", v, 35.0, r_um=50)
    ax.fill_between(v * 1000, lo, hi, color="#009E73", alpha=0.15, lw=0)
    for x, t in ((1000, "storm"), (200, "severe")):
        ax.axvline(x, color="#888", lw=0.6, ls="--")
        ax.text(x * 0.93, 30, t, rotation=90, ha="right", va="top", fontsize=6.5, color="#555")
    ax.set_xlabel("Horizontal visibility (m)")
    ax.set_ylabel("Dust fade at 11.7 GHz (dB)")
    ax.set_ylim(1e-3, 60)
    ax.grid(alpha=0.3, lw=0.4, which="both")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#0072B2", label="Rayleigh, dry"), Line2D([], [], color="#009E73", label="Rayleigh, moist"),
         Line2D([], [], color="#D55E00", label="empirical scenario"), Line2D([], [], color="#444", ls="-", label="35 deg"),
         Line2D([], [], color="#444", ls=":", label="78 deg")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02),
               columnspacing=0.8, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig3_dust")


def fig_eta():
    S = json.load(open(os.path.join(RES, "summary.json")))
    sites = list(SC)
    cases = [("eta_clear", None, "clear sky"), ("eta_rain", None, "rain (annual)"),
             ("storm", "moist_0.05", "storm, Rayleigh moist, 50 m"), ("storm", "empirical_0.2", "storm, empirical, 200 m"),
             ("storm", "empirical_0.05", "storm, empirical, 50 m")]
    cols = ["#999999", "#0072B2", "#009E73", "#E69F00", "#D55E00"]
    fig, axs = plt.subplots(2, 1, figsize=(W, 2.6), sharex=True)
    x = np.arange(len(sites))
    w = 0.16
    for ax, pol, ttl in zip(axs, ("highest", "random"), ("(a) highest satellite", "(b) random visible satellite")):
        for k, (key, sub, lab) in enumerate(cases):
            vals = []
            for s in sites:
                d = S["sites"][s]["masks"]["25"][pol]["E0"]["14"]
                vals.append(d[key] if sub is None else d[key][sub]["eta"])
            ax.bar(x + (k - 2) * w, vals, w, color=cols[k], label=lab)
        ax.set_ylim(0, 4.9)
        ax.set_ylabel("η (bit/symbol)")
        ax.set_title(ttl, fontsize=8)
        ax.grid(axis="y", alpha=0.3, lw=0.4)
    axs[1].set_xticks(x, sites)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, -0.04), columnspacing=0.8, handlelength=1.4)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig4_eta")


if __name__ == "__main__":
    fig_elevation()
    fig_rain()
    fig_dust()
    fig_eta()
    print("ok")
