# Rain and dust storm effects on Starlink user terminal links over Iraq

Code and element-set snapshot for the paper.


## Contents

    data/starlink.tle          Two-line element sets of 10,640 Starlink objects, CelesTrak, downloaded 2026-10-25T12:44:41Z
    data/SHA256SUMS.txt        SHA-256 of the TLE file (24cd6de40edccc5679bd7f3666d4f7b151039a771a18f3cf9b0c336ac0f87198)
    data/stations.csv          Latitude, longitude and height of the five cities
    data/dvbs2_modes.csv       The 15 DVB-S2 modes (ETSI EN 302 307-1): ideal Es/N0 threshold and spectral efficiency
    code/                      Python scripts (see order below)
    results/                   Result files used for the tables and figures of the manuscript
    requirements.txt           Exact package versions used

## Method summary

    Satellites kept: mean altitude 300-1500 km, eccentricity <= 0.01, element-set epoch at most 7 days before or 2 days after the start (10,593 of 10,640 kept).
    Propagation: SGP4, start 2026-10-25 00:00 UTC, 24 h, 10 s steps (8,640 steps), TEME to Earth-fixed rotation, elevation and range at the five sites.
    Weather: ITU-R P.618-13 through the itur package (rain, gas, cloud, scintillation), 0.6 m antenna, exceedance 0.001% to 50% of the year.
    Serving rules (minimum elevation 25 deg): highest elevation, maximum margin (shortest range), random (seed 0), lowest elevation, longest visibility.

## Order of execution (from this folder)

    1. python code/make_geometry.py starlink_real     writes results/geom_starlink_real.npz (about 3 minutes; bit-identical to the file used in the paper)
    2. python code/weather.py                          writes results/geometry.json and results/rain_fade.json
    3. python code/analysis.py                         writes results/summary.json (reference results, dust model, DVB-S2 conversion)
    4. python code/extend_geometry.py                  seven-day geometry, 30 s step (results/ext/, about 7 minutes)
    5. python code/revision_analysis.py                writes results/revision.json (serving rules, margins, joint weather, E0 sweep, mapping, seven days)
    6. python code/revision_extra.py                   writes results/revision_uplink.json and the elevation figure
       python code/revision_checks.py                  writes results/revision_checks.json (checks behind two statements of the text)
       python code/revision_measured.py                writes results/revision_measured.json (fades needed for the measured losses) and Fig. 5
    7. python code/figs.py                             remaining figures
    8. python code/shell_counts.py                     filtering result and counts per inclination group and altitude shell
    9. python code/sevenday_rules.py                   writes results/sevenday_rules.json (all serving rules over seven days)


Headline values to compare (five-city means, E0 = 14 dB): clear-sky efficiency with the highest satellite 4.12 bit/symbol; weather loss 0.14%;
random against highest satellite -24.5%; shortest-range satellite +2.6%.

## Notes

    The element sets age after the download date; the seven-day run therefore tests the statistics of the geometry, not individual satellite positions.
    The DVB-S2 ladder is a surrogate; the Starlink air interface is not public.

