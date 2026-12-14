import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {"acute": "time_median_min", "outpt": "time_median_out_min",
       "psych": "time_median_psy_min"}
LABEL = {"acute": "acute hospitals", "outpt": "incl. public outpatient",
         "psych": "psychiatric centres"}
SHORT = {"Copenhagen+Frederiksberg": "Copenhagen + Frederiksberg"}
BAR = {"walk": "#298044", "drive": "#473fd9"}     
DOT = "#252525"


def bands(df, col, k):
    """Split areas into k price bands (lowest -> highest price)."""
    d = df.dropna(subset=[col, "price_m2"]).sort_values("price_m2")
    idx = np.array_split(np.arange(len(d)), k)
    return [d.iloc[i] for i in idx if len(i)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walk", default="results_postcodes.csv")
    ap.add_argument("--drive", default="results_postcodes_drive.csv")
    ap.add_argument("--measure", choices=list(COL), default="acute")
    ap.add_argument("--bands", type=int, default=3)
    ap.add_argument("--out", default="bands.png")
    a = ap.parse_args()

    col = COL[a.measure]
    modes = [(m, p) for m, p in (("walk", a.walk), ("drive", a.drive)) if os.path.exists(p)]
    if not modes:
        raise SystemExit("No results_postcodes*.csv found. Run generate_summary_v3.py first.")
    data = {}
    for m, p in modes:
        df = pd.read_csv(p)
        if col not in df:
            raise SystemExit(f"{p} has no column '{col}' - re-run the latest generate_summary_v3.py.")
        data[m] = df
    cities = list(dict.fromkeys(c for df in data.values() for c in df.city))

    fig, axes = plt.subplots(len(modes), len(cities), squeeze=False,
                             figsize=(5.6 * len(cities), 3.9 * len(modes)))
    rows = []
    for i, (m, _) in enumerate(modes):
        ymax = 0
        for j, c in enumerate(cities):
            ax = axes[i][j]
            sub = data[m][data[m].city == c]
            bs = bands(sub, col, a.bands)
            names = ["Lowest", "Middle", "Highest"] if a.bands == 3 else \
                [f"Band {n + 1}" for n in range(len(bs))]
            for x, (b, nm) in enumerate(zip(bs, names)):
                med = float(np.median(b[col]))
                ax.bar(x, med, width=0.55, color=BAR[m], zorder=2)
                jit = np.linspace(-0.14, 0.14, len(b)) if len(b) > 1 else [0]
                ax.scatter(x + np.asarray(jit), b[col], s=22, color=DOT,
                           edgecolors="white", linewidths=0.8, zorder=3)
                ax.text(x, -0.02, f"{b.price_m2.min() / 1000:.0f}-{b.price_m2.max() / 1000:.0f}k\nn={len(b)}",
                        transform=ax.get_xaxis_transform(), ha="center", va="top",
                        fontsize=7, color="#6baed6")
                rows.append(dict(mode=m, city=c, band=nm, n_areas=len(b),
                                 price_min=b.price_m2.min(), price_max=b.price_m2.max(),
                                 median_min=med, area_min=b[col].min(), area_max=b[col].max()))
            ax.set_xticks(range(len(bs)))
            ax.set_xticklabels(names[:len(bs)], fontsize=9)
            ax.tick_params(axis="x", pad=22, length=0)
            ax.set_title(f"{SHORT.get(c, c)} - {'walking' if m == 'walk' else 'driving'}",
                         fontsize=10, loc="left")
            ax.set_ylabel("minutes to nearest hospital" if j == 0 else "", fontsize=9)
            ax.grid(axis="y", color="#fd8d3c", linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ymax = max(ymax, ax.get_ylim()[1])
        for j in range(len(cities)):          # same scale across the cities of one mode
            axes[i][j].set_ylim(0, ymax)
    fig.suptitle(f"Access to {LABEL[a.measure]} by area wealth (price per m2, thirds of postal areas)",
                 fontsize=11, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Bar = median of the area medians in the band; dots = individual postal-code "
             "areas. Labels under each bar: DKK/m2 range and number of areas. Modelled times, no traffic.",
             fontsize=7, color="#555555", ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(a.out, dpi=150)
    out_csv = os.path.splitext(a.out)[0] + ".csv"
    pd.DataFrame(rows).round(2).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {a.out} and {out_csv}")
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()