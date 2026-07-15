"""Regenerate Fig. 2 with panel c in the cross-country median + IQR caliber.

Panels a/b unchanged: world fixed-import CES price indices (all destinations,
baseline-import-weighted), reproducing the verified 28.25/39.28/0.71 etc.
Panel c: cross-country median with interquartile range across the 151
non-source economies, for the six CoHD groups and the CoHD index (replaces the
gross-output-weighted global bars whose CoHD value was 0.54%).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
MODEL = ROOT / "data" / "model_inputs"
OUTDIR = ROOT / "figures"

FOOD_GROUPS = {
    "Staples": [1, 2, 3, 5, 48],
    "Vegetables": [6, 49],
    "Fruits": [11, 12, 50],
    "Animal foods": [16, 17, 18, 19, 20, 22, 23, 42, 43, 44, 45, 46, 47, 55],
    "Legumes": [4, 15],
    "Oils & fats": [53, 54],
}
COHD_WEIGHTS = {
    "Staples": 0.15, "Vegetables": 0.24, "Fruits": 0.20,
    "Animal foods": 0.26, "Legumes": 0.11, "Oils & fats": 0.04,
}
GULF = [8, 20, 75, 76, 88, 118, 129, 133]
ISR = [78]
AGGREGATES = [1, 2, 3, 4]  # XAM XEU XAF XAS

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "legend.fontsize": 7,
    "figure.dpi": 150,
})


def world_upstream_values() -> tuple[np.ndarray, np.ndarray]:
    m = pd.read_csv(RESULTS / "gloria_sf_oil_price_measures.csv")
    trade = np.loadtxt(MODEL / "trade.txt")
    n = 164

    def imports_of(j: int) -> np.ndarray:
        blk = trade[(j - 1) * n:j * n, :].copy()
        np.fill_diagonal(blk, 0.0)
        return blk.sum(axis=1)

    def world(prod: str, stage: str) -> float:
        sub = m[(m["product"] == prod) & (m["stage"] == stage)].set_index("country_index")
        j = int(sub["sector"].iloc[0])
        w = imports_of(j)
        rows = [(w[i - 1], sub.loc[i, "import_ces_pct"]) for i in range(1, n + 1)
                if np.isfinite(sub.loc[i, "import_ces_pct"])]
        wv = np.array([r[0] for r in rows])
        vv = np.array([r[1] for r in rows])
        return float(np.sum(wv * vv) / wv.sum())

    oil = np.array([world("Oil", s) for s in ["stage1", "stage2", "stage3"]])
    upstream = np.array([world(p, "stage2") for p in ["Gas", "Sulfur", "Urea", "DAP_MAP", "Ammonia"]])
    return oil, upstream


def panel_c_distribution() -> pd.DataFrame:
    go = np.loadtxt(MODEL / "GO.txt")
    prices = 1.0 + np.loadtxt(RESULTS / "gloria_sf_stage2_price_change.txt")

    def gp(sectors: list[int]) -> np.ndarray:
        idx = np.array(sectors) - 1
        w = go[idx, :].sum(axis=1)
        w = w / w.sum()
        return (w[:, None] * prices[idx, :]).sum(axis=0)

    excl = set(GULF + ISR + AGGREGATES)
    sample = np.array([i - 1 for i in range(1, 165) if i not in excl])
    rows = []
    cohd = np.zeros(164)
    for gname, secs in FOOD_GROUPS.items():
        v = 100 * (gp(secs) - 1)
        cohd += COHD_WEIGHTS[gname] * gp(secs)
        s = v[sample]
        rows.append({"label": gname, "median": np.median(s),
                     "p25": np.percentile(s, 25), "p75": np.percentile(s, 75)})
    s = (100 * (cohd - 1))[sample]
    rows.append({"label": "CoHD", "median": np.median(s),
                 "p25": np.percentile(s, 25), "p75": np.percentile(s, 75)})
    return pd.DataFrame(rows)


def size_figure(fig: plt.Figure, width_px: int, height_px: int, out: Path) -> None:
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    img = Image.open(out).convert("RGBA")
    if img.size != (width_px, height_px):
        img = img.resize((width_px, height_px), Image.Resampling.LANCZOS)
        img.save(out)


def add_panel_label(ax, label: str, y: float = -0.34) -> None:
    ax.text(
        0.5, y, label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        fontweight="normal",
        color="#222222",
        clip_on=False,
    )


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    world_oil_vals, upstream_vals = world_upstream_values()
    dist = panel_c_distribution()

    stage_labels = ["I", "II", "III"]
    upstream_labels = ["Gas", "Sulfur", "Urea", "DAP/MAP", "Ammonia"]
    food_labels = ["Staples", "Veg.", "Fruits", "Animal", "Legumes", "Oils", "CoHD"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(1010 / 150, 379 / 150),
        gridspec_kw={"width_ratios": [1.0, 1.45, 1.65], "wspace": 0.38},
    )
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.27, top=0.86)

    x_stage = np.arange(3)
    bars = ax1.bar(x_stage, world_oil_vals, 0.58,
                   color=["#7FAFDB", "#4C72B0", "#2D4A7A"],
                   edgecolor="white", linewidth=0.3, zorder=3)
    ax1.set_xticks(x_stage)
    ax1.set_xticklabels(stage_labels)
    ax1.set_ylabel("World oil price increase (%)")
    ax1.set_ylim(0, max(world_oil_vals) * 1.25)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.4, color="grey")
    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)
    for bar, val in zip(bars, world_oil_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + max(world_oil_vals) * 0.025,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=6, color="#333333")
    ax1.set_xlabel("Stage")

    x2 = np.arange(len(upstream_labels))
    bars2 = ax2.bar(x2, upstream_vals, 0.58,
                    color=["#B95B5B", "#DD8452", "#E2995D", "#E8B36B", "#B98451"],
                    edgecolor="white", linewidth=0.3, zorder=3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(upstream_labels, rotation=35, ha="right")
    ax2.set_ylabel("Stage II price increase (%)")
    ax2.set_ylim(0, max(upstream_vals) * 1.25)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.4, color="grey")
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    for bar, val in zip(bars2, upstream_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(upstream_vals) * 0.025,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=5.8, color="#333333")

    x3 = np.arange(len(food_labels))
    med = dist["median"].to_numpy()
    lo = med - dist["p25"].to_numpy()
    hi = dist["p75"].to_numpy() - med
    bars3 = ax3.bar(x3, med, 0.58,
                    color=["#8B6914", "#228B22", "#E8A317", "#4C72B0", "#937860", "#AA7744", "#2D2D2D"],
                    edgecolor="white", linewidth=0.3, zorder=3)
    ax3.errorbar(x3, med, yerr=[lo, hi], fmt="none", ecolor="#333333",
                 elinewidth=0.6, capsize=2.5, capthick=0.5, zorder=4)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(food_labels, rotation=35, ha="right")
    ax3.set_ylabel("Stage II price increase (%)")
    top_lim = float((dist["p75"]).max()) * 1.30
    ax3.set_ylim(0, top_lim)
    ax3.yaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.4, color="grey")
    for spine in ["top", "right"]:
        ax3.spines[spine].set_visible(False)
    for bar, val, h in zip(bars3, med, hi):
        ax3.text(bar.get_x() + bar.get_width() / 2, val + h + top_lim * 0.03,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=5.4, color="#333333")

    add_panel_label(ax1, "a")
    add_panel_label(ax2, "b")
    add_panel_label(ax3, "c")
    ax1.set_title("World oil price index", fontsize=8, pad=5)
    ax2.set_title("World upstream product indices", fontsize=8, pad=5)
    ax3.set_title("Food and CoHD, cross-country", fontsize=8, pad=5)

    rows = []
    rows.extend({"panel": "a", "label": lab, "value_pct": val}
                for lab, val in zip(stage_labels, world_oil_vals))
    rows.extend({"panel": "b", "label": lab, "value_pct": val}
                for lab, val in zip(upstream_labels, upstream_vals))
    for lab, (_, r) in zip(food_labels, dist.iterrows()):
        rows.append({"panel": "c", "label": lab, "value_pct": r["median"],
                     "p25": r["p25"], "p75": r["p75"]})
    pd.DataFrame(rows).to_csv(RESULTS / "figure2_values.csv", index=False)

    out = OUTDIR / "figure2.png"
    size_figure(fig, 1010, 379, out)
    print(dist.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
