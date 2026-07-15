from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

from common import (
    AFFECTED,
    FIGURES,
    METADATA,
    REPORTING_SAMPLE,
    RESULTS,
    configure_plotting,
    ensure_output_dirs,
    panel_label,
    save_figure,
)

import matplotlib.pyplot as plt


def plot_map(stage2: pd.DataFrame) -> None:
    geography = METADATA / "ne_110m_admin_0_countries.zip"
    if not geography.exists():
        raise FileNotFoundError(f"Missing bundled Natural Earth geography: {geography}")
    world = gpd.read_file(geography)
    merge_column = next(
        column
        for column in ("ISO_A3_EH", "iso_a3_eh", "iso_a3", "ISO_A3")
        if column in world.columns
    )
    merged = world.merge(
        stage2[["iso3", "CoHD_change_pct"]],
        left_on=merge_column,
        right_on="iso3",
        how="left",
    )
    affected_iso = set(stage2.iloc[[index - 1 for index in sorted(AFFECTED)]] ["iso3"])
    merged["is_affected"] = merged[merge_column].isin(affected_iso)

    values = stage2.iloc[REPORTING_SAMPLE]["CoHD_change_pct"].to_numpy(dtype=float)
    vmin = min(-0.25, float(np.nanpercentile(values, 2)))
    vmax = max(3.0, float(np.nanpercentile(values, 95)))
    cmap = LinearSegmentedColormap.from_list(
        "cohd_diverging",
        ["#BBD7EA", "#F7F7F7", "#FCAE91", "#FB6A4A", "#A50F15"],
        N=256,
    )
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    fig, ax = plt.subplots(1, 1, figsize=(990 / 150, 475 / 150))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.34, top=0.98)
    merged[~merged["is_affected"]].plot(
        ax=ax,
        column="CoHD_change_pct",
        cmap=cmap,
        norm=norm,
        edgecolor="#999999",
        linewidth=0.15,
        missing_kwds={"color": "#e0e0e0"},
    )
    affected_map = merged[merged["is_affected"]]
    if len(affected_map):
        affected_map.plot(
            ax=ax,
            color="#4a4a4a",
            edgecolor="#333333",
            linewidth=0.3,
            hatch="///",
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 85)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    color_ax = fig.add_axes([0.20, 0.16, 0.55, 0.025])
    scalar = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, cax=color_ax, orientation="horizontal")
    colorbar.set_label("CoHD change (%)", fontsize=7, labelpad=2)
    colorbar.ax.tick_params(labelsize=6, width=0.3, length=2)
    colorbar.outline.set_linewidth(0.3)
    ax.legend(
        handles=[Patch(
            facecolor="#4a4a4a",
            edgecolor="#333333",
            hatch="///",
            label="Directly affected",
        )],
        loc="lower left",
        fontsize=6,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        framealpha=0.9,
    )
    fig.text(0.5, 0.015, "a", ha="center", va="bottom", fontsize=8, color="#222222")
    save_figure(fig, FIGURES / "figure3a_map.png", 990, 475)


def plot_panels(sample: pd.DataFrame, stats: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(950 / 150, 500 / 150), gridspec_kw={"wspace": 0.38}
    )
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.24, top=0.93)

    top15 = sample.nlargest(15, "CoHD_change_pct").iloc[::-1]
    cmap = colormaps["Reds"]
    vmax = max(3.5, float(sample["CoHD_change_pct"].quantile(0.95)))
    colors = [cmap(0.12 + 0.78 * min(value / vmax, 1.0)) for value in top15["CoHD_change_pct"]]
    ax1.barh(
        range(len(top15)),
        top15["CoHD_change_pct"],
        color=colors,
        edgecolor="#666666",
        linewidth=0.3,
        height=0.7,
        zorder=3,
    )
    ax1.set_yticks(range(len(top15)))
    ax1.set_yticklabels(top15["region_name"], fontsize=5.5)
    ax1.set_xlabel("CoHD change (%)")
    ax1.set_xlim(0, top15["CoHD_change_pct"].max() * 1.20)
    ax1.xaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.3, color="grey")
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for row, value in enumerate(top15["CoHD_change_pct"]):
        ax1.text(value + 0.03, row, f"{value:.2f}", va="center", fontsize=5)

    x = np.arange(len(stats))
    ax2.bar(
        x,
        stats["mean_cohd_change_pct"],
        0.55,
        color=["#7FAFDB", "#4C72B0", "#2D4A7A"],
        edgecolor="white",
        linewidth=0.3,
        zorder=3,
    )
    ax2.errorbar(
        x,
        stats["mean_cohd_change_pct"],
        yerr=1.96 * stats["se"],
        fmt="none",
        ecolor="#333333",
        elinewidth=0.6,
        capsize=3,
        capthick=0.5,
        zorder=4,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(stats["tercile"])
    ax2.set_ylabel("Mean CoHD change (%)")
    ax2.set_xlabel("Share of food-sector energy/fertilizer\ninputs from affected origins")
    ax2.yaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.3, color="grey")
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for row, value in enumerate(stats["mean_cohd_change_pct"]):
        ax2.text(row, value + 0.04, f"{value:.2f}", ha="center", va="bottom", fontsize=5.5)
    panel_label(ax1, "b")
    panel_label(ax2, "c")
    save_figure(fig, FIGURES / "figure3bc.png", 950, 500)


def main() -> None:
    ensure_output_dirs()
    configure_plotting()
    stage2 = pd.read_csv(RESULTS / "stage2_impact_table.csv")
    sample = pd.read_csv(RESULTS / "upstream_supply_chain_exposure_sample.csv")
    stats = pd.read_csv(RESULTS / "upstream_supply_chain_exposure_terciles.csv")
    plot_map(stage2)
    plot_panels(sample, stats)
    print(f"wrote {FIGURES / 'figure3a_map.png'}")
    print(f"wrote {FIGURES / 'figure3bc.png'}")


if __name__ == "__main__":
    main()
