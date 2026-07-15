from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    FIGURES,
    RESULTS,
    configure_plotting,
    ensure_output_dirs,
    panel_label,
    save_figure,
)

import matplotlib.pyplot as plt


def main() -> None:
    ensure_output_dirs()
    configure_plotting()
    burden = pd.read_csv(RESULTS / "cost_of_living_burden.csv")
    top = burden.nlargest(12, "cost_of_living_burden_usd_billion").iloc[::-1].copy()
    top["plot_name"] = top["region_name"].replace({
        "United States of America": "United States",
        "Russian Federation (1990/1991)": "Russia",
        "Russian Federation": "Russia",
    })

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(950 / 150, 500 / 150),
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.26},
        sharey=True,
    )
    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.28, top=0.93)
    colors = plt.colormaps["Reds"](np.linspace(0.25, 0.86, len(top)))

    ax1.barh(
        range(len(top)),
        top["cost_of_living_burden_usd_billion"],
        color=colors,
        edgecolor="#666666",
        linewidth=0.3,
        zorder=3,
    )
    ax1.set_yticks(range(len(top)))
    ax1.set_yticklabels(top["plot_name"], fontsize=5.7)
    ax1.set_xlabel("Annual burden (US$ bn)")
    ax1.xaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.4, color="grey")
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    maximum = float(top["cost_of_living_burden_usd_billion"].max())
    for row, value in enumerate(top["cost_of_living_burden_usd_billion"]):
        ax1.text(value + maximum * 0.015, row, f"{value:.0f}", va="center", fontsize=5.4)

    ax2.barh(
        range(len(top)),
        top["cost_of_living_pct_of_income"],
        color=colors,
        edgecolor="#666666",
        linewidth=0.3,
        zorder=3,
    )
    ax2.set_xlabel("Increase (% of income)")
    ax2.tick_params(axis="y", labelleft=False)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.4, color="grey")
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    maximum_pct = float(top["cost_of_living_pct_of_income"].max())
    for row, value in enumerate(top["cost_of_living_pct_of_income"]):
        ax2.text(value + maximum_pct * 0.015, row, f"{value:.2f}", va="center", fontsize=5.4)

    panel_label(ax1, "a", y=-0.32)
    panel_label(ax2, "b", y=-0.32)
    path = FIGURES / "figure4.png"
    save_figure(fig, path, 950, 500)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
