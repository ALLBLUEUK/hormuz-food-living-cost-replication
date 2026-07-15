from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    COHD_WEIGHTS,
    FIGURES,
    FOOD_GROUPS,
    MODEL,
    N,
    REPORTING_SAMPLE,
    RESULTS,
    configure_plotting,
    ensure_output_dirs,
    imports_by_destination,
    save_figure,
)

import matplotlib.pyplot as plt


def world_import_price(
    measures: pd.DataFrame,
    trade: np.ndarray,
    product: str,
    stage: str,
) -> float:
    subset = measures[
        (measures["product"] == product) & (measures["stage"] == stage)
    ].set_index("country_index")
    sector = int(subset["sector"].iloc[0])
    weights = imports_by_destination(trade, sector)
    valid = np.array([
        index in subset.index and np.isfinite(subset.loc[index, "import_ces_pct"])
        for index in range(1, N + 1)
    ])
    values = np.array([
        subset.loc[index, "import_ces_pct"] if index in subset.index else np.nan
        for index in range(1, N + 1)
    ])
    return float(np.sum(weights[valid] * values[valid]) / weights[valid].sum())


def main() -> None:
    ensure_output_dirs()
    configure_plotting()
    go = np.loadtxt(MODEL / "GO.txt")
    b = np.loadtxt(MODEL / "B.txt")
    trade = np.loadtxt(MODEL / "trade.txt")
    alphas = np.loadtxt(RESULTS / "gloria_sf_alphas.txt")
    baseline_income_bn = np.loadtxt(RESULTS / "gloria_sf_baseline_income.txt") / 1_000_000.0
    main_measures = pd.read_csv(RESULTS / "gloria_sf_oil_price_measures.csv")
    response_measures = pd.read_csv(RESULTS / "gloria_sf_oil_price_measures_response.csv")
    value_added_weights = np.maximum(b * go, 0.0)

    def renormalized_prices(tag: str) -> np.ndarray:
        wages = np.loadtxt(RESULTS / f"gloria_sf_{tag}_W.txt")
        wage_numeraire = float((value_added_weights * wages).sum() / value_added_weights.sum())
        return (1.0 + np.loadtxt(RESULTS / f"gloria_sf_{tag}_price_change.txt")) / wage_numeraire

    def mean_cohd(prices: np.ndarray) -> float:
        index = np.zeros(N)
        for group, sectors in FOOD_GROUPS.items():
            sector_idx = np.asarray(sectors) - 1
            weights = go[sector_idx, :].sum(axis=1)
            weights = weights / weights.sum()
            index += COHD_WEIGHTS[group] * (weights[:, None] * prices[sector_idx, :]).sum(axis=0)
        return float(np.mean(100.0 * (index[REPORTING_SAMPLE] - 1.0)))

    def positive_burden_trillion(prices: np.ndarray) -> float:
        cpi_hat = np.exp(np.sum(alphas * np.log(np.maximum(prices, 1e-30)), axis=0))
        burden_bn = (cpi_hat - 1.0) * baseline_income_bn
        return float(burden_bn[burden_bn > 0].sum() / 1000.0)

    no_response_prices = renormalized_prices("stage2_hp_none")
    response_prices = renormalized_prices("stage2_hp_respIEA")
    values = {
        "oil": [
            world_import_price(main_measures, trade, "Oil", "stage2"),
            world_import_price(response_measures, trade, "Oil", "stage2_respIEA"),
        ],
        "cohd": [mean_cohd(no_response_prices), mean_cohd(response_prices)],
        "burden": [
            positive_burden_trillion(no_response_prices),
            positive_burden_trillion(response_prices),
        ],
    }

    fig, axes = plt.subplots(
        1, 3, figsize=(950 / 150, 490 / 150), gridspec_kw={"wspace": 0.44}
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.28, top=0.86)
    colors = ["#B03A38", "#5B9BD5"]
    labels = ["No\nresponse", "Oil-release\nresponse"]

    def plot_pair(ax, pair, title, ylabel, value_format, reduction_format):
        ymax = max(pair) * 1.35
        x = np.arange(2)
        ax.bar(x, pair, 0.58, color=colors, edgecolor="white", linewidth=0.4, zorder=3)
        for column, value in enumerate(pair):
            ax.text(column, value + ymax * 0.035, value_format.format(value), ha="center", fontsize=7.5)
        reduction = pair[0] - pair[1]
        line_y = max(pair) + ymax * 0.11
        ax.plot([0, 1], [line_y, line_y], color="#777777", linewidth=0.6)
        ax.annotate(reduction_format.format(reduction), xy=(0.5, line_y + ymax * 0.04), ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.8)
        ax.set_title(title, fontsize=8, pad=6)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax)
        ax.yaxis.grid(True, linestyle="--", alpha=0.28, linewidth=0.35, color="grey")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    plot_pair(axes[0], values["oil"], "Crude oil import price", "Stage II increase (%)", "{:.1f}", "-{:.1f} pp")
    plot_pair(axes[1], values["cohd"], "Mean CoHD", "Stage II increase (%)", "{:.2f}", "-{:.2f} pp")
    plot_pair(axes[2], values["burden"], "Living-cost burden", "US$ trillion", "{:.2f}", "-{:.2f} tn")
    for ax, label in zip(axes, ("a", "b", "c")):
        ax.text(0.5, -0.34, label, transform=ax.transAxes, ha="center", va="top", fontsize=8)

    rows = []
    for panel, outcome, key in (
        ("a", "Crude oil import price", "oil"),
        ("b", "Mean CoHD", "cohd"),
        ("c", "Positive global living-cost burden", "burden"),
    ):
        no_response, response = values[key]
        rows.append({
            "panel": panel,
            "outcome": outcome,
            "no_response_value": no_response,
            "oil_release_value": response,
            "reduction": no_response - response,
            "reduction_pct_of_increase": 100.0 * (no_response - response) / no_response,
        })
    pd.DataFrame(rows).to_csv(RESULTS / "figure5_values.csv", index=False)
    path = FIGURES / "figure5.png"
    save_figure(fig, path, 950, 490)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
