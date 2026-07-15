from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    COHD_WEIGHTS,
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
    shares = pd.read_csv(RESULTS / "input_shares_by_food_group.csv")
    groups = shares["food_group"].tolist()
    energy = 100.0 * shares["energy_input_share"].to_numpy()
    fertilizer = 100.0 * shares["fertilizer_input_share"].to_numpy()
    diet_weights = np.asarray([COHD_WEIGHTS[group] for group in groups])
    weighted_energy = energy * diet_weights
    weighted_fertilizer = fertilizer * diet_weights

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(1036 / 150, 485 / 150),
        gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.45},
    )
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.23, top=0.96)
    y = np.arange(len(groups))
    height = 0.32
    energy_color = "#C44E52"
    fertilizer_color = "#DD8452"

    ax1.barh(y + height / 2, energy, height, color=energy_color, label="Energy inputs")
    ax1.barh(
        y - height / 2,
        fertilizer,
        height,
        color=fertilizer_color,
        label="Fertilizer-chain inputs",
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(groups)
    ax1.set_xlabel("Direct total-cost share (%)")
    ax1.legend(frameon=False, loc="lower right")
    ax1.set_xlim(0, max(energy.max(), fertilizer.max()) * 1.25)
    ax1.xaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.4, color="grey")
    ax1.invert_yaxis()
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for row in range(len(groups)):
        ax1.text(energy[row] + 0.05, y[row] + height / 2, f"{energy[row]:.2f}", va="center", fontsize=5.5)
        if fertilizer[row] > 0.02:
            ax1.text(
                fertilizer[row] + 0.05,
                y[row] - height / 2,
                f"{fertilizer[row]:.2f}",
                va="center",
                fontsize=5.5,
            )

    ax2.barh(y, weighted_energy, 0.55, color=energy_color, label="Energy")
    ax2.barh(
        y,
        weighted_fertilizer,
        0.55,
        left=weighted_energy,
        color=fertilizer_color,
        label="Fertilizer chain",
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(groups)
    ax2.set_xlabel("CoHD-weighted upstream exposure (%)")
    ax2.legend(frameon=False, loc="lower right")
    ax2.xaxis.grid(True, linestyle="--", alpha=0.3, linewidth=0.4, color="grey")
    ax2.invert_yaxis()
    totals = weighted_energy + weighted_fertilizer
    ax2.set_xlim(0, totals.max() * 1.35)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for row, total in enumerate(totals):
        ax2.text(total + 0.02, y[row], f"{total:.2f}", va="center", fontsize=5.5)

    panel_label(ax1, "a")
    panel_label(ax2, "b")
    path = FIGURES / "figure1.png"
    save_figure(fig, path, 1036, 485)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
