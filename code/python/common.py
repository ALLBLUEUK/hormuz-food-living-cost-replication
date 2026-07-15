from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "data" / "model_inputs"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
METADATA = ROOT / "data" / "metadata"

N = 164
J = 124

FOOD_GROUPS = {
    "Staples": [1, 2, 3, 5, 48],
    "Vegetables": [6, 49],
    "Fruits": [11, 12, 50],
    "Animal foods": [16, 17, 18, 19, 20, 22, 23, 42, 43, 44, 45, 46, 47, 55],
    "Legumes": [4, 15],
    "Oils & fats": [53, 54],
}
COHD_WEIGHTS = {
    "Staples": 0.15,
    "Vegetables": 0.24,
    "Fruits": 0.20,
    "Animal foods": 0.26,
    "Legumes": 0.11,
    "Oils & fats": 0.04,
}
ENERGY_SECTORS = [24, 25, 26, 27, 63, 64, 97, 98]
FERTILIZER_SECTORS = [38, 65, 66, 67, 68, 70]
UPSTREAM_SECTORS = sorted(set(ENERGY_SECTORS + FERTILIZER_SECTORS))

GULF = [8, 20, 75, 76, 88, 118, 129, 133]
ISRAEL = [78]
AGGREGATES = [1, 2, 3, 4]
AFFECTED = set(GULF + ISRAEL)
REPORTING_SAMPLE = np.array(
    [i - 1 for i in range(1, N + 1) if i not in AFFECTED.union(AGGREGATES)],
    dtype=int,
)


def configure_plotting() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.4,
        "ytick.major.width": 0.4,
        "legend.fontsize": 7,
        "figure.dpi": 150,
    })


def ensure_output_dirs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def regions() -> pd.DataFrame:
    return pd.read_csv(METADATA / "regions_164.csv")


def load_model() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    go = np.loadtxt(MODEL / "GO.txt")
    b = np.loadtxt(MODEL / "B.txt")
    io = np.loadtxt(MODEL / "IO.txt")
    trade = np.loadtxt(MODEL / "trade.txt")
    if go.shape != (J, N) or b.shape != (J, N):
        raise ValueError(f"Unexpected GO/B dimensions: {go.shape}, {b.shape}")
    if io.shape != (J * N, J) or trade.shape != (J * N, N):
        raise ValueError(f"Unexpected IO/trade dimensions: {io.shape}, {trade.shape}")
    return go, b, io, trade


def load_price_hats(tag: str) -> np.ndarray:
    return 1.0 + np.loadtxt(RESULTS / f"gloria_sf_{tag}_price_change.txt")


def group_price(prices: np.ndarray, go: np.ndarray, sectors: list[int]) -> np.ndarray:
    idx = np.asarray(sectors, dtype=int) - 1
    weights = go[idx, :].sum(axis=1)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        weights = np.ones(len(idx), dtype=float)
    weights = weights / weights.sum()
    return (weights[:, None] * prices[idx, :]).sum(axis=0)


def cohd_change(prices: np.ndarray, go: np.ndarray) -> np.ndarray:
    index = np.zeros(N, dtype=float)
    for group, sectors in FOOD_GROUPS.items():
        index += COHD_WEIGHTS[group] * group_price(prices, go, sectors)
    return 100.0 * (index - 1.0)


def imports_by_destination(trade: np.ndarray, sector: int) -> np.ndarray:
    block = trade[(sector - 1) * N:sector * N, :].copy()
    np.fill_diagonal(block, 0.0)
    return block.sum(axis=1)


def save_figure(fig: plt.Figure, path: Path, width: int, height: int) -> None:
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    image = Image.open(path).convert("RGBA")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        image.save(path)


def panel_label(ax: plt.Axes, label: str, y: float = -0.28) -> None:
    ax.text(
        0.5,
        y,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        fontweight="normal",
        color="#222222",
        clip_on=False,
    )
