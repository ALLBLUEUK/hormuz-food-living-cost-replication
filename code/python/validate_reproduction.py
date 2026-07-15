from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import FIGURES, MODEL, N, RESULTS, ROOT


TARGETS = json.loads(
    (ROOT / "data" / "expected_results" / "paper_targets.json").read_text(encoding="utf-8")
)


class ValidationFailure(RuntimeError):
    pass


def check_close(name: str, actual: float, expected: float, tolerance: float) -> None:
    difference = abs(float(actual) - float(expected))
    if not math.isfinite(float(actual)) or difference > tolerance:
        raise ValidationFailure(
            f"{name}: actual={actual:.10g}, expected={expected:.10g}, "
            f"difference={difference:.3g}, tolerance={tolerance:.3g}"
        )
    print(f"PASS {name}: {actual:.8g}")


def validate_dimensions() -> None:
    expected = {
        "GO.txt": (124, 164),
        "B.txt": (124, 164),
        "IO.txt": (124 * 164, 124),
        "trade.txt": (124 * 164, 164),
        "T_raw.txt": (124,),
    }
    for filename, shape in expected.items():
        actual = np.loadtxt(MODEL / filename).shape
        if actual != shape:
            raise ValidationFailure(f"{filename}: shape {actual}, expected {shape}")
        print(f"PASS {filename} shape: {actual}")


def validate_input_checksums() -> None:
    checksum_file = ROOT / "data" / "expected_results" / "input_checksums.sha256"
    for line in checksum_file.read_text(encoding="ascii").splitlines():
        expected, relative = line.split("  ", 1)
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if digest != expected:
            raise ValidationFailure(f"Checksum mismatch: {relative}")
        print(f"PASS checksum: {relative}")


def validate_gulf_shares() -> None:
    trade = np.loadtxt(MODEL / "trade.txt")
    gulf = np.array([8, 20, 75, 76, 88, 118, 129, 133]) - 1
    sectors = {
        "oil_26": 26,
        "gas_27": 27,
        "sulfur_38": 38,
        "urea_65": 65,
        "dap_map_67": 67,
        "ammonia_70": 70,
    }
    for name, sector in sectors.items():
        block = trade[(sector - 1) * N:sector * N, :]
        share = 100.0 * block[:, gulf].sum() / block.sum()
        check_close(name, share, TARGETS["gulf_export_shares_pct"][name], 0.002)


def validate_main_summary() -> None:
    actual = pd.read_csv(RESULTS / "paper_main_summary.csv").iloc[0]
    count_fields = {
        "reported_regions",
        "regions_with_positive_living_cost_change",
        "non_source_cohd_regions",
        "positive_non_source_cohd_regions",
    }
    for name, expected in TARGETS["main_summary"].items():
        tolerance = 0.0 if name in count_fields else (2.0 if "usd_billion" in name else 0.03)
        check_close(name, actual[name], expected, tolerance)


def validate_figure2() -> None:
    values = pd.read_csv(RESULTS / "figure2_values.csv")
    lookup = {(row.panel, row.label): row.value_pct for row in values.itertuples()}
    actual = {
        "oil_stage1_pct": lookup[("a", "I")],
        "oil_stage2_pct": lookup[("a", "II")],
        "oil_stage3_pct": lookup[("a", "III")],
        "gas_stage2_pct": lookup[("b", "Gas")],
        "sulfur_stage2_pct": lookup[("b", "Sulfur")],
        "urea_stage2_pct": lookup[("b", "Urea")],
        "dap_map_stage2_pct": lookup[("b", "DAP/MAP")],
        "ammonia_stage2_pct": lookup[("b", "Ammonia")],
    }
    for name, expected in TARGETS["figure2"].items():
        check_close(name, actual[name], expected, 0.05)


def validate_figure5() -> None:
    values = pd.read_csv(RESULTS / "figure5_values.csv").set_index("panel")
    actual = {
        "oil_no_response_pct": values.loc["a", "no_response_value"],
        "oil_release_pct": values.loc["a", "oil_release_value"],
        "mean_cohd_no_response_pct": values.loc["b", "no_response_value"],
        "mean_cohd_release_pct": values.loc["b", "oil_release_value"],
        "positive_burden_no_response_usd_trillion": values.loc["c", "no_response_value"],
        "positive_burden_release_usd_trillion": values.loc["c", "oil_release_value"],
    }
    for name, expected in TARGETS["figure5"].items():
        tolerance = 0.005 if "trillion" in name else 0.05
        check_close(name, actual[name], expected, tolerance)


def validate_figures() -> None:
    dimensions = {
        "figure1.png": (1036, 485),
        "figure2.png": (1010, 379),
        "figure3a_map.png": (990, 475),
        "figure3bc.png": (950, 500),
        "figure4.png": (950, 500),
        "figure5.png": (950, 490),
    }
    for filename, expected in dimensions.items():
        path = FIGURES / filename
        if not path.exists():
            raise ValidationFailure(f"Missing figure: {path}")
        with Image.open(path) as image:
            if image.size != expected:
                raise ValidationFailure(f"{filename}: size {image.size}, expected {expected}")
        print(f"PASS {filename} dimensions: {expected}")


def main() -> None:
    validate_input_checksums()
    validate_dimensions()
    validate_gulf_shares()
    validate_main_summary()
    validate_figure2()
    validate_figure5()
    validate_figures()
    print("REPRODUCTION_OK")


if __name__ == "__main__":
    main()
