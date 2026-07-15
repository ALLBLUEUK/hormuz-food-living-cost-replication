from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import COHD_WEIGHTS, FIGURES, MODEL, N, RESULTS, ROOT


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


def check_rounded(name: str, actual: float, expected: float, digits: int) -> None:
    actual_text = f"{float(actual):.{digits}f}"
    expected_text = f"{float(expected):.{digits}f}"
    if not math.isfinite(float(actual)) or actual_text != expected_text:
        raise ValidationFailure(
            f"{name}: displayed={actual_text}, expected={expected_text}"
        )
    print(f"PASS {name}: {actual_text}")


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


def validate_model_outputs() -> None:
    matrix_shape = (124, 164)
    expected_shapes = {
        "gloria_sf_price_change.txt": matrix_shape,
        "gloria_sf_output_change.txt": matrix_shape,
        "gloria_sf_welfare_pct.txt": (164,),
        "gloria_sf_baseline_income.txt": (164,),
        "gloria_sf_alphas.txt": matrix_shape,
        "gloria_sf_hp_baseline_W.txt": matrix_shape,
        "gloria_sf_stage2_hp_none_W.txt": matrix_shape,
        "gloria_sf_stage2_hp_none_pf.txt": matrix_shape,
        "gloria_sf_stage2_hp_none_price_change.txt": matrix_shape,
        "gloria_sf_stage2_hp_respIEA_W.txt": matrix_shape,
        "gloria_sf_stage2_hp_respIEA_pf.txt": matrix_shape,
        "gloria_sf_stage2_hp_respIEA_price_change.txt": matrix_shape,
    }
    for stage in (1, 2, 3):
        expected_shapes[f"gloria_sf_stage{stage}_price_change.txt"] = matrix_shape
        expected_shapes[f"gloria_sf_stage{stage}_output_change.txt"] = matrix_shape

    for filename, expected in expected_shapes.items():
        path = RESULTS / filename
        if not path.exists():
            raise ValidationFailure(f"Missing model output: {path}")
        actual = np.loadtxt(path).shape
        if actual != expected:
            raise ValidationFailure(f"{filename}: shape {actual}, expected {expected}")
        print(f"PASS output {filename} shape: {actual}")

    expected_rows = {
        "gloria_sf_oil_price_measures.csv": 3 * 6 * 164,
        "gloria_sf_oil_price_measures_response.csv": 6 * 164,
    }
    for filename, rows in expected_rows.items():
        data = pd.read_csv(RESULTS / filename)
        if len(data) != rows:
            raise ValidationFailure(f"{filename}: {len(data)} rows, expected {rows}")
        print(f"PASS output {filename} rows: {rows}")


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
        tolerance = 0.0 if name in count_fields else (0.01 if "usd_billion" in name else 1e-5)
        check_close(name, actual[name], expected, tolerance)


def validate_figure1() -> None:
    shares = pd.read_csv(RESULTS / "input_shares_by_food_group.csv").set_index("food_group")
    expected_groups = TARGETS["figure1"]
    if list(shares.index) != list(expected_groups):
        raise ValidationFailure(
            f"Figure 1 groups: {list(shares.index)}, expected {list(expected_groups)}"
        )
    for group, expected in expected_groups.items():
        energy = 100.0 * shares.loc[group, "energy_input_share"]
        fertilizer = 100.0 * shares.loc[group, "fertilizer_input_share"]
        weighted = (energy + fertilizer) * COHD_WEIGHTS[group]
        check_rounded(f"figure1 {group} energy", energy, expected["energy_pct"], 2)
        check_rounded(
            f"figure1 {group} fertilizer", fertilizer, expected["fertilizer_pct"], 2
        )
        check_rounded(
            f"figure1 {group} weighted", weighted,
            expected["cohd_weighted_upstream_pct"], 2,
        )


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
        check_close(name, actual[name], expected, 1e-8)

    food = values.loc[values["panel"] == "c"].set_index("label")
    for label, expected in TARGETS["figure2_food_groups"].items():
        check_close(f"figure2 {label} median", food.loc[label, "value_pct"], expected["median"], 1e-8)
        check_close(f"figure2 {label} p25", food.loc[label, "p25"], expected["p25"], 1e-8)
        check_close(f"figure2 {label} p75", food.loc[label, "p75"], expected["p75"], 1e-8)


def validate_figure3() -> None:
    sample = pd.read_csv(RESULTS / "upstream_supply_chain_exposure_sample.csv")
    top = sample.nlargest(15, "CoHD_change_pct").reset_index(drop=True)
    for row, (iso3, expected_value) in zip(top.itertuples(), TARGETS["figure3_top15"]):
        if row.iso3 != iso3:
            raise ValidationFailure(f"Figure 3 top-15 order: {row.iso3}, expected {iso3}")
        check_rounded(f"figure3 {iso3} CoHD", row.CoHD_change_pct, expected_value, 2)


def validate_figure4() -> None:
    burden = pd.read_csv(RESULTS / "cost_of_living_burden.csv")
    top = burden.nlargest(12, "cost_of_living_burden_usd_billion").reset_index(drop=True)
    for row, (iso3, expected_burden, expected_pct) in zip(
        top.itertuples(), TARGETS["figure4_top12"]
    ):
        if row.iso3 != iso3:
            raise ValidationFailure(f"Figure 4 top-12 order: {row.iso3}, expected {iso3}")
        check_rounded(
            f"figure4 {iso3} burden", row.cost_of_living_burden_usd_billion,
            expected_burden, 0,
        )
        check_rounded(
            f"figure4 {iso3} percent", row.cost_of_living_pct_of_income,
            expected_pct, 2,
        )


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
        if "trillion" in name:
            tolerance = 2e-5
        elif "mean_cohd" in name:
            tolerance = 1e-4
        else:
            tolerance = 1e-8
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
    validate_model_outputs()
    validate_gulf_shares()
    validate_main_summary()
    validate_figure1()
    validate_figure2()
    validate_figure3()
    validate_figure4()
    validate_figure5()
    validate_figures()
    print("REPRODUCTION_OK")


if __name__ == "__main__":
    main()
