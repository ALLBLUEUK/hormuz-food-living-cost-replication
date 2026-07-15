from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    AFFECTED,
    COHD_WEIGHTS,
    ENERGY_SECTORS,
    FERTILIZER_SECTORS,
    FOOD_GROUPS,
    J,
    N,
    REPORTING_SAMPLE,
    RESULTS,
    UPSTREAM_SECTORS,
    cohd_change,
    ensure_output_dirs,
    group_price,
    load_model,
    load_price_hats,
    regions,
)


def build_living_cost(regions_df: pd.DataFrame) -> pd.DataFrame:
    prices = 1.0 + np.loadtxt(RESULTS / "gloria_sf_price_change.txt")
    alphas = np.loadtxt(RESULTS / "gloria_sf_alphas.txt")
    baseline_income = np.loadtxt(RESULTS / "gloria_sf_baseline_income.txt")
    cpi_hat = np.exp(np.sum(alphas * np.log(np.maximum(prices, 1e-30)), axis=0))
    pct = 100.0 * (cpi_hat - 1.0)
    income_bn = baseline_income / 1_000_000.0
    burden_bn = (cpi_hat - 1.0) * income_bn

    out = regions_df.copy()
    out["cost_of_living_pct_of_income"] = pct
    out["baseline_income_usd_billion"] = income_bn
    out["cost_of_living_burden_usd_billion"] = burden_bn
    out = out[out["baseline_income_usd_billion"] > 0].copy()
    out = out.sort_values("cost_of_living_burden_usd_billion", ascending=False)
    out.to_csv(RESULTS / "cost_of_living_burden.csv", index=False)
    return out


def build_stage_tables(go: np.ndarray, regions_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for stage in ("stage1", "stage2", "stage3"):
        prices = load_price_hats(stage)
        out = regions_df.copy()
        index = np.zeros(N, dtype=float)
        for group, sectors in FOOD_GROUPS.items():
            column = group.lower().replace(" ", "_").replace("&", "and")
            group_hat = group_price(prices, go, sectors)
            out[f"{column}_price_change_pct"] = 100.0 * (group_hat - 1.0)
            index += COHD_WEIGHTS[group] * group_hat
        out["CoHD_change_pct"] = 100.0 * (index - 1.0)
        for name, sector in {
            "oil": 26,
            "gas": 27,
            "refined_petroleum": 64,
            "sulfur": 38,
            "urea": 65,
            "DAP_MAP": 67,
            "ammonia": 70,
        }.items():
            out[f"{name}_price_change_pct"] = 100.0 * (prices[sector - 1, :] - 1.0)
        out.to_csv(RESULTS / f"{stage}_impact_table.csv", index=False)
        tables[stage] = out
    return tables


def build_input_shares(go: np.ndarray, b: np.ndarray, io: np.ndarray) -> pd.DataFrame:
    energy = np.asarray(ENERGY_SECTORS) - 1
    fertilizer = np.asarray(FERTILIZER_SECTORS) - 1
    rows = []
    for group, sectors in FOOD_GROUPS.items():
        food = np.asarray(sectors) - 1
        total_weight = 0.0
        energy_sum = 0.0
        fertilizer_sum = 0.0
        for country in range(N):
            block = io[country * J:(country + 1) * J, :]
            for sector in food:
                weight = max(float(go[sector, country]), 0.0)
                if weight <= 0:
                    continue
                intermediate = max(1.0 - float(b[sector, country]), 0.0)
                energy_sum += weight * intermediate * float(block[energy, sector].sum())
                fertilizer_sum += weight * intermediate * float(block[fertilizer, sector].sum())
                total_weight += weight
        rows.append({
            "food_group": group,
            "energy_input_share": energy_sum / total_weight,
            "fertilizer_input_share": fertilizer_sum / total_weight,
        })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "input_shares_by_food_group.csv", index=False)
    return out


def build_upstream_exposure(
    go: np.ndarray,
    b: np.ndarray,
    io: np.ndarray,
    trade: np.ndarray,
    stage2: pd.DataFrame,
    regions_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    upstream = np.asarray(UPSTREAM_SECTORS) - 1
    affected_sources = np.asarray(sorted(AFFECTED)) - 1

    affected_import_share = np.zeros((J, N), dtype=float)
    for sector in upstream:
        block = trade[sector * N:(sector + 1) * N, :]
        denominator = block.sum(axis=1)
        numerator = block[:, affected_sources].sum(axis=1)
        affected_import_share[sector, :] = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0,
        )

    rows = []
    for country in range(N):
        block = io[country * J:(country + 1) * J, :]
        numerator = 0.0
        denominator = 0.0
        for group, sectors in FOOD_GROUPS.items():
            food = np.asarray(sectors) - 1
            sector_weights = go[food, :].sum(axis=1)
            if not np.isfinite(sector_weights).all() or sector_weights.sum() <= 0:
                sector_weights = np.ones(len(food), dtype=float)
            sector_weights = sector_weights / sector_weights.sum()
            for weight, sector in zip(sector_weights, food):
                intermediate = max(1.0 - float(b[sector, country]), 0.0)
                input_weights = intermediate * block[upstream, sector]
                scale = COHD_WEIGHTS[group] * weight
                denominator += scale * float(input_weights.sum())
                numerator += scale * float(
                    np.sum(input_weights * affected_import_share[upstream, country])
                )
        rows.append({
            "region_index": country + 1,
            "iso3": regions_df.loc[country, "iso3"],
            "region_name": regions_df.loc[country, "region_name"],
            "affected_origin_share_of_food_sector_energy_fertilizer_inputs": (
                numerator / denominator if denominator > 0 else 0.0
            ),
            "cohd_weighted_upstream_input_share": denominator,
            "cohd_weighted_affected_upstream_input_share": numerator,
        })
    exposure = pd.DataFrame(rows)
    exposure.to_csv(RESULTS / "upstream_supply_chain_exposure.csv", index=False)

    sample = stage2.iloc[REPORTING_SAMPLE].merge(
        exposure[[
            "iso3",
            "affected_origin_share_of_food_sector_energy_fertilizer_inputs",
        ]],
        on="iso3",
        how="left",
    )
    sample["affected_origin_share_of_food_sector_energy_fertilizer_inputs"] = sample[
        "affected_origin_share_of_food_sector_energy_fertilizer_inputs"
    ].fillna(0.0)
    ranks = sample[
        "affected_origin_share_of_food_sector_energy_fertilizer_inputs"
    ].rank(method="first")
    sample["tercile"] = pd.qcut(ranks, 3, labels=["Low", "Medium", "High"])
    stats = sample.groupby("tercile", observed=True).agg(
        n=("CoHD_change_pct", "count"),
        mean_cohd_change_pct=("CoHD_change_pct", "mean"),
        se=("CoHD_change_pct", "sem"),
        median_cohd_change_pct=("CoHD_change_pct", "median"),
        mean_exposure_pct=(
            "affected_origin_share_of_food_sector_energy_fertilizer_inputs",
            lambda values: 100.0 * values.mean(),
        ),
    ).reset_index()
    sample.to_csv(RESULTS / "upstream_supply_chain_exposure_sample.csv", index=False)
    stats.to_csv(RESULTS / "upstream_supply_chain_exposure_terciles.csv", index=False)
    return exposure, sample, stats


def write_summary(
    living_cost: pd.DataFrame,
    stage2: pd.DataFrame,
    exposure_stats: pd.DataFrame,
) -> None:
    reporting_cohd = stage2.iloc[REPORTING_SAMPLE]["CoHD_change_pct"]
    us = living_cost.loc[living_cost["iso3"] == "USA"].iloc[0]
    china = living_cost.loc[living_cost["iso3"] == "CHN"].iloc[0]
    summary = pd.DataFrame([{
        "reported_regions": len(living_cost),
        "regions_with_positive_living_cost_change": int(
            (living_cost["cost_of_living_pct_of_income"] > 0).sum()
        ),
        "median_living_cost_pct": living_cost["cost_of_living_pct_of_income"].median(),
        "p90_living_cost_pct": living_cost["cost_of_living_pct_of_income"].quantile(0.9),
        "positive_global_burden_usd_billion": living_cost.loc[
            living_cost["cost_of_living_burden_usd_billion"] > 0,
            "cost_of_living_burden_usd_billion",
        ].sum(),
        "usa_burden_usd_billion": us["cost_of_living_burden_usd_billion"],
        "china_burden_usd_billion": china["cost_of_living_burden_usd_billion"],
        "non_source_cohd_regions": len(reporting_cohd),
        "positive_non_source_cohd_regions": int((reporting_cohd > 0).sum()),
        "median_non_source_cohd_pct": reporting_cohd.median(),
        "p90_non_source_cohd_pct": reporting_cohd.quantile(0.9),
        "low_exposure_mean_cohd_pct": exposure_stats.iloc[0]["mean_cohd_change_pct"],
        "middle_exposure_mean_cohd_pct": exposure_stats.iloc[1]["mean_cohd_change_pct"],
        "high_exposure_mean_cohd_pct": exposure_stats.iloc[2]["mean_cohd_change_pct"],
    }])
    summary.to_csv(RESULTS / "paper_main_summary.csv", index=False)
    print(summary.to_string(index=False))


def main() -> None:
    ensure_output_dirs()
    regions_df = regions()
    go, b, io, trade = load_model()
    living_cost = build_living_cost(regions_df)
    stages = build_stage_tables(go, regions_df)
    build_input_shares(go, b, io)
    _, _, exposure_stats = build_upstream_exposure(
        go, b, io, trade, stages["stage2"], regions_df
    )
    write_summary(living_cost, stages["stage2"], exposure_stats)


if __name__ == "__main__":
    main()
