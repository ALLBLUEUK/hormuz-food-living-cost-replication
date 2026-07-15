# Optional raw-data reconstruction

The main reproduction does not run these scripts. The exact processed inputs
used by the manuscript are included in `data/model_inputs/`.

The scripts document how GLORIA release 060 for 2023 was converted from 164
regions and 120 sectors to the 124-sector working database. Sulfur, urea,
DAP/MAP, and ammonia are split from broad GLORIA parent sectors. BACI 2023
bilateral trade margins calibrate the source distribution of those products.
Raw UN Comtrade downloads are not used in the final model matrix.

To rebuild from licensed raw GLORIA files, place the three Markup001 T, Y, and
V CSV files in `data/raw_gloria/`, then run from the package root:

```text
python code/data_construction/01_build_gloria_120_sector_cp.py
python code/data_construction/02_split_fertilizer_trade_baci.py
python code/data_construction/03_build_124_sector_inputs.py
```

Intermediate arrays are written to `data/construction_work/`. The final four
accounting matrices overwrite `data/model_inputs/GO.txt`, `B.txt`, `IO.txt`,
and `trade.txt`. The calibrated short-run elasticity vector `T_raw.txt` is
included separately in `data/model_inputs/`.
