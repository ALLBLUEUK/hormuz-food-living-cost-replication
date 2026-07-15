# Hormuz conflict, food prices, and living costs

This package reproduces the quantitative results and Figures 1-5 in the
submitted manuscript. It contains the final processed data, the specific-
factors CUDA model, the manuscript scenario code, and the figure code.

## Folder structure

```text
RUN_REPRODUCTION.jl       only executable entry point
README.md                 instructions
code/
  julia/                  equilibrium model, shocks, and policy response
  python/                 manuscript statistics and figures
  data_construction/      optional GLORIA/BACI construction audit
data/
  model_inputs/           final 164-region, 124-sector model inputs
  metadata/               region/sector labels and map data
  expected_results/       manuscript targets and input checksums
results/                  reproduced numerical outputs
figures/                  reproduced Figures 1-5
docs/                     data and code-availability notes
```

## Requirements

- Julia 1.10.10
- Python 3.13
- NVIDIA CUDA-capable GPU; tested on an RTX 3070 with 8 GB VRAM

The Julia environment is pinned in `code/julia/Project.toml` and
`code/julia/Manifest.toml`. Python versions are pinned in
`code/python/requirements.txt`.

## Full reproduction

Open a terminal in the package root and run the single Julia entry file:

```text
julia RUN_REPRODUCTION.jl
```

The entry file installs the pinned environments and runs the exact manuscript
sequence: the Stage II living-cost equilibrium; the Stage I-II-III price and
CoHD equilibria; fixed-baseline-import-weighted commodity-price measures; the
Stage II emergency oil-supply response; and the scripts producing manuscript
statistics and Figures 1-5. It then compares the outputs with the stored
manuscript values.

Successful completion prints:

```text
REPRODUCTION_OK
FULL_REPRODUCTION_OK
```

The first full run is slow because CUDA kernels compile and several large
general-equilibrium systems are solved. The entry retries the known
intermittent Windows CUDA compiler failure up to six times. The verified full
run took about 13 minutes on the RTX 3070 system described above.

## Fast check of included outputs

The verified final outputs are included. To rebuild only the statistics and
figures and compare them with the manuscript targets, run:

```text
julia RUN_REPRODUCTION.jl --use-existing-results
```

Add `--skip-environment-setup` only after both pinned environments have been
installed.

## Manuscript values checked

The validator checks every required equilibrium-output file and its dimensions,
the commodity-price tables, all reported Figure 1 input shares, the complete
Figure 2 food-group distribution, the Figure 3 and Figure 4 rankings, and all
three Figure 5 policy outcomes. Headline checks include the Stage II crude and
gas import-price increases, the CoHD distribution, the US$1.630 trillion global
living-cost burden, the country burdens, and the 12.8% reduction in mean CoHD
growth under the emergency oil-supply response. Exact targets and tolerances
are in `data/expected_results/paper_targets.json`.

## Data provenance

The included inputs were built from GLORIA release 060 for 2023. The original
164-region, 120-sector system was expanded to 124 working sectors by splitting
sulfur, urea, DAP/MAP, and ammonia from broad parent sectors. BACI 2023 export
margins calibrate the source distribution of these products. The
multi-gigabyte raw GLORIA archive is not redistributed; all processed inputs
required for the manuscript results are included.

`T_raw.txt` stores trade elasticities. The solver converts them to reciprocals
inside the price and trade-share equations. The short-run closure keeps factors
fixed across sectors. The living-cost burden is the additional expenditure
required to purchase the pre-conflict consumption basket at counterfactual
prices.
