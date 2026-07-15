using Pkg

const ROOT = @__DIR__
const JULIA_CODE = joinpath(ROOT, "code", "julia")
const PYTHON_CODE = joinpath(ROOT, "code", "python")
const RESULTS = joinpath(ROOT, "results")
const USE_EXISTING_RESULTS = "--use-existing-results" in ARGS
const SKIP_ENVIRONMENT_SETUP = "--skip-environment-setup" in ARGS

function run_checked(name::AbstractString, command::Cmd)
    println("\n=== $name ===")
    run(command)
end

function run_paper_model(name::AbstractString, filename::AbstractString; attempts::Int = 6)
    script = joinpath(JULIA_CODE, filename)
    command = `$(Base.julia_cmd()) --startup-file=no --project=$JULIA_CODE $script`
    for attempt in 1:attempts
        println("\n=== $name (attempt $attempt/$attempts) ===")
        try
            run(command)
            return
        catch error
            attempt == attempts && rethrow(error)
            @warn "Run failed; retrying after the known intermittent Windows CUDA compiler failure." name attempt
            sleep(5)
        end
    end
end

function clear_model_outputs()
    generated = [
        "gloria_sf_price_change.txt",
        "gloria_sf_output_change.txt",
        "gloria_sf_welfare_pct.txt",
        "gloria_sf_baseline_income.txt",
        "gloria_sf_alphas.txt",
        "gloria_sf_stage1_price_change.txt",
        "gloria_sf_stage1_output_change.txt",
        "gloria_sf_stage2_price_change.txt",
        "gloria_sf_stage2_output_change.txt",
        "gloria_sf_stage3_price_change.txt",
        "gloria_sf_stage3_output_change.txt",
        "gloria_sf_oil_price_measures.csv",
        "gloria_sf_oil_price_measures_response.csv",
        "gloria_sf_hp_baseline_W.txt",
        "gloria_sf_stage2_hp_none_W.txt",
        "gloria_sf_stage2_hp_none_pf.txt",
        "gloria_sf_stage2_hp_none_price_change.txt",
        "gloria_sf_stage2_hp_respIEA_W.txt",
        "gloria_sf_stage2_hp_respIEA_pf.txt",
        "gloria_sf_stage2_hp_respIEA_price_change.txt",
    ]
    for filename in generated
        rm(joinpath(RESULTS, filename); force = true)
    end
end

function main()
    cd(ROOT)
    ENV["JULIA_NUM_THREADS"] = "1"
    ENV["PYTHONHASHSEED"] = "0"

    Pkg.activate(JULIA_CODE)
    if !SKIP_ENVIRONMENT_SETUP
        Pkg.instantiate()
        Pkg.precompile()
        run_checked(
            "Install Python environment",
            `python -m pip install -r $(joinpath(PYTHON_CODE, "requirements.txt"))`,
        )
    end

    run_checked(
        "Verify Julia environment",
        `$(Base.julia_cmd()) --startup-file=no --project=$JULIA_CODE $(joinpath(JULIA_CODE, "verify_environment.jl"))`,
    )
    run_checked(
        "Verify Python environment",
        `python -c "import numpy,pandas,matplotlib,PIL,geopandas,shapely,pyogrio; print('PYTHON_ENV_OK')"`,
    )

    if !USE_EXISTING_RESULTS
        clear_model_outputs()

        # Exact equilibrium runs used to generate the manuscript.
        run_paper_model("Stage II living-cost results", "gloria_run_sf.jl")
        run_paper_model("Stage I-II-III price and CoHD results", "gloria_run_sf_stages.jl")
        run_paper_model("Fixed-import-weighted commodity prices", "gloria_oil_price_measures.jl")
        run_paper_model("Stage II emergency oil-supply response", "gloria_run_sf_paired.jl")
        run_paper_model("Policy commodity-price measures", "gloria_oil_price_measures_response.jl")
    end

    run_checked("Build manuscript statistics", `python $(joinpath(PYTHON_CODE, "01_build_statistics.py"))`)
    run_checked("Build Figure 1", `python $(joinpath(PYTHON_CODE, "02_build_figure1.py"))`)
    run_checked("Build Figure 2", `python $(joinpath(PYTHON_CODE, "03_build_figure2.py"))`)
    run_checked("Build Figure 3", `python $(joinpath(PYTHON_CODE, "04_build_figure3.py"))`)
    run_checked("Build Figure 4", `python $(joinpath(PYTHON_CODE, "05_build_figure4.py"))`)
    run_checked("Build Figure 5", `python $(joinpath(PYTHON_CODE, "06_build_figure5.py"))`)
    run_checked("Compare outputs with manuscript values", `python $(joinpath(PYTHON_CODE, "validate_reproduction.py"))`)

    println("\nFULL_REPRODUCTION_OK")
end

main()
