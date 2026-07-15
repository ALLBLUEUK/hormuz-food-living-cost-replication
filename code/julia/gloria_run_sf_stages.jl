# GLORIA-SF stage runs for Nature Food figure refresh.
#
# Purpose: produce stage-specific price-change matrices using the same
# specific-factors closure and short-run elasticities as gloria_run_sf.jl.
# This script is for figure construction, so tolerance is deliberately looser
# than the gate test while still solving a no-shock reference.

project_root = normpath(joinpath(@__DIR__, "..", ".."))

include(joinpath(@__DIR__, "data_preparation.jl"))
include(joinpath(@__DIR__, "function_gpu_sf.jl"))
include(joinpath(@__DIR__, "gloria_shock_indices.jl"))

using DelimitedFiles
using Printf
using Statistics

const GATE_TOL = 5e-3
const INNER_TOL = 5e-5
const SHOCK_INNER_TOL = 5e-5
const OUTER_DAMP = 0.03
const MAXITERS = 2500

const ACUT_STAGE2 = Dict(
    26 => 0.48,  # oil
    27 => 0.67,  # gas
    38 => 0.50,  # sulfur
    65 => 0.50,  # urea
    67 => 0.50,  # DAP/MAP
    70 => 0.50,  # ammonia
)

function init_stage_shocks(J, N)
    A = ones(J, N)
    kh3 = ones(N, J, N)  # destination, sector, source
    for i in 1:N, j in 1:J
        kh3[i, j, i] = 1.0
    end
    return A, kh3
end

function finalize_stage_shocks(A, kh3, J, N)
    for i in 1:N, j in 1:J
        kh3[i, j, i] = 1.0
    end
    return A, reshape(kh3, J * N, N), kh3
end

function build_stage1_sf(J, N)
    A, kh3 = init_stage_shocks(J, N)

    for i in GULF, j in CORE_ENERGY_FERT, n in vcat(EU27, ROW)
        n == i && continue
        kh3[n, j, i] *= 1.50
    end

    for i in GULF, j in CORE_ENERGY_FERT, n in ASIA_ALL
        n == i && continue
        kh3[n, j, i] *= 1.0e6
    end

    other = setdiff(1:J, CORE_ENERGY_FERT)
    for i in SRC_OTHER, j in other, n in 1:N
        n == i && continue
        kh3[n, j, i] *= 1.0e6
    end

    return finalize_stage_shocks(A, kh3, J, N)
end

function build_stage2_sf(J, N)
    A, kh, kh3 = build_stage1_sf(J, N)
    for (j, f) in ACUT_STAGE2, i in GULF
        A[j, i] *= f
    end
    return finalize_stage_shocks(A, kh3, J, N)
end

function build_stage3_sf(J, N)
    A, kh3 = init_stage_shocks(J, N)

    # Post-conflict persistent Hormuz friction: acute Asia blockade and
    # belligerent broad-trade shutdown end; a small surcharge remains on core
    # Gulf energy and fertilizer-chain exports.
    for i in SRC_LONG, j in CORE_ENERGY_FERT, n in 1:N
        n == i && continue
        kh3[n, j, i] *= 1.03
    end

    return finalize_stage_shocks(A, kh3, J, N)
end

function load_gloria_inputs()
    g = joinpath(project_root, "data", "model_inputs")
    raw = (
        xbilat_base = Matrix{Float64}(readdlm(joinpath(g, "trade.txt"))),
        GO = Matrix{Float64}(readdlm(joinpath(g, "GO.txt"))),
        B = Matrix{Float64}(readdlm(joinpath(g, "B.txt"))),
        G = Matrix{Float64}(readdlm(joinpath(g, "IO.txt"))),
        T_raw = Matrix{Float64}(readdlm(joinpath(g, "T_raw.txt"))),
    )
    return prepare_equilibrium_data(raw)
end

function main()
    inputs = load_gloria_inputs()
    resdir = joinpath(project_root, "results")
    isdir(resdir) || mkdir(resdir)

    onesA = ones(inputs.J, inputs.N)
    onesK = ones(inputs.J * inputs.N, inputs.N)
    zeroS = 0.0 .* inputs.Sn
    VAjn0 = inputs.B .* inputs.GO_adjusted

    mk_sf(p) = (
        expenditure = p.X0,
        X0 = p.X0,
        T = inputs.T,
        B = inputs.B,
        G = inputs.G,
        Din = p.Din,
        J = inputs.J,
        N = inputs.N,
        A_hat = p.A,
        kappa_hat = p.kh,
        VAn = p.VAn,
        Sn = zeroS,
        alphas = inputs.alphas,
        VAjn = p.VAjn,
    )

    @printf(
        "GLORIA-SF stages J=%d N=%d | theta oil=%.2f gas=%.2f refined=%.2f urea=%.2f DAP=%.2f\n",
        inputs.J, inputs.N, 1 / inputs.T[26], 1 / inputs.T[27],
        1 / inputs.T[64], 1 / inputs.T[65], 1 / inputs.T[67],
    )

    println("\n=== SF baseline_noS (Sn=0) ===")
    b0 = solve_counterfactual_gpu_sf(
        mk_sf((X0 = inputs.X0, Din = inputs.Din, VAn = inputs.VAn,
               VAjn = VAjn0, A = onesA, kh = onesK));
        tol = GATE_TOL,
        maxiters = MAXITERS,
        outer_damp = OUTER_DAMP,
        inner_tol = INNER_TOL,
    )

    VAjn_ref = b0.va_new
    VAn_ref = vec(sum(VAjn_ref, dims = 1))
    base = (X0 = b0.expenditures, Din = b0.trade_shares, VAn = VAn_ref, VAjn = VAjn_ref)
    writedlm(joinpath(resdir, "gloria_sf_alphas.txt"), inputs.alphas)

    println("\n=== SF no-shock reference ===")
    bns = solve_counterfactual_gpu_sf(
        mk_sf((X0 = base.X0, Din = base.Din, VAn = base.VAn,
               VAjn = base.VAjn, A = onesA, kh = onesK));
        tol = GATE_TOL,
        maxiters = MAXITERS,
        outer_damp = OUTER_DAMP,
        inner_tol = INNER_TOL,
    )
    @printf(
        "no-shock max |W-1| %.4e |price-1| %.4e\n",
        maximum(abs.(bns.W .- 1.0)),
        maximum(abs.(bns.prices .- 1.0)),
    )

    builders = [
        ("stage1", build_stage1_sf),
        ("stage2", build_stage2_sf),
        ("stage3", build_stage3_sf),
    ]

    nongulf = setdiff(1:inputs.N, GULF)
    for (tag, builder) in builders
        A_hat, kh, kh3 = builder(inputs.J, inputs.N)
        println("\n=== SF $(tag) ===")
        println("kappa values: ", sort(unique(vec(kh3))))
        s = solve_counterfactual_gpu_sf(
            mk_sf((X0 = base.X0, Din = base.Din, VAn = base.VAn,
                   VAjn = base.VAjn, A = A_hat, kh = kh));
            tol = GATE_TOL,
            maxiters = MAXITERS,
            outer_damp = OUTER_DAMP,
            inner_tol = SHOCK_INNER_TOL,
        )

        price_change = s.prices ./ bns.prices .- 1.0
        output_change = s.go_new ./ max.(bns.go_new, 1e-9) .- 1.0
        writedlm(joinpath(resdir, "gloria_sf_$(tag)_price_change.txt"), price_change)
        writedlm(joinpath(resdir, "gloria_sf_$(tag)_output_change.txt"), output_change)

        @printf("  oil med %+7.2f%% p90 %+7.2f%%\n",
            100 * median(price_change[26, nongulf]),
            100 * quantile(price_change[26, nongulf], 0.9))
        @printf("  gas med %+7.2f%% p90 %+7.2f%%\n",
            100 * median(price_change[27, nongulf]),
            100 * quantile(price_change[27, nongulf], 0.9))
        @printf("  urea med %+7.2f%% p90 %+7.2f%%\n",
            100 * median(price_change[65, nongulf]),
            100 * quantile(price_change[65, nongulf], 0.9))
    end

    println("\nwrote results/gloria_sf_stage{1,2,3}_{price_change,output_change}.txt")
    println("DONE_SF_STAGES")
end

main()
