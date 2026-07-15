# Specific-factors full counterfactual.
#
# Short-run interpretation: sector-country factors are immobile. The script
# first solves the specific-factors no-deficit baseline (Sn=0), then rebases
# the exact-hat system to that baseline, verifies no-shock reproduction, and
# finally applies the Hormuz shock.
project_root = normpath(joinpath(@__DIR__, "..", ".."))

include(joinpath(@__DIR__, "data_preparation.jl"))
include(joinpath(@__DIR__, "function_gpu_sf.jl"))
include(joinpath(@__DIR__, "gloria_shock_indices.jl"))

using DelimitedFiles
using Printf
using Statistics

const GATE_TOL = 1e-4
const INNER_TOL = 1e-5
const SHOCK_INNER_TOL = 1e-5
const OUTER_DAMP = 0.03

const ACUT = Dict(
    26 => 0.48,  # oil
    27 => 0.67,  # gas
    38 => 0.50,  # sulfur
    65 => 0.50,  # urea
    67 => 0.50,  # DAP
    70 => 0.50,  # ammonia
)

function build_allshocks_sf(J, N)
    A = ones(J, N)
    kh3 = ones(N, J, N)  # destination, sector, source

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

    for i in 1:N, j in 1:J
        kh3[i, j, i] = 1.0
    end

    for (j, f) in ACUT, i in GULF
        A[j, i] *= f
    end

    return A, reshape(kh3, J * N, N), kh3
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
    onesA = ones(inputs.J, inputs.N)
    onesK = ones(inputs.J * inputs.N, inputs.N)
    zeroS = 0.0 .* inputs.Sn

    @printf(
        "dims J=%d N=%d | theta oil=%.2f gas=%.2f refined=%.2f sulfur=%.2f urea=%.2f DAP=%.2f ammonia=%.2f\n",
        inputs.J, inputs.N,
        1 / inputs.T[26], 1 / inputs.T[27], 1 / inputs.T[64], 1 / inputs.T[38],
        1 / inputs.T[65], 1 / inputs.T[67], 1 / inputs.T[70],
    )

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

    println("\n=== SF baseline_noS (Sn=0) ===")
    VAjn0 = inputs.B .* inputs.GO_adjusted
    b0 = solve_counterfactual_gpu_sf(
        mk_sf((X0 = inputs.X0, Din = inputs.Din, VAn = inputs.VAn,
               VAjn = VAjn0, A = onesA, kh = onesK));
        tol = GATE_TOL,
        maxiters = 5000,
        outer_damp = OUTER_DAMP,
        inner_tol = INNER_TOL,
    )

    VAjn_ref = b0.va_new
    VAn_ref = vec(sum(VAjn_ref, dims = 1))
    base = (X0 = b0.expenditures, Din = b0.trade_shares, VAn = VAn_ref, VAjn = VAjn_ref)

    println("\n=== SF no-shock reference ===")
    bns = solve_counterfactual_gpu_sf(
        mk_sf((X0 = base.X0, Din = base.Din, VAn = base.VAn,
               VAjn = base.VAjn, A = onesA, kh = onesK));
        tol = GATE_TOL,
        maxiters = 2500,
        outer_damp = OUTER_DAMP,
        inner_tol = INNER_TOL,
    )
    @printf(
        "SF gate max |W-1| = %.6e  max |price-1| = %.6e\n",
        maximum(abs.(bns.W .- 1.0)),
        maximum(abs.(bns.prices .- 1.0)),
    )

    A_hat, kh, kh3 = build_allshocks_sf(inputs.J, inputs.N)
    println("\n=== SF full shock (kappa + A_hat) ===")
    vals = sort(unique(vec(kh3)))
    println("kappa values: ", vals)
    println("A_hat cuts: ", sort(collect(ACUT)))

    s = solve_counterfactual_gpu_sf(
        mk_sf((X0 = base.X0, Din = base.Din, VAn = base.VAn,
               VAjn = base.VAjn, A = A_hat, kh = kh));
        tol = GATE_TOL,
        maxiters = 5000,
        outer_damp = OUTER_DAMP,
        inner_tol = SHOCK_INNER_TOL,
    )

    price_change = s.prices ./ bns.prices .- 1.0
    output_change = s.go_new ./ max.(bns.go_new, 1e-9) .- 1.0
    cpi(pf) = vec(prod(pf .^ inputs.alphas, dims = 1))
    welfare_pct = (vec(s.income_hat) ./ (cpi(s.prices) ./ cpi(bns.prices)) .- 1.0) .* 100

    nongulf = setdiff(1:inputs.N, GULF)
    println("\nPRICE response, non-Gulf countries:")
    for (j, nm) in [(26, "oil"), (27, "gas"), (64, "refined"), (65, "urea"),
                    (67, "DAP"), (70, "ammonia"), (38, "sulfur")]
        @printf(
            "  %-8s median %+8.2f%%  p90 %+8.2f%%  A_hat %.2f  theta %.2f\n",
            nm, 100 * median(price_change[j, nongulf]),
            100 * quantile(price_change[j, nongulf], 0.9),
            get(ACUT, j, 1.0), 1 / inputs.T[j],
        )
    end

    imp = [("CHN", 34), ("IND", 73), ("JPN", 82), ("KOR", 87),
           ("DEU", 44), ("USA", 157), ("IRN", 75), ("SAU", 133)]
    println("\nMajor importer prices:")
    for (j, nm) in [(26, "oil"), (27, "gas"), (65, "urea"), (67, "DAP")]
        println(nm, ":")
        for (iso, n) in imp
            @printf("  %-4s %+8.2f%%\n", iso, 100 * price_change[j, n])
        end
    end

    println("\nReal income welfare (%):")
    for (iso, n) in imp
        @printf("  %-4s %+8.3f%%\n", iso, welfare_pct[n])
    end

    resdir = joinpath(project_root, "results")
    isdir(resdir) || mkdir(resdir)
    writedlm(joinpath(resdir, "gloria_sf_price_change.txt"), price_change)
    writedlm(joinpath(resdir, "gloria_sf_output_change.txt"), output_change)
    writedlm(joinpath(resdir, "gloria_sf_welfare_pct.txt"), welfare_pct)
    writedlm(joinpath(resdir, "gloria_sf_baseline_income.txt"), VAn_ref)
    writedlm(joinpath(resdir, "gloria_sf_alphas.txt"), inputs.alphas)
    println("\nwrote results/gloria_sf_{price_change,output_change,welfare_pct}.txt")
    println("DONE_SF")
end

main()
