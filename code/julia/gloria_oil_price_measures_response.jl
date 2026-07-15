# Import-CES upstream price measures for the IEA-calibrated response scenarios.
# Same measures and tolerances as gloria_oil_price_measures.jl so that the
# world fixed-import CES indices are directly comparable to the published
# stage1/stage2 values (28.25% / 39.28% for oil).

project_root = normpath(joinpath(@__DIR__, "..", ".."))

include(joinpath(@__DIR__, "data_preparation.jl"))
include(joinpath(@__DIR__, "function_gpu_sf.jl"))
include(joinpath(@__DIR__, "gloria_shock_indices.jl"))

using DelimitedFiles
using LinearAlgebra
using Printf
using Statistics

const GATE_TOL = 5e-3
const INNER_TOL = 5e-5
const SHOCK_INNER_TOL = 5e-5
const OUTER_DAMP = 0.03
const MAXITERS = 2500
const PRICE_PRODUCTS = [
    (26, "Oil"),
    (27, "Gas"),
    (38, "Sulfur"),
    (65, "Urea"),
    (67, "DAP_MAP"),
    (70, "Ammonia"),
]

const ACUT_STAGE2 = Dict(
    26 => 0.48, 27 => 0.67, 38 => 0.50, 65 => 0.50, 67 => 0.50, 70 => 0.50,
)
const NONGULF_PRODUCERS = [26, 31, 34, 59, 83, 109, 112, 115, 131, 157]
const OIL_SECTOR = 26
const IEA_SURGE = 1.078

function init_stage_shocks(J, N)
    A = ones(J, N)
    kh3 = ones(N, J, N)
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

function build_stage1_respIEA(J, N)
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
    for i in NONGULF_PRODUCERS
        A[OIL_SECTOR, i] *= IEA_SURGE
    end
    return finalize_stage_shocks(A, kh3, J, N)
end

function build_stage2_respIEA(J, N)
    A, kh, kh3 = build_stage1_respIEA(J, N)
    for (j, f) in ACUT_STAGE2, i in GULF
        A[j, i] *= f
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

function unit_cost_hat(W, pf, inputs)
    J = inputs.J
    N = inputs.N
    G3 = permutedims(reshape(inputs.G, J, N, J), (1, 3, 2))
    lp = log.(max.(pf, 1e-12))
    tmp = zeros(J, N)
    for n in 1:N, j in 1:J
        tmp[j, n] = dot(view(G3, :, j, n), view(lp, :, n))
    end
    return exp.(inputs.B .* log.(max.(W, 1e-7)) .+ (1 .- inputs.B) .* tmp)
end

function ces_price(route_hat::Vector{Float64}, weights::Vector{Float64}, theta::Float64)
    sw = sum(weights)
    if sw <= 0.0
        return NaN
    end
    w = weights ./ sw
    val = sum(w .* (max.(route_hat, 1e-12) .^ (-theta)))
    return val > 0.0 ? val ^ (-1.0 / theta) : Inf
end

function weighted_price(route_hat::Vector{Float64}, weights::Vector{Float64})
    sw = sum(weights)
    if sw <= 0.0
        return NaN
    end
    return sum((weights ./ sw) .* route_hat)
end

function write_product_measures!(io, tag, s, bns, base, A_hat, kh3, inputs)
    J = inputs.J
    N = inputs.N
    Din3 = reshape(base.Din, N, J, N)
    Dinp3 = reshape(s.trade_shares, N, J, N)
    c = unit_cost_hat(s.W, s.prices, inputs)
    c0 = unit_cost_hat(bns.W, bns.prices, inputs)

    for (prod, pname) in PRICE_PRODUCTS
        theta = 1.0 / inputs.T[prod]
        for n in 1:N
            route_hat = zeros(N)
            for i in 1:N
                route_hat[i] = (c[prod, i] * kh3[n, prod, i] / A_hat[prod, i]) / c0[prod, i]
            end

            foreign = [i for i in 1:N if i != n && Din3[n, prod, i] > 0.0]
            gulf_foreign = [i for i in GULF if i != n && Din3[n, prod, i] > 0.0]

            import_hat = isempty(foreign) ? NaN :
                ces_price(route_hat[foreign], vec(Din3[n, prod, foreign]), theta)
            baseline_weighted_hat = isempty(foreign) ? NaN :
                weighted_price(route_hat[foreign], vec(Din3[n, prod, foreign]))
            post_weighted_hat = isempty(foreign) ? NaN :
                weighted_price(route_hat[foreign], vec(Dinp3[n, prod, foreign]))
            gulf_hat = isempty(gulf_foreign) ? NaN :
                ces_price(route_hat[gulf_foreign], vec(Din3[n, prod, gulf_foreign]), theta)

            base_import_share = sum(Din3[n, prod, foreign])
            base_gulf_total_share = sum(Din3[n, prod, gulf_foreign])
            base_gulf_import_share = base_import_share > 0.0 ?
                base_gulf_total_share / base_import_share : NaN
            max_kappa_gulf = isempty(gulf_foreign) ? NaN :
                maximum([kh3[n, prod, i] for i in gulf_foreign])

            composite_hat = s.prices[prod, n] / bns.prices[prod, n]
            @printf(io,
                "%s,%d,%s,%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n",
                tag, prod, pname, n,
                100 * (composite_hat - 1.0),
                100 * (import_hat - 1.0),
                100 * (baseline_weighted_hat - 1.0),
                100 * (post_weighted_hat - 1.0),
                100 * (gulf_hat - 1.0),
                base_import_share,
                base_gulf_total_share,
                base_gulf_import_share,
                max_kappa_gulf,
            )
        end
    end
end

function main()
    inputs = load_gloria_inputs()
    resdir = joinpath(project_root, "results")
    out = joinpath(resdir, "gloria_sf_oil_price_measures_response.csv")
    if isfile(out)
        println("ALL_MEASURES_RESPONSE_DONE")
        return
    end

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

    println("\n=== baseline_noS (Sn=0) ===")
    b0 = solve_counterfactual_gpu_sf(
        mk_sf((X0 = inputs.X0, Din = inputs.Din, VAn = inputs.VAn,
               VAjn = VAjn0, A = onesA, kh = onesK));
        tol = GATE_TOL, maxiters = MAXITERS,
        outer_damp = OUTER_DAMP, inner_tol = INNER_TOL,
    )
    VAjn_ref = b0.va_new
    VAn_ref = vec(sum(VAjn_ref, dims = 1))
    base = (X0 = b0.expenditures, Din = b0.trade_shares, VAn = VAn_ref, VAjn = VAjn_ref)

    println("\n=== no-shock reference ===")
    bns = solve_counterfactual_gpu_sf(
        mk_sf((X0 = base.X0, Din = base.Din, VAn = base.VAn,
               VAjn = base.VAjn, A = onesA, kh = onesK));
        tol = GATE_TOL, maxiters = MAXITERS,
        outer_damp = OUTER_DAMP, inner_tol = INNER_TOL,
    )

    tmp = out * ".tmp"
    open(tmp, "w") do io
        println(io,
            "stage,sector,product,country_index,composite_pf_pct,import_ces_pct," *
            "baseline_import_weighted_pct,post_import_weighted_pct,gulf_source_ces_pct," *
            "baseline_import_share,baseline_gulf_total_share,baseline_gulf_import_share,max_kappa_gulf")
        for (tag, builder) in [("stage2_respIEA", build_stage2_respIEA)]
            A_hat, kh, kh3 = builder(inputs.J, inputs.N)
            println("\n=== $(tag) ===")
            s = solve_counterfactual_gpu_sf(
                mk_sf((X0 = base.X0, Din = base.Din, VAn = base.VAn,
                       VAjn = base.VAjn, A = A_hat, kh = kh));
                tol = GATE_TOL, maxiters = MAXITERS,
                outer_damp = OUTER_DAMP, inner_tol = SHOCK_INNER_TOL,
            )
            write_product_measures!(io, tag, s, bns, base, A_hat, kh3, inputs)
        end
    end
    mv(tmp, out; force = true)

    println("\nwrote $(out)")
    println("DONE_MEASURES_RESPONSE")
end

main()
