# Paired high-precision GLORIA-SF runs for the Stage II policy figure:
# no response and the oil-release response, with a shared baseline.
#
# Response design (calibrated to the actual March 2026 policy reaction):
#   Stages I & II: coordinated emergency stock release + non-Gulf supply surge.
#     IEA collective release ~2.5-3 mb/d (IEA 2026-03-11; Birol) plus ~0.5-1 mb/d
#     non-Gulf production growth (IEA OMR Apr/Jun 2026) = ~3.5 mb/d = 3.5% of the
#     ~107 mb/d pre-conflict world supply. Implemented as oil-sector A x 1.078 in
#     the top-10 non-Gulf producers (44.8% of world oil GO): 0.448 x 7.8% = 3.5%.

project_root = normpath(joinpath(@__DIR__, "..", ".."))

include(joinpath(@__DIR__, "data_preparation.jl"))
include(joinpath(@__DIR__, "function_gpu_sf.jl"))
include(joinpath(@__DIR__, "gloria_shock_indices.jl"))

using DelimitedFiles
using Printf
using Statistics

const GATE_TOL = 5e-5
const INNER_TOL = 1e-5
const SHOCK_INNER_TOL = 1e-5
const OUTER_DAMP = 0.03
const MAXITERS = 3500

const ACUT_STAGE2 = Dict(
    26 => 0.48, 27 => 0.67, 38 => 0.50, 65 => 0.50, 67 => 0.50, 70 => 0.50,
)
# Top-10 non-Gulf oil producers by GLORIA oil GO: BRA CAN CHN GBR KAZ MYS NGA NOR RUS USA
const NONGULF_PRODUCERS = [26, 31, 34, 59, 83, 109, 112, 115, 131, 157]
const OIL_SECTOR = 26
const IEA_SURGE = 1.078   # oil A multiplier: 0.448 world-GO share x 7.8% = +3.5% world supply

function init_stage_shocks(J, N)
    A = ones(J, N)
    kh3 = ones(N, J, N)
    return A, kh3
end

function finalize_stage_shocks(A, kh3, J, N)
    for i in 1:N, j in 1:J
        kh3[i, j, i] = 1.0
    end
    return A, reshape(kh3, J * N, N), kh3
end

function stage1!(A, kh3, J, N)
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
end

function stage2!(A, kh3, J, N)
    stage1!(A, kh3, J, N)
    for (j, f) in ACUT_STAGE2, i in GULF
        A[j, i] *= f
    end
end

function stage3!(A, kh3, J, N)
    for i in SRC_LONG, j in CORE_ENERGY_FERT, n in 1:N
        n == i && continue
        kh3[n, j, i] *= 1.03
    end
end

resp_iea!(A) = (for i in NONGULF_PRODUCERS; A[OIL_SECTOR, i] *= IEA_SURGE; end)

function build(J, N, stage!, resp!)
    A, kh3 = init_stage_shocks(J, N)
    stage!(A, kh3, J, N)
    resp! !== nothing && resp!(A)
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

    # (tag, stage builder, response overlay, warm-start reference tags in
    # preference order; first tag with a saved W wins)
    # The final manuscript reports only the Stage II oil-release response.
    scenarios = [
        ("stage2_hp_none", stage2!, nothing, String[]),
        ("stage2_hp_respIEA", stage2!, resp_iea!, ["stage2_hp_none"]),
    ]
    todo = [(tag, s, r, w) for (tag, s, r, w) in scenarios
            if !isfile(joinpath(resdir, "gloria_sf_$(tag)_price_change.txt"))]
    if isempty(todo)
        println("ALL_PAIRED_DONE")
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

    println("\n=== SF baseline_noS (Sn=0) ===")
    base_W_file = joinpath(resdir, "gloria_sf_hp_baseline_W.txt")
    base_W_init = isfile(base_W_file) ? Matrix{Float64}(readdlm(base_W_file)) : nothing
    b0 = solve_counterfactual_gpu_sf(
        mk_sf((X0 = inputs.X0, Din = inputs.Din, VAn = inputs.VAn,
               VAjn = VAjn0, A = onesA, kh = onesK));
        tol = GATE_TOL, maxiters = MAXITERS,
        outer_damp = OUTER_DAMP, inner_tol = INNER_TOL,
        W_initial = base_W_init,
    )
    writedlm(base_W_file, b0.W)
    VAjn_ref = b0.va_new
    VAn_ref = vec(sum(VAjn_ref, dims = 1))
    base = (X0 = b0.expenditures, Din = b0.trade_shares, VAn = VAn_ref, VAjn = VAjn_ref)

    println("\n=== SF no-shock reference ===")
    bns = solve_counterfactual_gpu_sf(
        mk_sf((X0 = base.X0, Din = base.Din, VAn = base.VAn,
               VAjn = base.VAjn, A = onesA, kh = onesK));
        tol = GATE_TOL, maxiters = MAXITERS,
        outer_damp = OUTER_DAMP, inner_tol = INNER_TOL,
    )
    @printf("no-shock max |W-1| %.4e |price-1| %.4e\n",
        maximum(abs.(bns.W .- 1.0)), maximum(abs.(bns.prices .- 1.0)))

    nongulf = setdiff(1:inputs.N, GULF)
    Wfile(tag) = joinpath(resdir, "gloria_sf_$(tag)_W.txt")
    pfile(tag) = joinpath(resdir, "gloria_sf_$(tag)_pf.txt")
    for (tag, stage!, resp!, warmref) in todo
        A_hat, kh, kh3 = build(inputs.J, inputs.N, stage!, resp!)
        println("\n=== SF $(tag) ===")
        println("kappa: ", sort(unique(vec(kh3))), "  A: ", sort(unique(vec(A_hat))))
        W_init = nothing
        pf_init = ones(inputs.J, inputs.N)
        for ref in warmref
            if isfile(Wfile(ref))
                W_init = Matrix{Float64}(readdlm(Wfile(ref)))
                pf_init = isfile(pfile(ref)) ? Matrix{Float64}(readdlm(pfile(ref))) : pf_init
                println("  warm start from $(ref)")
                break
            end
        end
        if W_init === nothing
            for ref in warmref
                pc = joinpath(resdir, "gloria_sf_$(ref)_price_change.txt")
                if isfile(pc)
                    pf_init = 1.0 .+ Matrix{Float64}(readdlm(pc))
                    println("  pf warm start reconstructed from $(ref) price change")
                    break
                end
            end
        end
        t0 = time()
        s = solve_counterfactual_gpu_sf(
            mk_sf((X0 = base.X0, Din = base.Din, VAn = base.VAn,
                   VAjn = base.VAjn, A = A_hat, kh = kh));
            tol = GATE_TOL, maxiters = MAXITERS,
            outer_damp = OUTER_DAMP, inner_tol = SHOCK_INNER_TOL,
            W_initial = W_init, pf_initial = pf_init,
        )
        @printf("  solve time %.1f min\n", (time() - t0) / 60)
        writedlm(Wfile(tag), s.W)
        writedlm(pfile(tag), s.prices)
        price_change = s.prices ./ bns.prices .- 1.0
        writedlm(joinpath(resdir, "gloria_sf_$(tag)_price_change.txt"), price_change)
        @printf("  oil med %+7.3f%%  gas med %+7.3f%%  urea med %+7.3f%%\n",
            100 * median(price_change[26, nongulf]),
            100 * median(price_change[27, nongulf]),
            100 * median(price_change[65, nongulf]))
    end
    println("DONE_SF_PAIRED")
end

main()
