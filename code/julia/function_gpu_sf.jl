# Specific-factors (SHORT-RUN, labor immobile across sectors) GPU solver.
# Each (sector j, country n) has its OWN fixed labor L_{j,n} and own wage W[j,n] (J x N matrix),
# vs the mobile-labor solver's single country wage. Verified spec (3-agent adversarial check):
#   cost:   lc = B.*log(W) + (1-B).*tmp                         (W is (J,N), replaces country broadcast)
#   sector LMC (fixed L): W_new[j,i] = (B*S)/VAjn = S/GO_adj    (S[j,i]=gross output, i=SOURCE; NO sum over j)
#   income: total_income[n] = sum_j W[j,n]*VAjn[j,n] - Sn[n]
#   numeraire: ONE scalar anchor for the whole J*N matrix; implemented by mean-normalizing W
#   no-shock: A=1,kappa=1 => W=1 (all j,n), pf=1   (regression gate)
#   welfare: income_hat_n = (sum_j W[j,n]*VAjn[j,n])/VAn[n];  real income = income_hat / CPI_hat
# Requires VAjn = B .* GO_adjusted (J,N) in params.  Names suffixed _sf to coexist with function_gpu.jl.
using CUDA, Tullio, LinearAlgebra, Statistics
using KernelAbstractions   # loads Tullio's KA/CUDA GPU backend; without it, mixed-ndims @tullio reductions fall back to scalar indexing
CUDA.allowscalar(false)

_sf_gpu(x, ::Type{T}) where {T} = CuArray(T.(x))

function _to_gpu_params_sf(params)
    Ttype = promote_type(
        eltype(params.T),
        eltype(params.B),
        eltype(params.G),
        eltype(params.Din),
        eltype(params.A_hat),
        eltype(params.kappa_hat),
        eltype(params.alphas),
        eltype(params.VAn),
        eltype(params.Sn),
        eltype(params.X0),
        eltype(params.VAjn)
    )

    J = params.J
    N = params.N

    T_gpu         = _sf_gpu(params.T, Ttype)
    B_gpu         = _sf_gpu(params.B, Ttype)
    G_gpu         = _sf_gpu(params.G, Ttype)
    Din_gpu       = _sf_gpu(params.Din, Ttype)
    A_hat_gpu     = _sf_gpu(params.A_hat, Ttype)
    kappa_hat_gpu = _sf_gpu(params.kappa_hat, Ttype)
    alphas_gpu    = _sf_gpu(params.alphas, Ttype)
    VAn_gpu       = _sf_gpu(vec(params.VAn), Ttype)
    Sn_gpu        = _sf_gpu(vec(params.Sn), Ttype)
    X0_gpu        = _sf_gpu(params.X0, Ttype)
    VAjn_gpu      = _sf_gpu(params.VAjn, Ttype)

    G3_gpu = permutedims(reshape(G_gpu, J, N, J), (1, 3, 2))
    Din3_gpu = reshape(Din_gpu, N, J, N)
    kappa_hat3_gpu = reshape(kappa_hat_gpu, N, J, N)
    # Fixed within a counterfactual; computing these once avoids repeated 3D GPU allocations.
    invT_gpu = vec(one(Ttype) ./ T_gpu)
    A_term_gpu = A_hat_gpu .^ reshape(invT_gpu, J, 1)
    kappa_term_gpu = kappa_hat3_gpu .^ (-reshape(invT_gpu, 1, J, 1))

    return (
        T = T_gpu,
        B = B_gpu,
        G = G_gpu,
        Din = Din_gpu,
        A_hat = A_hat_gpu,
        kappa_hat = kappa_hat_gpu,
        alphas = alphas_gpu,
        VAn = VAn_gpu,
        Sn = Sn_gpu,
        X0 = X0_gpu,
        VAjn = VAjn_gpu,
        G3 = G3_gpu,
        Din3 = Din3_gpu,
        kappa_hat3 = kappa_hat3_gpu,
        invT = invT_gpu,
        A_term = A_term_gpu,
        kappa_term = kappa_term_gpu,
        J = J,
        N = N
    )
end

const WFLOOR = 1.0e-7   # floor on sector wages so log(W) stays finite when a sector collapses

function dinprime_sf!(Dinp, c, pf, params)
    Din3 = params.Din3; invT = params.invT
    A_term = params.A_term; kappa_term = params.kappa_term
    J = params.J; N = params.N
    c_term     = c .^ (-reshape(invT, J, 1))
    pf_term    = pf .^ ( reshape(invT, J, 1))
    Dinp3 = reshape(Dinp, N, J, N)
    @tullio cuda=256 Dinp3[n,j,i] = Din3[n,j,i]*c_term[j,i]*A_term[j,i]*kappa_term[n,j,i]*pf_term[j,n]
    return Dinp
end

function price_update_sf(pf, params)
    W = params.W; T = params.T; B = params.B; G3 = params.G3
    Din3 = params.Din3; invT = params.invT
    A_term = params.A_term; kappa_term = params.kappa_term
    J = params.J; N = params.N
    lp = log.(pf)
    @tullio cuda=256 tmp[j,n] := G3[k,j,n] * lp[k,n]
    lc = B .* log.(max.(W, eltype(W)(WFLOOR))) .+ (one(eltype(pf)) .- B) .* tmp
    c = exp.(lc)
    c_term     = c .^ (-reshape(invT, J, 1))
    @tullio cuda=256 ces[n,j] := Din3[n,j,i]*c_term[j,i]*A_term[j,i]*kappa_term[n,j,i]
    pf_new = permutedims(ces .^ (-reshape(vec(T), 1, J)), (2, 1))
    return pf_new, c
end

function PH_solve_sf(params, pf_initial; tol=1e-5, maxiters=2000, damp=0.2)
    pf = copy(pf_initial); c = similar(pf_initial); resid = Inf
    for iter in 1:maxiters
        pf_new, c_new = price_update_sf(pf, params)
        all(isfinite.(pf_new)) || error("PH_solve_sf non-finite at iter $iter")
        pf_new = max.(pf_new, eltype(pf_new)(1e-12))
        resid = maximum(abs.(pf_new .- pf))
        d = eltype(pf)(damp)   # keep eltype stable: don't let Float64 damp promote Float32 pf
        pf = d .* pf_new .+ (one(eltype(pf)) - d) .* pf
        c .= c_new
        if resid < tol
            pf, c = price_update_sf(pf, params)
            return pf, c, (converged=true, resid=resid, iter=iter)
        end
    end
    pf, c = price_update_sf(pf, params)
    return pf, c, (converged=false, resid=resid, iter=maxiters)
end

function manual_PQ_sf(PQ, W, Dinp, params)
    alphas = params.alphas; B = params.B; G3 = params.G3
    VAjn = params.VAjn; Sn = params.Sn; J = params.J; N = params.N
    Dinp3 = reshape(Dinp, N, J, N)
    @tullio cuda=256 E_p[j,i] := PQ[j,n] * Dinp3[n,j,i]
    gap = (one(eltype(PQ)) .- B) .* E_p
    @tullio cuda=256 intermediate_inputs_p[k,n] := G3[k,j,n] * gap[j,n]
    total_income_p = reshape(vec(sum(W .* VAjn, dims=1)), 1, N) .- reshape(Sn, 1, N)
    PQ_new = intermediate_inputs_p .+ alphas .* total_income_p
    return PQ_new, total_income_p
end

function manual_PQ_solve_sf(W, Dinp, params, PQ_initial; tol=1e-3, maxiters=5000, damp=1.0)
    PQ = copy(PQ_initial); total_income_p = CUDA.zeros(eltype(PQ_initial), 1, params.N); resid = Inf
    for iter in 1:maxiters
        PQ_new, ti = manual_PQ_sf(PQ, W, Dinp, params)
        all(isfinite.(PQ_new)) || error("manual_PQ_solve_sf non-finite at iter $iter")
        PQ_new = max.(PQ_new, eltype(PQ_new)(1e-12))
        scale = max.(abs.(PQ), one(eltype(PQ)))
        resid = maximum(abs.(PQ_new .- PQ) ./ scale)
        d = eltype(PQ)(damp)   # keep eltype stable: don't let Float64 damp promote Float32 PQ
        PQ = d .* PQ_new .+ (one(eltype(PQ)) - d) .* PQ
        total_income_p .= ti
        if resid < tol
            PQ, total_income_p = manual_PQ_sf(PQ, W, Dinp, params)
            return PQ, total_income_p, (converged=true, resid=resid, iter=iter)
        end
    end
    PQ, total_income_p = manual_PQ_sf(PQ, W, Dinp, params)
    return PQ, total_income_p, (converged=false, resid=resid, iter=maxiters)
end

function LMC_sf(Xp, Dinp, params)
    B = params.B; VAjn = params.VAjn; J = params.J; N = params.N
    Dinp3 = reshape(Dinp, N, J, N)
    @tullio cuda=256 S[j,i] := Xp[j,n] * Dinp3[n,j,i]     # gross output of sector j in SOURCE i
    pos = VAjn .> zero(eltype(VAjn))
    W_new = ifelse.(pos, (B .* S) ./ max.(VAjn, eps(eltype(VAjn))), one(eltype(VAjn)))
    return max.(W_new, eltype(W_new)(WFLOOR))
end

function equilibrium_step_sf(W, params, pf_initial, PQ_initial, Dinp; inner_tol=1e-5)
    temp_params = merge(params, (W = W,))
    pf, c, info_pf = PH_solve_sf(temp_params, pf_initial; tol=inner_tol, maxiters=2000, damp=0.2)
    info_pf.converged || error("PH_solve_sf did not converge: resid=$(info_pf.resid)")
    dinprime_sf!(Dinp, c, pf, temp_params)
    all(isfinite.(Dinp)) || error("Dinp_sf non-finite")
    PQ, total_income_p, info_pq = manual_PQ_solve_sf(W, Dinp, params, PQ_initial; tol=inner_tol, maxiters=5000, damp=0.2)
    info_pq.converged || error("manual_PQ_solve_sf did not converge: resid=$(info_pq.resid)")
    W_new = LMC_sf(PQ, Dinp, temp_params)
    anchor = sum(W_new) / length(W_new)
    W_new = W_new ./ anchor                              # single scalar numeraire
    wage_residual = maximum(abs.(W_new .- W))
    return W_new, pf, PQ, total_income_p, wage_residual
end

function solve_counterfactual_gpu_sf(params; tol=1e-4, maxiters=1000,
        pf_initial=ones(params.J, params.N), PQ_initial=nothing, outer_damp=0.05,
        inner_tol=1e-5, W_initial=nothing)
    params_gpu = _to_gpu_params_sf(params)
    Ttype = eltype(params_gpu.VAn)
    if PQ_initial === nothing
        PQ_initial = hasproperty(params, :expenditure) ? params.expenditure :
                     (hasproperty(params, :X0) ? params.X0 : ones(params.J, params.N))
    end
    pf_initial_gpu = _sf_gpu(pf_initial, Ttype)
    PQ_initial_gpu = _sf_gpu(PQ_initial, Ttype)
    W0 = W_initial === nothing ? CUDA.ones(Ttype, params.J, params.N) :
         _sf_gpu(W_initial, Ttype)
    residual = Inf
    pf_eq = copy(pf_initial_gpu); Dinp_eq = copy(params_gpu.Din); PQ_eq = copy(PQ_initial_gpu)
    income_p = CUDA.zeros(Ttype, 1, params.N)
    for iter in 1:maxiters
        W_new, pf_eq, PQ_eq, income_p, residual =
            equilibrium_step_sf(W0, params_gpu, pf_initial_gpu, PQ_initial_gpu, Dinp_eq; inner_tol=inner_tol)
        println("outer iteration ", iter, ", residual = ", residual)
        flush(stdout)
        if residual < tol
            W0 = W_new; println("SF converged in ", iter, " iterations"); break
        end
        d = Ttype(outer_damp)
        W0 = exp.((one(Ttype) - d) .* log.(max.(W0, Ttype(WFLOOR))) .+
                  d .* log.(max.(W_new, Ttype(WFLOOR))))
        W0 = W0 ./ (sum(W0) / length(W0))
        pf_initial_gpu = pf_eq; PQ_initial_gpu = PQ_eq
        if iter % 10 == 0
            GC.gc(true)
            CUDA.reclaim()
        end
    end
    residual >= tol && error("SF outer iteration did not converge. residual=$residual")
    income_hat = vec(sum(W0 .* params_gpu.VAjn, dims=1)) ./ vec(params_gpu.VAn)   # country income hat
    Dinp3_eq = reshape(Dinp_eq, params_gpu.N, params_gpu.J, params_gpu.N)
    @tullio cuda=256 go_new_gpu[k,i] := PQ_eq[k,n] * Dinp3_eq[n,k,i]
    return (
        W = Array(W0), prices = Array(pf_eq), trade_shares = Array(Dinp_eq),
        expenditures = Array(PQ_eq), income_hat = Array(income_hat),
        va_new = Array(W0 .* params_gpu.VAjn),
        go_new = Array(go_new_gpu), converged = residual,
        baseline_VAn = params.VAn)
end
