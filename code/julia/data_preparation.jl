using DelimitedFiles, LinearAlgebra

function load_raw_data(data_path = joinpath(project_root, "data", "model_inputs"))
    println("Loading processed data files from $(data_path).")

    println("  - Loading trade flows and processed matrices.")
    xbilat_base = Matrix{Float64}(readdlm(joinpath(data_path, "trade.txt")))
    GO          = Matrix{Float64}(readdlm(joinpath(data_path, "GO.txt")))
    B           = Matrix{Float64}(readdlm(joinpath(data_path, "B.txt")))
    G           = Matrix{Float64}(readdlm(joinpath(data_path, "IO.txt")))
    T_raw       = Matrix{Float64}(readdlm(joinpath(data_path, "T_raw.txt")))

    println("Processed data loading completed successfully!")

    return (
        xbilat_base = xbilat_base,
        GO = GO,
        B = B,
        G = G,
        T_raw = T_raw
    )
end

function _legacy_shock_builder_error(name)
    error(
        string(
            name,
            " is superseded for the GLORIA-SF Nature Food paper. ",
            "Use gloria_run_sf_stages.jl build_stage1_sf/build_stage2_sf/build_stage3_sf instead; ",
            "those builders use the 124-sector GLORIA-SF split, ACUT_STAGE2 = ",
            "(oil=0.48, gas=0.67, sulfur/urea/DAP/ammonia=0.50), ",
            "and the Stage III five-source persistent surcharge."
        )
    )
end


function prepare_equilibrium_data(raw_data)
    println("Processing equilibrium data.")

    (; xbilat_base, GO, B, G, T_raw) = raw_data

    # =============================================================================
    # BLOCK 1: BASIC PARAMETERS AND DIMENSIONS
    # =============================================================================
    println("  - Setting up basic parameters.")

    J, N = size(GO)
    Jt = size(T_raw, 1)
    Jnt = J - Jt

    println("    Detected dimensions: J=$J, N=$N, Jt=$Jt (tradable), Jnt=$Jnt (non-tradable)")

    @assert size(B) == (J, N) "B has wrong size: $(size(B))"
    @assert size(G) == (J * N, J) "G has wrong size: $(size(G))"
    @assert size(xbilat_base) == (Jt * N, N) "trade.txt has wrong size: $(size(xbilat_base))"

    # =============================================================================
    # BLOCK 2: TRADE ELASTICITY PARAMETERS (T)
    # =============================================================================
    println("  - Processing trade elasticity parameters.")

    T = vcat(
        1.0 ./ T_raw,
        fill(1.0 / 8.22, Jnt, 1)
    )

    println("    T dimension: $(size(T)) [expected: ($J, 1)]")

    # =============================================================================
    # BLOCK 3: BILATERAL TRADE MATRIX CONSTRUCTION (xbilat)
    # =============================================================================
    println("  - Constructing bilateral trade matrix.")

    # Extend trade matrix to include non-tradable sectors
    xbilat_base_extended = vcat(xbilat_base, zeros(Jnt * N, N))

    # No tariff wedge at all
    xbilat_international = xbilat_base_extended

    # Compute total exports by sector and source country
    x_dom = zeros(J, N)
    for j in 1:J
        sector_trade = xbilat_international[1 + (j - 1) * N : j * N, :]
        x_dom[j, :] = vec(sum(sector_trade, dims = 1))
    end

    # Ensure gross output is at least as large as exports
    GO_adjusted = max.(GO, x_dom)

    # Domestic sales
    domsales = GO_adjusted - x_dom

    # Put domestic sales on the diagonal
    domestic_trade_matrix = zeros(J * N, N)
    domsales_transposed = domsales'

    for j in 1:J
        sector_domestic = diagm(domsales_transposed[:, j])
        domestic_trade_matrix[1 + (j - 1) * N : j * N, :] = sector_domestic
    end

    # Final bilateral trade matrix
    xbilat = domestic_trade_matrix + xbilat_international

    println("    xbilat dimension: $(size(xbilat)) [expected: ($(J * N), $N)]")

    # =============================================================================
    # BLOCK 4: TRADE SHARE CALCULATION (Din)
    # =============================================================================
    println("  - Calculating bilateral trade shares.")

    row_totals = vec(sum(xbilat, dims = 2))
    total_expenditure = row_totals * ones(1, N)

    Din = xbilat ./ total_expenditure

    zero_expenditure_rows = findall(x -> x == 0.0, row_totals)
    for i in zero_expenditure_rows
        Din[i, :] .= 0.0
        dest_country = mod(i - 1, N) + 1
        Din[i, dest_country] = 1.0
    end

    # =============================================================================
    # BLOCK 5: TRADE SURPLUS CALCULATION (Sn)
    # =============================================================================
    println("  - Calculating trade surplus by country.")

    # No tariff wedge, so xbilat is already factor-cost trade
    xbilat_factor_cost = xbilat

    M = zeros(J, N)
    E = zeros(J, N)

    for j in 1:J
        sector_trade = xbilat_factor_cost[1 + N * (j - 1) : N * j, :]
        M[j, :] = vec(sum(sector_trade, dims = 2))
        E[j, :] = vec(sum(sector_trade, dims = 1))
    end

    Sn = sum(E, dims = 1)' - sum(M, dims = 1)'

    # =============================================================================
    # BLOCK 6: VALUE ADDED CALCULATION (VAn)
    # =============================================================================
    println("  - Calculating value added by country.")

    VAjn = GO_adjusted .* B
    VAn = sum(VAjn, dims = 1)'

    # =============================================================================
    # BLOCK 7: INTERMEDIATE VARIABLES FOR FINAL DEMAND (X0, num)
    # =============================================================================
    println("  - Calculating intermediate variables.")

    A = sum(xbilat', dims = 1)
    X0 = zeros(J, N)

    for j in 1:J
        X0[j, :] = A[1 + N * (j - 1) : N * j]
    end

    num = zeros(J, N)
    intermediate_inputs = zeros(J, N)

    for n in 1:N
        irow = 1 + J * (n - 1) : J * n
        io_coeffs = G[irow, :]
        intermediate_inputs[:, n] = io_coeffs * ((1 .- B[:, n]) .* E[:, n])
        num[:, n] = X0[:, n] - intermediate_inputs[:, n]
    end

    # =============================================================================
    # BLOCK 8: FINAL DEMAND SHARES CALCULATION (alphas)
    # =============================================================================
    println("  - Calculating final demand expenditure shares.")

    denominator = VAn' - Sn'

    alphas = num ./ (ones(J, 1) * denominator)
    alphas[alphas .< 0] .= 0.0
    alphas = alphas ./ (ones(J, 1) * sum(alphas, dims = 1))
    alphas[.!isfinite.(alphas)] .= 0.0

    println("Data processing completed successfully!")

    return (
        Din = Din,
        T = T,
        B = B,
        G = G,
        alphas = alphas,
        VAn = VAn,
        Sn = Sn,

        J = J,
        N = N,

        X0 = X0,
        num = num,
        xbilat = xbilat,
        GO_adjusted = GO_adjusted
    )
end














