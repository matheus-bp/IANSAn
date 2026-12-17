#=
feautrier.jl — Feautrier solution of the radiative transfer equation
in a static, plane-parallel, semi-infinite (or finite) atmosphere.

Two solvers:

  feautrier_scattering  — full block-tridiagonal Feautrier solve of the
                          coherent-scattering / two-level-atom problem
                              S = (1-ε) J + ε B
                          (angles coupled through J; solved directly, no iteration)

  feautrier_formal      — scalar "formal solution" for one ray when S is given
                          (the building block of ALI / Λ-iteration schemes)

Equation solved, for μ ∈ (0,1]:
    μ² d²u/dτ² = u - S,     u = ½[I(+μ) + I(-μ)],   J = Σ_i w_i u_i
Boundary conditions (second-order accurate, Auer 1967):
    top    (τ=τ₁):  μ du/dτ = u - I_inc            (I_inc = incident intensity, default 0)
    bottom (τ=τ_D): μ du/dτ = I⁺ - u,  I⁺ = B + μ dB/dτ   (diffusion approximation)

Only Base Julia + LinearAlgebra is used.
=#

using LinearAlgebra

# ---------------------------------------------------------------------------
# Gauss–Legendre quadrature on [0,1] (half-range), weights sum to 1
# ---------------------------------------------------------------------------
function gauss_legendre_half(n::Int)
    x = zeros(n); w = zeros(n)
    for i in 1:n
        z = cos(π * (i - 0.25) / (n + 0.5))          # initial guess
        for _ in 1:100
            p0, p1 = 1.0, z                          # Legendre recurrence
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
            end
            dp = n * (z * p1 - p0) / (z^2 - 1)
            dz = p1 / dp
            z -= dz
            abs(dz) < 1e-15 && break
        end
        p0, p1 = 1.0, z
        for k in 2:n
            p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
        end
        dp = n * (z * p1 - p0) / (z^2 - 1)
        x[i] = z
        w[i] = 2 / ((1 - z^2) * dp^2)
    end
    # map [-1,1] → [0,1]; normalise so that ∫₀¹ dμ = 1
    μ = @. 0.5 * (x + 1)
    wμ = 0.5 .* w
    p = sortperm(μ)
    return μ[p], wμ[p]
end

# ---------------------------------------------------------------------------
# Block-tridiagonal Feautrier solver for S = (1-ε)J + εB
# ---------------------------------------------------------------------------
"""
    feautrier_scattering(τ, B, ε; nμ=4, I_inc=0.0, dBdτ_bottom=nothing)

Solve the two-level-atom / coherent-scattering problem on the depth grid `τ`
(strictly increasing, τ[1] at the surface). `B` (Planck function) and `ε`
(thermalisation / photon destruction probability) may be scalars or vectors
over depth.

Returns a NamedTuple `(u, J, S, μ, w, I_emergent)` where `u` is D×nμ.
"""
function feautrier_scattering(τ::AbstractVector, B, ε;
                              nμ::Int = 4, I_inc = 0.0, dBdτ_bottom = nothing)
    D  = length(τ)
    @assert D ≥ 3 "need at least 3 depth points"
    @assert all(diff(τ) .> 0) "τ must be strictly increasing"
    Bv = B isa Number ? fill(float(B), D) : collect(float.(B))
    εv = ε isa Number ? fill(float(ε), D) : collect(float.(ε))

    μ, w = gauss_legendre_half(nμ)
    N  = nμ
    Id = Matrix{Float64}(I, N, N)
    one_wT = ones(N) * w'                      # N×N matrix: (1 wᵀ) u = J·1

    # Depth increments
    Δh = diff(τ)                               # Δτ_{d+1/2}, length D-1

    # Storage for forward elimination
    Dm = Vector{Matrix{Float64}}(undef, D)     # D_d matrices
    vv = Vector{Vector{Float64}}(undef, D)     # v_d vectors

    # Bottom incoming intensity from the diffusion approximation
    dBdτ = dBdτ_bottom === nothing ?
           (Bv[D] - Bv[D-1]) / Δh[D-1] : float(dBdτ_bottom)
    Iplus = Bv[D] .+ μ .* dBdτ

    Aprev = zeros(N, N)                        # A_d of current row
    Dprev = zeros(N, N)
    vprev = zeros(N)

    for d in 1:D
        if d == 1
            # top boundary:  (1 + 2μ/Δτ + 2μ²/Δτ²) u₁ − (2μ²/Δτ²) u₂ = S₁ + (2μ/Δτ) I_inc
            Δ  = Δh[1]
            c  = @. 2μ^2 / Δ^2
            b  = @. 1 + 2μ / Δ + c
            Am = zeros(N, N)
            Cm = Diagonal(c)
            Bm = Diagonal(b) - (1 - εv[1]) * one_wT
            L  = εv[1] * Bv[1] .+ (2 .* μ ./ Δ) .* I_inc
        elseif d == D
            # bottom boundary: −(2μ²/Δτ²) u_{D-1} + (1 + 2μ/Δτ + 2μ²/Δτ²) u_D = S_D + (2μ/Δτ) I⁺
            Δ  = Δh[D-1]
            a  = @. 2μ^2 / Δ^2
            b  = @. 1 + 2μ / Δ + a
            Am = Diagonal(a)
            Cm = zeros(N, N)
            Bm = Diagonal(b) - (1 - εv[D]) * one_wT
            L  = εv[D] * Bv[D] .+ (2 .* μ ./ Δ) .* Iplus
        else
            Δm, Δp = Δh[d-1], Δh[d]
            Δc = 0.5 * (Δm + Δp)
            a  = @. μ^2 / (Δm * Δc)
            c  = @. μ^2 / (Δp * Δc)
            Am = Diagonal(a)
            Cm = Diagonal(c)
            Bm = Diagonal(1 .+ a .+ c) - (1 - εv[d]) * one_wT
            L  = εv[d] * Bv[d] * ones(N)
        end

        # Forward elimination:  T = B_d − A_d D_{d−1}
        T  = Matrix(Bm) - Am * Dprev
        F  = lu(T)
        Dd = d < D ? F \ Matrix(Cm) : zeros(N, N)
        vd = F \ (L .+ Am * vprev)

        Dm[d] = Dd; vv[d] = vd
        Dprev, vprev = Dd, vd
    end

    # Back-substitution
    u = zeros(D, N)
    u[D, :] = vv[D]
    for d in D-1:-1:1
        u[d, :] = Dm[d] * u[d+1, :] .+ vv[d]
    end

    J = u * w
    S = (1 .- εv) .* J .+ εv .* Bv
    # At the surface I(−μ) = I_inc, so I(+μ) = 2u − I_inc
    I_emergent = 2 .* u[1, :] .- I_inc
    return (u = u, J = J, S = S, μ = μ, w = w, I_emergent = I_emergent)
end

# ---------------------------------------------------------------------------
# Scalar formal solution for one ray, S known (Thomas algorithm)
# ---------------------------------------------------------------------------
"""
    feautrier_formal(τ, S, μ; I_inc=0.0, Iplus_bottom=S[end])

Return u(τ) for a single direction μ given the source function S(τ).
"""
function feautrier_formal(τ::AbstractVector, S::AbstractVector, μ::Real;
                          I_inc = 0.0, Iplus_bottom = S[end])
    D  = length(τ)
    Δh = diff(τ)
    a = zeros(D); b = zeros(D); c = zeros(D); L = float.(copy(S))

    Δ = Δh[1]
    c[1] = 2μ^2 / Δ^2;  b[1] = 1 + 2μ / Δ + c[1];  L[1] += 2μ / Δ * I_inc
    for d in 2:D-1
        Δm, Δp = Δh[d-1], Δh[d]; Δc = 0.5 * (Δm + Δp)
        a[d] = μ^2 / (Δm * Δc);  c[d] = μ^2 / (Δp * Δc);  b[d] = 1 + a[d] + c[d]
    end
    Δ = Δh[D-1]
    a[D] = 2μ^2 / Δ^2;  b[D] = 1 + 2μ / Δ + a[D];  L[D] += 2μ / Δ * Iplus_bottom

    Dd = zeros(D); v = zeros(D)
    for d in 1:D
        den = b[d] - (d > 1 ? a[d] * Dd[d-1] : 0.0)
        Dd[d] = c[d] / den
        v[d]  = (L[d] + (d > 1 ? a[d] * v[d-1] : 0.0)) / den
    end
    u = zeros(D); u[D] = v[D]
    for d in D-1:-1:1
        u[d] = Dd[d] * u[d+1] + v[d]
    end
    return u
end

# ---------------------------------------------------------------------------
# Demo / test: the √ε law  — S(0) = √ε · B for a semi-infinite isothermal atmosphere
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    τ = vcat(0.0, 10 .^ range(-6, 6; length = 120))
    B = 1.0
    println("  ε        S(0)/B     √ε        ratio")
    for ε in (1e-2, 1e-4, 1e-6)
        local sol = feautrier_scattering(τ, B, ε; nμ = 6)
        println(rpad(string(ε), 8), "  ",
                rpad(round(sol.S[1], sigdigits = 6), 10), " ",
                rpad(round(sqrt(ε), sigdigits = 6), 9), " ",
                round(sol.S[1] / sqrt(ε), sigdigits = 6))
    end

    # Check: formal solver reproduces the block solution when fed its S
    sol = feautrier_scattering(τ, B, 1e-4; nμ = 6)
    err = maximum(abs.(feautrier_formal(τ, sol.S, sol.μ[3]) .- sol.u[:, 3]) ./ sol.u[:, 3])
    println("\nformal vs block solve, max rel. difference: ", err)
end