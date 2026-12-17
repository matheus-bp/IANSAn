#=
feautrier_cmf.jl — Comoving-frame (CMF) Feautrier solution of line transfer
in a spherically symmetric, monotonically expanding wind (β-velocity law),
two-level atom, accelerated Λ-iteration (ALI), and the observed P Cygni profile.

Method
------
* p–z geometry (Hummer & Rybicki 1971): one ray per impact parameter p;
  NC "core" rays with p < 1 hit the photosphere, the others are tangent to a shell.
* CMF transfer equation to O(v/c) (Mihalas, Kunasz & Hummer 1975), along a ray:
      ∂v/∂z − γ ∂u/∂x = η − χu ,      ∂u/∂z − γ ∂v/∂x = −χv
  with u = ½(I⁺+I⁻), v = ½(I⁺−I⁻),  x = (ν−ν₀)/Δν_D  (comoving frame, Doppler units),
      γ(r,μ) = (v/r) [1 − μ² + μ² dln v/dln r]   (v in thermal-speed units, r in R_core)
* γ ≥ 0 for a monotonic outflow → initial-value problem in x: march blue → red,
  fully implicit upwind differencing, δ = γ/(x_{k−1} − x_k). At each frequency and
  each ray this leaves a tridiagonal system in u (u on points, v on midpoints):
      (v_{d−½} − v_{d+½})/Δz_d + (χ_d+δ_d) u_d = η_d + δ_d u_d^{old}
      v_{d+½} = −[(u_d − u_{d+1})/Δz − δ v^{old}_{d+½}] / (χ+δ)
  Solved by elimination in the Rybicki & Hummer (1991) form (no cancellation when Δτ ≪ 1).
* Two-level atom:  S_L = (1−ε) J̄ + ε B,  J̄ = ∫∫ φ(x) u dx dμ  (CMF profile is isotropic).
* ALI with a local (diagonal) operator Λ*, taken from the diagonal of the inverse of
  each tridiagonal system and carried along in frequency through the δ·u^{old} term.
  Ng acceleration on top.
* The emergent spectrum is computed by an observer-frame formal solution along the
  same rays, F(x) ∝ ∫ I(p,x) p dp, and normalised to the continuum.
* Check: the Sobolev source function, S = [(1−ε)β_c I_c + εB] / [(1−ε)β + ε].

Units: r in core radii, velocities in thermal speeds, opacities per core radius,
frequencies x in Doppler widths. Only Base Julia + Printf.
=#

using Printf

# ---------------------------------------------------------------------------
# Wind model
# ---------------------------------------------------------------------------
Base.@kwdef struct Wind
    vinf::Float64  = 100.0   # terminal velocity            [v_th]
    beta::Float64  = 3.0     # β of the velocity law
    v0::Float64    = 1.0     # velocity at r = 1            [v_th]
    kline::Float64 = 200.0   # line opacity: χ_L = kline / (r² v/v∞)
    kcont::Float64 = 1e-6    # continuum opacity: χ_c = kcont / r²  (pure absorption, S_c = 0)
    rmax::Float64  = 100.0   # outer radius
    Icore::Float64 = 1.0     # photospheric intensity (core boundary, I⁺)
end

bpar(w::Wind)        = 1 - (w.v0 / w.vinf)^(1 / w.beta)
vel(w::Wind, r)      = w.vinf * (1 - bpar(w) / r)^w.beta
dlnvdlnr(w::Wind, r) = w.beta * bpar(w) / (r - bpar(w))
chiL(w::Wind, r)     = w.kline / (r^2 * vel(w, r) / w.vinf)
chiC(w::Wind, r)     = w.kcont / r^2
gam(w::Wind, r, μ)   = vel(w, r) / r * (1 - μ^2 + μ^2 * dlnvdlnr(w, r))
profile(x)           = exp(-x^2) / sqrt(π)

# ---------------------------------------------------------------------------
# p–z grid
# ---------------------------------------------------------------------------
struct Ray
    p::Float64
    core::Bool
    idx::Vector{Int}       # shell indices along the ray, outer → inner
    z::Vector{Float64}     # z ≥ 0 at those shells (decreasing)
    μ::Vector{Float64}
    γ::Vector{Float64}     # γ(r, μ) at the points
    wμ::Vector{Float64}    # μ-quadrature weight of this point in J at its shell
end

struct Grid
    r::Vector{Float64}     # shells, r[1] = rmax > … > r[D] = 1
    rays::Vector{Ray}
    x::Vector{Float64}     # CMF frequencies, blue → redsource
    Wx::Vector{Float64}    # φ-weighted, normalised frequency weights for J̄
end

function make_grid(w::Wind; ND::Int = 80, NC::Int = 10, xmax = 5.0, dx = 0.1)
    # radial grid, log-spaced in (r − 1) to resolve the steep acceleration zone
    rr = 1 .+ 10 .^ range(-3, log10(w.rmax - 1); length = ND - 1)
    r  = vcat(reverse(rr), 1.0)
    D  = length(r)

    # impact parameters: core rays p ∈ [0,1), then one tangent ray per shell
    ps   = vcat(collect(range(0, 1; length = NC + 1))[1:end-1], reverse(r))
    # the ray grazing the core (p = 1) is treated as a core ray, so that the
    # p-quadrature does not smear the core's edge over the interval [p_NC, 1]
    core = vcat(trues(NC + 1), falses(D - 1))

    # μ-quadrature weights at each shell (trapezoid in μ over the rays crossing it)
    wμ_shell = Dict{Tuple{Int,Int},Float64}()   # (ray j, shell i) → weight
    for i in 1:D
        js = [j for j in eachindex(ps) if ps[j] ≤ r[i] * (1 + 1e-12)]
        μs = [sqrt(max(r[i]^2 - ps[j]^2, 0.0)) / r[i] for j in js]  # decreasing
        n  = length(μs)
        wt = zeros(n)
        for k in 1:n-1
            h = μs[k] - μs[k+1]
            wt[k] += h / 2; wt[k+1] += h / 2
        end
        for (k, j) in enumerate(js)
            wμ_shell[(j, i)] = wt[k]
        end
    end

    rays = Ray[]
    for (j, p) in enumerate(ps)
        idx = [i for i in 1:D if r[i] ≥ p * (1 - 1e-12)]
        z   = [sqrt(max(r[i]^2 - p^2, 0.0)) for i in idx]
        μ   = z ./ r[idx]
        γ   = [gam(w, r[i], μ[k]) for (k, i) in enumerate(idx)]
        wμ  = [wμ_shell[(j, i)] for i in idx]
        push!(rays, Ray(p, core[j], idx, z, μ, γ, wμ))
    end

    x  = collect(range(xmax, -xmax; step = -dx))
    wx = fill(dx, length(x)); wx[1] = wx[end] = dx / 2
    Wx = wx .* profile.(x); Wx ./= sum(Wx)
    return Grid(r, rays, x, Wx)
end

# ---------------------------------------------------------------------------
# Stable tridiagonal solve:  −a u_{k−1} + (a + c + e) u_k − c u_{k+1} = L
# Returns u and the diagonal of the inverse matrix (Rybicki & Hummer 1991 form).
# ---------------------------------------------------------------------------
function tridiag_stable(a, c, e, L)
    n  = length(L)
    Df = zeros(n); G = zeros(n); vv = zeros(n)
    Gp = 0.0; vp = 0.0
    for k in 1:n
        den   = e[k] + c[k] + a[k] * Gp
        Df[k] = c[k] / den
        G[k]  = (e[k] + a[k] * Gp) / den
        vv[k] = (L[k] + a[k] * vp) / den
        Gp, vp = G[k], vv[k]
    end
    u = zeros(n); u[n] = vv[n]
    for k in n-1:-1:1
        u[k] = Df[k] * u[k+1] + vv[k]
    end
    # backward sweep for the diagonal of the inverse
    Gb = zeros(n); Gn = 0.0
    for k in n:-1:1
        den   = e[k] + a[k] + c[k] * Gn
        Gb[k] = (e[k] + c[k] * Gn) / den
        Gn    = Gb[k]
    end
    diag = zeros(n)
    for k in 1:n
        gf = k > 1 ? G[k-1] : 0.0
        gb = k < n ? Gb[k+1] : 0.0
        diag[k] = 1 / (e[k] + a[k] * gf + c[k] * gb)
    end
    return u, diag
end

# ---------------------------------------------------------------------------
# CMF formal solution: given S_L(r), return J̄(r) and the diagonal Λ*(r)
# ---------------------------------------------------------------------------
function cmf_formal(w::Wind, g::Grid, SL::Vector{Float64})
    D = length(g.r); NF = length(g.x)
    Jbar = zeros(D); Lst = zeros(D)
    χl_shell = chiL.(Ref(w), g.r); χc_shell = chiC.(Ref(w), g.r)

    for ray in g.rays
        n = length(ray.idx)
        n < 2 && continue                   # outermost tangent ray: u = 0
        idx = ray.idx
        Δzm = ray.z[1:end-1] .- ray.z[2:end]           # midpoint spacings (>0)
        γm  = 0.5 .* (ray.γ[1:end-1] .+ ray.γ[2:end])
        uold = zeros(n); vold = zeros(n - 1); Λold = zeros(n)
        a = zeros(n); c = zeros(n); e = zeros(n); L = zeros(n)

        for f in 1:NF
            x  = g.x[f]
            φx = profile(x)
            Δx = f == 1 ? Inf : g.x[f-1] - g.x[f]      # f = 1: ∂/∂x = 0 (pure continuum)
            δ  = ray.γ ./ Δx
            δm = γm ./ Δx
            χl = χl_shell[idx] .* φx
            χ  = χc_shell[idx] .+ χl
            η  = χl .* SL[idx]                          # S_c = 0
            E  = χ .+ δ
            em = 0.5 .* (E[1:end-1] .+ E[2:end])        # χ + δ at midpoints

            fill!(a, 0.0); fill!(c, 0.0)
            # interior points
            for k in 2:n-1
                Δzk  = 0.5 * (Δzm[k-1] + Δzm[k])
                a[k] = 1 / (Δzm[k-1] * em[k-1] * Δzk)
                c[k] = 1 / (Δzm[k]   * em[k]   * Δzk)
                e[k] = E[k]
                L[k] = η[k] + δ[k] * uold[k] -
                       (δm[k-1] * vold[k-1] / em[k-1] - δm[k] * vold[k] / em[k]) / Δzk
            end
            # outer boundary: no incoming radiation, v = u
            h    = Δzm[1] / 2
            c[1] = 1 / (h * Δzm[1] * em[1])
            e[1] = 1 / h + E[1]
            L[1] = η[1] + δ[1] * uold[1] + δm[1] * vold[1] / (h * em[1])
            # inner boundary
            h    = Δzm[n-1] / 2
            a[n] = 1 / (h * Δzm[n-1] * em[n-1])
            if ray.core                       # I⁺ = I_core: v = I_core − u
                e[n] = 1 / h + E[n]
                L[n] = η[n] + δ[n] * uold[n] + w.Icore / h - δm[n-1] * vold[n-1] / (h * em[n-1])
            else                              # symmetry at z = 0: v = 0
                e[n] = E[n]
                L[n] = η[n] + δ[n] * uold[n] - δm[n-1] * vold[n-1] / (h * em[n-1])
            end

            u, dg = tridiag_stable(a, c, e, L)
            vnew  = @. -((u[1:end-1] - u[2:end]) / Δzm - δm * vold) / em
            Λk    = dg .* (χl .+ δ .* Λold)     # local response of u_k to S_L at the same point

            Wf = g.Wx[f]
            for k in 1:n
                Jbar[idx[k]] += Wf * ray.wμ[k] * u[k]
                Lst[idx[k]]  += Wf * ray.wμ[k] * Λk[k]
            end
            uold .= u; vold .= vnew; Λold .= Λk
        end
    end
    return Jbar, Lst
end

# ---------------------------------------------------------------------------
# Ng acceleration (Ng 1974), applied to the last four iterates
# ---------------------------------------------------------------------------
function ng_accelerate(S0, S1, S2, S3)
    d0 = S3 .- S2; d1 = d0 .- (S2 .- S1); d2 = d0 .- (S1 .- S0)
    a11 = sum(d1 .* d1); a12 = sum(d1 .* d2); a22 = sum(d2 .* d2)
    b1 = sum(d0 .* d1); b2 = sum(d0 .* d2)
    det = a11 * a22 - a12^2
    abs(det) < 1e-300 && return S3
    α = (b1 * a22 - b2 * a12) / det
    β = (b2 * a11 - b1 * a12) / det
    return (1 - α - β) .* S3 .+ α .* S2 .+ β .* S1
end

# ---------------------------------------------------------------------------
# ALI driver for the two-level atom
# ---------------------------------------------------------------------------
function solve_two_level(w::Wind, g::Grid; ε = 0.0, B = 0.0,
                         tol = 1e-6, maxit = 500, ng = true, verbose = true)
    D  = length(g.r)
    S  = zeros(D)
    hist = Vector{Vector{Float64}}()
    for it in 1:maxit
        Jbar, Lst = cmf_formal(w, g, S)
        Snew = @. ((1 - ε) * (Jbar - Lst * S) + ε * B) / (1 - (1 - ε) * Lst)
        push!(hist, Snew)
        if ng && length(hist) ≥ 4 && it % 5 == 0
            Snew = ng_accelerate(hist[end-3], hist[end-2], hist[end-1], hist[end])
            empty!(hist)
        end
        rel = maximum(abs.(Snew .- S) ./ max.(abs.(Snew), 1e-30))
        S = Snew
        verbose && (it ≤ 3 || it % 10 == 0 || rel < tol) &&
            @printf("  ALI it %3d   max rel. change %.3e\n", it, rel)
        rel < tol && return S, it
    end
    @warn "ALI did not converge in $maxit iterations"
    return S, maxit
end

# ---------------------------------------------------------------------------
# Sobolev source function (check)
# ---------------------------------------------------------------------------
function sobolev_S(w::Wind, r; ε = 0.0, B = 0.0, nμ = 400)
    σ  = dlnvdlnr(w, r) - 1
    τ0 = chiL(w, r) * r / vel(w, r)
    esc(μ) = (τ = τ0 / (1 + σ * μ^2); τ < 1e-8 ? 1.0 : (1 - exp(-τ)) / τ)
    μs = range(0, 1; length = nμ + 1)
    β  = sum(esc(μ) for μ in μs) / (nμ + 1)        # ∫₀¹ (simple, nμ large)
    μc = sqrt(max(1 - 1 / r^2, 0.0))
    μc2 = range(μc, 1; length = nμ + 1)
    βc = 0.5 * (1 - μc) * sum(esc(μ) for μ in μc2) / (nμ + 1)
    return ((1 - ε) * βc * w.Icore + ε * B) / ((1 - ε) * β + ε)
end

# ---------------------------------------------------------------------------
# Observer-frame formal solution → emergent line profile F(x)/F_c
# ---------------------------------------------------------------------------
function interp_r(r::Vector{Float64}, y::Vector{Float64}, rq)   # r decreasing
    rq ≥ r[1] && return y[1]
    rq ≤ r[end] && return y[end]
    i = searchsortedlast(r, rq; rev = true)
    t = (rq - r[i+1]) / (r[i] - r[i+1])
    return y[i+1] + t * (y[i] - y[i+1])
end

function observed_profile(w::Wind, g::Grid, SL::Vector{Float64};
                          xobs = range(-1.2w.vinf, 1.2w.vinf; length = 481),
                          dvmax = 0.25)
    xo = collect(xobs); NX = length(xo)
    Ip = zeros(length(g.rays), NX)
    for (j, ray) in enumerate(g.rays)
        p = ray.p
        # z nodes along the whole ray, from the back (or the core) to the front
        zf = ray.z
        zs = ray.core ? reverse(zf) : vcat(-zf, reverse(zf[1:end-1]))
        length(zs) < 2 && continue
        # refine so that the projected velocity changes by ≤ dvmax per step
        zfine = Float64[zs[1]]
        for k in 1:length(zs)-1
            za, zb = zs[k], zs[k+1]
            ua = vel(w, hypot(p, za)) * za / hypot(p, za)
            ub = vel(w, hypot(p, zb)) * zb / hypot(p, zb)
            m  = max(1, ceil(Int, abs(ub - ua) / dvmax))
            append!(zfine, range(za, zb; length = m + 1)[2:end])
        end
        rf  = hypot.(p, zfine); rf = max.(rf, 1.0)
        uz  = vel.(Ref(w), rf) .* zfine ./ rf         # projected velocity toward observer
        χlf = chiL.(Ref(w), rf); χcf = chiC.(Ref(w), rf)
        Sf  = [interp_r(g.r, SL, rq) for rq in rf]
        for (q, x) in enumerate(xo)
            I = ray.core ? w.Icore : 0.0
            χa = χcf[1] + χlf[1] * profile(x - uz[1])
            Sa = χlf[1] * profile(x - uz[1]) * Sf[1] / χa
            for k in 2:length(zfine)
                φb = profile(x - uz[k])
                χb = χcf[k] + χlf[k] * φb
                Sb = χlf[k] * φb * Sf[k] / χb
                Δτ = 0.5 * (χa + χb) * (zfine[k] - zfine[k-1])
                if Δτ < 1e-4
                    e0 = Δτ - Δτ^2 / 2; e1 = Δτ^2 / 2
                else
                    e0 = 1 - exp(-Δτ); e1 = Δτ - e0
                end
                wb = Δτ > 0 ? e1 / Δτ : 0.0
                I  = I * exp(-Δτ) + (e0 - wb) * Sa + wb * Sb
                χa, Sa = χb, Sb
            end
            Ip[j, q] = I
        end
    end
    # flux: trapezoid in p
    ps = [ray.p for ray in g.rays]
    F  = zeros(NX)
    for j in 1:length(ps)-1
        h = ps[j+1] - ps[j]
        F .+= 0.5h .* (ps[j] .* Ip[j, :] .+ ps[j+1] .* Ip[j+1, :])
    end
    Fc = 0.5 * w.Icore                   # ∫₀¹ I_core p dp (continuum is optically thin)
    return xo, F ./ Fc
end

# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    w = Wind(beta=2.0)                       # v∞ = 100 v_th, β = 1, pure scattering line
    g = make_grid(w)
    @printf("grid: %d shells, %d rays, %d CMF frequencies\n",
            length(g.r), length(g.rays), length(g.x))

    t = @elapsed (S, nit) = solve_two_level(w, g; ε = 0.0)
    @printf("converged in %d iterations (%.1f s)\n\n", nit, t)

    println("     r      τ_Sob     S_CMF      S_Sob    CMF/Sob")
    for rr in (1.05, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0)
        i  = argmin(abs.(g.r .- rr))
        τs = chiL(w, g.r[i]) * g.r[i] / vel(w, g.r[i])
        Ss = sobolev_S(w, g.r[i])
        @printf("%7.3f  %8.3f  %.4e  %.4e  %.4f\n", g.r[i], τs, S[i], Ss, S[i] / Ss)
    end

    xo, prof = observed_profile(w, g, S)
    open("pcygni_profile.csv", "w") do io
        println(io, "v_over_vinf,F_over_Fc")   # v = −x: negative = blueshifted
        for (x, f) in zip(xo, prof)
            @printf(io, "%.5f,%.6f\n", -x / w.vinf, f)
        end
    end
    open("source_function.csv", "w") do io
        println(io, "r,S_CMF,S_Sobolev")
        for i in eachindex(g.r)
            @printf(io, "%.6f,%.6e,%.6e\n", g.r[i], S[i], sobolev_S(w, g.r[i]))
        end
    end
    @printf("\nprofile: min F/Fc = %.3f at v/v∞ = %.2f,  max F/Fc = %.3f at v/v∞ = %.2f\n",
            minimum(prof), -xo[argmin(prof)] / w.vinf, maximum(prof), -xo[argmax(prof)] / w.vinf)
    println("wrote pcygni_profile.csv and source_function.csv")
end