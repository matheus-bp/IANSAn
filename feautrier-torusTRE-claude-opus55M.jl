#=
feautrier_torus.jl — Coherent, isotropic scattering in an axisymmetric gaseous torus
lit by a central point source. Feautrier formal solution on long characteristics.

Geometry
--------
Torus with major radius R0 and tube (minor) radius a around the z-axis. With
d = distance from the tube centre-line, the opacity inside the tube is
    χ(d) = χ0 [1 − (d/a)²],   χ0 = 1.5 τ0 / a,
so τ0 = ∫₀ᵃ χ dd is the optical depth from the tube centre to its surface, falling to
0 at the surface. Outside the tube (and in the hole) χ = 0.

Physics
-------
    S = (1−ε) J + ε B ,   J = J_diff + J_*,
J_* = L e^{−τ_r} / (16π² r²) is the unscattered light of the central source, computed
analytically along the line from the source (no ray effects). J_diff is the
scattered (diffuse) field, obtained from Feautrier solutions along straight chords.
Units: L = 16π², so the unattenuated J_* = 1/r²; lengths in units of R0.

Method
------
* S is stored on a meridional polar grid around the tube centre: (d_j, ψ_k), ψ ∈ [0, π]
  (z ≥ 0; the z → −z mirror symmetry gives the rest). ψ = π is the inner face,
  the one looking at the source.
* For each grid node P and each direction n̂ in a quarter-sphere set (n_z ≥ 0, n_y ≥ 0;
  the ±n̂ pairing of the Feautrier variable and the y → −y mirror symmetry fill the
  rest), the full chord through P is found analytically (line–torus quartic),
  sampled, and the Feautrier equation  d²u/dτ² = u − S  is set up along it:
  second-order BCs with no incident light at both ends, and the empty hole between
  two tube crossings handled as Δτ = 0 (u and du/dτ continuous across it).
* The scaled Feautrier matrix is symmetric, so ONE tridiagonal solve per chord
  (Rybicki–Hummer elimination, stable for Δτ → 0) gives the whole row of the
  inverse at P:  u_P = Σ_k G_k S_k. With bilinear interpolation of S onto the
  samples, this builds the exact discrete Λ operator, J_diff = Λ S.
* The grid has ~10³ nodes, so instead of iterating (ALI) the problem is solved
  directly:   [I − (1−ε)Λ] S = (1−ε) J_* + ε B.
  This is exact for any τ0 (no slow convergence in thick, conservative cases).
  For much larger grids, switch to ALI/GMRES with the diagonal of Λ as Λ*.
* Images and fluxes at inclination i: formal solution along parallel rays
  with the converged S (linear-S exponential integration), plus the attenuated
  direct light of the source.
* Check (ε = 0): energy conservation — the scattered luminosity leaving over
  all directions must equal the luminosity the torus intercepts from the source.

Further sections: thermal emission with a prescribed T (multi-frequency, cgs units),
and radiative equilibrium, where T follows from heating by the source.

Only Base Julia + LinearAlgebra + Printf. Run with
    julia -t auto feautrier_torus.jl              # radiative equilibrium (source-heated torus)
    julia -t auto feautrier_torus.jl prescribed   # thermal emission with a prescribed T
    julia -t auto feautrier_torus.jl scattering   # pure-scattering demo (τ0 = 1, 10, 100)
=#

using LinearAlgebra, Printf

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
Base.@kwdef struct Torus
    R0::Float64   = 1.0     # major radius (length unit)
    a::Float64    = 0.5     # tube radius
    tau0::Float64 = 10.0    # optical depth tube centre → surface
    eps::Float64  = 0.0     # thermalisation parameter (0 = pure scattering)
    B::Float64    = 0.0     # thermal source function (used if eps > 0)
end

chi0(t::Torus) = 1.5 * t.tau0 / t.a

# distance from the tube centre-line and poloidal angle ψ ∈ [0, π]
@inline function tube_coords(t::Torus, x, y, z)
    dR = hypot(x, y) - t.R0
    return hypot(dR, z), atan(abs(z), dR)
end
@inline chi_d(t::Torus, d) = d < t.a ? chi0(t) * (1 - (d / t.a)^2) : 0.0
@inline chi_xyz(t::Torus, x, y, z) = chi_d(t, tube_coords(t, x, y, z)[1])

# ---------------------------------------------------------------------------
# Quadratures
# ---------------------------------------------------------------------------
function gauss_legendre_half(n::Int)               # nodes/weights on [0,1], Σw = 1
    x = zeros(n); w = zeros(n)
    for i in 1:n
        z = cos(π * (i - 0.25) / (n + 0.5))
        for _ in 1:100
            p0, p1 = 1.0, z
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
            end
            dp = n * (z * p1 - p0) / (z^2 - 1)
            dz = p1 / dp; z -= dz
            abs(dz) < 1e-15 && break
        end
        p0, p1 = 1.0, z
        for k in 2:n
            p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
        end
        dp = n * (z * p1 - p0) / (z^2 - 1)
        x[i] = z; w[i] = 2 / ((1 - z^2) * dp^2)
    end
    μ = 0.5 .* (x .+ 1); p = sortperm(μ)
    return μ[p], (0.5 .* w)[p]
end

# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------
struct TGrid
    d::Vector{Float64}                 # tube radii of the nodes (increasing)
    ψ::Vector{Float64}                 # poloidal angles, uniform on [0, π]
    dirs::Vector{NTuple{3,Float64}}    # quarter-sphere direction set
    wdir::Vector{Float64}              # weights, Σ = 1  (J = Σ w u)
end
nnodes(g::TGrid) = length(g.d) * length(g.ψ)
@inline node(g::TGrid, j, k) = (k - 1) * length(g.d) + j

function make_grid(t::Torus; Nd = 30, Nψ = 31, Nμ = 6, Nφ = 12)
    # nodes crowd toward the surface (log in a − d) to resolve the τ ≈ 1 skin
    d = t.a .* (1 .- 10 .^ range(log10(0.98), -2.5; length = Nd))
    ψ = collect(range(0, π; length = Nψ))
    μ, wμ = gauss_legendre_half(Nμ)
    dirs = NTuple{3,Float64}[]; wdir = Float64[]
    for (i, m) in enumerate(μ), l in 1:Nφ
        φ = π * (l - 0.5) / Nφ
        st = sqrt(1 - m^2)
        push!(dirs, (st * cos(φ), st * sin(φ), m)); push!(wdir, wμ[i] / Nφ)
    end
    return TGrid(d, ψ, dirs, wdir)
end

# bilinear interpolation weights in (d, ψ), clamped at the grid edges
@inline function interp_weights(g::TGrid, dd, ψ)
    Nd = length(g.d); Nψ = length(g.ψ)
    j = clamp(searchsortedlast(g.d, dd), 1, Nd - 1)
    s = clamp((dd - g.d[j]) / (g.d[j+1] - g.d[j]), 0.0, 1.0)
    Δψ = g.ψ[2] - g.ψ[1]
    k = clamp(floor(Int, ψ / Δψ) + 1, 1, Nψ - 1)
    q = clamp((ψ - g.ψ[k]) / Δψ, 0.0, 1.0)
    return (node(g, j, k), node(g, j + 1, k), node(g, j, k + 1), node(g, j + 1, k + 1)),
           ((1 - s) * (1 - q), s * (1 - q), (1 - s) * q, s * q)
end

# ---------------------------------------------------------------------------
# Line–torus intersections: intervals of s where p + s n̂ lies inside the tube
# ---------------------------------------------------------------------------
function torus_segments(t::Torus, p::NTuple{3,Float64}, n::NTuple{3,Float64})
    px, py, pz = p; nx, ny, nz = n
    Bq = px * nx + py * ny + pz * nz
    C  = px^2 + py^2 + pz^2 + t.R0^2 - t.a^2
    α  = nx^2 + ny^2; β = px * nx + py * ny; γ = px^2 + py^2
    R2 = 4 * t.R0^2
    c3 = 4Bq; c2 = 4Bq^2 + 2C - R2 * α; c1 = 4Bq * C - 2R2 * β; c0 = C^2 - R2 * γ
    f(s) = (s^2 + 2Bq * s + C)^2 - R2 * (α * s^2 + 2β * s + γ)
    fp(s) = 2 * (s^2 + 2Bq * s + C) * (2s + 2Bq) - R2 * (2α * s + 2β)
    M = [-c3 -c2 -c1 -c0; 1.0 0 0 0; 0 1.0 0 0; 0 0 1.0 0]
    roots = Float64[]
    for λ in eigvals(M)
        if abs(imag(λ)) < 1e-6 * (1 + abs(real(λ)))
            s = real(λ)
            for _ in 1:3                       # Newton polish
                dfs = fp(s); dfs == 0 && break
                s -= f(s) / dfs
            end
            push!(roots, s)
        end
    end
    sort!(roots)
    segs = Tuple{Float64,Float64}[]
    for i in 1:length(roots)-1
        lo, hi = roots[i], roots[i+1]
        hi - lo < 1e-12 && continue
        f(0.5 * (lo + hi)) < 0 && push!(segs, (lo, hi))
    end
    return segs
end

# uniform samples on [lo, hi], fine enough in s and in τ
function seg_samples(t::Torus, p, n, lo, hi; hmax, dτmax)
    L = hi - lo
    χmax = 0.0
    for q in 0:32
        s = lo + L * q / 32
        χmax = max(χmax, chi_xyz(t, p[1] + s * n[1], p[2] + s * n[2], p[3] + s * n[3]))
    end
    m = max(2, ceil(Int, L / hmax), ceil(Int, L * χmax / dτmax))
    return collect(range(lo, hi; length = m + 1))
end

# ---------------------------------------------------------------------------
# Stable symmetric tridiagonal solve (Rybicki & Hummer 1991 elimination)
#   −a_k x_{k−1} + (a_k + c_k + e_k) x_k − c_k x_{k+1} = r_k ,   all a, c, e ≥ 0
# ---------------------------------------------------------------------------
function tridiag_solve!(x, a, c, e, r, Df, vv)
    n = length(r); Gp = 0.0; vp = 0.0
    @inbounds for k in 1:n
        den   = e[k] + c[k] + a[k] * Gp
        Df[k] = c[k] / den
        vv[k] = (r[k] + a[k] * vp) / den
        Gp    = (e[k] + a[k] * Gp) / den
        vp    = vv[k]
    end
    x[n] = vv[n]
    @inbounds for k in n-1:-1:1
        x[k] = Df[k] * x[k+1] + vv[k]
    end
    return x
end

# ---------------------------------------------------------------------------
# Λ operator: J_diff(P) = Σ_Q Λ[P,Q] S(Q)
# ---------------------------------------------------------------------------
function build_lambda(t::Torus, g::TGrid; hmax = t.a / 15, dτmax = 0.5)
    N = nnodes(g); Nd = length(g.d)
    Λ = zeros(N, N)
    Threads.@threads for P in 1:N
        j = (P - 1) % Nd + 1; k = (P - 1) ÷ Nd + 1
        d, ψ = g.d[j], g.ψ[k]
        pos = (t.R0 + d * cos(ψ), 0.0, d * sin(ψ))
        row = zeros(N)
        for (m, n̂) in enumerate(g.dirs)
            segs = torus_segments(t, pos, n̂)
            # samples along the chord; the segment containing P is split at s = 0
            s = Float64[]; segid = Int[]; iP = 0
            for (q, (lo, hi)) in enumerate(segs)
                if lo < 0 < hi
                    s1 = seg_samples(t, pos, n̂, lo, 0.0; hmax, dτmax)
                    s2 = seg_samples(t, pos, n̂, 0.0, hi; hmax, dτmax)
                    append!(s, s1); iP = length(s); append!(s, s2[2:end])
                    append!(segid, fill(q, length(s1) + length(s2) - 1))
                else
                    ss = seg_samples(t, pos, n̂, lo, hi; hmax, dτmax)
                    append!(s, ss); append!(segid, fill(q, length(ss)))
                end
            end
            iP == 0 && error("node not on its own chord (P = $P)")
            ns = length(s)
            χ = [chi_xyz(t, pos[1] + si * n̂[1], pos[2] + si * n̂[2], pos[3] + si * n̂[3]) for si in s]
            Δτ = zeros(ns - 1)
            for q in 1:ns-1
                Δτ[q] = segid[q] == segid[q+1] ? 0.5 * (χ[q] + χ[q+1]) * (s[q+1] - s[q]) : 0.0
                Δτ[q] = max(Δτ[q], 1e-10)     # hole between crossings: Δτ → 0
            end
            # symmetric (scaled) Feautrier matrix
            a = zeros(ns); c = zeros(ns); e = zeros(ns); W = zeros(ns)
            for q in 2:ns-1
                a[q] = 1 / Δτ[q-1]; c[q] = 1 / Δτ[q]
                W[q] = 0.5 * (Δτ[q-1] + Δτ[q]); e[q] = W[q]
            end
            c[1]  = 1 / Δτ[1];      W[1]  = 0.5 * Δτ[1];      e[1]  = W[1] + 1
            a[ns] = 1 / Δτ[ns-1];   W[ns] = 0.5 * Δτ[ns-1];   e[ns] = W[ns] + 1
            r = zeros(ns); r[iP] = 1.0
            x = zeros(ns); Df = zeros(ns); vv = zeros(ns)
            tridiag_solve!(x, a, c, e, r, Df, vv)   # x = column P of the inverse
            wm = g.wdir[m]
            for q in 1:ns                            # u_P = Σ_q x_q W_q S_q
                Gq = wm * x[q] * W[q]
                Gq == 0 && continue
                xq = pos[1] + s[q] * n̂[1]; yq = pos[2] + s[q] * n̂[2]; zq = pos[3] + s[q] * n̂[3]
                dd, ψq = tube_coords(t, xq, yq, zq)
                idx, wts = interp_weights(g, dd, ψq)
                for l in 1:4
                    row[idx[l]] += Gq * wts[l]
                end
            end
        end
        Λ[P, :] .= row
    end
    return Λ
end

# ---------------------------------------------------------------------------
# Optical depth from the source along a direction (to distance smax)
# ---------------------------------------------------------------------------
function tau_from_source(t::Torus, n̂, smax; npts = 400)
    τ = 0.0
    for (lo, hi) in torus_segments(t, (0.0, 0.0, 0.0), n̂)
        lo = max(lo, 0.0); hi = min(hi, smax)
        hi ≤ lo && continue
        h = (hi - lo) / npts                   # composite Simpson
        acc = 0.0
        for q in 0:npts
            sq = lo + q * h
            wq = (q == 0 || q == npts) ? 1 : (isodd(q) ? 4 : 2)
            acc += wq * chi_xyz(t, sq * n̂[1], sq * n̂[2], sq * n̂[3])
        end
        τ += acc * h / 3
    end
    return τ
end

function direct_J(t::Torus, g::TGrid)
    N = nnodes(g); Nd = length(g.d); J = zeros(N)
    for P in 1:N
        j = (P - 1) % Nd + 1; k = (P - 1) ÷ Nd + 1
        d, ψ = g.d[j], g.ψ[k]
        x, z = t.R0 + d * cos(ψ), d * sin(ψ)
        r = hypot(x, z)
        J[P] = exp(-tau_from_source(t, (x / r, 0.0, z / r), r)) / r^2
    end
    return J
end

# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
function solve_torus(t::Torus; grid_kw...)
    g  = make_grid(t; grid_kw...)
    Js = direct_J(t, g)
    Λ  = build_lambda(t, g)
    N  = nnodes(g)
    S  = (I - (1 - t.eps) * Λ) \ ((1 - t.eps) .* Js .+ t.eps * t.B)
    Jd = Λ * S
    return (S = S, Jdiff = Jd, Jdirect = Js, grid = g, Λ = Λ)
end

S_at(g::TGrid, S, dd, ψ) = (iw = interp_weights(g, dd, ψ); sum(iw[2][l] * S[iw[1][l]] for l in 1:4))

# ---------------------------------------------------------------------------
# Images: observer at inclination i (from the z-axis), in the x–z plane
# ---------------------------------------------------------------------------
"""
    image(t, g, S, incl; npix=161)

Scattered-light image I(b1, b2) (b2 along y), the scattered flux F_sc = Σ I ΔA,
and the attenuation e^{−τ_los} of the central source (its flux: L e^{−τ}/(4π D²)).
"""
function image(t::Torus, g::TGrid, S::Vector{Float64}, incl; npix = 161,
               hmax = t.a / 15, dτmax = 0.5)
    k  = (sin(incl), 0.0, cos(incl))          # toward the observer
    e1 = (cos(incl), 0.0, -sin(incl)); e2 = (0.0, 1.0, 0.0)
    bmax = t.R0 + t.a
    b = collect(range(-bmax, bmax; length = npix)); db = b[2] - b[1]
    img = zeros(npix, npix)
    Threads.@threads for i1 in 1:npix
        for i2 in 1:npix
            p = (b[i1] * e1[1] + b[i2] * e2[1], b[i1] * e1[2] + b[i2] * e2[2],
                 b[i1] * e1[3] + b[i2] * e2[3])
            I = 0.0
            for (lo, hi) in torus_segments(t, p, k)        # back → front
                s = seg_samples(t, p, k, lo, hi; hmax, dτmax)
                pt(si) = (p[1] + si * k[1], p[2] + si * k[2], p[3] + si * k[3])
                x, y, z = pt(s[1]); χa = chi_xyz(t, x, y, z)
                Sa = S_at(g, S, tube_coords(t, x, y, z)...)
                for q in 2:length(s)
                    x, y, z = pt(s[q]); χb = chi_xyz(t, x, y, z)
                    Sb = S_at(g, S, tube_coords(t, x, y, z)...)
                    Δτ = 0.5 * (χa + χb) * (s[q] - s[q-1])
                    if Δτ < 1e-4
                        e0 = Δτ - Δτ^2 / 2; ee1 = Δτ^2 / 2
                    else
                        e0 = 1 - exp(-Δτ); ee1 = Δτ - e0
                    end
                    wb = Δτ > 0 ? ee1 / Δτ : 0.0
                    I = I * exp(-Δτ) + (e0 - wb) * Sa + wb * Sb
                    χa, Sa = χb, Sb
                end
            end
            img[i1, i2] = I
        end
    end
    Fsc = sum(img) * db^2
    att = exp(-tau_from_source(t, k, 10 * (t.R0 + t.a)))
    return (b = b, img = img, Fsc = Fsc, att = att)
end

# Energy check (ε = 0): L_scattered (over all directions) vs L_intercepted
function energy_check(t::Torus, g::TGrid, S; ninc = 16, npix = 161)
    L = 16π^2
    # intercepted: L ∮ (1 − e^{−τ}) dΩ/4π — cheap, so use a fine quadrature
    # (e^{−τ(μ)} switches sharply where the line of sight starts to cross the tube)
    μf, wf = gauss_legendre_half(400)
    Lint = L * sum(wf[q] * (1 - exp(-tau_from_source(t, (sqrt(1 - μf[q]^2), 0.0, μf[q]),
                                                      10 * (t.R0 + t.a)))) for q in eachindex(μf))
    # scattered: ∮ F_sc dΩ over observer directions (both hemispheres)
    μ, w = gauss_legendre_half(ninc)
    Lsc = sum(wm * 4π * image(t, g, S, acos(m); npix).Fsc for (m, wm) in zip(μ, w))
    return Lsc, Lint
end

# ---------------------------------------------------------------------------
# Demo 1: pure scattering, τ0 = 1, 10, 100 (dimensionless units, L = 16π²)
# ---------------------------------------------------------------------------
function demo_scattering()
    @printf("threads: %d\n", Threads.nthreads())
    for τ0 in (1.0, 10.0, 100.0)
        t = Torus(tau0 = τ0)
        tm = @elapsed sol = solve_torus(t)
        g = sol.grid; Nd = length(g.d); Nψ = length(g.ψ)
        @printf("\nτ0 = %5.1f   (%d nodes × %d directions, %.1f s)\n",
                τ0, nnodes(g), length(g.dirs), tm)
        # source function along the equator: inner face (ψ = π) and outer face (ψ = 0)
        for (lab, k) in (("inner face ψ=π ", Nψ), ("top      ψ=π/2", (Nψ + 1) ÷ 2), ("outer face ψ=0 ", 1))
            jj = (Nd, Nd ÷ 2, 1)
            vals = [sol.S[node(g, j, k)] for j in jj]
            @printf("  S at %s:  surface %.3e   mid %.3e   centre %.3e\n", lab, vals...)
        end
        Lsc, Lint = energy_check(t, g, sol.S)
        @printf("  energy: L_scattered / L_intercepted = %.4f   (L_int/L = %.4f)\n",
                Lsc / Lint, Lint / (16π^2))
        open("torus_S_tau$(Int(τ0)).csv", "w") do io
            println(io, "d,psi,R,z,S,J_direct,J_diffuse")
            for k in 1:Nψ, j in 1:Nd
                P = node(g, j, k); d, ψ = g.d[j], g.ψ[k]
                @printf(io, "%.6f,%.6f,%.6f,%.6f,%.6e,%.6e,%.6e\n", d, ψ,
                        t.R0 + d * cos(ψ), d * sin(ψ), sol.S[P], sol.Jdirect[P], sol.Jdiff[P])
            end
        end
        for incl in (30, 60, 90)
            res = image(t, g, sol.S, deg2rad(incl); npix = 161)
            open("torus_image_tau$(Int(τ0))_i$(incl).csv", "w") do io
                for i2 in 1:length(res.b)
                    println(io, join((@sprintf("%.6e", res.img[i1, i2]) for i1 in 1:length(res.b)), ","))
                end
            end
            @printf("  i = %2d°: scattered flux %.4e, source attenuation e^-τ = %.3e\n",
                    incl, res.Fsc, res.att)
        end
    end
end

# ===========================================================================
# Thermal emission with a prescribed temperature — multi-frequency, physical units
# ===========================================================================
#
# At each frequency ν (frequencies are independent: coherent scattering)
#     S_ν = (1 − ε_ν) J_ν + ε_ν B_ν(T),     J_ν = J_ν,diff + J_ν,*
#     J_ν,* = L_ν e^{−τ_ν,r} / (16π² r²)
# ε_ν = κ_ν/(κ_ν + σ_ν) is the absorption (thermalisation) fraction; the tube optical
# depth τ0(ν) sets the total extinction χ_ν = κ_ν + σ_ν. T(R, z) is prescribed (it is
# NOT computed from radiative equilibrium). cgs units; lengths in units of `length_cm`.
#
# Observables (isotropic-equivalent luminosities, erg s⁻¹ Hz⁻¹):
#     L_ν,torus(i)  = 4π ∫ I_ν dA          (scattered + thermal light of the torus)
#     L_ν,direct(i) = L_ν e^{−τ_ν,los(i)}  (attenuated central source)
# Energy check at each ν:
#     ∮ L_ν,torus dΩ/4π  =  L_ν ⟨1 − e^{−τ}⟩  −  4π ∫ χ_ν (J_ν − S_ν) dV
#     (intercepted)       (net thermal: absorbed J, emitted B)

const h_P = 6.62607015e-27; const k_B = 1.380649e-16; const c_l = 2.99792458e10
const σ_SB = 5.670374419e-5; const pc = 3.0857e18; const μm = 1e-4

"Planck function B_ν(T) [erg s⁻¹ cm⁻² Hz⁻¹ sr⁻¹]"
planck(ν, T) = T ≤ 0 ? 0.0 : 2h_P * ν^3 / c_l^2 / expm1(h_P * ν / (k_B * T))

Base.@kwdef struct ThermalModel{FT,FL,Fτ,Fε}
    length_cm::Float64 = 1.0 * pc            # R0 = 1 corresponds to this many cm
    # prescribed temperature T(R, z) [K], R and z in units of R0.
    # Default: T ∝ r^{−1/2} (heating by the source, no shading), 600 K at the inner edge.
    T::FT    = (R, z) -> 600.0 * (hypot(R, z) / 0.5)^(-0.5)
    # central source L_ν [erg s⁻¹ Hz⁻¹]. Default: 10⁴⁵ erg/s blackbody at 10⁵ K
    Lnu::FL  = ν -> 1e45 * π * planck(ν, 1e5) / (σ_SB * 1e20)
    # tube optical depth (centre → surface) and absorption fraction vs frequency
    tau0::Fτ = ν -> 10.0
    eps::Fε  = ν -> 0.1
end

node_RZ(t::Torus, g::TGrid, P) = (j = (P - 1) % length(g.d) + 1; k = (P - 1) ÷ length(g.d) + 1;
                                  (t.R0 + g.d[j] * cos(g.ψ[k]), g.d[j] * sin(g.ψ[k])))

"Temperature at every grid node."
temperature_map(t::Torus, g::TGrid, m::ThermalModel) = [m.T(node_RZ(t, g, P)...) for P in 1:nnodes(g)]

"Solve S_ν at one frequency (grid `g` is shared by all frequencies)."
function solve_nu(base::Torus, g::TGrid, m::ThermalModel, ν)
    t  = Torus(R0 = base.R0, a = base.a, tau0 = m.tau0(ν), eps = m.eps(ν), B = 0.0)
    ℓ  = m.length_cm
    Js = direct_J(t, g) .* (m.Lnu(ν) / (16π^2 * ℓ^2))
    Bn = [planck(ν, m.T(node_RZ(t, g, P)...)) for P in 1:nnodes(g)]
    Λ  = build_lambda(t, g)
    ε  = t.eps
    S  = (I - (1 - ε) * Λ) \ ((1 - ε) .* Js .+ ε .* Bn)
    return (t = t, S = S, J = Js .+ Λ * S, Js = Js, B = Bn, ν = ν)
end

"Observed L_ν (torus and attenuated source) at inclination `incl`."
function observe_nu(sol, g::TGrid, m::ThermalModel, incl; npix = 121)
    res = image(sol.t, g, sol.S, incl; npix)
    return (Ltorus = 4π * res.Fsc * m.length_cm^2, Ldirect = m.Lnu(sol.ν) * res.att, img = res)
end

"Energy check at one frequency: (L_out over all directions, L_intercepted − net thermal)."
function energy_balance_nu(sol, g::TGrid, m::ThermalModel; ninc = 16, npix = 121)
    t = sol.t; ℓ = m.length_cm; Nd = length(g.d); Nψ = length(g.ψ)
    μ, w = gauss_legendre_half(ninc)
    Lout = sum(wm * observe_nu(sol, g, m, acos(mm); npix).Ltorus for (mm, wm) in zip(μ, w))
    μf, wf = gauss_legendre_half(400)
    Lint = m.Lnu(sol.ν) * sum(wf[q] * (1 - exp(-tau_from_source(t, (sqrt(1 - μf[q]^2), 0.0, μf[q]),
                                                                 10 * (t.R0 + t.a)))) for q in eachindex(μf))
    # 4π ∫ χ (J − S) dV over the torus: trapezoid in d (0 → a) and ψ (0 → π), ×2 for z < 0
    dd = vcat(0.0, g.d, t.a)
    net = 0.0
    for k in 1:Nψ
        f = zeros(Nd + 2)
        for j in 1:Nd
            P = node(g, j, k); R = t.R0 + g.d[j] * cos(g.ψ[k])
            f[j+1] = chi_d(t, g.d[j]) * (sol.J[P] - sol.S[P]) * 2π * R * g.d[j]
        end
        f[1] = 0.0; f[end] = 0.0          # d = 0 (no volume) and d = a (χ = 0)
        col = sum(0.5 * (f[q] + f[q+1]) * (dd[q+1] - dd[q]) for q in 1:Nd+1)
        wψ = (k == 1 || k == Nψ) ? 0.5 : 1.0
        net += wψ * col * (g.ψ[2] - g.ψ[1])
    end
    net *= 2 * 4π * ℓ^2                  # (χ per R0)·(R0³) → ×ℓ²; ×2 for z < 0
    return Lout, Lint - net
end

# ---------------------------------------------------------------------------
# Demo 2: thermal emission + scattering, SEDs, images, temperature map
# ---------------------------------------------------------------------------
function write_image(fname, res)
    open(fname, "w") do io
        for i2 in 1:length(res.b)
            println(io, join((@sprintf("%.6e", res.img[i1, i2]) for i1 in 1:length(res.b)), ","))
        end
    end
end

function demo_thermal(; τ0 = 10.0, ε = 0.1)
    @printf("threads: %d\n", Threads.nthreads())
    t = Torus(tau0 = τ0)
    m = ThermalModel(tau0 = ν -> τ0, eps = ν -> ε)
    g = make_grid(t)
    ν  = 10 .^ range(log10(c_l / (300μm)), log10(c_l / (0.1μm)); length = 28)
    incs = (0, 30, 60, 90)
    img_ν = Dict(c_l / (10μm) => "10um", c_l / (2μm) => "2um", c_l / (0.5μm) => "0.5um")

    # temperature map
    Tn = temperature_map(t, g, m)
    open("torus_T.csv", "w") do io
        println(io, "R,z,T")
        for P in 1:nnodes(g)
            R, z = node_RZ(t, g, P); @printf(io, "%.6f,%.6f,%.3f\n", R, z, Tn[P])
        end
    end
    @printf("T range in the torus: %.0f – %.0f K\n", minimum(Tn), maximum(Tn))

    # SEDs
    sed = zeros(length(ν), length(incs), 2)
    tm = @elapsed for (q, νq) in enumerate(ν)
        sol = solve_nu(t, g, m, νq)
        for (l, i) in enumerate(incs)
            o = observe_nu(sol, g, m, deg2rad(i))
            sed[q, l, 1] = o.Ltorus; sed[q, l, 2] = o.Ldirect
        end
    end
    @printf("SED: %d frequencies × %d inclinations in %.0f s\n", length(ν), length(incs), tm)
    open("torus_sed.csv", "w") do io
        println(io, "nu_Hz,lambda_um,Lnu_source," *
                join(("Lnu_torus_i$(i),Lnu_direct_i$(i)" for i in incs), ","))
        for q in eachindex(ν)
            @printf(io, "%.6e,%.6e,%.6e", ν[q], c_l / ν[q] / μm, m.Lnu(ν[q]))
            for l in eachindex(incs)
                @printf(io, ",%.6e,%.6e", sed[q, l, 1], sed[q, l, 2])
            end
            println(io)
        end
    end

    # images at selected wavelengths, i = 60°, and energy checks there
    for (νq, lab) in sort(collect(img_ν))
        sol = solve_nu(t, g, m, νq)
        for i in (30, 60, 90)
            write_image("torus_image_$(lab)_i$(i).csv",
                        observe_nu(sol, g, m, deg2rad(i); npix = 161).img)
        end
        Lout, Lexp = energy_balance_nu(sol, g, m)
        @printf("λ = %-6s energy check: L_out / (L_int − net absorption) = %.4f\n", lab, Lout / Lexp)
    end
    println("wrote torus_T.csv, torus_sed.csv, torus_image_*.csv")
end

# ===========================================================================
# Radiative equilibrium: the gas is heated by absorbing the source's light
# ===========================================================================
#
# T(R, z) is no longer prescribed. At every node, absorbed = emitted:
#     F(T) ≡ ∫ κ_ν (J_ν − B_ν(T)) dν = 0,     κ_ν = ε_ν χ_ν
# Coherent scattering (fraction 1 − ε_ν) only redirects light. Non-grey opacity is
# essential: the gas absorbs the source's UV/optical light, where κ is large, and
# re-emits it in the IR, where κ is small. With a grey κ, radiative equilibrium
# would give S = J, i.e. pure scattering again.
#
# At each frequency the transfer problem is linear in B, so the direct solve gives
#     J_ν = J0_ν + K_ν B_ν,
#     K_ν  = Λ_ν [I − (1−ε)Λ_ν]⁻¹ ε               (diffuse response to thermal emission)
#     J0_ν = J_*,ν + Λ_ν [I − (1−ε)Λ_ν]⁻¹ (1−ε) J_*,ν   (source light incl. scattering)
# Then F(T) = Σ_ν w_ν κ_ν (J0_ν + (K_ν − I) B_ν(T)) is a closed nonlinear system in the
# node temperatures alone. It is solved by Newton iteration with the exact Jacobian
#     ∂F_P/∂T_Q = Σ_ν w_ν κ_ν(P) [K_ν(P,Q) − δ_PQ] ∂B_ν/∂T(T_Q).
# This is complete linearisation: it converges in a few steps at any IR optical depth,
# whereas plain Λ-iteration on T stalls when the torus is optically thick in the IR.
# Global check: bolometric torus luminosity over all directions = bolometric luminosity
# intercepted from the source (nothing is lost, only reprocessed).

"∂B_ν/∂T, written to avoid overflow"
function dplanck_dT(ν, T)
    T ≤ 0 && return 0.0
    x = h_P * ν / (k_B * T)
    x > 700 && return 0.0
    em = exp(-x)
    return 2h_P * ν^3 / c_l^2 * em / (1 - em)^2 * x / T
end

Base.@kwdef struct REModel{FL,Fτ,Fε}
    length_cm::Float64 = 1.0 * pc
    # central source L_ν [erg s⁻¹ Hz⁻¹]: 10⁴⁵ erg/s blackbody at 10⁵ K
    Lnu::FL  = ν -> 1e45 * π * planck(ν, 1e5) / (σ_SB * 1e20)
    # tube optical depth (centre → surface) vs ν: ∝ 1/λ with τ0 = 10 at 1 μm,
    # saturating at 100 shortward of 0.1 μm
    tau0::Fτ = ν -> 10.0 * min(ν / (c_l / μm), 10.0)
    # absorbing fraction κ/(κ+σ) vs ν
    eps::Fε  = ν -> 0.5
    # frequency grid (must cover both the source and the re-emitted IR)
    nu::Vector{Float64} = 10 .^ collect(range(log10(c_l / (1000μm)), log10(c_l / (0.01μm)); length = 40))
end

"Precompute, at every frequency, χ_ν at the nodes, J0_ν and K_ν."
function re_setup(base::Torus, g::TGrid, m::REModel; verbose = true)
    N = nnodes(g); Nd = length(g.d); ℓ = m.length_cm
    ν = m.nu; Nν = length(ν)
    lnν = log.(ν); wν = zeros(Nν)                 # trapezoid in ln ν: ∫ f dν = Σ w f
    for q in 1:Nν-1
        h = lnν[q+1] - lnν[q]
        wν[q] += 0.5h * ν[q]; wν[q+1] += 0.5h * ν[q+1]
    end
    ts = Torus[]; κ = zeros(N, Nν); J0 = zeros(N, Nν); K = Vector{Matrix{Float64}}(undef, Nν)
    Jstar = zeros(N, Nν)
    for (q, νq) in enumerate(ν)
        tm = @elapsed begin
            t = Torus(R0 = base.R0, a = base.a, tau0 = m.tau0(νq), eps = m.eps(νq), B = 0.0)
            push!(ts, t); ε = t.eps
            Js = direct_J(t, g) .* (m.Lnu(νq) / (16π^2 * ℓ^2))
            Λ  = build_lambda(t, g)
            F  = lu(I - (1 - ε) * Λ)
            J0[:, q] = Js .+ Λ * (F \ ((1 - ε) .* Js))
            K[q]     = Λ * (F \ (ε * Matrix{Float64}(I, N, N)))
            Jstar[:, q] = Js
            for P in 1:N
                κ[P, q] = ε * chi_d(t, g.d[(P - 1) % Nd + 1]) / ℓ    # cm⁻¹
            end
        end
        verbose && @printf("  ν %2d/%d  λ = %8.3f μm  τ0 = %9.3g  (%.1f s)\n",
                           q, Nν, c_l / νq / μm, m.tau0(νq), tm)
    end
    return (ν = ν, wν = wν, ts = ts, κ = κ, J0 = J0, K = K, Jstar = Jstar)
end

"Newton iteration for the radiative-equilibrium temperatures."
function solve_re(base::Torus, g::TGrid, m::REModel, pre; T0 = 300.0, tol = 1e-6,
                  maxit = 50, verbose = true)
    N = nnodes(g); Nν = length(pre.ν)
    T = fill(float(T0), N)
    B = zeros(N, Nν); dB = zeros(N, Nν)
    for it in 1:maxit
        for q in 1:Nν, P in 1:N
            B[P, q] = planck(pre.ν[q], T[P]); dB[P, q] = dplanck_dT(pre.ν[q], T[P])
        end
        Fr  = zeros(N); Jac = zeros(N, N)
        for q in 1:Nν
            wκ = pre.wν[q] .* pre.κ[:, q]
            Jq = pre.J0[:, q] .+ pre.K[q] * B[:, q]
            Fr .+= wκ .* (Jq .- B[:, q])
            Jac .+= (wκ .* pre.K[q]) .* dB[:, q]'
            for P in 1:N
                Jac[P, P] -= wκ[P] * dB[P, q]
            end
        end
        δT = -(Jac \ Fr)
        # damping: at most a factor of 2 change per step
        λd = 1.0
        for P in 1:N
            δT[P] < -0.5T[P] && (λd = min(λd, -0.5T[P] / δT[P]))
            δT[P] >  1.0T[P] && (λd = min(λd,  1.0T[P] / δT[P]))
        end
        T .+= λd .* δT
        T .= max.(T, 2.7)
        rel = maximum(abs.(λd .* δT) ./ T)
        verbose && @printf("  Newton it %2d   max |δT/T| = %.2e   (T: %.0f – %.0f K)\n",
                           it, rel, minimum(T), maximum(T))
        rel < tol && break
    end
    # final source functions and mean intensities at every frequency
    S = zeros(N, Nν); J = zeros(N, Nν)
    for q in 1:Nν
        Bq = planck.(pre.ν[q], T); ε = pre.ts[q].eps
        J[:, q] = pre.J0[:, q] .+ pre.K[q] * Bq
        S[:, q] = (1 - ε) .* J[:, q] .+ ε .* Bq
    end
    return (T = T, S = S, J = J)
end

"Bolometric energy check: (∫ L_torus dν over all directions, ∫ L_ν,intercepted dν)."
function re_energy_check(g::TGrid, m::REModel, pre, sol; ninc = 8, npix = 101)
    μ, w = gauss_legendre_half(ninc); μf, wf = gauss_legendre_half(400)
    Lout = 0.0; Lint = 0.0
    for q in eachindex(pre.ν)
        t = pre.ts[q]
        Lν_out = sum(wm * 4π * image(t, g, sol.S[:, q], acos(mm); npix).Fsc
                     for (mm, wm) in zip(μ, w)) * m.length_cm^2
        fint = sum(wf[k] * (1 - exp(-tau_from_source(t, (sqrt(1 - μf[k]^2), 0.0, μf[k]),
                                                       10 * (t.R0 + t.a)))) for k in eachindex(μf))
        Lout += pre.wν[q] * Lν_out
        Lint += pre.wν[q] * m.Lnu(pre.ν[q]) * fint
    end
    return Lout, Lint
end

function demo_re(; Nd = 30, Nψ = 31)
    @printf("threads: %d\n", Threads.nthreads())
    t = Torus(); m = REModel(); g = make_grid(t; Nd, Nψ)
    println("precomputing Λ, J0, K at $(length(m.nu)) frequencies ($(nnodes(g)) nodes)")
    tm = @elapsed pre = re_setup(t, g, m; verbose = false)
    @printf("  done in %.0f s\n", tm)
    sol = solve_re(t, g, m, pre)

    # optically thin reference at the inner edge: what an isolated grain/gas parcel would reach
    open("torus_T_RE.csv", "w") do io
        println(io, "R,z,T")
        for P in 1:nnodes(g)
            R, z = node_RZ(t, g, P); @printf(io, "%.6f,%.6f,%.3f\n", R, z, sol.T[P])
        end
    end
    Nd_ = length(g.d); Nψ_ = length(g.ψ)
    for (lab, k) in (("inner face (ψ = π)  ", Nψ_), ("top (ψ = π/2)       ", (Nψ_ + 1) ÷ 2), ("outer face (ψ = 0)  ", 1))
        @printf("  T %s surface %6.0f K   mid %6.0f K   centre %6.0f K\n", lab,
                sol.T[node(g, Nd_, k)], sol.T[node(g, Nd_ ÷ 2, k)], sol.T[node(g, 1, k)])
    end

    incs = (0, 30, 60, 90)
    open("torus_sed_RE.csv", "w") do io
        println(io, "nu_Hz,lambda_um,Lnu_source," *
                join(("Lnu_torus_i$(i),Lnu_direct_i$(i)" for i in incs), ","))
        for q in eachindex(pre.ν)
            @printf(io, "%.6e,%.6e,%.6e", pre.ν[q], c_l / pre.ν[q] / μm, m.Lnu(pre.ν[q]))
            for i in incs
                res = image(pre.ts[q], g, sol.S[:, q], deg2rad(i); npix = 121)
                @printf(io, ",%.6e,%.6e", 4π * res.Fsc * m.length_cm^2, m.Lnu(pre.ν[q]) * res.att)
            end
            println(io)
        end
    end
    for λ in (30.0, 10.0, 3.0, 0.5)
        q = argmin(abs.(c_l ./ pre.ν ./ μm .- λ))
        for i in (30, 60, 90)
            write_image(@sprintf("torus_image_RE_%gum_i%d.csv", c_l / pre.ν[q] / μm, i),
                        image(pre.ts[q], g, sol.S[:, q], deg2rad(i); npix = 161))
        end
    end
    Lout, Lint = re_energy_check(g, m, pre, sol)
    @printf("bolometric check: L_torus(all directions) / L_intercepted = %.4f\n", Lout / Lint)
    @printf("  (L_intercepted / L_source = %.3f)\n", Lint / 1e45)
    println("wrote torus_T_RE.csv, torus_sed_RE.csv, torus_image_RE_*.csv")
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode = isempty(ARGS) ? "re" : ARGS[1]
    if mode == "scattering"
        demo_scattering()          # pure scattering, τ0 = 1, 10, 100
    elseif mode == "prescribed"
        demo_thermal()             # thermal emission with a prescribed T
    else
        demo_re()                  # radiative equilibrium (default)
    end
end