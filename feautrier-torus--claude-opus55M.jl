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

Only Base Julia + LinearAlgebra + Printf. Run with  julia -t auto feautrier_torus.jl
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
# Demo: τ0 = 1, 10, 100, pure scattering
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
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