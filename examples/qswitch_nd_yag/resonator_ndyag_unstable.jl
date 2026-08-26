# resonator_ndyag_unstable.jl

"""
Unstable Resonator Topology - qswitch Nd:YAG Configuration
"""

using Random: rand!
using FFTW: plan_fft, plan_ifft

# Explicit import (not just `using ResonatorJulia`) is required so that the
# plain `function cavity_pass!(...)`/etc. definitions below add methods to
# these package functions instead of shadowing them with new, disconnected
# ones — see the ResonatorTopology docstring in resonator_engine.jl.
import ResonatorJulia: cavity_pass!, initialize_gain_medium, extract_inversion_energy

# ============================================================================
# TOPOLOGY DEFINITION
# ============================================================================

struct UnstableNdYAGTopology <: ResonatorTopology end

# ============================================================================
# GAIN MEDIUM INITIALISATION (engine interface)
# ============================================================================

"""
    initialize_gain_medium(::UnstableNdYAGTopology, params, config, elements)

Initialise the 4-level Nd:YAG gain medium as a plain population-inversion
matrix `N` (upper − lower ≈ upper for a 4-level system). `N_initial` is
kept for energy bookkeeping in [`extract_inversion_energy`](@ref).

GPU note: no changes needed here — if `elements.gain_aperture` is a
`CuArray` (`build_elements(...; gpu=true)`), broadcasting a scalar
against it below produces a `CuArray` automatically, so `N` and
`N_initial` inherit GPU residency for free.
"""
function initialize_gain_medium(::UnstableNdYAGTopology, params::SimParams, config, elements)
    N         = params.n0 * config.initial_inversion .* elements.gain_aperture
    N_initial = copy(N)
    return N, N_initial
end

"""
    extract_inversion_energy(::UnstableNdYAGTopology, N_initial, N_final, params, config)

Energy extracted from the Nd:YAG gain medium over the whole pulse, from
the stored inversion difference `ΔN` integrated over the rod volume.
Factor `0.5` accounts for both passes per round-trip; `1/gamma` corrects
for quantum efficiency.
"""
function extract_inversion_energy(::UnstableNdYAGTopology, N_initial, N_final, params, config)
    return 0.5 * (1 / params.gamma) *
           sum(N_initial .- N_final) *
           params.h * params.c0 / params.lam *
           params.delta^2 *
           (config.d1 + config.dpal * config.nrod + config.d2)
end

# ============================================================================
# ROTATING PRISM PHASE
# ============================================================================

"""
    compute_prism_phase(iteration, params, config, elements)

Compute rotating prism phase for the given main-loop iteration.

The prism tilt angle `alpha` sweeps linearly from `config.prism_alpha_start`
to `config.prism_alpha_end` over the course of the simulation. The total
number of iterations `N_total` is derived from the simulation time limits so
the sweep stays correct regardless of changes to `max_time` or
`max_iterations`. With `prism_alpha_start == prism_alpha_end == 0` (the
default), `alpha` is always `0` and the returned phase is the identity —
no effect on `cavity_pass!`.

GPU note: unlike the other optical elements, this one is recomputed fresh
every pass rather than built once in `build_elements`, so it can't just
inherit GPU residency from a `to_dev(...)` call made at setup time. Instead
it checks `elements.filter` (already placed on the correct backend by
`build_elements(...; gpu=...)`) and matches it, so the multiply against
`E_first` in `cavity_pass!` always has both operands on the same backend.
"""
function compute_prism_phase(iteration::Int, params::SimParams, config, elements)
    N_total = min(config.max_iterations, floor(Int, config.max_time / (2 * config.Tres)))
    alpha   = config.prism_alpha_start +
              (config.prism_alpha_end - config.prism_alpha_start) * iteration / N_total
    phase = tilt_phase(alpha, 0.0, params)
    return elements.filter isa CuArray ? cu(phase) : phase
end

# ============================================================================
# ELEMENT CONSTRUCTION
# ============================================================================

"""
    build_elements(config, params; gpu=false)

Construct all optical elements for this resonator topology.

`gpu=true` moves every element array to the GPU via `cu(...)`. Everything
built from these elements later (`gain_lens` here, `N` in
`initialize_gain_medium`, `E_cw`/`E_ccw` once seeded the same way)
inherits GPU residency automatically through broadcasting — nothing else
needs a `gpu` flag threaded through it.
"""
function build_elements(config, params::SimParams; gpu::Bool=false)
    to_dev = gpu ? cu : identity

    # Computed once here so both the individual fields below and the
    # precomputed gain_lens product (used in cavity_pass!) reuse the same
    # arrays instead of calling aperture()/lens_phase() twice.
    gain_aperture = to_dev(aperture(config.r_rod, 4, params))
    rod_lens      = to_dev(lens_phase(config.f_rod, params))

    # FFT/IFFT plans, built once here and reused by every propagate() call in
    # cavity_pass! instead of replanning (cuFFT/FFTW) on every single call.
    # Sample must be ComplexF64 on the same backend as gain_aperture: fields
    # (E_cw/E_ccw) are always ComplexF64 (see _zeros_like in resonator_engine.jl),
    # even though to_dev/cu demotes real arrays like gain_aperture to Float32.
    fft_sample = similar(gain_aperture, ComplexF64)

    # Angular filter, computed once here so it can be fused directly into
    # each propagator below instead of being multiplied in on every single
    # propagate() call.
    filt = to_dev(angular_filter(1/(2*params.delta), 100, params))

    # Also computed once here so the sqrt()s below can reuse it, since it's
    # otherwise the same static array recomputed inside cavity_pass! twice
    # every pass for the output-coupling split.
    output_refl = to_dev(gaussian_mirror_reflection(
        config.R0_gauss,
        config.R_edge_gauss,
        config.w_gauss,
        config.gauss_order,
        config.gauss_x_offset,
        config.gauss_y_offset,
        params))

    elements = (
        fft_plan = plan_fft(fft_sample),
        ifft_plan = plan_ifft(fft_sample),

        # Angular filtering for numerical stability
        filter = filt,

        # Mirrors
        rear = to_dev(curved_mirror_phase(config.R_rear, params)),
        output = to_dev(curved_mirror_phase(config.R_out, params)),
        output_refl = output_refl,
        # Precomputed since output_refl is static but was otherwise put
        # through sqrt.() twice on every single cavity_pass! call
        sqrt_refl  = sqrt.(output_refl),
        sqrt_trans = sqrt.(1.0 .- output_refl),

        # Propagation phase factors, pre-fused with the angular filter above
        # (both static for the whole simulation) so cavity_pass! multiplies
        # by one combined spectral factor per propagate() call instead of two.
        prop_d1  = to_dev(phase_propagator(config.d1, 1.0, params)) .* filt,
        prop_d2  = to_dev(phase_propagator(config.d2, 1.0, params)) .* filt,
        prop_rod = to_dev(phase_propagator(config.dpal, config.nrod, params)) .* filt,

        # Gain medium
        gain_aperture = gain_aperture,
        rod_lens = rod_lens,
        # Precomputed combined aperture+lens factor, since the two are always
        # applied back-to-back with nothing in between (elementwise multiply
        # commutes, so the product can be built once here instead of being
        # recomputed as two separate passes/allocations on every cavity_pass! call)
        gain_lens = gain_aperture .* rod_lens,

        # Output coupling optics
        out_lens = to_dev(lens_phase(config.f_out_lens, params)),
    )

    return elements
end

# ============================================================================
# SINGLE CAVITY PASS
# ============================================================================

"""
    cavity_pass!(::UnstableNdYAGTopology, E_first, E_second, N, elements,
                 loss_factor, params, config, iteration=0)

One complete cavity pass with both beams:

- `E_first`:  output mirror → d1 → rod (amplified) → d2 → rear mirror
- `E_second`: rear mirror → d2 → rod (amplified) → d1 → output coupling
"""
function cavity_pass!(
    ::UnstableNdYAGTopology,
    E_first,       # First beam (output→rear)
    E_second,      # Second beam (rear→output)
    N,
    elements,
    loss_factor,
    params::SimParams,
    config,
    iteration::Int = 0   # unused for Nd:YAG, present for interface compatibility
)
    @timeit to "cavity_pass" begin
    # Rotating prism phase for this iteration (identity when
    # prism_alpha_start == prism_alpha_end == 0, the default)
    prism_phase = compute_prism_phase(iteration, params, config, elements)

    # === First beam: Output mirror → rear mirror ===
    @timeit to "prop_d1 (first)" E_first = propagate(E_first, elements.prop_d1; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)
    # gain_aperture .* rod_lens fused into precomputed gain_lens; .*= is an
    # in-place, fused broadcast (no intermediate allocation, single pass)
    E_first .*= elements.gain_lens
    @timeit to "prop_rod (first)" E_first = propagate(E_first, elements.prop_rod; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)

    @timeit to "amplify (first)" N, E_first = amplify(N, E_first, elements.gain_aperture, params, config)

    # rod_lens, gain_aperture, loss_factor all fused into one in-place pass
    E_first .*= elements.gain_lens .* loss_factor
    @timeit to "prop_d2 (first)" E_first = propagate(E_first, elements.prop_d2; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)
    E_first = elements.rear .* E_first .* prism_phase   # rear mirror + rotating prism

    # === Second beam: Rear mirror → output coupling ===
    @timeit to "prop_d2 (second)" E_second = propagate(E_second, elements.prop_d2; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)
    # loss_factor, gain_aperture, rod_lens fused into one in-place pass
    E_second .*= loss_factor .* elements.gain_lens
    @timeit to "prop_rod (second)" E_second = propagate(E_second, elements.prop_rod; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)

    @timeit to "amplify (second)" N, E_second = amplify(N, E_second, elements.gain_aperture, params, config)

    E_second .*= elements.gain_lens
    @timeit to "prop_d1 (second)" E_second = propagate(E_second, elements.prop_d1; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)

    # Output coupling (sqrt_trans/sqrt_refl precomputed in build_elements,
    # since output_refl is static but this runs on every single pass)
    E_out    = elements.out_lens .* E_second .* elements.sqrt_trans
    E_second = E_second .* elements.sqrt_refl .* elements.output #.* prism_phase

    end

    return E_first, E_second, N, E_out
end

# ============================================================================
# GAIN MEDIUM DYNAMICS
# ============================================================================

"""
    amplify(N, E, aperture_mask, params, config)

Amplify field `E` through the gain medium using the exact analytic
solution of the two-equation rate system (logistic reduction) rather
than numerical integration:

    df/dt = a*f*N,   dN/dt = -b*f*N

Correct Nd:YAG coefficients, integrated over the rod transit time
`config.Tpal`:

    a = sigma * c0 / nrod
    b = 2 * sigma * c0 / nrod

GPU note: rewritten to avoid two constructs that don't parallelize —
(1) a per-pixel comprehension calling `rand()` one element at a time,
and (2) a manual `for idx in eachindex(...)` loop, which requires scalar
indexing. CUDA.jl disallows scalar indexing on CuArrays by default (a
silent one-thread-at-a-time killer if allowed), so both are replaced
with vectorized, branch-free broadcasts using `ifelse.`. This version is
backend-agnostic: it runs correctly on plain CPU Arrays too, so no
separate CPU/GPU code path is needed.
"""
function amplify(N, E, aperture_mask, params::SimParams, config)
    # Physical parameters (corrected)
    a    = params.sig * params.c0 / config.nrod
    b    = 2.0 * params.sig * params.c0 / config.nrod
    Ttot = config.Tpal

    # Add spontaneous emission.
    # `similar(aperture_mask, Float64)` allocates on whatever backend
    # aperture_mask lives on (CuArray or Array); `rand!` fills it with one
    # kernel launch (CUDA.jl overloads rand! for CuArray) instead of the
    # original one-rand()-call-per-pixel comprehension.
    theta        = rand!(similar(aperture_mask, Float64))
    random_phase = ifelse.(aperture_mask .> 0.1, cis.(2π .* theta), zero(ComplexF64))
    E_init = E .+ sqrt.(max.(N, 0.0) .* config.Tpal / params.Tfluor / 100) .* random_phase

    # Initial conditions
    I0 = abs2.(E_init)
    N0 = max.(N, 0.0)

    # Solve for I_out and N_out
    # Note: a and b share the same base factor (sigma*c0/nrod), so they are
    # either both zero or both nonzero — degenerate single-coefficient cases
    # cannot occur independently.
    if iszero(a)
        # Both a and b are zero: static system
        I_out, N_out = I0, N0
    else
        # General case: conserved quantity C = b*I + a*N
        # (C ≥ 0 for physical inputs; C = 0 only when both I0 and N0 are zero)
        C = b .* I0 .+ a .* N0

        # Vectorized replacement for the original per-pixel loop. C is
        # always >= 0 physically, so `abs(C) > 1e-300` from the scalar
        # version becomes `C > 1e-300` here. The denom==0 guard and the
        # C<=1e-300 guard are both branch-free via ifelse.; when C≈0 the
        # candidate value is 0/tiny≈0 anyway, so this matches the original
        # logic exactly, just without a per-pixel if/else.
        exp_term    = exp.(-C .* Ttot)
        denom       = b .* I0 .+ (C .- b .* I0) .* exp_term
        denom       = ifelse.(denom .== 0.0, denom .+ 1e-300, denom)
        I_candidate = C .* I0 ./ denom
        I_out       = ifelse.(C .> 1e-300, max.(I_candidate, 0.0), zero(eltype(I0)))

        N_out = max.((C .- b .* I_out) ./ a, 0.0)
    end

    # Compute output field
    E_out = E_init .* sqrt.(I_out ./ (I0 .+ 1e-12))

    return N_out, E_out
end

# ============================================================================
# CONFIGURATION VALIDATION
# ============================================================================

"""
    validate_config(config)

Check that all parameters required by this topology are present in
`config`, raising an error listing any that are missing.
"""
function validate_config(config)
    required = [
        :d1, :d2, :r_rod, :dpal, :nrod,
        :R_rear, :R_out,
        :R0_gauss, :R_edge_gauss, :w_gauss, :gauss_order,
        :gauss_x_offset, :gauss_y_offset,
        :f_rod, :f_out_lens,
        :loss, :loss_modulation, :initial_inversion,
        :Tres, :Tpal,
        :max_time, :max_iterations, :progress_interval,
        # Rotating prism sweep
        :prism_alpha_start, :prism_alpha_end
    ]

    missing_fields = [field for field in required if !haskey(config, field)]

    if !isempty(missing_fields)
        error("Configuration missing required fields: $(missing_fields)")
    end

    if !isa(config.loss_modulation, Function)
        error("config.loss_modulation must be a function")
    end

    return true
end
