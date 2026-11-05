# resonator_ndyag_unstable.jl

"""
Unstable Resonator Topology - qswitch Nd:YAG Configuration
"""

using Random: rand!
using FFTW: plan_fft, plan_ifft

# `import`, not just `using`: see the ResonatorTopology docstring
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
Both end up on the same backend (CPU or GPU) as `elements.gain_aperture`.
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

Recomputed every pass (not built in `build_elements`), so it is moved to
the GPU here whenever `elements.filter` is on the GPU.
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

`gpu=true` moves every element array to the GPU via `cu(...)`; arrays
derived from them later (fields, gain medium) follow automatically.
Everything static is precomputed here once rather than on every pass.
"""
function build_elements(config, params::SimParams; gpu::Bool=false)
    to_dev = gpu ? cu : identity

    gain_aperture = to_dev(aperture(config.r_rod, 4, params))
    rod_lens      = to_dev(lens_phase(config.f_rod, params))

    # FFT plans are for the ComplexF64 fields, so plan on a ComplexF64 sample
    # (cu demotes real arrays such as gain_aperture to Float32)
    fft_sample = similar(gain_aperture, ComplexF64)

    filt = to_dev(angular_filter(1/(2*params.delta), 100, params))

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
        # Amplitude reflection/transmission for the output coupling
        sqrt_refl  = sqrt.(output_refl),
        sqrt_trans = sqrt.(1.0 .- output_refl),

        # Propagation phase factors, pre-multiplied by the angular filter
        prop_d1= to_dev(phase_propagator(config.d1, 1.0, params)) .* filt,
        prop_d2  = to_dev(phase_propagator(config.d2, 1.0, params)) .* filt,
        prop_rod = to_dev(phase_propagator(config.dpal, config.nrod, params)) .* filt,

        # Gain medium
        gain_aperture = gain_aperture,
        rod_lens = rod_lens,
        # Rod aperture and thermal lens, always applied together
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

Both beams are in the rod at the same time, so they are amplified together
on the same inversion `N` (see `amplify` and README "Simultaneous
Amplification of the Two Beams").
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
    iteration::Int = 0   # main-loop counter; drives the rotating prism angle
)
    @timeit to "cavity_pass" begin
    # Rotating prism phase for this iteration (identity when
    # prism_alpha_start == prism_alpha_end == 0, the default)
    prism_phase = compute_prism_phase(iteration, params, config, elements)

    # === Both beams to the rod ===
    # First beam: output mirror → rod
    @timeit to "prop_d1 (first)" E_first = propagate(E_first, elements.prop_d1; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)
    E_first .*= elements.gain_lens                  # rod aperture + thermal lens
    @timeit to "prop_rod (first)" E_first = propagate(E_first, elements.prop_rod; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)

    # Second beam: rear mirror → rod
    @timeit to "prop_d2 (second)" E_second = propagate(E_second, elements.prop_d2; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)
    E_second .*= loss_factor .* elements.gain_lens  # cavity loss + rod aperture + thermal lens
    @timeit to "prop_rod (second)" E_second = propagate(E_second, elements.prop_rod; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)

    # === Both beams amplified together ===
    @timeit to "amplify" N, E_first, E_second = amplify(N, E_first, E_second, elements.gain_aperture, params, config)

    # === First beam: rod → rear mirror ===
    E_first .*= elements.gain_lens .* loss_factor   # rod aperture + thermal lens + cavity loss
    @timeit to "prop_d2 (first)" E_first = propagate(E_first, elements.prop_d2; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)
    E_first = elements.rear .* E_first .* prism_phase   # rear mirror + rotating prism

    # === Second beam: rod → output coupling ===
    E_second .*= elements.gain_lens                 # rod aperture + thermal lens
    @timeit to "prop_d1 (second)" E_second = propagate(E_second, elements.prop_d1; fft_plan=elements.fft_plan, ifft_plan=elements.ifft_plan)

    # Output coupling
    E_out   = elements.out_lens .* E_second .* elements.sqrt_trans
    E_second = E_second .* elements.sqrt_refl .* elements.output #.* prism_phase

    end

    return E_first, E_second, N, E_out
end

# ============================================================================
# GAIN MEDIUM DYNAMICS
# ============================================================================

"""
    amplify(N, E1, E2, aperture_mask, params, config) -> (N, E1, E2)

Amplify the two counter-propagating fields `E1` and `E2` through the gain
medium together, using the exact analytic solution of the rate equations
rather than numerical integration:

    df1/dt = a*f1*N,   df2/dt = a*f2*N,   dN/dt = -b*(f1 + f2)*N

Both beams see the same inversion, so f1/f2 stays constant and the total
f = f1 + f2 obeys df/dt = a*f*N, dN/dt = -b*f*N (logistic reduction, see
README). Both fields are therefore scaled by the same gain.

Correct Nd:YAG coefficients, integrated over the rod transit time
`config.Tpal`:

    a = sigma * c0 / nrod
    b = 2 * sigma * c0 / nrod

Written as branch-free broadcasts (no scalar indexing), so the same code
runs on CPU `Array`s and GPU `CuArray`s.
"""
function amplify(N, E1, E2, aperture_mask, params::SimParams, config)
    # Physical parameters (corrected)
    a    = params.sig * params.c0 / config.nrod
    b    = 2.0 * params.sig * params.c0 / config.nrod
    Ttot = config.Tpal

    # Add spontaneous emission to each beam (random phase inside the rod aperture)
    noise = sqrt.(max.(N, 0.0) .* config.Tpal / params.Tfluor / 100)
    random_phase() = ifelse.(aperture_mask .> 0.1, cis.(2π .* rand!(similar(aperture_mask, Float64))), zero(ComplexF64))
    E1_init = E1 .+ noise .* random_phase()
    E2_init = E2 .+ noise .* random_phase()

    # Initial conditions: total photon density of both beams
    I0 = abs2.(E1_init) .+ abs2.(E2_init)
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

        # Guards against denom == 0 and C ≈ 0 (no light, no inversion)
        exp_term   = exp.(-C .* Ttot)
        denom       = b .* I0 .+ (C .- b .* I0) .* exp_term
        denom       = ifelse.(denom .== 0.0, denom .+ 1e-300, denom)
        I_candidate = C .* I0 ./ denom
        I_out       = ifelse.(C .> 1e-300, max.(I_candidate, 0.0), zero(eltype(I0)))

        N_out = max.((C .- b .* I_out) ./ a, 0.0)
    end

    # Same gain for both fields
    gain = sqrt.(I_out ./ (I0 .+ 1e-12))

    return N_out, E1_init .* gain, E2_init .* gain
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
