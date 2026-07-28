# resonator_ndyag_unstable.jl

"""
Unstable Resonator Topology - qswitch Nd:YAG Configuration
"""

# ============================================================================
# TOPOLOGY DEFINITION
# ============================================================================

struct UnstableNdYAGTopology <: ResonatorTopology end

# ============================================================================
# GAIN MEDIUM INITIALISATION (engine interface)
# ============================================================================

function initialize_gain_medium(::UnstableNdYAGTopology, params::SimParams, config, elements)
    """
    Initialise the 4-level Nd:YAG gain medium.

    Returns a plain population-inversion matrix N (upper − lower ≈ upper for 4-level).
    N_initial is kept for energy bookkeeping in extract_inversion_energy.
    """
    N         = params.n0 * config.initial_inversion .* elements.gain_aperture
    N_initial = copy(N)
    return N, N_initial
end

function extract_inversion_energy(::UnstableNdYAGTopology, N_initial, N_final, params, config)
    """
    Energy extracted from the Nd:YAG gain medium over the whole pulse.

    Uses the stored difference ΔN integrated over the rod volume.
    Factor 0.5 accounts for both passes per round-trip; 1/gamma corrects
    for quantum efficiency.
    """
    return 0.5 * (1 / params.gamma) *
           sum(N_initial .- N_final) *
           params.h * params.c0 / params.lam *
           params.delta^2 *
           (config.d1 + config.dpal * config.nrod + config.d2)
end

# ============================================================================
# ELEMENT CONSTRUCTION
# ============================================================================

function build_elements(config, params::SimParams)
    """
    Construct all optical elements for this resonator topology.
    """
    
    # Computed once here so both the individual fields below and the
    # precomputed gain_lens product (used in cavity_pass!) reuse the same
    # arrays instead of calling aperture()/lens_phase() twice.
    gain_aperture = aperture(config.r_rod, 4, params)
    rod_lens      = lens_phase(config.f_rod, params)
    
    elements = (
        # Angular filtering for numerical stability
        filter = angular_filter(1/(2*params.delta), 100, params),
        
        # Mirrors
        rear = curved_mirror_phase(config.R_rear, params),
        output = curved_mirror_phase(config.R_out, params),
        output_refl = gaussian_mirror_reflection(
            config.R0_gauss, 
            config.R_edge_gauss,     
            config.w_gauss, 
            config.gauss_order, 
            config.gauss_x_offset,    
            config.gauss_y_offset,    
            params),
        
        # Propagation phase factors
        prop_d1 = phase_propagator(config.d1, 1.0, params),
        prop_d2 = phase_propagator(config.d2, 1.0, params),
        prop_rod = phase_propagator(config.dpal, config.nrod, params),
        
        # Gain medium
        gain_aperture = gain_aperture,
        rod_lens = rod_lens,
        # Precomputed combined aperture+lens factor, since the two are always
        # applied back-to-back with nothing in between (elementwise multiply
        # commutes, so the product can be built once here instead of being
        # recomputed as two separate passes/allocations on every cavity_pass! call)
        gain_lens = gain_aperture .* rod_lens,
        
        # Output coupling optics
        out_lens = lens_phase(config.f_out_lens, params),
    )
    
    return elements
end

# ============================================================================
# SINGLE CAVITY PASS
# ============================================================================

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
    """
    Single complete cavity pass with both beams.

    E_first:  Output mirror → d1 → rod (amplified) → d2 → rear mirror
    E_second: Rear mirror → d2 → rod (amplified) → d1 → output coupling
    """
    @timeit to "cavity_pass" begin
    # === First beam: Output mirror → rear mirror ===
    @timeit to "prop_d1 (first)" E_first = propagate(E_first, elements.prop_d1, elements.filter)
    # gain_aperture .* rod_lens fused into precomputed gain_lens; .*= is an
    # in-place, fused broadcast (no intermediate allocation, single pass)
    E_first .*= elements.gain_lens
    @timeit to "prop_rod (first)" E_first = propagate(E_first, elements.prop_rod, elements.filter)

    @timeit to "amplify (first)" N, E_first = amplify(N, E_first, elements.gain_aperture, params, config)

    # rod_lens, gain_aperture, loss_factor all fused into one in-place pass
    E_first .*= elements.gain_lens .* loss_factor
    @timeit to "prop_d2 (first)" E_first = propagate(E_first, elements.prop_d2, elements.filter)
    E_first = elements.rear .* E_first

    # === Second beam: Rear mirror → output coupling ===
    @timeit to "prop_d2 (second)" E_second = propagate(E_second, elements.prop_d2, elements.filter)
    # loss_factor, gain_aperture, rod_lens fused into one in-place pass
    E_second .*= loss_factor .* elements.gain_lens
    @timeit to "prop_rod (second)" E_second = propagate(E_second, elements.prop_rod, elements.filter)

    @timeit to "amplify (second)" N, E_second = amplify(N, E_second, elements.gain_aperture, params, config)

    E_second .*= elements.gain_lens
    @timeit to "prop_d1 (second)" E_second = propagate(E_second, elements.prop_d1, elements.filter)

    # Output coupling
    E_out    = elements.out_lens .* E_second .* sqrt.(1.0 .- elements.output_refl)
    E_second = E_second .* sqrt.(elements.output_refl) .* elements.output

    end

    return E_first, E_second, N, E_out
end

# ============================================================================
# GAIN MEDIUM DYNAMICS
# ============================================================================

function amplify(N, E, aperture_mask, params::SimParams, config)
    """
    Amplify electromagnetic field through gain medium using analytic solution
    of the two-equation system (logistic reduction).

    Rate equations:   df/dt = a*f*N,   dN/dt = -b*f*N

    Correct Nd:YAG coefficients (integrated over rod transit time Tpal):
        a = sigma * c0 / nrod
        b = 2 * sigma * c0 / nrod
        Ttot = Tpal   (rate equations apply only inside the rod)
    """
    # Physical parameters (corrected)
    a    = params.sig * params.c0 / config.nrod
    b    = 2.0 * params.sig * params.c0 / config.nrod
    Ttot = config.Tpal
    
    # Add spontaneous emission
    random_phase = [aperture_mask[i,j] > 0.1 ? exp(2π*im*rand()) : 0.0+0.0im 
                    for i in 1:params.n, j in 1:params.n]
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
        
        I_out = similar(I0)
        for idx in eachindex(I0)
            if abs(C[idx]) > 1e-300
                exp_term = exp(-C[idx] * Ttot)
                denom    = b * I0[idx] + (C[idx] - b * I0[idx]) * exp_term
                denom    = denom + (denom == 0.0) * 1e-300
                I_out[idx] = C[idx] * I0[idx] / denom
            else
                I_out[idx] = 0.0
            end
        end
        
        N_out = (C .- b .* I_out) ./ a
    end
    
    # Clamp numerical negatives
    N_out = max.(N_out, 0.0)
    I_out = max.(I_out, 0.0)
    
    # Compute output field
    E_out = E_init .* sqrt.(I_out ./ (abs2.(E_init) .+ 1e-12))
    
    return N_out, E_out
end

# ============================================================================
# CONFIGURATION VALIDATION
# ============================================================================

function validate_config(config)
    """
    Check that all required parameters are present for this topology.
    """
    required = [
        :d1, :d2, :r_rod, :dpal, :nrod,
        :R_rear, :R_out,
        :R0_gauss, :R_edge_gauss, :w_gauss, :gauss_order,
        :gauss_x_offset, :gauss_y_offset,
        :f_rod, :f_out_lens, 
        :loss, :loss_modulation, :initial_inversion,
        :Tres, :Tpal,
        :max_time, :max_iterations, :progress_interval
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