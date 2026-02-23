# resonator_ndyag_unstable.jl

"""
Unstable Resonator Topology - Nd:YAG Configuration

Simplified to use a single optical path function with swapped arguments.
"""

include("../../core/resonator_engine.jl")
include("../../core/optics.jl")

# ============================================================================
# TOPOLOGY DEFINITION
# ============================================================================

struct UnstableNdYAGTopology <: ResonatorTopology end

# ============================================================================
# ELEMENT CONSTRUCTION
# ============================================================================

function build_elements(config, params::SimParams)
    """
    Construct all optical elements for this resonator topology.
    
    Required config fields:
    - Geometry: d1, d2, dpal, nrod, r_rod
    - Mirrors: R_rear, R_out
    - Output coupling: R0_gauss, R_edge_gauss, w_gauss, gauss_order, 
                       gauss_x_offset, gauss_y_offset, f_out_lens
    - Lenses: f_rod
    """
    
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
        gain_aperture = aperture(config.r_rod, 4, params),
        rod_lens = lens_phase(config.f_rod, params),
        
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
    E_first,    # First beam (output→rear)
    E_second,   # Second beam (rear→output)
    N, 
    elements, 
    loss_factor, 
    params::SimParams,
    config
)
    """
    Single complete cavity pass with both beams.
    
    E_first:  Output mirror → d1 → rod (amplified) → d2 → rear mirror
    E_second: Rear mirror → d2 → rod (amplified) → d1 → output coupling
    
    Forward pass:  cavity_pass!(topology, E_cw, E_ccw, ...)
    Backward pass: cavity_pass!(topology, E_ccw, E_cw, ...)
    """
    
    # === First beam: Output mirror → rear mirror ===
    E_first = propagate(E_first, elements.prop_d1, elements.filter)
    E_first = elements.gain_aperture .* E_first
    E_first = elements.rod_lens .* E_first
    E_first = propagate(E_first, elements.prop_rod, elements.filter)
    
    N, E_first = amplify(N, E_first, elements.gain_aperture, params, config)
    
    E_first = elements.rod_lens .* E_first
    E_first = elements.gain_aperture .* E_first
    E_first = loss_factor .* E_first
    E_first = propagate(E_first, elements.prop_d2, elements.filter)
    E_first = elements.rear .* E_first
    
    # === Second beam: Rear mirror → output coupling ===
    E_second = propagate(E_second, elements.prop_d2, elements.filter)
    E_second = loss_factor .* E_second
    E_second = elements.gain_aperture .* E_second
    E_second = elements.rod_lens .* E_second
    E_second = propagate(E_second, elements.prop_rod, elements.filter)
    
    N, E_second = amplify(N, E_second, elements.gain_aperture, params, config)
    
    E_second = elements.rod_lens .* E_second
    E_second = elements.gain_aperture .* E_second
    E_second = propagate(E_second, elements.prop_d1, elements.filter)
    
    # Output coupling
    E_out = elements.out_lens .* E_second .* sqrt.(1.0 .- elements.output_refl)
    E_second = E_second .* sqrt.(elements.output_refl) .* elements.output
    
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

    Old (incorrect) coefficients — kept for reference, switch by uncommenting:
        b = params.sig * params.c0 / config.nrod
        a = b * config.dpal / (params.c0 * config.Tres)
        Ttot = config.Tres
    """
    # Physical parameters (corrected)
    a = params.sig * params.c0 / config.nrod
    b = 2.0 * params.sig * params.c0 / config.nrod
    Ttot = config.Tpal
    
    # Add spontaneous emission
    random_phase = [aperture_mask[i,j] > 0.1 ? exp(2π*im*rand()) : 0.0+0.0im 
                    for i in 1:params.n, j in 1:params.n]
    E_init = E .+ sqrt.(max.(N, 0.0) .* config.Tpal / params.Tfluor / 100) .* random_phase
    
    # Initial conditions
    I0 = abs2.(E_init)
    N0 = max.(N, 0.0)
    
    # Solve for I_out and N_out based on special cases
    if iszero(a) && iszero(b)
        I_out, N_out = I0, N0
    elseif iszero(a)
        I_out = I0
        N_out = N0 .* exp.(-b .* I0 .* Ttot)
    elseif iszero(b)
        I_out = I0 .* exp.(a .* N0 .* Ttot)
        N_out = N0
    else
        # General case: use conserved quantity C = b*I + a*N
        # (derived from: d/dt(f + a/b * N) = 0  =>  b*f + a*N = const)
        C = b .* I0 .+ a .* N0
        
        # Compute I_out using logistic solution
        I_out = similar(I0)
        for idx in eachindex(I0)
            if abs(C[idx]) > 1e-300  # C ≠ 0
                exp_term = exp(-C[idx] * Ttot)
                denom = b * I0[idx] + (C[idx] - b * I0[idx]) * exp_term
                denom = denom + (denom == 0.0) * 1e-300  # Protect against zero
                I_out[idx] = C[idx] * I0[idx] / denom
            elseif I0[idx] > 0.0     # C = 0, I0 ≠ 0
                I_out[idx] = I0[idx] / (1.0 + b * I0[idx] * Ttot)
            else                     # C = 0, I0 = 0
                I_out[idx] = 0.0
            end
        end
        
        # Recover N from conserved quantity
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
        :gauss_x_offset, :gauss_y_offset,  # ADDED
        :f_rod, :f_out_lens, 
        :loss, :loss_modulation, :initial_inversion,
        :Tres, :Tpal,
        :max_time, :max_iterations, :progress_interval
    ]
    
    missing = [field for field in required if !haskey(config, field)]
    
    if !isempty(missing)
        error("Configuration missing required fields: $(missing)")
    end
    
    # Verify loss_modulation is callable
    if !isa(config.loss_modulation, Function)
        error("config.loss_modulation must be a function")
    end
    
    return true
end