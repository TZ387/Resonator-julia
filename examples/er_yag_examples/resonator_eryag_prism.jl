# resonator_eryag_prism.jl

"""
Prism-Based Resonator Topology - Er:YAG Configuration

Er:YAG uses a rotating prism for beam steering and supports
3-level gain medium dynamics with cross-relaxation.
"""

include("../../core/resonator_engine.jl")
include("../../core/optics.jl")

# ============================================================================
# TOPOLOGY DEFINITION
# ============================================================================

struct PrismEr_YAGTopology <: ResonatorTopology end

# ============================================================================
# GAIN MEDIUM INITIALIZATION
# ============================================================================

function initialize_gain_medium(::PrismEr_YAGTopology, params::SimParams, config, elements)
    """
    Initialize 3-level gain medium with explicit lower (n1) and upper (n2) populations.
    
    Returns: ((n1_initial, n2_initial), (n1_initial_copy, n2_initial_copy))
    """
    n2_init = params.n0 * config.initial_inversion .* elements.gain_aperture
    n1_init = zeros(params.n, params.n)
    N = (n1_init, n2_init)
    N_initial = (copy(n1_init), copy(n2_init))
    return N, N_initial
end

# ============================================================================
# ROTATING PRISM PHASE
# ============================================================================

function compute_prism_phase(iteration::Int, params::SimParams)
    """
    Compute rotating prism phase for iteration number.
    
    MATLAB equivalent: rotirajoca_prizma = razjustiranost((5*count*3*0.4e-3/1269-5*3*0.2e-3), 0)
    where count is the main loop iteration (1 to nmax)
    
    In Julia, iteration corresponds to the main loop counter.
    Maps iteration count to continuously rotating prism angle.
    Returns phase matrix for application to rear mirror.
    """
    # Prism angle formula from MATLAB (iteration directly corresponds to count)
    alpha = (5 * iteration * 3 * 0.4e-3 / 1269) - (5 * 3 * 0.2e-3)
    
    # tilt_phase creates phase pattern for beam steering/misalignment
    # alpha: tilt in x direction, 0: no tilt in y direction
    return tilt_phase(alpha, 0.0, params)
end

# ============================================================================
# ELEMENT CONSTRUCTION
# ============================================================================

function build_elements(config, params::SimParams)
    """
    Construct all optical elements for Er:YAG prism resonator.
    
    Required config fields:
    - Geometry: d1, d2, dpal, nrod, r_rod
    - Mirrors: R_rear, R_out
    - Output coupling: R0_gauss, R_edge_gauss, w_gauss, gauss_order, 
                       gauss_x_offset, gauss_y_offset, f_out_lens
    - Lenses: f_rod
    - Er:YAG specific: alfa7, beta2, tau1, tau2, Wcross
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
    ::PrismEr_YAGTopology,
    E_first,    # First beam (output→rear)
    E_second,   # Second beam (rear→output)
    N_state,    # Er:YAG state: tuple (n1, n2) - lower and upper level populations
    elements, 
    loss_factor, 
    params::SimParams,
    config,
    iteration::Int = 0  # Main loop iteration (for rotating prism calculation)
)
    """
    Single complete cavity pass with both beams for Er:YAG resonator with rotating prism.
    
    E_first:  Output mirror → d1 → rod (amplified) → d2 → rear mirror
    E_second: Rear mirror → d2 → rod (amplified) → d1 → output coupling
    
    N_state: (n1, n2) - populations of lower and upper levels
    iteration: Main loop iteration number (corresponds to MATLAB count)
    
    Forward pass:  cavity_pass!(topology, E_cw, E_ccw, (n1, n2), ...)
    Backward pass: cavity_pass!(topology, E_ccw, E_cw, (n1, n2), ...)
    """
    
    n1, n2 = N_state
    
    # Compute rotating prism phase for this iteration
    prism_phase = compute_prism_phase(iteration, params)
    
    # === First beam: Output mirror → rear mirror ===
    E_first = propagate(E_first, elements.prop_d1, elements.filter)
    E_first = elements.gain_aperture .* E_first
    E_first = elements.rod_lens .* E_first
    E_first = propagate(E_first, elements.prop_rod, elements.filter)
    
    n1, n2, E_first = amplify_eryag(n1, n2, E_first, elements.gain_aperture, params, config)
    
    E_first = elements.rod_lens .* E_first
    E_first = elements.gain_aperture .* E_first
    E_first = loss_factor .* E_first
    E_first = propagate(E_first, elements.prop_d2, elements.filter)
    E_first = elements.rear .* prism_phase .* E_first  # Apply rear mirror with rotating prism
    
    # === Second beam: Rear mirror → output coupling ===
    E_second = propagate(E_second, elements.prop_d2, elements.filter)
    E_second = loss_factor .* E_second
    E_second = elements.gain_aperture .* E_second
    E_second = elements.rod_lens .* E_second
    E_second = propagate(E_second, elements.prop_rod, elements.filter)
    
    n1, n2, E_second = amplify_eryag(n1, n2, E_second, elements.gain_aperture, params, config)
    
    E_second = elements.rod_lens .* E_second
    E_second = elements.gain_aperture .* E_second
    E_second = propagate(E_second, elements.prop_d1, elements.filter)
    
    # Output coupling
    E_out = elements.out_lens .* E_second .* sqrt.(1.0 .- elements.output_refl)
    E_second = E_second .* sqrt.(elements.output_refl) .* elements.output
    
    return E_first, E_second, (n1, n2), E_out
end

# ============================================================================
# Er:YAG GAIN MEDIUM DYNAMICS (3-LEVEL WITH CROSS-RELAXATION)
# ============================================================================

function amplify_eryag(n1, n2, E, aperture_mask, params::SimParams, config)
    """
    Amplify electromagnetic field through Er:YAG gain medium using 
    Runge-Kutta 4 integration of the 3-level rate equations.
    
    System: Ground state (0), lower level (1), upper level (2)
    
    Rate equations:
        dn1/dt = sig*c*phi*(beta2*n2 - alfa7*n1) + n2/tau2 - n1/tau1 - 2*Wcross*n1^2
        dn2/dt = -sig*c*phi*(beta2*n2 - alfa7*n1) - n2/tau2 + Wcross*n1^2
        dphi/dt = sig*c*phi*(beta2*n2 - alfa7*n1)
    
    Cross-relaxation (2-for-1 upconversion):
        Two n1 ions → one promoted to n2 (factor 2 in dn1, factor 1 in dn2)
    
    Parameters extracted from config:
        alfa7: 0.04 (fractional population in lower level)
        beta2: 0.2 (branching ratio for stimulated emission)
        tau1: 0.004 s (lower level lifetime)
        tau2: 0.0001 s (upper level lifetime)
        Wcross: 2.5e-22 m³/s (cross-relaxation coefficient)
    """
    
    # Extract Er:YAG-specific parameters from config
    alfa7 = config.alfa7
    beta2 = config.beta2
    tau1 = config.tau1
    tau2 = config.tau2
    Wcross = config.Wcross
    
    # Physical parameters and integration settings
    a = params.sig * params.c0 / config.nrod
    del = 20                      # Time integration steps through rod
    dt = config.Tpal / del        # Time step
    
    # Add spontaneous emission
    N_N = n2 - n1
    random_phase = [aperture_mask[i,j] > 0.1 ? exp(2π*im*rand()) : 0.0+0.0im 
                    for i in 1:params.n, j in 1:params.n]
    E_init = E .+ sqrt.(max.(N_N, 0.0) .* config.Tpal / params.Tfluor / 100) .* random_phase
    
    # Initial conditions
    I0 = abs2.(E_init)
    n1_init = max.(n1, 0.0)
    n2_init = max.(n2, 0.0)
    
    # Runge-Kutta 4 integration
    I = copy(I0)
    n1_rk = copy(n1_init)
    n2_rk = copy(n2_init)
    
    for k in 1:del
        # === Step 1 ===
        stim1  = dt .* a .* I .* (beta2 .* n2_rk .- alfa7 .* n1_rk)
        cross1 = dt .* Wcross .* n1_rk.^2
        k1n1   =  stim1 .+ dt .* (n2_rk ./ tau2 .- n1_rk ./ tau1) .- 2 .* cross1
        k1n2   = -stim1 .- dt .* (n2_rk ./ tau2) .+ cross1
        k1I    =  stim1
        
        # === Step 2 ===
        n1_2 = n1_rk .+ k1n1 ./ 2
        n2_2 = n2_rk .+ k1n2 ./ 2
        stim2  = dt .* a .* (I .+ k1I ./ 2) .* (beta2 .* n2_2 .- alfa7 .* n1_2)
        cross2 = dt .* Wcross .* n1_2.^2
        k2n1   =  stim2 .+ dt .* (n2_2 ./ tau2 .- n1_2 ./ tau1) .- 2 .* cross2
        k2n2   = -stim2 .- dt .* (n2_2 ./ tau2) .+ cross2
        k2I    =  stim2
        
        # === Step 3 ===
        n1_3 = n1_rk .+ k2n1 ./ 2
        n2_3 = n2_rk .+ k2n2 ./ 2
        stim3  = dt .* a .* (I .+ k2I ./ 2) .* (beta2 .* n2_3 .- alfa7 .* n1_3)
        cross3 = dt .* Wcross .* n1_3.^2
        k3n1   =  stim3 .+ dt .* (n2_3 ./ tau2 .- n1_3 ./ tau1) .- 2 .* cross3
        k3n2   = -stim3 .- dt .* (n2_3 ./ tau2) .+ cross3
        k3I    =  stim3
        
        # === Step 4 ===
        n1_4 = n1_rk .+ k3n1
        n2_4 = n2_rk .+ k3n2
        stim4  = dt .* a .* (I .+ k3I) .* (beta2 .* n2_4 .- alfa7 .* n1_4)
        cross4 = dt .* Wcross .* n1_4.^2
        k4n1   =  stim4 .+ dt .* (n2_4 ./ tau2 .- n1_4 ./ tau1) .- 2 .* cross4
        k4n2   = -stim4 .- dt .* (n2_4 ./ tau2) .+ cross4
        k4I    =  stim4
        
        # === Update ===
        n1_rk = n1_rk .+ (k1n1 .+ 2 .* k2n1 .+ 2 .* k3n1 .+ k4n1) ./ 6
        n2_rk = n2_rk .+ (k1n2 .+ 2 .* k2n2 .+ 2 .* k3n2 .+ k4n2) ./ 6
        I     = I     .+ (k1I  .+ 2 .* k2I  .+ 2 .* k3I  .+ k4I ) ./ 6
    end
    
    # Clamp numerical negatives
    n1_rk = max.(n1_rk, 0.0)
    n2_rk = max.(n2_rk, 0.0)
    I = max.(I, 0.0)
    
    # Compute output field
    E_out = E_init .* sqrt.(I ./ (abs2.(E_init) .+ 1e-12))
    
    return n1_rk, n2_rk, E_out
end

# ============================================================================
# CONFIGURATION VALIDATION
# ============================================================================

function validate_config(config)
    """
    Check that all required parameters are present for Er:YAG topology.
    """
    required = [
        :d1, :d2, :r_rod, :dpal, :nrod,
        :R_rear, :R_out,
        :R0_gauss, :R_edge_gauss, :w_gauss, :gauss_order,
        :gauss_x_offset, :gauss_y_offset,
        :f_rod, :f_out_lens, 
        :loss, :initial_inversion,
        :Tres, :Tpal,
        :max_time, :max_iterations, :progress_interval,
        # Er:YAG specific
        :alfa7, :beta2, :tau1, :tau2, :Wcross
    ]
    
    missing = [field for field in required if !haskey(config, field)]
    
    if !isempty(missing)
        error("Configuration missing required fields: $(missing)")
    end
    
    return true
end
