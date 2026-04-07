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
# GAIN MEDIUM INITIALISATION (engine interface)
# ============================================================================

function initialize_gain_medium(::PrismEr_YAGTopology, params::SimParams, config, elements)
    """
    Initialise the 3-level Er:YAG gain medium with explicit lower (n1) and
    upper (n2) level populations.

    Returns N = (n1, n2) and N_initial = (n1_copy, n2_copy).
    The engine stores N_initial for later energy bookkeeping and passes the
    mutable N into cavity_pass! every round.
    """
    n2_init   = params.n0 * config.initial_inversion .* elements.gain_aperture
    n1_init   = zeros(params.n, params.n)
    N         = (n1_init,       n2_init)
    N_initial = (copy(n1_init), copy(n2_init))
    return N, N_initial
end

function extract_inversion_energy(::PrismEr_YAGTopology, N_initial, N_final, params, config)
    """
    Energy extracted from the Er:YAG gain medium.

    For a 3-level system the net inversion change is Δn2 − Δn1.
    Factor 0.5 accounts for both passes per round-trip;
    1/gamma (= beta2 / (beta2 + alfa7)) corrects for quantum efficiency.
    """
    n1_init, n2_init = N_initial
    n1_final, n2_final = N_final

    delta_inversion = (n2_init .- n2_final) .- (n1_init .- n1_final)

    return 0.5 * (1 / params.gamma) *
           sum(delta_inversion) *
           params.h * params.c0 / params.lam *
           params.delta^2 *
           (config.d1 + config.dpal * config.nrod + config.d2)
end

# ============================================================================
# ROTATING PRISM PHASE
# ============================================================================

function compute_prism_phase(iteration::Int, params::SimParams, config)
    """
    Compute rotating prism phase for the given main-loop iteration.

    The prism tilt angle `alpha` sweeps linearly from `config.prism_alpha_start`
    to `config.prism_alpha_end` over the course of the simulation. The total
    number of iterations N_total is derived from the simulation time limits so
    the sweep stays correct regardless of changes to max_time or max_iterations.

    MATLAB equivalent:
        rotirajoca_prizma = razjustiranost((5*count*3*0.4e-3/1269 - 5*3*0.2e-3), 0)
    where `count` is the outer loop counter (1 … nmax) and 1269 was the
    hardcoded iteration count for a specific parameter set.
    """
    N_total = min(config.max_iterations, floor(Int, config.max_time / (2 * config.Tres)))
    alpha   = config.prism_alpha_start +
              (config.prism_alpha_end - config.prism_alpha_start) * iteration / N_total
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
        rear   = curved_mirror_phase(config.R_rear, params),
        output = curved_mirror_phase(config.R_out,  params),
        output_refl = gaussian_mirror_reflection(
            config.R0_gauss,
            config.R_edge_gauss,
            config.w_gauss,
            config.gauss_order,
            config.gauss_x_offset,
            config.gauss_y_offset,
            params),
        
        # Propagation phase factors
        prop_d1  = phase_propagator(config.d1,   1.0,         params),
        prop_d2  = phase_propagator(config.d2,   1.0,         params),
        prop_rod = phase_propagator(config.dpal, config.nrod, params),
        
        # Gain medium
        gain_aperture = aperture(config.r_rod, 4, params),
        rod_lens      = lens_phase(config.f_rod,     params),
        
        # Output coupling optics
        out_lens = lens_phase(config.f_out_lens, params),
    )
    
    return elements
end

# ============================================================================
# PREALLOCATED SCRATCH BUFFERS FOR RK4
# ============================================================================

struct AmplifyBuffers
    # Intermediate populations for each RK stage
    n1_s::Matrix{Float64}
    n2_s::Matrix{Float64}
    # Increments for each of the 4 stages (n1, n2, I)
    k1n1::Matrix{Float64};  k1n2::Matrix{Float64};  k1I::Matrix{Float64}
    k2n1::Matrix{Float64};  k2n2::Matrix{Float64};  k2I::Matrix{Float64}
    k3n1::Matrix{Float64};  k3n2::Matrix{Float64};  k3I::Matrix{Float64}
    k4n1::Matrix{Float64};  k4n2::Matrix{Float64};  k4I::Matrix{Float64}
    # Shared intermediate: stimulated emission term and cross-relaxation term
    stim::Matrix{Float64}
    cross::Matrix{Float64}
end

function AmplifyBuffers(n::Int)
    z() = zeros(Float64, n, n)
    AmplifyBuffers(
        z(), z(),
        z(), z(), z(),
        z(), z(), z(),
        z(), z(), z(),
        z(), z(), z(),
        z(), z(),
    )
end

# ============================================================================
# SINGLE CAVITY PASS
# ============================================================================

function cavity_pass!(
    ::PrismEr_YAGTopology,
    E_first,         # First beam (output→rear)
    E_second,        # Second beam (rear→output)
    N_state,         # (n1::Matrix, n2::Matrix) – lower and upper level populations
    elements,
    loss_factor,
    params::SimParams,
    config,
    iteration::Int = 0,   # Main-loop counter; drives the rotating prism angle
    buffers::AmplifyBuffers = AmplifyBuffers(params.n)  # preallocated scratch
)
    """
    Single complete cavity pass with both beams for Er:YAG resonator
    with rotating prism.

    E_first:  Output mirror → d1 → rod (amplified) → d2 → rear mirror (+prism)
    E_second: Rear mirror   → d2 → rod (amplified) → d1 → output coupling

    The rotating prism phase is recomputed from `iteration` each call,
    matching MATLAB's `rotirajoca_prizma = razjustiranost(...)` inside the loop.
    """
    
    n1, n2 = N_state
    
    # Rotating prism phase for this iteration
    prism_phase = compute_prism_phase(iteration, params, config)
    
    # === First beam: Output mirror → rear mirror ===
    E_first = propagate(E_first, elements.prop_d1, elements.filter)
    E_first = elements.gain_aperture .* E_first
    E_first = elements.rod_lens .* E_first
    E_first = propagate(E_first, elements.prop_rod, elements.filter)
    
    n1, n2, E_first = amplify_eryag(n1, n2, E_first, elements.gain_aperture, params, config, buffers)
    
    E_first = elements.rod_lens .* E_first
    E_first = elements.gain_aperture .* E_first
    E_first = loss_factor .* E_first
    E_first = propagate(E_first, elements.prop_d2, elements.filter)
    E_first = elements.rear .* prism_phase .* E_first   # rear mirror + rotating prism
    
    # === Second beam: Rear mirror → output coupling ===
    E_second = propagate(E_second, elements.prop_d2, elements.filter)
    E_second = loss_factor .* E_second
    E_second = elements.gain_aperture .* E_second
    E_second = elements.rod_lens .* E_second
    E_second = propagate(E_second, elements.prop_rod, elements.filter)
    
    n1, n2, E_second = amplify_eryag(n1, n2, E_second, elements.gain_aperture, params, config, buffers)
    
    E_second = elements.rod_lens .* E_second
    E_second = elements.gain_aperture .* E_second
    E_second = propagate(E_second, elements.prop_d1, elements.filter)
    
    # Output coupling
    E_out    = elements.out_lens .* E_second .* sqrt.(1.0 .- elements.output_refl)
    E_second = E_second .* sqrt.(elements.output_refl) .* elements.output
    
    return E_first, E_second, (n1, n2), E_out
end

# ============================================================================
# Er:YAG GAIN MEDIUM DYNAMICS (3-LEVEL WITH CROSS-RELAXATION)
# ============================================================================

function amplify_eryag(n1, n2, E, aperture_mask, params::SimParams, config,
                       buffers::AmplifyBuffers)
    """
    Amplify electromagnetic field through Er:YAG gain medium using
    Runge-Kutta 4 integration of the 3-level rate equations.

    System: Ground state (0), lower level (1), upper level (2)

    Rate equations:
        dn1/dt =  sig*c*phi*(beta2*n2 - alfa7*n1) + n2/tau2 - n1/tau1 - 2*Wcross*n1^2
        dn2/dt = -sig*c*phi*(beta2*n2 - alfa7*n1) - n2/tau2            +   Wcross*n1^2
        dphi/dt =  sig*c*phi*(beta2*n2 - alfa7*n1)

    Cross-relaxation (upconversion): two n1 ions → one promoted to n2
        (factor 2 in dn1, factor 1 in dn2)
    """
    
    alfa7  = config.alfa7
    beta2  = config.beta2
    tau1   = config.tau1
    tau2   = config.tau2
    Wcross = config.Wcross
    
    a   = params.sig * params.c0 / config.nrod
    del = 20
    dt  = config.Tpal / del
    
    # Add spontaneous emission noise
    N_eff    = n2 .- n1
    rnd_phase = [aperture_mask[i,j] > 0.1 ? exp(2π*im*rand()) : 0.0+0.0im
                 for i in 1:params.n, j in 1:params.n]
    E_init = E .+ sqrt.(max.(N_eff, 0.0) .* config.Tpal / params.Tfluor / 100) .* rnd_phase
    
    # Initial conditions (copies so we don't mutate the inputs)
    I     = abs2.(E_init)
    n1_rk = max.(n1, 0.0)
    n2_rk = max.(n2, 0.0)

    # Unpack scratch buffers
    (; n1_s, n2_s,
       k1n1, k1n2, k1I,
       k2n1, k2n2, k2I,
       k3n1, k3n2, k3I,
       k4n1, k4n2, k4I,
       stim, cross) = buffers

    for _ in 1:del
        # === Stage 1 ===
        @. stim  = dt * a * I * (beta2 * n2_rk - alfa7 * n1_rk)
        @. cross = dt * Wcross * n1_rk^2
        @. k1n1  =  stim + dt * (n2_rk / tau2 - n1_rk / tau1) - 2 * cross
        @. k1n2  = -stim - dt * (n2_rk / tau2)                 +     cross
        @. k1I   =  stim

        # === Stage 2 ===
        @. n1_s  = n1_rk + k1n1 / 2
        @. n2_s  = n2_rk + k1n2 / 2
        @. stim  = dt * a * (I + k1I / 2) * (beta2 * n2_s - alfa7 * n1_s)
        @. cross = dt * Wcross * n1_s^2
        @. k2n1  =  stim + dt * (n2_s / tau2 - n1_s / tau1) - 2 * cross
        @. k2n2  = -stim - dt * (n2_s / tau2)                +     cross
        @. k2I   =  stim

        # === Stage 3 ===
        @. n1_s  = n1_rk + k2n1 / 2
        @. n2_s  = n2_rk + k2n2 / 2
        @. stim  = dt * a * (I + k2I / 2) * (beta2 * n2_s - alfa7 * n1_s)
        @. cross = dt * Wcross * n1_s^2
        @. k3n1  =  stim + dt * (n2_s / tau2 - n1_s / tau1) - 2 * cross
        @. k3n2  = -stim - dt * (n2_s / tau2)                +     cross
        @. k3I   =  stim

        # === Stage 4 ===
        @. n1_s  = n1_rk + k3n1
        @. n2_s  = n2_rk + k3n2
        @. stim  = dt * a * (I + k3I) * (beta2 * n2_s - alfa7 * n1_s)
        @. cross = dt * Wcross * n1_s^2
        @. k4n1  =  stim + dt * (n2_s / tau2 - n1_s / tau1) - 2 * cross
        @. k4n2  = -stim - dt * (n2_s / tau2)                +     cross
        @. k4I   =  stim

        # === RK4 update ===
        @. n1_rk = n1_rk + (k1n1 + 2 * k2n1 + 2 * k3n1 + k4n1) / 6
        @. n2_rk = n2_rk + (k1n2 + 2 * k2n2 + 2 * k3n2 + k4n2) / 6
        @. I     = I     + (k1I  + 2 * k2I  + 2 * k3I  + k4I ) / 6
    end
    
    # Clamp numerical negatives
    n1_rk = max.(n1_rk, 0.0)
    n2_rk = max.(n2_rk, 0.0)
    I     = max.(I,     0.0)
    
    # Recover output field (preserve phase, update amplitude)
    E_out = E_init .* sqrt.(I ./ (abs2.(E_init) .+ 1e-12))
    
    return n1_rk, n2_rk, E_out
end

# ============================================================================
# CONFIGURATION VALIDATION
# ============================================================================

function validate_config(config)
    """
    Check that all required parameters are present for the Er:YAG prism topology.

    Note: loss_modulation is optional for Er:YAG — if absent the engine runs
    with fully-open Q-switch (constant transmission = 1).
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
        :alfa7, :beta2, :tau1, :tau2, :Wcross,
        # Rotating prism sweep
        :prism_alpha_start, :prism_alpha_end
    ]
    
    missing_fields = [field for field in required if !haskey(config, field)]
    
    if !isempty(missing_fields)
        error("Configuration missing required fields: $(missing_fields)")
    end
    
    return true
end