# resonator_engine.jl

"""
Laser Resonator Simulation Engine (Unstable & Stable)

Topology-agnostic simulation engine using angular spectrum propagation method.
Primarily designed for unstable resonators where ABCD formalism is insufficient,
but can also simulate stable resonators when diffraction effects are important.

For simple stable resonators without significant diffraction, consider using
faster ABCD matrix methods instead.
"""

using FFTW, Printf

# Import beam analysis functions from optics.jl
include("optics.jl")
using .Main: spatial_moment, angular_moment

# ============================================================================
# PARAMETER STRUCTURE
# ============================================================================

struct SimParams
    # Grid parameters
    n::Int
    interval::Float64
    delta::Float64
    
    # Wavelength
    lam::Float64
    k::Float64
    
    # Gain medium properties
    sig::Float64      # Stimulated emission cross-section
    
    # Physical constants
    c0::Float64
    n0::Float64       # Ion density
    h::Float64
    
    # Timing
    Tfluor::Float64   # Upper-level lifetime

    # Quantum efficiency
    gamma::Float64    # Quantum efficiency
end

# ============================================================================
# RESONATOR TOPOLOGY INTERFACE
# ============================================================================

"""
    ResonatorTopology

Abstract interface for resonator configurations. Each specific resonator
type must implement:

- cavity_pass!(topology, E_first, E_second, N, elements, loss, params, config, iteration)
      -> (E_first, E_second, N, E_out)

- initialize_gain_medium(topology, params, config, elements)
      -> (N, N_initial)
      where N is the mutable gain state passed into cavity_pass! each round,
      and N_initial is an immutable copy for energy bookkeeping.
      For Nd:YAG: N is a plain Matrix.
      For Er:YAG: N is a Tuple (n1::Matrix, n2::Matrix).

- extract_inversion_energy(topology, N_initial, N_final, params, config)
      -> Float64   (total energy extracted from gain medium, Joules)

The cavity_pass! function is called twice per iteration (forward + backward).
The `iteration` argument is the current main-loop counter (1-based) and is
used e.g. for the rotating prism angle in the Er:YAG topology.
"""
abstract type ResonatorTopology end

# ============================================================================
# MAIN SIMULATION ENGINE
# ============================================================================

function run_simulation(
    params::SimParams, 
    config, 
    elements, 
    topology::ResonatorTopology
)
    println("Initializing fields...")
    
    # Initialize fields
    E_cw  = zeros(ComplexF64, params.n, params.n)
    E_ccw = zeros(ComplexF64, params.n, params.n)
    
    # Initialize gain medium via topology dispatch
    N, N_initial = initialize_gain_medium(topology, params, config, elements)
    
    # Initialize recording arrays
    power_history = Float64[]
    time_history  = Float64[]
    loss_history  = Float64[]
    intensity_NF  = zeros(Float64, params.n, params.n)
    intensity_FF  = zeros(Float64, params.n, params.n)
    
    pass_num = 0
    time     = 0.0
    normalization = params.delta^2 * params.c0 * (params.h * params.c0 / params.lam)

    println("Running cavity simulation...")
    
    for iteration in 1:config.max_iterations
        # === FORWARD PASS ===
        if time > config.max_time; break; end

        pass_num += 1
        time = pass_num * config.Tres
        
        effective_loss = _effective_loss(config, time)
        # Forward: E_cw goes first, E_ccw goes second
        E_cw, E_ccw, N, E_out = cavity_pass!(
            topology, E_cw, E_ccw, N, elements, sqrt(effective_loss), params, config, iteration)
        
        I_out = abs2.(E_out) .* normalization
        power = sum(I_out)
        
        push!(power_history, power)
        push!(time_history,  time * 1e9)
        push!(loss_history,  effective_loss)
        
        intensity_NF .+= I_out
        intensity_FF .+= abs2.(fft(E_out))
        
        # === BACKWARD PASS ===
        pass_num += 1
        time = pass_num * config.Tres
        
        effective_loss = _effective_loss(config, time)
        # Backward: E_ccw goes first, E_cw goes second (swapped arguments)
        E_ccw, E_cw, N, E_out = cavity_pass!(
            topology, E_ccw, E_cw, N, elements, sqrt(effective_loss), params, config, iteration)
        
        I_out = abs2.(E_out) .* normalization
        power = sum(I_out)
        
        push!(power_history, power)
        push!(time_history,  time * 1e9)
        push!(loss_history,  effective_loss)
        
        intensity_NF .+= I_out
        intensity_FF .+= abs2.(fft(E_out))
        
        if pass_num % config.progress_interval == 0
            energy = sum(power_history) * config.Tres
            @printf("Pass %3d: t=%.1f ns, P=%.2e W, E=%.3e J\n", 
                    pass_num, time*1e9, power, energy)
        end
    end
    
    print_results(power_history, time_history, intensity_NF, intensity_FF, 
                  N_initial, N, topology, params, config)
    
    return (
        power        = power_history,
        time         = time_history,
        loss         = loss_history,
        intensity_NF = intensity_NF,
        intensity_FF = intensity_FF,
        final_inversion = N
    )
end

# ============================================================================
# INTERNAL HELPERS
# ============================================================================

"""Return the effective (power) loss factor for one pass.

If config contains a callable loss_modulation, it is applied as a Q-switch
transmission. Otherwise the cavity runs fully open (Q_transmission = 1).
"""
function _effective_loss(config, time)
    if haskey(config, :loss_modulation) && isa(config.loss_modulation, Function)
        Q_transmission = config.loss_modulation(time, config)
    else
        Q_transmission = 1.0
    end
    return (1 - config.loss) * Q_transmission
end

# ============================================================================
# RESULTS PRINTING
# ============================================================================

function print_results(power_history, time_history, intensity_NF, intensity_FF,
                       N_initial, N_final, topology::ResonatorTopology, params, config)
    println("\n=== Simulation Complete ===")
    println("Total passes: ", length(power_history))
    println("Peak power: ", @sprintf("%.3e W", maximum(power_history)))
    println("Total energy: ", @sprintf("%.3e J", sum(power_history) * config.Tres))
    
    # Spatial and angular moments
    spatial_x, spatial_y = spatial_moment(intensity_NF, params)
    angular_x, angular_y = angular_moment(fftshift(intensity_FF), params)
    
    # M² beam quality parameters (matching MATLAB calculation)
    M2x = 4π * sqrt(angular_x) * sqrt(spatial_x)
    M2y = 4π * sqrt(angular_y) * sqrt(spatial_y)
    
    beam_diameter_x = 4 * sqrt(spatial_x)
    beam_diameter_y = 4 * sqrt(spatial_y)
    beam_div_x = 4 * sqrt(angular_x) * params.lam
    beam_div_y = 4 * sqrt(angular_y) * params.lam
    
    println("\n=== Beam Quality Parameters ===")
    println("M²x = ", @sprintf("%.2f", M2x))
    println("M²y = ", @sprintf("%.2f", M2y))
    println("\nBeam diameter (1/e²):")
    println("  dx = ", @sprintf("%.2f mm", beam_diameter_x * 1000))
    println("  dy = ", @sprintf("%.2f mm", beam_diameter_y * 1000))
    println("\nBeam divergence (1/e²):")
    println("  θx = ", @sprintf("%.2f mrad", beam_div_x * 1000))
    println("  θy = ", @sprintf("%.2f mrad", beam_div_y * 1000))
    
    if length(time_history) > 2
        t_avg   = sum(power_history .* time_history) / sum(power_history)
        t_width = 2 * sqrt(sum(power_history .* (time_history .- t_avg).^2) /
                           sum(power_history))
        println("\nPulse duration (2σ): ", @sprintf("%.2f ns", t_width))
    end
    
    extracted_energy = extract_inversion_energy(topology, N_initial, N_final, params, config)
    println("Energy extracted from medium: ", @sprintf("%.3e J", extracted_energy))
end