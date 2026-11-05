# src/resonator_engine.jl

"""
Laser Resonator Simulation Engine (Unstable & Stable)

Topology-agnostic simulation engine using angular spectrum propagation method.
Primarily designed for unstable resonators where ABCD formalism is insufficient,
but can also simulate stable resonators.

For simple stable resonators without significant diffraction, consider using
faster ABCD matrix methods instead.
"""

using FFTW, Printf

# spatial_moment and angular_moment are defined in optics.jl, which is
# included before this file by ResonatorJulia.jl — no include or using needed.

# ============================================================================
# PARAMETER STRUCTURE
# ============================================================================

"""
    SimParams

Physical and numerical parameters shared by every topology: grid,
wavelength, gain medium, and physical constants. Built by each example's
`setup_parameters(...)`.
"""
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

Optionally, a topology may also implement:

- extract_inversion_energy(topology, N_initial, N_final, params, config)
      -> Float64   (total energy extracted from gain medium, Joules)

  When present, this value is printed at the end of the simulation alongside
  the output energy already shown in the plots. When absent, that line is
  simply omitted from the printed summary.

The cavity_pass! function is called twice per iteration (forward + backward).
The `iteration` argument is the current main-loop counter (1-based) and is
used e.g. for the rotating prism angle in the Er:YAG topology.

Loss modulation (Q-switching) is handled transparently by the engine via
`_effective_loss`. If `config.loss_modulation` is a callable it is applied
each pass; otherwise the cavity runs fully open. Topologies do not need to
concern themselves with this — they always receive the already-computed
scalar `loss_factor` in `cavity_pass!`.

`cavity_pass!`, `initialize_gain_medium`, and `extract_inversion_energy` are
declared below as empty generic functions and exported by `ResonatorJulia`,
so a topology file implements them by adding methods to these *same*
functions, not by defining new same-named ones. That requires
`import ResonatorJulia: cavity_pass!, initialize_gain_medium, extract_inversion_energy`
at the top of the topology file — plain `using ResonatorJulia` only brings a
name into scope for *reading*; Julia requires an explicit `import` before a
bare `function f(...)` definition extends it instead of silently shadowing
it with an unrelated same-named function.
"""
abstract type ResonatorTopology end

# Interface stubs (zero methods): each topology file adds a method to these
# via `import ResonatorJulia: cavity_pass!, initialize_gain_medium,
# extract_inversion_energy` followed by a plain `function ... end` — see the
# docstring above. Declaring them here (rather than letting topology files
# create same-named functions of their own in Main) means `run_simulation`
# below can call them as ordinary, unqualified generic functions.
function cavity_pass! end
function initialize_gain_medium end
function extract_inversion_energy end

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
    
    # Initialize fields. Backend (CPU Array vs GPU CuArray) follows
    # elements.filter automatically — run_simulation itself never needs to
    # know whether it's running on GPU; that's decided once, upstream, by
    # build_elements(...; gpu=...).
    E_cw  = _zeros_like(elements.filter, ComplexF64)
    E_ccw = _zeros_like(elements.filter, ComplexF64)
    
    # Initialize gain medium via topology dispatch
    @timeit to "initialize_gain_medium" N, N_initial = initialize_gain_medium(topology, params, config, elements)
    
    # Initialize recording arrays
    power_history = Float64[]
    time_history  = Float64[]
    loss_history  = Float64[]
    intensity_NF  = _zeros_like(elements.filter, Float64)
    intensity_FF  = _zeros_like(elements.filter, Float64)
    
    pass_num = 0
    time     = 0.0
    normalization = params.delta^2 * params.c0 * (params.h * params.c0 / params.lam)

    # Record one pass's output field: power, time, loss and the accumulated
    # near-/far-field profiles. Same for both passes; the physics of each
    # pass lives entirely in the topology's cavity_pass!.
    function record_pass!(E_out, time, effective_loss)
        I_out = abs2.(E_out) .* normalization
        push!(power_history, sum(I_out))
        push!(time_history,  time * 1e9)
        push!(loss_history,  effective_loss)
        intensity_NF .+= I_out
        intensity_FF .+= abs2.(fft(E_out))
        return nothing
    end

    println("Running cavity simulation...")

    @timeit to "main_loop" begin
    for iteration in 1:config.max_iterations
        if time > config.max_time; break; end

        # === FORWARD PASS: E_cw goes first, E_ccw second ===
        pass_num += 1
        time = pass_num * config.Tres
        effective_loss = _effective_loss(config, time)
        @timeit to "forward_pass" begin
        E_cw, E_ccw, N, E_out = cavity_pass!(
            topology, E_cw, E_ccw, N, elements, sqrt(effective_loss), params, config, iteration)
        record_pass!(E_out, time, effective_loss)
        end

        # === BACKWARD PASS: E_ccw goes first, E_cw second (swapped arguments) ===
        pass_num += 1
        time = pass_num * config.Tres
        effective_loss = _effective_loss(config, time)
        @timeit to "backward_pass" begin
        E_ccw, E_cw, N, E_out = cavity_pass!(
            topology, E_ccw, E_cw, N, elements, sqrt(effective_loss), params, config, iteration)
        record_pass!(E_out, time, effective_loss)
        end

        if pass_num % config.progress_interval == 0
            energy = sum(power_history) * config.Tres
            @printf("Iteration %4d, pass %4d: t=%.1f ns, P=%.2e W, E=%.3e J\n",
                    iteration, pass_num, time*1e9, power_history[end], energy)
        end
    end
    end

    # Arrays are copied back to the CPU (if running on GPU) for printing,
    # plotting and saving
    results = (
        power        = power_history,
        energy       = sum(power_history) * config.Tres,
        time         = time_history,
        loss         = loss_history,
        intensity_NF = _to_cpu(intensity_NF),
        intensity_FF = _to_cpu(intensity_FF),
        final_inversion = _to_cpu(N)
    )

    @timeit to "print_results" print_results(power_history, time_history, results.intensity_NF, results.intensity_FF,
                  _to_cpu(N_initial), results.final_inversion, topology, params, config)

    return results
end

# ============================================================================
# INTERNAL HELPERS
# ============================================================================

"""
    _zeros_like(reference, ::Type{T}) -> zero-filled array

Allocate a zero-filled array of element type `T`, with the same shape
*and backend* (CPU `Array` or GPU `CuArray`) as `reference`. Used so
`run_simulation` never has to know or ask whether it's running on GPU —
it just follows whatever backend `elements` already lives on (set once,
upstream, in `build_elements(...; gpu=...)`).
"""
_zeros_like(reference, ::Type{T}) where {T} = fill!(similar(reference, T), zero(T))

# Copy an array, or a tuple of arrays such as Er:YAG's (n1, n2), back to the
# CPU; anything else passes through unchanged.
_to_cpu(x::AbstractArray) = Array(x)
_to_cpu(x::Tuple)         = map(_to_cpu, x)
_to_cpu(x)                = x

"""
    _effective_loss(config, time) -> Float64

Compute the net power-transmission factor for one cavity pass.

Combines fixed cavity losses with an optional Q-switch:
  effective_loss = (1 - config.loss) * Q_transmission

`config.loss` is the round-trip fractional power loss (scatter, absorption,
diffraction, etc.) and is always applied.

`Q_transmission` comes from `config.loss_modulation(time, config)` when that
field exists and is callable (e.g. a sigmoid ramp for electro-optic Q-switching).
If the field is absent the cavity is treated as fully open: Q_transmission = 1.

The square root of this value is passed to `cavity_pass!` so that it can be
applied to the field amplitude (intensity ∝ |E|²).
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

    # open("energy_output.txt", "a") do io
    # @printf(io, "%.3e\n", sum(power_history) * config.Tres)
    # end
    
    # Spatial and angular moments
    intensity_FF_shifted = fftshift(intensity_FF)
    spatial_x, spatial_y = spatial_moment(intensity_NF, params)
    angular_x, angular_y = angular_moment(intensity_FF_shifted, params)
    
    # M² beam quality parameters (matching MATLAB calculation)
    M2x = 4π * sqrt(angular_x) * sqrt(spatial_x)
    M2y = 4π * sqrt(angular_y) * sqrt(spatial_y)
    
    # Same, with moments about the beam centroid instead of the grid centre
    # (larger than the above only for an off-axis beam, e.g. a tilted prism)
    spatial_cx, spatial_cy = spatial_moment(intensity_NF, params; centroid=true)
    angular_cx, angular_cy = angular_moment(intensity_FF_shifted, params; centroid=true)
    M2x_centroid = 4π * sqrt(angular_cx) * sqrt(spatial_cx)
    M2y_centroid = 4π * sqrt(angular_cy) * sqrt(spatial_cy)

    beam_diameter_x = 4 * sqrt(spatial_x)
    beam_diameter_y = 4 * sqrt(spatial_y)
    beam_div_x = 4 * sqrt(angular_x) * params.lam
    beam_div_y = 4 * sqrt(angular_y) * params.lam
    
    println("\n=== Beam Quality Parameters ===")
    println("M²x = ", @sprintf("%.2f", M2x))
    println("M²y = ", @sprintf("%.2f", M2y))
    println("M²x (about centroid) = ", @sprintf("%.2f", M2x_centroid))
    println("M²y (about centroid) = ", @sprintf("%.2f", M2y_centroid))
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
    
    # Print medium extraction energy only when the topology implements it.
    # (Output energy from the field is already shown in the plots via plot_energy_analysis.)
    # extract_inversion_energy is a package-level stub (see ResonatorTopology
    # docstring) that always exists, so hasmethod here can never throw
    # UndefVarError even for a topology that implements zero methods of it.
    if hasmethod(extract_inversion_energy, typeof.((topology, N_initial, N_final, params, config)))
        extracted_energy = extract_inversion_energy(topology, N_initial, N_final, params, config)
        println("Energy extracted from medium: ", @sprintf("%.3e J", extracted_energy))
    end
end