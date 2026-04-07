# example_ndyag_qswitch.jl

"""
Example: Q-Switched Nd:YAG Laser

User configuration file - contains only parameters, no topology definition.
The resonator topology is defined in resonator_ndyag_unstable.jl
"""

include("resonator_ndyag_unstable.jl")
include("../../core/plotting.jl")
include("../../core/save_data.jl")

# ============================================================================
# PHYSICAL PARAMETERS
# ============================================================================

function setup_parameters()
    """Define universal simulation parameters (grid, wavelength, constants)"""
    
    # === Spatial Grid ===
    n = 2^8                    # 256×256 grid
    interval = 0.018           # 18 mm
    delta = interval / (n - 1)
    
    # === Wavelength ===
    lam = 1.064e-6            # Nd:YAG wavelength
    k = 2π / lam
    
    # === Physical Constants ===
    c0 = 3e8
    h = 6.62e-34
    
    # === Gain Medium Properties (Nd:YAG specific) ===
    sig = 2.8e-23             # Stimulated emission cross-section (m²)
    n0 = 1.38e26              # Nd ion density (ions/m³)
    Tfluor = 230e-6           # Upper-level lifetime (230 μs)
    gamma = 1.0                 # Quantum efficiency (assumed 1)
    
    return SimParams(n, interval, delta, lam, k, sig, c0, n0, h, Tfluor, gamma)
end

# ============================================================================
# LOSS MODULATION (Q-SWITCH)
# ============================================================================

function qswitch_loss_modulation(t, config)
    """
    Sigmoid-shaped Q-switch opening for pulsed operation
    
    Q-switch parameters are encapsulated within this function.
    Transmission rises from 1% to 100% around 50 ns.
    """
    Qt0 = 50e-9               # Q-switch opens at 50 ns
    Qdt = 15e-9               # Transition duration (10% → 90%)
    Qtrans0 = 0.01            # Initial transmission (1%, high loss)
    Qtrans1 = 1.0             # Final transmission (100%, low loss)
    Qpart = Qdt / (log(9) - log(1/9))  # Sigmoid steepness
    
    sigmoid = 1 / (1 + exp((t - Qt0) / Qpart))
    return Qtrans0 - (Qtrans0 - Qtrans1) * (1 - sigmoid)
end

# ============================================================================
# RESONATOR CONFIGURATION
# ============================================================================

function setup_cavity(params::SimParams)
    """
    Define all resonator parameters for the unstable Nd:YAG topology.
    
    This configuration is specific to this example but topology-independent.
    A different resonator type would use a different topology file.
    """
    
    # First pass: define base parameters
    base_config = (
        # === Cavity Losses ===
        loss = 0.05,              # Cavity loss per pass
        
        # === Loss Modulation Function ===
        loss_modulation = qswitch_loss_modulation,  # Q-switch function
        
        # === Geometry ===
        d1 = 0.08,                # Output mirror → gain medium (m)
        d2 = 0.45,                # Gain medium exit → rear mirror (m)
        dpal = 0.127,             # Gain medium length (127 mm)
        nrod = 1.82,              # YAG refractive index
        r_rod = 0.005,            # Rod aperture radius (5 mm)
        
        # === Mirror Curvatures ===
        R_rear = 7.0,             # Rear mirror radius (m, positive = concave)
        R_out = -2.8,             # Output mirror radius (m, negative = convex)
        
        # === Gaussian Output Coupling Profile ===
        R0_gauss = 0.13,          # Center reflectivity (13%)
        R_edge_gauss = 0.0,       # Edge reflectivity (0% = no peripheral reflection)
        w_gauss = 0.0031,         # Gaussian beam waist (3.1 mm)
        gauss_order = 3,          # Super-Gaussian order (3 = smooth profile)
        gauss_x_offset = 0.0,     # Horizontal offset of Gaussian center (m)
        gauss_y_offset = 0.0,     # Vertical offset of Gaussian center (m)
        
        # === Lenses ===
        f_rod = 65.0,             # Thermal lens focal length (m)
        
        # === Initial Conditions ===
        initial_inversion = 0.0107, # Initial population inversion 
        
        # === Simulation Settings ===
        max_time = 150e-9,        # Maximum simulation time
        max_iterations = 250,     # Maximum cavity passes
        progress_interval = 20    # Print progress every N passes
    )
    
    # Second pass: add derived parameters
    config = merge(base_config, (
        # Output lens: -2*R_out
        f_out_lens = -2*base_config.R_out,         
        # === Timing (derived from geometry) ===
        Tres = (base_config.d1 + base_config.dpal * base_config.nrod + base_config.d2) / params.c0,
        Tpal = base_config.nrod * base_config.dpal / params.c0,
    ))
    
    # Validate configuration
    validate_config(config)
    
    # Build elements using topology-specific function
    elements = build_elements(config, params)
    
    return config, elements
end

# ============================================================================
# MAIN EXECUTION
# ============================================================================
function main()
    println("\n" * "="^60)
    println("Q-Switched Nd:YAG Unstable Resonator")
    println("="^60)

    # Setup
    params = setup_parameters()
    config, elements = setup_cavity(params)
    topology = UnstableNdYAGTopology()

    # Run simulation with topology
    results = run_simulation(params, config, elements, topology)

    # Generate and display plots with explicit config parameter
    plots = plot_all_results(results, params, config)

    # Save results to HDF5 file
    save_simulation("ndyag_qswitch.h5", params, config, elements, results)

    return results
end
    
# Run the main function
results = main();