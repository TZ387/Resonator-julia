# example_eryag_qswitch.jl

"""
Example: Q-Switched Er:YAG Laser

User configuration file - contains only parameters, no topology definition.
The resonator topology is defined in resonator_eryag_prism.jl
"""

include("resonator_eryag_prism.jl")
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
    lam = 2.940e-6            # Er:YAG wavelength
    k = 2π / lam
    
    # === Physical Constants ===
    c0 = 3e8
    h = 6.62e-34
    
    # === Gain Medium Properties (Er:YAG specific) ===
    sig    = 4.6e-24           # Stimulated emission cross-section (m²)
    n0     = 1.38e26           # Er ion density (ions/m³)
    Tfluor = 100e-6            # Upper-level lifetime (100 μs)
    # Er:YAG effective quantum efficiency: gamma = 1 + alfa7/beta2 = 1 + 0.04/0.2 = 1.2
    gamma  = 1.2
    
    return SimParams(n, interval, delta, lam, k, sig, c0, n0, h, Tfluor, Float64(gamma))
end

# ============================================================================
# RESONATOR CONFIGURATION
# ============================================================================

function setup_cavity(params::SimParams)
    """
    Define all resonator parameters for the Er:YAG prism topology.
    
    This configuration is specific to this example but topology-independent.
    A different resonator type would use a different topology file.
    """
    
    # First pass: define base parameters
    base_config = (
        # === Cavity Losses ===
        loss = 0.05,              # Cavity loss per pass

        # === Geometry ===
        d1   = 0.0324,            # Output mirror → gain medium (m)
        d2   = 0.07,              # Gain medium exit → rear mirror (m)
        dpal = 0.090,             # Gain medium length (90 mm)
        nrod = 1.82,              # YAG refractive index
        r_rod = 0.002,            # Rod aperture radius (2 mm)
        
        # === Mirror Curvatures ===
        R_rear = 1.26,            # Rear mirror radius (m, concave)
        R_out  = -10000.0,        # Output mirror (m, nearly flat)
        
        # === Gaussian Output Coupling Profile ===
        R0_gauss      = 0.86,     # Centre reflectivity (86%)
        R_edge_gauss  = 0.0,      # Edge reflectivity (0%)
        w_gauss       = 0.1,      # Gaussian beam waist (100 mm – essentially flat)
        gauss_order   = 5,        # Super-Gaussian order
        gauss_x_offset = 0.0,     # Horizontal offset (m)
        gauss_y_offset = 0.0,     # Vertical offset (m)
        
        # === Lenses ===
        f_rod = 65.0,             # Thermal lens focal length (m)
        
        # === Er:YAG Specific Parameters ===
        alfa7  = 0.04,            # Lower level absorption cross-section fraction
        beta2  = 0.2,             # Upper level emission branching ratio
        tau1   = 0.004,           # Lower level lifetime (s)
        tau2   = 0.0001,          # Upper level lifetime (s)
        Wcross = 2.5e-22,         # Cross-relaxation (upconversion) coefficient (m³/s)
        
        # === Rotating Prism ===
        prism_alpha_start = -5*3*0.2e-3,  # Tilt angle at start of simulation (rad)
        prism_alpha_end   =  5*3*0.2e-3,  # Tilt angle at end of simulation (rad)
        
        # === Initial Conditions ===
        initial_inversion = 0.014,  # Initial fractional population in upper level
        
        # === Simulation Settings ===
        max_time          = 2250e-9, # Maximum simulation time
        max_iterations    = 1500,    # Maximum cavity round-trips
        progress_interval = 50      # Print progress every N passes
    )
    
    # Second pass: add derived parameters
    config = merge(base_config, (
        f_out_lens = -2 * base_config.R_out,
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
    println("Q-Switched Er:YAG Prism Resonator")
    println("="^60)

    # Setup
    params = setup_parameters()
    config, elements = setup_cavity(params)
    topology = PrismEr_YAGTopology()

    # Run simulation
    results = run_simulation(params, config, elements, topology)

    # Generate and display plots
    plots = plot_all_results(results, params, config)

    # Save results to HDF5 file
    save_simulation("eryag_qswitch.h5", params, config, elements, results)

    return results
end
    
# Run the main function
results = main();