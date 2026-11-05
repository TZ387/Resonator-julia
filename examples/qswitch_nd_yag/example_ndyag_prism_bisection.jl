# example_ndyag_prism_bisection.jl
# Q-Switched Nd:YAG laser with rotating prism — user configuration file.
# Edit the parameters below, then run the file to bisect with run_sweep_bisection(...).

using ResonatorJulia
using TimerOutputs   # needed for @timeit in resonator_ndyag_unstable.jl
using CUDA           # required for use_gpu = true

include("resonator_ndyag_unstable.jl")

# ============================================================================
# PHYSICAL PARAMETERS
# ============================================================================

function setup_parameters(; overrides...)
    n        = 4*2^8                # grid points (1024×1024)
    interval = 2*0.018              # grid width (m)
    delta    = interval / (n - 1)

    lam = 1.064e-6                  # wavelength (m)
    k   = 2π / lam

    c0     = 3e8                    # speed of light (m/s)
    h      = 6.62e-34               # Planck constant (J·s)
    sig    = 2.8e-23                # stimulated emission cross-section (m²)
    n0     = 1.38e26                # Nd ion density (ions/m³)
    Tfluor = 230e-6                 # upper-level lifetime (s)
    gamma  = 1.0                    # quantum efficiency

    base   = (n=n, interval=interval, delta=delta, lam=lam, k=k,
              sig=sig, c0=c0, n0=n0, h=h, Tfluor=Tfluor, gamma=gamma)
    merged = merge(base, NamedTuple(overrides))

    return SimParams(merged.n, merged.interval, merged.delta, merged.lam,
                     merged.k, merged.sig, merged.c0, merged.n0, merged.h,
                     merged.Tfluor, merged.gamma)
end

# ============================================================================
# Q-SWITCH LOSS MODULATION
# ============================================================================

function qswitch_loss_modulation(t, config)
    Qpart   = config.Qdt / (log(9) - log(1/9))
    sigmoid = 1 / (1 + exp((t - config.Qt0) / Qpart))
    return config.Qtrans0 - (config.Qtrans0 - config.Qtrans1) * (1 - sigmoid)
end

# ============================================================================
# RESONATOR CONFIGURATION
# ============================================================================

function setup_cavity(params::SimParams; gpu::Bool=false, overrides...)
    base_config = (
        loss             = 0.05,              # cavity round-trip loss

        # Q-switch loss modulation — off here (Qtrans0 = Qtrans1 = 1.0)
        loss_modulation = qswitch_loss_modulation,
        Qt0     = 50e-9,   # ramp midpoint time (s)
        Qdt     = 15e-9,   # ramp 10%-90% width (s)
        Qtrans0 = 1.0,     # transmission before switching
        Qtrans1 = 1.0,     # transmission after switching

        # geometry
        d1   = 0.08,                          # output mirror → gain medium (m)
        d2   = 0.45,                          # gain medium exit → rear mirror (m)
        dpal = 0.127,                         # gain medium length (m)
        nrod = 1.82,                          # YAG refractive index
        r_rod = 0.005,                        # rod aperture radius (m)

        # mirror curvatures (±1000 m: effectively flat mirrors)
        R_rear = 1000.0,                      # rear mirror ROC (m, concave +)
        R_out  = -1000.0,                     # output mirror ROC (m, convex −)

        # Gaussian output coupling (super-Gaussian output-mirror reflectivity)
        R0_gauss       = 0.70,                # on-axis reflectivity
        R_edge_gauss   = 0.0,                 # reflectivity far off-axis
        w_gauss        = 0.006,               # profile waist (m)
        gauss_order    = 3,                   # super-Gaussian order (edge steepness)
        gauss_x_offset = 0.0,                 # profile center offset (m)
        gauss_y_offset = 0.0,

        f_rod = 65.0,                         # thermal lens focal length (m)

        # Rotating prism — static (prism_alpha_end = prism_alpha_start below)
        prism_alpha_start = -5*3*0.2e-3,      # tilt angle (rad)

        initial_inversion = 0.0107,           # initial population inversion

        max_time          = 450e-9,           # simulation end time (s)
        max_iterations    = 750,              # maximum cavity passes
        progress_interval = 20,               # print progress every N passes
    )

    base_config = merge(base_config, NamedTuple(overrides))

    # Derived from the values above — don't edit these directly
    config = merge(base_config, (
        f_out_lens = -2 * base_config.R_out,
        Tres = (base_config.d1 + base_config.dpal * base_config.nrod + base_config.d2) / params.c0,
        Tpal = base_config.nrod * base_config.dpal / params.c0,
        prism_alpha_end = base_config.prism_alpha_start,
    ))

    validate_config(config)
    elements = build_elements(config, params; gpu=gpu)
    return config, elements
end

# ============================================================================
# MAIN FUNCTION
# ============================================================================

function main(; save_results=true, use_gpu=false, overrides...)
    println("\n" * "="^60)
    if isempty(overrides)
        println("Q-Switched Nd:YAG Unstable Resonator")
    else
        tag = join(["$(k)=$(v)" for (k, v) in pairs(NamedTuple(overrides))], ", ")
        println("Q-Switched Nd:YAG Unstable Resonator  [$(tag)]")
    end
    println("Device: ", use_gpu ? "GPU (CUDA.jl)" : "CPU")
    println("="^60)

    params           = setup_parameters(; overrides...)
    config, elements = setup_cavity(params; gpu=use_gpu, overrides...)
    topology         = UnstableNdYAGTopology()
    results          = run_simulation(params, config, elements, topology)

    # img_path = _build_filename("images/ndyag_qswitch", NamedTuple(overrides), ext="")
    # plot_all_results(results, params, config, img_path)

    # if save_results
    #     h5_path = _build_filename("results/ndyag/ndyag_qswitch", NamedTuple(overrides))
    #     save_simulation(h5_path, params, config, elements, results)
    # end

    return results
end

# ============================================================================
# ENTRY POINT
# ============================================================================

# Single run (comment out everything below if you use this):
# results = main();

use_gpu = true   # false = run on the CPU

R0_values = [0.13, 0.3, 0.5, 0.7]   # output-mirror reflectivities to sweep

# R0_gauss must stay first: compute_intercepts relies on it varying fastest
sweep_pairs = (
    :R0_gauss          => R0_values,
    :prism_alpha_start => [0.001, 0.00125, 0.0015, 0.00175],
    :use_gpu => [use_gpu]
)

# Bisect initial_inversion in [0, 0.012] until the pulse energy is in
# [0.01, 0.03] J, i.e. just above the lasing threshold
results, bisection_values = run_sweep_bisection(main, 0.000, 0.012, [0.01, 0.03], sweep_pairs...);

# fit -ln(R0_gauss) = k * threshold + n; n_values holds -n
lnR = -log.(R0_values)
n_values = -compute_intercepts(bisection_values, lnR)

nothing # suppress REPL output