# example_ndyag_prism_sweep.jl
# Q-Switched Nd:YAG laser with rotating prism — user configuration file.
# Edit the parameters below, then run the file to sweep with run_sweep(...).

using ResonatorJulia
using TimerOutputs   # brings @timeit into scope for this file and resonator_ndyag_unstable.jl below
using CUDA            # required for the use_gpu flag below (build_elements(...; gpu=true))

include("resonator_ndyag_unstable.jl")

# ============================================================================
# PHYSICAL PARAMETERS
# ============================================================================

function setup_parameters(; overrides...)
    n        = 2^8                  # grid points (256×256)
    interval = 0.018                # grid width (m)
    delta    = interval / (n - 1)

    lam = 1.064e-6                  # wavelength (m)
    k   = 2π / lam

    c0     = 3e8
    h      = 6.62e-34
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

        # Q-switch loss modulation — sigmoid ramp (see qswitch_loss_modulation
        # function above).
        loss_modulation = qswitch_loss_modulation,
        Qt0     = 50e-9,   # ramp midpoint time (s)
        Qdt     = 15e-9,   # ramp 10%-90% width (s)
        Qtrans0 = 1.0,     # transmission before switching (closed)
        Qtrans1 = 1.0,     # transmission after switching (open)

        # geometry
        d1   = 0.08,                          # output mirror → gain medium (m)
        d2   = 0.45,                          # gain medium exit → rear mirror (m)
        dpal = 0.127,                         # gain medium length (m)
        nrod = 1.82,                          # YAG refractive index
        r_rod = 0.005,                        # rod aperture radius (m)

        # mirror curvatures
        R_rear = 1000.0,                         # rear mirror ROC (m, concave +)
        R_out  = -1000.0,                        # output mirror ROC (m, convex −)

        # Gaussian output coupling
        R0_gauss      = 0.70,
        R_edge_gauss  = 0.0,
        w_gauss       = 0.006,               # beam waist (m)
        gauss_order   = 3,
        gauss_x_offset = 0.0,
        gauss_y_offset = 0.0,

        f_rod = 65.0,                         # thermal lens focal length (m)

        # === Rotating Prism ===
        prism_alpha_start = -5*3*0.2e-3,  # Tilt angle at start of simulation (rad)
        # prism_alpha_end   =  0.1,  # Tilt angle at end of simulation (rad)

        initial_inversion = 0.0107,           # initial population inversion

        max_time          = 450e-9,           # simulation end time (s)
        max_iterations    = 750,              # maximum cavity passes
        progress_interval = 20,              # print progress every N passes
    )

    base_config = merge(base_config, NamedTuple(overrides))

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

    img_path = _build_filename("images/ndyag_qswitch", NamedTuple(overrides), ext="")
    plot_all_results(results, params, config, img_path)

    # if save_results
    #     h5_path = _build_filename("results/ndyag/ndyag_qswitch", NamedTuple(overrides))
    #     save_simulation(h5_path, params, config, elements, results)
    # end

    return results
end

# ============================================================================
# ENTRY POINT
# ============================================================================

# run_sweep is defined in src/load_sweep.jl, part of ResonatorJulia (see
# `using ResonatorJulia` above).

# Single default run:
# results = main();

# Parameter sweep — uncomment and comment out the line above to use:
#

use_gpu = false # set true to run every sweep evaluation on the GPU via CUDA.jl

results = run_sweep(main,
    # :prism_alpha_start    => [-0.001, -0.0005, 0, 0.0005, 0.001],
    # :initial_inversion => [0.009, 0.0107, 0.012]
    #:initial_inversion => [0.000, 0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035,
    #0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008,
    #0.0085, 0.009, 0.0095, 0.01],
    :initial_inversion => [
    0.00000, 0.00025, 0.00050, 0.00075, 0.00100, 0.00125, 0.00150, 0.00175,
    0.00200, 0.00225, 0.00250, 0.00275, 0.00300, 0.00325, 0.00350, 0.00375,
    0.00400, 0.00425, 0.00450, 0.00475, 0.00500, 0.00525, 0.00550, 0.00575,
    0.00600, 0.00625, 0.00650, 0.00675, 0.00700, 0.00725, 0.00750, 0.00775,
    0.00800, 0.00825, 0.00850, 0.00875, 0.00900, 0.00925, 0.00950, 0.00975,
    0.01000, 0.01025, 0.01050, 0.01075, 0.01100, 0.01125, 0.01150, 0.01175,
    0.01200, 0.01225, 0.01250, 0.01275, 0.01300, 0.01325, 0.01350, 0.01375,
    0.01400, 0.01425, 0.01450, 0.01475, 0.01500],
    :R0_gauss => [0.13,0.3,0.5,0.7],
    :prism_alpha_start    => [0.00075],
    # Fixed (length-1) so it doesn't add extra sweep points — just forwards
    # `use_gpu` into every main(...) call above via the overrides splat.
    :use_gpu => [use_gpu]
);

nothing # surpress REPL output