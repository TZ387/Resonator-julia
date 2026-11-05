# example_eryag_qswitch.jl

using ResonatorJulia
using CUDA           # required for use_gpu = true

include("resonator_eryag_prism.jl")

# ============================================================================
# PHYSICAL PARAMETERS
# ============================================================================

function setup_parameters(; overrides...)
    n        = 2^8                  # grid points (256×256)
    interval = 0.018                # grid width (m)
    delta    = interval / (n - 1)

    lam = 2.940e-6                  # wavelength (m)
    k   = 2π / lam

    c0     = 3e8
    h      = 6.62e-34
    sig    = 4.6e-24                # stimulated emission cross-section (m²)
    n0     = 1.38e26                # Er ion density (ions/m³)
    Tfluor = 100e-6                 # upper-level lifetime (s)
    gamma  = 1.2                    # quantum efficiency

    base   = (n=n, interval=interval, delta=delta, lam=lam, k=k,
              sig=sig, c0=c0, n0=n0, h=h, Tfluor=Tfluor, gamma=gamma)
    merged = merge(base, NamedTuple(overrides))

    return SimParams(merged.n, merged.interval, merged.delta, merged.lam,
                     merged.k, merged.sig, merged.c0, merged.n0, merged.h,
                     merged.Tfluor, Float64(merged.gamma))
end

# ============================================================================
# RESONATOR CONFIGURATION
# ============================================================================

function setup_cavity(params::SimParams; gpu::Bool=false, overrides...)
    base_config = (
        loss             = 0.05,               # cavity round-trip loss

        # geometry
        d1               = 0.0324,             # output mirror → gain medium (m)
        d2               = 0.07,                # gain medium exit → rear mirror (m)
        dpal             = 0.090,               # gain medium length (m)
        nrod             = 1.82,                # YAG refractive index
        r_rod            = 0.002,               # rod aperture radius (m)

        # mirror curvatures
        R_rear           = 1.26,                # rear mirror ROC (m, concave +)
        R_out            = -10000.0,            # output mirror ROC (m, ~flat)

        # Gaussian output coupling
        R0_gauss         = 0.86,
        R_edge_gauss     = 0.0,
        w_gauss          = 0.1,                 # beam waist (m)
        gauss_order      = 5,
        gauss_x_offset   = 0.0,
        gauss_y_offset   = 0.0,

        f_rod            = 65.0,                # thermal lens focal length (m)

        # 3-level gain medium (rate equation coefficients, see amplify_eryag)
        alfa7            = 0.04,                # ground-state absorption coefficient
        beta2            = 0.2,                 # stimulated emission coefficient
        tau1             = 0.004,               # lower-level lifetime (s)
        tau2             = 0.0001,              # upper-level lifetime (s)
        Wcross           = 2.5e-22,             # cross-relaxation coefficient (m³/s)

        # Rotating Prism sweep (rad), see compute_prism_phase
        prism_alpha_start = -5*3*0.2e-3,
        prism_alpha_end   =  5*3*0.2e-3,

        initial_inversion = 0.014,              # initial population inversion

        max_time          = 2250e-9,            # simulation end time (s)
        max_iterations    = 1500,               # maximum cavity passes
        progress_interval = 50,                 # print progress every N passes
    )

    base_config = merge(base_config, NamedTuple(overrides))

    config = merge(base_config, (
        f_out_lens = -2 * base_config.R_out,
        Tres = (base_config.d1 + base_config.dpal * base_config.nrod + base_config.d2) / params.c0,
        Tpal = base_config.nrod * base_config.dpal / params.c0,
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
        println("Q-Switched Er:YAG Prism Resonator")
    else
        tag = join(["$(k)=$(v)" for (k, v) in pairs(NamedTuple(overrides))], ", ")
        println("Q-Switched Er:YAG Prism Resonator  [$(tag)]")
    end
    println("Device: ", use_gpu ? "GPU (CUDA.jl)" : "CPU")
    println("="^60)

    params           = setup_parameters(; overrides...)
    config, elements = setup_cavity(params; gpu=use_gpu, overrides...)
    topology         = PrismEr_YAGTopology()
    results          = run_simulation(params, config, elements, topology)

    img_path = _build_filename("images/eryag_qswitch", NamedTuple(overrides), ext="")
    plot_all_results(results, params, config, img_path)

    if save_results
        h5_path = _build_filename("results/eryag/eryag_qswitch", NamedTuple(overrides))
        save_simulation(h5_path, params, config, elements, results)
    end

    return results
end

# ============================================================================
# ENTRY POINT
# ============================================================================

# Single default run:
use_gpu = false   # set true to run the simulation on the GPU via CUDA.jl
results = main(; use_gpu=use_gpu);

# Parameter sweep: run_sweep calls main once for every combination of the
# listed values. To use it, comment out `results = main(...)` above (keep
# the use_gpu line) and uncomment:
#
# results = run_sweep(main,
#     :R_rear            => [1.0, 1.26, 2.0],
#     :initial_inversion => [0.010, 0.014],
#     :use_gpu           => [use_gpu],
# );

nothing  # suppress REPL output