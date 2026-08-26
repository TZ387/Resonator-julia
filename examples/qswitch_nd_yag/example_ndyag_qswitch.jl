# example_ndyag_qswitch.jl
# Q-Switched Nd:YAG laser — user configuration file.
# Edit the parameters below, then run the file or call run_sweep(...).

using ResonatorJulia
using TimerOutputs   # brings @timeit into scope for this file and resonator_ndyag_unstable.jl below
using CUDA            # required for the use_gpu flag below (build_elements(...; gpu=true))

# `to` and `show_full` are both exported by ResonatorJulia — shared by
# run_simulation, cavity_pass!, and the timed sections below.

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
        Qtrans0 = 0.01,    # transmission before switching (closed)
        Qtrans1 = 1.0,     # transmission after switching (open)

        # geometry
        d1   = 0.08,                          # output mirror → gain medium (m)
        d2   = 0.45,                          # gain medium exit → rear mirror (m)
        dpal = 0.127,                         # gain medium length (m)
        nrod = 1.82,                          # YAG refractive index
        r_rod = 0.005,                        # rod aperture radius (m)

        # mirror curvatures
        R_rear = 7.0,                         # rear mirror ROC (m, concave +)
        R_out  = -2.8,                        # output mirror ROC (m, convex −)

        # Gaussian output coupling
        R0_gauss      = 0.13,
        R_edge_gauss  = 0.0,
        w_gauss       = 0.0031,               # beam waist (m)
        gauss_order   = 3,
        gauss_x_offset = 0.0,
        gauss_y_offset = 0.0,

        f_rod = 65.0,                         # thermal lens focal length (m)

        # Rotating prism (disabled by default: identity phase, no effect
        # on results — see resonator_ndyag_unstable.jl:compute_prism_phase)
        prism_alpha_start = 0.0,
        prism_alpha_end   = 0.0,

        initial_inversion = 0.0107,           # initial population inversion

        max_time          = 150e-9,           # simulation end time (s)
        max_iterations    = 250,              # maximum cavity passes
        progress_interval = 20,              # print progress every N passes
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
    reset_timer!(to)

    println("\n" * "="^60)
    if isempty(overrides)
        println("Q-Switched Nd:YAG Unstable Resonator")
    else
        tag = join(["$(k)=$(v)" for (k, v) in pairs(NamedTuple(overrides))], ", ")
        println("Q-Switched Nd:YAG Unstable Resonator  [$(tag)]")
    end
    println("Device: ", use_gpu ? "GPU (CUDA.jl)" : "CPU")
    println("="^60)

    @timeit to "setup_parameters" params = setup_parameters(; overrides...)
    @timeit to "setup_cavity" config, elements = setup_cavity(params; gpu=use_gpu, overrides...)
    topology         = UnstableNdYAGTopology()
    results          = run_simulation(params, config, elements, topology)

    img_path = _build_filename("images/ndyag_qswitch", NamedTuple(overrides), ext="")
    @timeit to "plot_all_results" plot_all_results(results, params, config, img_path)

    if save_results
        h5_path = _build_filename("results/ndyag/ndyag_qswitch", NamedTuple(overrides))
        @timeit to "save_simulation" save_simulation(h5_path, params, config, elements, results)
    end

    return results
end

# ============================================================================
# ENTRY POINT
# ============================================================================

# The definition for run_sweep is in load_nd_yag.jl, which is included at the top of this file.

# test/test_ndyag_qswitch.jl sets RESONATOR_SKIP_AUTORUN before `include`-ing
# this file, so it can reuse setup_parameters/setup_cavity/main without
# triggering the default GPU run below.
if !@isdefined(RESONATOR_SKIP_AUTORUN)

# Single default run:
use_gpu = true   # set true to run the simulation on the GPU via CUDA.jl
results = Base.invokelatest(main; use_gpu=use_gpu);

# Parameter sweep — uncomment and comment out the line above to use:
#
# results = Base.invokelatest(run_sweep,
#     :R_rear            => collect(1.0:1.0:7.0),
#     :initial_inversion => [0.0107, 0.0117, 0.0127],
# );
#
# results = Base.invokelatest(run_sweep,
#     :Qt0    => [30e-9, 50e-9, 70e-9],
#     :R_rear => [5.0, 7.0],
# );

end # RESONATOR_SKIP_AUTORUN

nothing # suppress REPL output