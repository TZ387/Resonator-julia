# example_eryag_qswitch.jl

using ResonatorJulia

include("resonator_eryag_prism.jl")

# ============================================================================
# PHYSICAL PARAMETERS
# ============================================================================

function setup_parameters(; overrides...)    # ← add ; overrides...
    n        = 2^8
    interval = 0.018
    delta    = interval / (n - 1)

    lam = 2.940e-6
    k   = 2π / lam

    c0     = 3e8
    h      = 6.62e-34
    sig    = 4.6e-24
    n0     = 1.38e26
    Tfluor = 100e-6
    gamma  = 1.2

    base   = (n=n, interval=interval, delta=delta, lam=lam, k=k,
              sig=sig, c0=c0, n0=n0, h=h, Tfluor=Tfluor, gamma=gamma)
    merged = merge(base, NamedTuple(overrides))   # ← apply overrides

    return SimParams(merged.n, merged.interval, merged.delta, merged.lam,
                     merged.k, merged.sig, merged.c0, merged.n0, merged.h,
                     merged.Tfluor, Float64(merged.gamma))
end

# ============================================================================
# RESONATOR CONFIGURATION
# ============================================================================

function setup_cavity(params::SimParams; overrides...)    # ← add ; overrides...
    base_config = (
        loss             = 0.05,
        d1               = 0.0324,
        d2               = 0.07,
        dpal             = 0.090,
        nrod             = 1.82,
        r_rod            = 0.002,
        R_rear           = 1.26,
        R_out            = -10000.0,
        R0_gauss         = 0.86,
        R_edge_gauss     = 0.0,
        w_gauss          = 0.1,
        gauss_order      = 5,
        gauss_x_offset   = 0.0,
        gauss_y_offset   = 0.0,
        f_rod            = 65.0,
        alfa7            = 0.04,
        beta2            = 0.2,
        tau1             = 0.004,
        tau2             = 0.0001,
        Wcross           = 2.5e-22,
        prism_alpha_start = -5*3*0.2e-3,
        prism_alpha_end   =  5*3*0.2e-3,
        initial_inversion = 0.014,
        max_time          = 2250e-9,
        max_iterations    = 1500,
        progress_interval = 50,
    )

    base_config = merge(base_config, NamedTuple(overrides))   # ← apply overrides

    config = merge(base_config, (
        f_out_lens = -2 * base_config.R_out,
        Tres = (base_config.d1 + base_config.dpal * base_config.nrod + base_config.d2) / params.c0,
        Tpal = base_config.nrod * base_config.dpal / params.c0,
    ))

    validate_config(config)
    elements = build_elements(config, params)
    return config, elements
end

# ============================================================================
# MAIN FUNCTION
# ============================================================================


function main(; save_results=true, overrides...)
    println("\n" * "="^60)
    if isempty(overrides)
        println("Q-Switched Er:YAG Prism Resonator")
    else
        tag = join(["$(k)=$(v)" for (k, v) in pairs(NamedTuple(overrides))], ", ")
        println("Q-Switched Er:YAG Prism Resonator  [$(tag)]")
    end
    println("="^60)

    params           = setup_parameters(; overrides...)
    config, elements = setup_cavity(params; overrides...)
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
results = Base.invokelatest(main);

# Parameter sweep — uncomment and comment out the line above to use:
#
# results = Base.invokelatest(run_sweep,
#     :R_rear => [1.0, 1.26, 2.0],
#     :initial_inversion => [0.010, 0.014],
# );

nothing  # suppress REPL output