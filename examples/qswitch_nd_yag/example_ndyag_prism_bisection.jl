# example_ndyag_prism_bisection.jl
# Q-Switched Nd:YAG laser with rotating prism — user configuration file.
# Edit the parameters below, then run the file to bisect with run_sweep_bisection(...).

using ResonatorJulia
using TimerOutputs   # brings @timeit into scope for this file and resonator_ndyag_unstable.jl below
using CUDA            # required for the use_gpu flag below (build_elements(...; gpu=true))

include("resonator_ndyag_unstable.jl")

# ============================================================================
# PHYSICAL PARAMETERS
# ============================================================================

function setup_parameters(; overrides...)
    n        = 4*2^8                  # grid points (256×256)
    interval = 2*0.018                # grid width (m)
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

# run_sweep and run_sweep_bisection are defined in src/load_sweep.jl, part of
# ResonatorJulia (see `using ResonatorJulia` above).

# Single default run:
# results = main();

# Parameter sweep — uncomment and comment out the line above to use:
#

use_gpu = true # set true to run every sweep/bisection evaluation on the GPU via CUDA.jl

lnR = [
    2.04022,
    1.20397,
    0.69315,
    0.35667
]

function compute_intercepts(bisection_values, lnR)
    @assert length(lnR) == 4
    @assert length(bisection_values) % 4 == 0

    intercepts = Float64[]

    for i in 1:4:length(bisection_values)
        x = bisection_values[i:i+3]

        # Design matrix: [x  1]
        A = hcat(x, ones(4))

        # Solve y = k*x + n
        k, n = A \ lnR

        push!(intercepts, n)
    end

    return intercepts
end

sweep_pairs = (
    # :prism_alpha_start    => [-0.001, -0.0005, 0, 0.0005, 0.001],
    # :initial_inversion => [0.009, 0.0107, 0.012]
    #:initial_inversion => [0.000, 0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035,
    #0.004, 0.0045, 0.005, 0.0055, 0.006, 0.0065, 0.007, 0.0075, 0.008,
    #0.0085, 0.009, 0.0095, 0.01],
    # :d2 => [0.15],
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
    :prism_alpha_start    => [0.001, 0.00125, 
    0.0015, 0.00175],
    # Fixed (length-1) so it doesn't add extra sweep points — just forwards
    # `use_gpu` into every main(...) call above via the overrides splat.
    :use_gpu => [use_gpu]
)

results, bisection_values = run_sweep_bisection(main, 0.000, 0.012, [0.01, 0.03], sweep_pairs...);

n_values = -compute_intercepts(bisection_values, lnR)

# ============================================================================
# ALTERNATIVE BISECTION VALUES VIA LINEAR EXTRAPOLATION
# ============================================================================
# For each of the 16 examples covered by run_sweep_bisection above, run
# run_sweep at four fixed multiples of the bisection value found for that
# example (1.25x, 1.5x, 1.75x, 2x). Every pair among those four
# (initial_inversion, Eout) points defines a line; extrapolating it to
# Eout = 0 gives an alternative estimate of the bisection value. With 4
# points there are 6 such pairs (a-b, a-c, a-d, b-c, b-d, c-d), so this
# yields 16 * 6 = 96 alternative bisection values in total.

crosscheck_fractions = (1/8, 2/8, 3/8, 4/8)
crosscheck_pair_idx  = [(1,2), (1,3), (1,4), (2,3), (2,4), (3,4)]
crosscheck_pair_name = ["a-b", "a-c", "a-d", "b-c", "b-d", "c-d"]

# Same parameter combinations run_sweep_bisection iterated over, in the same
# order, so combo index i lines up with bisection_values[i].
crosscheck_pairs  = filter(p -> p.first != :initial_inversion, sweep_pairs)
crosscheck_keys   = [p.first  for p in crosscheck_pairs]
crosscheck_values = [p.second for p in crosscheck_pairs]

alt_bisection_values = NamedTuple[]   # 16 * 6 = 96 entries, one per (example, line)

# Simpler companion view: one entry per example (16 total), each holding just
# the 6 (line, alt_bisection_value, actual_bisection_value, difference)
# results for that example, without the point1/point2 detail above.
alt_bisection_values_simple = NamedTuple[]

combo_idx = 0
for combo in Iterators.product(crosscheck_values...)
    global combo_idx += 1

    combo_overrides = NamedTuple{Tuple(crosscheck_keys)}(combo)
    b = bisection_values[combo_idx]

    inversions = [b * (1 + f) for f in crosscheck_fractions]   # a, b, c, d

    println("\n[Cross-check $(combo_idx)/$(length(bisection_values))] ", combo_overrides,
            "  bisection_value=$(b)")

    fixed_pairs = Tuple(k => [v] for (k, v) in pairs(combo_overrides))
    sweep_results = run_sweep(main, :initial_inversion => inversions, fixed_pairs...)
    energies = [r.energy for r in sweep_results]

    points = collect(zip(inversions, energies))   # (inv_a,E_a), (inv_b,E_b), (inv_c,E_c), (inv_d,E_d)

    example_lines = NamedTuple[]

    for ((p, q), name) in zip(crosscheck_pair_idx, crosscheck_pair_name)
        x1, y1 = points[p]
        x2, y2 = points[q]

        alt_value = x1 - y1 * (x2 - x1) / (y2 - y1)

        push!(alt_bisection_values, (
            example_index          = combo_idx,
            overrides               = combo_overrides,
            line                     = name,
            point1                   = (initial_inversion = x1, output_energy = y1),
            point2                   = (initial_inversion = x2, output_energy = y2),
            alt_bisection_value     = alt_value,
            actual_bisection_value  = b,
            difference               = alt_value - b,
        ))

        push!(example_lines, (
            line                    = name,
            alt_bisection_value     = alt_value,
            actual_bisection_value  = b,
            difference              = alt_value - b,
        ))
    end

    push!(alt_bisection_values_simple, (
        example_index = combo_idx,
        overrides     = combo_overrides,
        lines         = example_lines,
    ))
end

# Quick human-readable printout of the simplified view, e.g.:
#
# Example 1: overrides = (R0_gauss = 0.13, prism_alpha_start = 0.002, use_gpu = true)
#   a-b) alt_bisection_value = 0.0064339, actual_bisection_value = 0.005625, difference = 0.0008089
#   a-c) alt_bisection_value = 0.0062034, actual_bisection_value = 0.005625, difference = 0.0005784
#   ...
for entry in alt_bisection_values_simple
    println("\nExample $(entry.example_index): overrides = $(entry.overrides)")
    for l in entry.lines
        println("  $(l.line)) alt_bisection_value = $(l.alt_bisection_value), ",
                "actual_bisection_value = $(l.actual_bisection_value), ",
                "difference = $(l.difference)")
    end
end

nothing # surpress REPL output