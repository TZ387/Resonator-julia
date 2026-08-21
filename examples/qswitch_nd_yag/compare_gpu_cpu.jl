# compare_gpu_cpu.jl
#
# Diagnostic script: checks whether example_ndyag_qswitch's `gpu=true` and
# `gpu=false` code paths agree, beyond the run-to-run stochastic variation
# that's expected from the noise-seeded spontaneous emission in `amplify`
# (see resonator_ndyag_unstable.jl). Not part of the automated test suite —
# run it by hand after touching optics.jl/resonator_engine.jl/amplify, or
# whenever GPU/CPU parity needs a manual sanity check.
#
# Run with: julia --project=. examples/qswitch_nd_yag/compare_gpu_cpu.jl

using ResonatorJulia, TimerOutputs, CUDA, FFTW, Printf

const RESONATOR_SKIP_AUTORUN = true
include("example_ndyag_qswitch.jl")

n_trials = 5   # trials per backend; increase for a tighter statistical picture

function run_trial(gpu::Bool)
    params = setup_parameters()
    config, elements = setup_cavity(params; gpu=gpu)
    topology = UnstableNdYAGTopology()
    results = run_simulation(params, config, elements, topology)

    spatial_x, spatial_y = spatial_moment(results.intensity_NF, params)
    angular_x, angular_y = angular_moment(fftshift(results.intensity_FF), params)
    M2x = 4pi * sqrt(angular_x) * sqrt(spatial_x)
    M2y = 4pi * sqrt(angular_y) * sqrt(spatial_y)

    return (energy = results.energy, peak_power = maximum(results.power), M2x = M2x, M2y = M2y)
end

mean(xs) = sum(xs) / length(xs)
stdev(xs) = sqrt(sum((x - mean(xs))^2 for x in xs) / (length(xs) - 1))

function summarize(label, trials)
    energies = [t.energy for t in trials]
    peaks    = [t.peak_power for t in trials]
    m2xs     = [t.M2x for t in trials]
    m2ys     = [t.M2y for t in trials]

    println("\n=== $label (n=$(length(trials))) ===")
    for (i, t) in enumerate(trials)
        @printf("  trial %d: energy=%.4f J, peak=%.3e W, M2x=%.2f, M2y=%.2f\n",
                i, t.energy, t.peak_power, t.M2x, t.M2y)
    end
    @printf("  energy: mean=%.4f  std=%.4f\n", mean(energies), stdev(energies))
    @printf("  peak:   mean=%.3e  std=%.3e\n", mean(peaks), stdev(peaks))
    @printf("  M2x:    mean=%.2f  std=%.2f\n", mean(m2xs), stdev(m2xs))
    @printf("  M2y:    mean=%.2f  std=%.2f\n", mean(m2ys), stdev(m2ys))
end

println("Running $n_trials CPU trials...")
cpu_trials = [run_trial(false) for _ in 1:n_trials]

println("Running $n_trials GPU trials...")
gpu_trials = [run_trial(true) for _ in 1:n_trials]

summarize("CPU (gpu=false)", cpu_trials)
summarize("GPU (gpu=true)",  gpu_trials)

println("\nIf the two backends' means differ by more than about a std or two,")
println("that's worth investigating further rather than dismissing as noise.")
