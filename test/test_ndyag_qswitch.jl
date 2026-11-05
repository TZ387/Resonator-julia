# test/test_ndyag_qswitch.jl
#
# Smoke + sanity test for the Q-switched Nd:YAG example
# (examples/qswitch_nd_yag/example_ndyag_qswitch.jl).
#
# `amplify()` in resonator_ndyag_unstable.jl reseeds spontaneous emission
# with `rand!` on every cavity pass, so pulse energy/power/beam quality are
# stochastic run-to-run — there is no seed control. This test therefore runs
# the simulation several times on CPU (GPU is exercised manually per
# AGENTS.md, since CI runners have no GPU) and checks each run against
# physically-motivated bounds rather than exact values.

using TimerOutputs
using CUDA
using FFTW: fftshift

# Load the example's definitions without running it: skip its top-level
# `results = main(...)` line (wrapped in :toplevel by its trailing `;`).
is_run(ex) = Meta.isexpr(ex, :toplevel) ? any(is_run, ex.args) :
             Meta.isexpr(ex, :(=)) && ex.args[1] === :results
include(ex -> is_run(ex) ? nothing : ex,
        joinpath(@__DIR__, "..", "examples", "qswitch_nd_yag", "example_ndyag_qswitch.jl"))

@testset "example_ndyag_qswitch" begin
    n_trials = 3

    for trial in 1:n_trials
        params = setup_parameters()
        config, elements = setup_cavity(params; gpu=false)
        topology = UnstableNdYAGTopology()
        results = run_simulation(params, config, elements, topology)

        @testset "trial $trial" begin
            @test length(results.power) == length(results.time) == length(results.loss)
            @test length(results.power) > 0
            @test all(isfinite, results.power)
            @test all(>=(0), results.power)
            @test issorted(results.time)
            @test size(results.final_inversion) == (params.n, params.n)

            # Bounds are based on 24 manual CPU+GPU runs of this default
            # config with both beams amplified together (energy 6.09-6.29 J,
            # peak power 0.89e9-1.34e9 W, M2x/M2y 10.28-11.85) — narrow enough to catch
            # a real regression, with a few-fold margin on each side to
            # absorb the run-to-run stochastic variation itself. If a
            # config parameter changes, re-derive these from fresh runs
            # rather than widening them back out.
            @test 5.0 < results.energy < 7.5
            @test 5e8 < maximum(results.power) < 2e9

            spatial_x, spatial_y = spatial_moment(results.intensity_NF, params)
            angular_x, angular_y = angular_moment(fftshift(results.intensity_FF), params)
            M2x = 4π * sqrt(angular_x) * sqrt(spatial_x)
            M2y = 4π * sqrt(angular_y) * sqrt(spatial_y)
            @test 8.0 < M2x < 15.0
            @test 8.0 < M2y < 15.0
        end
    end
end
