# test/runtests.jl
#
# Entry point for `Pkg.test()` / `] test`. Individual example tests live in
# their own files below and are included here, mirroring the structure of
# examples/.

# GR (the Plots.jl backend used throughout ResonatorJulia) needs a headless
# workstation type when there's no display, e.g. in CI or this shell. Set it
# before anything triggers a plot.
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using Test
using ResonatorJulia

@testset "ResonatorJulia" begin
    include("test_ndyag_qswitch.jl")
end
