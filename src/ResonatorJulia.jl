# src/ResonatorJulia.jl
module ResonatorJulia

include("resonator_engine.jl")
include("optics.jl")
include("plotting.jl")
include("save_data.jl")

# Export everything the examples need
export SimParams, ResonatorTopology          # types from resonator_engine.jl
export run_simulation                         # from resonator_engine.jl
export propagate, amplify                     # from resonator_engine.jl (if defined there)
export angular_filter, curved_mirror_phase,  # from optics.jl
       gaussian_mirror_reflection, phase_propagator,
       aperture, lens_phase
export plot_all_results                       # from plotting.jl
export save_simulation                        # from save_data.jl

end # module