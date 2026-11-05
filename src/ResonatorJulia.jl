# src/ResonatorJulia.jl

module ResonatorJulia

# All external dependencies are declared here so Julia's package manager
# can verify them. The individual source files also carry their own `using`
# statements for clarity, but those resolve to the same already-loaded modules.
using FFTW
using LinearAlgebra
using Plots
using HDF5
using Printf
using TimerOutputs
using CUDA

# ---- shared profiler ----------------------------------------------------------
# A single TimerOutput shared by every function in this module, and also by
# topology extension files (resonator_ndyag_unstable.jl and friends) that get
# `include`d into Main after `using ResonatorJulia` — they pick up `to` via
# the export below rather than defining their own.
const to = TimerOutput()

"""
    show_full(to::TimerOutput)

Print `to`'s full timing table without truncating columns — useful once
nesting (e.g. cavity_pass's sub-timers under forward_pass/backward_pass)
would otherwise get cut off at the default terminal width.
"""
show_full(to::TimerOutput) = show(IOContext(stdout, :displaysize => (10_000, 200)), to)

# ---- source files ------------------------------------------------------------
# Order matters: optics first, because resonator_engine and plotting both use
# spatial_moment / angular_moment that are defined there.
include("optics.jl")
include("resonator_engine.jl")
include("plotting.jl")
include("save_data.jl")
include("load_sweep.jl")

# ---- public API --------------------------------------------------------------

# profiling
export to, show_full

# optics.jl
export propagate, phase_propagator, angular_filter
export curved_mirror_phase, gaussian_mirror_reflection
export lens_phase, cylindrical_lens_phase
export aperture, hard_aperture, sectored_aperture
export tilt_phase
export spatial_moment, angular_moment
export coord_grid, freq_grid
export resonator_ray_propagation

# resonator_engine.jl
export SimParams
export ResonatorTopology
export run_simulation
export cavity_pass!, initialize_gain_medium, extract_inversion_energy   # topology interface

# plotting.jl
export plot_power_vs_time, plot_beam_profiles, plot_beam_cross_sections
export plot_3d_profile, plot_far_field_3d, plot_energy_analysis
export plot_all_results

# save_data.jl
export save_simulation, load_simulation

# load_sweep.jl
export run_sweep, run_sweep_zip, run_sweep_bisection, compute_intercepts, _build_filename

end # module ResonatorJulia