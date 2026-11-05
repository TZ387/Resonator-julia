# src/plotting.jl

"""
Plotting functionality for laser resonator simulations

Provides visualization of:
- Power vs time
- Near-field and far-field intensity profiles
- Beam cross-sections
- Loss modulation
- M² beam quality analysis
"""

using Plots, FFTW
gr()  # set GR backend

# spatial_moment and angular_moment are defined in optics.jl, which is
# included before this file by ResonatorJulia.jl — no include or using needed.

# ============================================================================
# MAIN PLOTTING FUNCTIONS
# ============================================================================

"""
    plot_power_vs_time(results, config)

Plot output power vs time (top) and Q-switch loss modulation (bottom).
"""
function plot_power_vs_time(results, config)
    plt = plot(layout=(2,1), size=(800, 600))

    # Power vs time
    plot!(plt[1], results.time, results.power,
          xlabel="Time (ns)",
          ylabel="Power (W)",
          title="Output Power vs Time (E_total=$(round(sum(results.power)*config.Tres, sigdigits=3)) J)",
          legend=false,
          linewidth=2)

    # Loss modulation
    plot!(plt[2], results.time, results.loss,
          xlabel="Time (ns)",
          ylabel="Transmission",
          title="Q-Switch Loss Modulation",
          legend=false,
          linewidth=2,
          color=:red,
          ylims=(0, 1))

    return plt
end

"""
    plot_beam_profiles(results, params)

Plot near-field and far-field intensity heatmaps side by side, annotated
with beam diameter / divergence from [`spatial_moment`](@ref) and
[`angular_moment`](@ref).
"""
function plot_beam_profiles(results, params)
    spatial_x, spatial_y = spatial_moment(results.intensity_NF, params)
    angular_x, angular_y = angular_moment(fftshift(results.intensity_FF), params)

    dx = 4 * sqrt(spatial_x)
    dy = 4 * sqrt(spatial_y)
    theta_x = 4 * sqrt(angular_x) * params.lam
    theta_y = 4 * sqrt(angular_y) * params.lam

    plt = plot(layout=(1,2), size=(1000, 400))

    # Near-field
    heatmap!(plt[1], results.intensity_NF,
             title="Near-Field Profile\ndx=$(round(dx*1000, digits=2)) mm, dy=$(round(dy*1000, digits=2)) mm",
             aspect_ratio=:equal,
             colorbar=true,
             xlabel="x (pixels)",
             ylabel="y (pixels)")

    # Far-field
    ff_shifted = fftshift(results.intensity_FF)
    heatmap!(plt[2], ff_shifted,
             title="Far-Field Profile\nθx=$(round(theta_x*1000, digits=2)) mrad, θy=$(round(theta_y*1000, digits=2)) mrad",
             aspect_ratio=:equal,
             colorbar=true,
             xlabel="fx (pixels)",
             ylabel="fy (pixels)")

    return plt
end

"""
    plot_beam_cross_sections(results, params)

Plot 1D cross-sections through the center row of the near-field and
far-field profiles.
"""
function plot_beam_cross_sections(results, params)
    n = size(results.intensity_NF, 1)
    center = div(n, 2)

    x = range(-params.interval/2, params.interval/2, length=n) .* 1000  # mm

    plt = plot(layout=(2,1), size=(800, 600))

    # Near-field cross-section
    plot!(plt[1], x, results.intensity_NF[center, :],
          xlabel="Position (mm)",
          ylabel="Intensity (W/m²)",
          title="Near-Field Profile (x cross-section)",
          legend=false,
          linewidth=2)

    # Far-field cross-section
    ff_profile = fftshift(results.intensity_FF)
    plot!(plt[2], 1:n, ff_profile[center, :],
          xlabel="Spatial frequency (pixels)",
          ylabel="Intensity (arb. units)",
          title="Far-Field Profile (x cross-section)",
          legend=false,
          linewidth=2,
          color=:red)

    return plt
end

"""
    plot_3d_profile(results, params; field=:NF)

3D surface plot of the near-field (`field=:NF`) or far-field (`:FF`)
intensity profile.
"""
function plot_3d_profile(results, params; field=:NF)
    profile = field == :NF ? results.intensity_NF : fftshift(results.intensity_FF)

    plt = surface(profile,
                  xlabel="x (pixels)",
                  ylabel="y (pixels)",
                  zlabel="Intensity",
                  title="$(field == :NF ? "Near" : "Far")-Field 3D Profile",
                  camera=(30, 30),
                  size=(700, 600),
                  colorbar=true)

    return plt
end

"""
    plot_energy_analysis(results, config)

Plot cumulative output energy vs time, with dual y-axes: absolute
energy in mJ (left) and fraction of total energy extracted in % (right).
"""
function plot_energy_analysis(results, config)
    cumulative_energy = cumsum(results.power) .* config.Tres
    total_energy = cumulative_energy[end]

    plt = plot(results.time, cumulative_energy .* 1000,  # Convert to mJ
               xlabel="Time (ns)",
               ylabel="Cumulative Energy (mJ)",
               title="Energy Output vs Time",
               legend=false,
               linewidth=2,
               color=:blue,
               ylims=(0, total_energy * 1000),
               size=(800, 500))

    # Same curve, right-axis in percent of total — ylims are set proportionally
    # to the left axis (0 to total_energy) so the two curves overlap exactly
    plot!(twinx(plt), results.time, 100 .* cumulative_energy ./ total_energy,
          ylabel="Energy Extracted (%)",
          legend=false,
          linewidth=2,
          color=:green,
          ylims=(0, 100))

    return plt
end

"""
    plot_far_field_3d(results, params)

3D surface plot of the far-field profile on a log scale (complements
`plot_3d_profile(...; field=:NF)`).
"""
function plot_far_field_3d(results, params)
    ff_profile = fftshift(results.intensity_FF)

    plt = surface(log10.(ff_profile .+ 1),  # Log scale for better visualization
                  xlabel="fx (pixels)",
                  ylabel="fy (pixels)",
                  zlabel="log₁₀(Intensity)",
                  title="Far-Field 3D Profile (log scale)",
                  camera=(30, 30),
                  size=(700, 600),
                  colorbar=true)

    return plt
end

"""
    plot_all_results(results, params, config, filepath="")

Generate and display the full set of plots for one simulation run: power
vs time, energy analysis, near/far-field profiles and cross-sections,
and 3D near/far-field surfaces.

If `filepath` is non-empty, each figure is also saved as a numbered PNG
under that directory (created if it doesn't exist).
"""
function plot_all_results(results, params, config, filepath="")
    println("\nGenerating plots...")

    plots = (
        power          = plot_power_vs_time(results, config),
        energy         = plot_energy_analysis(results, config),
        profiles       = plot_beam_profiles(results, params),
        cross_sections = plot_beam_cross_sections(results, params),
        profile_3d_nf  = plot_3d_profile(results, params, field=:NF),
        profile_3d_ff  = plot_far_field_3d(results, params),
    )
    filenames = ("01_power_vs_time.png", "02_energy_analysis.png", "03_beam_profiles.png",
                 "04_beam_cross_sections.png", "05_3d_nf_profile.png", "06_3d_ff_profile.png")

    foreach(display, plots)

    if !isempty(filepath)
        mkpath(filepath)
        for (p, name) in zip(plots, filenames)
            savefig(p, joinpath(filepath, name))
        end
    end

    return plots
end
