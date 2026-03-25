# plotting.jl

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

# Import beam analysis functions from optics.jl
include("optics.jl")
using .Main: spatial_moment, angular_moment

# ============================================================================
# MAIN PLOTTING FUNCTIONS
# ============================================================================

function plot_power_vs_time(results, config)
    """
    Plot output power vs time and loss modulation
    
    Figure 2 from MATLAB code
    """
    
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

function plot_beam_profiles(results, params)
    """
    Plot near-field and far-field intensity profiles
    
    Figure 3 from MATLAB code
    """
    
    # Calculate beam parameters using refactored functions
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

function plot_beam_cross_sections(results, params)
    """
    Plot 1D cross-sections through the center of NF and FF profiles
    
    Figure 11-12 from MATLAB code
    """
    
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

function plot_3d_profile(results, params; field=:NF)
    """
    Create 3D surface plot of beam profile
    
    Figure 11 from MATLAB code
    """
    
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

function plot_energy_analysis(results, config)
    """
    Plot cumulative energy extraction and energy efficiency
    
    Shows total output energy evolution during pulse
    """
    
    # Calculate cumulative energy
    cumulative_energy = cumsum(results.power) .* config.Tres
    
    plt = plot(layout=(2,1), size=(800, 600))
    
    # Cumulative energy
    plot!(plt[1], results.time, cumulative_energy .* 1000,  # Convert to mJ
          xlabel="Time (ns)",
          ylabel="Cumulative Energy (mJ)",
          title="Energy Output vs Time",
          legend=false,
          linewidth=2,
          color=:blue)
    
    # Instantaneous power with statistics
    plot!(plt[2], results.time, results.power ./ 1000,  # Convert to kW
          xlabel="Time (ns)",
          ylabel="Power (kW)",
          title="Output Power Pulse",
          legend=false,
          linewidth=2,
          color=:green,
          fill=(0, 0.3, :green))
    
    return plt
end

function plot_far_field_3d(results, params)
    """
    Create 3D surface plot of far-field profile
    
    Complements the near-field 3D view
    """
    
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



function plot_all_results(results, params, config, filepath="")
    """
    Generate all main plots for simulation results
    
    Creates:
    - Power vs time + loss modulation
    - Energy analysis and cumulative output
    - Near-field and far-field profiles
    - Beam cross-sections
    - 3D near-field and far-field profiles
    - Beam quality metrics
    
    Args:
        results: Simulation results from run_simulation
        params: Physical parameters (SimParams)
        config: Cavity configuration from setup_cavity
        filepath: Optional directory path for saving figures. If empty, figures are not saved.
                  Use "./" to save in current directory.
    """
    
    println("\nGenerating plots...")
    
    # Main plots
    p1 = plot_power_vs_time(results, config)
    p2 = plot_energy_analysis(results, config)
    p3 = plot_beam_profiles(results, params)
    p4 = plot_beam_cross_sections(results, params)
    p5 = plot_3d_profile(results, params, field=:NF)
    p6 = plot_far_field_3d(results, params)
    
    # Display
    display(p1)
    display(p2)
    display(p3)
    display(p4)
    display(p5)
    display(p6)

    # Save figures if filepath is provided
    if !isempty(filepath)
        # Ensure filepath ends with a separator
        save_path = endswith(filepath, ['/', '\\']) ? filepath : filepath * "/"
        
        savefig(p1, save_path * "01_power_vs_time.png")
        savefig(p2, save_path * "02_energy_analysis.png")
        savefig(p3, save_path * "03_beam_profiles.png")
        savefig(p4, save_path * "04_beam_cross_sections.png")
        savefig(p5, save_path * "05_3d_nf_profile.png")
        savefig(p6, save_path * "06_3d_ff_profile.png")
    end
    
    return (power=p1, energy=p2, profiles=p3, cross_sections=p4, 
            profile_3d_nf=p5, profile_3d_ff=p6)
end

# ============================================================================
# EXPORT
# ============================================================================

export plot_power_vs_time, plot_beam_profiles, plot_beam_cross_sections
export plot_3d_profile, plot_far_field_3d, plot_energy_analysis
export plot_all_results