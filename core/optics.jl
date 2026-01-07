# optics.jl

"""
Optical Elements and Wave Propagation

Complete optical element definitions and wave propagation methods
for unstable resonator simulations.
"""

using FFTW, LinearAlgebra

# ============================================================================
# WAVE PROPAGATION
# ============================================================================

function propagate(field, phase_factor, angular_filt)
    """
    Propagate electromagnetic field using angular spectrum method
    
    Transforms to frequency domain, applies propagation phase,
    filters high angles, then transforms back to spatial domain.
    """
    spectrum = fft(field)
    filtered = spectrum .* phase_factor .* angular_filt
    return ifft(filtered)
end

function phase_propagator(dz, n_medium, params)
    """
    Phase factor for free-space propagation over distance dz
    
    Each plane wave acquires phase exp(ik_z·z) where
    k_z = k√(1 - (λf_x)² - (λf_y)²).
    For evanescent waves, k_z becomes imaginary → exponential decay.
    """
    n = params.n
    o = 0:n-1
    fx = -1/(2*params.delta) .+ (o .* (1/(n*params.delta)))
    
    phase = zeros(ComplexF64, n, n)
    
    for (j, fy_i) in enumerate(fx), (i, fx_i) in enumerate(fx)
        sqrfx = (params.lam * fx_i)^2
        sqrfy = (params.lam * fy_i)^2
        arg = 1 - sqrfx - sqrfy
        
        if arg >= 0
            phase[j, i] = exp(-im * dz * n_medium * params.k * sqrt(arg))
        else
            # Evanescent wave
            phase[j, i] = exp(-dz * n_medium * params.k * sqrt(Complex(arg)))
        end
    end
    
    return fftshift(phase)
end

function angular_filter(cutoff_freq, sharpness, params)
    """
    Smooth lowpass filter in frequency domain
    
    Sigmoid filter removes high spatial frequencies for numerical stability.
    Transmission: 1 / (1 + exp((|f| - f_cutoff) · sharpness))
    """
    n = params.n
    o = 0:n-1
    fx = -1/(2*params.delta) .+ (o .* (1/(n*params.delta)))
    
    filt = zeros(Float64, n, n)
    for (j, fy_i) in enumerate(fx), (i, fx_i) in enumerate(fx)
        r = sqrt(fx_i^2 + fy_i^2)
        filt[j, i] = 1 / (1 + exp((r - cutoff_freq) * sharpness * 2 * params.delta))
    end
    
    return fftshift(filt)
end

# ============================================================================
# OPTICAL ELEMENTS - MIRRORS
# ============================================================================

function curved_mirror_phase(R, params)
    """
    Curved mirror with radius of curvature R
    
    Phase shift: exp(ik(x² + y²)/R)
    R > 0: concave (focusing), R < 0: convex (defocusing)
    """
    x = coord_grid(params)
    return [exp(im * params.k * (xi^2 + yi^2) / R) for yi in x, xi in x]
end

function gaussian_mirror_reflection(R0, R_edge, w, order, x_offset, y_offset, params)
    """
    Mirror with Gaussian reflectivity profile
    """
    x = coord_grid(params)
    return [R0 * exp(-2 * (sqrt((xi + x_offset)^2 + (yi + y_offset)^2) / w)^order) + R_edge
            for yi in x, xi in x]
end


# ============================================================================
# OPTICAL ELEMENTS - LENSES
# ============================================================================

function lens_phase(f, params)
    """
    Thin lens with focal length f
    
    Phase shift: exp(ik(x² + y²)/(2f))
    f > 0: converging, f < 0: diverging
    """
    if isinf(f) || f == 0.0
        return ones(ComplexF64, params.n, params.n)
    end
    
    x = coord_grid(params)
    return [exp(im * params.k * (xi^2 + yi^2) / (2f)) for yi in x, xi in x]
end

function cylindrical_lens_phase(f, params; axis::Symbol = :both)
    """
    Lens phase matrix with cylindrical lens support
    
    Parameters:
    - f: focal length (m)
    - axis: :both (spherical, 2D), :x (horizontal cylinder), :y (vertical cylinder)
    
    Phase shift: exp(ik(x² + y²)/(2f)) for spherical
                exp(ik·x²/(2f)) for x-cylinder
                exp(ik·y²/(2f)) for y-cylinder
    
    Original MATLAB: leca_p.m
    """
    if isinf(f) || f == 0.0
        return ones(ComplexF64, params.n, params.n)
    end
    
    x = coord_grid(params)
    
    if axis == :both
        return [exp(im * params.k * (xi^2 + yi^2) / (2f)) for yi in x, xi in x]
    elseif axis == :x
        return [exp(im * params.k * (xi^2) / (2f)) for yi in x, xi in x]
    elseif axis == :y
        return [exp(im * params.k * (yi^2) / (2f)) for yi in x, xi in x]
    else
        error("Invalid axis: use :both, :x or :y")
    end
end

# ============================================================================
# OPTICAL ELEMENTS - BEAM STEERING / MISALIGNMENT
# ============================================================================

function tilt_phase(alpha, beta, params)
    """
    Apply linear phase tilt (beam steering/misalignment)
    
    Phase shift: exp(2ik(αx + βy))
    
    Parameters:
    - alpha: tilt coefficient in x direction (dimensionless or rad)
    - beta: tilt coefficient in y direction (dimensionless or rad)
    
    This simulates:
    - Beam misalignment (razjustiranost in Slovenian)
    - Angular steering of the beam
    - Off-axis propagation
    
    Original MATLAB: razjustiranost.m
    """
    x = coord_grid(params)
    return [exp(2im * params.k * (alpha * xi + beta * yi)) for yi in x, xi in x]
end

# ============================================================================
# OPTICAL ELEMENTS - APERTURES
# ============================================================================

function aperture(radius, smoothness, params)
    """
    Circular aperture with smooth edges
    
    Transmission: 1 / (1 + exp((r - radius) · smoothness))
    Smoothness prevents diffraction artifacts from hard edges.
    """
    x = coord_grid(params)
    return [1 / (1 + exp((sqrt(xi^2 + yi^2) - radius) * smoothness * params.n / params.interval))
            for yi in x, xi in x]
end

function hard_aperture(rel_radius, r_pal, params)
    """
    Hard circular aperture (binary mask)
    
    Returns 1 inside circle of radius rel_radius*r_pal, 0 outside.
    
    Original MATLAB: krog.m
    """
    x = coord_grid(params)
    R = rel_radius * r_pal
    return [(sqrt(xj^2 + yi^2) <= R) ? 1.0 : 0.0 for (i, yi) in enumerate(x), (j, xj) in enumerate(x)]
end

function sectored_aperture(radius, delta_radius, num_sectors, smoothness, params)
    """
    Angularly-modulated smooth circular aperture
    
    Creates circular mask with radius that varies by angular sector.
    Alternating sectors have radii of 'radius' and 'radius - delta_radius'.
    
    Parameters:
    - radius: Base radius (m)
    - delta_radius: Radius reduction for odd sectors (m)
    - num_sectors: Number of angular sectors
    - smoothness: Edge smoothness parameter
    
    Original MATLAB: zaslonkamod.m
    """
    x = collect(coord_grid(params))
    n = params.n
    I = zeros(Float64, n, n)
    sector_width = 2π / num_sectors
    scale = smoothness * n / params.interval

    for iy in 1:n
        y = x[iy]
        for ix in 1:n
            xi = x[ix]
            r = hypot(xi, y)
            θ = atan(y, xi)
            if θ < 0
                θ += 2π
            end
            k = floor(Int, θ / sector_width) + 1
            if iseven(k)
                thresh = radius
            else
                thresh = radius - delta_radius
            end
            I[iy, ix] = 1.0 / (exp((r - thresh) * scale) + 1.0)
        end
    end

    return I
end

# ============================================================================
# RAY TRANSFER MATRIX (ABCD) ANALYSIS
# ============================================================================

function resonator_ray_propagation(n_rod, d_gain, f_lens, d_end, R_rear, input_ray)
    """
    Ray-transfer matrix propagation through resonator segment
    
    Computes output ray vector [position; angle] using ABCD matrices.
    Tracks ray through: gain rod → lens → propagation → rear mirror
    
    Parameters:
    - n_rod: Refractive index of gain rod
    - d_gain: Length of gain medium (m)
    - f_lens: Focal length of thermal lens (m)
    - d_end: Distance from rod exit to rear mirror (m)
    - R_rear: Rear mirror radius of curvature (m)
    - input_ray: Input ray as [position; angle] vector
    
    Original MATLAB: propagacijadelresonatorja.m
    """
    M_refract_in   = [1.0 0.0; 0.0 1.0/n_rod]      # Refraction into rod
    M_lens         = [1.0 0.0; -1.0/f_lens 1.0]    # Thin lens
    M_prop_rod     = [1.0 d_gain; 0.0 1.0]         # Propagation in rod
    M_refract_out  = [1.0 0.0; 0.0 n_rod]          # Refraction out of rod
    M_prop_end     = [1.0 d_end; 0.0 1.0]          # Free space propagation
    M_rear_mirror  = [1.0 0.0; -2.0/R_rear 1.0]    # Curved mirror

    M_total = M_refract_out * M_lens * M_prop_rod * M_lens * M_refract_in *
              M_prop_end * M_rear_mirror * M_prop_end *
              M_refract_out * M_lens * M_prop_rod * M_lens * M_refract_in

    return M_total * collect(input_ray)
end

# ============================================================================
# BEAM QUALITY ANALYSIS - UNIFIED IMPLEMENTATION
# ============================================================================

function spatial_moment(profile, params)
    """
    Calculate spatial second moments in both x and y directions
    
    Returns (moment_x, moment_y) used for M² calculation.
    This matches the MATLAB implementation in pronfx.m and pronfy.m.
    
    MATLAB equivalents:
    - moment_x: pronfx.m
      F=sum(profil*temp')/sum(sum(profil))
      where temp=(x-avg).*(x-avg)
    - moment_y: pronfy.m  
      F=sum(temp*profil)/sum(sum(profil))
      where temp=(y-avg).*(y-avg)
    """
    n = params.n
    o = 1:n
    coord = -params.interval/2 .+ (o .- 1) .* params.delta
    
    profile_sum = sum(profile)
    if profile_sum < eps()
        return 0.0, 0.0
    end
    
    # Calculate squared deviations from mean
    coord_avg = sum(coord) / n
    temp = (coord .- coord_avg).^2
    
    # X direction: profil * temp' → matrix-vector multiplication
    # NOTE, Julia handles vectors differently, which is why we use profile * temp
    moment_x = sum(profile * temp) / profile_sum
    
    # Y direction: temp * profil → row vector times matrix
    # NOTE, Julia handles vectors differently, which is why we use temp' * profile
    moment_y = sum(temp' * profile) / profile_sum
    
    return max(moment_x, 0.0), max(moment_y, 0.0)
end

function angular_moment(profile_fft, params)
    """
    Calculate angular second moments (far-field divergence) in both x and y
    
    Returns (moment_x, moment_y) used for M² calculation.
    This matches the MATLAB implementation in proffx.m and proffy.m.
    
    MATLAB equivalents:
    - moment_x: proffx.m
      F=sum(profil*temp')/sum(sum(profil))
      where temp=(fx-avg).*(fx-avg)
    - moment_y: proffy.m
      F=sum(temp*profil)/sum(sum(profil))
      where temp=(fy-avg).*(fy-avg)
    
    Note: Input should typically be fftshift(fft(field))
    """
    n = params.n
    o = 1:n
    freq = -1/(2*params.delta) .+ (1/(n*params.delta)) .* o
    
    profile_sum = sum(profile_fft)
    if profile_sum < eps()
        return 0.0, 0.0
    end
    
    # Calculate squared deviations from mean
    freq_avg = sum(freq) / n
    temp = (freq .- freq_avg).^2
    
    # X direction: profil * temp' → matrix-vector multiplication
    # NOTE, Julia handles vectors differently, which is why we use profile_fft * temp
    moment_x = sum(profile_fft * temp) / profile_sum
    
    # Y direction: temp * profil → row vector times matrix
    # NOTE, Julia handles vectors differently, which is why we use temp' * profile_fft
    moment_y = sum(temp' * profile_fft) / profile_sum
    
    return max(moment_x, 0.0), max(moment_y, 0.0)
end

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

function coord_grid(params)
    """
    Spatial coordinate grid from -interval/2 to +interval/2
    """
    return range(-params.interval/2, params.interval/2, length=params.n)
end

function freq_grid(params)
    """
    Spatial frequency grid for FFT operations
    
    Returns frequencies from -Fs/2 to +Fs/2 (Nyquist range).
    """
    n = params.n
    o = 1:n
    return -1/(2*params.delta) .+ (1/(n*params.delta)) .* o
end

# ============================================================================
# EXPORTS (for when this is converted to a proper module)
# ============================================================================

# Export commonly used functions
export propagate, phase_propagator, angular_filter
export curved_mirror_phase, gaussian_mirror_reflection
export lens_phase, cylindrical_lens_phase
export aperture, hard_aperture, sectored_aperture
export tilt_phase
export spatial_moment, angular_moment
export coord_grid, freq_grid
export resonator_ray_propagation