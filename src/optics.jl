# src/optics.jl

"""
Optical Elements and Wave Propagation

Optical element definitions and wave propagation methods for unstable
resonator simulations.
"""

using FFTW, LinearAlgebra

# ============================================================================
# WAVE PROPAGATION
# ============================================================================

"""
    propagate(field, phase_factor, angular_filt, fft_plan=plan_fft(field), ifft_plan=plan_ifft(field))

Propagate `field` one step via the angular spectrum method: FFT to
frequency domain, apply `phase_factor` and `angular_filt`, then inverse
FFT back to the spatial domain.

`fft_plan`/`ifft_plan` let a caller that invokes this repeatedly on
same-size/same-backend fields (e.g. `cavity_pass!` in a simulation loop)
pass in plans built once up front, avoiding cuFFT/FFTW replanning on
every call. Callers that don't care (e.g. one-off use) can omit them,
at the cost of replanning each call as before.
"""
function propagate(field, phase_factor, angular_filt,
                    fft_plan=plan_fft(field), ifft_plan=plan_ifft(field))
    spectrum = fft_plan * field
    filtered = spectrum .* phase_factor .* angular_filt
    return ifft_plan * filtered
end

"""
    propagate(field, spectral_factor; fft_plan=plan_fft(field), ifft_plan=plan_ifft(field))

Same angular-spectrum propagation, but for a caller that has already fused
its phase propagator and angular filter into one `spectral_factor` (both
are static for the whole simulation, so multiplying them together once up
front avoids doing it again on every call).
"""
function propagate(field, spectral_factor; fft_plan=plan_fft(field), ifft_plan=plan_ifft(field))
    return ifft_plan * (fft_plan * field .* spectral_factor)
end

"""
    phase_propagator(dz, n_medium, params)

Phase factor for free-space propagation over distance `dz`. Each plane
wave acquires phase `exp(ik_z·z)` where `k_z = k√(1 - (λf_x)² - (λf_y)²)`;
evanescent components (`arg < 0`) decay exponentially instead of
accumulating phase.
"""
function phase_propagator(dz, n_medium, params)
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

"""
    angular_filter(cutoff_freq, sharpness, params)

Smooth sigmoid lowpass filter in frequency domain: removes high spatial
frequencies for numerical stability. Transmission is
`1 / (1 + exp((|f| - cutoff_freq) · sharpness))`.
"""
function angular_filter(cutoff_freq, sharpness, params)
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

"""
    curved_mirror_phase(R, params)

Curved mirror with radius of curvature `R`: phase shift
`exp(ik(x² + y²)/R)`. `R > 0` is concave (focusing), `R < 0` convex
(defocusing).
"""
function curved_mirror_phase(R, params)
    x = coord_grid(params)
    return [exp(im * params.k * (xi^2 + yi^2) / R) for yi in x, xi in x]
end

"""
    gaussian_mirror_reflection(R0, R_edge, w, order, x_offset, y_offset, params)

Mirror reflectivity with a super-Gaussian radial profile (`R0` on-axis,
decaying to `R_edge`, waist `w`, steepness `order`), used to model
apodized (Gaussian) output coupling. `x_offset`/`y_offset` shift the
profile center.
"""
function gaussian_mirror_reflection(R0, R_edge, w, order, x_offset, y_offset, params)
    x = coord_grid(params)
    return [R0 * exp(-2 * (sqrt((xi + x_offset)^2 + (yi + y_offset)^2) / w)^order) + R_edge
            for yi in x, xi in x]
end


# ============================================================================
# OPTICAL ELEMENTS - LENSES
# ============================================================================

"""
    lens_phase(f, params)

Thin lens with focal length `f`: phase shift `exp(ik(x² + y²)/(2f))`.
`f > 0` converging, `f < 0` diverging. `f == 0` or `Inf` is treated as
no lens (identity).
"""
function lens_phase(f, params)
    if isinf(f) || f == 0.0
        return ones(ComplexF64, params.n, params.n)
    end

    x = coord_grid(params)
    return [exp(im * params.k * (xi^2 + yi^2) / (2f)) for yi in x, xi in x]
end

"""
    cylindrical_lens_phase(f, params; axis=:both)

Lens phase for a spherical (`axis=:both`) or cylindrical lens with focal
length `f`. A cylindrical lens applies curvature along only one
transverse axis: `exp(ik·x²/(2f))` for `axis=:x`, `exp(ik·y²/(2f))` for
`axis=:y`.

Original MATLAB: `leca_p.m`
"""
function cylindrical_lens_phase(f, params; axis::Symbol = :both)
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

"""
    tilt_phase(alpha, beta, params)

Linear phase tilt `exp(2ik(αx + βy))`, modelling beam misalignment or
off-axis/angular steering — e.g. the rotating prism in the Er:YAG
topology (see `compute_prism_phase`).

Original MATLAB: `razjustiranost.m`
"""
function tilt_phase(alpha, beta, params)
    x = coord_grid(params)
    return [exp(2im * params.k * (alpha * xi + beta * yi)) for yi in x, xi in x]
end

# ============================================================================
# OPTICAL ELEMENTS - APERTURES
# ============================================================================

"""
    aperture(radius, smoothness, params)

Circular aperture with a smooth (sigmoid) edge, avoiding the diffraction
artifacts a hard edge would introduce.
"""
function aperture(radius, smoothness, params)
    x = coord_grid(params)
    return [1 / (1 + exp((sqrt(xi^2 + yi^2) - radius) * smoothness * params.n / params.interval))
            for yi in x, xi in x]
end

"""
    hard_aperture(rel_radius, r_pal, params)

Hard (binary) circular aperture: `1` inside radius `rel_radius * r_pal`,
`0` outside.

Original MATLAB: `krog.m`
"""
function hard_aperture(rel_radius, r_pal, params)
    x = coord_grid(params)
    R = rel_radius * r_pal
    return [(sqrt(xj^2 + yi^2) <= R) ? 1.0 : 0.0 for (i, yi) in enumerate(x), (j, xj) in enumerate(x)]
end

"""
    sectored_aperture(radius, delta_radius, num_sectors, smoothness, params)

Smooth circular aperture whose radius alternates by angular sector
between `radius` (even sectors) and `radius - delta_radius` (odd
sectors), split into `num_sectors` equal wedges around the origin.

Original MATLAB: `zaslonkamod.m`
"""
function sectored_aperture(radius, delta_radius, num_sectors, smoothness, params)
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

"""
    resonator_ray_propagation(n_rod, d_gain, f_lens, d_end, R_rear, input_ray)

Ray-transfer (ABCD) matrix propagation of `input_ray = [position; angle]`
through one resonator half: gain rod → thermal lens → propagation → rear
mirror → back out. Useful for a quick paraxial/geometric check alongside
the full wave-optics simulation.

Original MATLAB: `propagacijadelresonatorja.m`
"""
function resonator_ray_propagation(n_rod, d_gain, f_lens, d_end, R_rear, input_ray)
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

"""
    spatial_moment(profile, params; centroid=false) -> (moment_x, moment_y)

Second spatial moment of intensity `profile` in x and y, about the grid
centre (matches MATLAB `pronfx.m`/`pronfy.m`), or about the beam
centroid with `centroid=true`. The two differ for an off-axis beam. Used
together with [`angular_moment`](@ref) to compute the M² beam quality
parameter.
"""
function spatial_moment(profile, params; centroid=false)
    coord = -params.interval/2 .+ (0:params.n-1) .* params.delta
    return _second_moments(profile, coord, centroid)
end

"""
    angular_moment(profile_fft, params; centroid=false) -> (moment_x, moment_y)

Second angular moment (far-field divergence) of `profile_fft`, in x and
y, about the grid centre (matches MATLAB `proffx.m`/`proffy.m`) or, with
`centroid=true`, about the far-field centroid. `profile_fft` should
typically be `fftshift(fft(field))`.
"""
function angular_moment(profile_fft, params; centroid=false)
    return _second_moments(profile_fft, freq_grid(params), centroid)
end

# Second moments of `profile` along x (columns) and y (rows) on the 1-D
# grid `coord`, about the grid centre or, if `centroid`, the centroid.
function _second_moments(profile, coord, centroid)
    profile_sum = sum(profile)
    if profile_sum < eps()
        return 0.0, 0.0
    end

    cx = cy = sum(coord) / length(coord)
    if centroid
        cx = sum(profile * coord) / profile_sum
        cy = sum(coord' * profile) / profile_sum
    end

    # Julia has no row/column-vector distinction like MATLAB's
    # profil*temp' vs temp*profil, so both directions are plain matrix
    # products against a squared-deviation vector.
    moment_x = sum(profile * (coord .- cx).^2) / profile_sum
    moment_y = sum(((coord .- cy).^2)' * profile) / profile_sum

    return max(moment_x, 0.0), max(moment_y, 0.0)
end

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

"""
    coord_grid(params)

Spatial coordinate grid from `-interval/2` to `+interval/2`.
"""
function coord_grid(params)
    return range(-params.interval/2, params.interval/2, length=params.n)
end

"""
    freq_grid(params)

Spatial frequency grid (Nyquist range, `-Fs/2` to `+Fs/2`) for FFT
operations.
"""
function freq_grid(params)
    n = params.n
    o = 1:n
    return -1/(2*params.delta) .+ (1/(n*params.delta)) .* o
end
