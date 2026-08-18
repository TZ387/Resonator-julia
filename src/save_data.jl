# save_data.jl
#
# Save and load resonator simulation data to/from an HDF5 file.
#
# Usage:
#   include("save_data.jl")
#
#   # After running main():
#   save_simulation("output.h5", params, config, elements, results)
#
#   # To reload:
#   params, config, elements, results = load_simulation("output.h5")
#
# HDF5 layout
# -----------
#   /params/        – SimParams scalar fields + wavelength-derived k
#   /config/        – Named-tuple config fields (scalars only; functions skipped)
#   /elements/      – Each optical element stored as a dataset
#       real/imag sub-groups used for ComplexF64 arrays
#   /results/       – Simulation output arrays
#       power, time, loss   – 1-D Float64 vectors
#       intensity_NF        – 2-D Float64 near-field fluence map
#       intensity_FF        – 2-D Float64 far-field fluence map
#       final_inversion     – 2-D Float64 gain-medium population
#
# Notes
# -----
# * Functions (e.g. config.loss_modulation) cannot be serialised to HDF5 and
#   are silently skipped on save.  Load returns `nothing` for those fields.
# * Complex arrays are split into real/imag datasets and reconstructed on load.
# * All datasets are stored with GZIP compression (level 3) + shuffle filter
#   to keep file sizes small.

using HDF5

# ============================================================================
# SAVE
# ============================================================================

"""
    save_simulation(filename, params, config, elements, results)

Write the four main simulation structures to an HDF5 file, mirroring their
nested layout as HDF5 groups.
"""
function save_simulation(filename::AbstractString, params, config, elements, results)
    mkpath(dirname(filename))
    h5open(filename, "w") do fid
        _save_params(fid,    params)
        _save_config(fid,    config)
        _save_elements(fid,  elements)
        _save_results(fid,   results)
    end
    println("Simulation saved → $filename")
end

# ----------------------------------------------------------------------------
# params  (SimParams struct)
# ----------------------------------------------------------------------------

function _save_params(fid, params)
    g = create_group(fid, "params")

    # Store every field of SimParams as a scalar dataset.
    # Using attributes would also work, but datasets allow future array fields.
    for fname in fieldnames(typeof(params))
        val = getfield(params, fname)
        g[string(fname)] = val          # Int or Float64, written directly
    end

    # Human-readable reminder
    attrs(g)["description"] = "SimParams: grid, wavelength, gain medium, constants"
end

# ----------------------------------------------------------------------------
# config  (NamedTuple – may contain Functions)
# ----------------------------------------------------------------------------

function _save_config(fid, config)
    g = create_group(fid, "config")

    skipped = String[]
    for (k, v) in pairs(config)
        key = string(k)
        if v isa Function
            # Cannot serialise functions; record the name as metadata instead
            push!(skipped, key)
        elseif v isa Number
            g[key] = v
        elseif v isa AbstractString
            g[key] = v
        else
            # Unexpected type – store its string representation
            g[key] = string(v)
        end
    end

    if !isempty(skipped)
        attrs(g)["skipped_functions"] = join(skipped, ", ")
    end
    attrs(g)["description"] = "Resonator configuration (scalar fields)"
end

# ----------------------------------------------------------------------------
# elements  (NamedTuple of optical-element arrays, real or complex)
# ----------------------------------------------------------------------------

function _save_elements(fid, elements)
    g = create_group(fid, "elements")
    attrs(g)["description"] = "Optical element arrays (phase maps, propagators, apertures)"

    skipped = String[]
    for (k, v) in pairs(elements)
        key = string(k)
        if v isa AbstractArray
            _write_array(g, key, v)
        else
            # e.g. FFT plans: not array data, and cheap to rebuild via
            # build_elements() on load, so just record that they were skipped.
            push!(skipped, key)
        end
    end

    if !isempty(skipped)
        attrs(g)["skipped_non_array_fields"] = join(skipped, ", ")
    end
end

# ----------------------------------------------------------------------------
# results  (NamedTuple returned by run_simulation)
# ----------------------------------------------------------------------------

function _save_results(fid, results)
    g = create_group(fid, "results")
    attrs(g)["description"] = "Simulation output: power/time traces, beam maps, final inversion"

    for (k, v) in pairs(results)
        key = string(k)
        if v isa AbstractArray
            _write_array(g, key, v)
        elseif v isa Tuple && all(x -> x isa AbstractArray, v)
            # Er:YAG case: final_inversion = (n1::Matrix, n2::Matrix)
            sg = create_group(g, key)
            attrs(sg)["tuple_length"] = length(v)
            for (i, arr) in enumerate(v)
                _write_array(sg, "component_$i", arr)
            end
        elseif v isa Number
            g[key] = v
        else
            g[key] = string(v)
        end
    end
end

# ============================================================================
# LOAD
# ============================================================================

"""
    load_simulation(filename) -> (params, config, elements, results)

Read an HDF5 file written by `save_simulation` and reconstruct the four
simulation structures.

Returned types
--------------
* `params`   – NamedTuple  (use `params.n`, `params.lam`, … as before)
* `config`   – NamedTuple  (functions such as `loss_modulation` will be `nothing`)
* `elements` – NamedTuple  (arrays, possibly ComplexF64 where applicable)
* `results`  – NamedTuple  (arrays and scalars)

To reconstruct a true `SimParams` struct from the returned NamedTuple:
    p = params  # NamedTuple
    sim_params = SimParams(p.n, p.interval, p.delta, p.lam, p.k,
                           p.sig, p.c0, p.n0, p.h, p.Tfluor, p.gamma)
"""
function load_simulation(filename::AbstractString)
    h5open(filename, "r") do fid
        params   = _load_group(fid["params"])
        config   = _load_group(fid["config"])
        elements = _load_group(fid["elements"])
        results  = _load_group(fid["results"])
        return params, config, elements, results
    end
end

# ============================================================================
# INTERNAL HELPERS
# ============================================================================

# ----- writing ---------------------------------------------------------------

"""
Write a real or complex array into an HDF5 group, applying compression.
Complex arrays are split into real/imag sub-datasets.
"""
function _write_array(parent_group, name::String, arr::AbstractArray{<:Complex})
    sg = create_group(parent_group, name)
    attrs(sg)["complex"] = 1            # flag so loader knows to recombine

    chunk = _autochunk(size(arr))
    _write_compressed(sg, "real", Array(Float64.(real.(arr))), chunk)
    _write_compressed(sg, "imag", Array(Float64.(imag.(arr))), chunk)
end

function _write_array(parent_group, name::String, arr::AbstractArray{<:Real})
    chunk = _autochunk(size(arr))
    _write_compressed(parent_group, name, Array(Float64.(arr)), chunk)
end

function _write_compressed(group, name::String, data::Array{Float64}, chunk)
    ds = create_dataset(
        group, name, datatype(Float64), dataspace(data);
        chunk   = chunk,
        shuffle = (),
        deflate = 3
    )
    write_dataset(ds, datatype(Float64), data)
end

"""Choose a chunk size: for 1-D use min(length,1024); for 2-D use 64×64."""
function _autochunk(sz::Tuple)
    if length(sz) == 1
        return (min(sz[1], 1024),)
    elseif length(sz) == 2
        return (min(sz[1], 64), min(sz[2], 64))
    else
        return sz      # fallback: unchunked
    end
end

# ----- reading ---------------------------------------------------------------

"""Read all datasets in an HDF5 group and return them as a NamedTuple."""
function _load_group(group)
    pairs_vec = Pair{Symbol, Any}[]

    for key in keys(group)
        obj = group[key]
        sym = Symbol(key)

        if obj isa HDF5.Group
            # Sub-group: complex array, tuple of arrays, or generic nested group
            if haskey(attrs(obj), "complex") && attrs(obj)["complex"] == 1
                # ComplexF64 array stored as real + imag datasets
                re = read(obj["real"])
                im_part = read(obj["imag"])
                push!(pairs_vec, sym => complex.(re, im_part))
            elseif haskey(attrs(obj), "tuple_length")
                # Tuple of arrays, e.g. Er:YAG final_inversion = (n1, n2)
                n = attrs(obj)["tuple_length"]
                components = ntuple(i -> _read_component(obj, "component_$i"), n)
                push!(pairs_vec, sym => components)
            else
                # Generic nested group → recurse (future-proof)
                push!(pairs_vec, sym => _load_group(obj))
            end
        else
            # Plain dataset
            push!(pairs_vec, sym => read(obj))
        end
    end

    return NamedTuple(pairs_vec)
end

"""Read one component of a stored tuple, handling complex arrays transparently."""
function _read_component(group, name::String)
    obj = group[name]
    if obj isa HDF5.Group && haskey(attrs(obj), "complex") && attrs(obj)["complex"] == 1
        return complex.(read(obj["real"]), read(obj["imag"]))
    else
        return read(obj)
    end
end