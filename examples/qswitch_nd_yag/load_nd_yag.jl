# load_nd_yag.jl
# Included by the example file. Not needed for users to edit, but you can if you want to customize the behavior of the example.

function main(; save_results=true, overrides...)
    println("\n" * "="^60)
    if isempty(overrides)
        println("Q-Switched Nd:YAG Unstable Resonator")
    else
        tag = join(["$(k)=$(v)" for (k, v) in pairs(NamedTuple(overrides))], ", ")
        println("Q-Switched Nd:YAG Unstable Resonator  [$(tag)]")
    end
    println("="^60)

    params           = setup_parameters(; overrides...)
    config, elements = setup_cavity(params; overrides...)
    topology         = UnstableNdYAGTopology()
    results          = run_simulation(params, config, elements, topology)

    img_path = _build_filename("images/ndyag_qswitch", NamedTuple(overrides), ext="")
    plot_all_results(results, params, config, img_path)

    if save_results
        h5_path = _build_filename("results/ndyag/ndyag_qswitch", NamedTuple(overrides))
        save_simulation(h5_path, params, config, elements, results)
    end

    return results
end

function run_sweep(pairs::Pair{Symbol}...; save_results=true)
    keys_   = [p.first  for p in pairs]
    values_ = [p.second for p in pairs]
    total   = prod(length(v) for v in values_)

    println("\n" * "="^60)
    println("Parameter sweep: $(total) run(s)")
    for (k, v) in zip(keys_, values_)
        println("  $(k): $(v)")
    end
    println("="^60)

    all_results = []
    run_idx     = 0
    for combo in Iterators.product(values_...)
        run_idx  += 1
        overrides = NamedTuple{Tuple(keys_)}(combo)
        println("\n[Sweep $(run_idx)/$(total)]")
        push!(all_results, main(; save_results=save_results, overrides...))
    end

    println("\n" * "="^60)
    println("Sweep complete: $(total) run(s) finished.")
    println("="^60)

    return all_results
end

function run_sweep_zip(pairs::Pair{Symbol}...; save_results=true)
    keys_   = [p.first  for p in pairs]
    values_ = [p.second for p in pairs]

    lengths = length.(values_)
    if !allequal(lengths)
        error("run_sweep_zip requires all parameter vectors to have the same length. " *
              "Got: $(join(["$(k): $(l)" for (k, l) in zip(keys_, lengths)], ", "))")
    end

    total = first(lengths)

    println("\n" * "="^60)
    println("Parameter sweep (zip): $(total) run(s)")
    for (k, v) in zip(keys_, values_)
        println("  $(k): $(v)")
    end
    println("="^60)

    all_results = []
    for i in 1:total
        overrides = NamedTuple{Tuple(keys_)}(Tuple(v[i] for v in values_))
        println("\n[Sweep $(i)/$(total)]")
        push!(all_results, main(; save_results=save_results, overrides...))
    end

    println("\n" * "="^60)
    println("Sweep complete: $(total) run(s) finished.")
    println("="^60)

    return all_results
end

function _build_filename(base::String, overrides::NamedTuple; ext=".h5")
    if isempty(overrides)
        return base * ext
    end
    suffix = join(["$(k)_$(v)" for (k, v) in pairs(overrides)], "__")
    return base * "__" * suffix * ext
end