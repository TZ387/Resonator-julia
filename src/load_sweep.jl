# load_sweep.jl
# Included by the example file. Not needed for users to edit, but you can if you want to customize the behavior of the example.

"""
    run_sweep(f, pairs::Pair{Symbol}...; save_results=true) -> Vector

Call `f` once for every combination in the Cartesian product of the
given parameter vectors, e.g.
`run_sweep(main, :R_rear => [1.0, 2.0], :loss => [0.05, 0.1])` runs all
2×2 = 4 combinations of `main`. Returns the results in combination order.

`f` is typically the example file's `main` function — pass it explicitly
(rather than this function reaching for a global `main`) so `run_sweep`
works for any driver function with a matching keyword-argument signature.
"""
function run_sweep(f, pairs::Pair{Symbol}...; save_results=true)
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
        push!(all_results, f(; save_results=save_results, overrides...))
    end

    println("\n" * "="^60)
    println("Sweep complete: $(total) run(s) finished.")
    println("="^60)

    return all_results
end

"""
    run_sweep_zip(f, pairs::Pair{Symbol}...; save_results=true) -> Vector

Like [`run_sweep`](@ref), but pairs values by index instead of taking
the Cartesian product: all value vectors must have the same length, and
run `i` overrides each parameter with its `i`-th value. Useful for
sweeping several correlated parameters together.
"""
function run_sweep_zip(f, pairs::Pair{Symbol}...; save_results=true)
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
        push!(all_results, f(; save_results=save_results, overrides...))
    end

    println("\n" * "="^60)
    println("Sweep complete: $(total) run(s) finished.")
    println("="^60)

    return all_results
end

"""
    run_sweep_bisection(f, min_inversion, max_inversion, energy_interval,
                         pairs::Pair{Symbol}...; save_results=true, max_steps=50)
        -> (results, bisection_values)

Like [`run_sweep`](@ref), but `initial_inversion` is not fixed: for each
parameter combination it is bisected within
`[min_inversion, max_inversion]` until the resulting pulse energy falls
inside `energy_interval = (Emin, Emax)`, or `max_steps` is reached.
Combinations where even the interval endpoints can't reach the target
energy are skipped. Returns the accepted result for each combination
together with the inversion value that produced it.
"""
function run_sweep_bisection(
    f,
    min_inversion,
    max_inversion,
    energy_interval,
    pairs::Pair{Symbol}...;
    save_results=true,
    max_steps=50
)

    # initial_inversion is determined by the bisection, not by the sweep
    pairs = filter(p -> p.first != :initial_inversion, pairs)

    keys_   = [p.first  for p in pairs]
    values_ = [p.second for p in pairs]
    total   = prod(length(v) for v in values_)

    Emin, Emax = energy_interval

    println("\n" * "="^60)
    println("Parameter sweep with bisection: $(total) run(s)")
    for (k, v) in zip(keys_, values_)
        println("  $(k): $(v)")
    end
    println("  initial_inversion ∈ [$min_inversion, $max_inversion]")
    println("  target energy     ∈ [$Emin, $Emax]")
    println("="^60)

    all_results = []
    bisection_values = Float64[]
    run_idx = 0

    for combo in Iterators.product(values_...)

        run_idx += 1
        overrides = NamedTuple{Tuple(keys_)}(combo)

        println("\n[Sweep $(run_idx)/$(total)]")

        evaluate(inv) = f(;
            save_results=save_results,
            overrides...,
            initial_inversion=inv
        )

        #---------------------------------------
        # Evaluate interval endpoints
        #---------------------------------------

        lo = min_inversion
        hi = max_inversion

        res_lo = evaluate(lo)
        E_lo = res_lo.energy

        if Emin <= E_lo <= Emax
            println("Target reached at lower bound.")
            push!(all_results, res_lo)
            push!(bisection_values, lo)
            continue
        end

        res_hi = evaluate(hi)
        E_hi = res_hi.energy

        if Emin <= E_hi <= Emax
            println("Target reached at upper bound.")
            push!(all_results, res_hi)
            push!(bisection_values, hi)
            continue
        end

        #---------------------------------------
        # Check whether solution is possible
        #---------------------------------------

        if E_hi < Emin
            println("Skipping: even maximum inversion gives too little energy.")
            continue
        end

        if E_lo > Emax
            println("Skipping: even minimum inversion gives too much energy.")
            continue
        end

        #---------------------------------------
        # Bisection
        #---------------------------------------

        converged = false

        for step in 1:max_steps

            mid = (lo + hi)/2

            res_mid = evaluate(mid)
            E_mid = res_mid.energy

            println("  step $(step): inversion=$(mid), energy=$(E_mid)")

            if Emin <= E_mid <= Emax
                println("  Converged.")
                push!(all_results, res_mid)
                push!(bisection_values, mid)
                converged = true
                break
            end

            if E_mid < Emin
                lo = mid
            else
                hi = mid
            end

        end

        if !converged
            println("Bisection failed after $(max_steps) iterations.")
        end

    end

    println("\n" * "="^60)
    println("Sweep complete.")
    println("="^60)

    return all_results, bisection_values

end

"""
    compute_intercepts(bisection_values, lnR) -> Vector{Float64}

Split `bisection_values` into consecutive groups of `length(lnR)` and fit
`lnR = k*x + n` (least squares) through each group, returning the
intercepts `n`. For the groups to line up, the parameter `lnR` is derived
from must be the first one passed to [`run_sweep_bisection`](@ref), so it
varies fastest.
"""
function compute_intercepts(bisection_values, lnR)
    m = length(lnR)
    @assert length(bisection_values) % m == 0
    return [(hcat(x, ones(m)) \ lnR)[2] for x in Iterators.partition(bisection_values, m)]
end



"""
    _build_filename(base, overrides; ext=".h5")

Build an output filename by appending `key_value` for each override,
e.g. `_build_filename("results/run", (; R_rear=2.0))` returns
`"results/run__R_rear_2.0.h5"`. Returns `base * ext` unchanged when
`overrides` is empty.
"""
function _build_filename(base::String, overrides::NamedTuple; ext=".h5")
    if isempty(overrides)
        return base * ext
    end
    suffix = join(["$(k)_$(v)" for (k, v) in pairs(overrides)], "__")
    return base * "__" * suffix * ext
end