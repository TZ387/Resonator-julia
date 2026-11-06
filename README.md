# Laser Resonator Simulation (Julia)

A laser resonator simulation written in Julia programming language. This code models the temporal and spatial evolution of laser pulses in a cavity with active gain medium, using Fourier optics for wave propagation. The theoretical model for the code is described in doctoral dissertations of Marko Marinček, Janez Žabkar and Dejan Škrabelj.

To run the code, simply run one of the examples, such as `example_ndyag_qswitch.jl`. The necessary condition for this is of course to have Julia and the necessary packages installed.

Note that when you run the code, it will need more time for the first run, as the REPL (Read Evaluate Print Loop) needs to be loaded. Keep the REPL loaded in each successive run to avoid this load-up time.

## Requirements

- Julia 1.9 or newer (developed and tested on 1.12.x)
- `FFTW.jl` – Fast Fourier Transforms  
- `Plots.jl` – visualization  
- `HDF5.jl` – saving and loading simulation data in `.h5` format  
- `TimerOutputs.jl` - profiling of the program.
- `CUDA.jl` - Optional, for performing calculations on an NVIDIA GPU (see "GPU Acceleration" below).

You can see how to set up the package in chapter "5. Set up the package" below.

### HDF5 Data Handling

Simulation results are stored in `.h5` files using `HDF5.jl`. This format is efficient, portable, and well-suited for large numerical datasets. The data structure is similar to what you would see in the MATLAB workspace, making it intuitive to explore.

You can inspect these files using tools such as **HDFView**:

- <https://www.hdfgroup.org/download-hdfview/>

### Notes on Visualization

Due to some bugs and admin rights limitations on company computers (which prevents the installation of alternative plotting packages), the plots can be only correctly displayed *inside* editor when using VS Code.

To ensure proper display:

1. Open Settings (`Ctrl + ,`)
2. Search for: `julia plot`
3. Enable: **Julia: Use Plot Pane**

## How to set up the package in VS Code (Windows, but similar for Ubuntu)

### **1. Install Julia using juliaup (recommended)**

Julia now uses **juliaup**. This is the official installation method.

1. Visit <https://julialang.org/downloads/>
2. Under **Windows**, choose **MSIX App Installer** or **Microsoft Store** option.
3. Install Julia.
4. Verify installation in **PowerShell** or **Windows Terminal**:

```powershell
julia --version
```

You should see something like:

```powershell
julia version 1.12.x
```

---

### **2. Install Visual Studio Code**

Download from [https://code.visualstudio.com/](https://code.visualstudio.com/)

---

### **3. Install the Julia Extension**

1. Open VS Code
2. Open Extensions
3. Search **Julia**
4. Install the official extension

You get syntax highlighting, inline execution (`Alt+Enter`), REPL integration, and plotting support.

---

### **4. Ensure VS Code detects Julia**

If detection fails:

1. Press `Ctrl+Shift+P`
2. Search **"Preferences: Open Settings (UI)"**
3. Search **"Julia: Executable Path"**
4. Set it to something like:

```powershell
C:\Users\YOURNAME\AppData\Local\Programs\julia\juliaup\bin\julia.exe
```

---

### **5. Set up the package**

Since ResonatorJulia is a proper Julia package, all dependencies are declared in `Project.toml` and do not need to be installed manually. Start the Julia REPL in VS Code:

- `Ctrl+Shift+P` → **Julia: Start REPL**

Then activate and instantiate the package environment from the repository root:

```julia
using Pkg
Pkg.activate(".")   # activate the ResonatorJulia environment
Pkg.instantiate()   # download and install all declared dependencies
```

This only needs to be done once.

---

### **6. Running an example**

With the package environment active, choose an example file and run it directly.

## File Structure

```
ResonatorJulia/
├── Project.toml                        # Package metadata and dependencies
├── Manifest.toml                       # Exact resolved dependency versions (auto-generated)
├── README.md                           # Instructions
├── .gitignore
├── .github/
│   └── workflows/
│       └── tests.yml                   # Runs `Pkg.test()` on every push/PR
├── src/
│   ├── ResonatorJulia.jl               # Package entry point and exports
│   ├── resonator_engine.jl             # Main simulation engine
│   ├── optics.jl                       # Utility functions
│   ├── plotting.jl                     # Plotting functions
│   ├── load_sweep.jl                   # run_sweep()/run_sweep_zip()/run_sweep_bisection(), compute_intercepts(), filename helpers
│   └── save_data.jl                    # HDF5 file save/load
├── examples/
│   ├── qswitch_nd_yag/
│   │   ├── example_ndyag_qswitch.jl         # User config: parameters, cavity setup, entry point (single run)
│   │   ├── example_ndyag_prism_sweep.jl     # User config + entry point (rotating-prism parameter sweep)
│   │   ├── example_ndyag_prism_bisection.jl # User config + entry point (rotating-prism bisection sweep)
│   │   └── resonator_ndyag_unstable.jl # Nd:YAG unstable resonator topology (+ optional rotating prism)
│   └── qswitch_er_yag/
│       ├── example_eryag_qswitch.jl    # User config: parameters, cavity setup, entry point
│       └── resonator_eryag_prism.jl    # Er:YAG rotating prism topology
└── test/
    ├── Project.toml                    # Test-only dependencies
    ├── runtests.jl                     # Test entry point (`Pkg.test()`)
    └── test_ndyag_qswitch.jl           # Tests for example_ndyag_qswitch.jl
```

See "Example Folders" below for what distinguishes the two example folders.

## Architecture Overview

The simulation uses a **separation of concerns** design:

1. **Engine** (`resonator_engine.jl`): Handles time evolution, gain dynamics, and data
   collection — independent of cavity design
2. **Optics library** (`optics.jl`): Provides building blocks (mirrors, lenses, etc.) —
   reusable across any configuration
3. **Topology** (e.g. `resonator_ndyag_unstable.jl`): Defines the specific optical path
   through the cavity — implements the `ResonatorTopology` interface
4. **Configuration** (e.g. `example_ndyag_qswitch.jl`): Sets all numerical parameters —
   the only file a user needs to edit for a standard run; supports keyword overrides so
   individual parameters can be changed from `run_sweep` without touching the file
5. **Loader** (e.g. `load_sweep.jl`): Provides `run_sweep()` (and the
   `run_sweep_zip()`/`run_sweep_bisection()` variants) plus filename helpers
6. **Data I/O** (`save_data.jl`): Saves and loads simulation results, parameters, and
   optical elements to/from an HDF5 file
7. **Plotting** (`plotting.jl`): Defines the functions for plotting different graphs

This design makes it easy to:

- Simulate different resonator types by writing new topology files
- Reuse the same engine and optics library across all configurations
- Modify parameters without understanding the simulation internals
- Sweep over parameter ranges with `run_sweep(...)` without touching setup code
- Add new optical elements without changing existing topologies
- Save and reload simulation results without re-running the full simulation

## GPU Acceleration

Both the Nd:YAG and the Er:YAG examples can run their per-pixel field
and gain-medium computations on an NVIDIA GPU via `CUDA.jl`. Set
`use_gpu = true` near the bottom of the example file (or pass
`use_gpu=true` to `main`/`run_sweep`) — this makes `build_elements(...; gpu=true)`
move every optical element to the GPU, and everything built from those
elements downstream (`amplify`/`amplify_eryag`, `cavity_pass!`, the field
arrays) follows automatically through broadcasting, with no separate GPU
code path. On the development machine (RTX 2060) a default Er:YAG run takes
about 26 s on the GPU instead of about 4 min on the CPU.

This requires a CUDA-capable NVIDIA GPU; `CUDA.jl` manages its own CUDA
toolkit download automatically the first time it's used.

## Profiling

The simulation engine and the Nd:YAG example are instrumented with
`TimerOutputs.jl` via the shared timer `to` (exported from
`ResonatorJulia`). After a run, print the full timing breakdown with:

```julia
show_full(to)   # full table, not truncated to terminal width
```

Call `reset_timer!(to)` before a run to clear timings left over from a
previous one (the Nd:YAG example's `main` does this automatically).
Profiling instrumentation is currently only present in the Nd:YAG example.

## Example Folders

`examples/` contains two example folders. Both share the same engine, optics library, and I/O layer (see "Architecture Overview" above) and differ only in topology and driver scripts:

- **`qswitch_er_yag/`** — the basic Er:YAG example. Passive Q-switching via a rotating prism at the rear mirror (see "Rotating Prism" below), gain medium solved with a Runge-Kutta 4th-order integrator instead of the closed-form solution used by the Nd:YAG examples (see the note at the end of "Analytical Solution" below), GPU support (see "GPU Acceleration" above). Single entry point: `example_eryag_qswitch.jl`, topology in `resonator_eryag_prism.jl`.
- **`qswitch_nd_yag/`** — the Nd:YAG example. Active Q-switching via the time-dependent `qswitch_loss_modulation` cavity loss, gain medium solved with the closed-form analytical solution (see "Analytical Solution" below), GPU support (see "GPU Acceleration" above). Topology in `resonator_ndyag_unstable.jl`, which also carries the optional Er:YAG-style rotating prism at the rear mirror (see "Rotating Prism" below) — disabled by default (`prism_alpha_start = prism_alpha_end = 0.0`). Three driver scripts:
  - `example_ndyag_qswitch.jl` — the standard single-run/`run_sweep` entry point, prism disabled.
  - `example_ndyag_prism_sweep.jl` — same config layout, but with the rotating prism enabled at a fixed tilt and its entry point calling `run_sweep(...)` to sweep combinations of parameters such as `R0_gauss` and `prism_alpha_start` instead of running `main()` once.
  - `example_ndyag_prism_bisection.jl` — same config, but its entry point calls `run_sweep_bisection(...)` to bisect `initial_inversion`, for every combination of the other swept parameters, until the resulting pulse energy falls inside a target interval. This locates the population-inversion threshold for stimulated emission at each cavity output-coupling setting. `lnR` holds `-ln(R0_gauss)` for the four `R0_gauss` values swept in the file, and `compute_intercepts` fits a line through each group of four `(threshold inversion, -ln(R0_gauss))` points to extrapolate the threshold inversion at zero output-coupling loss, for each swept prism angle.

## Rotating Prism (Er:YAG and Nd:YAG Topologies)

Both the Er:YAG resonator and the Nd:YAG resonator include a rotating prism placed at the rear mirror. Its purpose is to act as a passive Q-switch: at the start of the simulation the prism is tilted so that it steers the intracavity beam off-axis, suppressing feedback and allowing the gain medium to accumulate inversion. As the simulation progresses the prism gradually rotates back toward alignment, restoring feedback and triggering a Q-switched pulse.

In the simulation this is modelled as a time-varying tilt phase applied to the field at the rear mirror on each round-trip (see `compute_prism_phase` in `resonator_eryag_prism.jl` and `resonator_ndyag_unstable.jl`). The tilt angle `alpha` sweeps linearly from `prism_alpha_start` to `prism_alpha_end` over the total number of iterations, which is derived automatically from `max_time` and `Tres` so the sweep stays consistent if those parameters are changed. Both endpoints are set in the example's config file under the `Rotating Prism` block. `compute_prism_phase` is also GPU-aware: since the prism phase is recomputed every pass rather than built once in `build_elements`, it matches its backend (CPU/GPU) to `elements.filter` on each call instead of inheriting residency automatically. In the Nd:YAG topology, `example_ndyag_qswitch.jl` sets both endpoints to `0.0`, which makes the tilt phase the identity — the prism has no effect there, and Q-switching is active-only via `qswitch_loss_modulation`.

> **Note:** In `example_ndyag_prism_sweep.jl` and `example_ndyag_prism_bisection.jl`, both currently force `prism_alpha_end = prism_alpha_start`, so the prism is held at a static tilt angle rather than actually rotated — these examples are focused on sweeping/bisecting for the stimulated-emission threshold at a fixed prism angle. The underlying topology code still supports rotating the prism during a run; only these two config files currently pin it static.

## Analytical Solution Used in the Nd:YAG `amplify` Function

All Nd:YAG driver scripts in `qswitch_nd_yag/` share the same `amplify` function and gain medium dynamics (defined once in `resonator_ndyag_unstable.jl`): a simplified pair of coupled rate equations:

$$\frac{df}{dt} = a f N, \qquad \frac{dN}{dt} = - b f N,$$

where `f` is the photon density (the total of both beams, see "Simultaneous Amplification of the Two Beams" below), `N` the population inversion, and `a`, `b` are stimulated emission coefficients. For Nd:YAG specifically, `a = σ c₀ / n_rod` and `b = 2σ c₀ / n_rod`, so both coefficients share the same base factor and are either both zero or both nonzero.

This system can be solved exactly. Multiplying the first equation by `b` and the second by `a` and adding them shows that `C = b f + a N` is a conserved quantity. Substituting `N = (C - b f) / a` into the photon equation gives a logistic ODE with the closed-form solution:

$$f(t) = \frac{C f_0}{b f_0 + (C - b f_0)\, e^{-C t}}, \qquad N(t) = \frac{C - b\, f(t)}{a},$$

where `C = b f₀ + a N₀`. When `C ≈ 0` (both field and inversion are negligible), `f` and `N` remain zero.

This avoids RK4 integration inside the rod — no stiffness concerns, no per-step loops — and gives exact gain evolution each cavity pass.

> **Note:** The more complex Er:YAG topology cannot be reduced to this two-equation form and uses a Runge-Kutta 4th-order solver instead.

## Simultaneous Amplification of the Two Beams

On every cavity pass both counter-propagating beams cross the gain medium at the same time. Both topologies therefore amplify them **together** on the same inversion (`amplify` for Nd:YAG, `amplify_eryag` for Er:YAG). Each beam's photon density grows at a rate set by the local inversion, which both beams share, so the ratio of the two intensities stays constant during the transit. The rate equations can then be solved for the total intensity, and both fields are scaled by the same gain. For Nd:YAG this uses the closed-form solution above with `f = f₁ + f₂`; for Er:YAG the RK4 integrates the total photon density.

**Why this matters, and how it relates to the MATLAB codes.** The MATLAB reference codes (`resonator_popravljeno.m` for Nd:YAG, `resonator_Jezersek_rotirajoca_prizma_posodobljeno.m` for Er:YAG) and the Julia code before November 2026 amplify the two beams **one after the other**, so the second beam sees an already depleted medium. The order turned out to matter a lot, and the two codes used opposite orders, which explained a long-standing few-percent difference between them. Default `example_ndyag_qswitch.jl` config, 20 runs each (MATLAB run unmodified via `matlab -batch`):

| | MATLAB (output-bound beam first) | Julia, rear-bound beam first (before Nov 2026) | Julia, MATLAB's order | Julia, both together (current) |
|---|---|---|---|---|
| Pulse energy | 6.12 J | 6.09 J | 6.12 J | 6.16 J |
| Peak power | 0.95 GW | 1.11 GW | 0.94 GW | 1.03 GW |
| Pulse duration (2σ) | 5.64 ns | 5.05 ns | 5.64 ns | 4.99 ns |
| Beam diameter dx | 10.26 mm | 10.51 mm | 10.24 mm | 10.40 mm |
| M²x | 10.79 | 11.15 | 10.75 | 10.97 |

With MATLAB's order, every compared quantity (also dy, divergence, M²y) agreed with MATLAB within run-to-run noise, so the order was the only difference. Replacing the analytic `amplify` by MATLAB's RK4 (`ojac_rk1.m`) made no measurable difference. **The current Julia results therefore differ from MATLAB on purpose**: compared with the MATLAB Nd:YAG code, expect roughly 9% higher peak power, 11% shorter pulses, 1.4% larger beam diameter and 2% higher M². To reproduce MATLAB, amplify `E_second` and then `E_first` one after the other with the single-beam form of `amplify`.

For Er:YAG, the RK4 in `amplify_eryag` also integrates relaxation (`n2/tau2`, `n1/tau1`, cross-relaxation), and only while amplifying. Amplifying both beams in one call halved that time from `2·Tpal` to `Tpal` per pass, which put the pulse energy about 8% above MATLAB. The relaxation therefore still acts over `2·Tpal` per pass (`dt_relax` in `amplify_eryag`), as with two sequential calls and in MATLAB. **To be checked:** physically the medium relaxes for the whole pass time `Tres` (≈ 0.89 ns, vs `2·Tpal` ≈ 1.09 ns).

Unlike Nd:YAG, the current Er:YAG code agrees with MATLAB within run-to-run noise. Default `example_eryag_qswitch.jl` config, mean ± standard error (MATLAB run unmodified, Julia on GPU; a single run varies by about 5% in energy and 15–20% in peak power):

| | MATLAB (21 runs) | Julia, current (31 runs) | Difference |
|---|---|---|---|
| Pulse energy | 19.00 ± 0.21 mJ | 19.06 ± 0.14 mJ | +0.3 ± 1.3% |
| Peak power | 153 ± 4 kW | 155 ± 4 kW | +1.8 ± 3.8% |
| Pulse duration (2σ) | 141.4 ± 2.3 ns | 144.9 ± 2.0 ns | +2.5 ± 2.2% |
| Beam diameter dx / dy | 2.33 / 2.17 mm | 2.30 / 2.16 mm | −1.5 / −0.3 ± 1.1% |
| Divergence θx / θy | 3.18 / 4.38 mrad | 3.16 / 4.37 mrad | −0.7 / −0.3 ± 1.0% |
| M²x / M²y | 1.99 / 2.54 | 1.94 / 2.53 | −2.3 / −0.6 ± 2.1% |

A Julia replica of MATLAB's sequential scheme reproduces the MATLAB code to 1e-14 in a seeded run without noise. The codes therefore differ only in (1) amplifying the two beams together, (2) MATLAB's hard-coded prism sweep divisor (1269; Julia derives 1267 from `max_time`) and (3) clamping of negative values: where `n2 < n1` (after the pulse) MATLAB takes the square root of the negative `n2 − n1` and still adds spontaneous-emission noise, Julia uses `max(n2 − n1, 0)` and adds none; Julia also clamps the populations at zero. Replica variants that switch these on one at a time (10–24 runs each) show no significant effect of any of them: the pulse energy changes by +0.7 ± 1.1% (2), +0.9 ± 1.0% (3) and −0.6 ± 1.0% (1), and no other quantity by more than 1.4σ. The single-pass gain is only about 1.2×, so amplifying together matters much less than for Nd:YAG.

## Running Tests

This section is for contributors changing the simulation code, not for
normal use — if you're just running examples and experimenting with
parameters, you can ignore it entirely.

Automated tests live in `test/`, one file per example (mirroring
`examples/`), added incrementally as examples get a test written for them
rather than all at once. Run the full suite from the repository root:

```julia
using Pkg
Pkg.activate(".")
Pkg.test()
```

or, from a regular terminal (not the Julia REPL):

```powershell
julia --project=. -e "using Pkg; Pkg.test()"
```

Tests always run on CPU (`gpu=false`), so they work on any machine —
including CI, which has no GPU. GPU code paths still need manual
verification on a CUDA-capable machine (see "GPU Acceleration" above).

The Nd:YAG Q-switch simulation reseeds spontaneous emission with `rand()`
on every cavity pass, so pulse energy, peak power, and beam quality vary
run-to-run — there's no seed control. `test/test_ndyag_qswitch.jl` runs the
simulation several times and checks each run against physically-motivated
bounds (e.g. pulse energy and peak power within a generous but
regression-catching range) rather than exact values. Follow the same
statistical-bounds pattern for tests of other stochastic examples.

Every push and pull request also runs the suite via GitHub Actions
(`.github/workflows/tests.yml`).
