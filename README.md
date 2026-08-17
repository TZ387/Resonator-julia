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
- `CUDA.jl` - Optional, for performing calculations on an NVIDIA GPU. Currently wired up for the Nd:YAG example only (see "GPU Acceleration" below).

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
├── src/
│   ├── ResonatorJulia.jl               # Package entry point and exports
│   ├── resonator_engine.jl             # Main simulation engine
│   ├── optics.jl                       # Utility functions
│   ├── plotting.jl                     # Plotting functions
│   ├── load_sweep.jl                   # run_sweep()/run_sweep_zip()/run_sweep_bisection(), filename helpers
│   └── save_data.jl                    # HDF5 file save/load
└── examples/
    ├── qswitch_nd_yag/
    │   ├── example_ndyag_qswitch.jl    # User config: parameters, cavity setup, entry point
    │   └── resonator_ndyag_unstable.jl # Nd:YAG unstable resonator topology
    └── qswitch_er_yag/
        ├── example_eryag_qswitch.jl    # User config: parameters, cavity setup, entry point
        └── resonator_eryag_prism.jl    # Er:YAG rotating prism topology
```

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

The Nd:YAG example (`example_ndyag_qswitch.jl`) can run its per-pixel field
and gain-medium computations on an NVIDIA GPU via `CUDA.jl`. Set
`use_gpu = true` near the bottom of the example file (or pass
`use_gpu=true` to `main`/`run_sweep`) — this makes `build_elements(...; gpu=true)`
move every optical element to the GPU, and everything built from those
elements downstream (`amplify`, `cavity_pass!`, the field arrays)
follows automatically through broadcasting, with no separate GPU code path.

This requires a CUDA-capable NVIDIA GPU; `CUDA.jl` manages its own CUDA
toolkit download automatically the first time it's used. GPU support is
currently wired up for the Nd:YAG topology only — the Er:YAG example
still runs on CPU.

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

## Rotating Prism (Er:YAG Topology)

The Er:YAG resonator includes a rotating prism placed at the rear mirror. Its purpose is to act as a passive Q-switch: at the start of the simulation the prism is tilted so that it steers the intracavity beam off-axis, suppressing feedback and allowing the gain medium to accumulate inversion. As the simulation progresses the prism gradually rotates back toward alignment, restoring feedback and triggering a Q-switched pulse.

In the simulation this is modelled as a time-varying tilt phase applied to the field at the rear mirror on each round-trip (see `compute_prism_phase` in `resonator_eryag_prism.jl`). The tilt angle `alpha` sweeps linearly from `prism_alpha_start` to `prism_alpha_end` over the total number of iterations, which is derived automatically from `max_time` and `Tres` so the sweep stays consistent if those parameters are changed. Both endpoints are set in `example_eryag_qswitch.jl` under the `Rotating Prism` block.

## Analytical Solution Used in the Nd:YAG `amplify` Function

The Nd:YAG gain medium dynamics use a simplified pair of coupled rate equations:

$$\frac{df}{dt} = a f N, \qquad \frac{dN}{dt} = - b f N,$$

where `f` is the photon density, `N` the population inversion, and `a`, `b` are stimulated emission coefficients. For Nd:YAG specifically, `a = σ c₀ / n_rod` and `b = 2σ c₀ / n_rod`, so both coefficients share the same base factor and are either both zero or both nonzero.

This system can be solved exactly. Multiplying the first equation by `b` and the second by `a` and adding them shows that `C = b f + a N` is a conserved quantity. Substituting `N = (C - b f) / a` into the photon equation gives a logistic ODE with the closed-form solution:

$$f(t) = \frac{C f_0}{b f_0 + (C - b f_0)\, e^{-C t}}, \qquad N(t) = \frac{C - b\, f(t)}{a},$$

where `C = b f₀ + a N₀`. When `C ≈ 0` (both field and inversion are negligible), `f` and `N` remain zero.

This avoids RK4 integration inside the rod — no stiffness concerns, no per-step loops — and gives exact gain evolution each cavity pass.

> **Note:** The more complex Er:YAG topology cannot be reduced to this two-equation form and uses a Runge-Kutta 4th-order solver instead.
