# Laser Resonator Simulation (Julia)

**Note: The code is still being worked on, and there exists a high probability that various bugs exist, including those that lead to wrong results.**

**However, even original code had some problems, like wrong implementation in ojac_rk.**

A Julia implementation of a laser resonator simulation. This code models the temporal and spatial evolution of laser pulses in a cavity with active gain medium, using Fourier optics for wave propagation.

To run the code, simply run one of examples, such as example_ndyag_qswitch.jl. The necessary condition for this is of course to have Julia and necessary packages installed.

Note that if you run the code in Vscode, it will need more time for the first run, as the REPL (Read Evaluate Print Loop) needs to be loaded. Keep REPL loaded in each sucessive run to avoid this load-up time.

## Requirements

* Julia 1.6 or higher
* FFTW.jl package for Fast Fourier Transforms
* Plots.jl package for visualization
* HDF5.jl package for saving and loading simulation data

**Note:** Due to some bugs and admin rights limitations on company computers (which prevents the installation of some julia packages), the plots can be only correctly displayed inside VS code. Go to Settings (CTRL + ,), write julia plot in search bar and check the Julia: Use Plot Pane option to enable that.

## How to Install Julia on VS Code (Windows)

### **1. Install Julia using juliaup (recommended)**

Julia now uses **juliaup**. This is the official installation method.

1. Visit [https://julialang.org/downloads/](https://julialang.org/downloads/)
2. Under **Windows**, choose **Microsoft Store** or **Direct Download (juliaup)**.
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

```Powershell
C:\Users\YOURNAME\AppData\Local\Programs\julia\juliaup\bin\julia.exe
```

---

### **5. Set up the necessary packages**

Start the Julia REPL in VS Code:

* `Ctrl+Shift+P` → **Julia: Start REPL**

Then run:

```julia
using Pkg
Pkg.add("FFTW")
Pkg.add("Plots")  # For visualization
Pkg.add("HDF5")   # For saving/loading simulation data
```

## File Structure

```filesystem
core/
    ├── resonator_engine.jl     # Main simulation engine
    ├── optics.jl               # Optical elements and propagation
    ├── plotting.jl             # Visualization functions
    └── save_data.jl            # HDF5 save/load for simulation data
examples/
    ├── nd_yag_examples/
    │   ├── example_ndyag_qswitch.jl      # Example: Q-switched Nd:YAG
    │   └── resonator_ndyag_unstable.jl   # Unstable resonator topology
    └── er_yag_examples/
        ├── example_eryag_qswitch.jl      # Example: Q-switched Er:YAG
        └── resonator_eryag_prism.jl      # Prism resonator topology
└── README.md                   # This file
```

## Architecture Overview

The simulation uses a **separation of concerns** design:

1. **Engine** (`resonator_engine.jl`): Handles time evolution, gain dynamics, and data collection - independent of cavity design
2. **Optics library** (`optics.jl`): Provides building blocks (mirrors, lenses, etc.) - reusable across any configuration
3. **Topology** (e.g. `resonator_ndyag_unstable.jl`): Defines the specific optical path through the cavity - implements the `ResonatorTopology` interface
4. **Configuration** (e.g. `example_ndyag_qswitch.jl`): Sets all numerical parameters - easy to modify without touching code structure
5. **Data I/O** (`save_data.jl`): Saves and loads simulation results, parameters, and optical elements to/from an HDF5 file

This design makes it easy to:

* Simulate different resonator types by writing new topology files
* Reuse the same engine and optics library across all configurations
* Modify parameters without understanding the simulation internals
* Add new optical elements without changing existing topologies
* Save and reload simulation results without re-running the full simulation

## Analytical Solution Used in the `amplify` Function

The gain medium dynamics in this simulation use a simplified pair of coupled rate equations:

$$\frac{df}{dt} = a f N, \qquad \frac{dN}{dt} = - b f N,$$

where:

* `f` — photon density (pulse intensity proxy)
* `N` — population inversion
* `a`, `b` — medium-specific stimulated emission coefficients

Both equations contain the nonlinear product $fN$, and the system can actually be solved exactly.

### Special cases

Before deriving the general solution, we handle degenerate cases where one or both coefficients vanish:

#### Case: $a = 0$ and $b = 0$

Both equations become trivial: $\frac{df}{dt} = 0$ and $\frac{dN}{dt} = 0$. The system is static:

$$f(t) = f_0, \qquad N(t) = N_0.$$

#### Case: $a = 0$ and $b \neq 0$

The photon density equation gives $\frac{df}{dt} = 0$, so $f$ remains constant. The population equation becomes:

$$\frac{dN}{dt} = -b f_0 N,$$

which has the solution:

$$f(t) = f_0, \qquad N(t) = N_0 e^{-b f_0 t}.$$

#### Case: $a \neq 0$ and $b = 0$

The population equation gives $\frac{dN}{dt} = 0$, so $N$ remains constant. The photon density equation becomes:

$$\frac{df}{dt} = a N_0 f,$$

which has the solution:

$$f(t) = f_0 e^{a N_0 t}, \qquad N(t) = N_0.$$

### General case: both $a \neq 0$ and $b \neq 0$

#### Conserved quantity

For the general case where both coefficients are nonzero, we can find a linear combination of the two rate equations whose right-hand side vanishes. Multiply the first equation by $1$ and the second by $\frac{a}{b}$, then add them:

$$\frac{df}{dt} + \frac{a}{b}\frac{dN}{dt} = afN + \frac{a}{b}(-bfN) = afN - afN = 0.$$

This means:

$$\frac{d}{dt}\left(f + \frac{a}{b}N\right) = 0.$$

Therefore, the quantity $f + \frac{a}{b}N$ must be constant in time:

$$f + \frac{a}{b} N = C,$$

where $C$ is determined from initial conditions. This reduces the coupled system to a single ODE.

#### Reduced ODE for the photon density

Substitute $N = \frac{b}{a}(C - f)$ into $\frac{df}{dt}$:

$$\frac{df}{dt} = a f \cdot \frac{b}{a}(C - f) = bf(C - f) = bCf - bf^2.$$

This is a logistic-type differential equation with a closed-form solution.

#### Closed-form solution

Let the initial conditions be:

$$f_0 = f(0), \qquad N_0 = N(0).$$

Define:

$$C = f_0 + \frac{a}{b} N_0.$$

**Case 1: $C \neq 0$ (generic case)**

The logistic equation has the solution:

$$f(t) = \frac{C f_0}{ b f_0 + (C - b f_0) e^{-Ct} }.$$

Using the conserved quantity:

$$N(t) = \frac{C - b f(t)}{a}.$$

**Case 2: $C = 0$ (degenerate case)**

When $C = 0$, the ODE becomes $\frac{df}{dt} = -b f^2$, which has the solution:

$$f(t) = \frac{f_0}{1 + b f_0 t}, \quad \text{for } f_0 \neq 0.$$

If $f_0 = 0$, then $f(t) = 0$ for all $t$, and from the conserved quantity, $N(t) = 0$ as well.

### Why this improves the simulation

* No RK4 or iterative integration loops
* No stiffness or stability concerns
* Exact evolution of gain for each pass
* Faster and more consistent pulse buildup, especially during Q-switching
* All special cases handled analytically

This reduces numerical noise and improves physical accuracy when the intracavity field changes rapidly.
