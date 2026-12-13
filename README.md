# Modes — native graphing and simulation workbench

A local, GPU-accelerated graphing calculator and numerical simulation workbench
with a clean, modern interface.
The math core, WGSL shaders and wgpu renderer are Rust; the window and UI use
winit + egui. Everything runs offline on the GPU through Vulkan.

![Modes preset gallery](docs/screenshot.png)

Bundled presets cover 2D curves, 3D surfaces and parametric meshes, implicit
surfaces, vector fields, polar curves, shaded inequalities, and a full ND
graphing catalog.

## ND graphing

The math core accepts six spatial dimensions — `x y z w q r` — and projects
them into the existing 3D and 2D views. ND graphing is a first-class mode
alongside **2D graph** and **3D graph** (View → ND graph):

- **Slices** hold hidden dimensions constant. In 3D, `w q r` get sliders; in
  2D, `z w q r` get sliders. The `w` slice can animate.
- **Shadow projection** renders the full 4D implicit solution set by minimizing
  `|F|` over the hidden `w` range, instead of taking a single slice.
- **4D parametric surfaces** rotate in the `xw`, `yw` and `zw` planes and project
  into 3D with perspective; colour encodes the fourth coordinate.
- **N-D parametric surfaces** can use any three of `x y z w q r` as visible axes.
- The **ND graphing** preset catalog contains 20 scenes: 4D/5D/6D slices,
  hypersphere shadows, hypercubes, duocylinders, 4D tori, Clifford tori,
  Klein bottles, cross-polytopes and 6D parametric surfaces. Presets restore
  their slice values, shadow mode, rotation and visible axes.

![ND graphing gallery](docs/nd-graphing.png)

## Simulation workbench

**Tools → Simulation workbench…** opens the numerical physics and modelling
environment. While it is open, the graph workspace is suspended; use
**Tools → Graph workspace…** to return. It runs on a separate `sim` crate with no GPU or UI dependency, so
the numerical core can be tested and reused independently of the renderer.

![Simulation workbench](docs/sim-lab-double-pendulum.png)

The workbench includes:

- a dropdown model library with featured experiments (marked `*`), editable
  parameters and initial conditions; switching models starts paused
- RK4, explicit Euler, adaptive RK45, velocity Verlet, symplectic Euler,
  leapfrog, implicit Euler and implicit midpoint solvers
- run, pause, single-step, reset and speed control
- a live 2D/3D canvas with trajectories, vectors, particles, fields and labels
- time-series plots, FFT spectrum view and diagnostics (energy drift, momentum,
  norm, divergence, step time)
- equilibrium, Jacobian and 2D stability classification
- convergence-order and timestep validation tools
- FFT spectrum analysis for recorded series
- SI dimension and unit primitives
- reproducible simulation specs, saved experiment files, JSON experiment reports
  and CSV time-series export
- A/B comparison snapshots, 1D parameter sweeps, 2D parameter maps, optimization,
  parameter fitting and Monte Carlo uncertainty propagation
- a custom arbitrary-dimensional ODE editor with named states, time `t` and parameters `a…p`

Model families currently included:

- **Classical mechanics** — projectile, harmonic oscillator, spring–mass–damper,
  pendulum, coupled oscillators, double pendulum, Foucault pendulum, bouncing
  ball, Hamiltonian Duffing oscillator, free rigid body, three-body gravity,
  512-particle GPU N-body
- **Waves** — 1D string, 2D wave field, driven acoustic tube, room modes
- **Electromagnetism** — charges, field vectors, test-charge motion, series RLC,
  1D FDTD Maxwell
- **Control** — PID mass–spring and PID pendulum
- **Thermodynamics** — 2D and 3D heat diffusion
- **Fluid mechanics** — potential flow past a cylinder, vortex advection and 2D
  incompressible Navier–Stokes
- **Statistical mechanics** — Lennard-Jones molecular dynamics and the 2D Ising model
- **Quantum mechanics** — infinite square well, 1D wave packet and 2D
  Schrödinger dynamics
- **Plasma physics** — cold electron plasma oscillation
- **Nuclear physics** — two-stage radioactive decay chain
- **Astrophysics** — Lane–Emden polytropic stellar structure
- **Biomechanics** — single-joint muscle stiffness/damping model
- **Geophysics** — layered seismic wave propagation
- **Multiphysics** — coupled thermoelastic oscillator
- **Numerical PDEs** — reusable finite-difference grids, Poisson solver and
  linear triangular FEM
- **Optics** — thin-lens ray diagram, double-slit diffraction and Gaussian beam
- **Relativity** — Minkowski light cone, boosted observer, relativistic particle
  and Schwarzschild geodesic orbits
- **Solid mechanics** — Euler–Bernoulli cantilever, 2D truss FEM, cantilever modes
- **Mathematical modelling** — Lorenz attractor, arbitrary-dimensional named-state
  ODE systems, six-state quick editor

Command-line entry points:

```bash
modes --simulation
modes --sim-model mechanics.double_pendulum --sim-run
modes --sim-model thermo.heat2d --sim-run
modes --sim-model fluids.navier_stokes --sim-run
modes --sim-model chaos.lorenz --sim-3d --sim-run
modes --sim-preset "Large N-body cloud" --sim-run
```

### Lab screenshots

Captured from the running workbench across several model families.

| | |
|---|---|
| ![Incompressible flow](docs/sim-lab-navier-stokes.png) | ![2D Ising model](docs/sim-lab-ising.png) |
| ![Large N-body cloud](docs/sim-lab-nbody-2d.png) | ![Heat diffusion](docs/sim-lab-heat-field.png) |

## Quick start

**Prebuilt release:** unpack `modes-<version>-linux-x86_64.tar.gz` and run
`./install.sh` (or execute `./modes` directly).

**From source:** Requirements: Rust 1.87+, a Vulkan-capable GPU with a working
driver, and a Wayland or X11 session.

```bash
cargo build --release -p modes-native
./run-native.sh

# optional: add a desktop entry + icon (user-local)
./install-desktop.sh
```

`run-native.sh` does not force a GPU driver. The app enumerates every usable
Vulkan adapter (NVIDIA, AMD, Intel, or virtual), prefers a discrete GPU, and
falls back to other hardware. Use `MODES_GPU=<name fragment>` to select one
adapter on a multi-GPU machine. Software rendering is intentionally refused by
default; set `MODES_ALLOW_SOFTWARE=1` only for diagnostics or CI.

Useful overrides:

```bash
MODES_BACKEND=x11 ./run-native.sh              # force XWayland
MODES_PRESENT_MODE=mailbox ./run-native.sh     # mailbox | immediate | fifo
MODES_FIXED_SCALE=1.0 ./run-native.sh          # pin render scale
MODES_NO_TS=1 ./run-native.sh                  # disable GPU timestamps
MODES_GPU=amd ./run-native.sh                  # choose Vulkan adapter by name
MODES_ALLOW_SOFTWARE=1 ./run-native.sh         # diagnostics only
modes --benchmark                              # 150-frame benchmark, prints and exits
modes --preset gyroid                          # open a bundled preset by id
modes --preset rose-5 --view2d -1.5,1.5,-1.2,1.2  # override the 2D view
modes --preset gyroid --domain 4.0             # override the 3D cube domain
modes --preset hypersphere --slice-w 0.6       # set the 4D w slice
modes --preset hypersphere --shadow            # project the full 4D solution set
modes --preset 4d-torus --rot4 35,60,20        # 4D rotation in degrees
modes --preset 6d-surface --axes3 0,3,4        # visible axes x, w, q
modes --screenshot graph.png                   # export the graph area and exit
```

## Features

- Explicit surfaces `z = f(x, y)` from a cached GPU heightfield.
- Implicit surfaces `f(x, y, z) = 0` raymarched on the GPU.
- Parametric surfaces `(x, y, z) = (f(u, v), g(u, v), h(u, v))` with u/v ranges.
- ND slices: equations may use `x y z w q r`; hidden dimensions are exposed
  as sliders, with `w` animation in 3D and 2D.
- ND shadow projection (`min |F|` over the hidden range).
- 4D parametric surfaces `(x,y,z,w)(u,v)` with XW/YW/ZW rotation, perspective
  projection and `w` colour encoding.
- ND parametric surfaces with selectable visible axes.
- Vector fields `field = (Fx, Fy, Fz)` with configurable arrow density and scale.
- Restrictions `z = \sin(x)\cos(y)\{-2 < x < 2\}` on surfaces and 2D curves.
- Per-expression colour, opacity and visibility.
- 2D mode: explicit/implicit curves, parametric `(x(t), y(t))`, polar `r = f(t)`,
  shaded inequalities (`y < x^2`, `x^2 + y^2 < 9`) and projections of 3D
  expressions.
- Tables of x/y/z rows plotted as 3D/2D points; notes and nested folders.
- Parameters `a b c d k m n p` with min/max/step, sliders and play/pause.
  Animation ping-pongs between the bounds; dragging a slider pauses it. The
  value box accepts exact decimals (no step rounding); typing a value outside
  the slider range widens the range instead of clamping it.
- Greek symbols (`\sigma`, `\alpha`, …) automatically use a free parameter slot
  and are labelled with their symbol in the parameter panel.
- Undo/redo, JSON import/export, autosave and PNG export.
- 2D / 3D / ND graph modes in the View menu.
- Simulation workbench with ODE/PDE models, solver controls, plots and diagnostics.
- 20 expressions, keyboard navigation, virtual keypad and an in-app expression
  guide (Tools → Expression guide…).
- **Preset library** (Tools → Preset library…) with complete 2D/3D/ND scenes:
  surfaces, implicit forms, parametric meshes, fields, restrictions, opacity,
  animated sliders, polar curves and inequalities. Cards can be opened as full
  scenes or added to the current list.
- Bounding cube, grid, axes, perspective/orthographic projection, orbit/pan/zoom
  with inertia and a fixed-size cube when zooming.
- Statistics/inference dialog (normal/t/χ²/F distributions and common tests).
- Built-in benchmark: p50/p95/p99 frame times, CPU work and GPU scene/mesh pass
  timestamps (Tools → Diagnostics).
- Adaptive render scale driven only by the graph's GPU pass, so screen
  recording does not lower graph quality; it can also be locked at full
  resolution in Settings → 3D.
- Local state in `$XDG_CONFIG_HOME/modes-native/state.json`; captures in
  `$XDG_DATA_HOME/modes-native/captures/`.

## Expression examples

```text
z = sin(x)cos(y)                       explicit surface
x^2 + y^2 + z^2 = 4                    implicit sphere
z = x^2 - y^2                          saddle
(x,y,z) = (sin(u)cos(v), cos(u), sin(u)sin(v))   parametric sphere
field = (-y, x, 0)                     rotation field
a = 2                                  parameter + slider
z = a sin(x)cos(y)                     surface using a parameter
z = sin(x)cos(y)\{-2 < x < 2\}         restricted surface

x^2 + y^2 + z^2 + w^2 = 1            4D hypersphere slices
abs(x)+abs(y)+abs(z)+abs(w) = 1       4D cross-polytope slices
(x,y,z,w) = (cos(u), sin(u), cos(v), sin(v))   4D torus, rotated
x^2+y^2+z^2+w^2+q^2+r^2 = 1          6D hypersphere slices
(x,y,z,w,q,r) = (cos(u),sin(u),cos(v),sin(v),sin(u+v),cos(u-v))  6D surface

y = sin(x)                             explicit 2D curve
x = y^2 - 2                            2D curve, x as a function of y
x^2 + y^2 = 4                          2D implicit curve
(cos(t), sin(t))                       2D parametric circle
r = 1 + cos(t)                         2D polar cardioid
y < x^2 - 2                            shaded inequality
x^2 + y^2 < 9                          shaded disc
```

Input accepts LaTeX-style commands (`\sin`, `\cos`, `\pi`, `\frac`, …), `^` for
powers and implicit multiplication (`2x`, `sin(x)cos(y)`). The expression guide
lists every supported form with one-click **Insert**.

## Controls

| Action | Input |
|---|---|
| Orbit | left-drag |
| Pan | Shift+left-drag or middle-drag |
| Zoom | scroll wheel / `+` `−` |
| Reset view | double-click or `⌂` |
| Next/previous expression | Tab / Shift+Tab, Enter / ↑ / ↓ |
| Newline inside an expression | Shift+Enter |
| Undo / redo | Ctrl+Z / Ctrl+Shift+Z |
| Export PNG | Ctrl+E |
| Export / import JSON | File menu |

## Performance

The renderer uses a cached heightfield, separate 48-step explicit and 128-step
implicit marches, a depth-correct parametric mesh pass, viewport-based adaptive
resolution and GPU timestamp queries. Profiling numbers and the bottlenecks found
so far are in [`docs/performance.md`](docs/performance.md). The default demo runs
at 60 fps; heavy 20-surface scenes settle around 35–55 fps. When the window is
unfocused and idle for a minute, orbit inertia settles, the graph pass stops
re-rendering a static scene, and only the UI refreshes at a low idle cadence
until focus or input returns.

## GPU / hardware acceleration

Modes renders through **Vulkan** using `wgpu`. The startup sequence enumerates
all Vulkan adapters, logs them with device type, driver and surface support, and
then selects the best usable adapter:

1. NVIDIA discrete GPU
2. other discrete GPU
3. integrated GPU
4. virtual GPU
5. other hardware

The chosen adapter must support the window surface. If a preferred adapter
cannot present, the next adapter is tried. CPU/llvmpipe/SwiftShader adapters are
rejected unless `MODES_ALLOW_SOFTWARE=1` is set. If no usable adapter exists,
the app exits with a diagnostic message listing the detected adapters and
suggesting `MODES_GPU` or a Vulkan driver installation.

The graph uses Vulkan hardware for heightfield compute, raymarching, mesh and
vector passes; there is no CPU fallback. GPU timestamps are optional and are
disabled automatically on adapters that do not expose the feature.

## Release packaging

```bash
./package-release.sh
```

This builds the release binary and creates
`dist/modes-<version>-linux-x86_64.tar.gz` plus a SHA-256 checksum. The archive
contains the binary, license files, README, icon, desktop-entry template and an
`install.sh` that installs under `$HOME/.local` (or `PREFIX=/usr/local`).

## Architecture

```text
crates/math/    lexer/parser, SSA IR, f64 CPU evaluator, 2D compilation
crates/shader/  IR → WGSL: heightfield compute, scene raymarch, blit
crates/gpu/     wgpu device, pipelines, passes, camera, vector/mesh geometry
crates/app/     winit + egui application (`modes` binary)
```

How it works:

1. Input is normalised and parsed into an AST, then compiled to a flat SSA
   program.
2. Explicit surfaces are evaluated by a WGSL compute pass into a cached
   heightfield; the mesh is only regenerated when the expression, parameters,
   domain or quality changes.
3. The scene shader raymarches implicit surfaces, raycasts the heightfield,
   composites parametric meshes with depth-correct distances, and draws the
   grid, axes, cube and labels in one full-screen pass.
4. The graph is rendered into an `Rgba8Unorm` target which egui composites under
   the sidebar; the swapchain is only touched by the UI pass.

More detail: [`docs/native.md`](docs/native.md) and [`docs/simulation.md`](docs/simulation.md). Feature coverage is listed in
[`docs/feature-matrix.md`](docs/feature-matrix.md).

## Credits and license

- Application and math/shader/GPU implementation: **blacxsnow** (see
  [`AUTHORS`](AUTHORS)).
- License: **MIT** — see [`LICENSE`](LICENSE).
- Third-party Rust crates and bundled fonts: see
  [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and the standard texts
  in [`licenses/`](licenses/).
- Release history: [`CHANGELOG.md`](CHANGELOG.md).

This is an independent project. No third-party graphing-calculator code or
assets are included.
