# Simulation workbench

The simulation layer is a separate backend-independent crate (`sim`) used by
the native workbench. It does not depend on wgpu, egui or the graph renderer.

## Layers

```text
sim       state, models, solvers, recording, diagnostics, units, validation
num       dense/sparse linear algebra, symmetric eigen, FFT, root finding
sim-gpu   optional GPU compute kernels (large N-body)
app       workbench UI, controls, canvas and plots
gpu       graph renderer
math      existing expression engine, reused by the custom ODE builder
```

## Core types

- `Model` — state dimension, initial state, derivative, observables and render
  primitives.
- `SolverConfig` — RK4, explicit Euler or adaptive RK45, with fixed/adaptive
  step limits.
- `Recorder` — ring buffers for time series, momentum, energy and state
  snapshots.
- `SimulationSpec` — serializable model id, parameters, initial state, solver
  settings and seed.
- `Frame` — points, lines, arrows, circles, labels and 2D fields for the canvas.

## Featured experiments

The workbench ships with curated starting points: double pendulum chaos,
figure-eight three-body, quantum tunnelling, heat diffusion, PID pendulum,
Lennard-Jones gas and dipole field.

## Workbench

The workbench is opened from **Tools → Simulation workbench…**. While it is
active the graph workspace is suspended; **Tools → Graph workspace…** returns.
Switching models always starts the new model paused.

- grouped model library
- parameter sliders and exact values
- initial-state editor
- solver and timestep controls
- run / pause / step / reset / speed
- live canvas, trails and fields
- time-series plot selection
- diagnostics: time, steps, step cost, energy drift, momentum and model-specific
  observables
- equilibrium/Jacobian/eigenvalue stability analysis for 2D systems
- timestep convergence studies and observed-order estimation
- A/B comparison snapshots
- 1D parameter sweeps, 2D parameter maps, optimization, parameter fitting and
  Monte Carlo uncertainty propagation
- saved experiment specs and JSON reports
- CSV export
- 2D or 3D projected canvas
- custom arbitrary-dimensional named-state ODE editor
- GPU compute for the 512-particle N-body cloud, with CPU fallback and a
  GPU/CPU parity test

## Models

| Category | Models |
|---|---|
| Classical mechanics | Projectile, mass–spring–damper, simple pendulum, coupled oscillators, double pendulum, three-body gravity, 512-particle GPU N-body |
| Celestial mechanics | Three-body figure-eight orbit |
| Waves | 1D string, 2D wave equation, driven acoustic tube, room modes |
| Electromagnetism | Dipole field with a moving test charge, series RLC, 1D FDTD Maxwell |
| Control systems | PID mass–spring, PID pendulum |
| Thermodynamics | 2D and 3D heat equation |
| Fluid mechanics | Potential flow past a cylinder, vortex dye advection, 2D incompressible Navier–Stokes |
| Statistical mechanics | 2D Lennard-Jones molecular dynamics, 2D Ising Monte Carlo |
| Quantum mechanics | Infinite square well, 1D wave packet, 2D Schrödinger dynamics |
| Optics | Thin-lens ray diagram, double-slit diffraction, Gaussian beam |
| Relativity | Minkowski light cone, boosted observer, relativistic particle, Schwarzschild geodesic |
| Plasma physics | Cold electron plasma oscillation |
| Astrophysics | Lane–Emden polytropic stellar structure |
| Biomechanics | Single-joint muscle stiffness/damping model |
| Geophysics | Layered seismic wave propagation |
| Multiphysics | Coupled thermoelastic oscillator |
| Nuclear physics | Two-stage radioactive decay chain |
| Solid mechanics | Euler–Bernoulli cantilever, 2D truss FEM, cantilever modes |
| Mathematical modelling | Lorenz attractor, arbitrary-dimensional named-state ODE system, six-state quick editor, 2D Poisson solver and FEM Poisson |
| Plasma physics | Cold electron plasma oscillation |
| Astrophysics | Lane–Emden polytropic stellar structure |
| Biomechanics | Single-joint muscle stiffness/damping model |
| Geophysics | Layered seismic wave propagation |
| Multiphysics | Coupled thermoelastic oscillator |
| Nuclear physics | Two-stage radioactive decay chain |

## GPU compute

The large N-body model uses `sim-gpu` when the native Vulkan device is
available. The kernel advances `[x, y, vx, vy]` particles with a semi-implicit
step and copies the state back once per rendered frame. If the device is not
available, the same model falls back to its CPU implementation.

`sim-gpu` has a CPU/GPU parity test for one step.

## Testing

```bash
cargo test -p sim
cargo test -p modes-native
```

Analytic checks cover projectile range, harmonic energy, double-pendulum
energy, N-body conservation, wave energy, heat diffusion, quantum norm and
custom ODE integration.
