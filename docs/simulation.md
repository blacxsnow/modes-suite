# Simulation workbench

The simulation layer is a separate backend-independent crate (`sim`) used by
the native workbench. It does not depend on wgpu, egui or the graph renderer.

## Layers

```text
sim       state, models, solvers, recording, diagnostics, reproducible specs
app       workbench UI, controls, canvas and plots
gpu       optional future compute backends for large systems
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

The workbench is opened from **Tools → Simulation workbench…**.

- grouped model library
- parameter sliders and exact values
- initial-state editor
- solver and timestep controls
- run / pause / step / reset / speed
- live canvas, trails and fields
- time-series plot selection
- diagnostics: time, steps, step cost, energy drift, momentum and model-specific
  observables
- custom six-state ODE editor

## Models

| Category | Models |
|---|---|
| Classical mechanics | Projectile, mass–spring–damper, simple pendulum, coupled oscillators, double pendulum, three-body gravity |
| Celestial mechanics | Three-body figure-eight orbit |
| Waves | 1D string, 2D wave equation |
| Electromagnetism | Dipole field with a moving test charge |
| Control systems | PID mass–spring, PID pendulum |
| Thermodynamics | 2D heat equation |
| Fluid mechanics | Vortex dye advection |
| Statistical mechanics | 2D Lennard-Jones molecular dynamics |
| Quantum mechanics | 1D Schrödinger equation with a barrier |
| Optics | Thin-lens ray diagram |
| Relativity | Minkowski light cone and boosted observer |
| Solid mechanics | Euler–Bernoulli cantilever |
| Mathematical modelling | Custom ODE system |

## Testing

```bash
cargo test -p sim
cargo test -p modes-native
```

Analytic checks cover projectile range, harmonic energy, double-pendulum
energy, N-body conservation, wave energy, heat diffusion, quantum norm and
custom ODE integration.
