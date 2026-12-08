# Changelog

## 1.0.0

- Native Rust + wgpu + egui 2D/3D/ND graphing application.
- Explicit heightfields, implicit raymarched surfaces, parametric meshes,
  vector fields, restrictions and per-expression opacity.
- 2D explicit/implicit curves, parametric and polar curves, inequality shading.
- Parameters with exact f64 values, min/max/step, animation and ping-pong.
- Live typeset expression previews.
- Preset library with complete 2D/3D scenes.
- Benchmark with CPU and GPU pass timestamps, diagnostics and PNG export.
- Scientific core: symplectic, leapfrog and implicit solvers; dense linear algebra,
  symmetric eigen, FFT with workbench spectrum view, stability analysis, units
  and convergence validation.
- Simulation workbench with ODE/PDE models, RK4/Euler/RK45 solvers, custom ODEs,
  live 2D/3D canvas, plots, diagnostics, A/B snapshots, sweeps and CSV export.
- Simulation workspace replaces the graph view and pauses graph rendering.
- GPU N-body compute kernel with CPU fallback and parity test.
- 2D incompressible flow, 1D FDTD Maxwell, 2D Schrödinger dynamics, truss FEM,
  cantilever modes and a Lorenz attractor.
- Harmonic oscillator, free rigid body, Foucault pendulum, bouncing ball,
  series RLC, infinite square well, potential flow past a cylinder, 2D Ising
  Monte Carlo, double-slit diffraction and a relativistic particle.
- 2D parameter maps, optimization, Monte Carlo uncertainty propagation and
  saved experiment specs.
- Named-state arbitrary-dimensional ODE systems, Hamiltonian Duffing oscillator,
  driven acoustic tube, plasma oscillation and radioactive decay chain.
- Schwarzschild geodesic orbits, Gaussian beam optics and JSON experiment reports.
- Reusable finite-difference grid/Poisson solver and 2D linear FEM, room modes,
  Lane–Emden polytrope, muscle–joint biomechanics and parameter fitting.
- 3D heat diffusion, layered seismic waves, acoustics Doppler shift and a
  coupled thermoelastic multiphysics model.
- ND graphing: `x y z w q r` spatial variables, slice controls,
  shadow projection, 4D parametric rotation/perspective and N-D visible axes.
- Arbitrary-dimensional named-state ODE authoring.
- Reproducible preset screenshots with `--preset`, `--domain`, `--view2d`,
  `--slice-w`, `--rot4`, `--axes3` and `--shadow`.
- Vulkan adapter selection with hardware/software policy and `MODES_GPU`
  override.
- Focus-aware idle loop: unfocused windows damp orbit inertia, skip static
  canvas re-rendering and drop to a low render cadence until focus or input
  returns.
