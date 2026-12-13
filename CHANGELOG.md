# Changelog

## Unreleased

- Dense linear solves now return `Result` and reject singular, ill-conditioned,
  non-square and residual-failing systems instead of silently returning `b`.
- Adaptive RK45 separates absolute/relative tolerances, persists its suggested
  step across calls, reports rejected attempts and fails explicitly when the
  tolerance cannot be met.
- Implicit solvers report Newton convergence and linear-solve failures; an
  unconverged iterate is never accepted.
- FFT/IFFT validate empty, non-power-of-two and non-finite input, and return a
  structured error.
- The fluid projection uses SOR with a residual criterion, conservative
  divergence/gradient pairing and a diffusion timestep limit; 3D heat diffusion
  subcycles to the explicit stability limit. Tests now measure divergence,
  residuals and coarse/fine agreement.
- FEM Poisson assembly is sparse CSR with Jacobi-preconditioned CG, validated
  against a manufactured solution with an O(h²) convergence test.
- The parser requires closing delimiters, supports `sin^2(x)`, and the checked
  normaliser rejects unknown LaTeX commands and unclosed brace groups.
- The expression editor highlights matching brackets and marks unmatched or
  mismatched delimiters in red.
- Greek symbols such as `\sigma` are assigned to free parameter slots, shown
  with their symbol in the parameter panel; display/inline math delimiters are
  stripped before parsing.
- `Y(x) = …` and `Z(x,y) = …` are recognized as axis function definitions
  instead of being parsed as products.
- Removed the obsolete “Add a slider” prompt: sliders are automatic and the
  prompt asked for controls that were already on screen.
- Wall-clock simulation pacing now uses the actual accepted step, caps adaptive
  and model-limited steps to the accumulated budget, and keeps long runs in
  sync with real time.
- All integrators validate initial states, derivative evaluations, intermediate
  states and final states; invalid values are rejected without committing the
  step. Solver configurations are validated centrally.
- Parameter sweeps, optimization, fitting and Monte Carlo runs treat solver
  errors, non-finite values, early stops and the step limit as invalid results;
  failed evaluations are counted and reported instead of entering the result
  as plausible numbers.
- The fluid solver now uses a consistent staggered MAC layout for
  initialization, advection, diffusion, projection and no-slip ghosts. The
  post-projection wall clamp that reintroduced boundary divergence is gone;
  full-step tests assert the maximum divergence over every cell. Projection
  reports non-convergence instead of accepting a capped solve.
- Solver configurations are validated before CPU or GPU work, and the GPU
  N-body path rejects invalid timesteps, parameters and states. GPU readback is
  asynchronous with a blocking compatibility wrapper.
- CSR conjugate gradients reject nonsymmetric matrices before iteration;
  symmetry is checked structurally while SPD remains a documented caller
  precondition.
- FEM Poisson results are cached by mesh/source and expose solver failure via
  `converged`.

- The GPU N-body kernel batches all substeps into one submission and drops the
  unused uniform field.
- Idle pacing and GPU adapter/present-mode helpers moved out of `main.rs` into
  `platform.rs` with their tests.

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
