# Feature coverage

Legend: **✓** available, **~** partial/limited, **✗** missing.

Modes is the native Rust + wgpu desktop app in `crates/app`.

| Feature | Status |
|---|---|
| Explicit surface `z = f(x, y)` | ✓ GPU heightfield |
| Explicit `x = f(y, z)` / `y = f(x, z)` | ~ treated as raymarched implicit |
| Implicit `f(x, y, z) = 0` | ✓ raymarch |
| Parametric surfaces `(x,y,z)(u,v)` | ✓ mesh pass, u/v ranges |
| 2D / 3D / ND graph modes | ✓ View menu; ND is a first-class mode |
| Simulation workbench | ✓ model library, featured experiments, solvers, canvas, plots, diagnostics |
| Custom ODE authoring | ✓ arbitrary-dimensional named states, parameters, expression derivatives |
| ODE solvers | ✓ RK4, Euler, RK45, velocity Verlet, symplectic Euler, leapfrog, implicit Euler, implicit midpoint |
| PDE models | ✓ 1D/2D/3D heat, 1D/2D wave, vortex advection, incompressible 2D flow, Poisson |
| FDTD electromagnetism | ✓ 1D Ez/Hy Maxwell solver |
| Multiphysics | ✓ coupled thermoelastic oscillator |
| FEM and modal analysis | ✓ 2D truss FEM, cantilever modes, 2D Poisson FEM |
| Monte Carlo | ✓ 2D Ising Metropolis updates |
| Comparison and sweeps | ✓ A/B snapshots, 1D sweeps, 2D maps, optimization, fitting, Monte Carlo |
| Stability analysis | ✓ equilibrium, Jacobian, eigenvalues, 2D classification |
| FFT / spectrum | ✓ radix-2 FFT and workbench spectrum plot |
| Numerical validation | ✓ timestep convergence and observed-order tools |
| Units | ✓ SI dimension and unit primitives |
| Experiment reports | ✓ JSON reports with model, solver and observables |
| CSV export | ✓ recorded time series |
| 3D simulation canvas | ✓ projected 3D view |
| Simulation workspace | ✓ replaces graph view; graph rendering paused |
| Hamiltonian / plasma / nuclear models | ✓ Duffing, plasma oscillation, decay chain |
| GPU compute | ✓ N-body kernel with CPU fallback and parity test |
| ND implicit variables `x y z w q r` | ✓ slice controls for hidden dimensions |
| ND shadow projection | ✓ min-over-w raymarch; 2D filled projection |
| 4D+ parametric surfaces `(x,y,z,w)(u,v)` | ✓ XW/YW/ZW rotation + perspective |
| ND parametric axis selection | ✓ any three of `x y z w q r` |
| Vector fields | ✓ 3D/2D arrows, density 2–12 |
| 3D points / tables | ✓ table editor → point cloud |
| 2D graphing | ✓ |
| 2D explicit / implicit curves | ✓ |
| 2D parametric `(x(t),y(t))` | ✓ with t range |
| 2D polar `r = f(t)` | ✓ with t range |
| 2D inequality shading | ✓ explicit + implicit regions |
| 2D points from tables | ✓ |
| Sliders / parameters | ✓ `a b c d k m n p` |
| Slider animation (play/pause) | ✓ ping-pong between bounds |
| Automatic parameter sliders | ✓ shown when an expression uses a parameter |
| Greek parameter aliases | ✓ `\sigma`, `\alpha`, … map to free sliders |
| Per-expression domain restrictions | ✓ `\{ … \}` on surfaces and 2D curves |
| Grid + subgrid | ✓ |
| Translucent XY plane | ✓ |
| Axes, cone arrowheads, axis labels | ✓ |
| Bounding cube, fixed-size zoom | ✓ |
| Perspective / orthographic | ✓ |
| Orbit inertia + axis-snapped flicks | ✓ |
| Pan (shift/middle drag), wheel zoom | ✓ |
| Right-drag disabled | ✓ |
| Settings UI | ✓ menu bar → fixed-size dialog |
| Render resolution / ray steps / field size | ✓ |
| Live diagnostics (adapter/backend/format/present) | ✓ |
| Screenshot / image export | ✓ File → Export PNG, Ctrl+E |
| JSON export / import | ✓ File menu |
| Notes | ✓ |
| Folders | ✓ nested |
| Undo / redo | ✓ |
| Virtual keypad | ✓ inserts into the focused expression |
| LaTeX-style input | ✓ raw source |
| Typeset expression preview | ~ superscripts, roots, π and upright functions |
| Statistical inference tools | ✓ normal/t/χ²/F + z/t/proportion/χ² tests |
| Auto-save / persistence | ✓ JSON file |
| Offline | ✓ |
| Native Vulkan presentation | ✓ |
| Surface error handling (lost/outdated/timeout) | ✓ explicit |
| Hardware adapter selection | ✓ prefers discrete; accepts other Vulkan GPUs |
| Benchmark (p50/p95/p99 frame intervals) | ✓ Tools → Diagnostics (CPU + GPU timestamps) |
| Built-in preset scene gallery | ✓ Tools → Preset library |
| Adaptive resolution | ✓ viewport downscale from GPU pass time |
| Transparency / blending for surfaces | ✓ per-expression opacity |
| Discontinuity-aware sampling | ~ fixed ray steps + restriction masks |

## Missing or limited

1. **In-formula editing** — expressions are typeset at rest and while editing,
   but the caret still operates in the raw source field rather than inside the
   rendered formula.
2. **Full multi-layer transparency** — transparent surfaces blend with the
   background, but inter-surface refraction / correct back-to-front compositing
   is not implemented.
3. **Curvature-driven tessellation** — parametric meshes use a fixed adaptive
   resolution (96² / 72² / 56² depending on surface count); frame-time adaptive
   resolution is applied at the viewport level.

## Notable implementation details

* Direct Vulkan surface/presentation with explicit hardware adapter selection,
  diagnostics and a per-machine `MODES_GPU` override.
* Menu bar with fixed-size settings (General/3D/2D), help, preset library,
  expression guide and diagnostics dialogs.
* PNG export of the graph area (`File → Export PNG…`, `Ctrl+E`, or
  `modes --screenshot <path>`), saved under
  `$XDG_DATA_HOME/modes-native/captures/`.
* Deterministic 2D mode drawn with egui shapes (no canvas/JS layer).
* Built-in benchmark with Vulkan timestamp queries for the scene and mesh passes.
