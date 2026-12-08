# Native app: architecture and platform notes

Modes is a native Linux application built with Rust, winit, wgpu (Vulkan) and
egui. The math, shader-generation and GPU layers are platform-independent
crates; `crates/app` owns the window, UI and input.

## Crates

| Crate | Responsibility |
|---|---|
| `math` | LaTeX normaliser, Pratt parser, AST, SSA-style `Program`, f64 CPU evaluator, 2D/parametric/inequality compilation |
| `shader` | WGSL generation: heightfield compute, scene raymarch, blit |
| `gpu` | wgpu device/queue/surface, pipelines, buffers, bind groups, camera, interaction, mesh/vector geometry, capture |
| `num` | dense linear algebra, symmetric eigen, radix-2 FFT, root finding |
| `sim` | backend-independent simulation state, models, solvers, recording, diagnostics and specs |
| `sim-gpu` | optional GPU compute kernels for large particle systems |
| `app` | Native winit + egui front-end, persistence, benchmark, PNG export |

## Application layout

```
crates/app (binary `modes`)
├── main.rs       winit application handler, Vulkan instance/adapter/device,
│                 surface acquisition/presentation, input routing, frame loop,
│                 adaptive resolution, benchmark
├── state.rs      persisted expressions/params/settings, compile + GPU mapping
├── ui.rs         menu bar, expression list, parameters, keypad, dialogs
├── graph2d.rs    2D grid/curves, parametric/polar curves, inequalities, vectors
├── mathview.rs   live typeset expression previews
├── presets.rs    bundled preset catalog and library dialog
├── guide.rs      built-in expression guide (Tools → Expression guide…)
├── inference.rs  statistics/inference dialog
└── stats.rs      distributions and hypothesis tests
```

The graph is rendered into an `Rgba8Unorm` texture owned by `gpu::Renderer`;
`egui-wgpu` registers that texture with egui and composites it under the
sidebar. The swapchain is only touched by the egui pass, so the graph never
depends on the UI toolkit and the UI never depends on graph internals.

## GPU initialisation

1. `wgpu::Instance` is created with `Backends::VULKAN`.
2. The window surface is created first, then `enumerate_adapters(VULKAN)` lists
   every adapter with its device type, driver and surface support.
3. Adapters reporting `DeviceType::Cpu` or names containing `llvmpipe`,
   `swiftshader` or `softpipe` are rejected unless
   `MODES_ALLOW_SOFTWARE=1` is explicitly set for diagnostics.
4. Remaining adapters are filtered by `MODES_GPU` (case-insensitive name
   fragment) when set, then ranked: NVIDIA discrete → other discrete →
   integrated → virtual → other hardware.
5. The first adapter that supports the window surface and accepts a device
   request is used. If the preferred adapter cannot present or initialize, the
   next candidate is tried instead of failing immediately.
6. If none succeed, startup exits with an error listing the detected adapters,
   the active filter and the last device error. There is no silent software
   fallback.
7. `adapter.limits()` is requested rather than a fixed set of limits, so older
   Vulkan GPUs are usable. `TIMESTAMP_QUERY` is requested only when the adapter
   advertises it and `MODES_NO_TS` is not set.

## Surface, format and presentation

* Format preference: `Bgra8Unorm`/`Rgba8Unorm` from the surface capabilities.
* Presentation prefers **Mailbox** when the surface offers it, then **Fifo**.
  The event loop is paced to the monitor refresh rate (16.7 ms at 60 Hz) with
  `ControlFlow::WaitUntil` plus an in-frame sleep, so Mailbox stays at a steady
  60 fps with low CPU instead of running at 170+ fps.
* When the window is unfocused and receives no input for 60 s, any orbit inertia
  is damped to rest and the loop drops to an idle cadence (5 fps by default).
  Focus or any input restores the monitor cadence immediately.
  `MODES_IDLE_DELAY_MS` and `MODES_IDLE_FPS` override the delay and idle rate
  for diagnostics. A static scene skips the offscreen graph pass and reuses the
  last texture; time-dependent expressions and playing animations keep
  rendering.
* Measured on the development machine (NVIDIA RTX 3050, Vulkan):
  Wayland advertises `[Mailbox, Fifo, Immediate]` and gives a stable 60 fps;
  Wayland + Fifo is locked to 30 fps; XWayland advertises `[Fifo, Immediate]`.
* `MODES_PRESENT_MODE` selects `mailbox`, `immediate`, `fifo` or `fifo-relaxed`
  when the surface supports it. `MODES_BACKEND=x11` forces XWayland; Wayland is
  the default when `WAYLAND_DISPLAY` is set.
* `CurrentSurfaceTexture::{Timeout, Occluded}` skip the frame;
  `Outdated`/`Lost` reconfigure the surface; `Validation` is logged as an error.
* Resize reconfigures the surface and invalidates the offscreen target.

The selected adapter, backend, device type, driver, surface format, present
mode, surface size, scale factor, render target size and frame time are logged at
startup and shown live under **Tools → Diagnostics**.

## Render passes

* **Explicit heightfields** — `heightfield_shader` evaluates one compute entry
  point per explicit-z expression into a storage buffer. The mesh is regenerated
  only when the expression, parameters, domain or quality change.
* **Scene pass** — the generated scene shader ray-marches implicit surfaces,
  raycasts the cached heightfield, composites parametric meshes, and draws the
  z=0 grid + translucent plane, cube wireframe, axes, cone arrowheads and SDF
  axis labels. Camera and grid math are in WGSL.
* **Restrictions** — `z=\sin(x)\cos(y)\{-2<x<2\}`. `math::split_restriction`
  removes the trailing `\{ … \}` and `math::compile_condition` parses top-level
  AND clauses and chained comparisons (`-2<x<2` becomes two comparisons).
  `scene_shader` emits one predicate per expression and skips a ray hit when the
  point fails it. 2D curves apply the same predicate per sample / cell.
* **Parametric surfaces** — `(x,y,z) = (f(u,v), g(u,v), h(u,v))` (u/v map to the
  parser's x/y). `Renderer::set_parametric` tessellates each surface on the CPU
  (96²/72²/56² depending on count), builds positions + normals + colours and
  renders them in a dedicated depth-tested pass into a colour texture and a
  per-pixel ray-distance texture (`R32Float`). The scene shader samples both and
  keeps the mesh when its distance is in front of the raymarched scene, giving
  correct occlusion and alpha blending.
* **Vector fields** — `field = (Fx, Fy, Fz)`. Arrows are sampled across the
  current cube domain on a density³ grid (2–12 per axis), rebuilt whenever the
  expression or zoom domain changes, and drawn with a line pipeline. 2D mode
  draws the same field as screen-space arrows. Parametric surfaces are projected
  as their (x,y) wireframe in 2D.
* **Parameter ranges and animation** — saved/imported ranges are sanitized so
  a degenerate `min == max` slider cannot lock. Animation bounces between the
  bounds and pauses when the slider is dragged or edited. Parameter values are
  stored as f64; the slider rail uses `step`, while the exact value box accepts
  arbitrary decimals and widens the range when a typed value falls outside it.
* **Opacity** — `alpha` is stored in `flags[i].w` and mixed into the surface
  colour; mesh alpha is premultiplied into the mesh colour texture; vector
  arrows blend per vertex. Dragging the opacity value updates uniforms only.
* **Expression previews** — `mathview.rs` parses the raw source with
  `rust-latex-parser` and typesets it with raised superscripts, subscripts,
  roots, fractions, π and upright function names. Clicking a row switches to
  the raw editor; the preview stays live underneath while typing.
* **Adaptive resolution** — driven by the graph's own GPU pass timestamps (not
  present/compositor time, so screen-recording overhead such as OBS does not
  lower graph quality). `Renderer::set_target_scale` shrinks the viewport down to
  0.5× when the pass exceeds ~12 ms and recovers below ~6 ms. Settings → 3D has
  **Adaptive resolution** and **Lock render resolution**.
* **Timestamps** — Vulkan query sets measure the mesh and scene passes; the
  readback is busy-guarded. `MODES_NO_TS=1` disables the feature.

## Simulation workbench

`sim` owns all numerical state and has no renderer dependency. The native
workbench (`app/src/simulation.rs`) drives it and draws its `Frame` primitives
with egui. Models currently span classical mechanics, waves, electromagnetism,
control, thermodynamics, fluids, statistical mechanics, quantum mechanics,
optics, relativity and solid mechanics; an arbitrary-dimensional custom ODE
model uses a named-variable expression compiler. See [`simulation.md`](simulation.md).

## ND graphing

* **Variables** — spatial dimensions are `x, y, z, w, q, r`; `t` remains the
  curve parameter. `Program` tracks all spatial uses plus time, and the Rust
  evaluator takes a full `Vars` point while keeping the old `x,y,z,t` wrapper.
* **Slices** — in 3D, `x,y,z` are visible and `w,q,r` are uniforms
  (`u.slice`); in 2D, `x,y` are visible and `z,w,q,r` are held from settings.
  Slice changes mark the heightfield dirty; slice animation updates `w` and the
  scene uniform without recompiling shaders.
* **Shadow projection** — expressions marked `shadow` generate a
  min-over-`w` wrapper in WGSL (`e{i}_shadow`) and raymarch
  `min_w |F(x,y,z,w)| - ε = 0`. 2D shadow regions use a coarse sample plus a
  ternary refinement along `w`.
* **4D parametric projection** — `compile_parametric` accepts 3–6 components.
  `w` is rotated in the XW/YW/ZW planes and perspective-projected to 3D;
  colour is interpolated by `w`. For 5D/6D surfaces, `axes3` selects which
  three coordinates become visible and the highest hidden coordinate drives the
  colour.
* **Presets/CLI** — the preset library has an *ND graphing* category with 20 scenes.
  `--slice-w`, `--slice-z`, `--rot4`, `--axes3` and `--shadow` make the
  projection scenes reproducible for screenshots.

## Using the app

```bash
cargo build --release -p modes-native
./run-native.sh          # launches the app; GPU selection is automatic
# or
MODES_PRESENT_MODE=mailbox ./run-native.sh
```

Controls in the graph area:

* left drag — orbit (flick inertia; mostly-horizontal/vertical swipes are
  axis-snapped)
* shift + left drag, or middle drag — pan
* wheel — zoom (fixed-size cube, domain changes)
* double click — reset view
* right drag — intentionally ignored

Expression list shortcuts: Tab / Shift+Tab and Enter / ↑ / ↓ move between
fields; Shift+Enter inserts a newline; Ctrl+Z / Ctrl+Shift+Z undo/redo; Ctrl+E
exports PNG. The **Tools → Expression guide…** lists supported syntax with
one-click Insert; **Tools → Preset library…** opens complete 2D/3D scenes and
can also append their expressions to the current list.

Presets are bundled static data covering explicit/implicit surfaces,
parametric meshes, vector fields, restrictions/opacity, animated parameters,
2D curves, polar forms and inequalities. The catalog is validated by tests with
the same compiler the app uses.

State is saved to `$XDG_CONFIG_HOME/modes-native/state.json` (debounced, also on
exit): expressions, colours, opacity, visibility, parameter values, settings and
zoom.

## Tests and diagnostics

| Command | Covers |
|---|---|
| `cargo test -p math` | normaliser, parser, SSA/eval, 2D/parametric/inequality compilation |
| `cargo test -p shader` | generated WGSL validates through naga |
| `cargo test -p gpu --test native_render` | native Vulkan pixel tests: heightfield, explicit/implicit surfaces, parametric mesh, vectors, restrictions/alpha, colour updates, zoom-domain rebuild |
| `cargo test -p modes-native` | state/serialization/classification, guide and preset catalog validation |
| `cargo build --release -p modes-native` | native app |
| `modes --benchmark` | p50/p95/p99 frame intervals, CPU work, GPU scene/mesh timestamps |

The GPU tests skip cleanly when no hardware Vulkan adapter is available.

## Current status and limits

Implemented: Vulkan adapter selection/diagnostics, native surface + presentation
(Wayland/X11, Mailbox/Fifo, 60 Hz pacing), shared math/shader/GPU layers,
explicit heightfields, implicit raymarching, parametric surfaces, vector fields,
restrictions, per-expression opacity, grid/axes/cube/plane/labels, camera
orbit/pan/zoom with inertia, parameters without recompilation, resolution and
ray-step controls, 20 expressions, tables → 3D/2D points, notes, nested folders,
undo/redo, keyboard field navigation, auto-growing expression fields, virtual
keypad, slider animation, inference dialog, JSON import/export, PNG export,
2D mode (explicit/implicit/parametric/polar/inequalities), expression guide,
live typeset previews, preset scene library,
persistence, frame diagnostics, and a first-class ND graph mode with slices,
shadow projection, 4D+ parametric projection and N-D visible axes.

Limits:

* Expressions are typeset for display; editing still uses the raw LaTeX-style
  source field. Full in-formula caret editing is not implemented yet.
* Parametric tessellation is fixed per surface count (no curvature adaptivity).
* Multi-surface transparency blends with the background but is not correctly
  composited back-to-front between surfaces.
* 20 simultaneous explicit/implicit surfaces exceed the 60 fps budget and rely on
  adaptive scaling (≈35–55 fps).
