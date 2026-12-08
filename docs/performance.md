# Performance

Measured with the built-in benchmark (`modes --benchmark`, 150 frames,
1400×1400-class graph viewport) on an NVIDIA RTX 3050 Laptop, Vulkan, Wayland
+ Mailbox. "GPU scene" is the raymarch/composite pass, "GPU mesh" the parametric
pass; both come from Vulkan timestamp queries.

| Scene | p50 | p95 | fps | CPU work | GPU scene | GPU mesh |
|---|---|---|---|---|---|---|
| default (surface + implicit + parametric + vectors) | 16.5 ms | 17.4 ms | 60.0 | 0.9 ms | 2.2 ms | 0.03 ms |
| 20 implicit expressions | 16.9 ms | 17.8 ms | 58.6 | 1.3 ms | — | — |
| 20 explicit heightfields, full res | 66.9 ms | 100.0 ms | 17.8 | — | 38.2 ms | 0.02 ms |
| 20 explicit heightfields, 0.5× viewport | 17.1 ms | 34.1 ms | 43.4 | — | 12.2 ms | 0.01 ms |
| 3 parametric surfaces | 16.5 ms | 17.3 ms | 60.0 | 0.9 ms | 0.5 ms | 0.04 ms |
| 10 2D curves | 17.6 ms | 18.9 ms | 56.3 | 2.0 ms | — | — |

Run it yourself:

```bash
./target/release/modes --benchmark
# or Tools → Diagnostics → Run benchmark
```

## Idle behaviour

When the window is unfocused and has received no input for 60 seconds, orbit
inertia is damped to rest over roughly a second and the event loop drops from
the monitor refresh rate to an idle cadence (5 fps by default). Focus or any
input restores the full rate immediately. Adaptive resolution is suspended at
the idle cadence, and the simulation workspace and benchmark/export paths keep
the active rate.

When the scene is static, the offscreen graph pass is skipped entirely and the
last texture is reused; only the UI is presented at the idle cadence.
Expressions that use `t` and playing animations continue to render.

```bash
MODES_IDLE_DELAY_MS=5000 MODES_IDLE_FPS=2 ./target/release/modes
```

## Bottlenecks found and fixes

1. **Explicit heightfields dominated the GPU** — every expression ran a 128-step
   raymarch per pixel. Before the fix, 20 heightfields took 57 ms of GPU time at
   full resolution. They now use a separate 48-step march (smooth heightfields
   don't need more) + bisection: 38 ms, and 12 ms at a 0.5× viewport.
2. **2D curve drawing was CPU-bound** — 2400 samples per curve and per-frame
   tessellation. Sample counts now follow the pixel width (max 1600) and the
   implicit grid is slightly coarser: 4.9 ms → 2.0 ms CPU for 10 curves
   (48.8 → 56.3 fps).
3. **Adaptive resolution re-allocated textures** on every scale change, causing
   ~100 ms stalls. The target texture is now allocated at full size once and the
   scene/mesh/vector passes render into a **scaled viewport**; the graph texture
   is displayed with matching UVs. Scale changes are now nearly free.
4. **Cold-start LOD convergence** — heavy scenes started at full resolution and
   took ~1 s to settle. The first measured GPU frame now jumps directly to the
   resolution that fits the budget (`sqrt(target/gpu)`), so the heavy frames are
   limited to the first 1–3 frames.
5. **Screen-recording quality loss** — the scaler previously was driven by overall
   frame time, so compositor/OBS capture overhead lowered the graph resolution.
   It now uses only the graph's GPU pass timestamps; full resolution can also be
   locked in Settings → 3D.
6. Parametric meshes and vector fields are negligible in the frame budget
   (≤0.05 ms GPU); their cost is in CPU tessellation when the scene or zoom
   domain changes.

## Remaining limits

* 20 simultaneous explicit/implicit surfaces exceed the 60 fps budget even at
  0.5× (≈12 ms GPU, plus pipeline overhead); the adaptive scaler settles them
  around 35–55 fps.
* Curvature-adaptive parametric tessellation and analytic heightfield
  intersections would be the next wins.
* Implicit raymarch step count is global, not per-expression adaptive.
* 4K presentation is still fragment-bound.
