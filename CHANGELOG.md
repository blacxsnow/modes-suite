# Changelog

## 1.0.0

- Native Rust + wgpu + egui 3D/2D graphing application.
- Explicit heightfields, implicit raymarched surfaces, parametric meshes,
  vector fields, restrictions and per-expression opacity.
- 2D explicit/implicit curves, parametric and polar curves, inequality shading.
- Parameters with exact f64 values, min/max/step, animation and ping-pong.
- Live typeset expression previews.
- Preset library with complete 2D/3D scenes.
- Benchmark with CPU and GPU pass timestamps, diagnostics and PNG export.
- 4D/N-D projection: `x y z w q r` spatial variables, slice controls,
  shadow projection, 4D parametric rotation/perspective and N-D visible axes.
- Reproducible preset screenshots with `--preset`, `--domain`, `--view2d`,
  `--slice-w`, `--rot4`, `--axes3` and `--shadow`.
- Vulkan adapter selection with hardware/software policy and `MODES_GPU`
  override.
