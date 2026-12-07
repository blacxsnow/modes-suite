# Third-party licenses

Modes is distributed under the MIT license (see `LICENSE`). It links against
the following open-source Rust crates, each used under its own license:

| Component | License | Use |
|---|---|---|
| `wgpu`, `wgpu-core`, `wgpu-hal`, `wgpu-types` | MIT OR Apache-2.0 | GPU device and presentation |
| `naga` | MIT OR Apache-2.0 | WGSL validation (dev-dependency) |
| `winit` | Apache-2.0 OR MIT | Window/event loop |
| `egui`, `egui-wgpu`, `egui-winit`, `epaint` | MIT OR Apache-2.0 | UI and text rendering |
| `epaint_default_fonts` | (MIT OR Apache-2.0) AND OFL-1.1 AND Ubuntu-font-1.0 | Bundled fonts |
| `glam` | MIT OR Apache-2.0 | Vector/matrix math |
| `bytemuck` | Zlib OR Apache-2.0 OR MIT | GPU data conversion |
| `png` | MIT OR Apache-2.0 | PNG export |
| `serde`, `serde_json` | MIT OR Apache-2.0 | State and scene JSON |
| `log`, `env_logger` | MIT OR Apache-2.0 | Logging |
| `pollster` | MIT OR Apache-2.0 | Async adapter/device setup |
| `rust-latex-parser` | MIT | Typeset expression preview |

The standard MIT and Apache-2.0 texts, plus the bundled font licenses, are
included in the [`licenses/`](licenses/) directory. Complete per-crate notices
remain with the respective projects and their source distributions.

## Bundled fonts

`egui`'s `default_fonts` feature bundles:

| Asset | License |
|---|---|
| Ubuntu-Light.ttf | Ubuntu Font Licence 1.0 |
| Hack-Regular.ttf | MIT |
| NotoEmoji-Regular.ttf | SIL Open Font License 1.1 |
| emoji-icon-font.ttf | MIT |
| egui-icons.ttf | MIT |

The font license files are distributed with the `epaint_default_fonts` crate.

## Project notice

Modes is an independent graphing application. It is not affiliated with,
endorsed by, or derived from any third-party graphing calculator product, and
contains no third-party calculator code or assets.
