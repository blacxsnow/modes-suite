//! Built-in expression guide (Tools → Expression guide…).
//!
//! Every example is static text; the tests below make sure each one parses with
//! the same engine the app uses, so the guide never documents unsupported
//! syntax.

use crate::state::{Mode, State, PALETTE};
use crate::ui::UiActions;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Surface,
    Parametric,
    Vector,
    ParamValue,
    Curve2D,
    Parametric2D,
    Polar2D,
    Inequality,
}

pub struct Example {
    pub source: &'static str,
    pub note: &'static str,
    /// Only read by the example-parsing tests.
    #[allow(dead_code)]
    pub kind: Kind,
    pub mode: Mode,
}

pub struct Section {
    pub title: &'static str,
    pub blurb: &'static str,
    pub examples: &'static [Example],
}

const S3D: Mode = Mode::Three;
const S2D: Mode = Mode::Two;
const SND: Mode = Mode::N;

pub const SECTIONS: &[Section] = &[
    Section {
        title: "3D surfaces",
        blurb: "Explicit heightfields z = f(x,y) and implicit surfaces f(x,y,z) = 0.",
        examples: &[
            Example {
                source: "z = sin(x)cos(y)",
                note: "Explicit surface; computed as a GPU heightfield.",
                kind: Kind::Surface,
                mode: S3D,
            },
            Example {
                source: "x^2 + y^2 + z^2 = 4",
                note: "Implicit surface, ray-marched on the GPU.",
                kind: Kind::Surface,
                mode: S3D,
            },
            Example {
                source: "z = x^2 - y^2",
                note: "Saddle surface.",
                kind: Kind::Surface,
                mode: S3D,
            },
        ],
    },
    Section {
        title: "Restrictions and opacity",
        blurb: "Append \\{ condition \\} to clip a surface. The small box next to each expression sets its opacity (0 = transparent, 1 = opaque).",
        examples: &[
            Example {
                source: "z = sin(x)cos(y)\\{-2 < x < 2\\}",
                note: "Only draw the part where -2 < x < 2.",
                kind: Kind::Surface,
                mode: S3D,
            },
            Example {
                source: "x^2 + y^2 + z^2 = 4\\{z > 0\\}",
                note: "Half sphere; conditions may use x, y and z.",
                kind: Kind::Surface,
                mode: S3D,
            },
        ],
    },
    Section {
        title: "Parametric surfaces",
        blurb: "A 3-component tuple in u and v. The u/v ranges are edited under the row (default 0…2π).",
        examples: &[
            Example {
                source: "(x,y,z) = (sin(u)cos(v), cos(u), sin(u)sin(v))",
                note: "Unit sphere.",
                kind: Kind::Parametric,
                mode: S3D,
            },
            Example {
                source: "(x,y,z) = (u cos(v), u sin(v), v)",
                note: "Helicoid; try u ∈ [0, 2] and v ∈ [0, 6].",
                kind: Kind::Parametric,
                mode: S3D,
            },
        ],
    },
    Section {
        title: "ND graphing",
        blurb: "Use x, y, z, w, q, r as spatial dimensions. In 3D, w/q/r are held at the ND dimensions in the sidebar; in 2D, z/w/q/r are sliced. 4D+ parametric surfaces can project with rotation or visible-axis selection.",
        examples: &[
            Example {
                source: "x^2 + y^2 + z^2 + w^2 = 1",
                note: "Hypersphere slice; animate w in ND dimensions.",
                kind: Kind::Surface,
                mode: SND,
            },
            Example {
                source: "abs(x) + abs(y) + abs(z) + abs(w) = 1",
                note: "4D cross-polytope; slices are octahedra.",
                kind: Kind::Surface,
                mode: SND,
            },
            Example {
                source: "(x,y,z,w) = ((3+cos(v))cos(u), (3+cos(v))sin(u), sin(v)cos(u), sin(v)sin(u))",
                note: "4D torus; use the 4D rotation sliders.",
                kind: Kind::Parametric,
                mode: SND,
            },
            Example {
                source: "x^2 + y^2 + z^2 + w^2 + q^2 + r^2 = 1",
                note: "6D hypersphere; w, q and r get slice sliders.",
                kind: Kind::Surface,
                mode: SND,
            },
            Example {
                source: "(x,y,z,w,q,r) = (cos(u), sin(u), cos(v), sin(v), sin(u+v), cos(u-v))",
                note: "6D parametric surface; choose visible axes in ND dimensions.",
                kind: Kind::Parametric,
                mode: SND,
            },
        ],
    },
    Section {
        title: "Vector fields",
        blurb: "field = (Fx, Fy, Fz). Density (2…12 per axis) and arrow scale are edited under the row.",
        examples: &[
            Example {
                source: "field = (-y, x, 0)",
                note: "Rotation around the z axis.",
                kind: Kind::Vector,
                mode: S3D,
            },
            Example {
                source: "field = (0, 0, sin(x)cos(y))",
                note: "Vertical field following a wave.",
                kind: Kind::Vector,
                mode: S3D,
            },
        ],
    },
    Section {
        title: "Parameters and sliders",
        blurb: "a b c d k m n p are slider parameters. Define one with a = 2 or use it directly.",
        examples: &[
            Example {
                source: "a = 2",
                note: "Defines the slider value.",
                kind: Kind::ParamValue,
                mode: S3D,
            },
            Example {
                source: "z = a sin(x)cos(y)",
                note: "Uses a; a slider appears in Parameters.",
                kind: Kind::Surface,
                mode: S3D,
            },
        ],
    },
    Section {
        title: "2D functions",
        blurb: "Switch with View → 2D graph. Explicit, implicit and polar curves are supported.",
        examples: &[
            Example {
                source: "y = sin(x)",
                note: "Explicit y = f(x).",
                kind: Kind::Curve2D,
                mode: S2D,
            },
            Example {
                source: "x = y^2 - 2",
                note: "Explicit x = g(y).",
                kind: Kind::Curve2D,
                mode: S2D,
            },
            Example {
                source: "x^2 + y^2 = 4",
                note: "Implicit curve (marching squares).",
                kind: Kind::Curve2D,
                mode: S2D,
            },
            Example {
                source: "r = 1 + cos(t)",
                note: "Polar cardioid; the t range is under the row.",
                kind: Kind::Polar2D,
                mode: S2D,
            },
            Example {
                source: "(cos(t), sin(t))",
                note: "2D parametric curve.",
                kind: Kind::Parametric2D,
                mode: S2D,
            },
        ],
    },
    Section {
        title: "2D inequalities",
        blurb: "Comparisons shade the region where they hold and draw the boundary.",
        examples: &[
            Example {
                source: "y < x^2 - 2",
                note: "Shade below a parabola.",
                kind: Kind::Inequality,
                mode: S2D,
            },
            Example {
                source: "x^2 + y^2 < 9",
                note: "Shade a disc.",
                kind: Kind::Inequality,
                mode: S2D,
            },
        ],
    },
    Section {
        title: "Tables, notes and folders",
        blurb: "+ Add → Table for x/y/z points (3D and 2D), Note for text, Folder to group rows. Use the keypad from View → Keypad and export from the File menu.",
        examples: &[],
    },
];

pub fn window(
    ctx: &egui::Context,
    open: &mut bool,
    state: &mut State,
    actions: &mut UiActions,
) {
    let mut is_open = *open;
    egui::Window::new("Expression guide")
        .open(&mut is_open)
        .collapsible(false)
        .resizable(true)
        .default_size(egui::vec2(680.0, 760.0))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            ui.label(
                "Examples insert as normal expressions. Fields accept LaTeX-style input \
                 (sin, cos, sqrt, fractions, π, …); wrap long expressions freely.",
            );
            ui.separator();
            egui::ScrollArea::vertical().show(ui, |ui| {
                for section in SECTIONS {
                    ui.add_space(6.0);
                    ui.heading(section.title);
                    ui.weak(section.blurb);
                    for ex in section.examples {
                        ui.add_space(4.0);
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.monospace(ex.source);
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .add_enabled(
                                                state.count_exprs() < gpu::MAX_EXPR,
                                                egui::Button::new("Insert"),
                                            )
                                            .on_hover_text("Add this expression")
                                            .clicked()
                                        {
                                            let color =
                                                PALETTE[state.items.len() % PALETTE.len()];
                                            state.add_expr_with(ex.source, color);
                                            if state.mode != ex.mode {
                                                actions.set_mode = Some(ex.mode);
                                            }
                                            actions.scene_now = true;
                                        }
                                        if ui
                                            .add(egui::Button::new("Copy"))
                                            .on_hover_text("Copy the source")
                                            .clicked()
                                        {
                                            ui.ctx().copy_text(ex.source.to_string());
                                        }
                                    },
                                );
                            });
                            ui.label(egui::RichText::new(ex.note).small().weak());
                        });
                    }
                }
                ui.add_space(8.0);
                ui.weak(
                    "Tip: the Diagnostics dialog (Tools menu) shows the adapter, the render \
                     target and frame timings.",
                );
            });
        });
    *open = is_open;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(e: &Example) -> Result<(), String> {
        let (main, restriction) = math::split_restriction(e.source);
        if let Some(r) = restriction {
            math::compile_condition(&r)?;
        }
        match e.kind {
            Kind::Surface | Kind::ParamValue => {
                math::compile(&main)?;
            }
            Kind::Parametric => {
                math::compile_parametric(&main)?;
            }
            Kind::Vector => {
                math::compile_vector(&main)?;
            }
            Kind::Curve2D => {
                math::compile_2d(&main)?;
            }
            Kind::Parametric2D => {
                math::compile_2d_parametric(&main)?;
            }
            Kind::Polar2D => {
                math::compile_2d_polar(&main)?;
            }
            Kind::Inequality => {
                let ineq = math::split_inequality(e.source)
                    .ok_or_else(|| "not an inequality".to_string())?;
                math::compile_value(&ineq.left)?;
                math::compile_value(&ineq.right)?;
            }
        }
        Ok(())
    }

    #[test]
    fn every_guide_example_parses() {
        let mut count = 0;
        for section in SECTIONS {
            for e in section.examples {
                validate(e).unwrap_or_else(|err| panic!("{:?}: {err}", e.source));
                count += 1;
            }
        }
        assert!(count >= 15, "expected a useful number of examples, got {count}");
    }
}
