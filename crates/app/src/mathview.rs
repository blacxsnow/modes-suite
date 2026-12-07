//! Live, read-only typesetting for expression rows.
//!
//! The editor stores plain LaTeX-ish source.  This module turns that source
//! into an egui [`LayoutJob`] with raised superscripts, lowered subscripts,
//! readable roots/fractions and upright function names.  It is intentionally
//! tolerant of half-typed input: directly typing `5^` must not blank the row.

use egui::text::LayoutJob;
use egui::{Align, Color32, FontId, TextFormat};
use rust_latex_parser::{parse_equation, to_unicode, EqNode, Node};

const BASE_SIZE: f32 = 15.0;
const SCRIPT_SCALE: f32 = 0.68;

fn format(font_size: f32, color: Color32, valign: Align, italics: bool) -> TextFormat {
    TextFormat {
        font_id: FontId::proportional(font_size.max(5.0)),
        color,
        valign,
        italics,
        ..Default::default()
    }
}

fn looks_italic(text: &str) -> bool {
    // Single letters are variables (italic); multi-letter runs are function
    // names or keywords and stay upright.
    text.chars().count() == 1 && text.chars().all(|c| c.is_ascii_alphabetic())
}

/// App-specific keywords that the general display parser would otherwise
/// spell out letter by letter.
fn display_source(source: &str) -> String {
    let trimmed = source.trim();
    if let Some(rest) = trimmed.strip_prefix("field") {
        if rest.trim_start().starts_with('=') {
            return format!("\\text{{field}}{rest}");
        }
    }
    trimmed.to_string()
}

struct JobWriter<'a> {
    job: &'a mut LayoutJob,
    color: Color32,
}

impl JobWriter<'_> {
    fn text(&mut self, text: &str, size: f32, valign: Align, leading: f32) {
        self.text_styled(text, size, valign, leading, looks_italic(text));
    }

    fn text_upright(&mut self, text: &str, size: f32, valign: Align, leading: f32) {
        self.text_styled(text, size, valign, leading, false);
    }

    fn text_styled(
        &mut self,
        text: &str,
        size: f32,
        valign: Align,
        leading: f32,
        italics: bool,
    ) {
        if text.is_empty() {
            return;
        }
        let fmt = format(size, self.color, valign, italics);
        self.job.append(text, leading, fmt);
    }

    fn node(&mut self, node: &Node, size: f32, valign: Align) {
        match &node.kind {
            EqNode::Text(text) => self.text(text, size, valign, 0.0),
            EqNode::Op { symbol, .. } => {
                // A little air around binary operators and relations.
                self.text(&format!(" {symbol} "), size, valign, 0.0);
            }
            EqNode::Space(units) => {
                let n = ((*units as f32 / 18.0 * size).max(0.0) / 3.0).round() as usize;
                if n > 0 {
                    self.text(&" ".repeat(n), size, valign, 0.0);
                }
            }
            EqNode::Seq(parts) => {
                for part in parts {
                    self.node(part, size, valign);
                }
            }
            EqNode::Sup(base, script) => {
                self.node(base, size, valign);
                self.node(script, size * SCRIPT_SCALE, Align::TOP);
            }
            EqNode::Sub(base, script) => {
                self.node(base, size, valign);
                self.node(script, size * SCRIPT_SCALE, Align::BOTTOM);
            }
            EqNode::SupSub(base, sup, sub) => {
                self.node(base, size, valign);
                self.node(sup, size * SCRIPT_SCALE, Align::TOP);
                self.node(sub, size * SCRIPT_SCALE, Align::BOTTOM);
            }
            EqNode::Frac(numerator, denominator) => {
                self.text("(", size, valign, 0.0);
                self.node(numerator, size, valign);
                self.text(")/(", size, valign, 0.0);
                self.node(denominator, size, valign);
                self.text(")", size, valign, 0.0);
            }
            EqNode::Sqrt(content) => {
                self.text("√(", size, valign, 0.0);
                self.node(content, size, valign);
                self.text(")", size, valign, 0.0);
            }
            EqNode::Root { index, content } => {
                self.node(index, size * SCRIPT_SCALE, Align::TOP);
                self.text("√(", size, valign, 0.0);
                self.node(content, size, valign);
                self.text(")", size, valign, 0.0);
            }
            EqNode::Limit { name, lower } => {
                self.text_upright(name, size, valign, 0.0);
                if let Some(lower) = lower {
                    self.node(lower, size * SCRIPT_SCALE, Align::BOTTOM);
                }
            }
            EqNode::BigOp {
                symbol,
                lower,
                upper,
            } => {
                self.text(symbol, size, valign, 0.0);
                if let Some(lower) = lower {
                    self.node(lower, size * SCRIPT_SCALE, Align::BOTTOM);
                }
                if let Some(upper) = upper {
                    self.node(upper, size * SCRIPT_SCALE, Align::TOP);
                }
            }
            EqNode::TextBlock(text) => self.text_upright(text, size, valign, 0.0),
            EqNode::Delimited { left, right, content } => {
                if !left.is_empty() {
                    self.text(left, size, valign, 0.0);
                }
                self.node(content, size, valign);
                if !right.is_empty() {
                    self.text(right, size, valign, 0.0);
                }
            }
            EqNode::Middle(delim) => self.text(delim, size, valign, 0.0),
            EqNode::SizedDelim { delim, .. } => self.text(delim, size, valign, 0.0),
            EqNode::MathFont { content, .. } => self.node(content, size, valign),
            EqNode::Color { content, .. } => self.node(content, size, valign),
            EqNode::Brace { content, label, over } => {
                if *over {
                    if let Some(label) = label {
                        self.node(label, size * SCRIPT_SCALE, Align::TOP);
                    }
                }
                self.node(content, size, valign);
                if !*over {
                    if let Some(label) = label {
                        self.node(label, size * SCRIPT_SCALE, Align::BOTTOM);
                    }
                }
            }
            // Matrices, accents, arrays and other rarely-used constructs are
            // shown as their readable Unicode form rather than dropped.
            _ => {
                let text = to_unicode(node);
                if !text.is_empty() {
                    self.text(&text, size, valign, 0.0);
                }
            }
        }
    }
}

/// Build the formatted preview for one expression.  `width` is the wrapping
/// width in points, and `color` is the fallback text color.
pub fn preview_job(source: &str, width: f32, color: Color32) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = width.max(32.0);
    job.wrap.break_anywhere = true;

    let (main, restriction) = math::split_restriction(source);
    let display = display_source(main.trim());
    if !display.is_empty() {
        let tree = parse_equation(&display);
        JobWriter {
            job: &mut job,
            color,
        }
        .node(&tree, BASE_SIZE, Align::BOTTOM);
    }

    if let Some(restriction) = restriction {
        let rest = restriction.trim();
        if !rest.is_empty() {
            let mut w = JobWriter {
                job: &mut job,
                color: color.gamma_multiply(0.72),
            };
            w.text("   for   ", BASE_SIZE * 0.78, Align::BOTTOM, 0.0);
            let tree = parse_equation(rest);
            w.node(&tree, BASE_SIZE * 0.78, Align::BOTTOM);
        }
    }

    job
}

/// Draw a clickable typeset preview at a fixed width.  The returned response
/// can be used to enter raw-source edit mode.
pub fn show(ui: &mut egui::Ui, source: &str, width: f32) -> egui::Response {
    let color = ui.visuals().text_color();
    let job = preview_job(source, width, color);
    let galley = ui.ctx().fonts_mut(|f| f.layout_job(job));
    let height = galley.size().y.max(BASE_SIZE * 1.25);
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(width.max(32.0), height), egui::Sense::click());
    ui.painter().galley(rect.left_top(), galley, color);
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_math_is_not_dropped() {
        for source in [
            "z=5^6",
            "z=\\sin(x)\\cos(y)",
            "z=\\sqrt{x^2+y^2}",
            "z=\\frac{a}{b}",
            "z=\\pi x",
            "field=(-y, x, 0)",
            "y<x^2-2",
            "z=\\sin(",
        ] {
            let job = preview_job(source, 280.0, Color32::BLACK);
            assert!(!job.text.trim().is_empty(), "{source:?} produced no preview");
        }
    }

    #[test]
    fn superscripts_functions_and_pi_are_recognised() {
        let sup = preview_job("z=5^6", 280.0, Color32::BLACK);
        assert!(
            sup.sections.iter().any(|s| s.format.font_id.size < 12.0),
            "the exponent should use a smaller raised font"
        );
        let pi = preview_job("z=\\pi x", 280.0, Color32::BLACK);
        assert!(pi.text.contains('π'), "pi should render as π: {:?}", pi.text);
        let trig = preview_job("z=\\sin(x)", 280.0, Color32::BLACK);
        assert!(trig.text.contains("sin"));
        assert!(
            trig.sections.iter().all(|s| {
                let part = &trig.text[s.byte_range.start.0..s.byte_range.end.0];
                !(part.contains("sin") && s.format.italics)
            }),
            "function names should be upright"
        );
    }

    #[test]
    fn guide_examples_have_previews() {
        for section in crate::guide::SECTIONS {
            for example in section.examples {
                let job = preview_job(example.source, 280.0, Color32::BLACK);
                assert!(
                    !job.text.trim().is_empty(),
                    "guide example {:?} produced no preview",
                    example.source
                );
            }
        }
    }
}
