//! Inference dialog: distributions and hypothesis tests.

use crate::stats::{self, Tail};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    NormalCdf,
    NormalPdf,
    TCdf,
    Chi2Cdf,
    FCdf,
    ZTest,
    TTest,
    ZProp,
    Chi2Independence,
    Chi2Gof,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::NormalCdf => "Normal CDF",
            Kind::NormalPdf => "Normal PDF",
            Kind::TCdf => "Student t CDF",
            Kind::Chi2Cdf => "χ² CDF",
            Kind::FCdf => "F CDF",
            Kind::ZTest => "z-test (mean)",
            Kind::TTest => "t-test (mean)",
            Kind::ZProp => "z-test (proportion)",
            Kind::Chi2Independence => "χ² independence",
            Kind::Chi2Gof => "χ² goodness of fit",
        }
    }
}

pub struct Inference {
    pub open: bool,
    kind: Kind,
    tail: Tail,
    x: f64,
    mu: f64,
    sd: f64,
    df: f64,
    d1: f64,
    d2: f64,
    mu0: f64,
    mean: f64,
    sigma: f64,
    n: f64,
    p0: f64,
    successes: f64,
    matrix: Vec<Vec<f64>>,
    observed: String,
    expected: String,
    result: String,
}

impl Default for Inference {
    fn default() -> Self {
        Self {
            open: false,
            kind: Kind::NormalCdf,
            tail: Tail::Two,
            x: 1.0,
            mu: 0.0,
            sd: 1.0,
            df: 10.0,
            d1: 3.0,
            d2: 20.0,
            mu0: 0.0,
            mean: 1.0,
            sigma: 1.0,
            n: 30.0,
            p0: 0.5,
            successes: 18.0,
            matrix: vec![vec![10.0, 20.0], vec![30.0, 40.0]],
            observed: "10, 20, 30, 40".into(),
            expected: String::new(),
            result: String::new(),
        }
    }
}

fn tail_name(t: Tail) -> &'static str {
    match t {
        Tail::Left => "left",
        Tail::Right => "right",
        Tail::Two => "two-sided",
    }
}

impl Inference {
    pub fn window(&mut self, ctx: &egui::Context) {
        let mut open = self.open;
        egui::Window::new("Inference")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([460.0, 420.0])
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("inference-kind")
                        .selected_text(self.kind.label())
                        .show_ui(ui, |ui| {
                            for k in [
                                Kind::NormalCdf,
                                Kind::NormalPdf,
                                Kind::TCdf,
                                Kind::Chi2Cdf,
                                Kind::FCdf,
                                Kind::ZTest,
                                Kind::TTest,
                                Kind::ZProp,
                                Kind::Chi2Independence,
                                Kind::Chi2Gof,
                            ] {
                                ui.selectable_value(&mut self.kind, k, k.label());
                            }
                        });
                });
                ui.separator();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.inputs(ui);
                    ui.separator();
                    self.compute();
                    ui.label(egui::RichText::new(&self.result).monospace());
                });
            });
        self.open = open;
    }

    fn number_row(ui: &mut egui::Ui, label: &str, value: &mut f64) {
        ui.horizontal(|ui| {
            ui.label(label);
            ui.add(egui::DragValue::new(value).speed(0.1).max_decimals(6));
        });
    }

    fn inputs(&mut self, ui: &mut egui::Ui) {
        match self.kind {
            Kind::NormalCdf | Kind::NormalPdf => {
                Self::number_row(ui, "x", &mut self.x);
                Self::number_row(ui, "μ", &mut self.mu);
                Self::number_row(ui, "σ", &mut self.sd);
            }
            Kind::TCdf => {
                Self::number_row(ui, "t", &mut self.x);
                Self::number_row(ui, "df", &mut self.df);
            }
            Kind::Chi2Cdf => {
                Self::number_row(ui, "χ²", &mut self.x);
                Self::number_row(ui, "df", &mut self.df);
            }
            Kind::FCdf => {
                Self::number_row(ui, "F", &mut self.x);
                Self::number_row(ui, "df₁", &mut self.d1);
                Self::number_row(ui, "df₂", &mut self.d2);
            }
            Kind::ZTest => {
                Self::number_row(ui, "μ₀", &mut self.mu0);
                Self::number_row(ui, "x̄", &mut self.mean);
                Self::number_row(ui, "σ", &mut self.sigma);
                Self::number_row(ui, "n", &mut self.n);
                self.tail_input(ui);
            }
            Kind::TTest => {
                Self::number_row(ui, "μ₀", &mut self.mu0);
                Self::number_row(ui, "x̄", &mut self.mean);
                Self::number_row(ui, "s", &mut self.sd);
                Self::number_row(ui, "n", &mut self.n);
                self.tail_input(ui);
            }
            Kind::ZProp => {
                Self::number_row(ui, "p₀", &mut self.p0);
                Self::number_row(ui, "successes", &mut self.successes);
                Self::number_row(ui, "n", &mut self.n);
                self.tail_input(ui);
            }
            Kind::Chi2Independence => {
                ui.label("Contingency table");
                let mut remove_row = None;
                let can_remove_row = self.matrix.len() > 2;
                for (i, row) in self.matrix.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        for v in row.iter_mut() {
                            ui.add(
                                egui::DragValue::new(v)
                                    .speed(0.5)
                                    .max_decimals(3)
                                    .range(0.0..=1e9),
                            );
                        }
                        if can_remove_row && ui.small_button("x").clicked() {
                            remove_row = Some(i);
                        }
                    });
                }
                if let Some(i) = remove_row {
                    self.matrix.remove(i);
                }
                ui.horizontal(|ui| {
                    if ui.button("+ row").clicked() {
                        self.matrix.push(vec![1.0; self.matrix.first().map(|r| r.len()).unwrap_or(2)]);
                    }
                    if ui.button("+ column").clicked() {
                        for row in self.matrix.iter_mut() {
                            row.push(1.0);
                        }
                    }
                });
                ui.weak("Rows = groups, columns = categories.");
            }
            Kind::Chi2Gof => {
                ui.label("Observed counts (comma separated)");
                ui.text_edit_singleline(&mut self.observed);
                ui.label("Expected counts (optional, same length)");
                ui.text_edit_singleline(&mut self.expected);
            }
        }
    }

    fn tail_input(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Tail");
            ui.selectable_value(&mut self.tail, Tail::Two, "two-sided");
            ui.selectable_value(&mut self.tail, Tail::Left, "left");
            ui.selectable_value(&mut self.tail, Tail::Right, "right");
        });
    }

    fn compute(&mut self) {
        self.result = match self.kind {
            Kind::NormalCdf => format!(
                "P(X ≤ x) = {:.6}\nP(X ≥ x) = {:.6}",
                stats::normal_cdf(self.x, self.mu, self.sd),
                1.0 - stats::normal_cdf(self.x, self.mu, self.sd)
            ),
            Kind::NormalPdf => format!("pdf(x) = {:.6}", stats::normal_pdf(self.x, self.mu, self.sd)),
            Kind::TCdf => {
                let p = stats::t_cdf(self.x, self.df);
                format!("P(T ≤ t) = {p:.6}\nP(T ≥ t) = {:.6}", 1.0 - p)
            }
            Kind::Chi2Cdf => {
                let p = stats::chi2_cdf(self.x, self.df);
                format!("P(χ² ≤ x) = {p:.6}\nP(χ² ≥ x) = {:.6}", 1.0 - p)
            }
            Kind::FCdf => {
                let p = stats::f_cdf(self.x, self.d1, self.d2);
                format!("P(F ≤ x) = {p:.6}\nP(F ≥ x) = {:.6}", 1.0 - p)
            }
            Kind::ZTest => {
                let r = stats::z_test(self.mu0, self.mean, self.sigma.max(1e-12), self.n.max(1.0), self.tail);
                format!(
                    "z = {:.6}\nSE = {:.6}\np ({}) = {:.6}",
                    r.stat,
                    r.se,
                    tail_name(self.tail),
                    r.p
                )
            }
            Kind::TTest => {
                let r = stats::t_test(self.mu0, self.mean, self.sd.max(1e-12), self.n.max(2.0), self.tail);
                format!(
                    "t = {:.6}\ndf = {:.0}\nSE = {:.6}\np ({}) = {:.6}",
                    r.stat,
                    r.df.unwrap_or(0.0),
                    r.se,
                    tail_name(self.tail),
                    r.p
                )
            }
            Kind::ZProp => {
                let r = stats::z_prop_test(
                    self.p0,
                    self.successes.min(self.n.max(1.0)),
                    self.n.max(1.0),
                    self.tail,
                );
                format!(
                    "p̂ = {:.6}\nz = {:.6}\nSE = {:.6}\np ({}) = {:.6}",
                    self.successes / self.n.max(1.0),
                    r.stat,
                    r.se,
                    tail_name(self.tail),
                    r.p
                )
            }
            Kind::Chi2Independence => {
                let r = stats::chi2_independence(&self.matrix);
                format!(
                    "χ² = {:.6}\ndf = {:.0}\np = {:.6}",
                    r.stat, r.df, r.p
                )
            }
            Kind::Chi2Gof => {
                let obs: Vec<f64> = self
                    .observed
                    .split([',', ' ', ';'])
                    .filter(|s| !s.trim().is_empty())
                    .filter_map(|s| s.trim().parse::<f64>().ok())
                    .collect();
                let exp: Vec<f64> = self
                    .expected
                    .split([',', ' ', ';'])
                    .filter(|s| !s.trim().is_empty())
                    .filter_map(|s| s.trim().parse::<f64>().ok())
                    .collect();
                if obs.len() < 2 {
                    "Enter at least two observed counts.".to_string()
                } else {
                    let r = stats::chi2_gof(&obs, &exp);
                    format!("χ² = {:.6}\ndf = {:.0}\np = {:.6}", r.stat, r.df, r.p)
                }
            }
        };
    }
}
