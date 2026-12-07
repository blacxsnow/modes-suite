use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// A test charge moving in the field of two fixed point charges.
pub struct Charges2D;

const CHARGE_PARAMS: &[ParamDef] = &[
    ParamDef::new("test_charge", "test charge", 1.0, -5.0, 5.0, 0.1, "C"),
    ParamDef::new("mass", "test mass", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("q1", "left charge", 1.0, -5.0, 5.0, 0.1, "C"),
    ParamDef::new("q2", "right charge", -1.0, -5.0, 5.0, 0.1, "C"),
    ParamDef::new("softening", "softening", 0.02, 0.001, 0.2, 0.001, "m"),
];

fn charges(p: &Params) -> [([f64; 2], f64); 2] {
    [
        ([-0.45, 0.0], p.get_or("q1", 1.0)),
        ([0.45, 0.0], p.get_or("q2", -1.0)),
    ]
}

fn electric_field(p: &Params, x: f64, y: f64) -> [f64; 2] {
    let soft = p.get_or("softening", 0.02).powi(2);
    let mut e = [0.0, 0.0];
    for (pos, q) in charges(p) {
        let dx = x - pos[0];
        let dy = y - pos[1];
        let r2 = dx * dx + dy * dy + soft;
        let inv = 1.0 / r2.max(1e-12);
        let inv3 = inv * inv.sqrt();
        e[0] += q * dx * inv3;
        e[1] += q * dy * inv3;
    }
    e
}

fn potential(p: &Params, x: f64, y: f64) -> f64 {
    let soft = p.get_or("softening", 0.02).powi(2);
    let mut v = 0.0;
    for (pos, q) in charges(p) {
        let dx = x - pos[0];
        let dy = y - pos[1];
        v += q / (dx * dx + dy * dy + soft).sqrt().max(1e-9);
    }
    v
}

impl Model for Charges2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "em.charges2d",
            name: "Charges and field",
            category: "Electromagnetism",
            description: "Test charge moving in the field of a dipole; field vectors and potential.",
            state_names: &["x", "y", "vx", "vy"],
            params: CHARGE_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0, 0.62, 0.35, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let q = p.get_or("test_charge", 1.0);
        let m = p.get_or("mass", 1.0).max(1e-6);
        let e = electric_field(p, y[0], y[1]);
        dy[0] = y[2];
        dy[1] = y[3];
        dy[2] = q * e[0] / m;
        dy[3] = q * e[1] / m;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let q = p.get_or("test_charge", 1.0);
        let m = p.get_or("mass", 1.0);
        let kinetic = 0.5 * m * (y[2] * y[2] + y[3] * y[3]);
        let potential = q * potential(p, y[0], y[1]);
        let mut obs = Observables::with_energy(kinetic + potential);
        obs.set("speed", (y[2] * y[2] + y[3] * y[3]).sqrt());
        obs.set("potential", potential);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], p: &Params) -> Frame {
        let mut f = Frame::default();
        // Field sampling.
        let n = 13;
        for j in 0..n {
            for i in 0..n {
                let x = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                let yv = -1.0 + 2.0 * j as f64 / (n - 1) as f64;
                let e = electric_field(p, x, yv);
                let mag = (e[0] * e[0] + e[1] * e[1]).sqrt();
                if mag < 1e-9 {
                    continue;
                }
                let len = (0.055 * (1.0 + mag.ln().max(0.0))).min(0.14);
                f.arrow(
                    [x, yv, 0.0],
                    [x + e[0] / mag * len, yv + e[1] / mag * len, 0.0],
                    [130, 150, 170],
                    0.8,
                );
            }
        }
        for (pos, q) in charges(p) {
            let color = if q >= 0.0 {
                [190, 50, 45]
            } else {
                [45, 100, 180]
            };
            f.circle([pos[0], pos[1], 0.0], 0.07, color, true);
            f.label(
                [pos[0], pos[1], 0.0],
                format!("{q:+.1}C"),
                [60, 60, 65],
            );
        }
        f.circle([y[0], y[1], 0.0], 0.045, [40, 150, 70], true);
        f.arrow(
            [y[0], y[1], 0.0],
            [y[0] + y[2] * 0.08, y[1] + y[3] * 0.08, 0.0],
            [40, 150, 70],
            1.4,
        );
        f.bounds = Some(([-1.1, -1.1, -1.0], [1.1, 1.1, 1.0]));
        f
    }
}
