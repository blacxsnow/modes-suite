use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Analytic potential flow around a circular cylinder.
pub struct PotentialFlow;

const FLOW_PARAMS: &[ParamDef] = &[
    ParamDef::new("U", "free-stream speed", 1.0, 0.0, 5.0, 0.05, "m/s"),
    ParamDef::new("R", "cylinder radius", 0.5, 0.05, 1.5, 0.01, "m"),
    ParamDef::new("circulation", "circulation", 0.0, -5.0, 5.0, 0.05, ""),
];

impl Model for PotentialFlow {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "fluids.potential_flow",
            name: "Potential flow past a cylinder",
            category: "Fluid mechanics",
            description: "Analytic incompressible potential flow with streamlines and lift.",
            state_names: &["phase"],
            params: FLOW_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let u = p.get_or("U", 1.0);
        let r = p.get_or("R", 0.5);
        let gamma = p.get_or("circulation", 0.0);
        let mut obs = Observables::default();
        obs.set("lift_per_length", 1.0 * u * gamma * r);
        obs.set("stagnation_offset", gamma / (4.0 * std::f64::consts::PI * u.max(1e-9)));
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let u = p.get_or("U", 1.0);
        let r = p.get_or("R", 0.5);
        let gamma = p.get_or("circulation", 0.0);
        let mut f = Frame::default();
        f.circle([0.0, 0.0, 0.0], r, [45, 112, 179], true);
        // Field vectors.
        let n = 15;
        for j in 0..n {
            for i in 0..n {
                let x = -2.5 + 5.0 * i as f64 / (n - 1) as f64;
                let y = -2.5 + 5.0 * j as f64 / (n - 1) as f64;
                let r2 = x * x + y * y;
                let rr = r2.sqrt();
                if rr < r * 1.05 {
                    continue;
                }
                let invr2 = 1.0 / r2.max(1e-9);
                let vx = u * (1.0 - r * r * (x * x - y * y) * invr2 * invr2)
                    - gamma / (2.0 * std::f64::consts::PI) * y * invr2;
                let vy = -2.0 * u * r * r * x * y * invr2 * invr2
                    + gamma / (2.0 * std::f64::consts::PI) * x * invr2;
                let mag = (vx * vx + vy * vy).sqrt();
                if mag < 1e-9 {
                    continue;
                }
                let len = 0.09;
                f.arrow(
                    [x, y, 0.0],
                    [x + vx / mag * len, y + vy / mag * len, 0.0],
                    [120, 150, 175],
                    0.8,
                );
            }
        }
        // Streamlines.
        for k in 0..7 {
            let psi = -1.5 + 0.5 * k as f64;
            let mut prev = None;
            for i in 0..=80 {
                let x = -2.5 + 5.0 * i as f64 / 80.0;
                // Solve approximate streamline y from psi = U y (1 - R^2/r^2) + ...
                let mut y = psi / u.max(1e-6);
                for _ in 0..12 {
                    let r2 = x * x + y * y;
                    let val = u * y * (1.0 - r * r / r2.max(1e-9))
                        + gamma / (2.0 * std::f64::consts::PI) * (r2.max(1e-9)).sqrt().ln();
                    let d = u * (1.0 - r * r / r2.max(1e-9))
                        + 2.0 * u * y * y * r * r / (r2 * r2).max(1e-9)
                        + gamma / (2.0 * std::f64::consts::PI * r2.max(1e-9));
                    if d.abs() < 1e-9 {
                        break;
                    }
                    y -= (val - psi) / d;
                }
                let p = [x, y, 0.0];
                if y.abs() < 3.0 && x * x + y * y > r * r {
                    if let Some(prev) = prev {
                        f.line(prev, p, [80, 130, 185], 1.0);
                    }
                    prev = Some(p);
                } else {
                    prev = None;
                }
            }
        }
        f.bounds = Some(([-2.5, -2.5, -1.0], [2.5, 2.5, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lift_is_finite() {
        let m = PotentialFlow;
        let p = Params::new();
        let o = m.observables(0.0, &[0.0], &p);
        assert!(o.values["lift_per_length"].is_finite());
    }
}
