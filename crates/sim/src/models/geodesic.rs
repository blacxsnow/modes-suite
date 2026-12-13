use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Schwarzschild null/geodesic orbit in the u = 1/r formulation.
/// The independent variable is the azimuth φ.
pub struct SchwarzschildOrbit;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("gm", "GM", 0.5, 0.0, 5.0, 0.01, ""),
    ParamDef::new("h", "angular momentum h", 3.0, 0.1, 20.0, 0.1, ""),
    ParamDef::new("u0", "initial 1/r", 0.055, 0.001, 1.0, 0.001, "1/m"),
    ParamDef::new("w0", "initial du/dφ", 0.002, -0.1, 0.1, 0.0005, ""),
];

impl Model for SchwarzschildOrbit {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "relativity.schwarzschild",
            name: "Schwarzschild geodesic",
            category: "Relativity",
            description: "Geodesic orbit using the Schwarzschild u = 1/r equation.",
            state_names: &["u", "du/dφ"],
            params: PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        vec![p.get_or("u0", 0.055), p.get_or("w0", 0.002)]
    }

    fn derivative(&self, _phi: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let gm = p.get_or("gm", 0.5);
        let h = p.get_or("h", 3.0).max(1e-9);
        let u = y[0];
        dy[0] = y[1];
        dy[1] = -u + gm / (h * h) + 3.0 * gm * u * u;
    }

    fn observables(&self, _phi: f64, y: &[f64], p: &Params) -> Observables {
        let u = y[0].abs().max(1e-12);
        let gm = p.get_or("gm", 0.5);
        let mut obs = Observables::default();
        obs.set("r", 1.0 / u);
        obs.set("horizon_ratio", gm * u);
        obs
    }

    fn render(&self, phi: f64, y: &[f64], _p: &Params) -> Frame {
        let r = 1.0 / y[0].abs().max(1e-9);
        let mut f = Frame::default();
        f.circle([r * phi.cos(), r * phi.sin(), 0.0], 0.05, [45, 112, 179], false);
        f.circle([0.0, 0.0, 0.0], 0.08, [30, 30, 30], true);
        f.bounds = Some(([-20.0, -20.0, -1.0], [20.0, 20.0, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};
    #[test]
    fn orbit_stays_finite() {
        let m = SchwarzschildOrbit;
        let p = Params::new();
        let mut y = m.initial(&p);
        let cfg = SolverConfig { kind: SolverKind::Rk4, dt: 0.01, ..Default::default() };
        let mut t = 0.0;
        for _ in 0..5000 {
            t += step(&m, t, &mut y, &p, &cfg, &mut Default::default())
                .unwrap()
                .h;
            if y[0] < 1e-6 { break; }
        }
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
