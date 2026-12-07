use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Infinite square well eigenstate.
pub struct QuantumWell;

const WELL_PARAMS: &[ParamDef] = &[
    ParamDef::new("n", "level n", 1.0, 1.0, 6.0, 1.0, ""),
    ParamDef::new("L", "well width", 1.0, 0.1, 3.0, 0.05, "m"),
];

impl Model for QuantumWell {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "quantum.infinite_well",
            name: "Infinite square well",
            category: "Quantum mechanics",
            description: "Analytic eigenfunctions and energies of an infinite square well.",
            state_names: &["phase"],
            params: WELL_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let n = p.get_or("n", 1.0).round().max(1.0);
        let l = p.get_or("L", 1.0).max(1e-6);
        let mut obs = Observables::default();
        obs.set("energy", n * n * std::f64::consts::PI.powi(2) / (2.0 * l * l));
        obs.set("node_count", n - 1.0);
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let n = p.get_or("n", 1.0).round().clamp(1.0, 6.0) as usize;
        let l = p.get_or("L", 1.0);
        let mut f = Frame::default();
        f.line([0.0, 0.0, 0.0], [l, 0.0, 0.0], [160, 160, 165], 1.0);
        let samples = 120;
        let mut prev = [0.0, 0.0, 0.0];
        for i in 0..=samples {
            let x = l * i as f64 / samples as f64;
            let y = (n as f64 * std::f64::consts::PI * x / l).sin();
            let p = [x, y, 0.0];
            if i > 0 {
                f.line(prev, p, [96, 66, 166], 2.0);
            }
            prev = p;
        }
        f.bounds = Some(([-0.1, -1.2, -1.0], [l + 0.1, 1.2, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ground_state_energy() {
        let m = QuantumWell;
        let p = Params::new();
        let e = m.observables(0.0, &[0.0], &p).values["energy"];
        assert!((e - std::f64::consts::PI.powi(2) / 2.0).abs() < 1e-12);
    }
}
