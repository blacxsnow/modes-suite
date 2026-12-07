use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

const N: usize = 180;

/// 1D layered seismic wave propagation.
pub struct Seismic1D;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("c1", "upper speed", 1.0, 0.1, 5.0, 0.05, "km/s"),
    ParamDef::new("c2", "lower speed", 2.0, 0.1, 8.0, 0.05, "km/s"),
    ParamDef::new("interface", "interface depth", 0.0, -1.0, 1.0, 0.01, "km"),
    ParamDef::new("damping", "damping", 0.01, 0.0, 0.5, 0.005, "1/s"),
];

impl Model for Seismic1D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "geophysics.seismic1d",
            name: "Layered seismic wave",
            category: "Geophysics",
            description: "1D elastic wave across a velocity interface.",
            state_names: &["displacement", "velocity"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        let mut y = vec![0.0; N * 2];
        for i in 0..N {
            let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
            y[i] = (-((x + 0.5) / 0.08).powi(2)).exp();
        }
        y
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let c1 = p.get_or("c1", 1.0);
        let c2 = p.get_or("c2", 2.0);
        let interface = p.get_or("interface", 0.0);
        let damping = p.get_or("damping", 0.01);
        let dx = 2.0 / (N - 1) as f64;
        dy.fill(0.0);
        for i in 1..N - 1 {
            let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
            let c = if x < interface { c1 } else { c2 };
            let lap = (y[i - 1] - 2.0 * y[i] + y[i + 1]) / (dx * dx);
            dy[i] = y[N + i];
            dy[N + i] = c * c * lap - damping * y[N + i];
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let dx = 2.0 / (N - 1) as f64;
        let energy = y[N..]
            .iter()
            .map(|v| 0.5 * v * v * dx)
            .sum::<f64>()
            + y[..N]
                .windows(2)
                .map(|w| 0.5 * ((w[1] - w[0]) / dx).powi(2) * dx)
                .sum::<f64>();
        let mut obs = Observables::with_energy(energy);
        obs.set("peak_displacement", y[..N].iter().fold(0.0_f64, |a, b| a.max(b.abs())));
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        for i in 0..N - 1 {
            let x0 = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
            let x1 = -1.0 + 2.0 * (i + 1) as f64 / (N - 1) as f64;
            f.line([x0, y[i], 0.0], [x1, y[i + 1], 0.0], [199, 68, 64], 1.4);
        }
        f.bounds = Some(([-1.05, -1.2, -1.0], [1.05, 1.2, 1.0]));
        f
    }
}

