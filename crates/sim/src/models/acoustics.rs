use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

const N: usize = 180;

/// 1D acoustic tube with a sinusoidal pressure source.
pub struct AcousticTube;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("c", "sound speed", 1.0, 0.1, 5.0, 0.05, "m/s"),
    ParamDef::new("frequency", "source frequency", 2.0, 0.1, 20.0, 0.1, "Hz"),
    ParamDef::new("amplitude", "source amplitude", 0.2, 0.0, 2.0, 0.01, ""),
    ParamDef::new("damping", "damping", 0.01, 0.0, 0.5, 0.005, "1/s"),
];

impl Model for AcousticTube {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "acoustics.tube1d",
            name: "Acoustic tube",
            category: "Waves and oscillations",
            description: "1D acoustic pressure wave with a driven source.",
            state_names: &["pressure", "velocity"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0; N * 2]
    }

    fn derivative(&self, t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let c = p.get_or("c", 1.0);
        let freq = p.get_or("frequency", 2.0);
        let amp = p.get_or("amplitude", 0.2);
        let damping = p.get_or("damping", 0.01);
        let dx = 2.0 / (N - 1) as f64;
        dy.fill(0.0);
        for i in 1..N - 1 {
            let lap = (y[i - 1] - 2.0 * y[i] + y[i + 1]) / (dx * dx);
            dy[i] = y[N + i];
            dy[N + i] = c * c * lap - damping * y[N + i];
        }
        let source = N / 4;
        dy[source] += amp * (std::f64::consts::TAU * freq * t).sin();
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let rms = (y[..N].iter().map(|v| v * v).sum::<f64>() / N as f64).sqrt();
        let mut obs = Observables::default();
        obs.set("rms_pressure", rms);
        obs.set("peak_pressure", y[..N].iter().fold(0.0_f64, |a, b| a.max(b.abs())));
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
