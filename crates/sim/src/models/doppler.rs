use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Moving-source acoustic Doppler shift.
pub struct Doppler;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("frequency", "source frequency", 440.0, 20.0, 2000.0, 1.0, "Hz"),
    ParamDef::new("sound_speed", "sound speed", 343.0, 50.0, 500.0, 1.0, "m/s"),
    ParamDef::new("source_speed", "source speed", 30.0, -100.0, 100.0, 1.0, "m/s"),
    ParamDef::new("observer_speed", "observer speed", 0.0, -100.0, 100.0, 1.0, "m/s"),
];

impl Model for Doppler {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "acoustics.doppler",
            name: "Doppler shift",
            category: "Acoustics",
            description: "Moving-source and moving-observer acoustic Doppler shift.",
            state_names: &["source position"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], p: &Params, dy: &mut [f64]) {
        dy[0] = p.get_or("source_speed", 30.0);
    }

    fn observables(&self, t: f64, _y: &[f64], p: &Params) -> Observables {
        let f0 = p.get_or("frequency", 440.0);
        let c = p.get_or("sound_speed", 343.0);
        let vs = p.get_or("source_speed", 30.0);
        let vo = p.get_or("observer_speed", 0.0);
        let f = f0 * (c + vo) / (c - vs).max(1e-6);
        let mut obs = Observables::default();
        obs.set("observed_frequency", f);
        obs.set("shift_hz", f - f0);
        obs.set("time", t);
        obs
    }

    fn render(&self, t: f64, _y: &[f64], p: &Params) -> Frame {
        let f0 = p.get_or("frequency", 440.0);
        let c = p.get_or("sound_speed", 343.0);
        let vs = p.get_or("source_speed", 30.0);
        let vo = p.get_or("observer_speed", 0.0);
        let f = f0 * (c + vo) / (c - vs).max(1e-6);
        let mut frame = Frame::default();
        frame.circle([t, f, 0.0], 0.04, [199, 68, 64], true);
        frame.bounds = Some(([0.0, f0 * 0.5, -1.0], [10.0, f0 * 1.5, 1.0]));
        frame
    }
}
