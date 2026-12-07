use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Static thin-lens ray diagram.
pub struct ThinLens;

const LENS_PARAMS: &[ParamDef] = &[
    ParamDef::new("focal", "focal length", 0.55, 0.1, 2.0, 0.05, "m"),
    ParamDef::new("aperture", "aperture", 0.7, 0.1, 1.2, 0.05, "m"),
    ParamDef::new("rays", "parallel rays", 9.0, 2.0, 21.0, 1.0, ""),
];

impl Model for ThinLens {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "optics.thin_lens",
            name: "Thin lens",
            category: "Optics",
            description: "Parallel rays refracted by a thin converging lens.",
            state_names: &["phase"],
            params: LENS_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], _p: &Params) -> Observables {
        Observables::default()
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let f = p.get_or("focal", 0.55);
        let aperture = p.get_or("aperture", 0.7);
        let n = p.get_or("rays", 9.0).round().clamp(2.0, 21.0) as usize;
        let mut f_frame = Frame::default();
        f_frame.line([0.0, -aperture, 0.0], [0.0, aperture, 0.0], [45, 112, 179], 2.5);
        f_frame.line([-1.2, 0.0, 0.0], [1.2, 0.0, 0.0], [170, 170, 175], 1.0);
        for i in 0..n {
            let t = if n == 1 { 0.5 } else { i as f64 / (n - 1) as f64 };
            let y = -aperture + 2.0 * aperture * t;
            f_frame.line([-1.15, y, 0.0], [0.0, y, 0.0], [199, 68, 64], 1.2);
            f_frame.line([0.0, y, 0.0], [f, 0.0, 0.0], [199, 68, 64], 1.2);
            f_frame.line([f, 0.0, 0.0], [1.1, 0.0, 0.0], [199, 68, 64], 0.8);
        }
        f_frame.circle([f, 0.0, 0.0], 0.035, [56, 140, 70], true);
        f_frame.label([f, 0.0, 0.0], "focus", [56, 140, 70]);
        f_frame.bounds = Some(([-1.2, -1.0, -1.0], [1.2, 1.0, 1.0]));
        f_frame
    }
}

/// Double-slit Fraunhofer intensity pattern.
pub struct DoubleSlit;

const DOUBLE_SLIT_PARAMS: &[ParamDef] = &[
    ParamDef::new("wavelength", "wavelength", 0.0005, 0.0001, 0.002, 0.00001, "mm"),
    ParamDef::new("separation", "slit separation", 0.004, 0.0005, 0.02, 0.0001, "mm"),
    ParamDef::new("width", "slit width", 0.0008, 0.0001, 0.005, 0.0001, "mm"),
    ParamDef::new("distance", "screen distance", 1.0, 0.1, 5.0, 0.05, "m"),
    ParamDef::new("screen", "screen half-width", 0.05, 0.005, 0.2, 0.001, "m"),
];

impl Model for DoubleSlit {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "optics.double_slit",
            name: "Double-slit diffraction",
            category: "Optics",
            description: "Fraunhofer double-slit intensity pattern.",
            state_names: &["phase"],
            params: DOUBLE_SLIT_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let lambda = p.get_or("wavelength", 0.0005);
        let d = p.get_or("separation", 0.004);
        let mut obs = Observables::default();
        obs.set("fringe_spacing", lambda * p.get_or("distance", 1.0) / d.max(1e-12));
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let lambda = p.get_or("wavelength", 0.0005);
        let d = p.get_or("separation", 0.004);
        let a = p.get_or("width", 0.0008);
        let l = p.get_or("distance", 1.0);
        let screen = p.get_or("screen", 0.05);
        let mut f = Frame::default();
        let n = 240;
        let mut prev = None;
        let k = std::f64::consts::TAU / lambda;
        for i in 0..=n {
            let x = -screen + 2.0 * screen * i as f64 / n as f64;
            let theta = (x / l).atan();
            let beta = 0.5 * k * a * theta.sin();
            let alpha = 0.5 * k * d * theta.sin();
            let envelope = if beta.abs() < 1e-9 {
                1.0
            } else {
                (beta.sin() / beta).powi(2)
            };
            let intensity = envelope * alpha.cos().powi(2);
            let point = [x / screen, intensity, 0.0];
            if let Some(prev) = prev {
                f.line(prev, point, [199, 68, 64], 1.8);
            }
            prev = Some(point);
        }
        f.bounds = Some(([-1.05, -0.05, -1.0], [1.05, 1.1, 1.0]));
        f
    }
}

#[cfg(test)]
mod double_slit_tests {
    use super::*;
    #[test]
    fn fringe_spacing_is_positive() {
        let m = DoubleSlit;
        let p = Params::new();
        let o = m.observables(0.0, &[0.0], &p);
        assert!(o.values["fringe_spacing"] > 0.0);
    }
}
