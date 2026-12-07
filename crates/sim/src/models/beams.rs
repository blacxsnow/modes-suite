use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Gaussian beam envelope and Rayleigh range.
pub struct GaussianBeam;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("waist", "waist w₀", 0.1, 0.001, 1.0, 0.001, "m"),
    ParamDef::new("wavelength", "wavelength", 0.0005, 0.00001, 0.002, 0.00001, "m"),
    ParamDef::new("zmax", "propagation range", 2.0, 0.1, 10.0, 0.1, "m"),
];

impl Model for GaussianBeam {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "optics.gaussian_beam",
            name: "Gaussian beam",
            category: "Optics",
            description: "Gaussian beam width and Rayleigh range along the optical axis.",
            state_names: &["phase"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let w0 = p.get_or("waist", 0.1);
        let lambda = p.get_or("wavelength", 0.0005);
        let zr = std::f64::consts::PI * w0 * w0 / lambda.max(1e-12);
        let mut obs = Observables::default();
        obs.set("rayleigh_range", zr);
        obs.set("divergence", lambda / (std::f64::consts::PI * w0.max(1e-12)));
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let w0 = p.get_or("waist", 0.1);
        let lambda = p.get_or("wavelength", 0.0005);
        let zmax = p.get_or("zmax", 2.0);
        let zr = std::f64::consts::PI * w0 * w0 / lambda.max(1e-12);
        let mut f = Frame::default();
        let n = 160;
        let mut top = None;
        let mut bottom = None;
        for i in 0..=n {
            let z = -zmax + 2.0 * zmax * i as f64 / n as f64;
            let w = w0 * (1.0 + (z / zr).powi(2)).sqrt();
            let p_top = [z / zmax, w / w0 * 0.25, 0.0];
            let p_bottom = [z / zmax, -w / w0 * 0.25, 0.0];
            if let (Some(a), Some(b)) = (top, bottom) {
                f.line(a, p_top, [45, 112, 179], 1.4);
                f.line(b, p_bottom, [45, 112, 179], 1.4);
            }
            top = Some(p_top);
            bottom = Some(p_bottom);
        }
        f.line([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [150, 150, 155], 1.0);
        f.bounds = Some(([-1.05, -0.6, -1.0], [1.05, 0.6, 1.0]));
        f
    }
}
