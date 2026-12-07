use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Lane–Emden equation θ'' + 2/ξ θ' + θ^n = 0.
pub struct LaneEmden;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("n", "polytropic index n", 1.5, 0.0, 5.0, 0.1, ""),
    ParamDef::new("xi_max", "integration range", 6.0, 0.5, 20.0, 0.5, ""),
];

impl Model for LaneEmden {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "astro.lane_emden",
            name: "Lane–Emden polytrope",
            category: "Astrophysics",
            description: "Polytropic stellar structure from the Lane–Emden equation.",
            state_names: &["θ", "dθ/dξ"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![1.0, 0.0]
    }

    fn derivative(&self, xi: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let n = p.get_or("n", 1.5);
        let xi = xi.max(1e-3);
        dy[0] = y[1];
        dy[1] = -2.0 / xi * y[1] - y[0].max(0.0).powf(n);
    }

    fn observables(&self, xi: f64, y: &[f64], p: &Params) -> Observables {
        let mut obs = Observables::default();
        obs.set("theta", y[0]);
        obs.set("xi", xi);
        obs.set("mass_coordinate", xi * xi * (-y[1]).max(0.0));
        obs.set("n", p.get_or("n", 1.5));
        obs
    }

    fn render(&self, xi: f64, y: &[f64], p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([0.0, 0.0, 0.0], [p.get_or("xi_max", 6.0), 0.0, 0.0], [160, 160, 165], 1.0);
        f.circle([xi, y[0], 0.0], 0.04, [199, 68, 64], true);
        f.bounds = Some(([0.0, -1.2, -1.0], [p.get_or("xi_max", 6.0), 1.2, 1.0]));
        f
    }
}
