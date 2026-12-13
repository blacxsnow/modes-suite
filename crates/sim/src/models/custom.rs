use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};
use math::{compile_value, eval_program_nd, vars_at, Program};

pub const STATE_NAMES: [&str; 6] = ["x", "y", "z", "w", "q", "r"];
const PARAM_KEYS: [&str; 8] = ["a", "b", "c", "d", "k", "m", "n", "p"];

const CUSTOM_PARAMS: &[ParamDef] = &[
    ParamDef::new("a", "a", 1.0, -10.0, 10.0, 0.05, ""),
    ParamDef::new("b", "b", 1.0, -10.0, 10.0, 0.05, ""),
    ParamDef::new("c", "c", 1.0, -10.0, 10.0, 0.05, ""),
    ParamDef::new("d", "d", 1.0, -10.0, 10.0, 0.05, ""),
    ParamDef::new("k", "k", 1.0, -10.0, 10.0, 0.05, ""),
    ParamDef::new("m", "m", 1.0, -10.0, 10.0, 0.05, ""),
    ParamDef::new("n", "n", 1.0, -10.0, 10.0, 0.05, ""),
    ParamDef::new("p", "p", 1.0, -10.0, 10.0, 0.05, ""),
];

#[derive(Clone)]
pub struct CustomOde {
    pub exprs: [String; 6],
    pub programs: [Option<Program>; 6],
    pub error: Option<String>,
}

impl Default for CustomOde {
    fn default() -> Self {
        let mut s = Self {
            exprs: Default::default(),
            programs: Default::default(),
            error: None,
        };
        s.exprs[0] = "y".into();
        s.exprs[1] = "-x".into();
        s.recompile();
        s
    }
}

impl CustomOde {
    pub fn recompile(&mut self) {
        self.error = None;
        for i in 0..6 {
            if self.exprs[i].trim().is_empty() {
                self.programs[i] = None;
                continue;
            }
            match compile_value(&self.exprs[i]) {
                Ok(p) => self.programs[i] = Some(p),
                Err(e) => {
                    self.error = Some(format!("{}: {e}", STATE_NAMES[i]));
                    self.programs[i] = None;
                }
            }
        }
    }

    pub fn set_expr(&mut self, index: usize, expr: String) {
        if index < 6 {
            self.exprs[index] = expr;
            self.recompile();
        }
    }
}

impl Model for CustomOde {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "custom.ode",
            name: "Custom ODE system",
            category: "Mathematical modelling",
            description: "Up to six first-order ODEs in x y z w q r, time t and parameters a…p.",
            state_names: &STATE_NAMES,
            params: CUSTOM_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    fn derivative(&self, t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let vars = vars_at(y[0], y[1], y[2], y[3], y[4], y[5], t);
        let mut params = [1.0; 8];
        for (i, key) in PARAM_KEYS.iter().enumerate() {
            params[i] = p.get_or(key, 1.0);
        }
        for i in 0..6 {
            dy[i] = match &self.programs[i] {
                Some(prog) => eval_program_nd(prog, &vars, &params),
                None => 0.0,
            };
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let mut obs = Observables::default();
        for (i, name) in STATE_NAMES.iter().enumerate() {
            obs.set(*name, y[i]);
        }
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        // Show the first two state variables as a phase-space point.
        let mut f = Frame::default();
        f.circle([y[0], y[1], 0.0], 0.05, [45, 112, 179], true);
        f.bounds = Some(([-3.0, -3.0, -1.0], [3.0, 3.0, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};

    #[test]
    fn custom_ode_compiles_and_steps() {
        let mut model = CustomOde::default();
        let p = Params::new();
        let mut y = model.initial(&p);
        let cfg = SolverConfig {
            kind: SolverKind::Rk4,
            dt: 0.001,
            ..Default::default()
        };
        let mut t = 0.0;
        for _ in 0..1000 {
            t += step(&model, t, &mut y, &p, &cfg, &mut Default::default())
                .unwrap()
                .h;
        }
        assert!(y[0].is_finite() && y[1].is_finite());
        assert!((y[0] - t.cos()).abs() < 1e-5, "x={}", y[0]);
        model.set_expr(1, "not valid !!".into());
        assert!(model.error.is_some());
    }
}
