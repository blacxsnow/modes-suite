use crate::expr::Expression;
use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

const PARAM_KEYS: [&str; 8] = ["a", "b", "c", "d", "k", "m", "n", "p"];

const PARAMS: &[ParamDef] = &[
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
pub struct UserSystem {
    pub names: Vec<String>,
    pub exprs: Vec<String>,
    pub initial: Vec<f64>,
    programs: Vec<Option<Expression>>,
    pub error: Option<String>,
}

impl Default for UserSystem {
    fn default() -> Self {
        let mut s = Self {
            names: vec!["q1".into(), "q2".into()],
            exprs: vec!["q2".into(), "-q1".into()],
            initial: vec![1.0, 0.0],
            programs: vec![None, None],
            error: None,
        };
        s.recompile();
        s
    }
}

impl UserSystem {
    pub fn recompile(&mut self) {
        self.error = None;
        let mut symbols = self.names.clone();
        for key in PARAM_KEYS {
            symbols.push(key.to_string());
        }
        symbols.push("t".to_string());
        self.programs = Vec::with_capacity(self.exprs.len());
        for (i, expr) in self.exprs.iter().enumerate() {
            if expr.trim().is_empty() {
                self.programs.push(None);
                continue;
            }
            match Expression::compile(expr, &symbols) {
                Ok(p) => self.programs.push(Some(p)),
                Err(e) => {
                    self.error = Some(format!("{}: {e}", self.names.get(i).map(|s| s.as_str()).unwrap_or("state")));
                    self.programs.push(None);
                }
            }
        }
    }

    pub fn set_dimension(&mut self, dim: usize) {
        let dim = dim.clamp(1, 32);
        while self.names.len() < dim {
            let n = self.names.len() + 1;
            self.names.push(format!("q{n}"));
            self.exprs.push("0".into());
            self.initial.push(0.0);
        }
        self.names.truncate(dim);
        self.exprs.truncate(dim);
        self.initial.truncate(dim);
        self.recompile();
    }

    pub fn set_name(&mut self, i: usize, name: String) {
        if let Some(slot) = self.names.get_mut(i) {
            *slot = name;
            self.recompile();
        }
    }

    pub fn set_expr(&mut self, i: usize, expr: String) {
        if let Some(slot) = self.exprs.get_mut(i) {
            *slot = expr;
            self.recompile();
        }
    }

    pub fn set_initial(&mut self, i: usize, value: f64) {
        if let Some(slot) = self.initial.get_mut(i) {
            *slot = value;
        }
    }
}

impl Model for UserSystem {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "custom.system",
            name: "Custom ODE system",
            category: "Mathematical modelling",
            description: "Arbitrary-dimensional first-order ODE system with named states.",
            state_names: &[],
            params: PARAMS,
        }
    }

    fn state_labels(&self) -> Vec<String> {
        self.names.clone()
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        self.initial.clone()
    }

    fn derivative(&self, t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let mut values = y.to_vec();
        for key in PARAM_KEYS {
            values.push(p.get_or(key, 1.0));
        }
        values.push(t);
        // `t` is available through the last symbol in the expression if the
        // user names a state `t`; this keeps the evaluator simple.
        for i in 0..dy.len() {
            dy[i] = self
                .programs
                .get(i)
                .and_then(|p| p.as_ref())
                .map(|p| p.eval(&values))
                .unwrap_or(0.0);
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let mut obs = Observables::default();
        for (i, name) in self.names.iter().enumerate() {
            obs.set(name.clone(), y.get(i).copied().unwrap_or(f64::NAN));
        }
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        if y.len() >= 2 {
            f.circle([y[0], y[1], 0.0], 0.04, [45, 112, 179], true);
        }
        f.bounds = Some(([-3.0, -3.0, -1.0], [3.0, 3.0, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};

    #[test]
    fn user_system_integrates() {
        let m = UserSystem::default();
        let p = Params::new();
        let mut y = m.initial(&p);
        let cfg = SolverConfig { kind: SolverKind::Rk4, dt: 0.001, ..Default::default() };
        let mut t = 0.0;
        let mut state = crate::solver::SolverState::default();
        for _ in 0..1000 {
            t += step(&m, t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        assert!((y[0] - t.cos()).abs() < 1e-4, "q1={}", y[0]);
    }

    #[test]
    fn dimension_can_grow() {
        let mut m = UserSystem::default();
        m.set_dimension(8);
        assert_eq!(m.state_labels().len(), 8);
    }
}
