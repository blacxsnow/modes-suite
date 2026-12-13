/// Richardson extrapolation estimate of the observed convergence order.
pub fn observed_order(errors: &[f64], refinement: f64) -> Option<f64> {
    if errors.len() < 2 || refinement <= 1.0 {
        return None;
    }
    let n = errors.len();
    let e0 = errors[n - 2].abs();
    let e1 = errors[n - 1].abs();
    if e0 <= 0.0 || e1 <= 0.0 {
        return None;
    }
    Some((e0 / e1).ln() / refinement.ln())
}

/// Run a timestep convergence study against a reference trajectory function.
///
/// Returns `(timestep, error)` samples.
pub fn timestep_convergence<M, F>(
    model: &M,
    params: &crate::model::Params,
    initial: &[f64],
    t_end: f64,
    dt0: f64,
    refinement: f64,
    levels: usize,
    reference: F,
) -> Vec<(f64, f64)>
where
    M: crate::model::Model + ?Sized,
    F: Fn(f64) -> Vec<f64>,
{
    let mut out = Vec::new();
    let target = reference(t_end);
    for level in 0..levels {
        let dt = dt0 / refinement.powi(level as i32);
        let cfg = crate::solver::SolverConfig {
            kind: crate::solver::SolverKind::Rk4,
            dt,
            ..Default::default()
        };
        let mut y = initial.to_vec();
        let mut t = 0.0;
        let mut solver_state = crate::solver::SolverState::default();
        let steps = (t_end / dt).round() as usize;
        for _ in 0..steps {
            let h = match crate::solver::step(model, t, &mut y, params, &cfg, &mut solver_state) {
                Ok(report) => report.h,
                Err(_) => break,
            };
            if !h.is_finite() || h <= 0.0 {
                break;
            }
            t += h;
        }
        let err = y
            .iter()
            .zip(target.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        out.push((dt, err));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, ModelInfo, ParamDef, Params};

    struct Harmonic;
    impl Model for Harmonic {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.harmonic",
                name: "harmonic",
                category: "test",
                description: "",
                state_names: &["x", "v"],
                params: &[] as &[ParamDef],
            }
        }
        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0, 0.0]
        }
        fn derivative(&self, _t: f64, y: &[f64], _p: &Params, dy: &mut [f64]) {
            dy[0] = y[1];
            dy[1] = -y[0];
        }
    }

    #[test]
    fn estimates_fourth_order() {
        let model = Harmonic;
        let p = Params::new();
        let y0 = model.initial(&p);
        let samples = timestep_convergence(
            &model,
            &p,
            &y0,
            1.0,
            0.1,
            2.0,
            4,
            |t| vec![t.cos(), -t.sin()],
        );
        let errors: Vec<f64> = samples.iter().map(|(_, e)| *e).collect();
        let order = observed_order(&errors, 2.0).unwrap();
        assert!((order - 4.0).abs() < 1.0, "order {order}");
    }
}
