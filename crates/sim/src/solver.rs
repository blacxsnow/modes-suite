use crate::model::{Model, Params};
use num::LinearSolveError;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolverKind {
    Rk4,
    Euler,
    Rk45,
    VelocityVerlet,
    SymplecticEuler,
    Leapfrog,
    ImplicitEuler,
    ImplicitMidpoint,
}

impl SolverKind {
    pub fn label(self) -> &'static str {
        match self {
            SolverKind::Rk4 => "RK4",
            SolverKind::Euler => "Euler",
            SolverKind::Rk45 => "RK45 adaptive",
            SolverKind::VelocityVerlet => "Velocity Verlet",
            SolverKind::SymplecticEuler => "Symplectic Euler",
            SolverKind::Leapfrog => "Leapfrog",
            SolverKind::ImplicitEuler => "Implicit Euler",
            SolverKind::ImplicitMidpoint => "Implicit midpoint",
        }
    }

    pub fn is_adaptive(self) -> bool {
        matches!(self, SolverKind::Rk45)
    }

    pub fn is_implicit(self) -> bool {
        matches!(self, SolverKind::ImplicitEuler | SolverKind::ImplicitMidpoint)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SolverConfig {
    pub kind: SolverKind,
    pub dt: f64,
    /// Relative tolerance for adaptive solvers.
    ///
    /// `tolerance` is accepted as a legacy alias so scenes saved before the
    /// tolerance split still deserialize.
    #[serde(default = "default_rtol", alias = "tolerance")]
    pub rtol: f64,
    /// Absolute tolerance for adaptive solvers.
    #[serde(default = "default_atol")]
    pub atol: f64,
    pub min_dt: f64,
    pub max_dt: f64,
}

fn default_rtol() -> f64 {
    1e-6
}

fn default_atol() -> f64 {
    1e-9
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            kind: SolverKind::Rk4,
            dt: 0.01,
            rtol: default_rtol(),
            atol: default_atol(),
            min_dt: 1e-6,
            max_dt: 0.1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    NonFinite(&'static str),
    NonPositive(&'static str),
    NegativeTolerance(&'static str),
    InvertedStepRange,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite(field) => write!(f, "{field} is NaN or infinite"),
            Self::NonPositive(field) => write!(f, "{field} must be positive"),
            Self::NegativeTolerance(field) => write!(f, "{field} must be non-negative"),
            Self::InvertedStepRange => write!(f, "min_dt must not exceed max_dt"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl SolverConfig {
    /// Reject configurations that would make an integrator panic or silently
    /// misbehave.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (field, value) in [
            ("dt", self.dt),
            ("min_dt", self.min_dt),
            ("max_dt", self.max_dt),
            ("rtol", self.rtol),
            ("atol", self.atol),
        ] {
            if !value.is_finite() {
                return Err(ConfigError::NonFinite(field));
            }
        }
        if self.dt <= 0.0 {
            return Err(ConfigError::NonPositive("dt"));
        }
        if self.min_dt <= 0.0 {
            return Err(ConfigError::NonPositive("min_dt"));
        }
        if self.max_dt <= 0.0 {
            return Err(ConfigError::NonPositive("max_dt"));
        }
        if self.min_dt > self.max_dt {
            return Err(ConfigError::InvertedStepRange);
        }
        if self.rtol < 0.0 {
            return Err(ConfigError::NegativeTolerance("rtol"));
        }
        if self.atol <= 0.0 {
            return Err(ConfigError::NonPositive("atol"));
        }
        Ok(())
    }

    /// Clamp the configured step to the configured range.
    ///
    /// Falls back to the raw step (or a safe default) for invalid ranges so a
    /// corrupted scene cannot panic before `validate` reports the problem.
    pub fn clamped_dt(&self) -> f64 {
        let dt = if self.dt.is_finite() && self.dt > 0.0 {
            self.dt
        } else {
            0.01
        };
        if self.min_dt.is_finite()
            && self.max_dt.is_finite()
            && self.min_dt > 0.0
            && self.max_dt >= self.min_dt
        {
            dt.clamp(self.min_dt, self.max_dt)
        } else {
            dt
        }
    }
}

/// State that must survive between calls to an adaptive solver.
///
/// Storing the next suggested step here is what makes repeated `step` calls
/// behave like one adaptive integration instead of restarting at `cfg.dt`
/// every frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct SolverState {
    pub h_next: Option<f64>,
    pub accepted: u64,
    pub rejected: u64,
}

impl SolverState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// What a successful step actually did.
#[derive(Clone, Copy, Debug)]
pub struct StepReport {
    /// Step size applied to the state.
    pub h: f64,
    /// Step size the solver recommends for the next call.
    pub next_h: f64,
    /// Whether an adaptive step was accepted.
    pub accepted: bool,
    /// Rejected trial steps inside this call.
    pub rejected_attempts: u32,
    /// Iterations used by an implicit solve or projection step.
    pub iterations: Option<u32>,
    /// Final residual for implicit solvers.
    pub residual: Option<f64>,
}

impl StepReport {
    /// Report for a solver that always accepts its configured step.
    pub fn fixed(h: f64) -> Self {
        Self {
            h,
            next_h: h,
            accepted: true,
            rejected_attempts: 0,
            iterations: None,
            residual: None,
        }
    }
}

/// A step that could not be completed accurately.
#[derive(Clone, Debug)]
pub enum StepError {
    /// The requested tolerance could not be met before reaching `min_dt` or
    /// the attempt limit.
    ToleranceNotMet { h: f64, error: f64 },
    /// A nonlinear (implicit) solve did not converge.
    NewtonDidNotConverge { iterations: u32, residual: f64 },
    /// The dense linear solve inside an implicit step failed.
    LinearSolve(LinearSolveError),
    /// The derivative or the trial state produced NaN/infinity.
    NonFinite { h: f64 },
    /// The solver configuration is invalid.
    InvalidConfig(ConfigError),
    /// A projection solve hit its iteration cap without meeting tolerance.
    ProjectionDidNotConverge { sweeps: u32, residual: f64 },
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ToleranceNotMet { h, error } => write!(
                f,
                "adaptive step could not meet tolerance (h={h:e}, scaled error={error:e})"
            ),
            Self::NewtonDidNotConverge {
                iterations,
                residual,
            } => write!(
                f,
                "implicit solve did not converge after {iterations} iterations (residual {residual:e})"
            ),
            Self::LinearSolve(err) => write!(f, "linear solve failed: {err}"),
            Self::NonFinite { h } => write!(f, "step produced a non-finite state (h={h:e})"),
            Self::InvalidConfig(err) => write!(f, "invalid solver configuration: {err}"),
            Self::ProjectionDidNotConverge { sweeps, residual } => write!(
                f,
                "projection did not converge after {sweeps} sweeps (residual {residual:e})"
            ),
        }
    }
}

impl std::error::Error for StepError {}

impl From<LinearSolveError> for StepError {
    fn from(err: LinearSolveError) -> Self {
        Self::LinearSolve(err)
    }
}

impl From<ConfigError> for StepError {
    fn from(err: ConfigError) -> Self {
        Self::InvalidConfig(err)
    }
}

const MAX_RK45_REJECTIONS: u32 = 32;
const MAX_NEWTON_ITERATIONS: u32 = 25;

/// Advance one step, updating adaptive solver state in `state`.
pub fn step<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    params: &Params,
    cfg: &SolverConfig,
    state: &mut SolverState,
) -> Result<StepReport, StepError> {
    cfg.validate()?;
    let h = cfg.clamped_dt();
    if !y.iter().all(|v| v.is_finite()) {
        return Err(StepError::NonFinite { h });
    }
    match cfg.kind {
        SolverKind::Euler => {
            euler(model, t, y, params, h)?;
            Ok(accept_fixed(h, state))
        }
        SolverKind::Rk4 => {
            rk4(model, t, y, params, h)?;
            Ok(accept_fixed(h, state))
        }
        SolverKind::Rk45 => rk45_adaptive(model, t, y, params, cfg, state),
        SolverKind::VelocityVerlet | SolverKind::Leapfrog => {
            velocity_verlet(model, t, y, params, h)?;
            Ok(accept_fixed(h, state))
        }
        SolverKind::SymplecticEuler => {
            symplectic_euler(model, t, y, params, h)?;
            Ok(accept_fixed(h, state))
        }
        SolverKind::ImplicitEuler => {
            let (iterations, residual) = implicit_step(model, t, y, params, h, false)?;
            let mut report = accept_fixed(h, state);
            report.iterations = Some(iterations);
            report.residual = Some(residual);
            Ok(report)
        }
        SolverKind::ImplicitMidpoint => {
            let (iterations, residual) = implicit_step(model, t, y, params, h, true)?;
            let mut report = accept_fixed(h, state);
            report.iterations = Some(iterations);
            report.residual = Some(residual);
            Ok(report)
        }
    }
}

fn checked_derivative<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &[f64],
    p: &Params,
    out: &mut [f64],
    h: f64,
) -> Result<(), StepError> {
    model.derivative(t, y, p, out);
    if out.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(StepError::NonFinite { h })
    }
}

fn checked_state(y: &[f64], h: f64) -> Result<(), StepError> {
    if y.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(StepError::NonFinite { h })
    }
}

/// Maximum absolute value, rejecting NaN/infinity instead of letting
/// `f64::max` mask a non-finite residual.
fn finite_max_abs(values: &[f64]) -> Option<f64> {
    let mut max = 0.0_f64;
    for &value in values {
        if !value.is_finite() {
            return None;
        }
        max = max.max(value.abs());
    }
    Some(max)
}

fn accept_fixed(h: f64, state: &mut SolverState) -> StepReport {
    state.h_next = Some(h);
    state.accepted += 1;
    StepReport::fixed(h)
}

fn velocity_verlet<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    p: &Params,
    h: f64,
) -> Result<(), StepError> {
    let Some(nq) = model.second_order() else {
        return rk4(model, t, y, p, h);
    };
    let n = y.len();
    if n != 2 * nq {
        return rk4(model, t, y, p, h);
    }
    let mut out = y.to_vec();
    let mut dy = vec![0.0; n];
    checked_derivative(model, t, &out, p, &mut dy, h)?;
    for i in 0..nq {
        out[nq + i] += 0.5 * h * dy[nq + i];
    }
    checked_state(&out, h)?;
    for i in 0..nq {
        out[i] += h * out[nq + i];
    }
    checked_state(&out, h)?;
    checked_derivative(model, t + h, &out, p, &mut dy, h)?;
    for i in 0..nq {
        out[nq + i] += 0.5 * h * dy[nq + i];
    }
    checked_state(&out, h)?;
    y.copy_from_slice(&out);
    Ok(())
}

fn symplectic_euler<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    p: &Params,
    h: f64,
) -> Result<(), StepError> {
    let Some(nq) = model.second_order() else {
        return euler(model, t, y, p, h);
    };
    let n = y.len();
    if n != 2 * nq {
        return euler(model, t, y, p, h);
    }
    let mut out = y.to_vec();
    let mut dy = vec![0.0; n];
    checked_derivative(model, t, &out, p, &mut dy, h)?;
    for i in 0..nq {
        out[nq + i] += h * dy[nq + i];
    }
    checked_state(&out, h)?;
    for i in 0..nq {
        out[i] += h * out[nq + i];
    }
    checked_state(&out, h)?;
    y.copy_from_slice(&out);
    Ok(())
}

fn implicit_step<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    p: &Params,
    h: f64,
    midpoint: bool,
) -> Result<(u32, f64), StepError> {
    let n = y.len();
    if n == 0 {
        return Ok((0, 0.0));
    }
    checked_state(y, h)?;
    let mut z = y.to_vec();
    let mut f = vec![0.0; n];
    let mut f2 = vec![0.0; n];
    let mut base = vec![0.0; n];
    let mut jac = vec![vec![0.0; n]; n];
    let y_scale = y.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    let tolerance = 1e-10 * y_scale;

    let mut iterations = 0;
    let mut err = f64::INFINITY;
    for iteration in 0..MAX_NEWTON_ITERATIONS {
        iterations = iteration + 1;
        if midpoint {
            for i in 0..n {
                base[i] = 0.5 * (y[i] + z[i]);
            }
            checked_state(&base, h)?;
            checked_derivative(model, t + 0.5 * h, &base, p, &mut f, h)?;
        } else {
            checked_derivative(model, t + h, &z, p, &mut f, h)?;
        }
        let mut residual = vec![0.0; n];
        for i in 0..n {
            residual[i] = z[i] - y[i] - h * f[i];
        }
        // `f64::max` ignores NaN; check finiteness explicitly before the norm.
        let Some(current) = finite_max_abs(&residual) else {
            return Err(StepError::NonFinite { h });
        };
        err = current;
        if err <= tolerance {
            y.copy_from_slice(&z);
            return Ok((iterations, err));
        }
        for j in 0..n {
            let old = z[j];
            let eps = f64::EPSILON.sqrt() * old.abs().max(1.0);
            z[j] = old + eps;
            if midpoint {
                for i in 0..n {
                    base[i] = 0.5 * (y[i] + z[i]);
                }
                checked_derivative(model, t + 0.5 * h, &base, p, &mut f2, h)?;
            } else {
                checked_derivative(model, t + h, &z, p, &mut f2, h)?;
            }
            z[j] = old;
            let scale = if midpoint { 0.5 } else { 1.0 };
            for i in 0..n {
                jac[i][j] = if i == j { 1.0 } else { 0.0 } - h * scale * (f2[i] - f[i]) / eps;
            }
        }
        if !jac.iter().flatten().all(|v| v.is_finite()) {
            return Err(StepError::NonFinite { h });
        }
        let delta = num::solve_linear(jac.clone(), residual.iter().map(|v| -v).collect())?;
        for i in 0..n {
            z[i] += delta[i];
        }
        checked_state(&z, h)?;
    }

    // Never hand back an unconverged iterate as if it were a solution.
    Err(StepError::NewtonDidNotConverge {
        iterations,
        residual: err,
    })
}

fn euler<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    p: &Params,
    h: f64,
) -> Result<(), StepError> {
    let mut dy = vec![0.0; y.len()];
    checked_derivative(model, t, y, p, &mut dy, h)?;
    let mut out = y.to_vec();
    for (yi, di) in out.iter_mut().zip(dy) {
        *yi += h * di;
    }
    checked_state(&out, h)?;
    y.copy_from_slice(&out);
    Ok(())
}

fn rk4<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    p: &Params,
    h: f64,
) -> Result<(), StepError> {
    let n = y.len();
    let mut k1 = vec![0.0; n];
    let mut k2 = vec![0.0; n];
    let mut k3 = vec![0.0; n];
    let mut k4 = vec![0.0; n];
    let mut tmp = vec![0.0; n];

    checked_derivative(model, t, y, p, &mut k1, h)?;
    for i in 0..n {
        tmp[i] = y[i] + 0.5 * h * k1[i];
    }
    checked_state(&tmp, h)?;
    checked_derivative(model, t + 0.5 * h, &tmp, p, &mut k2, h)?;
    for i in 0..n {
        tmp[i] = y[i] + 0.5 * h * k2[i];
    }
    checked_state(&tmp, h)?;
    checked_derivative(model, t + 0.5 * h, &tmp, p, &mut k3, h)?;
    for i in 0..n {
        tmp[i] = y[i] + h * k3[i];
    }
    checked_state(&tmp, h)?;
    checked_derivative(model, t + h, &tmp, p, &mut k4, h)?;
    let mut out = y.to_vec();
    for i in 0..n {
        out[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    checked_state(&out, h)?;
    y.copy_from_slice(&out);
    Ok(())
}

/// Dormand-Prince 5(4) adaptive step.
///
/// The step is accepted only when the scaled error is at most one. Reaching
/// `min_dt` is *not* an acceptance condition: if the tolerance cannot be met,
/// this returns `StepError::ToleranceNotMet` and leaves `y` untouched.
fn rk45_adaptive<M: Model + ?Sized>(
    model: &M,
    t: f64,
    y: &mut [f64],
    p: &Params,
    cfg: &SolverConfig,
    state: &mut SolverState,
) -> Result<StepReport, StepError> {
    let n = y.len();
    let start_h = state.h_next.unwrap_or_else(|| cfg.clamped_dt());
    let mut h = start_h.clamp(cfg.min_dt, cfg.max_dt);
    let mut k = vec![vec![0.0; n]; 7];
    let mut trial = vec![0.0; n];
    let mut y5 = vec![0.0; n];
    let mut y4 = vec![0.0; n];
    let mut rejected_attempts = 0u32;

    loop {
        model.derivative(t, y, p, &mut k[0]);
        checked_state(&k[0], h)?;
        for i in 0..n {
            trial[i] = y[i] + h * (1.0 / 5.0) * k[0][i];
        }
        checked_state(&trial, h)?;
        model.derivative(t + h / 5.0, &trial, p, &mut k[1]);
        checked_state(&k[1], h)?;
        for i in 0..n {
            trial[i] = y[i] + h * (3.0 / 40.0 * k[0][i] + 9.0 / 40.0 * k[1][i]);
        }
        checked_state(&trial, h)?;
        model.derivative(t + 3.0 * h / 10.0, &trial, p, &mut k[2]);
        checked_state(&k[2], h)?;
        for i in 0..n {
            trial[i] = y[i]
                + h * (44.0 / 45.0 * k[0][i] - 56.0 / 15.0 * k[1][i] + 32.0 / 9.0 * k[2][i]);
        }
        checked_state(&trial, h)?;
        model.derivative(t + 4.0 * h / 5.0, &trial, p, &mut k[3]);
        checked_state(&k[3], h)?;
        for i in 0..n {
            trial[i] = y[i]
                + h * (19372.0 / 6561.0 * k[0][i] - 25360.0 / 2187.0 * k[1][i]
                    + 64448.0 / 6561.0 * k[2][i]
                    - 212.0 / 729.0 * k[3][i]);
        }
        checked_state(&trial, h)?;
        model.derivative(t + 8.0 * h / 9.0, &trial, p, &mut k[4]);
        checked_state(&k[4], h)?;
        for i in 0..n {
            trial[i] = y[i]
                + h * (9017.0 / 3168.0 * k[0][i] - 355.0 / 33.0 * k[1][i]
                    + 46732.0 / 5247.0 * k[2][i]
                    + 49.0 / 176.0 * k[3][i]
                    - 5103.0 / 18656.0 * k[4][i]);
        }
        checked_state(&trial, h)?;
        model.derivative(t + h, &trial, p, &mut k[5]);
        checked_state(&k[5], h)?;
        for i in 0..n {
            y5[i] = y[i]
                + h * (35.0 / 384.0 * k[0][i] + 500.0 / 1113.0 * k[2][i]
                    + 125.0 / 192.0 * k[3][i]
                    - 2187.0 / 6784.0 * k[4][i]
                    + 11.0 / 84.0 * k[5][i]);
        }
        checked_state(&y5, h)?;
        model.derivative(t + h, &y5, p, &mut k[6]);
        checked_state(&k[6], h)?;
        for i in 0..n {
            y4[i] = y[i]
                + h * (5179.0 / 57600.0 * k[0][i] + 7571.0 / 16695.0 * k[2][i]
                    + 393.0 / 640.0 * k[3][i]
                    - 92097.0 / 339200.0 * k[4][i]
                    + 187.0 / 2100.0 * k[5][i]
                    + 1.0 / 40.0 * k[6][i]);
        }
        checked_state(&y4, h)?;

        // Independent absolute and relative tolerances, evaluated at both the
        // old and new state so a large jump is not hidden by the old value.
        let mut err = 0.0_f64;
        for i in 0..n {
            let scale = cfg.atol + cfg.rtol * y[i].abs().max(y5[i].abs());
            if !scale.is_finite() || scale <= 0.0 {
                return Err(StepError::NonFinite { h });
            }
            let e = (y5[i] - y4[i]).abs() / scale.max(f64::MIN_POSITIVE);
            if !e.is_finite() {
                return Err(StepError::NonFinite { h });
            }
            err = err.max(e);
        }
        if !err.is_finite() {
            return Err(StepError::NonFinite { h });
        }

        if err <= 1.0 {
            y.copy_from_slice(&y5);
            // Grow cautiously; shrink immediately on rejection.
            let grow = if err == 0.0 {
                5.0
            } else {
                (0.9 * err.powf(-0.2)).clamp(1.0, 5.0)
            };
            let next_h = (h * grow).clamp(cfg.min_dt, cfg.max_dt);
            state.h_next = Some(next_h);
            state.accepted += 1;
            state.rejected += rejected_attempts as u64;
            return Ok(StepReport {
                h,
                next_h,
                accepted: true,
                rejected_attempts,
                iterations: None,
                residual: None,
            });
        }

        rejected_attempts += 1;
        if rejected_attempts >= MAX_RK45_REJECTIONS {
            return Err(StepError::ToleranceNotMet { h, error: err });
        }
        let shrink = (0.9 * err.powf(-0.2)).clamp(0.1, 0.5);
        let next_h = h * shrink;
        if next_h < cfg.min_dt {
            return Err(StepError::ToleranceNotMet { h, error: err });
        }
        h = next_h;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, ModelInfo, Observables, Params};

    struct Harmonic;

    impl Model for Harmonic {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.harmonic",
                name: "Harmonic",
                category: "test",
                description: "",
                state_names: &["x", "v"],
                params: &[],
            }
        }

        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0, 0.0]
        }

        fn derivative(&self, _t: f64, y: &[f64], _p: &Params, dy: &mut [f64]) {
            dy[0] = y[1];
            dy[1] = -y[0];
        }

        fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
            Observables::with_energy(0.5 * (y[0] * y[0] + y[1] * y[1]))
        }
    }

    /// Fast dynamics used to force an adaptive rejection failure.
    struct Fast;
    impl Model for Fast {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.fast",
                name: "Fast",
                category: "test",
                description: "",
                state_names: &["y"],
                params: &[],
            }
        }
        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0]
        }
        fn derivative(&self, _t: f64, y: &[f64], _p: &Params, dy: &mut [f64]) {
            dy[0] = 10.0 * y[0];
        }
    }

    /// `f(y) = [y1, y0]`; the implicit Euler Jacobian is singular at `h = 1`.
    struct Swap;
    impl Model for Swap {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.swap",
                name: "Swap",
                category: "test",
                description: "",
                state_names: &["a", "b"],
                params: &[],
            }
        }
        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0, 1.0]
        }
        fn derivative(&self, _t: f64, y: &[f64], _p: &Params, dy: &mut [f64]) {
            dy[0] = y[1];
            dy[1] = y[0];
        }
    }

    #[test]
    fn rk4_harmonic_keeps_energy() {
        let model = Harmonic;
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::Rk4,
            dt: 0.01,
            ..Default::default()
        };
        let mut y = model.initial(&p);
        let mut state = SolverState::default();
        let e0 = model.observables(0.0, &y, &p).energy.unwrap();
        let mut t = 0.0;
        for _ in 0..2000 {
            t += step(&model, t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        let e1 = model.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 1e-8, "energy drift {}", (e1 - e0).abs());
    }

    #[test]
    fn rk45_matches_rk4_reference() {
        let model = Harmonic;
        let p = Params::new();
        let mut y = model.initial(&p);
        let cfg = SolverConfig {
            kind: SolverKind::Rk45,
            dt: 0.01,
            rtol: 1e-9,
            atol: 1e-12,
            ..Default::default()
        };
        let mut state = SolverState::default();
        let mut t = 0.0;
        for _ in 0..200 {
            t += step(&model, t, &mut y, &p, &cfg, &mut state).unwrap().h;
        }
        let expected = (t).cos();
        assert!((y[0] - expected).abs() < 1e-5, "x={} expected={}", y[0], expected);
    }

    #[test]
    fn rk45_reuses_suggested_step_across_calls() {
        let model = Harmonic;
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::Rk45,
            dt: 0.001,
            rtol: 1e-6,
            atol: 1e-9,
            max_dt: 1.0,
            min_dt: 1e-9,
        };
        let mut y = model.initial(&p);
        let mut state = SolverState::default();
        let first = step(&model, 0.0, &mut y, &p, &cfg, &mut state).unwrap();
        assert_eq!(state.h_next, Some(first.next_h));
        let second = step(&model, first.h, &mut y, &p, &cfg, &mut state).unwrap();
        // The second call must start from the suggested step, not cfg.dt.
        assert!(second.h > cfg.dt * 2.0, "h={} dt={}", second.h, cfg.dt);
        assert_eq!(state.accepted, 2);
    }

    #[test]
    fn rk45_reports_tolerance_failure_instead_of_accepting() {
        let model = Fast;
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::Rk45,
            dt: 1.0,
            rtol: 1e-12,
            atol: 1e-15,
            min_dt: 1.0,
            max_dt: 1.0,
        };
        let mut y = model.initial(&p);
        let before = y.clone();
        let mut state = SolverState::default();
        match step(&model, 0.0, &mut y, &p, &cfg, &mut state) {
            Err(StepError::ToleranceNotMet { .. }) => {}
            other => panic!("expected tolerance failure, got {other:?}"),
        }
        assert_eq!(y, before, "a rejected step must not modify the state");
        assert_eq!(state.accepted, 0);
    }

    #[test]
    fn implicit_step_reports_convergence() {
        let model = Harmonic;
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::ImplicitEuler,
            dt: 0.01,
            ..Default::default()
        };
        let mut y = model.initial(&p);
        let mut state = SolverState::default();
        let report = step(&model, 0.0, &mut y, &p, &cfg, &mut state).unwrap();
        assert!(report.iterations.unwrap() > 0);
        assert!(report.residual.unwrap() < 1e-8);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn implicit_step_surfaces_singular_jacobian() {
        let model = Swap;
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::ImplicitEuler,
            dt: 1.0,
            min_dt: 1.0,
            max_dt: 1.0,
            ..Default::default()
        };
        let mut y = model.initial(&p);
        let before = y.clone();
        let mut state = SolverState::default();
        match step(&model, 0.0, &mut y, &p, &cfg, &mut state) {
            Err(StepError::LinearSolve(_)) | Err(StepError::NewtonDidNotConverge { .. }) => {}
            other => panic!("expected an explicit implicit-solver failure, got {other:?}"),
        }
        assert_eq!(y, before, "a failed implicit step must not modify the state");
    }

    struct NonFiniteDerivative;
    impl Model for NonFiniteDerivative {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.nonfinite",
                name: "Non-finite derivative",
                category: "test",
                description: "",
                state_names: &["x", "v"],
                params: &[],
            }
        }
        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0, 0.0]
        }
        fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
            dy.fill(f64::NAN);
        }
        fn second_order(&self) -> Option<usize> {
            Some(1)
        }
    }

    struct InfiniteDerivative;
    impl Model for InfiniteDerivative {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.infinite",
                name: "Infinite derivative",
                category: "test",
                description: "",
                state_names: &["x"],
                params: &[],
            }
        }
        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0]
        }
        fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
            dy[0] = f64::INFINITY;
        }
    }

    struct NanOnCall {
        calls: std::sync::atomic::AtomicUsize,
        at: usize,
    }
    impl Model for NanOnCall {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.nan_call",
                name: "NaN on call",
                category: "test",
                description: "",
                state_names: &["x"],
                params: &[],
            }
        }
        fn initial(&self, _p: &Params) -> Vec<f64> {
            vec![1.0]
        }
        fn derivative(&self, _t: f64, y: &[f64], _p: &Params, dy: &mut [f64]) {
            let call = self
                .calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            dy[0] = if call == self.at { f64::NAN } else { -y[0] };
        }
    }

    #[test]
    fn fixed_step_integrators_reject_non_finite_derivatives() {
        for kind in [
            SolverKind::Euler,
            SolverKind::Rk4,
            SolverKind::VelocityVerlet,
            SolverKind::SymplecticEuler,
        ] {
            let model = NonFiniteDerivative;
            let p = Params::new();
            let cfg = SolverConfig {
                kind,
                dt: 0.01,
                ..Default::default()
            };
            let mut y = model.initial(&p);
            let before = y.clone();
            let mut state = SolverState::default();
            let err = step(&model, 0.0, &mut y, &p, &cfg, &mut state).unwrap_err();
            assert!(
                matches!(err, StepError::NonFinite { .. }),
                "{kind:?}: {err}"
            );
            assert_eq!(y, before, "{kind:?} committed an invalid state");
        }
    }

    #[test]
    fn implicit_step_rejects_non_finite_residual() {
        let model = NonFiniteDerivative;
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::ImplicitEuler,
            dt: 0.01,
            ..Default::default()
        };
        let mut y = model.initial(&p);
        let before = y.clone();
        let mut state = SolverState::default();
        let err = step(&model, 0.0, &mut y, &p, &cfg, &mut state).unwrap_err();
        assert!(matches!(err, StepError::NonFinite { .. }), "{err}");
        assert_eq!(y, before);
    }

    #[test]
    fn rk45_rejects_infinite_derivative() {
        let model = InfiniteDerivative;
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::Rk45,
            dt: 0.01,
            ..Default::default()
        };
        let mut y = model.initial(&p);
        let before = y.clone();
        let mut state = SolverState::default();
        let err = step(&model, 0.0, &mut y, &p, &cfg, &mut state).unwrap_err();
        assert!(matches!(err, StepError::NonFinite { .. }), "{err}");
        assert_eq!(y, before);
    }

    #[test]
    fn rk45_rejects_nan_in_seventh_derivative() {
        let model = NanOnCall {
            calls: std::sync::atomic::AtomicUsize::new(0),
            at: 7,
        };
        let p = Params::new();
        let cfg = SolverConfig {
            kind: SolverKind::Rk45,
            dt: 0.01,
            ..Default::default()
        };
        let mut y = model.initial(&p);
        let before = y.clone();
        let mut state = SolverState::default();
        let err = step(&model, 0.0, &mut y, &p, &cfg, &mut state).unwrap_err();
        assert!(matches!(err, StepError::NonFinite { .. }), "{err}");
        assert_eq!(y, before);
    }

    #[test]
    fn rejects_invalid_solver_configuration() {
        assert!(SolverConfig::default().validate().is_ok());

        let mut cfg = SolverConfig::default();
        cfg.min_dt = 1.0;
        cfg.max_dt = 0.1;
        assert_eq!(cfg.validate(), Err(ConfigError::InvertedStepRange));
        assert!(cfg.clamped_dt() > 0.0);

        let mut cfg = SolverConfig::default();
        cfg.dt = 0.0;
        assert_eq!(cfg.validate(), Err(ConfigError::NonPositive("dt")));

        let mut cfg = SolverConfig::default();
        cfg.atol = 0.0;
        assert_eq!(cfg.validate(), Err(ConfigError::NonPositive("atol")));

        let mut cfg = SolverConfig::default();
        cfg.rtol = -1.0;
        assert_eq!(cfg.validate(), Err(ConfigError::NegativeTolerance("rtol")));

        let mut cfg = SolverConfig::default();
        cfg.dt = f64::NAN;
        assert_eq!(cfg.validate(), Err(ConfigError::NonFinite("dt")));

        let model = Harmonic;
        let p = Params::new();
        let mut y = model.initial(&p);
        let before = y.clone();
        let invalid = SolverConfig {
            min_dt: 1.0,
            max_dt: 0.1,
            ..Default::default()
        };
        let mut state = SolverState::default();
        let err = step(&model, 0.0, &mut y, &p, &invalid, &mut state).unwrap_err();
        assert!(matches!(err, StepError::InvalidConfig(_)), "{err}");
        assert_eq!(y, before);
    }
}
