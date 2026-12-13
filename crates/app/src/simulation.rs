//! Simulation workbench: model library, run controls, canvas, plots and
//! diagnostics. The numerical core lives in the `sim` crate.

use std::collections::VecDeque;

use egui::{Color32, FontId, Pos2, Rect, Stroke};
use sim::{
    Field2D, Frame, Model, ModelInfo, Observables, Palette, Recorder, SimulationPreset,
    SimulationSpec, SolverKind,
};

const TRAIL_CAP: usize = 2400;

pub struct Simulation {
    pub open: bool,
    model: Box<dyn Model>,
    custom: sim::models::custom::CustomOde,
    user_system: sim::models::user_system::UserSystem,
    gpu: Option<sim_gpu::NBodyGpu>,
    gpu_pending: Option<(f64, u32)>,
    pub spec: SimulationSpec,
    pub state: Vec<f64>,
    pub time: f64,
    pub steps: u64,
    pub solver_state: sim::SolverState,
    pub running: bool,
    pub speed: f64,
    pub accumulator: f64,
    pub recorder: Recorder,
    pub step_ms: f64,
    record_stride: u64,
    pub energy0: Option<f64>,
    pub trail: VecDeque<[f64; 3]>,
    pub plot_key: String,
    pub status: String,
    pub view3d: bool,
    pub yaw: f32,
    pub pitch: f32,
    pub ghost: Option<Frame>,
    pub snapshot: Option<(f64, Vec<f64>)>,
    pub csv_status: Option<String>,
    pub csv_status_at: Option<std::time::Instant>,
    pub sweep_param: String,
    pub sweep_metric: String,
    pub sweep_min: f64,
    pub sweep_max: f64,
    pub sweep_steps: u32,
    pub sweep_duration: f64,
    pub sweep_results: Vec<(f64, f64)>,
    pub stability: Option<String>,
    pub show_fft: bool,
    pub sweep2_x: String,
    pub sweep2_y: String,
    pub sweep2_x_min: f64,
    pub sweep2_x_max: f64,
    pub sweep2_y_min: f64,
    pub sweep2_y_max: f64,
    pub sweep2_n: u32,
    pub sweep2_duration: f64,
    pub sweep2_metric: String,
    pub sweep2_map: Option<SweepMap>,
    pub opt_param: String,
    pub opt_min: f64,
    pub opt_max: f64,
    pub opt_maximize: bool,
    pub opt_duration: f64,
    pub opt_metric: String,
    pub opt_result: Option<(f64, f64)>,
    pub unc_param: String,
    pub unc_sigma: f64,
    pub unc_samples: u32,
    pub unc_duration: f64,
    pub unc_metric: String,
    pub unc_result: Option<(f64, f64, f64, f64)>,
    pub unc_samples_ok: u32,
    pub unc_samples_failed: u32,
    pub fit_param: String,
    pub fit_target: f64,
    pub fit_min: f64,
    pub fit_max: f64,
    pub fit_duration: f64,
    pub fit_metric: String,
    pub fit_result: Option<(f64, f64)>,
}

pub struct SweepMap {
    pub x_param: String,
    pub y_param: String,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub values: Vec<f64>,
    pub metric: String,
    /// Grid points whose trajectory failed or did not reach the requested time.
    pub failed: u32,
}

#[derive(Clone, Debug)]
enum EvalError {
    Solver(String),
    StepLimit { time: f64, duration: f64 },
    Incomplete { time: f64, duration: f64 },
    NonFinite,
    MissingMetric(String),
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Solver(err) => write!(f, "solver failed: {err}"),
            Self::StepLimit { time, duration } => write!(
                f,
                "step limit reached at t={time:.6} of {duration:.6}"
            ),
            Self::Incomplete { time, duration } => write!(
                f,
                "trajectory stopped at t={time:.6} of {duration:.6}"
            ),
            Self::NonFinite => write!(f, "trajectory produced non-finite values"),
            Self::MissingMetric(metric) => write!(f, "metric '{metric}' is not available"),
        }
    }
}

#[derive(Debug)]
struct SimOutcome {
    obs: Observables,
}

impl Default for Simulation {
    fn default() -> Self {
        let model = sim::models::all_models()
            .into_iter()
            .next()
            .expect("at least one simulation model");
        let spec = SimulationSpec::new(model.as_ref(), 1);
        let state = spec.initial.clone();
        let mut recorder = Recorder::default();
        recorder.record(0.0, &model.observables(0.0, &state, &spec.params));
        Self {
            open: false,
            model,
            custom: sim::models::custom::CustomOde::default(),
            user_system: sim::models::user_system::UserSystem::default(),
            gpu: None,
            gpu_pending: None,
            spec,
            state,
            time: 0.0,
            steps: 0,
            solver_state: sim::SolverState::default(),
            running: false,
            speed: 1.0,
            accumulator: 0.0,
            recorder,
            step_ms: 0.0,
            record_stride: 1,
            energy0: None,
            trail: VecDeque::new(),
            plot_key: "energy".into(),
            status: "Ready".into(),
            view3d: false,
            yaw: 0.65,
            pitch: 0.35,
            ghost: None,
            snapshot: None,
            csv_status: None,
            csv_status_at: None,
            sweep_param: String::new(),
            sweep_metric: "energy".into(),
            sweep_min: 0.0,
            sweep_max: 2.0,
            sweep_steps: 10,
            sweep_duration: 2.0,
            sweep_results: Vec::new(),
            stability: None,
            show_fft: false,
            sweep2_x: String::new(),
            sweep2_y: String::new(),
            sweep2_x_min: 0.0,
            sweep2_x_max: 1.0,
            sweep2_y_min: 0.0,
            sweep2_y_max: 1.0,
            sweep2_n: 12,
            sweep2_duration: 1.0,
            sweep2_metric: String::new(),
            sweep2_map: None,
            opt_param: String::new(),
            opt_min: 0.0,
            opt_max: 1.0,
            opt_maximize: false,
            opt_duration: 1.0,
            opt_metric: String::new(),
            opt_result: None,
            unc_param: String::new(),
            unc_sigma: 0.1,
            unc_samples: 32,
            unc_duration: 1.0,
            unc_metric: String::new(),
            unc_result: None,
            unc_samples_ok: 0,
            unc_samples_failed: 0,
            fit_param: String::new(),
            fit_target: 0.0,
            fit_min: 0.0,
            fit_max: 1.0,
            fit_duration: 1.0,
            fit_metric: String::new(),
            fit_result: None,
        }
    }
}

impl Simulation {
    pub fn info(&self) -> ModelInfo {
        self.model.info()
    }

    pub fn attach_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.gpu = Some(sim_gpu::NBodyGpu::new(
            device,
            queue,
            sim::models::nbody_gpu::N,
        ));
        self.gpu_pending = None;
    }

    pub fn gpu_active(&self) -> bool {
        self.info().id == "mechanics.nbody_gpu" && self.gpu.is_some()
    }

    /// Collect a completed asynchronous GPU readback.
    ///
    /// With `blocking = false` this polls without waiting; with `blocking =
    /// true` it waits for the in-flight batch. Returns whether a batch was
    /// applied.
    fn collect_gpu_readback(&mut self, blocking: bool) -> Result<bool, String> {
        let Some((dt, steps)) = self.gpu_pending else {
            return Ok(false);
        };
        let mut buffer: Vec<f32> = self.state.iter().map(|v| *v as f32).collect();
        let ready = {
            let gpu = self.gpu.as_mut().ok_or("GPU backend is missing")?;
            if blocking {
                gpu.wait_readback(&mut buffer)?;
                true
            } else {
                gpu.try_readback(&mut buffer)?
            }
        };
        if !ready {
            return Ok(false);
        }
        self.state = buffer.into_iter().map(|v| v as f64).collect();
        self.time += dt * steps as f64;
        self.steps += steps as u64;
        self.accumulator -= dt * steps as f64;
        self.gpu_pending = None;
        self.record_sample();
        Ok(true)
    }

    pub fn apply_preset(&mut self, preset: &SimulationPreset) {
        self.running = false;
        self.set_model(preset.model_id);
        for (key, value) in preset.params {
            self.spec.params.set(key, *value);
        }
        self.spec.solver.dt = preset.dt;
        self.reset();
        self.status = format!("Loaded {}", preset.name);
    }

    pub fn set_model(&mut self, id: &str) {
        self.running = false;
        self.accumulator = 0.0;
        if id == "custom.system" {
            self.model = Box::new(self.user_system.clone());
            self.spec = SimulationSpec::new(self.model.as_ref(), self.spec.seed);
            self.spec.solver.kind = self.model.preferred_solver();
            self.spec.solver.dt = suggested_dt(id);
            self.record_stride = 1;
            self.reset();
            self.status = "Loaded Custom ODE system".into();
            return;
        }
        if id == "custom.ode" {
            self.model = Box::new(self.custom.clone());
            self.spec = SimulationSpec::new(self.model.as_ref(), self.spec.seed);
            self.spec.solver.kind = self.model.preferred_solver();
            self.spec.solver.dt = suggested_dt(id);
            self.record_stride = 1;
            self.reset();
            self.status = "Loaded Custom ODE system".into();
            return;
        }
        let Some(model) = sim::models::find_model(id) else {
            return;
        };
        self.model = model;
        self.spec = SimulationSpec::new(self.model.as_ref(), self.spec.seed);
        self.spec.solver.kind = self.model.preferred_solver();
        self.spec.solver.dt = suggested_dt(self.info().id);
        self.record_stride = suggested_record_stride(self.info().id);
        self.reset();
        self.status = format!("Loaded {}", self.info().name);
    }

    pub fn reset(&mut self) {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.discard_pending();
        }
        self.gpu_pending = None;
        self.spec.params.ensure_defaults(self.info().params);
        self.state = self.model.initial(&self.spec.params);
        self.spec.initial = self.state.clone();
        self.time = 0.0;
        self.steps = 0;
        self.solver_state.reset();
        self.accumulator = 0.0;
        self.trail.clear();
        self.recorder.clear();
        let obs = self.observables();
        self.energy0 = obs.energy;
        self.recorder.record(0.0, &obs);
        self.recorder.record_state(&self.state);
        self.plot_key = self
            .recorder
            .series_keys()
            .next()
            .cloned()
            .unwrap_or_default();
        self.push_trail();
        self.status = "Reset".into();
    }

    pub fn observables(&self) -> Observables {
        self.model.observables(self.time, &self.state, &self.spec.params)
    }

    pub fn frame(&self) -> Frame {
        self.model.render(self.time, &self.state, &self.spec.params)
    }

    pub fn step_once(&mut self) -> f64 {
        let cfg = self.spec.solver;
        self.step_once_with(&cfg)
    }

    /// Advance one step with an explicit configuration. The wall-clock
    /// accumulator uses this to cap adaptive steps to the remaining budget.
    fn step_once_with(&mut self, cfg: &sim::SolverConfig) -> f64 {
        let started = std::time::Instant::now();
        if let Err(err) = cfg.validate() {
            self.status = format!("Solver: {err}");
            self.running = false;
            return 0.0;
        }
        let h = if self.gpu_active() {
            if let Err(err) = self.collect_gpu_readback(true) {
                self.status = format!("GPU: {err}");
                self.running = false;
                return 0.0;
            }
            let dt = cfg.clamped_dt();
            let g = self.spec.params.get_or("G", 1.0) as f32;
            let soft = self.spec.params.get_or("softening", 0.012).powi(2) as f32;
            let mut state: Vec<f32> = self.state.iter().map(|v| *v as f32).collect();
            let result = self
                .gpu
                .as_mut()
                .expect("gpu active")
                .step(&mut state, dt as f32, g, soft, 1);
            if let Err(err) = result {
                self.status = format!("GPU: {err}");
                return 0.0;
            }
            self.state = state.iter().map(|v| *v as f64).collect();
            dt
        } else {
            match self.model.step(
                self.time,
                &mut self.state,
                &self.spec.params,
                cfg,
                &mut self.solver_state,
            ) {
                Ok(report) => report.h,
                Err(err) => {
                    self.status = format!("Solver: {err}");
                    self.running = false;
                    return 0.0;
                }
            }
        };
        self.time += h;
        self.steps += 1;
        self.record_sample();
        self.step_ms = started.elapsed().as_secs_f64() * 1000.0;
        h
    }

    fn record_sample(&mut self) {
        if self.record_stride > 1 && self.steps % self.record_stride != 0 {
            return;
        }
        let mut obs = self.observables();
        if self.state.len() <= 8 {
            let names = self.model.state_labels();
            for (i, value) in self.state.iter().enumerate() {
                let name = names.get(i).map(|s| s.as_str()).unwrap_or("state");
                if !obs.values.contains_key(name) {
                    obs.set(name, *value);
                }
            }
        }
        self.recorder.record(self.time, &obs);
        self.recorder.record_state(&self.state);
        if self.state.len() <= 32
            && !matches!(
                self.info().id.split('.').next(),
                Some("waves") | Some("thermo") | Some("fluids") | Some("quantum") | Some("statmech")
            )
        {
            self.push_trail();
        }
    }

    /// Advance by wall-clock time. The accumulator is the remaining
    /// simulation-time budget, not a count of configured timesteps, so an
    /// adaptive or model-limited step cannot make the simulation run faster
    /// or slower than real time.
    pub fn advance(&mut self, real_dt: f64) {
        if !self.running {
            return;
        }
        if let Err(err) = self.spec.solver.validate() {
            self.status = format!("Solver: {err}");
            self.running = false;
            return;
        }
        let dt = self.spec.solver.clamped_dt();
        self.accumulator += real_dt * self.speed;
        if self.gpu_active() {
            // Collect the previous batch without blocking, then enqueue the
            // next one. The CPU state trails the GPU by one batch instead of
            // stalling every frame on the readback.
            if let Err(err) = self.collect_gpu_readback(false) {
                self.status = format!("GPU: {err}");
                self.running = false;
                return;
            }
            if self.gpu_pending.is_some() {
                return;
            }
            let steps = (self.accumulator.max(0.0) / dt).floor() as u32;
            if steps == 0 {
                return;
            }
            let steps = steps.min(2000);
            let g = self.spec.params.get_or("G", 1.0) as f32;
            let soft = self.spec.params.get_or("softening", 0.012).powi(2) as f32;
            let state: Vec<f32> = self.state.iter().map(|v| *v as f32).collect();
            let result = self
                .gpu
                .as_mut()
                .expect("gpu active")
                .submit(&state, dt as f32, g, soft, steps);
            match result {
                Ok(()) => self.gpu_pending = Some((dt, steps)),
                Err(err) => {
                    self.status = format!("GPU: {err}");
                    self.running = false;
                }
            }
            return;
        }
        let mut guard = 0;
        while self.accumulator > 0.0 && guard < 2000 {
            let budget = self.accumulator;
            if budget < self.spec.solver.min_dt {
                // Wait for more wall time rather than taking a sub-minimum
                // step; leaving the budget in place preserves pacing.
                break;
            }
            let mut cfg = self.spec.solver;
            // Never let an adaptive or fixed step advance beyond the time we
            // have actually accumulated.
            cfg.max_dt = cfg.max_dt.min(budget);
            cfg.dt = cfg.dt.min(budget);
            let used = self.step_once_with(&cfg);
            if !used.is_finite() || used <= 0.0 {
                break;
            }
            // Keep any overrun as a negative budget: a model that insists on a
            // minimum step waits on the next frames instead of speeding up.
            self.accumulator -= used;
            guard += 1;
            if !self.running {
                break;
            }
        }
        if guard >= 2000 {
            self.status = "Simulation is behind real time".into();
        }
    }

    pub fn save_ghost(&mut self) {
        self.ghost = Some(self.frame());
        self.snapshot = Some((self.time, self.state.clone()));
        self.status = "Saved comparison A".into();
    }

    pub fn load_ghost(&mut self) {
        let Some((time, state)) = self.snapshot.clone() else {
            return;
        };
        self.running = false;
        self.time = time;
        self.state = state;
        self.accumulator = 0.0;
        self.recorder.clear();
        let obs = self.observables();
        self.recorder.record(self.time, &obs);
        self.recorder.record_state(&self.state);
        self.status = "Loaded comparison A".into();
    }

    pub fn export_report(&mut self) {
        let base = std::env::var_os("XDG_DATA_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/share"))
            })
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        let dir = base.join("modes-native").join("reports");
        if let Err(err) = std::fs::create_dir_all(&dir) {
            self.status = format!("Cannot create {}: {err}", dir.display());
            return;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = dir.join(format!("{}-{stamp}.json", self.info().id.replace('.', "-")));
        let info = self.info();
        let obs = self.observables();
        let report = serde_json::json!({
            "app": "modes-native 1.0.0",
            "model": {
                "id": info.id,
                "name": info.name,
                "category": info.category,
                "description": info.description,
            },
            "spec": self.spec,
            "state": self.state,
            "time": self.time,
            "steps": self.steps,
            "solver": self.spec.solver,
            "observables": {
                "energy": obs.energy,
                "momentum": obs.momentum,
                "values": obs.values,
            },
            "recorder_samples": self.recorder.len(),
        });
        match serde_json::to_string_pretty(&report) {
            Ok(json) => match std::fs::write(&path, json) {
                Ok(()) => self.status = format!("Saved report {}", path.display()),
                Err(err) => self.status = format!("Report failed: {err}"),
            },
            Err(err) => self.status = format!("Report serialization failed: {err}"),
        }
    }

    pub fn export_spec(&mut self) {
        let base = std::env::var_os("XDG_DATA_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/share"))
            })
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        let dir = base.join("modes-native").join("experiments");
        if let Err(err) = std::fs::create_dir_all(&dir) {
            self.status = format!("Cannot create {}: {err}", dir.display());
            return;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = dir.join(format!("{}-{stamp}.json", self.info().id.replace('.', "-")));
        match serde_json::to_string_pretty(&self.spec) {
            Ok(json) => match std::fs::write(&path, json) {
                Ok(()) => self.status = format!("Saved {}", path.display()),
                Err(err) => self.status = format!("Experiment save failed: {err}"),
            },
            Err(err) => self.status = format!("Experiment serialization failed: {err}"),
        }
    }

    pub fn export_csv(&mut self) {
        let base = std::env::var_os("XDG_DATA_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/share"))
            })
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        let dir = base.join("modes-native").join("simulations");
        if let Err(err) = std::fs::create_dir_all(&dir) {
            self.csv_status = Some(format!("Cannot create {}: {err}", dir.display()));
            return;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = dir.join(format!("{}-{stamp}.csv", self.info().id.replace('.', "-")));
        let keys: Vec<String> = self.recorder.series_keys().cloned().collect();
        let mut text = String::from("time");
        for key in &keys {
            text.push(',');
            text.push_str(key);
        }
        text.push('\n');
        let times = self.recorder.times();
        for (row, t) in times.iter().enumerate() {
            text.push_str(&format!("{t:.10}"));
            for key in &keys {
                let value = self
                    .recorder
                    .series(key)
                    .and_then(|v| v.get(row))
                    .copied()
                    .unwrap_or(f64::NAN);
                text.push_str(&format!(",{value:.10}"));
            }
            text.push('\n');
        }
        match std::fs::write(&path, text) {
            Ok(()) => {
                self.csv_status = Some(format!("Saved {}", path.display()));
                self.csv_status_at = Some(std::time::Instant::now());
            }
            Err(err) => {
                self.csv_status = Some(format!("CSV failed: {err}"));
                self.csv_status_at = Some(std::time::Instant::now());
            }
        }
    }

    pub fn run_sweep2(&mut self) {
        if self.sweep2_x.is_empty() || self.sweep2_y.is_empty() {
            return;
        }
        let n = self.sweep2_n.clamp(2, 40) as usize;
        let xs: Vec<f64> = (0..n)
            .map(|i| self.sweep2_x_min + (self.sweep2_x_max - self.sweep2_x_min) * i as f64 / (n - 1) as f64)
            .collect();
        let ys: Vec<f64> = (0..n)
            .map(|i| self.sweep2_y_min + (self.sweep2_y_max - self.sweep2_y_min) * i as f64 / (n - 1) as f64)
            .collect();
        let base = self.spec.params.clone();
        let duration = self.sweep2_duration.clamp(0.001, 30.0);
        let metric = if self.sweep2_metric.is_empty() {
            "energy".to_string()
        } else {
            self.sweep2_metric.clone()
        };
        let mut values = Vec::with_capacity(n * n);
        let mut failed = 0u32;
        for y in &ys {
            for x in &xs {
                let mut p = base.clone();
                p.set(&self.sweep2_x, *x);
                p.set(&self.sweep2_y, *y);
                let value = match self
                    .simulate(&p, duration)
                    .and_then(|outcome| Self::metric_value(&outcome.obs, &metric))
                {
                    Ok(value) => value,
                    Err(_) => {
                        failed += 1;
                        f64::NAN
                    }
                };
                values.push(value);
            }
        }
        self.sweep2_map = Some(SweepMap {
            x_param: self.sweep2_x.clone(),
            y_param: self.sweep2_y.clone(),
            xs,
            ys,
            values,
            metric,
            failed,
        });
        self.status = if failed > 0 {
            format!("2D sweep complete ({n}×{n}, {failed} failed)")
        } else {
            format!("2D sweep complete ({n}×{n})")
        };
    }

    /// Run a trajectory to exactly `duration` (within a small tolerance).
    ///
    /// A solver error, a non-finite state or a trajectory that stops early is
    /// an error, never a partial result.
    fn simulate(&self, params: &sim::Params, duration: f64) -> Result<SimOutcome, EvalError> {
        let model = self.make_model();
        let mut state = model.initial(params);
        if !state.iter().all(|v| v.is_finite()) {
            return Err(EvalError::NonFinite);
        }
        let epsilon = 1e-6 * duration.abs().max(1.0);
        let mut time = 0.0;
        let mut steps = 0u32;
        let mut solver_state = sim::SolverState::default();
        while time < duration - epsilon && steps < 200_000 {
            let remaining = duration - time;
            if remaining < self.spec.solver.min_dt {
                break;
            }
            let mut cfg = self.spec.solver;
            cfg.max_dt = cfg.max_dt.min(remaining);
            cfg.dt = cfg.dt.min(remaining);
            let report = model
                .step(time, &mut state, params, &cfg, &mut solver_state)
                .map_err(|err| EvalError::Solver(err.to_string()))?;
            if !report.h.is_finite() || report.h <= 0.0 {
                return Err(EvalError::Solver("solver returned an invalid step".into()));
            }
            time += report.h;
            steps += 1;
            if !state.iter().all(|v| v.is_finite()) {
                return Err(EvalError::NonFinite);
            }
        }
        if (time - duration).abs() > epsilon {
            return Err(if steps >= 200_000 {
                EvalError::StepLimit { time, duration }
            } else {
                EvalError::Incomplete { time, duration }
            });
        }
        let mut obs = model.observables(time, &state, params);
        let names = model.state_labels();
        for (i, value) in state.iter().enumerate() {
            let name = names.get(i).map(|s| s.as_str()).unwrap_or("state");
            if !obs.values.contains_key(name) {
                obs.set(name, *value);
            }
        }
        Ok(SimOutcome { obs })
    }

    fn metric_value(obs: &Observables, metric: &str) -> Result<f64, EvalError> {
        let value = if metric == "energy" {
            obs.energy
        } else {
            obs.values.get(metric).copied()
        };
        match value {
            Some(value) if value.is_finite() => Ok(value),
            Some(_) => Err(EvalError::NonFinite),
            None => Err(EvalError::MissingMetric(metric.to_string())),
        }
    }

    fn evaluate_point(
        &self,
        key: &str,
        value: f64,
        duration: f64,
        metric: &str,
    ) -> Result<f64, EvalError> {
        let mut p = self.spec.params.clone();
        p.set(key, value);
        let outcome = self.simulate(&p, duration)?;
        Self::metric_value(&outcome.obs, metric)
    }

    fn evaluate_or_report(
        &mut self,
        key: &str,
        value: f64,
        duration: f64,
        metric: &str,
        context: &str,
    ) -> Option<f64> {
        match self.evaluate_point(key, value, duration, metric) {
            Ok(value) => Some(value),
            Err(err) => {
                self.status = format!("{context} failed: {err}");
                None
            }
        }
    }

    pub fn run_optimize(&mut self) {
        if self.opt_param.is_empty() {
            return;
        }
        let metric = if self.opt_metric.is_empty() {
            "energy".to_string()
        } else {
            self.opt_metric.clone()
        };
        let duration = self.opt_duration.clamp(0.001, 30.0);
        let key = self.opt_param.clone();
        let mut lo = self.opt_min;
        let mut hi = self.opt_max;
        let phi = 0.618_033_988_749_895;
        let mut c = hi - phi * (hi - lo);
        let mut d = lo + phi * (hi - lo);
        let Some(mut fc) =
            self.evaluate_or_report(&key, c, duration, &metric, "Optimization")
        else {
            self.opt_result = None;
            return;
        };
        let Some(mut fd) =
            self.evaluate_or_report(&key, d, duration, &metric, "Optimization")
        else {
            self.opt_result = None;
            return;
        };
        let better = |a: f64, b: f64, maximize: bool| {
            if maximize {
                a > b
            } else {
                a < b
            }
        };
        for _ in 0..24 {
            if better(fc, fd, self.opt_maximize) {
                hi = d;
                d = c;
                fd = fc;
                c = hi - phi * (hi - lo);
                let Some(value) =
                    self.evaluate_or_report(&key, c, duration, &metric, "Optimization")
                else {
                    self.opt_result = None;
                    return;
                };
                fc = value;
            } else {
                lo = c;
                c = d;
                fc = fd;
                d = lo + phi * (hi - lo);
                let Some(value) =
                    self.evaluate_or_report(&key, d, duration, &metric, "Optimization")
                else {
                    self.opt_result = None;
                    return;
                };
                fd = value;
            }
        }
        let (x, f) = if better(fc, fd, self.opt_maximize) {
            (c, fc)
        } else {
            (d, fd)
        };
        self.opt_result = Some((x, f));
        self.status = format!("Optimized {} = {x:.6}", self.opt_param);
    }

    fn fit_objective(
        &mut self,
        value: f64,
        duration: f64,
        target: f64,
        metric: &str,
    ) -> Option<f64> {
        let key = self.fit_param.clone();
        self.evaluate_or_report(&key, value, duration, metric, "Fitting")
            .map(|measured| (measured - target).powi(2))
    }

    pub fn run_fit(&mut self) {
        if self.fit_param.is_empty() {
            return;
        }
        let metric = if self.fit_metric.is_empty() {
            "energy".to_string()
        } else {
            self.fit_metric.clone()
        };
        let duration = self.fit_duration.clamp(0.001, 30.0);
        let target = self.fit_target;
        let mut lo = self.fit_min;
        let mut hi = self.fit_max;
        let phi = 0.618_033_988_749_895;
        let mut c = hi - phi * (hi - lo);
        let mut d = lo + phi * (hi - lo);
        let Some(mut fc) = self.fit_objective(c, duration, target, &metric) else {
            self.fit_result = None;
            return;
        };
        let Some(mut fd) = self.fit_objective(d, duration, target, &metric) else {
            self.fit_result = None;
            return;
        };
        for _ in 0..24 {
            if fc < fd {
                hi = d;
                d = c;
                fd = fc;
                c = hi - phi * (hi - lo);
                let Some(value) = self.fit_objective(c, duration, target, &metric) else {
                    self.fit_result = None;
                    return;
                };
                fc = value;
            } else {
                lo = c;
                c = d;
                fc = fd;
                d = lo + phi * (hi - lo);
                let Some(value) = self.fit_objective(d, duration, target, &metric) else {
                    self.fit_result = None;
                    return;
                };
                fd = value;
            }
        }
        let (x, f) = if fc < fd { (c, fc) } else { (d, fd) };
        self.fit_result = Some((x, f.sqrt()));
        self.status = format!("Fitted {} = {x:.6}", self.fit_param);
    }

    pub fn run_uncertainty(&mut self) {
        if self.unc_param.is_empty() {
            return;
        }
        let metric = if self.unc_metric.is_empty() {
            "energy".to_string()
        } else {
            self.unc_metric.clone()
        };
        let center = self.spec.params.get_or(&self.unc_param, 0.0);
        let duration = self.unc_duration.clamp(0.001, 30.0);
        let n = self.unc_samples.clamp(2, 500);
        let mut rng = sim::Rng::new(self.spec.seed ^ 0x9e37_79b9);
        let mut values = Vec::new();
        let mut failed = 0u32;
        for _ in 0..n {
            let value = center + self.unc_sigma * rng.normal();
            match self.evaluate_point(&self.unc_param, value, duration, &metric) {
                Ok(metric) if metric.is_finite() => values.push(metric),
                _ => failed += 1,
            }
        }
        self.unc_samples_ok = values.len() as u32;
        self.unc_samples_failed = failed;
        if values.is_empty() {
            self.unc_result = None;
            self.status = format!("Monte Carlo: all {n} samples failed");
            return;
        }
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
            / (values.len().max(2) - 1) as f64;
        let std = var.sqrt();
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        self.unc_result = Some((mean, std, min, max));
        self.status = format!(
            "Monte Carlo: {} ok, {} failed",
            self.unc_samples_ok, self.unc_samples_failed
        );
    }

    fn make_model(&self) -> Box<dyn Model> {
        if self.info().id == "custom.ode" {
            return Box::new(self.custom.clone());
        }
        if self.info().id == "custom.system" {
            return Box::new(self.user_system.clone());
        }
        sim::models::find_model(self.info().id)
            .unwrap_or_else(|| sim::models::all_models().remove(0))
    }

    pub fn run_sweep(&mut self) {
        let key = self.sweep_param.clone();
        if key.is_empty() {
            return;
        }
        let metric = self.sweep_metric.clone();
        let base = self.spec.params.clone();
        let steps = self.sweep_steps.clamp(1, 200);
        let duration = self.sweep_duration.clamp(0.001, 60.0);
        let min = self.sweep_min;
        let max = self.sweep_max;
        let mut results = Vec::new();
        let mut failed = 0u32;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let value = min + (max - min) * t;
            let mut p = base.clone();
            p.set(&key, value);
            let result = match self
                .simulate(&p, duration)
                .and_then(|outcome| Self::metric_value(&outcome.obs, &metric))
            {
                Ok(result) => result,
                Err(_) => {
                    failed += 1;
                    f64::NAN
                }
            };
            results.push((value, result));
        }
        self.sweep_results = results;
        self.status = if failed > 0 {
            format!(
                "Swept {key} over {} points ({failed} failed)",
                steps + 1
            )
        } else {
            format!("Swept {key} over {} points", steps + 1)
        };
    }

    fn push_trail(&mut self) {
        let frame = self.frame();
        let point = frame
            .points
            .last()
            .map(|p| p.p)
            .or_else(|| frame.lines.last().map(|l| l.b))
            .or_else(|| frame.circles.last().map(|c| c.center));
        if let Some(p) = point {
            self.trail.push_back(p);
            if self.trail.len() > TRAIL_CAP {
                self.trail.pop_front();
            }
        }
    }
}

fn suggested_record_stride(id: &str) -> u64 {
    if id == "statmech.ising2d" {
        1
    } else if id.starts_with("quantum.")
        || id.starts_with("waves.")
        || id.starts_with("fluids.")
        || id.starts_with("thermo.")
        || id.starts_with("statmech.")
        || id == "mechanics.nbody_gpu"
        || id.starts_with("acoustics.")
        || id == "thermo.heat3d"
        || id.starts_with("geophysics.")
    {
        20
    } else {
        1
    }
}

fn suggested_dt(id: &str) -> f64 {
    if id.starts_with("quantum.") {
        0.00005
    } else if id.starts_with("waves.") || id.starts_with("fluids.") || id.starts_with("statmech.") {
        0.001
    } else if id.starts_with("thermo.") {
        0.002
    } else if id.starts_with("control.") {
        0.005
    } else if id.starts_with("acoustics.") {
        0.001
    } else if id.starts_with("nuclear.") {
        0.01
    } else if id.starts_with("plasma.") {
        0.005
    } else if id == "thermo.heat3d" {
        0.005
    } else if id.starts_with("geophysics.") {
        0.001
    } else if id.starts_with("multiphysics.") {
        0.005
    } else if id == "mechanics.nbody_gpu" {
        0.0005
    } else if id == "statmech.ising2d" {
        0.05
    } else {
        0.01
    }
}

pub fn show(root: &mut egui::Ui, sim: &mut Simulation) {
    egui::Panel::left("simulation_sidebar")
        .resizable(false)
        .exact_size(340.0)
        .show(root, |ui| {
            ui.add_space(4.0);
            egui::ScrollArea::vertical()
                .id_salt("sim_controls")
                .auto_shrink([false, false])
                .show(ui, |ui| controls(ui, sim));
        });
    egui::CentralPanel::default().show(root, |ui| {
        top_bar(ui, sim);
        ui.separator();
        canvas(ui, sim);
        ui.separator();
        plots(ui, sim);
    });
}

fn top_bar(ui: &mut egui::Ui, sim: &mut Simulation) {
    ui.horizontal(|ui| {
        let run_label = if sim.running { "Pause" } else { "Run" };
        if ui.button(run_label).clicked() {
            sim.running = !sim.running;
        }
        if ui.button("Step").clicked() {
            sim.running = false;
            sim.step_once();
        }
        if ui.button("Reset").clicked() {
            sim.reset();
        }
        ui.separator();
        ui.label("speed");
        ui.add(egui::Slider::new(&mut sim.speed, 0.05..=8.0).logarithmic(true));
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button("Save A").on_hover_text("Save the current state as comparison A").clicked() {
            sim.save_ghost();
        }
        if ui.button("Load A").on_hover_text("Restore comparison A").clicked() {
            sim.load_ghost();
        }
        if ui.button("Clear A").clicked() {
            sim.ghost = None;
            sim.snapshot = None;
        }
        if ui.button("CSV").on_hover_text("Export recorded time series").clicked() {
            sim.export_csv();
        }
        ui.separator();
        ui.checkbox(&mut sim.view3d, "3D");
        if sim.view3d {
            ui.add(egui::Slider::new(&mut sim.yaw, -3.14..=3.14).text("yaw"));
            ui.add(egui::Slider::new(&mut sim.pitch, -1.5..=1.5).text("pitch"));
        }
        ui.separator();
        ui.monospace(format!("t = {:.4}", sim.time));
        ui.monospace(format!("{} steps", sim.steps));
    });
    let status = sim
        .csv_status
        .as_ref()
        .filter(|_| sim.csv_status_at.map(|t| t.elapsed().as_secs_f32() < 6.0).unwrap_or(false))
        .cloned();
    ui.horizontal(|ui| {
        if let Some(msg) = status {
            ui.weak(msg);
            if ui.small_button("dismiss").clicked() {
                sim.csv_status = None;
                sim.csv_status_at = None;
            }
        } else {
            sim.csv_status = None;
            sim.csv_status_at = None;
            ui.weak(&sim.status);
        }
    });
}

fn controls(ui: &mut egui::Ui, sim: &mut Simulation) {
    let models = sim::models::all_models();
    let current = sim.info();
    let mut selected_preset: Option<&SimulationPreset> = None;
    let mut selected_model: Option<&'static str> = None;
    ui.horizontal(|ui| {
        ui.label("Model");
        egui::ComboBox::from_id_salt("sim_model")
            .selected_text(current.name)
            .width(240.0)
            .show_ui(ui, |ui| {
                ui.label("Featured experiments");
                for preset in sim::PRESETS {
                    if ui
                        .selectable_label(false, format!("* {}", preset.name))
                        .on_hover_text(format!("Load {}", preset.model_id))
                        .clicked()
                    {
                        selected_preset = Some(preset);
                    }
                }
                ui.separator();
                let mut categories: std::collections::BTreeMap<
                    &'static str,
                    Vec<ModelInfo>,
                > = std::collections::BTreeMap::new();
                for model in &models {
                    categories
                        .entry(model.info().category)
                        .or_default()
                        .push(model.info());
                }
                for (category, infos) in categories {
                    ui.weak(category);
                    for info in infos {
                        if ui
                            .selectable_label(info.id == current.id, info.name)
                            .on_hover_text(info.description)
                            .clicked()
                        {
                            selected_model = Some(info.id);
                        }
                    }
                }
            });
    });
    if let Some(preset) = selected_preset {
        sim.apply_preset(preset);
    } else if let Some(id) = selected_model {
        sim.set_model(id);
    }
    let current = sim.info();
    ui.weak(current.category);
    ui.label(current.description);

    ui.add_space(4.0);
    ui.strong("Parameters");
    let defs = current.params;
    for def in defs {
        let mut value = sim.spec.params.get_or(def.key, def.default);
        let response = ui.add(
            egui::Slider::new(&mut value, def.min..=def.max)
                .text(format!("{} ({})", def.label, def.unit))
                .step_by(def.step)
                .clamping(egui::SliderClamping::Never),
        );
        if response.changed() {
            sim.spec.params.set(def.key, def.clamp(value));
        }
    }

    if current.id == "custom.ode" {
        ui.add_space(4.0);
        ui.collapsing("Equations", |ui| {
            ui.weak("Six first-order ODEs. Use x y z w q r, time t, and parameters a…p.");
            for i in 0..6 {
                let mut text = sim.custom.exprs[i].clone();
                ui.horizontal(|ui| {
                    ui.monospace(format!("d{}/dt =", sim::models::custom::STATE_NAMES[i]));
                    if ui
                        .add(egui::TextEdit::singleline(&mut text).desired_width(210.0))
                        .changed()
                    {
                        sim.custom.set_expr(i, text);
                        sim.model = Box::new(sim.custom.clone());
                        sim.reset();
                    }
                });
            }
            if let Some(err) = &sim.custom.error {
                ui.colored_label(Color32::from_rgb(180, 50, 45), err);
            }
            if ui.button("Recompile").clicked() {
                sim.custom.recompile();
                sim.model = Box::new(sim.custom.clone());
                sim.reset();
            }
        });
    }

    if current.id == "custom.system" {
        ui.add_space(4.0);
        ui.collapsing("System definition", |ui| {
            ui.weak("First-order ODEs with named states. Parameters a…p and time t are available.");
            let mut dim = sim.user_system.names.len();
            if ui
                .add(egui::DragValue::new(&mut dim).range(1..=32).prefix("states "))
                .changed()
            {
                sim.user_system.set_dimension(dim);
                sim.model = Box::new(sim.user_system.clone());
                sim.reset();
            }
            let mut changed = false;
            for i in 0..sim.user_system.names.len() {
                let mut name = sim.user_system.names[i].clone();
                let mut expr = sim.user_system.exprs[i].clone();
                let mut init = sim.user_system.initial[i];
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::TextEdit::singleline(&mut name).desired_width(58.0))
                        .changed()
                    {
                        sim.user_system.set_name(i, name);
                        changed = true;
                    }
                    ui.monospace("'");
                    if ui
                        .add(egui::TextEdit::singleline(&mut expr).desired_width(130.0))
                        .changed()
                    {
                        sim.user_system.set_expr(i, expr);
                        changed = true;
                    }
                    if ui
                        .add(egui::DragValue::new(&mut init).speed(0.01).prefix("x0 "))
                        .changed()
                    {
                        sim.user_system.set_initial(i, init);
                        changed = true;
                    }
                });
            }
            if changed {
                sim.model = Box::new(sim.user_system.clone());
            }
            if let Some(err) = &sim.user_system.error {
                ui.colored_label(Color32::from_rgb(180, 50, 45), err);
            }
            if ui.button("Apply system").clicked() {
                sim.user_system.recompile();
                sim.model = Box::new(sim.user_system.clone());
                sim.reset();
            }
        });
    }

    ui.add_space(4.0);
    ui.collapsing("Solver", |ui| {
        let mut kind = sim.spec.solver.kind;
        egui::ComboBox::from_id_salt("sim_solver")
            .selected_text(kind.label())
            .show_ui(ui, |ui| {
                for k in [
                    SolverKind::Rk4,
                    SolverKind::Euler,
                    SolverKind::Rk45,
                    SolverKind::VelocityVerlet,
                    SolverKind::SymplecticEuler,
                    SolverKind::Leapfrog,
                    SolverKind::ImplicitEuler,
                    SolverKind::ImplicitMidpoint,
                ] {
                    ui.selectable_value(&mut kind, k, k.label());
                }
            });
        sim.spec.solver.kind = kind;
        ui.add(
            egui::DragValue::new(&mut sim.spec.solver.dt)
                .speed(0.001)
                .range(0.000001..=0.25)
                .prefix("dt "),
        );
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut sim.spec.solver.rtol)
                    .speed(1e-7)
                    .range(1e-12..=1e-2)
                    .prefix("rtol "),
            );
            ui.add(
                egui::DragValue::new(&mut sim.spec.solver.atol)
                    .speed(1e-10)
                    .range(1e-15..=1e-3)
                    .prefix("atol "),
            );
        });
    });

    ui.collapsing("Initial state", |ui| {
        let names = sim.model.state_labels();
        let mut init = sim.state.clone();
        for (i, value) in init.iter_mut().enumerate() {
            let label = names.get(i).map(|s| s.as_str()).unwrap_or("state");
            ui.horizontal(|ui| {
                ui.label(label);
                ui.add(egui::DragValue::new(value).speed(0.01));
            });
        }
        if ui.button("Apply initial state").clicked() {
            sim.state = init.clone();
            sim.spec.initial = init;
            sim.time = 0.0;
            sim.accumulator = 0.0;
            sim.recorder.clear();
            sim.trail.clear();
            let obs = sim.observables();
            sim.energy0 = obs.energy;
            sim.recorder.record(0.0, &obs);
            sim.recorder.record_state(&sim.state);
            sim.push_trail();
            sim.status = "Initial state applied".into();
        }
    });

    ui.collapsing("Diagnostics", |ui| {
        let obs = sim.observables();
        ui.monospace(format!("t = {:.6}", sim.time));
        ui.monospace(format!("steps = {}", sim.steps));
        ui.monospace(format!("step = {:.3} ms", sim.step_ms));
        if sim.info().id == "mechanics.nbody_gpu" {
            ui.monospace(if sim.gpu_active() {
                "compute = GPU"
            } else {
                "compute = CPU fallback"
            });
        }
        if let Some(e) = obs.energy {
            ui.monospace(format!("energy = {:.8}", e));
            if let Some(e0) = sim.energy0 {
                ui.monospace(format!("Δenergy = {:+.3e}", e - e0));
            }
        }
        if let Some(p) = obs.momentum {
            ui.monospace(format!("p = ({:.4}, {:.4}, {:.4})", p[0], p[1], p[2]));
        }
        if ui.button("Analyze current state").clicked() {
            let model = sim.model.as_ref();
            let p = &sim.spec.params;
            let jac = sim::analysis::jacobian(model, sim.time, &sim.state, p);
            let mut text = String::new();
            if sim.state.len() == 2 {
                let eig = sim::analysis::eigen_2x2(
                    jac[0][0], jac[0][1], jac[1][0], jac[1][1],
                );
                text.push_str(&format!(
                    "type: {}\nλ1 = {:.4}{:+.4}i\nλ2 = {:.4}{:+.4}i",
                    sim::analysis::classify_2d(eig),
                    eig[0].0,
                    eig[0].1,
                    eig[1].0,
                    eig[1].1
                ));
                if let Some(eq) =
                    sim::analysis::equilibrium(model, sim.time, &sim.state, p, 1e-9, 30)
                {
                    text.push_str(&format!("\nequilibrium = ({:.6}, {:.6})", eq[0], eq[1]));
                }
            } else {
                text.push_str(&format!("state dimension {}\nJacobian computed", sim.state.len()));
            }
            sim.stability = Some(text);
        }
        if let Some(text) = &sim.stability {
            for line in text.lines() {
                ui.monospace(line);
            }
        }
        for (key, value) in &obs.values {
            ui.monospace(format!("{key} = {value:.6}"));
        }
    });

    ui.collapsing("Parameter sweep", |ui| {
        let defs = current.params;
        if sim.sweep_param.is_empty() {
            if let Some(def) = defs.first() {
                sim.sweep_param = def.key.to_string();
                sim.sweep_min = def.min;
                sim.sweep_max = def.max;
            }
        }
        ui.horizontal(|ui| {
            ui.label("parameter");
            egui::ComboBox::from_id_salt("sweep_param")
                .selected_text(if sim.sweep_param.is_empty() {
                    "—".to_string()
                } else {
                    sim.sweep_param.clone()
                })
                .show_ui(ui, |ui| {
                    for def in defs {
                        if ui
                            .selectable_value(
                                &mut sim.sweep_param,
                                def.key.to_string(),
                                def.label,
                            )
                            .clicked()
                        {
                            sim.sweep_min = def.min;
                            sim.sweep_max = def.max;
                        }
                    }
                });
        });
        let mut keys: Vec<String> = sim.recorder.series_keys().cloned().collect();
        if keys.is_empty() {
            keys.push("energy".into());
        }
        if sim.sweep_metric.is_empty() {
            sim.sweep_metric = keys[0].clone();
        }
        ui.horizontal(|ui| {
            ui.label("metric");
            egui::ComboBox::from_id_salt("sweep_metric")
                .selected_text(sim.sweep_metric.clone())
                .show_ui(ui, |ui| {
                    for key in &keys {
                        ui.selectable_value(&mut sim.sweep_metric, key.clone(), key);
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut sim.sweep_min).speed(0.01).prefix("min "));
            ui.add(egui::DragValue::new(&mut sim.sweep_max).speed(0.01).prefix("max "));
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut sim.sweep_steps).range(1..=200).prefix("points "));
            ui.add(egui::DragValue::new(&mut sim.sweep_duration).speed(0.05).range(0.001..=60.0).prefix("duration "));
        });
        if ui.button("Run sweep").clicked() {
            sim.run_sweep();
        }
        if !sim.sweep_results.is_empty() {
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for (_, value) in &sim.sweep_results {
                if value.is_finite() {
                    min = min.min(*value);
                    max = max.max(*value);
                }
            }
            for (param, value) in sim.sweep_results.iter().take(12) {
                ui.monospace(format!("{param:>10.4} → {value:.6}"));
            }
            if sim.sweep_results.len() > 12 {
                ui.weak(format!("… {}", sim.sweep_results.len()));
            }
            if min.is_finite() {
                ui.weak(format!("range [{min:.4e}, {max:.4e}]"));
            }
        }
    });

    ui.separator();
    ui.collapsing("2D parameter map", |ui| {
        let defs = current.params;
        if sim.sweep2_x.is_empty() {
            if let Some(def) = defs.first() {
                sim.sweep2_x = def.key.to_string();
                sim.sweep2_x_min = def.min;
                sim.sweep2_x_max = def.max;
            }
        }
        if sim.sweep2_y.is_empty() {
            if let Some(def) = defs.get(1).or_else(|| defs.first()) {
                sim.sweep2_y = def.key.to_string();
                sim.sweep2_y_min = def.min;
                sim.sweep2_y_max = def.max;
            }
        }
        ui.horizontal(|ui| {
            ui.label("x");
            egui::ComboBox::from_id_salt("sweep2_x")
                .selected_text(if sim.sweep2_x.is_empty() {
                    "—".to_string()
                } else {
                    sim.sweep2_x.clone()
                })
                .show_ui(ui, |ui| {
                    for def in defs {
                        if ui
                            .selectable_value(&mut sim.sweep2_x, def.key.to_string(), def.label)
                            .clicked()
                        {
                            sim.sweep2_x_min = def.min;
                            sim.sweep2_x_max = def.max;
                        }
                    }
                });
            ui.label("y");
            egui::ComboBox::from_id_salt("sweep2_y")
                .selected_text(if sim.sweep2_y.is_empty() {
                    "—".to_string()
                } else {
                    sim.sweep2_y.clone()
                })
                .show_ui(ui, |ui| {
                    for def in defs {
                        if ui
                            .selectable_value(&mut sim.sweep2_y, def.key.to_string(), def.label)
                            .clicked()
                        {
                            sim.sweep2_y_min = def.min;
                            sim.sweep2_y_max = def.max;
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut sim.sweep2_x_min).speed(0.01).prefix("xmin "));
            ui.add(egui::DragValue::new(&mut sim.sweep2_x_max).speed(0.01).prefix("xmax "));
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut sim.sweep2_y_min).speed(0.01).prefix("ymin "));
            ui.add(egui::DragValue::new(&mut sim.sweep2_y_max).speed(0.01).prefix("ymax "));
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut sim.sweep2_n).range(2..=40).prefix("n "));
            ui.add(egui::DragValue::new(&mut sim.sweep2_duration).speed(0.05).range(0.001..=30.0).prefix("duration "));
        });
        let mut keys: Vec<String> = sim.recorder.series_keys().cloned().collect();
        if keys.is_empty() {
            keys.push("energy".into());
        }
        if sim.sweep2_metric.is_empty() {
            sim.sweep2_metric = keys[0].clone();
        }
        ui.horizontal(|ui| {
            ui.label("metric");
            egui::ComboBox::from_id_salt("sweep2_metric")
                .selected_text(sim.sweep2_metric.clone())
                .show_ui(ui, |ui| {
                    for key in &keys {
                        ui.selectable_value(&mut sim.sweep2_metric, key.clone(), key);
                    }
                });
        });
        if ui.button("Run 2D map").clicked() {
            sim.run_sweep2();
        }
    });

    if ui.button("Save experiment").clicked() {
        sim.export_spec();
    }
    if ui.button("Save report").clicked() {
        sim.export_report();
    }
    ui.collapsing("Optimization", |ui| {
        let defs = current.params;
        if sim.opt_param.is_empty() {
            if let Some(def) = defs.first() {
                sim.opt_param = def.key.to_string();
                sim.opt_min = def.min;
                sim.opt_max = def.max;
            }
        }
        ui.horizontal(|ui| {
            ui.label("parameter");
            egui::ComboBox::from_id_salt("opt_param")
                .selected_text(sim.opt_param.clone())
                .show_ui(ui, |ui| {
                    for def in defs {
                        if ui
                            .selectable_value(&mut sim.opt_param, def.key.to_string(), def.label)
                            .clicked()
                        {
                            sim.opt_min = def.min;
                            sim.opt_max = def.max;
                        }
                    }
                });
            ui.checkbox(&mut sim.opt_maximize, "maximize");
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut sim.opt_min).speed(0.01).prefix("min "));
            ui.add(egui::DragValue::new(&mut sim.opt_max).speed(0.01).prefix("max "));
            ui.add(egui::DragValue::new(&mut sim.opt_duration).speed(0.05).range(0.001..=30.0).prefix("duration "));
        });
        let mut keys: Vec<String> = sim.recorder.series_keys().cloned().collect();
        if keys.is_empty() {
            keys.push("energy".into());
        }
        if sim.opt_metric.is_empty() {
            sim.opt_metric = keys[0].clone();
        }
        ui.horizontal(|ui| {
            ui.label("metric");
            egui::ComboBox::from_id_salt("opt_metric")
                .selected_text(sim.opt_metric.clone())
                .show_ui(ui, |ui| {
                    for key in &keys {
                        ui.selectable_value(&mut sim.opt_metric, key.clone(), key);
                    }
                });
        });
        if ui.button("Optimize").clicked() {
            sim.run_optimize();
        }
        if let Some((x, f)) = sim.opt_result {
            ui.monospace(format!("best {:.6} → {:.6e}", x, f));
        }
    });

    ui.collapsing("Uncertainty", |ui| {
        let defs = current.params;
        if sim.unc_param.is_empty() {
            if let Some(def) = defs.first() {
                sim.unc_param = def.key.to_string();
            }
        }
        ui.horizontal(|ui| {
            ui.label("parameter");
            egui::ComboBox::from_id_salt("unc_param")
                .selected_text(sim.unc_param.clone())
                .show_ui(ui, |ui| {
                    for def in defs {
                        ui.selectable_value(&mut sim.unc_param, def.key.to_string(), def.label);
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut sim.unc_sigma).speed(0.005).prefix("σ "));
            ui.add(egui::DragValue::new(&mut sim.unc_samples).range(2..=500).prefix("samples "));
            ui.add(egui::DragValue::new(&mut sim.unc_duration).speed(0.05).range(0.001..=30.0).prefix("duration "));
        });
        let mut keys: Vec<String> = sim.recorder.series_keys().cloned().collect();
        if keys.is_empty() {
            keys.push("energy".into());
        }
        if sim.unc_metric.is_empty() {
            sim.unc_metric = keys[0].clone();
        }
        ui.horizontal(|ui| {
            ui.label("metric");
            egui::ComboBox::from_id_salt("unc_metric")
                .selected_text(sim.unc_metric.clone())
                .show_ui(ui, |ui| {
                    for key in &keys {
                        ui.selectable_value(&mut sim.unc_metric, key.clone(), key);
                    }
                });
        });
        if ui.button("Run Monte Carlo").clicked() {
            sim.run_uncertainty();
        }
        if let Some((mean, std, min, max)) = sim.unc_result {
            ui.monospace(format!("mean {mean:.6e}  σ {std:.6e}"));
            ui.monospace(format!("range [{min:.4e}, {max:.4e}]"));
        }
        if sim.unc_samples_failed > 0 {
            ui.colored_label(
                Color32::from_rgb(180, 50, 45),
                format!(
                    "{} of {} samples failed",
                    sim.unc_samples_failed,
                    sim.unc_samples_ok + sim.unc_samples_failed
                ),
            );
        }
    });

    ui.collapsing("Parameter fitting", |ui| {
        let defs = current.params;
        if sim.fit_param.is_empty() {
            if let Some(def) = defs.first() {
                sim.fit_param = def.key.to_string();
                sim.fit_min = def.min;
                sim.fit_max = def.max;
            }
        }
        ui.horizontal(|ui| {
            ui.label("parameter");
            egui::ComboBox::from_id_salt("fit_param")
                .selected_text(sim.fit_param.clone())
                .show_ui(ui, |ui| {
                    for def in defs {
                        if ui
                            .selectable_value(&mut sim.fit_param, def.key.to_string(), def.label)
                            .clicked()
                        {
                            sim.fit_min = def.min;
                            sim.fit_max = def.max;
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut sim.fit_min).speed(0.01).prefix("min "));
            ui.add(egui::DragValue::new(&mut sim.fit_max).speed(0.01).prefix("max "));
            ui.add(egui::DragValue::new(&mut sim.fit_target).speed(0.01).prefix("target "));
            ui.add(egui::DragValue::new(&mut sim.fit_duration).speed(0.05).range(0.001..=30.0).prefix("duration "));
        });
        let mut keys: Vec<String> = sim.recorder.series_keys().cloned().collect();
        if keys.is_empty() {
            keys.push("energy".into());
        }
        if sim.fit_metric.is_empty() {
            sim.fit_metric = keys[0].clone();
        }
        ui.horizontal(|ui| {
            ui.label("metric");
            egui::ComboBox::from_id_salt("fit_metric")
                .selected_text(sim.fit_metric.clone())
                .show_ui(ui, |ui| {
                    for key in &keys {
                        ui.selectable_value(&mut sim.fit_metric, key.clone(), key);
                    }
                });
        });
        if ui.button("Fit parameter").clicked() {
            sim.run_fit();
        }
        if let Some((x, err)) = sim.fit_result {
            ui.monospace(format!("best {:.6}  |error| {:.6e}", x, err));
        }
    });

    if ui.button("Copy simulation spec").clicked() {
        if let Ok(json) = serde_json::to_string_pretty(&sim.spec) {
            ui.ctx().copy_text(json);
            sim.status = "Spec copied to clipboard".into();
        }
    }
}

fn project3(p: [f64; 3], yaw: f32, pitch: f32) -> [f64; 2] {
    let (sy, cy) = (yaw as f64).sin_cos();
    let (sp, cp) = (pitch as f64).sin_cos();
    let x = p[0] * cy - p[1] * sy;
    let y = p[0] * sy + p[1] * cy;
    [x, y * cp - p[2] * sp]
}

fn expand(min: &mut [f64; 2], max: &mut [f64; 2], q: [f64; 2]) {
    if q[0].is_finite() {
        min[0] = min[0].min(q[0]);
        max[0] = max[0].max(q[0]);
    }
    if q[1].is_finite() {
        min[1] = min[1].min(q[1]);
        max[1] = max[1].max(q[1]);
    }
}

fn canvas(ui: &mut egui::Ui, sim: &Simulation) {
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), (ui.available_height() - 220.0).max(240.0)),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, Color32::from_rgb(252, 253, 253));
    let project = |p: [f64; 3]| -> [f64; 2] {
        if sim.view3d {
            project3(p, sim.yaw, sim.pitch)
        } else {
            [p[0], p[1]]
        }
    };

    let frame = sim.frame();
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    if let Some((bmin, bmax)) = frame.bounds {
        for x in [bmin[0], bmax[0]] {
            for y in [bmin[1], bmax[1]] {
                for z in [bmin[2], bmax[2]] {
                    expand(&mut min, &mut max, project([x, y, z]));
                }
            }
        }
    }
    for p in &frame.points {
        expand(&mut min, &mut max, project(p.p));
    }
    for line in &frame.lines {
        expand(&mut min, &mut max, project(line.a));
        expand(&mut min, &mut max, project(line.b));
    }
    for circle in &frame.circles {
        expand(
            &mut min,
            &mut max,
            project([circle.center[0] - circle.radius, circle.center[1] - circle.radius, circle.center[2]]),
        );
        expand(
            &mut min,
            &mut max,
            project([circle.center[0] + circle.radius, circle.center[1] + circle.radius, circle.center[2]]),
        );
    }
    if let Some(ghost) = &sim.ghost {
        for line in &ghost.lines {
            expand(&mut min, &mut max, project(line.a));
            expand(&mut min, &mut max, project(line.b));
        }
        for p in &ghost.points {
            expand(&mut min, &mut max, project(p.p));
        }
    }
    for p in &sim.trail {
        expand(&mut min, &mut max, project(*p));
    }
    if !min[0].is_finite() || !min[1].is_finite() {
        min = [-1.0, -1.0];
        max = [1.0, 1.0];
    }
    if min[0] >= max[0] {
        min[0] = -1.0;
        max[0] = 1.0;
    }
    if min[1] >= max[1] {
        min[1] = -1.0;
        max[1] = 1.0;
    }
    let pad = 0.08 * (max[1] - min[1]).max(max[0] - min[0]).max(1e-6);
    min[0] -= pad;
    min[1] -= pad;
    max[0] += pad;
    max[1] += pad;
    let map = |p: [f64; 3]| -> Pos2 {
        let q = project(p);
        let x = rect.left() + ((q[0] - min[0]) / (max[0] - min[0]).max(1e-12)) as f32 * rect.width();
        let y = rect.bottom() - ((q[1] - min[1]) / (max[1] - min[1]).max(1e-12)) as f32 * rect.height();
        Pos2::new(x, y)
    };

    let origin = map([0.0, 0.0, 0.0]);
    painter.line_segment(
        [Pos2::new(rect.left(), origin.y), Pos2::new(rect.right(), origin.y)],
        Stroke::new(1.0, Color32::from_gray(210)),
    );
    painter.line_segment(
        [Pos2::new(origin.x, rect.top()), Pos2::new(origin.x, rect.bottom())],
        Stroke::new(1.0, Color32::from_gray(210)),
    );

    if sim.trail.len() >= 2 {
        let pts: Vec<Pos2> = sim.trail.iter().map(|p| map(*p)).collect();
        painter.add(egui::Shape::line(
            pts,
            Stroke::new(1.2, Color32::from_rgb(80, 130, 190)),
        ));
    }

    if let Some(ghost) = &sim.ghost {
        let gray = Color32::from_rgba_unmultiplied(90, 90, 100, 150);
        for line in &ghost.lines {
            painter.line_segment([map(line.a), map(line.b)], Stroke::new(1.0, gray));
        }
        for p in &ghost.points {
            painter.circle_filled(map(p.p), 2.5, gray);
        }
    }

    for field in &frame.fields {
        draw_field(&painter, field, &map);
    }
    for line in &frame.lines {
        painter.line_segment([map(line.a), map(line.b)], Stroke::new(line.width, color(line.color)));
    }
    for arrow in &frame.arrows {
        let a = map(arrow.from);
        let b = map(arrow.to);
        painter.line_segment([a, b], Stroke::new(arrow.width, color(arrow.color)));
        let dir = b - a;
        let l = dir.length();
        if l > 4.0 {
            let u = dir / l;
            let n = egui::vec2(-u.y, u.x);
            let h = (l * 0.25).min(8.0);
            painter.line_segment([b, b - u * h + n * h * 0.5], Stroke::new(arrow.width, color(arrow.color)));
            painter.line_segment([b, b - u * h - n * h * 0.5], Stroke::new(arrow.width, color(arrow.color)));
        }
    }
    for circle in &frame.circles {
        let c = map(circle.center);
        let r = (circle.radius / (max[0] - min[0]).max(1e-12) * rect.width() as f64) as f32;
        if circle.filled {
            painter.circle_filled(c, r.max(1.0), color(circle.color));
        } else {
            painter.circle_stroke(c, r.max(1.0), Stroke::new(1.5, color(circle.color)));
        }
    }
    for point in &frame.points {
        painter.circle_filled(map(point.p), point.size, color(point.color));
    }
    for label in &frame.labels {
        painter.text(
            map(label.p) + egui::vec2(6.0, -6.0),
            egui::Align2::LEFT_BOTTOM,
            &label.text,
            FontId::proportional(12.0),
            color(label.color),
        );
    }
}

fn plots(ui: &mut egui::Ui, sim: &mut Simulation) {
    ui.horizontal(|ui| {
        ui.strong("Time series");
        let keys: Vec<String> = sim.recorder.series_keys().cloned().collect();
        egui::ComboBox::from_id_salt("sim_plot")
            .selected_text(if sim.plot_key.is_empty() {
                "—".to_string()
            } else {
                sim.plot_key.clone()
            })
            .show_ui(ui, |ui| {
                for key in keys {
                    ui.selectable_value(&mut sim.plot_key, key.clone(), key);
                }
            });
        ui.weak(format!("{} samples", sim.recorder.len()));
        ui.checkbox(&mut sim.show_fft, "FFT");
    });
    let height = 180.0;
    let (rect, _) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), height),
        egui::Sense::hover(),
    );
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, Color32::from_rgb(252, 253, 253));
    painter.rect_stroke(
        rect,
        0.0,
        Stroke::new(1.0, Color32::from_gray(220)),
        egui::StrokeKind::Inside,
    );
    if sim.recorder.series(&sim.plot_key).is_none() {
        if let Some(key) = sim.recorder.series_keys().next().cloned() {
            sim.plot_key = key;
        }
    }
    let Some(series) = sim.recorder.series(&sim.plot_key) else {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "No data yet",
            FontId::proportional(14.0),
            Color32::GRAY,
        );
        return;
    };
    let times = sim.recorder.times();
    if series.len() < 2 || times.len() < 2 {
        return;
    }
    if sim.show_fft {
        draw_fft(&painter, rect, series, &sim.plot_key);
        return;
    }
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for v in series {
        if v.is_finite() {
            ymin = ymin.min(*v);
            ymax = ymax.max(*v);
        }
    }
    if !ymin.is_finite() || !ymax.is_finite() {
        return;
    }
    if (ymax - ymin).abs() < 1e-12 {
        ymin -= 1.0;
        ymax += 1.0;
    }
    let t0 = times.front().copied().unwrap_or(0.0);
    let t1 = times.back().copied().unwrap_or(1.0);
    let map = |t: f64, v: f64| -> Pos2 {
        let x = rect.left()
            + ((t - t0) / (t1 - t0).max(1e-12)) as f32 * rect.width();
        let y = rect.bottom()
            - ((v - ymin) / (ymax - ymin).max(1e-12)) as f32 * rect.height();
        Pos2::new(x, y)
    };
    let n = times.len().min(series.len());
    let stride = (n / 2400).max(1);
    let pts: Vec<Pos2> = times
        .iter()
        .zip(series.iter())
        .filter(|(_, v)| v.is_finite())
        .step_by(stride)
        .map(|(t, v)| map(*t, *v))
        .collect();
    if pts.len() >= 2 {
        painter.add(egui::Shape::line(
            pts,
            Stroke::new(1.4, Color32::from_rgb(60, 120, 180)),
        ));
    }
    painter.text(
        rect.left_top() + egui::vec2(6.0, 4.0),
        egui::Align2::LEFT_TOP,
        format!("{}  [{:.3e}, {:.3e}]", sim.plot_key, ymin, ymax),
        FontId::proportional(12.0),
        Color32::from_gray(90),
    );
    if let Some(map) = &sim.sweep2_map {
        ui.add_space(6.0);
        if map.failed > 0 {
            ui.colored_label(
                Color32::from_rgb(180, 50, 45),
                format!("{} grid points failed", map.failed),
            );
        }
        draw_sweep_map(ui, map);
    }
}

fn draw_sweep_map(ui: &mut egui::Ui, map: &SweepMap) {
    let n = map.xs.len().max(map.ys.len());
    if n < 2 || map.values.len() < map.xs.len() * map.ys.len() {
        return;
    }
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 220.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, Color32::from_rgb(250, 251, 252));
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for v in &map.values {
        if v.is_finite() {
            min = min.min(*v);
            max = max.max(*v);
        }
    }
    if !min.is_finite() {
        return;
    }
    let span = (max - min).max(1e-12);
    let nx = map.xs.len();
    let ny = map.ys.len();
    let cell_w = rect.width() / nx as f32;
    let cell_h = rect.height() / ny as f32;
    for j in 0..ny {
        for i in 0..nx {
            let v = map.values[j * nx + i];
            if !v.is_finite() {
                continue;
            }
            let t = ((v - min) / span) as f32;
            let x = rect.left() + i as f32 * cell_w;
            let y = rect.bottom() - (j + 1) as f32 * cell_h;
            painter.rect_filled(
                egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(cell_w, cell_h)),
                0.0,
                palette(Palette::Viridis, t),
            );
        }
    }
    painter.rect_stroke(rect, 0.0, Stroke::new(1.0, Color32::from_gray(210)), egui::StrokeKind::Inside);
    painter.text(
        rect.left_top() + egui::vec2(6.0, 4.0),
        egui::Align2::LEFT_TOP,
        format!(
            "{} × {}  {}  [{:.3e}, {:.3e}]",
            map.x_param, map.y_param, map.metric, min, max
        ),
        FontId::proportional(11.0),
        Color32::from_gray(80),
    );
}

fn draw_field(painter: &egui::Painter, field: &Field2D, map: &impl Fn([f64; 3]) -> Pos2) {
    if field.nx < 2 || field.ny < 2 || field.values.len() < field.nx * field.ny {
        return;
    }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for v in &field.values {
        if v.is_finite() {
            min = min.min(*v);
            max = max.max(*v);
        }
    }
    if !min.is_finite() || !max.is_finite() {
        return;
    }
    if (max - min).abs() < 1e-12 {
        max = min + 1.0;
    }
    let dx = (field.xmax - field.xmin) / (field.nx - 1) as f64;
    let dy = (field.ymax - field.ymin) / (field.ny - 1) as f64;
    for j in 0..field.ny - 1 {
        for i in 0..field.nx - 1 {
            let idx = j * field.nx + i;
            let v = field.values[idx];
            if !v.is_finite() {
                continue;
            }
            let t = ((v - min) / (max - min)) as f32;
            let x0 = field.xmin + i as f64 * dx;
            let y0 = field.ymin + j as f64 * dy;
            let a = map([x0, y0, 0.0]);
            let b = map([x0 + dx, y0 + dy, 0.0]);
            let rect = Rect::from_two_pos(a, b);
            painter.rect_filled(rect, 0.0, palette(field.palette, t));
        }
    }
}

fn palette(palette: Palette, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |a: [f32; 3], b: [f32; 3], u: f32| -> Color32 {
        Color32::from_rgb(
            ((a[0] + (b[0] - a[0]) * u) * 255.0) as u8,
            ((a[1] + (b[1] - a[1]) * u) * 255.0) as u8,
            ((a[2] + (b[2] - a[2]) * u) * 255.0) as u8,
        )
    };
    match palette {
        Palette::BlueWhiteRed => {
            if t < 0.5 {
                mix([0.10, 0.28, 0.75], [0.98, 0.98, 0.98], t * 2.0)
            } else {
                mix([0.98, 0.98, 0.98], [0.78, 0.12, 0.10], (t - 0.5) * 2.0)
            }
        }
        Palette::Heat => {
            if t < 0.5 {
                mix([0.03, 0.02, 0.10], [0.85, 0.18, 0.05], t * 2.0)
            } else {
                mix([0.85, 0.18, 0.05], [1.0, 0.95, 0.55], (t - 0.5) * 2.0)
            }
        }
        Palette::Viridis => {
            if t < 0.5 {
                mix([0.27, 0.00, 0.33], [0.13, 0.57, 0.55], t * 2.0)
            } else {
                mix([0.13, 0.57, 0.55], [0.99, 0.91, 0.14], (t - 0.5) * 2.0)
            }
        }
    }
}

fn draw_fft(
    painter: &egui::Painter,
    rect: egui::Rect,
    series: &std::collections::VecDeque<f64>,
    label: &str,
) {
    let mut values: Vec<f64> = series.iter().copied().filter(|v| v.is_finite()).collect();
    if values.len() < 8 {
        return;
    }
    let n = values.len().next_power_of_two().min(4096);
    values.resize(n, 0.0);
    let mean = values.iter().sum::<f64>() / n as f64;
    let mut data: Vec<num::Complex> = values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let w = if i == 0 {
                1.0
            } else {
                0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / n as f64).cos())
            };
            num::Complex::new((v - mean) * w, 0.0)
        })
        .collect();
    if num::fft(&mut data).is_err() {
        return;
    }
    let half = n / 2;
    let mut mags = Vec::with_capacity(half);
    let mut peak = 1e-12_f64;
    for c in data.iter().take(half) {
        let m = c.abs2().sqrt();
        peak = peak.max(m);
        mags.push(m);
    }
    let mut prev: Option<Pos2> = None;
    for (i, m) in mags.iter().enumerate() {
        let x = rect.left() + i as f32 / (half.max(2) - 1) as f32 * rect.width();
        let y = rect.bottom() - (m / peak) as f32 * rect.height();
        let p = Pos2::new(x, y);
        if let Some(prev) = prev {
            painter.line_segment(
                [prev, p],
                Stroke::new(1.2, Color32::from_rgb(70, 120, 175)),
            );
        }
        prev = Some(p);
    }
    painter.text(
        rect.left_top() + egui::vec2(6.0, 4.0),
        egui::Align2::LEFT_TOP,
        format!("FFT {label}  n={n}"),
        FontId::proportional(12.0),
        Color32::from_gray(90),
    );
}

fn color([r, g, b]: [u8; 3]) -> Color32 {
    Color32::from_rgb(r, g, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SlowStep;
    impl Model for SlowStep {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.slow_step",
                name: "Slow step",
                category: "test",
                description: "",
                state_names: &["x"],
                params: &[],
            }
        }
        fn initial(&self, _p: &sim::Params) -> Vec<f64> {
            vec![1.0]
        }
        fn derivative(&self, _t: f64, _y: &[f64], _p: &sim::Params, dy: &mut [f64]) {
            dy.fill(0.0);
        }
        fn step(
            &self,
            _t: f64,
            _y: &mut [f64],
            _p: &sim::Params,
            cfg: &sim::SolverConfig,
            _state: &mut sim::SolverState,
        ) -> Result<sim::StepReport, sim::StepError> {
            let h = cfg.clamped_dt().min(0.002);
            Ok(sim::StepReport::fixed(h))
        }
    }

    struct Harmonic;
    impl Model for Harmonic {
        fn info(&self) -> ModelInfo {
            ModelInfo {
                id: "test.harmonic_sim",
                name: "Harmonic",
                category: "test",
                description: "",
                state_names: &["x", "v"],
                params: &[],
            }
        }
        fn initial(&self, _p: &sim::Params) -> Vec<f64> {
            vec![1.0, 0.0]
        }
        fn derivative(&self, _t: f64, y: &[f64], _p: &sim::Params, dy: &mut [f64]) {
            dy[0] = y[1];
            dy[1] = -y[0];
        }
    }

    #[test]
    fn invalid_config_pauses_wall_clock_advance() {
        let mut sim = Simulation::default();
        sim.spec.solver.min_dt = 1.0;
        sim.spec.solver.max_dt = 0.1;
        sim.running = true;
        sim.advance(1.0 / 60.0);
        assert!(!sim.running);
        assert!(
            sim.status.contains("invalid") || sim.status.contains("min_dt"),
            "{}",
            sim.status
        );
    }

    #[test]
    fn wall_clock_advances_by_accumulated_time_when_steps_are_small() {
        let mut sim = Simulation::default();
        sim.model = Box::new(SlowStep);
        sim.spec.solver = sim::SolverConfig {
            kind: sim::SolverKind::Rk4,
            dt: 0.01,
            ..Default::default()
        };
        sim.reset();
        sim.running = true;
        sim.advance(1.0 / 60.0);
        // 0.0167 s of budget at 0.002 s per accepted step, then a final
        // remainder step that consumes the exact budget.
        assert!(sim.time > 0.014, "time {}", sim.time);
        assert!((sim.time - 1.0 / 60.0).abs() < 1e-9, "time {}", sim.time);
        assert_eq!(sim.steps, 9);
    }

    #[test]
    fn wall_clock_caps_adaptive_steps_to_the_remaining_budget() {
        let mut sim = Simulation::default();
        sim.model = Box::new(Harmonic);
        sim.spec.solver = sim::SolverConfig {
            kind: sim::SolverKind::Rk45,
            dt: 0.001,
            rtol: 1e-6,
            atol: 1e-9,
            max_dt: 0.1,
            ..Default::default()
        };
        sim.reset();
        sim.running = true;
        sim.advance(0.16);
        assert!(sim.time <= 0.16 + 1e-6, "overshoot {}", sim.time);
        assert!(sim.time >= 0.16 - 1e-6, "undershoot {}", sim.time);
        // Adaptive growth means far fewer than 160 fixed 0.001 s steps.
        assert!(sim.steps < 100, "steps {}", sim.steps);
    }

    #[test]
    fn wall_clock_tracks_real_time_over_a_long_run() {
        let mut sim = Simulation::default();
        sim.model = Box::new(Harmonic);
        sim.spec.solver = sim::SolverConfig {
            kind: sim::SolverKind::Rk4,
            dt: 0.01,
            ..Default::default()
        };
        sim.reset();
        sim.running = true;
        for _ in 0..600 {
            sim.advance(1.0 / 60.0);
        }
        assert!((sim.time - 10.0).abs() < 0.05, "time {}", sim.time);
    }

    #[test]
    fn failed_evaluations_invalidate_analysis_results() {
        let mut sim = Simulation::default();
        // An inverted step range makes every solver/model step fail.
        sim.spec.solver = sim::SolverConfig {
            kind: sim::SolverKind::Rk4,
            dt: 0.01,
            min_dt: 1.0,
            max_dt: 0.1,
            ..Default::default()
        };

        sim.sweep_param = "speed".into();
        sim.sweep_metric = "energy".into();
        sim.sweep_steps = 2;
        sim.sweep_duration = 0.1;
        sim.run_sweep();
        assert_eq!(sim.sweep_results.len(), 3);
        assert!(sim.sweep_results.iter().all(|(_, v)| v.is_nan()));
        assert!(sim.status.contains("failed"), "{}", sim.status);

        sim.opt_param = "speed".into();
        sim.opt_metric = "energy".into();
        sim.opt_duration = 0.1;
        sim.opt_min = 0.0;
        sim.opt_max = 1.0;
        sim.run_optimize();
        assert!(sim.opt_result.is_none());
        assert!(sim.status.contains("failed"), "{}", sim.status);

        sim.fit_param = "speed".into();
        sim.fit_metric = "energy".into();
        sim.fit_duration = 0.1;
        sim.fit_min = 0.0;
        sim.fit_max = 1.0;
        sim.run_fit();
        assert!(sim.fit_result.is_none());
        assert!(sim.status.contains("failed"), "{}", sim.status);

        sim.unc_param = "speed".into();
        sim.unc_metric = "energy".into();
        sim.unc_duration = 0.1;
        sim.unc_samples = 4;
        sim.run_uncertainty();
        assert!(sim.unc_result.is_none());
        assert_eq!(sim.unc_samples_ok, 0);
        assert_eq!(sim.unc_samples_failed, 4);
        assert!(sim.status.contains("failed"), "{}", sim.status);
    }

    #[test]
    fn step_limit_is_an_error_not_a_partial_trajectory() {
        let mut sim = Simulation::default();
        sim.spec.solver = sim::SolverConfig {
            kind: sim::SolverKind::Rk4,
            dt: 1e-9,
            min_dt: 1e-9,
            max_dt: 1e-9,
            ..Default::default()
        };
        let params = sim.spec.params.clone();
        match sim.simulate(&params, 1.0) {
            Err(EvalError::StepLimit { .. }) => {}
            other => panic!("expected step-limit error, got {other:?}"),
        }
    }

    #[test]
    fn sweep_collects_finite_metrics() {
        let mut sim = Simulation::default();
        sim.sweep_param = "speed".into();
        sim.sweep_metric = "height".into();
        sim.sweep_min = 10.0;
        sim.sweep_max = 20.0;
        sim.sweep_steps = 2;
        sim.sweep_duration = 1.0;
        sim.run_sweep();
        assert_eq!(sim.sweep_results.len(), 3);
        assert!(sim.sweep_results.iter().all(|(_, v)| v.is_finite()));
    }

    #[test]
    fn comparison_snapshot_restores_state() {
        let mut sim = Simulation::default();
        sim.step_once();
        let t = sim.time;
        let state = sim.state.clone();
        sim.save_ghost();
        sim.step_once();
        sim.load_ghost();
        assert_eq!(sim.time, t);
        assert_eq!(sim.state, state);
    }
}

#[cfg(test)]
mod switch_tests {
    use super::*;

    #[test]
    fn switching_models_pauses() {
        let mut sim = Simulation::default();
        sim.running = true;
        sim.set_model("mechanics.spring");
        assert!(!sim.running);
        sim.running = true;
        sim.apply_preset(&sim::PRESETS[0]);
        assert!(!sim.running);
    }
}

#[cfg(test)]
mod sweep2_tests {
    use super::*;

    #[test]
    fn two_dimensional_sweep_collects_grid() {
        let mut sim = Simulation::default();
        sim.sweep2_x = "speed".into();
        sim.sweep2_y = "angle".into();
        sim.sweep2_x_min = 10.0;
        sim.sweep2_x_max = 20.0;
        sim.sweep2_y_min = 30.0;
        sim.sweep2_y_max = 60.0;
        sim.sweep2_n = 3;
        sim.sweep2_duration = 1.0;
        sim.sweep2_metric = "height".into();
        sim.run_sweep2();
        let map = sim.sweep2_map.as_ref().unwrap();
        assert_eq!(map.values.len(), 9);
        assert!(map.values.iter().all(|v| v.is_finite()));
    }
}

#[cfg(test)]
mod workflow_tests {
    use super::*;

    #[test]
    fn optimization_and_uncertainty_produce_results() {
        let mut sim = Simulation::default();
        sim.opt_param = "speed".into();
        sim.opt_min = 5.0;
        sim.opt_max = 30.0;
        sim.opt_duration = 1.0;
        sim.opt_metric = "height".into();
        sim.opt_maximize = true;
        sim.run_optimize();
        assert!(sim.opt_result.unwrap().1.is_finite());

        sim.unc_param = "speed".into();
        sim.unc_sigma = 1.0;
        sim.unc_samples = 8;
        sim.unc_duration = 0.5;
        sim.unc_metric = "height".into();
        sim.run_uncertainty();
        assert!(sim.unc_result.unwrap().0.is_finite());
    }
}

#[cfg(test)]
mod fit_tests {
    use super::*;
    #[test]
    fn fits_a_parameter_to_a_target() {
        let mut sim = Simulation::default();
        sim.fit_param = "speed".into();
        sim.fit_min = 5.0;
        sim.fit_max = 30.0;
        sim.fit_duration = 1.0;
        sim.fit_metric = "height".into();
        sim.fit_target = 5.0;
        sim.run_fit();
        assert!(sim.fit_result.unwrap().1.is_finite());
    }
}
