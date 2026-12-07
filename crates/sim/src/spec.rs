use crate::model::{Model, Params};
use crate::solver::SolverConfig;
use serde::{Deserialize, Serialize};

/// Reproducible description of a simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimulationSpec {
    pub version: u32,
    pub model_id: String,
    pub params: Params,
    pub initial: Vec<f64>,
    pub solver: SolverConfig,
    pub seed: u64,
}

impl SimulationSpec {
    pub fn new(model: &dyn Model, seed: u64) -> Self {
        let info = model.info();
        let mut params = Params::new();
        params.ensure_defaults(info.params);
        let initial = model.initial(&params);
        Self {
            version: 1,
            model_id: info.id.to_string(),
            params,
            initial,
            solver: SolverConfig::default(),
            seed,
        }
    }

    pub fn reset_initial(&mut self, model: &dyn Model) {
        self.initial = model.initial(&self.params);
    }
}
