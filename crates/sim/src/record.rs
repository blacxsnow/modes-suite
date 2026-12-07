use crate::model::Observables;
use std::collections::{BTreeMap, VecDeque};

/// Ring-buffer recorder for time series and state snapshots.
#[derive(Clone, Debug)]
pub struct Recorder {
    capacity: usize,
    times: VecDeque<f64>,
    series: BTreeMap<String, VecDeque<f64>>,
    states: VecDeque<Vec<f64>>,
    state_capacity: usize,
}

impl Default for Recorder {
    fn default() -> Self {
        Self::new(20_000, 2_000)
    }
}

impl Recorder {
    pub fn new(capacity: usize, state_capacity: usize) -> Self {
        Self {
            capacity: capacity.max(2),
            times: VecDeque::with_capacity(capacity.max(2)),
            series: BTreeMap::new(),
            states: VecDeque::with_capacity(state_capacity.max(2)),
            state_capacity: state_capacity.max(2),
        }
    }

    pub fn clear(&mut self) {
        self.times.clear();
        self.series.clear();
        self.states.clear();
    }

    pub fn record(&mut self, t: f64, obs: &Observables) {
        self.times.push_back(t);
        if self.times.len() > self.capacity {
            self.times.pop_front();
        }
        if let Some(energy) = obs.energy {
            self.push("energy", energy);
        }
        if let Some(momentum) = obs.momentum {
            self.push("momentum_x", momentum[0]);
            self.push("momentum_y", momentum[1]);
            self.push("momentum_z", momentum[2]);
        }
        for (key, value) in &obs.values {
            self.push(key, *value);
        }
        // Keep all series the same length as the time buffer.
        let n = self.times.len();
        for values in self.series.values_mut() {
            while values.len() > n {
                values.pop_front();
            }
            while values.len() < n {
                values.push_front(f64::NAN);
            }
        }
    }

    pub fn record_state(&mut self, state: &[f64]) {
        self.states.push_back(state.to_vec());
        if self.states.len() > self.state_capacity {
            self.states.pop_front();
        }
    }

    fn push(&mut self, key: &str, value: f64) {
        let values = self.series.entry(key.to_string()).or_default();
        values.push_back(value);
        if values.len() > self.capacity {
            values.pop_front();
        }
    }

    pub fn times(&self) -> &VecDeque<f64> {
        &self.times
    }

    pub fn series(&self, key: &str) -> Option<&VecDeque<f64>> {
        self.series.get(key)
    }

    pub fn series_keys(&self) -> impl Iterator<Item = &String> {
        self.series.keys()
    }

    pub fn states(&self) -> &VecDeque<Vec<f64>> {
        &self.states
    }

    pub fn len(&self) -> usize {
        self.times.len()
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    pub fn latest(&self, key: &str) -> Option<f64> {
        self.series.get(key).and_then(|v| v.back().copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_series_aligned() {
        let mut rec = Recorder::new(4, 4);
        rec.record(0.0, &Observables::with_energy(1.0));
        let mut obs = Observables::with_energy(2.0);
        obs.set("speed", 3.0);
        rec.record(1.0, &obs);
        assert_eq!(rec.len(), 2);
        assert_eq!(rec.series("energy").unwrap().len(), 2);
        assert_eq!(rec.series("speed").unwrap().len(), 2);
    }
}
