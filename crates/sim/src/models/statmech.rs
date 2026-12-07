use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};
use crate::rng::Rng;

const LJ_N: usize = 36;

pub struct LennardJones2D;

const LJ_PARAMS: &[ParamDef] = &[
    ParamDef::new("epsilon", "ε", 0.5, 0.05, 5.0, 0.05, ""),
    ParamDef::new("sigma", "σ", 0.22, 0.05, 0.5, 0.005, "m"),
    ParamDef::new("mass", "mass", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("temperature", "initial T", 0.8, 0.01, 5.0, 0.05, ""),
];

fn wrap(mut d: f64) -> f64 {
    // Periodic box [-1, 1].
    let l = 2.0;
    while d > 1.0 {
        d -= l;
    }
    while d < -1.0 {
        d += l;
    }
    d
}

impl Model for LennardJones2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "statmech.lennard_jones",
            name: "Lennard-Jones gas",
            category: "Statistical mechanics",
            description: "2D molecular dynamics with a Lennard-Jones pair potential.",
            state_names: &["positions", "velocities"],
            params: LJ_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let mut rng = Rng::new(42);
        let n = LJ_N;
        let mut y = vec![0.0; n * 4];
        let cols = 6;
        for i in 0..n {
            let ix = i % cols;
            let iy = i / cols;
            let x = -0.75 + 0.3 * ix as f64;
            let yv = -0.75 + 0.3 * iy as f64;
            y[i * 4] = x;
            y[i * 4 + 1] = yv;
            let t = p.get_or("temperature", 0.8).sqrt();
            y[i * 4 + 2] = rng.normal() * t * 0.3;
            y[i * 4 + 3] = rng.normal() * t * 0.3;
        }
        y
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let epsilon = p.get_or("epsilon", 0.5);
        let sigma = p.get_or("sigma", 0.22);
        let mass = p.get_or("mass", 1.0).max(1e-6);
        let n = LJ_N;
        dy.fill(0.0);
        let cutoff = 0.55;
        for i in 0..n {
            let xi = y[i * 4];
            let yi = y[i * 4 + 1];
            dy[i * 4] = y[i * 4 + 2];
            dy[i * 4 + 1] = y[i * 4 + 3];
            for j in (i + 1)..n {
                let dx = wrap(y[j * 4] - xi);
                let dyy = wrap(y[j * 4 + 1] - yi);
                let r2 = dx * dx + dyy * dyy;
                if r2 > cutoff * cutoff || r2 < 1e-12 {
                    continue;
                }
                let r2i = 1.0 / r2;
                let sr2 = sigma * sigma * r2i;
                let sr6 = sr2 * sr2 * sr2;
                let sr12 = sr6 * sr6;
                let f = 24.0 * epsilon * (2.0 * sr12 - sr6) * r2i;
                let fx = f * dx;
                let fy = f * dyy;
                dy[i * 4 + 2] -= fx / mass;
                dy[i * 4 + 3] -= fy / mass;
                dy[j * 4 + 2] += fx / mass;
                dy[j * 4 + 3] += fy / mass;
            }
        }
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let epsilon = p.get_or("epsilon", 0.5);
        let sigma = p.get_or("sigma", 0.22);
        let mass = p.get_or("mass", 1.0);
        let n = LJ_N;
        let mut kinetic = 0.0;
        let mut potential = 0.0;
        let mut px = 0.0;
        let mut py = 0.0;
        for i in 0..n {
            let vx = y[i * 4 + 2];
            let vy = y[i * 4 + 3];
            kinetic += 0.5 * mass * (vx * vx + vy * vy);
            px += mass * vx;
            py += mass * vy;
            for j in (i + 1)..n {
                let dx = wrap(y[j * 4] - y[i * 4]);
                let dyy = wrap(y[j * 4 + 1] - y[i * 4 + 1]);
                let r2 = dx * dx + dyy * dyy;
                if r2 < 1e-12 || r2 > 0.35 {
                    continue;
                }
                let sr2 = sigma * sigma / r2;
                let sr6 = sr2 * sr2 * sr2;
                potential += 4.0 * epsilon * (sr6 * sr6 - sr6);
            }
        }
        let mut obs = Observables::with_energy(kinetic + potential);
        obs.momentum = Some([px, py, 0.0]);
        obs.set("kinetic", kinetic);
        obs.set("potential", potential);
        obs.set("temperature", 2.0 * kinetic / (2.0 * n as f64).max(1.0));
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        for i in 0..LJ_N {
            f.circle([y[i * 4], y[i * 4 + 1], 0.0], 0.025, [45, 112, 179], true);
        }
        f.bounds = Some(([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]));
        f
    }
}
