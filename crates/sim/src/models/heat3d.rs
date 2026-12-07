use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};

const N: usize = 18;

fn idx(i: usize, j: usize, k: usize) -> usize {
    (k * N + j) * N + i
}

/// Three-dimensional heat diffusion, rendered as a mid-plane slice.
pub struct Heat3D;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("alpha", "diffusivity", 0.08, 0.001, 1.0, 0.001, "m²/s"),
    ParamDef::new("width", "hot spot width", 0.22, 0.05, 0.6, 0.01, "m"),
];

impl Model for Heat3D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "thermo.heat3d",
            name: "3D heat diffusion",
            category: "Thermodynamics",
            description: "Three-dimensional heat equation shown as a mid-plane slice.",
            state_names: &["temperature"],
            params: PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let width = p.get_or("width", 0.22).max(1e-3);
        let mut t = vec![0.0; N * N * N];
        for k in 0..N {
            let z = -1.0 + 2.0 * k as f64 / (N - 1) as f64;
            for j in 0..N {
                let y = -1.0 + 2.0 * j as f64 / (N - 1) as f64;
                for i in 0..N {
                    let x = -1.0 + 2.0 * i as f64 / (N - 1) as f64;
                    t[idx(i, j, k)] =
                        (-(x * x + y * y + z * z) / (width * width)).exp();
                }
            }
        }
        t
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let alpha = p.get_or("alpha", 0.08);
        let dx = 2.0 / (N - 1) as f64;
        dy.fill(0.0);
        for k in 1..N - 1 {
            for j in 1..N - 1 {
                for i in 1..N - 1 {
                    let c = idx(i, j, k);
                    let lap = (y[idx(i - 1, j, k)]
                        + y[idx(i + 1, j, k)]
                        + y[idx(i, j - 1, k)]
                        + y[idx(i, j + 1, k)]
                        + y[idx(i, j, k - 1)]
                        + y[idx(i, j, k + 1)]
                        - 6.0 * y[c])
                        / (dx * dx);
                    dy[c] = alpha * lap;
                }
            }
        }
    }

    fn observables(&self, _t: f64, y: &[f64], _p: &Params) -> Observables {
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let max = y.iter().copied().fold(0.0_f64, f64::max);
        let mut obs = Observables::default();
        obs.set("mean_temperature", mean);
        obs.set("max_temperature", max);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let k = N / 2;
        let mut values = vec![0.0; N * N];
        for j in 0..N {
            for i in 0..N {
                values[j * N + i] = y[idx(i, j, k)];
            }
        }
        let mut f = Frame::default();
        f.field(Field2D {
            nx: N,
            ny: N,
            xmin: -1.0,
            xmax: 1.0,
            ymin: -1.0,
            ymax: 1.0,
            values,
            palette: Palette::Heat,
        });
        f.bounds = Some(([-1.02, -1.02, -1.0], [1.02, 1.02, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn heat3d_is_finite() {
        let m = Heat3D;
        let p = Params::new();
        let y = m.initial(&p);
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(m.observables(0.0, &y, &p).values["max_temperature"] > 0.0);
    }
}
