use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Static cantilever deflection under a tip load.
pub struct Cantilever;

const CANTILEVER_PARAMS: &[ParamDef] = &[
    ParamDef::new("length", "length", 1.0, 0.2, 3.0, 0.05, "m"),
    ParamDef::new("load", "tip load", 1.0, 0.0, 10.0, 0.1, "N"),
    ParamDef::new("ei", "EI", 1.0, 0.05, 10.0, 0.05, "N·m²"),
];

impl Model for Cantilever {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "solids.cantilever",
            name: "Cantilever beam",
            category: "Solid mechanics",
            description: "Euler–Bernoulli cantilever deflection under a tip load.",
            state_names: &["phase"],
            params: CANTILEVER_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let l = p.get_or("length", 1.0);
        let load = p.get_or("load", 1.0);
        let ei = p.get_or("ei", 1.0).max(1e-6);
        let mut obs = Observables::default();
        obs.set("tip_deflection", load * l.powi(3) / (3.0 * ei));
        obs.set("max_moment", load * l);
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let l = p.get_or("length", 1.0);
        let load = p.get_or("load", 1.0);
        let ei = p.get_or("ei", 1.0).max(1e-6);
        let mut f = Frame::default();
        f.line([-1.1, 0.0, 0.0], [1.1, 0.0, 0.0], [210, 210, 214], 1.0);
        let n = 80;
        let mut prev = [0.0, 0.0, 0.0];
        for i in 0..=n {
            let x = l * i as f64 / n as f64;
            let defl = -load * x * x * (3.0 * l - x) / (6.0 * ei);
            let p = [x, defl, 0.0];
            if i > 0 {
                f.line(prev, p, [199, 68, 64], 3.0);
            }
            prev = p;
        }
        f.line([0.0, 0.0, 0.0], [0.0, -0.25, 0.0], [90, 90, 95], 2.0);
        f.circle([l, -load * l.powi(3) / (3.0 * ei), 0.0], 0.035, [45, 112, 179], true);
        f.label([l, 0.12, 0.0], "tip", [45, 112, 179]);
        f.bounds = Some(([-0.1, -1.2, -1.0], [l + 0.2, 0.3, 1.0]));
        f
    }
}

/// A small 2D truss solved with a direct finite-element stiffness system.
pub struct Truss2D;

const TRUSS_PARAMS: &[ParamDef] = &[
    ParamDef::new("ea", "axial stiffness EA", 1200.0, 100.0, 10000.0, 50.0, "N"),
    ParamDef::new("load", "tip load", 20.0, 0.0, 200.0, 1.0, "N"),
];

const TRUSS_NODES: [([f64; 2], bool); 4] = [
    ([0.0, 0.0], true),
    ([0.5, 0.55], false),
    ([1.0, 0.0], true),
    ([0.5, 0.0], false),
];
const TRUSS_ELEMENTS: [(usize, usize); 5] = [(0, 1), (1, 2), (0, 3), (3, 1), (3, 2)];

fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let d = a[col][col];
        if d.abs() < 1e-12 {
            continue;
        }
        for j in col..n {
            a[col][j] /= d;
        }
        b[col] /= d;
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = a[row][col];
            if f.abs() < 1e-18 {
                continue;
            }
            for j in col..n {
                a[row][j] -= f * a[col][j];
            }
            b[row] -= f * b[col];
        }
    }
    b
}

fn truss_displacements(p: &Params) -> (Vec<[f64; 2]>, f64) {
    let ea = p.get_or("ea", 1200.0).max(1e-6);
    let load = p.get_or("load", 20.0);
    let mut free_index = vec![None; TRUSS_NODES.len()];
    let mut nfree = 0;
    for (i, (_, fixed)) in TRUSS_NODES.iter().enumerate() {
        if !*fixed {
            free_index[i] = Some(nfree);
            nfree += 1;
        }
    }
    let ndof = nfree * 2;
    let mut k = vec![vec![0.0; ndof]; ndof];
    let mut f = vec![0.0; ndof];
    for (a, b) in TRUSS_ELEMENTS {
        let (pa, pb) = (TRUSS_NODES[a].0, TRUSS_NODES[b].0);
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let l = (dx * dx + dy * dy).sqrt().max(1e-9);
        let (c, s) = (dx / l, dy / l);
        let kk = ea / l;
        let local = [
            [c * c, c * s, -c * c, -c * s],
            [c * s, s * s, -c * s, -s * s],
            [-c * c, -c * s, c * c, c * s],
            [-c * s, -s * s, c * s, s * s],
        ];
        let dofs = [
            free_index[a].map(|i| i * 2),
            free_index[a].map(|i| i * 2 + 1),
            free_index[b].map(|i| i * 2),
            free_index[b].map(|i| i * 2 + 1),
        ];
        for r in 0..4 {
            let Some(ri) = dofs[r] else { continue };
            for cix in 0..4 {
                let Some(ci) = dofs[cix] else { continue };
                k[ri][ci] += kk * local[r][cix];
            }
        }
    }
    if let Some(i) = free_index[1] {
        f[i * 2 + 1] -= load;
    }
    let u = solve_dense(k, f);
    let mut disp = vec![[0.0, 0.0]; TRUSS_NODES.len()];
    for (node, slot) in free_index.iter().enumerate() {
        if let Some(i) = slot {
            disp[node] = [u[i * 2], u[i * 2 + 1]];
        }
    }
    let tip = free_index[1].map(|i| (u[i * 2] * u[i * 2] + u[i * 2 + 1] * u[i * 2 + 1]).sqrt()).unwrap_or(0.0);
    (disp, tip)
}

impl Model for Truss2D {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "solids.truss",
            name: "2D truss FEM",
            category: "Solid mechanics",
            description: "Small 2D truss assembled and solved with truss finite elements.",
            state_names: &["phase"],
            params: TRUSS_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let (_, tip) = truss_displacements(p);
        let mut obs = Observables::default();
        obs.set("tip_displacement", tip);
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let (disp, _) = truss_displacements(p);
        let mut f = Frame::default();
        for (a, b) in TRUSS_ELEMENTS {
            let pa = TRUSS_NODES[a].0;
            let pb = TRUSS_NODES[b].0;
            f.line(
                [pa[0], pa[1], 0.0],
                [pb[0], pb[1], 0.0],
                [185, 185, 190],
                1.0,
            );
            f.line(
                [pa[0] + disp[a][0], pa[1] + disp[a][1], 0.0],
                [pb[0] + disp[b][0], pb[1] + disp[b][1], 0.0],
                [199, 68, 64],
                2.5,
            );
        }
        for (i, (node, fixed)) in TRUSS_NODES.iter().enumerate() {
            f.circle(
                [node[0] + disp[i][0], node[1] + disp[i][1], 0.0],
                0.03,
                if *fixed { [60, 60, 65] } else { [45, 112, 179] },
                true,
            );
        }
        f.bounds = Some(([-0.1, -0.4, -1.0], [1.1, 0.8, 1.0]));
        f
    }
}

/// Cantilever modal shapes and natural frequencies.
pub struct BeamModes;

const BEAM_MODE_PARAMS: &[ParamDef] = &[
    ParamDef::new("mode", "mode number", 1.0, 1.0, 5.0, 1.0, ""),
    ParamDef::new("length", "length", 1.0, 0.2, 3.0, 0.05, "m"),
    ParamDef::new("ei", "EI", 1.0, 0.05, 10.0, 0.05, "N·m²"),
    ParamDef::new("rho_a", "ρA", 1.0, 0.05, 10.0, 0.05, "kg/m"),
];

const BETAS: [f64; 5] = [1.875_104_09, 4.694_091_13, 7.854_757_44, 10.995_540_73, 14.137_165_61];

fn beam_mode_shape(mode: usize, x: f64, l: f64) -> f64 {
    let beta = BETAS[mode.min(4)];
    let bx = beta * x / l;
    let ratio = (beta.cosh() + beta.cos()) / (beta.sinh() + beta.sin());
    bx.cosh() - bx.cos() - ratio * (bx.sinh() - bx.sin())
}

impl Model for BeamModes {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "solids.beam_modes",
            name: "Cantilever modes",
            category: "Solid mechanics",
            description: "Analytic cantilever mode shapes and natural frequencies.",
            state_names: &["phase"],
            params: BEAM_MODE_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let mode = (p.get_or("mode", 1.0).round().clamp(1.0, 5.0) as usize) - 1;
        let l = p.get_or("length", 1.0).max(1e-6);
        let ei = p.get_or("ei", 1.0).max(1e-6);
        let rho_a = p.get_or("rho_a", 1.0).max(1e-6);
        let omega = BETAS[mode].powi(2) / (l * l) * (ei / rho_a).sqrt();
        let mut obs = Observables::default();
        obs.set("frequency_hz", omega / (2.0 * std::f64::consts::PI));
        obs.set("omega", omega);
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let mode = (p.get_or("mode", 1.0).round().clamp(1.0, 5.0) as usize) - 1;
        let l = p.get_or("length", 1.0);
        let mut f = Frame::default();
        f.line([0.0, 0.0, 0.0], [l, 0.0, 0.0], [210, 210, 214], 1.0);
        let n = 100;
        let mut prev = [0.0, 0.0, 0.0];
        let max = (0..=n)
            .map(|i| beam_mode_shape(mode, l * i as f64 / n as f64, l).abs())
            .fold(0.0_f64, f64::max)
            .max(1e-9);
        for i in 0..=n {
            let x = l * i as f64 / n as f64;
            let y = 0.5 * beam_mode_shape(mode, x, l) / max;
            let p = [x, y, 0.0];
            if i > 0 {
                f.line(prev, p, [45, 112, 179], 2.5);
            }
            prev = p;
        }
        f.line([0.0, -0.25, 0.0], [0.0, 0.25, 0.0], [90, 90, 95], 2.0);
        f.bounds = Some(([-0.1, -0.6, -1.0], [l + 0.1, 0.6, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truss_solves_with_positive_deflection() {
        let model = Truss2D;
        let p = Params::new();
        let obs = model.observables(0.0, &[0.0], &p);
        let tip = obs.values["tip_displacement"];
        assert!(tip.is_finite() && tip > 0.0, "tip {tip}");
    }

    #[test]
    fn beam_mode_frequency_is_positive() {
        let model = BeamModes;
        let p = Params::new();
        let obs = model.observables(0.0, &[0.0], &p);
        assert!(obs.values["frequency_hz"] > 0.0);
    }
}
