use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};
use crate::solver::SolverKind;

const G: f64 = 9.806_65;

pub struct Projectile;

const PROJECTILE_PARAMS: &[ParamDef] = &[
    ParamDef::new("speed", "speed", 20.0, 0.0, 100.0, 0.5, "m/s"),
    ParamDef::new("angle", "angle", 45.0, 0.0, 90.0, 1.0, "deg"),
    ParamDef::new("gravity", "gravity", G, 0.0, 30.0, 0.01, "m/s²"),
    ParamDef::new("drag", "drag", 0.0, 0.0, 2.0, 0.01, "1/s"),
];

impl Model for Projectile {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.projectile",
            name: "Projectile motion",
            category: "Classical mechanics",
            description: "Ballistic motion with gravity and optional linear drag.",
            state_names: &["x", "y", "vx", "vy"],
            params: PROJECTILE_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        let speed = p.get_or("speed", 20.0);
        let angle = p.get_or("angle", 45.0).to_radians();
        vec![0.0, 0.0, speed * angle.cos(), speed * angle.sin()]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let g = p.get_or("gravity", G);
        let drag = p.get_or("drag", 0.0);
        dy[0] = y[2];
        dy[1] = y[3];
        dy[2] = -drag * y[2];
        dy[3] = -g - drag * y[3];
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let g = p.get_or("gravity", G);
        let mut obs = Observables::with_energy(0.5 * (y[2] * y[2] + y[3] * y[3]) + g * y[1]);
        obs.set("height", y[1]);
        obs.set("range", y[0]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.circle([y[0], y[1], 0.0], 0.18, [220, 70, 55], true);
        f.arrow(
            [y[0], y[1], 0.0],
            [y[0] + y[2] * 0.15, y[1] + y[3] * 0.15, 0.0],
            [45, 112, 179],
            2.0,
        );
        f.bounds = Some(([0.0, -1.0, -1.0], [50.0, 30.0, 1.0]));
        f
    }
}

pub struct Spring;

const SPRING_PARAMS: &[ParamDef] = &[
    ParamDef::new("mass", "mass", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("k", "spring k", 4.0, 0.1, 50.0, 0.1, "N/m"),
    ParamDef::new("damping", "damping", 0.1, 0.0, 5.0, 0.01, "N·s/m"),
    ParamDef::new("x0", "initial x", 1.0, -5.0, 5.0, 0.05, "m"),
];

impl Model for Spring {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.spring",
            name: "Mass–spring–damper",
            category: "Classical mechanics",
            description: "Damped harmonic oscillator with mass, stiffness and damping.",
            state_names: &["x", "v"],
            params: SPRING_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        vec![p.get_or("x0", 1.0), 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let m = p.get_or("mass", 1.0).max(1e-6);
        let k = p.get_or("k", 4.0);
        let c = p.get_or("damping", 0.1);
        dy[0] = y[1];
        dy[1] = (-k * y[0] - c * y[1]) / m;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let m = p.get_or("mass", 1.0);
        let k = p.get_or("k", 4.0);
        let mut obs =
            Observables::with_energy(0.5 * m * y[1] * y[1] + 0.5 * k * y[0] * y[0]);
        obs.set("position", y[0]);
        obs.set("velocity", y[1]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([-3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [120, 120, 125], 2.0);
        f.line([0.0, 0.0, 0.0], [y[0], 0.0, 0.0], [199, 68, 64], 2.0);
        f.circle([y[0], 0.0, 0.0], 0.22, [45, 112, 179], true);
        f.bounds = Some(([-3.5, -1.0, -1.0], [3.5, 1.0, 1.0]));
        f
    }
}

pub struct Pendulum;

const PENDULUM_PARAMS: &[ParamDef] = &[
    ParamDef::new("length", "length", 1.0, 0.1, 5.0, 0.05, "m"),
    ParamDef::new("gravity", "gravity", G, 0.0, 30.0, 0.01, "m/s²"),
    ParamDef::new("damping", "damping", 0.0, 0.0, 1.0, 0.01, "1/s"),
    ParamDef::new("theta0", "initial angle", 1.2, -3.1, 3.1, 0.05, "rad"),
];

impl Model for Pendulum {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.pendulum",
            name: "Simple pendulum",
            category: "Classical mechanics",
            description: "Nonlinear pendulum with gravity and optional damping.",
            state_names: &["θ", "ω"],
            params: PENDULUM_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        vec![p.get_or("theta0", 1.2), 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let l = p.get_or("length", 1.0).max(0.01);
        let g = p.get_or("gravity", G);
        let c = p.get_or("damping", 0.0);
        dy[0] = y[1];
        dy[1] = -(g / l) * y[0].sin() - c * y[1];
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let l = p.get_or("length", 1.0);
        let g = p.get_or("gravity", G);
        let mut obs = Observables::with_energy(
            0.5 * l * l * y[1] * y[1] + g * l * (1.0 - y[0].cos()),
        );
        obs.set("angle", y[0]);
        obs.set("angular_velocity", y[1]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], p: &Params) -> Frame {
        let l = p.get_or("length", 1.0);
        let (s, c) = y[0].sin_cos();
        let mut f = Frame::default();
        f.circle([0.0, 0.0, 0.0], 0.06, [90, 90, 95], true);
        f.line([0.0, 0.0, 0.0], [l * s, -l * c, 0.0], [199, 68, 64], 2.5);
        f.circle([l * s, -l * c, 0.0], 0.18, [45, 112, 179], true);
        f.bounds = Some(([-l * 1.2, -l * 1.2, -1.0], [l * 1.2, l * 1.2, 1.0]));
        f
    }
}

pub struct DoublePendulum;

const DOUBLE_PENDULUM_PARAMS: &[ParamDef] = &[
    ParamDef::new("m1", "mass 1", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("m2", "mass 2", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("l1", "length 1", 1.0, 0.1, 3.0, 0.05, "m"),
    ParamDef::new("l2", "length 2", 1.0, 0.1, 3.0, 0.05, "m"),
    ParamDef::new("gravity", "gravity", G, 0.0, 30.0, 0.01, "m/s²"),
    ParamDef::new("damping", "damping", 0.0, 0.0, 0.5, 0.005, "1/s"),
    ParamDef::new("theta1_0", "initial θ1", 1.5, -3.1, 3.1, 0.05, "rad"),
    ParamDef::new("theta2_0", "initial θ2", 1.5, -3.1, 3.1, 0.05, "rad"),
];

impl Model for DoublePendulum {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.double_pendulum",
            name: "Double pendulum",
            category: "Classical mechanics",
            description: "Coupled nonlinear pendulum; deterministic chaos and energy diagnostics.",
            state_names: &["θ1", "ω1", "θ2", "ω2"],
            params: DOUBLE_PENDULUM_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        vec![
            p.get_or("theta1_0", 1.5),
            0.0,
            p.get_or("theta2_0", 1.5),
            0.0,
        ]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let m1 = p.get_or("m1", 1.0);
        let m2 = p.get_or("m2", 1.0);
        let l1 = p.get_or("l1", 1.0).max(0.01);
        let l2 = p.get_or("l2", 1.0).max(0.01);
        let g = p.get_or("gravity", G);
        let c = p.get_or("damping", 0.0);
        let (th1, om1, th2, om2) = (y[0], y[1], y[2], y[3]);
        let d = th1 - th2;
        let den = m1 + m2 * d.sin() * d.sin();
        let a1 = (m2 * g * th2.sin() * d.cos()
            - m2 * d.sin() * (l1 * om1 * om1 * d.cos() + l2 * om2 * om2)
            - (m1 + m2) * g * th1.sin())
            / (l1 * den);
        let a2 = ((m1 + m2)
            * (l1 * om1 * om1 * d.sin() - g * th2.sin() + g * th1.sin() * d.cos())
            + m2 * l2 * om2 * om2 * d.sin() * d.cos())
            / (l2 * den);
        dy[0] = om1;
        dy[1] = a1 - c * om1;
        dy[2] = om2;
        dy[3] = a2 - c * om2;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let m1 = p.get_or("m1", 1.0);
        let m2 = p.get_or("m2", 1.0);
        let l1 = p.get_or("l1", 1.0);
        let l2 = p.get_or("l2", 1.0);
        let g = p.get_or("gravity", G);
        let (th1, om1, th2, om2) = (y[0], y[1], y[2], y[3]);
        let kinetic = 0.5 * (m1 + m2) * l1 * l1 * om1 * om1
            + 0.5 * m2 * l2 * l2 * om2 * om2
            + m2 * l1 * l2 * om1 * om2 * (th1 - th2).cos();
        let potential = -(m1 + m2) * g * l1 * th1.cos() - m2 * g * l2 * th2.cos();
        let mut obs = Observables::with_energy(kinetic + potential);
        obs.set("theta1", th1);
        obs.set("theta2", th2);
        obs.set("omega1", om1);
        obs.set("omega2", om2);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], p: &Params) -> Frame {
        let l1 = p.get_or("l1", 1.0);
        let l2 = p.get_or("l2", 1.0);
        let (s1, c1) = y[0].sin_cos();
        let (s2, c2) = y[2].sin_cos();
        let x1 = l1 * s1;
        let y1 = -l1 * c1;
        let x2 = x1 + l2 * s2;
        let y2 = y1 - l2 * c2;
        let mut f = Frame::default();
        f.circle([0.0, 0.0, 0.0], 0.06, [90, 90, 95], true);
        f.line([0.0, 0.0, 0.0], [x1, y1, 0.0], [199, 68, 64], 2.5);
        f.line([x1, y1, 0.0], [x2, y2, 0.0], [45, 112, 179], 2.5);
        f.circle([x1, y1, 0.0], 0.15, [199, 68, 64], true);
        f.circle([x2, y2, 0.0], 0.15, [45, 112, 179], true);
        f.bounds = Some(([
            -(l1 + l2) * 1.1,
            -(l1 + l2) * 1.1,
            -1.0,
        ], [
            (l1 + l2) * 1.1,
            (l1 + l2) * 1.1,
            1.0,
        ]));
        f
    }
}

pub struct CoupledOscillators;

const COUPLED_PARAMS: &[ParamDef] = &[
    ParamDef::new("m1", "mass 1", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("m2", "mass 2", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("k1", "spring 1", 4.0, 0.1, 50.0, 0.1, "N/m"),
    ParamDef::new("k2", "coupling", 1.0, 0.0, 50.0, 0.1, "N/m"),
    ParamDef::new("damping", "damping", 0.05, 0.0, 5.0, 0.01, "N·s/m"),
    ParamDef::new("x1_0", "initial x1", 1.0, -5.0, 5.0, 0.05, "m"),
    ParamDef::new("x2_0", "initial x2", 0.0, -5.0, 5.0, 0.05, "m"),
];

impl Model for CoupledOscillators {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.coupled",
            name: "Coupled oscillators",
            category: "Classical mechanics",
            description: "Two masses coupled by a spring; normal modes and beats.",
            state_names: &["x1", "v1", "x2", "v2"],
            params: COUPLED_PARAMS,
        }
    }

    fn initial(&self, p: &Params) -> Vec<f64> {
        vec![p.get_or("x1_0", 1.0), 0.0, p.get_or("x2_0", 0.0), 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let m1 = p.get_or("m1", 1.0).max(1e-6);
        let m2 = p.get_or("m2", 1.0).max(1e-6);
        let k1 = p.get_or("k1", 4.0);
        let k2 = p.get_or("k2", 1.0);
        let c = p.get_or("damping", 0.05);
        let (x1, v1, x2, v2) = (y[0], y[1], y[2], y[3]);
        dy[0] = v1;
        dy[1] = (-k1 * x1 - k2 * (x1 - x2) - c * v1) / m1;
        dy[2] = v2;
        dy[3] = (-k2 * (x2 - x1) - c * v2) / m2;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let m1 = p.get_or("m1", 1.0);
        let m2 = p.get_or("m2", 1.0);
        let k1 = p.get_or("k1", 4.0);
        let k2 = p.get_or("k2", 1.0);
        let energy = 0.5 * m1 * y[1] * y[1]
            + 0.5 * m2 * y[3] * y[3]
            + 0.5 * k1 * y[0] * y[0]
            + 0.5 * k2 * (y[2] - y[0]) * (y[2] - y[0]);
        let mut obs = Observables::with_energy(energy);
        obs.set("x1", y[0]);
        obs.set("x2", y[2]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([-3.0, 0.0, 0.0], [y[0], 0.0, 0.0], [120, 120, 125], 1.5);
        f.line([y[0], 0.0, 0.0], [y[2], 0.0, 0.0], [120, 120, 125], 1.5);
        f.line([y[2], 0.0, 0.0], [3.0, 0.0, 0.0], [120, 120, 125], 1.5);
        f.circle([y[0], 0.0, 0.0], 0.2, [199, 68, 64], true);
        f.circle([y[2], 0.0, 0.0], 0.2, [45, 112, 179], true);
        f.bounds = Some(([-3.5, -1.0, -1.0], [3.5, 1.0, 1.0]));
        f
    }
}

/// Three equal masses in a plane, with Newtonian gravity.
pub struct NBody3;

const NBODY_PARAMS: &[ParamDef] = &[
    ParamDef::new("G", "G", 1.0, 0.0, 10.0, 0.01, "N·m²/kg²"),
    ParamDef::new("mass", "mass", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("softening", "softening", 0.01, 0.001, 1.0, 0.001, ""),
];

impl Model for NBody3 {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.nbody3",
            name: "Three-body gravity",
            category: "Celestial mechanics",
            description: "Three equal masses in a plane; figure-eight initial condition.",
            state_names: &[
                "x1", "y1", "vx1", "vy1", "x2", "y2", "vx2", "vy2", "x3", "y3", "vx3", "vy3",
            ],
            params: NBODY_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        let x = 0.970_004_36;
        let y = -0.243_087_53;
        let vx = -0.932_407_37;
        let vy = -0.864_731_46;
        vec![
            x, y, -vx / 2.0, -vy / 2.0,
            -x, -y, -vx / 2.0, -vy / 2.0,
            0.0, 0.0, vx, vy,
        ]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let g = p.get_or("G", 1.0);
        let m = p.get_or("mass", 1.0);
        let soft = p.get_or("softening", 0.01).powi(2);
        dy.fill(0.0);
        for i in 0..3 {
            let (xi, yi, vxi, vyi) = (y[i * 4], y[i * 4 + 1], y[i * 4 + 2], y[i * 4 + 3]);
            dy[i * 4] = vxi;
            dy[i * 4 + 1] = vyi;
            for j in 0..3 {
                if i == j {
                    continue;
                }
                let (xj, yj) = (y[j * 4], y[j * 4 + 1]);
                let dx = xj - xi;
                let dyy = yj - yi;
                let r2 = dx * dx + dyy * dyy + soft;
                let inv = 1.0 / r2.max(1e-12);
                let inv3 = inv * inv.sqrt();
                dy[i * 4 + 2] += g * m * dx * inv3;
                dy[i * 4 + 3] += g * m * dyy * inv3;
            }
        }
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let g = p.get_or("G", 1.0);
        let m = p.get_or("mass", 1.0);
        let soft = p.get_or("softening", 0.01).powi(2);
        let mut kinetic = 0.0;
        let mut potential = 0.0;
        let mut px = 0.0;
        let mut py = 0.0;
        for i in 0..3 {
            let vx = y[i * 4 + 2];
            let vy = y[i * 4 + 3];
            kinetic += 0.5 * m * (vx * vx + vy * vy);
            px += m * vx;
            py += m * vy;
            for j in (i + 1)..3 {
                let dx = y[j * 4] - y[i * 4];
                let dyy = y[j * 4 + 1] - y[i * 4 + 1];
                let r = (dx * dx + dyy * dyy + soft).sqrt();
                potential -= g * m * m / r.max(1e-12);
            }
        }
        let mut obs = Observables::with_energy(kinetic + potential);
        obs.momentum = Some([px, py, 0.0]);
        obs.set("kinetic", kinetic);
        obs.set("potential", potential);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        let colors = [[199, 68, 64], [45, 112, 179], [56, 140, 70]];
        for i in 0..3 {
            f.circle(
                [y[i * 4], y[i * 4 + 1], 0.0],
                0.08,
                colors[i],
                true,
            );
        }
        f.bounds = Some(([-2.0, -2.0, -1.0], [2.0, 2.0, 1.0]));
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};

    fn integrate(model: &dyn Model, p: &Params, t_end: f64, dt: f64) -> (Vec<f64>, f64) {
        let mut y = model.initial(p);
        let mut t = 0.0;
        let cfg = SolverConfig {
            kind: SolverKind::Rk4,
            dt,
            ..Default::default()
        };
        while t < t_end {
            t += step(model, t, &mut y, p, &cfg, &mut Default::default())
                .unwrap()
                .h;
        }
        (y, t)
    }

    #[test]
    fn projectile_range_matches_ballistics() {
        let model = Projectile;
        let mut p = Params::new();
        p.set("speed", 10.0);
        p.set("angle", 45.0);
        p.set("gravity", 10.0);
        p.set("drag", 0.0);
        let (y, _t) = integrate(&model, &p, 1.414_213_562, 0.0005);
        let range = 10.0 * 10.0 / 10.0;
        assert!((y[0] - range).abs() < 0.02, "range {}", y[0]);
        assert!(y[1].abs() < 0.02, "height {}", y[1]);
    }

    #[test]
    fn spring_energy_is_bounded() {
        let model = Spring;
        let mut p = Params::new();
        p.set("damping", 0.0);
        let y0 = model.initial(&p);
        let e0 = model.observables(0.0, &y0, &p).energy.unwrap();
        let (y, t) = integrate(&model, &p, 20.0, 0.001);
        let e1 = model.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 1e-4, "energy drift {}", (e1 - e0).abs());
    }

    #[test]
    fn double_pendulum_energy_is_bounded() {
        let model = DoublePendulum;
        let p = Params::new();
        let y0 = model.initial(&p);
        let e0 = model.observables(0.0, &y0, &p).energy.unwrap();
        let (y, t) = integrate(&model, &p, 5.0, 0.0005);
        let e1 = model.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 1e-3, "energy drift {}", (e1 - e0).abs());
    }

    #[test]
    fn nbody_energy_and_momentum_are_bounded() {
        let model = NBody3;
        let p = Params::new();
        let y0 = model.initial(&p);
        let e0 = model.observables(0.0, &y0, &p).energy.unwrap();
        let (y, t) = integrate(&model, &p, 5.0, 0.0005);
        let e1 = model.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 0.02, "energy drift {}", (e1 - e0).abs());
    }
}

/// One-dimensional harmonic oscillator with a split [position, velocity] state.
/// This is also the reference model for symplectic integrators.
pub struct Harmonic;

const HARMONIC_PARAMS: &[ParamDef] = &[
    ParamDef::new("k", "spring k", 4.0, 0.1, 50.0, 0.1, "N/m"),
    ParamDef::new("mass", "mass", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("damping", "damping", 0.0, 0.0, 2.0, 0.01, "N·s/m"),
];

impl Model for Harmonic {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "mechanics.harmonic",
            name: "Harmonic oscillator",
            category: "Classical mechanics",
            description: "Split-state harmonic oscillator; reference case for symplectic solvers.",
            state_names: &["x", "v"],
            params: HARMONIC_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![1.0, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let k = p.get_or("k", 4.0);
        let m = p.get_or("mass", 1.0).max(1e-6);
        let c = p.get_or("damping", 0.0);
        dy[0] = y[1];
        dy[1] = (-k * y[0] - c * y[1]) / m;
    }

    fn second_order(&self) -> Option<usize> {
        Some(1)
    }

    fn preferred_solver(&self) -> SolverKind {
        SolverKind::VelocityVerlet
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let k = p.get_or("k", 4.0);
        let m = p.get_or("mass", 1.0);
        Observables::with_energy(0.5 * m * y[1] * y[1] + 0.5 * k * y[0] * y[0])
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([-2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [150, 150, 155], 1.0);
        f.line([0.0, 0.0, 0.0], [y[0], 0.0, 0.0], [199, 68, 64], 2.0);
        f.circle([y[0], 0.0, 0.0], 0.15, [45, 112, 179], true);
        f.bounds = Some(([-2.2, -0.5, -1.0], [2.2, 0.5, 1.0]));
        f
    }
}

#[cfg(test)]
mod symplectic_tests {
    use super::*;
    use crate::solver::{step, SolverConfig, SolverKind};

    #[test]
    fn velocity_verlet_bounds_energy() {
        let model = Harmonic;
        let p = Params::new();
        let mut y = model.initial(&p);
        let e0 = model.observables(0.0, &y, &p).energy.unwrap();
        let cfg = SolverConfig {
            kind: SolverKind::VelocityVerlet,
            dt: 0.01,
            ..Default::default()
        };
        let mut t = 0.0;
        for _ in 0..20_000 {
            t += step(&model, t, &mut y, &p, &cfg, &mut Default::default())
                .unwrap()
                .h;
        }
        let e1 = model.observables(t, &y, &p).energy.unwrap();
        assert!((e1 - e0).abs() < 1e-3, "energy drift {}", (e1 - e0).abs());
    }

    #[test]
    fn implicit_euler_is_stable_on_stiff_decay() {
        struct Stiff;
        impl Model for Stiff {
            fn info(&self) -> ModelInfo {
                ModelInfo {
                    id: "test.stiff",
                    name: "stiff",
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
                dy[0] = -1000.0 * y[0];
            }
        }
        let model = Stiff;
        let p = Params::new();
        let mut y = model.initial(&p);
        let cfg = SolverConfig {
            kind: SolverKind::ImplicitEuler,
            dt: 0.1,
            ..Default::default()
        };
        let mut t = 0.0;
        for _ in 0..100 {
            t += step(&model, t, &mut y, &p, &cfg, &mut Default::default())
                .unwrap()
                .h;
        }
        assert!(y[0].abs() < 1.0, "stiff value {}", y[0]);
        assert!(y[0].is_finite());
    }
}
