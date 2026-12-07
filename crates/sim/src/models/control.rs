use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

const G: f64 = 9.806_65;

pub struct PidMass;

const PID_MASS_PARAMS: &[ParamDef] = &[
    ParamDef::new("mass", "mass", 1.0, 0.1, 10.0, 0.1, "kg"),
    ParamDef::new("k", "spring k", 4.0, 0.0, 50.0, 0.1, "N/m"),
    ParamDef::new("damping", "plant damping", 0.4, 0.0, 5.0, 0.01, "N·s/m"),
    ParamDef::new("target", "target", 1.0, -3.0, 3.0, 0.05, "m"),
    ParamDef::new("kp", "Kp", 8.0, 0.0, 50.0, 0.1, ""),
    ParamDef::new("ki", "Ki", 1.0, 0.0, 20.0, 0.05, ""),
    ParamDef::new("kd", "Kd", 2.0, 0.0, 20.0, 0.05, ""),
];

impl Model for PidMass {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "control.pid_mass",
            name: "PID mass–spring",
            category: "Control systems",
            description: "Mass–spring–damper driven by a PID controller toward a target.",
            state_names: &["x", "v", "integral"],
            params: PID_MASS_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0, 0.0, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let m = p.get_or("mass", 1.0).max(1e-6);
        let k = p.get_or("k", 4.0);
        let c = p.get_or("damping", 0.4);
        let target = p.get_or("target", 1.0);
        let kp = p.get_or("kp", 8.0);
        let ki = p.get_or("ki", 1.0);
        let kd = p.get_or("kd", 2.0);
        let error = target - y[0];
        let force = kp * error + ki * y[2] - kd * y[1];
        dy[0] = y[1];
        dy[1] = (force - k * y[0] - c * y[1]) / m;
        dy[2] = error;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let target = p.get_or("target", 1.0);
        let kp = p.get_or("kp", 8.0);
        let ki = p.get_or("ki", 1.0);
        let kd = p.get_or("kd", 2.0);
        let error = target - y[0];
        let force = kp * error + ki * y[2] - kd * y[1];
        let mut obs = Observables::default();
        obs.set("position", y[0]);
        obs.set("velocity", y[1]);
        obs.set("error", error);
        obs.set("control", force);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], p: &Params) -> Frame {
        let target = p.get_or("target", 1.0);
        let mut f = Frame::default();
        f.line([-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [150, 150, 155], 1.5);
        f.line([target, -0.3, 0.0], [target, 0.3, 0.0], [56, 140, 70], 2.0);
        f.line([0.0, 0.0, 0.0], [y[0], 0.0, 0.0], [199, 68, 64], 1.5);
        f.circle([y[0], 0.0, 0.0], 0.18, [45, 112, 179], true);
        f.label([target, 0.3, 0.0], "target", [56, 140, 70]);
        f.bounds = Some(([-3.5, -1.0, -1.0], [3.5, 1.0, 1.0]));
        f
    }
}

pub struct PidPendulum;

const PID_PENDULUM_PARAMS: &[ParamDef] = &[
    ParamDef::new("length", "length", 1.0, 0.2, 3.0, 0.05, "m"),
    ParamDef::new("gravity", "gravity", G, 0.0, 30.0, 0.01, "m/s²"),
    ParamDef::new("damping", "damping", 0.2, 0.0, 2.0, 0.01, "1/s"),
    ParamDef::new("target", "target angle", 0.0, -3.1, 3.1, 0.05, "rad"),
    ParamDef::new("kp", "Kp", 18.0, 0.0, 80.0, 0.5, ""),
    ParamDef::new("ki", "Ki", 1.0, 0.0, 20.0, 0.05, ""),
    ParamDef::new("kd", "Kd", 5.0, 0.0, 40.0, 0.1, ""),
];

impl Model for PidPendulum {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "control.pid_pendulum",
            name: "PID pendulum",
            category: "Control systems",
            description: "Torque-controlled pendulum with a PID feedback loop.",
            state_names: &["θ", "ω", "integral"],
            params: PID_PENDULUM_PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![1.2, 0.0, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let l = p.get_or("length", 1.0).max(0.01);
        let g = p.get_or("gravity", G);
        let c = p.get_or("damping", 0.2);
        let target = p.get_or("target", 0.0);
        let kp = p.get_or("kp", 18.0);
        let ki = p.get_or("ki", 1.0);
        let kd = p.get_or("kd", 5.0);
        let error = target - y[0];
        let torque = kp * error + ki * y[2] - kd * y[1];
        dy[0] = y[1];
        dy[1] = -(g / l) * y[0].sin() + torque - c * y[1];
        dy[2] = error;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let target = p.get_or("target", 0.0);
        let kp = p.get_or("kp", 18.0);
        let ki = p.get_or("ki", 1.0);
        let kd = p.get_or("kd", 5.0);
        let error = target - y[0];
        let torque = kp * error + ki * y[2] - kd * y[1];
        let mut obs = Observables::default();
        obs.set("angle", y[0]);
        obs.set("angular_velocity", y[1]);
        obs.set("error", error);
        obs.set("torque", torque);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], p: &Params) -> Frame {
        let l = p.get_or("length", 1.0);
        let target = p.get_or("target", 0.0);
        let (s, c) = y[0].sin_cos();
        let mut f = Frame::default();
        f.circle([0.0, 0.0, 0.0], 0.05, [90, 90, 95], true);
        f.line([0.0, 0.0, 0.0], [l * s, -l * c, 0.0], [199, 68, 64], 2.5);
        f.circle([l * s, -l * c, 0.0], 0.15, [45, 112, 179], true);
        f.line(
            [0.0, 0.0, 0.0],
            [l * target.sin(), -l * target.cos(), 0.0],
            [56, 140, 70],
            1.0,
        );
        f.bounds = Some(([-l * 1.2, -l * 1.2, -1.0], [l * 1.2, l * 1.2, 1.0]));
        f
    }
}
