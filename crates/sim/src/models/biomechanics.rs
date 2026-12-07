use crate::model::{Frame, Model, ModelInfo, Observables, ParamDef, Params};

/// Single-joint agonist/antagonist torque model.
pub struct MuscleJoint;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("stiffness", "joint stiffness", 3.0, 0.1, 20.0, 0.1, "N·m/rad"),
    ParamDef::new("damping", "joint damping", 0.4, 0.0, 5.0, 0.01, "N·m·s/rad"),
    ParamDef::new("torque", "muscle torque", 0.2, -2.0, 2.0, 0.01, "N·m"),
    ParamDef::new("inertia", "inertia", 1.0, 0.1, 5.0, 0.05, "kg·m²"),
];

impl Model for MuscleJoint {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "biomech.joint",
            name: "Muscle–joint model",
            category: "Biomechanics",
            description: "Single-joint stiffness, damping and muscle torque.",
            state_names: &["angle", "angular velocity"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.2, 0.0]
    }

    fn derivative(&self, _t: f64, y: &[f64], p: &Params, dy: &mut [f64]) {
        let k = p.get_or("stiffness", 3.0);
        let c = p.get_or("damping", 0.4);
        let torque = p.get_or("torque", 0.2);
        let inertia = p.get_or("inertia", 1.0).max(1e-6);
        dy[0] = y[1];
        dy[1] = (torque - k * y[0] - c * y[1]) / inertia;
    }

    fn observables(&self, _t: f64, y: &[f64], p: &Params) -> Observables {
        let k = p.get_or("stiffness", 3.0);
        let inertia = p.get_or("inertia", 1.0);
        let mut obs = Observables::with_energy(
            0.5 * inertia * y[1] * y[1] + 0.5 * k * y[0] * y[0],
        );
        obs.set("angle", y[0]);
        obs
    }

    fn render(&self, _t: f64, y: &[f64], _p: &Params) -> Frame {
        let mut f = Frame::default();
        f.line([0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [120, 120, 125], 2.0);
        let (s, c) = y[0].sin_cos();
        f.line([0.0, 0.0, 0.0], [s * 0.8, -c * 0.8, 0.0], [199, 68, 64], 3.0);
        f.circle([s * 0.8, -c * 0.8, 0.0], 0.06, [45, 112, 179], true);
        f.bounds = Some(([-1.2, -1.2, -1.0], [1.2, 0.3, 1.0]));
        f
    }
}
