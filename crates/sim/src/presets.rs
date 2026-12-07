/// Curated starting experiments for the workbench.
#[derive(Clone, Copy, Debug)]
pub struct SimulationPreset {
    pub name: &'static str,
    pub model_id: &'static str,
    pub params: &'static [(&'static str, f64)],
    pub dt: f64,
}

pub const PRESETS: &[SimulationPreset] = &[
    SimulationPreset {
        name: "Double pendulum chaos",
        model_id: "mechanics.double_pendulum",
        params: &[("theta1_0", 2.2), ("theta2_0", 2.0), ("damping", 0.0)],
        dt: 0.001,
    },
    SimulationPreset {
        name: "Large N-body cloud",
        model_id: "mechanics.nbody_gpu",
        params: &[("G", 1.0), ("softening", 0.012)],
        dt: 0.0005,
    },
    SimulationPreset {
        name: "Figure-eight three-body",
        model_id: "mechanics.nbody3",
        params: &[("G", 1.0), ("mass", 1.0), ("softening", 0.01)],
        dt: 0.0005,
    },
    SimulationPreset {
        name: "Quantum tunnelling",
        model_id: "quantum.schrodinger1d",
        params: &[("barrier", 600.0), ("barrier_width", 0.08), ("k0", 40.0)],
        dt: 0.00005,
    },
    SimulationPreset {
        name: "Heat diffusion",
        model_id: "thermo.heat2d",
        params: &[("alpha", 0.1), ("width", 0.18)],
        dt: 0.002,
    },
    SimulationPreset {
        name: "PID pendulum",
        model_id: "control.pid_pendulum",
        params: &[("target", 0.0), ("kp", 20.0), ("ki", 1.0), ("kd", 5.0)],
        dt: 0.005,
    },
    SimulationPreset {
        name: "Lennard-Jones gas",
        model_id: "statmech.lennard_jones",
        params: &[("temperature", 1.2), ("epsilon", 0.5)],
        dt: 0.0005,
    },
    SimulationPreset {
        name: "Dipole field",
        model_id: "em.charges2d",
        params: &[("test_charge", 1.0), ("q1", 1.0), ("q2", -1.0)],
        dt: 0.01,
    },
];
