pub mod acoustics;
pub mod astrophysics;
pub mod beams;
pub mod biomechanics;
pub mod chaos;
pub mod contact;
pub mod circuits;
pub mod control;
pub mod custom;
pub mod electromagnetism;
pub mod doppler;
pub mod fields;
pub mod fluids;
pub mod fem_poisson;
pub mod flow;
pub mod heat3d;
pub mod hamiltonian;
pub mod frames;
pub mod geodesic;
pub mod maxwell;
pub mod multiphysics;
pub mod nuclear;
pub mod nbody_gpu;
pub mod ising;
pub mod mechanics;
pub mod optics;
pub mod quantum_static;
pub mod plasma;
pub mod poisson;
pub mod rigid;
pub mod room;
pub mod seismic;
pub mod relativity;
pub mod relativity_dyn;
pub mod solids;
pub mod statmech;
pub mod user_system;

use crate::model::Model;

pub fn all_models() -> Vec<Box<dyn Model>> {
    vec![
        Box::new(mechanics::Projectile),
        Box::new(mechanics::Harmonic),
        Box::new(hamiltonian::Duffing),
        Box::new(acoustics::AcousticTube),
        Box::new(room::RoomModes),
        Box::new(doppler::Doppler),
        Box::new(astrophysics::LaneEmden),
        Box::new(biomechanics::MuscleJoint),
        Box::new(multiphysics::Thermoelastic),
        Box::new(seismic::Seismic1D),
        Box::new(nuclear::DecayChain),
        Box::new(plasma::PlasmaOscillation),
        Box::new(poisson::Poisson2D),
        Box::new(fem_poisson::FemPoisson::default()),
        Box::new(contact::BouncingBall),
        Box::new(frames::Foucault),
        Box::new(relativity_dyn::RelativisticParticle),
        Box::new(geodesic::SchwarzschildOrbit),
        Box::new(beams::GaussianBeam),
        Box::new(rigid::RigidBody),
        Box::new(mechanics::Spring),
        Box::new(mechanics::Pendulum),
        Box::new(mechanics::CoupledOscillators),
        Box::new(mechanics::DoublePendulum),
        Box::new(mechanics::NBody3),
        Box::new(nbody_gpu::NBodyGpuModel),
        Box::new(fields::Wave1D),
        Box::new(fields::Wave2D),
        Box::new(fields::Heat2D),
        Box::new(fields::Vortex2D),
        Box::new(fields::Quantum1D),
        Box::new(fields::Quantum2D),
        Box::new(quantum_static::QuantumWell),
        Box::new(circuits::Rlc),
        Box::new(flow::PotentialFlow),
        Box::new(fluids::Fluid2D),
        Box::new(maxwell::Maxwell1D),
        Box::new(electromagnetism::Charges2D),
        Box::new(control::PidMass),
        Box::new(control::PidPendulum),
        Box::new(optics::ThinLens),
        Box::new(optics::DoubleSlit),
        Box::new(relativity::LightCone),
        Box::new(statmech::LennardJones2D),
        Box::new(ising::Ising2D::default()),
        Box::new(solids::Cantilever),
        Box::new(solids::Truss2D),
        Box::new(solids::BeamModes),
        Box::new(chaos::Lorenz),
        Box::new(custom::CustomOde::default()),
        Box::new(user_system::UserSystem::default()),
    ]
}

pub fn find_model(id: &str) -> Option<Box<dyn Model>> {
    all_models().into_iter().find(|m| m.info().id == id)
}
