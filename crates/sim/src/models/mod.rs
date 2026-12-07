pub mod mechanics;

use crate::model::Model;

pub fn all_models() -> Vec<Box<dyn Model>> {
    vec![
        Box::new(mechanics::Projectile),
        Box::new(mechanics::Spring),
        Box::new(mechanics::Pendulum),
        Box::new(mechanics::CoupledOscillators),
        Box::new(mechanics::DoublePendulum),
        Box::new(mechanics::NBody3),
    ]
}

pub fn find_model(id: &str) -> Option<Box<dyn Model>> {
    all_models().into_iter().find(|m| m.info().id == id)
}
