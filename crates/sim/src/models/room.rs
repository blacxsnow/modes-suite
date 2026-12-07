use crate::model::{Field2D, Frame, Model, ModelInfo, Observables, Palette, ParamDef, Params};

/// Rectangular room acoustic mode shape.
pub struct RoomModes;

const PARAMS: &[ParamDef] = &[
    ParamDef::new("Lx", "room width", 1.0, 0.2, 5.0, 0.05, "m"),
    ParamDef::new("Ly", "room depth", 1.0, 0.2, 5.0, 0.05, "m"),
    ParamDef::new("m", "mode m", 1.0, 1.0, 6.0, 1.0, ""),
    ParamDef::new("n", "mode n", 1.0, 1.0, 6.0, 1.0, ""),
    ParamDef::new("c", "sound speed", 343.0, 50.0, 500.0, 1.0, "m/s"),
];

impl Model for RoomModes {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "acoustics.room_modes",
            name: "Room modes",
            category: "Acoustics",
            description: "Rectangular-room mode shape and modal frequency.",
            state_names: &["phase"],
            params: PARAMS,
        }
    }

    fn initial(&self, _p: &Params) -> Vec<f64> {
        vec![0.0]
    }

    fn derivative(&self, _t: f64, _y: &[f64], _p: &Params, dy: &mut [f64]) {
        dy.fill(0.0);
    }

    fn observables(&self, _t: f64, _y: &[f64], p: &Params) -> Observables {
        let lx = p.get_or("Lx", 1.0);
        let ly = p.get_or("Ly", 1.0);
        let m = p.get_or("m", 1.0);
        let n = p.get_or("n", 1.0);
        let c = p.get_or("c", 343.0);
        let f = 0.5 * c * ((m / lx).powi(2) + (n / ly).powi(2)).sqrt();
        let mut obs = Observables::default();
        obs.set("frequency_hz", f);
        obs
    }

    fn render(&self, _t: f64, _y: &[f64], p: &Params) -> Frame {
        let lx = p.get_or("Lx", 1.0);
        let ly = p.get_or("Ly", 1.0);
        let m = p.get_or("m", 1.0).round();
        let n = p.get_or("n", 1.0).round();
        let npts = 48;
        let mut values = vec![0.0; npts * npts];
        for j in 0..npts {
            let y = j as f64 / (npts - 1) as f64;
            for i in 0..npts {
                let x = i as f64 / (npts - 1) as f64;
                values[j * npts + i] =
                    (m * std::f64::consts::PI * x).sin() * (n * std::f64::consts::PI * y).sin();
            }
        }
        let mut f = Frame::default();
        f.field(Field2D {
            nx: npts,
            ny: npts,
            xmin: 0.0,
            xmax: lx,
            ymin: 0.0,
            ymax: ly,
            values,
            palette: Palette::BlueWhiteRed,
        });
        f.bounds = Some(([-0.05, -0.05, -1.0], [lx as f64 + 0.05, ly as f64 + 0.05, 1.0]));
        f
    }
}
