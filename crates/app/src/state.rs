//! Persisted application state: expression/note/table/folder items, parameters
//! and view settings.

use gpu::{ExpressionSpec, PointSpec, SceneOptions};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Default)]
pub struct CompiledScene {
    pub surfaces: Vec<ExpressionSpec>,
    pub parametric: Vec<gpu::ParametricSpec>,
    pub vectors: Vec<gpu::VectorSpec>,
    pub errors: Vec<(u64, String)>,
    /// Any visible 3D expression or surface restriction depends on time `t`.
    pub uses_time: bool,
}

pub const PALETTE: [[u8; 3]; 6] = [
    [199, 68, 64],
    [45, 112, 179],
    [56, 140, 70],
    [96, 66, 166],
    [250, 126, 25],
    [0, 0, 0],
];

pub const PARAM_KEYS: [char; 8] = ['a', 'b', 'c', 'd', 'k', 'm', 'n', 'p'];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Mode {
    #[default]
    #[serde(rename = "3d")]
    Three,
    #[serde(rename = "2d")]
    Two,
    #[serde(rename = "nd")]
    N,
}

impl Mode {
    pub fn is_2d(self) -> bool {
        matches!(self, Mode::Two)
    }

    pub fn is_3d(self) -> bool {
        matches!(self, Mode::Three | Mode::N)
    }

    pub fn label(self) -> &'static str {
        match self {
            Mode::Three => "3D",
            Mode::Two => "2D",
            Mode::N => "ND",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct View2D {
    pub xmin: f32,
    pub xmax: f32,
    pub ymin: f32,
    pub ymax: f32,
}

impl Default for View2D {
    fn default() -> Self {
        Self {
            xmin: -10.0,
            xmax: 10.0,
            ymin: -7.0,
            ymax: 7.0,
        }
    }
}

impl View2D {
    pub fn reset_aspect(&mut self, aspect: f32) {
        let span = self.xmax - self.xmin;
        let cy = (self.ymin + self.ymax) * 0.5;
        let half = span * aspect * 0.5;
        self.ymin = cy - half;
        self.ymax = cy + half;
    }

    pub fn fix_aspect(&mut self, aspect: f32) {
        let want = (self.xmax - self.xmin) * aspect;
        let have = self.ymax - self.ymin;
        if have <= 0.0 || (want / have - 1.0).abs() > 0.01 {
            self.reset_aspect(aspect);
        }
    }
}

fn one() -> f32 {
    1.0
}
fn one_f64() -> f64 {
    1.0
}
fn default_u() -> [f32; 2] {
    [0.0, std::f32::consts::TAU]
}
fn default_density() -> u32 {
    5
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Expr {
    pub id: u64,
    pub source: String,
    pub color: [u8; 3],
    pub visible: bool,
    /// Surface / mesh opacity (0..1).
    #[serde(default = "one")]
    pub alpha: f32,
    /// Parametric u range.
    #[serde(default = "default_u")]
    pub u: [f32; 2],
    /// Parametric v range.
    #[serde(default = "default_u")]
    pub v: [f32; 2],
    /// Vector field sampling density per axis.
    #[serde(default = "default_density")]
    pub density: u32,
    /// Vector field arrow length factor.
    #[serde(default = "one")]
    pub vscale: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExprKind {
    Surface,
    Parametric,
    Vector,
}

fn has_word(src: &str, word: &str) -> bool {
    src.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|w| w == word)
}

pub fn classify_source(src: &str) -> ExprKind {
    let (main, _) = math::split_restriction(src);
    let t = main.trim();
    let lower = t.to_ascii_lowercase();
    if lower.starts_with("field") {
        return ExprKind::Vector;
    }
    if t.starts_with('(') {
        if let Some(close) = math::matching_paren(t, 0) {
            let rest = t[close + 1..].trim_start();
            // `(x,y,z[,w]) = (...)` or a bare tuple using u/v.
            if rest.starts_with('=') {
                let inner = &t[1..close];
                let parts = math::split_top_level(inner, ",");
                let lhs_tuple = (3..=6).contains(&parts.len())
                    && parts.iter().all(|p| {
                        let p = p.trim();
                        p.eq_ignore_ascii_case("x")
                            || p.eq_ignore_ascii_case("y")
                            || p.eq_ignore_ascii_case("z")
                            || p.eq_ignore_ascii_case("w")
                            || p.eq_ignore_ascii_case("q")
                            || p.eq_ignore_ascii_case("r")
                    });
                if lhs_tuple {
                    return ExprKind::Parametric;
                }
            }
            if close + 1 == t.len() && has_word(t, "u") && has_word(t, "v") {
                return ExprKind::Parametric;
            }
        }
    }
    ExprKind::Surface
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Note {
    pub id: u64,
    pub text: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TableRow {
    #[serde(default)]
    pub x: String,
    #[serde(default)]
    pub y: String,
    #[serde(default)]
    pub z: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Table {
    pub id: u64,
    pub color: [u8; 3],
    pub visible: bool,
    #[serde(default)]
    pub rows: Vec<TableRow>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Folder {
    pub id: u64,
    pub title: String,
    pub open: bool,
    pub visible: bool,
    #[serde(default)]
    pub items: Vec<Item>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Item {
    Expr(Expr),
    Note(Note),
    Table(Table),
    Folder(Folder),
}

impl Item {
    pub fn id(&self) -> u64 {
        match self {
            Item::Expr(e) => e.id,
            Item::Note(n) => n.id,
            Item::Table(t) => t.id,
            Item::Folder(f) => f.id,
        }
    }

}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParamMeta {
    pub min: f64,
    pub max: f64,
    pub step: f64,
    #[serde(default)]
    pub playing: bool,
    /// Animation direction: +1 towards max, -1 towards min.
    #[serde(default = "one_f64")]
    pub dir: f64,
}

impl Default for ParamMeta {
    fn default() -> Self {
        Self {
            min: -10.0,
            max: 10.0,
            step: 0.1,
            playing: false,
            dir: 1.0,
        }
    }
}

impl ParamMeta {
    /// Repair a slider range that would otherwise be impossible to move.
    ///
    /// Saved/imported states can contain `min == max` (a locked slider) or an
    /// inverted range.  Equal bounds are expanded around the current value.
    pub fn sanitize(&mut self, value: &mut f64) {
        if !self.min.is_finite() || !self.max.is_finite() {
            self.min = -10.0;
            self.max = 10.0;
        }
        if self.max < self.min {
            std::mem::swap(&mut self.min, &mut self.max);
        }
        if (self.max - self.min).abs() < 1e-4 {
            let center = if value.is_finite() { *value } else { 0.0 };
            self.min = center - 10.0;
            self.max = center + 10.0;
        }
        if !self.step.is_finite() || self.step < 0.0 {
            self.step = 0.1;
        }
        *value = value.clamp(self.min, self.max);
        if *value <= self.min {
            self.dir = 1.0;
        } else if *value >= self.max {
            self.dir = -1.0;
        }
    }

    /// Widen the range so a typed value outside it is retained.
    pub fn include(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
    }

    /// Advance a playing slider and bounce at the bounds.
    pub fn advance(&mut self, value: &mut f64) {
        if self.max <= self.min {
            return;
        }
        let step = if self.step > 0.0 { self.step } else { 0.01 };
        let dir = if self.dir < 0.0 { -1.0 } else { 1.0 };
        let mut v = *value + step * dir;
        if v >= self.max {
            v = self.max;
            self.dir = -1.0;
        } else if v <= self.min {
            v = self.min;
            self.dir = 1.0;
        }
        *value = v;
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Settings {
    pub grid: bool,
    pub axes: bool,
    pub cube: bool,
    pub subgrid: bool,
    pub ortho: bool,
    /// 0 = native window resolution.
    pub render_height: u32,
    pub ray_steps: u32,
    pub field_size: u32,
    pub point_size: f32,
    pub domain: f32,
    #[serde(default = "yes")]
    pub grid_2d: bool,
    #[serde(default = "yes")]
    pub axes_2d: bool,
    /// Scale the graph target down automatically when frames get expensive.
    #[serde(default = "yes")]
    pub adaptive: bool,
    /// Keep the graph target at full resolution (no adaptive scaling).
    #[serde(default)]
    pub lock_resolution: bool,
    /// 4D+ slice values. In 3D, x/y/z stay visible and w/q/r are sliced.
    /// In 2D, z/w/q/r are sliced and x/y stay visible.
    #[serde(default)]
    pub slice_z: f32,
    #[serde(default)]
    pub slice_w: f32,
    #[serde(default)]
    pub slice_q: f32,
    #[serde(default)]
    pub slice_r: f32,
    /// Animate the `w` slice back and forth through the visible domain.
    #[serde(default)]
    pub slice_w_playing: bool,
    #[serde(default = "one")]
    pub slice_w_dir: f32,
    /// 4D rotation angles (radians) for parametric surfaces.
    #[serde(default)]
    pub rot_xw: f32,
    #[serde(default)]
    pub rot_yw: f32,
    #[serde(default)]
    pub rot_zw: f32,
    #[serde(default)]
    pub rot_playing: bool,
    /// Render implicit 4D surfaces as their full projection onto 3D.
    #[serde(default)]
    pub shadow4: bool,
    /// Spatial coordinates mapped to the 3D view for N-D parametric surfaces.
    #[serde(default = "default_axes3")]
    pub axes3: [u8; 3],
}

fn default_axes3() -> [u8; 3] {
    [0, 1, 2]
}

fn yes() -> bool {
    true
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            grid: true,
            axes: true,
            cube: true,
            subgrid: false,
            ortho: false,
            render_height: 0,
            ray_steps: 128,
            field_size: 384,
            point_size: 0.2,
            domain: 5.0,
            grid_2d: true,
            axes_2d: true,
            adaptive: true,
            lock_resolution: false,
            slice_z: 0.0,
            slice_w: 0.0,
            slice_q: 0.0,
            slice_r: 0.0,
            slice_w_playing: false,
            slice_w_dir: 1.0,
            rot_xw: 0.0,
            rot_yw: 0.0,
            rot_zw: 0.0,
            rot_playing: false,
            shadow4: false,
            axes3: default_axes3(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct State {
    pub version: u32,
    pub title: String,
    #[serde(default)]
    pub items: Vec<Item>,
    /// Pre-items state files stored the expression list here.
    #[serde(default, rename = "expressions", skip_serializing)]
    pub legacy_expressions: Vec<Expr>,
    pub params: [f64; 8],
    #[serde(default)]
    pub param_meta: [ParamMeta; 8],
    pub settings: Settings,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default)]
    pub view2d: View2D,
    pub next_id: u64,
    #[serde(skip)]
    pub used_params: [bool; 8],
    #[serde(skip)]
    pub scene_ids: Vec<u64>,
    /// Spatial dimensions referenced by any visible expression (x,y,z,w,q,r).
    #[serde(skip)]
    pub used_slices: [bool; math::MAX_VARS],
    /// True when a visible expression is a 4D parametric surface.
    #[serde(skip)]
    pub has_parametric4: bool,
}

impl Default for State {
    fn default() -> Self {
        let mut s = Self {
            version: 2,
            title: "Untitled Graph".into(),
            items: Vec::new(),
            legacy_expressions: Vec::new(),
            params: [1.0; 8],
            param_meta: Default::default(),
            settings: Settings::default(),
            mode: Mode::Three,
            view2d: View2D::default(),
            next_id: 1,
            used_params: [false; 8],
            scene_ids: Vec::new(),
            used_slices: [false; math::MAX_VARS],
            has_parametric4: false,
        };
        s.add_expr_with("z=\\sin(x)\\cos(y)", PALETTE[0]);
        s.add_expr_with("x^2+y^2+z^2=4", PALETTE[1]);
        s
    }
}

impl State {
    /// Repair every saved/imported parameter range and clamp its value.
    pub fn sanitize_params(&mut self) {
        for i in 0..8 {
            self.param_meta[i].sanitize(&mut self.params[i]);
        }
    }

    /// Advance every playing parameter by one step. Returns whether any value
    /// changed.
    pub fn advance_playing_params(&mut self) -> bool {
        let mut changed = false;
        for i in 0..8 {
            if !self.used_params[i] {
                continue;
            }
            let meta = &mut self.param_meta[i];
            meta.sanitize(&mut self.params[i]);
            if !meta.playing {
                continue;
            }
            meta.advance(&mut self.params[i]);
            changed = true;
        }
        changed
    }

    /// Whether any parameter used by the scene is animating.
    pub fn any_param_playing(&self) -> bool {
        (0..8).any(|i| self.used_params[i] && self.param_meta[i].playing)
    }

    fn next_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn add_expr(&mut self) -> u64 {
        let color = PALETTE[(self.items.len()) % PALETTE.len()];
        self.add_expr_with("", color)
    }

    pub fn add_expr_with(&mut self, source: &str, color: [u8; 3]) -> u64 {
        let id = self.next_id();
        self.items.push(Item::Expr(Expr {
            id,
            source: source.to_string(),
            color,
            visible: true,
            alpha: 1.0,
            u: default_u(),
            v: default_u(),
            density: default_density(),
            vscale: 1.0,
        }));
        id
    }

    pub fn add_note(&mut self) {
        let id = self.next_id();
        self.items.push(Item::Note(Note {
            id,
            text: String::new(),
        }));
    }

    pub fn add_table(&mut self) {
        let id = self.next_id();
        let color = PALETTE[(self.items.len()) % PALETTE.len()];
        let mut table = Table {
            id,
            color,
            visible: true,
            rows: Vec::new(),
        };
        for _ in 0..3 {
            table.rows.push(TableRow::default());
        }
        self.items.push(Item::Table(table));
    }

    pub fn add_folder(&mut self) {
        let id = self.next_id();
        self.items.push(Item::Folder(Folder {
            id,
            title: "folder".into(),
            open: true,
            visible: true,
            items: Vec::new(),
        }));
    }

    pub fn adopt_items(&mut self, items: Vec<Item>) {
        self.next_id = self.next_id.max(max_id(&items) + 1);
        self.items = items;
    }

    pub fn remove_item(&mut self, id: u64) -> bool {
        remove_in(&mut self.items, id)
    }

    pub fn expr_mut(&mut self, id: u64) -> Option<&mut Expr> {
        find_expr_mut(&mut self.items, id)
    }

    pub fn expr(&self, id: u64) -> Option<&Expr> {
        find_expr(&self.items, id)
    }

    pub fn count_exprs(&self) -> usize {
        count_exprs(&self.items)
    }

    /// Expression ids in display order (for keyboard navigation).
    pub fn expr_ids(&self) -> Vec<u64> {
        let mut out = Vec::new();
        collect_expr_ids(&self.items, &mut out, true);
        out
    }

    /// Every visible expression, flattened; folders that are not visible (or
    /// hidden themselves) are skipped.
    pub fn for_each_expr(&self, mut f: impl FnMut(&Expr)) {
        walk_exprs(&self.items, true, &mut f);
    }

    pub fn gpu_options(&self) -> SceneOptions {
        SceneOptions {
            grid: self.settings.grid,
            axes: self.settings.axes,
            render_height: if self.settings.render_height == 0 {
                None
            } else {
                Some(self.settings.render_height)
            },
            domain: self.settings.domain,
            field_size: self.settings.field_size,
            ortho: self.settings.ortho,
            show_cube: self.settings.cube,
            subgrid: self.settings.subgrid,
            ray_steps: self.settings.ray_steps,
            point_size: self.settings.point_size,
            slice: [
                self.settings.slice_w,
                self.settings.slice_q,
                self.settings.slice_r,
                0.0,
            ],
            rotation4: [
                self.settings.rot_xw,
                self.settings.rot_yw,
                self.settings.rot_zw,
            ],
            axes3: self.settings.axes3,
        }
    }

    pub fn collect_points(&self) -> Vec<PointSpec> {
        let mut out = Vec::new();
        collect_points_in(&self.items, true, &mut out);
        out
    }

    /// Greek-symbol-to-parameter aliases for the current scene.
    ///
    /// Derived from the items on demand; assignment is deterministic for a
    /// given set of expression sources.
    pub fn greek_aliases(&self) -> std::collections::BTreeMap<&'static str, char> {
        let mut sources: Vec<String> = Vec::new();
        self.for_each_expr(|e| sources.push(e.source.clone()));
        let refs: Vec<&str> = sources.iter().map(String::as_str).collect();
        crate::greek::assign(&refs, &PARAM_KEYS)
    }

    /// Rewrite Greek symbols to their assigned parameter letters before
    /// compilation. The displayed source keeps the original symbols; the
    /// typeset preview renders them directly.
    pub fn source_for_compile(&self, source: &str) -> String {
        let aliases = self.greek_aliases();
        crate::greek::substitute(source, &aliases)
    }

    /// Label for a parameter slider: the Greek symbol when that slot is an
    /// alias, otherwise the Latin letter.
    pub fn param_label(&self, i: usize) -> String {
        let aliases = self.greek_aliases();
        crate::greek::symbol_for_slot(&aliases, PARAM_KEYS[i])
            .map(|symbol| symbol.to_string())
            .unwrap_or_else(|| PARAM_KEYS[i].to_string())
    }

    pub fn compile_scene(&mut self) -> CompiledScene {
        let mut out = CompiledScene::default();
        self.used_params = [false; 8];
        self.scene_ids = Vec::new();
        self.used_slices = [false; math::MAX_VARS];
        self.has_parametric4 = false;
        let mut exprs: Vec<Expr> = Vec::new();
        self.for_each_expr(|e| exprs.push(e.clone()));
        for e in exprs {
            if e.source.trim().is_empty() || !e.visible {
                continue;
            }
            let source = self.source_for_compile(&e.source);
            let (main, restriction) = math::split_restriction(&source);
            let main = main.trim().to_string();
            if main.is_empty() {
                continue;
            }
            let color = [
                e.color[0] as f32 / 255.0,
                e.color[1] as f32 / 255.0,
                e.color[2] as f32 / 255.0,
            ];
            let alpha = e.alpha.clamp(0.0, 1.0);
            // 2D parametric/polar curves are compiled by graph2d rather than
            // the 3D scene; still mark their parameters so sliders animate in
            // 2D mode.
            if let Some(kind) = math::classify_2d(&main) {
                let mut programs = Vec::new();
                match kind {
                    math::Curve2D::Parametric => {
                        if let Ok((x, y)) = math::compile_2d_parametric(&main) {
                            programs.push(x);
                            programs.push(y);
                        }
                    }
                    math::Curve2D::Polar => {
                        if let Ok(p) = math::compile_2d_polar(&main) {
                            programs.push(p);
                        }
                    }
                }
                for p in programs {
                    for (i, used) in math::program_param_mask(&p).iter().enumerate() {
                        self.used_params[i] |= *used;
                    }
                    merge_slices(&mut self.used_slices, &p.uses);
                }
            }
            if let Some(ineq) = math::split_inequality(&main) {
                for side in [&ineq.left, &ineq.right] {
                    if let Ok(p) = math::compile_value(side) {
                        for (i, used) in math::program_param_mask(&p).iter().enumerate() {
                            self.used_params[i] |= *used;
                        }
                    }
                }
            }
            match classify_source(&source) {
                ExprKind::Vector => match math::compile_vector(&main) {
                    Ok(f) => {
                        out.uses_time |= f.x.uses[math::TIME_SLOT]
                            || f.y.uses[math::TIME_SLOT]
                            || f.z.uses[math::TIME_SLOT];
                        for m in [
                            math::program_param_mask(&f.x),
                            math::program_param_mask(&f.y),
                            math::program_param_mask(&f.z),
                        ] {
                            for (i, used) in m.iter().enumerate() {
                                self.used_params[i] |= *used;
                            }
                        }
                        merge_slices(&mut self.used_slices, &f.x.uses);
                        merge_slices(&mut self.used_slices, &f.y.uses);
                        merge_slices(&mut self.used_slices, &f.z.uses);
                        out.vectors.push(gpu::VectorSpec {
                            fx: f.x,
                            fy: f.y,
                            fz: f.z,
                            color,
                            alpha,
                            density: e.density.clamp(2, 12),
                            scale: e.vscale.clamp(0.05, 4.0),
                        });
                    }
                    Err(err) => out.errors.push((e.id, err)),
                },
                ExprKind::Parametric => match math::compile_parametric(&main) {
                    Ok(p) => {
                        out.uses_time |= p.x.uses[math::TIME_SLOT]
                            || p.y.uses[math::TIME_SLOT]
                            || p.z.uses[math::TIME_SLOT]
                            || p.w
                                .as_ref()
                                .is_some_and(|w| w.uses[math::TIME_SLOT])
                            || p.q
                                .as_ref()
                                .is_some_and(|q| q.uses[math::TIME_SLOT])
                            || p.r
                                .as_ref()
                                .is_some_and(|r| r.uses[math::TIME_SLOT]);
                        for m in [
                            math::program_param_mask(&p.x),
                            math::program_param_mask(&p.y),
                            math::program_param_mask(&p.z),
                        ] {
                            for (i, used) in m.iter().enumerate() {
                                self.used_params[i] |= *used;
                            }
                        }
                        merge_slices(&mut self.used_slices, &p.x.uses);
                        merge_slices(&mut self.used_slices, &p.y.uses);
                        merge_slices(&mut self.used_slices, &p.z.uses);
                        if let Some(w) = &p.w {
                            merge_slices(&mut self.used_slices, &w.uses);
                            self.has_parametric4 = true;
                        }
                        if let Some(q) = &p.q {
                            merge_slices(&mut self.used_slices, &q.uses);
                            self.has_parametric4 = true;
                        }
                        if let Some(r) = &p.r {
                            merge_slices(&mut self.used_slices, &r.uses);
                            self.has_parametric4 = true;
                        }
                        out.parametric.push(gpu::ParametricSpec {
                            x: p.x,
                            y: p.y,
                            z: p.z,
                            w: p.w,
                            q: p.q,
                            r: p.r,
                            u: e.u,
                            v: e.v,
                            color,
                            alpha,
                        });
                    }
                    Err(err) => out.errors.push((e.id, err)),
                },
                ExprKind::Surface => match math::compile(&main) {
                    Ok(c) => {
                        out.uses_time |= c.uses[math::TIME_SLOT];
                        if let Some(body) = &restriction {
                            if let Ok(condition) = math::compile_condition(body) {
                                for cmp in &condition.comparisons {
                                    out.uses_time |= cmp.left.uses[math::TIME_SLOT]
                                        || cmp.right.uses[math::TIME_SLOT];
                                }
                            }
                        }
                        for ch in math::param_names(&c) {
                            if let Some(i) = PARAM_KEYS.iter().position(|k| *k == ch) {
                                self.used_params[i] = true;
                            }
                        }
                        if let Some((ch, _)) = c.param {
                            if let Some(i) = PARAM_KEYS.iter().position(|k| *k == ch) {
                                self.used_params[i] = true;
                            }
                        }
                        merge_slices(&mut self.used_slices, &c.uses);
                        self.scene_ids.push(e.id);
                        out.surfaces.push(ExpressionSpec {
                            source: main,
                            color,
                            hidden: false,
                            restriction,
                            alpha,
                            shadow: self.settings.shadow4
                                && c.kind == math::SurfaceKind::Implicit
                                && c.uses[3],
                        });
                    }
                    Err(err) => out.errors.push((e.id, err)),
                },
            }
        }
        out
    }

    pub fn defined_params(&self) -> [Option<f64>; 8] {
        let mut out = [None; 8];
        self.for_each_expr(|e| {
            let source = self.source_for_compile(&e.source);
            if let Ok(c) = math::compile(&source) {
                if let Some((ch, v)) = c.param {
                    if let Some(i) = PARAM_KEYS.iter().position(|k| *k == ch) {
                        out[i] = Some(v);
                    }
                }
            }
        });
        out
    }
}

fn merge_slices(dst: &mut [bool; math::MAX_VARS], uses: &[bool; math::VAR_SLOTS]) {
    for (i, used) in uses[..math::MAX_VARS].iter().enumerate() {
        dst[i] |= *used;
    }
}

fn remove_in(items: &mut Vec<Item>, id: u64) -> bool {
    if let Some(pos) = items.iter().position(|i| i.id() == id) {
        items.remove(pos);
        return true;
    }
    for item in items.iter_mut() {
        if let Item::Folder(f) = item {
            if remove_in(&mut f.items, id) {
                return true;
            }
        }
    }
    false
}

fn find_expr(items: &[Item], id: u64) -> Option<&Expr> {
    for item in items {
        match item {
            Item::Expr(e) if e.id == id => return Some(e),
            Item::Folder(f) => {
                if let Some(e) = find_expr(&f.items, id) {
                    return Some(e);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_expr_mut(items: &mut [Item], id: u64) -> Option<&mut Expr> {
    for item in items {
        match item {
            Item::Expr(e) if e.id == id => return Some(e),
            Item::Folder(f) => {
                if let Some(e) = find_expr_mut(&mut f.items, id) {
                    return Some(e);
                }
            }
            _ => {}
        }
    }
    None
}

fn count_exprs(items: &[Item]) -> usize {
    let mut n = 0;
    for item in items {
        match item {
            Item::Expr(_) => n += 1,
            Item::Folder(f) => n += count_exprs(&f.items),
            _ => {}
        }
    }
    n
}

fn collect_expr_ids(items: &[Item], out: &mut Vec<u64>, _visible: bool) {
    for item in items {
        match item {
            Item::Expr(e) => out.push(e.id),
            Item::Folder(f) => {
                if f.open {
                    collect_expr_ids(&f.items, out, _visible);
                }
            }
            _ => {}
        }
    }
}

fn walk_exprs(items: &[Item], visible: bool, f: &mut impl FnMut(&Expr)) {
    for item in items {
        match item {
            Item::Expr(e) => {
                if visible && e.visible {
                    f(e);
                }
            }
            Item::Folder(folder) => {
                if visible && folder.visible {
                    walk_exprs(&folder.items, true, f);
                } else {
                    // Still allow parameter/point collection when the folder is
                    // hidden? No: hidden means hidden everywhere.
                }
            }
            _ => {}
        }
    }
}

fn collect_points_in(items: &[Item], visible: bool, out: &mut Vec<PointSpec>) {
    for item in items {
        match item {
            Item::Table(t) => {
                if visible && t.visible {
                    for row in &t.rows {
                        let x = row.x.trim().parse::<f32>();
                        let y = row.y.trim().parse::<f32>();
                        let z = row.z.trim().parse::<f32>();
                        if let (Ok(x), Ok(y), Ok(z)) = (x, y, z) {
                            if x.is_finite() && y.is_finite() && z.is_finite() {
                                out.push(PointSpec {
                                    x,
                                    y,
                                    z,
                                    color: [
                                        t.color[0] as f32 / 255.0,
                                        t.color[1] as f32 / 255.0,
                                        t.color[2] as f32 / 255.0,
                                    ],
                                });
                            }
                        }
                    }
                }
            }
            Item::Folder(f) => {
                if visible && f.visible {
                    collect_points_in(&f.items, true, out);
                }
            }
            _ => {}
        }
    }
}

pub fn data_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("modes-native")
}

pub fn captures_dir() -> PathBuf {
    data_dir().join("captures")
}

pub fn state_path() -> PathBuf {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("modes-native").join("state.json")
}

pub fn parse_state(text: &str) -> Option<State> {
    let mut s: State = serde_json::from_str(text).ok()?;
    if s.items.is_empty() && !s.legacy_expressions.is_empty() {
        s.items = std::mem::take(&mut s.legacy_expressions)
            .into_iter()
            .map(Item::Expr)
            .collect();
    }
    s.next_id = s.next_id.max(max_id(&s.items) + 1).max(1);
    s.used_params = [false; 8];
    s.scene_ids = Vec::new();
    s.used_slices = [false; math::MAX_VARS];
    s.has_parametric4 = false;
    s.sanitize_params();
    Some(s)
}

pub fn load_state() -> State {
    let path = state_path();
    match std::fs::read_to_string(&path) {
        Ok(text) => parse_state(&text).unwrap_or_else(|| {
            log::warn!("failed to parse {}", path.display());
            State::default()
        }),
        Err(_) => State::default(),
    }
}

fn max_id(items: &[Item]) -> u64 {
    let mut m = 0;
    for item in items {
        m = m.max(item.id());
        if let Item::Folder(f) = item {
            m = m.max(max_id(&f.items));
        }
    }
    m
}

pub fn save_state(state: &State) {
    let path = state_path();
    if let Some(dir) = path.parent() {
        if let Err(err) = std::fs::create_dir_all(dir) {
            log::warn!("cannot create {}: {err}", dir.display());
            return;
        }
    }
    match serde_json::to_string_pretty(state) {
        Ok(text) => {
            if let Err(err) = std::fs::write(&path, text) {
                log::warn!("cannot write {}: {err}", path.display());
            }
        }
        Err(err) => log::warn!("cannot serialize state: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrates_legacy_expression_state() {
        let json = r#"{
            "version": 1,
            "title": "old",
            "expressions": [
                {"id": 1, "source": "z=x", "color": [1,2,3], "visible": true},
                {"id": 5, "source": "y=x", "color": [4,5,6], "visible": false}
            ],
            "params": [1,1,1,1,1,1,1,1],
            "settings": {
                "grid": true, "axes": true, "cube": true, "subgrid": false,
                "ortho": false, "render_height": 0, "ray_steps": 64,
                "field_size": 128, "point_size": 0.2, "domain": 5.0
            },
            "next_id": 6
        }"#;
        let s = parse_state(json).expect("parse");
        assert_eq!(s.items.len(), 2);
        assert_eq!(s.next_id, 6);
        match &s.items[1] {
            Item::Expr(e) => assert!(!e.visible),
            _ => panic!("expected expr"),
        }
    }

    #[test]
    fn greek_sigma_maps_to_a_parameter_and_compiles() {
        let mut s = State::default();
        s.items.clear();
        s.add_expr_with(r"y = \exp(-x^2/(2\sigma^2))", [200, 60, 60]);
        let scene = s.compile_scene();
        assert!(scene.errors.is_empty(), "{:?}", scene.errors);
        let aliases = s.greek_aliases();
        assert_eq!(aliases.get("sigma"), Some(&'a'));
        assert_eq!(s.param_label(0), "σ");
        assert!(s.used_params[0]);
        assert_eq!(s.source_for_compile(r"\sigma"), "a");
    }

    #[test]
    fn display_math_formula_with_sigma_compiles() {
        let mut s = State::default();
        s.items.clear();
        let source = "\\[\nY(x) =\n\\exp\\left(-\n\\frac{x^{2}}{2\\sigma^{2}}\\right)\n\\]";
        s.add_expr_with(source, [200, 60, 60]);
        let scene = s.compile_scene();
        assert!(scene.errors.is_empty(), "{:?}", scene.errors);
        assert_eq!(s.param_label(0), "σ");
        assert!(s.used_params[0]);
    }

    #[test]
    fn compile_scene_respects_folders_and_visibility() {
        let mut s = State::default();
        let mut folder = Folder {
            id: 10,
            title: "group".into(),
            open: true,
            visible: true,
            items: vec![Item::Expr(Expr {
                id: 11,
                source: "z=x+y".into(),
                color: [1, 2, 3],
                visible: true,
                alpha: 1.0,
                u: [0.0, 6.2831855],
                v: [0.0, 6.2831855],
                density: 5,
                vscale: 1.0,
            })],
        };
        s.items.push(Item::Folder(folder.clone()));
        let scene = s.compile_scene();
        assert!(scene.errors.is_empty());
        assert_eq!(scene.surfaces.len(), 3);
        assert_eq!(s.scene_ids.len(), 3);

        folder.visible = false;
        *s.items.last_mut().unwrap() = Item::Folder(folder);
        let scene = s.compile_scene();
        assert_eq!(scene.surfaces.len(), 2, "hidden folder excluded");
    }

    #[test]
    fn table_points_parse_numbers() {
        let mut s = State::default();
        s.add_table();
        if let Some(Item::Table(t)) = s.items.last_mut() {
            t.rows[0].x = "1".into();
            t.rows[0].y = "2".into();
            t.rows[0].z = "3".into();
            t.rows[1].x = "bad".into();
            t.rows[1].y = "2".into();
            t.rows[1].z = "3".into();
        }
        let pts = s.collect_points();
        assert_eq!(pts.len(), 1);
        assert_eq!(pts[0].x, 1.0);
    }

    #[test]
    fn parameter_ranges_are_repaired() {
        let mut meta = ParamMeta {
            min: 1.0,
            max: 1.0,
            step: 0.1,
            playing: false,
            dir: 1.0,
        };
        let mut value = 1.0;
        meta.sanitize(&mut value);
        assert!(meta.max > meta.min, "equal range must be expanded");
        assert!((meta.min..=meta.max).contains(&value));

        let mut inverted = ParamMeta {
            min: 10.0,
            max: -10.0,
            step: 0.1,
            playing: false,
            dir: 1.0,
        };
        let mut value = 25.0;
        inverted.sanitize(&mut value);
        assert!(inverted.min < inverted.max, "inverted range must be swapped");
        assert!((inverted.min..=inverted.max).contains(&value));
    }

    #[test]
    fn typed_parameter_value_expands_the_range() {
        let mut meta = ParamMeta {
            min: -10.0,
            max: 10.0,
            step: 1.0,
            playing: false,
            dir: 1.0,
        };
        meta.include(22.0);
        assert_eq!(meta.max, 22.0);
        meta.include(-100.0);
        assert_eq!(meta.min, -100.0);
    }

    #[test]
    fn playing_parameter_bounces_between_bounds() {
        let mut meta = ParamMeta {
            min: 0.0,
            max: 1.0,
            step: 0.6,
            playing: true,
            dir: 1.0,
        };
        let mut v = 0.0;
        meta.advance(&mut v);
        assert!((v - 0.6).abs() < 1e-6);
        meta.advance(&mut v); // overshoots max: clamp and reverse
        assert!((v - 1.0).abs() < 1e-6);
        assert_eq!(meta.dir, -1.0);
        meta.advance(&mut v);
        assert!((v - 0.4).abs() < 1e-6);
        meta.advance(&mut v); // overshoots min: clamp and reverse
        assert!((v - 0.0).abs() < 1e-6);
        assert_eq!(meta.dir, 1.0);
    }
}

#[cfg(test)]
mod roundtrip_tests {
    use super::*;

    #[test]
    fn parameter_values_keep_typed_precision() {
        let mut s = State::default();
        s.params[0] = 0.234124;
        s.params[1] = 5.3412314;
        s.params[2] = 5.123123;
        let json = serde_json::to_string(&s).unwrap();
        let back = parse_state(&json).unwrap();
        assert_eq!(back.params[0], 0.234124);
        assert_eq!(back.params[1], 5.3412314);
        assert_eq!(back.params[2], 5.123123);
    }

    #[test]
    fn items_roundtrip_keeps_sources() {
        let mut s = State::default();
        s.add_expr_with("z=x^2", [1, 2, 3]);
        s.add_note();
        s.add_table();
        s.add_folder();
        let json = serde_json::to_string(&s).unwrap();
        eprintln!("JSON: {}", &json[..json.len().min(1200)]);
        let back = parse_state(&json).unwrap();
        assert_eq!(back.items.len(), s.items.len());
        match &back.items[0] {
            Item::Expr(e) => assert_eq!(e.source, "z=\\sin(x)\\cos(y)"),
            _ => panic!(),
        }
    }

    #[test]
    fn legacy_backup_migrates_sources() {
        let Ok(text) = std::fs::read_to_string("/tmp/opencode/state.backup.json") else {
            eprintln!("legacy fixture not present; skipping");
            return;
        };
        let s = parse_state(&text).unwrap();
        for (i, item) in s.items.iter().enumerate().take(4) {
            if let Item::Expr(e) = item {
                eprintln!("item {i}: id={} source={:?}", e.id, e.source);
            }
        }
        match &s.items[0] {
            Item::Expr(e) => assert_eq!(e.source, "z=\\sin(x)\\cos(y)"),
            _ => panic!(),
        }
    }
}

#[cfg(test)]
mod classify_tests {
    use super::*;

    #[test]
    fn expressions_are_classified_correctly() {
        assert_eq!(classify_source("(x-1)^2+y^2+z^2=4"), ExprKind::Surface);
        assert_eq!(classify_source("(x^2+y^2+z^2)=4"), ExprKind::Surface);
        assert_eq!(classify_source("z=sin(x)"), ExprKind::Surface);
        assert_eq!(
            classify_source("(x,y,z)=(u*cos(v), u*sin(v), v)"),
            ExprKind::Parametric
        );
        assert_eq!(
            classify_source("(cos(u), sin(u), v)"),
            ExprKind::Parametric
        );
        assert_eq!(classify_source("field=(-y, x, 0)"), ExprKind::Vector);
    }
}

#[cfg(test)]
mod time_tests {
    use super::*;

    #[test]
    fn detects_time_dependent_scene_expressions() {
        let mut s = State::default();
        s.items.clear();
        s.add_expr_with("z = sin(x + t)", [1, 2, 3]);
        assert!(s.compile_scene().uses_time);

        let mut s = State::default();
        s.items.clear();
        s.add_expr_with("z = sin(x + y)", [1, 2, 3]);
        assert!(!s.compile_scene().uses_time);

        let mut s = State::default();
        s.items.clear();
        s.add_expr_with(r"z = sin(x)\{t > 0\}", [1, 2, 3]);
        assert!(s.compile_scene().uses_time);
    }

    #[test]
    fn playing_parameters_are_reported() {
        let mut s = State::default();
        s.used_params[0] = true;
        assert!(!s.any_param_playing());
        s.param_meta[0].playing = true;
        assert!(s.any_param_playing());
    }
}
