//! Bundled preset scenes: complete 2D/3D examples covering every renderer.
//!
//! Presets are static data, so they work offline and are validated by tests
//! with the same parser/compiler the app uses.

use crate::mathview;
use crate::state::{Mode, View2D};
use crate::ui::UiActions;

const RED: [u8; 3] = [199, 68, 64];
const BLUE: [u8; 3] = [45, 112, 179];
const GREEN: [u8; 3] = [56, 140, 70];
const PURPLE: [u8; 3] = [96, 66, 166];
const ORANGE: [u8; 3] = [250, 126, 25];

const TAU32: f32 = std::f32::consts::TAU;
const PI32: f32 = std::f32::consts::PI;
const TAU64: f64 = std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    Surfaces,
    Implicit,
    Parametric,
    Fields,
    Restricted,
    Animated,
    TwoD,
    Polar,
    Inequalities,
    Showcase,
    MultiD,
}

impl Category {
    pub const ALL: [Category; 11] = [
        Category::Surfaces,
        Category::Implicit,
        Category::Parametric,
        Category::Fields,
        Category::Restricted,
        Category::Animated,
        Category::TwoD,
        Category::Polar,
        Category::Inequalities,
        Category::Showcase,
        Category::MultiD,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Category::Surfaces => "3D surfaces",
            Category::Implicit => "Implicit 3D",
            Category::Parametric => "Parametric",
            Category::Fields => "Vector fields",
            Category::Restricted => "Restrictions & opacity",
            Category::Animated => "Animated",
            Category::TwoD => "2D functions",
            Category::Polar => "2D polar & parametric",
            Category::Inequalities => "Inequalities",
            Category::Showcase => "Showcase scenes",
            Category::MultiD => "ND graphing",
        }
    }
}

#[derive(Clone, Copy)]
pub struct PresetExpr {
    pub source: &'static str,
    pub color: [u8; 3],
    pub alpha: f32,
    /// u range for parametric surfaces; t range for 2D curves.
    pub u: [f32; 2],
    /// v range for parametric surfaces.
    pub v: [f32; 2],
    pub density: u32,
    pub vscale: f32,
}

impl PresetExpr {
    pub const fn new(source: &'static str, color: [u8; 3]) -> Self {
        Self {
            source,
            color,
            alpha: 1.0,
            u: [0.0, TAU32],
            v: [0.0, TAU32],
            density: 5,
            vscale: 1.0,
        }
    }

    pub const fn with_uv(mut self, u: [f32; 2], v: [f32; 2]) -> Self {
        self.u = u;
        self.v = v;
        self
    }

    pub const fn with_t(mut self, t: [f32; 2]) -> Self {
        self.u = t;
        self
    }

    pub const fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub const fn with_density(mut self, density: u32) -> Self {
        self.density = density;
        self
    }

    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.vscale = scale;
        self
    }
}

#[derive(Clone, Copy)]
pub struct PresetParam {
    pub index: usize,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub playing: bool,
}

const fn param(
    index: usize,
    value: f64,
    min: f64,
    max: f64,
    step: f64,
    playing: bool,
) -> PresetParam {
    PresetParam {
        index,
        value,
        min,
        max,
        step,
        playing,
    }
}

#[derive(Clone, Copy)]
pub struct PresetView {
    pub domain: Option<f32>,
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
    pub ortho: Option<bool>,
    pub view2d: Option<View2D>,
    pub slice_z: Option<f32>,
    pub slice_w: Option<f32>,
    pub slice_q: Option<f32>,
    pub slice_r: Option<f32>,
    pub shadow: Option<bool>,
    pub rotation4_deg: Option<[f32; 3]>,
    pub axes3: Option<[u8; 3]>,
}

const VIEW_2D: View2D = View2D {
    xmin: -10.0,
    xmax: 10.0,
    ymin: -7.0,
    ymax: 7.0,
};

impl PresetView {
    pub const DEFAULT: Self = Self {
        domain: Some(5.0),
        yaw: None,
        pitch: None,
        ortho: None,
        view2d: None,
        slice_z: None,
        slice_w: None,
        slice_q: None,
        slice_r: None,
        shadow: None,
        rotation4_deg: None,
        axes3: None,
    };

    pub const fn view2d(mut self, view: View2D) -> Self {
        self.view2d = Some(view);
        self
    }

    pub const fn domain(mut self, domain: f32) -> Self {
        self.domain = Some(domain);
        self
    }

    pub const fn slice_w(mut self, value: f32) -> Self {
        self.slice_w = Some(value);
        self
    }

    pub const fn slice_q(mut self, value: f32) -> Self {
        self.slice_q = Some(value);
        self
    }

    pub const fn slice_r(mut self, value: f32) -> Self {
        self.slice_r = Some(value);
        self
    }

    pub const fn shadow(mut self, on: bool) -> Self {
        self.shadow = Some(on);
        self
    }

    pub const fn rotation4_deg(mut self, angles: [f32; 3]) -> Self {
        self.rotation4_deg = Some(angles);
        self
    }

    pub const fn axes3(mut self, axes: [u8; 3]) -> Self {
        self.axes3 = Some(axes);
        self
    }

}

pub struct Preset {
    pub id: &'static str,
    pub title: &'static str,
    pub category: Category,
    pub mode: Mode,
    pub blurb: &'static str,
    pub tags: &'static [&'static str],
    pub expressions: &'static [PresetExpr],
    pub params: &'static [PresetParam],
    pub view: PresetView,
}

const fn e(source: &'static str, color: [u8; 3]) -> PresetExpr {
    PresetExpr::new(source, color)
}

macro_rules! preset {
    ($id:expr, $title:expr, $category:expr, $mode:expr, $blurb:expr, $tags:expr, $exprs:expr) => {
        Preset {
            id: $id,
            title: $title,
            category: $category,
            mode: $mode,
            blurb: $blurb,
            tags: $tags,
            expressions: $exprs,
            params: &[],
            view: PresetView::DEFAULT,
        }
    };
    ($id:expr, $title:expr, $category:expr, $mode:expr, $blurb:expr, $tags:expr, $exprs:expr, $view:expr) => {
        Preset {
            id: $id,
            title: $title,
            category: $category,
            mode: $mode,
            blurb: $blurb,
            tags: $tags,
            expressions: $exprs,
            params: &[],
            view: $view,
        }
    };
    ($id:expr, $title:expr, $category:expr, $mode:expr, $blurb:expr, $tags:expr, $exprs:expr, $params:expr, $view:expr) => {
        Preset {
            id: $id,
            title: $title,
            category: $category,
            mode: $mode,
            blurb: $blurb,
            tags: $tags,
            expressions: $exprs,
            params: $params,
            view: $view,
        }
    };
}

pub static PRESETS: &[Preset] = &[
    // ---------------------------------------------------------- 3D explicit
    preset!("ripple", "Ripple", Category::Surfaces, Mode::Three,
        "The classic product of two waves.",
        &["surface", "wave"], &[e(r"z=\sin(x)\cos(y)", RED)]),
    preset!("saddle", "Saddle", Category::Surfaces, Mode::Three,
        "A hyperbolic paraboloid: positive curvature one way, negative the other.",
        &["surface", "quadric"], &[e(r"z=x^2-y^2", BLUE)]),
    preset!("paraboloid", "Paraboloid", Category::Surfaces, Mode::Three,
        "The surface of a satellite dish.",
        &["surface", "quadric"], &[e(r"z=x^2+y^2", GREEN)]),
    preset!("cone", "Cone", Category::Surfaces, Mode::Three,
        "A circular cone around the z-axis.",
        &["surface"], &[e(r"z=\sqrt{x^2+y^2}", ORANGE)]),
    preset!("gaussian", "Gaussian hill", Category::Surfaces, Mode::Three,
        "A smooth bell-shaped mound.",
        &["surface", "statistics"], &[e(r"z=\exp(-(x^2+y^2))", PURPLE)]),
    preset!("mexican-hat", "Mexican hat", Category::Surfaces, Mode::Three,
        "A central bump with a surrounding moat.",
        &["surface", "wave"], &[e(r"z=(1-x^2-y^2)*\exp(-(x^2+y^2))", RED)]),
    preset!("radial-waves", "Radial waves", Category::Surfaces, Mode::Three,
        "Concentric ripples from the origin.",
        &["surface", "wave", "polar"], &[e(r"z=\sin(x^2+y^2)", BLUE)]),
    preset!("egg-carton", "Egg carton", Category::Surfaces, Mode::Three,
        "A doubly periodic surface on a square grid.",
        &["surface", "periodic"], &[e(r"z=\sin(x)\sin(y)", GREEN)]),
    preset!("monkey-saddle", "Monkey saddle", Category::Surfaces, Mode::Three,
        "Three valleys and three hills around the origin.",
        &["surface", "cubic"], &[e(r"z=x^3-3*x*y^2", ORANGE)]),
    preset!("funnel", "Logarithmic funnel", Category::Surfaces, Mode::Three,
        "A logarithmic well with a singularity at the origin.",
        &["surface", "log"], &[e(r"z=\ln(x^2+y^2)", PURPLE)]),
    preset!("interference", "Two-source interference", Category::Surfaces, Mode::Three,
        "Waves radiating from two points.",
        &["surface", "wave"], &[e(r"z=\sin(\sqrt{(x-1)^2+y^2})+\sin(\sqrt{(x+1)^2+y^2})", RED)]),
    preset!("sinc-surface", "Sinc surface", Category::Surfaces, Mode::Three,
        "The radial sinc function, regularized at the origin.",
        &["surface", "signal"], &[e(r"z=\sin(\sqrt{x^2+y^2})/(\sqrt{x^2+y^2}+0.001)", BLUE)]),

    // ---------------------------------------------------------- 3D implicit
    preset!("sphere", "Sphere", Category::Implicit, Mode::Three,
        "The simplest implicit quadric.",
        &["implicit", "quadric"], &[e(r"x^2+y^2+z^2=4", BLUE)]),
    preset!("ellipsoid", "Ellipsoid", Category::Implicit, Mode::Three,
        "Different semi-axes in each coordinate direction.",
        &["implicit", "quadric"], &[e(r"x^2/4+y^2+z^2/9=1", GREEN)]),
    preset!("torus", "Torus", Category::Implicit, Mode::Three,
        "A ring surface built from the distance to the z-axis.",
        &["implicit"], &[e(r"(\sqrt{x^2+y^2}-2)^2+z^2=1", ORANGE)]),
    preset!("gyroid", "Gyroid", Category::Implicit, Mode::Three,
        "A famous triply periodic minimal surface.",
        &["implicit", "periodic", "heavy"], &[e(r"\sin(x)\cos(y)+\sin(y)\cos(z)+\sin(z)\cos(x)=0", PURPLE)]),
    preset!("heart-surface", "Heart surface", Category::Implicit, Mode::Three,
        "Taubin's algebraic heart.",
        &["implicit", "art"], &[e(r"(x^2+(9/4)*y^2+z^2-1)^3-x^2*z^3-(9/80)*y^2*z^3=0", RED)]),
    preset!("cylinder", "Cylinder", Category::Implicit, Mode::Three,
        "A vertical circular cylinder.",
        &["implicit", "quadric"], &[e(r"x^2+y^2=2", BLUE)]),
    preset!("implicit-cone", "Double cone", Category::Implicit, Mode::Three,
        "Both nappes of a cone around the z-axis.",
        &["implicit", "quadric"], &[e(r"z^2=x^2+y^2", GREEN)]),
    preset!("hyperboloid", "Hyperboloid", Category::Implicit, Mode::Three,
        "A one-sheet hyperboloid.",
        &["implicit", "quadric"], &[e(r"x^2+y^2-z^2=1", ORANGE)]),
    preset!("octahedron", "Octahedron", Category::Implicit, Mode::Three,
        "A crystalline surface made from absolute values.",
        &["implicit", "polyhedron"], &[e(r"abs(x)+abs(y)+abs(z)=3", PURPLE)]),
    preset!("cosine-field", "Cosine level set", Category::Implicit, Mode::Three,
        "A triply periodic trigonometric surface.",
        &["implicit", "periodic"], &[e(r"\cos(x)+\cos(y)+\cos(z)=0", RED)]),

    // -------------------------------------------------------- parametric 3D
    preset!("param-sphere", "Parametric sphere", Category::Parametric, Mode::Three,
        "A sphere parameterized by latitude and longitude.",
        &["parametric", "mesh"], &[e(r"(x,y,z)=(\sin(u)*\cos(v),\cos(u),\sin(u)*\sin(v))", BLUE).with_uv([0.0, PI32], [0.0, TAU32])]),
    preset!("param-torus", "Parametric torus", Category::Parametric, Mode::Three,
        "A donut with major radius 2.",
        &["parametric", "mesh"], &[e(r"(x,y,z)=((2+\cos(u))*\cos(v),(2+\cos(u))*\sin(v),\sin(u))", ORANGE)]),
    preset!("helicoid", "Helicoid", Category::Parametric, Mode::Three,
        "A ruled spiral surface.",
        &["parametric", "mesh"], &[e(r"(x,y,z)=(u*\cos(v),u*\sin(v),v)", GREEN).with_uv([0.0, 2.0], [0.0, TAU32])]),
    preset!("mobius", "Möbius strip", Category::Parametric, Mode::Three,
        "A one-sided surface with a half twist.",
        &["parametric", "topology"], &[e(r"(x,y,z)=((1+u*\cos(v/2))*\cos(v),(1+u*\cos(v/2))*\sin(v),u*\sin(v/2))", PURPLE).with_uv([-0.5, 0.5], [0.0, TAU32])]),
    preset!("enneper", "Enneper surface", Category::Parametric, Mode::Three,
        "A classic minimal surface with self-intersections.",
        &["parametric", "minimal"], &[e(r"(x,y,z)=(u-u^3/3+u*v^2,v-v^3/3+v*u^2,u^2-v^2)", RED).with_uv([-2.0, 2.0], [-2.0, 2.0])]),
    preset!("seashell", "Seashell", Category::Parametric, Mode::Three,
        "A spiraling shell surface.",
        &["parametric", "art"], &[e(r"(x,y,z)=(u*\cos(v)*(1+\cos(u)),u*\sin(v)*(1+\cos(u)),u*\sin(u))", GREEN).with_uv([0.0, 4.0*PI32], [0.0, TAU32])]),
    preset!("superellipsoid", "Superellipsoid", Category::Parametric, Mode::Three,
        "A rounded cube-like parametric surface.",
        &["parametric", "mesh"], &[e(r"(x,y,z)=(\cos(u)^3*\cos(v)^3,\cos(u)^3*\sin(v)^3,\sin(u)^3)", BLUE).with_uv([-PI32/2.0, PI32/2.0], [0.0, TAU32])]),

    // ----------------------------------------------------------- vector fields
    preset!("rotation-field", "Rotation field", Category::Fields, Mode::Three,
        "A circulating vector field around the z-axis.",
        &["vector"], &[e(r"field=(-y,x,0)", GREEN).with_density(6)]),
    preset!("source-field", "Radial source", Category::Fields, Mode::Three,
        "Vectors pointing away from the origin.",
        &["vector"], &[e(r"field=(x,y,0)", BLUE).with_density(6).with_scale(0.7)]),
    preset!("saddle-field", "Saddle field", Category::Fields, Mode::Three,
        "Flow inward along one axis and outward along another.",
        &["vector"], &[e(r"field=(x,-y,0)", ORANGE).with_density(6)]),
    preset!("helix-field", "Helical field", Category::Fields, Mode::Three,
        "Rotation plus a vertical lift.",
        &["vector"], &[e(r"field=(-y,x,1)", PURPLE).with_density(6)]),

    // ------------------------------------------------- restrictions and opacity
    preset!("clipped-ripple", "Clipped ripple", Category::Restricted, Mode::Three,
        "A wave restricted to a central strip.",
        &["restriction"], &[e(r"z=\sin(x)\cos(y)\{-2<x<2\}", RED)]),
    preset!("half-sphere", "Half sphere", Category::Restricted, Mode::Three,
        "The upper half of a sphere.",
        &["restriction"], &[e(r"x^2+y^2+z^2=4\{z>0\}", BLUE)]),
    preset!("restricted-saddle", "Disc saddle", Category::Restricted, Mode::Three,
        "A saddle clipped to a disc.",
        &["restriction"], &[e(r"z=x^2-y^2\{x^2+y^2<9\}", GREEN)]),
    preset!("translucent-torus", "Translucent torus", Category::Restricted, Mode::Three,
        "Opacity reveals the far side of the ring.",
        &["opacity", "implicit"], &[e(r"(\sqrt{x^2+y^2}-2)^2+z^2=1", ORANGE).with_alpha(0.45)]),

    // --------------------------------------------------------------- animated
    preset!("traveling-wave", "Traveling wave", Category::Animated, Mode::Three,
        "Play the parameter to move the wave.",
        &["animated", "parameter"], &[e(r"z=\sin(x-a)*\cos(y)", RED)],
        &[param(0, 0.0, 0.0, TAU64, 0.05, true)], PresetView::DEFAULT),
    preset!("breathing-sphere", "Breathing sphere", Category::Animated, Mode::Three,
        "The radius follows the animated parameter a.",
        &["animated", "parameter", "implicit"], &[e(r"x^2+y^2+z^2=a^2", BLUE)],
        &[param(0, 2.0, 1.0, 4.0, 0.05, true)], PresetView::DEFAULT),
    preset!("rotating-ripples", "Rotating ripples", Category::Animated, Mode::Three,
        "A wave pattern with a moving phase.",
        &["animated", "parameter"], &[e(r"z=\sin(x+a)*\cos(y-a)", GREEN)],
        &[param(0, 0.0, 0.0, TAU64, 0.05, true)], PresetView::DEFAULT),
    preset!("animated-lissajous", "Animated Lissajous", Category::Animated, Mode::Two,
        "Two frequencies trade places as a changes.",
        &["animated", "parameter", "parametric"], &[e(r"(\sin(a*t),\sin(3*t))", PURPLE)],
        &[param(0, 2.0, 1.0, 6.0, 0.05, true)],
        PresetView::DEFAULT.view2d(VIEW_2D)),

    // --------------------------------------------------------------- 2D basics
    preset!("trig-family", "Trig family", Category::TwoD, Mode::Two,
        "Three trigonometric curves in one scene.",
        &["2d", "trig"], &[
            e(r"y=\sin(x)", RED),
            e(r"y=\cos(x)", BLUE),
            e(r"y=\sin(x)+\cos(2*x)", GREEN),
        ], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("parabola", "Parabola", Category::TwoD, Mode::Two,
        "The graph of x squared.",
        &["2d", "quadratic"], &[e(r"y=x^2", BLUE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("reciprocal", "Reciprocal", Category::TwoD, Mode::Two,
        "A rational function with a vertical asymptote.",
        &["2d", "asymptote"], &[e(r"y=1/x", ORANGE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("exponential", "Exponential", Category::TwoD, Mode::Two,
        "Exponential growth and decay.",
        &["2d"], &[e(r"y=\exp(x)", GREEN), e(r"y=\exp(-x)", PURPLE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("logarithm", "Logarithm", Category::TwoD, Mode::Two,
        "The inverse of the exponential.",
        &["2d"], &[e(r"y=\ln(x)", RED)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("gaussian-2d", "Gaussian curve", Category::TwoD, Mode::Two,
        "A bell curve.",
        &["2d", "statistics"], &[e(r"y=\exp(-x^2)", PURPLE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("abs-2d", "Absolute value", Category::TwoD, Mode::Two,
        "A V-shaped piecewise-linear graph.",
        &["2d"], &[e(r"y=abs(x)", ORANGE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("sinc-2d", "Sinc", Category::TwoD, Mode::Two,
        "The sinc function, regularized near zero.",
        &["2d", "signal"], &[e(r"y=\sin(x)/(x+0.0001)", BLUE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("fourier-square", "Fourier square wave", Category::TwoD, Mode::Two,
        "A seven-term Fourier approximation.",
        &["2d", "fourier"], &[e(r"y=\sin(x)+\sin(3*x)/3+\sin(5*x)/5+\sin(7*x)/7", RED)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("circle-implicit", "Implicit circle", Category::TwoD, Mode::Two,
        "A circle written as an implicit relation.",
        &["2d", "implicit"], &[e(r"x^2+y^2=4", BLUE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("ellipse", "Ellipse", Category::TwoD, Mode::Two,
        "An ellipse with different semiaxes.",
        &["2d", "implicit"], &[e(r"x^2/4+y^2=1", GREEN)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("hyperbola", "Hyperbola", Category::TwoD, Mode::Two,
        "A hyperbola with two branches.",
        &["2d", "implicit"], &[e(r"x^2-y^2=1", PURPLE)], PresetView::DEFAULT.view2d(VIEW_2D)),

    // ---------------------------------------------------- 2D polar/parametric
    preset!("param-circle", "Parametric circle", Category::Polar, Mode::Two,
        "The unit circle traced by t.",
        &["2d", "parametric"], &[e(r"(\cos(t),\sin(t))", RED)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("cardioid", "Cardioid", Category::Polar, Mode::Two,
        "The heart-shaped polar curve.",
        &["2d", "polar"], &[e(r"r=1+\cos(t)", BLUE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("rose-3", "Three-petal rose", Category::Polar, Mode::Two,
        "A polar rose with three petals.",
        &["2d", "polar"], &[e(r"r=\cos(3*t)", GREEN)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("rose-5", "Five-petal rose", Category::Polar, Mode::Two,
        "A polar rose with five petals.",
        &["2d", "polar"], &[e(r"r=\sin(5*t)", ORANGE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("lemniscate", "Lemniscate", Category::Polar, Mode::Two,
        "A figure-eight polar curve.",
        &["2d", "polar"], &[e(r"r=\sqrt{abs(\cos(2*t))}", PURPLE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("spiral", "Archimedean spiral", Category::Polar, Mode::Two,
        "An outward spiral traced over several turns.",
        &["2d", "polar"], &[e(r"r=t", RED).with_t([0.0, 4.0 * TAU32])], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("lissajous-2d", "Lissajous curve", Category::Polar, Mode::Two,
        "Two different frequencies in one parametric curve.",
        &["2d", "parametric"], &[e(r"(\sin(3*t),\sin(4*t))", BLUE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("cycloid", "Cycloid", Category::Polar, Mode::Two,
        "The path traced by a point on a rolling wheel.",
        &["2d", "parametric"], &[e(r"(t-\sin(t),1-\cos(t))", GREEN).with_t([0.0, TAU32])], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("astroid", "Astroid", Category::Polar, Mode::Two,
        "A four-cusped hypocycloid.",
        &["2d", "parametric"], &[e(r"(\cos(t)^3,\sin(t)^3)", ORANGE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("heart-curve", "Heart curve", Category::Polar, Mode::Two,
        "A classic parametric heart.",
        &["2d", "parametric", "art"], &[e(r"(16*\sin(t)^3,13*\cos(t)-5*\cos(2*t)-2*\cos(3*t)-\cos(4*t))", RED)], PresetView::DEFAULT.view2d(VIEW_2D)),

    // ------------------------------------------------------------- inequalities
    preset!("shade-parabola", "Shaded parabola", Category::Inequalities, Mode::Two,
        "The region below a parabola.",
        &["2d", "inequality"], &[e(r"y<x^2-2", RED)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("shade-disc", "Shaded disc", Category::Inequalities, Mode::Two,
        "The inside of a circle.",
        &["2d", "inequality"], &[e(r"x^2+y^2<9", BLUE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("shade-abs", "Absolute-value region", Category::Inequalities, Mode::Two,
        "The region above the absolute-value graph.",
        &["2d", "inequality"], &[e(r"y>abs(x)", GREEN)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("shade-sine", "Sine region", Category::Inequalities, Mode::Two,
        "The region below a sine wave.",
        &["2d", "inequality"], &[e(r"y<\sin(x)", ORANGE)], PresetView::DEFAULT.view2d(VIEW_2D)),
    preset!("shade-ellipse", "Ellipse interior", Category::Inequalities, Mode::Two,
        "The inside of an ellipse.",
        &["2d", "inequality"], &[e(r"x^2/4+y^2<1", PURPLE)], PresetView::DEFAULT.view2d(VIEW_2D)),

    // ----------------------------------------------------------- showcase mixes
    preset!("sphere-and-field", "Sphere + rotation field", Category::Showcase, Mode::Three,
        "An implicit sphere surrounded by the rotation field.",
        &["implicit", "vector"], &[
            e(r"x^2+y^2+z^2=4", BLUE).with_alpha(0.65),
            e(r"field=(-y,x,0)", GREEN).with_density(6),
        ], PresetView::DEFAULT.domain(5.0)),
    preset!("ripple-and-ring", "Ripple + torus", Category::Showcase, Mode::Three,
        "A wave surface with a parametric torus above it.",
        &["surface", "parametric"], &[
            e(r"z=\sin(x)\cos(y)", RED).with_alpha(0.35),
            e(r"(x,y,z)=((2+\cos(u))*\cos(v),(2+\cos(u))*\sin(v),\sin(u))", ORANGE),
        ], PresetView::DEFAULT.domain(5.0)),

    // -------------------------------------------------------------- ND scenes
    preset!("hypersphere", "Hypersphere slices", Category::MultiD, Mode::N,
        "A 3-sphere sliced by w. Slide w from -1 to 1 to grow and shrink the sphere.",
        &["4d", "implicit", "slice"], &[e(r"x^2+y^2+z^2+w^2=1", BLUE)],
        PresetView::DEFAULT.domain(2.0).slice_w(0.5)),
    preset!("cross-polytope", "Cross-polytope slices", Category::MultiD, Mode::N,
        "The 4D analogue of an octahedron, sliced into 3D octahedra.",
        &["4d", "implicit", "slice"], &[e(r"abs(x)+abs(y)+abs(z)+abs(w)=1", ORANGE)],
        PresetView::DEFAULT.domain(1.6).slice_w(0.3)),
    preset!("4d-wave", "4D wave", Category::MultiD, Mode::N,
        "An explicit surface whose shape depends on the hidden w slice.",
        &["4d", "surface", "slice"], &[e(r"z=\sin(x)\cos(y)\sin(w)", RED)],
        PresetView::DEFAULT.domain(5.0).slice_w(1.0)),
    preset!("4d-shadow", "Hypersphere shadow", Category::MultiD, Mode::N,
        "The full 4D hypersphere projected onto 3D by minimizing |F| over w.",
        &["4d", "implicit", "shadow"], &[e(r"x^2+y^2+z^2+w^2=1", BLUE)],
        PresetView::DEFAULT.domain(2.0).shadow(true)),
    preset!("hypersphere-2d", "Hypersphere 2D slices", Category::MultiD, Mode::Two,
        "A 3-sphere sliced to a 2D circle; change z and w to see the radius change.",
        &["4d", "implicit", "slice"], &[e(r"x^2+y^2+z^2+w^2=1", PURPLE)],
        PresetView::DEFAULT
            .view2d(View2D { xmin: -1.6, xmax: 1.6, ymin: -1.2, ymax: 1.2 })
            .slice_w(0.6)),
    preset!("4d-torus", "4D torus", Category::MultiD, Mode::N,
        "A torus with a fourth-coordinate twist, rotated and projected into 3D.",
        &["4d", "parametric", "projection"], &[
            e(r"(x,y,z,w)=((2+\cos(u))*\cos(v),(2+\cos(u))*\sin(v),\sin(u),0.45*\sin(v))", ORANGE),
        ], PresetView::DEFAULT.domain(3.0).rotation4_deg([0.0, 0.0, 25.0])),
    preset!("4d-klein", "Klein bottle in 4D", Category::MultiD, Mode::N,
        "A Klein bottle immersed in 4D and projected into 3D.",
        &["4d", "parametric", "projection"], &[
            e(r"(x,y,z,w)=((2+\cos(u))*\cos(v),(2+\cos(u))*\sin(v),\sin(u)*\cos(v/2),\sin(u)*\sin(v/2))", PURPLE),
        ], PresetView::DEFAULT.domain(3.5).rotation4_deg([30.0, 50.0, 10.0])),
    preset!("clifford-torus", "Clifford torus", Category::MultiD, Mode::N,
        "The flat Clifford torus in 4D, rotated and projected into 3D.",
        &["4d", "parametric", "projection"], &[
            e(r"(x,y,z,w)=(\cos(u),\sin(u),\cos(v),\sin(v))", BLUE),
        ], PresetView::DEFAULT.domain(2.0).rotation4_deg([30.0, 45.0, 15.0])),
    preset!("hypersphere-5d", "5D hypersphere slices", Category::MultiD, Mode::N,
        "A 4-sphere sliced by w and q.",
        &["5d", "implicit", "slice"], &[e(r"x^2+y^2+z^2+w^2+q^2=1", GREEN)],
        PresetView::DEFAULT.domain(2.0).slice_w(0.4).slice_q(0.3)),
    preset!("hypersphere-6d", "6D hypersphere slices", Category::MultiD, Mode::N,
        "A 5-sphere sliced by w, q and r.",
        &["6d", "implicit", "slice"], &[e(r"x^2+y^2+z^2+w^2+q^2+r^2=1", PURPLE)],
        PresetView::DEFAULT.domain(2.0).slice_w(0.4).slice_q(0.3).slice_r(0.2)),
    preset!("5d-wave", "5D wave", Category::MultiD, Mode::N,
        "An explicit surface controlled by two hidden dimensions, w and q.",
        &["5d", "surface", "slice"], &[e(r"z=\sin(x)\cos(y)\sin(w)\cos(q)", RED)],
        PresetView::DEFAULT.domain(5.0).slice_w(1.0).slice_q(0.5)),
    preset!("6d-surface", "6D parametric surface", Category::MultiD, Mode::N,
        "A six-coordinate parametric surface. Choose which three axes are visible.",
        &["6d", "parametric", "projection"], &[
            e(r"(x,y,z,w,q,r)=(\cos(u),\sin(u),\cos(v),\sin(v),\sin(u+v),\cos(u-v))", BLUE),
        ], PresetView::DEFAULT.domain(2.0).axes3([0, 3, 4])),
    preset!("hypercube", "Hypercube slices", Category::MultiD, Mode::N,
        "A 4D cube; each slice is an ordinary 3D cube.",
        &["4d", "implicit", "slice"], &[e(r"max(max(abs(x),abs(y)),max(abs(z),abs(w)))=1", BLUE)],
        PresetView::DEFAULT.domain(1.6).slice_w(0.3)),
    preset!("duocylinder", "Duocylinder slices", Category::MultiD, Mode::N,
        "The product of two disks in 4D.",
        &["4d", "implicit", "slice"], &[e(r"max(x^2+y^2,z^2+w^2)=1", GREEN)],
        PresetView::DEFAULT.domain(2.0).slice_w(0.3)),
    preset!("4d-hyperboloid", "4D hyperboloid", Category::MultiD, Mode::N,
        "A one-sheet hyperboloid in four dimensions.",
        &["4d", "implicit", "slice"], &[e(r"x^2+y^2+z^2-w^2=1", ORANGE)],
        PresetView::DEFAULT.domain(3.0).slice_w(0.5)),
    preset!("5d-cross-polytope", "5D cross-polytope", Category::MultiD, Mode::N,
        "A five-dimensional cross-polytope sliced by w and q.",
        &["5d", "implicit", "slice"], &[e(r"abs(x)+abs(y)+abs(z)+abs(w)+abs(q)=1", PURPLE)],
        PresetView::DEFAULT.domain(1.8).slice_w(0.3).slice_q(0.2)),
    preset!("6d-cross-polytope", "6D cross-polytope", Category::MultiD, Mode::N,
        "A six-dimensional cross-polytope sliced by w, q and r.",
        &["6d", "implicit", "slice"], &[e(r"abs(x)+abs(y)+abs(z)+abs(w)+abs(q)+abs(r)=1", RED)],
        PresetView::DEFAULT.domain(1.8).slice_w(0.3).slice_q(0.2).slice_r(0.1)),
    preset!("4d-showcase", "4D slice showcase", Category::MultiD, Mode::N,
        "A hypersphere and a cross-polytope in one slice scene.",
        &["4d", "implicit", "slice", "showcase"], &[
            e(r"x^2+y^2+z^2+w^2=1", BLUE).with_alpha(0.45),
            e(r"abs(x)+abs(y)+abs(z)+abs(w)=1", ORANGE),
        ], PresetView::DEFAULT.domain(2.0).slice_w(0.5)),
];

pub fn find(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

pub struct Library {
    pub open: bool,
    pub search: String,
    pub category: Option<Category>,
    pub mode: Option<Mode>,
}

impl Default for Library {
    fn default() -> Self {
        Self {
            open: false,
            search: String::new(),
            category: None,
            mode: None,
        }
    }
}

fn matches_mode(preset: &Preset, mode: Option<Mode>) -> bool {
    mode.is_none_or(|m| preset.mode == m)
}

fn matches_category(preset: &Preset, category: Option<Category>) -> bool {
    category.is_none_or(|c| preset.category == c)
}

fn matches_search(preset: &Preset, query: &str) -> bool {
    if query.trim().is_empty() {
        return true;
    }
    let q = query.to_lowercase();
    if preset.title.to_lowercase().contains(&q)
        || preset.blurb.to_lowercase().contains(&q)
        || preset.tags.iter().any(|t| t.to_lowercase().contains(&q))
    {
        return true;
    }
    preset
        .expressions
        .iter()
        .any(|e| e.source.to_lowercase().contains(&q))
}

pub fn window(
    ctx: &egui::Context,
    library: &mut Library,
    actions: &mut UiActions,
    current_exprs: usize,
) {
    let mut open = library.open;
    let mut close = false;
    egui::Window::new("Preset library")
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .default_size(egui::vec2(780.0, 720.0))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .show(ctx, |ui| {
            ui.label(
                "Complete scenes covering surfaces, implicit equations, parametric meshes, \
                 fields, restrictions, animation and 2D curves. Open replaces the current \
                 scene (undo restores the expressions); Add appends these expressions.",
            );
            ui.separator();

            ui.horizontal(|ui| {
                ui.label("Search");
                ui.add(
                    egui::TextEdit::singleline(&mut library.search)
                        .hint_text("title, tag or formula…")
                        .desired_width(260.0),
                );
                ui.separator();
                for (label, mode) in [
                    ("All", None),
                    ("3D", Some(Mode::Three)),
                    ("2D", Some(Mode::Two)),
                    ("ND", Some(Mode::N)),
                ] {
                    if ui
                        .selectable_label(library.mode == mode, label)
                        .clicked()
                    {
                        library.mode = mode;
                    }
                }
                if !library.search.is_empty()
                    || library.category.is_some()
                    || library.mode.is_some()
                {
                    if ui.small_button("clear").clicked() {
                        library.search.clear();
                        library.category = None;
                        library.mode = None;
                    }
                }
            });

            ui.horizontal_wrapped(|ui| {
                if ui
                    .selectable_label(library.category.is_none(), "All categories")
                    .clicked()
                {
                    library.category = None;
                }
                for category in Category::ALL {
                    if ui
                        .selectable_label(
                            library.category == Some(category),
                            category.label(),
                        )
                        .clicked()
                    {
                        library.category = Some(category);
                    }
                }
            });
            ui.separator();

            let filtered: Vec<&Preset> = PRESETS
                .iter()
                .filter(|p| {
                    matches_mode(p, library.mode)
                        && matches_category(p, library.category)
                        && matches_search(p, &library.search)
                })
                .collect();
            ui.weak(format!("{} presets", filtered.len()));

            egui::ScrollArea::vertical()
                .id_salt("preset_list")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for preset in filtered {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.strong(preset.title);
                                ui.weak(preset.mode.label());
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.weak(preset.category.label());
                                    },
                                );
                            });
                            ui.weak(preset.blurb);
                            let formula_w = (ui.available_width() - 12.0).max(120.0);
                            for expr in preset.expressions.iter().take(3) {
                                let job = mathview::preview_job(
                                    expr.source,
                                    formula_w,
                                    ui.visuals().text_color(),
                                );
                                ui.add(egui::Label::new(job).wrap());
                            }
                            if preset.expressions.len() > 3 {
                                ui.weak(format!(
                                    "+{} more expressions",
                                    preset.expressions.len() - 3
                                ));
                            }
                            ui.horizontal(|ui| {
                                for tag in preset.tags {
                                    ui.label(egui::RichText::new(*tag).small().weak());
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let can_add = current_exprs + preset.expressions.len()
                                            <= gpu::MAX_EXPR;
                                        if ui
                                            .add_enabled(can_add, egui::Button::new("Add"))
                                            .on_hover_text(format!(
                                                "Append {} expression(s)",
                                                preset.expressions.len()
                                            ))
                                            .clicked()
                                        {
                                            actions.preset_insert = Some(preset.id);
                                        }
                                        if ui
                                            .button("Open")
                                            .on_hover_text(
                                                "Replace the current scene; Ctrl+Z restores \
                                                 the previous expressions",
                                            )
                                            .clicked()
                                        {
                                            actions.preset_open = Some(preset.id);
                                            close = true;
                                        }
                                    },
                                );
                            });
                        });
                        ui.add_space(4.0);
                    }
                });
        });
    if close {
        open = false;
    }
    library.open = open;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_expression(preset: &Preset, expr: &PresetExpr) -> Result<(), String> {
        let (main, restriction) = math::split_restriction(expr.source);
        if let Some(restriction) = restriction {
            math::compile_condition(&restriction)?;
        }
        let main = main.trim();
        if preset.mode == Mode::Two {
            if let Some(kind) = math::classify_2d(main) {
                match kind {
                    math::Curve2D::Parametric => {
                        math::compile_2d_parametric(main)?;
                    }
                    math::Curve2D::Polar => {
                        math::compile_2d_polar(main)?;
                    }
                }
                return Ok(());
            }
            if let Some(ineq) = math::split_inequality(main) {
                math::compile_value(&ineq.left)?;
                math::compile_value(&ineq.right)?;
                return Ok(());
            }
            if crate::state::classify_source(main) == crate::state::ExprKind::Vector {
                math::compile_vector(main)?;
                return Ok(());
            }
            math::compile_2d(main)?;
            return Ok(());
        }
        match crate::state::classify_source(main) {
            crate::state::ExprKind::Vector => {
                math::compile_vector(main)?;
            }
            crate::state::ExprKind::Parametric => {
                math::compile_parametric(main)?;
            }
            crate::state::ExprKind::Surface => {
                math::compile(main)?;
            }
        }
        Ok(())
    }

    #[test]
    fn every_preset_compiles_and_fits_the_scene() {
        let mut ids = std::collections::HashSet::new();
        let mut titles = std::collections::HashSet::new();
        for preset in PRESETS {
            assert!(ids.insert(preset.id), "duplicate preset id {}", preset.id);
            assert!(
                titles.insert(preset.title),
                "duplicate preset title {}",
                preset.title
            );
            assert!(
                !preset.expressions.is_empty(),
                "preset {} has no expressions",
                preset.id
            );
            assert!(
                preset.expressions.len() <= gpu::MAX_EXPR,
                "preset {} has too many expressions",
                preset.id
            );
            for expr in preset.expressions {
                validate_expression(preset, expr)
                    .unwrap_or_else(|err| panic!("{} / {:?}: {err}", preset.id, expr.source));
            }
        }
        assert!(PRESETS.len() >= 45, "preset catalog is too small");
    }

    #[test]
    fn library_starts_unfiltered() {
        let library = Library::default();
        assert!(!library.open);
        assert!(library.search.is_empty());
        assert!(library.category.is_none());
        assert!(library.mode.is_none());
    }

    #[test]
    fn every_category_has_a_preset() {
        for category in Category::ALL {
            assert!(
                PRESETS.iter().any(|p| p.category == category),
                "category {:?} is empty",
                category
            );
        }
    }

    #[test]
    fn preset_parameter_ranges_are_valid() {
        for preset in PRESETS {
            for param in preset.params {
                assert!(param.index < 8, "{} has invalid parameter index", preset.id);
                assert!(param.max > param.min, "{} has an invalid parameter range", preset.id);
                assert!(
                    (param.min..=param.max).contains(&param.value),
                    "{} parameter value is outside its range",
                    preset.id
                );
            }
        }
    }
}
