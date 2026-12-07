//! WGSL code generation from the backend-independent IR.

use math::{Cmp, Compiled, Condition, Func, Op, Program, SurfaceKind, Var};

const PARAM_NAMES: [&str; 8] = ["a", "b", "c", "d", "k", "m", "n", "p"];

fn var_expr(v: Var, w_expr: &str) -> String {
    match v {
        Var::X => "p.x".into(),
        Var::Y => "p.y".into(),
        Var::Z => "p.z".into(),
        Var::W => w_expr.into(),
        Var::Q => "u.slice.y".into(),
        Var::R => "u.slice.z".into(),
        Var::T => "time".into(),
        Var::A => "params[0].x".into(),
        Var::B => "params[0].y".into(),
        Var::C => "params[0].z".into(),
        Var::D => "params[0].w".into(),
        Var::K => "params[1].x".into(),
        Var::M => "params[1].y".into(),
        Var::N => "params[1].z".into(),
        Var::P => "params[1].w".into(),
    }
}

fn fmt_f32(x: f64) -> String {
    if !x.is_finite() {
        return if x.is_nan() { "0.0".into() } else { "1e30".into() };
    }
    let s = format!("{:.9}", x as f32);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" {
        "0.0".into()
    } else if s.contains('.') {
        s.to_string()
    } else {
        format!("{s}.0")
    }
}

fn pow_wgsl(base: &str, exp: &str, exp_const: Option<f64>) -> String {
    if let Some(e) = exp_const {
        if e.fract() == 0.0 && e.abs() <= 8.0 {
            let n = e as i64;
            return match n {
                0 => "1.0".into(),
                1 => base.to_string(),
                2 => format!("({base} * {base})"),
                3 => format!("({base} * {base} * {base})"),
                _ if n > 0 && n % 2 == 0 => format!("pow(abs({base}), {n}.0)"),
                _ if n > 0 => format!("(pow(abs({base}), {n}.0) * sign({base}))"),
                _ => format!("(1.0 / pow(abs({base}), {}.0))", -n),
            };
        }
    }
    format!("pow(abs({base}), {exp})")
}

/// Emit a WGSL function body computing `prog` from a 3D point `p`.
pub fn emit_program(prog: &Program, indent: &str) -> String {
    emit_program_with_w(prog, indent, "u.slice.x")
}

/// Like [`emit_program`], but emits `Var::W` as an arbitrary expression.
pub fn emit_program_with_w(prog: &Program, indent: &str, w_expr: &str) -> String {
    let mut out = String::new();
    let mut regs: Vec<String> = Vec::with_capacity(prog.ops.len());
    for (i, op) in prog.ops.iter().enumerate() {
        let expr = match op {
            Op::Const(n) => fmt_f32(*n),
            Op::Var(v) => var_expr(*v, w_expr),
            Op::Neg(a) => format!("-{}", regs[*a]),
            Op::Add(a, b) => format!("({} + {})", regs[*a], regs[*b]),
            Op::Sub(a, b) => format!("({} - {})", regs[*a], regs[*b]),
            Op::Mul(a, b) => format!("({} * {})", regs[*a], regs[*b]),
            Op::Div(a, b) => format!("({} / {})", regs[*a], regs[*b]),
            Op::Pow(a, b) => {
                let ec = match &prog.ops[*b] {
                    Op::Const(n) => Some(*n),
                    _ => None,
                };
                pow_wgsl(&regs[*a], &regs[*b], ec)
            }
            Op::Rem(a, b) => format!("({} % {})", regs[*a], regs[*b]),
            Op::Call(f, args) => {
                let a = |i: usize| regs[args[i]].clone();
                match f {
                    Func::Sin => format!("sin({})", a(0)),
                    Func::Cos => format!("cos({})", a(0)),
                    Func::Tan => format!("tan({})", a(0)),
                    Func::Asin => format!("asin(clamp({}, -1.0, 1.0))", a(0)),
                    Func::Acos => format!("acos(clamp({}, -1.0, 1.0))", a(0)),
                    Func::Atan => format!("atan({})", a(0)),
                    Func::Sinh => format!("sinh({})", a(0)),
                    Func::Cosh => format!("cosh({})", a(0)),
                    Func::Tanh => format!("tanh({})", a(0)),
                    Func::Sqrt => format!("sqrt(max({}, 0.0))", a(0)),
                    Func::Abs => format!("abs({})", a(0)),
                    Func::Exp => format!("exp(clamp({}, -80.0, 80.0))", a(0)),
                    Func::Ln => format!("log(max({}, 1e-30))", a(0)),
                    Func::Log10 => format!("(log(max({}, 1e-30)) / 2.302585093)", a(0)),
                    Func::Floor => format!("floor({})", a(0)),
                    Func::Ceil => format!("ceil({})", a(0)),
                    Func::Sign => format!("sign({})", a(0)),
                    Func::Min => format!("min({}, {})", a(0), a(1)),
                    Func::Max => format!("max({}, {})", a(0), a(1)),
                    Func::Mod => format!("({} % {})", a(0), a(1)),
                }
            }
        };
        out.push_str(&format!("{indent}let r{i} = {expr};\n"));
        regs.push(format!("r{i}"));
    }
    out.push_str(&format!("{indent}return {};\n", regs[prog.result]));
    out
}

pub fn param_names() -> &'static [&'static str; 8] {
    &PARAM_NAMES
}

/// One function per expression, used by both compute and fragment stages.
/// When `shadow_steps` is non-zero, expressions marked in `shadows` also get
/// a hidden-dimension min-|F| wrapper for projection rendering.
pub fn emit_expression_functions(
    exprs: &[Compiled],
    shadows: &[bool],
    shadow_steps: u32,
) -> String {
    let mut s = String::new();
    for (i, e) in exprs.iter().enumerate() {
        s.push_str(&format!(
            "fn e{i}(p: vec3<f32>, params: array<vec4<f32>, 2>, time: f32) -> f32 {{\n"
        ));
        s.push_str(&emit_program(&e.program, "  "));
        s.push_str("}\n");
        if shadow_steps > 0 && shadows.get(i).copied().unwrap_or(false) {
            s.push_str(&format!(
                "fn e{i}_w(p: vec3<f32>, params: array<vec4<f32>, 2>, time: f32, wv: f32) -> f32 {{\n"
            ));
            s.push_str(&emit_program_with_w(&e.program, "  ", "wv"));
            s.push_str("}\n");
            s.push_str(&format!(
                "fn e{i}_shadow(p: vec3<f32>, params: array<vec4<f32>, 2>, time: f32) -> f32 {{\n  var best = 1e30;\n  for (var j: u32 = 0u; j < {shadow_steps}u; j = j + 1u) {{\n    let t = f32(j) / f32({shadow_steps}u - 1u);\n    let wv = mix(-0.5 * u.domain.w, 0.5 * u.domain.w, t);\n    best = min(best, abs(e{i}_w(p, params, time, wv)));\n  }}\n  return best - u.slice.w;\n}}\n"
            ));
        }
    }
    s
}

/// Compute shader for the explicit heightfields.
///
/// Each explicit expression gets its own entry point writing into its slice of
/// `field`. `size` is the field resolution.
pub fn heightfield_shader(exprs: &[Compiled], size: u32, domain: [f32; 4]) -> String {
    let mut s = String::new();
    s.push_str("struct U {\n  domain: vec4<f32>, // xmin, ymin, xmax, ymax\n  size: u32,\n  time: f32,\n  pad0: u32,\n  pad1: u32,\n  params: array<vec4<f32>, 2>,\n  slice: vec4<f32>,   // w, q, r, pad\n};\n");
    s.push_str("@group(0) @binding(0) var<uniform> u: U;\n");
    s.push_str("@group(0) @binding(1) var<storage, read_write> field: array<f32>;\n\n");
    s.push_str(&emit_expression_functions(exprs, &[], 0));
    s.push_str("\n");
    let count = size * size;
    for (i, _) in exprs.iter().enumerate() {
        s.push_str(&format!(
            "@compute @workgroup_size(8, 8)\nfn main{i}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n  if (gid.x >= u.size || gid.y >= u.size) {{ return; }}\n  let fx = f32(gid.x) / f32(u.size - 1u);\n  let fy = f32(gid.y) / f32(u.size - 1u);\n  let x = mix(u.domain.x, u.domain.z, fx);\n  let y = mix(u.domain.y, u.domain.w, fy);\n  let v = e{i}(vec3<f32>(x, y, 0.0), u.params, u.time);\n  field[{i}u * {count}u + gid.y * u.size + gid.x] = select(0.0, v, v == v);\n}}\n"
        ));
    }
    let _ = domain;
    s
}

/// Full-screen raymarch shader for the 3D scene.
///
/// `exprs` contains every compiled expression (explicit and implicit). Explicit
/// ones read the cached heightfield; implicit ones are evaluated per pixel.
pub fn scene_shader(
    exprs: &[Compiled],
    restrictions: &[Option<Condition>],
    shadows: &[bool],
    field_size: u32,
    has_field: bool,
    ray_steps: u32,
) -> String {
    let mut s = String::new();

    s.push_str(
        r#"
struct U {
  cam: vec4<f32>,      // yaw, pitch, distance, time
  tgt: vec4<f32>,      // target xyz, aspect
  view: vec4<f32>,     // fov, ortho(0/1), width, height
  domain: vec4<f32>,   // xmin, ymin, xmax (ymax = xmax), size
  params: array<vec4<f32>, 2>,
  colors: array<vec4<f32>, 20>,
  flags: array<vec4<f32>, 20>,  // x: kind (0 none, 1 explicitZ, 2 explicitY, 3 explicitX, 4 implicit), y: field index, z: hidden
  count: vec4<u32>,    // n expressions, field size, show grid, show axes
  extra: vec4<f32>,    // show cube, opacity, resolution scale, pad
  slice: vec4<f32>,    // w, q, r, pad
};

@group(0) @binding(0) var<uniform> u: U;
"#,
    );

    if has_field {
        let _ = has_field;
    }
    let explicit_steps = ray_steps.min(48);
    s.push_str(&format!(
        "@group(0) @binding(1) var<storage, read> field: array<f32>;\n@group(0) @binding(2) var<storage, read> pts: array<vec4<f32>>;\n@group(0) @binding(3) var<storage, read> pt_colors: array<vec4<f32>>;
@group(1) @binding(0) var mesh_color: texture_2d<f32>;
@group(1) @binding(1) var mesh_dist: texture_2d<f32>;\nconst FIELD_SIZE: u32 = {field_size}u;\nconst RAY_STEPS: u32 = {ray_steps}u;\nconst EXPLICIT_STEPS: u32 = {explicit_steps}u;\n"
    ));

    s.push_str(
        r#"
const PI: f32 = 3.14159265358979;

fn rd_world(uv: vec2<f32>) -> vec3<f32> {
  let aspect = u.tgt.w;
  let fov = u.view.x;
  let focal = 1.0 / tan(fov * 0.5);
  let dir = vec3<f32>(uv.x * aspect / focal, uv.y / focal, -1.0);
  return normalize(dir);
}

fn camera_pos() -> vec3<f32> {
  let yaw = u.cam.x;
  let pitch = u.cam.y;
  let dist = u.cam.z;
  let cp = cos(pitch);
  return u.tgt.xyz + dist * vec3<f32>(cp * sin(yaw), cp * cos(yaw), sin(pitch));
}

fn camera_basis() -> mat3x3<f32> {
  let pos = camera_pos();
  let f = normalize(u.tgt.xyz - pos);
  let r = normalize(cross(f, vec3<f32>(0.0, 0.0, 1.0)));
  let up = cross(r, f);
  return mat3x3<f32>(r, up, -f);
}

fn ray_dir(uv: vec2<f32>) -> vec3<f32> {
  let b = camera_basis();
  if (u.view.y > 0.5) {
    return normalize(-b[2]);
  }
  let local = rd_world(uv);
  return normalize(b * local);
}

fn ray_origin(uv: vec2<f32>) -> vec3<f32> {
  if (u.view.y <= 0.5) {
    return camera_pos();
  }
  let b = camera_basis();
  let scale = u.cam.z * tan(u.view.x * 0.5);
  return camera_pos() + b[0] * (uv.x * u.tgt.w * scale) + b[1] * (uv.y * scale);
}

fn sample_field(idx: u32, x: f32, y: f32) -> f32 {
  if (u.count.y == 0u) { return 0.0; }
  let n = i32(FIELD_SIZE) - 1;
  let fx = clamp((x - u.domain.x) / (u.domain.z - u.domain.x), 0.0, 1.0) * f32(n);
  // The cube is square, so domain.z is both xmax and ymax. domain.w is the
  // cube size (2 * domain), not ymax.
  let fy = clamp((y - u.domain.y) / (u.domain.z - u.domain.y), 0.0, 1.0) * f32(n);
  let x0 = i32(floor(fx));
  let y0 = i32(floor(fy));
  let x1 = min(x0 + 1, n);
  let y1 = min(y0 + 1, n);
  let tx = fx - f32(x0);
  let ty = fy - f32(y0);
  let base = idx * FIELD_SIZE * FIELD_SIZE;
  let v00 = field[base + u32(y0) * FIELD_SIZE + u32(x0)];
  let v10 = field[base + u32(y0) * FIELD_SIZE + u32(x1)];
  let v01 = field[base + u32(y1) * FIELD_SIZE + u32(x0)];
  let v11 = field[base + u32(y1) * FIELD_SIZE + u32(x1)];
  return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

fn box_hit(ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
  let lo = vec3<f32>(u.domain.x, u.domain.y, u.domain.x);
  let hi = vec3<f32>(u.domain.x + u.domain.w, u.domain.y + u.domain.w, u.domain.x + u.domain.w);
  let inv = 1.0 / rd;
  let t0 = (lo - ro) * inv;
  let t1 = (hi - ro) * inv;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  let near = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
  let far = min(min(tmax.x, tmax.y), tmax.z);
  return vec2<f32>(near, far);
}

fn grid_line(p: vec3<f32>, w: f32, w2: f32) -> vec3<f32> {
  let gx = abs(fract(p.x + 0.5) - 0.5) / w;
  let gy = abs(fract(p.y + 0.5) - 0.5) / w2;
  let minor = 1.0 - smoothstep(0.0, 1.2, min(gx, gy));
  let mx = abs(fract(p.x / 5.0 + 0.5) - 0.5) * 5.0 / w;
  let my = abs(fract(p.y / 5.0 + 0.5) - 0.5) * 5.0 / w2;
  let major = 1.0 - smoothstep(0.0, 1.2, min(mx, my));
  let ux = abs(fract(p.x * 5.0 + 0.5) - 0.5) * 0.2 / w;
  let uy = abs(fract(p.y * 5.0 + 0.5) - 0.5) * 0.2 / w2;
  let micro = 1.0 - smoothstep(0.0, 1.0, min(ux, uy));
  return vec3<f32>(micro, minor, major);
}

fn segment_hit(ro: vec3<f32>, rd: vec3<f32>, a: vec3<f32>, b: vec3<f32>, th: f32) -> f32 {
  let ab = b - a;
  let len = length(ab);
  if (len < 1e-6) { return 1e30; }
  let d = ab / len;
  let h = axis_hit(ro, rd, a, d);
  if (h.x > th || h.y <= 0.0) { return 1e30; }
  let q = ro + rd * h.y;
  let s = dot(q - a, d);
  if (s < 0.0 || s > len) { return 1e30; }
  return h.y;
}
"#,
    );

    // Expression functions.
    s.push_str(&emit_expression_functions(exprs, shadows, 12));

    s.push_str(
        r#"
fn normal_of(kind: u32, p: vec3<f32>, idx: u32) -> vec3<f32> {
  let e = 0.004;
  if (kind >= 4u) {
    let f0 = eval_implicit(idx, p);
    let dx = eval_implicit(idx, p + vec3<f32>(e, 0.0, 0.0)) - f0;
    let dy = eval_implicit(idx, p + vec3<f32>(0.0, e, 0.0)) - f0;
    let dz = eval_implicit(idx, p + vec3<f32>(0.0, 0.0, e)) - f0;
    let g = vec3<f32>(dx, dy, dz);
    return select(vec3<f32>(0.0, 0.0, 1.0), normalize(g), length(g) > 1e-8);
  }
  let ex = 0.004;
  let hx = sample_field(idx, p.x + ex, p.y) - sample_field(idx, p.x - ex, p.y);
  let hy = sample_field(idx, p.x, p.y + ex) - sample_field(idx, p.x, p.y - ex);
  let g = vec3<f32>(-hx / (2.0 * ex), -hy / (2.0 * ex), 1.0);
  return normalize(g);
}
"#,
    );

    // Unrolled evaluation helpers.
    s.push_str("fn eval_implicit(idx: u32, p: vec3<f32>) -> f32 {\n");
    for (i, e) in exprs.iter().enumerate() {
        if e.kind != SurfaceKind::ExplicitZ {
            if shadows.get(i).copied().unwrap_or(false) {
                s.push_str(&format!(
                    "  if (idx == {i}u) {{ return e{i}_shadow(p, u.params, u.cam.w); }}\n"
                ));
            } else {
                s.push_str(&format!(
                    "  if (idx == {i}u) {{ return e{i}(p, u.params, u.cam.w); }}\n"
                ));
            }
        }
    }
    s.push_str("  return 1e30;\n}\n");

    s.push_str("fn eval_explicit(kind: u32, idx: u32, p: vec3<f32>) -> f32 {\n");
    for (i, e) in exprs.iter().enumerate() {
        match e.kind {
            SurfaceKind::ExplicitZ => {
                s.push_str(&format!("  if (kind == 1u && idx == {i}u) {{ return sample_field({i}u, p.x, p.y) - p.z; }}\n"));
            }
            _ => {}
        }
    }
    s.push_str("  return 1e30;\n}\n");

    // Per-expression restrictions: one predicate per expression, evaluated at
    // the candidate hit point. Non-graph expressions fall through.
    let mut any_restriction = false;
    for (i, r) in restrictions.iter().enumerate().take(exprs.len()) {
        let Some(cond) = r else { continue };
        any_restriction = true;
        for (j, c) in cond.comparisons.iter().enumerate() {
            s.push_str(&format!(
                "fn cl{i}_{j}(p: vec3<f32>, params: array<vec4<f32>, 2>, time: f32) -> f32 {{\n"
            ));
            s.push_str(&emit_program(&c.left, "  "));
            s.push_str("}\n");
            s.push_str(&format!(
                "fn cr{i}_{j}(p: vec3<f32>, params: array<vec4<f32>, 2>, time: f32) -> f32 {{\n"
            ));
            s.push_str(&emit_program(&c.right, "  "));
            s.push_str("}\n");
        }
        let expr = cond
            .comparisons
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let op = match c.op {
                    Cmp::Lt => "<",
                    Cmp::Le => "<=",
                    Cmp::Gt => ">",
                    Cmp::Ge => ">=",
                    Cmp::Eq => "==",
                };
                format!(
                    "(cl{i}_{j}(p, u.params, u.cam.w) {op} cr{i}_{j}(p, u.params, u.cam.w))"
                )
            })
            .collect::<Vec<_>>()
            .join(" && ");
        s.push_str(&format!(
            "fn r{i}(p: vec3<f32>) -> bool {{\n  return {expr};\n}}\n"
        ));
    }
    let _ = any_restriction;
    s.push_str("fn restricted(i: u32, p: vec3<f32>) -> bool {\n");
    for (i, r) in restrictions.iter().enumerate().take(exprs.len()) {
        if r.is_some() {
            s.push_str(&format!("  if (i == {i}u) {{ return !r{i}(p); }}\n"));
        }
    }
    s.push_str("  return false;\n}\n");

    // March helper.
    s.push_str(
        r#"
fn march(kind: u32, idx: u32, ro: vec3<f32>, rd: vec3<f32>, t0: f32, t1: f32, steps: u32) -> f32 {
  if (t1 <= t0) { return -1.0; }
  var prev_t = t0;
  var prev = eval_explicit(kind, idx, ro + rd * t0);
  if (kind >= 4u) { prev = eval_implicit(idx, ro + rd * t0); }
  for (var i: u32 = 1u; i <= steps; i = i + 1u) {
    let t = mix(t0, t1, f32(i) / f32(steps));
    let p = ro + rd * t;
    var v = eval_explicit(kind, idx, p);
    if (kind >= 4u) { v = eval_implicit(idx, p); }
    if (v == 0.0 || (v < 0.0) != (prev < 0.0)) {
      var lo = prev_t;
      var hi = t;
      for (var b: u32 = 0u; b < 7u; b = b + 1u) {
        let mid = (lo + hi) * 0.5;
        let pm = ro + rd * mid;
        var vm = eval_explicit(kind, idx, pm);
        if (kind >= 4u) { vm = eval_implicit(idx, pm); }
        if ((vm < 0.0) != (prev < 0.0)) { hi = mid; } else { lo = mid; }
      }
      return (lo + hi) * 0.5;
    }
    prev = v;
    prev_t = t;
  }
  return -1.0;
}
"#,
    );

    // Fragment shader.
    s.push_str(
        r#"
fn sphere_hit(ro: vec3<f32>, rd: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
  let oc = ro - c;
  let b = dot(oc, rd);
  let k = dot(oc, oc) - r * r;
  let h = b * b - k;
  if (h < 0.0) { return -1.0; }
  let s = sqrt(h);
  let t0 = -b - s;
  if (t0 > 0.0) { return t0; }
  let t1 = -b + s;
  return select(-1.0, t1, t1 > 0.0);
}

fn cone_hit(ro: vec3<f32>, rd: vec3<f32>, apex: vec3<f32>, n: vec3<f32>, L: f32, R: f32) -> f32 {
  let k = R / L;
  let v = ro - apex;
  let dv = dot(rd, n);
  let cv = dot(v, n);
  let a = 1.0 - dv * dv * (1.0 + k * k);
  if (abs(a) < 1e-6) { return 1e30; }
  let b = 2.0 * (dot(v, rd) - cv * dv * (1.0 + k * k));
  let c = dot(v, v) - cv * cv * (1.0 + k * k);
  let disc = b * b - 4.0 * a * c;
  if (disc < 0.0) { return 1e30; }
  let sq = sqrt(disc);
  var best = 1e30;
  let t0 = (-b - sq) / (2.0 * a);
  let s0 = cv + t0 * dv;
  if (t0 > 0.0 && s0 >= 0.0 && s0 <= L) { best = t0; }
  let t1 = (-b + sq) / (2.0 * a);
  let s1 = cv + t1 * dv;
  if (t1 > 0.0 && s1 >= 0.0 && s1 <= L && t1 < best) { best = t1; }
  return best;
}

fn axis_hit(ro: vec3<f32>, rd: vec3<f32>, p0: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
  let n = cross(rd, dir);
  let denom = dot(n, n);
  if (denom < 1e-9) { return vec2<f32>(1e9, -1.0); }
  let dist = abs(dot(p0 - ro, n)) / sqrt(denom);
  let w0 = ro - p0;
  let a = dot(rd, rd);
  let b = dot(rd, dir);
  let c = dot(dir, dir);
  let d = dot(rd, w0);
  let e = dot(dir, w0);
  let det = a * c - b * b;
  let t = (b * e - c * d) / det;
  return vec2<f32>(dist, t);
}

fn project_px(q: vec3<f32>) -> vec3<f32> {
  let pos = camera_pos();
  let b = camera_basis();
  let d = q - pos;
  let x = dot(d, b[0]);
  let y = dot(d, b[1]);
  let z = dot(d, -b[2]);
  if (z <= 0.01) { return vec3<f32>(0.0, 0.0, 0.0); }
  if (u.view.y > 0.5) {
    let sc = u.cam.z * tan(u.view.x * 0.5);
    let ndc = vec2<f32>(x / (sc * u.tgt.w), y / sc);
    return vec3<f32>((ndc.x * 0.5 + 0.5) * u.view.z, (0.5 - ndc.y * 0.5) * u.view.w, 1.0);
  }
  let focal = 1.0 / tan(u.view.x * 0.5);
  let ndc = vec2<f32>((x / z) * focal / u.tgt.w, (y / z) * focal);
  return vec3<f32>((ndc.x * 0.5 + 0.5) * u.view.z, (0.5 - ndc.y * 0.5) * u.view.w, 1.0);
}

fn sd_seg(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let pa = p - a;
  let ba = b - a;
  let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  return length(pa - ba * h);
}

fn label_alpha(uv: vec2<f32>, tip: vec3<f32>, inner: vec3<f32>, letter: u32, px: f32) -> f32 {
  let a = project_px(tip);
  if (a.z < 0.5) { return 0.0; }
  let b = project_px(inner);
  var dir = a.xy - b.xy;
  if (length(dir) < 1e-3) { dir = vec2<f32>(0.0, 1.0); }
  dir = normalize(dir);
  let q0 = uv - (a.xy + dir * px * 1.3);
  var q = vec2<f32>(q0.x, -q0.y);
  let s = px * 0.5;
  var d = 1e9;
  if (letter == 0u) {
    d = min(sd_seg(q, vec2<f32>(-s, -s), vec2<f32>(s, s)), sd_seg(q, vec2<f32>(-s, s), vec2<f32>(s, -s)));
  } else if (letter == 1u) {
    let mid = vec2<f32>(0.0, 0.0);
    d = min(min(sd_seg(q, vec2<f32>(-s, s), mid), sd_seg(q, vec2<f32>(s, s), mid)), sd_seg(q, mid, vec2<f32>(0.0, -s)));
  } else {
    d = min(min(sd_seg(q, vec2<f32>(-s, s), vec2<f32>(s, s)), sd_seg(q, vec2<f32>(s, s), vec2<f32>(-s, -s))), sd_seg(q, vec2<f32>(-s, -s), vec2<f32>(s, -s)));
  }
  return 1.0 - smoothstep(0.6, 1.6, d);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = vec2<f32>(
    (pos.x / u.view.z) * 2.0 - 1.0,
    1.0 - (pos.y / u.view.w) * 2.0
  );
  let ro = ray_origin(uv);
  let rd = ray_dir(uv);
  // Derivatives must be computed in uniform control flow.
  let plane_t = -ro.z / rd.z;
  let plane_p = ro + rd * plane_t;
  let grid_w = max(fwidth(plane_p.x), 1e-6);
  let grid_w2 = max(fwidth(plane_p.y), 1e-6);
  let box = box_hit(ro, rd);
  var best_t = 1e30;
  var best_color = vec3<f32>(0.0);
  var best_normal = vec3<f32>(0.0, 0.0, 1.0);
  var best_kind = 0u;
  var best_idx = 0u;
  var best_alpha = 1.0;

  let n = u.count.x;
  for (var i: u32 = 0u; i < n; i = i + 1u) {
    let f = u.flags[i];
    if (f.z > 0.5) { continue; }
    let kind = u32(f.x);
    if (kind == 0u) { continue; }
    let idx = u32(f.y);
    let steps = select(EXPLICIT_STEPS, RAY_STEPS, kind >= 4u);
    let t = march(kind, idx, ro, rd, box.x, box.y, steps);
    if (t > 0.0 && t < best_t) {
      if (restricted(i, ro + rd * t)) { continue; }
      best_t = t;
      best_kind = kind;
      best_idx = idx;
      best_color = u.colors[i].rgb;
      best_alpha = u.flags[i].w;
    }
  }

  // Points (tables).
  let np = u32(u.extra.y);
  for (var pi: u32 = 0u; pi < np; pi = pi + 1u) {
    let sp = pts[pi];
    let t = sphere_hit(ro, rd, sp.xyz, u.extra.z);
    if (t > 0.0 && t < best_t) {
      best_t = t;
      best_kind = 99u;
      best_color = pt_colors[pi].rgb;
      best_normal = normalize(ro + rd * t - sp.xyz);
    }
  }

  var col = vec3<f32>(0.985, 0.988, 0.99);
  var scene_depth = 1e9;
  if (best_t < 1e29) {
    scene_depth = best_t;
    let p = ro + rd * best_t;
    let nrm = select(normal_of(best_kind, p, best_idx), best_normal, best_kind == 99u);
    let light = normalize(vec3<f32>(0.45, 0.65, 0.9));
    let diff = clamp(dot(nrm, light), 0.0, 1.0);
    let sb = clamp(dot(reflect(-light, nrm), -rd), 0.0, 1.0);
    let spec = pow(sb, 32.0) * 0.10 + pow(sb, 8.0) * 0.05;
    let shade = 0.60 + 0.40 * diff;
    col = best_color * shade + vec3<f32>(spec);
    col = mix(vec3<f32>(0.985, 0.988, 0.99), col, clamp(best_alpha, 0.0, 1.0));
  }

  // Grid on the z=0 plane, occluded by geometry.
  if (u.count.z == 1u && abs(rd.z) > 1e-5) {
    let tg = -ro.z / rd.z;
    if (tg > 0.0 && tg < best_t) {
      let p = ro + rd * tg;
      let inside = p.x > u.domain.x && p.x < u.domain.x + u.domain.w && p.y > u.domain.y && p.y < u.domain.y + u.domain.w;
      if (inside) {
        scene_depth = min(scene_depth, tg);
        // XY plane tint: a flat fill with a hard square
        // perimeter (the graph is sliced at the cube wall, never faded out).
        col = mix(col, vec3<f32>(0.952, 0.956, 0.962), 0.50);
        let g = grid_line(p, grid_w, grid_w2);
        if (u.extra.w > 0.5) {
          col = mix(col, vec3<f32>(0.950), g.x * 0.45);
        }
        col = mix(col, vec3<f32>(0.900), g.y * 0.70);
        col = mix(col, vec3<f32>(0.840), g.z * 0.75);
      }
    }
  }

  // Bounding cube wireframe.
  if (u.extra.x > 0.5) {
    let lo = u.domain.x;
    let hi = u.domain.x + u.domain.w;
    let th = 0.010 * (u.domain.w / 10.0);
    var ct = 1e30;
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(lo, lo, lo), vec3<f32>(hi, lo, lo), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(lo, hi, lo), vec3<f32>(hi, hi, lo), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(lo, lo, hi), vec3<f32>(hi, lo, hi), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(lo, hi, hi), vec3<f32>(hi, hi, hi), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(lo, lo, lo), vec3<f32>(lo, hi, lo), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(hi, lo, lo), vec3<f32>(hi, hi, lo), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(lo, lo, hi), vec3<f32>(lo, hi, hi), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(hi, lo, hi), vec3<f32>(hi, hi, hi), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(lo, lo, lo), vec3<f32>(lo, lo, hi), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(hi, lo, lo), vec3<f32>(hi, lo, hi), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(lo, hi, lo), vec3<f32>(lo, hi, hi), th));
    ct = min(ct, segment_hit(ro, rd, vec3<f32>(hi, hi, lo), vec3<f32>(hi, hi, hi), th));
    if (ct < best_t) { col = vec3<f32>(0.78); scene_depth = min(scene_depth, ct); }
  }

  // Axes through the origin, occluded by geometry.
  if (u.count.w == 1u) {
    let lo = u.domain.x;
    let hi = u.domain.x + u.domain.w;
    let thick = 0.034 * (u.domain.w / 10.0);
    let ax = axis_hit(ro, rd, vec3<f32>(0.0), vec3<f32>(1.0, 0.0, 0.0));
    if (ax.x < thick && ax.y > 0.0 && ax.y < best_t) {
      let p = ro + rd * ax.y;
      if (p.x > lo && p.x < hi) { col = vec3<f32>(0.38, 0.38, 0.40); }
    }
    let ay = axis_hit(ro, rd, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0));
    if (ay.x < thick && ay.y > 0.0 && ay.y < best_t) {
      let p = ro + rd * ay.y;
      if (p.y > lo && p.y < hi) { col = vec3<f32>(0.38, 0.38, 0.40); }
    }
    let az = axis_hit(ro, rd, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0));
    if (az.x < thick && az.y > 0.0 && az.y < best_t) {
      let p = ro + rd * az.y;
      if (p.z > lo && p.z < hi) { col = vec3<f32>(0.38, 0.38, 0.40); }
    }

    // Cone arrowheads on the positive ends, proportional to the cube.
    let alen = 0.035 * u.domain.w;
    let arad = 0.012 * u.domain.w;
    let cx = cone_hit(ro, rd, vec3<f32>(hi + alen, 0.0, 0.0), vec3<f32>(-1.0, 0.0, 0.0), alen, arad);
    let cy = cone_hit(ro, rd, vec3<f32>(0.0, hi + alen, 0.0), vec3<f32>(0.0, -1.0, 0.0), alen, arad);
    let cz = cone_hit(ro, rd, vec3<f32>(0.0, 0.0, hi + alen), vec3<f32>(0.0, 0.0, -1.0), alen, arad);
    var at = min(cx, cy);
    var ap = vec3<f32>(hi + alen, 0.0, 0.0);
    var an = vec3<f32>(-1.0, 0.0, 0.0);
    if (cy < at) { ap = vec3<f32>(0.0, hi + alen, 0.0); an = vec3<f32>(0.0, -1.0, 0.0); }
    at = min(at, cz);
    if (cz < min(cx, cy)) { ap = vec3<f32>(0.0, 0.0, hi + alen); an = vec3<f32>(0.0, 0.0, -1.0); }
    if (at < best_t) {
      let hp = ro + rd * at;
      let hs = dot(hp - ap, an);
      let perp = (hp - ap) - an * hs;
      let k = arad / alen;
      let nrm = normalize(perp - an * (k * k * hs));
      let ld = normalize(vec3<f32>(0.45, 0.65, 0.9));
      let sh = 0.62 + 0.38 * clamp(dot(nrm, ld), 0.0, 1.0);
      col = vec3<f32>(0.42, 0.42, 0.45) * sh;
    }
  }

  // Parametric meshes are rasterized into a colour + ray-distance pair; take
  // them when they are in front of the raymarched scene.
  let mpc = vec2<i32>(pos.xy);
  let md = textureLoad(mesh_dist, mpc, 0).r;
  if (md > 0.0 && md < scene_depth) {
    let mc = textureLoad(mesh_color, mpc, 0);
    col = mc.rgb + col * (1.0 - clamp(mc.a, 0.0, 1.0));
  }

  // Axis labels are drawn in the 3D projection at the arrow tips, so they
  // rotate with the cube without any HTML overlay redraw.
  let lhi = u.domain.x + u.domain.w;
  let lp = 0.019 * min(u.view.z, u.view.w);
  let lx = label_alpha(pos.xy, vec3<f32>(lhi + 0.035 * u.domain.w, 0.0, 0.0), vec3<f32>(lhi, 0.0, 0.0), 0u, lp);
  let ly = label_alpha(pos.xy, vec3<f32>(0.0, lhi + 0.035 * u.domain.w, 0.0), vec3<f32>(0.0, lhi, 0.0), 1u, lp);
  let lz = label_alpha(pos.xy, vec3<f32>(0.0, 0.0, lhi + 0.035 * u.domain.w), vec3<f32>(0.0, 0.0, lhi), 2u, lp);
  col = mix(col, vec3<f32>(0.38, 0.38, 0.40), max(lx, max(ly, lz)));

  return vec4<f32>(col, 1.0);
}
"#,
    );

    s
}

/// Simple blit shader used to upscale the offscreen render target.
pub fn blit_shader() -> &'static str {
    r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  var out: VOut;
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  out.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
  out.uv = vec2<f32>(p.x, 1.0 - p.y);
  return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  return textureSample(tex, samp, in.uv);
}
"#
}

#[cfg(test)]
mod tests {
    use super::*;
    use math::compile;

    fn shader_sources() -> Vec<String> {
        let exprs: Vec<Compiled> = [
            "z=\\sin(x)\\cos(y)",
            "x^2+y^2+z^2=4",
            "x^2+y^2+z^2+w^2=1",
            "y=x+z",
            "a=1",
        ]
        .iter()
        .map(|s| compile(s).unwrap())
        .collect();
        let vertex = "\n@vertex\nfn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n  return vec4<f32>(p[i], 0.0, 1.0);\n}\n";
        let scene = format!(
            "{}{}",
            scene_shader(&exprs, &[], &[], 256, true, 128),
            vertex
        );
        let shadows = [false, false, true, false, false];
        let shadow_scene = format!(
            "{}{}",
            scene_shader(&exprs, &[], &shadows, 256, true, 128),
            vertex
        );
        vec![
            scene,
            shadow_scene,
            heightfield_shader(&exprs, 256, [-5.0, -5.0, 5.0, 5.0]),
        ]
    }

    #[test]
    fn generated_wgsl_is_valid() {
        for src in shader_sources() {
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!("parse error: {}\n{}", e.emit_to_string(&src), src),
            };
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::default(),
            );
            if let Err(e) = validator.validate(&module) {
                panic!("validation error: {e:?}");
            }
        }
    }
}
