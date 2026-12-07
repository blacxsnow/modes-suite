use gpu::{ExpressionSpec, Renderer, SceneOptions};

fn hardware_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    let adapter = adapters.into_iter().find(|a| {
        let info = a.get_info();
        info.device_type != wgpu::DeviceType::Cpu
            && !info.name.to_ascii_lowercase().contains("llvmpipe")
            && !info.name.to_ascii_lowercase().contains("swiftshader")
    })?;
    let dev = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("native-test"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::default(),
        trace: wgpu::Trace::Off,
    }))
    .ok();
    if let Some((device, _)) = &dev {
        device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| {
            eprintln!("WGPU ERROR: {e:?}");
        }));
    }
    dev
}

#[test]
fn explicit_heightfield_compute_matches_expression() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };

    let mut renderer = Renderer::headless(device, queue).expect("renderer");
    let size = 64u32;
    renderer.set_options(SceneOptions {
        field_size: size,
        domain: 2.0,
        ray_steps: 32,
        ..Default::default()
    });
    renderer
        .set_scene(
            vec![ExpressionSpec {
                source: "z=x".into(),
                color: [1.0, 0.0, 0.0],
                hidden: false,
                shadow: false,
                restriction: None,
                alpha: 1.0,
            }],
            Vec::new(),
        )
        .expect("scene");
    renderer.resize(128, 128);
    renderer.render(0.0).expect("render");

    assert!(renderer.target_dims().is_some(), "render target created");
    assert!(renderer.target_view().is_some(), "target view available");

    let field = renderer.read_field(0).expect("heightfield readback");
    assert_eq!(field.len(), (size * size) as usize);

    // Field rows run over y; columns run over x in [-2, 2].
    let row = (size / 2) as usize * size as usize;
    let left = field[row];
    let right = field[row + size as usize - 1];
    assert!((left + 2.0).abs() < 0.05, "left edge z={left}, expected -2");
    assert!((right - 2.0).abs() < 0.05, "right edge z={right}, expected 2");
}

#[test]
fn parametric_expression_sets_and_updates_without_recompiling() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };

    let mut renderer = Renderer::headless(device, queue).expect("renderer");
    renderer.set_options(SceneOptions {
        field_size: 32,
        domain: 2.0,
        ..Default::default()
    });
    renderer
        .set_scene(
            vec![ExpressionSpec {
                source: "z=a\\sin(x)".into(),
                color: [0.2, 0.6, 0.3],
                hidden: false,
                shadow: false,
                restriction: None,
                alpha: 1.0,
            }],
            Vec::new(),
        )
        .expect("scene");
    renderer.resize(64, 64);
    renderer.set_params([2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    renderer.render(0.0).expect("render");
    let field = renderer.read_field(0).expect("field");
    let max = field.iter().copied().fold(f32::MIN, f32::max);
    assert!(max > 1.5, "a=2 should scale the surface (max {max})");
}

fn capture_pixels(
    renderer: &mut Renderer,
    device: &wgpu::Device,
) -> Option<(u32, u32, Vec<u8>)> {
    renderer.capture_start();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = renderer.capture_take()?;
    if data.len() < 8 {
        return None;
    }
    let w = u32::from_le_bytes(data[0..4].try_into().ok()?);
    let h = u32::from_le_bytes(data[4..8].try_into().ok()?);
    Some((w, h, data[8..].to_vec()))
}

#[test]
fn removing_an_expression_stops_rendering_it() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };
    let mut renderer = Renderer::headless(device.clone(), queue).expect("renderer");
    renderer.set_options(SceneOptions {
        field_size: 64,
        domain: 3.0,
        ray_steps: 64,
        ..Default::default()
    });
    renderer.resize(160, 120);

    let red = [0.9, 0.05, 0.05];
    let blue = [0.05, 0.2, 0.9];
    let mk_explicit = || ExpressionSpec {
        source: "z=0".into(),
        color: red,
        hidden: false,
        shadow: false,
        restriction: None,
        alpha: 1.0,
    };
    let mk_sphere = || ExpressionSpec {
        source: "x^2+y^2+z^2=1".into(),
        color: blue,
        hidden: false,
        shadow: false,
        restriction: None,
        alpha: 1.0,
    };

    renderer
        .set_scene(vec![mk_explicit(), mk_sphere()], Vec::new())
        .expect("two expressions");
    renderer.render(0.0).expect("render");
    let (w, h, px) = capture_pixels(&mut renderer, &device).expect("capture");
    let red_count = |px: &[u8]| {
        px.chunks_exact(4)
            .filter(|p| p[0] > 120 && p[0] as i32 > p[2] as i32 + 50)
            .count()
    };
    assert!(
        red_count(&px) > 100,
        "flat red surface should cover pixels ({w}x{h}, red={})",
        red_count(&px)
    );

    // Remove the red expression; only the blue sphere remains.
    renderer
        .set_scene(vec![mk_sphere()], Vec::new())
        .expect("one expression");
    renderer.render(0.1).expect("render");
    let (_w, _h, px2) = capture_pixels(&mut renderer, &device).expect("capture 2");
    assert_eq!(
        red_count(&px2),
        0,
        "removed expression still rendered ({} red pixels)",
        red_count(&px2)
    );
}

#[test]
fn update_colors_applies_without_rebuild() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };
    let mut renderer = Renderer::headless(device.clone(), queue).expect("renderer");
    renderer.set_options(SceneOptions {
        field_size: 64,
        domain: 3.0,
        ..Default::default()
    });
    renderer.resize(120, 90);
    renderer
        .set_scene(
            vec![ExpressionSpec {
                source: "z=0".into(),
                color: [0.9, 0.05, 0.05],
                hidden: false,
                shadow: false,
                restriction: None,
                alpha: 1.0,
            }],
            Vec::new(),
        )
        .expect("scene");
    renderer.update_colors(&[[0.05, 0.05, 0.9]]);
    renderer.render(0.0).expect("render");
    let (_w, _h, px) = capture_pixels(&mut renderer, &device).expect("capture");
    let blue = px
        .chunks_exact(4)
        .filter(|p| p[2] > 150 && p[2] as i32 > p[0] as i32 + 50)
        .count();
    assert!(blue > 100, "colour update not applied (blue={blue})");
}

fn count_red(px: &[u8]) -> usize {
    px.chunks_exact(4)
        .filter(|p| p[0] > 120 && p[0] as i32 > p[1] as i32 + 40 && p[0] as i32 > p[2] as i32 + 40)
        .count()
}

fn is_red(p: &[u8]) -> bool {
    p[0] > 120 && p[0] as i32 > p[1] as i32 + 40 && p[0] as i32 > p[2] as i32 + 40
}

/// Average position of the highest red feature (the bump peak).
fn red_top(px: &[u8], w: u32, h: u32) -> Option<(f32, f32)> {
    let mut top = h;
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            if is_red(&px[o..o + 4]) {
                top = top.min(y);
            }
        }
    }
    if top == h {
        return None;
    }
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut n = 0_u32;
    for y in top..(top + 3).min(h) {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            if is_red(&px[o..o + 4]) {
                sx += x as f64;
                sy += y as f64;
                n += 1;
            }
        }
    }
    (n > 0).then_some(((sx / n as f64) as f32, (sy / n as f64) as f32))
}

/// Explicit heightfields must use the same y range as implicit surfaces.
/// A bump centred on the origin is rendered once as `z = f(x,y)` (heightfield)
/// and once as `z - f(x,y) = 0` (raymarched); their screen centroids must match.
#[test]
fn explicit_heightfield_uses_the_full_y_domain() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };
    let mut renderer = Renderer::headless(device.clone(), queue).expect("renderer");
    renderer.set_options(SceneOptions {
        field_size: 128,
        domain: 5.0,
        ray_steps: 128,
        grid: false,
        axes: false,
        show_cube: false,
        subgrid: false,
        render_height: Some(192),
        ..Default::default()
    });
    renderer.resize(256, 192);

    let mut render = |source: &str| {
        renderer
            .set_scene(
                vec![ExpressionSpec {
                    source: source.into(),
                    color: [1.0, 0.0, 0.0],
                    hidden: false,
                    shadow: false,
                    restriction: None,
                    alpha: 1.0,
                }],
                Vec::new(),
            )
            .expect("scene");
        renderer.render(0.0).expect("render");
        capture_pixels(&mut renderer, &device).expect("capture")
    };

    let (w, h, explicit) = render("z=4*exp(-(x^2+y^2))");
    let (_, _, implicit) = render("z-4*exp(-(x^2+y^2))=0");

    let (ex, ey) = red_top(&explicit, w, h).expect("explicit surface visible");
    let (ix, iy) = red_top(&implicit, w, h).expect("implicit surface visible");
    let dx = (ex - ix).abs();
    let dy = (ey - iy).abs();
    assert!(
        dx < w as f32 * 0.04 && dy < h as f32 * 0.04,
        "explicit heightfield peak is offset from the same implicit surface: \
         explicit ({ex:.1}, {ey:.1}) vs implicit ({ix:.1}, {iy:.1}) (w={w}, h={h})"
    );
}

#[test]
fn restriction_and_alpha() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };
    let mut renderer = Renderer::headless(device.clone(), queue).expect("renderer");
    renderer.set_options(SceneOptions {
        field_size: 64,
        domain: 3.0,
        ray_steps: 64,
        ..Default::default()
    });
    renderer.resize(240, 180);

    let plane = |restriction: Option<String>, alpha: f32| ExpressionSpec {
        source: "z=0".into(),
        color: [0.9, 0.05, 0.05],
        hidden: false,
        shadow: false,
        restriction,
        alpha,
    };

    renderer
        .set_scene(vec![plane(None, 1.0)], Vec::new())
        .expect("full plane");
    renderer.render(0.0).expect("render");
    let (_w, _h, full) = capture_pixels(&mut renderer, &device).expect("capture");
    let full_red = count_red(&full);
    assert!(full_red > 500, "full plane red pixels {full_red}");

    renderer
        .set_scene(vec![plane(Some("x>0".into()), 1.0)], Vec::new())
        .expect("restricted plane");
    renderer.render(0.1).expect("render");
    let (_w, _h, clipped) = capture_pixels(&mut renderer, &device).expect("capture");
    let clipped_red = count_red(&clipped);
    assert!(
        clipped_red > 0 && clipped_red < full_red * 3 / 4,
        "restriction should cut the surface: full {full_red}, clipped {clipped_red}"
    );

    let mean_red = |px: &[u8]| {
        let mut sum = 0i64;
        let mut n = 0i64;
        for p in px.chunks_exact(4) {
            let d = p[0] as i64 - p[1] as i64;
            if d > 20 {
                sum += d;
                n += 1;
            }
        }
        if n == 0 {
            0.0
        } else {
            sum as f64 / n as f64
        }
    };
    renderer
        .set_scene(vec![plane(None, 0.25)], Vec::new())
        .expect("transparent plane");
    renderer.render(0.2).expect("render");
    let (_w, _h, faint) = capture_pixels(&mut renderer, &device).expect("capture");
    assert!(
        mean_red(&full) > mean_red(&faint) + 50.0,
        "alpha should lighten the surface: {} vs {}",
        mean_red(&full),
        mean_red(&faint)
    );
}

#[test]
fn parametric_surface_renders() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };
    let mut renderer = Renderer::headless(device.clone(), queue).expect("renderer");
    renderer.set_options(SceneOptions {
        domain: 3.0,
        ..Default::default()
    });
    renderer.resize(256, 192);
    let p = math::compile_parametric("(x,y,z)=(sin(u)*cos(v), sin(u)*sin(v), cos(u))")
        .expect("sphere parametric");
    renderer.set_scene(Vec::new(), Vec::new()).expect("scene");
    renderer.set_parametric(vec![gpu::ParametricSpec {
        x: p.x,
        y: p.y,
        z: p.z,
        w: None,
        q: None,
        r: None,
        u: [0.0, std::f32::consts::PI],
        v: [0.0, std::f32::consts::TAU],
        color: [0.9, 0.1, 0.1],
        alpha: 1.0,
    }]);
    renderer.render(0.0).expect("render");
    let (_w, _h, px) = capture_pixels(&mut renderer, &device).expect("capture");
    let red = count_red(&px);
    assert!(red > 200, "parametric sphere should render (red={red})");
}

#[test]
fn four_dimensional_parametric_surface_renders() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };
    let mut renderer = Renderer::headless(device.clone(), queue).expect("renderer");
    renderer.set_options(SceneOptions {
        domain: 2.0,
        ..Default::default()
    });
    renderer.resize(256, 192);
    let p = math::compile_parametric(
        "(x,y,z,w)=(sin(u)*cos(v), cos(u), sin(u)*sin(v), 0)",
    )
    .expect("4D sphere parametric");
    renderer.set_scene(Vec::new(), Vec::new()).expect("scene");
    renderer.set_parametric(vec![gpu::ParametricSpec {
        x: p.x,
        y: p.y,
        z: p.z,
        w: p.w,
        q: None,
        r: None,
        u: [0.0, std::f32::consts::PI],
        v: [0.0, std::f32::consts::TAU],
        color: [0.9, 0.1, 0.1],
        alpha: 1.0,
    }]);
    renderer.render(0.0).expect("render");
    let (_w, _h, px) = capture_pixels(&mut renderer, &device).expect("capture");
    let red = count_red(&px);
    assert!(red > 200, "4D parametric sphere should render (red={red})");
}

#[test]
fn vector_field_renders() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };
    let mut renderer = Renderer::headless(device.clone(), queue).expect("renderer");
    renderer.set_options(SceneOptions {
        domain: 3.0,
        ..Default::default()
    });
    renderer.resize(256, 192);
    let f = math::compile_vector("field=(-y, x, 0)").expect("vector field");
    renderer.set_scene(Vec::new(), Vec::new()).expect("scene");
    renderer.set_vectors(vec![gpu::VectorSpec {
        fx: f.x,
        fy: f.y,
        fz: f.z,
        color: [0.1, 0.8, 0.15],
        alpha: 1.0,
        density: 5,
        scale: 1.0,
    }]);
    renderer.render(0.0).expect("render");
    let (_w, _h, px) = capture_pixels(&mut renderer, &device).expect("capture");
    let green = px
        .chunks_exact(4)
        .filter(|p| p[1] > 120 && p[1] as i32 > p[0] as i32 + 40)
        .count();
    assert!(green > 50, "vector field lines should render (green={green})");
}

fn green_bbox(px: &[u8], w: u32, h: u32) -> Option<(u32, u32)> {
    let mut min_x = w;
    let mut max_x = 0;
    let mut found = false;
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            let p = &px[o..o + 4];
            if p[1] > 110 && p[1] as i32 > p[0] as i32 + 30 && p[1] as i32 > p[2] as i32 + 20 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                found = true;
            }
        }
    }
    found.then_some((min_x, max_x))
}

#[test]
fn vector_field_follows_zoom_domain() {
    let Some((device, queue)) = hardware_device() else {
        eprintln!("no hardware Vulkan adapter; skipping GPU test");
        return;
    };
    let mut renderer = Renderer::headless(device.clone(), queue).expect("renderer");
    let base = |domain: f32| SceneOptions {
        domain,
        ..Default::default()
    };
    renderer.set_options(base(3.0));
    renderer.resize(256, 192);
    let f = math::compile_vector("field=(-y, x, 0)").expect("vector field");
    renderer.set_scene(Vec::new(), Vec::new()).expect("scene");
    renderer.set_vectors(vec![gpu::VectorSpec {
        fx: f.x,
        fy: f.y,
        fz: f.z,
        color: [0.1, 0.8, 0.15],
        alpha: 1.0,
        density: 6,
        scale: 1.0,
    }]);
    renderer.render(0.0).expect("render");
    let (w, h, px) = capture_pixels(&mut renderer, &device).expect("capture");
    let (a0, a1) = green_bbox(&px, w, h).expect("arrows on screen");

    // Zoom out: the field must be resampled across the larger cube.
    renderer.set_options(base(6.0));
    renderer.render(0.1).expect("render");
    let (w2, h2, px2) = capture_pixels(&mut renderer, &device).expect("capture 2");
    let (b0, b1) = green_bbox(&px2, w2, h2).expect("arrows on screen 2");

    let span_a = a1 - a0;
    let span_b = b1 - b0;
    assert!(
        span_b as f32 > span_a as f32 * 0.8,
        "vector field should still fill the cube after zoom: {span_a} -> {span_b}"
    );
}
