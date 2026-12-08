//! Native desktop front-end: winit window + wgpu (Vulkan) + egui UI.
//!
//! The graph is rendered by the shared `gpu::Renderer` into an offscreen
//! texture; egui composites that texture with the expression/settings UI and
//! presents everything through a native Vulkan swapchain. 2D mode is drawn
//! directly with egui shapes.

mod graph2d;
mod guide;
mod mathview;
mod presets;
mod simulation;
mod inference;
mod state;
mod stats;
mod ui;

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gpu::Renderer;
use inference::Inference;
use state::{Mode, State};
use ui::{Diagnostics, SettingsTab, UiActions};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, ModifiersState, NamedKey};
use winit::platform::wayland::EventLoopBuilderExtWayland;
use winit::platform::x11::EventLoopBuilderExtX11;
use winit::window::{Window, WindowId};

const SIDEBAR_POINTS: f32 = 332.0;
const MENU_POINTS: f32 = 27.0;

struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Drag {
    Orbit,
    Pan,
}

#[derive(Default)]
struct Input {
    drag: Option<Drag>,
    cursor: Option<PhysicalPosition<f64>>,
    press: Option<egui::Pos2>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IdlePhase {
    Active,
    Damping,
    LowFps,
}

/// Decides when an unfocused, untouched window can slow its render cadence.
///
/// Kept separate from the window and renderer so the transitions are testable
/// without creating a GPU surface.
struct IdleController {
    delay: Duration,
    phase: IdlePhase,
    last_activity: Instant,
}

impl IdleController {
    fn new(delay: Duration, now: Instant) -> Self {
        Self {
            delay,
            phase: IdlePhase::Active,
            last_activity: now,
        }
    }

    fn note_activity(&mut self, now: Instant) {
        self.last_activity = now;
        self.phase = IdlePhase::Active;
    }

    /// Advance the phase. `allowed` is false while the workspace must keep
    /// running at full rate (running simulation, benchmark, export) and
    /// `spinning` reports whether camera inertia still has to settle.
    fn update(&mut self, now: Instant, focused: bool, allowed: bool, spinning: bool) -> IdlePhase {
        let idle = !focused
            && allowed
            && now.saturating_duration_since(self.last_activity) >= self.delay;
        if !idle {
            self.phase = IdlePhase::Active;
            return self.phase;
        }
        self.phase = match (self.phase, spinning) {
            (IdlePhase::Active, true) => IdlePhase::Damping,
            (IdlePhase::Active, false) => IdlePhase::LowFps,
            (IdlePhase::Damping, true) => IdlePhase::Damping,
            (IdlePhase::Damping, false) => IdlePhase::LowFps,
            (IdlePhase::LowFps, true) => IdlePhase::Damping,
            (IdlePhase::LowFps, false) => IdlePhase::LowFps,
        };
        self.phase
    }
}

fn idle_delay() -> Duration {
    let ms = std::env::var("MODES_IDLE_DELAY_MS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(60_000.0);
    Duration::from_secs_f64(ms / 1000.0)
}

fn idle_period() -> Duration {
    let fps = std::env::var("MODES_IDLE_FPS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 1.0)
        .unwrap_or(5.0);
    Duration::from_secs_f64(1.0 / fps)
}

/// Effective frame period while idle: the slower of the idle and monitor
/// periods, so an idle rate above the refresh rate cannot speed the app up.
fn idle_cadence(idle: Duration, active: Duration) -> Duration {
    idle.max(active)
}

struct App {
    state: State,
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    graph: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    egui_renderer: Option<egui_wgpu::Renderer>,
    egui_ppp: f32,
    graph_tex: Option<egui::TextureId>,
    graph_tex_dims: (u32, u32),
    graph_tex_gen: u32,
    graph_rect: egui::Rect,
    show_settings: bool,
    show_diag: bool,
    show_help: bool,
    show_guide: bool,
    show_keypad: bool,
    show_about: bool,
    preset_library: presets::Library,
    simulation: simulation::Simulation,
    /// Expression currently showing its raw source editor instead of only its
    /// typeset preview.
    editing_expr: Option<u64>,
    /// Last definition values applied to the state, so a scene rebuild does
    /// not reset a slider the user has since moved.
    applied_definitions: [Option<f64>; 8],
    settings_tab: SettingsTab,
    inference: Inference,
    undo_stack: Vec<String>,
    redo_stack: Vec<String>,
    last_items: String,
    anim_last: Instant,
    fps_log_timer: f32,
    redraws: u32,
    presents: u32,
    lod_scale: f32,
    work_ema: f32,
    lod_frames: u32,
    lod_fixed: bool,
    frame_period: Duration,
    active_frame_period: Duration,
    idle_frame_period: Duration,
    idle: IdleController,
    window_focused: bool,
    last_present: Instant,
    next_frame: Instant,
    diag: Diagnostics,
    errors: Vec<(u64, String)>,
    status: String,
    input: Input,
    modifiers: ModifiersState,
    start: Instant,
    last_frame: Instant,
    frame_ms: f32,
    scene_dirty_at: Option<Instant>,
    save_at: Option<Instant>,
    last_click: Option<(Instant, egui::Pos2)>,
    export_pending: bool,
    screenshot: Option<std::path::PathBuf>,
    frames: u64,
    scene_ids: Vec<u64>,
    has_extras: bool,
    scene_uses_time: bool,
    last_view2d: state::View2D,
    bench: Option<Bench>,
    bench_summary: String,
    bench_on_start: bool,
    bench_exit: bool,
}

struct Bench {
    samples: Vec<f32>,
    target: usize,
}

impl Default for App {
    fn default() -> Self {
        Self {
            state: state::load_state(),
            window: None,
            gpu: None,
            graph: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            egui_renderer: None,
            egui_ppp: 1.0,
            graph_tex: None,
            graph_tex_dims: (0, 0),
            graph_tex_gen: 0,
            graph_rect: egui::Rect::NOTHING,
            show_settings: false,
            show_diag: false,
            show_help: false,
            show_guide: false,
            show_keypad: false,
            show_about: false,
            preset_library: presets::Library::default(),
            simulation: simulation::Simulation::default(),
            editing_expr: None,
            applied_definitions: [None; 8],
            settings_tab: SettingsTab::default(),
            inference: Inference::default(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            last_items: String::new(),
            anim_last: Instant::now(),
            fps_log_timer: 0.0,
            redraws: 0,
            presents: 0,
            lod_scale: 1.0,
            work_ema: 0.0,
            lod_frames: 0,
            lod_fixed: false,
            frame_period: Duration::from_secs_f64(1.0 / 60.0),
            active_frame_period: Duration::from_secs_f64(1.0 / 60.0),
            idle_frame_period: idle_period(),
            idle: IdleController::new(idle_delay(), Instant::now()),
            window_focused: true,
            last_present: Instant::now(),
            next_frame: Instant::now(),
            diag: Diagnostics::default(),
            errors: Vec::new(),
            status: String::new(),
            input: Input::default(),
            modifiers: ModifiersState::empty(),
            start: Instant::now(),
            last_frame: Instant::now(),
            frame_ms: 0.0,
            scene_dirty_at: None,
            save_at: None,
            last_click: None,
            export_pending: false,
            screenshot: None,
            frames: 0,
            scene_ids: Vec::new(),
            has_extras: false,
            scene_uses_time: false,
            last_view2d: state::View2D::default(),
            bench: None,
            bench_summary: String::new(),
            bench_on_start: false,
            bench_exit: false,
        }
    }
}

fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn is_software(info: &wgpu::AdapterInfo) -> bool {
    let name = info.name.to_ascii_lowercase();
    info.device_type == wgpu::DeviceType::Cpu
        || name.contains("llvmpipe")
        || name.contains("swiftshader")
        || name.contains("softpipe")
}

fn adapter_rank(info: &wgpu::AdapterInfo) -> u8 {
    let name = info.name.to_ascii_lowercase();
    let nvidia = name.contains("nvidia");
    match info.device_type {
        wgpu::DeviceType::DiscreteGpu if nvidia => 0,
        wgpu::DeviceType::DiscreteGpu => 1,
        wgpu::DeviceType::IntegratedGpu => 2,
        wgpu::DeviceType::VirtualGpu => 3,
        wgpu::DeviceType::Cpu => 9,
        _ => 4,
    }
}

fn present_mode_name(mode: wgpu::PresentMode) -> &'static str {
    match mode {
        wgpu::PresentMode::Fifo => "Fifo (vsync)",
        wgpu::PresentMode::FifoRelaxed => "FifoRelaxed",
        wgpu::PresentMode::Immediate => "Immediate",
        wgpu::PresentMode::Mailbox => "Mailbox",
        _ => "unknown",
    }
}

fn choose_present_mode(caps: &wgpu::SurfaceCapabilities) -> wgpu::PresentMode {
    let requested = std::env::var("MODES_PRESENT_MODE")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mode = match requested.as_str() {
        "mailbox" => Some(wgpu::PresentMode::Mailbox),
        "immediate" => Some(wgpu::PresentMode::Immediate),
        "fifo" => Some(wgpu::PresentMode::Fifo),
        "fifo-relaxed" | "fiforelaxed" => Some(wgpu::PresentMode::FifoRelaxed),
        _ => None,
    };
    if let Some(m) = mode {
        if caps.present_modes.contains(&m) {
            return m;
        }
        log::warn!(
            "requested present mode {:?} unsupported; supported: {:?}",
            m,
            caps.present_modes
        );
    }
    // Mailbox avoids the half-rate vsync lock seen on some compositors while
    // still replacing (not tearing) frames; the event loop is paced separately.
    if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
        wgpu::PresentMode::Mailbox
    } else if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
        wgpu::PresentMode::Fifo
    } else {
        caps.present_modes[0]
    }
}

fn pick_save_path(default_name: &str) -> Option<std::path::PathBuf> {
    let out = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            &format!("--filename={default_name}"),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if path.is_empty() {
        None
    } else {
        Some(std::path::PathBuf::from(path))
    }
}

fn pick_open_path() -> Option<std::path::PathBuf> {
    let out = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--file-filter=JSON | *.json",
            "--title=Import Modes graph",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if path.is_empty() {
        None
    } else {
        Some(std::path::PathBuf::from(path))
    }
}

fn arg_f32(flag: &str) -> Option<f32> {
    let i = std::env::args().position(|a| a == flag)?;
    let Some(raw) = std::env::args().nth(i + 1) else {
        eprintln!("modes: {flag} requires a number");
        std::process::exit(2);
    };
    match raw.trim().parse::<f32>() {
        Ok(value) => Some(value),
        Err(_) => {
            eprintln!("modes: invalid {flag} value: {raw}");
            std::process::exit(2);
        }
    }
}

fn utc_stamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}_{:02}{:02}{:02}",
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    )
}

impl App {
    fn init(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        let mut want_w = 1400.0_f32;
        let mut want_h = 900.0_f32;
        let mut position = None;
        if let Some(monitor) = event_loop.available_monitors().max_by_key(|m| {
            let s = m.size();
            s.width as u64 * s.height as u64
        }) {
            let size = monitor.size();
            let scale = monitor.scale_factor();
            let avail_w = size.width as f64 / scale - 80.0;
            let avail_h = size.height as f64 / scale - 120.0;
            want_w = want_w.min(avail_w as f32).max(760.0);
            want_h = want_h.min(avail_h as f32).max(520.0);
            let x = monitor.position().x as f64 + (size.width as f64 - want_w as f64 * scale) / 2.0;
            let y = monitor.position().y as f64 + (size.height as f64 - want_h as f64 * scale) / 2.0;
            position = Some(PhysicalPosition::new(x.max(0.0), y.max(0.0)));
        }
        let mut attrs = Window::default_attributes()
            .with_title("Modes — 2D/3D/ND Graphing")
            .with_inner_size(LogicalSize::new(want_w, want_h))
            .with_min_inner_size(LogicalSize::new(760.0, 520.0))
            .with_theme(Some(winit::window::Theme::Light));
        if let Some(pos) = position {
            attrs = attrs.with_position(pos);
        }
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .map_err(|e| format!("window: {e}"))?,
        );

        let backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("surface: {e}"))?;

        let all = pollster::block_on(instance.enumerate_adapters(backends));
        let allow_software = env_flag("MODES_ALLOW_SOFTWARE");
        let gpu_filter = std::env::var("MODES_GPU")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .filter(|v| !v.is_empty());
        let mut adapter_list = Vec::new();
        for adapter in &all {
            let info = adapter.get_info();
            let present = adapter.is_surface_supported(&surface);
            adapter_list.push(format!(
                "{} ({:?}, {:?}, surface={})",
                info.name, info.backend, info.device_type, present
            ));
            log::info!(
                "adapter: {} | {:?} | {:?} | surface={} | driver {} {}",
                info.name,
                info.backend,
                info.device_type,
                present,
                info.driver,
                info.driver_info
            );
        }

        // Rank every usable hardware adapter, not just the first one. This
        // matters on hybrid laptops where the preferred discrete GPU may not
        // own the display surface.
        let mut candidates: Vec<_> = all
            .into_iter()
            .filter(|a| {
                let info = a.get_info();
                let software_ok = allow_software || !is_software(&info);
                let gpu_ok = gpu_filter
                    .as_ref()
                    .is_none_or(|want| info.name.to_ascii_lowercase().contains(want));
                software_ok && gpu_ok && a.is_surface_supported(&surface)
            })
            .collect();
        candidates.sort_by_key(|a| (adapter_rank(&a.get_info()), a.get_info().name));

        let mut selected = None;
        let mut last_error = None;
        for adapter in candidates {
            let info = adapter.get_info();
            let available = adapter.features();
            let mut required = wgpu::Features::empty();
            if available.contains(wgpu::Features::TIMESTAMP_QUERY)
                && std::env::var_os("MODES_NO_TS").is_none()
            {
                required |= wgpu::Features::TIMESTAMP_QUERY;
            }
            let limits = adapter.limits();
            match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("modes-native"),
                required_features: required,
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })) {
                Ok((device, queue)) => {
                    selected = Some((adapter, device, queue, info));
                    break;
                }
                Err(err) => {
                    log::warn!("adapter {} rejected: {err}", info.name);
                    last_error = Some(err.to_string());
                }
            }
        }

        let (adapter, device, queue, info) = selected.ok_or_else(|| {
            let mut message = String::from(
                "no usable hardware Vulkan GPU found; install/enable your GPU's Vulkan driver. ",
            );
            if allow_software {
                message.push_str("Software adapters were allowed but none could present. ");
            } else {
                message.push_str("Software rendering is disabled by default (MODES_ALLOW_SOFTWARE=1 allows it for diagnostics). ");
            }
            if let Some(filter) = gpu_filter {
                message.push_str(&format!("MODES_GPU filter was '{filter}'. "));
            }
            if !adapter_list.is_empty() {
                message.push_str(&format!("Detected adapters: {}.", adapter_list.join(", ")));
            }
            if let Some(err) = last_error {
                message.push_str(&format!(" Last device error: {err}."));
            }
            message
        })?;
        device.on_uncaptured_error(Arc::new(|error: wgpu::Error| {
            log::error!("WGPU ERROR: {error}");
        }));

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .unwrap_or(caps.formats[0]);
        log::info!(
            "surface formats {:?}; present modes {:?}",
            caps.formats,
            caps.present_modes
        );
        let present_mode = choose_present_mode(&caps);
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            color_space: wgpu::SurfaceColorSpace::Auto,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 1,
        };
        surface.configure(&device, &config);

        log::info!(
            "using {} ({:?}, {:?})",
            info.name,
            info.backend,
            info.device_type
        );
        log::info!(
            "window {:?} logical, scale {:.2}",
            window.inner_size().to_logical::<f32>(window.scale_factor()),
            window.scale_factor()
        );
        log::info!(
            "surface {format:?} {}x{} present={} alpha={:?}",
            config.width,
            config.height,
            present_mode_name(present_mode),
            config.alpha_mode
        );

        let mut graph = Renderer::headless(device.clone(), queue.clone())
            .map_err(|e| format!("renderer: {e}"))?;
        graph.set_options(self.state.gpu_options());

        let ppp = window.scale_factor() as f32;
        self.egui_ppp = ppp;
        self.graph_rect = egui::Rect::from_min_max(
            egui::pos2(SIDEBAR_POINTS, MENU_POINTS),
            egui::pos2(
                (config.width as f32 / ppp).max(SIDEBAR_POINTS + 64.0),
                (config.height as f32 / ppp).max(MENU_POINTS + 64.0),
            ),
        );

        self.egui_ctx.set_visuals(egui::Visuals::light());
        self.egui_state = Some(egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(ppp),
            window.theme(),
            None,
        ));
        self.egui_renderer = Some(egui_wgpu::Renderer::new(
            &device,
            config.format,
            egui_wgpu::RendererOptions {
                msaa_samples: 1,
                depth_stencil_format: None,
                dithering: true,
                ..Default::default()
            },
        ));

        self.diag.adapter = info.name.clone();
        self.diag.backend = format!("{:?}", info.backend);
        self.diag.device_type = format!("{:?}", info.device_type);
        self.diag.driver = format!("{} {}", info.driver, info.driver_info)
            .trim()
            .to_string();
        self.diag.format = format!("{format:?}");
        self.diag.present = present_mode_name(present_mode).to_string();
        self.diag.surface = format!("{}×{}", config.width, config.height);
        self.diag.scale = ppp;
        self.diag.captures = state::captures_dir().display().to_string();
        self.diag.status = "Ready".into();
        self.status = "Drag to orbit · Shift/middle-drag to pan · wheel to zoom · double-click to reset".into();

        if let Some(hz) = window
            .current_monitor()
            .and_then(|m| m.refresh_rate_millihertz())
        {
            if hz > 1000 {
                let period = Duration::from_secs_f64(1000.0 / hz as f64);
                self.active_frame_period = period;
                self.frame_period = period;
            }
        }
        self.idle.note_activity(Instant::now());
        log::info!(
            "idle: delay {} ms, rate {:.1} fps",
            self.idle.delay.as_millis(),
            1.0 / self.idle_frame_period.as_secs_f64()
        );
        self.last_present = Instant::now();
        self.next_frame = Instant::now();
        self.window = Some(window);
        self.simulation.attach_gpu(&device, &queue);
        self.gpu = Some(Gpu {
            surface,
            device,
            queue,
            config,
        });
        self.graph = Some(graph);
        if let Ok(v) = std::env::var("MODES_FIXED_SCALE") {
            if let Ok(scale) = v.parse::<f32>() {
                self.lod_scale = scale.clamp(0.3, 1.0);
                self.lod_fixed = true;
                self.state.settings.adaptive = false;
                if let Some(g) = self.graph.as_mut() {
                    g.set_target_scale(self.lod_scale);
                }
            }
        }
        self.rebuild_scene();
        self.last_items = serde_json::to_string(&self.state.items).unwrap_or_default();
        Ok(())
    }

    fn rebuild_scene(&mut self) {
        let state::CompiledScene {
            surfaces,
            parametric,
            vectors,
            errors,
            uses_time,
        } = self.state.compile_scene();
        self.scene_uses_time = uses_time;
        if surfaces.len() > gpu::MAX_EXPR {
            self.status = format!(
                "{} surface expressions visible; only the first {} are rendered",
                surfaces.len(),
                gpu::MAX_EXPR
            );
        }
        self.has_extras = !parametric.is_empty() || !vectors.is_empty();
        log::debug!(
            "scene: surfaces={} parametric={} vectors={} errors={:?}",
            surfaces.len(),
            parametric.len(),
            vectors.len(),
            errors
        );
        self.scene_ids = self.state.scene_ids.clone();
        let defined = self.state.defined_params();
        let points = self.state.collect_points();
        let Some(graph) = self.graph.as_mut() else {
            return;
        };
        match graph.set_scene(surfaces, Vec::new()) {
            Ok(()) => {
                let mut params = self.state.params;
                for (i, value) in defined.iter().enumerate() {
                    match value {
                        Some(v) => {
                            // Apply definitions when they first appear or when
                            // the definition itself changes.  Otherwise a
                            // scene rebuild would snap a dragged slider back.
                            if self.applied_definitions[i] != Some(*v) {
                                params[i] = *v;
                                self.applied_definitions[i] = Some(*v);
                            }
                        }
                        None => self.applied_definitions[i] = None,
                    }
                }
                graph.set_parametric(parametric);
                graph.set_vectors(vectors);
                graph.set_params(params.map(|v| v as f32));
                graph.set_points(points);
                self.state.params = params;
                self.status = if errors.is_empty() {
                    "Scene updated".into()
                } else {
                    format!("{} expression(s) invalid", errors.len())
                };
                self.errors = errors;
                self.save_at = Some(Instant::now());
            }
            Err(err) => {
                self.errors = errors;
                self.status = err;
            }
        }
    }

    /// Colour-only update: no shader rebuild, applied on the next frame.
    fn apply_alphas(&mut self) {
        let alphas: Vec<f32> = self
            .scene_ids
            .iter()
            .filter_map(|id| self.state.expr(*id))
            .map(|e| e.alpha.clamp(0.0, 1.0))
            .collect();
        if let Some(graph) = self.graph.as_mut() {
            graph.set_alphas(&alphas);
        }
        self.save_at = Some(Instant::now());
    }

    fn apply_colors(&mut self) {
        if self.has_extras {
            // Mesh/vector colours are baked into their vertices.
            self.rebuild_scene();
            return;
        }
        let colors: Vec<[f32; 3]> = self
            .scene_ids
            .iter()
            .filter_map(|id| self.state.expr(*id))
            .map(|e| {
                [
                    e.color[0] as f32 / 255.0,
                    e.color[1] as f32 / 255.0,
                    e.color[2] as f32 / 255.0,
                ]
            })
            .collect();
        if let Some(graph) = self.graph.as_mut() {
            graph.update_colors(&colors);
        }
        self.save_at = Some(Instant::now());
    }

    fn apply_options(&mut self) {
        let options = self.state.gpu_options();
        if let Some(graph) = self.graph.as_mut() {
            graph.set_options(options);
        }
        self.rebuild_scene();
    }

    fn apply_params(&mut self) {
        if let Some(graph) = self.graph.as_mut() {
            graph.set_params(self.state.params.map(|v| v as f32));
        }
        self.save_at = Some(Instant::now());
    }

    fn apply_preset(&mut self, id: &str, insert: bool) {
        let Some(preset) = presets::find(id) else {
            self.status = format!("Unknown preset: {id}");
            return;
        };
        if insert && self.state.count_exprs() + preset.expressions.len() > gpu::MAX_EXPR {
            self.status = format!(
                "Cannot add preset: {} expressions would exceed the {} limit",
                self.state.count_exprs() + preset.expressions.len(),
                gpu::MAX_EXPR
            );
            return;
        }

        if !insert {
            self.state.adopt_items(Vec::new());
            self.state.params = [1.0; 8];
            self.state.param_meta = Default::default();
        }

        for spec in preset.expressions {
            let expr_id = self.state.add_expr_with(spec.source, spec.color);
            if let Some(expr) = self.state.expr_mut(expr_id) {
                expr.alpha = spec.alpha;
                expr.u = spec.u;
                expr.v = spec.v;
                expr.density = spec.density;
                expr.vscale = spec.vscale;
            }
        }

        for p in preset.params {
            // When adding to an existing scene, do not overwrite a parameter
            // that is already in use.
            if insert && self.state.used_params[p.index] {
                continue;
            }
            self.state.params[p.index] = p.value;
            self.state.param_meta[p.index] = state::ParamMeta {
                min: p.min,
                max: p.max,
                step: p.step,
                playing: p.playing,
                dir: 1.0,
            };
        }
        self.state.sanitize_params();

        if let Some(view) = preset.view.view2d {
            self.state.view2d = view;
        }
        if let Some(domain) = preset.view.domain {
            self.state.settings.domain = domain;
        }
        if let Some(ortho) = preset.view.ortho {
            self.state.settings.ortho = ortho;
        }
        if let Some(value) = preset.view.slice_z {
            self.state.settings.slice_z = value;
        }
        if let Some(value) = preset.view.slice_w {
            self.state.settings.slice_w = value;
        }
        if let Some(value) = preset.view.slice_q {
            self.state.settings.slice_q = value;
        }
        if let Some(value) = preset.view.slice_r {
            self.state.settings.slice_r = value;
        }
        if let Some(value) = preset.view.shadow {
            self.state.settings.shadow4 = value;
        }
        if let Some(angles) = preset.view.rotation4_deg {
            self.state.settings.rot_xw = angles[0].to_radians();
            self.state.settings.rot_yw = angles[1].to_radians();
            self.state.settings.rot_zw = angles[2].to_radians();
        }
        if let Some(axes) = preset.view.axes3 {
            self.state.settings.axes3 = axes;
        }
        self.state.mode = preset.mode;
        if self.state.title.trim().is_empty() || self.state.title == "Untitled Graph" {
            self.state.title = preset.title.to_string();
        }
        self.editing_expr = None;
        self.applied_definitions = [None; 8];

        let options = self.state.gpu_options();
        if let Some(graph) = self.graph.as_mut() {
            graph.set_options(options);
            if preset.mode.is_3d() {
                match (preset.view.yaw, preset.view.pitch) {
                    (Some(yaw), Some(pitch)) => graph.set_view(yaw, pitch, 0.0),
                    _ => graph.reset_view(),
                }
                graph.reset_clock();
            }
        }

        self.rebuild_scene();
        self.apply_points();
        self.status = if insert {
            format!("Added preset: {}", preset.title)
        } else {
            format!("Opened preset: {} (Ctrl+Z restores the previous items)", preset.title)
        };
        self.save_at = Some(Instant::now());
    }

    fn set_mode(&mut self, mode: Mode) {
        if self.state.mode == mode {
            return;
        }
        self.state.mode = mode;
        if mode.is_3d() {
            if let Some(graph) = self.graph.as_mut() {
                graph.reset_clock();
            }
        }
        self.input.drag = None;
        self.save_at = Some(Instant::now());
    }

    fn update_lod(&mut self, work_ms: f32, gpu_ms: f32) {
        if work_ms > 0.0 && work_ms < 200.0 {
            self.work_ema = if self.work_ema == 0.0 {
                work_ms
            } else {
                self.work_ema * 0.94 + work_ms * 0.06
            };
        }
        if self.lod_fixed {
            return;
        }
        if !self.state.settings.adaptive || self.state.settings.lock_resolution {
            if self.lod_scale != 1.0 {
                self.lod_scale = 1.0;
                if let Some(graph) = self.graph.as_mut() {
                    graph.set_target_scale(1.0);
                }
            }
            return;
        }
        // Prefer the graph's own GPU pass time. Compositor/screen-recording
        // overhead (e.g. OBS capture) should not lower the graph quality.
        let load = if gpu_ms > 0.0 { gpu_ms } else { self.work_ema };
        if !self.state.settings.adaptive {
            if self.lod_scale != 1.0 {
                self.lod_scale = 1.0;
                if let Some(graph) = self.graph.as_mut() {
                    graph.set_target_scale(1.0);
                }
            }
            return;
        }
        self.lod_frames += 1;
        let mut changed = false;
        // Converge quickly from a cold start: if the first measured frame is
        // far over budget, jump to the resolution that should fit.
        if self.lod_frames <= 4 && gpu_ms > 20.0 && self.lod_scale > 0.5 {
            self.lod_scale = ((10.0 / gpu_ms).sqrt()).clamp(0.5, 1.0);
            if let Some(graph) = self.graph.as_mut() {
                graph.set_target_scale(self.lod_scale);
            }
            log::debug!("adaptive resolution (initial) -> {:.2}", self.lod_scale);
            return;
        }
        if load > 24.0 && self.lod_scale > 0.5 && self.lod_frames % 30 == 0 {
            self.lod_scale = (self.lod_scale * 0.7).max(0.5);
            changed = true;
        } else if load > 12.0 && self.lod_scale > 0.5 && self.lod_frames % 45 == 0 {
            self.lod_scale = (self.lod_scale * 0.85).max(0.5);
            changed = true;
        } else if load < 6.0 && self.lod_scale < 1.0 && self.lod_frames % 90 == 0 {
            self.lod_scale = (self.lod_scale * 1.05).min(1.0);
            changed = true;
        }
        if changed {
            if let Some(graph) = self.graph.as_mut() {
                graph.set_target_scale(self.lod_scale);
            }
            log::debug!("adaptive resolution -> {:.2}", self.lod_scale);
        }
    }

    fn record_bench(&mut self, frame_ms: f32) {
        let Some(bench) = self.bench.as_mut() else {
            return;
        };
        if frame_ms > 0.0 && frame_ms < 1000.0 {
            bench.samples.push(frame_ms);
        }
        if bench.samples.len() < bench.target {
            return;
        }
        let mut sorted = bench.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |p: f32| {
            let idx = ((sorted.len() - 1) as f32 * p).round() as usize;
            sorted[idx.min(sorted.len() - 1)]
        };
        let mean: f32 = sorted.iter().sum::<f32>() / sorted.len() as f32;
        let (gs, gm) = self
            .graph
            .as_ref()
            .map(|g| g.gpu_timings())
            .unwrap_or((None, None));
        self.bench_summary = format!(
            "p50 {:.2} ms · p95 {:.2} · p99 {:.2} · {:.1} fps | CPU work {:.2} ms | GPU scene {} / mesh {}",
            pct(0.50),
            pct(0.95),
            pct(0.99),
            1000.0 / mean.max(0.001),
            self.work_ema,
            gs.map(|v| format!("{v:.2} ms")).unwrap_or_else(|| "—".into()),
            gm.map(|v| format!("{v:.2} ms")).unwrap_or_else(|| "—".into()),
        );
        self.diag.bench = self.bench_summary.clone();
        self.bench = None;
        self.diag.bench_running = false;
        if self.bench_exit {
            log::info!("BENCHMARK {}", self.bench_summary);
            std::process::exit(0);
        }
    }

    fn apply_points(&mut self) {
        let points = self.state.collect_points();
        if let Some(graph) = self.graph.as_mut() {
            graph.set_points(points);
        }
        self.save_at = Some(Instant::now());
    }

    fn animate_params(&mut self, now: Instant) {
        if now.duration_since(self.anim_last) < Duration::from_millis(80) {
            return;
        }
        self.anim_last = now;
        if self.state.advance_playing_params() {
            self.apply_params();
        }
        if self.state.settings.slice_w_playing {
            let limit = self.state.settings.domain.max(1.0);
            let dir = if self.state.settings.slice_w_dir < 0.0 {
                -1.0
            } else {
                1.0
            };
            let mut w = self.state.settings.slice_w + dir * 0.04;
            if w > limit {
                w = limit;
                self.state.settings.slice_w_dir = -1.0;
            } else if w < -limit {
                w = -limit;
                self.state.settings.slice_w_dir = 1.0;
            }
            self.state.settings.slice_w = w;
            let options = self.state.gpu_options();
            if let Some(graph) = self.graph.as_mut() {
                graph.set_options(options);
            }
        }
        if self.state.settings.rot_playing {
            self.state.settings.rot_xw =
                (self.state.settings.rot_xw + 0.004).rem_euclid(std::f32::consts::TAU);
            self.state.settings.rot_yw =
                (self.state.settings.rot_yw + 0.012).rem_euclid(std::f32::consts::TAU);
            let options = self.state.gpu_options();
            if let Some(graph) = self.graph.as_mut() {
                graph.set_options(options);
            }
        }
    }

    fn undo(&mut self) {
        let Some(prev) = self.undo_stack.pop() else { return };
        let cur = serde_json::to_string(&self.state.items).unwrap_or_default();
        self.redo_stack.push(cur);
        match serde_json::from_str::<Vec<state::Item>>(&prev) {
            Ok(items) => {
                self.state.adopt_items(items);
                self.last_items = prev;
                self.rebuild_scene();
                self.apply_points();
                self.status = "Undo".into();
            }
            Err(err) => self.status = format!("Undo failed: {err}"),
        }
    }

    fn redo(&mut self) {
        let Some(next) = self.redo_stack.pop() else { return };
        let cur = serde_json::to_string(&self.state.items).unwrap_or_default();
        self.undo_stack.push(cur);
        match serde_json::from_str::<Vec<state::Item>>(&next) {
            Ok(items) => {
                self.state.adopt_items(items);
                self.last_items = next;
                self.rebuild_scene();
                self.apply_points();
                self.status = "Redo".into();
            }
            Err(err) => self.status = format!("Redo failed: {err}"),
        }
    }

    fn flush_pending(&mut self) {
        let now = Instant::now();
        if let Some(t) = self.scene_dirty_at {
            if now.duration_since(t) >= Duration::from_millis(220) {
                self.scene_dirty_at = None;
                self.rebuild_scene();
            }
        }
        if let Some(t) = self.save_at {
            if now.duration_since(t) >= Duration::from_millis(600) {
                self.save_at = None;
                state::save_state(&self.state);
            }
        }
    }

    fn sync_texture(&mut self) {
        let Some(dims) = self.graph.as_ref().and_then(|g| g.target_dims()) else {
            return;
        };
        let generation = self
            .graph
            .as_ref()
            .map(|g| g.target_generation())
            .unwrap_or(0);
        if self.graph_tex.is_some() && dims == self.graph_tex_dims && generation == self.graph_tex_gen
        {
            return;
        }
        let Some(Gpu { device, .. }) = self.gpu.as_ref() else {
            return;
        };
        if let (Some(renderer), Some(old)) = (self.egui_renderer.as_mut(), self.graph_tex.take()) {
            renderer.free_texture(&old);
        }
        let Some(view) = self.graph.as_ref().and_then(|g| g.target_view()) else {
            return;
        };
        if let Some(renderer) = self.egui_renderer.as_mut() {
            self.graph_tex = Some(renderer.register_native_texture(
                device,
                view,
                wgpu::FilterMode::Linear,
            ));
            self.graph_tex_dims = dims;
            self.graph_tex_gen = generation;
        }
    }

    fn draw(&mut self) {
        let Some(_window) = self.window.clone() else {
            return;
        };
        self.redraws += 1;
        // Pace compositor-driven redraws (Mailbox can deliver them faster than
        // the display). Sleeping keeps the loop at the refresh rate without
        // skipping the commit, which would spin Wayland's event loop.
        let since_present = Instant::now().duration_since(self.last_present);
        if since_present + Duration::from_millis(1) < self.frame_period {
            std::thread::sleep(self.frame_period - since_present - Duration::from_millis(1));
        }
        // Measure only the actual work, not the pacing sleep.
        let work_start = Instant::now();
        // Rebuilds must run before the renderer is taken out of the app, since
        // `rebuild_scene` needs `self.graph`.
        self.flush_pending();
        let (surface_w, surface_h) = match self.gpu.as_ref() {
            Some(gpu) => (gpu.config.width, gpu.config.height),
            None => return,
        };
        let Some(mut graph) = self.graph.take() else {
            return;
        };

        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 0.0 && dt < 0.5 {
            self.frame_ms = if self.frame_ms == 0.0 {
                dt * 1000.0
            } else {
                self.frame_ms * 0.9 + dt * 1000.0 * 0.1
            };
        }
        if dt > 0.05 {
            log::debug!(
                "long frame {:.1} ms (frame {}, lod {:.2})",
                dt * 1000.0,
                self.frames,
                self.lod_scale
            );
        }
        self.diag.frame_ms = self.frame_ms;
        self.diag.fps = if self.frame_ms > 0.0 {
            1000.0 / self.frame_ms
        } else {
            0.0
        };
        self.diag.surface = format!("{surface_w}×{surface_h}");
        self.diag.status = self.status.clone();
        self.diag.idle = match self.idle.phase {
            IdlePhase::Active => "active".into(),
            IdlePhase::Damping => "idle: damping".into(),
            IdlePhase::LowFps => {
                format!("idle: {:.0} fps", 1.0 / self.idle_frame_period.as_secs_f64())
            }
        };
        self.egui_ppp = self.egui_ctx.pixels_per_point().max(0.5);
        self.fps_log_timer += dt;
        if self.fps_log_timer >= 2.0 {
            self.fps_log_timer = 0.0;
            log::debug!(
                "frame {:.2} ms ({:.1} fps) redraws={} presents={}",
                self.frame_ms,
                self.diag.fps,
                self.redraws,
                self.presents
            );
            self.redraws = 0;
            self.presents = 0;
        }
        self.animate_params(now);
        self.simulation.advance(dt as f64);
        let graph_active = !self.simulation.open;
        // At the idle cadence a static scene does not need another offscreen
        // pass at all: reuse the last texture until focus or input returns.
        let idle_static = self.idle.phase == IdlePhase::LowFps
            && !self.scene_uses_time
            && !self.state.settings.rot_playing
            && !self.state.settings.slice_w_playing
            && !self.state.any_param_playing();

        if graph_active && self.state.mode.is_3d() {
            let w = (self.graph_rect.width() * self.egui_ppp).round().max(1.0) as u32;
            let h = (self.graph_rect.height() * self.egui_ppp).round().max(1.0) as u32;
            graph.resize(w, h);
        }

        self.frames += 1;
        if self.screenshot.is_some() && self.frames == 3 {
            self.export_pending = true;
            self.status = "Capturing…".into();
        }
        if self.bench_on_start && self.frames == 3 {
            self.bench_on_start = false;
            self.bench = Some(Bench {
                samples: Vec::new(),
                target: 150,
            });
            self.diag.bench_running = true;
        }
        if graph_active && self.state.mode.is_3d() && !idle_static {
            if let Err(err) = graph.render(now.duration_since(self.start).as_secs_f32()) {
                self.status = format!("render: {err}");
            }
        }
        self.graph = Some(graph);
        self.diag.target = if self.state.mode.is_3d() {
            self.graph
                .as_ref()
                .and_then(|g| g.target_dims())
                .map(|(w, h)| format!("{w}×{h}"))
                .unwrap_or_else(|| "—".into())
        } else {
            "2D".into()
        };
        if graph_active && self.state.mode.is_3d() {
            self.sync_texture();
        }
        self.present(now);
        let mut gpu_ms = 0.0f32;
        if let Some(graph) = self.graph.as_ref() {
            graph.poll_gpu();
            let (scene_ms, mesh_ms) = graph.gpu_timings();
            gpu_ms = scene_ms.unwrap_or(0.0) + mesh_ms.unwrap_or(0.0);
            self.diag.gpu_scene = scene_ms;
            self.diag.gpu_mesh = mesh_ms;
            self.diag.has_timestamps = graph.has_timestamps();
        }
        // Adaptive resolution only makes sense while the scene is live; at the
        // reduced idle cadence it would churn the target size for no benefit.
        if self.idle.phase != IdlePhase::LowFps {
            self.update_lod(work_start.elapsed().as_secs_f32() * 1000.0, gpu_ms);
        }
        self.record_bench(dt * 1000.0);
    }

    fn present(&mut self, now: Instant) {
        let Some(window) = self.window.clone() else {
            return;
        };
        let raw_input = {
            let Some(egui_state) = self.egui_state.as_mut() else {
                return;
            };
            egui_state.take_egui_input(&window)
        };
        let ctx = self.egui_ctx.clone();
        let mut actions = UiActions {
            texture: self.graph_tex,
            ..Default::default()
        };
        if let Some(graph) = self.graph.as_ref() {
            let (uw, uh) = graph.target_uv();
            actions.texture_uv = egui::Rect::from_min_max(
                egui::pos2(0.0, 0.0),
                egui::pos2(uw, uh),
            );
        }
        let output = {
            let graph = self.graph.as_ref().unwrap();
            ctx.run_ui(raw_input, |ui| {
                ui::build(
                    ui,
                    &mut self.state,
                    &mut self.simulation,
                    graph,
                    &self.errors,
                    &self.diag,
                    &mut actions,
                    &mut self.show_settings,
                    &mut self.show_diag,
                    &mut self.show_help,
                    &mut self.show_guide,
                    &mut self.show_keypad,
                    &mut self.show_about,
                    &mut self.preset_library,
                    &mut self.editing_expr,
                    &mut self.settings_tab,
                    &mut self.inference,
                    !self.undo_stack.is_empty(),
                    !self.redo_stack.is_empty(),
                );
            })
        };
        if let Some(egui_state) = self.egui_state.as_mut() {
            egui_state.handle_platform_output(&window, output.platform_output);
        }
        // egui points -> surface pixels must use the pass's effective scale.
        self.egui_ppp = output.pixels_per_point.max(0.5);

        if actions.graph_rect.width() > 1.0 && actions.graph_rect.height() > 1.0 {
            self.graph_rect = actions.graph_rect;
        }
        if let Some(mode) = actions.set_mode {
            self.set_mode(mode);
        }
        if let Some(id) = actions.preset_open {
            self.apply_preset(id, false);
        } else if let Some(id) = actions.preset_insert {
            self.apply_preset(id, true);
        }
        if actions.scene_now {
            self.rebuild_scene();
        } else if actions.scene_dirty {
            self.scene_dirty_at = Some(now);
        }
        if actions.colors_changed {
            self.apply_colors();
        }
        if actions.alpha_changed {
            if self.has_extras {
                self.rebuild_scene();
            } else {
                self.apply_alphas();
            }
        }
        if actions.points_dirty {
            self.apply_points();
        }
        if actions.options_dirty {
            self.apply_options();
            self.save_at = Some(now);
        }
        if actions.slice_dirty {
            let options = self.state.gpu_options();
            if let Some(graph) = self.graph.as_mut() {
                graph.set_options(options);
            }
            self.save_at = Some(now);
        }
        if actions.params_dirty {
            self.apply_params();
        }
        if actions.reset_view {
            match self.state.mode {
                Mode::Three | Mode::N => {
                    if let Some(graph) = self.graph.as_mut() {
                        graph.reset_view();
                    }
                }
                Mode::Two => {
                    self.state.view2d = state::View2D::default();
                }
            }
        }
        if actions.export_png {
            self.export_pending = true;
            self.status = "Capturing…".into();
        }
        if actions.export_json {
            self.export_json();
        }
        if actions.import_json {
            self.import_json();
        }
        if actions.run_benchmark {
            self.bench = Some(Bench {
                samples: Vec::new(),
                target: 150,
            });
            self.bench_summary.clear();
            self.diag.bench = "Running…".into();
            self.diag.bench_running = true;
        }
        if actions.undo {
            self.undo();
        }
        if actions.redo {
            self.redo();
        }
        if actions.save {
            state::save_state(&self.state);
        }
        if actions.quit {
            state::save_state(&self.state);
            std::process::exit(0);
        }
        if self.state.mode.is_3d() && self.state.settings.domain > 0.0 {
            if let Some(graph) = self.graph.as_ref() {
                self.state.settings.domain = graph.domain();
            }
        }
        if self.state.mode.is_2d() && self.state.view2d != self.last_view2d {
            self.last_view2d = self.state.view2d;
            self.save_at = Some(now);
        }
        if window.title() != self.state.title {
            window.set_title(&format!("{} — Modes", self.state.title));
        }
        let cur_items = serde_json::to_string(&self.state.items).unwrap_or_default();
        if !self.last_items.is_empty() && cur_items != self.last_items {
            let prev = std::mem::replace(&mut self.last_items, cur_items);
            self.undo_stack.push(prev);
            if self.undo_stack.len() > 100 {
                self.undo_stack.remove(0);
            }
            self.redo_stack.clear();
            self.save_at = Some(now);
        } else if self.last_items.is_empty() {
            self.last_items = cur_items;
        }

        let jobs = ctx.tessellate(output.shapes, output.pixels_per_point);
        let (device, queue) = match self.gpu.as_ref() {
            Some(gpu) => (gpu.device.clone(), gpu.queue.clone()),
            None => return,
        };
        let (surf_w, surf_h) = match self.gpu.as_ref() {
            Some(gpu) => (gpu.config.width, gpu.config.height),
            None => return,
        };
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [surf_w, surf_h],
            pixels_per_point: output.pixels_per_point,
        };

        let Some(renderer) = self.egui_renderer.as_mut() else {
            return;
        };
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas {
                renderer.update_texture(&device, &queue, *id, delta);
            }
        }
        for id in &output.textures_delta.free {
            renderer.free_texture(id);
        }

        let frame = match self
            .gpu
            .as_ref()
            .expect("gpu checked above")
            .surface
            .get_current_texture()
        {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                if let Some(gpu) = self.gpu.as_ref() {
                    gpu.surface.configure(&gpu.device, &gpu.config);
                }
                return;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                log::error!("surface validation error");
                return;
            }
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("egui"),
        });
        let cmds = renderer.update_buffers(&device, &queue, &mut encoder, &jobs, &screen);
        queue.submit(cmds);
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.985,
                                g: 0.988,
                                b: 0.99,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            renderer.render(&mut pass, &jobs, &screen);
        }

        let mut capture = None;
        if self.export_pending {
            let bpr = ((surf_w * 4 + 255) / 256) * 256;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("screenshot"),
                size: (bpr as u64) * (surf_h as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                frame.texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(surf_h),
                    },
                },
                wgpu::Extent3d {
                    width: surf_w,
                    height: surf_h,
                    depth_or_array_layers: 1,
                },
            );
            capture = Some((buffer, bpr));
        }

        queue.submit([encoder.finish()]);

        if let Some((buffer, bpr)) = capture {
            self.export_pending = false;
            self.finish_export(&device, buffer, bpr, surf_w, surf_h);
        }

        queue.present(frame);
        self.presents += 1;
        self.last_present = Instant::now();
    }

    fn finish_export(
        &mut self,
        device: &wgpu::Device,
        buffer: wgpu::Buffer,
        bpr: u32,
        width: u32,
        height: u32,
    ) {
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if rx.recv_timeout(Duration::from_secs(5)).is_err() {
            self.status = "Export failed: GPU readback timed out".into();
            return;
        }
        let Ok(data) = slice.get_mapped_range() else {
            self.status = "Export failed: readback".into();
            return;
        };

        let ppp = self.egui_ppp;
        let r = self.graph_rect;
        log::debug!(
            "export crop: rect {:?} ppp {:.2} surface {}x{}",
            r,
            ppp,
            width,
            height
        );
        let x0 = (r.left() * ppp).round().clamp(0.0, width as f32) as u32;
        let y0 = (r.top() * ppp).round().clamp(0.0, height as f32) as u32;
        let x1 = (r.right() * ppp).round().clamp(0.0, width as f32) as u32;
        let y1 = (r.bottom() * ppp).round().clamp(0.0, height as f32) as u32;
        let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
        if cw == 0 || ch == 0 {
            drop(data);
            buffer.unmap();
            self.status = "Export failed: empty region".into();
            return;
        }

        let bgra = matches!(
            self.gpu.as_ref().map(|g| g.config.format),
            Some(wgpu::TextureFormat::Bgra8Unorm) | Some(wgpu::TextureFormat::Bgra8UnormSrgb)
        );
        let mut rgba = Vec::with_capacity((cw * ch * 4) as usize);
        for row in 0..ch {
            let src_row = (row + y0) as usize;
            for col in 0..cw {
                let o = src_row * bpr as usize + ((col + x0) as usize) * 4;
                if bgra {
                    rgba.extend_from_slice(&[data[o + 2], data[o + 1], data[o], 255]);
                } else {
                    rgba.extend_from_slice(&[data[o], data[o + 1], data[o + 2], 255]);
                }
            }
        }
        drop(data);
        buffer.unmap();

        let dir = state::captures_dir();
        if let Err(err) = std::fs::create_dir_all(&dir) {
            self.status = format!("Export failed: {err}");
            return;
        }
        let explicit = self.screenshot.clone();
        let path = match &explicit {
            Some(p) => {
                if let Some(parent) = p.parent() {
                    if let Err(err) = std::fs::create_dir_all(parent) {
                        self.status = format!("Export failed: {err}");
                        return;
                    }
                }
                p.clone()
            }
            None => dir.join(format!("modes-{}.png", utc_stamp())),
        };
        let file = match std::fs::File::create(&path) {
            Ok(f) => f,
            Err(err) => {
                self.status = format!("Export failed: {err}");
                return;
            }
        };
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), cw, ch);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        match encoder.write_header() {
            Ok(mut writer) => match writer.write_image_data(&rgba) {
                Ok(()) => match writer.finish() {
                    Ok(()) => {
                        self.status = format!("Saved {cw}×{ch} → {}", path.display());
                        log::info!("screenshot saved to {}", path.display());
                        if explicit.is_some() {
                            std::process::exit(0);
                        }
                    }
                    Err(err) => self.status = format!("Export failed: {err}"),
                },
                Err(err) => self.status = format!("Export failed: {err}"),
            },
            Err(err) => self.status = format!("Export failed: {err}"),
        }
    }

    fn request_export(&mut self) {
        self.export_pending = true;
        self.status = "Capturing…".into();
    }

    fn export_json(&mut self) {
        let path = pick_save_path("modes-graph.json").unwrap_or_else(|| {
            let dir = state::data_dir().join("exports");
            let _ = std::fs::create_dir_all(&dir);
            dir.join(format!("modes-{}.json", utc_stamp()))
        });
        match serde_json::to_string_pretty(&self.state) {
            Ok(text) => match std::fs::write(&path, text) {
                Ok(()) => {
                    self.status = format!("Saved JSON → {}", path.display());
                    log::info!("state exported to {}", path.display());
                }
                Err(err) => self.status = format!("Export failed: {err}"),
            },
            Err(err) => self.status = format!("Export failed: {err}"),
        }
    }

    fn import_json(&mut self) {
        let Some(path) = pick_open_path() else {
            return;
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(err) => {
                self.status = format!("Import failed: {err}");
                return;
            }
        };
        match state::parse_state(&text) {
            Some(s) => {
                self.state.title = s.title;
                self.state.settings = s.settings;
                self.state.params = s.params;
                self.state.param_meta = s.param_meta;
                self.state.mode = s.mode;
                self.state.view2d = s.view2d;
                self.state.adopt_items(s.items);
                self.editing_expr = None;
                self.applied_definitions = [None; 8];
                self.apply_options();
                self.apply_points();
                self.last_items =
                    serde_json::to_string(&self.state.items).unwrap_or_default();
                self.status = format!("Imported {}", path.display());
            }
            None => self.status = "Import failed: not a Modes JSON file".into(),
        }
    }

    fn pointer_over_floating(&self, pos: PhysicalPosition<f64>) -> bool {
        let ppp = self.egui_ppp.max(0.5) as f64;
        let p = egui::pos2((pos.x / ppp) as f32, (pos.y / ppp) as f32);
        self.egui_ctx
            .layer_id_at(p)
            .map(|layer| layer.order != egui::Order::Background)
            .unwrap_or(false)
    }

    fn pointer_over_floating_px(&self) -> bool {
        match self.input.cursor {
            Some(p) => self.pointer_over_floating(p),
            None => false,
        }
    }

    fn graph_contains(&self, pos: PhysicalPosition<f64>) -> bool {
        let ppp = self.egui_ppp.max(0.5) as f64;
        let p = egui::pos2((pos.x / ppp) as f32, (pos.y / ppp) as f32);
        self.graph_rect.contains(p)
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        if let Err(err) = self.init(event_loop) {
            log::error!("startup failed: {err}");
            eprintln!("modes: {err}");
            // A desktop launch usually has no terminal. Offer a native error
            // dialog when the desktop provides one.
            let _ = std::process::Command::new("zenity")
                .args([
                    "--error",
                    "--title=Modes",
                    "--text",
                    &format!("Modes could not start.\n\n{err}"),
                ])
                .status();
            event_loop.exit();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let (Some(window), Some(egui_state)) = (self.window.clone(), self.egui_state.as_mut())
        else {
            return;
        };
        let response = egui_state.on_window_event(&window, &event);
        if response.repaint {
            window.request_redraw();
        }

        // Any real input or focus change restarts the idle countdown and
        // restores the active cadence immediately.
        if !matches!(&event, WindowEvent::RedrawRequested) {
            self.note_activity(&window);
        }

        match event {
            WindowEvent::CloseRequested => {
                state::save_state(&self.state);
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    let (w, h): (u32, u32) = (size.width.max(1), size.height.max(1));
                    gpu.config.width = w;
                    gpu.config.height = h;
                    gpu.surface.configure(&gpu.device, &gpu.config);
                }
            }
            WindowEvent::Focused(focused) => {
                log::debug!("window focused={focused}");
                self.window_focused = focused;
                if !focused {
                    self.end_drag();
                }
            }
            WindowEvent::Occluded(occluded) => {
                log::debug!("window occluded={occluded}");
            }
            WindowEvent::CursorLeft { .. } => {
                self.end_drag();
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(drag) = self.input.drag {
                    if let Some(last) = self.input.cursor {
                        let ppp = self.egui_ppp.max(0.5) as f64;
                        let dx = ((position.x - last.x) / ppp) as f32;
                        let dy = ((position.y - last.y) / ppp) as f32;
                        let t = self.start.elapsed().as_secs_f32();
                        if let Some(graph) = self.graph.as_mut() {
                            match drag {
                                Drag::Orbit => graph.orbit(dx, dy, t),
                                Drag::Pan => graph.pan(dx, dy),
                            }
                        }
                    }
                }
                self.input.cursor = Some(position);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let inside = self
                    .input
                    .cursor
                    .map(|p| self.graph_contains(p))
                    .unwrap_or(false);
                let is_3d = self.state.mode.is_3d();
                let over_floating = self
                    .input
                    .cursor
                    .map(|p| self.pointer_over_floating(p))
                    .unwrap_or(false);
                match (state, button) {
                    (ElementState::Pressed, MouseButton::Left) => {
                        log::debug!(
                            "left press: inside={inside} floating={over_floating} mode3d={is_3d}"
                        );
                        if inside && !over_floating && is_3d {
                            let ppp = self.egui_ppp.max(0.5) as f64;
                            let pos = self
                                .input
                                .cursor
                                .map(|p| egui::pos2((p.x / ppp) as f32, (p.y / ppp) as f32))
                                .unwrap_or(self.graph_rect.center());
                            let now = Instant::now();
                            let is_double = self
                                .last_click
                                .map(|(t, p)| {
                                    now.duration_since(t) < Duration::from_millis(320)
                                        && p.distance(pos) < 8.0
                                })
                                .unwrap_or(false);
                            if is_double {
                                if let Some(graph) = self.graph.as_mut() {
                                    graph.reset_view();
                                }
                                self.last_click = None;
                            } else {
                                self.last_click = Some((now, pos));
                                // Clicking the graph must release keyboard focus
                                // held by a text field, otherwise subsequent
                                // drags feel dead.
                                self.egui_ctx.memory_mut(|m| m.stop_text_input());
                                if self.modifiers.shift_key() {
                                    self.input.drag = Some(Drag::Pan);
                                } else {
                                    if let Some(graph) = self.graph.as_mut() {
                                        graph.begin_orbit();
                                    }
                                    self.input.drag = Some(Drag::Orbit);
                                    log::debug!("orbit started");
                                }
                                self.input.press = Some(pos);
                            }
                        }
                    }
                    (ElementState::Released, MouseButton::Left) => {
                        self.end_drag();
                    }
                    (ElementState::Pressed, MouseButton::Middle) => {
                        if inside && !over_floating && is_3d {
                            self.input.drag = Some(Drag::Pan);
                        }
                    }
                    (ElementState::Released, MouseButton::Middle) => {
                        self.input.drag = None;
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let inside = self
                    .input
                    .cursor
                    .map(|p| self.graph_contains(p))
                    .unwrap_or(false);
                if inside && !self.pointer_over_floating_px() && self.state.mode.is_3d() {
                    let dy = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y * 100.0,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32,
                    };
                    if let Some(graph) = self.graph.as_mut() {
                        let domain = graph.zoom(dy);
                        self.state.settings.domain = domain;
                        self.save_at = Some(Instant::now());
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed
                    && !self.egui_ctx.egui_wants_keyboard_input()
                {
                    let ctrl = self.modifiers.control_key();
                    if ctrl && event.logical_key == Key::Character("s".into()) {
                        state::save_state(&self.state);
                        self.status = "Saved".into();
                    } else if ctrl && event.logical_key == Key::Character("e".into()) {
                        self.request_export();
                    } else if ctrl && event.logical_key == Key::Character("z".into()) {
                        if self.modifiers.shift_key() {
                            self.redo();
                        } else {
                            self.undo();
                        }
                    } else if ctrl && event.logical_key == Key::Character("y".into()) {
                        self.redo();
                    } else if event.logical_key == Key::Named(NamedKey::F5) {
                        self.rebuild_scene();
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.draw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.update_idle();
        if let Some(window) = self.window.as_ref() {
            let now = Instant::now();
            if now >= self.next_frame {
                // Advance the schedule before requesting the redraw: Wayland may
                // deliver RedrawRequested later, and re-requesting while the
                // deadline is in the past would spin the event loop.
                self.next_frame = now + self.frame_period;
                window.request_redraw();
            } else {
                event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
            }
        }
    }
}

impl App {
    /// Restart the idle countdown and return to the full refresh cadence.
    fn note_activity(&mut self, window: &Window) {
        self.idle.note_activity(Instant::now());
        self.frame_period = self.active_frame_period;
        if let Some(graph) = self.graph.as_mut() {
            graph.set_idle_damping(false);
        }
        self.next_frame = Instant::now();
        window.request_redraw();
    }

    /// Whether the current workspace and state permit the idle cadence.
    fn idle_throttling_allowed(&self) -> bool {
        if self.bench.is_some()
            || self.bench_on_start
            || self.screenshot.is_some()
            || self.export_pending
            || self.simulation.open
            || self.input.drag.is_some()
        {
            return false;
        }
        self.scene_dirty_at.is_none() && self.save_at.is_none()
    }

    /// Enter or leave the slow idle cadence, damping camera inertia first so
    /// the scene comes to rest before the frame rate drops.
    fn update_idle(&mut self) {
        let now = Instant::now();
        let allowed = self.idle_throttling_allowed();
        let spinning = self
            .graph
            .as_ref()
            .map(|graph| graph.spin_speed() > 0.01)
            .unwrap_or(false);
        let before = self.idle.phase;
        let phase = self.idle.update(now, self.window_focused, allowed, spinning);
        match phase {
            IdlePhase::Active => {
                self.frame_period = self.active_frame_period;
                if let Some(graph) = self.graph.as_mut() {
                    graph.set_idle_damping(false);
                }
            }
            IdlePhase::Damping => {
                self.frame_period = self.active_frame_period;
                if let Some(graph) = self.graph.as_mut() {
                    graph.set_idle_damping(true);
                }
            }
            IdlePhase::LowFps => {
                self.frame_period = idle_cadence(self.idle_frame_period, self.active_frame_period);
                if let Some(graph) = self.graph.as_mut() {
                    graph.set_idle_damping(true);
                }
            }
        }
        if before != IdlePhase::Active && phase == IdlePhase::Active {
            self.next_frame = now;
        }
        if before != phase {
            log::debug!(
                "idle {:?} -> {:?} ({:.1} fps)",
                before,
                phase,
                1.0 / self.frame_period.as_secs_f64()
            );
        }
    }

    fn end_drag(&mut self) {
        if self.input.drag == Some(Drag::Orbit) {
            let t = self.start.elapsed().as_secs_f32();
            if let Some(graph) = self.graph.as_mut() {
                graph.end_orbit(t);
                log::debug!("orbit end: {}", graph.view_info());
            }
        }
        self.input.drag = None;
        self.input.press = None;
    }
}

fn main() {
    if std::env::args().any(|a| a == "--version" || a == "-V") {
        println!("modes {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if std::env::args().any(|a| a == "--help" || a == "-h") {
        println!(
            "modes — offline 2D/3D/ND graphing calculator\n\n             Usage: modes [options]\n\n             Options:\n               --version, -V       print version and exit\n               --benchmark         run the 150-frame benchmark and exit\n               --preset ID         open a bundled preset by id\n               --domain D          override the 3D/ND cube domain\n               --view2d A,B,C,D    override the 2D view (xmin,xmax,ymin,ymax)\n               --rot4 A,B,C        set 4D rotation (xw,yw,zw degrees)\n               --shadow            render ND implicit expressions as full projections\n               --axes3 A,B,C       choose visible axes for N-D parametric surfaces\n               --slice-z N         set the 2D z slice\n               --slice-w N         set the ND w slice\n               --slice-q N         set the q slice\n               --slice-r N         set the r slice\n               --screenshot PATH   export the graph area and exit\n               --simulation        open the simulation workbench\n               --sim-model ID      open the workbench with a model\n               --sim-run           open the workbench and start the model\n               --sim-preset NAME   open a featured simulation experiment\n               --sim-3d            use the 3D workbench canvas\n\n             Environment:\n               MODES_BACKEND=x11   force XWayland\n               MODES_PRESENT_MODE  mailbox | immediate | fifo | fifo-relaxed\n               MODES_GPU=NAME      choose a Vulkan adapter by name fragment\n               MODES_ALLOW_SOFTWARE=1  allow software adapters (diagnostics only)\n               MODES_FIXED_SCALE   pin the graph render scale\n               MODES_NO_TS=1       disable GPU timestamp queries\n               MODES_IDLE_DELAY_MS unfocused idle delay in ms (default 60000)\n               MODES_IDLE_FPS      idle frame rate (default 5)"
        );
        return;
    }
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    // Default to Wayland when the session provides it (native compositor
    // path); MODES_BACKEND=x11 forces XWayland for diagnostics.
    let backend = std::env::var("MODES_BACKEND")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let event_loop = if backend == "x11" {
        match EventLoop::builder().with_x11().build() {
            Ok(event_loop) => event_loop,
            Err(err) => {
                log::warn!("X11 backend unavailable ({err}); using the default backend");
                EventLoop::new().expect("event loop")
            }
        }
    } else if backend == "wayland" || std::env::var_os("WAYLAND_DISPLAY").is_some() {
        match EventLoop::builder().with_wayland().build() {
            Ok(event_loop) => event_loop,
            Err(err) => {
                log::warn!("Wayland backend unavailable ({err}); trying X11");
                EventLoop::builder()
                    .with_x11()
                    .build()
                    .expect("event loop")
            }
        }
    } else {
        EventLoop::new().expect("event loop")
    };
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App::default();
    if std::env::args().any(|a| a == "--benchmark") {
        app.bench_on_start = true;
        app.bench_exit = true;
    }
    if let Some(i) = std::env::args().position(|a| a == "--preset") {
        match std::env::args().nth(i + 1) {
            Some(id) => app.apply_preset(&id, false),
            None => {
                eprintln!("modes: --preset requires a preset id");
                std::process::exit(2);
            }
        }
    }
    if let Some(i) = std::env::args().position(|a| a == "--domain") {
        let Some(raw) = std::env::args().nth(i + 1) else {
            eprintln!("modes: --domain requires a positive number");
            std::process::exit(2);
        };
        match raw.trim().parse::<f32>() {
            Ok(domain) if domain > 0.0 => app.state.settings.domain = domain,
            _ => {
                eprintln!("modes: invalid --domain value: {raw}");
                std::process::exit(2);
            }
        }
    }
    if let Some(i) = std::env::args().position(|a| a == "--view2d") {
        let Some(raw) = std::env::args().nth(i + 1) else {
            eprintln!("modes: --view2d requires xmin,xmax,ymin,ymax");
            std::process::exit(2);
        };
        let values: Vec<f32> = raw
            .split(',')
            .filter_map(|part| part.trim().parse::<f32>().ok())
            .collect();
        if values.len() != 4 || values[0] >= values[1] || values[2] >= values[3] {
            eprintln!("modes: invalid --view2d value: {raw}");
            std::process::exit(2);
        }
        app.state.view2d = state::View2D {
            xmin: values[0],
            xmax: values[1],
            ymin: values[2],
            ymax: values[3],
        };
    }
    if let Some(i) = std::env::args().position(|a| a == "--rot4") {
        let Some(raw) = std::env::args().nth(i + 1) else {
            eprintln!("modes: --rot4 requires xw,yw,zw in degrees");
            std::process::exit(2);
        };
        let values: Vec<f32> = raw
            .split(',')
            .filter_map(|part| part.trim().parse::<f32>().ok())
            .collect();
        if values.len() != 3 {
            eprintln!("modes: invalid --rot4 value: {raw}");
            std::process::exit(2);
        }
        app.state.settings.rot_xw = values[0].to_radians();
        app.state.settings.rot_yw = values[1].to_radians();
        app.state.settings.rot_zw = values[2].to_radians();
    }
    if let Some(i) = std::env::args().position(|a| a == "--axes3") {
        let Some(raw) = std::env::args().nth(i + 1) else {
            eprintln!("modes: --axes3 requires a,b,c");
            std::process::exit(2);
        };
        let values: Vec<u8> = raw
            .split(',')
            .filter_map(|part| part.trim().parse::<u8>().ok())
            .collect();
        if values.len() != 3 || values.iter().any(|v| *v as usize >= math::MAX_VARS) {
            eprintln!("modes: invalid --axes3 value: {raw}");
            std::process::exit(2);
        }
        app.state.settings.axes3 = [values[0], values[1], values[2]];
    }
    if std::env::args().any(|a| a == "--shadow") {
        app.state.settings.shadow4 = true;
    }
    if let Some(value) = arg_f32("--slice-z") {
        app.state.settings.slice_z = value;
    }
    if let Some(value) = arg_f32("--slice-w") {
        app.state.settings.slice_w = value;
    }
    if let Some(value) = arg_f32("--slice-q") {
        app.state.settings.slice_q = value;
    }
    if let Some(value) = arg_f32("--slice-r") {
        app.state.settings.slice_r = value;
    }
    if std::env::args().any(|a| a == "--simulation") {
        app.simulation.open = true;
    }
    if let Some(i) = std::env::args().position(|a| a == "--sim-model") {
        if let Some(id) = std::env::args().nth(i + 1) {
            app.simulation.set_model(&id);
            app.simulation.open = true;
        }
    }
    if let Some(i) = std::env::args().position(|a| a == "--sim-preset") {
        if let Some(name) = std::env::args().nth(i + 1) {
            if let Some(preset) = sim::PRESETS.iter().find(|p| p.name.eq_ignore_ascii_case(&name)) {
                app.simulation.apply_preset(preset);
                app.simulation.open = true;
            }
        }
    }
    if std::env::args().any(|a| a == "--sim-3d") {
        app.simulation.view3d = true;
        app.simulation.open = true;
    }
    if std::env::args().any(|a| a == "--sim-run") {
        app.simulation.open = true;
        app.simulation.running = true;
    }
    if let Some(i) = std::env::args().position(|a| a == "--screenshot") {
        let path = std::env::args()
            .nth(i + 1)
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                state::captures_dir().join(format!("modes-{}.png", utc_stamp()))
            });
        app.screenshot = Some(path);
    }
    if let Err(err) = event_loop.run_app(&mut app) {
        eprintln!("modes: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod idle_tests {
    use super::*;

    fn controller() -> (IdleController, Instant) {
        let now = Instant::now();
        (IdleController::new(Duration::from_secs(60), now), now)
    }

    #[test]
    fn stays_active_before_the_delay() {
        let (mut idle, now) = controller();
        assert_eq!(
            idle.update(now + Duration::from_secs(59), false, true, false),
            IdlePhase::Active
        );
        assert_eq!(
            idle.update(now + Duration::from_secs(60), false, true, false),
            IdlePhase::LowFps
        );
    }

    #[test]
    fn damps_rotation_before_lowering_the_cadence() {
        let (mut idle, now) = controller();
        let later = now + Duration::from_secs(61);
        assert_eq!(idle.update(later, false, true, true), IdlePhase::Damping);
        assert_eq!(idle.update(later, false, true, true), IdlePhase::Damping);
        assert_eq!(idle.update(later, false, true, false), IdlePhase::LowFps);
    }

    #[test]
    fn activity_restores_the_active_phase() {
        let (mut idle, now) = controller();
        let later = now + Duration::from_secs(61);
        assert_eq!(idle.update(later, false, true, false), IdlePhase::LowFps);
        idle.note_activity(later);
        assert_eq!(idle.update(later, false, true, false), IdlePhase::Active);
    }

    #[test]
    fn focus_or_work_that_needs_the_gpu_keeps_full_rate() {
        let (mut idle, now) = controller();
        let later = now + Duration::from_secs(61);
        assert_eq!(idle.update(later, true, true, false), IdlePhase::Active);
        assert_eq!(idle.update(later, false, false, false), IdlePhase::Active);
    }

    #[test]
    fn idle_cadence_uses_the_slower_period() {
        let active = Duration::from_millis(16);
        assert_eq!(
            idle_cadence(Duration::from_secs(1), active),
            Duration::from_secs(1)
        );
        assert_eq!(idle_cadence(Duration::from_millis(4), active), active);
    }
}
