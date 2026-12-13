//! Platform helpers: idle cadence, environment flags and GPU adapter choice.
//!
//! These are kept out of `main.rs` so they can be tested and reasoned about
//! without creating a window, surface or GPU device.

use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IdlePhase {
    Active,
    Damping,
    LowFps,
}

/// Decides when an unfocused, untouched window can slow its render cadence.
pub struct IdleController {
    pub delay: Duration,
    pub phase: IdlePhase,
    last_activity: Instant,
}

impl IdleController {
    pub fn new(delay: Duration, now: Instant) -> Self {
        Self {
            delay,
            phase: IdlePhase::Active,
            last_activity: now,
        }
    }

    pub fn note_activity(&mut self, now: Instant) {
        self.last_activity = now;
        self.phase = IdlePhase::Active;
    }

    /// Advance the phase. `allowed` is false while the workspace must keep
    /// running at full rate (running simulation, benchmark, export) and
    /// `spinning` reports whether camera inertia still has to settle.
    pub fn update(
        &mut self,
        now: Instant,
        focused: bool,
        allowed: bool,
        spinning: bool,
    ) -> IdlePhase {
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

pub fn idle_delay() -> Duration {
    let ms = std::env::var("MODES_IDLE_DELAY_MS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(60_000.0);
    Duration::from_secs_f64(ms / 1000.0)
}

pub fn idle_period() -> Duration {
    let fps = std::env::var("MODES_IDLE_FPS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 1.0)
        .unwrap_or(5.0);
    Duration::from_secs_f64(1.0 / fps)
}

/// Effective frame period while idle: the slower of the idle and monitor
/// periods, so an idle rate above the refresh rate cannot speed the app up.
pub fn idle_cadence(idle: Duration, active: Duration) -> Duration {
    idle.max(active)
}

pub fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

pub fn is_software(info: &wgpu::AdapterInfo) -> bool {
    let name = info.name.to_ascii_lowercase();
    info.device_type == wgpu::DeviceType::Cpu
        || name.contains("llvmpipe")
        || name.contains("swiftshader")
        || name.contains("softpipe")
}

pub fn adapter_rank(info: &wgpu::AdapterInfo) -> u8 {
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

pub fn present_mode_name(mode: wgpu::PresentMode) -> &'static str {
    match mode {
        wgpu::PresentMode::Fifo => "Fifo (vsync)",
        wgpu::PresentMode::FifoRelaxed => "FifoRelaxed",
        wgpu::PresentMode::Immediate => "Immediate",
        wgpu::PresentMode::Mailbox => "Mailbox",
        _ => "unknown",
    }
}

pub fn choose_present_mode(caps: &wgpu::SurfaceCapabilities) -> wgpu::PresentMode {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn controller() -> (IdleController, Instant) {
        let now = Instant::now();
        (
            IdleController::new(Duration::from_secs(60), now),
            now,
        )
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
