//! Optional GPU compute backend for large particle simulations.
//!
//! The workbench keeps a CPU reference implementation; this crate provides a
//! parity-checked N-body force/integration kernel for larger systems.

use std::sync::mpsc;

const SHADER: &str = r#"
struct U {
  n: u32,
  dt: f32,
  g: f32,
  soft: f32,
};
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.n) { return; }
  let p = src[i];
  var a = vec2<f32>(0.0, 0.0);
  for (var j: u32 = 0u; j < u.n; j = j + 1u) {
    if (j == i) { continue; }
    let d = src[j].xy - p.xy;
    let r2 = dot(d, d) + u.soft;
    a += u.g * d / (r2 * sqrt(r2));
  }
  let vx = p.z + a.x * u.dt;
  let vy = p.w + a.y * u.dt;
  dst[i] = vec4<f32>(p.x + vx * u.dt, p.y + vy * u.dt, vx, vy);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    n: u32,
    dt: f32,
    g: f32,
    soft: f32,
}

pub struct NBodyGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind: [wgpu::BindGroup; 2],
    particles: [wgpu::Buffer; 2],
    uniform: wgpu::Buffer,
    staging: wgpu::Buffer,
    pending: Option<PendingReadback>,
    flip: usize,
    n: usize,
}

struct PendingReadback {
    need: usize,
    rx: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl NBodyGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, n: usize) -> Self {
        let n = n.max(1);
        let size = (n * 16) as u64;
        let make_particles = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let particles = [
            make_particles("sim-gpu-particles-a"),
            make_particles("sim-gpu-particles-b"),
        ];
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim-gpu-uniform"),
            size: std::mem::size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim-gpu-staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim-gpu-nbody"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sim-gpu-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sim-gpu-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sim-gpu-nbody"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let make_bind = |src: usize, dst: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sim-gpu-bind"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: particles[src].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: particles[dst].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            })
        };
        let bind = [make_bind(0, 1), make_bind(1, 0)];
        Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            bind,
            particles,
            uniform,
            staging,
            pending: None,
            flip: 0,
            n,
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    /// Advance the state by `steps` semi-implicit steps on the GPU.
    /// State layout is `[x, y, vx, vy]` per particle.
    /// Blocking compatibility wrapper: submit and wait for the readback.
    pub fn step(
        &mut self,
        state: &mut [f32],
        dt: f32,
        g: f32,
        soft: f32,
        steps: u32,
    ) -> Result<(), String> {
        if self.pending.is_some() {
            self.wait_readback(state)?;
        }
        self.submit(state, dt, g, soft, steps)?;
        loop {
            if self.try_readback(state)? {
                return Ok(());
            }
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    /// Submit a batch of substeps and start an asynchronous readback.
    ///
    /// Returns immediately after enqueuing the work. Call [`Self::try_readback`]
    /// on a later frame to collect the result. Only one readback may be in
    /// flight at a time.
    pub fn submit(
        &mut self,
        state: &[f32],
        dt: f32,
        g: f32,
        soft: f32,
        steps: u32,
    ) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("previous GPU readback is still pending".into());
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err("GPU timestep must be finite and positive".into());
        }
        if !g.is_finite() {
            return Err("GPU gravity must be finite".into());
        }
        if !soft.is_finite() || soft < 0.0 {
            return Err("GPU softening must be finite and non-negative".into());
        }
        if steps == 0 {
            return Err("GPU step batch must be non-empty".into());
        }
        let need = self.n * 4;
        if state.len() < need {
            return Err(format!("state has {} values, need {need}", state.len()));
        }
        if !state[..need].iter().all(|v| v.is_finite()) {
            return Err("GPU state contains NaN or infinity".into());
        }
        let u = Uniform {
            n: self.n as u32,
            dt,
            g,
            soft,
        };
        self.queue
            .write_buffer(&self.particles[self.flip], 0, bytemuck::cast_slice(&state[..need]));
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        // Encode every substep and the readback copy into one command buffer
        // and submit once. Passes execute in order with implicit barriers, so
        // this is equivalent to per-step submission without the CPU overhead.
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim-gpu-batched"),
            });
        for _ in 0..steps.max(1) {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sim-gpu-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind[self.flip], &[]);
                let groups = ((self.n as u32) + 63) / 64;
                pass.dispatch_workgroups(groups, 1, 1);
            }
            self.flip = 1 - self.flip;
        }
        enc.copy_buffer_to_buffer(
            &self.particles[self.flip],
            0,
            &self.staging,
            0,
            (need * 4) as u64,
        );
        self.queue.submit([enc.finish()]);

        let slice = self.staging.slice(..(need * 4) as u64);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.pending = Some(PendingReadback { need, rx });
        Ok(())
    }

    pub fn has_pending_readback(&self) -> bool {
        self.pending.is_some()
    }

    /// Block until the pending readback (if any) has been copied.
    pub fn wait_readback(&mut self, state: &mut [f32]) -> Result<(), String> {
        while self.pending.is_some() {
            if self.try_readback(state)? {
                return Ok(());
            }
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }
        Ok(())
    }

    /// Discard a pending readback, e.g. when the model or state is reset.
    pub fn discard_pending(&mut self) {
        if self.pending.take().is_some() {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            self.staging.unmap();
        }
    }

    /// Poll the device without blocking and copy the result when ready.
    ///
    /// Returns `Ok(true)` when `state` was updated, `Ok(false)` when the GPU is
    /// still working, and an error if the mapping failed.
    pub fn try_readback(&mut self, state: &mut [f32]) -> Result<bool, String> {
        let Some(pending) = self.pending.as_ref() else {
            return Ok(false);
        };
        let need = pending.need;
        if state.len() < need {
            return Err(format!("state has {} values, need {need}", state.len()));
        }
        match pending.rx.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                self.pending = None;
                return Err(format!("map failed: {e:?}"));
            }
            Err(mpsc::TryRecvError::Empty) => {
                let _ = self.device.poll(wgpu::PollType::Poll);
                return Ok(false);
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.pending = None;
                return Err("map channel closed".into());
            }
        }
        self.pending = None;
        let slice = self.staging.slice(..(need * 4) as u64);
        let data = slice
            .get_mapped_range()
            .map_err(|e| format!("mapped range: {e:?}"))?;
        let floats: &[f32] = bytemuck::cast_slice(&data);
        state[..need].copy_from_slice(&floats[..need]);
        drop(data);
        self.staging.unmap();
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let adapter = adapters.into_iter().find(|a| {
            let info = a.get_info();
            info.device_type != wgpu::DeviceType::Cpu
        })?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sim-gpu-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .ok()
    }

    #[test]
    fn nbody_kernel_matches_cpu_one_step() {
        let Some((device, queue)) = device() else {
            eprintln!("no hardware Vulkan adapter; skipping GPU test");
            return;
        };
        let n = 16;
        let mut gpu = NBodyGpu::new(&device, &queue, n);
        let mut state = vec![0.0_f32; n * 4];
        for i in 0..n {
            state[i * 4] = (i as f32) * 0.1 - 0.8;
            state[i * 4 + 1] = ((i * 7) % 5) as f32 * 0.1 - 0.2;
        }
        let mut cpu = state.clone();
        let dt = 0.001;
        let g = 1.0;
        let soft = 0.01;
        gpu.step(&mut state, dt, g, soft, 1).expect("gpu step");
        core::nbody_step(&mut cpu, dt, g, soft, 1);
        for (a, b) in state.iter().zip(cpu.iter()) {
            assert!((a - b).abs() < 1e-5, "gpu={a} cpu={b}");
        }
    }

    #[test]
    fn async_readback_matches_blocking() {
        let Some((device, queue)) = device() else {
            eprintln!("no hardware Vulkan adapter; skipping GPU test");
            return;
        };
        let n = 16;
        let mut gpu = NBodyGpu::new(&device, &queue, n);
        let mut state = vec![0.0_f32; n * 4];
        for i in 0..n {
            state[i * 4] = (i as f32) * 0.1 - 0.8;
            state[i * 4 + 1] = ((i * 7) % 5) as f32 * 0.1 - 0.2;
        }
        let mut cpu = state.clone();
        let dt = 0.001;
        let g = 1.0;
        let soft = 0.01;
        gpu.submit(&state, dt, g, soft, 2).expect("submit");
        assert!(gpu.has_pending_readback());
        let mut out = state.clone();
        for _ in 0..100 {
            if gpu.try_readback(&mut out).expect("readback") {
                break;
            }
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        core::nbody_step(&mut cpu, dt, g, soft, 2);
        for (a, b) in out.iter().zip(cpu.iter()) {
            assert!((a - b).abs() < 1e-5, "async gpu={a} cpu={b}");
        }
        assert!(!gpu.has_pending_readback());
    }

    #[test]
    fn gpu_submit_rejects_invalid_parameters() {
        let Some((device, queue)) = device() else {
            eprintln!("no hardware Vulkan adapter; skipping GPU test");
            return;
        };
        let mut gpu = NBodyGpu::new(&device, &queue, 4);
        let state = vec![0.0_f32; 16];
        assert!(gpu.submit(&state, 0.0, 1.0, 0.01, 1).is_err());
        assert!(gpu.submit(&state, f32::NAN, 1.0, 0.01, 1).is_err());
        assert!(gpu.submit(&state, 0.01, f32::NAN, 0.01, 1).is_err());
        assert!(gpu.submit(&state, 0.01, 1.0, -1.0, 1).is_err());
        assert!(gpu.submit(&state, 0.01, 1.0, 0.01, 0).is_err());
        let mut bad = state.clone();
        bad[0] = f32::NAN;
        assert!(gpu.submit(&bad, 0.01, 1.0, 0.01, 1).is_err());
        assert!(!gpu.has_pending_readback());
    }

    mod core {
        pub fn nbody_step(state: &mut [f32], dt: f32, g: f32, soft: f32, steps: u32) {
            let n = state.len() / 4;
            for _ in 0..steps {
                let old = state.to_vec();
                for i in 0..n {
                    let (xi, yi) = (old[i * 4], old[i * 4 + 1]);
                    let mut ax = 0.0;
                    let mut ay = 0.0;
                    for j in 0..n {
                        if i == j {
                            continue;
                        }
                        let dx = old[j * 4] - xi;
                        let dy = old[j * 4 + 1] - yi;
                        let r2 = dx * dx + dy * dy + soft;
                        let inv = g / (r2 * r2.sqrt());
                        ax += dx * inv;
                        ay += dy * inv;
                    }
                    let vx = old[i * 4 + 2] + ax * dt;
                    let vy = old[i * 4 + 3] + ay * dt;
                    state[i * 4 + 2] = vx;
                    state[i * 4 + 3] = vy;
                    state[i * 4] = xi + vx * dt;
                    state[i * 4 + 1] = yi + vy * dt;
                }
            }
        }
    }
}
