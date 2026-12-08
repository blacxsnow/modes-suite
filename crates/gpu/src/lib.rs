//! wgpu renderer for the 3D scene.
//!
//! One full-screen GPU pass raycasts explicit heightfields and implicit
//! surfaces. Explicit fields are computed by WGSL compute kernels and cached in
//! a storage buffer; camera movement never recomputes them.

use glam::{Mat4, Vec3};
use math::{compile, Compiled, SurfaceKind};
use std::sync::{Arc, Mutex};

pub const MAX_EXPR: usize = 20;

pub struct ExpressionSpec {
    pub source: String,
    pub color: [f32; 3],
    pub hidden: bool,
    /// Optional restriction body (without the `\{ \}` markers).
    pub restriction: Option<String>,
    /// 0 = fully transparent, 1 = opaque.
    pub alpha: f32,
    /// Project hidden dimensions onto 3D by min-|F| over the w range.
    pub shadow: bool,
}

/// A parametric surface (u,v) -> (x,y,z).
pub struct ParametricSpec {
    pub x: math::Program,
    pub y: math::Program,
    pub z: math::Program,
    /// Optional coordinates 4..6 for an N-D parametric surface.
    pub w: Option<math::Program>,
    pub q: Option<math::Program>,
    pub r: Option<math::Program>,
    pub u: [f32; 2],
    pub v: [f32; 2],
    pub color: [f32; 3],
    pub alpha: f32,
}

/// A 3D vector field F(x,y,z).
pub struct VectorSpec {
    pub fx: math::Program,
    pub fy: math::Program,
    pub fz: math::Program,
    pub color: [f32; 3],
    pub alpha: f32,
    pub density: u32,
    pub scale: f32,
}

pub struct PointSpec {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub color: [f32; 3],
}

#[derive(Clone)]
pub struct SceneOptions {
    pub grid: bool,
    pub axes: bool,
    pub render_height: Option<u32>,
    pub domain: f32,
    pub field_size: u32,
    pub ortho: bool,
    pub show_cube: bool,
    pub subgrid: bool,
    pub ray_steps: u32,
    pub point_size: f32,
    /// Hidden-dimension slices: w, q, r, pad.
    pub slice: [f32; 4],
    /// 4D rotation angles for parametric surfaces: XW, YW, ZW (radians).
    pub rotation4: [f32; 3],
    /// Which spatial coordinates map to the 3D view for N-D parametric surfaces.
    pub axes3: [u8; 3],
}

impl Default for SceneOptions {
    fn default() -> Self {
        Self {
            grid: true,
            axes: true,
            render_height: Some(1440),
            domain: 5.0,
            field_size: 384,
            ortho: false,
            show_cube: true,
            subgrid: false,
            ray_steps: 128,
            point_size: 0.2,
            slice: [0.0; 4],
            rotation4: [0.0; 3],
            axes3: [0, 1, 2],
        }
    }
}

struct Camera {
    yaw: f32,
    pitch: f32,
    dist: f32,
    target: [f32; 3],
    fov: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            yaw: 0.72,
            pitch: 0.48,
            dist: 16.5,
            target: [0.0, 0.0, 0.0],
            fov: 42.0_f32.to_radians(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SceneUniform {
    cam: [f32; 4],
    target: [f32; 4],
    view: [f32; 4],
    domain: [f32; 4],
    params: [f32; 8],
    colors: [[f32; 4]; MAX_EXPR],
    flags: [[f32; 4]; MAX_EXPR],
    count: [u32; 4],
    extra: [f32; 4],
    slice: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HeightUniform {
    domain: [f32; 4],
    size: u32,
    time: f32,
    pad: [u32; 2],
    params: [f32; 8],
    slice: [f32; 4],
}

struct Scene {
    expr_count: usize,
    field_size: u32,
    uniforms: wgpu::Buffer,
    field: wgpu::Buffer,
    points: wgpu::Buffer,
    point_colors: wgpu::Buffer,
    npoints: u32,
    bind: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    height_uniform: wgpu::Buffer,
    height_bind: wgpu::BindGroup,
    height_pipelines: Vec<(usize, wgpu::ComputePipeline)>,
    flags: [[f32; 4]; MAX_EXPR],
    colors: [[f32; 4]; MAX_EXPR],
    params: [f32; 8],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshUniform {
    view_proj: [[f32; 4]; 4],
    pos: [f32; 4],
    light: [f32; 4],
}

const MESH_WGSL: &str = r#"
struct Cam { view_proj: mat4x4<f32>, pos: vec4<f32>, light: vec4<f32> };
@group(0) @binding(0) var<uniform> cam: Cam;
struct VIn { @location(0) pos: vec3<f32>, @location(1) nrm: vec3<f32>, @location(2) color: vec4<f32> };
struct VOut { @builtin(position) clip: vec4<f32>, @location(0) nrm: vec3<f32>, @location(1) color: vec4<f32>, @location(2) world: vec3<f32> };
@vertex fn vs(in: VIn) -> VOut {
  var out: VOut;
  out.clip = cam.view_proj * vec4<f32>(in.pos, 1.0);
  out.nrm = in.nrm;
  out.color = in.color;
  out.world = in.pos;
  return out;
}
struct FOut { @location(0) color: vec4<f32>, @location(1) dist: f32 };
@fragment fn fs(in: VOut) -> FOut {
  let n = normalize(in.nrm);
  let l = normalize(cam.light.xyz);
  let diff = abs(dot(n, l));
  let v = normalize(cam.pos.xyz - in.world);
  let h = normalize(l + v);
  let spec = pow(max(dot(n, h), 0.0), 40.0) * 0.18;
  let a = clamp(in.color.a, 0.0, 1.0);
  let rgb = in.color.rgb * (0.58 + 0.42 * diff) + vec3<f32>(spec);
  var out: FOut;
  out.color = vec4<f32>(rgb * a, a);
  out.dist = length(cam.pos.xyz - in.world);
  return out;
}
"#;

const VECTOR_WGSL: &str = r#"
struct Cam { view_proj: mat4x4<f32>, pos: vec4<f32>, light: vec4<f32> };
@group(0) @binding(0) var<uniform> cam: Cam;
struct VIn { @location(0) pos: vec3<f32>, @location(1) color: vec4<f32> };
struct VOut { @builtin(position) clip: vec4<f32>, @location(0) color: vec4<f32> };
@vertex fn vs(in: VIn) -> VOut {
  var out: VOut;
  out.clip = cam.view_proj * vec4<f32>(in.pos, 1.0);
  out.color = in.color;
  return out;
}
@fragment fn fs(in: VOut) -> @location(0) vec4<f32> {
  return in.color;
}
"#;

struct Target {
    width: u32,
    height: u32,
    full_w: u32,
    full_h: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind: wgpu::BindGroup,
    mesh_color_view: wgpu::TextureView,
    mesh_dist_view: wgpu::TextureView,
    mesh_depth_view: wgpu::TextureView,
    mesh_bind: wgpu::BindGroup,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    camera: Camera,
    options: SceneOptions,
    scene: Option<Scene>,
    target: Option<Target>,
    target_gen: u32,
    /// Camera distance per domain unit, chosen so the cube fits the viewport
    /// in every orientation (depends on the viewport aspect ratio).
    dist_factor: f32,
    blit_pipeline: wgpu::RenderPipeline,
    blit_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    size: (u32, u32),
    fields_dirty: bool,
    last_status: String,
    scene_bgl: Option<wgpu::BindGroupLayout>,
    capture: Arc<Mutex<Option<Vec<u8>>>>,
    mesh_pipeline: wgpu::RenderPipeline,
    vector_pipeline: wgpu::RenderPipeline,
    cam_uniform: wgpu::Buffer,
    cam_bind: wgpu::BindGroup,
    mesh_bgl: wgpu::BindGroupLayout,
    mesh_vertex: Option<(wgpu::Buffer, u32)>,
    vector_vertex: Option<(wgpu::Buffer, u32)>,
    parametric: Vec<ParametricSpec>,
    vectors: Vec<VectorSpec>,
    target_scale: f32,
    query_set: Option<wgpu::QuerySet>,
    query_resolve: Option<wgpu::Buffer>,
    query_staging: Option<wgpu::Buffer>,
    query_period: f32,
    query_busy: Arc<std::sync::atomic::AtomicBool>,
    query_encoded: bool,
    gpu_scene_ms: Arc<Mutex<Option<f32>>>,
    gpu_mesh_ms: Arc<Mutex<Option<f32>>>,
    yaw_vel: f32,
    pitch_vel: f32,
    dragging: bool,
    /// Decay orbit inertia when the window is idle so the scene comes to rest.
    idle_damping: bool,
    last_time: f32,
    /// Smoothed pointer speed (px/s) while dragging; converted to spin on release.
    orbit_px_vx: f32,
    orbit_px_vy: f32,
    last_orbit_t: f32,
}

impl Renderer {
    /// Shared construction: owns the device/queue and, when a window is
    /// available, a presentation surface. All GPU pipelines are built here so
    /// the native and web front-ends share one implementation.
    fn build(
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface: Option<wgpu::Surface<'static>>,
        config: Option<wgpu::SurfaceConfiguration>,
    ) -> Result<Self, String> {
        let format = config
            .as_ref()
            .map(|c| c.format)
            .unwrap_or(wgpu::TextureFormat::Rgba8Unorm);
        let size = config
            .as_ref()
            .map(|c| (c.width.max(1), c.height.max(1)))
            .unwrap_or((1, 1));

        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit"),
            source: wgpu::ShaderSource::Wgsl(shader::blit_shader().into()),
        });
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("blit-pipeline-layout"),
                bind_group_layouts: &[Some(&blit_layout)],
                immediate_size: 0,
            });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Camera uniform shared by the mesh and vector passes.
        let cam_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cam-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let cam_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cam-uniform"),
            size: std::mem::size_of::<MeshUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cam_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cam-bind"),
            layout: &cam_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_uniform.as_entire_binding(),
            }],
        });
        let cam_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cam-pipeline-layout"),
                bind_group_layouts: &[Some(&cam_layout)],
                immediate_size: 0,
            });

        // Parametric mesh pipeline (colour + ray distance, depth tested).
        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mesh"),
            source: wgpu::ShaderSource::Wgsl(MESH_WGSL.into()),
        });
        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh-pipeline"),
            layout: Some(&cam_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &mesh_shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 40,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 12,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 24,
                            shader_location: 2,
                        },
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mesh_shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Vector field line pipeline (drawn over the scene, no depth).
        let vector_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vector"),
            source: wgpu::ShaderSource::Wgsl(VECTOR_WGSL.into()),
        });
        let vector_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vector-pipeline"),
            layout: Some(&cam_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &vector_shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 28,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 12,
                            shader_location: 1,
                        },
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &vector_shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Group 1 for the scene shader: parametric mesh colour + distance.
        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene-mesh-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let has_timestamps = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY);
        let (query_set, query_resolve, query_staging) = if has_timestamps {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 4,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp-resolve"),
                size: 32,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("timestamp-staging"),
                size: 32,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };
        let query_period = queue.get_timestamp_period();
        let dist_factor = fit_dist_factor(size.0, size.1, Camera::default().fov);
        let mut camera = Camera::default();
        camera.dist = camera_dist_for(SceneOptions::default().domain, dist_factor);
        Ok(Self {
            device,
            queue,
            surface,
            config,
            camera,
            options: SceneOptions::default(),
            scene: None,
            target: None,
            target_gen: 0,
            dist_factor,
            blit_pipeline,
            blit_layout,
            sampler,
            mesh_pipeline,
            vector_pipeline,
            cam_uniform,
            cam_bind,
            mesh_bgl,
            mesh_vertex: None,
            vector_vertex: None,
            parametric: Vec::new(),
            vectors: Vec::new(),
            target_scale: 1.0,
            query_set,
            query_resolve,
            query_staging,
            query_period,
            query_busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            query_encoded: false,
            gpu_scene_ms: Arc::new(Mutex::new(None)),
            gpu_mesh_ms: Arc::new(Mutex::new(None)),
            size,
            fields_dirty: true,
            last_status: String::new(),
            scene_bgl: None,
            capture: Arc::new(Mutex::new(None)),
            yaw_vel: 0.0,
            pitch_vel: 0.0,
            dragging: false,
            idle_damping: false,
            last_time: 0.0,
            orbit_px_vx: 0.0,
            orbit_px_vy: 0.0,
            last_orbit_t: 0.0,
        })
    }

    /// Renderer that draws into its own offscreen target only (native UI apps
    /// compose the target themselves).
    pub fn headless(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, String> {
        Self::build(device, queue, None, None)
    }

    /// Renderer bound to a native presentation surface.
    pub fn from_surface(
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
    ) -> Result<Self, String> {
        Self::build(device, queue, Some(surface), Some(config))
    }

    pub fn set_points(&mut self, points: Vec<PointSpec>) {
        let Some(bgl) = self.scene_bgl.clone() else { return };
        if self.scene.is_none() {
            return;
        }
        let npoints = points.len() as u32;
        let nslots = points.len().max(1) as u64;
        let radius = self.options.point_size * (self.options.domain / 10.0);
        let mut pdata = vec![[0.0_f32; 4]; nslots as usize];
        let mut cdata = vec![[0.0_f32; 4]; nslots as usize];
        for (i, p) in points.iter().enumerate() {
            pdata[i] = [p.x, p.y, p.z, radius];
            cdata[i] = [p.color[0], p.color[1], p.color[2], 1.0];
        }
        let points_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("points"),
            size: nslots * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let point_colors_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("point-colors"),
            size: nslots * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&points_buf, 0, bytemuck::cast_slice(&pdata));
        self.queue
            .write_buffer(&point_colors_buf, 0, bytemuck::cast_slice(&cdata));
        if let Some(scene) = self.scene.as_mut() {
            let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scene-bind"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: scene.uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: scene.field.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: points_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: point_colors_buf.as_entire_binding(),
                    },
                ],
            });
            scene.points = points_buf;
            scene.point_colors = point_colors_buf;
            scene.npoints = npoints;
            scene.bind = bind;
        }
    }

    pub fn set_options(&mut self, options: SceneOptions) {
        let field_changed = options.field_size != self.options.field_size;
        let steps_changed = options.ray_steps != self.options.ray_steps;
        let domain_changed = options.domain != self.options.domain;
        let target_changed = options.render_height != self.options.render_height;
        let slice_changed = options.slice != self.options.slice;
        let rotation_changed = options.rotation4 != self.options.rotation4;
        let axes_changed = options.axes3 != self.options.axes3;
        let new_domain = options.domain;
        self.options = options;
        if slice_changed {
            self.fields_dirty = true;
        }
        if rotation_changed || axes_changed {
            self.rebuild_parametric();
        }
        if domain_changed {
            self.camera.dist = new_domain * self.dist_factor;
            self.fields_dirty = true;
            // Vector fields are sampled across the cube, so they must be
            // rebuilt when the viewport domain (zoom) changes.
            if !self.vectors.is_empty() {
                self.rebuild_vectors();
            }
        }
        if field_changed || steps_changed {
            self.scene = None;
        }
        if target_changed {
            self.target = None;
        }
    }

    pub fn set_scene(&mut self, specs: Vec<ExpressionSpec>, points: Vec<PointSpec>) -> Result<(), String> {
        let mut compiled: Vec<Compiled> = Vec::new();
        let mut colors = [[0.0_f32; 4]; MAX_EXPR];
        let mut hidden = [true; MAX_EXPR];
        let mut restrictions: Vec<Option<math::Condition>> = Vec::new();
        let mut shadows: Vec<bool> = Vec::new();
        let mut alphas = [1.0_f32; MAX_EXPR];
        for (i, spec) in specs.iter().take(MAX_EXPR).enumerate() {
            match compile(&spec.source) {
                Ok(c) => {
                    colors[i] = [spec.color[0], spec.color[1], spec.color[2], 1.0];
                    let mut hide = spec.hidden || c.param.is_some();
                    // A constant implicit expression has no zero-set (e.g. "1"),
                    // so do not raymarch it at all.
                    if c.kind == SurfaceKind::Implicit
                        && c.uses[..math::MAX_VARS].iter().all(|used| !used)
                    {
                        let v = math::eval_at(&c, 0.0, 0.0, 0.0, 0.0, &[0.0; 8]);
                        if v.abs() > 1e-9 {
                            hide = true;
                        }
                    }
                    hidden[i] = hide;
                    restrictions.push(match &spec.restriction {
                        Some(r) if !r.trim().is_empty() => Some(
                            math::compile_condition(r)
                                .map_err(|e| format!("restriction {}: {e}", i + 1))?,
                        ),
                        _ => None,
                    });
                    alphas[i] = spec.alpha.clamp(0.0, 1.0);
                    shadows.push(spec.shadow);
                    compiled.push(c);
                }
                Err(e) => return Err(format!("expression {}: {e}", i + 1)),
            }
        }

        let field_size = self.options.field_size.max(32);
        let field_len = (compiled.len().max(1) as u32) * field_size * field_size;
        let field = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("heightfields"),
            size: (field_len as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let npoints = points.len() as u32;
        let nslots = (points.len().max(1)) as u64;
        let _radius = 0.20 * (self.options.domain / 10.0);
        let mut pdata = vec![[0.0_f32; 4]; nslots as usize];
        let mut cdata = vec![[0.0_f32; 4]; nslots as usize];
        for (i, p) in points.iter().enumerate() {
            pdata[i] = [p.x, p.y, p.z, 1.0];
            cdata[i] = [p.color[0], p.color[1], p.color[2], 1.0];
        }
        let points_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("points"),
            size: nslots * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let point_colors_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("point-colors"),
            size: nslots * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&points_buf, 0, bytemuck::cast_slice(&pdata));
        self.queue
            .write_buffer(&point_colors_buf, 0, bytemuck::cast_slice(&cdata));

        let uniforms = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene-uniform"),
            size: std::mem::size_of::<SceneUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let height_uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("height-uniform"),
            size: std::mem::size_of::<HeightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Scene pipeline.
        let scene_code = {
            let mut code = shader::scene_shader(
                &compiled,
                &restrictions,
                &shadows,
                field_size,
                compiled.iter().any(|c| c.kind == SurfaceKind::ExplicitZ),
                self.options.ray_steps.max(16),
            );
            code.push_str(
                r#"
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  return vec4<f32>(p[i], 0.0, 1.0);
}
"#,
            );
            code
        };
        let scene_module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("scene"),
                source: wgpu::ShaderSource::Wgsl(scene_code.into()),
            });

        let scene_bgl = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        self.scene_bgl = Some(scene_bgl.clone());
        let scene_pipeline_layout =
            self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene-pipeline-layout"),
                bind_group_layouts: &[Some(&scene_bgl), Some(&self.mesh_bgl)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scene-pipeline"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &scene_module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &scene_module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene-bind"),
            layout: &scene_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: field.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: points_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: point_colors_buf.as_entire_binding(),
                },
            ],
        });

        // Compute pipeline for explicit heightfields.
        let height_code = shader::heightfield_shader(&compiled, field_size, [
            -self.options.domain,
            -self.options.domain,
            self.options.domain,
            self.options.domain,
        ]);
        let height_module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("heightfield"),
                source: wgpu::ShaderSource::Wgsl(height_code.into()),
            });
        let height_bgl = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("height-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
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
            ],
        });
        let height_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("height-pipeline-layout"),
                bind_group_layouts: &[Some(&height_bgl)],
                immediate_size: 0,
            });
        let mut height_pipelines = Vec::new();
        for (i, c) in compiled.iter().enumerate() {
            if c.kind == SurfaceKind::ExplicitZ {
                let entry_name = format!("main{i}");
                let p = self
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("height-pipeline"),
                        layout: Some(&height_layout),
                        module: &height_module,
                        entry_point: Some(&entry_name),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                height_pipelines.push((i, p));
            }
        }
        let height_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("height-bind"),
            layout: &height_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: height_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: field.as_entire_binding(),
                },
            ],
        });

        // Parameter defaults from `a=1` style expressions.
        let mut params = [0.0_f32; 8];
        let mut flags = [[0.0_f32; 4]; MAX_EXPR];
        for (i, c) in compiled.iter().enumerate() {
            let kind = match c.kind {
                SurfaceKind::ExplicitZ => 1.0,
                _ => {
                    if c.param.is_some() {
                        0.0
                    } else {
                        4.0
                    }
                }
            };
            if let Some((name, value)) = c.param {
                let idx = match name {
                    'a' => 0,
                    'b' => 1,
                    'c' => 2,
                    'd' => 3,
                    'k' => 4,
                    'm' => 5,
                    'n' => 6,
                    'p' => 7,
                    _ => 0,
                };
                params[idx] = value as f32;
            }
            flags[i] = [
                kind,
                i as f32,
                if hidden[i] { 1.0 } else { 0.0 },
                alphas[i],
            ];
        }

        self.scene = Some(Scene {
            expr_count: compiled.len(),
            field_size,
            uniforms,
            field,
            points: points_buf,
            point_colors: point_colors_buf,
            npoints,
            bind,
            pipeline,
            height_uniform,
            height_bind,
            height_pipelines,
            flags,
            colors,
            params,
        });
        self.fields_dirty = true;
        Ok(())
    }

    /// Update per-expression colours without rebuilding shaders or buffers.
    /// `colors[i]` maps to the i-th compiled (visible) expression.
    pub fn update_colors(&mut self, colors: &[[f32; 3]]) {
        if let Some(scene) = self.scene.as_mut() {
            for (i, c) in colors.iter().take(MAX_EXPR).enumerate() {
                scene.colors[i] = [c[0], c[1], c[2], 1.0];
            }
        }
    }

    /// Update per-expression opacities without rebuilding shaders.
    pub fn set_alphas(&mut self, alphas: &[f32]) {
        if let Some(scene) = self.scene.as_mut() {
            for (i, a) in alphas.iter().take(MAX_EXPR).enumerate() {
                scene.flags[i][3] = a.clamp(0.0, 1.0);
            }
        }
    }

    pub fn set_params(&mut self, params: [f32; 8]) {
        if let Some(scene) = &mut self.scene {
            scene.params = params;
            self.fields_dirty = true;
        }
        if !self.parametric.is_empty() {
            self.rebuild_parametric();
        }
        if !self.vectors.is_empty() {
            self.rebuild_vectors();
        }
    }

    pub fn set_parametric(&mut self, specs: Vec<ParametricSpec>) {
        self.parametric = specs;
        self.rebuild_parametric();
    }

    pub fn set_vectors(&mut self, specs: Vec<VectorSpec>) {
        self.vectors = specs;
        self.rebuild_vectors();
    }

    pub fn set_target_scale(&mut self, scale: f32) {
        let scale = scale.clamp(0.35, 1.0);
        if (scale - self.target_scale).abs() > 0.001 {
            self.target_scale = scale;
            // The full-size target texture is reused; only the viewport and
            // uniforms change, so no texture recreation (and no frame hitch).
        }
    }

    fn current_params(&self) -> [f32; 8] {
        self.scene.as_ref().map(|s| s.params).unwrap_or([0.0; 8])
    }

    fn rebuild_parametric(&mut self) {
        if self.parametric.is_empty() {
            self.mesh_vertex = None;
            return;
        }
        let params = self.current_params();
        let (data, count) = build_parametric_vertices(
            &self.parametric,
            params,
            self.options.rotation4,
            self.options.axes3,
            self.options.domain,
        );
        if count == 0 {
            self.mesh_vertex = None;
            return;
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parametric-vertices"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, &data);
        self.mesh_vertex = Some((buffer, count));
    }

    fn rebuild_vectors(&mut self) {
        if self.vectors.is_empty() {
            self.vector_vertex = None;
            return;
        }
        let params = self.current_params();
        let (data, count) =
            build_vector_vertices(&self.vectors, params, self.options.domain as f64);
        if count == 0 {
            self.vector_vertex = None;
            return;
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vector-vertices"),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, &data);
        self.vector_vertex = Some((buffer, count));
    }

    pub fn status(&self) -> String {
        self.last_status.clone()
    }

    /// Current viewport half-extent (zoom level).
    pub fn domain(&self) -> f32 {
        self.options.domain
    }

    /// Forget the previous frame timestamp (e.g. after pausing the render loop).
    pub fn reset_clock(&mut self) {
        self.last_time = 0.0;
    }

    pub fn view_info(&self) -> String {
        format!(
            "{{\"yaw\":{},\"pitch\":{},\"dist\":{},\"tx\":{},\"ty\":{},\"tz\":{},\"fov\":{},\"w\":{},\"h\":{},\"yawVel\":{},\"pitchVel\":{}}}",
            self.camera.yaw,
            self.camera.pitch,
            self.camera.dist,
            self.camera.target[0],
            self.camera.target[1],
            self.camera.target[2],
            self.camera.fov,
            self.size.0,
            self.size.1,
            self.yaw_vel,
            self.pitch_vel
        )
    }

    /// Start an asynchronous copy of the last rendered target to CPU memory.
    pub fn capture_start(&mut self) {
        let Some(target) = self.target.as_ref() else { return };
        let w = target.width;
        let h = target.height;
        let bpr = ((w * 4 + 255) / 256) * 256;
        let size = (bpr * h) as u64;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_texture_to_buffer(
            target.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([enc.finish()]);
        let shared = self.capture.clone();
        let buf = buffer.clone();
        buffer
            .slice(0..size)
            .map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    if let Ok(range) = buf.slice(0..size).get_mapped_range() {
                        let data = range.to_vec();
                        let mut out = Vec::with_capacity((w * h * 4) as usize + 8);
                        out.extend_from_slice(&w.to_le_bytes());
                        out.extend_from_slice(&h.to_le_bytes());
                        for row in 0..h {
                            let start = (row * bpr) as usize;
                            out.extend_from_slice(&data[start..start + (w * 4) as usize]);
                        }
                        *shared.lock().unwrap() = Some(out);
                    }
                }
                buf.unmap();
            });
    }

    pub fn capture_take(&mut self) -> Option<Vec<u8>> {
        self.capture.lock().unwrap().take()
    }

    pub fn params(&self) -> [f32; 8] {
        self.scene.as_ref().map(|s| s.params).unwrap_or([0.0; 8])
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if (width, height) == self.size {
            return;
        }
        self.size = (width, height);
        self.dist_factor = fit_dist_factor(width, height, self.camera.fov);
        self.camera.dist = self.options.domain * self.dist_factor;
        if let (Some(surface), Some(config)) = (self.surface.as_ref(), self.config.as_mut()) {
            config.width = width;
            config.height = height;
            surface.configure(&self.device, config);
        }
        self.target = None;
    }

    pub fn surface_config(&self) -> Option<&wgpu::SurfaceConfiguration> {
        self.config.as_ref()
    }

    /// Current offscreen target size (pixels), once a frame has been encoded.
    pub fn target_dims(&self) -> Option<(u32, u32)> {
        self.target.as_ref().map(|t| (t.width, t.height))
    }

    /// Texture view holding the rendered scene; UV origin is top-left.
    pub fn target_view(&self) -> Option<&wgpu::TextureView> {
        self.target.as_ref().map(|t| &t.view)
    }

    /// Increments whenever the offscreen target texture is recreated.
    pub fn target_generation(&self) -> u32 {
        self.target_gen
    }

    /// UV extent of the active viewport inside the full target texture.
    pub fn target_uv(&self) -> (f32, f32) {
        match &self.target {
            Some(t) => (
                (t.width as f32 / t.full_w.max(1) as f32).clamp(0.0, 1.0),
                (t.height as f32 / t.full_h.max(1) as f32).clamp(0.0, 1.0),
            ),
            None => (1.0, 1.0),
        }
    }

    pub fn orbit(&mut self, dx: f32, dy: f32, t: f32) {
        // Snap near-axis swipes so horizontal/vertical spins are clean.
        let mut dx = dx;
        let mut dy = dy;
        if dx.abs() > dy.abs() * 1.5 {
            dy = 0.0;
        } else if dy.abs() > dx.abs() * 1.5 {
            dx = 0.0;
        }
        self.camera.yaw -= dx * 0.008;
        self.camera.pitch = (self.camera.pitch + dy * 0.008).clamp(-1.52, 1.52);

        // Track real pointer speed over a short low-pass window. Using the
        // previous move's timestamp keeps slow drags from becoming flicks.
        if self.last_orbit_t > 0.0 && t > self.last_orbit_t {
            let gap = t - self.last_orbit_t;
            // Restart the average after a pause so a final nudge cannot revive
            // the speed of a drag that had already stopped.
            if gap > 0.08 {
                self.orbit_px_vx = 0.0;
                self.orbit_px_vy = 0.0;
            }
            let dt = gap.clamp(0.004, 0.05);
            self.orbit_px_vx = self.orbit_px_vx * 0.5 + (dx / dt) * 0.5;
            self.orbit_px_vy = self.orbit_px_vy * 0.5 + (dy / dt) * 0.5;
        }
        self.last_orbit_t = t;
    }

    pub fn begin_orbit(&mut self) {
        self.dragging = true;
        self.idle_damping = false;
        self.yaw_vel = 0.0;
        self.pitch_vel = 0.0;
        self.orbit_px_vx = 0.0;
        self.orbit_px_vy = 0.0;
        self.last_orbit_t = 0.0;
    }

    pub fn end_orbit(&mut self, t: f32) {
        self.dragging = false;
        // A pause before release means the user dragged to a stop: no spin on
        // either axis. Slow releases are filtered out by a speed floor.
        let stalled = self.last_orbit_t <= 0.0 || t - self.last_orbit_t > 0.06;
        const MIN_PX_PER_S: f32 = 220.0;
        let vx = if stalled || self.orbit_px_vx.abs() < MIN_PX_PER_S { 0.0 } else { self.orbit_px_vx };
        let vy = if stalled || self.orbit_px_vy.abs() < MIN_PX_PER_S { 0.0 } else { self.orbit_px_vy };
        self.yaw_vel = (-vx * 0.0018).clamp(-1.6, 1.6);
        self.pitch_vel = (vy * 0.0018).clamp(-1.6, 1.6);
        self.orbit_px_vx = 0.0;
        self.orbit_px_vy = 0.0;
        self.last_orbit_t = 0.0;
    }

    /// Current orbit inertia magnitude in radians per second.
    pub fn spin_speed(&self) -> f32 {
        self.yaw_vel.abs().max(self.pitch_vel.abs())
    }

    /// Enable exponential damping of orbit inertia. The idle state machine
    /// turns this on before lowering the frame rate.
    pub fn set_idle_damping(&mut self, on: bool) {
        self.idle_damping = on;
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let cp = self.camera.pitch.cos();
        let dir = [
            cp * self.camera.yaw.sin(),
            cp * self.camera.yaw.cos(),
            self.camera.pitch.sin(),
        ];
        let forward = [-dir[0], -dir[1], -dir[2]];
        let right = normalize(cross(forward, [0.0, 0.0, 1.0]));
        let up = cross(right, forward);
        let s = self.camera.dist * 0.0016;
        for k in 0..3 {
            self.camera.target[k] += (-right[k] * dx + up[k] * dy) * s;
        }
    }

    pub fn zoom(&mut self, delta: f32) -> f32 {
        // The cube's screen size stays fixed: zoom changes the viewport
        // bounds and the camera distance by the same factor.
        let factor = (delta * 0.0010).exp();
        let new_domain = (self.options.domain * factor).clamp(0.5, 50.0);
        self.options.domain = new_domain;
        self.camera.dist = new_domain * self.dist_factor;
        self.fields_dirty = true;
        if !self.vectors.is_empty() {
            self.rebuild_vectors();
        }
        new_domain
    }

    pub fn reset_view(&mut self) {
        let domain = self.options.domain;
        self.camera = Camera::default();
        self.camera.dist = domain * self.dist_factor;
        self.yaw_vel = 0.0;
        self.pitch_vel = 0.0;
    }

    pub fn set_view(&mut self, yaw: f32, pitch: f32, _dist: f32) {
        self.camera.yaw = yaw;
        self.camera.pitch = pitch.clamp(-1.52, 1.52);
        self.camera.dist = self.options.domain * self.dist_factor;
    }

    fn schedule_gpu_timestamps(&mut self) {
        let Some(staging) = self.query_staging.clone() else {
            return;
        };
        if !self.query_encoded {
            return;
        }
        self.query_encoded = false;
        if self
            .query_busy
            .swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            return;
        }
        let period = self.query_period;
        let scene = self.gpu_scene_ms.clone();
        let mesh = self.gpu_mesh_ms.clone();
        let busy = self.query_busy.clone();
        let holder = staging.clone();
        staging.slice(0..32).map_async(wgpu::MapMode::Read, move |res| {
            if res.is_ok() {
                let slice = holder.slice(0..32);
                if let Ok(data) = slice.get_mapped_range() {
                    let vals: &[u64] = bytemuck::cast_slice(&data);
                    if vals.len() >= 4 {
                        let ms = |a: usize, b: usize| {
                            (vals[b].saturating_sub(vals[a]) as f64 * period as f64 / 1e6) as f32
                        };
                        *mesh.lock().unwrap() = Some(ms(0, 1));
                        *scene.lock().unwrap() = Some(ms(2, 3));
                    }
                    drop(data);
                }
                holder.unmap();
            }
            busy.store(false, std::sync::atomic::Ordering::Release);
        });
    }

    /// Drive wgpu callbacks (timestamp readbacks).
    pub fn poll_gpu(&self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    pub fn has_timestamps(&self) -> bool {
        self.query_set.is_some()
    }

    /// (scene pass ms, mesh pass ms)
    pub fn gpu_timings(&self) -> (Option<f32>, Option<f32>) {
        (
            *self.gpu_scene_ms.lock().unwrap(),
            *self.gpu_mesh_ms.lock().unwrap(),
        )
    }

    fn write_camera(&self, width: u32, height: u32) {
        let pos = camera_position(&self.camera);
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let view = Mat4::look_at_rh(
            Vec3::from(pos),
            Vec3::from(self.camera.target),
            Vec3::Z,
        );
        let far = (self.camera.dist * 12.0).max(200.0);
        let proj = Mat4::perspective_rh(self.camera.fov, aspect, 0.05, far);
        let uniform = MeshUniform {
            view_proj: (proj * view).to_cols_array_2d(),
            pos: [pos[0], pos[1], pos[2], 1.0],
            light: [0.45, 0.65, 0.9, 0.0],
        };
        self.queue
            .write_buffer(&self.cam_uniform, 0, bytemuck::bytes_of(&uniform));
    }

    fn target_size(&self) -> (u32, u32) {
        let aspect = self.size.0 as f32 / self.size.1 as f32;
        let want_h = self
            .options
            .render_height
            .unwrap_or(self.size.1)
            .min(self.size.1)
            .max(240);
        let want_h = ((want_h as f32) * self.target_scale.clamp(0.35, 1.0)).round() as u32;
        let want_h = want_h.max(160);
        let want_w = (want_h as f32 * aspect).round() as u32;
        (want_w.max(1), want_h.max(1))
    }

    fn ensure_target(&mut self) {
        let (w, h) = self.target_size();
        let full_w = self.size.0.max(w).max(1);
        let full_h = self.size.1.max(h).max(1);
        if let Some(t) = self.target.as_mut() {
            if t.full_w == full_w && t.full_h == full_h {
                if t.width != w || t.height != h {
                    t.width = w;
                    t.height = h;
                }
                return;
            }
        }
        let (w, h) = (full_w, full_h);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene-target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let (ew, eh) = self.target_size();
        log::debug!(
            "scene target {}x{} (effective {}x{}, scale {:.2})",
            w,
            h,
            ew,
            eh,
            self.target_scale
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit-bind"),
            layout: &self.blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mesh_color = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mesh-color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mesh_color_view = mesh_color.create_view(&Default::default());
        let mesh_dist = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mesh-dist"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mesh_dist_view = mesh_dist.create_view(&Default::default());
        let mesh_depth = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mesh-depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let mesh_depth_view = mesh_depth.create_view(&Default::default());
        let mesh_bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene-mesh-bind"),
            layout: &self.mesh_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&mesh_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&mesh_dist_view),
                },
            ],
        });
        self.target_gen = self.target_gen.wrapping_add(1);
        self.target = Some(Target {
            width: ew,
            height: eh,
            full_w,
            full_h,
            texture,
            view,
            bind,
            mesh_color_view,
            mesh_dist_view,
            mesh_depth_view,
            mesh_bind,
        });
    }

    fn tick(&mut self, time: f32) {
        let dt = if self.last_time > 0.0 {
            (time - self.last_time).clamp(0.0, 0.05)
        } else {
            0.0
        };
        self.last_time = time;
        if !self.dragging && dt > 0.0 {
            if self.idle_damping {
                // Exponential decay settles the view in roughly a second so
                // the scene is static before the cadence drops.
                let decay = (-3.0 * dt).exp();
                self.yaw_vel *= decay;
                self.pitch_vel *= decay;
                if self.yaw_vel.abs() < 0.01 {
                    self.yaw_vel = 0.0;
                }
                if self.pitch_vel.abs() < 0.01 {
                    self.pitch_vel = 0.0;
                }
            }
            if self.yaw_vel.abs() > 0.001 || self.pitch_vel.abs() > 0.001 {
                self.camera.yaw += self.yaw_vel * dt;
                let p = self.camera.pitch + self.pitch_vel * dt;
                self.camera.pitch = p.clamp(-1.52, 1.52);
                if p != self.camera.pitch {
                    self.pitch_vel = 0.0;
                }
                // While active, orbit inertia keeps spinning until damped by
                // the idle path.
            }
        }
    }

    /// Encode the compute pass (when fields are dirty) and the scene pass into
    /// the offscreen target. Returns whether heightfields were recomputed.
    fn encode_scene(&mut self, enc: &mut wgpu::CommandEncoder, time: f32) -> bool {
        let d = self.options.domain;
        let (tw, th) = self.target_size();

        // Build the uniform from copied scene data so the borrow ends here.
        let uniform = {
            let s = self.scene.as_ref().unwrap();
            let mut u = SceneUniform {
                cam: [self.camera.yaw, self.camera.pitch, self.camera.dist, time],
                target: [
                    self.camera.target[0],
                    self.camera.target[1],
                    self.camera.target[2],
                    self.size.0 as f32 / self.size.1 as f32,
                ],
                view: [self.camera.fov, if self.options.ortho { 1.0 } else { 0.0 }, tw as f32, th as f32],
                domain: [-d, -d, d, 2.0 * d],
                params: s.params,
                colors: s.colors,
                flags: s.flags,
                count: [
                    s.expr_count as u32,
                    if s.height_pipelines.is_empty() { 0 } else { s.field_size },
                    if self.options.grid { 1 } else { 0 },
                    if self.options.axes { 1 } else { 0 },
                ],
                extra: [if self.options.show_cube { 1.0 } else { 0.0 }, s.npoints as f32, self.options.point_size * (d / 10.0), if self.options.subgrid { 1.0 } else { 0.0 }],
                slice: [
                    self.options.slice[0],
                    self.options.slice[1],
                    self.options.slice[2],
                    (d * 0.02).max(0.002),
                ],
            };
            for i in s.expr_count..MAX_EXPR {
                u.colors[i] = [0.0, 0.0, 0.0, 1.0];
                u.flags[i] = [0.0, 0.0, 1.0, 0.0];
            }
            u
        };
        self.queue.write_buffer(
            &self.scene.as_ref().unwrap().uniforms,
            0,
            bytemuck::bytes_of(&uniform),
        );

        let mut did_compute = false;
        if self.fields_dirty {
            let s = self.scene.as_ref().unwrap();
            if !s.height_pipelines.is_empty() {
                let hu = HeightUniform {
                    domain: [-d, -d, d, d],
                    size: s.field_size,
                    time,
                    pad: [0, 0],
                    params: s.params,
                    slice: self.options.slice,
                };
                self.queue
                    .write_buffer(&s.height_uniform, 0, bytemuck::bytes_of(&hu));
                let wg = (s.field_size + 7) / 8;
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("heightfields"),
                    timestamp_writes: None,
                });
                for (_, p) in &s.height_pipelines {
                    pass.set_pipeline(p);
                    pass.set_bind_group(0, &s.height_bind, &[]);
                    pass.dispatch_workgroups(wg, wg, 1);
                }
                drop(pass);
                did_compute = true;
            }
        }

        self.write_camera(tw, th);

        // Parametric mesh pass: colour (premultiplied) + ray distance + depth.
        if let Some(target) = self.target.as_ref() {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("parametric"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.mesh_color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &target.mesh_dist_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.mesh_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: self.query_set.as_ref().map(|qs| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, tw as f32, th as f32, 0.0, 1.0);
            if let Some((buf, count)) = self.mesh_vertex.as_ref() {
                pass.set_pipeline(&self.mesh_pipeline);
                pass.set_bind_group(0, &self.cam_bind, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..*count, 0..1);
            }
        }

        {
            let s = self.scene.as_ref().unwrap();
            let target = self.target.as_ref().unwrap();
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("scene"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.view,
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
                    timestamp_writes: self.query_set.as_ref().map(|qs| {
                        wgpu::RenderPassTimestampWrites {
                            query_set: qs,
                            beginning_of_pass_write_index: Some(2),
                            end_of_pass_write_index: Some(3),
                        }
                    }),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_viewport(0.0, 0.0, tw as f32, th as f32, 0.0, 1.0);
                pass.set_pipeline(&s.pipeline);
                pass.set_bind_group(0, &s.bind, &[]);
                pass.set_bind_group(1, &target.mesh_bind, &[]);
                pass.draw(0..3, 0..1);
            }
            // Vector field arrows are thin lines drawn over the scene.
            if let Some((buf, count)) = self.vector_vertex.as_ref() {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("vectors"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_viewport(0.0, 0.0, tw as f32, th as f32, 0.0, 1.0);
                pass.set_pipeline(&self.vector_pipeline);
                pass.set_bind_group(0, &self.cam_bind, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..*count, 0..1);
            }
        }
        let busy = self
            .query_busy
            .load(std::sync::atomic::Ordering::Acquire);
        self.query_encoded = !busy;
        if !busy {
            if let (Some(qs), Some(resolve), Some(staging)) = (
                self.query_set.as_ref(),
                self.query_resolve.as_ref(),
                self.query_staging.as_ref(),
            ) {
                enc.resolve_query_set(qs, 0..4, resolve, 0);
                enc.copy_buffer_to_buffer(resolve, 0, staging, 0, 32);
            }
        }
        did_compute
    }

    pub fn render(&mut self, time: f32) -> Result<(), String> {
        self.tick(time);
        self.ensure_target();

        if self.surface.is_none() {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            let did_compute = self.encode_scene(&mut enc, time);
            self.queue.submit([enc.finish()]);
            if did_compute {
                self.fields_dirty = false;
            }
            self.schedule_gpu_timestamps();
            self.last_status = "rendered".into();
            return Ok(());
        }

        let surface_tex = match self
            .surface
            .as_ref()
            .expect("surface checked above")
            .get_current_texture()
        {
            wgpu::CurrentSurfaceTexture::Success(t) => {
                self.last_status = "success".into();
                t
            }
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                self.last_status = "suboptimal".into();
                t
            }
            wgpu::CurrentSurfaceTexture::Timeout => {
                self.last_status = "timeout".into();
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Occluded => {
                self.last_status = "occluded".into();
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                if let (Some(surface), Some(config)) = (self.surface.as_ref(), self.config.as_ref()) {
                    surface.configure(&self.device, config);
                }
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err("surface validation error".into());
            }
        };
        let surface_view = surface_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        if self.scene.is_none() {
            {
                let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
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
                });
            }
            self.queue.submit([enc.finish()]);
            self.queue.present(surface_tex);
            return Ok(());
        }

        let did_compute = self.encode_scene(&mut enc, time);
        {
            let target = self.target.as_ref().unwrap();
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &surface_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blit_pipeline);
            pass.set_bind_group(0, &target.bind, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit([enc.finish()]);
        self.queue.present(surface_tex);
        self.schedule_gpu_timestamps();
        self.last_status = "presented".into();
        if did_compute {
            self.fields_dirty = false;
        }
        Ok(())
    }

    pub fn read_field(&self, index: usize) -> Option<Vec<f32>> {
        let scene = self.scene.as_ref()?;
        if index >= scene.expr_count {
            return None;
        }
        let size = (scene.field_size * scene.field_size) as usize;
        let offset = index * size * 4;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (size * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(&scene.field, offset as u64, &staging, 0, (size * 4) as u64);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let _ = rx.recv();
        let data = slice.get_mapped_range().ok()?;
        let bytes = data.to_vec();
        drop(data);
        staging.unmap();
        Some(bytemuck::cast_slice(&bytes).to_vec())
    }
}

fn camera_dist_for(domain: f32, factor: f32) -> f32 {
    (domain * factor).max(0.1)
}

/// Distance per domain unit that keeps the whole cube (all 8 corners, every
/// yaw/pitch) inside the viewport with a small margin.
fn fit_dist_factor(width: u32, height: u32, fov: f32) -> f32 {
    let aspect = width.max(1) as f32 / height.max(1) as f32;
    let focal = 1.0 / (fov * 0.5).tan();
    let margin = 0.94 * aspect.min(1.0);
    let half_diag = 3.0_f32.sqrt();
    half_diag * (1.0 + (focal / margin).powi(2)).sqrt()
}

fn camera_position(c: &Camera) -> [f32; 3] {
    let cp = c.pitch.cos();
    [
        c.target[0] + c.dist * cp * c.yaw.sin(),
        c.target[1] + c.dist * cp * c.yaw.cos(),
        c.target[2] + c.dist * c.pitch.sin(),
    ]
}

fn build_parametric_vertices(
    specs: &[ParametricSpec],
    params: [f32; 8],
    rotation4: [f32; 3],
    axes3: [u8; 3],
    domain: f32,
) -> (Vec<u8>, u32) {
    let p = params.map(|v| v as f64);
    let angles = rotation4.map(|v| v as f64);
    let n = if specs.len() > 2 {
        56usize
    } else if specs.len() > 1 {
        72
    } else {
        96
    };
    let mut verts: Vec<[f32; 10]> = Vec::new();
    for spec in specs {
        let steps = n + 1;
        let has_w = spec.w.is_some();
        let has_extra = spec.q.is_some() || spec.r.is_some();
        let axis_drop = has_extra || (has_w && axes3 != [0, 1, 2]);
        let rotate4 = has_w && !axis_drop;
        let color_slot = if axis_drop {
            [5usize, 4, 3]
                .into_iter()
                .find(|slot| !axes3.contains(&(*slot as u8)))
                .unwrap_or(3)
        } else {
            3
        };
        let mut grid: Vec<Option<([f64; 3], f64)>> = vec![None; steps * steps];
        let mut cmin = f64::INFINITY;
        let mut cmax = f64::NEG_INFINITY;
        for j in 0..steps {
            let tv = j as f64 / n as f64;
            let v = spec.v[0] as f64 + tv * (spec.v[1] - spec.v[0]) as f64;
            for i in 0..steps {
                let tu = i as f64 / n as f64;
                let u = spec.u[0] as f64 + tu * (spec.u[1] - spec.u[0]) as f64;
                let x = math::eval_program(&spec.x, [u, v, 0.0, 0.0], &p);
                let y = math::eval_program(&spec.y, [u, v, 0.0, 0.0], &p);
                let z = math::eval_program(&spec.z, [u, v, 0.0, 0.0], &p);
                let w = match &spec.w {
                    Some(program) => math::eval_program(program, [u, v, 0.0, 0.0], &p),
                    None => 0.0,
                };
                let q = match &spec.q {
                    Some(program) => math::eval_program(program, [u, v, 0.0, 0.0], &p),
                    None => 0.0,
                };
                let r = match &spec.r {
                    Some(program) => math::eval_program(program, [u, v, 0.0, 0.0], &p),
                    None => 0.0,
                };
                if x.is_finite()
                    && y.is_finite()
                    && z.is_finite()
                    && w.is_finite()
                    && q.is_finite()
                    && r.is_finite()
                {
                    let coords = [x, y, z, w, q, r];
                    let point = if axis_drop {
                        [
                            coords[(axes3[0] as usize).min(5)],
                            coords[(axes3[1] as usize).min(5)],
                            coords[(axes3[2] as usize).min(5)],
                        ]
                    } else if rotate4 {
                        math::project4(x, y, z, w, angles, 4.0)
                    } else {
                        [x, y, z]
                    };
                    let color_coord = coords[color_slot];
                    grid[j * steps + i] = Some((point, color_coord));
                    cmin = cmin.min(color_coord);
                    cmax = cmax.max(color_coord);
                }
            }
        }
        if has_w || has_extra {
            let max_abs = grid
                .iter()
                .flatten()
                .map(|(point, _)| point[0].abs().max(point[1].abs()).max(point[2].abs()))
                .fold(0.0_f64, f64::max);
            let limit = (domain as f64 * 0.92).max(1e-3);
            if max_abs > limit {
                let fit = limit / max_abs;
                for cell in grid.iter_mut().flatten() {
                    cell.0[0] *= fit;
                    cell.0[1] *= fit;
                    cell.0[2] *= fit;
                }
            }
        }
        let span = (cmax - cmin).max(1e-9);
        let color_at = |value: f64| -> [f32; 4] {
            if !(has_w || has_extra) {
                return [
                    spec.color[0],
                    spec.color[1],
                    spec.color[2],
                    spec.alpha.clamp(0.0, 1.0),
                ];
            }
            let t = (((value - cmin) / span) as f32).clamp(0.0, 1.0);
            let accent = [1.0, 0.72, 0.12];
            let mix = |a: f32, b: f32| a + (b - a) * t * 0.8;
            [
                mix(spec.color[0], accent[0]),
                mix(spec.color[1], accent[1]),
                mix(spec.color[2], accent[2]),
                spec.alpha.clamp(0.0, 1.0),
            ]
        };
        let idx = |i: usize, j: usize| j * steps + i;
        for j in 0..n {
            for i in 0..n {
                let (a, b, c, d) = (
                    grid[idx(i, j)],
                    grid[idx(i + 1, j)],
                    grid[idx(i + 1, j + 1)],
                    grid[idx(i, j + 1)],
                );
                let (Some((a, _)), Some((b, _)), Some((c, _)), Some((d, _))) =
                    (a, b, c, d)
                else {
                    continue;
                };
                let a = a.map(|v| v as f32);
                let b = b.map(|v| v as f32);
                let c = c.map(|v| v as f32);
                let d = d.map(|v| v as f32);
                let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
                let nrm = normalize(cross(ab, ad));
                for (point, raw_w) in [
                    (a, grid[idx(i, j)].unwrap().1),
                    (b, grid[idx(i + 1, j)].unwrap().1),
                    (c, grid[idx(i + 1, j + 1)].unwrap().1),
                    (a, grid[idx(i, j)].unwrap().1),
                    (c, grid[idx(i + 1, j + 1)].unwrap().1),
                    (d, grid[idx(i, j + 1)].unwrap().1),
                ] {
                    let col = color_at(raw_w);
                    verts.push([
                        point[0],
                        point[1],
                        point[2],
                        nrm[0],
                        nrm[1],
                        nrm[2],
                        col[0],
                        col[1],
                        col[2],
                        col[3],
                    ]);
                }
            }
        }
    }
    let mut data = Vec::with_capacity(verts.len() * 40);
    for v in &verts {
        data.extend_from_slice(bytemuck::cast_slice(v));
    }
    (data, verts.len() as u32)
}

fn build_vector_vertices(
    specs: &[VectorSpec],
    params: [f32; 8],
    domain: f64,
) -> (Vec<u8>, u32) {
    let p = params.map(|v| v as f64);
    let mut verts: Vec<[f32; 7]> = Vec::new();
    for spec in specs {
        let d = spec.density.clamp(2, 12) as usize;
        let step = 2.0 * domain / d as f64;
        let len = (spec.scale as f64).clamp(0.02, 3.0) * step * 0.9;
        for k in 0..d {
            for j in 0..d {
                for i in 0..d {
                    let x = -domain + step * (i as f64 + 0.5);
                    let y = -domain + step * (j as f64 + 0.5);
                    let z = -domain + step * (k as f64 + 0.5);
                    let fx = math::eval_program(&spec.fx, [x, y, z, 0.0], &p);
                    let fy = math::eval_program(&spec.fy, [x, y, z, 0.0], &p);
                    let fz = math::eval_program(&spec.fz, [x, y, z, 0.0], &p);
                    let mag = (fx * fx + fy * fy + fz * fz).sqrt();
                    if !mag.is_finite() || mag < 1e-9 {
                        continue;
                    }
                    let ex = x + fx / mag * len;
                    let ey = y + fy / mag * len;
                    let ez = z + fz / mag * len;
                    let col = [spec.color[0], spec.color[1], spec.color[2], spec.alpha.clamp(0.0, 1.0)];
                    verts.push([x as f32, y as f32, z as f32, col[0], col[1], col[2], col[3]]);
                    verts.push([ex as f32, ey as f32, ez as f32, col[0], col[1], col[2], col[3]]);
                }
            }
        }
    }
    let mut data = Vec::with_capacity(verts.len() * 28);
    for v in &verts {
        data.extend_from_slice(bytemuck::cast_slice(v));
    }
    (data, verts.len() as u32)
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

