// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The tile render pipelines.
//!
//! Two render paths share one bind-group layout and one unit quad.
//!
//! - [`TileRenderer`] draws opaque RGBA tiles for 8-bit brightfield, one
//!   alpha-blended draw per tile.
//! - [`CompositeRenderer`] draws fluorescence and 16-bit data with one additive
//!   draw per active channel per tile, sampling that channel's texture and
//!   applying window, colour, opacity and gamma from per-instance attributes.
//!   Calibration rides in the instance buffer, rebuilt each frame from the live
//!   settings, so a slider change is a redraw with no re-decode and no texture
//!   upload.
//!
//! Per-instance `origin` and `size` are clip-space rects computed on the CPU
//! from the camera. `uv_origin` and `uv_size` are below 1 on slide-edge tiles,
//! where valid data fills only the texture's top-left corner.

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TileInstance {
    pub origin: [f32; 2],
    pub size: [f32; 2],
    pub uv_origin: [f32; 2],
    pub uv_size: [f32; 2],
}

/// A composite, single-channel draw, holding the quad rect and the calibration
/// for one channel.
///
/// `color` is `[r, g, b, opacity]`, and `params` is `[window_start_norm,
/// window_end_norm, gamma, _pad]`, where the window is in the texture's
/// normalized 0..1 space.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CompositeInstance {
    pub origin: [f32; 2],
    pub size: [f32; 2],
    pub uv_origin: [f32; 2],
    pub uv_size: [f32; 2],
    pub color: [f32; 4],
    pub params: [f32; 4],
}

const QUAD: &[[f32; 2]] = &[
    [0.0, 0.0], [1.0, 0.0], [1.0, 1.0],
    [0.0, 0.0], [1.0, 1.0], [0.0, 1.0],
];

const TILE_SHADER: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(
    @location(0) quad: vec2<f32>,
    @location(1) origin: vec2<f32>,
    @location(2) size: vec2<f32>,
    @location(3) uv_origin: vec2<f32>,
    @location(4) uv_size: vec2<f32>,
) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(origin + quad * size, 0.0, 1.0);
    out.uv = uv_origin + quad * uv_size;
    return out;
}
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv);
}
"#;

const COMPOSITE_SHADER: &str = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
};
@vertex
fn vs_main(
    @location(0) quad: vec2<f32>,
    @location(1) origin: vec2<f32>,
    @location(2) size: vec2<f32>,
    @location(3) uv_origin: vec2<f32>,
    @location(4) uv_size: vec2<f32>,
    @location(5) color: vec4<f32>,
    @location(6) params: vec4<f32>,
) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(origin + quad * size, 0.0, 1.0);
    out.uv = uv_origin + quad * uv_size;
    out.color = color;
    out.params = params;
    return out;
}
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let s = textureSample(tex, samp, in.uv).r;
    let start = in.params.x;
    let end = in.params.y;
    let gamma = max(in.params.z, 1e-3);
    let span = max(end - start, 1e-6);
    var t = clamp((s - start) / span, 0.0, 1.0);
    t = pow(t, 1.0 / gamma);
    t = t * in.color.a;
    return vec4<f32>(in.color.rgb * t, t);
}
"#;

/// The bind-group layout shared by both pipelines and the tile cache, being a
/// filterable 2-D float texture and a filtering sampler.
pub fn make_tile_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("view tile bind group layout"),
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
    })
}

pub fn make_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("view tile sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

fn make_quad_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("view quad"),
        size: std::mem::size_of_val(QUAD) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Opaque RGBA tile pipeline (8-bit brightfield).
pub struct TileRenderer {
    pipeline: wgpu::RenderPipeline,
    quad_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_capacity: u64,
}

impl TileRenderer {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("view tile shader"),
            source: wgpu::ShaderSource::Wgsl(TILE_SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("view tile pipeline layout"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("view tile pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[quad_layout(), tile_instance_layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            quad_buffer: make_quad_buffer(device),
            instance_buffer: make_instance_buffer::<TileInstance>(device, 256),
            instance_capacity: 256,
        }
    }

    pub fn upload_quad(&self, queue: &wgpu::Queue) {
        upload_quad(queue, &self.quad_buffer);
    }

    pub fn render<'a>(
        &'a mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        tiles: &[(&'a wgpu::BindGroup, TileInstance)],
    ) {
        if tiles.is_empty() {
            return;
        }
        self.instance_capacity = ensure_capacity::<TileInstance>(
            device,
            &mut self.instance_buffer,
            self.instance_capacity,
            tiles.len() as u64,
        );
        let instances: Vec<TileInstance> = tiles.iter().map(|(_, i)| *i).collect();
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances));
        rpass.set_pipeline(&self.pipeline);
        rpass.set_vertex_buffer(0, self.quad_buffer.slice(..));
        rpass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        for (i, (bg, _)) in tiles.iter().enumerate() {
            rpass.set_bind_group(0, *bg, &[]);
            let idx = i as u32;
            rpass.draw(0..QUAD.len() as u32, idx..idx + 1);
        }
    }
}

/// Additive per-channel compositor (fluorescence / 16-bit).
pub struct CompositeRenderer {
    pipeline: wgpu::RenderPipeline,
    quad_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_capacity: u64,
}

impl CompositeRenderer {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("view composite shader"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("view composite pipeline layout"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let additive = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("view composite pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[quad_layout(), composite_instance_layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState { color: additive, alpha: additive }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            quad_buffer: make_quad_buffer(device),
            instance_buffer: make_instance_buffer::<CompositeInstance>(device, 256),
            instance_capacity: 256,
        }
    }

    pub fn upload_quad(&self, queue: &wgpu::Queue) {
        upload_quad(queue, &self.quad_buffer);
    }

    pub fn render<'a>(
        &'a mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        draws: &[(&'a wgpu::BindGroup, CompositeInstance)],
    ) {
        if draws.is_empty() {
            return;
        }
        self.instance_capacity = ensure_capacity::<CompositeInstance>(
            device,
            &mut self.instance_buffer,
            self.instance_capacity,
            draws.len() as u64,
        );
        let instances: Vec<CompositeInstance> = draws.iter().map(|(_, i)| *i).collect();
        queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&instances));
        rpass.set_pipeline(&self.pipeline);
        rpass.set_vertex_buffer(0, self.quad_buffer.slice(..));
        rpass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        for (i, (bg, _)) in draws.iter().enumerate() {
            rpass.set_bind_group(0, *bg, &[]);
            let idx = i as u32;
            rpass.draw(0..QUAD.len() as u32, idx..idx + 1);
        }
    }
}

// --- shared vertex-buffer plumbing ---

fn quad_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<[f32; 2]>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: QUAD_ATTRS,
    }
}
const QUAD_ATTRS: &[wgpu::VertexAttribute] = &[wgpu::VertexAttribute {
    format: wgpu::VertexFormat::Float32x2,
    offset: 0,
    shader_location: 0,
}];

const TILE_ATTRS: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 8, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 16, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 4 },
];
fn tile_instance_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<TileInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: TILE_ATTRS,
    }
}

const COMPOSITE_ATTRS: &[wgpu::VertexAttribute] = &[
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 8, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 16, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 24, shader_location: 4 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 5 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 48, shader_location: 6 },
];
fn composite_instance_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<CompositeInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: COMPOSITE_ATTRS,
    }
}

fn make_instance_buffer<T>(device: &wgpu::Device, capacity: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("view instances"),
        size: capacity * std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn ensure_capacity<T>(
    device: &wgpu::Device,
    buffer: &mut wgpu::Buffer,
    capacity: u64,
    needed: u64,
) -> u64 {
    if needed <= capacity {
        return capacity;
    }
    let new_cap = (capacity * 2).max(needed);
    *buffer = make_instance_buffer::<T>(device, new_cap);
    new_cap
}

fn upload_quad(queue: &wgpu::Queue, buffer: &wgpu::Buffer) {
    let bytes: Vec<u8> = QUAD
        .iter()
        .flat_map(|v| bytemuck::cast_slice::<f32, u8>(v).to_vec())
        .collect();
    queue.write_buffer(buffer, 0, &bytes);
}
