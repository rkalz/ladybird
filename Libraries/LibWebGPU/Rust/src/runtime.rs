/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Pure-Rust WebGPU runtime encapsulating `wgpu` + `naga` behind opaque `(ClientId, ObjectId)` tables.
//!
//! No `wgpu` types ever escape this module.

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use libcore_rust::anonymous_buffer::{AnonymousBuffer, SharedMemoryMapping, WritableSharedMemoryMapping};
use libwebgpu_wire::{
    AdapterId, AdapterSummary, AddressMode, BindGroupEntryDesc, BindGroupId, BindGroupLayoutEntryDesc,
    BindGroupLayoutId, BindGroupResourceDesc, BindingLayoutKindDesc, BlendComponentDesc, BlendFactor, BlendOperation,
    BlendStateDesc, BufferBindingKind, BufferId, ClientId, CommandBufferId, CompareFunction, CompilationMessageRecord,
    ComputePassCmd, ComputePipelineDesc, ComputePipelineId, CullMode, DeviceId, DeviceLostReason, EncodedCommandBuffer,
    EncodedGpuCmd, ErrorFilter, Extent3D, FilterMode, FrontFace, GpuErrorKind, GpuErrorPayload, IndexFormat, LoadOp,
    MapAsyncStatus, MemoryQuotaConfig, MemoryQuotaSnapshot, PipelineLayoutChoice, PipelineLayoutId, PowerPreference,
    PrimitiveTopology, QuerySetId, QuerySetKind, QueueId, QueuedWriteOp, RenderBundleCmd, RenderBundleCreateDesc,
    RenderBundleId, RenderPassCmd, RenderPipelineDesc, RenderPipelineId, ResourceKind, SamplerDesc, SamplerId,
    ShaderModuleId,
    SharedSurfaceId, SlabId, StencilFaceStateDesc, StencilOperation, StoreOp, SubmitBatch, TexelCopyBufferLayoutDesc,
    TexelCopyTextureInfoDesc, TextureAspect, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc,
    TextureViewDimension, TextureViewId, VertexFormat, VertexStepMode, WebGpuLimits, buffer_usage, features, map_mode,
    shader_stage, texture_usage,
};

use crate::quotas::QuotaTracker;
use crate::shader_validation::{
    ValidatedWgslModule, validate_compute_entry_point, validate_pipeline_overrides, validate_render_entry_point,
    validate_wgsl_shader,
};

#[derive(Clone, Debug)]
pub enum RuntimeEvent {
    UncapturedError {
        client_id: ClientId,
        device_id: DeviceId,
        error: GpuErrorPayload,
    },
    DeviceLost {
        client_id: ClientId,
        device_id: DeviceId,
        reason: DeviceLostReason,
        message: String,
    },
    MapAsyncComplete {
        client_id: ClientId,
        request_id: u64,
        buffer_id: BufferId,
        status: MapAsyncStatus,
        error_message: String,
    },
    SubmittedWorkDone {
        client_id: ClientId,
        request_id: u64,
    },
    RenderPipelineAsyncComplete {
        client_id: ClientId,
        request_id: u64,
        status: u8,
        error_message: String,
    },
    CanvasTexturePresented {
        client_id: ClientId,
        request_id: u64,
        ok: bool,
    },
}

pub type RuntimeEventSink = Arc<dyn Fn(RuntimeEvent) + Send + Sync>;

enum SharedSlabMapping {
    ReadOnly(SharedMemoryMapping),
    ReadWrite(WritableSharedMemoryMapping),
}

impl SharedSlabMapping {
    fn byte_len(&self) -> u64 {
        match self {
            Self::ReadOnly(m) => m.len() as u64,
            Self::ReadWrite(m) => m.len() as u64,
        }
    }

    fn copy_to(&self, offset: usize, dst: &mut [u8]) -> Result<(), &'static str> {
        match self {
            Self::ReadOnly(m) => m.copy_to(offset, dst).map_err(|_| "shared slab read out of bounds"),
            Self::ReadWrite(m) => m.copy_to(offset, dst).map_err(|_| "shared slab read out of bounds"),
        }
    }

    fn copy_from(&self, offset: usize, src: &[u8]) -> Result<(), &'static str> {
        match self {
            Self::ReadOnly(_) => Err("shared slab is mapped read-only on server"),
            Self::ReadWrite(m) => m.copy_from(offset, src).map_err(|_| "shared slab write out of bounds"),
        }
    }
}

struct ErrorScopeEntry {
    filter: ErrorFilter,
    captured: Option<GpuErrorPayload>,
}

struct AdapterRecord {
    adapter: wgpu::Adapter,
    summary: AdapterSummary,
    consumed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServerBufferMapState {
    Unmapped,
    Pending {
        request_id: u64,
        generation: u64,
        mode: u32,
        offset: u64,
        size: u64,
    },
    Mapped {
        mode: u32,
        offset: u64,
        size: u64,
    },
}

struct ValidBuffer {
    device_id: DeviceId,
    buffer: wgpu::Buffer,
    size: u64,
    usage: u32,
    map_state: ServerBufferMapState,
    map_generation: Arc<AtomicU64>,
    mapped_at_creation_pending_unmap: bool,
}

enum BufferRecord {
    Valid(ValidBuffer),
    Invalid { device_id: DeviceId, reason: String },
    Destroyed { device_id: DeviceId, size: u64, usage: u32 },
}

enum CommandBufferRecord {
    Valid {
        device_id: DeviceId,
        encoded: EncodedCommandBuffer,
        validated_submit_epoch: Option<u64>,
    },
    Invalid {
        device_id: DeviceId,
        reason: String,
    },
    Consumed,
}

struct ValidShaderModule {
    device_id: DeviceId,
    module: wgpu::ShaderModule,
    validated: ValidatedWgslModule,
}

enum ShaderModuleRecord {
    Valid(ValidShaderModule),
    Invalid {
        reason: String,
        messages: Vec<CompilationMessageRecord>,
    },
}

enum BindGroupLayoutRecord {
    Valid {
        device_id: DeviceId,
        layout: wgpu::BindGroupLayout,
    },
    Invalid {
        reason: String,
    },
}

enum PipelineLayoutRecord {
    Valid {
        device_id: DeviceId,
        layout: wgpu::PipelineLayout,
    },
    Invalid {
        reason: String,
    },
}

enum BindGroupRecord {
    Valid {
        device_id: DeviceId,
        bind_group: wgpu::BindGroup,
        referenced_buffers: Vec<(BufferId, u32)>,
        referenced_textures: Vec<TextureId>,
    },
    Invalid {
        reason: String,
    },
}

struct ValidTexture {
    device_id: DeviceId,
    texture: wgpu::Texture,
    desc: TextureDesc,
    byte_size: u64,
}

enum TextureRecord {
    Valid(ValidTexture),
    Invalid { device_id: DeviceId, reason: String },
    Destroyed { device_id: DeviceId, desc: TextureDesc },
}

#[derive(Clone)]
struct TextureViewMeta {
    format: TextureFormat,
    dimension: TextureViewDimension,
    tex_dimension: TextureDimension,
    usage: u32,
    sample_count: u32,
    base_mip_level: u32,
    mip_level_count: u32,
    base_array_layer: u32,
    array_layer_count: u32,
    mip_width: u32,
    mip_height: u32,
    mip_depth_or_layers: u32,
    aspect: TextureAspect,
    is_identity_swizzle: bool,
}

struct ValidTextureView {
    device_id: DeviceId,
    texture_id: TextureId,
    view: wgpu::TextureView,
    meta: TextureViewMeta,
}

enum TextureViewRecord {
    Valid(ValidTextureView),
    DestroyedTexture {
        device_id: DeviceId,
        texture_id: TextureId,
        meta: TextureViewMeta,
    },
    Invalid {
        reason: String,
    },
}

enum SamplerRecord {
    Valid {
        device_id: DeviceId,
        sampler: wgpu::Sampler,
    },
    Invalid {
        reason: String,
    },
}

enum RenderPipelineRecord {
    Valid {
        device_id: DeviceId,
        pipeline: wgpu::RenderPipeline,
    },
    Invalid {
        device_id: DeviceId,
        reason: String,
    },
}

enum RenderBundleRecord {
    Valid {
        device_id: DeviceId,
        bundle: wgpu::RenderBundle,
        referenced_buffers: Vec<BufferId>,
        referenced_textures: Vec<TextureId>,
    },
    Invalid {
        reason: String,
    },
}

enum SharedSurfaceBacking {
    #[cfg(target_os = "macos")]
    IOSurface(crate::macos_iosurface::OwnedIOSurface),
    SharedSlab {
        slab_id: SlabId,
        bytes_per_row: u32,
    },
}

struct SharedSurfaceRecord {
    width: u32,
    height: u32,
    backing: SharedSurfaceBacking,
    in_flight: Option<(wgpu::Device, wgpu::SubmissionIndex)>,
}

enum ComputePipelineRecord {
    Valid {
        device_id: DeviceId,
        pipeline: wgpu::ComputePipeline,
    },
    Invalid {
        device_id: DeviceId,
        reason: String,
    },
}

enum QuerySetRecord {
    Valid {
        device_id: DeviceId,
        query_set: wgpu::QuerySet,
        kind: QuerySetKind,
        count: u32,
    },
    Invalid {
        reason: String,
    },
    Destroyed,
}

struct DeviceRecord {
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    features_mask: u32,
    limits: WebGpuLimits,
    is_lost: bool,
    error_scopes: Vec<ErrorScopeEntry>,
    active_waiters: Arc<AtomicU32>,
}

struct PendingUnmap {
    buffer: wgpu::Buffer,
    mode: u32,
    map_offset: u64,
    map_size: u64,
    slab: Option<Arc<Mutex<SharedSlabMapping>>>,
    queue_to_flush: Option<wgpu::Queue>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmptyErrorScopeStack;

#[derive(Default)]
struct ClientTable {
    adapters: HashMap<AdapterId, AdapterRecord>,
    devices: HashMap<DeviceId, DeviceRecord>,
    queue_to_device: HashMap<QueueId, DeviceId>,
    buffers: HashMap<BufferId, BufferRecord>,
    textures: HashMap<TextureId, TextureRecord>,
    texture_views: HashMap<TextureViewId, TextureViewRecord>,
    samplers: HashMap<SamplerId, SamplerRecord>,
    shader_modules: HashMap<ShaderModuleId, ShaderModuleRecord>,
    bind_group_layouts: HashMap<BindGroupLayoutId, BindGroupLayoutRecord>,
    pipeline_layouts: HashMap<PipelineLayoutId, PipelineLayoutRecord>,
    bind_groups: HashMap<BindGroupId, BindGroupRecord>,
    compute_pipelines: HashMap<ComputePipelineId, ComputePipelineRecord>,
    render_pipelines: HashMap<RenderPipelineId, RenderPipelineRecord>,
    render_bundles: HashMap<RenderBundleId, RenderBundleRecord>,
    command_buffers: HashMap<CommandBufferId, CommandBufferRecord>,
    query_sets: HashMap<QuerySetId, QuerySetRecord>,
    slabs: HashMap<SlabId, Arc<Mutex<SharedSlabMapping>>>,
    shared_surfaces: HashMap<SharedSurfaceId, SharedSurfaceRecord>,
    submit_state_epoch: u64,
}

struct RuntimeInner {
    clients: HashMap<ClientId, ClientTable>,
    quotas: QuotaTracker,
    event_sink: RuntimeEventSink,
}

enum PresentMode {
    SyncOnly {
        wgpu_dev: wgpu::Device,
        wgpu_queue: wgpu::Queue,
    },
    DirectFlushOnly {
        wgpu_dev: wgpu::Device,
        wgpu_queue: wgpu::Queue,
    },
    CopyToSlab {
        wgpu_dev: wgpu::Device,
        wgpu_queue: wgpu::Queue,
        texture: wgpu::Texture,
        width: u32,
        height: u32,
        format: TextureFormat,
        slab: Arc<Mutex<SharedSlabMapping>>,
        dst_bytes_per_row: u32,
    },
}

enum DeferredDestroy {
    Buffer(wgpu::Buffer),
    Texture(wgpu::Texture),
    DropResource(Box<dyn std::any::Any + Send>),
}

struct PollerState {
    pending_devices: Vec<wgpu::Device>,
    pending_polls: Vec<wgpu::Device>,
    pending_destroys: Vec<DeferredDestroy>,
}

struct PollerControl {
    state: Mutex<PollerState>,
    condvar: Condvar,
    shutdown: AtomicBool,
}

enum PresentWork {
    #[cfg(target_os = "macos")]
    WaitMetalScheduled {
        client_id: ClientId,
        request_id: u64,
        fence: crate::macos_iosurface::MetalScheduledFence,
    },
    FinishSlabCopy {
        client_id: ClientId,
        request_id: u64,
        staging: wgpu::Buffer,
        rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
        width: u32,
        height: u32,
        format: TextureFormat,
        aligned_bpr: u32,
        slab: Arc<Mutex<SharedSlabMapping>>,
        dst_bytes_per_row: u32,
    },
    EmitImmediate {
        client_id: ClientId,
        request_id: u64,
        ok: bool,
    },
    Barrier(std::sync::mpsc::SyncSender<()>),
}

struct PresenterControl {
    queue: Mutex<VecDeque<PresentWork>>,
    condvar: Condvar,
    shutdown: AtomicBool,
}

/// Thread-safe, pure-Rust WebGPU runtime owning `wgpu::Instance`, a GPU completion waiter thread,
/// and a canvas presentation worker thread.
pub struct WebGpuRuntime {
    instance: wgpu::Instance,
    inner: Arc<Mutex<RuntimeInner>>,
    event_sink: RuntimeEventSink,
    poller: Arc<PollerControl>,
    poller_thread: Option<JoinHandle<()>>,
    presenter: Arc<PresenterControl>,
    presenter_thread: Option<JoinHandle<()>>,
}

fn target_backends() -> wgpu::Backends {
    #[cfg(target_os = "macos")]
    {
        wgpu::Backends::METAL
    }
    #[cfg(target_os = "linux")]
    {
        wgpu::Backends::VULKAN
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        wgpu::Backends::PRIMARY
    }
}

fn wgpu_features_to_wire_mask(f: wgpu::Features) -> u32 {
    let mut mask = 0u32;
    if f.contains(wgpu::Features::DEPTH_CLIP_CONTROL) {
        mask |= features::DEPTH_CLIP_CONTROL;
    }
    if f.contains(wgpu::Features::DEPTH32FLOAT_STENCIL8) {
        mask |= features::DEPTH32FLOAT_STENCIL8;
    }
    if f.contains(wgpu::Features::TIMESTAMP_QUERY) {
        mask |= features::TIMESTAMP_QUERY;
    }
    if f.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE) {
        mask |= features::INDIRECT_FIRST_INSTANCE;
    }
    if f.contains(wgpu::Features::SHADER_F16) {
        mask |= features::SHADER_F16;
    }
    if f.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        mask |= features::RG11B10UFLOAT_RENDERABLE;
    }
    if f.contains(wgpu::Features::BGRA8UNORM_STORAGE) {
        mask |= features::BGRA8UNORM_STORAGE;
    }
    if f.contains(wgpu::Features::FLOAT32_FILTERABLE) {
        mask |= features::FLOAT32_FILTERABLE;
    }
    if f.contains(wgpu::Features::SUBGROUP) {
        mask |= features::SUBGROUPS;
    }
    if f.contains(wgpu::Features::CORE_FEATURES_AND_LIMITS) {
        mask |= features::CORE_FEATURES_AND_LIMITS;
    }
    if f.contains(wgpu::Features::TEXTURE_COMPRESSION_BC) {
        mask |= features::TEXTURE_COMPRESSION_BC;
    }
    if f.contains(wgpu::Features::TEXTURE_COMPRESSION_BC_SLICED_3D) {
        mask |= features::TEXTURE_COMPRESSION_BC_SLICED_3D;
    }
    if f.contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2) {
        mask |= features::TEXTURE_COMPRESSION_ETC2;
    }
    if f.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC) {
        mask |= features::TEXTURE_COMPRESSION_ASTC;
    }
    if f.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D) {
        mask |= features::TEXTURE_COMPRESSION_ASTC_SLICED_3D;
    }
    if f.contains(wgpu::Features::FLOAT32_BLENDABLE) {
        mask |= features::FLOAT32_BLENDABLE;
    }
    if f.contains(wgpu::Features::CLIP_DISTANCES) {
        mask |= features::CLIP_DISTANCES;
    }
    if f.contains(wgpu::Features::DUAL_SOURCE_BLENDING) {
        mask |= features::DUAL_SOURCE_BLENDING;
    }
    if f.contains(wgpu::Features::PRIMITIVE_INDEX) {
        mask |= features::PRIMITIVE_INDEX;
    }
    if f.contains(wgpu::Features::TEXTURE_COMPONENT_SWIZZLE) {
        mask |= features::TEXTURE_COMPONENT_SWIZZLE;
    }
    mask
}

fn wire_mask_to_wgpu_features(mask: u32) -> wgpu::Features {
    let mut out = wgpu::Features::empty();
    if (mask & features::DEPTH_CLIP_CONTROL) != 0 {
        out |= wgpu::Features::DEPTH_CLIP_CONTROL;
    }
    if (mask & features::DEPTH32FLOAT_STENCIL8) != 0 {
        out |= wgpu::Features::DEPTH32FLOAT_STENCIL8;
    }
    if (mask & features::TIMESTAMP_QUERY) != 0 {
        out |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if (mask & features::INDIRECT_FIRST_INSTANCE) != 0 {
        out |= wgpu::Features::INDIRECT_FIRST_INSTANCE;
    }
    if (mask & features::SHADER_F16) != 0 {
        out |= wgpu::Features::SHADER_F16;
    }
    if (mask & features::RG11B10UFLOAT_RENDERABLE) != 0 {
        out |= wgpu::Features::RG11B10UFLOAT_RENDERABLE;
    }
    if (mask & features::BGRA8UNORM_STORAGE) != 0 {
        out |= wgpu::Features::BGRA8UNORM_STORAGE;
    }
    if (mask & features::FLOAT32_FILTERABLE) != 0 {
        out |= wgpu::Features::FLOAT32_FILTERABLE;
    }
    if (mask & features::SUBGROUPS) != 0 {
        out |= wgpu::Features::SUBGROUP;
    }
    if (mask & features::CORE_FEATURES_AND_LIMITS) != 0 {
        out |= wgpu::Features::CORE_FEATURES_AND_LIMITS;
    }
    if (mask & features::TEXTURE_COMPRESSION_BC) != 0 {
        out |= wgpu::Features::TEXTURE_COMPRESSION_BC;
    }
    if (mask & features::TEXTURE_COMPRESSION_BC_SLICED_3D) != 0 {
        out |= wgpu::Features::TEXTURE_COMPRESSION_BC_SLICED_3D;
    }
    if (mask & features::TEXTURE_COMPRESSION_ETC2) != 0 {
        out |= wgpu::Features::TEXTURE_COMPRESSION_ETC2;
    }
    if (mask & features::TEXTURE_COMPRESSION_ASTC) != 0 {
        out |= wgpu::Features::TEXTURE_COMPRESSION_ASTC;
    }
    if (mask & features::TEXTURE_COMPRESSION_ASTC_SLICED_3D) != 0 {
        out |= wgpu::Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D;
    }
    if (mask & features::FLOAT32_BLENDABLE) != 0 {
        out |= wgpu::Features::FLOAT32_BLENDABLE;
    }
    if (mask & features::CLIP_DISTANCES) != 0 {
        out |= wgpu::Features::CLIP_DISTANCES;
    }
    if (mask & features::DUAL_SOURCE_BLENDING) != 0 {
        out |= wgpu::Features::DUAL_SOURCE_BLENDING;
    }
    if (mask & features::PRIMITIVE_INDEX) != 0 {
        out |= wgpu::Features::PRIMITIVE_INDEX;
    }
    if (mask & features::TEXTURE_COMPONENT_SWIZZLE) != 0 {
        out |= wgpu::Features::TEXTURE_COMPONENT_SWIZZLE;
    }
    out
}

fn wire_buffer_usage_to_wgpu(usage: u32) -> wgpu::BufferUsages {
    let mut out = wgpu::BufferUsages::empty();
    if (usage & buffer_usage::MAP_READ) != 0 {
        out |= wgpu::BufferUsages::MAP_READ;
    }
    if (usage & buffer_usage::MAP_WRITE) != 0 {
        out |= wgpu::BufferUsages::MAP_WRITE;
    }
    if (usage & buffer_usage::COPY_SRC) != 0 {
        out |= wgpu::BufferUsages::COPY_SRC;
    }
    if (usage & buffer_usage::COPY_DST) != 0 {
        out |= wgpu::BufferUsages::COPY_DST;
    }
    if (usage & buffer_usage::INDEX) != 0 {
        out |= wgpu::BufferUsages::INDEX;
    }
    if (usage & buffer_usage::VERTEX) != 0 {
        out |= wgpu::BufferUsages::VERTEX;
    }
    if (usage & buffer_usage::UNIFORM) != 0 {
        out |= wgpu::BufferUsages::UNIFORM;
    }
    if (usage & buffer_usage::STORAGE) != 0 {
        out |= wgpu::BufferUsages::STORAGE;
    }
    if (usage & buffer_usage::INDIRECT) != 0 {
        out |= wgpu::BufferUsages::INDIRECT;
    }
    if (usage & buffer_usage::QUERY_RESOLVE) != 0 {
        out |= wgpu::BufferUsages::QUERY_RESOLVE;
    }
    out
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "keeps uniform Option<wgpu::TextureFormat> conversion"
)]
fn wire_texture_format_to_wgpu(f: TextureFormat) -> Option<wgpu::TextureFormat> {
    Some(match f {
        TextureFormat::R8Unorm => wgpu::TextureFormat::R8Unorm,
        TextureFormat::R8Snorm => wgpu::TextureFormat::R8Snorm,
        TextureFormat::R8Uint => wgpu::TextureFormat::R8Uint,
        TextureFormat::R8Sint => wgpu::TextureFormat::R8Sint,
        TextureFormat::R16Unorm => wgpu::TextureFormat::R16Unorm,
        TextureFormat::R16Snorm => wgpu::TextureFormat::R16Snorm,
        TextureFormat::R16Uint => wgpu::TextureFormat::R16Uint,
        TextureFormat::R16Sint => wgpu::TextureFormat::R16Sint,
        TextureFormat::R16Float => wgpu::TextureFormat::R16Float,
        TextureFormat::Rg8Unorm => wgpu::TextureFormat::Rg8Unorm,
        TextureFormat::Rg8Snorm => wgpu::TextureFormat::Rg8Snorm,
        TextureFormat::Rg8Uint => wgpu::TextureFormat::Rg8Uint,
        TextureFormat::Rg8Sint => wgpu::TextureFormat::Rg8Sint,
        TextureFormat::R32Uint => wgpu::TextureFormat::R32Uint,
        TextureFormat::R32Sint => wgpu::TextureFormat::R32Sint,
        TextureFormat::R32Float => wgpu::TextureFormat::R32Float,
        TextureFormat::Rg16Unorm => wgpu::TextureFormat::Rg16Unorm,
        TextureFormat::Rg16Snorm => wgpu::TextureFormat::Rg16Snorm,
        TextureFormat::Rg16Uint => wgpu::TextureFormat::Rg16Uint,
        TextureFormat::Rg16Sint => wgpu::TextureFormat::Rg16Sint,
        TextureFormat::Rg16Float => wgpu::TextureFormat::Rg16Float,
        TextureFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Rgba8Snorm => wgpu::TextureFormat::Rgba8Snorm,
        TextureFormat::Rgba8Uint => wgpu::TextureFormat::Rgba8Uint,
        TextureFormat::Rgba8Sint => wgpu::TextureFormat::Rgba8Sint,
        TextureFormat::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
        TextureFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgb9e5Ufloat => wgpu::TextureFormat::Rgb9e5Ufloat,
        TextureFormat::Rgb10a2Uint => wgpu::TextureFormat::Rgb10a2Uint,
        TextureFormat::Rgb10a2Unorm => wgpu::TextureFormat::Rgb10a2Unorm,
        TextureFormat::Rg11b10Ufloat => wgpu::TextureFormat::Rg11b10Ufloat,
        TextureFormat::Rg32Uint => wgpu::TextureFormat::Rg32Uint,
        TextureFormat::Rg32Sint => wgpu::TextureFormat::Rg32Sint,
        TextureFormat::Rg32Float => wgpu::TextureFormat::Rg32Float,
        TextureFormat::Rgba16Unorm => wgpu::TextureFormat::Rgba16Unorm,
        TextureFormat::Rgba16Snorm => wgpu::TextureFormat::Rgba16Snorm,
        TextureFormat::Rgba16Uint => wgpu::TextureFormat::Rgba16Uint,
        TextureFormat::Rgba16Sint => wgpu::TextureFormat::Rgba16Sint,
        TextureFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
        TextureFormat::Rgba32Uint => wgpu::TextureFormat::Rgba32Uint,
        TextureFormat::Rgba32Sint => wgpu::TextureFormat::Rgba32Sint,
        TextureFormat::Rgba32Float => wgpu::TextureFormat::Rgba32Float,
        TextureFormat::Stencil8 => wgpu::TextureFormat::Stencil8,
        TextureFormat::Depth16Unorm => wgpu::TextureFormat::Depth16Unorm,
        TextureFormat::Depth24Plus => wgpu::TextureFormat::Depth24Plus,
        TextureFormat::Depth24PlusStencil8 => wgpu::TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32Float => wgpu::TextureFormat::Depth32Float,
        TextureFormat::Depth32FloatStencil8 => wgpu::TextureFormat::Depth32FloatStencil8,
        TextureFormat::Bc1RgbaUnorm => wgpu::TextureFormat::Bc1RgbaUnorm,
        TextureFormat::Bc1RgbaUnormSrgb => wgpu::TextureFormat::Bc1RgbaUnormSrgb,
        TextureFormat::Bc2RgbaUnorm => wgpu::TextureFormat::Bc2RgbaUnorm,
        TextureFormat::Bc2RgbaUnormSrgb => wgpu::TextureFormat::Bc2RgbaUnormSrgb,
        TextureFormat::Bc3RgbaUnorm => wgpu::TextureFormat::Bc3RgbaUnorm,
        TextureFormat::Bc3RgbaUnormSrgb => wgpu::TextureFormat::Bc3RgbaUnormSrgb,
        TextureFormat::Bc4RUnorm => wgpu::TextureFormat::Bc4RUnorm,
        TextureFormat::Bc4RSnorm => wgpu::TextureFormat::Bc4RSnorm,
        TextureFormat::Bc5RgUnorm => wgpu::TextureFormat::Bc5RgUnorm,
        TextureFormat::Bc5RgSnorm => wgpu::TextureFormat::Bc5RgSnorm,
        TextureFormat::Bc6hRgbUfloat => wgpu::TextureFormat::Bc6hRgbUfloat,
        TextureFormat::Bc6hRgbFloat => wgpu::TextureFormat::Bc6hRgbFloat,
        TextureFormat::Bc7RgbaUnorm => wgpu::TextureFormat::Bc7RgbaUnorm,
        TextureFormat::Bc7RgbaUnormSrgb => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
        TextureFormat::Etc2Rgb8Unorm => wgpu::TextureFormat::Etc2Rgb8Unorm,
        TextureFormat::Etc2Rgb8UnormSrgb => wgpu::TextureFormat::Etc2Rgb8UnormSrgb,
        TextureFormat::Etc2Rgb8A1Unorm => wgpu::TextureFormat::Etc2Rgb8A1Unorm,
        TextureFormat::Etc2Rgb8A1UnormSrgb => wgpu::TextureFormat::Etc2Rgb8A1UnormSrgb,
        TextureFormat::Etc2Rgba8Unorm => wgpu::TextureFormat::Etc2Rgba8Unorm,
        TextureFormat::Etc2Rgba8UnormSrgb => wgpu::TextureFormat::Etc2Rgba8UnormSrgb,
        TextureFormat::EacR11Unorm => wgpu::TextureFormat::EacR11Unorm,
        TextureFormat::EacR11Snorm => wgpu::TextureFormat::EacR11Snorm,
        TextureFormat::EacRg11Unorm => wgpu::TextureFormat::EacRg11Unorm,
        TextureFormat::EacRg11Snorm => wgpu::TextureFormat::EacRg11Snorm,
        TextureFormat::Astc4x4Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B4x4,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc4x4UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B4x4,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc5x4Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B5x4,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc5x4UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B5x4,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc5x5Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B5x5,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc5x5UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B5x5,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc6x5Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B6x5,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc6x5UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B6x5,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc6x6Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B6x6,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc6x6UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B6x6,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc8x5Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B8x5,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc8x5UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B8x5,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc8x6Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B8x6,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc8x6UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B8x6,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc8x8Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B8x8,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc8x8UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B8x8,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc10x5Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B10x5,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc10x5UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B10x5,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc10x6Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B10x6,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc10x6UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B10x6,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc10x8Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B10x8,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc10x8UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B10x8,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc10x10Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B10x10,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc10x10UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B10x10,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc12x10Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B12x10,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc12x10UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B12x10,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        TextureFormat::Astc12x12Unorm => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B12x12,
            channel: wgpu::AstcChannel::Unorm,
        },
        TextureFormat::Astc12x12UnormSrgb => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B12x12,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
    })
}

fn wire_texture_usage_to_wgpu(usage: u32) -> wgpu::TextureUsages {
    let mut out = wgpu::TextureUsages::empty();
    if (usage & texture_usage::COPY_SRC) != 0 {
        out |= wgpu::TextureUsages::COPY_SRC;
    }
    if (usage & texture_usage::COPY_DST) != 0 {
        out |= wgpu::TextureUsages::COPY_DST;
    }
    if (usage & texture_usage::TEXTURE_BINDING) != 0 {
        out |= wgpu::TextureUsages::TEXTURE_BINDING;
    }
    if (usage & texture_usage::STORAGE_BINDING) != 0 {
        out |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    if (usage & texture_usage::RENDER_ATTACHMENT) != 0 {
        out |= wgpu::TextureUsages::RENDER_ATTACHMENT;
    }
    if (usage & texture_usage::TRANSIENT_ATTACHMENT) != 0 {
        out |= wgpu::TextureUsages::TRANSIENT_ATTACHMENT;
    }
    out
}

fn wire_texture_dimension_to_wgpu(d: TextureDimension) -> wgpu::TextureDimension {
    match d {
        TextureDimension::D1 => wgpu::TextureDimension::D1,
        TextureDimension::D2 => wgpu::TextureDimension::D2,
        TextureDimension::D3 => wgpu::TextureDimension::D3,
    }
}

fn wire_texture_view_dimension_to_wgpu(d: TextureViewDimension) -> wgpu::TextureViewDimension {
    match d {
        TextureViewDimension::D1 => wgpu::TextureViewDimension::D1,
        TextureViewDimension::D2 => wgpu::TextureViewDimension::D2,
        TextureViewDimension::D2Array => wgpu::TextureViewDimension::D2Array,
        TextureViewDimension::Cube => wgpu::TextureViewDimension::Cube,
        TextureViewDimension::CubeArray => wgpu::TextureViewDimension::CubeArray,
        TextureViewDimension::D3 => wgpu::TextureViewDimension::D3,
    }
}

fn wire_texture_aspect_to_wgpu(a: TextureAspect) -> wgpu::TextureAspect {
    match a {
        TextureAspect::All => wgpu::TextureAspect::All,
        TextureAspect::StencilOnly => wgpu::TextureAspect::StencilOnly,
        TextureAspect::DepthOnly => wgpu::TextureAspect::DepthOnly,
    }
}

fn wire_address_mode_to_wgpu(m: AddressMode) -> wgpu::AddressMode {
    match m {
        AddressMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        AddressMode::Repeat => wgpu::AddressMode::Repeat,
        AddressMode::MirrorRepeat => wgpu::AddressMode::MirrorRepeat,
    }
}

fn wire_filter_mode_to_wgpu(m: FilterMode) -> wgpu::FilterMode {
    match m {
        FilterMode::Nearest => wgpu::FilterMode::Nearest,
        FilterMode::Linear => wgpu::FilterMode::Linear,
    }
}

fn wire_compare_function_to_wgpu(c: CompareFunction) -> wgpu::CompareFunction {
    match c {
        CompareFunction::Never => wgpu::CompareFunction::Never,
        CompareFunction::Less => wgpu::CompareFunction::Less,
        CompareFunction::Equal => wgpu::CompareFunction::Equal,
        CompareFunction::LessEqual => wgpu::CompareFunction::LessEqual,
        CompareFunction::Greater => wgpu::CompareFunction::Greater,
        CompareFunction::NotEqual => wgpu::CompareFunction::NotEqual,
        CompareFunction::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        CompareFunction::Always => wgpu::CompareFunction::Always,
    }
}

fn wire_primitive_topology_to_wgpu(t: PrimitiveTopology) -> wgpu::PrimitiveTopology {
    match t {
        PrimitiveTopology::PointList => wgpu::PrimitiveTopology::PointList,
        PrimitiveTopology::LineList => wgpu::PrimitiveTopology::LineList,
        PrimitiveTopology::LineStrip => wgpu::PrimitiveTopology::LineStrip,
        PrimitiveTopology::TriangleList => wgpu::PrimitiveTopology::TriangleList,
        PrimitiveTopology::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
    }
}

fn wire_index_format_to_wgpu(f: IndexFormat) -> wgpu::IndexFormat {
    match f {
        IndexFormat::Uint16 => wgpu::IndexFormat::Uint16,
        IndexFormat::Uint32 => wgpu::IndexFormat::Uint32,
    }
}

fn wire_front_face_to_wgpu(f: FrontFace) -> wgpu::FrontFace {
    match f {
        FrontFace::Ccw => wgpu::FrontFace::Ccw,
        FrontFace::Cw => wgpu::FrontFace::Cw,
    }
}

fn wire_cull_mode_to_wgpu(c: CullMode) -> Option<wgpu::Face> {
    match c {
        CullMode::None => None,
        CullMode::Front => Some(wgpu::Face::Front),
        CullMode::Back => Some(wgpu::Face::Back),
    }
}

fn wire_vertex_step_mode_to_wgpu(s: VertexStepMode) -> wgpu::VertexStepMode {
    match s {
        VertexStepMode::Vertex => wgpu::VertexStepMode::Vertex,
        VertexStepMode::Instance => wgpu::VertexStepMode::Instance,
    }
}

fn wire_vertex_format_to_wgpu(f: VertexFormat) -> wgpu::VertexFormat {
    match f {
        VertexFormat::Uint8 => wgpu::VertexFormat::Uint8,
        VertexFormat::Uint8x2 => wgpu::VertexFormat::Uint8x2,
        VertexFormat::Uint8x4 => wgpu::VertexFormat::Uint8x4,
        VertexFormat::Sint8 => wgpu::VertexFormat::Sint8,
        VertexFormat::Sint8x2 => wgpu::VertexFormat::Sint8x2,
        VertexFormat::Sint8x4 => wgpu::VertexFormat::Sint8x4,
        VertexFormat::Unorm8 => wgpu::VertexFormat::Unorm8,
        VertexFormat::Unorm8x2 => wgpu::VertexFormat::Unorm8x2,
        VertexFormat::Unorm8x4 => wgpu::VertexFormat::Unorm8x4,
        VertexFormat::Snorm8 => wgpu::VertexFormat::Snorm8,
        VertexFormat::Snorm8x2 => wgpu::VertexFormat::Snorm8x2,
        VertexFormat::Snorm8x4 => wgpu::VertexFormat::Snorm8x4,
        VertexFormat::Uint16 => wgpu::VertexFormat::Uint16,
        VertexFormat::Uint16x2 => wgpu::VertexFormat::Uint16x2,
        VertexFormat::Uint16x4 => wgpu::VertexFormat::Uint16x4,
        VertexFormat::Sint16 => wgpu::VertexFormat::Sint16,
        VertexFormat::Sint16x2 => wgpu::VertexFormat::Sint16x2,
        VertexFormat::Sint16x4 => wgpu::VertexFormat::Sint16x4,
        VertexFormat::Unorm16 => wgpu::VertexFormat::Unorm16,
        VertexFormat::Unorm16x2 => wgpu::VertexFormat::Unorm16x2,
        VertexFormat::Unorm16x4 => wgpu::VertexFormat::Unorm16x4,
        VertexFormat::Snorm16 => wgpu::VertexFormat::Snorm16,
        VertexFormat::Snorm16x2 => wgpu::VertexFormat::Snorm16x2,
        VertexFormat::Snorm16x4 => wgpu::VertexFormat::Snorm16x4,
        VertexFormat::Float16 => wgpu::VertexFormat::Float16,
        VertexFormat::Float16x2 => wgpu::VertexFormat::Float16x2,
        VertexFormat::Float16x4 => wgpu::VertexFormat::Float16x4,
        VertexFormat::Float32 => wgpu::VertexFormat::Float32,
        VertexFormat::Float32x2 => wgpu::VertexFormat::Float32x2,
        VertexFormat::Float32x3 => wgpu::VertexFormat::Float32x3,
        VertexFormat::Float32x4 => wgpu::VertexFormat::Float32x4,
        VertexFormat::Uint32 => wgpu::VertexFormat::Uint32,
        VertexFormat::Uint32x2 => wgpu::VertexFormat::Uint32x2,
        VertexFormat::Uint32x3 => wgpu::VertexFormat::Uint32x3,
        VertexFormat::Uint32x4 => wgpu::VertexFormat::Uint32x4,
        VertexFormat::Sint32 => wgpu::VertexFormat::Sint32,
        VertexFormat::Sint32x2 => wgpu::VertexFormat::Sint32x2,
        VertexFormat::Sint32x3 => wgpu::VertexFormat::Sint32x3,
        VertexFormat::Sint32x4 => wgpu::VertexFormat::Sint32x4,
        VertexFormat::Unorm10_10_10_2 => wgpu::VertexFormat::Unorm10_10_10_2,
        VertexFormat::Unorm8x4Bgra => wgpu::VertexFormat::Unorm8x4Bgra,
        VertexFormat::Snorm10_10_10_2 => wgpu::VertexFormat::Snorm10_10_10_2,
    }
}

fn wire_stencil_face_to_wgpu(f: StencilFaceStateDesc) -> wgpu::StencilFaceState {
    let map_op = |op: StencilOperation| match op {
        StencilOperation::Keep => wgpu::StencilOperation::Keep,
        StencilOperation::Zero => wgpu::StencilOperation::Zero,
        StencilOperation::Replace => wgpu::StencilOperation::Replace,
        StencilOperation::Invert => wgpu::StencilOperation::Invert,
        StencilOperation::IncrementClamp => wgpu::StencilOperation::IncrementClamp,
        StencilOperation::DecrementClamp => wgpu::StencilOperation::DecrementClamp,
        StencilOperation::IncrementWrap => wgpu::StencilOperation::IncrementWrap,
        StencilOperation::DecrementWrap => wgpu::StencilOperation::DecrementWrap,
    };
    wgpu::StencilFaceState {
        compare: wire_compare_function_to_wgpu(f.compare),
        fail_op: map_op(f.fail_op),
        depth_fail_op: map_op(f.depth_fail_op),
        pass_op: map_op(f.pass_op),
    }
}

fn wire_blend_state_to_wgpu(b: BlendStateDesc) -> wgpu::BlendState {
    let map_comp = |c: BlendComponentDesc| wgpu::BlendComponent {
        operation: match c.operation {
            BlendOperation::Add => wgpu::BlendOperation::Add,
            BlendOperation::Subtract => wgpu::BlendOperation::Subtract,
            BlendOperation::ReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
            BlendOperation::Min => wgpu::BlendOperation::Min,
            BlendOperation::Max => wgpu::BlendOperation::Max,
        },
        src_factor: wire_blend_factor_to_wgpu(c.src_factor),
        dst_factor: wire_blend_factor_to_wgpu(c.dst_factor),
    };
    wgpu::BlendState {
        color: map_comp(b.color),
        alpha: map_comp(b.alpha),
    }
}

fn wire_blend_factor_to_wgpu(f: BlendFactor) -> wgpu::BlendFactor {
    match f {
        BlendFactor::Zero => wgpu::BlendFactor::Zero,
        BlendFactor::One => wgpu::BlendFactor::One,
        BlendFactor::Src => wgpu::BlendFactor::Src,
        BlendFactor::OneMinusSrc => wgpu::BlendFactor::OneMinusSrc,
        BlendFactor::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
        BlendFactor::Dst => wgpu::BlendFactor::Dst,
        BlendFactor::OneMinusDst => wgpu::BlendFactor::OneMinusDst,
        BlendFactor::DstAlpha => wgpu::BlendFactor::DstAlpha,
        BlendFactor::OneMinusDstAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
        BlendFactor::SrcAlphaSaturated => wgpu::BlendFactor::SrcAlphaSaturated,
        BlendFactor::Constant => wgpu::BlendFactor::Constant,
        BlendFactor::OneMinusConstant => wgpu::BlendFactor::OneMinusConstant,
        BlendFactor::Src1 => wgpu::BlendFactor::Src1,
        BlendFactor::OneMinusSrc1 => wgpu::BlendFactor::OneMinusSrc1,
        BlendFactor::Src1Alpha => wgpu::BlendFactor::Src1Alpha,
        BlendFactor::OneMinusSrc1Alpha => wgpu::BlendFactor::OneMinusSrc1Alpha,
    }
}

fn wire_color_write_to_wgpu(mask: u32) -> wgpu::ColorWrites {
    wgpu::ColorWrites::from_bits_truncate(mask)
}

fn wire_load_op_to_wgpu_color(op: LoadOp, clear: libwebgpu_wire::Color) -> wgpu::LoadOp<wgpu::Color> {
    match op {
        LoadOp::Load => wgpu::LoadOp::Load,
        LoadOp::Clear => wgpu::LoadOp::Clear(wgpu::Color {
            r: clear.r,
            g: clear.g,
            b: clear.b,
            a: clear.a,
        }),
    }
}

fn wire_store_op_to_wgpu(op: StoreOp) -> wgpu::StoreOp {
    match op {
        StoreOp::Store => wgpu::StoreOp::Store,
        StoreOp::Discard => wgpu::StoreOp::Discard,
    }
}

fn estimate_texture_byte_size(desc: &TextureDesc) -> u64 {
    let (bw, bh) = desc.format.block_dimensions();
    let bpb = u64::from(desc.format.bytes_per_block());
    let mut total: u64 = 0;
    let layers = if desc.dimension == TextureDimension::D3 {
        1
    } else {
        u64::from(desc.size.depth_or_array_layers.max(1))
    };
    for mip in 0..desc.mip_level_count.max(1) {
        let w = (desc.size.width >> mip).max(1);
        let h = if desc.dimension == TextureDimension::D1 {
            1
        } else {
            (desc.size.height >> mip).max(1)
        };
        let d = if desc.dimension == TextureDimension::D3 {
            (desc.size.depth_or_array_layers >> mip).max(1)
        } else {
            1
        };
        let bx = u64::from(w.div_ceil(bw));
        let by = u64::from(h.div_ceil(bh));
        let mip_bytes = bx
            .saturating_mul(by)
            .saturating_mul(u64::from(d))
            .saturating_mul(layers)
            .saturating_mul(bpb)
            .saturating_mul(u64::from(desc.sample_count.max(1)));
        total = total.saturating_add(mip_bytes);
    }
    total.max(64)
}

fn f16_bits_to_u8(bits: u16) -> u8 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let f = if exp == 0 {
        if frac == 0 {
            0.0f32
        } else {
            let val = (frac as f32) / 1024.0 * 2.0f32.powi(-14);
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        0.0f32
    } else {
        let f32_bits = (sign << 31) | ((exp + 112) << 23) | (frac << 13);
        f32::from_bits(f32_bits)
    };
    (f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn wire_shader_stage_to_wgpu(visibility: u32) -> wgpu::ShaderStages {
    let mut out = wgpu::ShaderStages::empty();
    if (visibility & shader_stage::VERTEX) != 0 {
        out |= wgpu::ShaderStages::VERTEX;
    }
    if (visibility & shader_stage::FRAGMENT) != 0 {
        out |= wgpu::ShaderStages::FRAGMENT;
    }
    if (visibility & shader_stage::COMPUTE) != 0 {
        out |= wgpu::ShaderStages::COMPUTE;
    }
    out
}

fn wire_swizzle_to_wgpu(s: [u8; 4]) -> Result<wgpu::TextureComponentSwizzle, String> {
    let map_comp = |b: u8| -> Result<wgpu::ComponentSwizzle, String> {
        match b {
            b'r' => Ok(wgpu::ComponentSwizzle::R),
            b'g' => Ok(wgpu::ComponentSwizzle::G),
            b'b' => Ok(wgpu::ComponentSwizzle::B),
            b'a' => Ok(wgpu::ComponentSwizzle::A),
            b'0' => Ok(wgpu::ComponentSwizzle::Zero),
            b'1' => Ok(wgpu::ComponentSwizzle::One),
            _ => Err(format!("Invalid texture component swizzle byte 0x{b:02x}")),
        }
    };
    Ok(wgpu::TextureComponentSwizzle {
        r: map_comp(s[0])?,
        g: map_comp(s[1])?,
        b: map_comp(s[2])?,
        a: map_comp(s[3])?,
    })
}

fn parse_wgpu_texture_format(name: &str) -> Option<wgpu::TextureFormat> {
    TextureFormat::from_webgpu_str(name).and_then(wire_texture_format_to_wgpu)
}

fn wgpu_limits_to_wire(l: &wgpu::Limits) -> WebGpuLimits {
    WebGpuLimits {
        max_texture_dimension_1d: l.max_texture_dimension_1d,
        max_texture_dimension_2d: l.max_texture_dimension_2d,
        max_texture_dimension_3d: l.max_texture_dimension_3d,
        max_texture_array_layers: l.max_texture_array_layers,
        max_bind_groups: l.max_bind_groups,
        max_bind_groups_plus_vertex_buffers: l.max_bind_groups.saturating_add(l.max_vertex_buffers).max(24),
        max_bindings_per_bind_group: l.max_bindings_per_bind_group.min(1000),
        max_dynamic_uniform_buffers_per_pipeline_layout: l.max_dynamic_uniform_buffers_per_pipeline_layout,
        max_dynamic_storage_buffers_per_pipeline_layout: l.max_dynamic_storage_buffers_per_pipeline_layout,
        max_sampled_textures_per_shader_stage: l.max_sampled_textures_per_shader_stage,
        max_samplers_per_shader_stage: l.max_samplers_per_shader_stage,
        max_storage_buffers_per_shader_stage: l.max_storage_buffers_per_shader_stage,
        max_storage_textures_per_shader_stage: l.max_storage_textures_per_shader_stage,
        max_uniform_buffers_per_shader_stage: l.max_uniform_buffers_per_shader_stage,
        max_uniform_buffer_binding_size: l.max_uniform_buffer_binding_size,
        max_storage_buffer_binding_size: l.max_storage_buffer_binding_size.min(2 * 1024 * 1024 * 1024),
        min_uniform_buffer_offset_alignment: l.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: l.min_storage_buffer_offset_alignment,
        max_vertex_buffers: l.max_vertex_buffers,
        max_buffer_size: l.max_buffer_size.min(2 * 1024 * 1024 * 1024),
        max_vertex_attributes: l.max_vertex_attributes,
        max_vertex_buffer_array_stride: l.max_vertex_buffer_array_stride,
        max_inter_stage_shader_variables: l.max_inter_stage_shader_variables.max(16),
        max_color_attachments: l.max_color_attachments,
        max_color_attachment_bytes_per_sample: l.max_color_attachment_bytes_per_sample,
        max_compute_workgroup_storage_size: l.max_compute_workgroup_storage_size,
        max_compute_invocations_per_workgroup: l.max_compute_invocations_per_workgroup,
        max_compute_workgroup_size_x: l.max_compute_workgroup_size_x,
        max_compute_workgroup_size_y: l.max_compute_workgroup_size_y,
        max_compute_workgroup_size_z: l.max_compute_workgroup_size_z,
        max_compute_workgroups_per_dimension: l.max_compute_workgroups_per_dimension,
        max_immediate_size: 0,
        max_storage_buffers_in_vertex_stage: l.max_storage_buffers_in_vertex_stage,
        max_storage_buffers_in_fragment_stage: l.max_storage_buffers_in_fragment_stage,
        max_storage_textures_in_vertex_stage: l.max_storage_textures_in_vertex_stage,
        max_storage_textures_in_fragment_stage: l.max_storage_textures_in_fragment_stage,
    }
}

fn wire_limits_to_wgpu(l: &WebGpuLimits, adapter_base: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_texture_dimension_1d: l.max_texture_dimension_1d,
        max_texture_dimension_2d: l.max_texture_dimension_2d,
        max_texture_dimension_3d: l.max_texture_dimension_3d,
        max_texture_array_layers: l.max_texture_array_layers,
        max_bind_groups: l.max_bind_groups,
        max_bindings_per_bind_group: l.max_bindings_per_bind_group.min(1000),
        max_dynamic_uniform_buffers_per_pipeline_layout: l.max_dynamic_uniform_buffers_per_pipeline_layout,
        max_dynamic_storage_buffers_per_pipeline_layout: l.max_dynamic_storage_buffers_per_pipeline_layout,
        max_sampled_textures_per_shader_stage: l.max_sampled_textures_per_shader_stage,
        max_samplers_per_shader_stage: l.max_samplers_per_shader_stage,
        max_storage_buffers_per_shader_stage: l.max_storage_buffers_per_shader_stage,
        max_storage_textures_per_shader_stage: l.max_storage_textures_per_shader_stage,
        max_uniform_buffers_per_shader_stage: l.max_uniform_buffers_per_shader_stage,
        max_uniform_buffer_binding_size: l.max_uniform_buffer_binding_size,
        max_storage_buffer_binding_size: l.max_storage_buffer_binding_size.min(2 * 1024 * 1024 * 1024),
        min_uniform_buffer_offset_alignment: l.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: l.min_storage_buffer_offset_alignment,
        max_vertex_buffers: l.max_vertex_buffers,
        max_buffer_size: l.max_buffer_size.min(2 * 1024 * 1024 * 1024),
        max_vertex_attributes: l.max_vertex_attributes,
        max_vertex_buffer_array_stride: l.max_vertex_buffer_array_stride,
        max_inter_stage_shader_variables: l.max_inter_stage_shader_variables,
        max_color_attachments: l.max_color_attachments,
        max_color_attachment_bytes_per_sample: l.max_color_attachment_bytes_per_sample,
        max_compute_workgroup_storage_size: l.max_compute_workgroup_storage_size,
        max_compute_invocations_per_workgroup: l.max_compute_invocations_per_workgroup,
        max_compute_workgroup_size_x: l.max_compute_workgroup_size_x,
        max_compute_workgroup_size_y: l.max_compute_workgroup_size_y,
        max_compute_workgroup_size_z: l.max_compute_workgroup_size_z,
        max_compute_workgroups_per_dimension: l.max_compute_workgroups_per_dimension,
        max_immediate_size: 0,
        max_storage_buffers_in_vertex_stage: l.max_storage_buffers_in_vertex_stage,
        max_storage_buffers_in_fragment_stage: l.max_storage_buffers_in_fragment_stage,
        max_storage_textures_in_vertex_stage: l.max_storage_textures_in_vertex_stage,
        max_storage_textures_in_fragment_stage: l.max_storage_textures_in_fragment_stage,
        ..adapter_base.clone()
    }
}

fn wgpu_error_to_payload(err: wgpu::Error) -> GpuErrorPayload {
    match err {
        wgpu::Error::OutOfMemory { source } => GpuErrorPayload {
            kind: GpuErrorKind::OutOfMemory,
            message: source.to_string(),
        },
        wgpu::Error::Validation { description, .. } => GpuErrorPayload {
            kind: GpuErrorKind::Validation,
            message: description,
        },
        wgpu::Error::Internal { description, .. } => GpuErrorPayload {
            kind: GpuErrorKind::Internal,
            message: description,
        },
    }
}

thread_local! {
    static SCOPED_WGPU_ERROR: std::cell::RefCell<Option<Option<GpuErrorPayload>>> = const { std::cell::RefCell::new(None) };
    static SLAB_COPY_SCRATCH: std::cell::RefCell<[u8; 65536]> = const { std::cell::RefCell::new([0u8; 65536]) };
}

struct ScopedErrorGuard {
    prev: Option<Option<GpuErrorPayload>>,
}

impl ScopedErrorGuard {
    fn enter() -> Self {
        let prev = SCOPED_WGPU_ERROR.with(|slot| slot.borrow_mut().replace(None));
        Self { prev }
    }

    fn take_error(&self) -> Option<GpuErrorPayload> {
        SCOPED_WGPU_ERROR.with(|slot| slot.borrow_mut().as_mut().and_then(Option::take))
    }
}

impl Drop for ScopedErrorGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        SCOPED_WGPU_ERROR.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Run a synchronous `wgpu::Device` closure while intercepting synchronous `wgpu-core` errors via
/// thread-local scoped capture on `on_uncaptured_error`, avoiding per-op `push_error_scope` + `block_on`.
fn run_scoped_wgpu_op<T>(_device: &wgpu::Device, op: impl FnOnce() -> T) -> Result<T, GpuErrorPayload> {
    let guard = ScopedErrorGuard::enter();
    let value = op();
    if let Some(err) = guard.take_error() {
        return Err(err);
    }
    Ok(value)
}

fn validate_buffer_usage_flags(usage: u32) -> Result<(), String> {
    if usage == 0 {
        return Err("GPUBufferDescriptor.usage must not be 0".to_owned());
    }
    if (usage & !buffer_usage::ALL_VALID) != 0 {
        return Err(format!("GPUBufferDescriptor.usage (0x{usage:x}) contains invalid bits"));
    }
    if (usage & buffer_usage::MAP_READ) != 0 && (usage & !(buffer_usage::MAP_READ | buffer_usage::COPY_DST)) != 0 {
        return Err("GPUBuffer with MAP_READ usage may only combine with COPY_DST".to_owned());
    }
    if (usage & buffer_usage::MAP_WRITE) != 0 && (usage & !(buffer_usage::MAP_WRITE | buffer_usage::COPY_SRC)) != 0 {
        return Err("GPUBuffer with MAP_WRITE usage may only combine with COPY_SRC".to_owned());
    }
    Ok(())
}

impl RuntimeInner {
    fn record_device_error(
        &mut self,
        client_id: ClientId,
        device_id: DeviceId,
        error: GpuErrorPayload,
    ) -> Option<RuntimeEvent> {
        let client = self.clients.get_mut(&client_id)?;
        let device = client.devices.get_mut(&device_id)?;
        if device.is_lost {
            return None;
        }
        for scope in device.error_scopes.iter_mut().rev() {
            if error.kind.matches_filter(scope.filter) {
                if scope.captured.is_none() {
                    scope.captured = Some(error);
                }
                return None;
            }
        }
        Some(RuntimeEvent::UncapturedError {
            client_id,
            device_id,
            error,
        })
    }

    fn mark_device_lost(
        &mut self,
        client_id: ClientId,
        device_id: DeviceId,
        reason: DeviceLostReason,
        message: String,
    ) -> Vec<RuntimeEvent> {
        let mut events = Vec::new();
        let Some(client) = self.clients.get_mut(&client_id) else {
            return events;
        };
        let Some(dev) = client.devices.get_mut(&device_id) else {
            return events;
        };
        if dev.is_lost {
            return events;
        }
        dev.is_lost = true;
        if let Some(wgpu_dev) = dev.device.take() {
            wgpu_dev.destroy();
        }
        dev.queue = None;

        // Abort any pending buffer maps on this device so promises never hang on device loss.
        for (&buffer_id, buf_rec) in &mut client.buffers {
            if let BufferRecord::Valid(vb) = buf_rec
                && vb.device_id == device_id
                && let ServerBufferMapState::Pending { request_id, .. } = vb.map_state
            {
                vb.map_generation.fetch_add(1, Ordering::SeqCst);
                vb.map_state = ServerBufferMapState::Unmapped;
                events.push(RuntimeEvent::MapAsyncComplete {
                    client_id,
                    request_id,
                    buffer_id,
                    status: MapAsyncStatus::DeviceLost,
                    error_message: message.clone(),
                });
            }
        }

        // Promptly reclaim all device GPU bytes and in-flight quotas.
        self.quotas.release_device(client_id, device_id);

        events.push(RuntimeEvent::DeviceLost {
            client_id,
            device_id,
            reason,
            message,
        });
        events
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestDeviceFailure {
    TypeError(String),
    OperationError(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CreatePipelineFailure {
    Validation(String),
    Internal(String),
}

impl WebGpuRuntime {
    pub fn new(event_sink: RuntimeEventSink) -> Self {
        Self::with_quota_config(MemoryQuotaConfig::default(), event_sink)
    }

    pub fn with_quota_config(quota_config: MemoryQuotaConfig, event_sink: RuntimeEventSink) -> Self {
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = target_backends();
        instance_desc.flags = wgpu::InstanceFlags::empty();
        let instance = wgpu::Instance::new(instance_desc);

        let runtime_sink = Arc::clone(&event_sink);
        let presenter_sink = Arc::clone(&event_sink);
        let inner = Arc::new(Mutex::new(RuntimeInner {
            clients: HashMap::new(),
            quotas: QuotaTracker::new(quota_config),
            event_sink,
        }));

        let poller = Arc::new(PollerControl {
            state: Mutex::new(PollerState {
                pending_devices: Vec::new(),
                pending_polls: Vec::new(),
                pending_destroys: Vec::new(),
            }),
            condvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });

        let poller_ctrl = Arc::clone(&poller);
        let poller_thread = thread::Builder::new()
            .name("webgpu-waiter".to_owned())
            .spawn(move || {
                loop {
                    let (devices, polls, destroys) = {
                        let mut guard = poller_ctrl.state.lock().unwrap();
                        while guard.pending_devices.is_empty()
                            && guard.pending_polls.is_empty()
                            && guard.pending_destroys.is_empty()
                            && !poller_ctrl.shutdown.load(Ordering::Acquire)
                        {
                            guard = poller_ctrl.condvar.wait(guard).unwrap();
                        }
                        if poller_ctrl.shutdown.load(Ordering::Acquire)
                            && guard.pending_devices.is_empty()
                            && guard.pending_polls.is_empty()
                            && guard.pending_destroys.is_empty()
                        {
                            break;
                        }
                        (
                            std::mem::take(&mut guard.pending_devices),
                            std::mem::take(&mut guard.pending_polls),
                            std::mem::take(&mut guard.pending_destroys),
                        )
                    };
                    // Drain deferred destroys before entering `wait_indefinitely()` so `Buffer::destroy()` /
                    // `Texture::destroy()` do not contend for `wgpu-core`'s `snatchable_lock` against this thread.
                    for resource in destroys {
                        match resource {
                            DeferredDestroy::Buffer(buf) => buf.destroy(),
                            DeferredDestroy::Texture(tex) => tex.destroy(),
                            DeferredDestroy::DropResource(res) => drop(res),
                        }
                    }
                    for dev in polls {
                        if !devices.contains(&dev) {
                            let _ = dev.poll(wgpu::PollType::Poll);
                        }
                    }
                    for dev in devices {
                        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
                    }
                }
            })
            .ok();

        let presenter = Arc::new(PresenterControl {
            queue: Mutex::new(VecDeque::new()),
            condvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });
        let presenter_ctrl = Arc::clone(&presenter);
        let presenter_thread = thread::Builder::new()
            .name("webgpu-presenter".to_owned())
            .spawn(move || {
                loop {
                    let work = {
                        let mut guard = presenter_ctrl.queue.lock().unwrap();
                        while guard.is_empty() && !presenter_ctrl.shutdown.load(Ordering::Acquire) {
                            guard = presenter_ctrl.condvar.wait(guard).unwrap();
                        }
                        if guard.is_empty() && presenter_ctrl.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        guard.pop_front()
                    };
                    if let Some(work) = work {
                        Self::execute_present_work(work, &presenter_sink);
                    }
                }
            })
            .ok();

        Self {
            instance,
            inner,
            event_sink: runtime_sink,
            poller,
            poller_thread,
            presenter,
            presenter_thread,
        }
    }

    fn execute_present_work(work: PresentWork, event_sink: &RuntimeEventSink) {
        match work {
            #[cfg(target_os = "macos")]
            PresentWork::WaitMetalScheduled {
                client_id,
                request_id,
                fence,
            } => {
                fence.wait_until_scheduled();
                event_sink(RuntimeEvent::CanvasTexturePresented {
                    client_id,
                    request_id,
                    ok: true,
                });
            }
            PresentWork::FinishSlabCopy {
                client_id,
                request_id,
                staging,
                rx,
                width,
                height,
                format,
                aligned_bpr,
                slab,
                dst_bytes_per_row,
            } => {
                let ok = matches!(rx.recv(), Ok(Ok(())))
                    && Self::copy_mapped_staging_to_slab(
                        &staging,
                        width,
                        height,
                        format,
                        aligned_bpr,
                        &slab,
                        dst_bytes_per_row,
                    );
                drop(staging);
                event_sink(RuntimeEvent::CanvasTexturePresented {
                    client_id,
                    request_id,
                    ok,
                });
            }
            PresentWork::EmitImmediate {
                client_id,
                request_id,
                ok,
            } => {
                event_sink(RuntimeEvent::CanvasTexturePresented {
                    client_id,
                    request_id,
                    ok,
                });
            }
            PresentWork::Barrier(tx) => {
                let _ = tx.send(());
            }
        }
    }

    fn schedule_device_wait(&self, device: wgpu::Device) {
        let mut state = self.poller.state.lock().unwrap();
        if !state.pending_devices.contains(&device) {
            state.pending_devices.push(device);
            drop(state);
            self.poller.condvar.notify_one();
        }
    }

    fn schedule_device_poll(&self, device: wgpu::Device) {
        if self.poller_thread.is_none() {
            let _ = device.poll(wgpu::PollType::Poll);
            return;
        }
        let mut state = self.poller.state.lock().unwrap();
        if !state.pending_polls.contains(&device) && !state.pending_devices.contains(&device) {
            state.pending_polls.push(device);
            drop(state);
            self.poller.condvar.notify_one();
        }
    }

    fn schedule_deferred_destroy(&self, resource: DeferredDestroy) {
        if self.poller_thread.is_none() {
            match resource {
                DeferredDestroy::Buffer(buf) => buf.destroy(),
                DeferredDestroy::Texture(tex) => tex.destroy(),
                DeferredDestroy::DropResource(res) => drop(res),
            }
            return;
        }
        let mut state = self.poller.state.lock().unwrap();
        state.pending_destroys.push(resource);
        drop(state);
        self.poller.condvar.notify_one();
    }

    fn schedule_deferred_destroys(&self, resources: Vec<DeferredDestroy>, devices_to_poll: Vec<wgpu::Device>) {
        if resources.is_empty() && devices_to_poll.is_empty() {
            return;
        }
        if self.poller_thread.is_none() {
            for resource in resources {
                match resource {
                    DeferredDestroy::Buffer(buf) => buf.destroy(),
                    DeferredDestroy::Texture(tex) => tex.destroy(),
                    DeferredDestroy::DropResource(res) => drop(res),
                }
            }
            for dev in devices_to_poll {
                let _ = dev.poll(wgpu::PollType::Poll);
            }
            return;
        }
        let mut state = self.poller.state.lock().unwrap();
        state.pending_destroys.extend(resources);
        for dev in devices_to_poll {
            if !state.pending_polls.contains(&dev) && !state.pending_devices.contains(&dev) {
                state.pending_polls.push(dev);
            }
        }
        drop(state);
        self.poller.condvar.notify_one();
    }

    /// Reclaims server-side handles and `wgpu` resources whose JS wrappers were garbage-collected.
    pub fn release_resources(&self, client_id: ClientId, resources: &[(ResourceKind, u64)]) {
        if resources.is_empty() {
            return;
        }
        let mut deferred = Vec::with_capacity(resources.len());
        let mut affected_device_ids: Vec<DeviceId> = Vec::new();
        let mut events = Vec::new();
        let devices_to_poll = {
            let mut guard = self.inner.lock().unwrap();
            let mut quota_releases: Vec<(DeviceId, u64)> = Vec::new();
            let mut note_device = |dev_id: DeviceId| {
                if !affected_device_ids.contains(&dev_id) {
                    affected_device_ids.push(dev_id);
                }
            };
            if let Some(client) = guard.clients.get_mut(&client_id) {
                for &(kind, raw_id) in resources {
                    match kind {
                        ResourceKind::Buffer => {
                            if let Some(rec) = client.buffers.remove(&BufferId(raw_id))
                                && let BufferRecord::Valid(vb) = rec
                            {
                                client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                                if let ServerBufferMapState::Pending { request_id, .. } = vb.map_state {
                                    vb.map_generation.fetch_add(1, Ordering::SeqCst);
                                    events.push(RuntimeEvent::MapAsyncComplete {
                                        client_id,
                                        request_id,
                                        buffer_id: BufferId(raw_id),
                                        status: MapAsyncStatus::Aborted,
                                        error_message: "GPUBuffer was garbage collected".to_owned(),
                                    });
                                }
                                quota_releases.push((vb.device_id, vb.size));
                                note_device(vb.device_id);
                                deferred.push(DeferredDestroy::Buffer(vb.buffer));
                            }
                        }
                        ResourceKind::Texture => {
                            if let Some(rec) = client.textures.remove(&TextureId(raw_id))
                                && let TextureRecord::Valid(vt) = rec
                            {
                                client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                                quota_releases.push((vt.device_id, vt.byte_size));
                                note_device(vt.device_id);
                                deferred.push(DeferredDestroy::Texture(vt.texture));
                            }
                        }
                        ResourceKind::TextureView => {
                            if let Some(rec) = client.texture_views.remove(&TextureViewId(raw_id))
                                && let TextureViewRecord::Valid(vv) = rec
                            {
                                note_device(vv.device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(vv.view)));
                            }
                        }
                        ResourceKind::Sampler => {
                            if let Some(SamplerRecord::Valid { device_id, sampler }) =
                                client.samplers.remove(&SamplerId(raw_id))
                            {
                                note_device(device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(sampler)));
                            }
                        }
                        ResourceKind::BindGroupLayout => {
                            if let Some(BindGroupLayoutRecord::Valid { device_id, layout }) =
                                client.bind_group_layouts.remove(&BindGroupLayoutId(raw_id))
                            {
                                note_device(device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(layout)));
                            }
                        }
                        ResourceKind::PipelineLayout => {
                            if let Some(PipelineLayoutRecord::Valid { device_id, layout }) =
                                client.pipeline_layouts.remove(&PipelineLayoutId(raw_id))
                            {
                                note_device(device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(layout)));
                            }
                        }
                        ResourceKind::BindGroup => {
                            if let Some(BindGroupRecord::Valid {
                                device_id, bind_group, ..
                            }) = client.bind_groups.remove(&BindGroupId(raw_id))
                            {
                                note_device(device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(bind_group)));
                            }
                        }
                        ResourceKind::ShaderModule => {
                            if let Some(ShaderModuleRecord::Valid(sm)) =
                                client.shader_modules.remove(&ShaderModuleId(raw_id))
                            {
                                note_device(sm.device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(sm.module)));
                            }
                        }
                        ResourceKind::ComputePipeline => {
                            if let Some(ComputePipelineRecord::Valid { device_id, pipeline }) =
                                client.compute_pipelines.remove(&ComputePipelineId(raw_id))
                            {
                                note_device(device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(pipeline)));
                            }
                        }
                        ResourceKind::RenderPipeline => {
                            if let Some(RenderPipelineRecord::Valid { device_id, pipeline }) =
                                client.render_pipelines.remove(&RenderPipelineId(raw_id))
                            {
                                note_device(device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(pipeline)));
                            }
                        }
                        ResourceKind::QuerySet => {
                            if let Some(QuerySetRecord::Valid {
                                device_id, query_set, ..
                            }) = client.query_sets.remove(&QuerySetId(raw_id))
                            {
                                note_device(device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(query_set)));
                            }
                        }
                        ResourceKind::CommandBuffer => {
                            client.command_buffers.remove(&CommandBufferId(raw_id));
                        }
                        ResourceKind::RenderBundle => {
                            if let Some(RenderBundleRecord::Valid { device_id, bundle, .. }) =
                                client.render_bundles.remove(&RenderBundleId(raw_id))
                            {
                                note_device(device_id);
                                deferred.push(DeferredDestroy::DropResource(Box::new(bundle)));
                            }
                        }
                    }
                }
            }
            let devices_to_poll: Vec<wgpu::Device> = guard
                .clients
                .get(&client_id)
                .map(|client| {
                    affected_device_ids
                        .iter()
                        .filter_map(|dev_id| client.devices.get(dev_id).and_then(|d| d.device.clone()))
                        .collect()
                })
                .unwrap_or_default();
            for (dev_id, bytes) in quota_releases {
                guard.quotas.release_gpu_bytes(client_id, dev_id, bytes);
            }
            devices_to_poll
        };
        self.schedule_deferred_destroys(deferred, devices_to_poll);
        self.emit_events(events);
    }

    fn enqueue_present_work(&self, work: PresentWork) {
        if self.presenter_thread.is_none() {
            let sink = Arc::clone(&self.inner.lock().unwrap().event_sink);
            Self::execute_present_work(work, &sink);
            return;
        }
        let mut queue = self.presenter.queue.lock().unwrap();
        queue.push_back(work);
        drop(queue);
        self.presenter.condvar.notify_one();
    }

    fn flush_presenter(&self) {
        if self.presenter_thread.is_none() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let mut queue = self.presenter.queue.lock().unwrap();
        queue.push_back(PresentWork::Barrier(tx));
        drop(queue);
        self.presenter.condvar.notify_one();
        let _ = rx.recv();
    }

    fn emit_events(&self, events: Vec<RuntimeEvent>) {
        if events.is_empty() {
            return;
        }
        let sink = Arc::clone(&self.inner.lock().unwrap().event_sink);
        for ev in events {
            sink(ev);
        }
    }

    fn emit_single(&self, event: Option<RuntimeEvent>) {
        if let Some(ev) = event {
            let sink = Arc::clone(&self.inner.lock().unwrap().event_sink);
            sink(ev);
        }
    }

    pub fn set_client_quota_config(&self, client_id: ClientId, config: MemoryQuotaConfig) {
        self.inner.lock().unwrap().quotas.set_client_config(client_id, config);
    }

    pub fn quota_snapshot(&self, client_id: ClientId, device_id: DeviceId) -> MemoryQuotaSnapshot {
        self.inner.lock().unwrap().quotas.snapshot(client_id, device_id)
    }

    /// Reclaim every GPU device, buffer, pipeline, query set, and shared-memory slab for `client_id`
    /// on tab close, worker exit, or IPC disconnect.
    pub fn remove_client(&self, client_id: ClientId) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(mut table) = guard.clients.remove(&client_id) {
            for (_, mut dev) in table.devices.drain() {
                if let Some(wgpu_dev) = dev.device.take() {
                    wgpu_dev.destroy();
                }
            }
        }
        guard.quotas.release_client(client_id);
    }

    /// Register a shared-memory `AnonymousBuffer` slab for zero-copy upload (`writable_on_server = false`)
    /// or readback (`writable_on_server = true`).
    pub fn register_shared_slab(
        &self,
        client_id: ClientId,
        slab_id: SlabId,
        buffer: &AnonymousBuffer,
        writable_on_server: bool,
    ) -> Result<(), String> {
        let size = buffer.size();
        let mapping = if writable_on_server {
            SharedSlabMapping::ReadWrite(
                buffer
                    .map_read_write()
                    .map_err(|e| format!("Failed to map read-write shared slab: {e}"))?,
            )
        } else {
            SharedSlabMapping::ReadOnly(
                buffer
                    .map_read_only()
                    .map_err(|e| format!("Failed to map read-only shared slab: {e}"))?,
            )
        };

        let mut guard = self.inner.lock().unwrap();
        if let Some(existing) = guard.clients.get_mut(&client_id).and_then(|c| c.slabs.remove(&slab_id)) {
            let old_len = existing.lock().unwrap().byte_len();
            guard.quotas.release_slab_bytes(client_id, old_len);
        }
        guard
            .quotas
            .try_reserve_slab_bytes(client_id, size)
            .map_err(|e| e.describe())?;
        guard
            .clients
            .entry(client_id)
            .or_default()
            .slabs
            .insert(slab_id, Arc::new(Mutex::new(mapping)));
        Ok(())
    }

    pub fn unregister_shared_slab(&self, client_id: ClientId, slab_id: SlabId) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(removed) = guard.clients.get_mut(&client_id).and_then(|c| c.slabs.remove(&slab_id)) {
            let old_len = removed.lock().unwrap().byte_len();
            guard.quotas.release_slab_bytes(client_id, old_len);
        }
    }

    pub fn request_adapter(
        &self,
        client_id: ClientId,
        adapter_id: AdapterId,
        power_preference: PowerPreference,
        force_fallback_adapter: bool,
    ) -> Option<AdapterSummary> {
        let wgpu_pref = match power_preference {
            PowerPreference::None => wgpu::PowerPreference::None,
            PowerPreference::LowPower => wgpu::PowerPreference::LowPower,
            PowerPreference::HighPerformance => wgpu::PowerPreference::HighPerformance,
        };

        let adapter = pollster::block_on(self.instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu_pref,
            force_fallback_adapter,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .ok()?;

        let info = adapter.get_info();
        let is_fallback = matches!(info.device_type, wgpu::DeviceType::Cpu);
        if force_fallback_adapter && !is_fallback {
            return None;
        }

        let raw_limits = adapter.limits();
        let features_mask = wgpu_features_to_wire_mask(adapter.features());
        let vendor = match info.vendor {
            0x106b => "apple".to_owned(),
            0x10de => "nvidia".to_owned(),
            0x1002 => "amd".to_owned(),
            0x8086 => "intel".to_owned(),
            _ if info.backend == wgpu::Backend::Metal => "apple".to_owned(),
            other if other != 0 => format!("0x{other:04x}"),
            _ => "unknown".to_owned(),
        };
        let architecture = match info.backend {
            wgpu::Backend::Metal => "metal-3".to_owned(),
            wgpu::Backend::Vulkan => "vulkan".to_owned(),
            _ => format!("{:?}", info.backend).to_lowercase(),
        };
        let normalize_adapter_identifier = |raw: &str| -> String {
            let mut out = String::with_capacity(raw.len());
            let mut prev_dash = false;
            for ch in raw.chars() {
                if ch.is_ascii_alphanumeric() {
                    out.push(ch.to_ascii_lowercase());
                    prev_dash = false;
                } else if !out.is_empty() && !prev_dash {
                    out.push('-');
                    prev_dash = true;
                }
            }
            while out.ends_with('-') {
                out.pop();
            }
            out
        };
        let summary = AdapterSummary {
            vendor: normalize_adapter_identifier(&vendor),
            architecture: normalize_adapter_identifier(&architecture),
            device: normalize_adapter_identifier(&info.name),
            description: info.driver_info.clone(),
            backend_name: format!("{:?}", info.backend),
            subgroup_min_size: info.subgroup_min_size.max(4),
            subgroup_max_size: info.subgroup_max_size.max(32),
            is_fallback_adapter: is_fallback,
            features_mask,
            limits: wgpu_limits_to_wire(&raw_limits),
        };

        let mut guard = self.inner.lock().unwrap();
        guard.clients.entry(client_id).or_default().adapters.insert(
            adapter_id,
            AdapterRecord {
                adapter,
                summary: summary.clone(),
                consumed: false,
            },
        );
        Some(summary)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn request_device(
        &self,
        client_id: ClientId,
        adapter_id: AdapterId,
        device_id: DeviceId,
        queue_id: QueueId,
        label: &str,
        required_feature_names: &[String],
        required_limits: &[(String, u64)],
    ) -> Result<(u32, WebGpuLimits), RequestDeviceFailure> {
        let (wgpu_adapter, adapter_summary, was_consumed) = {
            let mut guard = self.inner.lock().unwrap();
            let adapter_rec = guard
                .clients
                .get_mut(&client_id)
                .and_then(|c| c.adapters.get_mut(&adapter_id))
                .ok_or_else(|| RequestDeviceFailure::OperationError("Unknown GPUAdapter handle".to_owned()))?;
            let was_consumed = adapter_rec.consumed;
            (adapter_rec.adapter.clone(), adapter_rec.summary.clone(), was_consumed)
        };

        // 1. Feature negotiation: per W3C WebGPU §5.2.2, unknown or unsupported features reject with TypeError.
        let mut enabled_features_mask = 0u32;
        for name in required_feature_names {
            let Some(bit) = features::bit_from_name(name) else {
                return Err(RequestDeviceFailure::TypeError(format!(
                    "Unknown GPUFeatureName '{name}'"
                )));
            };
            if (adapter_summary.features_mask & bit) == 0 {
                return Err(RequestDeviceFailure::TypeError(format!(
                    "Feature '{name}' is not supported by this GPUAdapter"
                )));
            }
            enabled_features_mask |= bit;
        }
        // Per W3C WebGPU §5.2.2, Core-capable adapters always enable "core-features-and-limits".
        enabled_features_mask |= adapter_summary.features_mask & features::CORE_FEATURES_AND_LIMITS;

        // 2. Limit negotiation: per W3C WebGPU §5.2.2, unknown/exceeded/misaligned limits reject with OperationError.
        let mut negotiated_limits = WebGpuLimits::default();
        // Clamp baseline defaults down if an unusual software adapter supports lower values.
        negotiated_limits.min_uniform_buffer_offset_alignment = negotiated_limits
            .min_uniform_buffer_offset_alignment
            .max(adapter_summary.limits.min_uniform_buffer_offset_alignment);
        negotiated_limits.min_storage_buffer_offset_alignment = negotiated_limits
            .min_storage_buffer_offset_alignment
            .max(adapter_summary.limits.min_storage_buffer_offset_alignment);

        for (limit_name, limit_val) in required_limits {
            negotiated_limits
                .apply_required_limit(limit_name, *limit_val, &adapter_summary.limits)
                .map_err(|(_, msg)| RequestDeviceFailure::OperationError(msg))?;
        }

        // 3. Per W3C WebGPU §5.2.2: if the adapter was already consumed by a prior requestDevice(),
        //    reject with OperationError.
        if was_consumed {
            return Err(RequestDeviceFailure::OperationError(
                "GPUAdapter was already consumed by a prior requestDevice() call".to_owned(),
            ));
        }

        // Mark adapter consumed before calling wgpu::Adapter::request_device.
        {
            let mut guard = self.inner.lock().unwrap();
            if let Some(rec) = guard
                .clients
                .get_mut(&client_id)
                .and_then(|c| c.adapters.get_mut(&adapter_id))
            {
                rec.consumed = true;
            }
        }

        let adapter_raw_limits = wgpu_adapter.limits();
        let adapter_features = wgpu_adapter.features();
        let mut required_features = wire_mask_to_wgpu_features(enabled_features_mask) & adapter_features;
        if (enabled_features_mask & features::SUBGROUPS) != 0 {
            required_features |=
                (wgpu::Features::SUBGROUP_BARRIER | wgpu::Features::SUBGROUP_VERTEX) & adapter_features;
        }
        required_features |= wgpu::Features::EXTERNAL_TEXTURE & adapter_features;
        let wgpu_desc = wgpu::DeviceDescriptor {
            label: (!label.is_empty()).then_some(label),
            required_features,
            required_limits: wire_limits_to_wgpu(&negotiated_limits, &adapter_raw_limits),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor::default(),
        };

        let (device, queue) = pollster::block_on(wgpu_adapter.request_device(&wgpu_desc))
            .map_err(|e| RequestDeviceFailure::OperationError(format!("Failed to create GPUDevice: {e}")))?;

        // Route asynchronous wgpu uncaptured errors & hardware device loss into our per-device state machine.
        let inner_for_err = Arc::clone(&self.inner);
        device.on_uncaptured_error(Arc::new(move |err| {
            let payload = wgpu_error_to_payload(err);
            let uncaptured = SCOPED_WGPU_ERROR.with(|slot| {
                let mut borrow = slot.borrow_mut();
                if let Some(ref mut target) = *borrow {
                    if target.is_none() {
                        *target = Some(payload);
                    }
                    None
                } else {
                    Some(payload)
                }
            });
            let Some(payload) = uncaptured else {
                return;
            };
            let (ev, sink) = {
                let mut guard = inner_for_err.lock().unwrap();
                let ev = guard.record_device_error(client_id, device_id, payload);
                let sink = Arc::clone(&guard.event_sink);
                (ev, sink)
            };
            if let Some(ev) = ev {
                sink(ev);
            }
        }));

        let inner_for_lost = Arc::clone(&self.inner);
        device.set_device_lost_callback(move |wgpu_reason, msg| {
            let reason = match wgpu_reason {
                wgpu::DeviceLostReason::Destroyed => DeviceLostReason::Destroyed,
                wgpu::DeviceLostReason::Unknown => DeviceLostReason::Unknown,
            };
            let (events, sink) = {
                let mut guard = inner_for_lost.lock().unwrap();
                let events = guard.mark_device_lost(client_id, device_id, reason, msg);
                let sink = Arc::clone(&guard.event_sink);
                (events, sink)
            };
            for ev in events {
                sink(ev);
            }
        });

        let mut guard = self.inner.lock().unwrap();
        let client = guard.clients.entry(client_id).or_default();
        client.queue_to_device.insert(queue_id, device_id);
        client.devices.insert(
            device_id,
            DeviceRecord {
                device: Some(device),
                queue: Some(queue),
                features_mask: enabled_features_mask,
                limits: negotiated_limits,
                is_lost: false,
                error_scopes: Vec::new(),
                active_waiters: Arc::new(AtomicU32::new(0)),
            },
        );
        Ok((enabled_features_mask, negotiated_limits))
    }

    pub fn destroy_device(&self, client_id: ClientId, device_id: DeviceId) {
        let events = {
            let mut guard = self.inner.lock().unwrap();
            guard.mark_device_lost(
                client_id,
                device_id,
                DeviceLostReason::Destroyed,
                "GPUDevice.destroy() called".to_owned(),
            )
        };
        self.emit_events(events);
    }

    /// Simulate an abrupt driver reset / GPU hang / panic recovery on `device_id` without tearing down other devices.
    pub fn force_lose_device(&self, client_id: ClientId, device_id: DeviceId, message: &str) {
        let events = {
            let mut guard = self.inner.lock().unwrap();
            guard.mark_device_lost(client_id, device_id, DeviceLostReason::Unknown, message.to_owned())
        };
        self.emit_events(events);
    }

    pub fn push_error_scope(&self, client_id: ClientId, device_id: DeviceId, filter: ErrorFilter) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(dev) = guard
            .clients
            .get_mut(&client_id)
            .and_then(|c| c.devices.get_mut(&device_id))
        {
            dev.error_scopes.push(ErrorScopeEntry { filter, captured: None });
        }
    }

    /// Returns `Err(EmptyErrorScopeStack)` if the error scope stack is empty (which rejects `popErrorScope()` with `OperationError`).
    pub fn pop_error_scope(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
    ) -> Result<Option<GpuErrorPayload>, EmptyErrorScopeStack> {
        let mut guard = self.inner.lock().unwrap();
        let Some(dev) = guard
            .clients
            .get_mut(&client_id)
            .and_then(|c| c.devices.get_mut(&device_id))
        else {
            return Err(EmptyErrorScopeStack);
        };
        let Some(top) = dev.error_scopes.pop() else {
            return Err(EmptyErrorScopeStack);
        };
        Ok(top.captured)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_buffer(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        buffer_id: BufferId,
        label: &str,
        size: u64,
        usage: u32,
        mapped_at_creation: bool,
    ) {
        let (wgpu_dev, max_buffer_size) = {
            let mut guard = self.inner.lock().unwrap();
            let Some(dev) = guard.clients.get(&client_id).and_then(|c| c.devices.get(&device_id)) else {
                return;
            };
            if dev.is_lost {
                let client = guard.clients.entry(client_id).or_default();
                if mapped_at_creation {
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                }
                client.buffers.insert(
                    buffer_id,
                    BufferRecord::Invalid {
                        device_id,
                        reason: "Device is lost".to_owned(),
                    },
                );
                return;
            }
            (dev.device.clone(), dev.limits.max_buffer_size)
        };

        let Some(wgpu_dev) = wgpu_dev else {
            return;
        };

        if mapped_at_creation && !size.is_multiple_of(4) {
            let ev = {
                let mut guard = self.inner.lock().unwrap();
                let client = guard.clients.entry(client_id).or_default();
                if mapped_at_creation {
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                }
                client.buffers.insert(
                    buffer_id,
                    BufferRecord::Invalid {
                        device_id,
                        reason: "mappedAtCreation requires buffer size to be a multiple of 4".to_owned(),
                    },
                );
                guard.record_device_error(
                    client_id,
                    device_id,
                    GpuErrorPayload {
                        kind: GpuErrorKind::Validation,
                        message: "mappedAtCreation requires buffer size to be a multiple of 4".to_owned(),
                    },
                )
            };
            self.emit_single(ev);
            return;
        }

        if let Err(reason) = validate_buffer_usage_flags(usage) {
            let ev = {
                let mut guard = self.inner.lock().unwrap();
                let client = guard.clients.entry(client_id).or_default();
                if mapped_at_creation {
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                }
                client.buffers.insert(
                    buffer_id,
                    BufferRecord::Invalid {
                        device_id,
                        reason: reason.clone(),
                    },
                );
                guard.record_device_error(
                    client_id,
                    device_id,
                    GpuErrorPayload {
                        kind: GpuErrorKind::Validation,
                        message: reason,
                    },
                )
            };
            self.emit_single(ev);
            return;
        }

        if size > max_buffer_size {
            let msg = format!("Buffer size ({size}) exceeds device maxBufferSize ({max_buffer_size})");
            let ev = {
                let mut guard = self.inner.lock().unwrap();
                let client = guard.clients.entry(client_id).or_default();
                if mapped_at_creation {
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                }
                client.buffers.insert(
                    buffer_id,
                    BufferRecord::Invalid {
                        device_id,
                        reason: msg.clone(),
                    },
                );
                guard.record_device_error(
                    client_id,
                    device_id,
                    GpuErrorPayload {
                        kind: GpuErrorKind::OutOfMemory,
                        message: msg,
                    },
                )
            };
            self.emit_single(ev);
            return;
        }

        // Reserve memory quota BEFORE allocating GPU memory.
        {
            let mut guard = self.inner.lock().unwrap();
            if let Err(quota_err) = guard.quotas.try_reserve_gpu_bytes(client_id, device_id, size) {
                let msg = quota_err.describe();
                let client = guard.clients.entry(client_id).or_default();
                if mapped_at_creation {
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                }
                client.buffers.insert(
                    buffer_id,
                    BufferRecord::Invalid {
                        device_id,
                        reason: msg.clone(),
                    },
                );
                let ev = guard.record_device_error(
                    client_id,
                    device_id,
                    GpuErrorPayload {
                        kind: GpuErrorKind::OutOfMemory,
                        message: msg,
                    },
                );
                drop(guard);
                self.emit_single(ev);
                return;
            }
        }

        let wgpu_usage = wire_buffer_usage_to_wgpu(usage);
        // `wgpu-core` zero-initializes buffers (including `mapped_at_creation` staging) prior to first use.
        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_buffer(&wgpu::BufferDescriptor {
                label: (!label.is_empty()).then_some(label),
                size: size.max(4),
                usage: wgpu_usage,
                mapped_at_creation,
            })
        });

        match created {
            Ok(buf) => {
                let mut guard = self.inner.lock().unwrap();
                let map_state = if mapped_at_creation {
                    ServerBufferMapState::Mapped {
                        mode: map_mode::WRITE,
                        offset: 0,
                        size,
                    }
                } else {
                    ServerBufferMapState::Unmapped
                };
                let client = guard.clients.entry(client_id).or_default();
                if mapped_at_creation {
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                }
                client.buffers.insert(
                    buffer_id,
                    BufferRecord::Valid(ValidBuffer {
                        device_id,
                        buffer: buf,
                        size,
                        usage,
                        map_state,
                        map_generation: Arc::new(AtomicU64::new(1)),
                        mapped_at_creation_pending_unmap: mapped_at_creation,
                    }),
                );
            }
            Err(err) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.quotas.release_gpu_bytes(client_id, device_id, size);
                    let client = guard.clients.entry(client_id).or_default();
                if mapped_at_creation {
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                }
                client.buffers.insert(
                        buffer_id,
                        BufferRecord::Invalid {
                            device_id,
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn map_buffer_async(
        &self,
        client_id: ClientId,
        request_id: u64,
        buffer_id: BufferId,
        mode: u32,
        offset: u64,
        size: u64,
        readback_slab: Option<(SlabId, u64)>,
    ) {
        let prep = {
            let mut guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get_mut(&client_id) else {
                return;
            };
            let slab_arc = readback_slab.and_then(|(sid, off)| client.slabs.get(&sid).cloned().map(|s| (s, off)));
            let Some(buf_rec) = client.buffers.get_mut(&buffer_id) else {
                return;
            };

            match buf_rec {
                BufferRecord::Invalid { device_id, reason } => {
                    let dev_id = *device_id;
                    let msg = format!("Cannot map invalid GPUBuffer: {reason}");
                    let err_ev = guard.record_device_error(
                        client_id,
                        dev_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: msg.clone(),
                        },
                    );
                    Err((
                        err_ev,
                        RuntimeEvent::MapAsyncComplete {
                            client_id,
                            request_id,
                            buffer_id,
                            status: MapAsyncStatus::ValidationError,
                            error_message: msg,
                        },
                    ))
                }
                BufferRecord::Destroyed { device_id, .. } => {
                    let dev_id = *device_id;
                    let msg = "Cannot map destroyed GPUBuffer".to_owned();
                    let err_ev = guard.record_device_error(
                        client_id,
                        dev_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: msg.clone(),
                        },
                    );
                    Err((
                        err_ev,
                        RuntimeEvent::MapAsyncComplete {
                            client_id,
                            request_id,
                            buffer_id,
                            status: MapAsyncStatus::ValidationError,
                            error_message: msg,
                        },
                    ))
                }
                BufferRecord::Valid(vb) => {
                    let dev_id = vb.device_id;
                    let wgpu_buf = vb.buffer.clone();
                    let buf_size = vb.size;
                    let buf_usage = vb.usage;
                    let cur_map_state = vb.map_state;
                    let map_gen_arc = Arc::clone(&vb.map_generation);

                    let (dev_is_lost, dev_wgpu_opt, active_waiters) = client
                        .devices
                        .get(&dev_id)
                        .map(|d| (d.is_lost, d.device.clone(), Some(Arc::clone(&d.active_waiters))))
                        .unwrap_or((true, None, None));

                    let Some(wgpu_dev_cl) = dev_wgpu_opt.filter(|_| !dev_is_lost) else {
                        return {
                            drop(guard);
                            self.emit_events(vec![RuntimeEvent::MapAsyncComplete {
                                client_id,
                                request_id,
                                buffer_id,
                                status: MapAsyncStatus::DeviceLost,
                                error_message: "GPUDevice is lost".to_owned(),
                            }]);
                        };
                    };
                    if cur_map_state != ServerBufferMapState::Unmapped {
                        let msg = "GPUBuffer is already mapped or pending mapping".to_owned();
                        let err_ev = guard.record_device_error(
                            client_id,
                            dev_id,
                            GpuErrorPayload {
                                kind: GpuErrorKind::Validation,
                                message: msg.clone(),
                            },
                        );
                        Err((
                            err_ev,
                            RuntimeEvent::MapAsyncComplete {
                                client_id,
                                request_id,
                                buffer_id,
                                status: MapAsyncStatus::ValidationError,
                                error_message: msg,
                            },
                        ))
                    } else {
                        let valid_mode = match mode {
                            map_mode::READ if (buf_usage & buffer_usage::MAP_READ) != 0 => Some(wgpu::MapMode::Read),
                            map_mode::WRITE if (buf_usage & buffer_usage::MAP_WRITE) != 0 => Some(wgpu::MapMode::Write),
                            _ => None,
                        };
                        let end = offset.checked_add(size);
                        let Some(valid_wgpu_mode) = valid_mode.filter(|_| {
                            offset.is_multiple_of(8) && size.is_multiple_of(4) && end.is_some_and(|e| e <= buf_size)
                        }) else {
                            let msg = format!(
                                "Invalid mapAsync arguments (mode=0x{mode:x}, offset={offset}, size={size}, buffer.size={buf_size}, usage=0x{buf_usage:x})"
                            );
                            let err_ev = guard.record_device_error(
                                client_id,
                                dev_id,
                                GpuErrorPayload {
                                    kind: GpuErrorKind::Validation,
                                    message: msg.clone(),
                                },
                            );
                            let mut evs = Vec::new();
                            if let Some(e) = err_ev {
                                evs.push(e);
                            }
                            evs.push(RuntimeEvent::MapAsyncComplete {
                                client_id,
                                request_id,
                                buffer_id,
                                status: MapAsyncStatus::ValidationError,
                                error_message: msg,
                            });
                            drop(guard);
                            self.emit_events(evs);
                            return;
                        };
                        if let Err(q_err) = guard.quotas.try_begin_in_flight_op(client_id, dev_id) {
                            let msg = q_err.describe();
                            let err_ev = guard.record_device_error(
                                client_id,
                                dev_id,
                                GpuErrorPayload {
                                    kind: GpuErrorKind::OutOfMemory,
                                    message: msg.clone(),
                                },
                            );
                            Err((
                                err_ev,
                                RuntimeEvent::MapAsyncComplete {
                                    client_id,
                                    request_id,
                                    buffer_id,
                                    status: MapAsyncStatus::ValidationError,
                                    error_message: msg,
                                },
                            ))
                        } else {
                            let generation = map_gen_arc.fetch_add(1, Ordering::SeqCst) + 1;
                            if let Some(client) = guard.clients.get_mut(&client_id) {
                                client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                                if let Some(BufferRecord::Valid(vb_mut)) = client.buffers.get_mut(&buffer_id) {
                                    vb_mut.map_state = ServerBufferMapState::Pending {
                                        request_id,
                                        generation,
                                        mode,
                                        offset,
                                        size,
                                    };
                                }
                            }
                            Ok((
                                dev_id,
                                wgpu_dev_cl,
                                wgpu_buf,
                                valid_wgpu_mode,
                                generation,
                                map_gen_arc,
                                slab_arc,
                                active_waiters.unwrap(),
                            ))
                        }
                    }
                }
            }
        };

        let (dev_id, wgpu_dev, wgpu_buf, wgpu_mode, expected_gen, map_gen_arc, slab_arc, active_waiters) = match prep {
            Ok(ok) => ok,
            Err((err_ev, complete_ev)) => {
                let mut evs = Vec::new();
                if let Some(e) = err_ev {
                    evs.push(e);
                }
                evs.push(complete_ev);
                self.emit_events(evs);
                return;
            }
        };

        if size == 0 {
            {
                let mut guard = self.inner.lock().unwrap();
                guard.quotas.finish_in_flight_op(client_id, dev_id);
                if map_gen_arc.load(Ordering::SeqCst) != expected_gen {
                    return;
                }
                if let Some(BufferRecord::Valid(vb)) = guard
                    .clients
                    .get_mut(&client_id)
                    .and_then(|c| c.buffers.get_mut(&buffer_id))
                {
                    vb.map_state = ServerBufferMapState::Mapped { mode, offset, size: 0 };
                }
            }
            self.emit_single(Some(RuntimeEvent::MapAsyncComplete {
                client_id,
                request_id,
                buffer_id,
                status: MapAsyncStatus::Success,
                error_message: String::new(),
            }));
            return;
        }

        let inner_cb = Arc::clone(&self.inner);
        let wgpu_buf_for_cb = wgpu_buf.clone();
        let completed_inline = Arc::new(AtomicBool::new(false));
        let completed_inline_cb = Arc::clone(&completed_inline);
        let active_waiters_cb = Arc::clone(&active_waiters);
        active_waiters.fetch_add(1, Ordering::AcqRel);
        wgpu_buf
            .slice(offset..offset + size)
            .map_async(wgpu_mode, move |map_res| {
                active_waiters_cb.fetch_sub(1, Ordering::AcqRel);
                completed_inline_cb.store(true, Ordering::Release);
                let mut should_copy_read = false;
                {
                    let mut guard = inner_cb.lock().unwrap();
                    guard.quotas.finish_in_flight_op(client_id, dev_id);
                    if map_gen_arc.load(Ordering::SeqCst) != expected_gen {
                        // Unmapped or destroyed before callback ran; AbortError was already emitted.
                        return;
                    }
                    if let Some(BufferRecord::Valid(vb)) = guard
                        .clients
                        .get_mut(&client_id)
                        .and_then(|c| c.buffers.get_mut(&buffer_id))
                    {
                        if map_res.is_ok() {
                            vb.map_state = ServerBufferMapState::Mapped { mode, offset, size };
                            should_copy_read = size > 0;
                        } else {
                            vb.map_state = ServerBufferMapState::Unmapped;
                        }
                    }
                }

                if should_copy_read
                    && let Some((slab, slab_off)) = &slab_arc
                    && let Ok(mapped_view) = wgpu_buf_for_cb.slice(offset..offset + size).get_mapped_range()
                {
                    let _ = slab.lock().unwrap().copy_from(*slab_off as usize, &mapped_view);
                }

                let (status, error_message) = match map_res {
                    Ok(()) => (MapAsyncStatus::Success, String::new()),
                    Err(e) => (MapAsyncStatus::ValidationError, e.to_string()),
                };
                let sink = Arc::clone(&inner_cb.lock().unwrap().event_sink);
                sink(RuntimeEvent::MapAsyncComplete {
                    client_id,
                    request_id,
                    buffer_id,
                    status,
                    error_message,
                });
            });

        let _ = wgpu_dev.poll(wgpu::PollType::Poll);
        if !completed_inline.load(Ordering::Acquire) {
            self.schedule_device_wait(wgpu_dev);
        }
    }

    /// Copy a mapped `MAP_READ` subrange out directly (used by FFI & Rust unit tests when no shared slab is attached).
    pub fn read_mapped_buffer(
        &self,
        client_id: ClientId,
        buffer_id: BufferId,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let wgpu_buf = {
            let guard = self.inner.lock().unwrap();
            let Some(BufferRecord::Valid(vb)) = guard.clients.get(&client_id).and_then(|c| c.buffers.get(&buffer_id))
            else {
                return Err("Buffer is not valid".to_owned());
            };
            let ServerBufferMapState::Mapped {
                mode,
                offset: map_off,
                size: map_sz,
            } = vb.map_state
            else {
                return Err("Buffer is not in mapped state".to_owned());
            };
            if mode != map_mode::READ {
                return Err("Buffer is not mapped for reading".to_owned());
            }
            let end = offset
                .checked_add(dst.len() as u64)
                .ok_or_else(|| "Read offset overflow".to_owned())?;
            if offset < map_off || end > map_off + map_sz {
                return Err("Read subrange outside active mapped window".to_owned());
            }
            vb.buffer.clone()
        };

        if !dst.is_empty() {
            let view = wgpu_buf
                .slice(offset..offset + dst.len() as u64)
                .get_mapped_range()
                .map_err(|e| format!("Failed to read mapped range: {e}"))?;
            dst.copy_from_slice(&view);
        }
        Ok(())
    }

    /// Flush written bytes (from a shared-memory upload slab or inline slice) and unmap `buffer_id`.
    /// If a `mapAsync` was pending, aborts it immediately with `MapAsyncStatus::Aborted`.
    pub fn unmap_buffer(
        &self,
        client_id: ClientId,
        buffer_id: BufferId,
        write_flush_slab: Option<(SlabId, u64, u64, u64)>, // (slab_id, slab_offset, buf_offset, size)
        write_flush_inline: Option<(u64, &[u8])>,          // (buf_offset, data)
    ) {
        let mut abort_event = None;
        let mut wgpu_to_unmap: Option<PendingUnmap> = None;

        {
            let mut guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get_mut(&client_id) else {
                return;
            };
            let slab_arc = write_flush_slab.and_then(|(sid, _, _, _)| client.slabs.get(&sid).cloned());
            let Some(BufferRecord::Valid(vb)) = client.buffers.get(&buffer_id) else {
                return;
            };
            let buf_dev_id = vb.device_id;
            let buf_usage = vb.usage;
            let dev_queue = client.devices.get(&buf_dev_id).and_then(|d| d.queue.clone());
            let Some(BufferRecord::Valid(vb)) = client.buffers.get_mut(&buffer_id) else {
                return;
            };
            match vb.map_state {
                ServerBufferMapState::Unmapped => {}
                ServerBufferMapState::Pending { request_id, .. } => {
                    vb.map_generation.fetch_add(1, Ordering::SeqCst);
                    vb.map_state = ServerBufferMapState::Unmapped;
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                    wgpu_to_unmap = Some(PendingUnmap {
                        buffer: vb.buffer.clone(),
                        mode: 0,
                        map_offset: 0,
                        map_size: 0,
                        slab: None,
                        queue_to_flush: None,
                    });
                    abort_event = Some(RuntimeEvent::MapAsyncComplete {
                        client_id,
                        request_id,
                        buffer_id,
                        status: MapAsyncStatus::Aborted,
                        error_message: "GPUBuffer was unmapped before mapAsync completed".to_owned(),
                    });
                }
                ServerBufferMapState::Mapped { mode, offset, size } => {
                    vb.map_generation.fetch_add(1, Ordering::SeqCst);
                    vb.map_state = ServerBufferMapState::Unmapped;
                    client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                    let was_mapped_at_creation = vb.mapped_at_creation_pending_unmap;
                    vb.mapped_at_creation_pending_unmap = false;
                    let needs_queue_flush = was_mapped_at_creation && (buf_usage & buffer_usage::MAP_WRITE) == 0;
                    if size > 0 || was_mapped_at_creation {
                        wgpu_to_unmap = Some(PendingUnmap {
                            buffer: vb.buffer.clone(),
                            mode,
                            map_offset: offset,
                            map_size: size,
                            slab: slab_arc,
                            queue_to_flush: needs_queue_flush.then_some(dev_queue).flatten(),
                        });
                    }
                }
            }
        }

        if let Some(PendingUnmap {
            buffer: wgpu_buf,
            mode,
            map_offset: map_off,
            map_size: map_sz,
            slab: slab_arc,
            queue_to_flush,
        }) = wgpu_to_unmap
        {
            if mode == map_mode::WRITE && map_sz > 0 {
                if let Some((_, slab_off, buf_off, sz)) = write_flush_slab
                    && sz > 0
                    && buf_off >= map_off
                    && buf_off.saturating_add(sz) <= map_off.saturating_add(map_sz)
                    && let Some(slab) = slab_arc
                    && let Ok(mut view) = wgpu_buf.slice(buf_off..buf_off + sz).get_mapped_range_mut()
                {
                    let slab_guard = slab.lock().unwrap();
                    let mut scratch = [0u8; 65536];
                    let mut written = 0usize;
                    let total = sz as usize;
                    while written < total {
                        let n = (total - written).min(scratch.len());
                        if slab_guard
                            .copy_to(slab_off as usize + written, &mut scratch[..n])
                            .is_err()
                        {
                            break;
                        }
                        view.slice(written..written + n).copy_from_slice(&scratch[..n]);
                        written += n;
                    }
                } else if let Some((buf_off, data)) = write_flush_inline
                    && !data.is_empty()
                    && buf_off >= map_off
                    && buf_off.saturating_add(data.len() as u64) <= map_off.saturating_add(map_sz)
                    && let Ok(mut view) = wgpu_buf
                        .slice(buf_off..buf_off + data.len() as u64)
                        .get_mapped_range_mut()
                {
                    view.copy_from_slice(data);
                }
            }
            wgpu_buf.unmap();
            if let Some(q) = queue_to_flush {
                let _ = q.submit(std::iter::empty());
            }
        }

        self.emit_single(abort_event);
    }

    pub fn destroy_buffer(&self, client_id: ClientId, buffer_id: BufferId) {
        let mut abort_event = None;
        let mut wgpu_to_destroy: Option<wgpu::Buffer> = None;

        {
            let mut guard = self.inner.lock().unwrap();
            let mut release: Option<(DeviceId, u64)> = None;
            if let Some(client) = guard.clients.get_mut(&client_id)
                && let Some(rec) = client.buffers.get_mut(&buffer_id)
                && let BufferRecord::Valid(vb) = rec
            {
                client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                let dev_id = vb.device_id;
                if let ServerBufferMapState::Pending { request_id, .. } = vb.map_state {
                    vb.map_generation.fetch_add(1, Ordering::SeqCst);
                    abort_event = Some(RuntimeEvent::MapAsyncComplete {
                        client_id,
                        request_id,
                        buffer_id,
                        status: MapAsyncStatus::Aborted,
                        error_message: "GPUBuffer was destroyed before mapAsync completed".to_owned(),
                    });
                } else if matches!(vb.map_state, ServerBufferMapState::Mapped { .. }) {
                    vb.map_generation.fetch_add(1, Ordering::SeqCst);
                }
                wgpu_to_destroy = Some(vb.buffer.clone());
                release = Some((dev_id, vb.size));
                *rec = BufferRecord::Destroyed {
                    device_id: dev_id,
                    size: vb.size,
                    usage: vb.usage,
                };
            }
            if let Some((dev_id, sz)) = release {
                guard.quotas.release_gpu_bytes(client_id, dev_id, sz);
            }
        }

        if let Some(buf) = wgpu_to_destroy {
            self.schedule_deferred_destroy(DeferredDestroy::Buffer(buf));
        }
        self.emit_single(abort_event);
    }

    pub fn create_shader_module(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        shader_module_id: ShaderModuleId,
        label: &str,
        wgsl_code: &str,
    ) -> Vec<CompilationMessageRecord> {
        let (wgpu_dev, features_mask) = {
            let mut guard = self.inner.lock().unwrap();
            let Some(dev) = guard.clients.get(&client_id).and_then(|c| c.devices.get(&device_id)) else {
                return Vec::new();
            };
            if dev.is_lost {
                guard.clients.entry(client_id).or_default().shader_modules.insert(
                    shader_module_id,
                    ShaderModuleRecord::Invalid {
                        reason: "Device is lost".to_owned(),
                        messages: Vec::new(),
                    },
                );
                return Vec::new();
            }
            (dev.device.clone(), dev.features_mask)
        };

        let Some(wgpu_dev) = wgpu_dev else {
            return Vec::new();
        };

        // Pre-validate with naga BEFORE passing untrusted WGSL to wgpu / OS driver shader compiler.
        let validated = match validate_wgsl_shader(wgsl_code, features_mask) {
            Ok(v) => v,
            Err(fail) => {
                let messages = fail.messages.clone();
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().shader_modules.insert(
                        shader_module_id,
                        ShaderModuleRecord::Invalid {
                            reason: fail.summary.clone(),
                            messages: fail.messages,
                        },
                    );
                    guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: fail.summary,
                        },
                    )
                };
                self.emit_single(ev);
                return messages;
            }
        };

        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: (!label.is_empty()).then_some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl_code.into()),
            })
        });

        match created {
            Ok(module) => {
                let messages = validated.messages.clone();
                let mut guard = self.inner.lock().unwrap();
                guard.clients.entry(client_id).or_default().shader_modules.insert(
                    shader_module_id,
                    ShaderModuleRecord::Valid(ValidShaderModule {
                        device_id,
                        module,
                        validated,
                    }),
                );
                messages
            }
            Err(err) => {
                let rec = CompilationMessageRecord {
                    message: err.message.clone(),
                    kind: libwebgpu_wire::CompilationMessageKind::Error,
                    line_num: 1,
                    line_pos: 1,
                    offset: 0,
                    length: 0,
                };
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().shader_modules.insert(
                        shader_module_id,
                        ShaderModuleRecord::Invalid {
                            reason: err.message.clone(),
                            messages: vec![rec.clone()],
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
                vec![rec]
            }
        }
    }

    pub fn get_compilation_info(
        &self,
        client_id: ClientId,
        shader_module_id: ShaderModuleId,
    ) -> Vec<CompilationMessageRecord> {
        let guard = self.inner.lock().unwrap();
        let Some(rec) = guard
            .clients
            .get(&client_id)
            .and_then(|c| c.shader_modules.get(&shader_module_id))
        else {
            return Vec::new();
        };
        match rec {
            ShaderModuleRecord::Valid(v) => v.validated.messages.clone(),
            ShaderModuleRecord::Invalid { messages, .. } => messages.clone(),
        }
    }

    pub fn create_bind_group_layout(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        layout_id: BindGroupLayoutId,
        label: &str,
        entries: &[BindGroupLayoutEntryDesc],
    ) {
        let (wgpu_dev, limits) = {
            let guard = self.inner.lock().unwrap();
            let Some(dev) = guard.clients.get(&client_id).and_then(|c| c.devices.get(&device_id)) else {
                return;
            };
            if dev.is_lost {
                return;
            }
            (dev.device.clone(), dev.limits)
        };
        let Some(wgpu_dev) = wgpu_dev else {
            return;
        };

        let mut wgpu_entries = Vec::with_capacity(entries.len());
        let mut seen_bindings = std::collections::HashSet::with_capacity(entries.len());
        let mut validation_err: Option<String> = None;

        for e in entries {
            if !seen_bindings.insert(e.binding) {
                validation_err = Some(format!("Duplicate binding index {} in GPUBindGroupLayout", e.binding));
                break;
            }
            if e.binding >= limits.max_bindings_per_bind_group {
                validation_err = Some(format!(
                    "Binding index {} exceeds maxBindingsPerBindGroup ({})",
                    e.binding, limits.max_bindings_per_bind_group
                ));
                break;
            }
            if (e.visibility & !shader_stage::ALL_VALID) != 0 {
                validation_err = Some(format!("Invalid shader stage visibility 0x{:x}", e.visibility));
                break;
            }
            let ty = match &e.kind {
                BindingLayoutKindDesc::Buffer {
                    ty,
                    has_dynamic_offset,
                    min_binding_size,
                } => {
                    if matches!(ty, BufferBindingKind::Storage | BufferBindingKind::ReadOnlyStorage)
                        && (e.visibility & shader_stage::VERTEX) != 0
                        && matches!(ty, BufferBindingKind::Storage)
                    {
                        validation_err =
                            Some("Writable storage buffer binding is not allowed in VERTEX shader stage".to_owned());
                        break;
                    }
                    wgpu::BindingType::Buffer {
                        ty: match ty {
                            BufferBindingKind::Uniform => wgpu::BufferBindingType::Uniform,
                            BufferBindingKind::Storage => wgpu::BufferBindingType::Storage { read_only: false },
                            BufferBindingKind::ReadOnlyStorage => wgpu::BufferBindingType::Storage { read_only: true },
                        },
                        has_dynamic_offset: *has_dynamic_offset,
                        min_binding_size: NonZeroU64::new(*min_binding_size),
                    }
                }
                BindingLayoutKindDesc::Sampler { ty } => wgpu::BindingType::Sampler(match ty {
                    1 => wgpu::SamplerBindingType::NonFiltering,
                    2 => wgpu::SamplerBindingType::Comparison,
                    _ => wgpu::SamplerBindingType::Filtering,
                }),
                BindingLayoutKindDesc::Texture {
                    sample_type,
                    view_dimension,
                    multisampled,
                } => wgpu::BindingType::Texture {
                    sample_type: match sample_type {
                        1 => wgpu::TextureSampleType::Float { filterable: false },
                        2 => wgpu::TextureSampleType::Depth,
                        3 => wgpu::TextureSampleType::Sint,
                        4 => wgpu::TextureSampleType::Uint,
                        _ => wgpu::TextureSampleType::Float { filterable: true },
                    },
                    view_dimension: match view_dimension {
                        0 => wgpu::TextureViewDimension::D1,
                        2 => wgpu::TextureViewDimension::D2Array,
                        3 => wgpu::TextureViewDimension::Cube,
                        4 => wgpu::TextureViewDimension::CubeArray,
                        5 => wgpu::TextureViewDimension::D3,
                        _ => wgpu::TextureViewDimension::D2,
                    },
                    multisampled: *multisampled,
                },
                BindingLayoutKindDesc::StorageTexture {
                    access,
                    format,
                    view_dimension,
                } => match parse_wgpu_texture_format(format) {
                    Some(wgpu_fmt) => wgpu::BindingType::StorageTexture {
                        access: match access {
                            1 => wgpu::StorageTextureAccess::ReadOnly,
                            2 => wgpu::StorageTextureAccess::ReadWrite,
                            _ => wgpu::StorageTextureAccess::WriteOnly,
                        },
                        format: wgpu_fmt,
                        view_dimension: match view_dimension {
                            0 => wgpu::TextureViewDimension::D1,
                            2 => wgpu::TextureViewDimension::D2Array,
                            3 => wgpu::TextureViewDimension::Cube,
                            4 => wgpu::TextureViewDimension::CubeArray,
                            5 => wgpu::TextureViewDimension::D3,
                            _ => wgpu::TextureViewDimension::D2,
                        },
                    },
                    None => {
                        validation_err = Some(format!(
                            "Unsupported storage texture format '{format}' in bind group layout"
                        ));
                        break;
                    }
                },
                BindingLayoutKindDesc::ExternalTexture => {
                    if wgpu_dev.features().contains(wgpu::Features::EXTERNAL_TEXTURE) {
                        wgpu::BindingType::ExternalTexture
                    } else {
                        validation_err = Some("GPUExternalTexture is not supported on this device".to_owned());
                        break;
                    }
                }
            };
            wgpu_entries.push(wgpu::BindGroupLayoutEntry {
                binding: e.binding,
                visibility: wire_shader_stage_to_wgpu(e.visibility),
                ty,
                count: None,
            });
        }

        if let Some(reason) = validation_err {
            let ev = {
                let mut guard = self.inner.lock().unwrap();
                guard
                    .clients
                    .entry(client_id)
                    .or_default()
                    .bind_group_layouts
                    .insert(layout_id, BindGroupLayoutRecord::Invalid { reason: reason.clone() });
                guard.record_device_error(
                    client_id,
                    device_id,
                    GpuErrorPayload {
                        kind: GpuErrorKind::Validation,
                        message: reason,
                    },
                )
            };
            self.emit_single(ev);
            return;
        }

        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: (!label.is_empty()).then_some(label),
                entries: &wgpu_entries,
            })
        });

        match created {
            Ok(layout) => {
                let mut guard = self.inner.lock().unwrap();
                guard
                    .clients
                    .entry(client_id)
                    .or_default()
                    .bind_group_layouts
                    .insert(layout_id, BindGroupLayoutRecord::Valid { device_id, layout });
            }
            Err(err) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().bind_group_layouts.insert(
                        layout_id,
                        BindGroupLayoutRecord::Invalid {
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
            }
        }
    }

    pub fn create_pipeline_layout(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        pipeline_layout_id: PipelineLayoutId,
        label: &str,
        bind_group_layouts: &[BindGroupLayoutId],
    ) {
        let prep = {
            let mut guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get_mut(&client_id) else {
                return;
            };
            let Some(dev) = client.devices.get(&device_id) else {
                return;
            };
            if dev.is_lost {
                return;
            }
            let Some(wgpu_dev) = dev.device.clone() else {
                return;
            };
            if bind_group_layouts.len() > dev.limits.max_bind_groups as usize {
                Err(format!(
                    "PipelineLayout bindGroupLayouts count ({}) exceeds maxBindGroups ({})",
                    bind_group_layouts.len(),
                    dev.limits.max_bind_groups
                ))
            } else {
                let mut resolved: Vec<Option<wgpu::BindGroupLayout>> = Vec::with_capacity(bind_group_layouts.len());
                let mut bad = None;
                for id in bind_group_layouts {
                    if !id.is_valid() {
                        resolved.push(None);
                        continue;
                    }
                    match client.bind_group_layouts.get(id) {
                        Some(BindGroupLayoutRecord::Valid {
                            device_id: bgl_dev,
                            layout,
                        }) if *bgl_dev == device_id => resolved.push(Some(layout.clone())),
                        Some(BindGroupLayoutRecord::Invalid { reason, .. }) => {
                            bad = Some(format!("PipelineLayout references invalid BindGroupLayout: {reason}"));
                            break;
                        }
                        _ => {
                            bad = Some("PipelineLayout references unknown or cross-device BindGroupLayout".to_owned());
                            break;
                        }
                    }
                }
                match bad {
                    Some(msg) => Err(msg),
                    None => Ok((wgpu_dev, resolved)),
                }
            }
        };

        let (wgpu_dev, bgls) = match prep {
            Ok(ok) => ok,
            Err(reason) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().pipeline_layouts.insert(
                        pipeline_layout_id,
                        PipelineLayoutRecord::Invalid { reason: reason.clone() },
                    );
                    guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: reason,
                        },
                    )
                };
                self.emit_single(ev);
                return;
            }
        };

        let refs: Vec<Option<&wgpu::BindGroupLayout>> = bgls.iter().map(Option::as_ref).collect();
        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: (!label.is_empty()).then_some(label),
                bind_group_layouts: &refs,
                immediate_size: 0,
            })
        });

        match created {
            Ok(layout) => {
                let mut guard = self.inner.lock().unwrap();
                guard
                    .clients
                    .entry(client_id)
                    .or_default()
                    .pipeline_layouts
                    .insert(pipeline_layout_id, PipelineLayoutRecord::Valid { device_id, layout });
            }
            Err(err) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().pipeline_layouts.insert(
                        pipeline_layout_id,
                        PipelineLayoutRecord::Invalid {
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
            }
        }
    }

    /// Core implementation shared by `createComputePipeline` (records device error + creates poisoned object)
    /// and `createComputePipelineAsync` (does NOT record device error; returns `Err(CreatePipelineFailure)`).
    pub fn create_compute_pipeline_inner(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        pipeline_id: ComputePipelineId,
        desc: &ComputePipelineDesc,
        is_async: bool,
    ) -> Result<(), CreatePipelineFailure> {
        let prep: Result<
            (wgpu::Device, Option<wgpu::PipelineLayout>, wgpu::ShaderModule, String),
            CreatePipelineFailure,
        > = {
            let guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get(&client_id) else {
                return Err(CreatePipelineFailure::Internal("Unknown client".to_owned()));
            };
            let Some(dev) = client.devices.get(&device_id) else {
                return Err(CreatePipelineFailure::Validation("Unknown GPUDevice".to_owned()));
            };
            if dev.is_lost {
                return Err(CreatePipelineFailure::Internal("GPUDevice is lost".to_owned()));
            }
            let Some(wgpu_dev) = dev.device.clone() else {
                return Err(CreatePipelineFailure::Internal("GPUDevice is lost".to_owned()));
            };
            let limits = dev.limits;

            let explicit_layout = match desc.layout {
                PipelineLayoutChoice::Auto => Ok(None),
                PipelineLayoutChoice::Explicit(pl_id) => match client.pipeline_layouts.get(&pl_id) {
                    Some(PipelineLayoutRecord::Valid {
                        device_id: pl_dev,
                        layout,
                    }) if *pl_dev == device_id => Ok(Some(layout.clone())),
                    Some(PipelineLayoutRecord::Invalid { reason, .. }) => Err(CreatePipelineFailure::Validation(
                        format!("ComputePipeline references invalid PipelineLayout: {reason}"),
                    )),
                    _ => Err(CreatePipelineFailure::Validation(
                        "ComputePipeline references unknown or cross-device PipelineLayout".to_owned(),
                    )),
                },
            };

            let shader = match explicit_layout {
                Ok(explicit_layout) => match client.shader_modules.get(&desc.module) {
                    Some(ShaderModuleRecord::Valid(v)) if v.device_id == device_id => {
                        Ok((explicit_layout, v.module.clone(), v.validated.clone()))
                    }
                    Some(ShaderModuleRecord::Invalid { reason, .. }) => Err(CreatePipelineFailure::Validation(
                        format!("ComputePipeline references invalid ShaderModule: {reason}"),
                    )),
                    _ => Err(CreatePipelineFailure::Validation(
                        "ComputePipeline references unknown or cross-device ShaderModule".to_owned(),
                    )),
                },
                Err(e) => Err(e),
            };

            match shader {
                Ok((explicit_layout, wgpu_sm, validated_sm)) => {
                    match validate_compute_entry_point(&validated_sm, desc.entry_point.as_deref(), &limits) {
                        Ok(ep) => match validate_pipeline_overrides(&validated_sm, &desc.constants) {
                            Ok(()) => Ok((wgpu_dev, explicit_layout, wgpu_sm, ep.name.clone())),
                            Err(msg) => Err(CreatePipelineFailure::Validation(msg)),
                        },
                        Err(msg) => Err(CreatePipelineFailure::Validation(msg)),
                    }
                }
                Err(e) => Err(e),
            }
        };

        let (wgpu_dev, explicit_layout, wgpu_sm, ep_name) = match prep {
            Ok(ok) => ok,
            Err(failure) => {
                return self.fail_compute_pipeline(
                    client_id,
                    device_id,
                    pipeline_id,
                    &desc.auto_bind_group_layout_ids,
                    failure,
                    is_async,
                );
            }
        };
        let const_refs: Vec<(&str, f64)> = desc.constants.iter().map(|(k, v)| (k.as_str(), *v)).collect();

        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: (!desc.label.is_empty()).then_some(desc.label.as_str()),
                layout: explicit_layout.as_ref(),
                module: &wgpu_sm,
                entry_point: Some(ep_name.as_str()),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &const_refs,
                    zero_initialize_workgroup_memory: true,
                },
                cache: None,
            })
        });

        match created {
            Ok(pipeline) => {
                // Pre-populate auto bind-group layouts requested by the client so `pipeline.getBindGroupLayout(i)`
                // requires zero synchronous IPC!
                let mut auto_bgls = Vec::new();
                for (group_idx, &bgl_id) in desc.auto_bind_group_layout_ids.iter().enumerate() {
                    if !bgl_id.is_valid() {
                        continue;
                    }
                    let extracted = run_scoped_wgpu_op(&wgpu_dev, || pipeline.get_bind_group_layout(group_idx as u32));
                    auto_bgls.push((bgl_id, extracted));
                }

                let mut guard = self.inner.lock().unwrap();
                let client = guard.clients.entry(client_id).or_default();
                for (bgl_id, res) in auto_bgls {
                    match res {
                        Ok(layout) => {
                            client
                                .bind_group_layouts
                                .insert(bgl_id, BindGroupLayoutRecord::Valid { device_id, layout });
                        }
                        Err(e) => {
                            client
                                .bind_group_layouts
                                .insert(bgl_id, BindGroupLayoutRecord::Invalid { reason: e.message });
                        }
                    }
                }
                client
                    .compute_pipelines
                    .insert(pipeline_id, ComputePipelineRecord::Valid { device_id, pipeline });
                Ok(())
            }
            Err(err) => {
                let failure = match err.kind {
                    GpuErrorKind::Internal => CreatePipelineFailure::Internal(err.message),
                    _ => CreatePipelineFailure::Validation(err.message),
                };
                self.fail_compute_pipeline(
                    client_id,
                    device_id,
                    pipeline_id,
                    &desc.auto_bind_group_layout_ids,
                    failure,
                    is_async,
                )
            }
        }
    }

    fn fail_compute_pipeline(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        pipeline_id: ComputePipelineId,
        auto_bgl_ids: &[BindGroupLayoutId],
        failure: CreatePipelineFailure,
        is_async: bool,
    ) -> Result<(), CreatePipelineFailure> {
        let (kind, msg) = match &failure {
            CreatePipelineFailure::Validation(m) => (GpuErrorKind::Validation, m.clone()),
            CreatePipelineFailure::Internal(m) => (GpuErrorKind::Internal, m.clone()),
        };

        let ev = {
            let mut guard = self.inner.lock().unwrap();
            let client = guard.clients.entry(client_id).or_default();
            if !is_async {
                client.compute_pipelines.insert(
                    pipeline_id,
                    ComputePipelineRecord::Invalid {
                        device_id,
                        reason: msg.clone(),
                    },
                );
                for &bgl_id in auto_bgl_ids {
                    if bgl_id.is_valid() {
                        client.bind_group_layouts.insert(
                            bgl_id,
                            BindGroupLayoutRecord::Invalid {
                                reason: format!("Derived from invalid ComputePipeline: {msg}"),
                            },
                        );
                    }
                }
                guard.record_device_error(client_id, device_id, GpuErrorPayload { kind, message: msg })
            } else {
                None
            }
        };
        self.emit_single(ev);
        Err(failure)
    }

    pub fn get_compute_pipeline_bind_group_layout(
        &self,
        client_id: ClientId,
        pipeline_id: ComputePipelineId,
        group_index: u32,
        out_layout_id: BindGroupLayoutId,
    ) {
        let prep = {
            let guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get(&client_id) else {
                return;
            };
            match client.compute_pipelines.get(&pipeline_id) {
                Some(ComputePipelineRecord::Valid { device_id, pipeline }) => {
                    let Some(dev) = client.devices.get(device_id) else {
                        return;
                    };
                    if dev.is_lost {
                        return;
                    }
                    let Some(wgpu_dev) = dev.device.clone() else {
                        return;
                    };
                    if group_index >= dev.limits.max_bind_groups {
                        Err((
                            *device_id,
                            format!(
                                "getBindGroupLayout({group_index}) exceeds maxBindGroups ({})",
                                dev.limits.max_bind_groups
                            ),
                        ))
                    } else {
                        Ok((*device_id, wgpu_dev, pipeline.clone()))
                    }
                }
                Some(ComputePipelineRecord::Invalid { device_id, reason }) => {
                    Err((*device_id, format!("ComputePipeline is invalid: {reason}")))
                }
                None => return,
            }
        };

        match prep {
            Ok((device_id, wgpu_dev, pipeline)) => {
                let extracted = run_scoped_wgpu_op(&wgpu_dev, || pipeline.get_bind_group_layout(group_index));
                match extracted {
                    Ok(layout) => {
                        let mut guard = self.inner.lock().unwrap();
                        guard
                            .clients
                            .entry(client_id)
                            .or_default()
                            .bind_group_layouts
                            .insert(out_layout_id, BindGroupLayoutRecord::Valid { device_id, layout });
                    }
                    Err(err) => {
                        let ev = {
                            let mut guard = self.inner.lock().unwrap();
                            guard.clients.entry(client_id).or_default().bind_group_layouts.insert(
                                out_layout_id,
                                BindGroupLayoutRecord::Invalid {
                                    reason: err.message.clone(),
                                },
                            );
                            guard.record_device_error(client_id, device_id, err)
                        };
                        self.emit_single(ev);
                    }
                }
            }
            Err((device_id, reason)) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard
                        .clients
                        .entry(client_id)
                        .or_default()
                        .bind_group_layouts
                        .insert(out_layout_id, BindGroupLayoutRecord::Invalid { reason: reason.clone() });
                    guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: reason,
                        },
                    )
                };
                self.emit_single(ev);
            }
        }
    }

    pub fn create_bind_group(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        bind_group_id: BindGroupId,
        label: &str,
        layout_id: BindGroupLayoutId,
        entries: &[BindGroupEntryDesc],
    ) {
        enum ResolvedBinding {
            Buffer {
                buffer: wgpu::Buffer,
                offset: u64,
                size: Option<NonZeroU64>,
            },
            Sampler(wgpu::Sampler),
            TextureView(wgpu::TextureView),
        }
        struct ResolvedEntry {
            binding: u32,
            resource: ResolvedBinding,
        }

        let prep = {
            let guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get(&client_id) else {
                return;
            };
            let Some(dev) = client.devices.get(&device_id) else {
                return;
            };
            if dev.is_lost {
                return;
            }
            let Some(wgpu_dev) = dev.device.clone() else {
                return;
            };

            let wgpu_layout = match client.bind_group_layouts.get(&layout_id) {
                Some(BindGroupLayoutRecord::Valid {
                    device_id: l_dev,
                    layout,
                }) if *l_dev == device_id => Ok(layout.clone()),
                Some(BindGroupLayoutRecord::Invalid { reason, .. }) => {
                    Err(format!("BindGroup references invalid BindGroupLayout: {reason}"))
                }
                _ => Err("BindGroup references unknown or cross-device BindGroupLayout".to_owned()),
            };

            match wgpu_layout {
                Err(msg) => Err(msg),
                Ok(layout) => {
                    let mut resolved = Vec::with_capacity(entries.len());
                    let mut referenced_buffers = Vec::new();
                    let mut referenced_textures = Vec::new();
                    let mut bad = None;
                    for e in entries {
                        match e.resource {
                            BindGroupResourceDesc::Buffer {
                                buffer_id,
                                offset,
                                size,
                            } => match client.buffers.get(&buffer_id) {
                                Some(BufferRecord::Valid(vb)) if vb.device_id == device_id => {
                                    let effective_size = size.unwrap_or_else(|| vb.size.saturating_sub(offset));
                                    if effective_size == 0
                                        || offset > vb.size
                                        || offset.checked_add(effective_size).is_none_or(|end| end > vb.size)
                                    {
                                        bad = Some(format!(
                                            "BindGroup entry {} buffer binding range (offset={offset}, size={effective_size}) invalid for buffer size {}",
                                            e.binding, vb.size
                                        ));
                                        break;
                                    }
                                    referenced_buffers.push((buffer_id, vb.usage));
                                    resolved.push(ResolvedEntry {
                                        binding: e.binding,
                                        resource: ResolvedBinding::Buffer {
                                            buffer: vb.buffer.clone(),
                                            offset,
                                            size: size.and_then(NonZeroU64::new),
                                        },
                                    });
                                }
                                Some(BufferRecord::Destroyed { .. }) => {
                                    bad = Some("BindGroup references destroyed GPUBuffer".to_owned());
                                    break;
                                }
                                Some(BufferRecord::Invalid { reason, .. }) => {
                                    bad = Some(format!("BindGroup references invalid GPUBuffer: {reason}"));
                                    break;
                                }
                                _ => {
                                    bad = Some("BindGroup references unknown or cross-device GPUBuffer".to_owned());
                                    break;
                                }
                            },
                            BindGroupResourceDesc::Sampler(sampler_id) => match client.samplers.get(&sampler_id) {
                                Some(SamplerRecord::Valid {
                                    device_id: s_dev,
                                    sampler,
                                }) if *s_dev == device_id => {
                                    resolved.push(ResolvedEntry {
                                        binding: e.binding,
                                        resource: ResolvedBinding::Sampler(sampler.clone()),
                                    });
                                }
                                Some(SamplerRecord::Invalid { reason, .. }) => {
                                    bad = Some(format!("BindGroup references invalid GPUSampler: {reason}"));
                                    break;
                                }
                                _ => {
                                    bad = Some("BindGroup references unknown or cross-device GPUSampler".to_owned());
                                    break;
                                }
                            },
                            BindGroupResourceDesc::TextureView(view_id) => match client.texture_views.get(&view_id) {
                                Some(TextureViewRecord::Valid(vv)) if vv.device_id == device_id => {
                                    referenced_textures.push(vv.texture_id);
                                    resolved.push(ResolvedEntry {
                                        binding: e.binding,
                                        resource: ResolvedBinding::TextureView(vv.view.clone()),
                                    });
                                }
                                Some(TextureViewRecord::DestroyedTexture { device_id: v_dev, .. })
                                    if *v_dev == device_id =>
                                {
                                    bad =
                                        Some("BindGroup references GPUTextureView of destroyed GPUTexture".to_owned());
                                    break;
                                }
                                Some(TextureViewRecord::Invalid { reason, .. }) => {
                                    bad = Some(format!("BindGroup references invalid GPUTextureView: {reason}"));
                                    break;
                                }
                                _ => {
                                    bad =
                                        Some("BindGroup references unknown or cross-device GPUTextureView".to_owned());
                                    break;
                                }
                            },
                            BindGroupResourceDesc::ExternalTexture => {
                                bad = Some("GPUExternalTexture binding resource is not valid".to_owned());
                                break;
                            }
                        }
                    }
                    match bad {
                        Some(msg) => Err(msg),
                        None => Ok((wgpu_dev, layout, resolved, referenced_buffers, referenced_textures)),
                    }
                }
            }
        };

        let (wgpu_dev, layout, resolved, referenced_buffers, referenced_textures) = match prep {
            Ok(ok) => ok,
            Err(reason) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard
                        .clients
                        .entry(client_id)
                        .or_default()
                        .bind_groups
                        .insert(bind_group_id, BindGroupRecord::Invalid { reason: reason.clone() });
                    guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: reason,
                        },
                    )
                };
                self.emit_single(ev);
                return;
            }
        };

        let bg_entries: Vec<wgpu::BindGroupEntry<'_>> = resolved
            .iter()
            .map(|r| wgpu::BindGroupEntry {
                binding: r.binding,
                resource: match &r.resource {
                    ResolvedBinding::Buffer { buffer, offset, size } => {
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer,
                            offset: *offset,
                            size: *size,
                        })
                    }
                    ResolvedBinding::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler),
                    ResolvedBinding::TextureView(view) => wgpu::BindingResource::TextureView(view),
                },
            })
            .collect();

        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: (!label.is_empty()).then_some(label),
                layout: &layout,
                entries: &bg_entries,
            })
        });

        match created {
            Ok(bind_group) => {
                let mut guard = self.inner.lock().unwrap();
                guard.clients.entry(client_id).or_default().bind_groups.insert(
                    bind_group_id,
                    BindGroupRecord::Valid {
                        device_id,
                        bind_group,
                        referenced_buffers,
                        referenced_textures,
                    },
                );
            }
            Err(err) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().bind_groups.insert(
                        bind_group_id,
                        BindGroupRecord::Invalid {
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
            }
        }
    }

    #[cfg(target_os = "macos")]
    pub fn register_shared_surface_iosurface_port(
        &self,
        client_id: ClientId,
        surface_id: SharedSurfaceId,
        mach_port_name: u32,
        width: u32,
        height: u32,
        _format: TextureFormat,
    ) -> Result<(), String> {
        let surface = crate::macos_iosurface::OwnedIOSurface::from_mach_port_name(mach_port_name)?;
        let mut guard = self.inner.lock().unwrap();
        guard.clients.entry(client_id).or_default().shared_surfaces.insert(
            surface_id,
            SharedSurfaceRecord {
                width,
                height,
                backing: SharedSurfaceBacking::IOSurface(surface),
                in_flight: None,
            },
        );
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    pub fn register_shared_surface_slab(
        &self,
        client_id: ClientId,
        surface_id: SharedSurfaceId,
        slab_id: SlabId,
        buffer: AnonymousBuffer,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        _format: TextureFormat,
    ) -> Result<(), String> {
        let mapping = buffer
            .map_read_write()
            .map_err(|e| format!("Failed to map shared surface slab: {e:?}"))?;
        let mut guard = self.inner.lock().unwrap();
        let client = guard.clients.entry(client_id).or_default();
        client
            .slabs
            .insert(slab_id, Arc::new(Mutex::new(SharedSlabMapping::ReadWrite(mapping))));
        client.shared_surfaces.insert(
            surface_id,
            SharedSurfaceRecord {
                width,
                height,
                backing: SharedSurfaceBacking::SharedSlab { slab_id, bytes_per_row },
                in_flight: None,
            },
        );
        Ok(())
    }

    pub fn unregister_shared_surface(&self, client_id: ClientId, surface_id: SharedSurfaceId) {
        let in_flight = {
            let mut guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get_mut(&client_id) else {
                return;
            };
            let Some(mut rec) = client.shared_surfaces.remove(&surface_id) else {
                return;
            };
            if let SharedSurfaceBacking::SharedSlab { slab_id, .. } = rec.backing {
                client.slabs.remove(&slab_id);
            }
            rec.in_flight.take()
        };
        if let Some((prev_dev, prev_sub)) = in_flight {
            let _ = prev_dev.poll(wgpu::PollType::Wait {
                submission_index: Some(prev_sub),
                timeout: None,
            });
        }
    }

    fn validate_texture_descriptor(
        desc: &TextureDesc,
        limits: &WebGpuLimits,
        device_features: wgpu::Features,
    ) -> Result<wgpu::TextureFormat, String> {
        if desc.size.width == 0 || desc.size.height == 0 || desc.size.depth_or_array_layers == 0 {
            return Err("GPUTexture size dimensions must all be > 0".to_owned());
        }
        if desc.mip_level_count == 0 {
            return Err("GPUTexture mipLevelCount must be >= 1".to_owned());
        }
        if !matches!(desc.sample_count, 1 | 4) {
            return Err(format!("GPUTexture sampleCount={} must be 1 or 4", desc.sample_count));
        }
        if (desc.usage & texture_usage::ALL_VALID) != desc.usage || desc.usage == 0 {
            return Err("GPUTexture usage flags must be non-zero and valid".to_owned());
        }
        let wgpu_fmt = wire_texture_format_to_wgpu(desc.format)
            .ok_or_else(|| format!("Unsupported GPUTextureFormat {:?}", desc.format))?;
        if !device_features.contains(wgpu_fmt.required_features()) {
            return Err(format!(
                "GPUTextureFormat {:?} requires feature(s) {:?}",
                desc.format,
                wgpu_fmt.required_features()
            ));
        }
        for &vf in &desc.view_formats {
            let wgpu_vf = wire_texture_format_to_wgpu(vf)
                .ok_or_else(|| format!("Unsupported viewFormat {vf:?}"))?;
            if !device_features.contains(wgpu_vf.required_features()) {
                return Err(format!(
                    "GPUTextureDescriptor.viewFormats {vf:?} requires feature(s) {:?}",
                    wgpu_vf.required_features()
                ));
            }
        }
        if (desc.usage & texture_usage::TRANSIENT_ATTACHMENT) != 0 && desc.dimension != TextureDimension::D2 {
            return Err("TRANSIENT_ATTACHMENT is only valid on 2D GPUTextures".to_owned());
        }
        if wgpu_fmt.is_compressed() {
            let (bw, bh) = wgpu_fmt.block_dimensions();
            if !desc.size.width.is_multiple_of(bw) || !desc.size.height.is_multiple_of(bh) {
                return Err(format!(
                    "Compressed GPUTexture {:?} size {}x{} must be a multiple of block size {}x{}",
                    desc.format, desc.size.width, desc.size.height, bw, bh
                ));
            }
            if desc.dimension == TextureDimension::D3 {
                if wgpu_fmt.is_bcn() {
                    if !device_features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC_SLICED_3D) {
                        return Err("3D BC compressed texture requires 'texture-compression-bc-sliced-3d'".to_owned());
                    }
                } else if wgpu_fmt.is_astc() {
                    if !device_features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D) {
                        return Err("3D ASTC compressed texture requires 'texture-compression-astc-sliced-3d'".to_owned());
                    }
                } else {
                    return Err(format!(
                        "3D compressed texture is not supported for format {:?}",
                        desc.format
                    ));
                }
            }
        }
        match desc.dimension {
            TextureDimension::D1 => {
                if desc.size.width > limits.max_texture_dimension_1d
                    || desc.size.height != 1
                    || desc.size.depth_or_array_layers != 1
                {
                    return Err("1D GPUTexture dimensions exceed limits or height/depth != 1".to_owned());
                }
                if desc.mip_level_count > 1 {
                    return Err("1D GPUTexture mipLevelCount must be 1".to_owned());
                }
                if desc.sample_count != 1 {
                    return Err("1D GPUTexture sampleCount must be 1".to_owned());
                }
                if (desc.usage & texture_usage::RENDER_ATTACHMENT) != 0 {
                    return Err("1D GPUTexture cannot have RENDER_ATTACHMENT usage".to_owned());
                }
                if wgpu_fmt.is_compressed() || wgpu_fmt.is_depth_stencil_format() {
                    return Err("1D GPUTexture cannot use compressed or depth/stencil format".to_owned());
                }
            }
            TextureDimension::D2 => {
                if desc.size.width > limits.max_texture_dimension_2d
                    || desc.size.height > limits.max_texture_dimension_2d
                    || desc.size.depth_or_array_layers > limits.max_texture_array_layers
                {
                    return Err("2D GPUTexture dimensions exceed device limits".to_owned());
                }
                let max_mips = 32 - desc.size.width.max(desc.size.height).leading_zeros();
                if desc.mip_level_count > max_mips {
                    return Err(format!(
                        "2D GPUTexture mipLevelCount={} exceeds maximum {} for size {}x{}",
                        desc.mip_level_count, max_mips, desc.size.width, desc.size.height
                    ));
                }
            }
            TextureDimension::D3 => {
                if desc.size.width > limits.max_texture_dimension_3d
                    || desc.size.height > limits.max_texture_dimension_3d
                    || desc.size.depth_or_array_layers > limits.max_texture_dimension_3d
                {
                    return Err("3D GPUTexture dimensions exceed device limits".to_owned());
                }
                let max_mips = 32
                    - desc
                        .size
                        .width
                        .max(desc.size.height)
                        .max(desc.size.depth_or_array_layers)
                        .leading_zeros();
                if desc.mip_level_count > max_mips {
                    return Err(format!(
                        "3D GPUTexture mipLevelCount={} exceeds maximum {}",
                        desc.mip_level_count, max_mips
                    ));
                }
                if desc.sample_count != 1 {
                    return Err("3D GPUTexture sampleCount must be 1".to_owned());
                }
                if (desc.usage & texture_usage::RENDER_ATTACHMENT) != 0 && wgpu_fmt.is_depth_stencil_format() {
                    return Err("3D GPUTexture with RENDER_ATTACHMENT cannot use depth/stencil format".to_owned());
                }
            }
        }
        Ok(wgpu_fmt)
    }

    pub fn create_texture(&self, client_id: ClientId, device_id: DeviceId, texture_id: TextureId, desc: &TextureDesc) {
        self.create_texture_with_optional_surface(client_id, device_id, texture_id, None, desc);
    }

    pub fn create_canvas_texture(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        texture_id: TextureId,
        surface_id: SharedSurfaceId,
        desc: &TextureDesc,
    ) {
        self.create_texture_with_optional_surface(client_id, device_id, texture_id, Some(surface_id), desc);
    }

    fn create_texture_with_optional_surface(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        texture_id: TextureId,
        surface_id: Option<SharedSurfaceId>,
        desc: &TextureDesc,
    ) {
        let (wgpu_dev, wgpu_queue, wgpu_fmt, byte_size) = {
            let mut guard = self.inner.lock().unwrap();
            let Some((wgpu_dev, wgpu_queue, limits)) = guard.clients.get(&client_id).and_then(|c| {
                c.devices.get(&device_id).and_then(|d| {
                    if d.is_lost {
                        None
                    } else {
                        d.device.clone().zip(d.queue.clone()).map(|(dev, q)| (dev, q, d.limits))
                    }
                })
            }) else {
                return;
            };

            let wgpu_fmt = match Self::validate_texture_descriptor(desc, &limits, wgpu_dev.features()) {
                Ok(f) => f,
                Err(msg) => {
                    guard.clients.entry(client_id).or_default().textures.insert(
                        texture_id,
                        TextureRecord::Invalid {
                            device_id,
                            reason: msg.clone(),
                        },
                    );
                    let ev = guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: msg,
                        },
                    );
                    drop(guard);
                    self.emit_single(ev);
                    return;
                }
            };

            let byte_size = estimate_texture_byte_size(desc);
            if let Err(oom_err) = guard.quotas.try_reserve_gpu_bytes(client_id, device_id, byte_size) {
                let oom_msg = format!("{oom_err:?}");
                guard.clients.entry(client_id).or_default().textures.insert(
                    texture_id,
                    TextureRecord::Invalid {
                        device_id,
                        reason: oom_msg.clone(),
                    },
                );
                let ev = guard.record_device_error(
                    client_id,
                    device_id,
                    GpuErrorPayload {
                        kind: GpuErrorKind::OutOfMemory,
                        message: oom_msg,
                    },
                );
                drop(guard);
                self.emit_single(ev);
                return;
            }
            (wgpu_dev, wgpu_queue, wgpu_fmt, byte_size)
        };
        let view_formats: Vec<wgpu::TextureFormat> = desc
            .view_formats
            .iter()
            .filter_map(|&f| wire_texture_format_to_wgpu(f))
            .collect();
        let wgpu_desc = wgpu::TextureDescriptor {
            label: (!desc.label.is_empty()).then_some(desc.label.as_str()),
            size: wgpu::Extent3d {
                width: desc.size.width,
                height: desc.size.height,
                depth_or_array_layers: desc.size.depth_or_array_layers,
            },
            mip_level_count: desc.mip_level_count,
            sample_count: desc.sample_count,
            dimension: wire_texture_dimension_to_wgpu(desc.dimension),
            format: wgpu_fmt,
            usage: wire_texture_usage_to_wgpu(desc.usage)
                | if surface_id.is_some() {
                    wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &view_formats,
            texture_binding_view_dimension: None,
        };

        // On macOS, directly import IOSurface into Metal `MTLTexture` when the format is BGRA8/RGBA8
        // so rendering goes straight into the compositor's GPU surface with zero CPU readback.
        #[cfg(target_os = "macos")]
        let direct_iosurface_tex: Option<Result<wgpu::Texture, String>> = surface_id.and_then(|sid| {
            if !matches!(
                desc.format,
                TextureFormat::Bgra8Unorm
                    | TextureFormat::Bgra8UnormSrgb
                    | TextureFormat::Rgba8Unorm
                    | TextureFormat::Rgba8UnormSrgb
            ) {
                return None;
            }
            let guard = self.inner.lock().unwrap();
            let client = guard.clients.get(&client_id)?;
            let surf = client.shared_surfaces.get(&sid)?;
            if let SharedSurfaceBacking::IOSurface(ref iosurface) = surf.backing {
                Some(crate::macos_iosurface::create_wgpu_texture_from_iosurface(
                    &wgpu_dev, iosurface, &wgpu_desc,
                ))
            } else {
                None
            }
        });
        #[cfg(not(target_os = "macos"))]
        let direct_iosurface_tex: Option<Result<wgpu::Texture, String>> = None;

        let created = match direct_iosurface_tex {
            Some(Ok(tex)) => Ok(tex),
            Some(Err(_)) | None => run_scoped_wgpu_op(&wgpu_dev, || wgpu_dev.create_texture(&wgpu_desc)),
        };

        match created {
            Ok(texture) => {
                if surface_id.is_some() {
                    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    let mut encoder = wgpu_dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("WebGPU canvas swapchain initial clear"),
                    });
                    {
                        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: None,
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                    }
                    wgpu_queue.submit([encoder.finish()]);
                }
                let mut guard = self.inner.lock().unwrap();
                guard.clients.entry(client_id).or_default().textures.insert(
                    texture_id,
                    TextureRecord::Valid(ValidTexture {
                        device_id,
                        texture,
                        desc: desc.clone(),
                        byte_size,
                    }),
                );
            }
            Err(err) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.quotas.release_gpu_bytes(client_id, device_id, byte_size);
                    guard.clients.entry(client_id).or_default().textures.insert(
                        texture_id,
                        TextureRecord::Invalid {
                            device_id,
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
            }
        }
    }

    fn copy_mapped_staging_to_slab(
        staging: &wgpu::Buffer,
        width: u32,
        height: u32,
        format: TextureFormat,
        aligned_bpr: u32,
        slab: &Mutex<SharedSlabMapping>,
        dst_bytes_per_row: u32,
    ) -> bool {
        let Ok(view) = staging.slice(..).get_mapped_range() else {
            return false;
        };
        let slab_guard = slab.lock().unwrap();
        if format == TextureFormat::Rgba16Float {
            let mut row_buf = vec![0u8; (width * 4) as usize];
            for y in 0..height as usize {
                let src_off = y * aligned_bpr as usize;
                for x in 0..width as usize {
                    let p = src_off + x * 8;
                    let r = f16_bits_to_u8(u16::from_le_bytes([view[p], view[p + 1]]));
                    let g = f16_bits_to_u8(u16::from_le_bytes([view[p + 2], view[p + 3]]));
                    let b = f16_bits_to_u8(u16::from_le_bytes([view[p + 4], view[p + 5]]));
                    let a = f16_bits_to_u8(u16::from_le_bytes([view[p + 6], view[p + 7]]));
                    let dst_p = x * 4;
                    row_buf[dst_p] = r;
                    row_buf[dst_p + 1] = g;
                    row_buf[dst_p + 2] = b;
                    row_buf[dst_p + 3] = a;
                }
                let dst_off = y * dst_bytes_per_row as usize;
                let _ = slab_guard.copy_from(dst_off, &row_buf);
            }
        } else {
            let row_bytes = (width * 4) as usize;
            for y in 0..height as usize {
                let src_off = y * aligned_bpr as usize;
                let dst_off = y * dst_bytes_per_row as usize;
                let _ = slab_guard.copy_from(dst_off, &view[src_off..src_off + row_bytes]);
            }
        }
        drop(view);
        staging.unmap();
        true
    }

    fn resolve_present_mode(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        texture_id: TextureId,
        surface_id: SharedSurfaceId,
        wait_for_gpu: bool,
    ) -> Option<PresentMode> {
        let mut guard = self.inner.lock().unwrap();
        let client = guard.clients.get_mut(&client_id)?;
        let dev = client.devices.get(&device_id)?;
        if dev.is_lost {
            return None;
        }
        let (Some(wgpu_dev), Some(wgpu_queue)) = (dev.device.clone(), dev.queue.clone()) else {
            return None;
        };
        if wait_for_gpu && !texture_id.is_valid() {
            if let Some(surf) = client.shared_surfaces.get_mut(&surface_id) {
                surf.in_flight = None;
            }
            return Some(PresentMode::SyncOnly { wgpu_dev, wgpu_queue });
        }
        let Some(TextureRecord::Valid(vt)) = client.textures.get(&texture_id) else {
            return None;
        };
        let surf = client.shared_surfaces.get(&surface_id)?;
        match &surf.backing {
            #[cfg(target_os = "macos")]
            SharedSurfaceBacking::IOSurface(_)
                if matches!(
                    vt.desc.format,
                    TextureFormat::Bgra8Unorm
                        | TextureFormat::Bgra8UnormSrgb
                        | TextureFormat::Rgba8Unorm
                        | TextureFormat::Rgba8UnormSrgb
                ) =>
            {
                Some(PresentMode::DirectFlushOnly { wgpu_dev, wgpu_queue })
            }
            SharedSurfaceBacking::SharedSlab { slab_id, bytes_per_row } => {
                let slab = client.slabs.get(slab_id).cloned()?;
                Some(PresentMode::CopyToSlab {
                    wgpu_dev,
                    wgpu_queue,
                    texture: vt.texture.clone(),
                    width: surf.width,
                    height: surf.height,
                    format: vt.desc.format,
                    slab,
                    dst_bytes_per_row: *bytes_per_row,
                })
            }
            _ => Some(PresentMode::DirectFlushOnly { wgpu_dev, wgpu_queue }),
        }
    }

    pub fn present_canvas_texture_async(
        &self,
        client_id: ClientId,
        request_id: u64,
        device_id: DeviceId,
        texture_id: TextureId,
        surface_id: SharedSurfaceId,
    ) {
        let Some(mode) = self.resolve_present_mode(client_id, device_id, texture_id, surface_id, false) else {
            self.enqueue_present_work(PresentWork::EmitImmediate {
                client_id,
                request_id,
                ok: false,
            });
            return;
        };

        match mode {
            PresentMode::SyncOnly { .. } => {
                self.enqueue_present_work(PresentWork::EmitImmediate {
                    client_id,
                    request_id,
                    ok: true,
                });
            }
            PresentMode::DirectFlushOnly { wgpu_dev, wgpu_queue } => {
                let sub_idx = wgpu_queue.submit([]);
                #[cfg(target_os = "macos")]
                let fence = crate::macos_iosurface::commit_metal_queue_schedule_fence(&wgpu_queue);
                self.schedule_device_poll(wgpu_dev.clone());
                {
                    let mut guard = self.inner.lock().unwrap();
                    if let Some(surf) = guard
                        .clients
                        .get_mut(&client_id)
                        .and_then(|c| c.shared_surfaces.get_mut(&surface_id))
                    {
                        surf.in_flight = sub_idx.map(|sub| (wgpu_dev, sub));
                    }
                }
                #[cfg(target_os = "macos")]
                if let Some(fence) = fence {
                    self.enqueue_present_work(PresentWork::WaitMetalScheduled {
                        client_id,
                        request_id,
                        fence,
                    });
                    return;
                }
                self.enqueue_present_work(PresentWork::EmitImmediate {
                    client_id,
                    request_id,
                    ok: true,
                });
            }
            PresentMode::CopyToSlab {
                wgpu_dev,
                wgpu_queue,
                texture,
                width,
                height,
                format,
                slab,
                dst_bytes_per_row,
            } => {
                if width == 0 || height == 0 {
                    self.enqueue_present_work(PresentWork::EmitImmediate {
                        client_id,
                        request_id,
                        ok: true,
                    });
                    return;
                }
                let src_bpp = format.bytes_per_block();
                let aligned_bpr = (width * src_bpp).div_ceil(256) * 256;
                let buf_size = u64::from(aligned_bpr) * u64::from(height);
                let staging = wgpu_dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("webgpu-canvas-present-staging"),
                    size: buf_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut enc = wgpu_dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("webgpu-canvas-present-copy"),
                });
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(aligned_bpr),
                            rows_per_image: Some(height),
                        },
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                wgpu_queue.submit([enc.finish()]);
                let (tx, rx) = std::sync::mpsc::channel();
                staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
                let _ = wgpu_dev.poll(wgpu::PollType::Poll);
                self.schedule_device_wait(wgpu_dev);
                self.enqueue_present_work(PresentWork::FinishSlabCopy {
                    client_id,
                    request_id,
                    staging,
                    rx,
                    width,
                    height,
                    format,
                    aligned_bpr,
                    slab,
                    dst_bytes_per_row,
                });
            }
        }
    }

    pub fn present_canvas_texture(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        texture_id: TextureId,
        surface_id: SharedSurfaceId,
        wait_for_gpu: bool,
    ) -> bool {
        let Some(mode) = self.resolve_present_mode(client_id, device_id, texture_id, surface_id, wait_for_gpu) else {
            return false;
        };

        match mode {
            PresentMode::SyncOnly { wgpu_dev, wgpu_queue } => {
                wgpu_queue.submit([]);
                let _ = wgpu_dev.poll(wgpu::PollType::wait_indefinitely());
                self.flush_presenter();
                true
            }
            PresentMode::DirectFlushOnly { wgpu_dev, wgpu_queue } => {
                if wait_for_gpu {
                    wgpu_queue.submit([]);
                    let _ = wgpu_dev.poll(wgpu::PollType::wait_indefinitely());
                    self.flush_presenter();
                    let mut guard = self.inner.lock().unwrap();
                    if let Some(surf) = guard
                        .clients
                        .get_mut(&client_id)
                        .and_then(|c| c.shared_surfaces.get_mut(&surface_id))
                    {
                        surf.in_flight = None;
                    }
                } else {
                    let sub_idx = wgpu_queue.submit([]);
                    #[cfg(target_os = "macos")]
                    if let Some(fence) = crate::macos_iosurface::commit_metal_queue_schedule_fence(&wgpu_queue) {
                        fence.wait_until_scheduled();
                    }
                    let _ = wgpu_dev.poll(wgpu::PollType::Poll);
                    let mut guard = self.inner.lock().unwrap();
                    if let Some(surf) = guard
                        .clients
                        .get_mut(&client_id)
                        .and_then(|c| c.shared_surfaces.get_mut(&surface_id))
                    {
                        surf.in_flight = sub_idx.map(|sub| (wgpu_dev, sub));
                    }
                }
                true
            }
            PresentMode::CopyToSlab {
                wgpu_dev,
                wgpu_queue,
                texture,
                width,
                height,
                format,
                slab,
                dst_bytes_per_row,
            } => {
                if width == 0 || height == 0 {
                    return true;
                }
                let src_bpp = format.bytes_per_block();
                let aligned_bpr = (width * src_bpp).div_ceil(256) * 256;
                let buf_size = u64::from(aligned_bpr) * u64::from(height);
                let staging = wgpu_dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("webgpu-canvas-present-staging"),
                    size: buf_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut enc = wgpu_dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("webgpu-canvas-present-copy"),
                });
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(aligned_bpr),
                            rows_per_image: Some(height),
                        },
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                wgpu_queue.submit([enc.finish()]);
                let (tx, rx) = std::sync::mpsc::channel();
                staging.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                    let _ = tx.send(res);
                });
                let _ = wgpu_dev.poll(wgpu::PollType::wait_indefinitely());
                if !matches!(rx.recv(), Ok(Ok(()))) {
                    return false;
                }
                Self::copy_mapped_staging_to_slab(
                    &staging,
                    width,
                    height,
                    format,
                    aligned_bpr,
                    &slab,
                    dst_bytes_per_row,
                )
            }
        }
    }

    pub fn destroy_texture(&self, client_id: ClientId, texture_id: TextureId) {
        let mut wgpu_to_destroy: Option<wgpu::Texture> = None;
        {
            let mut guard = self.inner.lock().unwrap();
            let mut release: Option<(DeviceId, u64)> = None;
            if let Some(client) = guard.clients.get_mut(&client_id)
                && let Some(rec) = client.textures.get_mut(&texture_id)
                && let TextureRecord::Valid(vt) = rec
            {
                client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
                let device_id = vt.device_id;
                let bytes = vt.byte_size;
                wgpu_to_destroy = Some(vt.texture.clone());
                *rec = TextureRecord::Destroyed {
                    device_id,
                    desc: vt.desc.clone(),
                };
                release = Some((device_id, bytes));
            }
            if let Some((dev_id, bytes)) = release {
                guard.quotas.release_gpu_bytes(client_id, dev_id, bytes);
            }
        }

        if let Some(tex) = wgpu_to_destroy {
            self.schedule_deferred_destroy(DeferredDestroy::Texture(tex));
        }
    }

    fn resolve_and_validate_texture_view_meta(
        tex_desc: &TextureDesc,
        view_desc: &TextureViewDesc,
        device_features: wgpu::Features,
    ) -> Result<TextureViewMeta, String> {
        let wgpu_tex_fmt = wire_texture_format_to_wgpu(tex_desc.format)
            .ok_or_else(|| format!("Unsupported GPUTextureFormat {:?}", tex_desc.format))?;

        match view_desc.aspect {
            TextureAspect::All => {}
            TextureAspect::DepthOnly => {
                if !wgpu_tex_fmt.has_depth_aspect() {
                    return Err("TextureAspect::DepthOnly requires a depth texture format".to_owned());
                }
            }
            TextureAspect::StencilOnly => {
                if !wgpu_tex_fmt.has_stencil_aspect() {
                    return Err("TextureAspect::StencilOnly requires a stencil texture format".to_owned());
                }
            }
        }

        let resolved_format = match view_desc.format {
            Some(fmt) => {
                let allowed = fmt == tex_desc.format
                    || tex_desc.view_formats.contains(&fmt)
                    || (view_desc.aspect == TextureAspect::DepthOnly
                        && matches!(
                            (tex_desc.format, fmt),
                            (TextureFormat::Depth24PlusStencil8, TextureFormat::Depth24Plus)
                                | (TextureFormat::Depth32FloatStencil8, TextureFormat::Depth32Float)
                        ))
                    || (view_desc.aspect == TextureAspect::StencilOnly
                        && matches!(
                            (tex_desc.format, fmt),
                            (
                                TextureFormat::Depth24PlusStencil8 | TextureFormat::Depth32FloatStencil8,
                                TextureFormat::Stencil8
                            )
                        ));
                if !allowed {
                    return Err(format!(
                        "GPUTextureView format {:?} is not compatible with texture format {:?}",
                        fmt, tex_desc.format
                    ));
                }
                fmt
            }
            None => match (view_desc.aspect, tex_desc.format) {
                (TextureAspect::DepthOnly, TextureFormat::Depth24PlusStencil8) => TextureFormat::Depth24Plus,
                (TextureAspect::DepthOnly, TextureFormat::Depth32FloatStencil8) => TextureFormat::Depth32Float,
                (
                    TextureAspect::StencilOnly,
                    TextureFormat::Depth24PlusStencil8 | TextureFormat::Depth32FloatStencil8,
                ) => TextureFormat::Stencil8,
                _ => tex_desc.format,
            },
        };

        let wgpu_view_fmt = wire_texture_format_to_wgpu(resolved_format)
            .ok_or_else(|| format!("Unsupported GPUTextureView format {resolved_format:?}"))?;

        if (view_desc.usage & texture_usage::ALL_VALID) != view_desc.usage {
            return Err("GPUTextureView usage flags contain invalid bits".to_owned());
        }
        let resolved_usage = if view_desc.usage == 0 {
            tex_desc.usage
        } else {
            if (view_desc.usage & !tex_desc.usage) != 0 {
                return Err("GPUTextureView usage must be a subset of texture usage".to_owned());
            }
            if (tex_desc.usage & texture_usage::TRANSIENT_ATTACHMENT) != 0 && view_desc.usage != tex_desc.usage {
                return Err("TRANSIENT_ATTACHMENT texture view cannot subset texture usage".to_owned());
            }
            view_desc.usage
        };

        let allowed_usages = wgpu_view_fmt.guaranteed_format_features(device_features).allowed_usages;
        let wgpu_view_usage = wire_texture_usage_to_wgpu(resolved_usage);
        if !allowed_usages.contains(wgpu_view_usage) {
            return Err(format!(
                "GPUTextureView usage 0x{resolved_usage:x} is not supported for format {resolved_format:?}"
            ));
        }

        if view_desc.base_mip_level >= tex_desc.mip_level_count {
            return Err("GPUTextureView baseMipLevel out of range".to_owned());
        }
        let mip_level_count = view_desc
            .mip_level_count
            .unwrap_or(tex_desc.mip_level_count - view_desc.base_mip_level);
        if mip_level_count == 0
            || view_desc
                .base_mip_level
                .checked_add(mip_level_count)
                .is_none_or(|end| end > tex_desc.mip_level_count)
        {
            return Err("GPUTextureView mipLevelCount out of range".to_owned());
        }

        let total_layers = if tex_desc.dimension == TextureDimension::D2 {
            tex_desc.size.depth_or_array_layers
        } else {
            1
        };
        if view_desc.base_array_layer >= total_layers {
            return Err("GPUTextureView baseArrayLayer out of range".to_owned());
        }

        let dimension = view_desc.dimension.unwrap_or(match tex_desc.dimension {
            TextureDimension::D1 => TextureViewDimension::D1,
            TextureDimension::D3 => TextureViewDimension::D3,
            TextureDimension::D2 => {
                if tex_desc.size.depth_or_array_layers > 1 {
                    TextureViewDimension::D2Array
                } else {
                    TextureViewDimension::D2
                }
            }
        });

        let array_layer_count = view_desc.array_layer_count.unwrap_or_else(|| match dimension {
            TextureViewDimension::D1 | TextureViewDimension::D2 | TextureViewDimension::D3 => 1,
            TextureViewDimension::Cube => 6,
            TextureViewDimension::D2Array | TextureViewDimension::CubeArray => {
                total_layers.saturating_sub(view_desc.base_array_layer)
            }
        });

        if array_layer_count == 0
            || view_desc
                .base_array_layer
                .checked_add(array_layer_count)
                .is_none_or(|end| end > total_layers)
        {
            return Err("GPUTextureView arrayLayerCount out of range".to_owned());
        }

        let dim_ok = match dimension {
            TextureViewDimension::D1 => tex_desc.dimension == TextureDimension::D1 && array_layer_count == 1,
            TextureViewDimension::D2 => tex_desc.dimension == TextureDimension::D2 && array_layer_count == 1,
            TextureViewDimension::D2Array => tex_desc.dimension == TextureDimension::D2 && tex_desc.sample_count == 1,
            TextureViewDimension::Cube => {
                tex_desc.dimension == TextureDimension::D2
                    && array_layer_count == 6
                    && tex_desc.size.width == tex_desc.size.height
                    && tex_desc.sample_count == 1
            }
            TextureViewDimension::CubeArray => {
                tex_desc.dimension == TextureDimension::D2
                    && array_layer_count.is_multiple_of(6)
                    && tex_desc.size.width == tex_desc.size.height
                    && tex_desc.sample_count == 1
            }
            TextureViewDimension::D3 => {
                tex_desc.dimension == TextureDimension::D3 && array_layer_count == 1 && tex_desc.sample_count == 1
            }
        };
        if !dim_ok {
            return Err(format!(
                "GPUTextureView dimension {dimension:?} is incompatible with texture descriptor"
            ));
        }

        let wgpu_swizzle = wire_swizzle_to_wgpu(view_desc.swizzle)?;
        let is_identity_swizzle = wgpu_swizzle == wgpu::TextureComponentSwizzle::default();
        if !is_identity_swizzle && !device_features.contains(wgpu::Features::TEXTURE_COMPONENT_SWIZZLE) {
            return Err("Non-identity texture view swizzle requires 'texture-component-swizzle' feature".to_owned());
        }

        let mip_width = (tex_desc.size.width >> view_desc.base_mip_level).max(1);
        let mip_height = if tex_desc.dimension == TextureDimension::D1 {
            1
        } else {
            (tex_desc.size.height >> view_desc.base_mip_level).max(1)
        };
        let mip_depth_or_layers = if tex_desc.dimension == TextureDimension::D3 {
            (tex_desc.size.depth_or_array_layers >> view_desc.base_mip_level).max(1)
        } else {
            array_layer_count
        };

        Ok(TextureViewMeta {
            format: resolved_format,
            dimension,
            tex_dimension: tex_desc.dimension,
            usage: resolved_usage,
            sample_count: tex_desc.sample_count,
            base_mip_level: view_desc.base_mip_level,
            mip_level_count,
            base_array_layer: view_desc.base_array_layer,
            array_layer_count,
            mip_width,
            mip_height,
            mip_depth_or_layers,
            aspect: view_desc.aspect,
            is_identity_swizzle,
        })
    }

    pub fn create_texture_view(
        &self,
        client_id: ClientId,
        texture_id: TextureId,
        view_id: TextureViewId,
        desc: &TextureViewDesc,
    ) {
        enum ViewPrep {
            Live {
                device_id: DeviceId,
                wgpu_dev: wgpu::Device,
                texture: wgpu::Texture,
                tex_desc: TextureDesc,
            },
            Destroyed {
                device_id: DeviceId,
                tex_desc: TextureDesc,
                features: wgpu::Features,
            },
        }
        let prep = {
            let guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get(&client_id) else {
                return;
            };
            match client.textures.get(&texture_id) {
                Some(TextureRecord::Valid(vt)) => {
                    let Some(dev) = client.devices.get(&vt.device_id) else {
                        return;
                    };
                    if dev.is_lost {
                        return;
                    }
                    let Some(wgpu_dev) = dev.device.clone() else {
                        return;
                    };
                    Ok(ViewPrep::Live {
                        device_id: vt.device_id,
                        wgpu_dev,
                        texture: vt.texture.clone(),
                        tex_desc: vt.desc.clone(),
                    })
                }
                Some(TextureRecord::Invalid { device_id, reason }) => {
                    Err((*device_id, format!("createView on invalid GPUTexture: {reason}")))
                }
                Some(TextureRecord::Destroyed {
                    device_id,
                    desc: tex_desc,
                }) => {
                    let Some(dev) = client.devices.get(device_id) else {
                        return;
                    };
                    if dev.is_lost {
                        return;
                    }
                    let Some(wgpu_dev) = dev.device.clone() else {
                        return;
                    };
                    Ok(ViewPrep::Destroyed {
                        device_id: *device_id,
                        tex_desc: tex_desc.clone(),
                        features: wgpu_dev.features(),
                    })
                }
                None => return,
            }
        };

        let (device_id, wgpu_dev, texture, tex_desc) = match prep {
            Ok(ViewPrep::Live {
                device_id,
                wgpu_dev,
                texture,
                tex_desc,
            }) => (device_id, wgpu_dev, texture, tex_desc),
            Ok(ViewPrep::Destroyed {
                device_id,
                tex_desc,
                features,
            }) => {
                match Self::resolve_and_validate_texture_view_meta(&tex_desc, desc, features) {
                    Ok(meta) => {
                        let mut guard = self.inner.lock().unwrap();
                        guard.clients.entry(client_id).or_default().texture_views.insert(
                            view_id,
                            TextureViewRecord::DestroyedTexture {
                                device_id,
                                texture_id,
                                meta,
                            },
                        );
                    }
                    Err(reason) => {
                        let ev = {
                            let mut guard = self.inner.lock().unwrap();
                            guard
                                .clients
                                .entry(client_id)
                                .or_default()
                                .texture_views
                                .insert(view_id, TextureViewRecord::Invalid { reason: reason.clone() });
                            guard.record_device_error(
                                client_id,
                                device_id,
                                GpuErrorPayload {
                                    kind: GpuErrorKind::Validation,
                                    message: reason,
                                },
                            )
                        };
                        self.emit_single(ev);
                    }
                }
                return;
            }
            Err((device_id, reason)) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard
                        .clients
                        .entry(client_id)
                        .or_default()
                        .texture_views
                        .insert(view_id, TextureViewRecord::Invalid { reason: reason.clone() });
                    guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: reason,
                        },
                    )
                };
                self.emit_single(ev);
                return;
            }
        };

        let meta = match Self::resolve_and_validate_texture_view_meta(&tex_desc, desc, wgpu_dev.features()) {
            Ok(m) => m,
            Err(reason) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard
                        .clients
                        .entry(client_id)
                        .or_default()
                        .texture_views
                        .insert(view_id, TextureViewRecord::Invalid { reason: reason.clone() });
                    guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: reason,
                        },
                    )
                };
                self.emit_single(ev);
                return;
            }
        };
        let wgpu_view_desc = wgpu::TextureViewDescriptor {
            label: (!desc.label.is_empty()).then_some(desc.label.as_str()),
            format: desc.format.and_then(wire_texture_format_to_wgpu),
            dimension: desc.dimension.map(wire_texture_view_dimension_to_wgpu),
            usage: (desc.usage != 0).then(|| wire_texture_usage_to_wgpu(desc.usage)),
            aspect: wire_texture_aspect_to_wgpu(desc.aspect),
            base_mip_level: desc.base_mip_level,
            mip_level_count: desc.mip_level_count,
            base_array_layer: desc.base_array_layer,
            array_layer_count: desc.array_layer_count,
            swizzle: wire_swizzle_to_wgpu(desc.swizzle).unwrap_or_default(),
        };

        let created = run_scoped_wgpu_op(&wgpu_dev, || texture.create_view(&wgpu_view_desc));
        match created {
            Ok(view) => {
                let mut guard = self.inner.lock().unwrap();
                guard.clients.entry(client_id).or_default().texture_views.insert(
                    view_id,
                    TextureViewRecord::Valid(ValidTextureView {
                        device_id,
                        texture_id,
                        view,
                        meta,
                    }),
                );
            }
            Err(err) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().texture_views.insert(
                        view_id,
                        TextureViewRecord::Invalid {
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
            }
        }
    }

    pub fn create_sampler(&self, client_id: ClientId, device_id: DeviceId, sampler_id: SamplerId, desc: &SamplerDesc) {
        let wgpu_dev = {
            let guard = self.inner.lock().unwrap();
            let Some(dev) = guard.clients.get(&client_id).and_then(|c| c.devices.get(&device_id)) else {
                return;
            };
            if dev.is_lost {
                return;
            }
            let Some(d) = dev.device.clone() else {
                return;
            };
            d
        };

        if desc.lod_min_clamp < 0.0 || desc.lod_max_clamp < desc.lod_min_clamp || desc.max_anisotropy < 1 {
            let reason = "Invalid GPUSampler lodMinClamp, lodMaxClamp, or maxAnisotropy".to_owned();
            let ev = {
                let mut guard = self.inner.lock().unwrap();
                guard
                    .clients
                    .entry(client_id)
                    .or_default()
                    .samplers
                    .insert(sampler_id, SamplerRecord::Invalid { reason: reason.clone() });
                guard.record_device_error(
                    client_id,
                    device_id,
                    GpuErrorPayload {
                        kind: GpuErrorKind::Validation,
                        message: reason,
                    },
                )
            };
            self.emit_single(ev);
            return;
        }

        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_sampler(&wgpu::SamplerDescriptor {
                label: (!desc.label.is_empty()).then_some(desc.label.as_str()),
                address_mode_u: wire_address_mode_to_wgpu(desc.address_mode_u),
                address_mode_v: wire_address_mode_to_wgpu(desc.address_mode_v),
                address_mode_w: wire_address_mode_to_wgpu(desc.address_mode_w),
                mag_filter: wire_filter_mode_to_wgpu(desc.mag_filter),
                min_filter: wire_filter_mode_to_wgpu(desc.min_filter),
                mipmap_filter: match desc.mipmap_filter {
                    FilterMode::Nearest => wgpu::MipmapFilterMode::Nearest,
                    FilterMode::Linear => wgpu::MipmapFilterMode::Linear,
                },
                lod_min_clamp: desc.lod_min_clamp,
                lod_max_clamp: desc.lod_max_clamp,
                compare: desc.compare.map(wire_compare_function_to_wgpu),
                anisotropy_clamp: desc.max_anisotropy,
                border_color: None,
            })
        });

        match created {
            Ok(sampler) => {
                let mut guard = self.inner.lock().unwrap();
                guard
                    .clients
                    .entry(client_id)
                    .or_default()
                    .samplers
                    .insert(sampler_id, SamplerRecord::Valid { device_id, sampler });
            }
            Err(err) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().samplers.insert(
                        sampler_id,
                        SamplerRecord::Invalid {
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
            }
        }
    }

    pub fn create_render_pipeline_inner(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        pipeline_id: RenderPipelineId,
        desc: &RenderPipelineDesc,
    ) -> Result<(), CreatePipelineFailure> {
        let (wgpu_dev, limits, _features_mask, layout, v_mod, f_mod) = {
            let guard = self.inner.lock().unwrap();
            let client = guard
                .clients
                .get(&client_id)
                .ok_or_else(|| CreatePipelineFailure::Validation("Unknown client".to_owned()))?;
            let dev = client
                .devices
                .get(&device_id)
                .ok_or_else(|| CreatePipelineFailure::Validation("Unknown device".to_owned()))?;
            if dev.is_lost {
                return Err(CreatePipelineFailure::Validation("Device is lost".to_owned()));
            }
            let wgpu_dev = dev
                .device
                .clone()
                .ok_or_else(|| CreatePipelineFailure::Internal("Missing wgpu device".to_owned()))?;

            let layout = match desc.layout {
                PipelineLayoutChoice::Auto => None,
                PipelineLayoutChoice::Explicit(pl_id) => match client.pipeline_layouts.get(&pl_id) {
                    Some(PipelineLayoutRecord::Valid {
                        device_id: pl_dev,
                        layout,
                    }) if *pl_dev == device_id => Some(layout.clone()),
                    Some(PipelineLayoutRecord::Invalid { reason }) => {
                        return Err(CreatePipelineFailure::Validation(format!(
                            "Invalid PipelineLayout: {reason}"
                        )));
                    }
                    _ => {
                        return Err(CreatePipelineFailure::Validation(
                            "Unknown or cross-device PipelineLayout".to_owned(),
                        ));
                    }
                },
            };

            let v_mod = match client.shader_modules.get(&desc.vertex.module) {
                Some(ShaderModuleRecord::Valid(sm)) if sm.device_id == device_id => {
                    (sm.module.clone(), sm.validated.clone())
                }
                Some(ShaderModuleRecord::Invalid { reason, .. }) => {
                    return Err(CreatePipelineFailure::Validation(format!(
                        "Invalid vertex ShaderModule: {reason}"
                    )));
                }
                _ => {
                    return Err(CreatePipelineFailure::Validation(
                        "Unknown or cross-device vertex ShaderModule".to_owned(),
                    ));
                }
            };

            let f_mod = match &desc.fragment {
                Some(frag) => match client.shader_modules.get(&frag.module) {
                    Some(ShaderModuleRecord::Valid(sm)) if sm.device_id == device_id => {
                        Some((sm.module.clone(), sm.validated.clone()))
                    }
                    Some(ShaderModuleRecord::Invalid { reason, .. }) => {
                        return Err(CreatePipelineFailure::Validation(format!(
                            "Invalid fragment ShaderModule: {reason}"
                        )));
                    }
                    _ => {
                        return Err(CreatePipelineFailure::Validation(
                            "Unknown or cross-device fragment ShaderModule".to_owned(),
                        ));
                    }
                },
                None => None,
            };

            (wgpu_dev, dev.limits, dev.features_mask, layout, v_mod, f_mod)
        };

        let v_ep = validate_render_entry_point(
            &v_mod.1.vertex_entry_points,
            "vertex",
            desc.vertex.entry_point.as_deref(),
            &limits,
        )
        .map_err(CreatePipelineFailure::Validation)?;
        validate_pipeline_overrides(&v_mod.1, &desc.vertex.constants).map_err(CreatePipelineFailure::Validation)?;

        if desc.vertex.buffers.len() > limits.max_vertex_buffers as usize {
            return Err(CreatePipelineFailure::Validation(format!(
                "Vertex buffer count {} exceeds maxVertexBuffers={}",
                desc.vertex.buffers.len(),
                limits.max_vertex_buffers
            )));
        }
        let mut total_attrs = 0usize;
        for vb in desc.vertex.buffers.iter().flatten() {
            if vb.array_stride > u64::from(limits.max_vertex_buffer_array_stride) {
                return Err(CreatePipelineFailure::Validation(format!(
                    "Vertex buffer stride {} exceeds maxVertexBufferArrayStride={}",
                    vb.array_stride, limits.max_vertex_buffer_array_stride
                )));
            }
            total_attrs += vb.attributes.len();
        }
        if total_attrs > limits.max_vertex_attributes as usize {
            return Err(CreatePipelineFailure::Validation(format!(
                "Vertex attribute count {total_attrs} exceeds maxVertexAttributes={}",
                limits.max_vertex_attributes
            )));
        }

        let v_constants: Vec<(&str, f64)> = desc.vertex.constants.iter().map(|(k, v)| (k.as_str(), *v)).collect();

        let owned_attrs: Vec<Vec<wgpu::VertexAttribute>> = desc
            .vertex
            .buffers
            .iter()
            .map(|opt_vb| {
                opt_vb
                    .as_ref()
                    .map(|vb| {
                        vb.attributes
                            .iter()
                            .map(|a| wgpu::VertexAttribute {
                                format: wire_vertex_format_to_wgpu(a.format),
                                offset: a.offset,
                                shader_location: a.shader_location,
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            })
            .collect();

        let vertex_buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = desc
            .vertex
            .buffers
            .iter()
            .enumerate()
            .map(|(i, opt_vb)| {
                opt_vb.as_ref().map(|vb| wgpu::VertexBufferLayout {
                    array_stride: vb.array_stride,
                    step_mode: wire_vertex_step_mode_to_wgpu(vb.step_mode),
                    attributes: &owned_attrs[i],
                })
            })
            .collect();

        let f_ep_name: Option<String>;
        let f_constants: Vec<(&str, f64)>;
        let color_targets: Vec<Option<wgpu::ColorTargetState>>;

        if let (Some(frag), Some((_, f_validated))) = (&desc.fragment, &f_mod) {
            let f_ep = validate_render_entry_point(
                &f_validated.fragment_entry_points,
                "fragment",
                frag.entry_point.as_deref(),
                &limits,
            )
            .map_err(CreatePipelineFailure::Validation)?;
            validate_pipeline_overrides(f_validated, &frag.constants).map_err(CreatePipelineFailure::Validation)?;
            if frag.targets.len() > limits.max_color_attachments as usize {
                return Err(CreatePipelineFailure::Validation(format!(
                    "Color target count {} exceeds maxColorAttachments={}",
                    frag.targets.len(),
                    limits.max_color_attachments
                )));
            }
            f_ep_name = Some(f_ep.name.clone());
            f_constants = frag.constants.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            color_targets = frag
                .targets
                .iter()
                .map(|opt_t| {
                    opt_t
                        .map(|t| {
                            let fmt = wire_texture_format_to_wgpu(t.format).ok_or_else(|| {
                                CreatePipelineFailure::Validation(format!("Unsupported target format {:?}", t.format))
                            })?;
                            Ok(wgpu::ColorTargetState {
                                format: fmt,
                                blend: t.blend.map(wire_blend_state_to_wgpu),
                                write_mask: wire_color_write_to_wgpu(t.write_mask),
                            })
                        })
                        .transpose()
                })
                .collect::<Result<Vec<_>, _>>()?;
        } else {
            f_ep_name = None;
            f_constants = Vec::new();
            color_targets = Vec::new();
        }

        let depth_stencil = match desc.depth_stencil {
            Some(ds) => {
                let fmt = wire_texture_format_to_wgpu(ds.format).ok_or_else(|| {
                    CreatePipelineFailure::Validation(format!("Unsupported depthStencil format {:?}", ds.format))
                })?;
                Some(wgpu::DepthStencilState {
                    format: fmt,
                    depth_write_enabled: ds.depth_write_enabled,
                    depth_compare: ds.depth_compare.map(wire_compare_function_to_wgpu),
                    stencil: wgpu::StencilState {
                        front: wire_stencil_face_to_wgpu(ds.stencil_front),
                        back: wire_stencil_face_to_wgpu(ds.stencil_back),
                        read_mask: ds.stencil_read_mask,
                        write_mask: ds.stencil_write_mask,
                    },
                    bias: wgpu::DepthBiasState {
                        constant: ds.depth_bias,
                        slope_scale: ds.depth_bias_slope_scale,
                        clamp: ds.depth_bias_clamp,
                    },
                })
            }
            None => None,
        };

        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: (!desc.label.is_empty()).then_some(desc.label.as_str()),
                layout: layout.as_ref(),
                vertex: wgpu::VertexState {
                    module: &v_mod.0,
                    entry_point: Some(v_ep.name.as_str()),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &v_constants,
                        zero_initialize_workgroup_memory: true,
                    },
                    buffers: &vertex_buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: wire_primitive_topology_to_wgpu(desc.primitive.topology),
                    strip_index_format: desc.primitive.strip_index_format.map(wire_index_format_to_wgpu),
                    front_face: wire_front_face_to_wgpu(desc.primitive.front_face),
                    cull_mode: wire_cull_mode_to_wgpu(desc.primitive.cull_mode),
                    unclipped_depth: desc.primitive.unclipped_depth,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: desc.multisample.count,
                    mask: u64::from(desc.multisample.mask),
                    alpha_to_coverage_enabled: desc.multisample.alpha_to_coverage_enabled,
                },
                fragment: f_mod.as_ref().map(|(fm, _)| wgpu::FragmentState {
                    module: fm,
                    entry_point: f_ep_name.as_deref(),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &f_constants,
                        zero_initialize_workgroup_memory: true,
                    },
                    targets: &color_targets,
                }),
                multiview_mask: None,
                cache: None,
            })
        });

        match created {
            Ok(pipeline) => {
                let mut auto_bgls = Vec::new();
                if matches!(desc.layout, PipelineLayoutChoice::Auto) {
                    for (idx, &bgl_id) in desc.auto_bind_group_layout_ids.iter().enumerate() {
                        if !bgl_id.is_valid() {
                            continue;
                        }
                        let extracted = run_scoped_wgpu_op(&wgpu_dev, || pipeline.get_bind_group_layout(idx as u32));
                        auto_bgls.push((bgl_id, extracted));
                    }
                }
                let mut guard = self.inner.lock().unwrap();
                let client = guard.clients.entry(client_id).or_default();
                for (bgl_id, res) in auto_bgls {
                    match res {
                        Ok(layout) => {
                            client
                                .bind_group_layouts
                                .insert(bgl_id, BindGroupLayoutRecord::Valid { device_id, layout });
                        }
                        Err(e) => {
                            client
                                .bind_group_layouts
                                .insert(bgl_id, BindGroupLayoutRecord::Invalid { reason: e.message });
                        }
                    }
                }
                client
                    .render_pipelines
                    .insert(pipeline_id, RenderPipelineRecord::Valid { device_id, pipeline });
                Ok(())
            }
            Err(err) => {
                let mut guard = self.inner.lock().unwrap();
                let client = guard.clients.entry(client_id).or_default();
                client.render_pipelines.insert(
                    pipeline_id,
                    RenderPipelineRecord::Invalid {
                        device_id,
                        reason: err.message.clone(),
                    },
                );
                for &bgl_id in &desc.auto_bind_group_layout_ids {
                    if bgl_id.is_valid() {
                        client.bind_group_layouts.insert(
                            bgl_id,
                            BindGroupLayoutRecord::Invalid {
                                reason: format!("Derived from invalid RenderPipeline: {}", err.message),
                            },
                        );
                    }
                }
                Err(match err.kind {
                    GpuErrorKind::Internal => CreatePipelineFailure::Internal(err.message),
                    _ => CreatePipelineFailure::Validation(err.message),
                })
            }
        }
    }

    pub fn create_render_pipeline(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        pipeline_id: RenderPipelineId,
        desc: &RenderPipelineDesc,
    ) {
        if let Err(failure) = self.create_render_pipeline_inner(client_id, device_id, pipeline_id, desc) {
            let (kind, msg) = match failure {
                CreatePipelineFailure::Validation(m) => (GpuErrorKind::Validation, m),
                CreatePipelineFailure::Internal(m) => (GpuErrorKind::Internal, m),
            };
            let ev = {
                let mut guard = self.inner.lock().unwrap();
                let client = guard.clients.entry(client_id).or_default();
                client.render_pipelines.insert(
                    pipeline_id,
                    RenderPipelineRecord::Invalid {
                        device_id,
                        reason: msg.clone(),
                    },
                );
                for &bgl_id in &desc.auto_bind_group_layout_ids {
                    if bgl_id.is_valid() {
                        client.bind_group_layouts.insert(
                            bgl_id,
                            BindGroupLayoutRecord::Invalid {
                                reason: format!("Derived from invalid RenderPipeline: {msg}"),
                            },
                        );
                    }
                }
                guard.record_device_error(client_id, device_id, GpuErrorPayload { kind, message: msg })
            };
            self.emit_single(ev);
        }
    }

    pub fn create_render_pipeline_async(
        &self,
        client_id: ClientId,
        request_id: u64,
        device_id: DeviceId,
        pipeline_id: RenderPipelineId,
        desc: &RenderPipelineDesc,
    ) {
        let res = self.create_render_pipeline_inner(client_id, device_id, pipeline_id, desc);
        let (status, error_message) = match res {
            Ok(()) => (0, String::new()),
            Err(CreatePipelineFailure::Validation(m)) => (1, m),
            Err(CreatePipelineFailure::Internal(m)) => (2, m),
        };
        self.emit_single(Some(RuntimeEvent::RenderPipelineAsyncComplete {
            client_id,
            request_id,
            status,
            error_message,
        }));
    }

    pub fn get_render_pipeline_bind_group_layout(
        &self,
        client_id: ClientId,
        pipeline_id: RenderPipelineId,
        group_index: u32,
        out_layout_id: BindGroupLayoutId,
    ) {
        let prep = {
            let guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get(&client_id) else {
                return;
            };
            match client.render_pipelines.get(&pipeline_id) {
                Some(RenderPipelineRecord::Valid { device_id, pipeline }) => {
                    let Some(dev) = client.devices.get(device_id) else {
                        return;
                    };
                    if dev.is_lost {
                        return;
                    }
                    let Some(wgpu_dev) = dev.device.clone() else {
                        return;
                    };
                    if u64::from(group_index) >= u64::from(dev.limits.max_bind_groups) {
                        Err((*device_id, format!("BindGroup index {group_index} out of range")))
                    } else {
                        Ok((*device_id, wgpu_dev, pipeline.clone()))
                    }
                }
                Some(RenderPipelineRecord::Invalid { device_id, reason }) => {
                    Err((*device_id, format!("RenderPipeline is invalid: {reason}")))
                }
                None => return,
            }
        };

        match prep {
            Ok((device_id, wgpu_dev, pipeline)) => {
                match run_scoped_wgpu_op(&wgpu_dev, || pipeline.get_bind_group_layout(group_index)) {
                    Ok(layout) => {
                        let mut guard = self.inner.lock().unwrap();
                        guard
                            .clients
                            .entry(client_id)
                            .or_default()
                            .bind_group_layouts
                            .insert(out_layout_id, BindGroupLayoutRecord::Valid { device_id, layout });
                    }
                    Err(err) => {
                        let ev = {
                            let mut guard = self.inner.lock().unwrap();
                            guard.clients.entry(client_id).or_default().bind_group_layouts.insert(
                                out_layout_id,
                                BindGroupLayoutRecord::Invalid {
                                    reason: err.message.clone(),
                                },
                            );
                            guard.record_device_error(client_id, device_id, err)
                        };
                        self.emit_single(ev);
                    }
                }
            }
            Err((device_id, reason)) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard
                        .clients
                        .entry(client_id)
                        .or_default()
                        .bind_group_layouts
                        .insert(out_layout_id, BindGroupLayoutRecord::Invalid { reason: reason.clone() });
                    guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: reason,
                        },
                    )
                };
                self.emit_single(ev);
            }
        }
    }

    pub fn create_render_bundle(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        bundle_id: RenderBundleId,
        desc: &RenderBundleCreateDesc,
    ) {
        let mut referenced_buffers = Vec::new();
        let mut referenced_textures = Vec::new();

        let ev = {
            let mut guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get(&client_id) else {
                return;
            };
            let Some(dev) = client.devices.get(&device_id) else {
                return;
            };
            if dev.is_lost {
                return;
            }
            let Some(wgpu_dev) = dev.device.clone() else {
                return;
            };

            let res: Result<wgpu::RenderBundle, GpuErrorPayload> = (|| {
                let mk_err = |msg: String| GpuErrorPayload {
                    kind: GpuErrorKind::Validation,
                    message: msg,
                };
                let color_formats: Vec<Option<wgpu::TextureFormat>> = desc
                    .descriptor
                    .color_formats
                    .iter()
                    .map(|cf| {
                        cf.map(|f| {
                            wire_texture_format_to_wgpu(f)
                                .ok_or_else(|| mk_err(format!("Unsupported colorFormat {f:?}")))
                        })
                        .transpose()
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                let depth_stencil = match desc.descriptor.depth_stencil_format {
                    Some(f) => {
                        let wf = wire_texture_format_to_wgpu(f)
                            .ok_or_else(|| mk_err(format!("Unsupported depthStencilFormat {f:?}")))?;
                        Some(wgpu::RenderBundleDepthStencil {
                            format: wf,
                            depth_read_only: desc.descriptor.depth_read_only,
                            stencil_read_only: desc.descriptor.stencil_read_only,
                        })
                    }
                    None => None,
                };

                for cmd in &desc.commands {
                    match cmd {
                        RenderBundleCmd::ValidationError(msg) => return Err(mk_err(msg.clone())),
                        RenderBundleCmd::SetPipeline(pid) => match client.render_pipelines.get(pid) {
                            Some(RenderPipelineRecord::Valid { device_id: p_dev, .. }) if *p_dev == device_id => {}
                            Some(RenderPipelineRecord::Invalid { reason, .. }) => {
                                return Err(mk_err(format!("RenderBundle invalid pipeline: {reason}")));
                            }
                            _ => return Err(mk_err("RenderBundle unknown pipeline".to_owned())),
                        },
                        RenderBundleCmd::SetBindGroup {
                            bind_group: Some(bg_id),
                            ..
                        } => match client.bind_groups.get(bg_id) {
                            Some(BindGroupRecord::Valid {
                                device_id: b_dev,
                                referenced_buffers: rbufs,
                                referenced_textures: rtexs,
                                ..
                            }) if *b_dev == device_id => {
                                referenced_buffers.extend(rbufs.iter().map(|&(id, _)| id));
                                referenced_textures.extend(rtexs.iter().copied());
                            }
                            Some(BindGroupRecord::Invalid { reason, .. }) => {
                                return Err(mk_err(format!("RenderBundle invalid bindGroup: {reason}")));
                            }
                            _ => return Err(mk_err("RenderBundle unknown bindGroup".to_owned())),
                        },
                        RenderBundleCmd::SetVertexBuffer {
                            buffer: Some(buf_id), ..
                        } => {
                            let _ = Self::require_buffer_for_command(
                                client,
                                device_id,
                                *buf_id,
                                buffer_usage::VERTEX,
                                "RenderBundle.setVertexBuffer",
                                false,
                            )?;
                            referenced_buffers.push(*buf_id);
                        }
                        RenderBundleCmd::SetIndexBuffer { buffer, .. } => {
                            let _ = Self::require_buffer_for_command(
                                client,
                                device_id,
                                *buffer,
                                buffer_usage::INDEX,
                                "RenderBundle.setIndexBuffer",
                                false,
                            )?;
                            referenced_buffers.push(*buffer);
                        }
                        RenderBundleCmd::DrawIndirect { indirect_buffer, .. }
                        | RenderBundleCmd::DrawIndexedIndirect { indirect_buffer, .. } => {
                            let _ = Self::require_buffer_for_command(
                                client,
                                device_id,
                                *indirect_buffer,
                                buffer_usage::INDIRECT,
                                "RenderBundle.drawIndirect",
                                false,
                            )?;
                            referenced_buffers.push(*indirect_buffer);
                        }
                        _ => {}
                    }
                }

                run_scoped_wgpu_op(&wgpu_dev, || {
                    let mut enc = wgpu_dev.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                        label: (!desc.descriptor.label.is_empty()).then_some(desc.descriptor.label.as_str()),
                        color_formats: &color_formats,
                        depth_stencil,
                        sample_count: desc.descriptor.sample_count,
                        multiview: None,
                    });
                    for cmd in &desc.commands {
                        match cmd {
                            RenderBundleCmd::SetPipeline(pid) => {
                                let Some(RenderPipelineRecord::Valid { pipeline, .. }) =
                                    client.render_pipelines.get(pid)
                                else {
                                    unreachable!()
                                };
                                enc.set_pipeline(pipeline);
                            }
                            RenderBundleCmd::SetBindGroup {
                                index,
                                bind_group,
                                dynamic_offsets,
                            } => {
                                let bg = bind_group.and_then(|id| match client.bind_groups.get(&id) {
                                    Some(BindGroupRecord::Valid { bind_group, .. }) => Some(bind_group),
                                    _ => None,
                                });
                                enc.set_bind_group(*index, bg, dynamic_offsets);
                            }
                            RenderBundleCmd::SetVertexBuffer {
                                slot,
                                buffer,
                                offset,
                                size,
                            } => {
                                if let Some(buf_id) = buffer
                                    && let Some(BufferRecord::Valid(vb)) = client.buffers.get(buf_id)
                                {
                                    let end = size.map(|s| *offset + s);
                                    let slice = match end {
                                        Some(e) => vb.buffer.slice(*offset..e),
                                        None => vb.buffer.slice(*offset..),
                                    };
                                    enc.set_vertex_buffer(*slot, slice);
                                }
                            }
                            RenderBundleCmd::SetIndexBuffer {
                                buffer,
                                index_format,
                                offset,
                                size,
                            } => {
                                let Some(BufferRecord::Valid(vb)) = client.buffers.get(buffer) else {
                                    unreachable!()
                                };
                                let slice = match size {
                                    Some(s) => vb.buffer.slice(*offset..(*offset + *s)),
                                    None => vb.buffer.slice(*offset..),
                                };
                                enc.set_index_buffer(slice, wire_index_format_to_wgpu(*index_format));
                            }
                            RenderBundleCmd::Draw {
                                vertex_count,
                                instance_count,
                                first_vertex,
                                first_instance,
                            } => {
                                enc.draw(
                                    *first_vertex..(*first_vertex + *vertex_count),
                                    *first_instance..(*first_instance + *instance_count),
                                );
                            }
                            RenderBundleCmd::DrawIndexed {
                                index_count,
                                instance_count,
                                first_index,
                                base_vertex,
                                first_instance,
                            } => {
                                enc.draw_indexed(
                                    *first_index..(*first_index + *index_count),
                                    *base_vertex,
                                    *first_instance..(*first_instance + *instance_count),
                                );
                            }
                            RenderBundleCmd::DrawIndirect {
                                indirect_buffer,
                                indirect_offset,
                            } => {
                                let Some(BufferRecord::Valid(vb)) = client.buffers.get(indirect_buffer) else {
                                    unreachable!()
                                };
                                enc.draw_indirect(&vb.buffer, *indirect_offset);
                            }
                            RenderBundleCmd::DrawIndexedIndirect {
                                indirect_buffer,
                                indirect_offset,
                            } => {
                                let Some(BufferRecord::Valid(vb)) = client.buffers.get(indirect_buffer) else {
                                    unreachable!()
                                };
                                enc.draw_indexed_indirect(&vb.buffer, *indirect_offset);
                            }
                            RenderBundleCmd::PushDebugGroup(label) => enc.push_debug_group(label),
                            RenderBundleCmd::PopDebugGroup => enc.pop_debug_group(),
                            RenderBundleCmd::InsertDebugMarker(label) => enc.insert_debug_marker(label),
                            RenderBundleCmd::ValidationError(_) => {}
                        }
                    }
                    enc.finish(&wgpu::RenderBundleDescriptor {
                        label: (!desc.finish_label.is_empty()).then_some(desc.finish_label.as_str()),
                    })
                })
            })();

            match res {
                Ok(bundle) => {
                    guard.clients.entry(client_id).or_default().render_bundles.insert(
                        bundle_id,
                        RenderBundleRecord::Valid {
                            device_id,
                            bundle,
                            referenced_buffers,
                            referenced_textures,
                        },
                    );
                    None
                }
                Err(err) => {
                    guard.clients.entry(client_id).or_default().render_bundles.insert(
                        bundle_id,
                        RenderBundleRecord::Invalid {
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                }
            }
        };
        self.emit_single(ev);
    }

    pub fn create_query_set(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        query_set_id: QuerySetId,
        label: &str,
        kind: QuerySetKind,
        count: u32,
    ) {
        let prep = {
            let guard = self.inner.lock().unwrap();
            let Some(dev) = guard.clients.get(&client_id).and_then(|c| c.devices.get(&device_id)) else {
                return;
            };
            if dev.is_lost {
                return;
            }
            let Some(wgpu_dev) = dev.device.clone() else {
                return;
            };
            if count > 4096 {
                Err(format!("QuerySet count ({count}) exceeds WebGPU limit (4096)"))
            } else if kind == QuerySetKind::Timestamp && (dev.features_mask & features::TIMESTAMP_QUERY) == 0 {
                Err("Timestamp QuerySet requires 'timestamp-query' feature enabled on GPUDevice".to_owned())
            } else {
                Ok(wgpu_dev)
            }
        };

        let wgpu_dev = match prep {
            Ok(d) => d,
            Err(reason) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard
                        .clients
                        .entry(client_id)
                        .or_default()
                        .query_sets
                        .insert(query_set_id, QuerySetRecord::Invalid { reason: reason.clone() });
                    guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: reason,
                        },
                    )
                };
                self.emit_single(ev);
                return;
            }
        };

        let wgpu_ty = match kind {
            QuerySetKind::Occlusion => wgpu::QueryType::Occlusion,
            QuerySetKind::Timestamp => wgpu::QueryType::Timestamp,
        };
        let created = run_scoped_wgpu_op(&wgpu_dev, || {
            wgpu_dev.create_query_set(&wgpu::QuerySetDescriptor {
                label: (!label.is_empty()).then_some(label),
                ty: wgpu_ty,
                count,
            })
        });

        match created {
            Ok(query_set) => {
                let mut guard = self.inner.lock().unwrap();
                guard.clients.entry(client_id).or_default().query_sets.insert(
                    query_set_id,
                    QuerySetRecord::Valid {
                        device_id,
                        query_set,
                        kind,
                        count,
                    },
                );
            }
            Err(err) => {
                let ev = {
                    let mut guard = self.inner.lock().unwrap();
                    guard.clients.entry(client_id).or_default().query_sets.insert(
                        query_set_id,
                        QuerySetRecord::Invalid {
                            reason: err.message.clone(),
                        },
                    );
                    guard.record_device_error(client_id, device_id, err)
                };
                self.emit_single(ev);
            }
        }
    }

    pub fn destroy_query_set(&self, client_id: ClientId, query_set_id: QuerySetId) {
        let mut guard = self.inner.lock().unwrap();
        if let Some(client) = guard.clients.get_mut(&client_id)
            && let Some(rec) = client.query_sets.get_mut(&query_set_id)
            && matches!(rec, QuerySetRecord::Valid { .. })
        {
            client.submit_state_epoch = client.submit_state_epoch.wrapping_add(1);
            *rec = QuerySetRecord::Destroyed;
        }
    }

    pub fn finish_command_encoder(
        &self,
        client_id: ClientId,
        device_id: DeviceId,
        command_buffer_id: CommandBufferId,
        encoded: EncodedCommandBuffer,
    ) {
        let ev = {
            let mut guard = self.inner.lock().unwrap();
            let (validation_err, validated_submit_epoch) = {
                let Some(client) = guard.clients.get(&client_id) else {
                    return;
                };
                let Some(dev) = client.devices.get(&device_id) else {
                    return;
                };
                if dev.is_lost {
                    (None, None)
                } else if let Some(ref enc_err) = encoded.encoder_validation_error {
                    (
                        Some(GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: enc_err.clone(),
                        }),
                        None,
                    )
                } else if Self::prevalidate_command_buffer(
                    client,
                    device_id,
                    &encoded,
                    dev.limits.max_compute_workgroups_per_dimension,
                    true,
                )
                .is_ok()
                {
                    (None, Some(client.submit_state_epoch))
                } else {
                    (
                        Self::prevalidate_command_buffer(
                            client,
                            device_id,
                            &encoded,
                            dev.limits.max_compute_workgroups_per_dimension,
                            false,
                        )
                        .err(),
                        None,
                    )
                }
            };

            let client = guard.clients.entry(client_id).or_default();
            if let Some(err) = validation_err {
                client.command_buffers.insert(
                    command_buffer_id,
                    CommandBufferRecord::Invalid {
                        device_id,
                        reason: err.message.clone(),
                    },
                );
                guard.record_device_error(client_id, device_id, err)
            } else {
                client.command_buffers.insert(
                    command_buffer_id,
                    CommandBufferRecord::Valid {
                        device_id,
                        encoded,
                        validated_submit_epoch,
                    },
                );
                None
            }
        };
        self.emit_single(ev);
    }

    /// Execute a batched queue submission (`writeBuffer` batch + encoded `GPUCommandBuffer`s) on `queue_id`.
    pub fn submit_batch(&self, client_id: ClientId, queue_id: QueueId, batch: &SubmitBatch) {
        let mut events = Vec::new();
        let mut dev_to_poll: Option<(wgpu::Device, Arc<AtomicU32>)> = None;

        enum SubmitAction {
            None,
            EmptyFlush,
            SingleSubmit(Vec<wgpu::CommandBuffer>),
            ChunkedSubmit(Vec<EncodedCommandBuffer>),
        }

        let (device_id, wgpu_dev, wgpu_queue, active_waiters, submit_action) = {
            let mut guard = self.inner.lock().unwrap();
            let Some(device_id) = guard
                .clients
                .get(&client_id)
                .and_then(|c| c.queue_to_device.get(&queue_id).copied())
            else {
                return;
            };

            let (wgpu_dev, wgpu_queue, max_workgroups_per_dim, active_waiters) = {
                let Some(dev) = guard.clients.get(&client_id).and_then(|c| c.devices.get(&device_id)) else {
                    return;
                };
                if dev.is_lost {
                    return;
                }
                let (Some(d), Some(q)) = (dev.device.clone(), dev.queue.clone()) else {
                    return;
                };
                (
                    d,
                    q,
                    dev.limits.max_compute_workgroups_per_dimension,
                    Arc::clone(&dev.active_waiters),
                )
            };

            let mut submit_action = SubmitAction::None;

            // 1. Validate & execute batched `queue.writeBuffer` operations in strict timeline order.
            //    Pre-validated writes run directly without per-write `run_scoped_wgpu_op` overhead.
            for wr in &batch.writes {
                let write_res: Result<(), String> = (|| {
                    let client = guard.clients.get(&client_id).ok_or("Unknown client")?;
                    match wr {
                        QueuedWriteOp::FromSlab {
                            buffer_id,
                            buffer_offset,
                            slab_id,
                            slab_offset,
                            size,
                        } => {
                            let vb = Self::validate_buffer_for_queue_write(
                                client,
                                device_id,
                                *buffer_id,
                                *buffer_offset,
                                *size,
                            )?;
                            if *size == 0 {
                                return Ok(());
                            }
                            let slab = client
                                .slabs
                                .get(slab_id)
                                .ok_or_else(|| format!("Unknown shared-memory upload slab {}", slab_id.0))?;
                            let nz_size = NonZeroU64::new(*size).unwrap();
                            if let Some(mut view) = wgpu_queue.write_buffer_with(&vb.buffer, *buffer_offset, nz_size) {
                                let slab_guard = slab.lock().unwrap();
                                SLAB_COPY_SCRATCH.with(|scratch_cell| {
                                    let mut scratch = scratch_cell.borrow_mut();
                                    let mut written = 0usize;
                                    let total = *size as usize;
                                    while written < total {
                                        let n = (total - written).min(scratch.len());
                                        slab_guard
                                            .copy_to(*slab_offset as usize + written, &mut scratch[..n])
                                            .map_err(str::to_owned)?;
                                        view.slice(written..written + n).copy_from_slice(&scratch[..n]);
                                        written += n;
                                    }
                                    Ok::<(), String>(())
                                })?;
                            } else {
                                let mut tmp = vec![0u8; *size as usize];
                                slab.lock()
                                    .unwrap()
                                    .copy_to(*slab_offset as usize, &mut tmp)
                                    .map_err(str::to_owned)?;
                                wgpu_queue.write_buffer(&vb.buffer, *buffer_offset, &tmp);
                            }
                            Ok(())
                        }
                        QueuedWriteOp::Inline {
                            buffer_id,
                            buffer_offset,
                            bytes,
                        } => {
                            let vb = Self::validate_buffer_for_queue_write(
                                client,
                                device_id,
                                *buffer_id,
                                *buffer_offset,
                                bytes.len() as u64,
                            )?;
                            if bytes.is_empty() {
                                return Ok(());
                            }
                            wgpu_queue.write_buffer(&vb.buffer, *buffer_offset, bytes);
                            Ok(())
                        }
                        QueuedWriteOp::WriteTextureSlab {
                            destination,
                            slab_id,
                            slab_offset,
                            byte_len,
                            layout,
                            size,
                        } => {
                            let vt = Self::validate_texture_for_queue_write(client, device_id, destination, size)?;
                            let slab = client
                                .slabs
                                .get(slab_id)
                                .ok_or_else(|| format!("Unknown shared-memory upload slab {}", slab_id.0))?;
                            let mut tmp = vec![0u8; *byte_len as usize];
                            slab.lock()
                                .unwrap()
                                .copy_to(*slab_offset as usize, &mut tmp)
                                .map_err(str::to_owned)?;
                            run_scoped_wgpu_op(&wgpu_dev, || {
                                wgpu_queue.write_texture(
                                    Self::to_wgpu_texel_copy_texture(&vt.texture, destination),
                                    &tmp,
                                    Self::to_wgpu_texel_copy_layout(layout),
                                    Self::to_wgpu_extent3d(size),
                                );
                            })
                            .map_err(|e| e.message)
                        }
                        QueuedWriteOp::WriteTextureInline {
                            destination,
                            data,
                            layout,
                            size,
                        } => {
                            let vt = Self::validate_texture_for_queue_write(client, device_id, destination, size)?;
                            run_scoped_wgpu_op(&wgpu_dev, || {
                                wgpu_queue.write_texture(
                                    Self::to_wgpu_texel_copy_texture(&vt.texture, destination),
                                    data,
                                    Self::to_wgpu_texel_copy_layout(layout),
                                    Self::to_wgpu_extent3d(size),
                                );
                            })
                            .map_err(|e| e.message)
                        }
                    }
                })();

                if let Err(msg) = write_res
                    && let Some(ev) = guard.record_device_error(
                        client_id,
                        device_id,
                        GpuErrorPayload {
                            kind: GpuErrorKind::Validation,
                            message: msg,
                        },
                    )
                {
                    events.push(ev);
                }
            }

            // 2. Validate and encode all command buffers in the `queue.submit([...])` call.
            // Per W3C WebGPU §16.1: if ANY command buffer in `submit(commandBuffers)` fails validation,
            // the ENTIRE `submit()` call is a no-op and records a validation error, while ALL passed
            // command buffers become consumed.
            let mut resolved_cbs: Vec<(EncodedCommandBuffer, Option<u64>)> =
                Vec::with_capacity(batch.command_buffers.len() + batch.command_buffer_ids.len());
            let mut submit_validation_err: Option<GpuErrorPayload> = None;

            if !batch.command_buffer_ids.is_empty() {
                let client = guard.clients.get_mut(&client_id).unwrap();
                for &cb_id in &batch.command_buffer_ids {
                    let prev = client
                        .command_buffers
                        .get_mut(&cb_id)
                        .map(|rec| core::mem::replace(rec, CommandBufferRecord::Consumed));
                    match prev {
                        Some(CommandBufferRecord::Valid {
                            device_id: cb_dev,
                            encoded,
                            validated_submit_epoch,
                        }) if cb_dev == device_id => {
                            resolved_cbs.push((encoded, validated_submit_epoch));
                        }
                        Some(CommandBufferRecord::Valid { .. }) => {
                            if submit_validation_err.is_none() {
                                submit_validation_err = Some(GpuErrorPayload {
                                    kind: GpuErrorKind::Validation,
                                    message: "GPUQueue.submit() command buffer belongs to another GPUDevice".to_owned(),
                                });
                            }
                        }
                        Some(CommandBufferRecord::Invalid {
                            device_id: cb_dev,
                            reason,
                        }) => {
                            if submit_validation_err.is_none() {
                                let msg = if cb_dev != device_id {
                                    "GPUQueue.submit() command buffer belongs to another GPUDevice".to_owned()
                                } else {
                                    reason
                                };
                                submit_validation_err = Some(GpuErrorPayload {
                                    kind: GpuErrorKind::Validation,
                                    message: msg,
                                });
                            }
                        }
                        Some(CommandBufferRecord::Consumed) => {
                            if submit_validation_err.is_none() {
                                submit_validation_err = Some(GpuErrorPayload {
                                    kind: GpuErrorKind::Validation,
                                    message: "GPUQueue.submit() command buffer has already been submitted".to_owned(),
                                });
                            }
                        }
                        None => {
                            if submit_validation_err.is_none() {
                                submit_validation_err = Some(GpuErrorPayload {
                                    kind: GpuErrorKind::Validation,
                                    message: "GPUQueue.submit() command buffer is invalid or unknown".to_owned(),
                                });
                            }
                        }
                    }
                }
            }
            for cb in &batch.command_buffers {
                resolved_cbs.push((cb.clone(), None));
            }

            if !resolved_cbs.is_empty() || submit_validation_err.is_some() {
                if submit_validation_err.is_none() {
                    let client = guard.clients.get(&client_id).unwrap();
                    let current_epoch = client.submit_state_epoch;
                    for (cb, validated_epoch) in &resolved_cbs {
                        if let Some(enc_err) = &cb.encoder_validation_error {
                            submit_validation_err = Some(GpuErrorPayload {
                                kind: GpuErrorKind::Validation,
                                message: enc_err.clone(),
                            });
                            break;
                        }
                        if *validated_epoch == Some(current_epoch) {
                            continue;
                        }
                        if let Err(err) =
                            Self::prevalidate_command_buffer(client, device_id, cb, max_workgroups_per_dim, true)
                        {
                            submit_validation_err = Some(err);
                            break;
                        }
                    }
                }

                if let Some(err) = submit_validation_err {
                    if let Some(ev) = guard.record_device_error(client_id, device_id, err) {
                        events.push(ev);
                    }
                } else {
                    const MAX_COMMANDS_PER_HAL_ENCODER: usize = 512;
                    let total_cmds: usize = resolved_cbs.iter().map(|(cb, _)| cb.commands.len()).sum();
                    if total_cmds <= MAX_COMMANDS_PER_HAL_ENCODER {
                        let client = guard.clients.get(&client_id).unwrap();
                        let enc_res = run_scoped_wgpu_op(&wgpu_dev, || {
                            let mut compiled_cbs = Vec::with_capacity(resolved_cbs.len());
                            for (cb, _) in &resolved_cbs {
                                compiled_cbs.push(Self::encode_command_slice(
                                    client,
                                    &wgpu_dev,
                                    &cb.label,
                                    &cb.commands,
                                ));
                            }
                            compiled_cbs
                        });
                        match enc_res {
                            Ok(compiled_cbs) => submit_action = SubmitAction::SingleSubmit(compiled_cbs),
                            Err(err) => {
                                if let Some(ev) = guard.record_device_error(client_id, device_id, err) {
                                    events.push(ev);
                                }
                            }
                        }
                    } else {
                        submit_action = SubmitAction::ChunkedSubmit(
                            resolved_cbs.into_iter().map(|(cb, _)| cb).collect(),
                        );
                    }
                }
            } else if !batch.writes.is_empty() {
                submit_action = SubmitAction::EmptyFlush;
            }

            (device_id, wgpu_dev, wgpu_queue, active_waiters, submit_action)
        };

        // Never hold `self.inner` across `wgpu_queue.submit(...)` or `wgpu_dev.poll(...)`:
        // `wgpu-core` can synchronously fire `on_submitted_work_done` / `map_async` closures inside `Queue::submit`.
        match submit_action {
            SubmitAction::None => {}
            SubmitAction::EmptyFlush => {
                // Ensure empty submit or write-only flush still wakes pending GPU waiters.
                let _ = wgpu_queue.submit(std::iter::empty());
                dev_to_poll = Some((wgpu_dev, active_waiters));
            }
            SubmitAction::SingleSubmit(compiled_cbs) => {
                let sub_res = run_scoped_wgpu_op(&wgpu_dev, || {
                    wgpu_queue.submit(compiled_cbs);
                });
                match sub_res {
                    Ok(()) => dev_to_poll = Some((wgpu_dev, active_waiters)),
                    Err(err) => {
                        let mut guard = self.inner.lock().unwrap();
                        if let Some(ev) = guard.record_device_error(client_id, device_id, err) {
                            events.push(ev);
                        }
                    }
                }
            }
            SubmitAction::ChunkedSubmit(cbs) => {
                // Apple Metal enforces a 1,024-slot semaphore on uncommitted MTLCommandBuffers per queue, and
                // `wgpu-core` opens one MTLCommandBuffer per pass. Chunking at 512 commands keeps normal batches
                // single-submit while pipelining multi-chunk batches so at most 1 chunk is in flight at a time.
                const MAX_COMMANDS_PER_HAL_ENCODER: usize = 512;
                let mut prev_sub: Option<wgpu::SubmissionIndex> = None;
                let mut chunk_err: Option<GpuErrorPayload> = None;
                for cb in &cbs {
                    let chunks: Vec<&[EncodedGpuCmd]> = if cb.commands.is_empty() {
                        vec![&[]]
                    } else {
                        cb.commands.chunks(MAX_COMMANDS_PER_HAL_ENCODER).collect()
                    };
                    for chunk in chunks {
                        let encoded = {
                            let guard = self.inner.lock().unwrap();
                            let Some(client) = guard.clients.get(&client_id) else {
                                break;
                            };
                            run_scoped_wgpu_op(&wgpu_dev, || {
                                Self::encode_command_slice(client, &wgpu_dev, &cb.label, chunk)
                            })
                        };
                        let wgpu_cb = match encoded {
                            Ok(c) => c,
                            Err(err) => {
                                chunk_err = Some(err);
                                break;
                            }
                        };
                        if let Some(sub) = prev_sub.take() {
                            let _ = wgpu_dev.poll(wgpu::PollType::Wait {
                                submission_index: Some(sub),
                                timeout: None,
                            });
                        }
                        match run_scoped_wgpu_op(&wgpu_dev, || wgpu_queue.submit(std::iter::once(wgpu_cb))) {
                            Ok(sub) => {
                                prev_sub = sub;
                            }
                            Err(err) => {
                                chunk_err = Some(err);
                                break;
                            }
                        }
                    }
                    if chunk_err.is_some() {
                        break;
                    }
                }
                match chunk_err {
                    None => dev_to_poll = Some((wgpu_dev, active_waiters)),
                    Some(err) => {
                        let mut guard = self.inner.lock().unwrap();
                        if let Some(ev) = guard.record_device_error(client_id, device_id, err) {
                            events.push(ev);
                        }
                    }
                }
            }
        }

        if let Some((dev, active_waiters)) = dev_to_poll {
            if active_waiters.load(Ordering::Acquire) > 0 {
                self.schedule_device_wait(dev);
            } else {
                self.schedule_device_poll(dev);
            }
        }
        self.emit_events(events);
    }

    fn validate_buffer_for_queue_write(
        client: &ClientTable,
        device_id: DeviceId,
        buffer_id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<&ValidBuffer, String> {
        let Some(rec) = client.buffers.get(&buffer_id) else {
            return Err("writeBuffer target GPUBuffer does not exist".to_owned());
        };
        match rec {
            BufferRecord::Invalid { reason, .. } => Err(format!("writeBuffer target GPUBuffer is invalid: {reason}")),
            BufferRecord::Destroyed { .. } => Err("writeBuffer target GPUBuffer is destroyed".to_owned()),
            BufferRecord::Valid(vb) => {
                if vb.device_id != device_id {
                    return Err("writeBuffer target GPUBuffer belongs to a different GPUDevice".to_owned());
                }
                if vb.map_state != ServerBufferMapState::Unmapped {
                    return Err("writeBuffer target GPUBuffer is currently mapped or pending mapping".to_owned());
                }
                if (vb.usage & buffer_usage::COPY_DST) == 0 {
                    return Err("writeBuffer target GPUBuffer lacks COPY_DST usage".to_owned());
                }
                if !offset.is_multiple_of(4) || !size.is_multiple_of(4) {
                    return Err("writeBuffer offset and byte size must be multiples of 4".to_owned());
                }
                let end = offset
                    .checked_add(size)
                    .ok_or_else(|| "writeBuffer offset + size overflow".to_owned())?;
                if end > vb.size {
                    return Err(format!(
                        "writeBuffer range ({offset}..{end}) exceeds buffer size ({})",
                        vb.size
                    ));
                }
                Ok(vb)
            }
        }
    }

    /// Returns `(byte_size, usage)` of a valid (or, when `check_submit_state == false`, destroyed) buffer.
    fn require_buffer_for_command(
        client: &ClientTable,
        device_id: DeviceId,
        buffer_id: BufferId,
        required_usage: u32,
        op_name: &str,
        check_submit_state: bool,
    ) -> Result<u64, GpuErrorPayload> {
        let mk_err = |msg: String| GpuErrorPayload {
            kind: GpuErrorKind::Validation,
            message: msg,
        };
        let Some(rec) = client.buffers.get(&buffer_id) else {
            return Err(mk_err(format!("{op_name}: unknown GPUBuffer handle")));
        };
        match rec {
            BufferRecord::Invalid { reason, .. } => Err(mk_err(format!("{op_name}: GPUBuffer is invalid ({reason})"))),
            BufferRecord::Destroyed {
                device_id: b_dev,
                size,
                usage,
            } => {
                if *b_dev != device_id {
                    return Err(mk_err(format!("{op_name}: GPUBuffer belongs to another GPUDevice")));
                }
                if check_submit_state {
                    return Err(mk_err(format!("{op_name}: GPUBuffer was destroyed")));
                }
                if (*usage & required_usage) != required_usage {
                    return Err(mk_err(format!(
                        "{op_name}: GPUBuffer usage 0x{usage:x} missing required flags 0x{required_usage:x}"
                    )));
                }
                Ok(*size)
            }
            BufferRecord::Valid(vb) => {
                if vb.device_id != device_id {
                    return Err(mk_err(format!("{op_name}: GPUBuffer belongs to another GPUDevice")));
                }
                if check_submit_state && vb.map_state != ServerBufferMapState::Unmapped {
                    return Err(mk_err(format!(
                        "{op_name}: GPUBuffer is currently mapped or pending mapping"
                    )));
                }
                if (vb.usage & required_usage) != required_usage {
                    return Err(mk_err(format!(
                        "{op_name}: GPUBuffer usage 0x{:x} missing required flags 0x{required_usage:x}",
                        vb.usage
                    )));
                }
                Ok(vb.size)
            }
        }
    }

    fn validate_texture_for_queue_write<'a>(
        client: &'a ClientTable,
        device_id: DeviceId,
        dest: &TexelCopyTextureInfoDesc,
        size: &Extent3D,
    ) -> Result<&'a ValidTexture, String> {
        let Some(rec) = client.textures.get(&dest.texture_id) else {
            return Err("writeTexture target GPUTexture does not exist".to_owned());
        };
        match rec {
            TextureRecord::Invalid { reason, .. } => {
                Err(format!("writeTexture target GPUTexture is invalid: {reason}"))
            }
            TextureRecord::Destroyed { .. } => Err("writeTexture target GPUTexture is destroyed".to_owned()),
            TextureRecord::Valid(vt) => {
                if vt.device_id != device_id {
                    return Err("writeTexture target GPUTexture belongs to a different GPUDevice".to_owned());
                }
                if (vt.desc.usage & texture_usage::COPY_DST) == 0 {
                    return Err("writeTexture target GPUTexture lacks COPY_DST usage".to_owned());
                }
                if dest.mip_level >= vt.desc.mip_level_count {
                    return Err("writeTexture mipLevel out of bounds".to_owned());
                }
                let _ = size;
                Ok(vt)
            }
        }
    }

    fn to_wgpu_extent3d(e: &Extent3D) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: e.width,
            height: e.height,
            depth_or_array_layers: e.depth_or_array_layers,
        }
    }

    fn to_wgpu_texel_copy_layout(l: &TexelCopyBufferLayoutDesc) -> wgpu::TexelCopyBufferLayout {
        wgpu::TexelCopyBufferLayout {
            offset: l.offset,
            bytes_per_row: l.bytes_per_row,
            rows_per_image: l.rows_per_image,
        }
    }

    fn to_wgpu_texel_copy_texture<'a>(
        tex: &'a wgpu::Texture,
        info: &TexelCopyTextureInfoDesc,
    ) -> wgpu::TexelCopyTextureInfo<'a> {
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: info.mip_level,
            origin: wgpu::Origin3d {
                x: info.origin.x,
                y: info.origin.y,
                z: info.origin.z,
            },
            aspect: wire_texture_aspect_to_wgpu(info.aspect),
        }
    }

    fn require_texture_for_command<'a>(
        client: &'a ClientTable,
        device_id: DeviceId,
        texture_id: TextureId,
        required_usage: u32,
        op_name: &str,
        check_submit_state: bool,
    ) -> Result<Option<&'a ValidTexture>, GpuErrorPayload> {
        let mk_err = |msg: String| GpuErrorPayload {
            kind: GpuErrorKind::Validation,
            message: msg,
        };
        match client.textures.get(&texture_id) {
            Some(TextureRecord::Invalid { reason, .. }) => {
                Err(mk_err(format!("{op_name}: GPUTexture is invalid ({reason})")))
            }
            Some(TextureRecord::Destroyed { device_id: t_dev, .. }) => {
                if *t_dev != device_id {
                    return Err(mk_err(format!("{op_name}: GPUTexture belongs to another GPUDevice")));
                }
                if check_submit_state {
                    return Err(mk_err(format!("{op_name}: GPUTexture was destroyed")));
                }
                Ok(None)
            }
            Some(TextureRecord::Valid(vt)) => {
                if vt.device_id != device_id {
                    return Err(mk_err(format!("{op_name}: GPUTexture belongs to another GPUDevice")));
                }
                if (vt.desc.usage & required_usage) != required_usage {
                    return Err(mk_err(format!(
                        "{op_name}: GPUTexture usage 0x{:x} missing required flags 0x{required_usage:x}",
                        vt.desc.usage
                    )));
                }
                Ok(Some(vt))
            }
            None => Err(mk_err(format!("{op_name}: unknown GPUTexture handle"))),
        }
    }

    fn require_texture_view_for_render_pass<'a>(
        client: &'a ClientTable,
        device_id: DeviceId,
        view_id: TextureViewId,
        op_name: &str,
        check_submit_state: bool,
    ) -> Result<(TextureId, &'a TextureViewMeta), GpuErrorPayload> {
        let mk_err = |msg: String| GpuErrorPayload {
            kind: GpuErrorKind::Validation,
            message: msg,
        };
        match client.texture_views.get(&view_id) {
            Some(TextureViewRecord::Invalid { reason, .. }) => {
                Err(mk_err(format!("{op_name}: GPUTextureView is invalid ({reason})")))
            }
            Some(TextureViewRecord::DestroyedTexture {
                device_id: v_dev,
                texture_id,
                meta,
            }) => {
                if *v_dev != device_id {
                    return Err(mk_err(format!(
                        "{op_name}: GPUTextureView belongs to another GPUDevice"
                    )));
                }
                if check_submit_state {
                    return Err(mk_err(format!(
                        "{op_name}: GPUTextureView references a destroyed GPUTexture"
                    )));
                }
                Ok((*texture_id, meta))
            }
            Some(TextureViewRecord::Valid(vv)) => {
                if vv.device_id != device_id {
                    return Err(mk_err(format!(
                        "{op_name}: GPUTextureView belongs to another GPUDevice"
                    )));
                }
                let _ = Self::require_texture_for_command(
                    client,
                    device_id,
                    vv.texture_id,
                    texture_usage::RENDER_ATTACHMENT,
                    op_name,
                    check_submit_state,
                )?;
                Ok((vv.texture_id, &vv.meta))
            }
            None => Err(mk_err(format!("{op_name}: unknown GPUTextureView handle"))),
        }
    }

    fn prevalidate_command_buffer(
        client: &ClientTable,
        device_id: DeviceId,
        cb: &EncodedCommandBuffer,
        max_workgroups_per_dim: u32,
        check_submit_state: bool,
    ) -> Result<(), GpuErrorPayload> {
        let mk_val = |msg: String| GpuErrorPayload {
            kind: GpuErrorKind::Validation,
            message: msg,
        };

        // Pre-validate every referenced resource, buffer state, bounds, alignment, and workgroup count.
        for cmd in &cb.commands {
            match cmd {
                EncodedGpuCmd::CopyBufferToBuffer {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    if src == dst {
                        return Err(mk_val(
                            "copyBufferToBuffer source and destination must not be the same GPUBuffer".to_owned(),
                        ));
                    }
                    let src_size = Self::require_buffer_for_command(
                        client,
                        device_id,
                        *src,
                        buffer_usage::COPY_SRC,
                        "copyBufferToBuffer(src)",
                        check_submit_state,
                    )?;
                    let dst_size = Self::require_buffer_for_command(
                        client,
                        device_id,
                        *dst,
                        buffer_usage::COPY_DST,
                        "copyBufferToBuffer(dst)",
                        check_submit_state,
                    )?;
                    if !src_offset.is_multiple_of(4) || !dst_offset.is_multiple_of(4) || !size.is_multiple_of(4) {
                        return Err(mk_val(
                            "copyBufferToBuffer offsets and size must be multiples of 4".to_owned(),
                        ));
                    }
                    let src_end = src_offset
                        .checked_add(*size)
                        .ok_or_else(|| mk_val("copyBufferToBuffer src range overflow".to_owned()))?;
                    let dst_end = dst_offset
                        .checked_add(*size)
                        .ok_or_else(|| mk_val("copyBufferToBuffer dst range overflow".to_owned()))?;
                    if src_end > src_size || dst_end > dst_size {
                        return Err(mk_val(format!(
                            "copyBufferToBuffer out of bounds (src {src_offset}..{src_end}/{src_size}, dst {dst_offset}..{dst_end}/{dst_size})"
                        )));
                    }
                }
                EncodedGpuCmd::ClearBuffer { buffer, offset, size } => {
                    let buf_size = Self::require_buffer_for_command(
                        client,
                        device_id,
                        *buffer,
                        buffer_usage::COPY_DST,
                        "clearBuffer",
                        check_submit_state,
                    )?;
                    if *offset > buf_size {
                        return Err(mk_val("clearBuffer offset exceeds buffer size".to_owned()));
                    }
                    let eff_size = size.unwrap_or(buf_size - *offset);
                    if !offset.is_multiple_of(4) || !eff_size.is_multiple_of(4) {
                        return Err(mk_val("clearBuffer offset and size must be multiples of 4".to_owned()));
                    }
                    if offset.checked_add(eff_size).is_none_or(|end| end > buf_size) {
                        return Err(mk_val("clearBuffer range exceeds buffer size".to_owned()));
                    }
                }
                EncodedGpuCmd::ResolveQuerySet {
                    query_set,
                    first_query,
                    query_count,
                    destination,
                    destination_offset,
                } => {
                    let dst_size = Self::require_buffer_for_command(
                        client,
                        device_id,
                        *destination,
                        buffer_usage::QUERY_RESOLVE,
                        "resolveQuerySet",
                        check_submit_state,
                    )?;
                    if !destination_offset.is_multiple_of(256) {
                        return Err(mk_val(
                            "resolveQuerySet destinationOffset must be a multiple of 256".to_owned(),
                        ));
                    }
                    let qs_count = match client.query_sets.get(query_set) {
                        Some(QuerySetRecord::Valid {
                            device_id: q_dev,
                            count,
                            ..
                        }) if *q_dev == device_id => *count,
                        Some(QuerySetRecord::Destroyed) => {
                            if check_submit_state {
                                return Err(mk_val("resolveQuerySet references destroyed QuerySet".to_owned()));
                            }
                            0
                        }
                        Some(QuerySetRecord::Invalid { reason }) => {
                            return Err(mk_val(format!("resolveQuerySet references invalid QuerySet: {reason}")));
                        }
                        _ => {
                            return Err(mk_val(
                                "resolveQuerySet references unknown or cross-device QuerySet".to_owned(),
                            ));
                        }
                    };
                    if qs_count > 0 {
                        let q_end = first_query
                            .checked_add(*query_count)
                            .ok_or_else(|| mk_val("resolveQuerySet query range overflow".to_owned()))?;
                        if q_end > qs_count {
                            return Err(mk_val(format!(
                                "resolveQuerySet range ({first_query}..{q_end}) exceeds QuerySet count ({qs_count})"
                            )));
                        }
                    }
                    let byte_needed = u64::from(*query_count).saturating_mul(8);
                    if destination_offset
                        .checked_add(byte_needed)
                        .is_none_or(|end| end > dst_size)
                    {
                        return Err(mk_val("resolveQuerySet destination buffer too small".to_owned()));
                    }
                }
                EncodedGpuCmd::WriteTimestamp { query_set, query_index } => match client.query_sets.get(query_set) {
                    Some(QuerySetRecord::Valid {
                        device_id: q_dev,
                        kind: QuerySetKind::Timestamp,
                        count,
                        ..
                    }) if *q_dev == device_id => {
                        if query_index >= count {
                            return Err(mk_val("writeTimestamp queryIndex out of bounds".to_owned()));
                        }
                    }
                    _ => {
                        return Err(mk_val(
                            "writeTimestamp references invalid or non-timestamp QuerySet".to_owned(),
                        ));
                    }
                },
                EncodedGpuCmd::ComputePass { timestamp_writes, ops } => {
                    if let Some(tw) = timestamp_writes {
                        match client.query_sets.get(&tw.query_set) {
                            Some(QuerySetRecord::Valid {
                                device_id: q_dev,
                                kind: QuerySetKind::Timestamp,
                                count,
                                ..
                            }) if *q_dev == device_id => {
                                if tw.beginning_of_pass_write_index.is_some_and(|i| i >= *count)
                                    || tw.end_of_pass_write_index.is_some_and(|i| i >= *count)
                                {
                                    return Err(mk_val("ComputePass timestampWrites index out of bounds".to_owned()));
                                }
                                if let (Some(a), Some(b)) =
                                    (tw.beginning_of_pass_write_index, tw.end_of_pass_write_index)
                                    && a == b
                                {
                                    return Err(mk_val(
                                        "ComputePass beginningOfPassWriteIndex and endOfPassWriteIndex must differ"
                                            .to_owned(),
                                    ));
                                }
                            }
                            _ => {
                                return Err(mk_val(
                                    "ComputePass timestampWrites references invalid QuerySet".to_owned(),
                                ));
                            }
                        }
                    }

                    let mut has_pipeline = false;
                    for op in ops {
                        match op {
                            ComputePassCmd::SetPipeline(pid) => match client.compute_pipelines.get(pid) {
                                Some(ComputePipelineRecord::Valid { device_id: p_dev, .. }) if *p_dev == device_id => {
                                    has_pipeline = true;
                                }
                                Some(ComputePipelineRecord::Invalid { reason, .. }) => {
                                    return Err(mk_val(format!(
                                        "ComputePass setPipeline references invalid ComputePipeline: {reason}"
                                    )));
                                }
                                _ => {
                                    return Err(mk_val(
                                        "ComputePass setPipeline references unknown ComputePipeline".to_owned(),
                                    ));
                                }
                            },
                            ComputePassCmd::SetBindGroup { bind_group, .. } => match client.bind_groups.get(bind_group)
                            {
                                Some(BindGroupRecord::Valid {
                                    device_id: bg_dev,
                                    referenced_buffers,
                                    referenced_textures,
                                    ..
                                }) if *bg_dev == device_id => {
                                    for &(buf_id, _) in referenced_buffers {
                                        Self::require_buffer_for_command(
                                            client,
                                            device_id,
                                            buf_id,
                                            0,
                                            "ComputePass bindGroup buffer",
                                            check_submit_state,
                                        )?;
                                    }
                                    for &tex_id in referenced_textures {
                                        Self::require_texture_for_command(
                                            client,
                                            device_id,
                                            tex_id,
                                            0,
                                            "ComputePass bindGroup texture",
                                            check_submit_state,
                                        )?;
                                    }
                                }
                                Some(BindGroupRecord::Invalid { reason, .. }) => {
                                    return Err(mk_val(format!(
                                        "ComputePass setBindGroup references invalid BindGroup: {reason}"
                                    )));
                                }
                                _ => {
                                    return Err(mk_val(
                                        "ComputePass setBindGroup references unknown BindGroup".to_owned(),
                                    ));
                                }
                            },
                            ComputePassCmd::DispatchWorkgroups { x, y, z } => {
                                if !has_pipeline {
                                    return Err(mk_val(
                                        "dispatchWorkgroups called without an active ComputePipeline".to_owned(),
                                    ));
                                }
                                if *x > max_workgroups_per_dim
                                    || *y > max_workgroups_per_dim
                                    || *z > max_workgroups_per_dim
                                {
                                    return Err(mk_val(format!(
                                        "dispatchWorkgroups({x}, {y}, {z}) exceeds maxComputeWorkgroupsPerDimension ({max_workgroups_per_dim})"
                                    )));
                                }
                            }
                            ComputePassCmd::DispatchWorkgroupsIndirect {
                                indirect_buffer,
                                indirect_offset,
                            } => {
                                if !has_pipeline {
                                    return Err(mk_val(
                                        "dispatchWorkgroupsIndirect called without an active ComputePipeline"
                                            .to_owned(),
                                    ));
                                }
                                let buf_size = Self::require_buffer_for_command(
                                    client,
                                    device_id,
                                    *indirect_buffer,
                                    buffer_usage::INDIRECT,
                                    "dispatchWorkgroupsIndirect",
                                    check_submit_state,
                                )?;
                                if !indirect_offset.is_multiple_of(4)
                                    || indirect_offset.checked_add(12).is_none_or(|end| end > buf_size)
                                {
                                    return Err(mk_val(
                                        "dispatchWorkgroupsIndirect offset misaligned or out of bounds".to_owned(),
                                    ));
                                }
                            }
                        }
                    }
                }
                EncodedGpuCmd::RenderPass {
                    color_attachments,
                    depth_stencil_attachment,
                    occlusion_query_set,
                    timestamp_writes,
                    max_draw_count,
                    ops,
                    ..
                } => {
                    if color_attachments.iter().all(Option::is_none) && depth_stencil_attachment.is_none() {
                        return Err(mk_val(
                            "RenderPass must have at least one color or depthStencil attachment".to_owned(),
                        ));
                    }
                    let (dev_limits, dev_features) = client
                        .devices
                        .get(&device_id)
                        .map(|d| {
                            (
                                d.limits,
                                d.device.as_ref().map(|dev| dev.features()).unwrap_or_default(),
                            )
                        })
                        .unwrap_or((WebGpuLimits::default(), wgpu::Features::empty()));
                    if color_attachments.len() > dev_limits.max_color_attachments as usize {
                        return Err(mk_val(format!(
                            "RenderPass colorAttachments count {} exceeds maxColorAttachments {}",
                            color_attachments.len(),
                            dev_limits.max_color_attachments
                        )));
                    }

                    let mut common_size: Option<(u32, u32)> = None;
                    let mut common_sample_count: Option<u32> = None;
                    let mut check_dims_and_samples =
                        |width: u32, height: u32, samples: u32| -> Result<(), GpuErrorPayload> {
                            if let Some((cw, ch)) = common_size {
                                if (cw, ch) != (width, height) {
                                    return Err(mk_val(format!(
                                        "RenderPass attachment dimensions {width}x{height} do not match {cw}x{ch}"
                                    )));
                                }
                            } else {
                                common_size = Some((width, height));
                            }
                            if let Some(cs) = common_sample_count {
                                if cs != samples {
                                    return Err(mk_val(format!(
                                        "RenderPass attachment sampleCount {samples} does not match {cs}"
                                    )));
                                }
                            } else {
                                common_sample_count = Some(samples);
                            }
                            Ok(())
                        };

                    // Track (texture_id, mip_level, layer_or_depth_slice) for overlap detection.
                    let mut used_subresources: Vec<(TextureId, u32, u32)> = Vec::new();
                    let mut color_bytes_per_sample: u32 = 0;

                    for att in color_attachments.iter().flatten() {
                        let (tex_id, vv) = Self::require_texture_view_for_render_pass(
                            client,
                            device_id,
                            att.view,
                            "RenderPass colorAttachment.view",
                            check_submit_state,
                        )?;
                        if (vv.usage & texture_usage::RENDER_ATTACHMENT) == 0 {
                            return Err(mk_val(
                                "RenderPass colorAttachment.view missing RENDER_ATTACHMENT usage".to_owned(),
                            ));
                        }
                        if !vv.is_identity_swizzle {
                            return Err(mk_val(
                                "RenderPass colorAttachment.view must have identity swizzle".to_owned(),
                            ));
                        }
                        if vv.mip_level_count != 1 || vv.aspect != TextureAspect::All {
                            return Err(mk_val(
                                "RenderPass colorAttachment.view must have mipLevelCount == 1 and aspect == 'all'"
                                    .to_owned(),
                            ));
                        }
                        let wgpu_fmt = wire_texture_format_to_wgpu(vv.format)
                            .ok_or_else(|| mk_val(format!("Unsupported color attachment format {:?}", vv.format)))?;
                        if wgpu_fmt.is_depth_stencil_format()
                            || !wgpu_fmt
                                .guaranteed_format_features(dev_features)
                                .allowed_usages
                                .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
                        {
                            return Err(mk_val(format!(
                                "RenderPass colorAttachment.view format {:?} is not color-renderable",
                                vv.format
                            )));
                        }
                        if (vv.usage & texture_usage::TRANSIENT_ATTACHMENT) != 0
                            && (att.load_op != LoadOp::Clear || att.store_op != StoreOp::Discard)
                        {
                            return Err(mk_val(
                                "RenderPass TRANSIENT_ATTACHMENT color attachment requires loadOp='clear' and storeOp='discard'"
                                    .to_owned(),
                            ));
                        }

                        let slice_or_layer = if vv.tex_dimension == TextureDimension::D3 {
                            if vv.dimension != TextureViewDimension::D3 {
                                return Err(mk_val(
                                    "RenderPass 3D colorAttachment.view must have dimension '3d'".to_owned(),
                                ));
                            }
                            let Some(ds) = att.depth_slice else {
                                return Err(mk_val(
                                    "RenderPass 3D colorAttachment requires depthSlice to be defined".to_owned(),
                                ));
                            };
                            if ds >= vv.mip_depth_or_layers {
                                return Err(mk_val(format!(
                                    "RenderPass colorAttachment.depthSlice ({ds}) >= mip depth ({})",
                                    vv.mip_depth_or_layers
                                )));
                            }
                            ds
                        } else {
                            if att.depth_slice.is_some() {
                                return Err(mk_val(
                                    "RenderPass non-3D colorAttachment must not set depthSlice".to_owned(),
                                ));
                            }
                            if !matches!(vv.dimension, TextureViewDimension::D2 | TextureViewDimension::D2Array)
                                || vv.array_layer_count != 1
                            {
                                return Err(mk_val(
                                    "RenderPass colorAttachment.view must be 2d or 2d-array with arrayLayerCount == 1"
                                        .to_owned(),
                                ));
                            }
                            vv.base_array_layer
                        };

                        let key = (tex_id, vv.base_mip_level, slice_or_layer);
                        if used_subresources.contains(&key) {
                            return Err(mk_val(
                                "RenderPass colorAttachments reference overlapping subresources".to_owned(),
                            ));
                        }
                        used_subresources.push(key);

                        check_dims_and_samples(vv.mip_width, vv.mip_height, vv.sample_count)?;

                        if let (Some(cost), Some(align)) =
                            (wgpu_fmt.target_pixel_byte_cost(), wgpu_fmt.target_component_alignment())
                        {
                            let aligned = color_bytes_per_sample.next_multiple_of(align);
                            color_bytes_per_sample = aligned.saturating_add(cost);
                        }

                        if let Some(res_id) = att.resolve_target {
                            let (r_tex_id, rv) = Self::require_texture_view_for_render_pass(
                                client,
                                device_id,
                                res_id,
                                "RenderPass colorAttachment.resolveTarget",
                                check_submit_state,
                            )?;
                            if (rv.usage & texture_usage::RENDER_ATTACHMENT) == 0 {
                                return Err(mk_val(
                                    "RenderPass resolveTarget missing RENDER_ATTACHMENT usage".to_owned(),
                                ));
                            }
                            if !rv.is_identity_swizzle {
                                return Err(mk_val(
                                    "RenderPass resolveTarget must have identity swizzle".to_owned(),
                                ));
                            }
                            if vv.sample_count <= 1
                                || rv.sample_count != 1
                                || vv.format != rv.format
                                || (vv.mip_width, vv.mip_height) != (rv.mip_width, rv.mip_height)
                                || !matches!(rv.dimension, TextureViewDimension::D2 | TextureViewDimension::D2Array)
                                || rv.mip_level_count != 1
                                || rv.array_layer_count != 1
                                || rv.aspect != TextureAspect::All
                            {
                                return Err(mk_val(
                                    "RenderPass resolveTarget requires multisampled source, single-sampled 2D target, matching format and size"
                                        .to_owned(),
                                ));
                            }
                            if !wgpu_fmt
                                .guaranteed_format_features(dev_features)
                                .flags
                                .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
                            {
                                return Err(mk_val(format!(
                                    "RenderPass resolveTarget format {:?} does not support multisample resolve",
                                    rv.format
                                )));
                            }
                            let r_key = (r_tex_id, rv.base_mip_level, rv.base_array_layer);
                            if used_subresources.contains(&r_key) {
                                return Err(mk_val(
                                    "RenderPass resolveTarget overlaps another attachment subresource".to_owned(),
                                ));
                            }
                            used_subresources.push(r_key);
                        }
                    }

                    if color_bytes_per_sample > dev_limits.max_color_attachment_bytes_per_sample {
                        return Err(mk_val(format!(
                            "RenderPass color attachments use {color_bytes_per_sample} bytes/sample > maxColorAttachmentBytesPerSample {}",
                            dev_limits.max_color_attachment_bytes_per_sample
                        )));
                    }

                    if let Some(ds) = depth_stencil_attachment {
                        let (_, ds_meta) = Self::require_texture_view_for_render_pass(
                            client,
                            device_id,
                            ds.view,
                            "RenderPass depthStencilAttachment.view",
                            check_submit_state,
                        )?;
                        if (ds_meta.usage & texture_usage::RENDER_ATTACHMENT) == 0 {
                            return Err(mk_val(
                                "RenderPass depthStencilAttachment.view missing RENDER_ATTACHMENT usage".to_owned(),
                            ));
                        }
                        if !ds_meta.is_identity_swizzle {
                            return Err(mk_val(
                                "RenderPass depthStencilAttachment.view must have identity swizzle".to_owned(),
                            ));
                        }
                        if !matches!(
                            ds_meta.dimension,
                            TextureViewDimension::D2 | TextureViewDimension::D2Array
                        ) || ds_meta.mip_level_count != 1
                            || ds_meta.array_layer_count != 1
                            || ds_meta.aspect != TextureAspect::All
                        {
                            return Err(mk_val(
                                "RenderPass depthStencilAttachment.view must be 2d or 2d-array with 1 mip, 1 layer, aspect 'all'"
                                    .to_owned(),
                            ));
                        }
                        let wgpu_ds_fmt = wire_texture_format_to_wgpu(ds_meta.format)
                            .ok_or_else(|| mk_val(format!("Unsupported depthStencil format {:?}", ds_meta.format)))?;
                        if !wgpu_ds_fmt.is_depth_stencil_format() {
                            return Err(mk_val(format!(
                                "RenderPass depthStencilAttachment.view format {:?} is not a depth/stencil format",
                                ds_meta.format
                            )));
                        }
                        check_dims_and_samples(ds_meta.mip_width, ds_meta.mip_height, ds_meta.sample_count)?;

                        let has_depth = wgpu_ds_fmt.has_depth_aspect();
                        let has_stencil = wgpu_ds_fmt.has_stencil_aspect();
                        let is_transient = (ds_meta.usage & texture_usage::TRANSIENT_ATTACHMENT) != 0;

                        if has_depth {
                            if ds.depth_read_only {
                                if ds.depth_load_op.is_some() || ds.depth_store_op.is_some() {
                                    return Err(mk_val(
                                        "RenderPass depthReadOnly=true requires depthLoadOp and depthStoreOp omitted"
                                            .to_owned(),
                                    ));
                                }
                            } else {
                                if ds.depth_load_op.is_none() || ds.depth_store_op.is_none() {
                                    return Err(mk_val(
                                        "RenderPass depthStencilAttachment with depth aspect requires depthLoadOp and depthStoreOp"
                                            .to_owned(),
                                    ));
                                }
                                if ds.depth_load_op == Some(LoadOp::Clear)
                                    && !ds.depth_clear_value.is_some_and(|v| (0.0..=1.0).contains(&v))
                                {
                                    return Err(mk_val(
                                        "RenderPass depthClearValue must be in [0.0, 1.0] when depthLoadOp is 'clear'"
                                            .to_owned(),
                                    ));
                                }
                            }
                            if is_transient
                                && (ds.depth_load_op != Some(LoadOp::Clear)
                                    || ds.depth_store_op != Some(StoreOp::Discard))
                            {
                                return Err(mk_val(
                                    "RenderPass TRANSIENT_ATTACHMENT depth requires depthLoadOp='clear' and depthStoreOp='discard'"
                                        .to_owned(),
                                ));
                            }
                        } else if ds.depth_load_op.is_some() || ds.depth_store_op.is_some() {
                            return Err(mk_val(
                                "RenderPass stencil-only depthStencilAttachment must omit depthLoadOp and depthStoreOp"
                                    .to_owned(),
                            ));
                        }

                        if has_stencil {
                            if ds.stencil_read_only {
                                if ds.stencil_load_op.is_some() || ds.stencil_store_op.is_some() {
                                    return Err(mk_val(
                                        "RenderPass stencilReadOnly=true requires stencilLoadOp and stencilStoreOp omitted"
                                            .to_owned(),
                                    ));
                                }
                            } else if ds.stencil_load_op.is_none() || ds.stencil_store_op.is_none() {
                                return Err(mk_val(
                                    "RenderPass depthStencilAttachment with stencil aspect requires stencilLoadOp and stencilStoreOp"
                                        .to_owned(),
                                ));
                            }
                            if is_transient
                                && (ds.stencil_load_op != Some(LoadOp::Clear)
                                    || ds.stencil_store_op != Some(StoreOp::Discard))
                            {
                                return Err(mk_val(
                                    "RenderPass TRANSIENT_ATTACHMENT stencil requires stencilLoadOp='clear' and stencilStoreOp='discard'"
                                        .to_owned(),
                                ));
                            }
                        } else if ds.stencil_load_op.is_some() || ds.stencil_store_op.is_some() {
                            return Err(mk_val(
                                "RenderPass depth-only depthStencilAttachment must omit stencilLoadOp and stencilStoreOp"
                                    .to_owned(),
                            ));
                        }
                    }
                    if let Some(qs_id) = occlusion_query_set {
                        match client.query_sets.get(qs_id) {
                            Some(QuerySetRecord::Valid {
                                device_id: q_dev,
                                kind: QuerySetKind::Occlusion,
                                ..
                            }) if *q_dev == device_id => {}
                            Some(QuerySetRecord::Destroyed) if !check_submit_state => {}
                            _ => {
                                return Err(mk_val(
                                    "RenderPass occlusionQuerySet must be a valid occlusion QuerySet".to_owned(),
                                ));
                            }
                        }
                    }
                    if let Some(tw) = timestamp_writes {
                        match client.query_sets.get(&tw.query_set) {
                            Some(QuerySetRecord::Valid {
                                device_id: q_dev,
                                kind: QuerySetKind::Timestamp,
                                count,
                                ..
                            }) if *q_dev == device_id => {
                                if tw.beginning_of_pass_write_index.is_none() && tw.end_of_pass_write_index.is_none() {
                                    return Err(mk_val(
                                        "RenderPass timestampWrites must specify at least one write index".to_owned(),
                                    ));
                                }
                                if tw.beginning_of_pass_write_index.is_some_and(|i| i >= *count)
                                    || tw.end_of_pass_write_index.is_some_and(|i| i >= *count)
                                {
                                    return Err(mk_val("RenderPass timestampWrites index out of bounds".to_owned()));
                                }
                                if let (Some(a), Some(b)) =
                                    (tw.beginning_of_pass_write_index, tw.end_of_pass_write_index)
                                    && a == b
                                {
                                    return Err(mk_val(
                                        "RenderPass timestampWrites beginning and end indices must differ".to_owned(),
                                    ));
                                }
                            }
                            Some(QuerySetRecord::Destroyed) if !check_submit_state => {}
                            _ => {
                                return Err(mk_val(
                                    "RenderPass timestampWrites must reference a valid timestamp QuerySet".to_owned(),
                                ));
                            }
                        }
                    }
                    let mut draw_count: u64 = 0;
                    for op in ops {
                        match op {
                            RenderPassCmd::ValidationError(msg) => return Err(mk_val(msg.clone())),
                            RenderPassCmd::SetPipeline(pid) => match client.render_pipelines.get(pid) {
                                Some(RenderPipelineRecord::Valid { device_id: p_dev, .. }) if *p_dev == device_id => {}
                                Some(RenderPipelineRecord::Invalid { reason, .. }) => {
                                    return Err(mk_val(format!(
                                        "RenderPass setPipeline references invalid RenderPipeline: {reason}"
                                    )));
                                }
                                _ => {
                                    return Err(mk_val(
                                        "RenderPass setPipeline references unknown RenderPipeline".to_owned(),
                                    ));
                                }
                            },
                            RenderPassCmd::SetBindGroup {
                                bind_group: Some(bg_id),
                                ..
                            } => match client.bind_groups.get(bg_id) {
                                Some(BindGroupRecord::Valid {
                                    device_id: bg_dev,
                                    referenced_buffers,
                                    referenced_textures,
                                    ..
                                }) if *bg_dev == device_id => {
                                    for &(buf_id, _) in referenced_buffers {
                                        Self::require_buffer_for_command(
                                            client,
                                            device_id,
                                            buf_id,
                                            0,
                                            "RenderPass bindGroup buffer",
                                            check_submit_state,
                                        )?;
                                    }
                                    for &tex_id in referenced_textures {
                                        Self::require_texture_for_command(
                                            client,
                                            device_id,
                                            tex_id,
                                            0,
                                            "RenderPass bindGroup texture",
                                            check_submit_state,
                                        )?;
                                    }
                                }
                                Some(BindGroupRecord::Invalid { reason, .. }) => {
                                    return Err(mk_val(format!(
                                        "RenderPass setBindGroup references invalid BindGroup: {reason}"
                                    )));
                                }
                                _ => {
                                    return Err(mk_val(
                                        "RenderPass setBindGroup references unknown BindGroup".to_owned(),
                                    ));
                                }
                            },
                            RenderPassCmd::SetVertexBuffer {
                                buffer: Some(buf_id), ..
                            } => {
                                Self::require_buffer_for_command(
                                    client,
                                    device_id,
                                    *buf_id,
                                    buffer_usage::VERTEX,
                                    "RenderPass setVertexBuffer",
                                    check_submit_state,
                                )?;
                            }
                            RenderPassCmd::SetIndexBuffer { buffer, .. } => {
                                Self::require_buffer_for_command(
                                    client,
                                    device_id,
                                    *buffer,
                                    buffer_usage::INDEX,
                                    "RenderPass setIndexBuffer",
                                    check_submit_state,
                                )?;
                            }
                            RenderPassCmd::ExecuteBundles(bundles) => {
                                for b_id in bundles {
                                    match client.render_bundles.get(b_id) {
                                        Some(RenderBundleRecord::Valid {
                                            device_id: rb_dev,
                                            referenced_buffers,
                                            referenced_textures,
                                            ..
                                        }) if *rb_dev == device_id => {
                                            for &buf_id in referenced_buffers {
                                                Self::require_buffer_for_command(
                                                    client,
                                                    device_id,
                                                    buf_id,
                                                    0,
                                                    "RenderBundle buffer",
                                                    check_submit_state,
                                                )?;
                                            }
                                            for &tex_id in referenced_textures {
                                                Self::require_texture_for_command(
                                                    client,
                                                    device_id,
                                                    tex_id,
                                                    0,
                                                    "RenderBundle texture",
                                                    check_submit_state,
                                                )?;
                                            }
                                        }
                                        Some(RenderBundleRecord::Invalid { reason, .. }) => {
                                            return Err(mk_val(format!(
                                                "executeBundles references invalid RenderBundle: {reason}"
                                            )));
                                        }
                                        _ => {
                                            return Err(mk_val(
                                                "executeBundles references unknown RenderBundle".to_owned(),
                                            ));
                                        }
                                    }
                                }
                            }
                            RenderPassCmd::Draw { .. } | RenderPassCmd::DrawIndexed { .. } => {
                                draw_count += 1;
                                if draw_count > *max_draw_count {
                                    return Err(mk_val(format!(
                                        "RenderPass draw count exceeds maxDrawCount ({max_draw_count})"
                                    )));
                                }
                            }
                            RenderPassCmd::DrawIndirect { indirect_buffer, .. }
                            | RenderPassCmd::DrawIndexedIndirect { indirect_buffer, .. } => {
                                draw_count += 1;
                                if draw_count > *max_draw_count {
                                    return Err(mk_val(format!(
                                        "RenderPass draw count exceeds maxDrawCount ({max_draw_count})"
                                    )));
                                }
                                Self::require_buffer_for_command(
                                    client,
                                    device_id,
                                    *indirect_buffer,
                                    buffer_usage::INDIRECT,
                                    "RenderPass drawIndirect",
                                    check_submit_state,
                                )?;
                            }
                            _ => {}
                        }
                    }
                }
                EncodedGpuCmd::CopyBufferToTexture {
                    source,
                    destination,
                    copy_size,
                } => {
                    let _ = Self::require_buffer_for_command(
                        client,
                        device_id,
                        source.buffer_id,
                        buffer_usage::COPY_SRC,
                        "copyBufferToTexture(src)",
                        check_submit_state,
                    )?;
                    let _ = Self::require_texture_for_command(
                        client,
                        device_id,
                        destination.texture_id,
                        texture_usage::COPY_DST,
                        "copyBufferToTexture(dst)",
                        check_submit_state,
                    )?;
                    if (copy_size.height > 1 || copy_size.depth_or_array_layers > 1)
                        && source.layout.bytes_per_row.is_some_and(|b| !b.is_multiple_of(256))
                    {
                        return Err(mk_val(
                            "copyBufferToTexture bytesPerRow must be a multiple of 256".to_owned(),
                        ));
                    }
                }
                EncodedGpuCmd::CopyTextureToBuffer {
                    source,
                    destination,
                    copy_size,
                } => {
                    let _ = Self::require_texture_for_command(
                        client,
                        device_id,
                        source.texture_id,
                        texture_usage::COPY_SRC,
                        "copyTextureToBuffer(src)",
                        check_submit_state,
                    )?;
                    let _ = Self::require_buffer_for_command(
                        client,
                        device_id,
                        destination.buffer_id,
                        buffer_usage::COPY_DST,
                        "copyTextureToBuffer(dst)",
                        check_submit_state,
                    )?;
                    if (copy_size.height > 1 || copy_size.depth_or_array_layers > 1)
                        && destination.layout.bytes_per_row.is_some_and(|b| !b.is_multiple_of(256))
                    {
                        return Err(mk_val(
                            "copyTextureToBuffer bytesPerRow must be a multiple of 256".to_owned(),
                        ));
                    }
                }
                EncodedGpuCmd::CopyTextureToTexture {
                    source, destination, ..
                } => {
                    let _ = Self::require_texture_for_command(
                        client,
                        device_id,
                        source.texture_id,
                        texture_usage::COPY_SRC,
                        "copyTextureToTexture(src)",
                        check_submit_state,
                    )?;
                    let _ = Self::require_texture_for_command(
                        client,
                        device_id,
                        destination.texture_id,
                        texture_usage::COPY_DST,
                        "copyTextureToTexture(dst)",
                        check_submit_state,
                    )?;
                }
            }
        }

        // All pre-checks passed.
        Ok(())
    }

    fn encode_command_slice(
        client: &ClientTable,
        wgpu_dev: &wgpu::Device,
        label: &str,
        commands: &[EncodedGpuCmd],
    ) -> wgpu::CommandBuffer {
        let mut encoder = wgpu_dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: (!label.is_empty()).then_some(label),
        });

        for cmd in commands {
            match cmd {
                EncodedGpuCmd::CopyBufferToBuffer {
                    src,
                    src_offset,
                    dst,
                    dst_offset,
                    size,
                } => {
                    let Some(BufferRecord::Valid(src_vb)) = client.buffers.get(src) else {
                        unreachable!()
                    };
                    let Some(BufferRecord::Valid(dst_vb)) = client.buffers.get(dst) else {
                        unreachable!()
                    };
                    if *size > 0 {
                        encoder.copy_buffer_to_buffer(&src_vb.buffer, *src_offset, &dst_vb.buffer, *dst_offset, *size);
                    }
                }
                EncodedGpuCmd::ClearBuffer { buffer, offset, size } => {
                    let Some(BufferRecord::Valid(vb)) = client.buffers.get(buffer) else {
                        unreachable!()
                    };
                    let eff_size = size.unwrap_or_else(|| vb.size.saturating_sub(*offset));
                    if eff_size > 0 {
                        encoder.clear_buffer(&vb.buffer, *offset, Some(eff_size));
                    }
                }
                EncodedGpuCmd::ResolveQuerySet {
                    query_set,
                    first_query,
                    query_count,
                    destination,
                    destination_offset,
                } => {
                    let Some(QuerySetRecord::Valid { query_set: qs, .. }) = client.query_sets.get(query_set) else {
                        unreachable!()
                    };
                    let Some(BufferRecord::Valid(dst_vb)) = client.buffers.get(destination) else {
                        unreachable!()
                    };
                    encoder.resolve_query_set(
                        qs,
                        *first_query..(*first_query + *query_count),
                        &dst_vb.buffer,
                        *destination_offset,
                    );
                }
                EncodedGpuCmd::WriteTimestamp { query_set, query_index } => {
                    let Some(QuerySetRecord::Valid { query_set: qs, .. }) = client.query_sets.get(query_set) else {
                        unreachable!()
                    };
                    encoder.write_timestamp(qs, *query_index);
                }
                EncodedGpuCmd::ComputePass { timestamp_writes, ops } => {
                    let tw_storage = timestamp_writes.map(|tw| {
                        let Some(QuerySetRecord::Valid { query_set: qs, .. }) = client.query_sets.get(&tw.query_set)
                        else {
                            unreachable!()
                        };
                        wgpu::ComputePassTimestampWrites {
                            query_set: qs,
                            beginning_of_pass_write_index: tw.beginning_of_pass_write_index,
                            end_of_pass_write_index: tw.end_of_pass_write_index,
                        }
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: tw_storage,
                    });
                    for op in ops {
                        match op {
                            ComputePassCmd::SetPipeline(pid) => {
                                let Some(ComputePipelineRecord::Valid { pipeline, .. }) =
                                    client.compute_pipelines.get(pid)
                                else {
                                    unreachable!()
                                };
                                pass.set_pipeline(pipeline);
                            }
                            ComputePassCmd::SetBindGroup {
                                index,
                                bind_group,
                                dynamic_offsets,
                            } => {
                                let Some(BindGroupRecord::Valid { bind_group: bg, .. }) =
                                    client.bind_groups.get(bind_group)
                                else {
                                    unreachable!()
                                };
                                pass.set_bind_group(*index, bg, dynamic_offsets);
                            }
                            ComputePassCmd::DispatchWorkgroups { x, y, z } => {
                                if *x > 0 && *y > 0 && *z > 0 {
                                    pass.dispatch_workgroups(*x, *y, *z);
                                }
                            }
                            ComputePassCmd::DispatchWorkgroupsIndirect {
                                indirect_buffer,
                                indirect_offset,
                            } => {
                                let Some(BufferRecord::Valid(vb)) = client.buffers.get(indirect_buffer) else {
                                    unreachable!()
                                };
                                pass.dispatch_workgroups_indirect(&vb.buffer, *indirect_offset);
                            }
                        }
                    }
                }
                EncodedGpuCmd::RenderPass {
                    label,
                    color_attachments,
                    depth_stencil_attachment,
                    occlusion_query_set,
                    timestamp_writes,
                    ops,
                    ..
                } => {
                    let color_atts: Vec<Option<wgpu::RenderPassColorAttachment<'_>>> = color_attachments
                        .iter()
                        .map(|opt| {
                            opt.as_ref().map(|att| {
                                let Some(TextureViewRecord::Valid(vv)) = client.texture_views.get(&att.view) else {
                                    unreachable!()
                                };
                                let resolve_target = att.resolve_target.map(|rid| {
                                    let Some(TextureViewRecord::Valid(rv)) = client.texture_views.get(&rid) else {
                                        unreachable!()
                                    };
                                    &rv.view
                                });
                                wgpu::RenderPassColorAttachment {
                                    view: &vv.view,
                                    depth_slice: att.depth_slice,
                                    resolve_target,
                                    ops: wgpu::Operations {
                                        load: wire_load_op_to_wgpu_color(att.load_op, att.clear_value),
                                        store: wire_store_op_to_wgpu(att.store_op),
                                    },
                                }
                            })
                        })
                        .collect();

                    let ds_att = depth_stencil_attachment.as_ref().map(|ds| {
                        let Some(TextureViewRecord::Valid(vv)) = client.texture_views.get(&ds.view) else {
                            unreachable!()
                        };
                        let depth_ops = if ds.depth_read_only {
                            None
                        } else if let (Some(load_op), Some(store_op)) = (ds.depth_load_op, ds.depth_store_op) {
                            Some(wgpu::Operations {
                                load: match load_op {
                                    LoadOp::Load => wgpu::LoadOp::Load,
                                    LoadOp::Clear => wgpu::LoadOp::Clear(ds.depth_clear_value.unwrap_or(1.0)),
                                },
                                store: wire_store_op_to_wgpu(store_op),
                            })
                        } else {
                            None
                        };
                        let stencil_ops = if ds.stencil_read_only {
                            None
                        } else if let (Some(load_op), Some(store_op)) = (ds.stencil_load_op, ds.stencil_store_op) {
                            Some(wgpu::Operations {
                                load: match load_op {
                                    LoadOp::Load => wgpu::LoadOp::Load,
                                    LoadOp::Clear => wgpu::LoadOp::Clear(ds.stencil_clear_value),
                                },
                                store: wire_store_op_to_wgpu(store_op),
                            })
                        } else {
                            None
                        };
                        wgpu::RenderPassDepthStencilAttachment {
                            view: &vv.view,
                            depth_ops,
                            stencil_ops,
                        }
                    });

                    let oq_set = occlusion_query_set.map(|id| {
                        let Some(QuerySetRecord::Valid { query_set, .. }) = client.query_sets.get(&id) else {
                            unreachable!()
                        };
                        query_set
                    });

                    let tw_storage = timestamp_writes.map(|tw| {
                        let Some(QuerySetRecord::Valid { query_set: qs, .. }) = client.query_sets.get(&tw.query_set)
                        else {
                            unreachable!()
                        };
                        wgpu::RenderPassTimestampWrites {
                            query_set: qs,
                            beginning_of_pass_write_index: tw.beginning_of_pass_write_index,
                            end_of_pass_write_index: tw.end_of_pass_write_index,
                        }
                    });

                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: (!label.is_empty()).then_some(label.as_str()),
                        color_attachments: &color_atts,
                        depth_stencil_attachment: ds_att,
                        occlusion_query_set: oq_set,
                        timestamp_writes: tw_storage,
                        multiview_mask: None,
                    });

                    for op in ops {
                        match op {
                            RenderPassCmd::SetPipeline(pid) => {
                                let Some(RenderPipelineRecord::Valid { pipeline, .. }) =
                                    client.render_pipelines.get(pid)
                                else {
                                    unreachable!()
                                };
                                pass.set_pipeline(pipeline);
                            }
                            RenderPassCmd::SetBindGroup {
                                index,
                                bind_group,
                                dynamic_offsets,
                            } => {
                                let bg = bind_group.and_then(|id| match client.bind_groups.get(&id) {
                                    Some(BindGroupRecord::Valid { bind_group, .. }) => Some(bind_group),
                                    _ => None,
                                });
                                pass.set_bind_group(*index, bg, dynamic_offsets);
                            }
                            RenderPassCmd::SetVertexBuffer {
                                slot,
                                buffer,
                                offset,
                                size,
                            } => {
                                let slice = buffer.and_then(|id| match client.buffers.get(&id) {
                                    Some(BufferRecord::Valid(vb)) => Some(match size {
                                        Some(s) => vb.buffer.slice(*offset..(*offset + *s)),
                                        None => vb.buffer.slice(*offset..),
                                    }),
                                    _ => None,
                                });
                                pass.set_vertex_buffer(*slot, slice);
                            }
                            RenderPassCmd::SetIndexBuffer {
                                buffer,
                                index_format,
                                offset,
                                size,
                            } => {
                                let Some(BufferRecord::Valid(vb)) = client.buffers.get(buffer) else {
                                    unreachable!()
                                };
                                let slice = match size {
                                    Some(s) => vb.buffer.slice(*offset..(*offset + *s)),
                                    None => vb.buffer.slice(*offset..),
                                };
                                pass.set_index_buffer(slice, wire_index_format_to_wgpu(*index_format));
                            }
                            RenderPassCmd::SetViewport {
                                x,
                                y,
                                width,
                                height,
                                min_depth,
                                max_depth,
                            } => {
                                pass.set_viewport(*x, *y, *width, *height, *min_depth, *max_depth);
                            }
                            RenderPassCmd::SetScissorRect { x, y, width, height } => {
                                pass.set_scissor_rect(*x, *y, *width, *height);
                            }
                            RenderPassCmd::SetBlendConstant(c) => {
                                pass.set_blend_constant(wgpu::Color {
                                    r: c.r,
                                    g: c.g,
                                    b: c.b,
                                    a: c.a,
                                });
                            }
                            RenderPassCmd::SetStencilReference(r) => {
                                pass.set_stencil_reference(*r);
                            }
                            RenderPassCmd::BeginOcclusionQuery(idx) => {
                                pass.begin_occlusion_query(*idx);
                            }
                            RenderPassCmd::EndOcclusionQuery => {
                                pass.end_occlusion_query();
                            }
                            RenderPassCmd::ExecuteBundles(bundle_ids) => {
                                let bundles: Vec<&wgpu::RenderBundle> = bundle_ids
                                    .iter()
                                    .filter_map(|id| match client.render_bundles.get(id) {
                                        Some(RenderBundleRecord::Valid { bundle, .. }) => Some(bundle),
                                        _ => None,
                                    })
                                    .collect();
                                pass.execute_bundles(bundles);
                            }
                            RenderPassCmd::Draw {
                                vertex_count,
                                instance_count,
                                first_vertex,
                                first_instance,
                            } => {
                                pass.draw(
                                    *first_vertex..(*first_vertex + *vertex_count),
                                    *first_instance..(*first_instance + *instance_count),
                                );
                            }
                            RenderPassCmd::DrawIndexed {
                                index_count,
                                instance_count,
                                first_index,
                                base_vertex,
                                first_instance,
                            } => {
                                pass.draw_indexed(
                                    *first_index..(*first_index + *index_count),
                                    *base_vertex,
                                    *first_instance..(*first_instance + *instance_count),
                                );
                            }
                            RenderPassCmd::DrawIndirect {
                                indirect_buffer,
                                indirect_offset,
                            } => {
                                let Some(BufferRecord::Valid(vb)) = client.buffers.get(indirect_buffer) else {
                                    unreachable!()
                                };
                                pass.draw_indirect(&vb.buffer, *indirect_offset);
                            }
                            RenderPassCmd::DrawIndexedIndirect {
                                indirect_buffer,
                                indirect_offset,
                            } => {
                                let Some(BufferRecord::Valid(vb)) = client.buffers.get(indirect_buffer) else {
                                    unreachable!()
                                };
                                pass.draw_indexed_indirect(&vb.buffer, *indirect_offset);
                            }
                            RenderPassCmd::PushDebugGroup(label) => pass.push_debug_group(label),
                            RenderPassCmd::PopDebugGroup => pass.pop_debug_group(),
                            RenderPassCmd::InsertDebugMarker(label) => pass.insert_debug_marker(label),
                            RenderPassCmd::ValidationError(_) => {}
                        }
                    }
                }
                EncodedGpuCmd::CopyBufferToTexture {
                    source,
                    destination,
                    copy_size,
                } => {
                    let Some(BufferRecord::Valid(vb)) = client.buffers.get(&source.buffer_id) else {
                        unreachable!()
                    };
                    let Some(TextureRecord::Valid(vt)) = client.textures.get(&destination.texture_id) else {
                        unreachable!()
                    };
                    encoder.copy_buffer_to_texture(
                        wgpu::TexelCopyBufferInfo {
                            buffer: &vb.buffer,
                            layout: Self::to_wgpu_texel_copy_layout(&source.layout),
                        },
                        Self::to_wgpu_texel_copy_texture(&vt.texture, destination),
                        Self::to_wgpu_extent3d(copy_size),
                    );
                }
                EncodedGpuCmd::CopyTextureToBuffer {
                    source,
                    destination,
                    copy_size,
                } => {
                    let Some(TextureRecord::Valid(vt)) = client.textures.get(&source.texture_id) else {
                        unreachable!()
                    };
                    let Some(BufferRecord::Valid(vb)) = client.buffers.get(&destination.buffer_id) else {
                        unreachable!()
                    };
                    encoder.copy_texture_to_buffer(
                        Self::to_wgpu_texel_copy_texture(&vt.texture, source),
                        wgpu::TexelCopyBufferInfo {
                            buffer: &vb.buffer,
                            layout: Self::to_wgpu_texel_copy_layout(&destination.layout),
                        },
                        Self::to_wgpu_extent3d(copy_size),
                    );
                }
                EncodedGpuCmd::CopyTextureToTexture {
                    source,
                    destination,
                    copy_size,
                } => {
                    let Some(TextureRecord::Valid(src_vt)) = client.textures.get(&source.texture_id) else {
                        unreachable!()
                    };
                    let Some(TextureRecord::Valid(dst_vt)) = client.textures.get(&destination.texture_id) else {
                        unreachable!()
                    };
                    encoder.copy_texture_to_texture(
                        Self::to_wgpu_texel_copy_texture(&src_vt.texture, source),
                        Self::to_wgpu_texel_copy_texture(&dst_vt.texture, destination),
                        Self::to_wgpu_extent3d(copy_size),
                    );
                }
            }
        }
        encoder.finish()
    }

    pub fn on_submitted_work_done(&self, client_id: ClientId, request_id: u64, queue_id: QueueId) {
        let prep = {
            let guard = self.inner.lock().unwrap();
            let Some(client) = guard.clients.get(&client_id) else {
                return;
            };
            let Some(&device_id) = client.queue_to_device.get(&queue_id) else {
                return;
            };
            let Some(dev) = client.devices.get(&device_id) else {
                return;
            };
            if dev.is_lost {
                None
            } else {
                dev.device
                    .clone()
                    .zip(dev.queue.clone())
                    .map(|(d, q)| (d, q, Arc::clone(&dev.active_waiters)))
            }
        };

        let Some((wgpu_dev, wgpu_queue, active_waiters)) = prep else {
            self.emit_single(Some(RuntimeEvent::SubmittedWorkDone { client_id, request_id }));
            return;
        };

        let sink_cb = Arc::clone(&self.event_sink);
        let completed_inline = Arc::new(AtomicBool::new(false));
        let completed_inline_cb = Arc::clone(&completed_inline);
        let active_waiters_cb = Arc::clone(&active_waiters);
        active_waiters.fetch_add(1, Ordering::AcqRel);
        wgpu_queue.on_submitted_work_done(move || {
            active_waiters_cb.fetch_sub(1, Ordering::AcqRel);
            completed_inline_cb.store(true, Ordering::Release);
            sink_cb(RuntimeEvent::SubmittedWorkDone { client_id, request_id });
        });
        let _ = wgpu_dev.poll(wgpu::PollType::Poll);
        if !completed_inline.load(Ordering::Acquire) {
            self.schedule_device_wait(wgpu_dev);
        }
    }
}

impl Drop for WebGpuRuntime {
    fn drop(&mut self) {
        // Join `webgpu-presenter` first while `webgpu-waiter` is still alive so any pending
        // `FinishSlabCopy` waiting on `map_async` can complete before the poller exits.
        self.presenter.shutdown.store(true, Ordering::Release);
        self.presenter.condvar.notify_all();
        if let Some(handle) = self.presenter_thread.take() {
            let _ = handle.join();
        }
        self.poller.shutdown.store(true, Ordering::Release);
        self.poller.condvar.notify_all();
        if let Some(handle) = self.poller_thread.take() {
            let _ = handle.join();
        }
    }
}
