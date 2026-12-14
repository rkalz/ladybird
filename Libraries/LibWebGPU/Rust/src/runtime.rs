/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Pure-Rust WebGPU runtime encapsulating `wgpu` + `naga` behind opaque `(ClientId, ObjectId)` tables.
//!
//! No `wgpu` types ever escape this module.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use libcore_rust::anonymous_buffer::{AnonymousBuffer, SharedMemoryMapping, WritableSharedMemoryMapping};
use libwebgpu_wire::{
    AdapterId, AdapterSummary, BindGroupEntryDesc, BindGroupId, BindGroupLayoutEntryDesc, BindGroupLayoutId,
    BindGroupResourceDesc, BindingLayoutKindDesc, BufferBindingKind, BufferId, ClientId, CommandBufferId,
    CompilationMessageRecord, ComputePassCmd, ComputePipelineDesc, ComputePipelineId, DeviceId, DeviceLostReason,
    EncodedCommandBuffer, EncodedGpuCmd, ErrorFilter, GpuErrorKind, GpuErrorPayload, MapAsyncStatus, MemoryQuotaConfig,
    MemoryQuotaSnapshot, PipelineLayoutChoice, PipelineLayoutId, PowerPreference, QuerySetId, QuerySetKind, QueueId,
    QueuedWriteOp, ShaderModuleId, SlabId, SubmitBatch, WebGpuLimits, buffer_usage, features, map_mode, shader_stage,
};

use crate::quotas::QuotaTracker;
use crate::shader_validation::{
    ValidatedWgslModule, validate_compute_entry_point, validate_pipeline_overrides, validate_wgsl_shader,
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
    },
    Invalid {
        reason: String,
    },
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
    shader_modules: HashMap<ShaderModuleId, ShaderModuleRecord>,
    bind_group_layouts: HashMap<BindGroupLayoutId, BindGroupLayoutRecord>,
    pipeline_layouts: HashMap<PipelineLayoutId, PipelineLayoutRecord>,
    bind_groups: HashMap<BindGroupId, BindGroupRecord>,
    compute_pipelines: HashMap<ComputePipelineId, ComputePipelineRecord>,
    command_buffers: HashMap<CommandBufferId, CommandBufferRecord>,
    query_sets: HashMap<QuerySetId, QuerySetRecord>,
    slabs: HashMap<SlabId, Arc<Mutex<SharedSlabMapping>>>,
}

struct RuntimeInner {
    clients: HashMap<ClientId, ClientTable>,
    quotas: QuotaTracker,
    event_sink: RuntimeEventSink,
}

struct PollerControl {
    pending_devices: Mutex<Vec<wgpu::Device>>,
    condvar: Condvar,
    shutdown: AtomicBool,
}

/// Thread-safe, pure-Rust WebGPU runtime owning `wgpu::Instance` and a dedicated GPU completion waiter thread.
pub struct WebGpuRuntime {
    instance: wgpu::Instance,
    inner: Arc<Mutex<RuntimeInner>>,
    poller: Arc<PollerControl>,
    poller_thread: Option<JoinHandle<()>>,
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

fn parse_wgpu_texture_format(name: &str) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat as F;
    Some(match name {
        "r8unorm" => F::R8Unorm,
        "r8snorm" => F::R8Snorm,
        "r8uint" => F::R8Uint,
        "r8sint" => F::R8Sint,
        "r16uint" => F::R16Uint,
        "r16sint" => F::R16Sint,
        "r16float" => F::R16Float,
        "rg8unorm" => F::Rg8Unorm,
        "rg8snorm" => F::Rg8Snorm,
        "rg8uint" => F::Rg8Uint,
        "rg8sint" => F::Rg8Sint,
        "r32uint" => F::R32Uint,
        "r32sint" => F::R32Sint,
        "r32float" => F::R32Float,
        "rg16uint" => F::Rg16Uint,
        "rg16sint" => F::Rg16Sint,
        "rg16float" => F::Rg16Float,
        "rgba8unorm" => F::Rgba8Unorm,
        "rgba8unorm-srgb" => F::Rgba8UnormSrgb,
        "rgba8snorm" => F::Rgba8Snorm,
        "rgba8uint" => F::Rgba8Uint,
        "rgba8sint" => F::Rgba8Sint,
        "bgra8unorm" => F::Bgra8Unorm,
        "bgra8unorm-srgb" => F::Bgra8UnormSrgb,
        "rgb9e5ufloat" => F::Rgb9e5Ufloat,
        "rgb10a2uint" => F::Rgb10a2Uint,
        "rgb10a2unorm" => F::Rgb10a2Unorm,
        "rg11b10ufloat" => F::Rg11b10Ufloat,
        "rg32uint" => F::Rg32Uint,
        "rg32sint" => F::Rg32Sint,
        "rg32float" => F::Rg32Float,
        "rgba16uint" => F::Rgba16Uint,
        "rgba16sint" => F::Rgba16Sint,
        "rgba16float" => F::Rgba16Float,
        "rgba32uint" => F::Rgba32Uint,
        "rgba32sint" => F::Rgba32Sint,
        "rgba32float" => F::Rgba32Float,
        "stencil8" => F::Stencil8,
        "depth16unorm" => F::Depth16Unorm,
        "depth24plus" => F::Depth24Plus,
        "depth24plus-stencil8" => F::Depth24PlusStencil8,
        "depth32float" => F::Depth32Float,
        "depth32float-stencil8" => F::Depth32FloatStencil8,
        _ => return None,
    })
}

fn wgpu_limits_to_wire(l: &wgpu::Limits) -> WebGpuLimits {
    WebGpuLimits {
        max_texture_dimension_1d: l.max_texture_dimension_1d,
        max_texture_dimension_2d: l.max_texture_dimension_2d,
        max_texture_dimension_3d: l.max_texture_dimension_3d,
        max_texture_array_layers: l.max_texture_array_layers,
        max_bind_groups: l.max_bind_groups,
        max_bind_groups_plus_vertex_buffers: l.max_bind_groups.saturating_add(l.max_vertex_buffers).max(24),
        max_bindings_per_bind_group: l.max_bindings_per_bind_group,
        max_dynamic_uniform_buffers_per_pipeline_layout: l.max_dynamic_uniform_buffers_per_pipeline_layout,
        max_dynamic_storage_buffers_per_pipeline_layout: l.max_dynamic_storage_buffers_per_pipeline_layout,
        max_sampled_textures_per_shader_stage: l.max_sampled_textures_per_shader_stage,
        max_samplers_per_shader_stage: l.max_samplers_per_shader_stage,
        max_storage_buffers_per_shader_stage: l.max_storage_buffers_per_shader_stage,
        max_storage_textures_per_shader_stage: l.max_storage_textures_per_shader_stage,
        max_uniform_buffers_per_shader_stage: l.max_uniform_buffers_per_shader_stage,
        max_uniform_buffer_binding_size: l.max_uniform_buffer_binding_size,
        max_storage_buffer_binding_size: l.max_storage_buffer_binding_size,
        min_uniform_buffer_offset_alignment: l.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: l.min_storage_buffer_offset_alignment,
        max_vertex_buffers: l.max_vertex_buffers,
        max_buffer_size: l.max_buffer_size,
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
        max_immediate_size: l.max_immediate_size,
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
        max_bindings_per_bind_group: l.max_bindings_per_bind_group,
        max_dynamic_uniform_buffers_per_pipeline_layout: l.max_dynamic_uniform_buffers_per_pipeline_layout,
        max_dynamic_storage_buffers_per_pipeline_layout: l.max_dynamic_storage_buffers_per_pipeline_layout,
        max_sampled_textures_per_shader_stage: l.max_sampled_textures_per_shader_stage,
        max_samplers_per_shader_stage: l.max_samplers_per_shader_stage,
        max_storage_buffers_per_shader_stage: l.max_storage_buffers_per_shader_stage,
        max_storage_textures_per_shader_stage: l.max_storage_textures_per_shader_stage,
        max_uniform_buffers_per_shader_stage: l.max_uniform_buffers_per_shader_stage,
        max_uniform_buffer_binding_size: l.max_uniform_buffer_binding_size,
        max_storage_buffer_binding_size: l.max_storage_buffer_binding_size,
        min_uniform_buffer_offset_alignment: l.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: l.min_storage_buffer_offset_alignment,
        max_vertex_buffers: l.max_vertex_buffers,
        max_buffer_size: l.max_buffer_size,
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
        max_immediate_size: l.max_immediate_size,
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

/// Run a synchronous `wgpu::Device` closure inside temporary `wgpu` error scopes so any
/// `wgpu-core` validation/OOM/internal error is returned directly as `Err(GpuErrorPayload)`.
fn run_scoped_wgpu_op<T>(device: &wgpu::Device, op: impl FnOnce() -> T) -> Result<T, GpuErrorPayload> {
    let int_guard = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let oom_guard = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let val_guard = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let value = op();

    let val_err = pollster::block_on(val_guard.pop());
    let oom_err = pollster::block_on(oom_guard.pop());
    let int_err = pollster::block_on(int_guard.pop());

    if let Some(err) = val_err.or(oom_err).or(int_err) {
        return Err(wgpu_error_to_payload(err));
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

        let inner = Arc::new(Mutex::new(RuntimeInner {
            clients: HashMap::new(),
            quotas: QuotaTracker::new(quota_config),
            event_sink,
        }));

        let poller = Arc::new(PollerControl {
            pending_devices: Mutex::new(Vec::new()),
            condvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });

        let poller_ctrl = Arc::clone(&poller);
        let poller_thread = thread::Builder::new()
            .name("webgpu-waiter".to_owned())
            .spawn(move || {
                loop {
                    let devices = {
                        let mut guard = poller_ctrl.pending_devices.lock().unwrap();
                        while guard.is_empty() && !poller_ctrl.shutdown.load(Ordering::Acquire) {
                            guard = poller_ctrl.condvar.wait(guard).unwrap();
                        }
                        if poller_ctrl.shutdown.load(Ordering::Acquire) && guard.is_empty() {
                            break;
                        }
                        std::mem::take(&mut *guard)
                    };
                    for dev in devices {
                        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
                    }
                }
            })
            .ok();

        Self {
            instance,
            inner,
            poller,
            poller_thread,
        }
    }

    fn schedule_device_wait(&self, device: wgpu::Device) {
        let mut pending = self.poller.pending_devices.lock().unwrap();
        if !pending.contains(&device) {
            pending.push(device);
            drop(pending);
            self.poller.condvar.notify_one();
        }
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
        let summary = AdapterSummary {
            vendor,
            architecture,
            device: info.name.clone(),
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
        //    fulfill with an immediately lost GPUDevice (without panicking wgpu::Adapter).
        if was_consumed {
            let events = {
                let mut guard = self.inner.lock().unwrap();
                let client = guard.clients.entry(client_id).or_default();
                client.queue_to_device.insert(queue_id, device_id);
                client.devices.insert(
                    device_id,
                    DeviceRecord {
                        device: None,
                        queue: None,
                        features_mask: enabled_features_mask,
                        limits: negotiated_limits,
                        is_lost: true,
                        error_scopes: Vec::new(),
                        active_waiters: Arc::new(AtomicU32::new(0)),
                    },
                );
                vec![RuntimeEvent::DeviceLost {
                    client_id,
                    device_id,
                    reason: DeviceLostReason::Unknown,
                    message: "GPUAdapter was already consumed by a prior requestDevice() call".to_owned(),
                }]
            };
            self.emit_events(events);
            return Ok((enabled_features_mask, negotiated_limits));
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
        let wgpu_desc = wgpu::DeviceDescriptor {
            label: (!label.is_empty()).then_some(label),
            required_features: wire_mask_to_wgpu_features(enabled_features_mask),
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
                guard.clients.entry(client_id).or_default().buffers.insert(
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
                guard.clients.entry(client_id).or_default().buffers.insert(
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
                guard.clients.entry(client_id).or_default().buffers.insert(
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
                guard.clients.entry(client_id).or_default().buffers.insert(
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
                guard.clients.entry(client_id).or_default().buffers.insert(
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
                guard.clients.entry(client_id).or_default().buffers.insert(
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
                    guard.clients.entry(client_id).or_default().buffers.insert(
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
                            if let Some(BufferRecord::Valid(vb_mut)) = guard
                                .clients
                                .get_mut(&client_id)
                                .and_then(|c| c.buffers.get_mut(&buffer_id))
                            {
                                vb_mut.map_state = ServerBufferMapState::Pending {
                                    request_id,
                                    generation,
                                    mode,
                                    offset,
                                    size,
                                };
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
            buf.destroy();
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
        struct ResolvedBufEntry {
            binding: u32,
            buffer: wgpu::Buffer,
            offset: u64,
            size: Option<NonZeroU64>,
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
                    let mut referenced_buffers = Vec::with_capacity(entries.len());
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
                                    resolved.push(ResolvedBufEntry {
                                        binding: e.binding,
                                        buffer: vb.buffer.clone(),
                                        offset,
                                        size: size.and_then(NonZeroU64::new),
                                    });
                                }
                                Some(BufferRecord::Destroyed { .. }) => {
                                    // Per WebGPU spec, creating a BindGroup with an already-destroyed buffer IS allowed
                                    // at createBindGroup time if valid, OR fails at submit time!Wait: destroyed buffers
                                    // lose their wgpu::Buffer in our Destroyed variant unless we validate at submit.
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
                            _ => {
                                bad = Some("Unsupported non-buffer resource in compute BindGroup".to_owned());
                                break;
                            }
                        }
                    }
                    match bad {
                        Some(msg) => Err(msg),
                        None => Ok((wgpu_dev, layout, resolved, referenced_buffers)),
                    }
                }
            }
        };

        let (wgpu_dev, layout, resolved, referenced_buffers) = match prep {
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
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &r.buffer,
                    offset: r.offset,
                    size: r.size,
                }),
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
        if let Some(rec) = guard
            .clients
            .get_mut(&client_id)
            .and_then(|c| c.query_sets.get_mut(&query_set_id))
            && matches!(rec, QuerySetRecord::Valid { .. })
        {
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
            let validation_err = {
                let Some(client) = guard.clients.get(&client_id) else {
                    return;
                };
                let Some(dev) = client.devices.get(&device_id) else {
                    return;
                };
                if dev.is_lost {
                    None
                } else if let Some(ref enc_err) = encoded.encoder_validation_error {
                    Some(GpuErrorPayload {
                        kind: GpuErrorKind::Validation,
                        message: enc_err.clone(),
                    })
                } else {
                    Self::prevalidate_command_buffer(
                        client,
                        device_id,
                        &encoded,
                        dev.limits.max_compute_workgroups_per_dimension,
                        false,
                    )
                    .err()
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
                client
                    .command_buffers
                    .insert(command_buffer_id, CommandBufferRecord::Valid { device_id, encoded });
                None
            }
        };
        self.emit_single(ev);
    }

    /// Execute a batched queue submission (`writeBuffer` batch + encoded `GPUCommandBuffer`s) on `queue_id`.
    pub fn submit_batch(&self, client_id: ClientId, queue_id: QueueId, batch: &SubmitBatch) {
        let mut events = Vec::new();
        let mut dev_to_poll: Option<(wgpu::Device, Arc<AtomicU32>)> = None;

        {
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
                                let mut scratch = [0u8; 65536];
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
            let mut resolved_cbs: Vec<EncodedCommandBuffer> =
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
                        }) if cb_dev == device_id => {
                            resolved_cbs.push(encoded);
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
                resolved_cbs.push(cb.clone());
            }

            if !resolved_cbs.is_empty() || submit_validation_err.is_some() {
                if submit_validation_err.is_none() {
                    let client = guard.clients.get(&client_id).unwrap();
                    for cb in &resolved_cbs {
                        if let Some(enc_err) = &cb.encoder_validation_error {
                            submit_validation_err = Some(GpuErrorPayload {
                                kind: GpuErrorKind::Validation,
                                message: enc_err.clone(),
                            });
                            break;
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
                    // Apple Metal enforces a 1,024-slot semaphore on uncommitted MTLCommandBuffers per queue, and
                    // `wgpu-core` opens one MTLCommandBuffer per pass. Chunking at 512 commands keeps normal batches
                    // single-submit while preventing multi-thousand-pass batches from deadlocking Metal's queue.
                    const MAX_COMMANDS_PER_HAL_ENCODER: usize = 512;
                    let total_cmds: usize = resolved_cbs.iter().map(|cb| cb.commands.len()).sum();
                    let client = guard.clients.get(&client_id).unwrap();

                    let sub_res = run_scoped_wgpu_op(&wgpu_dev, || {
                        if total_cmds <= MAX_COMMANDS_PER_HAL_ENCODER {
                            let mut compiled_cbs = Vec::with_capacity(resolved_cbs.len());
                            for cb in &resolved_cbs {
                                compiled_cbs.push(Self::encode_command_slice(
                                    client,
                                    &wgpu_dev,
                                    &cb.label,
                                    &cb.commands,
                                ));
                            }
                            wgpu_queue.submit(compiled_cbs);
                        } else {
                            let total_chunks: usize = resolved_cbs
                                .iter()
                                .map(|cb| cb.commands.len().div_ceil(MAX_COMMANDS_PER_HAL_ENCODER).max(1))
                                .sum();
                            let mut chunk_idx = 0usize;
                            for cb in &resolved_cbs {
                                if cb.commands.is_empty() {
                                    let wgpu_cb = Self::encode_command_slice(client, &wgpu_dev, &cb.label, &[]);
                                    wgpu_queue.submit(std::iter::once(wgpu_cb));
                                    chunk_idx += 1;
                                    if chunk_idx < total_chunks {
                                        let _ = wgpu_dev.poll(wgpu::PollType::wait_indefinitely());
                                    }
                                } else {
                                    for chunk in cb.commands.chunks(MAX_COMMANDS_PER_HAL_ENCODER) {
                                        let wgpu_cb = Self::encode_command_slice(client, &wgpu_dev, &cb.label, chunk);
                                        wgpu_queue.submit(std::iter::once(wgpu_cb));
                                        chunk_idx += 1;
                                        if chunk_idx < total_chunks {
                                            let _ = wgpu_dev.poll(wgpu::PollType::wait_indefinitely());
                                        }
                                    }
                                }
                            }
                        }
                    });
                    match sub_res {
                        Ok(()) => dev_to_poll = Some((wgpu_dev, active_waiters)),
                        Err(err) => {
                            if let Some(ev) = guard.record_device_error(client_id, device_id, err) {
                                events.push(ev);
                            }
                        }
                    }
                }
            } else if !batch.writes.is_empty() {
                // Ensure empty submit or write-only flush still wakes pending GPU waiters.
                let _ = wgpu_queue.submit(std::iter::empty());
                dev_to_poll = Some((wgpu_dev, active_waiters));
            }
        }

        if let Some((dev, active_waiters)) = dev_to_poll {
            if active_waiters.load(Ordering::Acquire) > 0 {
                self.schedule_device_wait(dev);
            } else {
                let _ = dev.poll(wgpu::PollType::Poll);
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

        let inner_cb = Arc::clone(&self.inner);
        let completed_inline = Arc::new(AtomicBool::new(false));
        let completed_inline_cb = Arc::clone(&completed_inline);
        let active_waiters_cb = Arc::clone(&active_waiters);
        active_waiters.fetch_add(1, Ordering::AcqRel);
        wgpu_queue.on_submitted_work_done(move || {
            active_waiters_cb.fetch_sub(1, Ordering::AcqRel);
            completed_inline_cb.store(true, Ordering::Release);
            let sink = Arc::clone(&inner_cb.lock().unwrap().event_sink);
            sink(RuntimeEvent::SubmittedWorkDone { client_id, request_id });
        });
        let _ = wgpu_dev.poll(wgpu::PollType::Poll);
        if !completed_inline.load(Ordering::Acquire) {
            self.schedule_device_wait(wgpu_dev);
        }
    }
}

impl Drop for WebGpuRuntime {
    fn drop(&mut self) {
        self.poller.shutdown.store(true, Ordering::Release);
        self.poller.condvar.notify_all();
        if let Some(handle) = self.poller_thread.take() {
            let _ = handle.join();
        }
    }
}
