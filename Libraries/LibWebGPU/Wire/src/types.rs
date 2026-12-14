/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! WebGPU protocol constants, limits, feature negotiation, descriptors, and error/quota records.

use crate::handles::{
    BindGroupLayoutId, BufferId, PipelineLayoutId, QuerySetId, SamplerId, ShaderModuleId, TextureViewId,
};

pub mod buffer_usage {
    pub const MAP_READ: u32 = 0x0001;
    pub const MAP_WRITE: u32 = 0x0002;
    pub const COPY_SRC: u32 = 0x0004;
    pub const COPY_DST: u32 = 0x0008;
    pub const INDEX: u32 = 0x0010;
    pub const VERTEX: u32 = 0x0020;
    pub const UNIFORM: u32 = 0x0040;
    pub const STORAGE: u32 = 0x0080;
    pub const INDIRECT: u32 = 0x0100;
    pub const QUERY_RESOLVE: u32 = 0x0200;

    pub const ALL_VALID: u32 =
        MAP_READ | MAP_WRITE | COPY_SRC | COPY_DST | INDEX | VERTEX | UNIFORM | STORAGE | INDIRECT | QUERY_RESOLVE;
}

pub mod map_mode {
    pub const READ: u32 = 0x0001;
    pub const WRITE: u32 = 0x0002;
}

pub mod shader_stage {
    pub const NONE: u32 = 0;
    pub const VERTEX: u32 = 0x1;
    pub const FRAGMENT: u32 = 0x2;
    pub const COMPUTE: u32 = 0x4;
    pub const ALL_VALID: u32 = VERTEX | FRAGMENT | COMPUTE;
}

pub mod features {
    pub const DEPTH_CLIP_CONTROL: u32 = 1 << 0;
    pub const DEPTH32FLOAT_STENCIL8: u32 = 1 << 1;
    pub const TIMESTAMP_QUERY: u32 = 1 << 2;
    pub const INDIRECT_FIRST_INSTANCE: u32 = 1 << 3;
    pub const SHADER_F16: u32 = 1 << 4;
    pub const RG11B10UFLOAT_RENDERABLE: u32 = 1 << 5;
    pub const BGRA8UNORM_STORAGE: u32 = 1 << 6;
    pub const FLOAT32_FILTERABLE: u32 = 1 << 7;
    pub const SUBGROUPS: u32 = 1 << 8;

    pub const ALL_KNOWN: &[(u32, &str)] = &[
        (DEPTH_CLIP_CONTROL, "depth-clip-control"),
        (DEPTH32FLOAT_STENCIL8, "depth32float-stencil8"),
        (TIMESTAMP_QUERY, "timestamp-query"),
        (INDIRECT_FIRST_INSTANCE, "indirect-first-instance"),
        (SHADER_F16, "shader-f16"),
        (RG11B10UFLOAT_RENDERABLE, "rg11b10ufloat-renderable"),
        (BGRA8UNORM_STORAGE, "bgra8unorm-storage"),
        (FLOAT32_FILTERABLE, "float32-filterable"),
        (SUBGROUPS, "subgroups"),
    ];

    pub fn bit_from_name(name: &str) -> Option<u32> {
        for &(bit, feat_name) in ALL_KNOWN {
            if feat_name == name {
                return Some(bit);
            }
        }
        None
    }

    pub fn names_from_mask(mask: u32) -> Vec<&'static str> {
        let mut out = Vec::new();
        for &(bit, feat_name) in ALL_KNOWN {
            if (mask & bit) != 0 {
                out.push(feat_name);
            }
        }
        out
    }
}

/// Standard WebGPU `GPUSupportedLimits` values.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WebGpuLimits {
    pub max_texture_dimension_1d: u32,
    pub max_texture_dimension_2d: u32,
    pub max_texture_dimension_3d: u32,
    pub max_texture_array_layers: u32,
    pub max_bind_groups: u32,
    pub max_bind_groups_plus_vertex_buffers: u32,
    pub max_bindings_per_bind_group: u32,
    pub max_dynamic_uniform_buffers_per_pipeline_layout: u32,
    pub max_dynamic_storage_buffers_per_pipeline_layout: u32,
    pub max_sampled_textures_per_shader_stage: u32,
    pub max_samplers_per_shader_stage: u32,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_storage_textures_per_shader_stage: u32,
    pub max_uniform_buffers_per_shader_stage: u32,
    pub max_uniform_buffer_binding_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub min_uniform_buffer_offset_alignment: u32,
    pub min_storage_buffer_offset_alignment: u32,
    pub max_vertex_buffers: u32,
    pub max_buffer_size: u64,
    pub max_vertex_attributes: u32,
    pub max_vertex_buffer_array_stride: u32,
    pub max_inter_stage_shader_variables: u32,
    pub max_color_attachments: u32,
    pub max_color_attachment_bytes_per_sample: u32,
    pub max_compute_workgroup_storage_size: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub max_immediate_size: u32,
    pub max_storage_buffers_in_vertex_stage: u32,
    pub max_storage_buffers_in_fragment_stage: u32,
    pub max_storage_textures_in_vertex_stage: u32,
    pub max_storage_textures_in_fragment_stage: u32,
}

impl Default for WebGpuLimits {
    fn default() -> Self {
        Self {
            max_texture_dimension_1d: 8192,
            max_texture_dimension_2d: 8192,
            max_texture_dimension_3d: 2048,
            max_texture_array_layers: 256,
            max_bind_groups: 4,
            max_bind_groups_plus_vertex_buffers: 24,
            max_bindings_per_bind_group: 1000,
            max_dynamic_uniform_buffers_per_pipeline_layout: 8,
            max_dynamic_storage_buffers_per_pipeline_layout: 4,
            max_sampled_textures_per_shader_stage: 16,
            max_samplers_per_shader_stage: 16,
            max_storage_buffers_per_shader_stage: 8,
            max_storage_textures_per_shader_stage: 4,
            max_uniform_buffers_per_shader_stage: 12,
            max_uniform_buffer_binding_size: 65_536,
            max_storage_buffer_binding_size: 134_217_728,
            min_uniform_buffer_offset_alignment: 256,
            min_storage_buffer_offset_alignment: 256,
            max_vertex_buffers: 8,
            max_buffer_size: 268_435_456,
            max_vertex_attributes: 16,
            max_vertex_buffer_array_stride: 2048,
            max_inter_stage_shader_variables: 16,
            max_color_attachments: 8,
            max_color_attachment_bytes_per_sample: 32,
            max_compute_workgroup_storage_size: 16_384,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_size_x: 256,
            max_compute_workgroup_size_y: 256,
            max_compute_workgroup_size_z: 64,
            max_compute_workgroups_per_dimension: 65_535,
            max_immediate_size: 0,
            max_storage_buffers_in_vertex_stage: 8,
            max_storage_buffers_in_fragment_stage: 8,
            max_storage_textures_in_vertex_stage: 4,
            max_storage_textures_in_fragment_stage: 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitViolationKind {
    UnknownLimit,
    ExceedsAdapterCapability,
    InvalidAlignment,
}

impl WebGpuLimits {
    /// Apply a single `(name, value)` entry from `GPUDeviceDescriptor.requiredLimits`, validating
    /// against `adapter_limits` per the WebGPU `requestDevice` specification.
    pub fn apply_required_limit(
        &mut self,
        name: &str,
        value: u64,
        adapter: &WebGpuLimits,
    ) -> Result<(), (LimitViolationKind, String)> {
        let check_max_u32 = |val: u64, cap: u32, field: &str| -> Result<u32, (LimitViolationKind, String)> {
            if val > u64::from(cap) {
                return Err((
                    LimitViolationKind::ExceedsAdapterCapability,
                    format!("Requested limit {field}={val} exceeds adapter limit {cap}"),
                ));
            }
            Ok(val as u32)
        };
        let check_max_u64 = |val: u64, cap: u64, field: &str| -> Result<u64, (LimitViolationKind, String)> {
            if val > cap {
                return Err((
                    LimitViolationKind::ExceedsAdapterCapability,
                    format!("Requested limit {field}={val} exceeds adapter limit {cap}"),
                ));
            }
            Ok(val)
        };
        let check_min_align = |val: u64, min_cap: u32, field: &str| -> Result<u32, (LimitViolationKind, String)> {
            let Ok(v32) = u32::try_from(val) else {
                return Err((
                    LimitViolationKind::InvalidAlignment,
                    format!("Requested alignment {field}={val} overflows u32"),
                ));
            };
            if !v32.is_power_of_two() || v32 < 32 {
                return Err((
                    LimitViolationKind::InvalidAlignment,
                    format!("Requested alignment {field}={val} must be a power of two >= 32"),
                ));
            }
            if v32 < min_cap {
                return Err((
                    LimitViolationKind::ExceedsAdapterCapability,
                    format!("Requested alignment {field}={val} is smaller than adapter minimum {min_cap}"),
                ));
            }
            Ok(v32)
        };

        let def = WebGpuLimits::default();
        match name {
            "maxTextureDimension1D" => {
                self.max_texture_dimension_1d = check_max_u32(value, adapter.max_texture_dimension_1d, name)?
                    .max(def.max_texture_dimension_1d.min(adapter.max_texture_dimension_1d));
            }
            "maxTextureDimension2D" => {
                self.max_texture_dimension_2d = check_max_u32(value, adapter.max_texture_dimension_2d, name)?
                    .max(def.max_texture_dimension_2d.min(adapter.max_texture_dimension_2d));
            }
            "maxTextureDimension3D" => {
                self.max_texture_dimension_3d = check_max_u32(value, adapter.max_texture_dimension_3d, name)?
                    .max(def.max_texture_dimension_3d.min(adapter.max_texture_dimension_3d));
            }
            "maxTextureArrayLayers" => {
                self.max_texture_array_layers = check_max_u32(value, adapter.max_texture_array_layers, name)?
                    .max(def.max_texture_array_layers.min(adapter.max_texture_array_layers));
            }
            "maxBindGroups" => {
                self.max_bind_groups = check_max_u32(value, adapter.max_bind_groups, name)?
                    .max(def.max_bind_groups.min(adapter.max_bind_groups));
            }
            "maxBindGroupsPlusVertexBuffers" => {
                self.max_bind_groups_plus_vertex_buffers =
                    check_max_u32(value, adapter.max_bind_groups_plus_vertex_buffers, name)?.max(
                        def.max_bind_groups_plus_vertex_buffers
                            .min(adapter.max_bind_groups_plus_vertex_buffers),
                    );
            }
            "maxBindingsPerBindGroup" => {
                self.max_bindings_per_bind_group = check_max_u32(value, adapter.max_bindings_per_bind_group, name)?
                    .max(def.max_bindings_per_bind_group.min(adapter.max_bindings_per_bind_group));
            }
            "maxDynamicUniformBuffersPerPipelineLayout" => {
                self.max_dynamic_uniform_buffers_per_pipeline_layout =
                    check_max_u32(value, adapter.max_dynamic_uniform_buffers_per_pipeline_layout, name)?.max(
                        def.max_dynamic_uniform_buffers_per_pipeline_layout
                            .min(adapter.max_dynamic_uniform_buffers_per_pipeline_layout),
                    );
            }
            "maxDynamicStorageBuffersPerPipelineLayout" => {
                self.max_dynamic_storage_buffers_per_pipeline_layout =
                    check_max_u32(value, adapter.max_dynamic_storage_buffers_per_pipeline_layout, name)?.max(
                        def.max_dynamic_storage_buffers_per_pipeline_layout
                            .min(adapter.max_dynamic_storage_buffers_per_pipeline_layout),
                    );
            }
            "maxSampledTexturesPerShaderStage" => {
                self.max_sampled_textures_per_shader_stage =
                    check_max_u32(value, adapter.max_sampled_textures_per_shader_stage, name)?.max(
                        def.max_sampled_textures_per_shader_stage
                            .min(adapter.max_sampled_textures_per_shader_stage),
                    );
            }
            "maxSamplersPerShaderStage" => {
                self.max_samplers_per_shader_stage = check_max_u32(value, adapter.max_samplers_per_shader_stage, name)?
                    .max(
                        def.max_samplers_per_shader_stage
                            .min(adapter.max_samplers_per_shader_stage),
                    );
            }
            "maxStorageBuffersPerShaderStage" => {
                self.max_storage_buffers_per_shader_stage =
                    check_max_u32(value, adapter.max_storage_buffers_per_shader_stage, name)?.max(
                        def.max_storage_buffers_per_shader_stage
                            .min(adapter.max_storage_buffers_per_shader_stage),
                    );
            }
            "maxStorageTexturesPerShaderStage" => {
                self.max_storage_textures_per_shader_stage =
                    check_max_u32(value, adapter.max_storage_textures_per_shader_stage, name)?.max(
                        def.max_storage_textures_per_shader_stage
                            .min(adapter.max_storage_textures_per_shader_stage),
                    );
            }
            "maxUniformBuffersPerShaderStage" => {
                self.max_uniform_buffers_per_shader_stage =
                    check_max_u32(value, adapter.max_uniform_buffers_per_shader_stage, name)?.max(
                        def.max_uniform_buffers_per_shader_stage
                            .min(adapter.max_uniform_buffers_per_shader_stage),
                    );
            }
            "maxUniformBufferBindingSize" => {
                self.max_uniform_buffer_binding_size =
                    check_max_u64(value, adapter.max_uniform_buffer_binding_size, name)?.max(
                        def.max_uniform_buffer_binding_size
                            .min(adapter.max_uniform_buffer_binding_size),
                    );
            }
            "maxStorageBufferBindingSize" => {
                self.max_storage_buffer_binding_size =
                    check_max_u64(value, adapter.max_storage_buffer_binding_size, name)?.max(
                        def.max_storage_buffer_binding_size
                            .min(adapter.max_storage_buffer_binding_size),
                    );
            }
            "minUniformBufferOffsetAlignment" => {
                self.min_uniform_buffer_offset_alignment =
                    check_min_align(value, adapter.min_uniform_buffer_offset_alignment, name)?.min(
                        def.min_uniform_buffer_offset_alignment
                            .max(adapter.min_uniform_buffer_offset_alignment),
                    );
            }
            "minStorageBufferOffsetAlignment" => {
                self.min_storage_buffer_offset_alignment =
                    check_min_align(value, adapter.min_storage_buffer_offset_alignment, name)?.min(
                        def.min_storage_buffer_offset_alignment
                            .max(adapter.min_storage_buffer_offset_alignment),
                    );
            }
            "maxVertexBuffers" => {
                self.max_vertex_buffers = check_max_u32(value, adapter.max_vertex_buffers, name)?
                    .max(def.max_vertex_buffers.min(adapter.max_vertex_buffers));
            }
            "maxBufferSize" => {
                self.max_buffer_size = check_max_u64(value, adapter.max_buffer_size, name)?
                    .max(def.max_buffer_size.min(adapter.max_buffer_size));
            }
            "maxVertexAttributes" => {
                self.max_vertex_attributes = check_max_u32(value, adapter.max_vertex_attributes, name)?
                    .max(def.max_vertex_attributes.min(adapter.max_vertex_attributes));
            }
            "maxVertexBufferArrayStride" => {
                self.max_vertex_buffer_array_stride =
                    check_max_u32(value, adapter.max_vertex_buffer_array_stride, name)?.max(
                        def.max_vertex_buffer_array_stride
                            .min(adapter.max_vertex_buffer_array_stride),
                    );
            }
            "maxInterStageShaderVariables" => {
                self.max_inter_stage_shader_variables =
                    check_max_u32(value, adapter.max_inter_stage_shader_variables, name)?.max(
                        def.max_inter_stage_shader_variables
                            .min(adapter.max_inter_stage_shader_variables),
                    );
            }
            "maxColorAttachments" => {
                self.max_color_attachments = check_max_u32(value, adapter.max_color_attachments, name)?
                    .max(def.max_color_attachments.min(adapter.max_color_attachments));
            }
            "maxColorAttachmentBytesPerSample" => {
                self.max_color_attachment_bytes_per_sample =
                    check_max_u32(value, adapter.max_color_attachment_bytes_per_sample, name)?.max(
                        def.max_color_attachment_bytes_per_sample
                            .min(adapter.max_color_attachment_bytes_per_sample),
                    );
            }
            "maxComputeWorkgroupStorageSize" => {
                self.max_compute_workgroup_storage_size =
                    check_max_u32(value, adapter.max_compute_workgroup_storage_size, name)?.max(
                        def.max_compute_workgroup_storage_size
                            .min(adapter.max_compute_workgroup_storage_size),
                    );
            }
            "maxComputeInvocationsPerWorkgroup" => {
                self.max_compute_invocations_per_workgroup =
                    check_max_u32(value, adapter.max_compute_invocations_per_workgroup, name)?.max(
                        def.max_compute_invocations_per_workgroup
                            .min(adapter.max_compute_invocations_per_workgroup),
                    );
            }
            "maxComputeWorkgroupSizeX" => {
                self.max_compute_workgroup_size_x = check_max_u32(value, adapter.max_compute_workgroup_size_x, name)?
                    .max(
                        def.max_compute_workgroup_size_x
                            .min(adapter.max_compute_workgroup_size_x),
                    );
            }
            "maxComputeWorkgroupSizeY" => {
                self.max_compute_workgroup_size_y = check_max_u32(value, adapter.max_compute_workgroup_size_y, name)?
                    .max(
                        def.max_compute_workgroup_size_y
                            .min(adapter.max_compute_workgroup_size_y),
                    );
            }
            "maxComputeWorkgroupSizeZ" => {
                self.max_compute_workgroup_size_z = check_max_u32(value, adapter.max_compute_workgroup_size_z, name)?
                    .max(
                        def.max_compute_workgroup_size_z
                            .min(adapter.max_compute_workgroup_size_z),
                    );
            }
            "maxComputeWorkgroupsPerDimension" => {
                self.max_compute_workgroups_per_dimension =
                    check_max_u32(value, adapter.max_compute_workgroups_per_dimension, name)?.max(
                        def.max_compute_workgroups_per_dimension
                            .min(adapter.max_compute_workgroups_per_dimension),
                    );
            }
            "maxImmediateSize" => {
                self.max_immediate_size = check_max_u32(value, adapter.max_immediate_size, name)?
                    .max(def.max_immediate_size.min(adapter.max_immediate_size));
            }
            "maxStorageBuffersInVertexStage" => {
                self.max_storage_buffers_in_vertex_stage =
                    check_max_u32(value, adapter.max_storage_buffers_in_vertex_stage, name)?.max(
                        def.max_storage_buffers_in_vertex_stage
                            .min(adapter.max_storage_buffers_in_vertex_stage),
                    );
            }
            "maxStorageBuffersInFragmentStage" => {
                self.max_storage_buffers_in_fragment_stage =
                    check_max_u32(value, adapter.max_storage_buffers_in_fragment_stage, name)?.max(
                        def.max_storage_buffers_in_fragment_stage
                            .min(adapter.max_storage_buffers_in_fragment_stage),
                    );
            }
            "maxStorageTexturesInVertexStage" => {
                self.max_storage_textures_in_vertex_stage =
                    check_max_u32(value, adapter.max_storage_textures_in_vertex_stage, name)?.max(
                        def.max_storage_textures_in_vertex_stage
                            .min(adapter.max_storage_textures_in_vertex_stage),
                    );
            }
            "maxStorageTexturesInFragmentStage" => {
                self.max_storage_textures_in_fragment_stage =
                    check_max_u32(value, adapter.max_storage_textures_in_fragment_stage, name)?.max(
                        def.max_storage_textures_in_fragment_stage
                            .min(adapter.max_storage_textures_in_fragment_stage),
                    );
            }
            _ => {
                return Err((
                    LimitViolationKind::UnknownLimit,
                    format!("Unrecognized WebGPU limit name '{name}'"),
                ));
            }
        }
        Ok(())
    }

    pub fn serialize_to_u64_array(&self) -> [u64; 36] {
        [
            u64::from(self.max_texture_dimension_1d),
            u64::from(self.max_texture_dimension_2d),
            u64::from(self.max_texture_dimension_3d),
            u64::from(self.max_texture_array_layers),
            u64::from(self.max_bind_groups),
            u64::from(self.max_bind_groups_plus_vertex_buffers),
            u64::from(self.max_bindings_per_bind_group),
            u64::from(self.max_dynamic_uniform_buffers_per_pipeline_layout),
            u64::from(self.max_dynamic_storage_buffers_per_pipeline_layout),
            u64::from(self.max_sampled_textures_per_shader_stage),
            u64::from(self.max_samplers_per_shader_stage),
            u64::from(self.max_storage_buffers_per_shader_stage),
            u64::from(self.max_storage_textures_per_shader_stage),
            u64::from(self.max_uniform_buffers_per_shader_stage),
            self.max_uniform_buffer_binding_size,
            self.max_storage_buffer_binding_size,
            u64::from(self.min_uniform_buffer_offset_alignment),
            u64::from(self.min_storage_buffer_offset_alignment),
            u64::from(self.max_vertex_buffers),
            self.max_buffer_size,
            u64::from(self.max_vertex_attributes),
            u64::from(self.max_vertex_buffer_array_stride),
            u64::from(self.max_inter_stage_shader_variables),
            u64::from(self.max_color_attachments),
            u64::from(self.max_color_attachment_bytes_per_sample),
            u64::from(self.max_compute_workgroup_storage_size),
            u64::from(self.max_compute_invocations_per_workgroup),
            u64::from(self.max_compute_workgroup_size_x),
            u64::from(self.max_compute_workgroup_size_y),
            u64::from(self.max_compute_workgroup_size_z),
            u64::from(self.max_compute_workgroups_per_dimension),
            u64::from(self.max_immediate_size),
            u64::from(self.max_storage_buffers_in_vertex_stage),
            u64::from(self.max_storage_buffers_in_fragment_stage),
            u64::from(self.max_storage_textures_in_vertex_stage),
            u64::from(self.max_storage_textures_in_fragment_stage),
        ]
    }

    pub fn deserialize_from_u64_slice(words: &[u64]) -> Option<Self> {
        if words.len() < 36 {
            return None;
        }
        Some(Self {
            max_texture_dimension_1d: words[0] as u32,
            max_texture_dimension_2d: words[1] as u32,
            max_texture_dimension_3d: words[2] as u32,
            max_texture_array_layers: words[3] as u32,
            max_bind_groups: words[4] as u32,
            max_bind_groups_plus_vertex_buffers: words[5] as u32,
            max_bindings_per_bind_group: words[6] as u32,
            max_dynamic_uniform_buffers_per_pipeline_layout: words[7] as u32,
            max_dynamic_storage_buffers_per_pipeline_layout: words[8] as u32,
            max_sampled_textures_per_shader_stage: words[9] as u32,
            max_samplers_per_shader_stage: words[10] as u32,
            max_storage_buffers_per_shader_stage: words[11] as u32,
            max_storage_textures_per_shader_stage: words[12] as u32,
            max_uniform_buffers_per_shader_stage: words[13] as u32,
            max_uniform_buffer_binding_size: words[14],
            max_storage_buffer_binding_size: words[15],
            min_uniform_buffer_offset_alignment: words[16] as u32,
            min_storage_buffer_offset_alignment: words[17] as u32,
            max_vertex_buffers: words[18] as u32,
            max_buffer_size: words[19],
            max_vertex_attributes: words[20] as u32,
            max_vertex_buffer_array_stride: words[21] as u32,
            max_inter_stage_shader_variables: words[22] as u32,
            max_color_attachments: words[23] as u32,
            max_color_attachment_bytes_per_sample: words[24] as u32,
            max_compute_workgroup_storage_size: words[25] as u32,
            max_compute_invocations_per_workgroup: words[26] as u32,
            max_compute_workgroup_size_x: words[27] as u32,
            max_compute_workgroup_size_y: words[28] as u32,
            max_compute_workgroup_size_z: words[29] as u32,
            max_compute_workgroups_per_dimension: words[30] as u32,
            max_immediate_size: words[31] as u32,
            max_storage_buffers_in_vertex_stage: words[32] as u32,
            max_storage_buffers_in_fragment_stage: words[33] as u32,
            max_storage_textures_in_vertex_stage: words[34] as u32,
            max_storage_textures_in_fragment_stage: words[35] as u32,
        })
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PowerPreference {
    #[default]
    None = 0,
    LowPower = 1,
    HighPerformance = 2,
}

impl PowerPreference {
    pub fn from_u8(val: u8) -> Self {
        match val {
            1 => Self::LowPower,
            2 => Self::HighPerformance,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterSummary {
    pub vendor: String,
    pub architecture: String,
    pub device: String,
    pub description: String,
    pub backend_name: String,
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    pub is_fallback_adapter: bool,
    pub features_mask: u32,
    pub limits: WebGpuLimits,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorFilter {
    Validation = 0,
    OutOfMemory = 1,
    Internal = 2,
}

impl ErrorFilter {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Validation),
            1 => Some(Self::OutOfMemory),
            2 => Some(Self::Internal),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuErrorKind {
    Validation = 0,
    OutOfMemory = 1,
    Internal = 2,
}

impl GpuErrorKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::OutOfMemory,
            2 => Self::Internal,
            _ => Self::Validation,
        }
    }

    pub fn matches_filter(self, filter: ErrorFilter) -> bool {
        matches!(
            (self, filter),
            (Self::Validation, ErrorFilter::Validation)
                | (Self::OutOfMemory, ErrorFilter::OutOfMemory)
                | (Self::Internal, ErrorFilter::Internal)
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuErrorPayload {
    pub kind: GpuErrorKind,
    pub message: String,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceLostReason {
    Unknown = 0,
    Destroyed = 1,
}

impl DeviceLostReason {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Destroyed,
            _ => Self::Unknown,
        }
    }

    pub fn as_webgpu_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Destroyed => "destroyed",
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompilationMessageKind {
    Error = 0,
    Warning = 1,
    Info = 2,
}

impl CompilationMessageKind {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Warning,
            2 => Self::Info,
            _ => Self::Error,
        }
    }

    pub fn as_webgpu_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Info => "info",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompilationMessageRecord {
    pub message: String,
    pub kind: CompilationMessageKind,
    pub line_num: u64,
    pub line_pos: u64,
    pub offset: u64,
    pub length: u64,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferBindingKind {
    Uniform = 0,
    Storage = 1,
    ReadOnlyStorage = 2,
}

impl BufferBindingKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Uniform),
            1 => Some(Self::Storage),
            2 => Some(Self::ReadOnlyStorage),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingLayoutKindDesc {
    Buffer {
        ty: BufferBindingKind,
        has_dynamic_offset: bool,
        min_binding_size: u64,
    },
    Sampler {
        ty: u8, // 0=filtering, 1=non-filtering, 2=comparison
    },
    Texture {
        sample_type: u8, // 0=float, 1=unfilterable-float, 2=depth, 3=sint, 4=uint
        view_dimension: u8,
        multisampled: bool,
    },
    StorageTexture {
        access: u8, // 0=write-only, 1=read-only, 2=read-write
        format: String,
        view_dimension: u8,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupLayoutEntryDesc {
    pub binding: u32,
    pub visibility: u32,
    pub kind: BindingLayoutKindDesc,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindGroupResourceDesc {
    Buffer {
        buffer_id: BufferId,
        offset: u64,
        size: Option<u64>,
    },
    Sampler(SamplerId),
    TextureView(TextureViewId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindGroupEntryDesc {
    pub binding: u32,
    pub resource: BindGroupResourceDesc,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineLayoutChoice {
    Auto,
    Explicit(PipelineLayoutId),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComputePipelineDesc {
    pub label: String,
    pub layout: PipelineLayoutChoice,
    pub module: ShaderModuleId,
    pub entry_point: Option<String>,
    pub constants: Vec<(String, f64)>,
    /// Pre-assigned client IDs for auto bind-group layouts `0..max_bind_groups` so
    /// `pipeline.getBindGroupLayout(index)` requires zero synchronous IPC round-trips.
    pub auto_bind_group_layout_ids: Vec<BindGroupLayoutId>,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuerySetKind {
    Occlusion = 0,
    Timestamp = 1,
}

impl QuerySetKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Occlusion),
            1 => Some(Self::Timestamp),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputePassTimestampWritesDesc {
    pub query_set: QuerySetId,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapAsyncStatus {
    Success = 0,
    ValidationError = 1,
    Aborted = 2,
    DeviceLost = 3,
}

impl MapAsyncStatus {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Success,
            1 => Self::ValidationError,
            2 => Self::Aborted,
            _ => Self::DeviceLost,
        }
    }
}

/// Configurable per-device and per-client memory and in-flight operation budgets.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryQuotaConfig {
    /// Max live GPU buffer + texture bytes for a single `GPUDevice` (default: 2 GiB).
    pub max_device_bytes: u64,
    /// Max live GPU buffer + texture bytes across all devices of a client (default: 3 GiB).
    pub max_client_gpu_bytes: u64,
    /// Max live shared-memory staging/readback slab bytes per client (default: 512 MiB).
    pub max_client_slab_bytes: u64,
    /// Max concurrent in-flight queue submissions + pending map operations per device.
    pub max_in_flight_ops: u32,
}

impl Default for MemoryQuotaConfig {
    fn default() -> Self {
        Self {
            max_device_bytes: 2 * 1024 * 1024 * 1024,
            max_client_gpu_bytes: 3 * 1024 * 1024 * 1024,
            max_client_slab_bytes: 512 * 1024 * 1024,
            max_in_flight_ops: 2048,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryQuotaSnapshot {
    pub device_gpu_bytes: u64,
    pub client_gpu_bytes: u64,
    pub client_slab_bytes: u64,
    pub in_flight_ops: u32,
}
