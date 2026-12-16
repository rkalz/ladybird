/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! WebGPU protocol constants, limits, feature negotiation, descriptors, and error/quota records.

use crate::handles::{
    BindGroupLayoutId, BufferId, PipelineLayoutId, QuerySetId, SamplerId, ShaderModuleId, TextureId, TextureViewId,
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

pub mod texture_usage {
    pub const COPY_SRC: u32 = 0x01;
    pub const COPY_DST: u32 = 0x02;
    pub const TEXTURE_BINDING: u32 = 0x04;
    pub const STORAGE_BINDING: u32 = 0x08;
    pub const RENDER_ATTACHMENT: u32 = 0x10;
    pub const TRANSIENT_ATTACHMENT: u32 = 0x20;
    pub const ALL_VALID: u32 =
        COPY_SRC | COPY_DST | TEXTURE_BINDING | STORAGE_BINDING | RENDER_ATTACHMENT | TRANSIENT_ATTACHMENT;
}

pub mod color_write {
    pub const RED: u32 = 0x1;
    pub const GREEN: u32 = 0x2;
    pub const BLUE: u32 = 0x4;
    pub const ALPHA: u32 = 0x8;
    pub const ALL: u32 = 0xF;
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
    pub const CORE_FEATURES_AND_LIMITS: u32 = 1 << 9;
    pub const TEXTURE_COMPRESSION_BC: u32 = 1 << 10;
    pub const TEXTURE_COMPRESSION_BC_SLICED_3D: u32 = 1 << 11;
    pub const TEXTURE_COMPRESSION_ETC2: u32 = 1 << 12;
    pub const TEXTURE_COMPRESSION_ASTC: u32 = 1 << 13;
    pub const TEXTURE_COMPRESSION_ASTC_SLICED_3D: u32 = 1 << 14;
    pub const FLOAT32_BLENDABLE: u32 = 1 << 15;
    pub const CLIP_DISTANCES: u32 = 1 << 16;
    pub const DUAL_SOURCE_BLENDING: u32 = 1 << 17;
    pub const PRIMITIVE_INDEX: u32 = 1 << 18;
    pub const TEXTURE_COMPONENT_SWIZZLE: u32 = 1 << 19;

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
        (CORE_FEATURES_AND_LIMITS, "core-features-and-limits"),
        (TEXTURE_COMPRESSION_BC, "texture-compression-bc"),
        (TEXTURE_COMPRESSION_BC_SLICED_3D, "texture-compression-bc-sliced-3d"),
        (TEXTURE_COMPRESSION_ETC2, "texture-compression-etc2"),
        (TEXTURE_COMPRESSION_ASTC, "texture-compression-astc"),
        (TEXTURE_COMPRESSION_ASTC_SLICED_3D, "texture-compression-astc-sliced-3d"),
        (FLOAT32_BLENDABLE, "float32-blendable"),
        (CLIP_DISTANCES, "clip-distances"),
        (DUAL_SOURCE_BLENDING, "dual-source-blending"),
        (PRIMITIVE_INDEX, "primitive-index"),
        (TEXTURE_COMPONENT_SWIZZLE, "texture-component-swizzle"),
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
    ExternalTexture,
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
    ExternalTexture,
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
            max_device_bytes: 4 * 1024 * 1024 * 1024 + 512 * 1024 * 1024,
            max_client_gpu_bytes: 8 * 1024 * 1024 * 1024,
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

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    Buffer = 1,
    Texture = 2,
    TextureView = 3,
    Sampler = 4,
    BindGroupLayout = 5,
    PipelineLayout = 6,
    BindGroup = 7,
    ShaderModule = 8,
    ComputePipeline = 9,
    RenderPipeline = 10,
    QuerySet = 11,
    CommandBuffer = 12,
    RenderBundle = 13,
}

impl ResourceKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Buffer),
            2 => Some(Self::Texture),
            3 => Some(Self::TextureView),
            4 => Some(Self::Sampler),
            5 => Some(Self::BindGroupLayout),
            6 => Some(Self::PipelineLayout),
            7 => Some(Self::BindGroup),
            8 => Some(Self::ShaderModule),
            9 => Some(Self::ComputePipeline),
            10 => Some(Self::RenderPipeline),
            11 => Some(Self::QuerySet),
            12 => Some(Self::CommandBuffer),
            13 => Some(Self::RenderBundle),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    R8Unorm = 0,
    R8Snorm = 1,
    R8Uint = 2,
    R8Sint = 3,
    R16Unorm = 4,
    R16Snorm = 5,
    R16Uint = 6,
    R16Sint = 7,
    R16Float = 8,
    Rg8Unorm = 9,
    Rg8Snorm = 10,
    Rg8Uint = 11,
    Rg8Sint = 12,
    R32Uint = 13,
    R32Sint = 14,
    R32Float = 15,
    Rg16Unorm = 16,
    Rg16Snorm = 17,
    Rg16Uint = 18,
    Rg16Sint = 19,
    Rg16Float = 20,
    Rgba8Unorm = 21,
    Rgba8UnormSrgb = 22,
    Rgba8Snorm = 23,
    Rgba8Uint = 24,
    Rgba8Sint = 25,
    Bgra8Unorm = 26,
    Bgra8UnormSrgb = 27,
    Rgb9e5Ufloat = 28,
    Rgb10a2Uint = 29,
    Rgb10a2Unorm = 30,
    Rg11b10Ufloat = 31,
    Rg32Uint = 32,
    Rg32Sint = 33,
    Rg32Float = 34,
    Rgba16Unorm = 35,
    Rgba16Snorm = 36,
    Rgba16Uint = 37,
    Rgba16Sint = 38,
    Rgba16Float = 39,
    Rgba32Uint = 40,
    Rgba32Sint = 41,
    Rgba32Float = 42,
    Stencil8 = 43,
    Depth16Unorm = 44,
    Depth24Plus = 45,
    Depth24PlusStencil8 = 46,
    Depth32Float = 47,
    Depth32FloatStencil8 = 48,
    Bc1RgbaUnorm = 49,
    Bc1RgbaUnormSrgb = 50,
    Bc2RgbaUnorm = 51,
    Bc2RgbaUnormSrgb = 52,
    Bc3RgbaUnorm = 53,
    Bc3RgbaUnormSrgb = 54,
    Bc4RUnorm = 55,
    Bc4RSnorm = 56,
    Bc5RgUnorm = 57,
    Bc5RgSnorm = 58,
    Bc6hRgbUfloat = 59,
    Bc6hRgbFloat = 60,
    Bc7RgbaUnorm = 61,
    Bc7RgbaUnormSrgb = 62,
    Etc2Rgb8Unorm = 63,
    Etc2Rgb8UnormSrgb = 64,
    Etc2Rgb8A1Unorm = 65,
    Etc2Rgb8A1UnormSrgb = 66,
    Etc2Rgba8Unorm = 67,
    Etc2Rgba8UnormSrgb = 68,
    EacR11Unorm = 69,
    EacR11Snorm = 70,
    EacRg11Unorm = 71,
    EacRg11Snorm = 72,
    Astc4x4Unorm = 73,
    Astc4x4UnormSrgb = 74,
    Astc5x4Unorm = 75,
    Astc5x4UnormSrgb = 76,
    Astc5x5Unorm = 77,
    Astc5x5UnormSrgb = 78,
    Astc6x5Unorm = 79,
    Astc6x5UnormSrgb = 80,
    Astc6x6Unorm = 81,
    Astc6x6UnormSrgb = 82,
    Astc8x5Unorm = 83,
    Astc8x5UnormSrgb = 84,
    Astc8x6Unorm = 85,
    Astc8x6UnormSrgb = 86,
    Astc8x8Unorm = 87,
    Astc8x8UnormSrgb = 88,
    Astc10x5Unorm = 89,
    Astc10x5UnormSrgb = 90,
    Astc10x6Unorm = 91,
    Astc10x6UnormSrgb = 92,
    Astc10x8Unorm = 93,
    Astc10x8UnormSrgb = 94,
    Astc10x10Unorm = 95,
    Astc10x10UnormSrgb = 96,
    Astc12x10Unorm = 97,
    Astc12x10UnormSrgb = 98,
    Astc12x12Unorm = 99,
    Astc12x12UnormSrgb = 100,
}

impl TextureFormat {
    pub fn from_u8(v: u8) -> Option<Self> {
        if v <= Self::Astc12x12UnormSrgb as u8 {
            // SAFETY-FREE: explicit match or lookup via ALL_FORMATS.
            Self::ALL.get(v as usize).copied()
        } else {
            None
        }
    }

    pub const ALL: &'static [Self] = &[
        Self::R8Unorm,
        Self::R8Snorm,
        Self::R8Uint,
        Self::R8Sint,
        Self::R16Unorm,
        Self::R16Snorm,
        Self::R16Uint,
        Self::R16Sint,
        Self::R16Float,
        Self::Rg8Unorm,
        Self::Rg8Snorm,
        Self::Rg8Uint,
        Self::Rg8Sint,
        Self::R32Uint,
        Self::R32Sint,
        Self::R32Float,
        Self::Rg16Unorm,
        Self::Rg16Snorm,
        Self::Rg16Uint,
        Self::Rg16Sint,
        Self::Rg16Float,
        Self::Rgba8Unorm,
        Self::Rgba8UnormSrgb,
        Self::Rgba8Snorm,
        Self::Rgba8Uint,
        Self::Rgba8Sint,
        Self::Bgra8Unorm,
        Self::Bgra8UnormSrgb,
        Self::Rgb9e5Ufloat,
        Self::Rgb10a2Uint,
        Self::Rgb10a2Unorm,
        Self::Rg11b10Ufloat,
        Self::Rg32Uint,
        Self::Rg32Sint,
        Self::Rg32Float,
        Self::Rgba16Unorm,
        Self::Rgba16Snorm,
        Self::Rgba16Uint,
        Self::Rgba16Sint,
        Self::Rgba16Float,
        Self::Rgba32Uint,
        Self::Rgba32Sint,
        Self::Rgba32Float,
        Self::Stencil8,
        Self::Depth16Unorm,
        Self::Depth24Plus,
        Self::Depth24PlusStencil8,
        Self::Depth32Float,
        Self::Depth32FloatStencil8,
        Self::Bc1RgbaUnorm,
        Self::Bc1RgbaUnormSrgb,
        Self::Bc2RgbaUnorm,
        Self::Bc2RgbaUnormSrgb,
        Self::Bc3RgbaUnorm,
        Self::Bc3RgbaUnormSrgb,
        Self::Bc4RUnorm,
        Self::Bc4RSnorm,
        Self::Bc5RgUnorm,
        Self::Bc5RgSnorm,
        Self::Bc6hRgbUfloat,
        Self::Bc6hRgbFloat,
        Self::Bc7RgbaUnorm,
        Self::Bc7RgbaUnormSrgb,
        Self::Etc2Rgb8Unorm,
        Self::Etc2Rgb8UnormSrgb,
        Self::Etc2Rgb8A1Unorm,
        Self::Etc2Rgb8A1UnormSrgb,
        Self::Etc2Rgba8Unorm,
        Self::Etc2Rgba8UnormSrgb,
        Self::EacR11Unorm,
        Self::EacR11Snorm,
        Self::EacRg11Unorm,
        Self::EacRg11Snorm,
        Self::Astc4x4Unorm,
        Self::Astc4x4UnormSrgb,
        Self::Astc5x4Unorm,
        Self::Astc5x4UnormSrgb,
        Self::Astc5x5Unorm,
        Self::Astc5x5UnormSrgb,
        Self::Astc6x5Unorm,
        Self::Astc6x5UnormSrgb,
        Self::Astc6x6Unorm,
        Self::Astc6x6UnormSrgb,
        Self::Astc8x5Unorm,
        Self::Astc8x5UnormSrgb,
        Self::Astc8x6Unorm,
        Self::Astc8x6UnormSrgb,
        Self::Astc8x8Unorm,
        Self::Astc8x8UnormSrgb,
        Self::Astc10x5Unorm,
        Self::Astc10x5UnormSrgb,
        Self::Astc10x6Unorm,
        Self::Astc10x6UnormSrgb,
        Self::Astc10x8Unorm,
        Self::Astc10x8UnormSrgb,
        Self::Astc10x10Unorm,
        Self::Astc10x10UnormSrgb,
        Self::Astc12x10Unorm,
        Self::Astc12x10UnormSrgb,
        Self::Astc12x12Unorm,
        Self::Astc12x12UnormSrgb,
    ];

    pub fn from_webgpu_str(s: &str) -> Option<Self> {
        Some(match s {
            "r8unorm" => Self::R8Unorm,
            "r8snorm" => Self::R8Snorm,
            "r8uint" => Self::R8Uint,
            "r8sint" => Self::R8Sint,
            "r16unorm" => Self::R16Unorm,
            "r16snorm" => Self::R16Snorm,
            "r16uint" => Self::R16Uint,
            "r16sint" => Self::R16Sint,
            "r16float" => Self::R16Float,
            "rg8unorm" => Self::Rg8Unorm,
            "rg8snorm" => Self::Rg8Snorm,
            "rg8uint" => Self::Rg8Uint,
            "rg8sint" => Self::Rg8Sint,
            "r32uint" => Self::R32Uint,
            "r32sint" => Self::R32Sint,
            "r32float" => Self::R32Float,
            "rg16unorm" => Self::Rg16Unorm,
            "rg16snorm" => Self::Rg16Snorm,
            "rg16uint" => Self::Rg16Uint,
            "rg16sint" => Self::Rg16Sint,
            "rg16float" => Self::Rg16Float,
            "rgba8unorm" => Self::Rgba8Unorm,
            "rgba8unorm-srgb" => Self::Rgba8UnormSrgb,
            "rgba8snorm" => Self::Rgba8Snorm,
            "rgba8uint" => Self::Rgba8Uint,
            "rgba8sint" => Self::Rgba8Sint,
            "bgra8unorm" => Self::Bgra8Unorm,
            "bgra8unorm-srgb" => Self::Bgra8UnormSrgb,
            "rgb9e5ufloat" => Self::Rgb9e5Ufloat,
            "rgb10a2uint" => Self::Rgb10a2Uint,
            "rgb10a2unorm" => Self::Rgb10a2Unorm,
            "rg11b10ufloat" => Self::Rg11b10Ufloat,
            "rg32uint" => Self::Rg32Uint,
            "rg32sint" => Self::Rg32Sint,
            "rg32float" => Self::Rg32Float,
            "rgba16unorm" => Self::Rgba16Unorm,
            "rgba16snorm" => Self::Rgba16Snorm,
            "rgba16uint" => Self::Rgba16Uint,
            "rgba16sint" => Self::Rgba16Sint,
            "rgba16float" => Self::Rgba16Float,
            "rgba32uint" => Self::Rgba32Uint,
            "rgba32sint" => Self::Rgba32Sint,
            "rgba32float" => Self::Rgba32Float,
            "stencil8" => Self::Stencil8,
            "depth16unorm" => Self::Depth16Unorm,
            "depth24plus" => Self::Depth24Plus,
            "depth24plus-stencil8" => Self::Depth24PlusStencil8,
            "depth32float" => Self::Depth32Float,
            "depth32float-stencil8" => Self::Depth32FloatStencil8,
            "bc1-rgba-unorm" => Self::Bc1RgbaUnorm,
            "bc1-rgba-unorm-srgb" => Self::Bc1RgbaUnormSrgb,
            "bc2-rgba-unorm" => Self::Bc2RgbaUnorm,
            "bc2-rgba-unorm-srgb" => Self::Bc2RgbaUnormSrgb,
            "bc3-rgba-unorm" => Self::Bc3RgbaUnorm,
            "bc3-rgba-unorm-srgb" => Self::Bc3RgbaUnormSrgb,
            "bc4-r-unorm" => Self::Bc4RUnorm,
            "bc4-r-snorm" => Self::Bc4RSnorm,
            "bc5-rg-unorm" => Self::Bc5RgUnorm,
            "bc5-rg-snorm" => Self::Bc5RgSnorm,
            "bc6h-rgb-ufloat" => Self::Bc6hRgbUfloat,
            "bc6h-rgb-float" => Self::Bc6hRgbFloat,
            "bc7-rgba-unorm" => Self::Bc7RgbaUnorm,
            "bc7-rgba-unorm-srgb" => Self::Bc7RgbaUnormSrgb,
            "etc2-rgb8unorm" => Self::Etc2Rgb8Unorm,
            "etc2-rgb8unorm-srgb" => Self::Etc2Rgb8UnormSrgb,
            "etc2-rgb8a1unorm" => Self::Etc2Rgb8A1Unorm,
            "etc2-rgb8a1unorm-srgb" => Self::Etc2Rgb8A1UnormSrgb,
            "etc2-rgba8unorm" => Self::Etc2Rgba8Unorm,
            "etc2-rgba8unorm-srgb" => Self::Etc2Rgba8UnormSrgb,
            "eac-r11unorm" => Self::EacR11Unorm,
            "eac-r11snorm" => Self::EacR11Snorm,
            "eac-rg11unorm" => Self::EacRg11Unorm,
            "eac-rg11snorm" => Self::EacRg11Snorm,
            "astc-4x4-unorm" => Self::Astc4x4Unorm,
            "astc-4x4-unorm-srgb" => Self::Astc4x4UnormSrgb,
            "astc-5x4-unorm" => Self::Astc5x4Unorm,
            "astc-5x4-unorm-srgb" => Self::Astc5x4UnormSrgb,
            "astc-5x5-unorm" => Self::Astc5x5Unorm,
            "astc-5x5-unorm-srgb" => Self::Astc5x5UnormSrgb,
            "astc-6x5-unorm" => Self::Astc6x5Unorm,
            "astc-6x5-unorm-srgb" => Self::Astc6x5UnormSrgb,
            "astc-6x6-unorm" => Self::Astc6x6Unorm,
            "astc-6x6-unorm-srgb" => Self::Astc6x6UnormSrgb,
            "astc-8x5-unorm" => Self::Astc8x5Unorm,
            "astc-8x5-unorm-srgb" => Self::Astc8x5UnormSrgb,
            "astc-8x6-unorm" => Self::Astc8x6Unorm,
            "astc-8x6-unorm-srgb" => Self::Astc8x6UnormSrgb,
            "astc-8x8-unorm" => Self::Astc8x8Unorm,
            "astc-8x8-unorm-srgb" => Self::Astc8x8UnormSrgb,
            "astc-10x5-unorm" => Self::Astc10x5Unorm,
            "astc-10x5-unorm-srgb" => Self::Astc10x5UnormSrgb,
            "astc-10x6-unorm" => Self::Astc10x6Unorm,
            "astc-10x6-unorm-srgb" => Self::Astc10x6UnormSrgb,
            "astc-10x8-unorm" => Self::Astc10x8Unorm,
            "astc-10x8-unorm-srgb" => Self::Astc10x8UnormSrgb,
            "astc-10x10-unorm" => Self::Astc10x10Unorm,
            "astc-10x10-unorm-srgb" => Self::Astc10x10UnormSrgb,
            "astc-12x10-unorm" => Self::Astc12x10Unorm,
            "astc-12x10-unorm-srgb" => Self::Astc12x10UnormSrgb,
            "astc-12x12-unorm" => Self::Astc12x12Unorm,
            "astc-12x12-unorm-srgb" => Self::Astc12x12UnormSrgb,
            _ => return None,
        })
    }

    pub fn as_webgpu_str(self) -> &'static str {
        match self {
            Self::R8Unorm => "r8unorm",
            Self::R8Snorm => "r8snorm",
            Self::R8Uint => "r8uint",
            Self::R8Sint => "r8sint",
            Self::R16Unorm => "r16unorm",
            Self::R16Snorm => "r16snorm",
            Self::R16Uint => "r16uint",
            Self::R16Sint => "r16sint",
            Self::R16Float => "r16float",
            Self::Rg8Unorm => "rg8unorm",
            Self::Rg8Snorm => "rg8snorm",
            Self::Rg8Uint => "rg8uint",
            Self::Rg8Sint => "rg8sint",
            Self::R32Uint => "r32uint",
            Self::R32Sint => "r32sint",
            Self::R32Float => "r32float",
            Self::Rg16Unorm => "rg16unorm",
            Self::Rg16Snorm => "rg16snorm",
            Self::Rg16Uint => "rg16uint",
            Self::Rg16Sint => "rg16sint",
            Self::Rg16Float => "rg16float",
            Self::Rgba8Unorm => "rgba8unorm",
            Self::Rgba8UnormSrgb => "rgba8unorm-srgb",
            Self::Rgba8Snorm => "rgba8snorm",
            Self::Rgba8Uint => "rgba8uint",
            Self::Rgba8Sint => "rgba8sint",
            Self::Bgra8Unorm => "bgra8unorm",
            Self::Bgra8UnormSrgb => "bgra8unorm-srgb",
            Self::Rgb9e5Ufloat => "rgb9e5ufloat",
            Self::Rgb10a2Uint => "rgb10a2uint",
            Self::Rgb10a2Unorm => "rgb10a2unorm",
            Self::Rg11b10Ufloat => "rg11b10ufloat",
            Self::Rg32Uint => "rg32uint",
            Self::Rg32Sint => "rg32sint",
            Self::Rg32Float => "rg32float",
            Self::Rgba16Unorm => "rgba16unorm",
            Self::Rgba16Snorm => "rgba16snorm",
            Self::Rgba16Uint => "rgba16uint",
            Self::Rgba16Sint => "rgba16sint",
            Self::Rgba16Float => "rgba16float",
            Self::Rgba32Uint => "rgba32uint",
            Self::Rgba32Sint => "rgba32sint",
            Self::Rgba32Float => "rgba32float",
            Self::Stencil8 => "stencil8",
            Self::Depth16Unorm => "depth16unorm",
            Self::Depth24Plus => "depth24plus",
            Self::Depth24PlusStencil8 => "depth24plus-stencil8",
            Self::Depth32Float => "depth32float",
            Self::Depth32FloatStencil8 => "depth32float-stencil8",
            Self::Bc1RgbaUnorm => "bc1-rgba-unorm",
            Self::Bc1RgbaUnormSrgb => "bc1-rgba-unorm-srgb",
            Self::Bc2RgbaUnorm => "bc2-rgba-unorm",
            Self::Bc2RgbaUnormSrgb => "bc2-rgba-unorm-srgb",
            Self::Bc3RgbaUnorm => "bc3-rgba-unorm",
            Self::Bc3RgbaUnormSrgb => "bc3-rgba-unorm-srgb",
            Self::Bc4RUnorm => "bc4-r-unorm",
            Self::Bc4RSnorm => "bc4-r-snorm",
            Self::Bc5RgUnorm => "bc5-rg-unorm",
            Self::Bc5RgSnorm => "bc5-rg-snorm",
            Self::Bc6hRgbUfloat => "bc6h-rgb-ufloat",
            Self::Bc6hRgbFloat => "bc6h-rgb-float",
            Self::Bc7RgbaUnorm => "bc7-rgba-unorm",
            Self::Bc7RgbaUnormSrgb => "bc7-rgba-unorm-srgb",
            Self::Etc2Rgb8Unorm => "etc2-rgb8unorm",
            Self::Etc2Rgb8UnormSrgb => "etc2-rgb8unorm-srgb",
            Self::Etc2Rgb8A1Unorm => "etc2-rgb8a1unorm",
            Self::Etc2Rgb8A1UnormSrgb => "etc2-rgb8a1unorm-srgb",
            Self::Etc2Rgba8Unorm => "etc2-rgba8unorm",
            Self::Etc2Rgba8UnormSrgb => "etc2-rgba8unorm-srgb",
            Self::EacR11Unorm => "eac-r11unorm",
            Self::EacR11Snorm => "eac-r11snorm",
            Self::EacRg11Unorm => "eac-rg11unorm",
            Self::EacRg11Snorm => "eac-rg11snorm",
            Self::Astc4x4Unorm => "astc-4x4-unorm",
            Self::Astc4x4UnormSrgb => "astc-4x4-unorm-srgb",
            Self::Astc5x4Unorm => "astc-5x4-unorm",
            Self::Astc5x4UnormSrgb => "astc-5x4-unorm-srgb",
            Self::Astc5x5Unorm => "astc-5x5-unorm",
            Self::Astc5x5UnormSrgb => "astc-5x5-unorm-srgb",
            Self::Astc6x5Unorm => "astc-6x5-unorm",
            Self::Astc6x5UnormSrgb => "astc-6x5-unorm-srgb",
            Self::Astc6x6Unorm => "astc-6x6-unorm",
            Self::Astc6x6UnormSrgb => "astc-6x6-unorm-srgb",
            Self::Astc8x5Unorm => "astc-8x5-unorm",
            Self::Astc8x5UnormSrgb => "astc-8x5-unorm-srgb",
            Self::Astc8x6Unorm => "astc-8x6-unorm",
            Self::Astc8x6UnormSrgb => "astc-8x6-unorm-srgb",
            Self::Astc8x8Unorm => "astc-8x8-unorm",
            Self::Astc8x8UnormSrgb => "astc-8x8-unorm-srgb",
            Self::Astc10x5Unorm => "astc-10x5-unorm",
            Self::Astc10x5UnormSrgb => "astc-10x5-unorm-srgb",
            Self::Astc10x6Unorm => "astc-10x6-unorm",
            Self::Astc10x6UnormSrgb => "astc-10x6-unorm-srgb",
            Self::Astc10x8Unorm => "astc-10x8-unorm",
            Self::Astc10x8UnormSrgb => "astc-10x8-unorm-srgb",
            Self::Astc10x10Unorm => "astc-10x10-unorm",
            Self::Astc10x10UnormSrgb => "astc-10x10-unorm-srgb",
            Self::Astc12x10Unorm => "astc-12x10-unorm",
            Self::Astc12x10UnormSrgb => "astc-12x10-unorm-srgb",
            Self::Astc12x12Unorm => "astc-12x12-unorm",
            Self::Astc12x12UnormSrgb => "astc-12x12-unorm-srgb",
        }
    }

    pub fn block_dimensions(self) -> (u32, u32) {
        match self {
            Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc2RgbaUnorm
            | Self::Bc2RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc4RUnorm
            | Self::Bc4RSnorm
            | Self::Bc5RgUnorm
            | Self::Bc5RgSnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc6hRgbFloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb
            | Self::Etc2Rgb8Unorm
            | Self::Etc2Rgb8UnormSrgb
            | Self::Etc2Rgb8A1Unorm
            | Self::Etc2Rgb8A1UnormSrgb
            | Self::Etc2Rgba8Unorm
            | Self::Etc2Rgba8UnormSrgb
            | Self::EacR11Unorm
            | Self::EacR11Snorm
            | Self::EacRg11Unorm
            | Self::EacRg11Snorm
            | Self::Astc4x4Unorm
            | Self::Astc4x4UnormSrgb => (4, 4),
            Self::Astc5x4Unorm | Self::Astc5x4UnormSrgb => (5, 4),
            Self::Astc5x5Unorm | Self::Astc5x5UnormSrgb => (5, 5),
            Self::Astc6x5Unorm | Self::Astc6x5UnormSrgb => (6, 5),
            Self::Astc6x6Unorm | Self::Astc6x6UnormSrgb => (6, 6),
            Self::Astc8x5Unorm | Self::Astc8x5UnormSrgb => (8, 5),
            Self::Astc8x6Unorm | Self::Astc8x6UnormSrgb => (8, 6),
            Self::Astc8x8Unorm | Self::Astc8x8UnormSrgb => (8, 8),
            Self::Astc10x5Unorm | Self::Astc10x5UnormSrgb => (10, 5),
            Self::Astc10x6Unorm | Self::Astc10x6UnormSrgb => (10, 6),
            Self::Astc10x8Unorm | Self::Astc10x8UnormSrgb => (10, 8),
            Self::Astc10x10Unorm | Self::Astc10x10UnormSrgb => (10, 10),
            Self::Astc12x10Unorm | Self::Astc12x10UnormSrgb => (12, 10),
            Self::Astc12x12Unorm | Self::Astc12x12UnormSrgb => (12, 12),
            _ => (1, 1),
        }
    }

    pub fn bytes_per_block(self) -> u32 {
        match self {
            Self::R8Unorm | Self::R8Snorm | Self::R8Uint | Self::R8Sint | Self::Stencil8 => 1,
            Self::R16Unorm
            | Self::R16Snorm
            | Self::R16Uint
            | Self::R16Sint
            | Self::R16Float
            | Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::Rg8Uint
            | Self::Rg8Sint
            | Self::Depth16Unorm => 2,
            Self::R32Uint
            | Self::R32Sint
            | Self::R32Float
            | Self::Rg16Unorm
            | Self::Rg16Snorm
            | Self::Rg16Uint
            | Self::Rg16Sint
            | Self::Rg16Float
            | Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Rgba8Snorm
            | Self::Rgba8Uint
            | Self::Rgba8Sint
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::Rgb9e5Ufloat
            | Self::Rgb10a2Uint
            | Self::Rgb10a2Unorm
            | Self::Rg11b10Ufloat
            | Self::Depth24Plus
            | Self::Depth24PlusStencil8
            | Self::Depth32Float => 4,
            Self::Rg32Uint
            | Self::Rg32Sint
            | Self::Rg32Float
            | Self::Rgba16Unorm
            | Self::Rgba16Snorm
            | Self::Rgba16Uint
            | Self::Rgba16Sint
            | Self::Rgba16Float
            | Self::Depth32FloatStencil8
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc4RUnorm
            | Self::Bc4RSnorm
            | Self::Etc2Rgb8Unorm
            | Self::Etc2Rgb8UnormSrgb
            | Self::Etc2Rgb8A1Unorm
            | Self::Etc2Rgb8A1UnormSrgb
            | Self::EacR11Unorm
            | Self::EacR11Snorm => 8,
            _ => 16,
        }
    }

    pub fn has_depth(self) -> bool {
        matches!(
            self,
            Self::Depth16Unorm
                | Self::Depth24Plus
                | Self::Depth24PlusStencil8
                | Self::Depth32Float
                | Self::Depth32FloatStencil8
        )
    }

    pub fn has_stencil(self) -> bool {
        matches!(
            self,
            Self::Stencil8 | Self::Depth24PlusStencil8 | Self::Depth32FloatStencil8
        )
    }

    pub fn is_depth_or_stencil(self) -> bool {
        self.has_depth() || self.has_stencil()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extent3D {
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Origin3D {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureDimension {
    D1 = 0,
    #[default]
    D2 = 1,
    D3 = 2,
}

impl TextureDimension {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::D1),
            1 => Some(Self::D2),
            2 => Some(Self::D3),
            _ => None,
        }
    }

    pub fn as_webgpu_str(self) -> &'static str {
        match self {
            Self::D1 => "1d",
            Self::D2 => "2d",
            Self::D3 => "3d",
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureViewDimension {
    D1 = 0,
    #[default]
    D2 = 1,
    D2Array = 2,
    Cube = 3,
    CubeArray = 4,
    D3 = 5,
}

impl TextureViewDimension {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::D1),
            1 => Some(Self::D2),
            2 => Some(Self::D2Array),
            3 => Some(Self::Cube),
            4 => Some(Self::CubeArray),
            5 => Some(Self::D3),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureAspect {
    #[default]
    All = 0,
    StencilOnly = 1,
    DepthOnly = 2,
}

impl TextureAspect {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::All),
            1 => Some(Self::StencilOnly),
            2 => Some(Self::DepthOnly),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    pub label: String,
    pub size: Extent3D,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: TextureDimension,
    pub format: TextureFormat,
    pub usage: u32,
    pub view_formats: Vec<TextureFormat>,
    pub texture_binding_view_dimension: Option<TextureViewDimension>,
}

pub const IDENTITY_SWIZZLE: [u8; 4] = *b"rgba";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureViewDesc {
    pub label: String,
    pub format: Option<TextureFormat>,
    pub dimension: Option<TextureViewDimension>,
    pub usage: u32,
    pub aspect: TextureAspect,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
    pub swizzle: [u8; 4],
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AddressMode {
    #[default]
    ClampToEdge = 0,
    Repeat = 1,
    MirrorRepeat = 2,
}

impl AddressMode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::ClampToEdge),
            1 => Some(Self::Repeat),
            2 => Some(Self::MirrorRepeat),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FilterMode {
    #[default]
    Nearest = 0,
    Linear = 1,
}

impl FilterMode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Nearest),
            1 => Some(Self::Linear),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareFunction {
    Never = 0,
    Less = 1,
    Equal = 2,
    LessEqual = 3,
    Greater = 4,
    NotEqual = 5,
    GreaterEqual = 6,
    Always = 7,
}

impl CompareFunction {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Never),
            1 => Some(Self::Less),
            2 => Some(Self::Equal),
            3 => Some(Self::LessEqual),
            4 => Some(Self::Greater),
            5 => Some(Self::NotEqual),
            6 => Some(Self::GreaterEqual),
            7 => Some(Self::Always),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SamplerDesc {
    pub label: String,
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mipmap_filter: FilterMode,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub compare: Option<CompareFunction>,
    pub max_anisotropy: u16,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrimitiveTopology {
    PointList = 0,
    LineList = 1,
    LineStrip = 2,
    #[default]
    TriangleList = 3,
    TriangleStrip = 4,
}

impl PrimitiveTopology {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::PointList),
            1 => Some(Self::LineList),
            2 => Some(Self::LineStrip),
            3 => Some(Self::TriangleList),
            4 => Some(Self::TriangleStrip),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexFormat {
    Uint16 = 0,
    Uint32 = 1,
}

impl IndexFormat {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Uint16),
            1 => Some(Self::Uint32),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrontFace {
    #[default]
    Ccw = 0,
    Cw = 1,
}

impl FrontFace {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Ccw),
            1 => Some(Self::Cw),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CullMode {
    #[default]
    None = 0,
    Front = 1,
    Back = 2,
}

impl CullMode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Front),
            2 => Some(Self::Back),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VertexStepMode {
    #[default]
    Vertex = 0,
    Instance = 1,
}

impl VertexStepMode {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Vertex),
            1 => Some(Self::Instance),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexFormat {
    Uint8 = 0,
    Uint8x2 = 1,
    Uint8x4 = 2,
    Sint8 = 3,
    Sint8x2 = 4,
    Sint8x4 = 5,
    Unorm8 = 6,
    Unorm8x2 = 7,
    Unorm8x4 = 8,
    Snorm8 = 9,
    Snorm8x2 = 10,
    Snorm8x4 = 11,
    Uint16 = 12,
    Uint16x2 = 13,
    Uint16x4 = 14,
    Sint16 = 15,
    Sint16x2 = 16,
    Sint16x4 = 17,
    Unorm16 = 18,
    Unorm16x2 = 19,
    Unorm16x4 = 20,
    Snorm16 = 21,
    Snorm16x2 = 22,
    Snorm16x4 = 23,
    Float16 = 24,
    Float16x2 = 25,
    Float16x4 = 26,
    Float32 = 27,
    Float32x2 = 28,
    Float32x3 = 29,
    Float32x4 = 30,
    Uint32 = 31,
    Uint32x2 = 32,
    Uint32x3 = 33,
    Uint32x4 = 34,
    Sint32 = 35,
    Sint32x2 = 36,
    Sint32x3 = 37,
    Sint32x4 = 38,
    Unorm10_10_10_2 = 39,
    Unorm8x4Bgra = 40,
    Snorm10_10_10_2 = 41,
}

impl VertexFormat {
    pub const ALL: &'static [Self] = &[
        Self::Uint8,
        Self::Uint8x2,
        Self::Uint8x4,
        Self::Sint8,
        Self::Sint8x2,
        Self::Sint8x4,
        Self::Unorm8,
        Self::Unorm8x2,
        Self::Unorm8x4,
        Self::Snorm8,
        Self::Snorm8x2,
        Self::Snorm8x4,
        Self::Uint16,
        Self::Uint16x2,
        Self::Uint16x4,
        Self::Sint16,
        Self::Sint16x2,
        Self::Sint16x4,
        Self::Unorm16,
        Self::Unorm16x2,
        Self::Unorm16x4,
        Self::Snorm16,
        Self::Snorm16x2,
        Self::Snorm16x4,
        Self::Float16,
        Self::Float16x2,
        Self::Float16x4,
        Self::Float32,
        Self::Float32x2,
        Self::Float32x3,
        Self::Float32x4,
        Self::Uint32,
        Self::Uint32x2,
        Self::Uint32x3,
        Self::Uint32x4,
        Self::Sint32,
        Self::Sint32x2,
        Self::Sint32x3,
        Self::Sint32x4,
        Self::Unorm10_10_10_2,
        Self::Unorm8x4Bgra,
        Self::Snorm10_10_10_2,
    ];

    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.get(v as usize).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttributeDesc {
    pub format: VertexFormat,
    pub offset: u64,
    pub shader_location: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VertexBufferLayoutDesc {
    pub array_stride: u64,
    pub step_mode: VertexStepMode,
    pub attributes: Vec<VertexAttributeDesc>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VertexStateDesc {
    pub module: ShaderModuleId,
    pub entry_point: Option<String>,
    pub constants: Vec<(String, f64)>,
    pub buffers: Vec<Option<VertexBufferLayoutDesc>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrimitiveStateDesc {
    pub topology: PrimitiveTopology,
    pub strip_index_format: Option<IndexFormat>,
    pub front_face: FrontFace,
    pub cull_mode: CullMode,
    pub unclipped_depth: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StencilOperation {
    #[default]
    Keep = 0,
    Zero = 1,
    Replace = 2,
    Invert = 3,
    IncrementClamp = 4,
    DecrementClamp = 5,
    IncrementWrap = 6,
    DecrementWrap = 7,
}

impl StencilOperation {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Keep),
            1 => Some(Self::Zero),
            2 => Some(Self::Replace),
            3 => Some(Self::Invert),
            4 => Some(Self::IncrementClamp),
            5 => Some(Self::DecrementClamp),
            6 => Some(Self::IncrementWrap),
            7 => Some(Self::DecrementWrap),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StencilFaceStateDesc {
    pub compare: CompareFunction,
    pub fail_op: StencilOperation,
    pub depth_fail_op: StencilOperation,
    pub pass_op: StencilOperation,
}

impl Default for StencilFaceStateDesc {
    fn default() -> Self {
        Self {
            compare: CompareFunction::Always,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: StencilOperation::Keep,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthStencilStateDesc {
    pub format: TextureFormat,
    pub depth_write_enabled: Option<bool>,
    pub depth_compare: Option<CompareFunction>,
    pub stencil_front: StencilFaceStateDesc,
    pub stencil_back: StencilFaceStateDesc,
    pub stencil_read_mask: u32,
    pub stencil_write_mask: u32,
    pub depth_bias: i32,
    pub depth_bias_slope_scale: f32,
    pub depth_bias_clamp: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultisampleStateDesc {
    pub count: u32,
    pub mask: u32,
    pub alpha_to_coverage_enabled: bool,
}

impl Default for MultisampleStateDesc {
    fn default() -> Self {
        Self {
            count: 1,
            mask: 0xFFFF_FFFF,
            alpha_to_coverage_enabled: false,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendFactor {
    Zero = 0,
    One = 1,
    Src = 2,
    OneMinusSrc = 3,
    SrcAlpha = 4,
    OneMinusSrcAlpha = 5,
    Dst = 6,
    OneMinusDst = 7,
    DstAlpha = 8,
    OneMinusDstAlpha = 9,
    SrcAlphaSaturated = 10,
    Constant = 11,
    OneMinusConstant = 12,
    Src1 = 13,
    OneMinusSrc1 = 14,
    Src1Alpha = 15,
    OneMinusSrc1Alpha = 16,
}

impl BlendFactor {
    pub const ALL: &'static [Self] = &[
        Self::Zero,
        Self::One,
        Self::Src,
        Self::OneMinusSrc,
        Self::SrcAlpha,
        Self::OneMinusSrcAlpha,
        Self::Dst,
        Self::OneMinusDst,
        Self::DstAlpha,
        Self::OneMinusDstAlpha,
        Self::SrcAlphaSaturated,
        Self::Constant,
        Self::OneMinusConstant,
        Self::Src1,
        Self::OneMinusSrc1,
        Self::Src1Alpha,
        Self::OneMinusSrc1Alpha,
    ];

    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.get(v as usize).copied()
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlendOperation {
    #[default]
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Min = 3,
    Max = 4,
}

impl BlendOperation {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Add),
            1 => Some(Self::Subtract),
            2 => Some(Self::ReverseSubtract),
            3 => Some(Self::Min),
            4 => Some(Self::Max),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlendComponentDesc {
    pub operation: BlendOperation,
    pub src_factor: BlendFactor,
    pub dst_factor: BlendFactor,
}

impl Default for BlendComponentDesc {
    fn default() -> Self {
        Self {
            operation: BlendOperation::Add,
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::Zero,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlendStateDesc {
    pub color: BlendComponentDesc,
    pub alpha: BlendComponentDesc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTargetStateDesc {
    pub format: TextureFormat,
    pub blend: Option<BlendStateDesc>,
    pub write_mask: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FragmentStateDesc {
    pub module: ShaderModuleId,
    pub entry_point: Option<String>,
    pub constants: Vec<(String, f64)>,
    pub targets: Vec<Option<ColorTargetStateDesc>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderPipelineDesc {
    pub label: String,
    pub layout: PipelineLayoutChoice,
    pub vertex: VertexStateDesc,
    pub primitive: PrimitiveStateDesc,
    pub depth_stencil: Option<DepthStencilStateDesc>,
    pub multisample: MultisampleStateDesc,
    pub fragment: Option<FragmentStateDesc>,
    pub auto_bind_group_layout_ids: Vec<BindGroupLayoutId>,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadOp {
    Load = 0,
    #[default]
    Clear = 1,
}

impl LoadOp {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Load),
            1 => Some(Self::Clear),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StoreOp {
    #[default]
    Store = 0,
    Discard = 1,
}

impl StoreOp {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Store),
            1 => Some(Self::Discard),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Color {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPassColorAttachmentDesc {
    pub view: TextureViewId,
    pub depth_slice: Option<u32>,
    pub resolve_target: Option<TextureViewId>,
    pub clear_value: Color,
    pub load_op: LoadOp,
    pub store_op: StoreOp,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPassDepthStencilAttachmentDesc {
    pub view: TextureViewId,
    pub depth_clear_value: Option<f32>,
    pub depth_load_op: Option<LoadOp>,
    pub depth_store_op: Option<StoreOp>,
    pub depth_read_only: bool,
    pub stencil_clear_value: u32,
    pub stencil_load_op: Option<LoadOp>,
    pub stencil_store_op: Option<StoreOp>,
    pub stencil_read_only: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexelCopyBufferLayoutDesc {
    pub offset: u64,
    pub bytes_per_row: Option<u32>,
    pub rows_per_image: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelCopyBufferInfoDesc {
    pub buffer_id: BufferId,
    pub layout: TexelCopyBufferLayoutDesc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexelCopyTextureInfoDesc {
    pub texture_id: TextureId,
    pub mip_level: u32,
    pub origin: Origin3D,
    pub aspect: TextureAspect,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderBundleEncoderDesc {
    pub label: String,
    pub color_formats: Vec<Option<TextureFormat>>,
    pub depth_stencil_format: Option<TextureFormat>,
    pub sample_count: u32,
    pub depth_read_only: bool,
    pub stencil_read_only: bool,
}
