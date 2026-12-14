/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUSupportedLimits, https://www.w3.org/TR/webgpu/#gpusupportedlimits

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::WebGpuLimits;

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;

#[derive(Trace)]
pub(crate) struct GPUSupportedLimits {
    #[gc(untraced)]
    limits: WebGpuLimits,
}

impl Wrappable for GPUSupportedLimits {}

impl GPUSupportedLimits {
    pub(crate) fn create(vm: &Vm, limits: WebGpuLimits) -> Ref<Self> {
        allocate(vm, |_| Self { limits })
    }

    pub(crate) fn raw(&self) -> &WebGpuLimits {
        &self.limits
    }

    pub(crate) fn max_texture_dimension1d(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_texture_dimension_1d)
    }

    pub(crate) fn max_texture_dimension2d(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_texture_dimension_2d)
    }

    pub(crate) fn max_texture_dimension3d(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_texture_dimension_3d)
    }

    pub(crate) fn max_texture_array_layers(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_texture_array_layers)
    }

    pub(crate) fn max_bind_groups(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_bind_groups)
    }

    pub(crate) fn max_bind_groups_plus_vertex_buffers(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_bind_groups_plus_vertex_buffers)
    }

    pub(crate) fn max_bindings_per_bind_group(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_bindings_per_bind_group)
    }

    pub(crate) fn max_dynamic_uniform_buffers_per_pipeline_layout(
        &self,
        _: &BrandedCallContext<'_>,
    ) -> WebIdlResult<u32> {
        Ok(self.limits.max_dynamic_uniform_buffers_per_pipeline_layout)
    }

    pub(crate) fn max_dynamic_storage_buffers_per_pipeline_layout(
        &self,
        _: &BrandedCallContext<'_>,
    ) -> WebIdlResult<u32> {
        Ok(self.limits.max_dynamic_storage_buffers_per_pipeline_layout)
    }

    pub(crate) fn max_sampled_textures_per_shader_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_sampled_textures_per_shader_stage)
    }

    pub(crate) fn max_samplers_per_shader_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_samplers_per_shader_stage)
    }

    pub(crate) fn max_storage_buffers_per_shader_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_storage_buffers_per_shader_stage)
    }

    pub(crate) fn max_storage_textures_per_shader_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_storage_textures_per_shader_stage)
    }

    pub(crate) fn max_uniform_buffers_per_shader_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_uniform_buffers_per_shader_stage)
    }

    pub(crate) fn max_uniform_buffer_binding_size(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u64> {
        Ok(self.limits.max_uniform_buffer_binding_size)
    }

    pub(crate) fn max_storage_buffer_binding_size(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u64> {
        Ok(self.limits.max_storage_buffer_binding_size)
    }

    pub(crate) fn min_uniform_buffer_offset_alignment(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.min_uniform_buffer_offset_alignment)
    }

    pub(crate) fn min_storage_buffer_offset_alignment(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.min_storage_buffer_offset_alignment)
    }

    pub(crate) fn max_vertex_buffers(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_vertex_buffers)
    }

    pub(crate) fn max_buffer_size(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u64> {
        Ok(self.limits.max_buffer_size)
    }

    pub(crate) fn max_vertex_attributes(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_vertex_attributes)
    }

    pub(crate) fn max_vertex_buffer_array_stride(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_vertex_buffer_array_stride)
    }

    pub(crate) fn max_inter_stage_shader_variables(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_inter_stage_shader_variables)
    }

    pub(crate) fn max_color_attachments(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_color_attachments)
    }

    pub(crate) fn max_color_attachment_bytes_per_sample(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_color_attachment_bytes_per_sample)
    }

    pub(crate) fn max_compute_workgroup_storage_size(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_compute_workgroup_storage_size)
    }

    pub(crate) fn max_compute_invocations_per_workgroup(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_compute_invocations_per_workgroup)
    }

    pub(crate) fn max_compute_workgroup_size_x(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_compute_workgroup_size_x)
    }

    pub(crate) fn max_compute_workgroup_size_y(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_compute_workgroup_size_y)
    }

    pub(crate) fn max_compute_workgroup_size_z(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_compute_workgroup_size_z)
    }

    pub(crate) fn max_compute_workgroups_per_dimension(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_compute_workgroups_per_dimension)
    }

    pub(crate) fn max_immediate_size(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_immediate_size)
    }

    pub(crate) fn max_storage_buffers_in_vertex_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_storage_buffers_in_vertex_stage)
    }

    pub(crate) fn max_storage_buffers_in_fragment_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_storage_buffers_in_fragment_stage)
    }

    pub(crate) fn max_storage_textures_in_vertex_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_storage_textures_in_vertex_stage)
    }

    pub(crate) fn max_storage_textures_in_fragment_stage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.limits.max_storage_textures_in_fragment_stage)
    }
}
