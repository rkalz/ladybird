/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUComputePipeline, https://www.w3.org/TR/webgpu/#gpucomputepipeline

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{BindGroupLayoutId, ComputePipelineId, ResourceKind};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard};
use crate::web_gpu::gpu_bind_group_layout::GPUBindGroupLayout;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_pipeline_layout::GPUPipelineLayoutOrAutoLayoutMode;
use crate::web_gpu::gpu_shader_module::GPUShaderModule;

pub(crate) struct GPUProgrammableStage {
    pub(crate) constants: Vec<(UsvString, f64)>,
    pub(crate) entry_point: Option<UsvString>,
    pub(crate) module: Ref<GPUShaderModule>,
}

pub(crate) struct GPUPipelineDescriptorBase {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) layout: GPUPipelineLayoutOrAutoLayoutMode,
}

pub(crate) struct GPUComputePipelineDescriptor {
    pub(crate) parent: GPUPipelineDescriptorBase,
    pub(crate) compute: GPUProgrammableStage,
}

#[derive(Trace)]
pub(crate) struct GPUComputePipeline {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    pipeline_id: ComputePipelineId,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUComputePipeline {}

impl GPUComputePipeline {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        pipeline_id: ComputePipelineId,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if pipeline_id.is_valid() { pipeline_id.0 } else { 0 };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            pipeline_id,
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::ComputePipeline, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> ComputePipelineId {
        self.pipeline_id
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }

    pub(crate) fn get_bind_group_layout(
        &self,
        cx: &BrandedCallContext<'_>,
        index: u32,
    ) -> WebIdlResult<Ref<GPUBindGroupLayout>> {
        let vm = cx.vm();
        let empty_label = UsvString::from_ascii(b"");
        if self.invalid {
            self.device
                .record_client_validation_error(vm, "getBindGroupLayout() called on an invalid GPUComputePipeline");
            return Ok(GPUBindGroupLayout::create(
                vm,
                self.device,
                BindGroupLayoutId(0),
                true,
                &empty_label,
            ));
        }

        let Some(client) = self.device.live_client() else {
            return Ok(GPUBindGroupLayout::create(
                vm,
                self.device,
                BindGroupLayoutId(0),
                true,
                &empty_label,
            ));
        };

        let out_id = client.get_compute_pipeline_bind_group_layout(self.pipeline_id, index);
        Ok(GPUBindGroupLayout::create(vm, self.device, out_id, false, &empty_label))
    }
}
