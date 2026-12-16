/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUPipelineLayout, https://www.w3.org/TR/webgpu/#gpupipelinelayout

use libjs_rust::api::{MarkedVec, Trace, Vm};
use libwebgpu_wire::{PipelineLayoutId, ResourceKind};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard};
use crate::web_gpu::gpu_bind_group_layout::GPUBindGroupLayout;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;

#[derive(Clone, Copy, PartialEq, Eq, Trace)]
pub(crate) enum GPUAutoLayoutMode {
    Auto,
}

#[derive(Clone, Copy, Trace)]
pub(crate) enum GPUPipelineLayoutOrAutoLayoutMode {
    GPUPipelineLayout(Ref<GPUPipelineLayout>),
    GPUAutoLayoutMode(GPUAutoLayoutMode),
}

pub(crate) struct GPUPipelineLayoutDescriptor<'a> {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) bind_group_layouts: MarkedVec<'a, Option<Ref<GPUBindGroupLayout>>>,
    pub(crate) immediate_size: u32,
}

#[derive(Trace)]
pub(crate) struct GPUPipelineLayout {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    pipeline_layout_id: PipelineLayoutId,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUPipelineLayout {}

impl GPUPipelineLayout {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        pipeline_layout_id: PipelineLayoutId,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if pipeline_layout_id.is_valid() {
            pipeline_layout_id.0
        } else {
            0
        };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            pipeline_layout_id,
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::PipelineLayout, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> PipelineLayoutId {
        self.pipeline_layout_id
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
}
