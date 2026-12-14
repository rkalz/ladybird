/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPURenderBundle, https://www.w3.org/TR/webgpu/#gpurenderbundle

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::RenderBundleId;

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::LabelSlot;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;

pub(crate) struct GPURenderBundleDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
}

#[derive(Trace)]
pub(crate) struct GPURenderBundle {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    bundle_id: RenderBundleId,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPURenderBundle {}

impl GPURenderBundle {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        bundle_id: RenderBundleId,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        allocate(vm, |_| Self {
            device,
            bundle_id,
            invalid,
            label: LabelSlot::new(label),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> RenderBundleId {
        self.bundle_id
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
