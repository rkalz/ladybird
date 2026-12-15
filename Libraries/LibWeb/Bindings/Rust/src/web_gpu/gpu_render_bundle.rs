/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPURenderBundle, https://www.w3.org/TR/webgpu/#gpurenderbundle

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{RenderBundleId, ResourceKind};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::{LabelSlot, ReferencedGpuObject, ResourceReleaseGuard};

pub(crate) struct GPURenderBundleDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
}

#[derive(Trace)]
pub(crate) struct GPURenderBundle {
    device: Ref<GPUDevice>,
    referenced_objects: Vec<ReferencedGpuObject>,
    #[gc(untraced)]
    bundle_id: RenderBundleId,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPURenderBundle {}

impl GPURenderBundle {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        bundle_id: RenderBundleId,
        referenced_objects: Vec<ReferencedGpuObject>,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if invalid || !bundle_id.is_valid() {
            0
        } else {
            bundle_id.0
        };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            referenced_objects,
            bundle_id,
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::RenderBundle, release_id),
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
