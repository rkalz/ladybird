/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUCommandBuffer, https://www.w3.org/TR/webgpu/#gpucommandbuffer

use core::cell::Cell;

use libjs_rust::api::{GcRefCell, Trace, Vm};
use libwebgpu_wire::{CommandBufferId, ResourceKind};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::{LabelSlot, ReferencedGpuObject, ResourceReleaseGuard};

pub(crate) struct GPUCommandBufferDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
}

#[derive(Trace)]
pub(crate) struct GPUCommandBuffer {
    device: Ref<GPUDevice>,
    referenced_buffers: GcRefCell<Vec<Ref<GPUBuffer>>>,
    referenced_objects: GcRefCell<Vec<ReferencedGpuObject>>,
    #[gc(untraced)]
    command_buffer_id: CommandBufferId,
    consumed: Cell<bool>,
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUCommandBuffer {}

impl GPUCommandBuffer {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        command_buffer_id: CommandBufferId,
        referenced_buffers: Vec<Ref<GPUBuffer>>,
        referenced_objects: Vec<ReferencedGpuObject>,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if invalid || !command_buffer_id.is_valid() {
            0
        } else {
            command_buffer_id.0
        };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            referenced_buffers: GcRefCell::new(referenced_buffers),
            referenced_objects: GcRefCell::new(referenced_objects),
            command_buffer_id,
            consumed: Cell::new(false),
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::CommandBuffer, release_id),
        })
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn mark_consumed_and_take_id(&self, vm: &Vm) -> Option<CommandBufferId> {
        if self.consumed.replace(true) {
            return None;
        }
        self.referenced_objects.borrow_mut(vm).clear();
        Some(self.command_buffer_id)
    }

    pub(crate) fn release_referenced_buffers(&self, vm: &Vm) -> Vec<Ref<GPUBuffer>> {
        core::mem::take(&mut *self.referenced_buffers.borrow_mut(vm))
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }
}
