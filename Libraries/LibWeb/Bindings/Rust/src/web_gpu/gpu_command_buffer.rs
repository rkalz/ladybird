/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUCommandBuffer, https://www.w3.org/TR/webgpu/#gpucommandbuffer

use core::cell::{Cell, RefCell};

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::EncodedCommandBuffer;

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::LabelSlot;
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;

pub(crate) struct GPUCommandBufferDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
}

#[derive(Trace)]
pub(crate) struct GPUCommandBuffer {
    device: Ref<GPUDevice>,
    referenced_buffers: Vec<Ref<GPUBuffer>>,
    #[gc(untraced)]
    encoded: RefCell<Option<EncodedCommandBuffer>>,
    consumed: Cell<bool>,
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPUCommandBuffer {}

impl GPUCommandBuffer {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        encoded: EncodedCommandBuffer,
        referenced_buffers: Vec<Ref<GPUBuffer>>,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        allocate(vm, |_| Self {
            device,
            referenced_buffers,
            encoded: RefCell::new(Some(encoded)),
            consumed: Cell::new(false),
            invalid,
            label: LabelSlot::new(label),
        })
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn referenced_buffers(&self) -> &[Ref<GPUBuffer>] {
        &self.referenced_buffers
    }

    pub(crate) fn mark_consumed_and_take(&self) -> Option<EncodedCommandBuffer> {
        if self.consumed.replace(true) {
            return None;
        }
        self.encoded.borrow_mut().take()
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }
}
