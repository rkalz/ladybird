/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUQueue, https://www.w3.org/TR/webgpu/#gpuqueue

use core::cell::{Cell, OnceCell};

use ak::Utf16String;
use libjs_rust::api::{MarkedVec, Trace, Vm};
use libwebgpu_wire::{QueueId, buffer_usage};

use crate::bindings::conversions::{BufferSource, UsvString, with_bytes_of_buffer};
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::{self, BrandedCallContext, StoredPromise};
use crate::bindings::{Exception, WebIdlResult};
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_command_buffer::GPUCommandBuffer;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::{LabelSlot, RootedPromise};
use crate::webidl::buffers::AllowSharedBufferSource;

#[derive(Trace)]
pub(crate) struct GPUQueue {
    device: OnceCell<Ref<GPUDevice>>,
    #[gc(untraced)]
    queue_id: Cell<QueueId>,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPUQueue {}

impl GPUQueue {
    pub(crate) fn create(vm: &Vm, queue_id: QueueId, label: &UsvString) -> Ref<Self> {
        allocate(vm, |_| Self {
            device: OnceCell::new(),
            queue_id: Cell::new(queue_id),
            label: LabelSlot::new(label),
        })
    }

    pub(crate) fn bind_device(&self, device: Ref<GPUDevice>) {
        let _ = self.device.set(device);
    }

    fn device(&self) -> Ref<GPUDevice> {
        *self.device.get().expect("GPUQueue is bound to its owning GPUDevice")
    }

    pub(crate) fn set_id(&self, id: QueueId) {
        self.queue_id.set(id);
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }

    pub(crate) fn submit(
        &self,
        cx: &BrandedCallContext<'_>,
        command_buffers: MarkedVec<'_, Ref<GPUCommandBuffer>>,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let dev = self.device();

        // Per W3C WebGPU §16.1, ALL passed command buffers become consumed on `submit()`, even if one fails validation.
        let mut encoded_list = Vec::with_capacity(command_buffers.len());
        let mut validation_error: Option<String> = None;

        for cmd_buf in command_buffers.values().iter() {
            if cmd_buf.device() != dev && validation_error.is_none() {
                validation_error = Some("GPUQueue.submit() command buffer belongs to another GPUDevice".to_owned());
            }
            if cmd_buf.is_invalid() && validation_error.is_none() {
                validation_error = Some("GPUQueue.submit() command buffer is invalid".to_owned());
            }
            for buf in cmd_buf.referenced_buffers() {
                if !buf.is_unmapped_for_submission() && validation_error.is_none() {
                    validation_error = Some(
                        "GPUQueue.submit() references a GPUBuffer that is currently mapped or pending mapping"
                            .to_owned(),
                    );
                }
            }
            match cmd_buf.mark_consumed_and_take() {
                Some(enc) => {
                    if let Some(ref enc_err) = enc.encoder_validation_error
                        && validation_error.is_none()
                    {
                        validation_error = Some(enc_err.clone());
                    }
                    encoded_list.push(enc);
                }
                None => {
                    if validation_error.is_none() {
                        validation_error =
                            Some("GPUQueue.submit() command buffer has already been submitted".to_owned());
                    }
                }
            }
        }

        if let Some(err_msg) = validation_error {
            dev.record_client_validation_error(vm, &err_msg);
            return Ok(());
        }

        if let Some(client) = dev.live_client() {
            client.submit_command_buffers(self.queue_id.get(), encoded_list);
        }
        Ok(())
    }

    pub(crate) fn on_submitted_work_done<'w>(
        &self,
        cx: &mut BrandedCallContext<'w>,
    ) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let promise = StoredPromise::create(vm, cx.realm());
        let dev = self.device();
        let Some(client) = dev.live_client() else {
            promise.resolve(vm, ());
            return Ok(promise.load(cx));
        };

        let rooted_promise = RootedPromise::new(vm, promise);
        client.on_submitted_work_done(
            self.queue_id.get(),
            Box::new(move || {
                rooted_promise.settle(|vm, promise| {
                    promise.resolve(vm, ());
                });
            }),
        );
        Ok(promise.load(cx))
    }

    pub(crate) fn write_buffer(
        &self,
        cx: &BrandedCallContext<'_>,
        buffer: Ref<GPUBuffer>,
        buffer_offset: u64,
        data: AllowSharedBufferSource,
        data_offset: u64,
        opt_size: Option<u64>,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let dev = self.device();

        let source = BufferSource::from(data);
        let extent = source.extent();
        let stride = extent.element_size as u64;

        // 1. Validate source buffer bounds first; WebGPU §16.2 throws `OperationError` synchronously on source OOB or
        //    unaligned byte size.
        if (extent.is_out_of_bounds || extent.buffer.is_detached())
            && (data_offset != 0 || opt_size.is_some_and(|s| s != 0))
        {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() source buffer is detached or out of bounds"),
            ));
        }

        let total_units = if extent.is_out_of_bounds || extent.buffer.is_detached() {
            0
        } else {
            (extent.byte_length as u64) / stride
        };

        if data_offset > total_units {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() dataOffset exceeds source length"),
            ));
        }
        let unit_size = match opt_size {
            Some(s) => s,
            None => total_units - data_offset,
        };
        if unit_size > total_units - data_offset {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() dataOffset + size exceeds source length"),
            ));
        }

        let Some(byte_size) = unit_size.checked_mul(stride) else {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() byte size overflows"),
            ));
        };
        if !byte_size.is_multiple_of(4) {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() write byte size must be a multiple of 4"),
            ));
        }

        // 2. Device-timeline validation checks surface via GPUDevice error scopes rather than throwing JS exceptions.
        if buffer.device() != dev {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() buffer belongs to another GPUDevice");
            return Ok(());
        }
        if buffer.is_invalid() {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() called on an invalid GPUBuffer");
            return Ok(());
        }
        if buffer.is_destroyed() {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() called on a destroyed GPUBuffer");
            return Ok(());
        }
        if !buffer.is_unmapped_for_submission() {
            dev.record_client_validation_error(
                vm,
                "GPUQueue.writeBuffer() called while destination GPUBuffer is mapped or pending mapAsync",
            );
            return Ok(());
        }
        if (buffer.usage_flags() & buffer_usage::COPY_DST) == 0 {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() destination lacks COPY_DST usage");
            return Ok(());
        }
        if !buffer_offset.is_multiple_of(4) {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() bufferOffset must be a multiple of 4 bytes");
            return Ok(());
        }
        let Some(dst_end) = buffer_offset.checked_add(byte_size) else {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() destination range overflows u64");
            return Ok(());
        };
        if dst_end > buffer.byte_size() {
            dev.record_client_validation_error(
                vm,
                "GPUQueue.writeBuffer() bufferOffset + size exceeds destination buffer size",
            );
            return Ok(());
        }

        let Some(client) = dev.live_client() else {
            return Ok(());
        };

        if byte_size == 0 {
            return Ok(());
        }

        let byte_start = extent
            .byte_offset
            .saturating_add((data_offset.saturating_mul(stride)) as usize);
        let byte_end = byte_start.saturating_add(byte_size as usize);

        // SAFETY: Staging bytes into the `AnonymousBuffer` upload ring neither runs script nor allocates a GC cell.
        let stage_res = unsafe {
            with_bytes_of_buffer(&extent.buffer, byte_start..byte_end, |bytes| {
                client.queue_write_buffer(self.queue_id.get(), buffer.id(), buffer_offset, bytes)
            })
        };

        match stage_res {
            Some(Ok(())) => {}
            Some(Err(oom_msg)) => {
                dev.record_client_oom_error(vm, &oom_msg);
            }
            None => {
                return Err(Exception::Dom(
                    "OperationError",
                    Utf16String::from_ascii(b"GPUQueue.writeBuffer() failed to read source buffer slice"),
                ));
            }
        }

        Ok(())
    }
}
