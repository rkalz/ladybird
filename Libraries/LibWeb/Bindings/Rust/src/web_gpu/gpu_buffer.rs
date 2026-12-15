/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUBuffer, https://www.w3.org/TR/webgpu/#gpubuffer

use core::cell::Cell;

use ak::Utf16String;
use libjs_rust::api::{
    ArrayBuffer, CellRoot, EmbedderCell, Gc, GcRefCell, Must, Object, Trace, Value, Vm, create_byte_data_block,
    detach_array_buffer,
};
use libwebgpu_wire::{BufferId, MapAsyncStatus, ResourceKind, buffer_usage, map_mode};

use crate::bindings::conversions::{UsvString, with_bytes_of_buffer};
use crate::bindings::interface::{Ref, Wrappable, Wrapped, allocate};
use crate::bindings::promise::{TaskSource, queue_a_global_task};
use crate::bindings::world::{self, BrandedCallContext, StoredPromise, StoredValue};
use crate::bindings::{Exception, WebIdlResult};
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard, settle_in_webgpu_realm, webgpu_detach_key};

#[derive(Clone, Trace)]
struct DeferredMapRejection {
    buffer: Ref<GPUBuffer>,
    #[gc(untraced)]
    generation: u64,
    #[gc(untraced)]
    status: MapAsyncStatus,
    #[gc(untraced)]
    message: &'static str,
}

fn finish_deferred_map_rejection(vm: &Vm, payload: DeferredMapRejection) {
    let realm = payload.buffer.device.realm();
    settle_in_webgpu_realm(realm, |_| {
        GPUBuffer::complete_pending_map(&payload.buffer, vm, payload.generation, payload.status, payload.message);
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUBufferMapState {
    Unmapped,
    Pending,
    Mapped,
}

pub(crate) struct GPUBufferDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) mapped_at_creation: bool,
    pub(crate) size: u64,
    pub(crate) usage: u32,
}

#[derive(Trace)]
struct MappedView {
    offset: u64,
    size: u64,
    buffer: StoredValue,
}

#[derive(Trace)]
enum ClientBufferState {
    Unmapped,
    Pending {
        promise: StoredPromise,
        map_generation: u64,
        mode: u32,
        offset: u64,
        size: u64,
    },
    Mapped {
        mode: u32,
        offset: u64,
        size: u64,
        mapped_at_creation: bool,
        #[gc(untraced)]
        local_write_shadow: Vec<u8>,
        views: Vec<MappedView>,
    },
}

#[derive(Trace)]
pub(crate) struct GPUBuffer {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    buffer_id: BufferId,
    size: u64,
    usage: u32,
    #[gc(untraced)]
    invalid: bool,
    destroyed: Cell<bool>,
    map_generation: Cell<u64>,
    state: GcRefCell<ClientBufferState>,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUBuffer {}

impl GPUBuffer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        buffer_id: BufferId,
        size: u64,
        usage: u32,
        mapped_at_creation: bool,
        invalid: bool,
        label: &UsvString,
    ) -> WebIdlResult<Ref<Self>> {
        let initial_state = if mapped_at_creation {
            let Ok(shadow_len) = usize::try_from(size) else {
                return Err(Exception::range_error(
                    "mappedAtCreation buffer size overflows address space",
                ));
            };
            let mut shadow = Vec::new();
            if shadow.try_reserve_exact(shadow_len).is_err() {
                return Err(Exception::range_error(
                    "Failed to allocate host shadow buffer for mappedAtCreation",
                ));
            }
            shadow.resize(shadow_len, 0);
            ClientBufferState::Mapped {
                mode: map_mode::WRITE,
                offset: 0,
                size,
                mapped_at_creation: true,
                local_write_shadow: shadow,
                views: Vec::new(),
            }
        } else {
            ClientBufferState::Unmapped
        };

        let release_id = if buffer_id.is_valid() { buffer_id.0 } else { 0 };
        let client_generation = device.client_generation();
        let buf = allocate(vm, |_| Self {
            device,
            buffer_id,
            size,
            usage,
            invalid,
            destroyed: Cell::new(false),
            map_generation: Cell::new(0),
            state: GcRefCell::new(initial_state),
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::Buffer, release_id),
        });
        if mapped_at_creation {
            device.register_active_mapped_buffer(vm, buf);
        }
        Ok(buf)
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> BufferId {
        self.buffer_id
    }

    pub(crate) fn byte_size(&self) -> u64 {
        self.size
    }

    pub(crate) fn usage_flags(&self) -> u32 {
        self.usage
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.get()
    }

    pub(crate) fn is_unmapped_for_submission(&self) -> bool {
        matches!(&*self.state.borrow(), ClientBufferState::Unmapped)
    }

    pub(crate) fn size(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u64> {
        Ok(self.size)
    }

    pub(crate) fn usage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.usage)
    }

    pub(crate) fn map_state(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<GPUBufferMapState> {
        Ok(match &*self.state.borrow() {
            ClientBufferState::Unmapped => GPUBufferMapState::Unmapped,
            ClientBufferState::Pending { .. } => GPUBufferMapState::Pending,
            ClientBufferState::Mapped { .. } => GPUBufferMapState::Mapped,
        })
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }

    pub(crate) fn map_async<'w>(
        this: &Ref<Self>,
        cx: &mut BrandedCallContext<'w>,
        mode: u32,
        offset: u64,
        opt_size: Option<u64>,
    ) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let promise = StoredPromise::create(vm, cx.realm());

        // 1. If [[mapping]] / [[pending_map]] is not null, record a validation error AND reject early with
        //    OperationError without mutating state.
        if !matches!(&*this.state.borrow(), ClientBufferState::Unmapped) {
            this.device.record_client_validation_error(
                vm,
                "GPUBuffer.mapAsync() called while buffer is mapped or has a mapAsync() pending",
            );
            promise.reject_with_exception(
                vm,
                Exception::Dom(
                    "OperationError",
                    Utf16String::from_ascii(b"GPUBuffer is already mapped or has a mapAsync() pending"),
                ),
            );
            return Ok(promise.load(cx));
        }

        let schedule_deferred_rejection = |status: MapAsyncStatus, message: &'static str| {
            let generation = this.map_generation.get().wrapping_add(1);
            this.map_generation.set(generation);
            *this.state.borrow_mut(vm) = ClientBufferState::Pending {
                promise,
                map_generation: generation,
                mode,
                offset,
                size: 0,
            };
            this.device.register_active_mapped_buffer(vm, *this);
            queue_a_global_task(
                vm,
                cx.realm().global_object(),
                TaskSource::DOMManipulation,
                DeferredMapRejection {
                    buffer: *this,
                    generation,
                    status,
                    message,
                },
                finish_deferred_map_rejection,
            );
        };

        // 2. If device is already lost/destroyed, reject deferred with AbortError and NO validation error.
        let Some(client) = this.device.live_client() else {
            schedule_deferred_rejection(MapAsyncStatus::DeviceLost, "GPUDevice is lost");
            return Ok(promise.load(cx));
        };

        let Some(map_size) = (match opt_size {
            Some(s) => Some(s),
            None => this.size.checked_sub(offset),
        }) else {
            this.device
                .record_client_validation_error(vm, "GPUBuffer.mapAsync() offset exceeds buffer size");
            schedule_deferred_rejection(
                MapAsyncStatus::ValidationError,
                "GPUBuffer.mapAsync() offset exceeds buffer size",
            );
            return Ok(promise.load(cx));
        };

        // 3. Device-timeline validation failures (invalid, destroyed, usage, alignment, bounds) record a validation
        //    error and reject deferred with OperationError.
        let valid_mode = mode == map_mode::READ || mode == map_mode::WRITE;
        let required_usage = if mode == map_mode::READ {
            buffer_usage::MAP_READ
        } else {
            buffer_usage::MAP_WRITE
        };
        let end_ok = offset.checked_add(map_size).is_some_and(|end| end <= this.size);

        if this.invalid {
            this.device
                .record_client_validation_error(vm, "GPUBuffer.mapAsync() called on an invalid GPUBuffer");
            schedule_deferred_rejection(
                MapAsyncStatus::ValidationError,
                "GPUBuffer.mapAsync() called on an invalid GPUBuffer",
            );
            return Ok(promise.load(cx));
        }
        if this.destroyed.get() {
            this.device
                .record_client_validation_error(vm, "GPUBuffer.mapAsync() called on a destroyed GPUBuffer");
            schedule_deferred_rejection(
                MapAsyncStatus::ValidationError,
                "GPUBuffer.mapAsync() called on a destroyed GPUBuffer",
            );
            return Ok(promise.load(cx));
        }
        if !valid_mode
            || (this.usage & required_usage) == 0
            || !offset.is_multiple_of(8)
            || !map_size.is_multiple_of(4)
            || !end_ok
        {
            this.device
                .record_client_validation_error(vm, "GPUBuffer.mapAsync() failed usage, alignment, or bounds check");
            schedule_deferred_rejection(
                MapAsyncStatus::ValidationError,
                "GPUBuffer.mapAsync() validation failed",
            );
            return Ok(promise.load(cx));
        }

        let generation = this.map_generation.get().wrapping_add(1);
        this.map_generation.set(generation);
        *this.state.borrow_mut(vm) = ClientBufferState::Pending {
            promise,
            map_generation: generation,
            mode,
            offset,
            size: map_size,
        };
        this.device.register_active_mapped_buffer(vm, *this);

        let buffer_root: CellRoot<EmbedderCell<Wrapped<Self>>> = CellRoot::new(*this);
        client.map_buffer_async(
            this.device.id(),
            this.device.queue_id(),
            this.buffer_id,
            this.size,
            mode,
            offset,
            map_size,
            Box::new(move |status, err_msg| {
                let buf = buffer_root.cell();
                let realm = buf.device.realm();
                settle_in_webgpu_realm(realm, |vm| {
                    GPUBuffer::complete_pending_map(&buf, vm, generation, status, &err_msg);
                });
            }),
        );

        Ok(promise.load(cx))
    }

    fn complete_pending_map(
        this: &Ref<Self>,
        vm: &Vm,
        expected_generation: u64,
        status: MapAsyncStatus,
        err_msg: &str,
    ) {
        let pending_info = {
            let current = this.state.borrow();
            match &*current {
                ClientBufferState::Pending {
                    promise,
                    map_generation,
                    mode,
                    offset,
                    size,
                } if *map_generation == expected_generation => Some((*promise, *mode, *offset, *size)),
                _ => None,
            }
        };
        let Some((promise, mode, offset, size)) = pending_info else {
            return;
        };

        match status {
            MapAsyncStatus::Success => {
                let shadow = if mode == map_mode::WRITE {
                    let len = usize::try_from(size).unwrap_or(0);
                    vec![0u8; len]
                } else {
                    Vec::new()
                };
                *this.state.borrow_mut(vm) = ClientBufferState::Mapped {
                    mode,
                    offset,
                    size,
                    mapped_at_creation: false,
                    local_write_shadow: shadow,
                    views: Vec::new(),
                };
                promise.resolve(vm, ());
            }
            MapAsyncStatus::Aborted | MapAsyncStatus::DeviceLost => {
                *this.state.borrow_mut(vm) = ClientBufferState::Unmapped;
                this.device.unregister_active_mapped_buffer(vm, *this);
                promise.reject_with_exception(
                    vm,
                    Exception::Dom(
                        "AbortError",
                        Utf16String::from_utf8(if err_msg.is_empty() {
                            "GPUBuffer.mapAsync() aborted"
                        } else {
                            err_msg
                        }),
                    ),
                );
            }
            MapAsyncStatus::ValidationError => {
                *this.state.borrow_mut(vm) = ClientBufferState::Unmapped;
                this.device.unregister_active_mapped_buffer(vm, *this);
                promise.reject_with_exception(
                    vm,
                    Exception::Dom(
                        "OperationError",
                        Utf16String::from_utf8(if err_msg.is_empty() {
                            "GPUBuffer.mapAsync() failed"
                        } else {
                            err_msg
                        }),
                    ),
                );
            }
        }
    }

    pub(crate) fn get_mapped_range(
        &self,
        cx: &BrandedCallContext<'_>,
        offset: u64,
        opt_size: Option<u64>,
    ) -> WebIdlResult<Gc<ArrayBuffer>> {
        let vm = cx.vm();
        let (mode, map_offset, map_size, mapped_at_creation) = {
            let state = self.state.borrow();
            let ClientBufferState::Mapped {
                mode,
                offset: map_offset,
                size: map_size,
                mapped_at_creation,
                views,
                ..
            } = &*state
            else {
                return Err(Exception::Dom(
                    "OperationError",
                    Utf16String::from_ascii(b"GPUBuffer.getMappedRange() requires the buffer to be in 'mapped' state"),
                ));
            };

            let map_end = map_offset.saturating_add(*map_size);
            let range_size = match opt_size {
                Some(s) => s,
                None => self.size.checked_sub(offset).ok_or_else(|| {
                    Exception::Dom(
                        "OperationError",
                        Utf16String::from_ascii(b"GPUBuffer.getMappedRange() offset exceeds buffer size"),
                    )
                })?,
            };
            let range_end = offset.checked_add(range_size).ok_or_else(|| {
                Exception::Dom(
                    "OperationError",
                    Utf16String::from_ascii(b"GPUBuffer.getMappedRange() range overflows u64"),
                )
            })?;

            if !offset.is_multiple_of(8) || !range_size.is_multiple_of(4) || offset < *map_offset || range_end > map_end
            {
                return Err(Exception::Dom(
                    "OperationError",
                    Utf16String::from_ascii(
                        b"GPUBuffer.getMappedRange() violates alignment (offset % 8, size % 4) or mapped bounds",
                    ),
                ));
            }

            // Disallow overlapping active mapped subranges per W3C WebGPU §6.2.2.
            for existing in views {
                let ex_start = existing.offset;
                let ex_end = existing.offset.saturating_add(existing.size);
                if offset < ex_end && range_end > ex_start {
                    return Err(Exception::Dom(
                        "OperationError",
                        Utf16String::from_ascii(b"GPUBuffer.getMappedRange() overlaps an already-active mapped range"),
                    ));
                }
            }

            (*mode, *map_offset, range_size, *mapped_at_creation)
        };
        let _ = (map_offset, mode);

        let range_len = usize::try_from(map_size)
            .map_err(|_| Exception::range_error("GPUBuffer.getMappedRange() size exceeds host usize"))?;

        let data_block = create_byte_data_block(vm, range_len, None)?;
        if !mapped_at_creation && range_len > 0 {
            // SAFETY: `data_block` was freshly allocated with `range_len` zeroed bytes and has no JS views yet.
            let dst = unsafe { ak::slice_from_raw_parts_mut(data_block.data_at(0), range_len) };
            if let Some(client) = self.device.live_client() {
                let _ = client.read_mapped_range(self.buffer_id, offset, dst);
            }
        }

        let ab = ArrayBuffer::create_from_data_block(vm, cx.realm(), data_block);
        ab.set_detach_key(webgpu_detach_key(vm));

        if let ClientBufferState::Mapped { views, .. } = &mut *self.state.borrow_mut(vm) {
            views.push(MappedView {
                offset,
                size: map_size,
                buffer: StoredValue::from(Value::from_object(ab.upcast::<Object>())),
            });
        }

        Ok(ab)
    }

    pub(crate) fn unmap(this: &Ref<Self>, cx: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        this.unmap_internal(cx.vm(), true);
        this.device.unregister_active_mapped_buffer(cx.vm(), *this);
        Ok(())
    }

    pub(crate) fn destroy(this: &Ref<Self>, cx: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        let vm = cx.vm();
        this.unmap_internal(vm, false);
        this.device.unregister_active_mapped_buffer(vm, *this);
        if !this.destroyed.replace(true)
            && let Some(client) = this.device.live_client()
        {
            client.destroy_buffer(this.buffer_id);
        }
        Ok(())
    }

    pub(crate) fn detach_on_device_destroy(&self, vm: &Vm) {
        self.unmap_internal(vm, false);
        self.destroyed.set(true);
    }

    fn unmap_internal(&self, vm: &Vm, flush_writes: bool) {
        let prev = {
            let mut guard = self.state.borrow_mut(vm);
            if matches!(&*guard, ClientBufferState::Unmapped) {
                return;
            }
            core::mem::replace(&mut *guard, ClientBufferState::Unmapped)
        };
        self.map_generation.set(self.map_generation.get().wrapping_add(1));

        match prev {
            ClientBufferState::Unmapped => {}
            ClientBufferState::Pending { promise, .. } => {
                if let Some(client) = self.device.live_client() {
                    client.unmap_buffer(self.device.queue_id(), self.buffer_id, None);
                }
                promise.reject_with_exception(
                    vm,
                    Exception::Dom(
                        "AbortError",
                        Utf16String::from_ascii(b"GPUBuffer was unmapped or destroyed while mapAsync() was pending"),
                    ),
                );
            }
            ClientBufferState::Mapped {
                mode,
                offset: map_offset,
                mapped_at_creation,
                mut local_write_shadow,
                views,
                ..
            } => {
                let should_flush = flush_writes && (mode == map_mode::WRITE || mapped_at_creation);
                let detach_key = webgpu_detach_key(vm);

                for view in views {
                    let raw_val = view.buffer.raw();
                    if raw_val.is_object()
                        && let Some(ab) = raw_val.as_object().downcast::<ArrayBuffer>()
                    {
                        if should_flush && !ab.is_detached() {
                            let rel_start = usize::try_from(view.offset.saturating_sub(map_offset)).unwrap_or(0);
                            let len = usize::try_from(view.size).unwrap_or(0);
                            let rel_end = rel_start.saturating_add(len);
                            if rel_end <= local_write_shadow.len() && len <= ab.byte_length() {
                                // SAFETY: Copying bytes into `local_write_shadow` neither runs script nor allocates a cell.
                                unsafe {
                                    with_bytes_of_buffer(&ab, 0..len, |src| {
                                        local_write_shadow[rel_start..rel_end].copy_from_slice(src);
                                    });
                                }
                            }
                        }
                        if !ab.is_detached() {
                            detach_array_buffer(vm, ab, Some(detach_key)).must();
                        }
                    }
                }

                if flush_writes && let Some(client) = self.device.live_client() {
                    let payload = if should_flush {
                        Some((map_offset, local_write_shadow.as_slice()))
                    } else {
                        None
                    };
                    client.unmap_buffer(self.device.queue_id(), self.buffer_id, payload);
                }
            }
        }
    }
}
