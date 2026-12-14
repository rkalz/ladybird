/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Panic-guarded C/C++ FFI surface for `libwebgpu_rust`.
//!
//! Every `extern "C"` entry point catches Rust panics at the language boundary and exposes only
//! opaque `u64` IDs and an opaque `WebGpuRuntimeFfi` pointer so no `wgpu` types ever cross FFI.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use libwebgpu_wire::{
    AdapterId, BufferId, ClientId, DeviceId, ErrorFilter, MemoryQuotaConfig, MemoryQuotaSnapshot, PowerPreference,
    QueueId, ShaderModuleId, decode_submit_batch,
};

use crate::runtime::{RuntimeEvent, WebGpuRuntime};

/// Opaque FFI handle wrapping `WebGpuRuntime`.
pub struct WebGpuRuntimeFfi {
    pub(crate) runtime: WebGpuRuntime,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FfiEventRecord {
    /// 0 = UncapturedError, 1 = DeviceLost, 2 = MapAsyncComplete, 3 = SubmittedWorkDone
    pub event_kind: u8,
    pub status_or_kind: u8,
    pub client_id: u64,
    pub target_id: u64,
    pub request_id: u64,
}

pub type FfiEventCallback = Option<
    unsafe extern "C" fn(user_data: *mut c_void, record: FfiEventRecord, message_ptr: *const u8, message_len: usize),
>;

struct SendUserData(*mut c_void);
// SAFETY: C++ callers synchronizing an `FfiEventCallback` across threads guarantee `user_data` thread safety.
unsafe impl Send for SendUserData {}
// SAFETY: As above.
unsafe impl Sync for SendUserData {}

impl SendUserData {
    fn ptr(&self) -> *mut c_void {
        self.0
    }
}

pub(crate) fn catch_panic_or<F: FnOnce() -> R, R>(context: &'static str, fallback: R, f: F) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(value) => value,
        Err(payload) => {
            if let Some(msg) = payload.downcast_ref::<&str>() {
                ak::warnln!("Rust panic caught at WebGPU FFI boundary ({context}): {msg}");
            } else if let Some(msg) = payload.downcast_ref::<String>() {
                ak::warnln!("Rust panic caught at WebGPU FFI boundary ({context}): {msg}");
            } else {
                ak::warnln!("Rust panic caught at WebGPU FFI boundary ({context})");
            }
            fallback
        }
    }
}

unsafe fn str_from_raw<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if len == 0 {
        return Some("");
    }
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `[ptr, ptr + len)` is valid for the duration of the FFI call.
    let bytes = unsafe { ak::slice_from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).ok()
}

#[unsafe(no_mangle)]
pub extern "C" fn webgpu_ffi_runtime_create(
    callback: FfiEventCallback,
    user_data: *mut c_void,
) -> *mut WebGpuRuntimeFfi {
    catch_panic_or("webgpu_ffi_runtime_create", std::ptr::null_mut(), || {
        let wrapped_ud = SendUserData(user_data);
        let sink = Arc::new(move |ev: RuntimeEvent| {
            let Some(cb) = callback else {
                return;
            };
            let ud = wrapped_ud.ptr();
            match ev {
                RuntimeEvent::UncapturedError {
                    client_id,
                    device_id,
                    error,
                } => {
                    let rec = FfiEventRecord {
                        event_kind: 0,
                        status_or_kind: error.kind as u8,
                        client_id: client_id.0,
                        target_id: device_id.0,
                        request_id: 0,
                    };
                    // SAFETY: Callback and `ud` are valid for the lifetime of the runtime.
                    unsafe { cb(ud, rec, error.message.as_ptr(), error.message.len()) };
                }
                RuntimeEvent::DeviceLost {
                    client_id,
                    device_id,
                    reason,
                    message,
                } => {
                    let rec = FfiEventRecord {
                        event_kind: 1,
                        status_or_kind: reason as u8,
                        client_id: client_id.0,
                        target_id: device_id.0,
                        request_id: 0,
                    };
                    // SAFETY: Callback and `ud` are valid for the lifetime of the runtime.
                    unsafe { cb(ud, rec, message.as_ptr(), message.len()) };
                }
                RuntimeEvent::MapAsyncComplete {
                    client_id,
                    request_id,
                    buffer_id,
                    status,
                    error_message,
                } => {
                    let rec = FfiEventRecord {
                        event_kind: 2,
                        status_or_kind: status as u8,
                        client_id: client_id.0,
                        target_id: buffer_id.0,
                        request_id,
                    };
                    // SAFETY: Callback and `ud` are valid for the lifetime of the runtime.
                    unsafe { cb(ud, rec, error_message.as_ptr(), error_message.len()) };
                }
                RuntimeEvent::SubmittedWorkDone { client_id, request_id } => {
                    let rec = FfiEventRecord {
                        event_kind: 3,
                        status_or_kind: 0,
                        client_id: client_id.0,
                        target_id: 0,
                        request_id,
                    };
                    // SAFETY: Callback and `ud` are valid for the lifetime of the runtime.
                    unsafe { cb(ud, rec, std::ptr::null(), 0) };
                }
            }
        });
        Box::into_raw(Box::new(WebGpuRuntimeFfi {
            runtime: WebGpuRuntime::new(sink),
        }))
    })
}

/// # Safety
/// `handle` must be null or a valid pointer returned by `webgpu_ffi_runtime_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_runtime_destroy(handle: *mut WebGpuRuntimeFfi) {
    catch_panic_or("webgpu_ffi_runtime_destroy", (), || {
        if !handle.is_null() {
            // SAFETY: Caller transfers ownership back to Rust.
            drop(unsafe { Box::from_raw(handle) });
        }
    });
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_remove_client(handle: *mut WebGpuRuntimeFfi, client_id: u64) {
    catch_panic_or("webgpu_ffi_remove_client", (), || {
        if handle.is_null() {
            return;
        }
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        rt.remove_client(ClientId(client_id));
    });
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_set_client_quota(
    handle: *mut WebGpuRuntimeFfi,
    client_id: u64,
    max_device_bytes: u64,
    max_client_gpu_bytes: u64,
    max_client_slab_bytes: u64,
    max_in_flight_ops: u32,
) {
    catch_panic_or("webgpu_ffi_set_client_quota", (), || {
        if handle.is_null() {
            return;
        }
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        rt.set_client_quota_config(
            ClientId(client_id),
            MemoryQuotaConfig {
                max_device_bytes,
                max_client_gpu_bytes,
                max_client_slab_bytes,
                max_in_flight_ops,
            },
        );
    });
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`, and `out_snapshot` must be valid if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_get_quota_snapshot(
    handle: *mut WebGpuRuntimeFfi,
    client_id: u64,
    device_id: u64,
    out_snapshot: *mut MemoryQuotaSnapshot,
) -> bool {
    catch_panic_or("webgpu_ffi_get_quota_snapshot", false, || {
        if handle.is_null() || out_snapshot.is_null() {
            return false;
        }
        // SAFETY: Pointers validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        let snap = rt.quota_snapshot(ClientId(client_id), DeviceId(device_id));
        // SAFETY: `out_snapshot` is writable.
        unsafe { out_snapshot.write(snap) };
        true
    })
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`, and `out_features_mask` may be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_request_adapter(
    handle: *mut WebGpuRuntimeFfi,
    client_id: u64,
    adapter_id: u64,
    power_preference: u8,
    force_fallback: bool,
    out_features_mask: *mut u32,
) -> bool {
    catch_panic_or("webgpu_ffi_request_adapter", false, || {
        if handle.is_null() {
            return false;
        }
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        let Some(summary) = rt.request_adapter(
            ClientId(client_id),
            AdapterId(adapter_id),
            PowerPreference::from_u8(power_preference),
            force_fallback,
        ) else {
            return false;
        };
        if !out_features_mask.is_null() {
            // SAFETY: `out_features_mask` is writable.
            unsafe { out_features_mask.write(summary.features_mask) };
        }
        true
    })
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`, and `[label_ptr, label_ptr + label_len)` valid UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_request_default_device(
    handle: *mut WebGpuRuntimeFfi,
    client_id: u64,
    adapter_id: u64,
    device_id: u64,
    queue_id: u64,
    label_ptr: *const u8,
    label_len: usize,
) -> bool {
    catch_panic_or("webgpu_ffi_request_default_device", false, || {
        if handle.is_null() {
            return false;
        }
        // SAFETY: Caller guarantees label slice validity.
        let Some(label) = (unsafe { str_from_raw(label_ptr, label_len) }) else {
            return false;
        };
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        rt.request_device(
            ClientId(client_id),
            AdapterId(adapter_id),
            DeviceId(device_id),
            QueueId(queue_id),
            label,
            &[],
            &[],
        )
        .is_ok()
    })
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_destroy_device(handle: *mut WebGpuRuntimeFfi, client_id: u64, device_id: u64) {
    catch_panic_or("webgpu_ffi_destroy_device", (), || {
        if handle.is_null() {
            return;
        }
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        rt.destroy_device(ClientId(client_id), DeviceId(device_id));
    });
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`, and `[label_ptr, label_ptr + label_len)` valid UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_create_buffer(
    handle: *mut WebGpuRuntimeFfi,
    client_id: u64,
    device_id: u64,
    buffer_id: u64,
    label_ptr: *const u8,
    label_len: usize,
    size: u64,
    usage: u32,
    mapped_at_creation: bool,
) {
    catch_panic_or("webgpu_ffi_create_buffer", (), || {
        if handle.is_null() {
            return;
        }
        // SAFETY: Caller guarantees label slice validity.
        let label = unsafe { str_from_raw(label_ptr, label_len) }.unwrap_or("");
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        rt.create_buffer(
            ClientId(client_id),
            DeviceId(device_id),
            BufferId(buffer_id),
            label,
            size,
            usage,
            mapped_at_creation,
        );
    });
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_destroy_buffer(handle: *mut WebGpuRuntimeFfi, client_id: u64, buffer_id: u64) {
    catch_panic_or("webgpu_ffi_destroy_buffer", (), || {
        if handle.is_null() {
            return;
        }
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        rt.destroy_buffer(ClientId(client_id), BufferId(buffer_id));
    });
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`, and string slices valid UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_create_shader_module(
    handle: *mut WebGpuRuntimeFfi,
    client_id: u64,
    device_id: u64,
    shader_module_id: u64,
    label_ptr: *const u8,
    label_len: usize,
    wgsl_ptr: *const u8,
    wgsl_len: usize,
) -> bool {
    catch_panic_or("webgpu_ffi_create_shader_module", false, || {
        if handle.is_null() {
            return false;
        }
        // SAFETY: Caller guarantees slices are valid.
        let label = unsafe { str_from_raw(label_ptr, label_len) }.unwrap_or("");
        // SAFETY: Caller guarantees slices are valid.
        let Some(code) = (unsafe { str_from_raw(wgsl_ptr, wgsl_len) }) else {
            return false;
        };
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        let msgs = rt.create_shader_module(
            ClientId(client_id),
            DeviceId(device_id),
            ShaderModuleId(shader_module_id),
            label,
            code,
        );
        msgs.is_empty()
    })
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_push_error_scope(
    handle: *mut WebGpuRuntimeFfi,
    client_id: u64,
    device_id: u64,
    filter: u8,
) -> bool {
    catch_panic_or("webgpu_ffi_push_error_scope", false, || {
        if handle.is_null() {
            return false;
        }
        let Some(parsed) = ErrorFilter::from_u8(filter) else {
            return false;
        };
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        rt.push_error_scope(ClientId(client_id), DeviceId(device_id), parsed);
        true
    })
}

/// # Safety
/// `handle` must be a live `WebGpuRuntimeFfi`, and `[batch_ptr, batch_ptr + batch_len)` readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn webgpu_ffi_submit_batch(
    handle: *mut WebGpuRuntimeFfi,
    client_id: u64,
    queue_id: u64,
    batch_ptr: *const u8,
    batch_len: usize,
) -> bool {
    catch_panic_or("webgpu_ffi_submit_batch", false, || {
        if handle.is_null() || (batch_len > 0 && batch_ptr.is_null()) {
            return false;
        }
        // SAFETY: Validated pointer/length above.
        let slice = if batch_len == 0 {
            &[]
        } else {
            unsafe { ak::slice_from_raw_parts(batch_ptr, batch_len) }
        };
        let Ok(batch) = decode_submit_batch(slice) else {
            return false;
        };
        // SAFETY: Validated non-null above.
        let rt = unsafe { &(*handle).runtime };
        rt.submit_batch(ClientId(client_id), QueueId(queue_id), &batch);
        true
    })
}
