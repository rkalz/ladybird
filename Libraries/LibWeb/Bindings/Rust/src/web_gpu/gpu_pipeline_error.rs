/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUPipelineError, https://www.w3.org/TR/webgpu/#gpupipelineerror

use core::ffi::c_void;
use core::ptr::NonNull;

use ak::Utf16String;
use libjs_rust::api::{Gc, Realm, Vm, wrappable_of};

use crate::bindings::conversions::CppInterface;
use crate::bindings::dom_node::wrap_wrappable;
use crate::bindings::interface::ConstructedCppCell;
use crate::bindings::world::{BrandedCallContext, StoredValue, with_call_context};
use crate::bindings::{Exception, WebIdlResult};

unsafe extern "C" {
    fn web_gpu_pipeline_error_create_for_constructor(message: *const Utf16String, reason: u8) -> *mut c_void;
    fn web_gpu_pipeline_error_reason(error: *const c_void) -> u8;
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum GPUPipelineErrorReason {
    Validation = 0,
    Internal = 1,
}

pub(crate) struct GPUPipelineErrorInit {
    pub(crate) reason: GPUPipelineErrorReason,
}

pub(crate) fn construct(
    _: &BrandedCallContext<'_>,
    message: Utf16String,
    options: Option<GPUPipelineErrorInit>,
) -> WebIdlResult<ConstructedCppCell> {
    let Some(options) = options else {
        return Err(Exception::type_error(
            "GPUPipelineError constructor requires a GPUPipelineErrorInit dictionary",
        ));
    };
    // SAFETY: `message` outlives the C++ constructor call, which copies it into a new GC-allocated GPUPipelineError.
    let ptr = unsafe { web_gpu_pipeline_error_create_for_constructor(&raw const message, options.reason as u8) };
    Ok(ConstructedCppCell(
        NonNull::new(ptr).expect("LibWeb creates GPUPipelineError"),
    ))
}

pub(crate) fn reason(this: &CppInterface, _: &BrandedCallContext<'_>) -> WebIdlResult<GPUPipelineErrorReason> {
    let wrappable = wrappable_of(&this.wrapper()).expect("a GPUPipelineError wrapper holds a GPUPipelineError");
    // SAFETY: `wrappable` is a live `Web::WebGPU::GPUPipelineError`.
    let raw = unsafe { web_gpu_pipeline_error_reason(wrappable.as_ptr()) };
    Ok(match raw {
        1 => GPUPipelineErrorReason::Internal,
        _ => GPUPipelineErrorReason::Validation,
    })
}

/// Create a wrapped `GPUPipelineError` instance in `realm` suitable for rejecting `createComputePipelineAsync()`.
pub(crate) fn create_pipeline_error_stored(
    vm: &Vm,
    realm: Gc<Realm>,
    message: &str,
    reason: GPUPipelineErrorReason,
) -> StoredValue {
    let utf16_msg = Utf16String::from_utf8(message);
    // SAFETY: `utf16_msg` outlives the C++ constructor call.
    let ptr = unsafe { web_gpu_pipeline_error_create_for_constructor(&raw const utf16_msg, reason as u8) };
    let non_null = NonNull::new(ptr).expect("LibWeb creates GPUPipelineError");
    // SAFETY: `non_null` is a live `Web::WebGPU::GPUPipelineError`.
    let obj = unsafe { with_call_context(vm, realm, |cx| wrap_wrappable(cx, non_null)) };
    StoredValue::from(libjs_rust::api::Value::from_object(obj))
}
