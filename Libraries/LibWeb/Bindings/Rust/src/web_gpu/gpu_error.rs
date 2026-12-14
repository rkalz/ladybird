/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUError, https://www.w3.org/TR/webgpu/#gpuerror

use core::ops::Deref;

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{ErrorFilter, GpuErrorKind, GpuErrorPayload};

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Ref, Wrappable};
use crate::bindings::world::{self, BrandedCallContext, ToWorldValue};
use crate::web_gpu::gpu_internal_error::GPUInternalError;
use crate::web_gpu::gpu_out_of_memory_error::GPUOutOfMemoryError;
use crate::web_gpu::gpu_validation_error::GPUValidationError;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUErrorFilter {
    Validation,
    OutOfMemory,
    Internal,
}

impl From<GPUErrorFilter> for ErrorFilter {
    fn from(value: GPUErrorFilter) -> Self {
        match value {
            GPUErrorFilter::Validation => Self::Validation,
            GPUErrorFilter::OutOfMemory => Self::OutOfMemory,
            GPUErrorFilter::Internal => Self::Internal,
        }
    }
}

#[derive(Trace)]
pub(crate) struct GPUError {
    #[gc(untraced)]
    message: Utf16String,
}

impl Wrappable for GPUError {}

impl GPUError {
    pub(crate) fn new(message: Utf16String) -> Self {
        Self { message }
    }

    pub(crate) fn message(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Utf16String> {
        Ok(self.message.clone())
    }
}

/// Polymorphic union of `GPUError` and its three W3C WebGPU concrete subclasses (`GPUValidationError`,
/// `GPUOutOfMemoryError`, `GPUInternalError`).
#[derive(Clone, Copy, Trace)]
#[allow(clippy::enum_variant_names)]
pub(crate) enum AnyGPUError {
    GPUError(Ref<GPUError>),
    GPUValidationError(Ref<GPUValidationError>),
    GPUOutOfMemoryError(Ref<GPUOutOfMemoryError>),
    GPUInternalError(Ref<GPUInternalError>),
}

impl Deref for AnyGPUError {
    type Target = GPUError;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::GPUError(e) => e,
            Self::GPUValidationError(e) => e.base(),
            Self::GPUOutOfMemoryError(e) => e.base(),
            Self::GPUInternalError(e) => e.base(),
        }
    }
}

impl ToWorldValue for AnyGPUError {
    fn to_world_value<'w>(self, cx: &BrandedCallContext<'w>) -> world::Value<'w> {
        match self {
            Self::GPUError(e) => e.to_world_value(cx),
            Self::GPUValidationError(e) => e.to_world_value(cx),
            Self::GPUOutOfMemoryError(e) => e.to_world_value(cx),
            Self::GPUInternalError(e) => e.to_world_value(cx),
        }
    }
}

impl AnyGPUError {
    pub(crate) fn from_payload(vm: &Vm, payload: &GpuErrorPayload) -> Self {
        let message = Utf16String::from_utf8(&payload.message);
        match payload.kind {
            GpuErrorKind::Validation => Self::GPUValidationError(GPUValidationError::create(vm, message)),
            GpuErrorKind::OutOfMemory => Self::GPUOutOfMemoryError(GPUOutOfMemoryError::create(vm, message)),
            GpuErrorKind::Internal => Self::GPUInternalError(GPUInternalError::create(vm, message)),
        }
    }
}
