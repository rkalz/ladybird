/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUOutOfMemoryError, https://www.w3.org/TR/webgpu/#gpuoutofmemoryerror

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Inherits, Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::gpu_error::GPUError;

#[derive(Trace)]
pub(crate) struct GPUOutOfMemoryError {
    parent: GPUError,
}

impl Wrappable for GPUOutOfMemoryError {}

impl Inherits<GPUError> for GPUOutOfMemoryError {
    fn parent(&self) -> &GPUError {
        &self.parent
    }
}

impl GPUOutOfMemoryError {
    pub(crate) fn create(vm: &Vm, message: Utf16String) -> Ref<Self> {
        allocate(vm, |_| Self {
            parent: GPUError::new(message),
        })
    }

    pub(crate) fn construct(cx: &BrandedCallContext<'_>, message: Utf16String) -> WebIdlResult<Ref<Self>> {
        Ok(Self::create(cx.vm(), message))
    }

    pub(crate) fn base(&self) -> &GPUError {
        &self.parent
    }
}
