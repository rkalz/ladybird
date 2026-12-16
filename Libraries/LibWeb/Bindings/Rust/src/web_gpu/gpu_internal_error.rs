/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUInternalError, https://www.w3.org/TR/webgpu/#gpuinternalerror

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Inherits, Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::gpu_error::GPUError;

#[derive(Trace)]
pub(crate) struct GPUInternalError {
    parent: GPUError,
}

impl Wrappable for GPUInternalError {}

impl Inherits<GPUError> for GPUInternalError {
    fn parent(&self) -> &GPUError {
        &self.parent
    }
}

impl GPUInternalError {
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
