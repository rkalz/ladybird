/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUDeviceLostInfo, https://www.w3.org/TR/webgpu/#gpudevicelostinfo

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::DeviceLostReason;

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUDeviceLostReason {
    Unknown,
    Destroyed,
}

impl From<DeviceLostReason> for GPUDeviceLostReason {
    fn from(reason: DeviceLostReason) -> Self {
        match reason {
            DeviceLostReason::Unknown => Self::Unknown,
            DeviceLostReason::Destroyed => Self::Destroyed,
        }
    }
}

#[derive(Trace)]
pub(crate) struct GPUDeviceLostInfo {
    #[gc(untraced)]
    reason: GPUDeviceLostReason,
    #[gc(untraced)]
    message: Utf16String,
}

impl Wrappable for GPUDeviceLostInfo {}

impl GPUDeviceLostInfo {
    pub(crate) fn create(vm: &Vm, reason: GPUDeviceLostReason, message: Utf16String) -> Ref<Self> {
        allocate(vm, |_| Self { reason, message })
    }

    pub(crate) fn reason(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<GPUDeviceLostReason> {
        Ok(self.reason)
    }

    pub(crate) fn message(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Utf16String> {
        Ok(self.message.clone())
    }
}
