/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUAdapterInfo, https://www.w3.org/TR/webgpu/#gpuadapterinfo

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::AdapterSummary;

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;

#[derive(Trace)]
pub(crate) struct GPUAdapterInfo {
    #[gc(untraced)]
    vendor: Utf16String,
    #[gc(untraced)]
    architecture: Utf16String,
    #[gc(untraced)]
    device: Utf16String,
    #[gc(untraced)]
    description: Utf16String,
    #[gc(untraced)]
    subgroup_min_size: u32,
    #[gc(untraced)]
    subgroup_max_size: u32,
    #[gc(untraced)]
    is_fallback_adapter: bool,
}

impl Wrappable for GPUAdapterInfo {}

impl GPUAdapterInfo {
    pub(crate) fn create_from_summary(vm: &Vm, summary: &AdapterSummary) -> Ref<Self> {
        allocate(vm, |_| Self {
            vendor: Utf16String::from_utf8(&summary.vendor),
            architecture: Utf16String::from_utf8(&summary.architecture),
            device: Utf16String::from_utf8(&summary.device),
            description: Utf16String::from_utf8(&summary.description),
            subgroup_min_size: summary.subgroup_min_size,
            subgroup_max_size: summary.subgroup_max_size,
            is_fallback_adapter: summary.is_fallback_adapter,
        })
    }

    pub(crate) fn clone_for_device(&self, vm: &Vm) -> Ref<Self> {
        allocate(vm, |_| Self {
            vendor: self.vendor.clone(),
            architecture: self.architecture.clone(),
            device: self.device.clone(),
            description: self.description.clone(),
            subgroup_min_size: self.subgroup_min_size,
            subgroup_max_size: self.subgroup_max_size,
            is_fallback_adapter: self.is_fallback_adapter,
        })
    }

    pub(crate) fn is_fallback(&self) -> bool {
        self.is_fallback_adapter
    }

    pub(crate) fn vendor(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Utf16String> {
        Ok(self.vendor.clone())
    }

    pub(crate) fn architecture(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Utf16String> {
        Ok(self.architecture.clone())
    }

    pub(crate) fn device(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Utf16String> {
        Ok(self.device.clone())
    }

    pub(crate) fn description(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Utf16String> {
        Ok(self.description.clone())
    }

    pub(crate) fn subgroup_min_size(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.subgroup_min_size)
    }

    pub(crate) fn subgroup_max_size(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.subgroup_max_size)
    }

    pub(crate) fn is_fallback_adapter(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<bool> {
        Ok(self.is_fallback_adapter)
    }
}
