/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUExternalTexture, https://www.w3.org/TR/webgpu/#gpuexternaltexture

use libjs_rust::api::{Trace, Vm};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::{CppInterface, UsvString};
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::html::predefined_color_space::PredefinedColorSpace;
use crate::web_gpu::LabelSlot;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;

pub(crate) struct GPUExternalTextureDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) source: CppInterface,
    pub(crate) color_space: PredefinedColorSpace,
}

#[derive(Trace)]
pub(crate) struct GPUExternalTexture {
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPUExternalTexture {}

impl GPUExternalTexture {
    pub(crate) fn create(vm: &Vm, _device: Ref<GPUDevice>, label: &UsvString) -> Ref<Self> {
        allocate(vm, |_| Self {
            label: LabelSlot::new(label),
        })
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }
}
