/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUTextureView, https://www.w3.org/TR/webgpu/#gputextureview

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{ResourceKind, TextureAspect, TextureViewId};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard};
use crate::web_gpu::gpu::GPUTextureFormat;
use crate::web_gpu::gpu_bind_group_layout::GPUTextureViewDimension;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_texture::GPUTexture;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUTextureAspect {
    All,
    StencilOnly,
    DepthOnly,
}

impl From<GPUTextureAspect> for TextureAspect {
    fn from(a: GPUTextureAspect) -> Self {
        match a {
            GPUTextureAspect::All => Self::All,
            GPUTextureAspect::StencilOnly => Self::StencilOnly,
            GPUTextureAspect::DepthOnly => Self::DepthOnly,
        }
    }
}

pub(crate) struct GPUTextureViewDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) format: Option<GPUTextureFormat>,
    pub(crate) dimension: Option<GPUTextureViewDimension>,
    pub(crate) usage: u32,
    pub(crate) aspect: GPUTextureAspect,
    pub(crate) base_mip_level: u32,
    pub(crate) mip_level_count: Option<u32>,
    pub(crate) base_array_layer: u32,
    pub(crate) array_layer_count: Option<u32>,
    pub(crate) swizzle: Utf16String,
}

#[derive(Trace)]
pub(crate) struct GPUTextureView {
    device: Ref<GPUDevice>,
    texture: Ref<GPUTexture>,
    #[gc(untraced)]
    view_id: TextureViewId,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUTextureView {}

impl GPUTextureView {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        texture: Ref<GPUTexture>,
        view_id: TextureViewId,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if view_id.is_valid() { view_id.0 } else { 0 };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            texture,
            view_id,
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::TextureView, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> TextureViewId {
        self.view_id
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }
}
