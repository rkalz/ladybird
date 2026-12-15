/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUBindGroup, https://www.w3.org/TR/webgpu/#gpubindgroup

use libjs_rust::api::{MarkedVec, Trace, Vm};
use libwebgpu_wire::{BindGroupId, ResourceKind};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard};
use crate::web_gpu::gpu_bind_group_layout::GPUBindGroupLayout;
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_external_texture::GPUExternalTexture;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_sampler::GPUSampler;
use crate::web_gpu::gpu_texture::GPUTexture;
use crate::web_gpu::gpu_texture_view::GPUTextureView;

#[derive(Clone, Trace)]
pub(crate) struct GPUBufferBinding {
    pub(crate) buffer: Ref<GPUBuffer>,
    pub(crate) offset: u64,
    pub(crate) size: Option<u64>,
}

#[derive(Clone, Trace)]
pub(crate) enum GPUBindingResource {
    GPUSampler(Ref<GPUSampler>),
    GPUTexture(Ref<GPUTexture>),
    GPUTextureView(Ref<GPUTextureView>),
    GPUBuffer(Ref<GPUBuffer>),
    GPUBufferBinding(GPUBufferBinding),
    GPUExternalTexture(Ref<GPUExternalTexture>),
}

#[derive(Clone, Trace)]
pub(crate) struct GPUBindGroupEntry {
    pub(crate) binding: u32,
    pub(crate) resource: GPUBindingResource,
}

pub(crate) struct GPUBindGroupDescriptor<'a> {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) entries: MarkedVec<'a, GPUBindGroupEntry>,
    pub(crate) layout: Ref<GPUBindGroupLayout>,
}

#[derive(Trace)]
pub(crate) struct GPUBindGroup {
    device: Ref<GPUDevice>,
    referenced_resources: Vec<GPUBindingResource>,
    #[gc(untraced)]
    bind_group_id: BindGroupId,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUBindGroup {}

impl GPUBindGroup {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        bind_group_id: BindGroupId,
        referenced_resources: Vec<GPUBindingResource>,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if invalid || !bind_group_id.is_valid() {
            0
        } else {
            bind_group_id.0
        };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            referenced_resources,
            bind_group_id,
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::BindGroup, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> BindGroupId {
        self.bind_group_id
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
