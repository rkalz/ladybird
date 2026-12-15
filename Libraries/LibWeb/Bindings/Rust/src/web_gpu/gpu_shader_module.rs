/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUShaderModule, https://www.w3.org/TR/webgpu/#gpushadermodule

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{ResourceKind, ShaderModuleId};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::{self, BrandedCallContext, StoredPromise};
use crate::web_gpu::gpu_compilation_info::GPUCompilationInfo;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_pipeline_layout::GPUPipelineLayoutOrAutoLayoutMode;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard, RootedPromise};

#[derive(Clone, Trace)]
pub(crate) struct GPUShaderModuleCompilationHint {
    pub(crate) entry_point: UsvString,
    pub(crate) layout: Option<GPUPipelineLayoutOrAutoLayoutMode>,
}

pub(crate) struct GPUShaderModuleDescriptor<'a> {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) code: UsvString,
    pub(crate) compilation_hints: libjs_rust::api::MarkedVec<'a, GPUShaderModuleCompilationHint>,
}

#[derive(Trace)]
pub(crate) struct GPUShaderModule {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    shader_module_id: ShaderModuleId,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUShaderModule {}

impl GPUShaderModule {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        shader_module_id: ShaderModuleId,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if shader_module_id.is_valid() {
            shader_module_id.0
        } else {
            0
        };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            shader_module_id,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::ShaderModule, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> ShaderModuleId {
        self.shader_module_id
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }

    pub(crate) fn get_compilation_info<'w>(&self, cx: &mut BrandedCallContext<'w>) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let promise = StoredPromise::create(vm, cx.realm());
        let Some(client) = self.device.live_client() else {
            let empty_info = GPUCompilationInfo::create_from_records(vm, &[]);
            promise.resolve(vm, empty_info);
            return Ok(promise.load(cx));
        };

        let rooted_promise = RootedPromise::new(vm, promise);
        client.get_compilation_info(
            self.shader_module_id,
            Box::new(move |records| {
                rooted_promise.settle(|vm, promise| {
                    let info = GPUCompilationInfo::create_from_records(vm, &records);
                    promise.resolve(vm, info);
                });
            }),
        );
        Ok(promise.load(cx))
    }
}
