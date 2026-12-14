/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUAdapter, https://www.w3.org/TR/webgpu/#gpuadapter

use ak::Utf16String;
use libjs_rust::api::{CellRoot, EmbedderCell, GcWeak, Trace, Vm};
use libwebgpu_client::{DeviceRequestError, WebGpuClient};
use libwebgpu_wire::{AdapterId, AdapterSummary};

use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, Wrapped, allocate};
use crate::bindings::world::{self, BrandedCallContext, StoredPromise};
use crate::bindings::{Exception, WebIdlResult};
use crate::web_gpu::gpu_adapter_info::GPUAdapterInfo;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_supported_features::GPUSupportedFeatures;
use crate::web_gpu::gpu_supported_limits::GPUSupportedLimits;
use crate::web_gpu::{RootedPromise, settle_in_webgpu_realm};

pub(crate) struct GPUQueueDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
}

pub(crate) struct GPUDeviceDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) default_queue: GPUQueueDescriptor,
    pub(crate) required_features: Vec<Utf16String>,
    pub(crate) required_limits: Vec<(Utf16String, Option<u64>)>,
}

#[derive(Trace)]
pub(crate) struct GPUAdapter {
    #[gc(untraced)]
    adapter_id: AdapterId,
    #[gc(untraced)]
    client_generation: u64,
    features: Ref<GPUSupportedFeatures>,
    limits: Ref<GPUSupportedLimits>,
    info: Ref<GPUAdapterInfo>,
}

impl Wrappable for GPUAdapter {}

impl GPUAdapter {
    pub(crate) fn create(
        vm: &Vm,
        adapter_id: AdapterId,
        client_generation: u64,
        summary: &AdapterSummary,
    ) -> Ref<Self> {
        let features = GPUSupportedFeatures::create(vm, summary.features_mask);
        let limits = GPUSupportedLimits::create(vm, summary.limits);
        let info = GPUAdapterInfo::create_from_summary(vm, summary);
        allocate(vm, |_| Self {
            adapter_id,
            client_generation,
            features,
            limits,
            info,
        })
    }

    pub(crate) fn features(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Ref<GPUSupportedFeatures>> {
        Ok(self.features)
    }

    pub(crate) fn limits(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Ref<GPUSupportedLimits>> {
        Ok(self.limits)
    }

    pub(crate) fn info(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Ref<GPUAdapterInfo>> {
        Ok(self.info)
    }

    pub(crate) fn is_fallback_adapter(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<bool> {
        Ok(self.info.is_fallback())
    }

    pub(crate) fn request_device<'w>(
        &self,
        cx: &mut BrandedCallContext<'w>,
        descriptor: GPUDeviceDescriptor,
    ) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let realm = cx.realm();
        let promise = StoredPromise::create(vm, realm);

        let mut required_features = Vec::with_capacity(descriptor.required_features.len());
        for feat in &descriptor.required_features {
            required_features.push(UsvString::from_utf16_string(feat).to_utf8());
        }

        let mut required_limits = Vec::with_capacity(descriptor.required_limits.len());
        for (name, opt_val) in &descriptor.required_limits {
            if let Some(val) = *opt_val {
                required_limits.push((UsvString::from_utf16_string(name).to_utf8(), val));
            }
        }

        // If the GPU helper process disconnected since this adapter was obtained, fulfill with an already-lost
        // GPUDevice per W3C WebGPU §5.2.2 (unless features/limits would have failed negotiation).
        let Some(client) = WebGpuClient::try_current().filter(|c| c.generation() == self.client_generation) else {
            let lost_device = GPUDevice::create_already_lost(
                vm,
                realm,
                self.features.mask(),
                *self.limits.raw(),
                self.info.clone_for_device(vm),
                &descriptor.parent.label,
                &descriptor.default_queue.parent.label,
                "WebGPU adapter lost prior to requestDevice()",
            );
            promise.resolve(vm, lost_device);
            return Ok(promise.load(cx));
        };

        let pre_device = GPUDevice::create_pending(
            vm,
            realm,
            self.client_generation,
            self.features.mask(),
            *self.limits.raw(),
            self.info.clone_for_device(vm),
            &descriptor.parent.label,
            &descriptor.default_queue.parent.label,
        );

        let weak_err: GcWeak<EmbedderCell<Wrapped<GPUDevice>>> = GcWeak::new(vm.heap(), pre_device);
        let weak_lost: GcWeak<EmbedderCell<Wrapped<GPUDevice>>> = GcWeak::new(vm.heap(), pre_device);
        let device_root: CellRoot<EmbedderCell<Wrapped<GPUDevice>>> = CellRoot::new(pre_device);
        let rooted_promise = RootedPromise::new(vm, promise);

        let label_utf8 = descriptor.parent.label.to_utf8();
        client.request_device(
            self.adapter_id,
            &label_utf8,
            &required_features,
            &required_limits,
            Box::new(move |payload| {
                if let Some(dev) = weak_err.get() {
                    let dev_realm = dev.realm();
                    settle_in_webgpu_realm(dev_realm, |vm| {
                        dev.dispatch_uncaptured_error(vm, &payload);
                    });
                }
            }),
            Box::new(move |reason, msg| {
                if let Some(dev) = weak_lost.get() {
                    let dev_realm = dev.realm();
                    settle_in_webgpu_realm(dev_realm, |vm| {
                        dev.handle_device_lost(vm, reason, &msg);
                    });
                }
            }),
            Box::new(move |result| {
                let dev = device_root.cell();
                rooted_promise.settle(|vm, promise| match result {
                    Ok((device_id, queue_id, features_mask, negotiated_limits)) => {
                        dev.finalize_negotiation(vm, device_id, queue_id, features_mask, negotiated_limits);
                        promise.resolve(vm, dev);
                    }
                    Err(DeviceRequestError::TypeError(msg)) => {
                        promise.reject_with_exception(vm, Exception::TypeError(Utf16String::from_utf8(&msg)));
                    }
                    Err(DeviceRequestError::OperationError(msg)) => {
                        promise
                            .reject_with_exception(vm, Exception::Dom("OperationError", Utf16String::from_utf8(&msg)));
                    }
                });
            }),
        );

        Ok(promise.load(cx))
    }
}
