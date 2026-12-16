/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUDevice, https://www.w3.org/TR/webgpu/#gpudevice

use core::cell::{Cell, RefCell};
use core::ffi::c_void;
use core::ptr::NonNull;
use std::rc::Rc;

use ak::Utf16String;
use libjs_rust::api::{Gc, GcRefCell, Realm, Trace, Vm};
use libwebgpu_client::{PipelineAsyncError, WebGpuClient};
use libwebgpu_wire::{
    BindGroupEntryDesc, BindGroupId, BindGroupLayoutId, BindGroupResourceDesc, BufferId, ComputePipelineDesc,
    ComputePipelineId, DeviceId, DeviceLostReason, ErrorFilter, GpuErrorKind, GpuErrorPayload, PipelineLayoutChoice,
    PipelineLayoutId, QuerySetId, QueueId, RenderBundleEncoderDesc, RenderPipelineDesc, RenderPipelineId, SamplerDesc,
    SamplerId, TextureDesc, TextureFormat, TextureId, WebGpuLimits, buffer_usage, features,
};

use crate::bindings::conversions::UsvString;
use crate::bindings::event_target::{CppEventTarget, GetTheParent};
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::{self, BrandedCallContext, StoredPromise};
use crate::bindings::{Exception, WebIdlResult};
use crate::web_gpu::gpu_adapter_info::GPUAdapterInfo;
use crate::web_gpu::gpu_bind_group::{GPUBindGroup, GPUBindGroupDescriptor, GPUBindingResource};
use crate::web_gpu::gpu_bind_group_layout::{GPUBindGroupLayout, GPUBindGroupLayoutDescriptor, convert_layout_entries};
use crate::web_gpu::gpu_buffer::{GPUBuffer, GPUBufferDescriptor};
use crate::web_gpu::gpu_command_encoder::{GPUCommandEncoder, GPUCommandEncoderDescriptor};
use crate::web_gpu::gpu_compute_pipeline::{GPUComputePipeline, GPUComputePipelineDescriptor};
use crate::web_gpu::gpu_device_lost_info::GPUDeviceLostInfo;
use crate::web_gpu::gpu_error::{AnyGPUError, GPUErrorFilter};
use crate::web_gpu::gpu_external_texture::{GPUExternalTexture, GPUExternalTextureDescriptor};
use crate::web_gpu::gpu_pipeline_error::{GPUPipelineErrorReason, create_pipeline_error_stored};
use crate::web_gpu::gpu_pipeline_layout::{
    GPUPipelineLayout, GPUPipelineLayoutDescriptor, GPUPipelineLayoutOrAutoLayoutMode,
};
use crate::web_gpu::gpu_query_set::{GPUQuerySet, GPUQuerySetDescriptor, GPUQueryType};
use crate::web_gpu::gpu_queue::GPUQueue;
use crate::web_gpu::gpu_render_bundle_encoder::{GPURenderBundleEncoder, GPURenderBundleEncoderDescriptor};
use crate::web_gpu::gpu_render_pipeline::{
    GPURenderPipeline, GPURenderPipelineDescriptor, convert_depth_stencil_state, convert_fragment_state,
    convert_vertex_state,
};
use crate::web_gpu::gpu_sampler::{GPUSampler, GPUSamplerDescriptor};
use crate::web_gpu::gpu_shader_module::{GPUShaderModule, GPUShaderModuleDescriptor};
use crate::web_gpu::gpu_supported_features::GPUSupportedFeatures;
use crate::web_gpu::gpu_supported_limits::GPUSupportedLimits;
use crate::web_gpu::gpu_texture::{GPUTexture, GPUTextureDescriptor, convert_extent_3d};
use crate::web_gpu::gpu_uncaptured_error_event::GPUUncapturedErrorEvent;
use crate::web_gpu::{LabelSlot, RootedPromise};

/// Local mirror of the device's error-scope stack so client-detected validation errors (cross-device objects, mapped
/// buffers at submit, disconnected helper fallback) participate in nested `pushErrorScope`/`popErrorScope` in exact
/// FIFO/LIFO order alongside server-detected errors!
struct ClientErrorScope {
    filter: ErrorFilter,
    captured: Option<GpuErrorPayload>,
}

#[derive(Trace)]
pub(crate) struct GPUDevice {
    event_target: CppEventTarget,
    realm: Gc<Realm>,
    #[gc(untraced)]
    device_id: Cell<DeviceId>,
    #[gc(untraced)]
    queue_id: Cell<QueueId>,
    #[gc(untraced)]
    client_generation: u64,
    lost_flag: Cell<bool>,
    lost_settled: Cell<bool>,
    features: GcRefCell<Ref<GPUSupportedFeatures>>,
    limits: GcRefCell<Ref<GPUSupportedLimits>>,
    adapter_info: Ref<GPUAdapterInfo>,
    queue: Ref<GPUQueue>,
    lost_promise: StoredPromise,
    #[gc(untraced)]
    local_scopes: RefCell<Vec<ClientErrorScope>>,
    active_mapped_buffers: GcRefCell<Vec<Ref<GPUBuffer>>>,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPUDevice {
    fn relevant_realm(&self) -> Option<Gc<Realm>> {
        Some(self.realm)
    }

    fn cpp_parent(&self) -> Option<NonNull<c_void>> {
        self.event_target.as_cpp_parent()
    }
}

impl GetTheParent for GPUDevice {
    fn get_the_parent(&self) -> Option<CppEventTarget> {
        None
    }
}

impl PartialEq for GPUDevice {
    fn eq(&self, other: &Self) -> bool {
        core::ptr::eq(self, other)
    }
}

impl Eq for GPUDevice {}

impl GPUDevice {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_pending(
        vm: &Vm,
        realm: Gc<Realm>,
        client_generation: u64,
        initial_features_mask: u32,
        initial_limits: WebGpuLimits,
        adapter_info: Ref<GPUAdapterInfo>,
        label: &UsvString,
        queue_label: &UsvString,
    ) -> Ref<Self> {
        let features = GPUSupportedFeatures::create(vm, initial_features_mask);
        let limits = GPUSupportedLimits::create(vm, initial_limits);
        let queue = GPUQueue::create(vm, QueueId(0), queue_label);
        let lost_promise = StoredPromise::create(vm, realm);

        let dev = allocate(vm, |_| Self {
            event_target: CppEventTarget::new(),
            realm,
            device_id: Cell::new(DeviceId(0)),
            queue_id: Cell::new(QueueId(0)),
            client_generation,
            lost_flag: Cell::new(false),
            lost_settled: Cell::new(false),
            features: GcRefCell::new(features),
            limits: GcRefCell::new(limits),
            adapter_info,
            queue,
            lost_promise,
            local_scopes: RefCell::new(Vec::new()),
            active_mapped_buffers: GcRefCell::new(Vec::new()),
            label: LabelSlot::new(label),
        });
        dev.event_target.set_owner(dev);
        queue.bind_device(dev);
        dev
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_already_lost(
        vm: &Vm,
        realm: Gc<Realm>,
        features_mask: u32,
        limits_raw: WebGpuLimits,
        adapter_info: Ref<GPUAdapterInfo>,
        label: &UsvString,
        queue_label: &UsvString,
        lost_message: &str,
    ) -> Ref<Self> {
        let dev = Self::create_pending(
            vm,
            realm,
            0,
            features_mask,
            limits_raw,
            adapter_info,
            label,
            queue_label,
        );
        dev.handle_device_lost(vm, DeviceLostReason::Unknown, lost_message);
        dev
    }

    pub(crate) fn finalize_negotiation(
        &self,
        vm: &Vm,
        device_id: DeviceId,
        queue_id: QueueId,
        features_mask: u32,
        negotiated_limits: WebGpuLimits,
    ) {
        self.device_id.set(device_id);
        self.queue_id.set(queue_id);
        *self.features.borrow_mut(vm) = GPUSupportedFeatures::create(vm, features_mask);
        *self.limits.borrow_mut(vm) = GPUSupportedLimits::create(vm, negotiated_limits);
        self.queue.set_id(queue_id);
    }

    pub(crate) fn realm(&self) -> Gc<Realm> {
        self.realm
    }

    pub(crate) fn id(&self) -> DeviceId {
        self.device_id.get()
    }

    pub(crate) fn client_generation(&self) -> u64 {
        self.client_generation
    }

    pub(crate) fn queue_id(&self) -> QueueId {
        self.queue_id.get()
    }

    pub(crate) fn raw_limits(&self) -> WebGpuLimits {
        *self.limits.borrow().raw()
    }

    pub(crate) fn is_lost(&self) -> bool {
        self.lost_flag.get()
    }

    pub(crate) fn register_active_mapped_buffer(&self, vm: &Vm, buffer: Ref<GPUBuffer>) {
        let mut active = self.active_mapped_buffers.borrow_mut(vm);
        if !active.contains(&buffer) {
            active.push(buffer);
        }
    }

    pub(crate) fn unregister_active_mapped_buffer(&self, vm: &Vm, buffer: Ref<GPUBuffer>) {
        self.active_mapped_buffers.borrow_mut(vm).retain(|b| *b != buffer);
    }

    pub(crate) fn live_client(&self) -> Option<Rc<WebGpuClient>> {
        if self.lost_flag.get() {
            return None;
        }
        WebGpuClient::try_current().filter(|c| c.generation() == self.client_generation)
    }

    pub(crate) fn handle_device_lost(&self, vm: &Vm, reason: DeviceLostReason, message: &str) {
        self.lost_flag.set(true);
        if self.lost_settled.replace(true) {
            return;
        }
        let info = GPUDeviceLostInfo::create(vm, reason.into(), Utf16String::from_utf8(message));
        self.lost_promise.resolve(vm, info);
    }

    pub(crate) fn dispatch_uncaptured_error(&self, vm: &Vm, payload: &GpuErrorPayload) {
        if self.lost_flag.get() {
            return;
        }
        let err = AnyGPUError::from_payload(vm, payload);
        let ev_name = Utf16String::from_ascii(b"uncapturederror");
        let event = GPUUncapturedErrorEvent::create(vm, self.realm, &ev_name, false, true, false, err);
        self.event_target.dispatch_event(event.event());
    }

    pub(crate) fn record_client_validation_error(&self, vm: &Vm, message: &str) {
        self.record_client_error(
            vm,
            GpuErrorPayload {
                kind: GpuErrorKind::Validation,
                message: message.to_owned(),
            },
        );
    }

    pub(crate) fn record_client_oom_error(&self, vm: &Vm, message: &str) {
        self.record_client_error(
            vm,
            GpuErrorPayload {
                kind: GpuErrorKind::OutOfMemory,
                message: message.to_owned(),
            },
        );
    }

    fn record_client_error(&self, vm: &Vm, payload: GpuErrorPayload) {
        if self.lost_flag.get() {
            return;
        }
        {
            let mut scopes = self.local_scopes.borrow_mut();
            for scope in scopes.iter_mut().rev() {
                if payload.kind.matches_filter(scope.filter) {
                    if scope.captured.is_none() {
                        scope.captured = Some(payload);
                    }
                    return;
                }
            }
        }
        self.dispatch_uncaptured_error(vm, &payload);
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }

    pub(crate) fn features(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Ref<GPUSupportedFeatures>> {
        Ok(*self.features.borrow())
    }

    pub(crate) fn limits(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Ref<GPUSupportedLimits>> {
        Ok(*self.limits.borrow())
    }

    pub(crate) fn adapter_info(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Ref<GPUAdapterInfo>> {
        Ok(self.adapter_info)
    }

    pub(crate) fn queue(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Ref<GPUQueue>> {
        Ok(self.queue)
    }

    pub(crate) fn lost<'w>(&self, cx: &mut BrandedCallContext<'w>) -> WebIdlResult<world::Promise<'w>> {
        Ok(self.lost_promise.load(cx))
    }

    pub(crate) fn destroy(&self, cx: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        let vm = cx.vm();
        let active = core::mem::take(&mut *self.active_mapped_buffers.borrow_mut(vm));
        for buf in active {
            buf.detach_on_device_destroy(vm);
        }
        if let Some(client) = self.live_client() {
            client.destroy_device(self.device_id.get());
        }
        self.handle_device_lost(vm, DeviceLostReason::Destroyed, "GPUDevice.destroy() called");
        Ok(())
    }

    pub(crate) fn push_error_scope(&self, _: &BrandedCallContext<'_>, filter: GPUErrorFilter) -> WebIdlResult<()> {
        let wire_filter: ErrorFilter = filter.into();
        self.local_scopes.borrow_mut().push(ClientErrorScope {
            filter: wire_filter,
            captured: None,
        });
        if let Some(client) = self.live_client() {
            client.push_error_scope(self.device_id.get(), wire_filter);
        }
        Ok(())
    }

    pub(crate) fn pop_error_scope<'w>(&self, cx: &mut BrandedCallContext<'w>) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let promise = StoredPromise::create(vm, cx.realm());
        let Some(local_popped) = self.local_scopes.borrow_mut().pop() else {
            promise.reject_with_exception(
                vm,
                Exception::Dom(
                    "OperationError",
                    Utf16String::from_ascii(b"GPUDevice.popErrorScope() called with an empty error scope stack"),
                ),
            );
            return Ok(promise.load(cx));
        };

        let Some(client) = self.live_client() else {
            // Per W3C WebGPU §18.2, if the device is lost, popErrorScope fulfills with null (or a locally captured
            // error before device loss).
            let local_err = local_popped
                .captured
                .as_ref()
                .map(|payload| AnyGPUError::from_payload(vm, payload));
            promise.resolve(vm, local_err);
            return Ok(promise.load(cx));
        };

        let local_captured = local_popped.captured;
        let rooted_promise = RootedPromise::new(vm, promise);
        client.pop_error_scope(
            self.device_id.get(),
            Box::new(move |res| {
                rooted_promise.settle(|vm, promise| match res {
                    Ok(server_opt) => {
                        let chosen = local_captured.or(server_opt);
                        let err_obj = chosen.as_ref().map(|payload| AnyGPUError::from_payload(vm, payload));
                        promise.resolve(vm, err_obj);
                    }
                    Err(msg) => {
                        promise
                            .reject_with_exception(vm, Exception::Dom("OperationError", Utf16String::from_utf8(&msg)));
                    }
                });
            }),
        );
        Ok(promise.load(cx))
    }

    pub(crate) fn create_buffer(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUBufferDescriptor,
    ) -> WebIdlResult<Ref<GPUBuffer>> {
        let vm = cx.vm();

        // Per W3C WebGPU §6.1, `mappedAtCreation` with `size % 4 != 0` or `size > maxBufferSize` throws `RangeError`
        // synchronously in the content process!
        if descriptor.mapped_at_creation {
            if !descriptor.size.is_multiple_of(4) {
                return Err(Exception::range_error(
                    "GPUDevice.createBuffer(): size must be a multiple of 4 when mappedAtCreation is true",
                ));
            }
            let max_buf = this.limits.borrow().raw().max_buffer_size;
            if descriptor.size > max_buf {
                return Err(Exception::range_error(
                    "GPUDevice.createBuffer(): mappedAtCreation size exceeds maxBufferSize",
                ));
            }
        }

        // Validate usage flags synchronously so client-side `GPUBuffer` knows immediately if it is invalid.
        let usage = descriptor.usage;
        let invalid_usage = usage == 0
            || (usage & !buffer_usage::ALL_VALID) != 0
            || ((usage & buffer_usage::MAP_READ) != 0
                && (usage & !{ buffer_usage::MAP_READ | buffer_usage::COPY_DST }) != 0)
            || ((usage & buffer_usage::MAP_WRITE) != 0
                && (usage & !{ buffer_usage::MAP_WRITE | buffer_usage::COPY_SRC }) != 0);

        let max_buf = this.limits.borrow().raw().max_buffer_size;
        if invalid_usage {
            this.record_client_validation_error(
                vm,
                "GPUDevice.createBuffer(): invalid GPUBufferUsageFlags combination",
            );
            return GPUBuffer::create(
                vm,
                *this,
                BufferId(0),
                descriptor.size,
                usage,
                descriptor.mapped_at_creation,
                true,
                &descriptor.parent.label,
            );
        }
        if descriptor.size > max_buf {
            this.record_client_validation_error(
                vm,
                "GPUDevice.createBuffer(): buffer size exceeds device maxBufferSize",
            );
            return GPUBuffer::create(
                vm,
                *this,
                BufferId(0),
                descriptor.size,
                usage,
                descriptor.mapped_at_creation,
                true,
                &descriptor.parent.label,
            );
        }

        let Some(client) = this.live_client() else {
            return GPUBuffer::create(
                vm,
                *this,
                BufferId(0),
                descriptor.size,
                usage,
                descriptor.mapped_at_creation,
                false,
                &descriptor.parent.label,
            );
        };

        let label_utf8 = descriptor.parent.label.to_utf8();
        let buffer_id = client.create_buffer(
            this.device_id.get(),
            &label_utf8,
            descriptor.size,
            usage,
            descriptor.mapped_at_creation,
        );
        GPUBuffer::create(
            vm,
            *this,
            buffer_id,
            descriptor.size,
            usage,
            descriptor.mapped_at_creation,
            false,
            &descriptor.parent.label,
        )
    }

    pub(crate) fn create_shader_module(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUShaderModuleDescriptor<'_>,
    ) -> WebIdlResult<Ref<GPUShaderModule>> {
        let vm = cx.vm();
        let _ = descriptor.compilation_hints;

        let Some(client) = this.live_client() else {
            return Ok(GPUShaderModule::create(
                vm,
                *this,
                libwebgpu_wire::ShaderModuleId(0),
                &descriptor.parent.label,
            ));
        };

        let label_utf8 = descriptor.parent.label.to_utf8();
        let code_utf8 = descriptor.code.to_utf8();
        let id = client.create_shader_module(this.device_id.get(), &label_utf8, &code_utf8);
        Ok(GPUShaderModule::create(vm, *this, id, &descriptor.parent.label))
    }

    pub(crate) fn create_bind_group_layout(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUBindGroupLayoutDescriptor,
    ) -> WebIdlResult<Ref<GPUBindGroupLayout>> {
        let vm = cx.vm();
        let entries = match convert_layout_entries(&descriptor.entries) {
            Ok(e) => e,
            Err(err) => {
                this.record_client_validation_error(vm, &err);
                return Ok(GPUBindGroupLayout::create(
                    vm,
                    *this,
                    BindGroupLayoutId(0),
                    true,
                    &descriptor.parent.label,
                ));
            }
        };

        let Some(client) = this.live_client() else {
            return Ok(GPUBindGroupLayout::create(
                vm,
                *this,
                BindGroupLayoutId(0),
                false,
                &descriptor.parent.label,
            ));
        };

        let label_utf8 = descriptor.parent.label.to_utf8();
        let id = client.create_bind_group_layout(this.device_id.get(), &label_utf8, &entries);
        Ok(GPUBindGroupLayout::create(
            vm,
            *this,
            id,
            false,
            &descriptor.parent.label,
        ))
    }

    pub(crate) fn create_pipeline_layout(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUPipelineLayoutDescriptor<'_>,
    ) -> WebIdlResult<Ref<GPUPipelineLayout>> {
        let vm = cx.vm();
        if descriptor.immediate_size > 0 {
            this.record_client_validation_error(
                vm,
                "GPUDevice.createPipelineLayout(): immediateSize exceeds device maxImmediateSize (0)",
            );
            return Ok(GPUPipelineLayout::create(
                vm,
                *this,
                PipelineLayoutId(0),
                true,
                &descriptor.parent.label,
            ));
        }
        let mut layout_ids = Vec::with_capacity(descriptor.bind_group_layouts.len());
        for opt_bgl in descriptor.bind_group_layouts.values().iter() {
            let Some(bgl) = opt_bgl else {
                layout_ids.push(BindGroupLayoutId::INVALID);
                continue;
            };
            if bgl.device() != *this || bgl.is_invalid() {
                this.record_client_validation_error(
                    vm,
                    "GPUDevice.createPipelineLayout(): bindGroupLayout is invalid or belongs to another GPUDevice",
                );
                return Ok(GPUPipelineLayout::create(
                    vm,
                    *this,
                    PipelineLayoutId(0),
                    true,
                    &descriptor.parent.label,
                ));
            }
            layout_ids.push(bgl.id());
        }

        let Some(client) = this.live_client() else {
            return Ok(GPUPipelineLayout::create(
                vm,
                *this,
                PipelineLayoutId(0),
                false,
                &descriptor.parent.label,
            ));
        };

        let label_utf8 = descriptor.parent.label.to_utf8();
        let id = client.create_pipeline_layout(this.device_id.get(), &label_utf8, &layout_ids);
        Ok(GPUPipelineLayout::create(
            vm,
            *this,
            id,
            false,
            &descriptor.parent.label,
        ))
    }

    pub(crate) fn create_bind_group(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUBindGroupDescriptor<'_>,
    ) -> WebIdlResult<Ref<GPUBindGroup>> {
        let vm = cx.vm();
        if descriptor.layout.device() != *this || descriptor.layout.is_invalid() {
            this.record_client_validation_error(
                vm,
                "GPUDevice.createBindGroup(): layout is invalid or belongs to another GPUDevice",
            );
            return Ok(GPUBindGroup::create(
                vm,
                *this,
                BindGroupId(0),
                Vec::new(),
                true,
                &descriptor.parent.label,
            ));
        }

        let mut wire_entries = Vec::with_capacity(descriptor.entries.len());
        let mut referenced_resources = Vec::with_capacity(descriptor.entries.len());
        for entry in descriptor.entries.values().iter() {
            let mut tracked_resource = entry.resource.clone();
            let res = match &entry.resource {
                GPUBindingResource::GPUBuffer(b) => {
                    if b.device() != *this || b.is_invalid() {
                        this.record_client_validation_error(
                            vm,
                            "GPUDevice.createBindGroup(): bound GPUBuffer is invalid or belongs to another GPUDevice",
                        );
                        return Ok(GPUBindGroup::create(
                            vm,
                            *this,
                            BindGroupId(0),
                            Vec::new(),
                            true,
                            &descriptor.parent.label,
                        ));
                    }
                    BindGroupResourceDesc::Buffer {
                        buffer_id: b.id(),
                        offset: 0,
                        size: None,
                    }
                }
                GPUBindingResource::GPUBufferBinding(bb) => {
                    if bb.buffer.device() != *this || bb.buffer.is_invalid() {
                        this.record_client_validation_error(
                            vm,
                            "GPUDevice.createBindGroup(): bound GPUBuffer is invalid or belongs to another GPUDevice",
                        );
                        return Ok(GPUBindGroup::create(
                            vm,
                            *this,
                            BindGroupId(0),
                            Vec::new(),
                            true,
                            &descriptor.parent.label,
                        ));
                    }
                    BindGroupResourceDesc::Buffer {
                        buffer_id: bb.buffer.id(),
                        offset: bb.offset,
                        size: bb.size,
                    }
                }
                GPUBindingResource::GPUSampler(s) => {
                    if s.device() != *this || s.is_invalid() {
                        this.record_client_validation_error(
                            vm,
                            "GPUDevice.createBindGroup(): bound GPUSampler is invalid or belongs to another GPUDevice",
                        );
                        return Ok(GPUBindGroup::create(
                            vm,
                            *this,
                            BindGroupId(0),
                            Vec::new(),
                            true,
                            &descriptor.parent.label,
                        ));
                    }
                    BindGroupResourceDesc::Sampler(s.id())
                }
                GPUBindingResource::GPUTextureView(v) => {
                    if v.device() != *this || v.is_invalid() {
                        this.record_client_validation_error(
                            vm,
                            "GPUDevice.createBindGroup(): bound GPUTextureView is invalid or belongs to another GPUDevice",
                        );
                        return Ok(GPUBindGroup::create(
                            vm,
                            *this,
                            BindGroupId(0),
                            Vec::new(),
                            true,
                            &descriptor.parent.label,
                        ));
                    }
                    BindGroupResourceDesc::TextureView(v.id())
                }
                GPUBindingResource::GPUTexture(t) => {
                    if t.device() != *this || t.is_invalid() {
                        this.record_client_validation_error(
                            vm,
                            "GPUDevice.createBindGroup(): bound GPUTexture is invalid or belongs to another GPUDevice",
                        );
                        return Ok(GPUBindGroup::create(
                            vm,
                            *this,
                            BindGroupId(0),
                            Vec::new(),
                            true,
                            &descriptor.parent.label,
                        ));
                    }
                    let view = GPUTexture::create_default_view(t, vm);
                    tracked_resource = GPUBindingResource::GPUTextureView(view);
                    BindGroupResourceDesc::TextureView(view.id())
                }
                GPUBindingResource::GPUExternalTexture(_) => BindGroupResourceDesc::ExternalTexture,
            };
            referenced_resources.push(tracked_resource);
            wire_entries.push(BindGroupEntryDesc {
                binding: entry.binding,
                resource: res,
            });
        }

        let Some(client) = this.live_client() else {
            return Ok(GPUBindGroup::create(
                vm,
                *this,
                BindGroupId(0),
                Vec::new(),
                false,
                &descriptor.parent.label,
            ));
        };

        let label_utf8 = descriptor.parent.label.to_utf8();
        let id = client.create_bind_group(this.device_id.get(), &label_utf8, descriptor.layout.id(), &wire_entries);
        Ok(GPUBindGroup::create(
            vm,
            *this,
            id,
            referenced_resources,
            false,
            &descriptor.parent.label,
        ))
    }

    fn build_compute_pipeline_desc(
        this: &Ref<Self>,
        descriptor: &GPUComputePipelineDescriptor,
    ) -> Result<ComputePipelineDesc, String> {
        if descriptor.compute.module.device() != *this {
            return Err("createComputePipeline(): compute.module belongs to another GPUDevice".to_owned());
        }
        let layout_choice = match descriptor.parent.layout {
            GPUPipelineLayoutOrAutoLayoutMode::GPUAutoLayoutMode(_) => PipelineLayoutChoice::Auto,
            GPUPipelineLayoutOrAutoLayoutMode::GPUPipelineLayout(pl) => {
                if pl.device() != *this || pl.is_invalid() {
                    return Err(
                        "createComputePipeline(): layout is invalid or belongs to another GPUDevice".to_owned(),
                    );
                }
                PipelineLayoutChoice::Explicit(pl.id())
            }
        };

        let mut constants = Vec::with_capacity(descriptor.compute.constants.len());
        for (k, v) in &descriptor.compute.constants {
            constants.push((k.to_utf8(), *v));
        }

        Ok(ComputePipelineDesc {
            label: descriptor.parent.parent.label.to_utf8(),
            layout: layout_choice,
            module: descriptor.compute.module.id(),
            entry_point: descriptor.compute.entry_point.as_ref().map(UsvString::to_utf8),
            constants,
            auto_bind_group_layout_ids: Vec::new(),
        })
    }

    pub(crate) fn create_compute_pipeline(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUComputePipelineDescriptor,
    ) -> WebIdlResult<Ref<GPUComputePipeline>> {
        let vm = cx.vm();
        let wire_desc = match Self::build_compute_pipeline_desc(this, &descriptor) {
            Ok(d) => d,
            Err(err) => {
                this.record_client_validation_error(vm, &err);
                return Ok(GPUComputePipeline::create(
                    vm,
                    *this,
                    ComputePipelineId(0),
                    true,
                    &descriptor.parent.parent.label,
                ));
            }
        };

        let Some(client) = this.live_client() else {
            return Ok(GPUComputePipeline::create(
                vm,
                *this,
                ComputePipelineId(0),
                false,
                &descriptor.parent.parent.label,
            ));
        };

        let id = client.create_compute_pipeline(this.device_id.get(), &wire_desc);
        Ok(GPUComputePipeline::create(
            vm,
            *this,
            id,
            false,
            &descriptor.parent.parent.label,
        ))
    }

    pub(crate) fn create_compute_pipeline_async<'w>(
        this: &Ref<Self>,
        cx: &mut BrandedCallContext<'w>,
        descriptor: GPUComputePipelineDescriptor,
    ) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let realm = cx.realm();
        let promise = StoredPromise::create(vm, realm);

        let wire_desc = match Self::build_compute_pipeline_desc(this, &descriptor) {
            Ok(d) => d,
            Err(err) => {
                let err_val = create_pipeline_error_stored(vm, realm, &err, GPUPipelineErrorReason::Validation);
                promise.reject(vm, err_val);
                return Ok(promise.load(cx));
            }
        };

        let Some(client) = this.live_client() else {
            // If the device is already lost, fulfill with a pipeline object associated with the lost device.
            let pipeline =
                GPUComputePipeline::create(vm, *this, ComputePipelineId(0), false, &descriptor.parent.parent.label);
            promise.resolve(vm, pipeline);
            return Ok(promise.load(cx));
        };

        let label = descriptor.parent.parent.label;
        let dev_root = libjs_rust::api::CellRoot::new(*this);
        let rooted_promise = RootedPromise::new(vm, promise);

        let shared_id = Rc::new(Cell::new(ComputePipelineId(0)));
        let shared_id_cb = Rc::clone(&shared_id);
        let id = client.create_compute_pipeline_async(
            this.device_id.get(),
            &wire_desc,
            Box::new(move |res| {
                let dev = dev_root.cell();
                let pipeline_id = shared_id_cb.get();
                rooted_promise.settle(|vm, promise| match res {
                    Ok(()) => {
                        let pipeline = GPUComputePipeline::create(vm, dev, pipeline_id, false, &label);
                        promise.resolve(vm, pipeline);
                    }
                    Err(PipelineAsyncError::Validation(msg)) => {
                        let err_val =
                            create_pipeline_error_stored(vm, promise.realm(), &msg, GPUPipelineErrorReason::Validation);
                        promise.reject(vm, err_val);
                    }
                    Err(PipelineAsyncError::Internal(msg)) => {
                        let err_val =
                            create_pipeline_error_stored(vm, promise.realm(), &msg, GPUPipelineErrorReason::Internal);
                        promise.reject(vm, err_val);
                    }
                });
            }),
        );
        shared_id.set(id);
        Ok(promise.load(cx))
    }

    pub(crate) fn create_command_encoder(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUCommandEncoderDescriptor,
    ) -> WebIdlResult<Ref<GPUCommandEncoder>> {
        Ok(GPUCommandEncoder::create(cx.vm(), *this, &descriptor.parent.label))
    }

    pub(crate) fn create_query_set(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUQuerySetDescriptor,
    ) -> WebIdlResult<Ref<GPUQuerySet>> {
        let vm = cx.vm();
        // Per W3C WebGPU §17.1, creating a `"timestamp"` query set without the `"timestamp-query"` feature enabled on
        // the device throws a synchronous `TypeError`!
        if descriptor.r#type == GPUQueryType::Timestamp
            && (this.features.borrow().mask() & features::TIMESTAMP_QUERY) == 0
        {
            return Err(Exception::type_error(
                "GPUDevice.createQuerySet(): 'timestamp' query sets require the 'timestamp-query' feature",
            ));
        }

        if descriptor.count > 4096 {
            this.record_client_validation_error(vm, "GPUDevice.createQuerySet(): count exceeds maximum (4096)");
            return Ok(GPUQuerySet::create(
                vm,
                *this,
                QuerySetId(0),
                descriptor.r#type,
                descriptor.count,
                true,
                &descriptor.parent.label,
            ));
        }

        let Some(client) = this.live_client() else {
            return Ok(GPUQuerySet::create(
                vm,
                *this,
                QuerySetId(0),
                descriptor.r#type,
                descriptor.count,
                false,
                &descriptor.parent.label,
            ));
        };

        let label_utf8 = descriptor.parent.label.to_utf8();
        let id = client.create_query_set(
            this.device_id.get(),
            &label_utf8,
            descriptor.r#type.into(),
            descriptor.count,
        );
        Ok(GPUQuerySet::create(
            vm,
            *this,
            id,
            descriptor.r#type,
            descriptor.count,
            false,
            &descriptor.parent.label,
        ))
    }

    pub(crate) fn create_texture(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUTextureDescriptor,
    ) -> WebIdlResult<Ref<GPUTexture>> {
        let vm = cx.vm();
        let size = convert_extent_3d(&descriptor.size)?;
        let tex_desc = TextureDesc {
            label: descriptor.parent.label.to_utf8(),
            size,
            mip_level_count: descriptor.mip_level_count,
            sample_count: descriptor.sample_count,
            dimension: descriptor.dimension.into(),
            format: descriptor.format.into(),
            usage: descriptor.usage,
            view_formats: descriptor.view_formats.iter().copied().map(Into::into).collect(),
            texture_binding_view_dimension: descriptor.texture_binding_view_dimension.map(Into::into),
        };
        let Some(client) = this.live_client() else {
            return Ok(GPUTexture::create(
                vm,
                *this,
                TextureId::INVALID,
                &tex_desc,
                descriptor.format,
                descriptor.dimension,
                None,
                false,
                &descriptor.parent.label,
            ));
        };
        let id = client.create_texture(this.device_id.get(), &tex_desc);
        Ok(GPUTexture::create(
            vm,
            *this,
            id,
            &tex_desc,
            descriptor.format,
            descriptor.dimension,
            None,
            false,
            &descriptor.parent.label,
        ))
    }

    pub(crate) fn create_sampler(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUSamplerDescriptor,
    ) -> WebIdlResult<Ref<GPUSampler>> {
        let vm = cx.vm();
        let sampler_desc = SamplerDesc {
            label: descriptor.parent.label.to_utf8(),
            address_mode_u: descriptor.address_mode_u.into(),
            address_mode_v: descriptor.address_mode_v.into(),
            address_mode_w: descriptor.address_mode_w.into(),
            mag_filter: descriptor.mag_filter.into(),
            min_filter: descriptor.min_filter.into(),
            mipmap_filter: descriptor.mipmap_filter.into(),
            lod_min_clamp: descriptor.lod_min_clamp,
            lod_max_clamp: descriptor.lod_max_clamp,
            compare: descriptor.compare.map(Into::into),
            max_anisotropy: descriptor.max_anisotropy,
        };
        let Some(client) = this.live_client() else {
            return Ok(GPUSampler::create(
                vm,
                *this,
                SamplerId::INVALID,
                false,
                &descriptor.parent.label,
            ));
        };
        let id = client.create_sampler(this.device_id.get(), &sampler_desc);
        Ok(GPUSampler::create(vm, *this, id, false, &descriptor.parent.label))
    }

    pub(crate) fn import_external_texture(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUExternalTextureDescriptor,
    ) -> WebIdlResult<Ref<GPUExternalTexture>> {
        let _ = descriptor.source;
        let _ = descriptor.color_space;
        Ok(GPUExternalTexture::create(cx.vm(), *this, &descriptor.parent.label))
    }

    fn build_render_pipeline_desc(
        this: &Ref<Self>,
        descriptor: &GPURenderPipelineDescriptor,
    ) -> Result<(RenderPipelineDesc, bool, Vec<BindGroupLayoutId>), String> {
        let (layout, is_auto) = match descriptor.parent.layout {
            GPUPipelineLayoutOrAutoLayoutMode::GPUAutoLayoutMode(_) => (PipelineLayoutChoice::Auto, true),
            GPUPipelineLayoutOrAutoLayoutMode::GPUPipelineLayout(pl) => {
                if pl.device() != *this || pl.is_invalid() {
                    return Err(
                        "GPURenderPipelineDescriptor.layout is invalid or belongs to another GPUDevice".to_owned(),
                    );
                }
                (PipelineLayoutChoice::Explicit(pl.id()), false)
            }
        };
        if descriptor.vertex.parent.module.device() != *this {
            return Err("GPURenderPipelineDescriptor.vertex.module belongs to another GPUDevice".to_owned());
        }
        if let Some(frag) = &descriptor.fragment
            && frag.parent.module.device() != *this
        {
            return Err("GPURenderPipelineDescriptor.fragment.module belongs to another GPUDevice".to_owned());
        }
        let auto_ids = Vec::new();
        let desc = RenderPipelineDesc {
            label: descriptor.parent.parent.label.to_utf8(),
            layout,
            vertex: convert_vertex_state(&descriptor.vertex),
            primitive: (&descriptor.primitive).into(),
            depth_stencil: descriptor.depth_stencil.as_ref().map(convert_depth_stencil_state),
            multisample: (&descriptor.multisample).into(),
            fragment: descriptor.fragment.as_ref().map(convert_fragment_state),
            auto_bind_group_layout_ids: auto_ids.clone(),
        };
        Ok((desc, is_auto, auto_ids))
    }

    pub(crate) fn create_render_pipeline(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPURenderPipelineDescriptor,
    ) -> WebIdlResult<Ref<GPURenderPipeline>> {
        let vm = cx.vm();
        let (wire_desc, is_auto, auto_ids) = match Self::build_render_pipeline_desc(this, &descriptor) {
            Ok(v) => v,
            Err(err) => {
                this.record_client_validation_error(vm, &err);
                return Ok(GPURenderPipeline::create(
                    vm,
                    *this,
                    RenderPipelineId::INVALID,
                    true,
                    Vec::new(),
                    Vec::new(),
                    true,
                    &descriptor.parent.parent.label,
                ));
            }
        };
        let Some(client) = this.live_client() else {
            return Ok(GPURenderPipeline::create(
                vm,
                *this,
                RenderPipelineId::INVALID,
                is_auto,
                auto_ids,
                Vec::new(),
                false,
                &descriptor.parent.parent.label,
            ));
        };
        let id = client.create_render_pipeline(this.device_id.get(), &wire_desc);
        Ok(GPURenderPipeline::create(
            vm,
            *this,
            id,
            is_auto,
            auto_ids,
            Vec::new(),
            false,
            &descriptor.parent.parent.label,
        ))
    }

    pub(crate) fn create_render_pipeline_async<'w>(
        this: &Ref<Self>,
        cx: &mut BrandedCallContext<'w>,
        descriptor: GPURenderPipelineDescriptor,
    ) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let realm = cx.realm();
        let promise = StoredPromise::create(vm, realm);
        let label = descriptor.parent.parent.label.clone();

        let (wire_desc, is_auto, auto_ids) = match Self::build_render_pipeline_desc(this, &descriptor) {
            Ok(v) => v,
            Err(err) => {
                let ex = create_pipeline_error_stored(vm, realm, &err, GPUPipelineErrorReason::Validation);
                promise.reject(vm, ex);
                return Ok(promise.load(cx));
            }
        };

        let Some(client) = this.live_client() else {
            let pipeline = GPURenderPipeline::create(
                vm,
                *this,
                RenderPipelineId::INVALID,
                is_auto,
                auto_ids,
                Vec::new(),
                false,
                &label,
            );
            promise.resolve(vm, pipeline);
            return Ok(promise.load(cx));
        };

        let dev_root = libjs_rust::api::CellRoot::new(*this);
        let rooted = RootedPromise::new(vm, promise);
        let label_for_cb = label;
        let pipeline_id_cell = Rc::new(Cell::new(RenderPipelineId::INVALID));
        let pipeline_id_cb = Rc::clone(&pipeline_id_cell);
        let pid = client.create_render_pipeline_async(
            this.device_id.get(),
            &wire_desc,
            Box::new(move |res| {
                let dev = dev_root.cell();
                rooted.settle(|vm, p| match res {
                    Ok(()) => {
                        let pipeline = GPURenderPipeline::create(
                            vm,
                            dev,
                            pipeline_id_cb.get(),
                            is_auto,
                            auto_ids,
                            Vec::new(),
                            false,
                            &label_for_cb,
                        );
                        p.resolve(vm, pipeline);
                    }
                    Err(PipelineAsyncError::Validation(msg)) => {
                        let ex = create_pipeline_error_stored(vm, p.realm(), &msg, GPUPipelineErrorReason::Validation);
                        p.reject(vm, ex);
                    }
                    Err(PipelineAsyncError::Internal(msg)) => {
                        let ex = create_pipeline_error_stored(vm, p.realm(), &msg, GPUPipelineErrorReason::Internal);
                        p.reject(vm, ex);
                    }
                });
            }),
        );
        pipeline_id_cell.set(pid);
        Ok(promise.load(cx))
    }

    pub(crate) fn create_render_bundle_encoder(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPURenderBundleEncoderDescriptor,
    ) -> WebIdlResult<Ref<GPURenderBundleEncoder>> {
        let vm = cx.vm();
        let desc = RenderBundleEncoderDesc {
            label: descriptor.parent.parent.label.to_utf8(),
            color_formats: descriptor
                .parent
                .color_formats
                .iter()
                .map(|opt| opt.map(TextureFormat::from))
                .collect(),
            depth_stencil_format: descriptor.parent.depth_stencil_format.map(TextureFormat::from),
            sample_count: descriptor.parent.sample_count,
            depth_read_only: descriptor.depth_read_only,
            stencil_read_only: descriptor.stencil_read_only,
        };
        Ok(GPURenderBundleEncoder::create(
            vm,
            *this,
            desc,
            &descriptor.parent.parent.label,
        ))
    }
}
