/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! W3C WebGPU WebIDL bindings (`[ImplementedIn=Rust]`), backed by `libwebgpu_client` over IPC and shared-memory
//! `AnonymousBuffer` slabs to the isolated `ladybird-webgpu` (`WebGPUServer`) helper process.

pub(crate) mod gpu;
pub(crate) mod gpu_adapter;
pub(crate) mod gpu_adapter_info;
pub(crate) mod gpu_bind_group;
pub(crate) mod gpu_bind_group_layout;
pub(crate) mod gpu_buffer;
pub(crate) mod gpu_buffer_usage;
pub(crate) mod gpu_canvas_context;
pub(crate) mod gpu_color_write;
pub(crate) mod gpu_command_buffer;
pub(crate) mod gpu_command_encoder;
pub(crate) mod gpu_compilation_info;
pub(crate) mod gpu_compilation_message;
pub(crate) mod gpu_compute_pass_encoder;
pub(crate) mod gpu_compute_pipeline;
pub(crate) mod gpu_device;
pub(crate) mod gpu_device_lost_info;
pub(crate) mod gpu_error;
pub(crate) mod gpu_external_texture;
pub(crate) mod gpu_internal_error;
pub(crate) mod gpu_map_mode;
pub(crate) mod gpu_object_base;
pub(crate) mod gpu_out_of_memory_error;
pub(crate) mod gpu_pipeline_error;
pub(crate) mod gpu_pipeline_layout;
pub(crate) mod gpu_query_set;
pub(crate) mod gpu_queue;
pub(crate) mod gpu_render_bundle;
pub(crate) mod gpu_render_bundle_encoder;
pub(crate) mod gpu_render_pass_encoder;
pub(crate) mod gpu_render_pipeline;
pub(crate) mod gpu_sampler;
pub(crate) mod gpu_shader_module;
pub(crate) mod gpu_shader_stage;
pub(crate) mod gpu_supported_features;
pub(crate) mod gpu_supported_limits;
pub(crate) mod gpu_texture;
pub(crate) mod gpu_texture_usage;
pub(crate) mod gpu_texture_view;
pub(crate) mod gpu_uncaptured_error_event;
pub(crate) mod gpu_validation_error;
pub(crate) mod navigator_gpu;
pub(crate) mod wgsl_language_features;

use core::cell::RefCell;

use libjs_rust::api::{
    CellRoot, EmbedderCell, EmbedderClass, EmbedderValue, Gc, PrimitiveString, Realm, Trace, Value, Vm,
};

use crate::bindings::conversions::UsvString;
use crate::bindings::interface::with_temporary_execution_context_and_callbacks;
use crate::bindings::world::StoredPromise;

/// Mutable `GPUObjectBase.label` slot shared across all WebGPU interfaces implementing `GPUObjectBase`.
pub(crate) struct LabelSlot(RefCell<UsvString>);

impl Default for LabelSlot {
    fn default() -> Self {
        Self(RefCell::new(UsvString::from_ascii(b"")))
    }
}

impl LabelSlot {
    pub(crate) fn new(initial: &UsvString) -> Self {
        Self(RefCell::new(initial.clone()))
    }

    pub(crate) fn get(&self) -> UsvString {
        self.0.borrow().clone()
    }

    pub(crate) fn set(&self, value: UsvString) {
        *self.0.borrow_mut() = value;
    }
}

/// Detach key attached to `ArrayBuffer`s returned by `GPUBuffer.getMappedRange()`, preventing `structuredClone`
/// transfer (`TypeError`) while allowing `unmap()` / `destroy()` to detach them cleanly per W3C WebGPU §6.2.
pub(crate) fn webgpu_detach_key(vm: &Vm) -> Value {
    Value::from_string(PrimitiveString::create_from_utf8(vm, "WebGPU.GPUBuffer"))
}

/// Run an asynchronous WebGPU promise/event settlement step in `realm` and drain microtasks immediately when invoked
/// from a top-level IPC wakeup on `Core::EventLoop`.
pub(crate) fn settle_in_webgpu_realm(realm: Gc<Realm>, f: impl FnOnce(&Vm)) {
    let vm = Vm::of_this_thread();
    if vm.current_realm().is_some() {
        f(vm);
    } else {
        with_temporary_execution_context_and_callbacks(realm, || {
            f(Vm::of_this_thread());
        });
    }
}

#[derive(Trace)]
struct RootedPromiseHolder(StoredPromise);

static ROOTED_PROMISE_CLASS: EmbedderClass<RootedPromiseHolder> = EmbedderClass::new("WebGpuRootedPromise");

impl EmbedderValue for RootedPromiseHolder {
    const CLASS: &'static EmbedderClass<Self> = &ROOTED_PROMISE_CLASS;
}

/// GC-rooted wrapper around `StoredPromise` for pending `WebGpuClient` IPC callbacks stored on the Rust heap.
pub(crate) struct RootedPromise {
    root: CellRoot<EmbedderCell<RootedPromiseHolder>>,
}

impl RootedPromise {
    pub(crate) fn new(vm: &Vm, promise: StoredPromise) -> Self {
        let cell = ROOTED_PROMISE_CLASS.allocate(vm, |_| RootedPromiseHolder(promise));
        Self {
            root: CellRoot::new(cell),
        }
    }

    pub(crate) fn settle(self, f: impl FnOnce(&Vm, StoredPromise)) {
        let promise = self.root.cell().0;
        let realm = promise.realm();
        settle_in_webgpu_realm(realm, |vm| {
            f(vm, promise);
        });
    }
}

/// Drop guard attached to GC-managed WebGPU wrapper structs so server-side handles and `wgpu` objects are reclaimed
/// once the JS wrapper is swept.
pub(crate) struct ResourceReleaseGuard {
    client_generation: u64,
    kind: libwebgpu_wire::ResourceKind,
    id: core::cell::Cell<u64>,
}

impl ResourceReleaseGuard {
    pub(crate) fn new(client_generation: u64, kind: libwebgpu_wire::ResourceKind, id: u64) -> Self {
        Self {
            client_generation,
            kind,
            id: core::cell::Cell::new(id),
        }
    }
}

impl Drop for ResourceReleaseGuard {
    fn drop(&mut self) {
        let id = self.id.get();
        if id != 0 {
            libwebgpu_client::WebGpuClient::queue_release_for_generation(self.client_generation, self.kind, id);
        }
    }
}

/// GC-traced handle to any WebGPU resource referenced by an open encoder, unsubmitted command buffer, or render bundle.
#[derive(Clone, Trace)]
pub(crate) enum ReferencedGpuObject {
    Buffer(crate::bindings::interface::Ref<gpu_buffer::GPUBuffer>),
    Texture(crate::bindings::interface::Ref<gpu_texture::GPUTexture>),
    TextureView(crate::bindings::interface::Ref<gpu_texture_view::GPUTextureView>),
    BindGroup(crate::bindings::interface::Ref<gpu_bind_group::GPUBindGroup>),
    RenderPipeline(crate::bindings::interface::Ref<gpu_render_pipeline::GPURenderPipeline>),
    ComputePipeline(crate::bindings::interface::Ref<gpu_compute_pipeline::GPUComputePipeline>),
    RenderBundle(crate::bindings::interface::Ref<gpu_render_bundle::GPURenderBundle>),
    QuerySet(crate::bindings::interface::Ref<gpu_query_set::GPUQuerySet>),
}
