/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ak::time::Duration;
use libcore_rust::anonymous_buffer::AnonymousBuffer;
use libcore_rust::event_loop_handle::{EventLoopHandle, LoopBoundWeak, Timer};
use libipc_rust::transport::Transport;
use libipc_rust::wire::{EndpointMessage, Misbehavior};
use libwebgpu_wire::{
    AdapterId, AdapterSummary, BindGroupEntryDesc, BindGroupId, BindGroupLayoutEntryDesc, BindGroupLayoutId, BufferId,
    CommandBufferId, CompilationMessageKind, CompilationMessageRecord, ComputePipelineDesc, ComputePipelineId,
    DeviceId, DeviceLostReason, EncodedCommandBuffer, ErrorFilter, Extent3D, GpuErrorKind, GpuErrorPayload,
    MapAsyncStatus, MemoryQuotaConfig, PipelineLayoutId, PowerPreference, QuerySetId, QuerySetKind, QueueId,
    QueuedWriteOp, RenderBundleCreateDesc, RenderBundleId, RenderPipelineDesc, RenderPipelineId, ResourceKind,
    SamplerDesc, SamplerId, ShaderModuleId, SharedSurfaceId, SlabId, SubmitBatch, TexelCopyBufferLayoutDesc,
    TexelCopyTextureInfoDesc, TextureDesc, TextureFormat, TextureId, TextureViewDesc, TextureViewId, WebGpuLimits,
    encode_bind_group_entries, encode_bind_group_layout_entries, encode_command_buffer, encode_compute_pipeline_desc,
    encode_render_bundle_create_desc, encode_render_pipeline_desc, encode_sampler_desc, encode_submit_batch,
    encode_texture_desc, encode_texture_view_desc,
};

use crate::connection::{ServerConnection, ServerDispatcherSlot, notify_released_server, request_transport};
use crate::event_loop::current_event_loop;
use crate::ipc_types::{WebGPU_SurfaceHandle, web_gpuclient as web_gpu_client, web_gpuserver as web_gpu_server};
use crate::slabs::{INLINE_WRITE_THRESHOLD_BYTES, SharedSlabPool};

const IDLE_EXIT_DELAY_MS: i64 = 30_000;

thread_local! {
    static CLIENT: ManuallyDrop<RefCell<Option<Rc<WebGpuClient>>>> = const { ManuallyDrop::new(RefCell::new(None)) };
}
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceRequestError {
    TypeError(String),
    OperationError(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineAsyncError {
    Validation(String),
    Internal(String),
}

pub type AdapterCallback = Box<dyn FnOnce(Option<(AdapterId, AdapterSummary)>)>;
pub type DeviceCallback = Box<dyn FnOnce(Result<(DeviceId, QueueId, u32, WebGpuLimits), DeviceRequestError>)>;
pub type PopErrorScopeCallback = Box<dyn FnOnce(Result<Option<GpuErrorPayload>, String>)>;
pub type CompilationInfoCallback = Box<dyn FnOnce(Vec<CompilationMessageRecord>)>;
pub type ComputePipelineAsyncCallback = Box<dyn FnOnce(Result<(), PipelineAsyncError>)>;
pub type MapAsyncCallback = Box<dyn FnOnce(MapAsyncStatus, String)>;
pub type WorkDoneCallback = Box<dyn FnOnce()>;
pub type PresentCallback = Box<dyn FnOnce(bool)>;
pub type UncapturedErrorHandler = Box<dyn Fn(GpuErrorPayload)>;
pub type DeviceLostHandler = Box<dyn FnOnce(DeviceLostReason, String)>;

struct DeviceListeners {
    queue_id: QueueId,
    on_uncaptured_error: Option<UncapturedErrorHandler>,
    on_device_lost: Option<DeviceLostHandler>,
}

struct PendingDeviceEntry {
    device_id: DeviceId,
    queue_id: QueueId,
    callback: DeviceCallback,
}

pub struct WebGpuClient {
    connection: Arc<ServerConnection>,
    dispatcher: ServerDispatcherSlot,
    has_died: Cell<bool>,
    creation_event_loop: EventLoopHandle,
    generation: u64,
    next_id: Cell<u64>,

    slabs: RefCell<SharedSlabPool>,
    pending_queue_writes: RefCell<HashMap<QueueId, Vec<QueuedWriteOp>>>,
    transient_slabs_after_flush: RefCell<HashMap<QueueId, Vec<SlabId>>>,
    pending_releases: RefCell<Vec<(u8, u64)>>,

    devices: RefCell<HashMap<DeviceId, DeviceListeners>>,
    pending_adapters: RefCell<HashMap<u64, (AdapterId, AdapterCallback)>>,
    pending_devices: RefCell<HashMap<u64, PendingDeviceEntry>>,
    pending_pop_scopes: RefCell<HashMap<u64, PopErrorScopeCallback>>,
    pending_compilations: RefCell<HashMap<u64, CompilationInfoCallback>>,
    pending_pipelines: RefCell<HashMap<u64, ComputePipelineAsyncCallback>>,
    pending_maps: RefCell<HashMap<u64, (BufferId, MapAsyncCallback)>>,
    pending_work_done: RefCell<HashMap<u64, WorkDoneCallback>>,
    pending_presents: RefCell<HashMap<u64, PresentCallback>>,

    idle_timer: RefCell<Option<Timer>>,
}

impl WebGpuClient {
    /// Lazily connect this JS agent thread (Window or Dedicated Worker) to its isolated `ladybird-webgpu` helper.
    pub fn acquire() -> Result<Rc<Self>, String> {
        if let Some(existing) = CLIENT.with(|slot| slot.borrow().clone())
            && !existing.has_died.get()
            && existing.is_open()
        {
            return Ok(existing);
        }

        let transport = request_transport()?;
        let client = Self::new(transport);
        CLIENT.with(|slot| *slot.borrow_mut() = Some(Rc::clone(&client)));
        client.update_idle_timer();
        Ok(client)
    }

    /// Return the already-connected client of this thread if live, without spawning a helper process.
    pub fn try_current() -> Option<Rc<Self>> {
        CLIENT.with(|slot| {
            slot.borrow()
                .as_ref()
                .filter(|c| !c.has_died.get() && c.is_open())
                .cloned()
        })
    }

    pub fn forget_client_of_this_thread() {
        let taken = CLIENT.with(|slot| slot.borrow_mut().take());
        if let Some(client) = taken {
            client.dispatcher.close();
            notify_released_server();
        }
    }

    fn new(transport: Transport) -> Rc<Self> {
        let creation_event_loop = current_event_loop();
        Rc::new_cyclic(|weak_self: &Weak<Self>| {
            let loop_weak = LoopBoundWeak::new(creation_event_loop.clone(), weak_self.clone());
            let (connection, dispatcher) = ServerDispatcherSlot::connect(transport, move || {
                loop_weak.post(|client| client.dispatch());
            });
            Self {
                connection,
                dispatcher,
                has_died: Cell::new(false),
                creation_event_loop,
                generation: NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
                next_id: Cell::new(1),
                slabs: RefCell::new(SharedSlabPool::new()),
                pending_queue_writes: RefCell::new(HashMap::new()),
                transient_slabs_after_flush: RefCell::new(HashMap::new()),
                pending_releases: RefCell::new(Vec::new()),
                devices: RefCell::new(HashMap::new()),
                pending_adapters: RefCell::new(HashMap::new()),
                pending_devices: RefCell::new(HashMap::new()),
                pending_pop_scopes: RefCell::new(HashMap::new()),
                pending_compilations: RefCell::new(HashMap::new()),
                pending_pipelines: RefCell::new(HashMap::new()),
                pending_maps: RefCell::new(HashMap::new()),
                pending_work_done: RefCell::new(HashMap::new()),
                pending_presents: RefCell::new(HashMap::new()),
                idle_timer: RefCell::new(None),
            }
        })
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn is_open(&self) -> bool {
        self.connection.is_open()
    }

    pub fn allocate_id(&self) -> u64 {
        let id = self.next_id.get();
        self.next_id.set(id.wrapping_add(1).max(1));
        id
    }

    /// Queue a WebGPU resource ID whose JS wrapper was garbage-collected for batched server-side reclamation.
    ///
    /// Safe to call from a GC `Drop` handler: never performs IPC or panics on `RefCell` contention.
    pub fn queue_release_resource(&self, kind: ResourceKind, id: u64) {
        if id == 0 || self.has_died.get() {
            return;
        }
        if let Ok(mut pending) = self.pending_releases.try_borrow_mut() {
            pending.push((kind as u8, id));
        }
    }

    pub fn queue_release_for_generation(client_generation: u64, kind: ResourceKind, id: u64) {
        if id == 0 || client_generation == 0 {
            return;
        }
        let _ = CLIENT.try_with(|slot| {
            if let Ok(guard) = slot.try_borrow()
                && let Some(client) = guard.as_ref()
                && client.generation() == client_generation
            {
                client.queue_release_resource(kind, id);
            }
        });
    }

    pub fn flush_pending_releases(&self) {
        if !self.is_open() {
            return;
        }
        let Ok(mut pending_ref) = self.pending_releases.try_borrow_mut() else {
            return;
        };
        if pending_ref.is_empty() {
            return;
        }
        let entries = core::mem::take(&mut *pending_ref);
        drop(pending_ref);

        let mut kinds = Vec::with_capacity(entries.len());
        let mut ids = Vec::with_capacity(entries.len());
        for (kind, id) in entries {
            if kind == ResourceKind::Buffer as u8
                && let Ok(mut slabs) = self.slabs.try_borrow_mut()
            {
                slabs.release_buffer_readback(BufferId(id), |sid| self.send_unregister_slab(sid));
            }
            kinds.push(kind);
            ids.push(id);
        }
        self.post(web_gpu_server::messages::ReleaseResources { kinds, ids });
    }

    fn flush_pending_releases_if_large(&self) {
        if self.pending_releases.try_borrow().is_ok_and(|p| p.len() >= 256) {
            self.flush_pending_releases();
        }
    }

    fn post<M: EndpointMessage<Endpoint = web_gpu_server::Endpoint>>(&self, message: M) {
        let _ = self.connection.post(message);
    }

    fn dispatch(self: &Rc<Self>) {
        let mut handler = MessagesFromServer {
            client: Rc::clone(self),
        };
        self.dispatcher.dispatch_arrived(&mut handler);
    }

    pub fn shutdown(self: &Rc<Self>) {
        if self.has_died.replace(true) {
            return;
        }
        self.dispatcher.close();
        self.die();
    }

    fn die(self: &Rc<Self>) {
        let _keep_alive = Rc::clone(self);
        let removed_current = CLIENT.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.as_ref().is_some_and(|c| Rc::ptr_eq(c, self)) {
                return slot.take();
            }
            None
        });
        if removed_current.is_some() {
            notify_released_server();
        }
        drop(removed_current);

        if let Some(timer) = self.idle_timer.borrow_mut().take() {
            timer.stop();
        }

        self.pending_queue_writes.borrow_mut().clear();
        self.transient_slabs_after_flush.borrow_mut().clear();

        // 1. Fulfill pending adapter requests with `None` per WebGPU §5.1 (graceful null adapter when GPU unavailable).
        for (_, (_, cb)) in std::mem::take(&mut *self.pending_adapters.borrow_mut()) {
            cb(None);
        }

        // 2. Reject pending `requestDevice` promises with OperationError and clean up pre-registered listeners.
        let pending_devs = std::mem::take(&mut *self.pending_devices.borrow_mut());
        for (_, entry) in pending_devs {
            self.devices.borrow_mut().remove(&entry.device_id);
            (entry.callback)(Err(DeviceRequestError::OperationError(
                "WebGPU process disconnected during requestDevice()".to_owned(),
            )));
        }

        // 3. Abort all pending buffer mappings with DeviceLost status before firing device.lost.
        for (_, (_, cb)) in std::mem::take(&mut *self.pending_maps.borrow_mut()) {
            cb(MapAsyncStatus::DeviceLost, "WebGPU process lost".to_owned());
        }

        // 4. Per W3C WebGPU: on a lost device, `popErrorScope()` fulfills with `null`, `getCompilationInfo()` fulfills,
        //    and `onSubmittedWorkDone()` fulfills.
        for (_, cb) in std::mem::take(&mut *self.pending_pop_scopes.borrow_mut()) {
            cb(Ok(None));
        }
        for (_, cb) in std::mem::take(&mut *self.pending_compilations.borrow_mut()) {
            cb(Vec::new());
        }
        for (_, cb) in std::mem::take(&mut *self.pending_pipelines.borrow_mut()) {
            cb(Err(PipelineAsyncError::Internal(
                "WebGPU process lost during createComputePipelineAsync()".to_owned(),
            )));
        }
        for (_, cb) in std::mem::take(&mut *self.pending_work_done.borrow_mut()) {
            cb();
        }
        for (_, cb) in std::mem::take(&mut *self.pending_presents.borrow_mut()) {
            cb(false);
        }

        // 5. Resolve every live `device.lost` promise with `DeviceLostReason::Unknown` without crashing the tab/worker!
        let live_devices = std::mem::take(&mut *self.devices.borrow_mut());
        for (_, mut listeners) in live_devices {
            if let Some(on_lost) = listeners.on_device_lost.take() {
                on_lost(DeviceLostReason::Unknown, "WebGPU process lost".to_owned());
            }
        }
    }

    fn update_idle_timer(&self) {
        let is_idle = self.devices.borrow().is_empty()
            && self.pending_adapters.borrow().is_empty()
            && self.pending_devices.borrow().is_empty()
            && self.pending_pop_scopes.borrow().is_empty()
            && self.pending_compilations.borrow().is_empty()
            && self.pending_pipelines.borrow().is_empty()
            && self.pending_maps.borrow().is_empty()
            && self.pending_work_done.borrow().is_empty()
            && self.pending_presents.borrow().is_empty();

        if !is_idle {
            if let Some(timer) = self.idle_timer.borrow().as_ref() {
                timer.stop();
            }
            return;
        }

        let mut idle_timer = self.idle_timer.borrow_mut();
        let timer = idle_timer.get_or_insert_with(|| {
            let generation = self.generation;
            Timer::create_single_shot(
                self.creation_event_loop.clone(),
                Duration::from_milliseconds(IDLE_EXIT_DELAY_MS),
                move || {
                    let forgotten = CLIENT.with(|slot| {
                        let mut slot = slot.borrow_mut();
                        if slot.as_ref().is_some_and(|c| c.generation == generation) {
                            return slot.take();
                        }
                        None
                    });
                    if let Some(c) = forgotten {
                        c.dispatcher.close();
                        notify_released_server();
                    }
                },
            )
        });
        timer.restart();
    }

    fn send_register_slab(&self, slab_id: SlabId, buffer: AnonymousBuffer, writable_on_server: bool) {
        self.post(web_gpu_server::messages::RegisterSharedSlab {
            slab_id: slab_id.0,
            buffer,
            writable_on_server,
        });
    }

    fn send_unregister_slab(&self, slab_id: SlabId) {
        self.post(web_gpu_server::messages::UnregisterSharedSlab { slab_id: slab_id.0 });
    }

    pub fn request_adapter(&self, power_preference: PowerPreference, force_fallback: bool, callback: AdapterCallback) {
        if !self.is_open() {
            callback(None);
            return;
        }
        let request_id = self.allocate_id();
        let adapter_id = AdapterId(self.allocate_id());
        self.pending_adapters
            .borrow_mut()
            .insert(request_id, (adapter_id, callback));
        self.update_idle_timer();
        self.post(web_gpu_server::messages::RequestAdapter {
            request_id,
            adapter_id: adapter_id.0,
            power_preference: power_preference as u8,
            force_fallback,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn request_device(
        &self,
        adapter_id: AdapterId,
        label: &str,
        required_features: &[String],
        required_limits: &[(String, u64)],
        on_uncaptured_error: UncapturedErrorHandler,
        on_device_lost: DeviceLostHandler,
        callback: DeviceCallback,
    ) {
        if !self.is_open() {
            callback(Err(DeviceRequestError::OperationError(
                "WebGPU connection is closed".to_owned(),
            )));
            return;
        }
        let request_id = self.allocate_id();
        let device_id = DeviceId(self.allocate_id());
        let queue_id = QueueId(self.allocate_id());

        // Pre-register listeners BEFORE posting `RequestDevice` so an already-consumed adapter's immediate
        // `DeviceLost` event is routed straight to `on_device_lost`.
        self.devices.borrow_mut().insert(
            device_id,
            DeviceListeners {
                queue_id,
                on_uncaptured_error: Some(on_uncaptured_error),
                on_device_lost: Some(on_device_lost),
            },
        );
        self.pending_devices.borrow_mut().insert(
            request_id,
            PendingDeviceEntry {
                device_id,
                queue_id,
                callback,
            },
        );
        self.update_idle_timer();

        let required_features_wire = required_features.iter().map(|s| s.as_str().into()).collect();
        let mut required_limit_names = Vec::with_capacity(required_limits.len());
        let mut required_limit_values = Vec::with_capacity(required_limits.len());
        for (k, v) in required_limits {
            required_limit_names.push(k.as_str().into());
            required_limit_values.push(*v);
        }

        self.post(web_gpu_server::messages::RequestDevice {
            request_id,
            adapter_id: adapter_id.0,
            device_id: device_id.0,
            queue_id: queue_id.0,
            label: label.into(),
            required_features: required_features_wire,
            required_limit_names,
            required_limit_values,
        });
    }

    pub fn destroy_device(&self, device_id: DeviceId) {
        self.flush_all_pending_writes();
        let queue_id = self.devices.borrow().get(&device_id).map(|d| d.queue_id);
        if let Some(qid) = queue_id {
            self.pending_queue_writes.borrow_mut().remove(&qid);
            if let Some(retired) = self.transient_slabs_after_flush.borrow_mut().remove(&qid) {
                for sid in retired {
                    self.send_unregister_slab(sid);
                }
            }
        }
        self.slabs
            .borrow_mut()
            .release_device_readbacks(device_id, |sid| self.send_unregister_slab(sid));
        self.post(web_gpu_server::messages::DestroyDevice { device_id: device_id.0 });
    }

    pub fn force_lose_device_for_testing(&self, device_id: DeviceId, message: &str) {
        self.post(web_gpu_server::messages::ForceLoseDeviceForTesting {
            device_id: device_id.0,
            message: message.into(),
        });
    }

    pub fn set_client_quota(&self, config: MemoryQuotaConfig) {
        self.post(web_gpu_server::messages::SetClientQuota {
            max_device_bytes: config.max_device_bytes,
            max_client_gpu_bytes: config.max_client_gpu_bytes,
            max_client_slab_bytes: config.max_client_slab_bytes,
            max_in_flight_ops: config.max_in_flight_ops,
        });
    }

    pub fn push_error_scope(&self, device_id: DeviceId, filter: ErrorFilter) {
        self.post(web_gpu_server::messages::PushErrorScope {
            device_id: device_id.0,
            filter: filter as u8,
        });
    }

    pub fn pop_error_scope(&self, device_id: DeviceId, callback: PopErrorScopeCallback) {
        if !self.is_open() {
            callback(Ok(None));
            return;
        }
        let request_id = self.allocate_id();
        self.pending_pop_scopes.borrow_mut().insert(request_id, callback);
        self.update_idle_timer();
        self.post(web_gpu_server::messages::PopErrorScope {
            request_id,
            device_id: device_id.0,
        });
    }

    pub fn create_buffer(
        &self,
        device_id: DeviceId,
        label: &str,
        size: u64,
        usage: u32,
        mapped_at_creation: bool,
    ) -> BufferId {
        let buffer_id = BufferId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateBuffer {
            device_id: device_id.0,
            buffer_id: buffer_id.0,
            label: label.into(),
            size,
            usage,
            mapped_at_creation,
        });
        self.flush_pending_releases_if_large();
        buffer_id
    }

    /// Stage a `queue.writeBuffer` payload into the pending batch for `queue_id` (using inline wire bytes for small
    /// uniform writes `<= 1 KiB` and reusable 16 MiB `AnonymousBuffer` shared-memory rings for bulk tensors/KV DMA).
    pub fn queue_write_buffer(
        &self,
        queue_id: QueueId,
        buffer_id: BufferId,
        buffer_offset: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        if bytes.len() <= INLINE_WRITE_THRESHOLD_BYTES {
            self.pending_queue_writes
                .borrow_mut()
                .entry(queue_id)
                .or_default()
                .push(QueuedWriteOp::Inline {
                    buffer_id,
                    buffer_offset,
                    bytes: bytes.to_vec(),
                });
            return Ok(());
        }

        let staged = self.slabs.borrow_mut().stage_upload_bytes(
            bytes,
            |sid, buf, writable| self.send_register_slab(sid, buf, writable),
            |sid| self.send_unregister_slab(sid),
            || self.flush_pending_writes(queue_id),
        )?;

        self.pending_queue_writes
            .borrow_mut()
            .entry(queue_id)
            .or_default()
            .push(QueuedWriteOp::FromSlab {
                buffer_id,
                buffer_offset,
                slab_id: staged.slab_id,
                slab_offset: staged.slab_offset,
                size: bytes.len() as u64,
            });

        if let Some(transient) = staged.transient_slab_to_retire {
            self.transient_slabs_after_flush
                .borrow_mut()
                .entry(queue_id)
                .or_default()
                .push(transient);
            // Flush immediately so large (> 32 MiB) one-shot weight slabs are consumed and retired promptly.
            self.flush_pending_writes(queue_id);
        }
        Ok(())
    }

    /// Flush any queued `writeBuffer` operations on all queues so pending writes execute before buffer/device destroy.
    pub fn flush_all_pending_writes(&self) {
        let queue_ids: Vec<QueueId> = self.pending_queue_writes.borrow().keys().copied().collect();
        for qid in queue_ids {
            self.flush_pending_writes(qid);
        }
    }

    /// Flush any queued `writeBuffer` operations on `queue_id` without command buffers.
    pub fn flush_pending_writes(&self, queue_id: QueueId) {
        let writes = self
            .pending_queue_writes
            .borrow_mut()
            .remove(&queue_id)
            .unwrap_or_default();
        let retired = self
            .transient_slabs_after_flush
            .borrow_mut()
            .remove(&queue_id)
            .unwrap_or_default();
        if !writes.is_empty() {
            let batch = SubmitBatch {
                writes,
                command_buffers: Vec::new(),
                command_buffer_ids: Vec::new(),
            };
            self.post(web_gpu_server::messages::SubmitBatch {
                queue_id: queue_id.0,
                encoded_batch: encode_submit_batch(&batch),
            });
        }
        for sid in retired {
            self.send_unregister_slab(sid);
        }
    }

    pub fn finish_command_encoder(&self, device_id: DeviceId, encoded: &EncodedCommandBuffer) -> CommandBufferId {
        let id = CommandBufferId(self.allocate_id());
        self.post(web_gpu_server::messages::FinishCommandEncoder {
            device_id: device_id.0,
            command_buffer_id: id.0,
            encoded_command_buffer: encode_command_buffer(encoded),
        });
        id
    }

    /// Submit all queued `writeBuffer` operations followed by finished `command_buffer_ids` in one IPC `SubmitBatch`.
    pub fn submit_finished_command_buffers(&self, queue_id: QueueId, command_buffer_ids: Vec<CommandBufferId>) {
        let writes = self
            .pending_queue_writes
            .borrow_mut()
            .remove(&queue_id)
            .unwrap_or_default();
        let retired = self
            .transient_slabs_after_flush
            .borrow_mut()
            .remove(&queue_id)
            .unwrap_or_default();
        let batch = SubmitBatch {
            writes,
            command_buffers: Vec::new(),
            command_buffer_ids,
        };
        self.post(web_gpu_server::messages::SubmitBatch {
            queue_id: queue_id.0,
            encoded_batch: encode_submit_batch(&batch),
        });
        for sid in retired {
            self.send_unregister_slab(sid);
        }
        self.flush_pending_releases();
    }

    /// Submit all queued `writeBuffer` operations followed by `command_buffers` in one single IPC `SubmitBatch`!
    pub fn submit_command_buffers(&self, queue_id: QueueId, command_buffers: Vec<EncodedCommandBuffer>) {
        let writes = self
            .pending_queue_writes
            .borrow_mut()
            .remove(&queue_id)
            .unwrap_or_default();
        let retired = self
            .transient_slabs_after_flush
            .borrow_mut()
            .remove(&queue_id)
            .unwrap_or_default();
        let batch = SubmitBatch {
            writes,
            command_buffers,
            command_buffer_ids: Vec::new(),
        };
        self.post(web_gpu_server::messages::SubmitBatch {
            queue_id: queue_id.0,
            encoded_batch: encode_submit_batch(&batch),
        });
        for sid in retired {
            self.send_unregister_slab(sid);
        }
        self.flush_pending_releases();
    }

    pub fn on_submitted_work_done(&self, queue_id: QueueId, callback: WorkDoneCallback) {
        if !self.is_open() {
            callback();
            return;
        }
        self.flush_pending_writes(queue_id);
        let request_id = self.allocate_id();
        self.pending_work_done.borrow_mut().insert(request_id, callback);
        self.update_idle_timer();
        self.post(web_gpu_server::messages::OnSubmittedWorkDone {
            request_id,
            queue_id: queue_id.0,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn map_buffer_async(
        &self,
        device_id: DeviceId,
        queue_id: QueueId,
        buffer_id: BufferId,
        buffer_size: u64,
        mode: u32,
        offset: u64,
        size: u64,
        callback: MapAsyncCallback,
    ) {
        if !self.is_open() {
            callback(MapAsyncStatus::DeviceLost, "WebGPU connection is closed".to_owned());
            return;
        }
        // Ensure any queued writeBuffer calls before mapAsync are flushed on the timeline first.
        self.flush_pending_writes(queue_id);

        let (has_slab, slab_id, slab_offset) = if size > 0 {
            match self.slabs.borrow_mut().ensure_readback_slot(
                device_id,
                buffer_id,
                buffer_size,
                |sid, buf, writable| {
                    self.send_register_slab(sid, buf, writable);
                },
            ) {
                Ok(alloc) => (true, alloc.slab_id.0, alloc.slab_offset + offset),
                Err(err) => {
                    callback(MapAsyncStatus::ValidationError, err);
                    return;
                }
            }
        } else {
            (false, 0, 0)
        };

        let request_id = self.allocate_id();
        self.pending_maps.borrow_mut().insert(request_id, (buffer_id, callback));
        self.update_idle_timer();
        self.post(web_gpu_server::messages::MapBufferAsync {
            request_id,
            buffer_id: buffer_id.0,
            mode,
            offset,
            size,
            has_slab,
            slab_id,
            slab_offset,
        });
    }

    /// Cancel any client-side pending `mapAsync` callback for `buffer_id` when JS `unmap()` or `destroy()` aborts it
    /// synchronously with `DOMException("AbortError")`.
    pub fn cancel_pending_map_callbacks_for_buffer(&self, buffer_id: BufferId) {
        self.pending_maps.borrow_mut().retain(|_, (bid, _)| *bid != buffer_id);
        self.update_idle_timer();
    }

    pub fn read_mapped_range(&self, buffer_id: BufferId, buffer_offset: u64, dst: &mut [u8]) -> Result<(), String> {
        self.slabs.borrow().copy_from_readback(buffer_id, buffer_offset, dst)
    }

    pub fn unmap_buffer(&self, queue_id: QueueId, buffer_id: BufferId, write_flush: Option<(u64, &[u8])>) {
        self.cancel_pending_map_callbacks_for_buffer(buffer_id);

        let Some((buf_offset, bytes)) = write_flush.filter(|(_, b)| !b.is_empty()) else {
            self.post(web_gpu_server::messages::UnmapBuffer {
                buffer_id: buffer_id.0,
                has_slab_flush: false,
                slab_id: 0,
                slab_offset: 0,
                buf_offset: 0,
                size: 0,
                inline_flush: Vec::new(),
            });
            return;
        };

        if bytes.len() <= INLINE_WRITE_THRESHOLD_BYTES {
            self.post(web_gpu_server::messages::UnmapBuffer {
                buffer_id: buffer_id.0,
                has_slab_flush: false,
                slab_id: 0,
                slab_offset: 0,
                buf_offset,
                size: bytes.len() as u64,
                inline_flush: bytes.to_vec(),
            });
            return;
        }

        match self.slabs.borrow_mut().stage_upload_bytes(
            bytes,
            |sid, buf, writable| self.send_register_slab(sid, buf, writable),
            |sid| self.send_unregister_slab(sid),
            || self.flush_pending_writes(queue_id),
        ) {
            Ok(staged) => {
                self.post(web_gpu_server::messages::UnmapBuffer {
                    buffer_id: buffer_id.0,
                    has_slab_flush: true,
                    slab_id: staged.slab_id.0,
                    slab_offset: staged.slab_offset,
                    buf_offset,
                    size: bytes.len() as u64,
                    inline_flush: Vec::new(),
                });
                if let Some(transient) = staged.transient_slab_to_retire {
                    self.send_unregister_slab(transient);
                }
            }
            Err(_) => {
                // Fallback to inline IPC buffer if shared-memory FD quota is temporarily exhausted.
                self.post(web_gpu_server::messages::UnmapBuffer {
                    buffer_id: buffer_id.0,
                    has_slab_flush: false,
                    slab_id: 0,
                    slab_offset: 0,
                    buf_offset,
                    size: bytes.len() as u64,
                    inline_flush: bytes.to_vec(),
                });
            }
        }
    }

    /// Flush queued `writeBuffer` operations on queues that reference `buffer_id`.
    fn flush_pending_writes_for_buffer(&self, buffer_id: BufferId) {
        let queue_ids: Vec<QueueId> = self
            .pending_queue_writes
            .borrow()
            .iter()
            .filter_map(|(&qid, ops)| {
                let matches = ops.iter().any(|op| match op {
                    QueuedWriteOp::Inline { buffer_id: bid, .. }
                    | QueuedWriteOp::FromSlab { buffer_id: bid, .. } => *bid == buffer_id,
                    _ => false,
                });
                matches.then_some(qid)
            })
            .collect();
        for qid in queue_ids {
            self.flush_pending_writes(qid);
        }
    }

    pub fn destroy_buffer(&self, buffer_id: BufferId) {
        self.flush_pending_writes_for_buffer(buffer_id);
        self.cancel_pending_map_callbacks_for_buffer(buffer_id);
        self.slabs
            .borrow_mut()
            .release_buffer_readback(buffer_id, |sid| self.send_unregister_slab(sid));
        self.post(web_gpu_server::messages::DestroyBuffer { buffer_id: buffer_id.0 });
    }

    pub fn create_shader_module(&self, device_id: DeviceId, label: &str, code: &str) -> ShaderModuleId {
        let id = ShaderModuleId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateShaderModule {
            device_id: device_id.0,
            shader_module_id: id.0,
            label: label.into(),
            code: code.into(),
        });
        id
    }

    pub fn get_compilation_info(&self, shader_module_id: ShaderModuleId, callback: CompilationInfoCallback) {
        if !self.is_open() {
            callback(Vec::new());
            return;
        }
        let request_id = self.allocate_id();
        self.pending_compilations.borrow_mut().insert(request_id, callback);
        self.update_idle_timer();
        self.post(web_gpu_server::messages::GetCompilationInfo {
            request_id,
            shader_module_id: shader_module_id.0,
        });
    }

    pub fn create_bind_group_layout(
        &self,
        device_id: DeviceId,
        label: &str,
        entries: &[BindGroupLayoutEntryDesc],
    ) -> BindGroupLayoutId {
        let id = BindGroupLayoutId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateBindGroupLayout {
            device_id: device_id.0,
            layout_id: id.0,
            label: label.into(),
            encoded_entries: encode_bind_group_layout_entries(entries),
        });
        id
    }

    pub fn create_pipeline_layout(
        &self,
        device_id: DeviceId,
        label: &str,
        bind_group_layouts: &[BindGroupLayoutId],
    ) -> PipelineLayoutId {
        let id = PipelineLayoutId(self.allocate_id());
        self.post(web_gpu_server::messages::CreatePipelineLayout {
            device_id: device_id.0,
            pipeline_layout_id: id.0,
            label: label.into(),
            bind_group_layouts: bind_group_layouts.iter().map(|b| b.0).collect(),
        });
        id
    }

    pub fn create_compute_pipeline(&self, device_id: DeviceId, desc: &ComputePipelineDesc) -> ComputePipelineId {
        let id = ComputePipelineId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateComputePipeline {
            device_id: device_id.0,
            pipeline_id: id.0,
            encoded_desc: encode_compute_pipeline_desc(desc),
        });
        id
    }

    pub fn create_compute_pipeline_async(
        &self,
        device_id: DeviceId,
        desc: &ComputePipelineDesc,
        callback: ComputePipelineAsyncCallback,
    ) -> ComputePipelineId {
        let id = ComputePipelineId(self.allocate_id());
        if !self.is_open() {
            callback(Err(PipelineAsyncError::Internal(
                "WebGPU connection is closed".to_owned(),
            )));
            return id;
        }
        let request_id = self.allocate_id();
        self.pending_pipelines.borrow_mut().insert(request_id, callback);
        self.update_idle_timer();
        self.post(web_gpu_server::messages::CreateComputePipelineAsync {
            request_id,
            device_id: device_id.0,
            pipeline_id: id.0,
            encoded_desc: encode_compute_pipeline_desc(desc),
        });
        id
    }

    pub fn get_compute_pipeline_bind_group_layout(
        &self,
        pipeline_id: ComputePipelineId,
        group_index: u32,
    ) -> BindGroupLayoutId {
        let out_id = BindGroupLayoutId(self.allocate_id());
        self.post(web_gpu_server::messages::GetComputePipelineBindGroupLayout {
            pipeline_id: pipeline_id.0,
            group_index,
            out_layout_id: out_id.0,
        });
        out_id
    }

    pub fn create_bind_group(
        &self,
        device_id: DeviceId,
        label: &str,
        layout_id: BindGroupLayoutId,
        entries: &[BindGroupEntryDesc],
    ) -> BindGroupId {
        let id = BindGroupId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateBindGroup {
            device_id: device_id.0,
            bind_group_id: id.0,
            label: label.into(),
            layout_id: layout_id.0,
            encoded_entries: encode_bind_group_entries(entries),
        });
        self.flush_pending_releases_if_large();
        id
    }

    pub fn create_query_set(&self, device_id: DeviceId, label: &str, kind: QuerySetKind, count: u32) -> QuerySetId {
        let id = QuerySetId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateQuerySet {
            device_id: device_id.0,
            query_set_id: id.0,
            label: label.into(),
            kind: kind as u8,
            count,
        });
        id
    }

    pub fn destroy_query_set(&self, query_set_id: QuerySetId) {
        self.post(web_gpu_server::messages::DestroyQuerySet {
            query_set_id: query_set_id.0,
        });
    }

    pub fn create_texture(&self, device_id: DeviceId, desc: &TextureDesc) -> TextureId {
        let id = TextureId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateTexture {
            device_id: device_id.0,
            texture_id: id.0,
            encoded_desc: encode_texture_desc(desc),
        });
        self.flush_pending_releases_if_large();
        id
    }

    pub fn destroy_texture(&self, texture_id: TextureId) {
        self.post(web_gpu_server::messages::DestroyTexture {
            texture_id: texture_id.0,
        });
    }

    pub fn create_texture_view(&self, texture_id: TextureId, desc: &TextureViewDesc) -> TextureViewId {
        let id = TextureViewId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateTextureView {
            texture_id: texture_id.0,
            view_id: id.0,
            encoded_desc: encode_texture_view_desc(desc),
        });
        self.flush_pending_releases_if_large();
        id
    }

    pub fn create_sampler(&self, device_id: DeviceId, desc: &SamplerDesc) -> SamplerId {
        let id = SamplerId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateSampler {
            device_id: device_id.0,
            sampler_id: id.0,
            encoded_desc: encode_sampler_desc(desc),
        });
        id
    }

    pub fn create_render_pipeline(&self, device_id: DeviceId, desc: &RenderPipelineDesc) -> RenderPipelineId {
        let id = RenderPipelineId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateRenderPipeline {
            device_id: device_id.0,
            pipeline_id: id.0,
            encoded_desc: encode_render_pipeline_desc(desc),
        });
        id
    }

    pub fn create_render_pipeline_async(
        &self,
        device_id: DeviceId,
        desc: &RenderPipelineDesc,
        callback: ComputePipelineAsyncCallback,
    ) -> RenderPipelineId {
        let id = RenderPipelineId(self.allocate_id());
        if !self.is_open() {
            callback(Err(PipelineAsyncError::Internal(
                "WebGPU connection is closed".to_owned(),
            )));
            return id;
        }
        let request_id = self.allocate_id();
        self.pending_pipelines.borrow_mut().insert(request_id, callback);
        self.update_idle_timer();
        self.post(web_gpu_server::messages::CreateRenderPipelineAsync {
            request_id,
            device_id: device_id.0,
            pipeline_id: id.0,
            encoded_desc: encode_render_pipeline_desc(desc),
        });
        id
    }

    pub fn get_render_pipeline_bind_group_layout(
        &self,
        pipeline_id: RenderPipelineId,
        group_index: u32,
    ) -> BindGroupLayoutId {
        let out_id = BindGroupLayoutId(self.allocate_id());
        self.post(web_gpu_server::messages::GetRenderPipelineBindGroupLayout {
            pipeline_id: pipeline_id.0,
            group_index,
            out_layout_id: out_id.0,
        });
        out_id
    }

    pub fn create_render_bundle(&self, device_id: DeviceId, desc: &RenderBundleCreateDesc) -> RenderBundleId {
        let id = RenderBundleId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateRenderBundle {
            device_id: device_id.0,
            bundle_id: id.0,
            encoded_bundle: encode_render_bundle_create_desc(desc),
        });
        id
    }

    pub fn write_texture(
        &self,
        queue_id: QueueId,
        destination: TexelCopyTextureInfoDesc,
        data: &[u8],
        layout: TexelCopyBufferLayoutDesc,
        size: Extent3D,
    ) {
        if !self.is_open() {
            return;
        }
        if data.len() <= INLINE_WRITE_THRESHOLD_BYTES {
            self.pending_queue_writes
                .borrow_mut()
                .entry(queue_id)
                .or_default()
                .push(QueuedWriteOp::WriteTextureInline {
                    destination,
                    data: data.to_vec(),
                    layout,
                    size,
                });
            return;
        }
        let Ok(staged) = self.slabs.borrow_mut().stage_upload_bytes(
            data,
            |sid, buf, writable| self.send_register_slab(sid, buf, writable),
            |sid| self.send_unregister_slab(sid),
            || self.flush_pending_writes(queue_id),
        ) else {
            return;
        };

        self.pending_queue_writes
            .borrow_mut()
            .entry(queue_id)
            .or_default()
            .push(QueuedWriteOp::WriteTextureSlab {
                destination,
                slab_id: staged.slab_id,
                slab_offset: staged.slab_offset,
                byte_len: data.len() as u64,
                layout,
                size,
            });

        if let Some(transient) = staged.transient_slab_to_retire {
            self.transient_slabs_after_flush
                .borrow_mut()
                .entry(queue_id)
                .or_default()
                .push(transient);
            self.flush_pending_writes(queue_id);
        }
    }

    #[cfg(target_os = "macos")]
    pub fn register_shared_surface_iosurface(
        &self,
        mach_port_name: u32,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        format: TextureFormat,
    ) -> SharedSurfaceId {
        let surface_id = SharedSurfaceId(self.allocate_id());
        let port = libipc_rust::mach::MachPort::adopt(mach_port_name, libipc_rust::mach::PortRight::Send);
        self.post(web_gpu_server::messages::RegisterSharedSurface {
            surface_id: surface_id.0,
            surface: WebGPU_SurfaceHandle::IOSurface(port),
            width,
            height,
            bytes_per_row,
            format: format as u8,
        });
        surface_id
    }

    pub fn register_shared_surface_slab(
        &self,
        buffer: AnonymousBuffer,
        width: u32,
        height: u32,
        bytes_per_row: u32,
        format: TextureFormat,
    ) -> SharedSurfaceId {
        let surface_id = SharedSurfaceId(self.allocate_id());
        let slab_id = self.allocate_id();
        self.post(web_gpu_server::messages::RegisterSharedSurface {
            surface_id: surface_id.0,
            surface: WebGPU_SurfaceHandle::SharedSlab { slab_id, buffer },
            width,
            height,
            bytes_per_row,
            format: format as u8,
        });
        surface_id
    }

    pub fn unregister_shared_surface(&self, surface_id: SharedSurfaceId) {
        self.post(web_gpu_server::messages::UnregisterSharedSurface {
            surface_id: surface_id.0,
        });
    }

    pub fn create_canvas_texture(
        &self,
        device_id: DeviceId,
        surface_id: SharedSurfaceId,
        desc: &TextureDesc,
    ) -> TextureId {
        let id = TextureId(self.allocate_id());
        self.post(web_gpu_server::messages::CreateCanvasTexture {
            device_id: device_id.0,
            texture_id: id.0,
            surface_id: surface_id.0,
            encoded_desc: encode_texture_desc(desc),
        });
        id
    }

    pub fn present_canvas_texture(
        &self,
        device_id: DeviceId,
        texture_id: TextureId,
        surface_id: SharedSurfaceId,
        callback: PresentCallback,
    ) {
        if !self.is_open() {
            callback(false);
            return;
        }
        self.flush_all_pending_writes();
        let request_id = self.allocate_id();
        self.pending_presents.borrow_mut().insert(request_id, callback);
        self.update_idle_timer();
        self.post(web_gpu_server::messages::PresentCanvasTexture {
            request_id,
            device_id: device_id.0,
            texture_id: texture_id.0,
            surface_id: surface_id.0,
        });
        self.flush_pending_releases();
    }

    pub fn sync_canvas_surface_for_readback(
        &self,
        device_id: DeviceId,
        texture_id: TextureId,
        surface_id: SharedSurfaceId,
    ) -> bool {
        if !self.is_open() {
            return false;
        }
        self.flush_all_pending_writes();
        self.connection
            .request(web_gpu_server::messages::SyncCanvasSurfaceForReadback {
                device_id: device_id.0,
                texture_id: texture_id.0,
                surface_id: surface_id.0,
            })
            .is_ok_and(|reply| reply.ok)
    }
}

struct MessagesFromServer {
    client: Rc<WebGpuClient>,
}

impl web_gpu_client::Handler for MessagesFromServer {
    fn adapter_response(&mut self, msg: web_gpu_client::messages::AdapterResponse) -> Result<(), Misbehavior> {
        let Some((adapter_id, cb)) = self.client.pending_adapters.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        self.client.update_idle_timer();
        if !msg.found {
            cb(None);
            return Ok(());
        }
        let limits = WebGpuLimits::deserialize_from_u64_slice(&msg.limits).unwrap_or_default();
        let summary = AdapterSummary {
            vendor: msg.vendor.into_string().unwrap_or_default(),
            architecture: msg.architecture.into_string().unwrap_or_default(),
            device: msg.device.into_string().unwrap_or_default(),
            description: msg.description.into_string().unwrap_or_default(),
            backend_name: String::new(),
            subgroup_min_size: msg.subgroup_min_size,
            subgroup_max_size: msg.subgroup_max_size,
            is_fallback_adapter: msg.is_fallback_adapter,
            features_mask: msg.features_mask,
            limits,
        };
        cb(Some((adapter_id, summary)));
        Ok(())
    }

    fn device_response(&mut self, msg: web_gpu_client::messages::DeviceResponse) -> Result<(), Misbehavior> {
        let Some(entry) = self.client.pending_devices.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        let err_str = msg.error_message.into_string().unwrap_or_default();
        match msg.status {
            0 => {
                let limits = WebGpuLimits::deserialize_from_u64_slice(&msg.limits).unwrap_or_default();
                self.client.update_idle_timer();
                (entry.callback)(Ok((entry.device_id, entry.queue_id, msg.features_mask, limits)));
            }
            1 => {
                self.client.devices.borrow_mut().remove(&entry.device_id);
                self.client.update_idle_timer();
                (entry.callback)(Err(DeviceRequestError::TypeError(err_str)));
            }
            _ => {
                self.client.devices.borrow_mut().remove(&entry.device_id);
                self.client.update_idle_timer();
                (entry.callback)(Err(DeviceRequestError::OperationError(err_str)));
            }
        }
        Ok(())
    }

    fn pop_error_scope_response(
        &mut self,
        msg: web_gpu_client::messages::PopErrorScopeResponse,
    ) -> Result<(), Misbehavior> {
        let Some(cb) = self.client.pending_pop_scopes.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        self.client.update_idle_timer();
        let message = msg.error_message.into_string().unwrap_or_default();
        match msg.status {
            0 => cb(Ok(None)),
            1 => {
                let kind = GpuErrorKind::from_u8(msg.error_kind);
                cb(Ok(Some(GpuErrorPayload { kind, message })));
            }
            _ => cb(Err(message)),
        }
        Ok(())
    }

    fn compilation_info_response(
        &mut self,
        msg: web_gpu_client::messages::CompilationInfoResponse,
    ) -> Result<(), Misbehavior> {
        let Some(cb) = self.client.pending_compilations.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        self.client.update_idle_timer();
        let count = msg.messages.len();
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let kind = match msg.kinds.get(i).copied().unwrap_or(0) {
                1 => CompilationMessageKind::Warning,
                2 => CompilationMessageKind::Info,
                _ => CompilationMessageKind::Error,
            };
            out.push(CompilationMessageRecord {
                message: msg
                    .messages
                    .get(i)
                    .and_then(|s| s.as_str().ok())
                    .unwrap_or("")
                    .to_owned(),
                kind,
                line_num: msg.line_nums.get(i).copied().unwrap_or(1),
                line_pos: msg.line_poses.get(i).copied().unwrap_or(1),
                offset: msg.offsets.get(i).copied().unwrap_or(0),
                length: msg.lengths.get(i).copied().unwrap_or(0),
            });
        }
        cb(out);
        Ok(())
    }

    fn compute_pipeline_async_response(
        &mut self,
        msg: web_gpu_client::messages::ComputePipelineAsyncResponse,
    ) -> Result<(), Misbehavior> {
        let Some(cb) = self.client.pending_pipelines.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        self.client.update_idle_timer();
        let err = msg.error_message.into_string().unwrap_or_default();
        match msg.status {
            0 => cb(Ok(())),
            1 => cb(Err(PipelineAsyncError::Validation(err))),
            _ => cb(Err(PipelineAsyncError::Internal(err))),
        }
        Ok(())
    }

    fn render_pipeline_async_response(
        &mut self,
        msg: web_gpu_client::messages::RenderPipelineAsyncResponse,
    ) -> Result<(), Misbehavior> {
        let Some(cb) = self.client.pending_pipelines.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        self.client.update_idle_timer();
        let err = msg.error_message.into_string().unwrap_or_default();
        match msg.status {
            0 => cb(Ok(())),
            1 => cb(Err(PipelineAsyncError::Validation(err))),
            _ => cb(Err(PipelineAsyncError::Internal(err))),
        }
        Ok(())
    }

    fn map_buffer_complete(&mut self, msg: web_gpu_client::messages::MapBufferComplete) -> Result<(), Misbehavior> {
        let Some((_, cb)) = self.client.pending_maps.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        self.client.update_idle_timer();
        let status = MapAsyncStatus::from_u8(msg.status);
        let err = msg.error_message.into_string().unwrap_or_default();
        cb(status, err);
        Ok(())
    }

    fn submitted_work_done(&mut self, msg: web_gpu_client::messages::SubmittedWorkDone) -> Result<(), Misbehavior> {
        let Some(cb) = self.client.pending_work_done.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        self.client.update_idle_timer();
        cb();
        Ok(())
    }

    fn canvas_texture_presented(
        &mut self,
        msg: web_gpu_client::messages::CanvasTexturePresented,
    ) -> Result<(), Misbehavior> {
        let Some(cb) = self.client.pending_presents.borrow_mut().remove(&msg.request_id) else {
            return Ok(());
        };
        self.client.update_idle_timer();
        cb(msg.ok);
        Ok(())
    }

    fn uncaptured_error(&mut self, msg: web_gpu_client::messages::UncapturedError) -> Result<(), Misbehavior> {
        let dev_id = DeviceId(msg.device_id);
        let kind = GpuErrorKind::from_u8(msg.error_kind);
        let message = msg.error_message.into_string().unwrap_or_default();
        // NB: Re-entrancy safe: borrow only briefly or invoke while not mutating `devices`.
        let devices = self.client.devices.borrow();
        if let Some(listeners) = devices.get(&dev_id)
            && let Some(handler) = &listeners.on_uncaptured_error
        {
            handler(GpuErrorPayload { kind, message });
        }
        Ok(())
    }

    fn device_lost(&mut self, msg: web_gpu_client::messages::DeviceLost) -> Result<(), Misbehavior> {
        let dev_id = DeviceId(msg.device_id);
        let reason = DeviceLostReason::from_u8(msg.reason);
        let message = msg.message.into_string().unwrap_or_default();
        let removed = self.client.devices.borrow_mut().remove(&dev_id);
        self.client
            .slabs
            .borrow_mut()
            .release_device_readbacks(dev_id, |sid| self.client.send_unregister_slab(sid));
        self.client.update_idle_timer();
        if let Some(mut listeners) = removed
            && let Some(on_lost) = listeners.on_device_lost.take()
        {
            on_lost(reason, message);
        }
        Ok(())
    }

    fn peer_disconnected(&mut self) {
        self.client.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use libipc_rust::transport::Transport;
    use libwebgpu_wire::{DeviceLostReason, PowerPreference};

    use super::WebGpuClient;
    use crate::connection::test_transport::install_next_transport;
    use crate::event_loop::testing::pump_until;
    use crate::ipc_types::{web_gpuclient as web_gpu_client, web_gpuserver as web_gpu_server};

    #[test]
    fn server_crash_resolves_device_lost_and_allows_lazy_reconnect() {
        let (client_transport, server_handle) = Transport::create_paired().unwrap();
        let server_transport = Transport::from_handle(server_handle).unwrap();
        install_next_transport(client_transport);

        let event_loop = crate::event_loop::current_event_loop();
        let (server_conn, server_disp) = libipc_rust::DispatcherSlot::<
            web_gpu_server::Endpoint,
            web_gpu_client::Endpoint,
        >::connect(server_transport, || {});

        let client = WebGpuClient::acquire().expect("initial acquire");
        let gen1 = client.generation();

        let got_adapter = Rc::new(Cell::new(None));
        let got_adapter_cb = Rc::clone(&got_adapter);
        client.request_adapter(
            PowerPreference::HighPerformance,
            false,
            Box::new(move |res| {
                got_adapter_cb.set(res.map(|(id, _)| id));
            }),
        );

        // Simulate server replying to RequestAdapter(request_id=1) and RequestDevice(request_id=3):
        let _ = server_conn.post(web_gpu_client::messages::AdapterResponse {
            request_id: 1,
            found: true,
            vendor: "apple".into(),
            architecture: "metal-3".into(),
            device: "Mock GPU".into(),
            description: "".into(),
            subgroup_min_size: 4,
            subgroup_max_size: 32,
            is_fallback_adapter: false,
            features_mask: 0,
            limits: libwebgpu_wire::WebGpuLimits::default()
                .serialize_to_u64_array()
                .to_vec(),
        });
        assert!(pump_until(|| got_adapter.get().is_some()));
        let adapter_id = got_adapter.get().unwrap();

        let lost_fired = Rc::new(Cell::new(None));
        let lost_fired_cb = Rc::clone(&lost_fired);
        let dev_ready = Rc::new(Cell::new(false));
        let dev_ready_cb = Rc::clone(&dev_ready);

        client.request_device(
            adapter_id,
            "dev0",
            &[],
            &[],
            Box::new(|_| {}),
            Box::new(move |reason, _| {
                lost_fired_cb.set(Some(reason));
            }),
            Box::new(move |res| {
                assert!(res.is_ok());
                dev_ready_cb.set(true);
            }),
        );

        let _ = server_conn.post(web_gpu_client::messages::DeviceResponse {
            request_id: 3,
            status: 0,
            features_mask: 0,
            limits: libwebgpu_wire::WebGpuLimits::default()
                .serialize_to_u64_array()
                .to_vec(),
            error_message: "".into(),
        });
        assert!(pump_until(|| dev_ready.get()));

        // Simulate abrupt helper process crash (EOF on server end of IPC socket)!
        server_disp.close();
        drop(server_disp);
        drop(server_conn);
        let _ = event_loop;

        assert!(pump_until(|| lost_fired.get().is_some()));
        assert_eq!(lost_fired.get(), Some(DeviceLostReason::Unknown));

        // Subsequent WebGpuClient::acquire() lazily connects to a fresh helper transport!
        let (client_transport2, _server_handle2) = Transport::create_paired().unwrap();
        install_next_transport(client_transport2);
        let client2 = WebGpuClient::acquire().expect("lazy reconnect acquire");
        assert_ne!(client2.generation(), gen1);

        WebGpuClient::forget_client_of_this_thread();
    }
}
