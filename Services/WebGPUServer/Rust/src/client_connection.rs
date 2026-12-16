/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

use std::cell::RefCell;
use std::rc::{Rc, Weak};
use std::sync::Arc;

use libcore_rust::event_loop_handle::{EventLoopHandle, LoopBoundWeak};
use libipc_rust::transport::Transport;
use libipc_rust::wire::Misbehavior;
use libipc_rust::{Connection, DispatcherSlot};
use libwebgpu_rust::{CreatePipelineFailure, EmptyErrorScopeStack, RequestDeviceFailure, RuntimeEvent, WebGpuRuntime};
use libwebgpu_wire::{
    AdapterId, BindGroupId, BindGroupLayoutId, BufferId, ClientId, CommandBufferId, ComputePipelineId, DeviceId,
    ErrorFilter, MemoryQuotaConfig, PipelineLayoutId, PowerPreference, QuerySetId, QuerySetKind, QueueId,
    RenderBundleId, RenderPipelineId, SamplerId, ShaderModuleId, SharedSurfaceId, SlabId, TextureFormat, TextureId,
    TextureViewId, decode_bind_group_entries, decode_bind_group_layout_entries, decode_command_buffer,
    decode_compute_pipeline_desc, decode_render_bundle_create_desc, decode_render_pipeline_desc, decode_sampler_desc,
    decode_submit_batch, decode_texture_desc, decode_texture_view_desc,
};

use crate::ipc_types::{WebGPU_SurfaceHandle, web_gpuclient as web_gpu_client, web_gpuserver as web_gpu_server};

pub type ClientOutboundConnection = Connection<web_gpu_server::Endpoint, web_gpu_client::Endpoint>;
type ClientDispatcherSlot = DispatcherSlot<web_gpu_server::Endpoint, web_gpu_client::Endpoint>;
type DisconnectCallback = Box<dyn FnOnce(ClientId)>;

pub fn dispatch_runtime_event_to_client(connection: &ClientOutboundConnection, event: RuntimeEvent) {
    match event {
        RuntimeEvent::UncapturedError { device_id, error, .. } => {
            let _ = connection.post(web_gpu_client::messages::UncapturedError {
                device_id: device_id.0,
                error_kind: error.kind as u8,
                error_message: error.message.into(),
            });
        }
        RuntimeEvent::DeviceLost {
            device_id,
            reason,
            message,
            ..
        } => {
            let _ = connection.post(web_gpu_client::messages::DeviceLost {
                device_id: device_id.0,
                reason: reason as u8,
                message: message.into(),
            });
        }
        RuntimeEvent::MapAsyncComplete {
            request_id,
            buffer_id,
            status,
            error_message,
            ..
        } => {
            let _ = connection.post(web_gpu_client::messages::MapBufferComplete {
                request_id,
                buffer_id: buffer_id.0,
                status: status as u8,
                error_message: error_message.into(),
            });
        }
        RuntimeEvent::SubmittedWorkDone { request_id, .. } => {
            let _ = connection.post(web_gpu_client::messages::SubmittedWorkDone { request_id });
        }
        RuntimeEvent::RenderPipelineAsyncComplete {
            request_id,
            status,
            error_message,
            ..
        } => {
            let _ = connection.post(web_gpu_client::messages::RenderPipelineAsyncResponse {
                request_id,
                status,
                error_message: error_message.into(),
            });
        }
        RuntimeEvent::CanvasTexturePresented { request_id, ok, .. } => {
            let _ = connection.post(web_gpu_client::messages::CanvasTexturePresented { request_id, ok });
        }
    }
}

pub struct WebGpuServerClientConnection {
    client_id: ClientId,
    connection: Arc<ClientOutboundConnection>,
    dispatcher: ClientDispatcherSlot,
    runtime: Arc<WebGpuRuntime>,
    on_disconnect: RefCell<Option<DisconnectCallback>>,
}

impl WebGpuServerClientConnection {
    pub fn construct(
        client_id: ClientId,
        transport: Transport,
        event_loop: EventLoopHandle,
        runtime: Arc<WebGpuRuntime>,
        on_disconnect: Box<dyn FnOnce(ClientId)>,
    ) -> Rc<Self> {
        Rc::new_cyclic(|weak_self: &Weak<Self>| {
            let loop_weak = LoopBoundWeak::new(event_loop, weak_self.clone());
            let (connection, dispatcher) = ClientDispatcherSlot::connect(transport, move || {
                loop_weak.post(|conn| conn.dispatch());
            });
            Self {
                client_id,
                connection,
                dispatcher,
                runtime,
                on_disconnect: RefCell::new(Some(on_disconnect)),
            }
        })
    }

    pub fn outbound(&self) -> &Arc<ClientOutboundConnection> {
        &self.connection
    }

    fn dispatch(self: &Rc<Self>) {
        let mut handler = Rc::clone(self);
        self.dispatcher.dispatch_arrived(&mut handler);
    }

    fn handle_disconnect(&self) {
        self.dispatcher.close();
        if let Some(cb) = self.on_disconnect.borrow_mut().take() {
            cb(self.client_id);
        }
    }
}

impl web_gpu_server::Handler for Rc<WebGpuServerClientConnection> {
    fn request_adapter(&mut self, msg: web_gpu_server::messages::RequestAdapter) -> Result<(), Misbehavior> {
        let summary = self.runtime.request_adapter(
            self.client_id,
            AdapterId(msg.adapter_id),
            PowerPreference::from_u8(msg.power_preference),
            msg.force_fallback,
        );
        let reply = match summary {
            Some(s) => web_gpu_client::messages::AdapterResponse {
                request_id: msg.request_id,
                found: true,
                vendor: s.vendor.into(),
                architecture: s.architecture.into(),
                device: s.device.into(),
                description: s.description.into(),
                subgroup_min_size: s.subgroup_min_size,
                subgroup_max_size: s.subgroup_max_size,
                is_fallback_adapter: s.is_fallback_adapter,
                features_mask: s.features_mask,
                limits: s.limits.serialize_to_u64_array().to_vec(),
            },
            None => web_gpu_client::messages::AdapterResponse {
                request_id: msg.request_id,
                found: false,
                vendor: "".into(),
                architecture: "".into(),
                device: "".into(),
                description: "".into(),
                subgroup_min_size: 4,
                subgroup_max_size: 32,
                is_fallback_adapter: false,
                features_mask: 0,
                limits: Vec::new(),
            },
        };
        let _ = self.connection.post(reply);
        Ok(())
    }

    fn request_device(&mut self, msg: web_gpu_server::messages::RequestDevice) -> Result<(), Misbehavior> {
        if msg.required_limit_names.len() != msg.required_limit_values.len() {
            return Err(Misbehavior("Mismatched required_limits name/value vector lengths"));
        }
        let label = msg
            .label
            .into_string()
            .map_err(|_| Misbehavior("Invalid UTF-8 label"))?;
        let mut features = Vec::with_capacity(msg.required_features.len());
        for f in msg.required_features {
            features.push(f.into_string().map_err(|_| Misbehavior("Invalid UTF-8 feature name"))?);
        }
        let mut limits_pairs = Vec::with_capacity(msg.required_limit_names.len());
        for (name, val) in msg.required_limit_names.into_iter().zip(msg.required_limit_values) {
            limits_pairs.push((
                name.into_string()
                    .map_err(|_| Misbehavior("Invalid UTF-8 limit name"))?,
                val,
            ));
        }

        let reply = match self.runtime.request_device(
            self.client_id,
            AdapterId(msg.adapter_id),
            DeviceId(msg.device_id),
            QueueId(msg.queue_id),
            &label,
            &features,
            &limits_pairs,
        ) {
            Ok((features_mask, limits)) => web_gpu_client::messages::DeviceResponse {
                request_id: msg.request_id,
                status: 0,
                features_mask,
                limits: limits.serialize_to_u64_array().to_vec(),
                error_message: "".into(),
            },
            Err(RequestDeviceFailure::TypeError(err)) => web_gpu_client::messages::DeviceResponse {
                request_id: msg.request_id,
                status: 1,
                features_mask: 0,
                limits: Vec::new(),
                error_message: err.into(),
            },
            Err(RequestDeviceFailure::OperationError(err)) => web_gpu_client::messages::DeviceResponse {
                request_id: msg.request_id,
                status: 2,
                features_mask: 0,
                limits: Vec::new(),
                error_message: err.into(),
            },
        };
        let _ = self.connection.post(reply);
        Ok(())
    }

    fn destroy_device(&mut self, msg: web_gpu_server::messages::DestroyDevice) -> Result<(), Misbehavior> {
        self.runtime.destroy_device(self.client_id, DeviceId(msg.device_id));
        Ok(())
    }

    fn force_lose_device_for_testing(
        &mut self,
        msg: web_gpu_server::messages::ForceLoseDeviceForTesting,
    ) -> Result<(), Misbehavior> {
        let reason = msg.message.into_string().unwrap_or_default();
        self.runtime
            .force_lose_device(self.client_id, DeviceId(msg.device_id), &reason);
        Ok(())
    }

    fn set_client_quota(&mut self, msg: web_gpu_server::messages::SetClientQuota) -> Result<(), Misbehavior> {
        self.runtime.set_client_quota_config(
            self.client_id,
            MemoryQuotaConfig {
                max_device_bytes: msg.max_device_bytes,
                max_client_gpu_bytes: msg.max_client_gpu_bytes,
                max_client_slab_bytes: msg.max_client_slab_bytes,
                max_in_flight_ops: msg.max_in_flight_ops,
            },
        );
        Ok(())
    }

    fn register_shared_slab(&mut self, msg: web_gpu_server::messages::RegisterSharedSlab) -> Result<(), Misbehavior> {
        if let Err(err) =
            self.runtime
                .register_shared_slab(self.client_id, SlabId(msg.slab_id), &msg.buffer, msg.writable_on_server)
        {
            ak::warnln!(
                "WebGPUServer: rejecting shared slab {} for client {}: {err}",
                msg.slab_id,
                self.client_id.0
            );
        }
        Ok(())
    }

    fn unregister_shared_slab(
        &mut self,
        msg: web_gpu_server::messages::UnregisterSharedSlab,
    ) -> Result<(), Misbehavior> {
        self.runtime.unregister_shared_slab(self.client_id, SlabId(msg.slab_id));
        Ok(())
    }

    fn push_error_scope(&mut self, msg: web_gpu_server::messages::PushErrorScope) -> Result<(), Misbehavior> {
        let Some(filter) = ErrorFilter::from_u8(msg.filter) else {
            return Err(Misbehavior("Invalid GPUErrorFilter discriminant"));
        };
        self.runtime
            .push_error_scope(self.client_id, DeviceId(msg.device_id), filter);
        Ok(())
    }

    fn pop_error_scope(&mut self, msg: web_gpu_server::messages::PopErrorScope) -> Result<(), Misbehavior> {
        let reply = match self.runtime.pop_error_scope(self.client_id, DeviceId(msg.device_id)) {
            Ok(None) => web_gpu_client::messages::PopErrorScopeResponse {
                request_id: msg.request_id,
                status: 0,
                error_kind: 0,
                error_message: "".into(),
            },
            Ok(Some(err)) => web_gpu_client::messages::PopErrorScopeResponse {
                request_id: msg.request_id,
                status: 1,
                error_kind: err.kind as u8,
                error_message: err.message.into(),
            },
            Err(EmptyErrorScopeStack) => web_gpu_client::messages::PopErrorScopeResponse {
                request_id: msg.request_id,
                status: 2,
                error_kind: 0,
                error_message: "popErrorScope() called on empty error scope stack".into(),
            },
        };
        let _ = self.connection.post(reply);
        Ok(())
    }

    fn create_buffer(&mut self, msg: web_gpu_server::messages::CreateBuffer) -> Result<(), Misbehavior> {
        let label = msg.label.as_str().unwrap_or("");
        self.runtime.create_buffer(
            self.client_id,
            DeviceId(msg.device_id),
            BufferId(msg.buffer_id),
            label,
            msg.size,
            msg.usage,
            msg.mapped_at_creation,
        );
        Ok(())
    }

    fn map_buffer_async(&mut self, msg: web_gpu_server::messages::MapBufferAsync) -> Result<(), Misbehavior> {
        let slab = msg.has_slab.then_some((SlabId(msg.slab_id), msg.slab_offset));
        self.runtime.map_buffer_async(
            self.client_id,
            msg.request_id,
            BufferId(msg.buffer_id),
            msg.mode,
            msg.offset,
            msg.size,
            slab,
        );
        Ok(())
    }

    fn unmap_buffer(&mut self, msg: web_gpu_server::messages::UnmapBuffer) -> Result<(), Misbehavior> {
        let slab_flush = msg
            .has_slab_flush
            .then_some((SlabId(msg.slab_id), msg.slab_offset, msg.buf_offset, msg.size));
        let inline_flush = (!msg.has_slab_flush && !msg.inline_flush.is_empty())
            .then_some((msg.buf_offset, msg.inline_flush.as_slice()));
        self.runtime
            .unmap_buffer(self.client_id, BufferId(msg.buffer_id), slab_flush, inline_flush);
        Ok(())
    }

    fn destroy_buffer(&mut self, msg: web_gpu_server::messages::DestroyBuffer) -> Result<(), Misbehavior> {
        self.runtime.destroy_buffer(self.client_id, BufferId(msg.buffer_id));
        Ok(())
    }

    fn create_shader_module(&mut self, msg: web_gpu_server::messages::CreateShaderModule) -> Result<(), Misbehavior> {
        let label = msg.label.as_str().unwrap_or("");
        let code = msg
            .code
            .as_str()
            .map_err(|_| Misbehavior("Invalid UTF-8 WGSL source"))?;
        let _ = self.runtime.create_shader_module(
            self.client_id,
            DeviceId(msg.device_id),
            ShaderModuleId(msg.shader_module_id),
            label,
            code,
        );
        Ok(())
    }

    fn get_compilation_info(&mut self, msg: web_gpu_server::messages::GetCompilationInfo) -> Result<(), Misbehavior> {
        let records = self
            .runtime
            .get_compilation_info(self.client_id, ShaderModuleId(msg.shader_module_id));
        let mut messages = Vec::with_capacity(records.len());
        let mut kinds = Vec::with_capacity(records.len());
        let mut line_nums = Vec::with_capacity(records.len());
        let mut line_poses = Vec::with_capacity(records.len());
        let mut offsets = Vec::with_capacity(records.len());
        let mut lengths = Vec::with_capacity(records.len());
        for r in records {
            messages.push(r.message.into());
            kinds.push(r.kind as u8);
            line_nums.push(r.line_num);
            line_poses.push(r.line_pos);
            offsets.push(r.offset);
            lengths.push(r.length);
        }
        let _ = self.connection.post(web_gpu_client::messages::CompilationInfoResponse {
            request_id: msg.request_id,
            messages,
            kinds,
            line_nums,
            line_poses,
            offsets,
            lengths,
        });
        Ok(())
    }

    fn create_bind_group_layout(
        &mut self,
        msg: web_gpu_server::messages::CreateBindGroupLayout,
    ) -> Result<(), Misbehavior> {
        let entries = decode_bind_group_layout_entries(&msg.encoded_entries)
            .map_err(|_| Misbehavior("Malformed encoded BindGroupLayout entries"))?;
        let label = msg.label.as_str().unwrap_or("");
        self.runtime.create_bind_group_layout(
            self.client_id,
            DeviceId(msg.device_id),
            BindGroupLayoutId(msg.layout_id),
            label,
            &entries,
        );
        Ok(())
    }

    fn create_pipeline_layout(
        &mut self,
        msg: web_gpu_server::messages::CreatePipelineLayout,
    ) -> Result<(), Misbehavior> {
        let label = msg.label.as_str().unwrap_or("");
        let bgls: Vec<BindGroupLayoutId> = msg.bind_group_layouts.into_iter().map(BindGroupLayoutId).collect();
        self.runtime.create_pipeline_layout(
            self.client_id,
            DeviceId(msg.device_id),
            PipelineLayoutId(msg.pipeline_layout_id),
            label,
            &bgls,
        );
        Ok(())
    }

    fn create_compute_pipeline(
        &mut self,
        msg: web_gpu_server::messages::CreateComputePipeline,
    ) -> Result<(), Misbehavior> {
        let desc = decode_compute_pipeline_desc(&msg.encoded_desc)
            .map_err(|_| Misbehavior("Malformed ComputePipelineDescriptor"))?;
        let _ = self.runtime.create_compute_pipeline_inner(
            self.client_id,
            DeviceId(msg.device_id),
            ComputePipelineId(msg.pipeline_id),
            &desc,
            false,
        );
        Ok(())
    }

    fn create_compute_pipeline_async(
        &mut self,
        msg: web_gpu_server::messages::CreateComputePipelineAsync,
    ) -> Result<(), Misbehavior> {
        let desc = decode_compute_pipeline_desc(&msg.encoded_desc)
            .map_err(|_| Misbehavior("Malformed ComputePipelineDescriptor"))?;
        let reply = match self.runtime.create_compute_pipeline_inner(
            self.client_id,
            DeviceId(msg.device_id),
            ComputePipelineId(msg.pipeline_id),
            &desc,
            true,
        ) {
            Ok(()) => web_gpu_client::messages::ComputePipelineAsyncResponse {
                request_id: msg.request_id,
                status: 0,
                error_message: "".into(),
            },
            Err(CreatePipelineFailure::Validation(err)) => web_gpu_client::messages::ComputePipelineAsyncResponse {
                request_id: msg.request_id,
                status: 1,
                error_message: err.into(),
            },
            Err(CreatePipelineFailure::Internal(err)) => web_gpu_client::messages::ComputePipelineAsyncResponse {
                request_id: msg.request_id,
                status: 2,
                error_message: err.into(),
            },
        };
        let _ = self.connection.post(reply);
        Ok(())
    }

    fn get_compute_pipeline_bind_group_layout(
        &mut self,
        msg: web_gpu_server::messages::GetComputePipelineBindGroupLayout,
    ) -> Result<(), Misbehavior> {
        self.runtime.get_compute_pipeline_bind_group_layout(
            self.client_id,
            ComputePipelineId(msg.pipeline_id),
            msg.group_index,
            BindGroupLayoutId(msg.out_layout_id),
        );
        Ok(())
    }

    fn create_bind_group(&mut self, msg: web_gpu_server::messages::CreateBindGroup) -> Result<(), Misbehavior> {
        let entries = decode_bind_group_entries(&msg.encoded_entries)
            .map_err(|_| Misbehavior("Malformed encoded BindGroup entries"))?;
        let label = msg.label.as_str().unwrap_or("");
        self.runtime.create_bind_group(
            self.client_id,
            DeviceId(msg.device_id),
            BindGroupId(msg.bind_group_id),
            label,
            BindGroupLayoutId(msg.layout_id),
            &entries,
        );
        Ok(())
    }

    fn create_query_set(&mut self, msg: web_gpu_server::messages::CreateQuerySet) -> Result<(), Misbehavior> {
        let Some(kind) = QuerySetKind::from_u8(msg.kind) else {
            return Err(Misbehavior("Invalid GPUQueryType discriminant"));
        };
        let label = msg.label.as_str().unwrap_or("");
        self.runtime.create_query_set(
            self.client_id,
            DeviceId(msg.device_id),
            QuerySetId(msg.query_set_id),
            label,
            kind,
            msg.count,
        );
        Ok(())
    }

    fn destroy_query_set(&mut self, msg: web_gpu_server::messages::DestroyQuerySet) -> Result<(), Misbehavior> {
        self.runtime
            .destroy_query_set(self.client_id, QuerySetId(msg.query_set_id));
        Ok(())
    }

    fn create_texture(&mut self, msg: web_gpu_server::messages::CreateTexture) -> Result<(), Misbehavior> {
        let desc = decode_texture_desc(&msg.encoded_desc).map_err(|_| Misbehavior("Malformed TextureDescriptor"))?;
        self.runtime.create_texture(
            self.client_id,
            DeviceId(msg.device_id),
            TextureId(msg.texture_id),
            &desc,
        );
        Ok(())
    }

    fn destroy_texture(&mut self, msg: web_gpu_server::messages::DestroyTexture) -> Result<(), Misbehavior> {
        self.runtime.destroy_texture(self.client_id, TextureId(msg.texture_id));
        Ok(())
    }

    fn create_texture_view(&mut self, msg: web_gpu_server::messages::CreateTextureView) -> Result<(), Misbehavior> {
        let desc =
            decode_texture_view_desc(&msg.encoded_desc).map_err(|_| Misbehavior("Malformed TextureViewDescriptor"))?;
        self.runtime.create_texture_view(
            self.client_id,
            TextureId(msg.texture_id),
            TextureViewId(msg.view_id),
            &desc,
        );
        Ok(())
    }

    fn create_sampler(&mut self, msg: web_gpu_server::messages::CreateSampler) -> Result<(), Misbehavior> {
        let desc = decode_sampler_desc(&msg.encoded_desc).map_err(|_| Misbehavior("Malformed SamplerDescriptor"))?;
        self.runtime.create_sampler(
            self.client_id,
            DeviceId(msg.device_id),
            SamplerId(msg.sampler_id),
            &desc,
        );
        Ok(())
    }

    fn create_render_pipeline(
        &mut self,
        msg: web_gpu_server::messages::CreateRenderPipeline,
    ) -> Result<(), Misbehavior> {
        let desc = decode_render_pipeline_desc(&msg.encoded_desc)
            .map_err(|_| Misbehavior("Malformed RenderPipelineDescriptor"))?;
        self.runtime.create_render_pipeline(
            self.client_id,
            DeviceId(msg.device_id),
            RenderPipelineId(msg.pipeline_id),
            &desc,
        );
        Ok(())
    }

    fn create_render_pipeline_async(
        &mut self,
        msg: web_gpu_server::messages::CreateRenderPipelineAsync,
    ) -> Result<(), Misbehavior> {
        let desc = decode_render_pipeline_desc(&msg.encoded_desc)
            .map_err(|_| Misbehavior("Malformed RenderPipelineDescriptor"))?;
        let runtime = Arc::clone(&self.runtime);
        let client_id = self.client_id;
        std::thread::spawn(move || {
            runtime.create_render_pipeline_async(
                client_id,
                msg.request_id,
                DeviceId(msg.device_id),
                RenderPipelineId(msg.pipeline_id),
                &desc,
            );
        });
        Ok(())
    }

    fn get_render_pipeline_bind_group_layout(
        &mut self,
        msg: web_gpu_server::messages::GetRenderPipelineBindGroupLayout,
    ) -> Result<(), Misbehavior> {
        self.runtime.get_render_pipeline_bind_group_layout(
            self.client_id,
            RenderPipelineId(msg.pipeline_id),
            msg.group_index,
            BindGroupLayoutId(msg.out_layout_id),
        );
        Ok(())
    }

    fn create_render_bundle(&mut self, msg: web_gpu_server::messages::CreateRenderBundle) -> Result<(), Misbehavior> {
        let desc = decode_render_bundle_create_desc(&msg.encoded_bundle)
            .map_err(|_| Misbehavior("Malformed RenderBundleDescriptor"))?;
        self.runtime.create_render_bundle(
            self.client_id,
            DeviceId(msg.device_id),
            RenderBundleId(msg.bundle_id),
            &desc,
        );
        Ok(())
    }

    fn register_shared_surface(
        &mut self,
        msg: web_gpu_server::messages::RegisterSharedSurface,
    ) -> Result<(), Misbehavior> {
        let Some(format) = TextureFormat::from_u8(msg.format) else {
            return Err(Misbehavior("Invalid TextureFormat in register_shared_surface"));
        };
        let res = match msg.surface {
            #[cfg(target_os = "macos")]
            WebGPU_SurfaceHandle::IOSurface(port) => self.runtime.register_shared_surface_iosurface_port(
                self.client_id,
                SharedSurfaceId(msg.surface_id),
                port.name(),
                msg.width,
                msg.height,
                format,
            ),
            WebGPU_SurfaceHandle::SharedSlab { slab_id, buffer } => self.runtime.register_shared_surface_slab(
                self.client_id,
                SharedSurfaceId(msg.surface_id),
                SlabId(slab_id),
                buffer,
                msg.width,
                msg.height,
                msg.bytes_per_row,
                format,
            ),
        };
        if res.is_err() {
            return Err(Misbehavior("Failed to register shared surface"));
        }
        Ok(())
    }

    fn unregister_shared_surface(
        &mut self,
        msg: web_gpu_server::messages::UnregisterSharedSurface,
    ) -> Result<(), Misbehavior> {
        self.runtime
            .unregister_shared_surface(self.client_id, SharedSurfaceId(msg.surface_id));
        Ok(())
    }

    fn create_canvas_texture(&mut self, msg: web_gpu_server::messages::CreateCanvasTexture) -> Result<(), Misbehavior> {
        let desc = decode_texture_desc(&msg.encoded_desc).map_err(|_| Misbehavior("Malformed TextureDescriptor"))?;
        self.runtime.create_canvas_texture(
            self.client_id,
            DeviceId(msg.device_id),
            TextureId(msg.texture_id),
            SharedSurfaceId(msg.surface_id),
            &desc,
        );
        Ok(())
    }

    fn present_canvas_texture(&mut self, msg: web_gpu_server::messages::PresentCanvasTexture) -> Result<(), Misbehavior> {
        self.runtime.present_canvas_texture_async(
            self.client_id,
            msg.request_id,
            DeviceId(msg.device_id),
            TextureId(msg.texture_id),
            SharedSurfaceId(msg.surface_id),
        );
        Ok(())
    }

    fn sync_canvas_surface_for_readback(
        &mut self,
        msg: web_gpu_server::messages::SyncCanvasSurfaceForReadback,
    ) -> Result<web_gpu_server::messages::SyncCanvasSurfaceForReadbackResponse, Misbehavior> {
        let ok = self.runtime.present_canvas_texture(
            self.client_id,
            DeviceId(msg.device_id),
            TextureId(msg.texture_id),
            SharedSurfaceId(msg.surface_id),
            true,
        );
        Ok(web_gpu_server::messages::SyncCanvasSurfaceForReadbackResponse { ok })
    }

    fn submit_batch(&mut self, msg: web_gpu_server::messages::SubmitBatch) -> Result<(), Misbehavior> {
        let batch = decode_submit_batch(&msg.encoded_batch).map_err(|_| Misbehavior("Malformed SubmitBatch"))?;
        self.runtime.submit_batch(self.client_id, QueueId(msg.queue_id), &batch);
        Ok(())
    }

    fn finish_command_encoder(
        &mut self,
        msg: web_gpu_server::messages::FinishCommandEncoder,
    ) -> Result<(), Misbehavior> {
        let encoded = decode_command_buffer(&msg.encoded_command_buffer)
            .map_err(|_| Misbehavior("Malformed EncodedCommandBuffer"))?;
        self.runtime.finish_command_encoder(
            self.client_id,
            DeviceId(msg.device_id),
            CommandBufferId(msg.command_buffer_id),
            encoded,
        );
        Ok(())
    }

    fn on_submitted_work_done(
        &mut self,
        msg: web_gpu_server::messages::OnSubmittedWorkDone,
    ) -> Result<(), Misbehavior> {
        self.runtime
            .on_submitted_work_done(self.client_id, msg.request_id, QueueId(msg.queue_id));
        Ok(())
    }

    fn release_resources(&mut self, msg: web_gpu_server::messages::ReleaseResources) -> Result<(), Misbehavior> {
        if msg.kinds.len() != msg.ids.len() {
            return Err(Misbehavior("Mismatched release_resources kinds/ids lengths"));
        }
        let pairs: Vec<(libwebgpu_wire::ResourceKind, u64)> = msg
            .kinds
            .iter()
            .zip(msg.ids.iter())
            .filter_map(|(&k, &id)| libwebgpu_wire::ResourceKind::from_u8(k).map(|kind| (kind, id)))
            .collect();
        self.runtime.release_resources(self.client_id, &pairs);
        Ok(())
    }

    fn peer_disconnected(&mut self) {
        self.handle_disconnect();
    }
}
