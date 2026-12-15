/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Pure-Rust WebGPU runtime (`wgpu` + `naga`) for Ladybird's sandboxed `WebGPUServer`.

#![deny(unsafe_code)]

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub mod macos_iosurface;
pub mod quotas;
pub mod runtime;
pub mod shader_validation;

pub use quotas::*;
pub use runtime::*;
pub use shader_validation::*;

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    use libcore_rust::anonymous_buffer::AnonymousBuffer;
    use libwebgpu_wire::{
        AdapterId, BindGroupEntryDesc, BindGroupId, BindGroupLayoutId, BindGroupResourceDesc, BufferId, ClientId,
        CommandBufferId, ComputePassCmd, ComputePipelineDesc, ComputePipelineId, DeviceId, DeviceLostReason,
        EncodedCommandBuffer, EncodedGpuCmd, ErrorFilter, GpuErrorKind, MapAsyncStatus, MemoryQuotaConfig,
        PipelineLayoutChoice, PowerPreference, QueueId, QueuedWriteOp, ShaderModuleId, SlabId, SubmitBatch,
        buffer_usage, features, map_mode,
    };

    use crate::runtime::{RuntimeEvent, WebGpuRuntime};
    use crate::shader_validation::{utf8_span_to_utf16_location, validate_wgsl_shader};

    #[derive(Default)]
    struct EventCollector {
        events: Mutex<Vec<RuntimeEvent>>,
        cv: Condvar,
    }

    impl EventCollector {
        fn sink(self: &Arc<Self>) -> crate::runtime::RuntimeEventSink {
            let me = Arc::clone(self);
            Arc::new(move |ev| {
                me.events.lock().unwrap().push(ev);
                me.cv.notify_all();
            })
        }

        fn wait_for<T>(&self, mut pred: impl FnMut(&[RuntimeEvent]) -> Option<T>) -> T {
            let mut guard = self.events.lock().unwrap();
            loop {
                if let Some(found) = pred(&guard) {
                    return found;
                }
                let (next, timeout) = self.cv.wait_timeout(guard, Duration::from_secs(5)).unwrap();
                assert!(!timeout.timed_out(), "timed out waiting for RuntimeEvent: {:?}", *next);
                guard = next;
            }
        }
    }

    #[test]
    fn wgsl_validation_rejects_invalid_and_deeply_nested_untrusted_shaders() {
        // Invalid syntax / unknown identifier
        let bad = validate_wgsl_shader(
            "@compute @workgroup_size(64) fn main() { let x = unknown_symbol + 1u; }",
            0,
        );
        let err = bad.unwrap_err();
        assert!(!err.messages.is_empty());
        assert!(err.messages[0].line_num >= 1);

        // Pathological 300-deep parentheses bomb caught by O(N) lexical guard before parser recursion
        let mut bomb = String::from("@compute @workgroup_size(1) fn main() { let x = ");
        for _ in 0..250 {
            bomb.push('(');
        }
        bomb.push_str("1u");
        for _ in 0..250 {
            bomb.push(')');
        }
        bomb.push_str("; }");
        let bomb_err = validate_wgsl_shader(&bomb, 0).unwrap_err();
        assert!(bomb_err.summary.contains("nesting depth exceeds limit"));

        // UTF-16 code-unit position mapping with astral Plane-1 characters (surrogate pairs)
        let src = "// 🚀\nlet bad = 1;";
        let let_idx = src.find("bad").unwrap();
        let (line, col_utf16, off_utf16, len_utf16) = utf8_span_to_utf16_location(src, let_idx, let_idx + 3);
        assert_eq!(line, 2);
        assert_eq!(col_utf16, 5);
        // "// " (3) + "🚀" (2 UTF-16 units) + "\n" (1) + "let " (4) = 10
        assert_eq!(off_utf16, 10);
        assert_eq!(len_utf16, 3);
    }

    #[test]
    fn metal_or_vulkan_compute_readback_quotas_zero_init_and_state_machine() {
        let collector = Arc::new(EventCollector::default());
        let rt = WebGpuRuntime::new(collector.sink());
        let client = ClientId(1);
        let adapter_id = AdapterId(1);

        let Some(summary) = rt.request_adapter(client, adapter_id, PowerPreference::HighPerformance, false) else {
            eprintln!("Skipping hardware compute phase: no GPU adapter visible in current sandbox");
            return;
        };
        eprintln!(
            "Running hardware WebGPU compute test on '{}' (vendor={}, arch={}, backend={})",
            summary.device, summary.vendor, summary.architecture, summary.backend_name
        );
        assert!(summary.limits.max_buffer_size >= 268_435_456);

        let dev_id = DeviceId(1);
        let q_id = QueueId(1);
        let (_, limits) = rt
            .request_device(client, adapter_id, dev_id, q_id, "test_dev", &[], &[])
            .expect("request_device");
        assert_eq!(limits.max_compute_workgroups_per_dimension, 65_535);

        // 1. Consumed adapter rule: second requestDevice() on same adapter yields an immediately lost GPUDevice.
        let _ = rt
            .request_device(client, adapter_id, DeviceId(99), QueueId(99), "consumed", &[], &[])
            .expect("second requestDevice fulfills with lost device");
        let lost_reason = collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::DeviceLost {
                    device_id: DeviceId(99),
                    reason,
                    ..
                } => Some(*reason),
                _ => None,
            })
        });
        assert_eq!(lost_reason, DeviceLostReason::Unknown);

        // 2. Zero-initialization guarantee: newly created STORAGE | COPY_SRC buffer reads back all 0s!
        let zero_src = BufferId(10);
        let readback = BufferId(11);
        rt.create_buffer(
            client,
            dev_id,
            zero_src,
            "zero_src",
            64,
            buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST,
            false,
        );
        rt.create_buffer(
            client,
            dev_id,
            readback,
            "readback",
            64,
            buffer_usage::MAP_READ | buffer_usage::COPY_DST,
            false,
        );

        let read_slab = AnonymousBuffer::create(4096).unwrap();
        let read_slab_view = read_slab.map_read_only().unwrap();
        rt.register_shared_slab(client, SlabId(1), &read_slab, true)
            .expect("register readback slab");

        let upload_slab = AnonymousBuffer::create(4096).unwrap();
        let upload_slab_rw = upload_slab.map_read_write().unwrap();
        rt.register_shared_slab(client, SlabId(2), &upload_slab, false)
            .expect("register upload slab");

        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: Vec::new(),
                command_buffers: vec![EncodedCommandBuffer {
                    label: "zero_check".to_owned(),
                    encoder_validation_error: None,
                    commands: vec![EncodedGpuCmd::CopyBufferToBuffer {
                        src: zero_src,
                        src_offset: 0,
                        dst: readback,
                        dst_offset: 0,
                        size: 64,
                    }],
                }],
                command_buffer_ids: Vec::new(),
            },
        );
        rt.map_buffer_async(client, 1001, readback, map_mode::READ, 0, 64, Some((SlabId(1), 0)));
        let status = collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::MapAsyncComplete {
                    request_id: 1001,
                    status,
                    ..
                } => Some(*status),
                _ => None,
            })
        });
        assert_eq!(status, MapAsyncStatus::Success);
        let mut zero_bytes = [0xffu8; 64];
        read_slab_view.copy_to(0, &mut zero_bytes).unwrap();
        assert_eq!(zero_bytes, [0u8; 64]);
        rt.unmap_buffer(client, readback, None, None);

        // 3. Execute real WGSL compute kernel (y[i] = x[i] * 3.5 + 1.0) via shared-memory upload & readback slabs!
        let wgsl = r#"
            @group(0) @binding(0) var<storage, read> x: array<f32>;
            @group(0) @binding(1) var<storage, read_write> y: array<f32>;
            @compute @workgroup_size(16)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                let i = gid.x;
                if (i < 16u) {
                    y[i] = x[i] * 3.5 + 1.0;
                }
            }
        "#;
        let sm_id = ShaderModuleId(1);
        let msgs = rt.create_shader_module(client, dev_id, sm_id, "axpy", wgsl);
        assert!(msgs.is_empty());

        let pipe_id = ComputePipelineId(1);
        let auto_bgl0 = BindGroupLayoutId(1);
        rt.create_compute_pipeline_inner(
            client,
            dev_id,
            pipe_id,
            &ComputePipelineDesc {
                label: "axpy_pipe".to_owned(),
                layout: PipelineLayoutChoice::Auto,
                module: sm_id,
                entry_point: Some("main".to_owned()),
                constants: Vec::new(),
                auto_bind_group_layout_ids: vec![auto_bgl0],
            },
            false,
        )
        .expect("create_compute_pipeline");

        let out_buf = BufferId(12);
        rt.create_buffer(
            client,
            dev_id,
            out_buf,
            "out_buf",
            64,
            buffer_usage::STORAGE | buffer_usage::COPY_SRC,
            false,
        );

        let bg_id = BindGroupId(1);
        rt.create_bind_group(
            client,
            dev_id,
            bg_id,
            "bg0",
            auto_bgl0,
            &[
                BindGroupEntryDesc {
                    binding: 0,
                    resource: BindGroupResourceDesc::Buffer {
                        buffer_id: zero_src,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntryDesc {
                    binding: 1,
                    resource: BindGroupResourceDesc::Buffer {
                        buffer_id: out_buf,
                        offset: 0,
                        size: None,
                    },
                },
            ],
        );

        let input_floats: [f32; 16] = std::array::from_fn(|i| i as f32);
        let mut input_bytes = [0u8; 64];
        for (i, f) in input_floats.iter().enumerate() {
            input_bytes[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
        }
        upload_slab_rw.copy_from(128, &input_bytes).unwrap();

        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: vec![QueuedWriteOp::FromSlab {
                    buffer_id: zero_src,
                    buffer_offset: 0,
                    slab_id: SlabId(2),
                    slab_offset: 128,
                    size: 64,
                }],
                command_buffers: vec![EncodedCommandBuffer {
                    label: "run_axpy".to_owned(),
                    encoder_validation_error: None,
                    commands: vec![
                        EncodedGpuCmd::ComputePass {
                            timestamp_writes: None,
                            ops: vec![
                                ComputePassCmd::SetPipeline(pipe_id),
                                ComputePassCmd::SetBindGroup {
                                    index: 0,
                                    bind_group: bg_id,
                                    dynamic_offsets: Vec::new(),
                                },
                                ComputePassCmd::DispatchWorkgroups { x: 1, y: 1, z: 1 },
                            ],
                        },
                        EncodedGpuCmd::CopyBufferToBuffer {
                            src: out_buf,
                            src_offset: 0,
                            dst: readback,
                            dst_offset: 0,
                            size: 64,
                        },
                    ],
                }],
                command_buffer_ids: Vec::new(),
            },
        );

        rt.map_buffer_async(client, 1002, readback, map_mode::READ, 0, 64, Some((SlabId(1), 64)));
        let status2 = collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::MapAsyncComplete {
                    request_id: 1002,
                    status,
                    ..
                } => Some(*status),
                _ => None,
            })
        });
        assert_eq!(status2, MapAsyncStatus::Success);
        let mut out_bytes = [0u8; 64];
        read_slab_view.copy_to(64, &mut out_bytes).unwrap();
        for i in 0..16 {
            let got = f32::from_le_bytes(out_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            let exp = (i as f32) * 3.5 + 1.0;
            assert!((got - exp).abs() < 1e-6, "lane {i}: got {got}, expected {exp}");
        }
        rt.unmap_buffer(client, readback, None, None);

        // 3b. Multi-thousand-pass command buffer (> Metal's 1,024-slot MTLCommandBuffer queue semaphore) must not deadlock.
        let mut many_cmds: Vec<EncodedGpuCmd> = (0..1500)
            .map(|_| EncodedGpuCmd::ComputePass {
                timestamp_writes: None,
                ops: vec![
                    ComputePassCmd::SetPipeline(pipe_id),
                    ComputePassCmd::SetBindGroup {
                        index: 0,
                        bind_group: bg_id,
                        dynamic_offsets: Vec::new(),
                    },
                    ComputePassCmd::DispatchWorkgroups { x: 1, y: 1, z: 1 },
                ],
            })
            .collect();
        many_cmds.push(EncodedGpuCmd::CopyBufferToBuffer {
            src: out_buf,
            src_offset: 0,
            dst: readback,
            dst_offset: 0,
            size: 64,
        });
        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: Vec::new(),
                command_buffers: vec![EncodedCommandBuffer {
                    label: "many_passes".to_owned(),
                    encoder_validation_error: None,
                    commands: many_cmds,
                }],
                command_buffer_ids: Vec::new(),
            },
        );
        rt.map_buffer_async(client, 1003, readback, map_mode::READ, 0, 64, Some((SlabId(1), 64)));
        let status3 = collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::MapAsyncComplete {
                    request_id: 1003,
                    status,
                    ..
                } => Some(*status),
                _ => None,
            })
        });
        assert_eq!(status3, MapAsyncStatus::Success);
        rt.unmap_buffer(client, readback, None, None);

        // 4. Nested error scopes + memory quota OOM enforcement + prompt reclamation on destroy()!
        rt.set_client_quota_config(
            client,
            MemoryQuotaConfig {
                max_device_bytes: 1024,
                max_client_gpu_bytes: 1024,
                max_client_slab_bytes: 16 * 1024,
                max_in_flight_ops: 64,
            },
        );
        rt.push_error_scope(client, dev_id, ErrorFilter::OutOfMemory);
        rt.push_error_scope(client, dev_id, ErrorFilter::Validation);

        // Over-quota allocation -> bypasses inner Validation scope and lands in outer OutOfMemory scope!
        let oom_buf = BufferId(90);
        rt.create_buffer(client, dev_id, oom_buf, "too_big", 4096, buffer_usage::STORAGE, false);

        // Inner Validation scope saw no validation error:
        assert_eq!(rt.pop_error_scope(client, dev_id).unwrap(), None);
        // Outer OutOfMemory scope captured the exact OOM error:
        let oom_captured = rt.pop_error_scope(client, dev_id).unwrap().expect("captured OOM");
        assert_eq!(oom_captured.kind, GpuErrorKind::OutOfMemory);

        // Popping an empty error-scope stack returns Err(()) (-> OperationError DOMException in JS):
        assert!(rt.pop_error_scope(client, dev_id).is_err());

        // Destroying buffers reclaims tracked bytes promptly:
        let before = rt.quota_snapshot(client, dev_id).device_gpu_bytes;
        assert_eq!(before, 192); // 3 * 64B buffers
        rt.destroy_buffer(client, out_buf);
        assert_eq!(rt.quota_snapshot(client, dev_id).device_gpu_bytes, 128);

        rt.remove_client(client);
        assert_eq!(rt.quota_snapshot(client, dev_id).client_gpu_bytes, 0);
        assert_eq!(rt.quota_snapshot(client, dev_id).client_slab_bytes, 0);
    }

    #[test]
    fn pipeline_override_validation_and_finish_validation_and_mapped_at_creation_readback() {
        let collector = Arc::new(EventCollector::default());
        let rt = WebGpuRuntime::new(collector.sink());
        let client = ClientId(2);
        let adapter = AdapterId(1);
        let dev_id = DeviceId(1);
        let q_id = QueueId(1);

        let Some(summary) = rt.request_adapter(client, adapter, PowerPreference::HighPerformance, false) else {
            return;
        };
        let mut req_features = Vec::new();
        if (summary.features_mask & features::SHADER_F16) != 0 {
            req_features.push("shader-f16".to_owned());
        }
        assert!(
            rt.request_device(client, adapter, dev_id, q_id, "test_dev", &req_features, &[])
                .is_ok()
        );

        // 1. Pipeline override identifier & value validation.
        let sm_ov = ShaderModuleId(1);
        rt.create_shader_module(
            client,
            dev_id,
            sm_ov,
            "ov",
            r#"
                override c0: u32 = 1u;
                @id(1000) override c2: u32 = 10u;
                @compute @workgroup_size(1) fn main() {
                    _ = c0 + c2;
                }
            "#,
        );
        // Unknown identifier -> validation error
        assert!(
            rt.create_compute_pipeline_inner(
                client,
                dev_id,
                ComputePipelineId(1),
                &ComputePipelineDesc {
                    label: String::new(),
                    layout: PipelineLayoutChoice::Auto,
                    module: sm_ov,
                    entry_point: Some("main".to_owned()),
                    constants: vec![("c9".to_owned(), 0.0)],
                    auto_bind_group_layout_ids: Vec::new(),
                },
                true,
            )
            .is_err()
        );
        // `@id(1000)` override cannot be referenced by its WGSL name `"c2"`
        assert!(
            rt.create_compute_pipeline_inner(
                client,
                dev_id,
                ComputePipelineId(2),
                &ComputePipelineDesc {
                    label: String::new(),
                    layout: PipelineLayoutChoice::Auto,
                    module: sm_ov,
                    entry_point: Some("main".to_owned()),
                    constants: vec![("c2".to_owned(), 0.0)],
                    auto_bind_group_layout_ids: Vec::new(),
                },
                true,
            )
            .is_err()
        );
        // Valid `@id(1000)` + `"c0"` succeeds
        assert!(
            rt.create_compute_pipeline_inner(
                client,
                dev_id,
                ComputePipelineId(3),
                &ComputePipelineDesc {
                    label: String::new(),
                    layout: PipelineLayoutChoice::Auto,
                    module: sm_ov,
                    entry_point: Some("main".to_owned()),
                    constants: vec![("c0".to_owned(), 2.0), ("1000".to_owned(), 3.0)],
                    auto_bind_group_layout_ids: Vec::new(),
                },
                true,
            )
            .is_ok()
        );

        // 2. finish_command_encoder records validation error immediately without submit_batch.
        let b1 = BufferId(10);
        rt.create_buffer(client, dev_id, b1, "b1", 16, buffer_usage::STORAGE, false);
        rt.push_error_scope(client, dev_id, ErrorFilter::Validation);
        rt.finish_command_encoder(
            client,
            dev_id,
            CommandBufferId(1),
            EncodedCommandBuffer {
                label: String::new(),
                encoder_validation_error: None,
                commands: vec![EncodedGpuCmd::ClearBuffer {
                    buffer: b1,
                    offset: 0,
                    size: Some(16),
                }],
            },
        );
        let err = rt.pop_error_scope(client, dev_id).unwrap();
        assert!(err.is_some(), "clearBuffer missing COPY_DST should fail at finish()");

        // 3. mappedAtCreation + MAP_READ unmap flushes staging so mapAsync(READ) sees written data.
        let rb = BufferId(11);
        rt.create_buffer(client, dev_id, rb, "rb", 16, buffer_usage::MAP_READ, true);
        rt.unmap_buffer(
            client,
            rb,
            None,
            Some((0, &[0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])),
        );
        rt.map_buffer_async(client, 2001, rb, map_mode::READ, 0, 16, None);
        let st = collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::MapAsyncComplete {
                    request_id: 2001,
                    status,
                    ..
                } => Some(*status),
                _ => None,
            })
        });
        assert_eq!(st, MapAsyncStatus::Success);
        let mut got = [0u8; 4];
        rt.read_mapped_buffer(client, rb, 0, &mut got).unwrap();
        assert_eq!(got, [0x11, 0x22, 0x33, 0x44]);

        rt.remove_client(client);
    }

    #[test]
    fn render_pass_textures_samplers_bundles_and_quotas() {
        use libwebgpu_wire::{
            AddressMode, Color, ColorTargetStateDesc, CompareFunction, DepthStencilStateDesc, Extent3D, FilterMode,
            FragmentStateDesc, LoadOp, MultisampleStateDesc, Origin3D, PrimitiveStateDesc, RenderBundleCmd,
            RenderBundleCreateDesc, RenderBundleEncoderDesc, RenderBundleId, RenderPassCmd,
            RenderPassColorAttachmentDesc, RenderPassDepthStencilAttachmentDesc, RenderPipelineDesc, RenderPipelineId,
            SamplerDesc, SamplerId, StencilFaceStateDesc, StoreOp, TexelCopyBufferInfoDesc, TexelCopyBufferLayoutDesc,
            TexelCopyTextureInfoDesc, TextureAspect, TextureDesc, TextureDimension, TextureFormat, TextureId,
            TextureViewDesc, TextureViewId, VertexStateDesc, color_write, texture_usage,
        };

        let collector = Arc::new(EventCollector::default());
        let rt = WebGpuRuntime::with_quota_config(
            MemoryQuotaConfig {
                max_device_bytes: 128 * 1024,
                max_client_gpu_bytes: 256 * 1024,
                max_client_slab_bytes: 64 * 1024,
                max_in_flight_ops: 64,
            },
            collector.sink(),
        );
        let client = ClientId(9);
        let adapter_id = AdapterId(1);
        if rt
            .request_adapter(client, adapter_id, PowerPreference::HighPerformance, false)
            .is_none()
        {
            eprintln!("Skipping hardware render test: no GPU adapter visible in current sandbox");
            return;
        }
        let dev_id = DeviceId(1);
        let q_id = QueueId(1);
        rt.request_device(client, adapter_id, dev_id, q_id, "render_dev", &[], &[])
            .expect("request_device");

        // 1. Texture quota enforcement & reclamation.
        let huge_tex = TextureId(90);
        rt.push_error_scope(client, dev_id, ErrorFilter::OutOfMemory);
        rt.create_texture(
            client,
            dev_id,
            huge_tex,
            &TextureDesc {
                label: "too_big".to_owned(),
                size: Extent3D {
                    width: 256,
                    height: 256,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
        );
        let oom_err = rt.pop_error_scope(client, dev_id).unwrap();
        assert_eq!(oom_err.as_ref().map(|e| e.kind), Some(GpuErrorKind::OutOfMemory));

        // 2. Render target + depth texture + sampled source texture.
        let rt_tex = TextureId(1);
        let rt_view = TextureViewId(1);
        rt.create_texture(
            client,
            dev_id,
            rt_tex,
            &TextureDesc {
                label: "rt".to_owned(),
                size: Extent3D {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
        );
        rt.create_texture_view(
            client,
            rt_tex,
            rt_view,
            &TextureViewDesc {
                label: String::new(),
                format: None,
                dimension: None,
                usage: 0,
                aspect: TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: libwebgpu_wire::IDENTITY_SWIZZLE,
            },
        );

        let depth_tex = TextureId(2);
        let depth_view = TextureViewId(2);
        rt.create_texture(
            client,
            dev_id,
            depth_tex,
            &TextureDesc {
                label: "depth".to_owned(),
                size: Extent3D {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Depth24Plus,
                usage: texture_usage::RENDER_ATTACHMENT,
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
        );
        rt.create_texture_view(
            client,
            depth_tex,
            depth_view,
            &TextureViewDesc {
                label: String::new(),
                format: None,
                dimension: None,
                usage: 0,
                aspect: TextureAspect::DepthOnly,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: libwebgpu_wire::IDENTITY_SWIZZLE,
            },
        );

        let src_tex = TextureId(3);
        let src_view = TextureViewId(3);
        rt.create_texture(
            client,
            dev_id,
            src_tex,
            &TextureDesc {
                label: "src".to_owned(),
                size: Extent3D {
                    width: 2,
                    height: 2,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
        );
        rt.create_texture_view(
            client,
            src_tex,
            src_view,
            &TextureViewDesc {
                label: String::new(),
                format: None,
                dimension: None,
                usage: 0,
                aspect: TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: libwebgpu_wire::IDENTITY_SWIZZLE,
            },
        );

        let sampler_id = SamplerId(1);
        rt.create_sampler(
            client,
            dev_id,
            sampler_id,
            &SamplerDesc {
                label: "nearest".to_owned(),
                address_mode_u: AddressMode::ClampToEdge,
                address_mode_v: AddressMode::ClampToEdge,
                address_mode_w: AddressMode::ClampToEdge,
                mag_filter: FilterMode::Nearest,
                min_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                lod_min_clamp: 0.0,
                lod_max_clamp: 1.0,
                compare: None,
                max_anisotropy: 1,
            },
        );

        let sm_id = ShaderModuleId(1);
        rt.create_shader_module(
            client,
            dev_id,
            sm_id,
            "tri_tex",
            r#"
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var tex: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4f {
    var pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(pos[idx], 0.5, 1.0);
}

@fragment fn fs() -> @location(0) vec4f {
    return textureSample(tex, samp, vec2f(0.5, 0.5));
}
"#,
        );

        let rp_id = RenderPipelineId(1);
        let auto_bgl = BindGroupLayoutId(1);
        rt.create_render_pipeline(
            client,
            dev_id,
            rp_id,
            &RenderPipelineDesc {
                label: "tri".to_owned(),
                layout: PipelineLayoutChoice::Auto,
                vertex: VertexStateDesc {
                    module: sm_id,
                    entry_point: None,
                    constants: Vec::new(),
                    buffers: Vec::new(),
                },
                primitive: PrimitiveStateDesc::default(),
                depth_stencil: Some(DepthStencilStateDesc {
                    format: TextureFormat::Depth24Plus,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(CompareFunction::Less),
                    stencil_front: StencilFaceStateDesc::default(),
                    stencil_back: StencilFaceStateDesc::default(),
                    stencil_read_mask: 0xFFFF_FFFF,
                    stencil_write_mask: 0xFFFF_FFFF,
                    depth_bias: 0,
                    depth_bias_slope_scale: 0.0,
                    depth_bias_clamp: 0.0,
                }),
                multisample: MultisampleStateDesc::default(),
                fragment: Some(FragmentStateDesc {
                    module: sm_id,
                    entry_point: None,
                    constants: Vec::new(),
                    targets: vec![Some(ColorTargetStateDesc {
                        format: TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: color_write::ALL,
                    })],
                }),
                auto_bind_group_layout_ids: vec![auto_bgl],
            },
        );

        let bg_id = BindGroupId(1);
        rt.create_bind_group(
            client,
            dev_id,
            bg_id,
            "bg",
            auto_bgl,
            &[
                BindGroupEntryDesc {
                    binding: 0,
                    resource: BindGroupResourceDesc::Sampler(sampler_id),
                },
                BindGroupEntryDesc {
                    binding: 1,
                    resource: BindGroupResourceDesc::TextureView(src_view),
                },
            ],
        );

        let rb_id = RenderBundleId(1);
        rt.create_render_bundle(
            client,
            dev_id,
            rb_id,
            &RenderBundleCreateDesc {
                descriptor: RenderBundleEncoderDesc {
                    label: "bundle".to_owned(),
                    color_formats: vec![Some(TextureFormat::Rgba8Unorm)],
                    depth_stencil_format: Some(TextureFormat::Depth24Plus),
                    sample_count: 1,
                    depth_read_only: false,
                    stencil_read_only: false,
                },
                finish_label: String::new(),
                commands: vec![
                    RenderBundleCmd::SetPipeline(rp_id),
                    RenderBundleCmd::SetBindGroup {
                        index: 0,
                        bind_group: Some(bg_id),
                        dynamic_offsets: Vec::new(),
                    },
                    RenderBundleCmd::Draw {
                        vertex_count: 3,
                        instance_count: 1,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                ],
            },
        );

        let readback_buf = BufferId(1);
        rt.create_buffer(
            client,
            dev_id,
            readback_buf,
            "rb",
            256 * 4,
            buffer_usage::COPY_DST | buffer_usage::MAP_READ,
            false,
        );

        // Write solid green [0, 255, 0, 255] into 2x2 src_tex and execute render bundle.
        let green_2x2 = vec![0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255];
        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: vec![QueuedWriteOp::WriteTextureInline {
                    destination: TexelCopyTextureInfoDesc {
                        texture_id: src_tex,
                        mip_level: 0,
                        origin: Origin3D::default(),
                        aspect: TextureAspect::All,
                    },
                    data: green_2x2,
                    layout: TexelCopyBufferLayoutDesc {
                        offset: 0,
                        bytes_per_row: Some(8),
                        rows_per_image: Some(2),
                    },
                    size: Extent3D {
                        width: 2,
                        height: 2,
                        depth_or_array_layers: 1,
                    },
                }],
                command_buffers: vec![EncodedCommandBuffer {
                    label: "render".to_owned(),
                    encoder_validation_error: None,
                    commands: vec![
                        EncodedGpuCmd::RenderPass {
                            label: "rp".to_owned(),
                            color_attachments: vec![Some(RenderPassColorAttachmentDesc {
                                view: rt_view,
                                depth_slice: None,
                                resolve_target: None,
                                clear_value: Color {
                                    r: 1.0,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 1.0,
                                },
                                load_op: LoadOp::Clear,
                                store_op: StoreOp::Store,
                            })],
                            depth_stencil_attachment: Some(RenderPassDepthStencilAttachmentDesc {
                                view: depth_view,
                                depth_clear_value: Some(1.0),
                                depth_load_op: Some(LoadOp::Clear),
                                depth_store_op: Some(StoreOp::Store),
                                depth_read_only: false,
                                stencil_clear_value: 0,
                                stencil_load_op: None,
                                stencil_store_op: None,
                                stencil_read_only: true,
                            }),
                            occlusion_query_set: None,
                            timestamp_writes: None,
                            max_draw_count: 50_000_000,
                            ops: vec![RenderPassCmd::ExecuteBundles(vec![rb_id])],
                        },
                        EncodedGpuCmd::CopyTextureToBuffer {
                            source: TexelCopyTextureInfoDesc {
                                texture_id: rt_tex,
                                mip_level: 0,
                                origin: Origin3D::default(),
                                aspect: TextureAspect::All,
                            },
                            destination: TexelCopyBufferInfoDesc {
                                buffer_id: readback_buf,
                                layout: TexelCopyBufferLayoutDesc {
                                    offset: 0,
                                    bytes_per_row: Some(256),
                                    rows_per_image: Some(4),
                                },
                            },
                            copy_size: Extent3D {
                                width: 4,
                                height: 4,
                                depth_or_array_layers: 1,
                            },
                        },
                    ],
                }],
                command_buffer_ids: Vec::new(),
            },
        );

        rt.map_buffer_async(client, 3001, readback_buf, map_mode::READ, 0, 256 * 4, None);
        let st = collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::MapAsyncComplete {
                    request_id: 3001,
                    status,
                    ..
                } => Some(*status),
                _ => None,
            })
        });
        assert_eq!(st, MapAsyncStatus::Success);
        let mut px = [0u8; 4];
        rt.read_mapped_buffer(client, readback_buf, 0, &mut px).unwrap();
        assert_eq!(px, [0, 255, 0, 255]);

        rt.destroy_texture(client, rt_tex);
        rt.destroy_texture(client, depth_tex);
        rt.destroy_texture(client, src_tex);
        rt.remove_client(client);
    }

    #[test]
    fn deferred_destroy_while_work_done_in_flight() {
        let collector = Arc::new(EventCollector::default());
        let rt = WebGpuRuntime::new(collector.sink());
        let client = ClientId(201);
        let adapter_id = AdapterId(1);
        if rt
            .request_adapter(client, adapter_id, PowerPreference::HighPerformance, false)
            .is_none()
        {
            return;
        }
        let dev_id = DeviceId(1);
        let q_id = QueueId(1);
        rt.request_device(client, adapter_id, dev_id, q_id, "deferred_destroy", &[], &[])
            .unwrap();

        let buf_id = BufferId(1);
        rt.create_buffer(
            client,
            dev_id,
            buf_id,
            "transient",
            64,
            buffer_usage::COPY_DST | buffer_usage::COPY_SRC,
            false,
        );
        let tex_id = libwebgpu_wire::TextureId(1);
        rt.create_texture(
            client,
            dev_id,
            tex_id,
            &libwebgpu_wire::TextureDesc {
                label: "transient_tex".to_owned(),
                size: libwebgpu_wire::Extent3D {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: libwebgpu_wire::TextureDimension::D2,
                format: libwebgpu_wire::TextureFormat::Rgba8Unorm,
                usage: libwebgpu_wire::texture_usage::RENDER_ATTACHMENT | libwebgpu_wire::texture_usage::COPY_SRC,
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
        );

        let slab_id = SlabId(1);
        let write_slab = AnonymousBuffer::create(64).unwrap();
        write_slab.map_read_write().unwrap().copy_from(0, &[7u8; 16]).unwrap();
        rt.register_shared_slab(client, slab_id, &write_slab, false).unwrap();

        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: vec![QueuedWriteOp::FromSlab {
                    buffer_id: buf_id,
                    buffer_offset: 0,
                    slab_id,
                    slab_offset: 0,
                    size: 16,
                }],
                command_buffers: Vec::new(),
                command_buffer_ids: Vec::new(),
            },
        );
        rt.on_submitted_work_done(client, 9001, q_id);

        // Destroy immediately while `webgpu-waiter` may be polling `on_submitted_work_done`.
        rt.destroy_buffer(client, buf_id);
        rt.destroy_texture(client, tex_id);

        // State machine must already reflect destruction synchronously on the server thread.
        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: vec![QueuedWriteOp::FromSlab {
                    buffer_id: buf_id,
                    buffer_offset: 0,
                    slab_id,
                    slab_offset: 0,
                    size: 4,
                }],
                command_buffers: Vec::new(),
                command_buffer_ids: Vec::new(),
            },
        );
        collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::UncapturedError { error, .. }
                    if error.kind == GpuErrorKind::Validation && error.message.contains("destroyed") =>
                {
                    Some(())
                }
                _ => None,
            })
        });
        collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::SubmittedWorkDone { request_id: 9001, .. } => Some(()),
                _ => None,
            })
        });
        rt.remove_client(client);
    }

    #[test]
    fn async_present_canvas_texture_slab_and_sync_flush() {
        use libwebgpu_wire::{
            Color, Extent3D, LoadOp, RenderPassColorAttachmentDesc, SharedSurfaceId, StoreOp, TextureAspect,
            TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc, TextureViewId, texture_usage,
        };

        let collector = Arc::new(EventCollector::default());
        let rt = WebGpuRuntime::new(collector.sink());
        let client = ClientId(202);
        let adapter_id = AdapterId(1);
        if rt
            .request_adapter(client, adapter_id, PowerPreference::HighPerformance, false)
            .is_none()
        {
            return;
        }
        let dev_id = DeviceId(1);
        let q_id = QueueId(1);
        rt.request_device(client, adapter_id, dev_id, q_id, "async_present", &[], &[])
            .unwrap();

        let width = 4u32;
        let height = 4u32;
        let bytes_per_row = width * 4;
        let surface_id = SharedSurfaceId(1);
        let slab_id = SlabId(1);
        let surf_slab = AnonymousBuffer::create((bytes_per_row * height) as usize).unwrap();
        let read_view = surf_slab.map_read_write().unwrap();
        rt.register_shared_surface_slab(
            client,
            surface_id,
            slab_id,
            surf_slab,
            width,
            height,
            bytes_per_row,
            TextureFormat::Rgba8Unorm,
        )
        .unwrap();

        let tex_id = TextureId(10);
        rt.create_canvas_texture(
            client,
            dev_id,
            tex_id,
            surface_id,
            &TextureDesc {
                label: "canvas".to_owned(),
                size: Extent3D {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
        );
        let view_id = TextureViewId(10);
        rt.create_texture_view(
            client,
            tex_id,
            view_id,
            &TextureViewDesc {
                label: String::new(),
                format: None,
                dimension: None,
                usage: 0,
                aspect: TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: libwebgpu_wire::IDENTITY_SWIZZLE,
            },
        );

        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: Vec::new(),
                command_buffers: vec![EncodedCommandBuffer {
                    label: "clear_green".to_owned(),
                    encoder_validation_error: None,
                    commands: vec![EncodedGpuCmd::RenderPass {
                        label: String::new(),
                        color_attachments: vec![Some(RenderPassColorAttachmentDesc {
                            view: view_id,
                            depth_slice: None,
                            resolve_target: None,
                            clear_value: Color {
                                r: 0.0,
                                g: 1.0,
                                b: 0.0,
                                a: 1.0,
                            },
                            load_op: LoadOp::Clear,
                            store_op: StoreOp::Store,
                        })],
                        depth_stencil_attachment: None,
                        occlusion_query_set: None,
                        timestamp_writes: None,
                        max_draw_count: 50_000_000,
                        ops: Vec::new(),
                    }],
                }],
                command_buffer_ids: Vec::new(),
            },
        );

        rt.present_canvas_texture_async(client, 7001, dev_id, tex_id, surface_id);
        let ok = collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::CanvasTexturePresented {
                    request_id: 7001,
                    ok,
                    ..
                } => Some(*ok),
                _ => None,
            })
        });
        assert!(ok);
        let mut px = [0u8; 4];
        read_view.copy_to(0, &mut px).unwrap();
        assert_eq!(px, [0, 255, 0, 255]);

        // Verify `SyncOnly` readback barrier flushes cleanly after an async present.
        assert!(rt.present_canvas_texture(client, dev_id, TextureId::INVALID, surface_id, true));
        rt.destroy_texture(client, tex_id);
        rt.remove_client(client);
    }

    #[test]
    fn submit_batch_does_not_deadlock_when_firing_user_closures() {
        let collector = Arc::new(EventCollector::default());
        let rt = WebGpuRuntime::new(collector.sink());
        let client = ClientId(203);
        let adapter_id = AdapterId(1);
        if rt
            .request_adapter(client, adapter_id, PowerPreference::HighPerformance, false)
            .is_none()
        {
            return;
        }
        let dev_id = DeviceId(1);
        let q_id = QueueId(1);
        rt.request_device(client, adapter_id, dev_id, q_id, "submit_deadlock", &[], &[])
            .unwrap();

        let src_buf = BufferId(1);
        let dst_buf = BufferId(2);
        rt.create_buffer(
            client,
            dev_id,
            src_buf,
            "src",
            64,
            buffer_usage::COPY_SRC | buffer_usage::COPY_DST,
            false,
        );
        rt.create_buffer(
            client,
            dev_id,
            dst_buf,
            "dst",
            64,
            buffer_usage::COPY_DST | buffer_usage::MAP_READ,
            false,
        );

        let slab_id = SlabId(1);
        let write_slab = AnonymousBuffer::create(64).unwrap();
        write_slab.map_read_write().unwrap().copy_from(0, &[9u8; 64]).unwrap();
        rt.register_shared_slab(client, slab_id, &write_slab, false).unwrap();

        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: vec![QueuedWriteOp::FromSlab {
                    buffer_id: src_buf,
                    buffer_offset: 0,
                    slab_id,
                    slab_offset: 0,
                    size: 64,
                }],
                command_buffers: vec![EncodedCommandBuffer {
                    label: "copy".to_owned(),
                    encoder_validation_error: None,
                    commands: vec![EncodedGpuCmd::CopyBufferToBuffer {
                        src: src_buf,
                        src_offset: 0,
                        dst: dst_buf,
                        dst_offset: 0,
                        size: 64,
                    }],
                }],
                command_buffer_ids: Vec::new(),
            },
        );
        rt.on_submitted_work_done(client, 9101, q_id);
        rt.map_buffer_async(client, 9102, dst_buf, map_mode::READ, 0, 64, None);

        // Give the GPU a moment to finish so the next `Queue::submit` fires pending `UserClosures` inline.
        std::thread::sleep(Duration::from_millis(25));

        // Submit both a command buffer and a write-only batch; neither must deadlock on `self.inner`.
        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: Vec::new(),
                command_buffers: vec![EncodedCommandBuffer {
                    label: "followup".to_owned(),
                    encoder_validation_error: None,
                    commands: Vec::new(),
                }],
                command_buffer_ids: Vec::new(),
            },
        );
        rt.submit_batch(
            client,
            q_id,
            &SubmitBatch {
                writes: vec![QueuedWriteOp::FromSlab {
                    buffer_id: src_buf,
                    buffer_offset: 0,
                    slab_id,
                    slab_offset: 0,
                    size: 16,
                }],
                command_buffers: Vec::new(),
                command_buffer_ids: Vec::new(),
            },
        );

        collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::SubmittedWorkDone { request_id: 9101, .. } => Some(()),
                _ => None,
            })
        });
        let map_status = collector.wait_for(|evs| {
            evs.iter().find_map(|e| match e {
                RuntimeEvent::MapAsyncComplete {
                    request_id: 9102,
                    status,
                    ..
                } => Some(*status),
                _ => None,
            })
        });
        assert_eq!(map_status, MapAsyncStatus::Success);
        rt.remove_client(client);
    }

    #[test]
    fn release_resources_reclaims_handles_and_quotas() {
        let collector = Arc::new(EventCollector::default());
        let rt = WebGpuRuntime::new(collector.sink());
        let client = ClientId(205);
        let adapter_id = AdapterId(1);
        if rt
            .request_adapter(client, adapter_id, PowerPreference::HighPerformance, false)
            .is_none()
        {
            return;
        }
        let dev_id = DeviceId(1);
        let q_id = QueueId(1);
        rt.request_device(client, adapter_id, dev_id, q_id, "release_test", &[], &[])
            .unwrap();

        let buf_id = BufferId(10);
        rt.create_buffer(
            client,
            dev_id,
            buf_id,
            "buf",
            256,
            buffer_usage::UNIFORM | buffer_usage::COPY_DST,
            false,
        );
        let tex_id = libwebgpu_wire::TextureId(11);
        rt.create_texture(
            client,
            dev_id,
            tex_id,
            &libwebgpu_wire::TextureDesc {
                label: "tex".to_owned(),
                size: libwebgpu_wire::Extent3D {
                    width: 4,
                    height: 4,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: libwebgpu_wire::TextureDimension::D2,
                format: libwebgpu_wire::TextureFormat::Rgba8Unorm,
                usage: libwebgpu_wire::texture_usage::TEXTURE_BINDING,
                view_formats: Vec::new(),
                texture_binding_view_dimension: None,
            },
        );
        let view_id = libwebgpu_wire::TextureViewId(12);
        rt.create_texture_view(
            client,
            tex_id,
            view_id,
            &libwebgpu_wire::TextureViewDesc {
                label: "view".to_owned(),
                format: None,
                dimension: None,
                usage: 0,
                aspect: libwebgpu_wire::TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: None,
                base_array_layer: 0,
                array_layer_count: None,
                swizzle: libwebgpu_wire::IDENTITY_SWIZZLE,
            },
        );

        assert!(rt.quota_snapshot(client, dev_id).device_gpu_bytes >= 256);

        rt.release_resources(
            client,
            &[
                (libwebgpu_wire::ResourceKind::TextureView, view_id.0),
                (libwebgpu_wire::ResourceKind::Texture, tex_id.0),
                (libwebgpu_wire::ResourceKind::Buffer, buf_id.0),
            ],
        );

        assert_eq!(rt.quota_snapshot(client, dev_id).device_gpu_bytes, 0);
        rt.remove_client(client);
    }
}
