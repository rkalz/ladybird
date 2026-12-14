/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Pure-Rust WebGPU runtime (`wgpu` + `naga`) for Ladybird's sandboxed `WebGPUServer`.

#![forbid(unsafe_code)]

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
}
