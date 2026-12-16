/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPURenderBundleEncoder, https://www.w3.org/TR/webgpu/#gpurenderbundleencoder

use core::cell::RefCell;

use libjs_rust::api::{Gc, GcRefCell, Trace, TypedArrayBase, Vm};
use libwebgpu_wire::{
    MAX_DYNAMIC_OFFSETS, MAX_OPS_PER_RENDER_PASS, RenderBundleCmd, RenderBundleCreateDesc, RenderBundleEncoderDesc,
    RenderBundleId, buffer_usage,
};

use crate::bindings::conversions::{BufferSource, UsvString, with_bytes_of_buffer};
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::bindings::{Exception, WebIdlResult};
use crate::web_gpu::{LabelSlot, ReferencedGpuObject};
use crate::web_gpu::gpu::GPUTextureFormat;
use crate::web_gpu::gpu_bind_group::GPUBindGroup;
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_render_bundle::{GPURenderBundle, GPURenderBundleDescriptor};
use crate::web_gpu::gpu_render_pipeline::{GPUIndexFormat, GPURenderPipeline};

pub(crate) struct GPURenderPassLayout {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) color_formats: Vec<Option<GPUTextureFormat>>,
    pub(crate) depth_stencil_format: Option<GPUTextureFormat>,
    pub(crate) sample_count: u32,
}

pub(crate) struct GPURenderBundleEncoderDescriptor {
    pub(crate) parent: GPURenderPassLayout,
    pub(crate) depth_read_only: bool,
    pub(crate) stencil_read_only: bool,
}

struct RenderBundleEncoderState {
    open: bool,
    invalid_reason: Option<String>,
    debug_group_depth: u32,
    descriptor: RenderBundleEncoderDesc,
    commands: Vec<RenderBundleCmd>,
}

#[derive(Trace)]
pub(crate) struct GPURenderBundleEncoder {
    device: Ref<GPUDevice>,
    referenced_objects: GcRefCell<Vec<ReferencedGpuObject>>,
    #[gc(untraced)]
    seen_objects: RefCell<std::collections::HashSet<usize>>,
    #[gc(untraced)]
    state: RefCell<RenderBundleEncoderState>,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPURenderBundleEncoder {}

impl GPURenderBundleEncoder {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        descriptor: RenderBundleEncoderDesc,
        label: &UsvString,
    ) -> Ref<Self> {
        allocate(vm, |_| Self {
            device,
            referenced_objects: GcRefCell::new(Vec::new()),
            seen_objects: RefCell::new(std::collections::HashSet::new()),
            state: RefCell::new(RenderBundleEncoderState {
                open: true,
                invalid_reason: None,
                debug_group_depth: 0,
                descriptor,
                commands: Vec::with_capacity(16),
            }),
            label: LabelSlot::new(label),
        })
    }

    fn track_object<T: Trace>(&self, vm: &Vm, cell: &Ref<T>, obj: ReferencedGpuObject) {
        let key = cell.as_ptr().addr();
        if self.seen_objects.borrow_mut().insert(key) {
            self.referenced_objects.borrow_mut(vm).push(obj);
        }
    }

    fn record(&self, cmd: RenderBundleCmd, err: Option<String>) {
        let mut st = self.state.borrow_mut();
        if !st.open {
            return;
        }
        if let Some(e) = err {
            if st.invalid_reason.is_none() {
                st.invalid_reason = Some(e);
            }
            return;
        }
        if st.commands.len() >= MAX_OPS_PER_RENDER_PASS {
            st.invalid_reason = Some("RenderBundle exceeded max ops".to_owned());
            return;
        }
        st.commands.push(cmd);
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }

    pub(crate) fn set_pipeline(
        &self,
        cx: &BrandedCallContext<'_>,
        pipeline: Ref<GPURenderPipeline>,
    ) -> WebIdlResult<()> {
        let err = if pipeline.device() != self.device || pipeline.is_invalid() {
            Some("GPURenderBundleEncoder.setPipeline() invalid pipeline".to_owned())
        } else {
            self.track_object(cx.vm(), &pipeline, ReferencedGpuObject::RenderPipeline(pipeline));
            None
        };
        self.record(RenderBundleCmd::SetPipeline(pipeline.id()), err);
        Ok(())
    }

    pub(crate) fn set_bind_group(
        &self,
        cx: &BrandedCallContext<'_>,
        index: u32,
        bind_group: Option<Ref<GPUBindGroup>>,
        dynamic_offsets: Vec<u32>,
    ) -> WebIdlResult<()> {
        let max_bgs = self.device.raw_limits().max_bind_groups;
        let err = if index >= max_bgs {
            Some("GPURenderBundleEncoder.setBindGroup() index out of bounds".to_owned())
        } else if let Some(bg) = bind_group {
            if bg.device() != self.device || bg.is_invalid() || dynamic_offsets.len() > MAX_DYNAMIC_OFFSETS {
                Some("GPURenderBundleEncoder.setBindGroup() invalid bindGroup".to_owned())
            } else {
                self.track_object(cx.vm(), &bg, ReferencedGpuObject::BindGroup(bg));
                None
            }
        } else {
            None
        };
        self.record(
            RenderBundleCmd::SetBindGroup {
                index,
                bind_group: bind_group.map(|b| b.id()),
                dynamic_offsets,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn set_bind_group_typed_array(
        &self,
        cx: &BrandedCallContext<'_>,
        index: u32,
        bind_group: Option<Ref<GPUBindGroup>>,
        dynamic_offsets_data: Gc<TypedArrayBase>,
        dynamic_offsets_data_start: u64,
        dynamic_offsets_data_length: u32,
    ) -> WebIdlResult<()> {
        let extent = BufferSource::TypedArray(dynamic_offsets_data).extent();
        let mut offsets = Vec::new();
        if extent.is_out_of_bounds || extent.buffer.is_detached() {
            if dynamic_offsets_data_start != 0 || dynamic_offsets_data_length != 0 {
                return Err(Exception::range_error(
                    "GPURenderBundleEncoder.setBindGroup() dynamicOffsetsData is detached or out of bounds",
                ));
            }
        } else {
            let total_elems = (extent.byte_length / 4) as u64;
            let Some(end_elem) = dynamic_offsets_data_start.checked_add(u64::from(dynamic_offsets_data_length)) else {
                return Err(Exception::range_error("offset overflow"));
            };
            if end_elem > total_elems {
                return Err(Exception::range_error("slice out of bounds"));
            }
            let byte_start = extent
                .byte_offset
                .saturating_add((dynamic_offsets_data_start as usize).saturating_mul(4));
            let byte_len = (dynamic_offsets_data_length as usize).saturating_mul(4);
            offsets.reserve(dynamic_offsets_data_length as usize);
            if byte_len > 0 {
                // SAFETY: Reading `bytes` into `offsets` neither runs script nor allocates a GC cell.
                unsafe {
                    with_bytes_of_buffer(&extent.buffer, byte_start..byte_start + byte_len, |bytes| {
                        for chunk in bytes.as_chunks::<4>().0 {
                            offsets.push(u32::from_ne_bytes(*chunk));
                        }
                    });
                }
            }
        }
        let max_bgs = self.device.raw_limits().max_bind_groups;
        let err = if index >= max_bgs {
            Some("GPURenderBundleEncoder.setBindGroup() index out of bounds".to_owned())
        } else if let Some(bg) = bind_group {
            if bg.device() != self.device || bg.is_invalid() {
                Some("GPURenderBundleEncoder.setBindGroup() invalid bindGroup".to_owned())
            } else {
                None
            }
        } else {
            None
        };
        if let Some(bg) = bind_group {
            self.track_object(cx.vm(), &bg, ReferencedGpuObject::BindGroup(bg));
        }
        self.record(
            RenderBundleCmd::SetBindGroup {
                index,
                bind_group: bind_group.map(|b| b.id()),
                dynamic_offsets: offsets,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn set_immediates(
        &self,
        _: &BrandedCallContext<'_>,
        _range_offset: u32,
        _data: crate::webidl::buffers::AllowSharedBufferSource,
        _data_offset: u64,
        _data_size: Option<u64>,
    ) -> WebIdlResult<()> {
        self.record(
            RenderBundleCmd::ValidationError("maxImmediateSize is 0".to_owned()),
            Some("maxImmediateSize is 0".to_owned()),
        );
        Ok(())
    }

    pub(crate) fn set_index_buffer(
        &self,
        cx: &BrandedCallContext<'_>,
        buffer: Ref<GPUBuffer>,
        index_format: GPUIndexFormat,
        offset: u64,
        size: Option<u64>,
    ) -> WebIdlResult<()> {
        let err = if buffer.device() != self.device
            || buffer.is_invalid()
            || (buffer.usage_flags() & buffer_usage::INDEX) == 0
        {
            Some("setIndexBuffer buffer invalid or lacks INDEX usage".to_owned())
        } else {
            self.track_object(cx.vm(), &buffer, ReferencedGpuObject::Buffer(buffer));
            None
        };
        self.record(
            RenderBundleCmd::SetIndexBuffer {
                buffer: buffer.id(),
                index_format: index_format.into(),
                offset,
                size,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn set_vertex_buffer(
        &self,
        cx: &BrandedCallContext<'_>,
        slot: u32,
        buffer: Option<Ref<GPUBuffer>>,
        offset: u64,
        size: Option<u64>,
    ) -> WebIdlResult<()> {
        let max_vbs = self.device.raw_limits().max_vertex_buffers;
        let err = if slot >= max_vbs {
            Some("setVertexBuffer slot out of bounds".to_owned())
        } else if let Some(buf) = buffer {
            if buf.device() != self.device || buf.is_invalid() || (buf.usage_flags() & buffer_usage::VERTEX) == 0 {
                Some("setVertexBuffer buffer invalid or lacks VERTEX usage".to_owned())
            } else {
                self.track_object(cx.vm(), &buf, ReferencedGpuObject::Buffer(buf));
                None
            }
        } else {
            None
        };
        self.record(
            RenderBundleCmd::SetVertexBuffer {
                slot,
                buffer: buffer.map(|b| b.id()),
                offset,
                size,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn draw(
        &self,
        _: &BrandedCallContext<'_>,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) -> WebIdlResult<()> {
        self.record(
            RenderBundleCmd::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
            None,
        );
        Ok(())
    }

    pub(crate) fn draw_indexed(
        &self,
        _: &BrandedCallContext<'_>,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) -> WebIdlResult<()> {
        self.record(
            RenderBundleCmd::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            },
            None,
        );
        Ok(())
    }

    pub(crate) fn draw_indirect(
        &self,
        _: &BrandedCallContext<'_>,
        indirect_buffer: Ref<GPUBuffer>,
        indirect_offset: u64,
    ) -> WebIdlResult<()> {
        let err = if indirect_buffer.device() != self.device
            || indirect_buffer.is_invalid()
            || (indirect_buffer.usage_flags() & buffer_usage::INDIRECT) == 0
        {
            Some("drawIndirect buffer invalid or lacks INDIRECT usage".to_owned())
        } else {
            None
        };
        self.record(
            RenderBundleCmd::DrawIndirect {
                indirect_buffer: indirect_buffer.id(),
                indirect_offset,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn draw_indexed_indirect(
        &self,
        _: &BrandedCallContext<'_>,
        indirect_buffer: Ref<GPUBuffer>,
        indirect_offset: u64,
    ) -> WebIdlResult<()> {
        let err = if indirect_buffer.device() != self.device
            || indirect_buffer.is_invalid()
            || (indirect_buffer.usage_flags() & buffer_usage::INDIRECT) == 0
        {
            Some("drawIndexedIndirect buffer invalid or lacks INDIRECT usage".to_owned())
        } else {
            None
        };
        self.record(
            RenderBundleCmd::DrawIndexedIndirect {
                indirect_buffer: indirect_buffer.id(),
                indirect_offset,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn push_debug_group(&self, _: &BrandedCallContext<'_>, group_label: UsvString) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if st.open {
            st.debug_group_depth += 1;
            st.commands.push(RenderBundleCmd::PushDebugGroup(group_label.to_utf8()));
        }
        Ok(())
    }

    pub(crate) fn pop_debug_group(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if st.open {
            if st.debug_group_depth == 0 {
                st.invalid_reason = Some("popDebugGroup without matching pushDebugGroup".to_owned());
            } else {
                st.debug_group_depth -= 1;
                st.commands.push(RenderBundleCmd::PopDebugGroup);
            }
        }
        Ok(())
    }

    pub(crate) fn insert_debug_marker(&self, _: &BrandedCallContext<'_>, marker_label: UsvString) -> WebIdlResult<()> {
        self.record(RenderBundleCmd::InsertDebugMarker(marker_label.to_utf8()), None);
        Ok(())
    }

    pub(crate) fn finish(
        &self,
        cx: &BrandedCallContext<'_>,
        descriptor: GPURenderBundleDescriptor,
    ) -> WebIdlResult<Ref<GPURenderBundle>> {
        let vm = cx.vm();
        let mut st = self.state.borrow_mut();
        if !st.open {
            let err = "GPURenderBundleEncoder.finish() called twice";
            self.device.record_client_validation_error(vm, err);
            return Ok(GPURenderBundle::create(
                vm,
                self.device,
                RenderBundleId::INVALID,
                Vec::new(),
                true,
                &descriptor.parent.label,
            ));
        }
        st.open = false;
        if st.debug_group_depth != 0 && st.invalid_reason.is_none() {
            st.invalid_reason = Some("GPURenderBundleEncoder ended with unclosed debug group".to_owned());
        }
        if let Some(reason) = &st.invalid_reason {
            self.device.record_client_validation_error(vm, reason);
            return Ok(GPURenderBundle::create(
                vm,
                self.device,
                RenderBundleId::INVALID,
                Vec::new(),
                true,
                &descriptor.parent.label,
            ));
        }
        let bundle_id = if let Some(client) = self.device.live_client()
            && !self.device.is_lost()
        {
            let create_desc = RenderBundleCreateDesc {
                descriptor: st.descriptor.clone(),
                finish_label: descriptor.parent.label.to_utf8(),
                commands: core::mem::take(&mut st.commands),
            };
            client.create_render_bundle(self.device.id(), &create_desc)
        } else {
            RenderBundleId::INVALID
        };
        self.seen_objects.borrow_mut().clear();
        let referenced_objects = core::mem::take(&mut *self.referenced_objects.borrow_mut(vm));
        Ok(GPURenderBundle::create(
            vm,
            self.device,
            bundle_id,
            referenced_objects,
            !bundle_id.is_valid(),
            &descriptor.parent.label,
        ))
    }
}
