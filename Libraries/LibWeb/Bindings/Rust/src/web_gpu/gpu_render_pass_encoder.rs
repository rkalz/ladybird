/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPURenderPassEncoder, https://www.w3.org/TR/webgpu/#gpurenderpassencoder

use core::cell::RefCell;

use ak::Utf16String;
use libjs_rust::api::{Gc, MarkedVec, Trace, TypedArrayBase, Vm};
use libwebgpu_wire::{
    BindGroupId, Color, ComputePassTimestampWritesDesc, MAX_DYNAMIC_OFFSETS, MAX_OPS_PER_RENDER_PASS, RenderPassCmd,
    RenderPassColorAttachmentDesc, RenderPassDepthStencilAttachmentDesc, buffer_usage,
};

use crate::bindings::conversions::{BufferSource, UsvString, with_bytes_of_buffer};
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::bindings::{Exception, WebIdlResult};
use crate::web_gpu::{LabelSlot, ReferencedGpuObject};
use crate::web_gpu::gpu_bind_group::GPUBindGroup;
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_command_encoder::GPUCommandEncoder;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_query_set::GPUQuerySet;
use crate::web_gpu::gpu_render_bundle::GPURenderBundle;
use crate::web_gpu::gpu_render_pipeline::{GPUIndexFormat, GPURenderPipeline};
use crate::web_gpu::gpu_texture::GPUTexture;
use crate::web_gpu::gpu_texture_view::GPUTextureView;

#[derive(Clone, Copy, Trace)]
pub(crate) struct GPUColorDict {
    pub(crate) r: f64,
    pub(crate) g: f64,
    pub(crate) b: f64,
    pub(crate) a: f64,
}

#[derive(Clone, Trace)]
pub(crate) enum GPUColor {
    Sequence(Vec<f64>),
    GPUColorDict(GPUColorDict),
}

pub(crate) fn convert_gpu_color(color: &GPUColor) -> WebIdlResult<Color> {
    match color {
        GPUColor::GPUColorDict(d) => Ok(Color {
            r: d.r,
            g: d.g,
            b: d.b,
            a: d.a,
        }),
        GPUColor::Sequence(vals) => {
            if vals.len() != 4 {
                return Err(Exception::TypeError(Utf16String::from_utf8(
                    "GPUColor sequence must have exactly 4 elements",
                )));
            }
            Ok(Color {
                r: vals[0],
                g: vals[1],
                b: vals[2],
                a: vals[3],
            })
        }
    }
}

#[derive(Clone, Trace)]
pub(crate) enum GPUTextureOrTextureView {
    GPUTexture(Ref<GPUTexture>),
    GPUTextureView(Ref<GPUTextureView>),
}

impl GPUTextureOrTextureView {
    pub(crate) fn into_view(&self, vm: &Vm) -> Ref<GPUTextureView> {
        match self {
            Self::GPUTexture(tex) => GPUTexture::create_default_view(tex, vm),
            Self::GPUTextureView(view) => *view,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Trace)]
pub(crate) enum GPULoadOp {
    Load,
    Clear,
}

impl From<GPULoadOp> for libwebgpu_wire::LoadOp {
    fn from(op: GPULoadOp) -> Self {
        match op {
            GPULoadOp::Load => Self::Load,
            GPULoadOp::Clear => Self::Clear,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Trace)]
pub(crate) enum GPUStoreOp {
    Store,
    Discard,
}

impl From<GPUStoreOp> for libwebgpu_wire::StoreOp {
    fn from(op: GPUStoreOp) -> Self {
        match op {
            GPUStoreOp::Store => Self::Store,
            GPUStoreOp::Discard => Self::Discard,
        }
    }
}

#[derive(Clone, Trace)]
pub(crate) struct GPURenderPassColorAttachment {
    pub(crate) view: GPUTextureOrTextureView,
    pub(crate) depth_slice: Option<u32>,
    pub(crate) resolve_target: Option<GPUTextureOrTextureView>,
    pub(crate) clear_value: Option<GPUColor>,
    pub(crate) load_op: GPULoadOp,
    pub(crate) store_op: GPUStoreOp,
}

pub(crate) struct GPURenderPassDepthStencilAttachment {
    pub(crate) view: GPUTextureOrTextureView,
    pub(crate) depth_clear_value: Option<f32>,
    pub(crate) depth_load_op: Option<GPULoadOp>,
    pub(crate) depth_store_op: Option<GPUStoreOp>,
    pub(crate) depth_read_only: bool,
    pub(crate) stencil_clear_value: u32,
    pub(crate) stencil_load_op: Option<GPULoadOp>,
    pub(crate) stencil_store_op: Option<GPUStoreOp>,
    pub(crate) stencil_read_only: bool,
}

pub(crate) struct GPURenderPassTimestampWrites {
    pub(crate) query_set: Ref<GPUQuerySet>,
    pub(crate) beginning_of_pass_write_index: Option<u32>,
    pub(crate) end_of_pass_write_index: Option<u32>,
}

pub(crate) struct GPURenderPassDescriptor<'a> {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) color_attachments: MarkedVec<'a, Option<GPURenderPassColorAttachment>>,
    pub(crate) depth_stencil_attachment: Option<GPURenderPassDepthStencilAttachment>,
    pub(crate) occlusion_query_set: Option<Ref<GPUQuerySet>>,
    pub(crate) timestamp_writes: Option<GPURenderPassTimestampWrites>,
    pub(crate) max_draw_count: u64,
}

struct RenderPassState {
    open: bool,
    invalid_reason: Option<String>,
    debug_group_depth: u32,
    color_attachments: Vec<Option<RenderPassColorAttachmentDesc>>,
    depth_stencil_attachment: Option<RenderPassDepthStencilAttachmentDesc>,
    occlusion_query_set: Option<libwebgpu_wire::QuerySetId>,
    timestamp_writes: Option<ComputePassTimestampWritesDesc>,
    max_draw_count: u64,
    ops: Vec<RenderPassCmd>,
}

#[derive(Trace)]
pub(crate) struct GPURenderPassEncoder {
    encoder: Ref<GPUCommandEncoder>,
    #[gc(untraced)]
    state: RefCell<RenderPassState>,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPURenderPassEncoder {}

impl GPURenderPassEncoder {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        vm: &Vm,
        encoder: Ref<GPUCommandEncoder>,
        color_attachments: Vec<Option<RenderPassColorAttachmentDesc>>,
        depth_stencil_attachment: Option<RenderPassDepthStencilAttachmentDesc>,
        occlusion_query_set: Option<libwebgpu_wire::QuerySetId>,
        timestamp_writes: Option<ComputePassTimestampWritesDesc>,
        max_draw_count: u64,
        initial_error: Option<String>,
        label: &UsvString,
    ) -> Ref<Self> {
        allocate(vm, |_| Self {
            encoder,
            state: RefCell::new(RenderPassState {
                open: initial_error.is_none(),
                invalid_reason: initial_error,
                debug_group_depth: 0,
                color_attachments,
                depth_stencil_attachment,
                occlusion_query_set,
                timestamp_writes,
                max_draw_count,
                ops: Vec::with_capacity(32),
            }),
            label: LabelSlot::new(label),
        })
    }

    fn record_op(&self, op: RenderPassCmd, check_err: Option<String>) {
        let mut st = self.state.borrow_mut();
        if !st.open {
            if st.invalid_reason.is_none() {
                st.invalid_reason = Some("RenderPass command called after pass has ended".to_owned());
                self.encoder
                    .poison_from_pass("RenderPass command called after pass has ended");
            }
            return;
        }
        if let Some(err) = check_err {
            if st.invalid_reason.is_none() {
                st.invalid_reason = Some(err.clone());
                self.encoder.poison_from_pass(&err);
            }
            return;
        }
        if st.ops.len() >= MAX_OPS_PER_RENDER_PASS {
            let msg = format!("RenderPass exceeded max ops ({MAX_OPS_PER_RENDER_PASS})");
            st.invalid_reason = Some(msg.clone());
            self.encoder.poison_from_pass(&msg);
            return;
        }
        st.ops.push(op);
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
        let err = if pipeline.device() != self.encoder.device() {
            Some("GPURenderPassEncoder.setPipeline() pipeline belongs to another GPUDevice".to_owned())
        } else if pipeline.is_invalid() {
            Some("GPURenderPassEncoder.setPipeline() pipeline is invalid".to_owned())
        } else {
            self.encoder
                .track_object(cx.vm(), &pipeline, ReferencedGpuObject::RenderPipeline(pipeline));
            None
        };
        self.record_op(RenderPassCmd::SetPipeline(pipeline.id()), err);
        Ok(())
    }

    pub(crate) fn set_bind_group(
        &self,
        cx: &BrandedCallContext<'_>,
        index: u32,
        bind_group: Option<Ref<GPUBindGroup>>,
        dynamic_offsets: Vec<u32>,
    ) -> WebIdlResult<()> {
        let dev = self.encoder.device();
        let max_bgs = dev.raw_limits().max_bind_groups;
        let err = if index >= max_bgs {
            Some(format!(
                "GPURenderPassEncoder.setBindGroup() index {index} exceeds maxBindGroups={max_bgs}"
            ))
        } else if let Some(bg) = bind_group {
            if bg.device() != dev {
                Some("GPURenderPassEncoder.setBindGroup() bindGroup belongs to another GPUDevice".to_owned())
            } else if bg.is_invalid() {
                Some("GPURenderPassEncoder.setBindGroup() bindGroup is invalid".to_owned())
            } else if dynamic_offsets.len() > MAX_DYNAMIC_OFFSETS {
                Some("GPURenderPassEncoder.setBindGroup() too many dynamic offsets".to_owned())
            } else {
                self.encoder
                    .track_object(cx.vm(), &bg, ReferencedGpuObject::BindGroup(bg));
                None
            }
        } else {
            None
        };
        if let Some(bg) = bind_group {
            self.encoder
                .track_object(cx.vm(), &bg, ReferencedGpuObject::BindGroup(bg));
        }
        let bg_id: Option<BindGroupId> = bind_group.map(|b| b.id());
        self.record_op(
            RenderPassCmd::SetBindGroup {
                index,
                bind_group: bg_id,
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
                    "GPURenderPassEncoder.setBindGroup() dynamicOffsetsData is detached or out of bounds",
                ));
            }
        } else {
            let total_elems = (extent.byte_length / 4) as u64;
            let Some(end_elem) = dynamic_offsets_data_start.checked_add(u64::from(dynamic_offsets_data_length)) else {
                return Err(Exception::range_error(
                    "dynamicOffsetsDataStart + dynamicOffsetsDataLength overflow",
                ));
            };
            if end_elem > total_elems {
                return Err(Exception::range_error("dynamicOffsetsData slice out of bounds"));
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
        let dev = self.encoder.device();
        let max_bgs = dev.raw_limits().max_bind_groups;
        let err = if index >= max_bgs {
            Some("GPURenderPassEncoder.setBindGroup() index out of bounds".to_owned())
        } else if let Some(bg) = bind_group {
            if bg.device() != dev || bg.is_invalid() {
                Some("GPURenderPassEncoder.setBindGroup() invalid bindGroup".to_owned())
            } else {
                self.encoder
                    .track_object(cx.vm(), &bg, ReferencedGpuObject::BindGroup(bg));
                None
            }
        } else {
            None
        };
        self.record_op(
            RenderPassCmd::SetBindGroup {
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
        self.record_op(
            RenderPassCmd::ValidationError("maxImmediateSize is 0".to_owned()),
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
        let vm = cx.vm();
        let err = if buffer.device() != self.encoder.device() {
            Some("setIndexBuffer buffer belongs to another GPUDevice".to_owned())
        } else if buffer.is_invalid() || (buffer.usage_flags() & buffer_usage::INDEX) == 0 {
            Some("setIndexBuffer buffer is invalid or lacks INDEX usage".to_owned())
        } else {
            self.encoder.track_buffer(vm, buffer);
            None
        };
        self.record_op(
            RenderPassCmd::SetIndexBuffer {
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
        let vm = cx.vm();
        let max_vbs = self.encoder.device().raw_limits().max_vertex_buffers;
        let err = if slot >= max_vbs {
            Some(format!("setVertexBuffer slot {slot} >= maxVertexBuffers={max_vbs}"))
        } else if let Some(buf) = buffer {
            if buf.device() != self.encoder.device() {
                Some("setVertexBuffer buffer belongs to another GPUDevice".to_owned())
            } else if buf.is_invalid() || (buf.usage_flags() & buffer_usage::VERTEX) == 0 {
                Some("setVertexBuffer buffer is invalid or lacks VERTEX usage".to_owned())
            } else {
                self.encoder.track_buffer(vm, buf);
                None
            }
        } else {
            None
        };
        self.record_op(
            RenderPassCmd::SetVertexBuffer {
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
        self.record_op(
            RenderPassCmd::Draw {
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
        self.record_op(
            RenderPassCmd::DrawIndexed {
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
        cx: &BrandedCallContext<'_>,
        indirect_buffer: Ref<GPUBuffer>,
        indirect_offset: u64,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let err = if indirect_buffer.device() != self.encoder.device()
            || indirect_buffer.is_invalid()
            || (indirect_buffer.usage_flags() & buffer_usage::INDIRECT) == 0
        {
            Some("drawIndirect buffer is invalid or lacks INDIRECT usage".to_owned())
        } else {
            self.encoder.track_buffer(vm, indirect_buffer);
            None
        };
        self.record_op(
            RenderPassCmd::DrawIndirect {
                indirect_buffer: indirect_buffer.id(),
                indirect_offset,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn draw_indexed_indirect(
        &self,
        cx: &BrandedCallContext<'_>,
        indirect_buffer: Ref<GPUBuffer>,
        indirect_offset: u64,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let err = if indirect_buffer.device() != self.encoder.device()
            || indirect_buffer.is_invalid()
            || (indirect_buffer.usage_flags() & buffer_usage::INDIRECT) == 0
        {
            Some("drawIndexedIndirect buffer is invalid or lacks INDIRECT usage".to_owned())
        } else {
            self.encoder.track_buffer(vm, indirect_buffer);
            None
        };
        self.record_op(
            RenderPassCmd::DrawIndexedIndirect {
                indirect_buffer: indirect_buffer.id(),
                indirect_offset,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn set_viewport(
        &self,
        _: &BrandedCallContext<'_>,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) -> WebIdlResult<()> {
        let err = if width <= 0.0
            || height <= 0.0
            || !(0.0..=1.0).contains(&min_depth)
            || !(0.0..=1.0).contains(&max_depth)
            || min_depth > max_depth
        {
            Some("setViewport invalid dimensions or depth range".to_owned())
        } else {
            None
        };
        self.record_op(
            RenderPassCmd::SetViewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn set_scissor_rect(
        &self,
        _: &BrandedCallContext<'_>,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> WebIdlResult<()> {
        self.record_op(RenderPassCmd::SetScissorRect { x, y, width, height }, None);
        Ok(())
    }

    pub(crate) fn set_blend_constant(&self, _: &BrandedCallContext<'_>, color: GPUColor) -> WebIdlResult<()> {
        let c = convert_gpu_color(&color)?;
        self.record_op(RenderPassCmd::SetBlendConstant(c), None);
        Ok(())
    }

    pub(crate) fn set_stencil_reference(&self, _: &BrandedCallContext<'_>, reference: u32) -> WebIdlResult<()> {
        self.record_op(RenderPassCmd::SetStencilReference(reference), None);
        Ok(())
    }

    pub(crate) fn begin_occlusion_query(&self, _: &BrandedCallContext<'_>, query_index: u32) -> WebIdlResult<()> {
        self.record_op(RenderPassCmd::BeginOcclusionQuery(query_index), None);
        Ok(())
    }

    pub(crate) fn end_occlusion_query(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        self.record_op(RenderPassCmd::EndOcclusionQuery, None);
        Ok(())
    }

    pub(crate) fn execute_bundles(
        &self,
        cx: &BrandedCallContext<'_>,
        bundles: MarkedVec<'_, Ref<GPURenderBundle>>,
    ) -> WebIdlResult<()> {
        let dev = self.encoder.device();
        let mut ids = Vec::with_capacity(bundles.len());
        let mut err = None;
        for b in bundles.values().iter() {
            if b.device() != dev {
                err = Some("executeBundles bundle belongs to another GPUDevice".to_owned());
                break;
            }
            if b.is_invalid() {
                err = Some("executeBundles bundle is invalid".to_owned());
                break;
            }
            self.encoder
                .track_object(cx.vm(), b, ReferencedGpuObject::RenderBundle(*b));
            ids.push(b.id());
        }
        self.record_op(RenderPassCmd::ExecuteBundles(ids), err);
        Ok(())
    }

    pub(crate) fn push_debug_group(&self, _: &BrandedCallContext<'_>, group_label: UsvString) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if !st.open {
            if st.invalid_reason.is_none() {
                st.invalid_reason = Some("pushDebugGroup called after RenderPass ended".to_owned());
                self.encoder
                    .poison_from_pass("pushDebugGroup called after RenderPass ended");
            }
            return Ok(());
        }
        st.debug_group_depth += 1;
        st.ops.push(RenderPassCmd::PushDebugGroup(group_label.to_utf8()));
        Ok(())
    }

    pub(crate) fn pop_debug_group(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if !st.open {
            if st.invalid_reason.is_none() {
                st.invalid_reason = Some("popDebugGroup called after RenderPass ended".to_owned());
                self.encoder
                    .poison_from_pass("popDebugGroup called after RenderPass ended");
            }
            return Ok(());
        }
        if st.debug_group_depth == 0 {
            let msg = "popDebugGroup called without matching pushDebugGroup".to_owned();
            st.invalid_reason = Some(msg.clone());
            self.encoder.poison_from_pass(&msg);
            return Ok(());
        }
        st.debug_group_depth -= 1;
        st.ops.push(RenderPassCmd::PopDebugGroup);
        Ok(())
    }

    pub(crate) fn insert_debug_marker(&self, _: &BrandedCallContext<'_>, marker_label: UsvString) -> WebIdlResult<()> {
        self.record_op(RenderPassCmd::InsertDebugMarker(marker_label.to_utf8()), None);
        Ok(())
    }

    pub(crate) fn end(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if !st.open {
            if st.invalid_reason.is_none() {
                self.encoder.poison_from_pass("GPURenderPassEncoder.end() called twice");
            }
            self.encoder.unlock_from_pass();
            return Ok(());
        }
        st.open = false;
        if st.debug_group_depth != 0 && st.invalid_reason.is_none() {
            let msg = "GPURenderPassEncoder ended with unclosed debug group".to_owned();
            st.invalid_reason = Some(msg.clone());
            self.encoder.poison_from_pass(&msg);
        }
        if let Some(reason) = &st.invalid_reason {
            self.encoder.poison_from_pass(reason);
            self.encoder.unlock_from_pass();
            return Ok(());
        }
        let cmd = libwebgpu_wire::EncodedGpuCmd::RenderPass {
            label: self.label.get().to_utf8(),
            color_attachments: core::mem::take(&mut st.color_attachments),
            depth_stencil_attachment: st.depth_stencil_attachment.take(),
            occlusion_query_set: st.occlusion_query_set,
            timestamp_writes: st.timestamp_writes,
            max_draw_count: st.max_draw_count,
            ops: core::mem::take(&mut st.ops),
        };
        self.encoder.push_render_pass(cmd);
        Ok(())
    }
}
