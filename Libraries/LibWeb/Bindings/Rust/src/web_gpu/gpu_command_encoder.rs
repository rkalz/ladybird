/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUCommandEncoder, https://www.w3.org/TR/webgpu/#gpucommandencoder

use core::cell::RefCell;

use libjs_rust::api::{GcRefCell, Trace, Vm};
use libwebgpu_wire::{
    Color, CommandBufferId, ComputePassCmd, ComputePassTimestampWritesDesc, EncodedCommandBuffer, EncodedGpuCmd,
    MAX_COMMANDS_PER_BUFFER, RenderPassColorAttachmentDesc, RenderPassDepthStencilAttachmentDesc,
    TexelCopyBufferInfoDesc, TexelCopyBufferLayoutDesc, TexelCopyTextureInfoDesc, buffer_usage,
};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::{LabelSlot, ReferencedGpuObject};
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_command_buffer::{GPUCommandBuffer, GPUCommandBufferDescriptor};
use crate::web_gpu::gpu_compute_pass_encoder::{GPUComputePassDescriptor, GPUComputePassEncoder};
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_query_set::GPUQuerySet;
use crate::web_gpu::gpu_render_pass_encoder::{GPURenderPassDescriptor, GPURenderPassEncoder, convert_gpu_color};
use crate::web_gpu::gpu_texture::{GPUExtent3D, GPUOrigin3D, GPUTexture, convert_extent_3d, convert_origin_3d};
use crate::web_gpu::gpu_texture_view::GPUTextureAspect;

pub(crate) struct GPUTexelCopyBufferLayout {
    pub(crate) offset: u64,
    pub(crate) bytes_per_row: Option<u32>,
    pub(crate) rows_per_image: Option<u32>,
}

pub(crate) struct GPUTexelCopyBufferInfo {
    pub(crate) parent: GPUTexelCopyBufferLayout,
    pub(crate) buffer: Ref<GPUBuffer>,
}

pub(crate) struct GPUTexelCopyTextureInfo {
    pub(crate) texture: Ref<GPUTexture>,
    pub(crate) mip_level: u32,
    pub(crate) origin: GPUOrigin3D,
    pub(crate) aspect: GPUTextureAspect,
}

impl From<&GPUTexelCopyBufferLayout> for TexelCopyBufferLayoutDesc {
    fn from(l: &GPUTexelCopyBufferLayout) -> Self {
        Self {
            offset: l.offset,
            bytes_per_row: l.bytes_per_row,
            rows_per_image: l.rows_per_image,
        }
    }
}

pub(crate) struct GPUCommandEncoderDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EncoderStatus {
    Open,
    Locked,
    Ended,
}

struct CommandEncoderState {
    status: EncoderStatus,
    validation_error: Option<String>,
    debug_group_depth: u32,
    commands: Vec<EncodedGpuCmd>,
}

#[derive(Trace)]
pub(crate) struct GPUCommandEncoder {
    device: Ref<GPUDevice>,
    referenced_buffers: GcRefCell<Vec<Ref<GPUBuffer>>>,
    #[gc(untraced)]
    seen_buffers: RefCell<std::collections::HashSet<usize>>,
    referenced_objects: GcRefCell<Vec<ReferencedGpuObject>>,
    #[gc(untraced)]
    seen_objects: RefCell<std::collections::HashSet<usize>>,
    #[gc(untraced)]
    state: RefCell<CommandEncoderState>,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPUCommandEncoder {}

impl GPUCommandEncoder {
    pub(crate) fn create(vm: &Vm, device: Ref<GPUDevice>, label: &UsvString) -> Ref<Self> {
        allocate(vm, |_| Self {
            device,
            referenced_buffers: GcRefCell::new(Vec::new()),
            seen_buffers: RefCell::new(std::collections::HashSet::new()),
            referenced_objects: GcRefCell::new(Vec::new()),
            seen_objects: RefCell::new(std::collections::HashSet::new()),
            state: RefCell::new(CommandEncoderState {
                status: EncoderStatus::Open,
                validation_error: None,
                debug_group_depth: 0,
                commands: Vec::with_capacity(8),
            }),
            label: LabelSlot::new(label),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn track_buffer(&self, vm: &Vm, buffer: Ref<GPUBuffer>) {
        let key = core::ptr::from_ref::<GPUBuffer>(&*buffer) as usize;
        if self.seen_buffers.borrow_mut().insert(key) {
            self.referenced_buffers.borrow_mut(vm).push(buffer);
        }
    }

    pub(crate) fn track_object<T: Trace>(&self, vm: &Vm, cell: &Ref<T>, obj: ReferencedGpuObject) {
        let key = cell.as_ptr().addr();
        if self.seen_objects.borrow_mut().insert(key) {
            self.referenced_objects.borrow_mut(vm).push(obj);
        }
    }

    pub(crate) fn poison_from_pass(&self, reason: &str) {
        let mut st = self.state.borrow_mut();
        if st.validation_error.is_none() {
            st.validation_error = Some(reason.to_owned());
        }
        if st.status == EncoderStatus::Locked {
            st.status = EncoderStatus::Open;
        }
    }

    pub(crate) fn unlock_from_pass(&self) {
        let mut st = self.state.borrow_mut();
        if st.status == EncoderStatus::Locked {
            st.status = EncoderStatus::Open;
        }
    }

    pub(crate) fn complete_compute_pass(
        &self,
        timestamp_writes: Option<ComputePassTimestampWritesDesc>,
        ops: Vec<ComputePassCmd>,
        pass_error: Option<String>,
    ) {
        let mut st = self.state.borrow_mut();
        if st.status == EncoderStatus::Locked {
            st.status = EncoderStatus::Open;
        }
        if let Some(err) = pass_error {
            if st.validation_error.is_none() {
                st.validation_error = Some(err);
            }
            return;
        }
        if st.commands.len() >= MAX_COMMANDS_PER_BUFFER {
            if st.validation_error.is_none() {
                st.validation_error = Some(format!(
                    "GPUCommandEncoder exceeded maximum command count ({MAX_COMMANDS_PER_BUFFER})"
                ));
            }
            return;
        }
        st.commands.push(EncodedGpuCmd::ComputePass { timestamp_writes, ops });
    }

    pub(crate) fn push_render_pass(&self, cmd: EncodedGpuCmd) {
        let mut st = self.state.borrow_mut();
        if st.status == EncoderStatus::Locked {
            st.status = EncoderStatus::Open;
        }
        if st.validation_error.is_some() {
            return;
        }
        if st.commands.len() >= MAX_COMMANDS_PER_BUFFER {
            st.validation_error = Some(format!(
                "GPUCommandEncoder exceeded maximum command count ({MAX_COMMANDS_PER_BUFFER})"
            ));
            return;
        }
        st.commands.push(cmd);
    }

    fn record_cmd(&self, cmd: EncodedGpuCmd, check_err: Option<String>) {
        let mut st = self.state.borrow_mut();
        if st.status != EncoderStatus::Open {
            if st.validation_error.is_none() {
                st.validation_error =
                    Some("GPUCommandEncoder command called while encoder is locked or ended".to_owned());
            }
            return;
        }
        if let Some(err) = check_err {
            if st.validation_error.is_none() {
                st.validation_error = Some(err);
            }
            return;
        }
        if st.commands.len() >= MAX_COMMANDS_PER_BUFFER {
            if st.validation_error.is_none() {
                st.validation_error = Some(format!(
                    "GPUCommandEncoder exceeded maximum command count ({MAX_COMMANDS_PER_BUFFER})"
                ));
            }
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

    pub(crate) fn begin_compute_pass(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUComputePassDescriptor,
    ) -> WebIdlResult<Ref<GPUComputePassEncoder>> {
        let mut initial_error = None;
        let mut ts_desc = None;

        if let Some(ts) = &descriptor.timestamp_writes {
            if ts.query_set.device() != this.device {
                initial_error = Some("timestampWrites.querySet belongs to another GPUDevice".to_owned());
            } else if ts.query_set.is_invalid() {
                initial_error = Some("timestampWrites.querySet is invalid".to_owned());
            } else {
                this.track_object(cx.vm(), &ts.query_set, ReferencedGpuObject::QuerySet(ts.query_set));
                ts_desc = Some(ComputePassTimestampWritesDesc {
                    query_set: ts.query_set.id(),
                    beginning_of_pass_write_index: ts.beginning_of_pass_write_index,
                    end_of_pass_write_index: ts.end_of_pass_write_index,
                });
            }
        }

        {
            let mut st = this.state.borrow_mut();
            if st.status != EncoderStatus::Open {
                let msg = "beginComputePass() called while GPUCommandEncoder is locked or already finished";
                if st.validation_error.is_none() {
                    st.validation_error = Some(msg.to_owned());
                }
                initial_error = Some(msg.to_owned());
            } else if let Some(ref err) = initial_error {
                if st.validation_error.is_none() {
                    st.validation_error = Some(err.clone());
                }
            } else {
                st.status = EncoderStatus::Locked;
            }
        }

        Ok(GPUComputePassEncoder::create(
            cx.vm(),
            *this,
            ts_desc,
            initial_error,
            &descriptor.parent.label,
        ))
    }

    pub(crate) fn begin_render_pass(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPURenderPassDescriptor<'_>,
    ) -> WebIdlResult<Ref<GPURenderPassEncoder>> {
        let vm = cx.vm();
        let mut initial_error = None;

        let mut color_attachments = Vec::with_capacity(descriptor.color_attachments.len());
        for opt_att in descriptor.color_attachments.values().iter() {
            let Some(att) = opt_att else {
                color_attachments.push(None);
                continue;
            };
            let view = att.view.into_view(vm);
            this.track_object(vm, &view, ReferencedGpuObject::TextureView(view));
            if view.device() != this.device || view.is_invalid() {
                if initial_error.is_none() {
                    initial_error =
                        Some("beginRenderPass() colorAttachment.view is invalid or from another device".to_owned());
                }
            }
            let resolve_target = match &att.resolve_target {
                Some(rt) => {
                    let rt_view = rt.into_view(vm);
                    this.track_object(vm, &rt_view, ReferencedGpuObject::TextureView(rt_view));
                    if (rt_view.device() != this.device || rt_view.is_invalid()) && initial_error.is_none() {
                        initial_error = Some(
                            "beginRenderPass() colorAttachment.resolveTarget is invalid or from another device"
                                .to_owned(),
                        );
                    }
                    Some(rt_view.id())
                }
                None => None,
            };
            let clear_value = match &att.clear_value {
                Some(c) => convert_gpu_color(c)?,
                None => Color {
                    r: 0.0,
                    g: 0.0,
                    b: 0.0,
                    a: 0.0,
                },
            };
            color_attachments.push(Some(RenderPassColorAttachmentDesc {
                view: view.id(),
                depth_slice: att.depth_slice,
                resolve_target,
                clear_value,
                load_op: att.load_op.into(),
                store_op: att.store_op.into(),
            }));
        }

        let depth_stencil_attachment = if let Some(ds) = &descriptor.depth_stencil_attachment {
            let view = ds.view.into_view(vm);
            this.track_object(vm, &view, ReferencedGpuObject::TextureView(view));
            if (view.device() != this.device || view.is_invalid()) && initial_error.is_none() {
                initial_error =
                    Some("beginRenderPass() depthStencilAttachment.view is invalid or from another device".to_owned());
            }
            Some(RenderPassDepthStencilAttachmentDesc {
                view: view.id(),
                depth_clear_value: ds.depth_clear_value,
                depth_load_op: ds.depth_load_op.map(Into::into),
                depth_store_op: ds.depth_store_op.map(Into::into),
                depth_read_only: ds.depth_read_only,
                stencil_clear_value: ds.stencil_clear_value,
                stencil_load_op: ds.stencil_load_op.map(Into::into),
                stencil_store_op: ds.stencil_store_op.map(Into::into),
                stencil_read_only: ds.stencil_read_only,
            })
        } else {
            None
        };

        let occlusion_query_set = if let Some(qs) = descriptor.occlusion_query_set {
            this.track_object(vm, &qs, ReferencedGpuObject::QuerySet(qs));
            if (qs.device() != this.device || qs.is_invalid()) && initial_error.is_none() {
                initial_error =
                    Some("beginRenderPass() occlusionQuerySet is invalid or from another device".to_owned());
            }
            Some(qs.id())
        } else {
            None
        };

        let mut ts_desc = None;
        if let Some(ts) = &descriptor.timestamp_writes {
            if ts.query_set.device() != this.device || ts.query_set.is_invalid() {
                if initial_error.is_none() {
                    initial_error =
                        Some("beginRenderPass() timestampWrites.querySet is invalid or from another device".to_owned());
                }
            } else {
                this.track_object(vm, &ts.query_set, ReferencedGpuObject::QuerySet(ts.query_set));
                ts_desc = Some(ComputePassTimestampWritesDesc {
                    query_set: ts.query_set.id(),
                    beginning_of_pass_write_index: ts.beginning_of_pass_write_index,
                    end_of_pass_write_index: ts.end_of_pass_write_index,
                });
            }
        }

        {
            let mut st = this.state.borrow_mut();
            if st.status != EncoderStatus::Open {
                let msg = "beginRenderPass() called while GPUCommandEncoder is locked or already finished";
                if st.validation_error.is_none() {
                    st.validation_error = Some(msg.to_owned());
                }
                initial_error = Some(msg.to_owned());
            } else if let Some(ref err) = initial_error {
                if st.validation_error.is_none() {
                    st.validation_error = Some(err.clone());
                }
            } else {
                st.status = EncoderStatus::Locked;
            }
        }

        Ok(GPURenderPassEncoder::create(
            vm,
            *this,
            color_attachments,
            depth_stencil_attachment,
            occlusion_query_set,
            ts_desc,
            descriptor.max_draw_count,
            initial_error,
            &descriptor.parent.label,
        ))
    }

    pub(crate) fn copy_whole_buffer_to_buffer(
        &self,
        cx: &BrandedCallContext<'_>,
        source: Ref<GPUBuffer>,
        destination: Ref<GPUBuffer>,
        size: Option<u64>,
    ) -> WebIdlResult<()> {
        let copy_size = size.unwrap_or_else(|| source.byte_size());
        self.copy_buffer_to_buffer(cx, source, 0, destination, 0, Some(copy_size))
    }

    pub(crate) fn copy_buffer_to_buffer(
        &self,
        cx: &BrandedCallContext<'_>,
        source: Ref<GPUBuffer>,
        source_offset: u64,
        destination: Ref<GPUBuffer>,
        destination_offset: u64,
        size: Option<u64>,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let copy_size = match size {
            Some(s) => s,
            None => match source.byte_size().checked_sub(source_offset) {
                Some(rem) => rem,
                None => {
                    self.record_cmd(
                        EncodedGpuCmd::CopyBufferToBuffer {
                            src: source.id(),
                            src_offset: source_offset,
                            dst: destination.id(),
                            dst_offset: destination_offset,
                            size: 0,
                        },
                        Some("copyBufferToBuffer() sourceOffset exceeds source buffer size".to_owned()),
                    );
                    return Ok(());
                }
            },
        };

        let err = if source == destination {
            Some("copyBufferToBuffer() source and destination must not be the same GPUBuffer".to_owned())
        } else if source.device() != self.device || destination.device() != self.device {
            Some("copyBufferToBuffer() source or destination belongs to another GPUDevice".to_owned())
        } else if source.is_invalid() || destination.is_invalid() {
            Some("copyBufferToBuffer() references an invalid GPUBuffer".to_owned())
        } else if (source.usage_flags() & buffer_usage::COPY_SRC) == 0 {
            Some("copyBufferToBuffer() source lacks COPY_SRC usage".to_owned())
        } else if (destination.usage_flags() & buffer_usage::COPY_DST) == 0 {
            Some("copyBufferToBuffer() destination lacks COPY_DST usage".to_owned())
        } else if !source_offset.is_multiple_of(4)
            || !destination_offset.is_multiple_of(4)
            || !copy_size.is_multiple_of(4)
        {
            Some("copyBufferToBuffer() offsets and size must be multiples of 4".to_owned())
        } else if source_offset
            .checked_add(copy_size)
            .is_none_or(|end| end > source.byte_size())
            || destination_offset
                .checked_add(copy_size)
                .is_none_or(|end| end > destination.byte_size())
        {
            Some("copyBufferToBuffer() range exceeds buffer bounds".to_owned())
        } else {
            self.track_buffer(vm, source);
            self.track_buffer(vm, destination);
            None
        };

        self.record_cmd(
            EncodedGpuCmd::CopyBufferToBuffer {
                src: source.id(),
                src_offset: source_offset,
                dst: destination.id(),
                dst_offset: destination_offset,
                size: copy_size,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn clear_buffer(
        &self,
        cx: &BrandedCallContext<'_>,
        buffer: Ref<GPUBuffer>,
        offset: u64,
        size: Option<u64>,
    ) -> WebIdlResult<()> {
        let err = if buffer.device() != self.device {
            Some("clearBuffer() buffer belongs to another GPUDevice".to_owned())
        } else if buffer.is_invalid() {
            Some("clearBuffer() references an invalid GPUBuffer".to_owned())
        } else if (buffer.usage_flags() & buffer_usage::COPY_DST) == 0 {
            Some("clearBuffer() buffer lacks COPY_DST usage".to_owned())
        } else if offset > buffer.byte_size() {
            Some("clearBuffer() offset exceeds buffer size".to_owned())
        } else {
            let eff_size = size.unwrap_or(buffer.byte_size() - offset);
            if !offset.is_multiple_of(4) || !eff_size.is_multiple_of(4) {
                Some("clearBuffer() offset and size must be multiples of 4".to_owned())
            } else if offset.checked_add(eff_size).is_none_or(|end| end > buffer.byte_size()) {
                Some("clearBuffer() range exceeds buffer size".to_owned())
            } else {
                self.track_buffer(cx.vm(), buffer);
                None
            }
        };
        self.record_cmd(
            EncodedGpuCmd::ClearBuffer {
                buffer: buffer.id(),
                offset,
                size,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn resolve_query_set(
        &self,
        cx: &BrandedCallContext<'_>,
        query_set: Ref<GPUQuerySet>,
        first_query: u32,
        query_count: u32,
        destination: Ref<GPUBuffer>,
        destination_offset: u64,
    ) -> WebIdlResult<()> {
        let err = if query_set.device() != self.device || destination.device() != self.device {
            Some("resolveQuerySet() querySet or destination belongs to another GPUDevice".to_owned())
        } else if query_set.is_invalid() || destination.is_invalid() {
            Some("resolveQuerySet() references an invalid GPUQuerySet or GPUBuffer".to_owned())
        } else {
            self.track_buffer(cx.vm(), destination);
            self.track_object(cx.vm(), &query_set, ReferencedGpuObject::QuerySet(query_set));
            None
        };
        self.record_cmd(
            EncodedGpuCmd::ResolveQuerySet {
                query_set: query_set.id(),
                first_query,
                query_count,
                destination: destination.id(),
                destination_offset,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn copy_buffer_to_texture(
        &self,
        cx: &BrandedCallContext<'_>,
        source: GPUTexelCopyBufferInfo,
        destination: GPUTexelCopyTextureInfo,
        copy_size: GPUExtent3D,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let origin = convert_origin_3d(&destination.origin)?;
        let size = convert_extent_3d(&copy_size)?;
        let err = if source.buffer.device() != self.device || destination.texture.device() != self.device {
            Some("copyBufferToTexture() source or destination belongs to another GPUDevice".to_owned())
        } else if source.buffer.is_invalid()
            || source.buffer.is_destroyed()
            || destination.texture.is_invalid()
            || destination.texture.is_destroyed()
        {
            Some("copyBufferToTexture() references an invalid or destroyed resource".to_owned())
        } else {
            self.track_buffer(vm, source.buffer);
            self.track_object(vm, &destination.texture, ReferencedGpuObject::Texture(destination.texture));
            None
        };
        self.record_cmd(
            EncodedGpuCmd::CopyBufferToTexture {
                source: TexelCopyBufferInfoDesc {
                    layout: TexelCopyBufferLayoutDesc::from(&source.parent),
                    buffer_id: source.buffer.id(),
                },
                destination: TexelCopyTextureInfoDesc {
                    texture_id: destination.texture.id(),
                    mip_level: destination.mip_level,
                    origin,
                    aspect: destination.aspect.into(),
                },
                copy_size: size,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn copy_texture_to_buffer(
        &self,
        cx: &BrandedCallContext<'_>,
        source: GPUTexelCopyTextureInfo,
        destination: GPUTexelCopyBufferInfo,
        copy_size: GPUExtent3D,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let origin = convert_origin_3d(&source.origin)?;
        let size = convert_extent_3d(&copy_size)?;
        let err = if source.texture.device() != self.device || destination.buffer.device() != self.device {
            Some("copyTextureToBuffer() source or destination belongs to another GPUDevice".to_owned())
        } else if source.texture.is_invalid()
            || source.texture.is_destroyed()
            || destination.buffer.is_invalid()
            || destination.buffer.is_destroyed()
        {
            Some("copyTextureToBuffer() references an invalid or destroyed resource".to_owned())
        } else {
            self.track_buffer(vm, destination.buffer);
            self.track_object(vm, &source.texture, ReferencedGpuObject::Texture(source.texture));
            None
        };
        self.record_cmd(
            EncodedGpuCmd::CopyTextureToBuffer {
                source: TexelCopyTextureInfoDesc {
                    texture_id: source.texture.id(),
                    mip_level: source.mip_level,
                    origin,
                    aspect: source.aspect.into(),
                },
                destination: TexelCopyBufferInfoDesc {
                    layout: TexelCopyBufferLayoutDesc::from(&destination.parent),
                    buffer_id: destination.buffer.id(),
                },
                copy_size: size,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn copy_texture_to_texture(
        &self,
        cx: &BrandedCallContext<'_>,
        source: GPUTexelCopyTextureInfo,
        destination: GPUTexelCopyTextureInfo,
        copy_size: GPUExtent3D,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let src_origin = convert_origin_3d(&source.origin)?;
        let dst_origin = convert_origin_3d(&destination.origin)?;
        let size = convert_extent_3d(&copy_size)?;
        let err = if source.texture.device() != self.device || destination.texture.device() != self.device {
            Some("copyTextureToTexture() source or destination belongs to another GPUDevice".to_owned())
        } else if source.texture.is_invalid()
            || source.texture.is_destroyed()
            || destination.texture.is_invalid()
            || destination.texture.is_destroyed()
        {
            Some("copyTextureToTexture() references an invalid or destroyed GPUTexture".to_owned())
        } else {
            self.track_object(vm, &source.texture, ReferencedGpuObject::Texture(source.texture));
            self.track_object(vm, &destination.texture, ReferencedGpuObject::Texture(destination.texture));
            None
        };
        self.record_cmd(
            EncodedGpuCmd::CopyTextureToTexture {
                source: TexelCopyTextureInfoDesc {
                    texture_id: source.texture.id(),
                    mip_level: source.mip_level,
                    origin: src_origin,
                    aspect: source.aspect.into(),
                },
                destination: TexelCopyTextureInfoDesc {
                    texture_id: destination.texture.id(),
                    mip_level: destination.mip_level,
                    origin: dst_origin,
                    aspect: destination.aspect.into(),
                },
                copy_size: size,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn write_timestamp(
        &self,
        cx: &BrandedCallContext<'_>,
        query_set: Ref<GPUQuerySet>,
        query_index: u32,
    ) -> WebIdlResult<()> {
        let err = if query_set.device() != self.device {
            Some("writeTimestamp() querySet belongs to another GPUDevice".to_owned())
        } else if query_set.is_invalid() {
            Some("writeTimestamp() references an invalid GPUQuerySet".to_owned())
        } else {
            self.track_object(cx.vm(), &query_set, ReferencedGpuObject::QuerySet(query_set));
            None
        };
        self.record_cmd(
            EncodedGpuCmd::WriteTimestamp {
                query_set: query_set.id(),
                query_index,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn push_debug_group(&self, _: &BrandedCallContext<'_>, _group_label: UsvString) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if st.status != EncoderStatus::Open {
            if st.validation_error.is_none() {
                st.validation_error =
                    Some("pushDebugGroup() called while GPUCommandEncoder is locked or ended".to_owned());
            }
        } else {
            st.debug_group_depth = st.debug_group_depth.saturating_add(1);
        }
        Ok(())
    }

    pub(crate) fn pop_debug_group(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if st.status != EncoderStatus::Open {
            if st.validation_error.is_none() {
                st.validation_error =
                    Some("popDebugGroup() called while GPUCommandEncoder is locked or ended".to_owned());
            }
        } else if st.debug_group_depth == 0 {
            if st.validation_error.is_none() {
                st.validation_error =
                    Some("GPUCommandEncoder.popDebugGroup() called with an empty debug group stack".to_owned());
            }
        } else {
            st.debug_group_depth -= 1;
        }
        Ok(())
    }

    pub(crate) fn insert_debug_marker(&self, _: &BrandedCallContext<'_>, _marker_label: UsvString) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if st.status != EncoderStatus::Open && st.validation_error.is_none() {
            st.validation_error =
                Some("insertDebugMarker() called while GPUCommandEncoder is locked or ended".to_owned());
        }
        Ok(())
    }

    pub(crate) fn finish(
        &self,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUCommandBufferDescriptor,
    ) -> WebIdlResult<Ref<GPUCommandBuffer>> {
        let vm = cx.vm();
        let encoded = {
            let mut st = self.state.borrow_mut();
            let mut err = st.validation_error.clone();
            match st.status {
                EncoderStatus::Locked => {
                    if err.is_none() {
                        err = Some("GPUCommandEncoder.finish() called while a compute pass is still active".to_owned());
                    }
                }
                EncoderStatus::Ended => {
                    err = Some("GPUCommandEncoder.finish() called more than once".to_owned());
                }
                EncoderStatus::Open => {
                    if st.debug_group_depth != 0 && err.is_none() {
                        err = Some("GPUCommandEncoder.finish() called with unpopped debug groups".to_owned());
                    }
                }
            }
            st.status = EncoderStatus::Ended;
            let commands = if err.is_some() {
                Vec::new()
            } else {
                core::mem::take(&mut st.commands)
            };
            EncodedCommandBuffer {
                label: descriptor.parent.label.to_utf8(),
                encoder_validation_error: err,
                commands,
            }
        };

        let is_invalid = encoded.encoder_validation_error.is_some();
        let command_buffer_id = if let Some(ref err_msg) = encoded.encoder_validation_error {
            self.device.record_client_validation_error(vm, err_msg);
            CommandBufferId::INVALID
        } else if let Some(client) = self.device.live_client() {
            client.finish_command_encoder(self.device.id(), &encoded)
        } else {
            CommandBufferId::INVALID
        };

        self.seen_buffers.borrow_mut().clear();
        self.seen_objects.borrow_mut().clear();
        let refs = core::mem::take(&mut *self.referenced_buffers.borrow_mut(vm));
        let obj_refs = core::mem::take(&mut *self.referenced_objects.borrow_mut(vm));
        Ok(GPUCommandBuffer::create(
            vm,
            self.device,
            command_buffer_id,
            refs,
            obj_refs,
            is_invalid,
            &descriptor.parent.label,
        ))
    }
}
