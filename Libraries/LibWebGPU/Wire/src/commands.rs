/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Batched binary command-stream and descriptor wire encoding for WebGPU IPC.
//!
//! All `GPUCommandEncoder` and `GPUComputePassEncoder` calls record locally into a compact
//! binary stream (`encode_submit_batch`) and cross IPC once on `GPUQueue.submit()`.

use crate::handles::{
    BindGroupId, BindGroupLayoutId, BufferId, CommandBufferId, ComputePipelineId, PipelineLayoutId, QuerySetId,
    RenderBundleId, RenderPipelineId, SamplerId, ShaderModuleId, SlabId, TextureId, TextureViewId,
};
use crate::types::{
    AddressMode, BindGroupEntryDesc, BindGroupLayoutEntryDesc, BindGroupResourceDesc, BindingLayoutKindDesc,
    BlendComponentDesc, BlendFactor, BlendOperation, BlendStateDesc, BufferBindingKind, Color, ColorTargetStateDesc,
    CompareFunction, ComputePassTimestampWritesDesc, ComputePipelineDesc, CullMode, DepthStencilStateDesc, Extent3D,
    FilterMode, FragmentStateDesc, FrontFace, IndexFormat, LoadOp, MultisampleStateDesc, Origin3D,
    PipelineLayoutChoice, PrimitiveStateDesc, PrimitiveTopology, RenderBundleEncoderDesc,
    RenderPassColorAttachmentDesc, RenderPassDepthStencilAttachmentDesc, RenderPipelineDesc, SamplerDesc,
    StencilFaceStateDesc, StencilOperation, StoreOp, TexelCopyBufferInfoDesc, TexelCopyBufferLayoutDesc,
    TexelCopyTextureInfoDesc, TextureAspect, TextureDesc, TextureDimension, TextureFormat, TextureViewDesc,
    TextureViewDimension, VertexAttributeDesc, VertexBufferLayoutDesc, VertexFormat, VertexStateDesc, VertexStepMode,
};

/// Hard caps against untrusted / hostile IPC command payloads.
pub const MAX_WRITE_OPS_PER_SUBMIT: usize = 65_536;
pub const MAX_COMMAND_BUFFERS_PER_SUBMIT: usize = 4_096;
pub const MAX_COMMANDS_PER_BUFFER: usize = 262_144;
pub const MAX_OPS_PER_COMPUTE_PASS: usize = 262_144;
pub const MAX_OPS_PER_RENDER_PASS: usize = 262_144;
pub const MAX_DYNAMIC_OFFSETS: usize = 64;
pub const MAX_INLINE_WRITE_BYTES: usize = 65_536;
pub const MAX_BIND_ENTRIES: usize = 1_024;
pub const MAX_STRING_BYTES: usize = 65_536;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueuedWriteOp {
    /// Data placed inside a registered shared-memory `AnonymousBuffer` upload slab.
    FromSlab {
        buffer_id: BufferId,
        buffer_offset: u64,
        slab_id: SlabId,
        slab_offset: u64,
        size: u64,
    },
    /// Small inline write (e.g. 16-byte uniform updates) embedded directly in the submit batch.
    Inline {
        buffer_id: BufferId,
        buffer_offset: u64,
        bytes: Vec<u8>,
    },
    WriteTextureSlab {
        destination: TexelCopyTextureInfoDesc,
        slab_id: SlabId,
        slab_offset: u64,
        byte_len: u64,
        layout: TexelCopyBufferLayoutDesc,
        size: Extent3D,
    },
    WriteTextureInline {
        destination: TexelCopyTextureInfoDesc,
        data: Vec<u8>,
        layout: TexelCopyBufferLayoutDesc,
        size: Extent3D,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComputePassCmd {
    SetPipeline(ComputePipelineId),
    SetBindGroup {
        index: u32,
        bind_group: BindGroupId,
        dynamic_offsets: Vec<u32>,
    },
    DispatchWorkgroups {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchWorkgroupsIndirect {
        indirect_buffer: BufferId,
        indirect_offset: u64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum RenderPassCmd {
    SetPipeline(RenderPipelineId),
    SetBindGroup {
        index: u32,
        bind_group: Option<BindGroupId>,
        dynamic_offsets: Vec<u32>,
    },
    SetVertexBuffer {
        slot: u32,
        buffer: Option<BufferId>,
        offset: u64,
        size: Option<u64>,
    },
    SetIndexBuffer {
        buffer: BufferId,
        index_format: IndexFormat,
        offset: u64,
        size: Option<u64>,
    },
    SetViewport {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    },
    SetScissorRect {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    SetBlendConstant(Color),
    SetStencilReference(u32),
    BeginOcclusionQuery(u32),
    EndOcclusionQuery,
    ExecuteBundles(Vec<RenderBundleId>),
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    DrawIndirect {
        indirect_buffer: BufferId,
        indirect_offset: u64,
    },
    DrawIndexedIndirect {
        indirect_buffer: BufferId,
        indirect_offset: u64,
    },
    PushDebugGroup(String),
    PopDebugGroup,
    InsertDebugMarker(String),
    ValidationError(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RenderBundleCmd {
    SetPipeline(RenderPipelineId),
    SetBindGroup {
        index: u32,
        bind_group: Option<BindGroupId>,
        dynamic_offsets: Vec<u32>,
    },
    SetVertexBuffer {
        slot: u32,
        buffer: Option<BufferId>,
        offset: u64,
        size: Option<u64>,
    },
    SetIndexBuffer {
        buffer: BufferId,
        index_format: IndexFormat,
        offset: u64,
        size: Option<u64>,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    DrawIndirect {
        indirect_buffer: BufferId,
        indirect_offset: u64,
    },
    DrawIndexedIndirect {
        indirect_buffer: BufferId,
        indirect_offset: u64,
    },
    PushDebugGroup(String),
    PopDebugGroup,
    InsertDebugMarker(String),
    ValidationError(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderBundleCreateDesc {
    pub descriptor: RenderBundleEncoderDesc,
    pub finish_label: String,
    pub commands: Vec<RenderBundleCmd>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EncodedGpuCmd {
    CopyBufferToBuffer {
        src: BufferId,
        src_offset: u64,
        dst: BufferId,
        dst_offset: u64,
        size: u64,
    },
    ClearBuffer {
        buffer: BufferId,
        offset: u64,
        size: Option<u64>,
    },
    ResolveQuerySet {
        query_set: QuerySetId,
        first_query: u32,
        query_count: u32,
        destination: BufferId,
        destination_offset: u64,
    },
    WriteTimestamp {
        query_set: QuerySetId,
        query_index: u32,
    },
    ComputePass {
        timestamp_writes: Option<ComputePassTimestampWritesDesc>,
        ops: Vec<ComputePassCmd>,
    },
    RenderPass {
        label: String,
        color_attachments: Vec<Option<RenderPassColorAttachmentDesc>>,
        depth_stencil_attachment: Option<RenderPassDepthStencilAttachmentDesc>,
        occlusion_query_set: Option<QuerySetId>,
        timestamp_writes: Option<ComputePassTimestampWritesDesc>,
        max_draw_count: u64,
        ops: Vec<RenderPassCmd>,
    },
    CopyBufferToTexture {
        source: TexelCopyBufferInfoDesc,
        destination: TexelCopyTextureInfoDesc,
        copy_size: Extent3D,
    },
    CopyTextureToBuffer {
        source: TexelCopyTextureInfoDesc,
        destination: TexelCopyBufferInfoDesc,
        copy_size: Extent3D,
    },
    CopyTextureToTexture {
        source: TexelCopyTextureInfoDesc,
        destination: TexelCopyTextureInfoDesc,
        copy_size: Extent3D,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct EncodedCommandBuffer {
    pub label: String,
    /// Client-recorded validation error during encoding (e.g. unended pass or invalid state).
    /// When `Some`, submitting this command buffer emits a `GPUValidationError` on the device.
    pub encoder_validation_error: Option<String>,
    pub commands: Vec<EncodedGpuCmd>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SubmitBatch {
    pub writes: Vec<QueuedWriteOp>,
    pub command_buffers: Vec<EncodedCommandBuffer>,
    pub command_buffer_ids: Vec<CommandBufferId>,
}

pub struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    pub fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_opt_f32(&mut self, v: Option<f32>) {
        match v {
            Some(val) => {
                self.write_u8(1);
                self.write_f32(val);
            }
            None => self.write_u8(0),
        }
    }

    pub fn write_opt_u32(&mut self, v: Option<u32>) {
        match v {
            Some(val) => {
                self.write_u8(1);
                self.write_u32(val);
            }
            None => self.write_u8(0),
        }
    }

    pub fn write_opt_u64(&mut self, v: Option<u64>) {
        match v {
            Some(val) => {
                self.write_u8(1);
                self.write_u64(val);
            }
            None => self.write_u8(0),
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u32(bytes.len() as u32);
        self.buf.extend_from_slice(bytes);
    }

    pub fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    pub fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(val) => {
                self.write_u8(1);
                self.write_str(val);
            }
            None => self.write_u8(0),
        }
    }
}

pub struct WireReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn is_exhausted(&self) -> bool {
        self.pos == self.buf.len()
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("wire integer overflow")?;
        if end > self.buf.len() {
            return Err("truncated wire buffer");
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub fn read_u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }

    pub fn read_bool(&mut self) -> Result<bool, &'static str> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid bool tag in wire buffer"),
        }
    }

    pub fn read_u16(&mut self) -> Result<u16, &'static str> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn read_u32(&mut self) -> Result<u32, &'static str> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_i32(&mut self) -> Result<i32, &'static str> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_u64(&mut self) -> Result<u64, &'static str> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    pub fn read_f32(&mut self) -> Result<f32, &'static str> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_f64(&mut self) -> Result<f64, &'static str> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    pub fn read_opt_f32(&mut self) -> Result<Option<f32>, &'static str> {
        if self.read_bool()? {
            Ok(Some(self.read_f32()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_opt_u32(&mut self) -> Result<Option<u32>, &'static str> {
        if self.read_bool()? {
            Ok(Some(self.read_u32()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_opt_u64(&mut self) -> Result<Option<u64>, &'static str> {
        if self.read_bool()? {
            Ok(Some(self.read_u64()?))
        } else {
            Ok(None)
        }
    }

    pub fn read_bytes(&mut self, max_len: usize) -> Result<&'a [u8], &'static str> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err("wire byte slice exceeds limit");
        }
        self.take(len)
    }

    pub fn read_string(&mut self, max_len: usize) -> Result<String, &'static str> {
        let bytes = self.read_bytes(max_len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| "invalid UTF-8 string in wire buffer")
    }

    pub fn read_opt_string(&mut self, max_len: usize) -> Result<Option<String>, &'static str> {
        if self.read_bool()? {
            Ok(Some(self.read_string(max_len)?))
        } else {
            Ok(None)
        }
    }
}

fn write_command_buffer(w: &mut WireWriter, cb: &EncodedCommandBuffer) {
    w.write_str(&cb.label);
    w.write_opt_str(cb.encoder_validation_error.as_deref());
    w.write_u32(cb.commands.len() as u32);
    for cmd in &cb.commands {
        match cmd {
            EncodedGpuCmd::CopyBufferToBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                w.write_u8(0);
                w.write_u64(src.0);
                w.write_u64(*src_offset);
                w.write_u64(dst.0);
                w.write_u64(*dst_offset);
                w.write_u64(*size);
            }
            EncodedGpuCmd::ClearBuffer { buffer, offset, size } => {
                w.write_u8(1);
                w.write_u64(buffer.0);
                w.write_u64(*offset);
                w.write_opt_u64(*size);
            }
            EncodedGpuCmd::ResolveQuerySet {
                query_set,
                first_query,
                query_count,
                destination,
                destination_offset,
            } => {
                w.write_u8(2);
                w.write_u64(query_set.0);
                w.write_u32(*first_query);
                w.write_u32(*query_count);
                w.write_u64(destination.0);
                w.write_u64(*destination_offset);
            }
            EncodedGpuCmd::WriteTimestamp { query_set, query_index } => {
                w.write_u8(3);
                w.write_u64(query_set.0);
                w.write_u32(*query_index);
            }
            EncodedGpuCmd::ComputePass { timestamp_writes, ops } => {
                w.write_u8(4);
                match timestamp_writes {
                    Some(tw) => {
                        w.write_bool(true);
                        w.write_u64(tw.query_set.0);
                        w.write_opt_u32(tw.beginning_of_pass_write_index);
                        w.write_opt_u32(tw.end_of_pass_write_index);
                    }
                    None => w.write_bool(false),
                }
                w.write_u32(ops.len() as u32);
                for op in ops {
                    match op {
                        ComputePassCmd::SetPipeline(id) => {
                            w.write_u8(0);
                            w.write_u64(id.0);
                        }
                        ComputePassCmd::SetBindGroup {
                            index,
                            bind_group,
                            dynamic_offsets,
                        } => {
                            w.write_u8(1);
                            w.write_u32(*index);
                            w.write_u64(bind_group.0);
                            w.write_u32(dynamic_offsets.len() as u32);
                            for &off in dynamic_offsets {
                                w.write_u32(off);
                            }
                        }
                        ComputePassCmd::DispatchWorkgroups { x, y, z } => {
                            w.write_u8(2);
                            w.write_u32(*x);
                            w.write_u32(*y);
                            w.write_u32(*z);
                        }
                        ComputePassCmd::DispatchWorkgroupsIndirect {
                            indirect_buffer,
                            indirect_offset,
                        } => {
                            w.write_u8(3);
                            w.write_u64(indirect_buffer.0);
                            w.write_u64(*indirect_offset);
                        }
                    }
                }
            }
            EncodedGpuCmd::RenderPass {
                label,
                color_attachments,
                depth_stencil_attachment,
                occlusion_query_set,
                timestamp_writes,
                max_draw_count,
                ops,
            } => {
                w.write_u8(5);
                w.write_str(label);
                w.write_u32(color_attachments.len() as u32);
                for att in color_attachments {
                    match att {
                        Some(a) => {
                            w.write_bool(true);
                            w.write_u64(a.view.0);
                            w.write_opt_u32(a.depth_slice);
                            w.write_opt_u64(a.resolve_target.map(|v| v.0));
                            w.write_f64(a.clear_value.r);
                            w.write_f64(a.clear_value.g);
                            w.write_f64(a.clear_value.b);
                            w.write_f64(a.clear_value.a);
                            w.write_u8(a.load_op as u8);
                            w.write_u8(a.store_op as u8);
                        }
                        None => w.write_bool(false),
                    }
                }
                match depth_stencil_attachment {
                    Some(ds) => {
                        w.write_bool(true);
                        w.write_u64(ds.view.0);
                        w.write_opt_f32(ds.depth_clear_value);
                        w.write_opt_u32(ds.depth_load_op.map(|o| u32::from(o as u8)));
                        w.write_opt_u32(ds.depth_store_op.map(|o| u32::from(o as u8)));
                        w.write_bool(ds.depth_read_only);
                        w.write_u32(ds.stencil_clear_value);
                        w.write_opt_u32(ds.stencil_load_op.map(|o| u32::from(o as u8)));
                        w.write_opt_u32(ds.stencil_store_op.map(|o| u32::from(o as u8)));
                        w.write_bool(ds.stencil_read_only);
                    }
                    None => w.write_bool(false),
                }
                w.write_opt_u64(occlusion_query_set.map(|q| q.0));
                match timestamp_writes {
                    Some(tw) => {
                        w.write_bool(true);
                        w.write_u64(tw.query_set.0);
                        w.write_opt_u32(tw.beginning_of_pass_write_index);
                        w.write_opt_u32(tw.end_of_pass_write_index);
                    }
                    None => w.write_bool(false),
                }
                w.write_u64(*max_draw_count);
                w.write_u32(ops.len() as u32);
                for op in ops {
                    write_render_pass_cmd(w, op);
                }
            }
            EncodedGpuCmd::CopyBufferToTexture {
                source,
                destination,
                copy_size,
            } => {
                w.write_u8(6);
                write_texel_copy_buffer_info(w, source);
                write_texel_copy_texture_info(w, destination);
                write_extent3d(w, copy_size);
            }
            EncodedGpuCmd::CopyTextureToBuffer {
                source,
                destination,
                copy_size,
            } => {
                w.write_u8(7);
                write_texel_copy_texture_info(w, source);
                write_texel_copy_buffer_info(w, destination);
                write_extent3d(w, copy_size);
            }
            EncodedGpuCmd::CopyTextureToTexture {
                source,
                destination,
                copy_size,
            } => {
                w.write_u8(8);
                write_texel_copy_texture_info(w, source);
                write_texel_copy_texture_info(w, destination);
                write_extent3d(w, copy_size);
            }
        }
    }
}

fn write_extent3d(w: &mut WireWriter, e: &Extent3D) {
    w.write_u32(e.width);
    w.write_u32(e.height);
    w.write_u32(e.depth_or_array_layers);
}

fn read_extent3d(r: &mut WireReader<'_>) -> Result<Extent3D, &'static str> {
    Ok(Extent3D {
        width: r.read_u32()?,
        height: r.read_u32()?,
        depth_or_array_layers: r.read_u32()?,
    })
}

fn write_texel_copy_buffer_layout(w: &mut WireWriter, l: &TexelCopyBufferLayoutDesc) {
    w.write_u64(l.offset);
    w.write_opt_u32(l.bytes_per_row);
    w.write_opt_u32(l.rows_per_image);
}

fn read_texel_copy_buffer_layout(r: &mut WireReader<'_>) -> Result<TexelCopyBufferLayoutDesc, &'static str> {
    Ok(TexelCopyBufferLayoutDesc {
        offset: r.read_u64()?,
        bytes_per_row: r.read_opt_u32()?,
        rows_per_image: r.read_opt_u32()?,
    })
}

fn write_texel_copy_buffer_info(w: &mut WireWriter, b: &TexelCopyBufferInfoDesc) {
    w.write_u64(b.buffer_id.0);
    write_texel_copy_buffer_layout(w, &b.layout);
}

fn read_texel_copy_buffer_info(r: &mut WireReader<'_>) -> Result<TexelCopyBufferInfoDesc, &'static str> {
    Ok(TexelCopyBufferInfoDesc {
        buffer_id: BufferId(r.read_u64()?),
        layout: read_texel_copy_buffer_layout(r)?,
    })
}

fn write_texel_copy_texture_info(w: &mut WireWriter, t: &TexelCopyTextureInfoDesc) {
    w.write_u64(t.texture_id.0);
    w.write_u32(t.mip_level);
    w.write_u32(t.origin.x);
    w.write_u32(t.origin.y);
    w.write_u32(t.origin.z);
    w.write_u8(t.aspect as u8);
}

fn read_texel_copy_texture_info(r: &mut WireReader<'_>) -> Result<TexelCopyTextureInfoDesc, &'static str> {
    Ok(TexelCopyTextureInfoDesc {
        texture_id: TextureId(r.read_u64()?),
        mip_level: r.read_u32()?,
        origin: Origin3D {
            x: r.read_u32()?,
            y: r.read_u32()?,
            z: r.read_u32()?,
        },
        aspect: TextureAspect::from_u8(r.read_u8()?).ok_or("invalid texture aspect")?,
    })
}

fn write_render_pass_cmd(w: &mut WireWriter, op: &RenderPassCmd) {
    match op {
        RenderPassCmd::SetPipeline(id) => {
            w.write_u8(0);
            w.write_u64(id.0);
        }
        RenderPassCmd::SetBindGroup {
            index,
            bind_group,
            dynamic_offsets,
        } => {
            w.write_u8(1);
            w.write_u32(*index);
            w.write_opt_u64(bind_group.map(|b| b.0));
            w.write_u32(dynamic_offsets.len() as u32);
            for &off in dynamic_offsets {
                w.write_u32(off);
            }
        }
        RenderPassCmd::SetVertexBuffer {
            slot,
            buffer,
            offset,
            size,
        } => {
            w.write_u8(2);
            w.write_u32(*slot);
            w.write_opt_u64(buffer.map(|b| b.0));
            w.write_u64(*offset);
            w.write_opt_u64(*size);
        }
        RenderPassCmd::SetIndexBuffer {
            buffer,
            index_format,
            offset,
            size,
        } => {
            w.write_u8(3);
            w.write_u64(buffer.0);
            w.write_u8(*index_format as u8);
            w.write_u64(*offset);
            w.write_opt_u64(*size);
        }
        RenderPassCmd::SetViewport {
            x,
            y,
            width,
            height,
            min_depth,
            max_depth,
        } => {
            w.write_u8(4);
            w.write_f32(*x);
            w.write_f32(*y);
            w.write_f32(*width);
            w.write_f32(*height);
            w.write_f32(*min_depth);
            w.write_f32(*max_depth);
        }
        RenderPassCmd::SetScissorRect { x, y, width, height } => {
            w.write_u8(5);
            w.write_u32(*x);
            w.write_u32(*y);
            w.write_u32(*width);
            w.write_u32(*height);
        }
        RenderPassCmd::SetBlendConstant(c) => {
            w.write_u8(6);
            w.write_f64(c.r);
            w.write_f64(c.g);
            w.write_f64(c.b);
            w.write_f64(c.a);
        }
        RenderPassCmd::SetStencilReference(r) => {
            w.write_u8(7);
            w.write_u32(*r);
        }
        RenderPassCmd::BeginOcclusionQuery(idx) => {
            w.write_u8(8);
            w.write_u32(*idx);
        }
        RenderPassCmd::EndOcclusionQuery => {
            w.write_u8(9);
        }
        RenderPassCmd::ExecuteBundles(bundles) => {
            w.write_u8(10);
            w.write_u32(bundles.len() as u32);
            for b in bundles {
                w.write_u64(b.0);
            }
        }
        RenderPassCmd::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => {
            w.write_u8(11);
            w.write_u32(*vertex_count);
            w.write_u32(*instance_count);
            w.write_u32(*first_vertex);
            w.write_u32(*first_instance);
        }
        RenderPassCmd::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        } => {
            w.write_u8(12);
            w.write_u32(*index_count);
            w.write_u32(*instance_count);
            w.write_u32(*first_index);
            w.write_i32(*base_vertex);
            w.write_u32(*first_instance);
        }
        RenderPassCmd::DrawIndirect {
            indirect_buffer,
            indirect_offset,
        } => {
            w.write_u8(13);
            w.write_u64(indirect_buffer.0);
            w.write_u64(*indirect_offset);
        }
        RenderPassCmd::DrawIndexedIndirect {
            indirect_buffer,
            indirect_offset,
        } => {
            w.write_u8(14);
            w.write_u64(indirect_buffer.0);
            w.write_u64(*indirect_offset);
        }
        RenderPassCmd::PushDebugGroup(label) => {
            w.write_u8(15);
            w.write_str(label);
        }
        RenderPassCmd::PopDebugGroup => {
            w.write_u8(16);
        }
        RenderPassCmd::InsertDebugMarker(label) => {
            w.write_u8(17);
            w.write_str(label);
        }
        RenderPassCmd::ValidationError(msg) => {
            w.write_u8(18);
            w.write_str(msg);
        }
    }
}

fn read_render_pass_cmd(r: &mut WireReader<'_>) -> Result<RenderPassCmd, &'static str> {
    Ok(match r.read_u8()? {
        0 => RenderPassCmd::SetPipeline(RenderPipelineId(r.read_u64()?)),
        1 => {
            let index = r.read_u32()?;
            let bind_group = r.read_opt_u64()?.map(BindGroupId);
            let dyn_count = r.read_u32()? as usize;
            if dyn_count > MAX_DYNAMIC_OFFSETS {
                return Err("too many dynamic offsets");
            }
            let mut dynamic_offsets = Vec::with_capacity(dyn_count);
            for _ in 0..dyn_count {
                dynamic_offsets.push(r.read_u32()?);
            }
            RenderPassCmd::SetBindGroup {
                index,
                bind_group,
                dynamic_offsets,
            }
        }
        2 => RenderPassCmd::SetVertexBuffer {
            slot: r.read_u32()?,
            buffer: r.read_opt_u64()?.map(BufferId),
            offset: r.read_u64()?,
            size: r.read_opt_u64()?,
        },
        3 => RenderPassCmd::SetIndexBuffer {
            buffer: BufferId(r.read_u64()?),
            index_format: IndexFormat::from_u8(r.read_u8()?).ok_or("invalid index format")?,
            offset: r.read_u64()?,
            size: r.read_opt_u64()?,
        },
        4 => RenderPassCmd::SetViewport {
            x: r.read_f32()?,
            y: r.read_f32()?,
            width: r.read_f32()?,
            height: r.read_f32()?,
            min_depth: r.read_f32()?,
            max_depth: r.read_f32()?,
        },
        5 => RenderPassCmd::SetScissorRect {
            x: r.read_u32()?,
            y: r.read_u32()?,
            width: r.read_u32()?,
            height: r.read_u32()?,
        },
        6 => RenderPassCmd::SetBlendConstant(Color {
            r: r.read_f64()?,
            g: r.read_f64()?,
            b: r.read_f64()?,
            a: r.read_f64()?,
        }),
        7 => RenderPassCmd::SetStencilReference(r.read_u32()?),
        8 => RenderPassCmd::BeginOcclusionQuery(r.read_u32()?),
        9 => RenderPassCmd::EndOcclusionQuery,
        10 => {
            let count = r.read_u32()? as usize;
            if count > MAX_OPS_PER_RENDER_PASS {
                return Err("too many bundles in executeBundles");
            }
            let mut bundles = Vec::with_capacity(count.min(64));
            for _ in 0..count {
                bundles.push(RenderBundleId(r.read_u64()?));
            }
            RenderPassCmd::ExecuteBundles(bundles)
        }
        11 => RenderPassCmd::Draw {
            vertex_count: r.read_u32()?,
            instance_count: r.read_u32()?,
            first_vertex: r.read_u32()?,
            first_instance: r.read_u32()?,
        },
        12 => RenderPassCmd::DrawIndexed {
            index_count: r.read_u32()?,
            instance_count: r.read_u32()?,
            first_index: r.read_u32()?,
            base_vertex: r.read_i32()?,
            first_instance: r.read_u32()?,
        },
        13 => RenderPassCmd::DrawIndirect {
            indirect_buffer: BufferId(r.read_u64()?),
            indirect_offset: r.read_u64()?,
        },
        14 => RenderPassCmd::DrawIndexedIndirect {
            indirect_buffer: BufferId(r.read_u64()?),
            indirect_offset: r.read_u64()?,
        },
        15 => RenderPassCmd::PushDebugGroup(r.read_string(MAX_STRING_BYTES)?),
        16 => RenderPassCmd::PopDebugGroup,
        17 => RenderPassCmd::InsertDebugMarker(r.read_string(MAX_STRING_BYTES)?),
        18 => RenderPassCmd::ValidationError(r.read_string(MAX_STRING_BYTES)?),
        _ => return Err("unknown render pass op tag"),
    })
}

fn read_command_buffer(r: &mut WireReader<'_>) -> Result<EncodedCommandBuffer, &'static str> {
    let label = r.read_string(MAX_STRING_BYTES)?;
    let encoder_validation_error = r.read_opt_string(MAX_STRING_BYTES)?;
    let cmd_count = r.read_u32()? as usize;
    if cmd_count > MAX_COMMANDS_PER_BUFFER {
        return Err("too many commands in command buffer");
    }
    let mut commands = Vec::with_capacity(cmd_count.min(256));
    for _ in 0..cmd_count {
        match r.read_u8()? {
            0 => commands.push(EncodedGpuCmd::CopyBufferToBuffer {
                src: BufferId(r.read_u64()?),
                src_offset: r.read_u64()?,
                dst: BufferId(r.read_u64()?),
                dst_offset: r.read_u64()?,
                size: r.read_u64()?,
            }),
            1 => commands.push(EncodedGpuCmd::ClearBuffer {
                buffer: BufferId(r.read_u64()?),
                offset: r.read_u64()?,
                size: r.read_opt_u64()?,
            }),
            2 => commands.push(EncodedGpuCmd::ResolveQuerySet {
                query_set: QuerySetId(r.read_u64()?),
                first_query: r.read_u32()?,
                query_count: r.read_u32()?,
                destination: BufferId(r.read_u64()?),
                destination_offset: r.read_u64()?,
            }),
            3 => commands.push(EncodedGpuCmd::WriteTimestamp {
                query_set: QuerySetId(r.read_u64()?),
                query_index: r.read_u32()?,
            }),
            4 => {
                let timestamp_writes = if r.read_bool()? {
                    Some(ComputePassTimestampWritesDesc {
                        query_set: QuerySetId(r.read_u64()?),
                        beginning_of_pass_write_index: r.read_opt_u32()?,
                        end_of_pass_write_index: r.read_opt_u32()?,
                    })
                } else {
                    None
                };
                let op_count = r.read_u32()? as usize;
                if op_count > MAX_OPS_PER_COMPUTE_PASS {
                    return Err("too many ops in compute pass");
                }
                let mut ops = Vec::with_capacity(op_count.min(512));
                for _ in 0..op_count {
                    match r.read_u8()? {
                        0 => ops.push(ComputePassCmd::SetPipeline(ComputePipelineId(r.read_u64()?))),
                        1 => {
                            let index = r.read_u32()?;
                            let bind_group = BindGroupId(r.read_u64()?);
                            let dyn_count = r.read_u32()? as usize;
                            if dyn_count > MAX_DYNAMIC_OFFSETS {
                                return Err("too many dynamic offsets");
                            }
                            let mut dynamic_offsets = Vec::with_capacity(dyn_count);
                            for _ in 0..dyn_count {
                                dynamic_offsets.push(r.read_u32()?);
                            }
                            ops.push(ComputePassCmd::SetBindGroup {
                                index,
                                bind_group,
                                dynamic_offsets,
                            });
                        }
                        2 => ops.push(ComputePassCmd::DispatchWorkgroups {
                            x: r.read_u32()?,
                            y: r.read_u32()?,
                            z: r.read_u32()?,
                        }),
                        3 => ops.push(ComputePassCmd::DispatchWorkgroupsIndirect {
                            indirect_buffer: BufferId(r.read_u64()?),
                            indirect_offset: r.read_u64()?,
                        }),
                        _ => return Err("unknown compute pass op tag"),
                    }
                }
                commands.push(EncodedGpuCmd::ComputePass { timestamp_writes, ops });
            }
            5 => {
                let label = r.read_string(MAX_STRING_BYTES)?;
                let color_count = r.read_u32()? as usize;
                if color_count > 64 {
                    return Err("too many color attachments in render pass");
                }
                let mut color_attachments = Vec::with_capacity(color_count);
                for _ in 0..color_count {
                    if r.read_bool()? {
                        let view = TextureViewId(r.read_u64()?);
                        let depth_slice = r.read_opt_u32()?;
                        let resolve_target = r.read_opt_u64()?.map(TextureViewId);
                        let clear_value = Color {
                            r: r.read_f64()?,
                            g: r.read_f64()?,
                            b: r.read_f64()?,
                            a: r.read_f64()?,
                        };
                        let load_op = LoadOp::from_u8(r.read_u8()?).ok_or("invalid loadOp")?;
                        let store_op = StoreOp::from_u8(r.read_u8()?).ok_or("invalid storeOp")?;
                        color_attachments.push(Some(RenderPassColorAttachmentDesc {
                            view,
                            depth_slice,
                            resolve_target,
                            clear_value,
                            load_op,
                            store_op,
                        }));
                    } else {
                        color_attachments.push(None);
                    }
                }
                let depth_stencil_attachment = if r.read_bool()? {
                    let view = TextureViewId(r.read_u64()?);
                    let depth_clear_value = r.read_opt_f32()?;
                    let depth_load_op = r
                        .read_opt_u32()?
                        .map(|v| LoadOp::from_u8(v as u8).ok_or("invalid depthLoadOp"))
                        .transpose()?;
                    let depth_store_op = r
                        .read_opt_u32()?
                        .map(|v| StoreOp::from_u8(v as u8).ok_or("invalid depthStoreOp"))
                        .transpose()?;
                    let depth_read_only = r.read_bool()?;
                    let stencil_clear_value = r.read_u32()?;
                    let stencil_load_op = r
                        .read_opt_u32()?
                        .map(|v| LoadOp::from_u8(v as u8).ok_or("invalid stencilLoadOp"))
                        .transpose()?;
                    let stencil_store_op = r
                        .read_opt_u32()?
                        .map(|v| StoreOp::from_u8(v as u8).ok_or("invalid stencilStoreOp"))
                        .transpose()?;
                    let stencil_read_only = r.read_bool()?;
                    Some(RenderPassDepthStencilAttachmentDesc {
                        view,
                        depth_clear_value,
                        depth_load_op,
                        depth_store_op,
                        depth_read_only,
                        stencil_clear_value,
                        stencil_load_op,
                        stencil_store_op,
                        stencil_read_only,
                    })
                } else {
                    None
                };
                let occlusion_query_set = r.read_opt_u64()?.map(QuerySetId);
                let timestamp_writes = if r.read_bool()? {
                    Some(ComputePassTimestampWritesDesc {
                        query_set: QuerySetId(r.read_u64()?),
                        beginning_of_pass_write_index: r.read_opt_u32()?,
                        end_of_pass_write_index: r.read_opt_u32()?,
                    })
                } else {
                    None
                };
                let max_draw_count = r.read_u64()?;
                let op_count = r.read_u32()? as usize;
                if op_count > MAX_OPS_PER_RENDER_PASS {
                    return Err("too many ops in render pass");
                }
                let mut ops = Vec::with_capacity(op_count.min(512));
                for _ in 0..op_count {
                    ops.push(read_render_pass_cmd(r)?);
                }
                commands.push(EncodedGpuCmd::RenderPass {
                    label,
                    color_attachments,
                    depth_stencil_attachment,
                    occlusion_query_set,
                    timestamp_writes,
                    max_draw_count,
                    ops,
                });
            }
            6 => commands.push(EncodedGpuCmd::CopyBufferToTexture {
                source: read_texel_copy_buffer_info(r)?,
                destination: read_texel_copy_texture_info(r)?,
                copy_size: read_extent3d(r)?,
            }),
            7 => commands.push(EncodedGpuCmd::CopyTextureToBuffer {
                source: read_texel_copy_texture_info(r)?,
                destination: read_texel_copy_buffer_info(r)?,
                copy_size: read_extent3d(r)?,
            }),
            8 => commands.push(EncodedGpuCmd::CopyTextureToTexture {
                source: read_texel_copy_texture_info(r)?,
                destination: read_texel_copy_texture_info(r)?,
                copy_size: read_extent3d(r)?,
            }),
            _ => return Err("unknown gpu command tag"),
        }
    }
    Ok(EncodedCommandBuffer {
        label,
        encoder_validation_error,
        commands,
    })
}

pub fn encode_command_buffer(cb: &EncodedCommandBuffer) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(128);
    write_command_buffer(&mut w, cb);
    w.into_bytes()
}

pub fn decode_command_buffer(bytes: &[u8]) -> Result<EncodedCommandBuffer, &'static str> {
    let mut r = WireReader::new(bytes);
    let cb = read_command_buffer(&mut r)?;
    if !r.is_exhausted() {
        return Err("trailing bytes in encoded command buffer");
    }
    Ok(cb)
}

pub fn encode_submit_batch(batch: &SubmitBatch) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(256);
    w.write_u32(batch.writes.len() as u32);
    for wr in &batch.writes {
        match wr {
            QueuedWriteOp::FromSlab {
                buffer_id,
                buffer_offset,
                slab_id,
                slab_offset,
                size,
            } => {
                w.write_u8(0);
                w.write_u64(buffer_id.0);
                w.write_u64(*buffer_offset);
                w.write_u64(slab_id.0);
                w.write_u64(*slab_offset);
                w.write_u64(*size);
            }
            QueuedWriteOp::Inline {
                buffer_id,
                buffer_offset,
                bytes,
            } => {
                w.write_u8(1);
                w.write_u64(buffer_id.0);
                w.write_u64(*buffer_offset);
                w.write_bytes(bytes);
            }
            QueuedWriteOp::WriteTextureSlab {
                destination,
                slab_id,
                slab_offset,
                byte_len,
                layout,
                size,
            } => {
                w.write_u8(2);
                write_texel_copy_texture_info(&mut w, destination);
                w.write_u64(slab_id.0);
                w.write_u64(*slab_offset);
                w.write_u64(*byte_len);
                write_texel_copy_buffer_layout(&mut w, layout);
                write_extent3d(&mut w, size);
            }
            QueuedWriteOp::WriteTextureInline {
                destination,
                data,
                layout,
                size,
            } => {
                w.write_u8(3);
                write_texel_copy_texture_info(&mut w, destination);
                w.write_bytes(data);
                write_texel_copy_buffer_layout(&mut w, layout);
                write_extent3d(&mut w, size);
            }
        }
    }

    w.write_u32(batch.command_buffers.len() as u32);
    for cb in &batch.command_buffers {
        write_command_buffer(&mut w, cb);
    }
    w.write_u32(batch.command_buffer_ids.len() as u32);
    for id in &batch.command_buffer_ids {
        w.write_u64(id.0);
    }
    w.into_bytes()
}

pub fn decode_submit_batch(bytes: &[u8]) -> Result<SubmitBatch, &'static str> {
    let mut r = WireReader::new(bytes);
    let write_count = r.read_u32()? as usize;
    if write_count > MAX_WRITE_OPS_PER_SUBMIT {
        return Err("too many queued write ops in submit batch");
    }
    let mut writes = Vec::with_capacity(write_count.min(256));
    for _ in 0..write_count {
        match r.read_u8()? {
            0 => writes.push(QueuedWriteOp::FromSlab {
                buffer_id: BufferId(r.read_u64()?),
                buffer_offset: r.read_u64()?,
                slab_id: SlabId(r.read_u64()?),
                slab_offset: r.read_u64()?,
                size: r.read_u64()?,
            }),
            1 => writes.push(QueuedWriteOp::Inline {
                buffer_id: BufferId(r.read_u64()?),
                buffer_offset: r.read_u64()?,
                bytes: r.read_bytes(MAX_INLINE_WRITE_BYTES)?.to_vec(),
            }),
            2 => writes.push(QueuedWriteOp::WriteTextureSlab {
                destination: read_texel_copy_texture_info(&mut r)?,
                slab_id: SlabId(r.read_u64()?),
                slab_offset: r.read_u64()?,
                byte_len: r.read_u64()?,
                layout: read_texel_copy_buffer_layout(&mut r)?,
                size: read_extent3d(&mut r)?,
            }),
            3 => writes.push(QueuedWriteOp::WriteTextureInline {
                destination: read_texel_copy_texture_info(&mut r)?,
                data: r.read_bytes(MAX_INLINE_WRITE_BYTES)?.to_vec(),
                layout: read_texel_copy_buffer_layout(&mut r)?,
                size: read_extent3d(&mut r)?,
            }),
            _ => return Err("unknown queued write op tag"),
        }
    }

    let cb_count = r.read_u32()? as usize;
    if cb_count > MAX_COMMAND_BUFFERS_PER_SUBMIT {
        return Err("too many command buffers in submit batch");
    }
    let mut command_buffers = Vec::with_capacity(cb_count.min(64));
    for _ in 0..cb_count {
        command_buffers.push(read_command_buffer(&mut r)?);
    }
    let cb_id_count = r.read_u32()? as usize;
    if cb_id_count > MAX_COMMAND_BUFFERS_PER_SUBMIT {
        return Err("too many command buffer IDs in submit batch");
    }
    let mut command_buffer_ids = Vec::with_capacity(cb_id_count.min(64));
    for _ in 0..cb_id_count {
        command_buffer_ids.push(CommandBufferId(r.read_u64()?));
    }
    if !r.is_exhausted() {
        return Err("trailing bytes in submit batch");
    }
    Ok(SubmitBatch {
        writes,
        command_buffers,
        command_buffer_ids,
    })
}

pub fn encode_bind_group_layout_entries(entries: &[BindGroupLayoutEntryDesc]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(entries.len() * 24 + 4);
    w.write_u32(entries.len() as u32);
    for e in entries {
        w.write_u32(e.binding);
        w.write_u32(e.visibility);
        match &e.kind {
            BindingLayoutKindDesc::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size,
            } => {
                w.write_u8(0);
                w.write_u8(*ty as u8);
                w.write_bool(*has_dynamic_offset);
                w.write_u64(*min_binding_size);
            }
            BindingLayoutKindDesc::Sampler { ty } => {
                w.write_u8(1);
                w.write_u8(*ty);
            }
            BindingLayoutKindDesc::Texture {
                sample_type,
                view_dimension,
                multisampled,
            } => {
                w.write_u8(2);
                w.write_u8(*sample_type);
                w.write_u8(*view_dimension);
                w.write_bool(*multisampled);
            }
            BindingLayoutKindDesc::StorageTexture {
                access,
                format,
                view_dimension,
            } => {
                w.write_u8(3);
                w.write_u8(*access);
                w.write_str(format);
                w.write_u8(*view_dimension);
            }
            BindingLayoutKindDesc::ExternalTexture => {
                w.write_u8(4);
            }
        }
    }
    w.into_bytes()
}

pub fn decode_bind_group_layout_entries(bytes: &[u8]) -> Result<Vec<BindGroupLayoutEntryDesc>, &'static str> {
    let mut r = WireReader::new(bytes);
    let count = r.read_u32()? as usize;
    if count > MAX_BIND_ENTRIES {
        return Err("too many bind group layout entries");
    }
    let mut out = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let binding = r.read_u32()?;
        let visibility = r.read_u32()?;
        let kind = match r.read_u8()? {
            0 => BindingLayoutKindDesc::Buffer {
                ty: BufferBindingKind::from_u8(r.read_u8()?).ok_or("invalid buffer binding kind")?,
                has_dynamic_offset: r.read_bool()?,
                min_binding_size: r.read_u64()?,
            },
            1 => BindingLayoutKindDesc::Sampler { ty: r.read_u8()? },
            2 => BindingLayoutKindDesc::Texture {
                sample_type: r.read_u8()?,
                view_dimension: r.read_u8()?,
                multisampled: r.read_bool()?,
            },
            3 => BindingLayoutKindDesc::StorageTexture {
                access: r.read_u8()?,
                format: r.read_string(128)?,
                view_dimension: r.read_u8()?,
            },
            4 => BindingLayoutKindDesc::ExternalTexture,
            _ => return Err("unknown binding layout kind tag"),
        };
        out.push(BindGroupLayoutEntryDesc {
            binding,
            visibility,
            kind,
        });
    }
    if !r.is_exhausted() {
        return Err("trailing bytes in bind group layout entries");
    }
    Ok(out)
}

pub fn encode_bind_group_entries(entries: &[BindGroupEntryDesc]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(entries.len() * 32 + 4);
    w.write_u32(entries.len() as u32);
    for e in entries {
        w.write_u32(e.binding);
        match e.resource {
            BindGroupResourceDesc::Buffer {
                buffer_id,
                offset,
                size,
            } => {
                w.write_u8(0);
                w.write_u64(buffer_id.0);
                w.write_u64(offset);
                w.write_opt_u64(size);
            }
            BindGroupResourceDesc::Sampler(id) => {
                w.write_u8(1);
                w.write_u64(id.0);
            }
            BindGroupResourceDesc::TextureView(id) => {
                w.write_u8(2);
                w.write_u64(id.0);
            }
            BindGroupResourceDesc::ExternalTexture => {
                w.write_u8(3);
            }
        }
    }
    w.into_bytes()
}

pub fn decode_bind_group_entries(bytes: &[u8]) -> Result<Vec<BindGroupEntryDesc>, &'static str> {
    let mut r = WireReader::new(bytes);
    let count = r.read_u32()? as usize;
    if count > MAX_BIND_ENTRIES {
        return Err("too many bind group entries");
    }
    let mut out = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let binding = r.read_u32()?;
        let resource = match r.read_u8()? {
            0 => BindGroupResourceDesc::Buffer {
                buffer_id: BufferId(r.read_u64()?),
                offset: r.read_u64()?,
                size: r.read_opt_u64()?,
            },
            1 => BindGroupResourceDesc::Sampler(SamplerId(r.read_u64()?)),
            2 => BindGroupResourceDesc::TextureView(TextureViewId(r.read_u64()?)),
            3 => BindGroupResourceDesc::ExternalTexture,
            _ => return Err("unknown bind group resource tag"),
        };
        out.push(BindGroupEntryDesc { binding, resource });
    }
    if !r.is_exhausted() {
        return Err("trailing bytes in bind group entries");
    }
    Ok(out)
}

pub fn encode_compute_pipeline_desc(desc: &ComputePipelineDesc) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(128);
    w.write_str(&desc.label);
    match desc.layout {
        PipelineLayoutChoice::Auto => w.write_u8(0),
        PipelineLayoutChoice::Explicit(id) => {
            w.write_u8(1);
            w.write_u64(id.0);
        }
    }
    w.write_u64(desc.module.0);
    w.write_opt_str(desc.entry_point.as_deref());
    w.write_u32(desc.constants.len() as u32);
    for (k, v) in &desc.constants {
        w.write_str(k);
        w.write_f64(*v);
    }
    w.write_u32(desc.auto_bind_group_layout_ids.len() as u32);
    for id in &desc.auto_bind_group_layout_ids {
        w.write_u64(id.0);
    }
    w.into_bytes()
}

pub fn decode_compute_pipeline_desc(bytes: &[u8]) -> Result<ComputePipelineDesc, &'static str> {
    let mut r = WireReader::new(bytes);
    let label = r.read_string(MAX_STRING_BYTES)?;
    let layout = match r.read_u8()? {
        0 => PipelineLayoutChoice::Auto,
        1 => PipelineLayoutChoice::Explicit(PipelineLayoutId(r.read_u64()?)),
        _ => return Err("invalid pipeline layout choice tag"),
    };
    let module = ShaderModuleId(r.read_u64()?);
    let entry_point = r.read_opt_string(MAX_STRING_BYTES)?;
    let const_count = r.read_u32()? as usize;
    if const_count > 1_024 {
        return Err("too many pipeline override constants");
    }
    let mut constants = Vec::with_capacity(const_count);
    for _ in 0..const_count {
        constants.push((r.read_string(1_024)?, r.read_f64()?));
    }
    let auto_bgl_count = r.read_u32()? as usize;
    if auto_bgl_count > 64 {
        return Err("too many auto bind group layout IDs");
    }
    let mut auto_bind_group_layout_ids = Vec::with_capacity(auto_bgl_count);
    for _ in 0..auto_bgl_count {
        auto_bind_group_layout_ids.push(BindGroupLayoutId(r.read_u64()?));
    }
    if !r.is_exhausted() {
        return Err("trailing bytes in compute pipeline descriptor");
    }
    Ok(ComputePipelineDesc {
        label,
        layout,
        module,
        entry_point,
        constants,
        auto_bind_group_layout_ids,
    })
}

pub fn encode_texture_desc(desc: &TextureDesc) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(64);
    w.write_str(&desc.label);
    write_extent3d(&mut w, &desc.size);
    w.write_u32(desc.mip_level_count);
    w.write_u32(desc.sample_count);
    w.write_u8(desc.dimension as u8);
    w.write_u8(desc.format as u8);
    w.write_u32(desc.usage);
    w.write_u32(desc.view_formats.len() as u32);
    for fmt in &desc.view_formats {
        w.write_u8(*fmt as u8);
    }
    w.write_opt_u32(desc.texture_binding_view_dimension.map(|d| u32::from(d as u8)));
    w.into_bytes()
}

pub fn decode_texture_desc(bytes: &[u8]) -> Result<TextureDesc, &'static str> {
    let mut r = WireReader::new(bytes);
    let label = r.read_string(MAX_STRING_BYTES)?;
    let size = read_extent3d(&mut r)?;
    let mip_level_count = r.read_u32()?;
    let sample_count = r.read_u32()?;
    let dimension = TextureDimension::from_u8(r.read_u8()?).ok_or("invalid texture dimension")?;
    let format = TextureFormat::from_u8(r.read_u8()?).ok_or("invalid texture format")?;
    let usage = r.read_u32()?;
    let vf_count = r.read_u32()? as usize;
    if vf_count > 128 {
        return Err("too many viewFormats");
    }
    let mut view_formats = Vec::with_capacity(vf_count);
    for _ in 0..vf_count {
        view_formats.push(TextureFormat::from_u8(r.read_u8()?).ok_or("invalid viewFormat")?);
    }
    let texture_binding_view_dimension = r
        .read_opt_u32()?
        .map(|v| TextureViewDimension::from_u8(v as u8).ok_or("invalid textureBindingViewDimension"))
        .transpose()?;
    if !r.is_exhausted() {
        return Err("trailing bytes in texture descriptor");
    }
    Ok(TextureDesc {
        label,
        size,
        mip_level_count,
        sample_count,
        dimension,
        format,
        usage,
        view_formats,
        texture_binding_view_dimension,
    })
}

pub fn encode_texture_view_desc(desc: &TextureViewDesc) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(52);
    w.write_str(&desc.label);
    w.write_opt_u32(desc.format.map(|f| u32::from(f as u8)));
    w.write_opt_u32(desc.dimension.map(|d| u32::from(d as u8)));
    w.write_u32(desc.usage);
    w.write_u8(desc.aspect as u8);
    w.write_u32(desc.base_mip_level);
    w.write_opt_u32(desc.mip_level_count);
    w.write_u32(desc.base_array_layer);
    w.write_opt_u32(desc.array_layer_count);
    for b in desc.swizzle {
        w.write_u8(b);
    }
    w.into_bytes()
}

pub fn decode_texture_view_desc(bytes: &[u8]) -> Result<TextureViewDesc, &'static str> {
    let mut r = WireReader::new(bytes);
    let label = r.read_string(MAX_STRING_BYTES)?;
    let format = r
        .read_opt_u32()?
        .map(|v| TextureFormat::from_u8(v as u8).ok_or("invalid view format"))
        .transpose()?;
    let dimension = r
        .read_opt_u32()?
        .map(|v| TextureViewDimension::from_u8(v as u8).ok_or("invalid view dimension"))
        .transpose()?;
    let usage = r.read_u32()?;
    let aspect = TextureAspect::from_u8(r.read_u8()?).ok_or("invalid texture aspect")?;
    let base_mip_level = r.read_u32()?;
    let mip_level_count = r.read_opt_u32()?;
    let base_array_layer = r.read_u32()?;
    let array_layer_count = r.read_opt_u32()?;
    let swizzle = [r.read_u8()?, r.read_u8()?, r.read_u8()?, r.read_u8()?];
    if !swizzle
        .iter()
        .all(|b| matches!(b, b'r' | b'g' | b'b' | b'a' | b'0' | b'1'))
    {
        return Err("invalid texture component swizzle");
    }
    if !r.is_exhausted() {
        return Err("trailing bytes in texture view descriptor");
    }
    Ok(TextureViewDesc {
        label,
        format,
        dimension,
        usage,
        aspect,
        base_mip_level,
        mip_level_count,
        base_array_layer,
        array_layer_count,
        swizzle,
    })
}

pub fn encode_sampler_desc(desc: &SamplerDesc) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(48);
    w.write_str(&desc.label);
    w.write_u8(desc.address_mode_u as u8);
    w.write_u8(desc.address_mode_v as u8);
    w.write_u8(desc.address_mode_w as u8);
    w.write_u8(desc.mag_filter as u8);
    w.write_u8(desc.min_filter as u8);
    w.write_u8(desc.mipmap_filter as u8);
    w.write_f32(desc.lod_min_clamp);
    w.write_f32(desc.lod_max_clamp);
    w.write_opt_u32(desc.compare.map(|c| u32::from(c as u8)));
    w.write_u16(desc.max_anisotropy);
    w.into_bytes()
}

pub fn decode_sampler_desc(bytes: &[u8]) -> Result<SamplerDesc, &'static str> {
    let mut r = WireReader::new(bytes);
    let label = r.read_string(MAX_STRING_BYTES)?;
    let address_mode_u = AddressMode::from_u8(r.read_u8()?).ok_or("invalid addressModeU")?;
    let address_mode_v = AddressMode::from_u8(r.read_u8()?).ok_or("invalid addressModeV")?;
    let address_mode_w = AddressMode::from_u8(r.read_u8()?).ok_or("invalid addressModeW")?;
    let mag_filter = FilterMode::from_u8(r.read_u8()?).ok_or("invalid magFilter")?;
    let min_filter = FilterMode::from_u8(r.read_u8()?).ok_or("invalid minFilter")?;
    let mipmap_filter = FilterMode::from_u8(r.read_u8()?).ok_or("invalid mipmapFilter")?;
    let lod_min_clamp = r.read_f32()?;
    let lod_max_clamp = r.read_f32()?;
    let compare = r
        .read_opt_u32()?
        .map(|v| CompareFunction::from_u8(v as u8).ok_or("invalid compare function"))
        .transpose()?;
    let max_anisotropy = r.read_u16()?;
    if !r.is_exhausted() {
        return Err("trailing bytes in sampler descriptor");
    }
    Ok(SamplerDesc {
        label,
        address_mode_u,
        address_mode_v,
        address_mode_w,
        mag_filter,
        min_filter,
        mipmap_filter,
        lod_min_clamp,
        lod_max_clamp,
        compare,
        max_anisotropy,
    })
}

fn write_constants(w: &mut WireWriter, constants: &[(String, f64)]) {
    w.write_u32(constants.len() as u32);
    for (k, v) in constants {
        w.write_str(k);
        w.write_f64(*v);
    }
}

fn read_constants(r: &mut WireReader<'_>) -> Result<Vec<(String, f64)>, &'static str> {
    let count = r.read_u32()? as usize;
    if count > 1_024 {
        return Err("too many pipeline override constants");
    }
    let mut constants = Vec::with_capacity(count);
    for _ in 0..count {
        constants.push((r.read_string(1_024)?, r.read_f64()?));
    }
    Ok(constants)
}

pub fn encode_render_pipeline_desc(desc: &RenderPipelineDesc) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(256);
    w.write_str(&desc.label);
    match desc.layout {
        PipelineLayoutChoice::Auto => w.write_u8(0),
        PipelineLayoutChoice::Explicit(id) => {
            w.write_u8(1);
            w.write_u64(id.0);
        }
    }
    // VertexState
    w.write_u64(desc.vertex.module.0);
    w.write_opt_str(desc.vertex.entry_point.as_deref());
    write_constants(&mut w, &desc.vertex.constants);
    w.write_u32(desc.vertex.buffers.len() as u32);
    for buf in &desc.vertex.buffers {
        match buf {
            Some(b) => {
                w.write_bool(true);
                w.write_u64(b.array_stride);
                w.write_u8(b.step_mode as u8);
                w.write_u32(b.attributes.len() as u32);
                for attr in &b.attributes {
                    w.write_u8(attr.format as u8);
                    w.write_u64(attr.offset);
                    w.write_u32(attr.shader_location);
                }
            }
            None => w.write_bool(false),
        }
    }
    // PrimitiveState
    w.write_u8(desc.primitive.topology as u8);
    w.write_opt_u32(desc.primitive.strip_index_format.map(|f| u32::from(f as u8)));
    w.write_u8(desc.primitive.front_face as u8);
    w.write_u8(desc.primitive.cull_mode as u8);
    w.write_bool(desc.primitive.unclipped_depth);
    // DepthStencilState
    match &desc.depth_stencil {
        Some(ds) => {
            w.write_bool(true);
            w.write_u8(ds.format as u8);
            w.write_opt_u32(ds.depth_write_enabled.map(u32::from));
            w.write_opt_u32(ds.depth_compare.map(|c| u32::from(c as u8)));
            for face in [&ds.stencil_front, &ds.stencil_back] {
                w.write_u8(face.compare as u8);
                w.write_u8(face.fail_op as u8);
                w.write_u8(face.depth_fail_op as u8);
                w.write_u8(face.pass_op as u8);
            }
            w.write_u32(ds.stencil_read_mask);
            w.write_u32(ds.stencil_write_mask);
            w.write_i32(ds.depth_bias);
            w.write_f32(ds.depth_bias_slope_scale);
            w.write_f32(ds.depth_bias_clamp);
        }
        None => w.write_bool(false),
    }
    // MultisampleState
    w.write_u32(desc.multisample.count);
    w.write_u32(desc.multisample.mask);
    w.write_bool(desc.multisample.alpha_to_coverage_enabled);
    // FragmentState
    match &desc.fragment {
        Some(frag) => {
            w.write_bool(true);
            w.write_u64(frag.module.0);
            w.write_opt_str(frag.entry_point.as_deref());
            write_constants(&mut w, &frag.constants);
            w.write_u32(frag.targets.len() as u32);
            for target in &frag.targets {
                match target {
                    Some(t) => {
                        w.write_bool(true);
                        w.write_u8(t.format as u8);
                        match &t.blend {
                            Some(b) => {
                                w.write_bool(true);
                                for comp in [&b.color, &b.alpha] {
                                    w.write_u8(comp.operation as u8);
                                    w.write_u8(comp.src_factor as u8);
                                    w.write_u8(comp.dst_factor as u8);
                                }
                            }
                            None => w.write_bool(false),
                        }
                        w.write_u32(t.write_mask);
                    }
                    None => w.write_bool(false),
                }
            }
        }
        None => w.write_bool(false),
    }
    w.write_u32(desc.auto_bind_group_layout_ids.len() as u32);
    for id in &desc.auto_bind_group_layout_ids {
        w.write_u64(id.0);
    }
    w.into_bytes()
}

pub fn decode_render_pipeline_desc(bytes: &[u8]) -> Result<RenderPipelineDesc, &'static str> {
    let mut r = WireReader::new(bytes);
    let label = r.read_string(MAX_STRING_BYTES)?;
    let layout = match r.read_u8()? {
        0 => PipelineLayoutChoice::Auto,
        1 => PipelineLayoutChoice::Explicit(PipelineLayoutId(r.read_u64()?)),
        _ => return Err("invalid pipeline layout choice tag"),
    };
    let v_module = ShaderModuleId(r.read_u64()?);
    let v_entry = r.read_opt_string(MAX_STRING_BYTES)?;
    let v_constants = read_constants(&mut r)?;
    let vb_count = r.read_u32()? as usize;
    if vb_count > 64 {
        return Err("too many vertex buffers");
    }
    let mut v_buffers = Vec::with_capacity(vb_count);
    for _ in 0..vb_count {
        if r.read_bool()? {
            let array_stride = r.read_u64()?;
            let step_mode = VertexStepMode::from_u8(r.read_u8()?).ok_or("invalid vertex stepMode")?;
            let attr_count = r.read_u32()? as usize;
            if attr_count > 128 {
                return Err("too many vertex attributes");
            }
            let mut attributes = Vec::with_capacity(attr_count);
            for _ in 0..attr_count {
                attributes.push(VertexAttributeDesc {
                    format: VertexFormat::from_u8(r.read_u8()?).ok_or("invalid vertex format")?,
                    offset: r.read_u64()?,
                    shader_location: r.read_u32()?,
                });
            }
            v_buffers.push(Some(VertexBufferLayoutDesc {
                array_stride,
                step_mode,
                attributes,
            }));
        } else {
            v_buffers.push(None);
        }
    }
    let vertex = VertexStateDesc {
        module: v_module,
        entry_point: v_entry,
        constants: v_constants,
        buffers: v_buffers,
    };
    let primitive = PrimitiveStateDesc {
        topology: PrimitiveTopology::from_u8(r.read_u8()?).ok_or("invalid primitive topology")?,
        strip_index_format: r
            .read_opt_u32()?
            .map(|v| IndexFormat::from_u8(v as u8).ok_or("invalid stripIndexFormat"))
            .transpose()?,
        front_face: FrontFace::from_u8(r.read_u8()?).ok_or("invalid frontFace")?,
        cull_mode: CullMode::from_u8(r.read_u8()?).ok_or("invalid cullMode")?,
        unclipped_depth: r.read_bool()?,
    };
    let depth_stencil = if r.read_bool()? {
        let format = TextureFormat::from_u8(r.read_u8()?).ok_or("invalid depthStencil format")?;
        let depth_write_enabled = r.read_opt_u32()?.map(|v| v != 0);
        let depth_compare = r
            .read_opt_u32()?
            .map(|v| CompareFunction::from_u8(v as u8).ok_or("invalid depthCompare"))
            .transpose()?;
        let mut read_face = || -> Result<StencilFaceStateDesc, &'static str> {
            Ok(StencilFaceStateDesc {
                compare: CompareFunction::from_u8(r.read_u8()?).ok_or("invalid stencil compare")?,
                fail_op: StencilOperation::from_u8(r.read_u8()?).ok_or("invalid stencil failOp")?,
                depth_fail_op: StencilOperation::from_u8(r.read_u8()?).ok_or("invalid stencil depthFailOp")?,
                pass_op: StencilOperation::from_u8(r.read_u8()?).ok_or("invalid stencil passOp")?,
            })
        };
        let stencil_front = read_face()?;
        let stencil_back = read_face()?;
        let stencil_read_mask = r.read_u32()?;
        let stencil_write_mask = r.read_u32()?;
        let depth_bias = r.read_i32()?;
        let depth_bias_slope_scale = r.read_f32()?;
        let depth_bias_clamp = r.read_f32()?;
        Some(DepthStencilStateDesc {
            format,
            depth_write_enabled,
            depth_compare,
            stencil_front,
            stencil_back,
            stencil_read_mask,
            stencil_write_mask,
            depth_bias,
            depth_bias_slope_scale,
            depth_bias_clamp,
        })
    } else {
        None
    };
    let multisample = MultisampleStateDesc {
        count: r.read_u32()?,
        mask: r.read_u32()?,
        alpha_to_coverage_enabled: r.read_bool()?,
    };
    let fragment = if r.read_bool()? {
        let module = ShaderModuleId(r.read_u64()?);
        let entry_point = r.read_opt_string(MAX_STRING_BYTES)?;
        let constants = read_constants(&mut r)?;
        let target_count = r.read_u32()? as usize;
        if target_count > 64 {
            return Err("too many color targets");
        }
        let mut targets = Vec::with_capacity(target_count);
        for _ in 0..target_count {
            if r.read_bool()? {
                let format = TextureFormat::from_u8(r.read_u8()?).ok_or("invalid target format")?;
                let blend = if r.read_bool()? {
                    let mut read_comp = || -> Result<BlendComponentDesc, &'static str> {
                        Ok(BlendComponentDesc {
                            operation: BlendOperation::from_u8(r.read_u8()?).ok_or("invalid blend operation")?,
                            src_factor: BlendFactor::from_u8(r.read_u8()?).ok_or("invalid blend srcFactor")?,
                            dst_factor: BlendFactor::from_u8(r.read_u8()?).ok_or("invalid blend dstFactor")?,
                        })
                    };
                    Some(BlendStateDesc {
                        color: read_comp()?,
                        alpha: read_comp()?,
                    })
                } else {
                    None
                };
                let write_mask = r.read_u32()?;
                targets.push(Some(ColorTargetStateDesc {
                    format,
                    blend,
                    write_mask,
                }));
            } else {
                targets.push(None);
            }
        }
        Some(FragmentStateDesc {
            module,
            entry_point,
            constants,
            targets,
        })
    } else {
        None
    };
    let auto_bgl_count = r.read_u32()? as usize;
    if auto_bgl_count > 64 {
        return Err("too many auto bind group layout IDs");
    }
    let mut auto_bind_group_layout_ids = Vec::with_capacity(auto_bgl_count);
    for _ in 0..auto_bgl_count {
        auto_bind_group_layout_ids.push(BindGroupLayoutId(r.read_u64()?));
    }
    if !r.is_exhausted() {
        return Err("trailing bytes in render pipeline descriptor");
    }
    Ok(RenderPipelineDesc {
        label,
        layout,
        vertex,
        primitive,
        depth_stencil,
        multisample,
        fragment,
        auto_bind_group_layout_ids,
    })
}

pub fn encode_render_bundle_create_desc(desc: &RenderBundleCreateDesc) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(128);
    w.write_str(&desc.descriptor.label);
    w.write_u32(desc.descriptor.color_formats.len() as u32);
    for cf in &desc.descriptor.color_formats {
        w.write_opt_u32(cf.map(|f| u32::from(f as u8)));
    }
    w.write_opt_u32(desc.descriptor.depth_stencil_format.map(|f| u32::from(f as u8)));
    w.write_u32(desc.descriptor.sample_count);
    w.write_bool(desc.descriptor.depth_read_only);
    w.write_bool(desc.descriptor.stencil_read_only);
    w.write_str(&desc.finish_label);
    w.write_u32(desc.commands.len() as u32);
    for cmd in &desc.commands {
        match cmd {
            RenderBundleCmd::SetPipeline(id) => {
                w.write_u8(0);
                w.write_u64(id.0);
            }
            RenderBundleCmd::SetBindGroup {
                index,
                bind_group,
                dynamic_offsets,
            } => {
                w.write_u8(1);
                w.write_u32(*index);
                w.write_opt_u64(bind_group.map(|b| b.0));
                w.write_u32(dynamic_offsets.len() as u32);
                for &off in dynamic_offsets {
                    w.write_u32(off);
                }
            }
            RenderBundleCmd::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                w.write_u8(2);
                w.write_u32(*slot);
                w.write_opt_u64(buffer.map(|b| b.0));
                w.write_u64(*offset);
                w.write_opt_u64(*size);
            }
            RenderBundleCmd::SetIndexBuffer {
                buffer,
                index_format,
                offset,
                size,
            } => {
                w.write_u8(3);
                w.write_u64(buffer.0);
                w.write_u8(*index_format as u8);
                w.write_u64(*offset);
                w.write_opt_u64(*size);
            }
            RenderBundleCmd::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                w.write_u8(4);
                w.write_u32(*vertex_count);
                w.write_u32(*instance_count);
                w.write_u32(*first_vertex);
                w.write_u32(*first_instance);
            }
            RenderBundleCmd::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                w.write_u8(5);
                w.write_u32(*index_count);
                w.write_u32(*instance_count);
                w.write_u32(*first_index);
                w.write_i32(*base_vertex);
                w.write_u32(*first_instance);
            }
            RenderBundleCmd::DrawIndirect {
                indirect_buffer,
                indirect_offset,
            } => {
                w.write_u8(6);
                w.write_u64(indirect_buffer.0);
                w.write_u64(*indirect_offset);
            }
            RenderBundleCmd::DrawIndexedIndirect {
                indirect_buffer,
                indirect_offset,
            } => {
                w.write_u8(7);
                w.write_u64(indirect_buffer.0);
                w.write_u64(*indirect_offset);
            }
            RenderBundleCmd::PushDebugGroup(label) => {
                w.write_u8(8);
                w.write_str(label);
            }
            RenderBundleCmd::PopDebugGroup => {
                w.write_u8(9);
            }
            RenderBundleCmd::InsertDebugMarker(label) => {
                w.write_u8(10);
                w.write_str(label);
            }
            RenderBundleCmd::ValidationError(msg) => {
                w.write_u8(11);
                w.write_str(msg);
            }
        }
    }
    w.into_bytes()
}

pub fn decode_render_bundle_create_desc(bytes: &[u8]) -> Result<RenderBundleCreateDesc, &'static str> {
    let mut r = WireReader::new(bytes);
    let label = r.read_string(MAX_STRING_BYTES)?;
    let cf_count = r.read_u32()? as usize;
    if cf_count > 64 {
        return Err("too many colorFormats in render bundle");
    }
    let mut color_formats = Vec::with_capacity(cf_count);
    for _ in 0..cf_count {
        color_formats.push(
            r.read_opt_u32()?
                .map(|v| TextureFormat::from_u8(v as u8).ok_or("invalid colorFormat"))
                .transpose()?,
        );
    }
    let depth_stencil_format = r
        .read_opt_u32()?
        .map(|v| TextureFormat::from_u8(v as u8).ok_or("invalid depthStencilFormat"))
        .transpose()?;
    let sample_count = r.read_u32()?;
    let depth_read_only = r.read_bool()?;
    let stencil_read_only = r.read_bool()?;
    let finish_label = r.read_string(MAX_STRING_BYTES)?;
    let cmd_count = r.read_u32()? as usize;
    if cmd_count > MAX_OPS_PER_RENDER_PASS {
        return Err("too many commands in render bundle");
    }
    let mut commands = Vec::with_capacity(cmd_count.min(256));
    for _ in 0..cmd_count {
        commands.push(match r.read_u8()? {
            0 => RenderBundleCmd::SetPipeline(RenderPipelineId(r.read_u64()?)),
            1 => {
                let index = r.read_u32()?;
                let bind_group = r.read_opt_u64()?.map(BindGroupId);
                let dyn_count = r.read_u32()? as usize;
                if dyn_count > MAX_DYNAMIC_OFFSETS {
                    return Err("too many dynamic offsets");
                }
                let mut dynamic_offsets = Vec::with_capacity(dyn_count);
                for _ in 0..dyn_count {
                    dynamic_offsets.push(r.read_u32()?);
                }
                RenderBundleCmd::SetBindGroup {
                    index,
                    bind_group,
                    dynamic_offsets,
                }
            }
            2 => RenderBundleCmd::SetVertexBuffer {
                slot: r.read_u32()?,
                buffer: r.read_opt_u64()?.map(BufferId),
                offset: r.read_u64()?,
                size: r.read_opt_u64()?,
            },
            3 => RenderBundleCmd::SetIndexBuffer {
                buffer: BufferId(r.read_u64()?),
                index_format: IndexFormat::from_u8(r.read_u8()?).ok_or("invalid index format")?,
                offset: r.read_u64()?,
                size: r.read_opt_u64()?,
            },
            4 => RenderBundleCmd::Draw {
                vertex_count: r.read_u32()?,
                instance_count: r.read_u32()?,
                first_vertex: r.read_u32()?,
                first_instance: r.read_u32()?,
            },
            5 => RenderBundleCmd::DrawIndexed {
                index_count: r.read_u32()?,
                instance_count: r.read_u32()?,
                first_index: r.read_u32()?,
                base_vertex: r.read_i32()?,
                first_instance: r.read_u32()?,
            },
            6 => RenderBundleCmd::DrawIndirect {
                indirect_buffer: BufferId(r.read_u64()?),
                indirect_offset: r.read_u64()?,
            },
            7 => RenderBundleCmd::DrawIndexedIndirect {
                indirect_buffer: BufferId(r.read_u64()?),
                indirect_offset: r.read_u64()?,
            },
            8 => RenderBundleCmd::PushDebugGroup(r.read_string(MAX_STRING_BYTES)?),
            9 => RenderBundleCmd::PopDebugGroup,
            10 => RenderBundleCmd::InsertDebugMarker(r.read_string(MAX_STRING_BYTES)?),
            11 => RenderBundleCmd::ValidationError(r.read_string(MAX_STRING_BYTES)?),
            _ => return Err("unknown render bundle op tag"),
        });
    }
    if !r.is_exhausted() {
        return Err("trailing bytes in render bundle descriptor");
    }
    Ok(RenderBundleCreateDesc {
        descriptor: RenderBundleEncoderDesc {
            label,
            color_formats,
            depth_stencil_format,
            sample_count,
            depth_read_only,
            stencil_read_only,
        },
        finish_label,
        commands,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_submit_batch_with_writes_and_compute_pass() {
        let batch = SubmitBatch {
            writes: vec![
                QueuedWriteOp::FromSlab {
                    buffer_id: BufferId(10),
                    buffer_offset: 0,
                    slab_id: SlabId(2),
                    slab_offset: 64,
                    size: 1024,
                },
                QueuedWriteOp::Inline {
                    buffer_id: BufferId(11),
                    buffer_offset: 16,
                    bytes: vec![1, 2, 3, 4],
                },
            ],
            command_buffers: vec![EncodedCommandBuffer {
                label: "step".to_owned(),
                encoder_validation_error: None,
                commands: vec![
                    EncodedGpuCmd::ClearBuffer {
                        buffer: BufferId(10),
                        offset: 0,
                        size: Some(64),
                    },
                    EncodedGpuCmd::ComputePass {
                        timestamp_writes: Some(ComputePassTimestampWritesDesc {
                            query_set: QuerySetId(7),
                            beginning_of_pass_write_index: Some(0),
                            end_of_pass_write_index: Some(1),
                        }),
                        ops: vec![
                            ComputePassCmd::SetPipeline(ComputePipelineId(3)),
                            ComputePassCmd::SetBindGroup {
                                index: 0,
                                bind_group: BindGroupId(4),
                                dynamic_offsets: vec![256],
                            },
                            ComputePassCmd::DispatchWorkgroups { x: 64, y: 1, z: 1 },
                        ],
                    },
                    EncodedGpuCmd::CopyBufferToBuffer {
                        src: BufferId(10),
                        src_offset: 0,
                        dst: BufferId(12),
                        dst_offset: 0,
                        size: 256,
                    },
                ],
            }],
            command_buffer_ids: vec![CommandBufferId(42)],
        };

        let encoded = encode_submit_batch(&batch);
        let decoded = decode_submit_batch(&encoded).unwrap();
        assert_eq!(decoded, batch);
    }

    #[test]
    fn rejects_truncated_or_trailing_wire_data() {
        let batch = SubmitBatch {
            writes: Vec::new(),
            command_buffers: Vec::new(),
            command_buffer_ids: Vec::new(),
        };
        let mut bytes = encode_submit_batch(&batch);
        assert!(decode_submit_batch(&bytes[..bytes.len() - 1]).is_err());
        bytes.push(0xff);
        assert!(decode_submit_batch(&bytes).is_err());
    }

    #[test]
    fn roundtrip_render_pass_textures_and_pipeline_descs() {
        let tex_desc = TextureDesc {
            label: "rt".to_owned(),
            size: Extent3D {
                width: 128,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: crate::types::texture_usage::RENDER_ATTACHMENT | crate::types::texture_usage::COPY_SRC,
            view_formats: vec![TextureFormat::Rgba8UnormSrgb],
            texture_binding_view_dimension: Some(TextureViewDimension::D2),
        };
        assert_eq!(decode_texture_desc(&encode_texture_desc(&tex_desc)).unwrap(), tex_desc);

        let view_desc = TextureViewDesc {
            label: "rt_view".to_owned(),
            format: Some(TextureFormat::Rgba8Unorm),
            dimension: Some(TextureViewDimension::D2),
            usage: 0,
            aspect: TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(1),
            swizzle: *b"rgba",
        };
        assert_eq!(
            decode_texture_view_desc(&encode_texture_view_desc(&view_desc)).unwrap(),
            view_desc
        );

        let sampler_desc = SamplerDesc {
            label: "lin".to_owned(),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::MirrorRepeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 16.0,
            compare: Some(CompareFunction::LessEqual),
            max_anisotropy: 4,
        };
        assert_eq!(
            decode_sampler_desc(&encode_sampler_desc(&sampler_desc)).unwrap(),
            sampler_desc
        );

        let rp_desc = RenderPipelineDesc {
            label: "tri".to_owned(),
            layout: PipelineLayoutChoice::Auto,
            vertex: VertexStateDesc {
                module: ShaderModuleId(1),
                entry_point: Some("vs_main".to_owned()),
                constants: vec![("SCALE".to_owned(), 2.0)],
                buffers: vec![Some(VertexBufferLayoutDesc {
                    array_stride: 16,
                    step_mode: VertexStepMode::Vertex,
                    attributes: vec![VertexAttributeDesc {
                        format: VertexFormat::Float32x4,
                        offset: 0,
                        shader_location: 0,
                    }],
                })],
            },
            primitive: PrimitiveStateDesc::default(),
            depth_stencil: None,
            multisample: MultisampleStateDesc::default(),
            fragment: Some(FragmentStateDesc {
                module: ShaderModuleId(1),
                entry_point: Some("fs_main".to_owned()),
                constants: vec![],
                targets: vec![Some(ColorTargetStateDesc {
                    format: TextureFormat::Rgba8Unorm,
                    blend: Some(BlendStateDesc::default()),
                    write_mask: crate::types::color_write::ALL,
                })],
            }),
            auto_bind_group_layout_ids: vec![BindGroupLayoutId(10), BindGroupLayoutId(11)],
        };
        assert_eq!(
            decode_render_pipeline_desc(&encode_render_pipeline_desc(&rp_desc)).unwrap(),
            rp_desc
        );

        let batch = SubmitBatch {
            writes: vec![QueuedWriteOp::WriteTextureInline {
                destination: TexelCopyTextureInfoDesc {
                    texture_id: TextureId(9),
                    mip_level: 0,
                    origin: Origin3D { x: 0, y: 0, z: 0 },
                    aspect: TextureAspect::All,
                },
                data: vec![255, 0, 0, 255],
                layout: TexelCopyBufferLayoutDesc {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(1),
                },
                size: Extent3D {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            }],
            command_buffers: vec![EncodedCommandBuffer {
                label: "render".to_owned(),
                encoder_validation_error: None,
                commands: vec![
                    EncodedGpuCmd::RenderPass {
                        label: "main".to_owned(),
                        color_attachments: vec![Some(RenderPassColorAttachmentDesc {
                            view: TextureViewId(2),
                            depth_slice: None,
                            resolve_target: None,
                            clear_value: Color {
                                r: 0.0,
                                g: 0.0,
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
                        ops: vec![
                            RenderPassCmd::SetPipeline(RenderPipelineId(3)),
                            RenderPassCmd::SetViewport {
                                x: 0.0,
                                y: 0.0,
                                width: 128.0,
                                height: 64.0,
                                min_depth: 0.0,
                                max_depth: 1.0,
                            },
                            RenderPassCmd::Draw {
                                vertex_count: 3,
                                instance_count: 1,
                                first_vertex: 0,
                                first_instance: 0,
                            },
                        ],
                    },
                    EncodedGpuCmd::CopyTextureToBuffer {
                        source: TexelCopyTextureInfoDesc {
                            texture_id: TextureId(9),
                            mip_level: 0,
                            origin: Origin3D::default(),
                            aspect: TextureAspect::All,
                        },
                        destination: TexelCopyBufferInfoDesc {
                            buffer_id: BufferId(15),
                            layout: TexelCopyBufferLayoutDesc {
                                offset: 0,
                                bytes_per_row: Some(512),
                                rows_per_image: Some(64),
                            },
                        },
                        copy_size: Extent3D {
                            width: 128,
                            height: 64,
                            depth_or_array_layers: 1,
                        },
                    },
                ],
            }],
            command_buffer_ids: vec![CommandBufferId(7)],
        };
        assert_eq!(decode_submit_batch(&encode_submit_batch(&batch)).unwrap(), batch);
    }
}
