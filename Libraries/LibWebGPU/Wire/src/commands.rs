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
    SamplerId, ShaderModuleId, SlabId, TextureViewId,
};
use crate::types::{
    BindGroupEntryDesc, BindGroupLayoutEntryDesc, BindGroupResourceDesc, BindingLayoutKindDesc, BufferBindingKind,
    ComputePassTimestampWritesDesc, ComputePipelineDesc, PipelineLayoutChoice,
};

/// Hard caps against untrusted / hostile IPC command payloads.
pub const MAX_WRITE_OPS_PER_SUBMIT: usize = 65_536;
pub const MAX_COMMAND_BUFFERS_PER_SUBMIT: usize = 4_096;
pub const MAX_COMMANDS_PER_BUFFER: usize = 262_144;
pub const MAX_OPS_PER_COMPUTE_PASS: usize = 262_144;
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

#[derive(Clone, Debug, PartialEq, Eq)]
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
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedCommandBuffer {
    pub label: String,
    /// Client-recorded validation error during encoding (e.g. unended pass or invalid state).
    /// When `Some`, submitting this command buffer emits a `GPUValidationError` on the device.
    pub encoder_validation_error: Option<String>,
    pub commands: Vec<EncodedGpuCmd>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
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

    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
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

    pub fn read_u32(&mut self) -> Result<u32, &'static str> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn read_u64(&mut self) -> Result<u64, &'static str> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    pub fn read_f64(&mut self) -> Result<f64, &'static str> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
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
        }
    }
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
}
