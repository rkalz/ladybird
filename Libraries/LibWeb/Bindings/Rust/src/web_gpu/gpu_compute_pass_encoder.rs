/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUComputePassEncoder, https://www.w3.org/TR/webgpu/#gpucomputepassencoder

use core::cell::RefCell;

use libjs_rust::api::{Gc, Trace, TypedArrayBase, Vm};
use libwebgpu_wire::{
    BindGroupId, ComputePassCmd, ComputePassTimestampWritesDesc, MAX_DYNAMIC_OFFSETS, MAX_OPS_PER_COMPUTE_PASS,
    buffer_usage,
};

use crate::bindings::conversions::{BufferSource, UsvString, with_bytes_of_buffer};
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::bindings::{Exception, WebIdlResult};
use crate::web_gpu::{LabelSlot, ReferencedGpuObject};
use crate::web_gpu::gpu_bind_group::GPUBindGroup;
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_command_encoder::GPUCommandEncoder;
use crate::web_gpu::gpu_compute_pipeline::GPUComputePipeline;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_query_set::GPUQuerySet;

pub(crate) struct GPUComputePassTimestampWrites {
    pub(crate) beginning_of_pass_write_index: Option<u32>,
    pub(crate) end_of_pass_write_index: Option<u32>,
    pub(crate) query_set: Ref<GPUQuerySet>,
}

pub(crate) struct GPUComputePassDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) timestamp_writes: Option<GPUComputePassTimestampWrites>,
}

struct ComputePassState {
    open: bool,
    invalid_reason: Option<String>,
    debug_group_depth: u32,
    timestamp_writes: Option<ComputePassTimestampWritesDesc>,
    ops: Vec<ComputePassCmd>,
}

#[derive(Trace)]
pub(crate) struct GPUComputePassEncoder {
    encoder: Ref<GPUCommandEncoder>,
    #[gc(untraced)]
    state: RefCell<ComputePassState>,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPUComputePassEncoder {}

impl GPUComputePassEncoder {
    pub(crate) fn create(
        vm: &Vm,
        encoder: Ref<GPUCommandEncoder>,
        timestamp_writes: Option<ComputePassTimestampWritesDesc>,
        initial_error: Option<String>,
        label: &UsvString,
    ) -> Ref<Self> {
        allocate(vm, |_| Self {
            encoder,
            state: RefCell::new(ComputePassState {
                open: initial_error.is_none(),
                invalid_reason: initial_error,
                debug_group_depth: 0,
                timestamp_writes,
                ops: Vec::with_capacity(16),
            }),
            label: LabelSlot::new(label),
        })
    }

    fn record_op(&self, op: ComputePassCmd, check_err: Option<String>) {
        let mut st = self.state.borrow_mut();
        if !st.open {
            if st.invalid_reason.is_none() {
                st.invalid_reason = Some("ComputePass command called after pass has ended".to_owned());
                self.encoder
                    .poison_from_pass("ComputePass command called after pass has ended");
            }
            return;
        }
        if let Some(err) = check_err {
            st.invalid_reason = Some(err.clone());
            st.open = false;
            self.encoder.poison_from_pass(&err);
            return;
        }
        if st.ops.len() >= MAX_OPS_PER_COMPUTE_PASS {
            let msg = format!("ComputePass exceeded maximum op count ({MAX_OPS_PER_COMPUTE_PASS})");
            st.invalid_reason = Some(msg.clone());
            st.open = false;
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
        pipeline: Ref<GPUComputePipeline>,
    ) -> WebIdlResult<()> {
        let err = if pipeline.device() != self.encoder.device() {
            Some("GPUComputePassEncoder.setPipeline() pipeline belongs to another GPUDevice".to_owned())
        } else if pipeline.is_invalid() {
            Some("GPUComputePassEncoder.setPipeline() references an invalid GPUComputePipeline".to_owned())
        } else {
            self.encoder
                .track_object(cx.vm(), &pipeline, ReferencedGpuObject::ComputePipeline(pipeline));
            None
        };
        self.record_op(ComputePassCmd::SetPipeline(pipeline.id()), err);
        Ok(())
    }

    pub(crate) fn set_bind_group(
        &self,
        cx: &BrandedCallContext<'_>,
        index: u32,
        bind_group: Option<Ref<GPUBindGroup>>,
        dynamic_offsets: Vec<u32>,
    ) -> WebIdlResult<()> {
        self.set_bind_group_inner(cx.vm(), index, bind_group, dynamic_offsets);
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
        if extent.is_out_of_bounds || extent.buffer.is_detached() {
            if dynamic_offsets_data_start != 0 || dynamic_offsets_data_length != 0 {
                return Err(Exception::range_error(
                    "GPUComputePassEncoder.setBindGroup() dynamicOffsetsData is detached or out of bounds",
                ));
            }
            self.set_bind_group_inner(cx.vm(), index, bind_group, Vec::new());
            return Ok(());
        }

        let total_elems = (extent.byte_length / 4) as u64;
        let Some(end_elem) = dynamic_offsets_data_start.checked_add(u64::from(dynamic_offsets_data_length)) else {
            return Err(Exception::range_error(
                "GPUComputePassEncoder.setBindGroup() dynamicOffsets range overflows",
            ));
        };
        if end_elem > total_elems {
            return Err(Exception::range_error(
                "GPUComputePassEncoder.setBindGroup() dynamicOffsets subrange exceeds Uint32Array length",
            ));
        }

        let byte_start = extent
            .byte_offset
            .saturating_add((dynamic_offsets_data_start as usize).saturating_mul(4));
        let byte_len = (dynamic_offsets_data_length as usize).saturating_mul(4);
        let mut offsets = Vec::with_capacity(dynamic_offsets_data_length as usize);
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

        self.set_bind_group_inner(cx.vm(), index, bind_group, offsets);
        Ok(())
    }

    fn set_bind_group_inner(
        &self,
        vm: &Vm,
        index: u32,
        bind_group: Option<Ref<GPUBindGroup>>,
        dynamic_offsets: Vec<u32>,
    ) {
        let mut err = None;
        if dynamic_offsets.len() > MAX_DYNAMIC_OFFSETS {
            err = Some(format!(
                "GPUComputePassEncoder.setBindGroup() dynamicOffsets length {} exceeds cap {MAX_DYNAMIC_OFFSETS}",
                dynamic_offsets.len()
            ));
        }
        let bg_id = match bind_group {
            Some(bg) => {
                if bg.device() != self.encoder.device() {
                    err =
                        Some("GPUComputePassEncoder.setBindGroup() bindGroup belongs to another GPUDevice".to_owned());
                } else if bg.is_invalid() {
                    err = Some("GPUComputePassEncoder.setBindGroup() references an invalid GPUBindGroup".to_owned());
                } else {
                    self.encoder.track_object(vm, &bg, ReferencedGpuObject::BindGroup(bg));
                }
                bg.id()
            }
            None => {
                if !dynamic_offsets.is_empty() {
                    err = Some("GPUComputePassEncoder.setBindGroup(null) must not specify dynamicOffsets".to_owned());
                }
                BindGroupId(0)
            }
        };
        if bg_id == BindGroupId(0) && err.is_none() {
            // Unsetting a bind group slot (`bindGroup === null`) is a valid no-op for unused slots in WebGPU.
            return;
        }
        self.record_op(
            ComputePassCmd::SetBindGroup {
                index,
                bind_group: bg_id,
                dynamic_offsets,
            },
            err,
        );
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
            ComputePassCmd::DispatchWorkgroups { x: 0, y: 0, z: 0 },
            Some("maxImmediateSize is 0".to_owned()),
        );
        Ok(())
    }

    pub(crate) fn dispatch_workgroups(
        &self,
        _: &BrandedCallContext<'_>,
        workgroup_count_x: u32,
        workgroup_count_y: u32,
        workgroup_count_z: u32,
    ) -> WebIdlResult<()> {
        let max_dim = self.encoder.device().raw_limits().max_compute_workgroups_per_dimension;
        let err = if workgroup_count_x > max_dim || workgroup_count_y > max_dim || workgroup_count_z > max_dim {
            Some(format!(
                "dispatchWorkgroups({workgroup_count_x}, {workgroup_count_y}, {workgroup_count_z}) exceeds maxComputeWorkgroupsPerDimension ({max_dim})"
            ))
        } else {
            None
        };
        self.record_op(
            ComputePassCmd::DispatchWorkgroups {
                x: workgroup_count_x,
                y: workgroup_count_y,
                z: workgroup_count_z,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn dispatch_workgroups_indirect(
        &self,
        cx: &BrandedCallContext<'_>,
        indirect_buffer: Ref<GPUBuffer>,
        indirect_offset: u64,
    ) -> WebIdlResult<()> {
        let err = if indirect_buffer.device() != self.encoder.device() {
            Some("dispatchWorkgroupsIndirect() indirectBuffer belongs to another GPUDevice".to_owned())
        } else if indirect_buffer.is_invalid() {
            Some("dispatchWorkgroupsIndirect() indirectBuffer is invalid".to_owned())
        } else if (indirect_buffer.usage_flags() & buffer_usage::INDIRECT) == 0 {
            Some("dispatchWorkgroupsIndirect() indirectBuffer lacks INDIRECT usage".to_owned())
        } else if !indirect_offset.is_multiple_of(4)
            || indirect_offset
                .checked_add(12)
                .is_none_or(|end| end > indirect_buffer.byte_size())
        {
            Some("dispatchWorkgroupsIndirect() offset is misaligned or out of bounds".to_owned())
        } else {
            self.encoder.track_buffer(cx.vm(), indirect_buffer);
            None
        };
        self.record_op(
            ComputePassCmd::DispatchWorkgroupsIndirect {
                indirect_buffer: indirect_buffer.id(),
                indirect_offset,
            },
            err,
        );
        Ok(())
    }

    pub(crate) fn push_debug_group(&self, _: &BrandedCallContext<'_>, _group_label: UsvString) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if !st.open {
            self.encoder
                .poison_from_pass("pushDebugGroup() called on an ended GPUComputePassEncoder");
        } else {
            st.debug_group_depth = st.debug_group_depth.saturating_add(1);
        }
        Ok(())
    }

    pub(crate) fn pop_debug_group(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        let mut st = self.state.borrow_mut();
        if !st.open {
            self.encoder
                .poison_from_pass("popDebugGroup() called on an ended GPUComputePassEncoder");
        } else if st.debug_group_depth == 0 {
            let msg = "GPUComputePassEncoder.popDebugGroup() called with an empty debug group stack";
            st.invalid_reason = Some(msg.to_owned());
            st.open = false;
            self.encoder.poison_from_pass(msg);
        } else {
            st.debug_group_depth -= 1;
        }
        Ok(())
    }

    pub(crate) fn insert_debug_marker(&self, _: &BrandedCallContext<'_>, _marker_label: UsvString) -> WebIdlResult<()> {
        let st = self.state.borrow();
        if !st.open {
            self.encoder
                .poison_from_pass("insertDebugMarker() called on an ended GPUComputePassEncoder");
        }
        Ok(())
    }

    pub(crate) fn end(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        let (was_open, invalid_reason, depth, ts, ops) = {
            let mut st = self.state.borrow_mut();
            let was_open = st.open;
            st.open = false;
            (
                was_open,
                st.invalid_reason.clone(),
                st.debug_group_depth,
                st.timestamp_writes,
                core::mem::take(&mut st.ops),
            )
        };

        if let Some(reason) = invalid_reason {
            self.encoder.complete_compute_pass(ts, Vec::new(), Some(reason));
            return Ok(());
        }
        if !was_open {
            self.encoder
                .poison_from_pass("GPUComputePassEncoder.end() called more than once");
            return Ok(());
        }
        if depth != 0 {
            self.encoder.complete_compute_pass(
                ts,
                Vec::new(),
                Some("GPUComputePassEncoder.end() called with unpopped debug groups".to_owned()),
            );
            return Ok(());
        }

        self.encoder.complete_compute_pass(ts, ops, None);
        Ok(())
    }
}
