/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUCompilationInfo, https://www.w3.org/TR/webgpu/#gpucompilationinfo

use libjs_rust::api::{MarkedVec, Trace, Vm};
use libwebgpu_wire::CompilationMessageRecord;

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::gpu_compilation_message::GPUCompilationMessage;

#[derive(Trace)]
pub(crate) struct GPUCompilationInfo {
    messages: Vec<Ref<GPUCompilationMessage>>,
}

impl Wrappable for GPUCompilationInfo {}

impl GPUCompilationInfo {
    pub(crate) fn create_from_records(vm: &Vm, records: &[CompilationMessageRecord]) -> Ref<Self> {
        let rooted = MarkedVec::with_capacity(vm, records.len());
        for rec in records {
            rooted.push(GPUCompilationMessage::create_from_record(vm, rec));
        }
        allocate(vm, |_| Self {
            messages: rooted.values().to_vec(),
        })
    }

    pub(crate) fn messages<'w>(
        &self,
        cx: &BrandedCallContext<'w>,
    ) -> WebIdlResult<MarkedVec<'w, Ref<GPUCompilationMessage>>> {
        let out = MarkedVec::with_capacity(cx.vm(), self.messages.len());
        for msg in &self.messages {
            out.push(*msg);
        }
        Ok(out)
    }
}
