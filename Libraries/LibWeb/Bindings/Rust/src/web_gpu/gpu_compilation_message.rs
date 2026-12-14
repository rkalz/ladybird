/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUCompilationMessage, https://www.w3.org/TR/webgpu/#gpucompilationmessage

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{CompilationMessageKind, CompilationMessageRecord};

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUCompilationMessageType {
    Error,
    Warning,
    Info,
}

impl From<CompilationMessageKind> for GPUCompilationMessageType {
    fn from(value: CompilationMessageKind) -> Self {
        match value {
            CompilationMessageKind::Error => Self::Error,
            CompilationMessageKind::Warning => Self::Warning,
            CompilationMessageKind::Info => Self::Info,
        }
    }
}

#[derive(Trace)]
pub(crate) struct GPUCompilationMessage {
    #[gc(untraced)]
    message: Utf16String,
    #[gc(untraced)]
    r#type: GPUCompilationMessageType,
    line_num: u64,
    line_pos: u64,
    offset: u64,
    length: u64,
}

impl Wrappable for GPUCompilationMessage {}

impl GPUCompilationMessage {
    pub(crate) fn create_from_record(vm: &Vm, rec: &CompilationMessageRecord) -> Ref<Self> {
        allocate(vm, |_| Self {
            message: Utf16String::from_utf8(&rec.message),
            r#type: rec.kind.into(),
            line_num: rec.line_num,
            line_pos: rec.line_pos,
            offset: rec.offset,
            length: rec.length,
        })
    }

    pub(crate) fn message(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Utf16String> {
        Ok(self.message.clone())
    }

    pub(crate) fn r#type(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<GPUCompilationMessageType> {
        Ok(self.r#type)
    }

    pub(crate) fn line_num(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u64> {
        Ok(self.line_num)
    }

    pub(crate) fn line_pos(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u64> {
        Ok(self.line_pos)
    }

    pub(crate) fn offset(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u64> {
        Ok(self.offset)
    }

    pub(crate) fn length(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u64> {
        Ok(self.length)
    }
}
