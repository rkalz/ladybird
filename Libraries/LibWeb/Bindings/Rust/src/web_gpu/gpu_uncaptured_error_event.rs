/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUUncapturedErrorEvent, https://www.w3.org/TR/webgpu/#gpuuncapturederrorevent

use core::ffi::c_void;
use core::ptr::NonNull;

use ak::Utf16String;
use libjs_rust::api::{Gc, Realm, Trace, Vm};

use crate::bindings::WebIdlResult;
use crate::bindings::event_target::CppEvent;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::{self, BrandedCallContext, ToWorldValue};
use crate::dom::event::EventInit;
use crate::web_gpu::gpu_error::AnyGPUError;

pub(crate) struct GPUUncapturedErrorEventInit {
    pub(crate) parent: EventInit,
    pub(crate) error: AnyGPUError,
}

#[derive(Trace)]
pub(crate) struct GPUUncapturedErrorEvent {
    event: CppEvent,
    error: AnyGPUError,
}

impl Wrappable for GPUUncapturedErrorEvent {
    fn cpp_parent(&self) -> Option<NonNull<c_void>> {
        self.event.as_cpp_parent()
    }
}

impl GPUUncapturedErrorEvent {
    pub(crate) fn create(
        vm: &Vm,
        realm: Gc<Realm>,
        event_name: &Utf16String,
        bubbles: bool,
        cancelable: bool,
        composed: bool,
        error: AnyGPUError,
    ) -> Ref<Self> {
        let event = CppEvent::create_for_owner(realm, event_name, bubbles, cancelable, composed);
        let object = allocate(vm, |_| Self { event, error });
        object.event.set_owner(object);
        object
    }

    pub(crate) fn construct(
        cx: &BrandedCallContext<'_>,
        r#type: Utf16String,
        init: GPUUncapturedErrorEventInit,
    ) -> WebIdlResult<Ref<Self>> {
        Ok(Self::create(
            cx.vm(),
            cx.realm(),
            &r#type,
            init.parent.bubbles,
            init.parent.cancelable,
            init.parent.composed,
            init.error,
        ))
    }

    pub(crate) fn event(&self) -> &CppEvent {
        &self.event
    }

    pub(crate) fn error<'w>(&self, cx: &mut BrandedCallContext<'w>) -> WebIdlResult<world::Value<'w>> {
        Ok(self.error.to_world_value(cx))
    }
}
