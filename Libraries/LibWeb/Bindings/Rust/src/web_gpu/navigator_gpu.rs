/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Shared constructor helper for `Navigator.gpu` and `WorkerNavigator.gpu`.

use libjs_rust::api::Vm;

use crate::bindings::interface::Ref;
use crate::web_gpu::gpu::GPU;

pub(crate) fn create_gpu(vm: &Vm) -> Ref<GPU> {
    GPU::create(vm)
}
