/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#![allow(unsafe_code)]
#![allow(clippy::missing_safety_doc)]

use crate::client::WebGpuClient;

#[unsafe(no_mangle)]
pub extern "C" fn webgpu_client_forget_client_of_this_thread() {
    WebGpuClient::forget_client_of_this_thread();
}
