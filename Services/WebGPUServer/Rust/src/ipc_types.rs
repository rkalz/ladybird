/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#![allow(non_camel_case_types)]

pub use libcore_rust::anonymous_buffer::AnonymousBuffer as Core_AnonymousBuffer;
pub use libipc_rust::TransportHandle as IPC_TransportHandle;

include!(concat!(env!("OUT_DIR"), "/WebGPUClientEndpoint.rs"));
include!(concat!(env!("OUT_DIR"), "/WebGPUServerEndpoint.rs"));
include!(concat!(env!("OUT_DIR"), "/WebGPUServerControlEndpoint.rs"));
include!(concat!(env!("OUT_DIR"), "/WebGPUServerControlClientEndpoint.rs"));
