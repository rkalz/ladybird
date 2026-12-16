/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

use libipc_rust::transport::Transport;
use libipc_rust::{Connection, DispatcherSlot};

use crate::ipc_types::{web_gpuclient as web_gpu_client, web_gpuserver as web_gpu_server};

pub(crate) type ServerConnection = Connection<web_gpu_client::Endpoint, web_gpu_server::Endpoint>;
pub(crate) type ServerDispatcherSlot = DispatcherSlot<web_gpu_client::Endpoint, web_gpu_server::Endpoint>;

pub(crate) fn request_transport() -> Result<Transport, String> {
    #[cfg(not(test))]
    {
        browser::request_transport()
    }
    #[cfg(test)]
    {
        test_transport::request_transport()
    }
}

pub(crate) fn notify_released_server() {
    #[cfg(not(test))]
    {
        browser::notify_released_server();
    }
}

#[cfg(not(test))]
mod browser {
    use core::ffi::c_void;

    use libipc_rust::transport::Transport;
    use libipc_rust::transport_handle_ffi::{FfiTransportHandle, fail_transport_request, request_transport_from_cpp};

    unsafe extern "C" {
        fn webgpu_client_request_server_transport(
            receiver: *mut c_void,
            receive: unsafe extern "C" fn(receiver: *mut c_void, handle: FfiTransportHandle),
            fail: unsafe extern "C" fn(receiver: *mut c_void, error: ak::Span<'_, u8>),
        );

        fn webgpu_client_did_release_server();
    }

    unsafe extern "C" fn fail(receiver: *mut c_void, error: ak::Span<'_, u8>) {
        let error = std::io::Error::other(String::from_utf8_lossy(error.as_slice()).into_owned());
        // SAFETY: `receiver` is lent by `request_transport_from_cpp` for the duration of the FFI call.
        unsafe { fail_transport_request(receiver, error) };
    }

    pub(super) fn request_transport() -> Result<Transport, String> {
        let transport = request_transport_from_cpp(|receiver, receive| {
            // SAFETY: `receiver` outlives the synchronous call, during which either `receive` or `fail` runs.
            unsafe { webgpu_client_request_server_transport(receiver, receive, fail) };
        });
        match transport {
            Some(transport) => transport.map_err(|error| error.to_string()),
            None => Err("The WebGPUServer could not be reached".to_owned()),
        }
    }

    pub(super) fn notify_released_server() {
        // SAFETY: Thread-local C++ release callback has no pointer arguments and checks installation internally.
        unsafe { webgpu_client_did_release_server() };
    }
}

#[cfg(test)]
pub(crate) mod test_transport {
    use std::cell::RefCell;

    use libipc_rust::transport::Transport;

    thread_local! {
        static NEXT_TRANSPORT: RefCell<Option<Transport>> = const { RefCell::new(None) };
    }

    pub(crate) fn install_next_transport(transport: Transport) {
        NEXT_TRANSPORT.with(|slot| *slot.borrow_mut() = Some(transport));
    }

    pub(super) fn request_transport() -> Result<Transport, String> {
        NEXT_TRANSPORT
            .with(|slot| slot.borrow_mut().take())
            .ok_or_else(|| "No test WebGPU transport installed".to_owned())
    }
}
