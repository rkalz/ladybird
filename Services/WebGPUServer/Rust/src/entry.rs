/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex, Weak};

use libcore_rust::core_event_loop::CoreEventLoop;
use libipc_rust::startup_transport::take_over_startup_transport;
use libwebgpu_rust::{RuntimeEvent, WebGpuRuntime};
use libwebgpu_wire::ClientId;

use crate::client_connection::{ClientOutboundConnection, dispatch_runtime_event_to_client};
use crate::control_connection::ControlConnection;
use crate::rust_panic::abort_on_panic;

pub type OutboundRegistry = Arc<Mutex<HashMap<ClientId, Weak<ClientOutboundConnection>>>>;

struct PreparedServer {
    runtime: Arc<WebGpuRuntime>,
    outbound_registry: OutboundRegistry,
}

thread_local! {
    static PREPARED_SERVER: RefCell<Option<PreparedServer>> = const { RefCell::new(None) };
    static CONTROL_CONNECTION: RefCell<Option<Rc<ControlConnection>>> = const { RefCell::new(None) };
}

fn terminate_immediately(status: i32) {
    libcore_rust::process::terminate_immediately(status)
}

/// Initialize `WebGpuRuntime` (`wgpu::Instance` + completion waiter thread) before Stage-2 Seccomp locks down dynamic
/// library loads on Linux, while already confined by Stage-1 Landlock.
#[unsafe(no_mangle)]
pub extern "C" fn webgpu_server_prepare_runtime() -> i32 {
    abort_on_panic(|| {
        let outbound_registry: OutboundRegistry = Arc::new(Mutex::new(HashMap::new()));
        let registry_for_events = Arc::clone(&outbound_registry);
        let runtime = Arc::new(WebGpuRuntime::new(Arc::new(move |event: RuntimeEvent| {
            let client_id = match &event {
                RuntimeEvent::UncapturedError { client_id, .. }
                | RuntimeEvent::DeviceLost { client_id, .. }
                | RuntimeEvent::MapAsyncComplete { client_id, .. }
                | RuntimeEvent::SubmittedWorkDone { client_id, .. }
                | RuntimeEvent::RenderPipelineAsyncComplete { client_id, .. }
                | RuntimeEvent::CanvasTexturePresented { client_id, .. } => *client_id,
            };
            let target = registry_for_events
                .lock()
                .unwrap()
                .get(&client_id)
                .and_then(Weak::upgrade);
            if let Some(conn) = target {
                dispatch_runtime_event_to_client(&conn, event);
            }
        })));

        PREPARED_SERVER.with(|slot| {
            *slot.borrow_mut() = Some(PreparedServer {
                runtime,
                outbound_registry,
            });
        });
        0
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn webgpu_server_initialize(mach_server_name: ak::Span<'_, u8>) -> i32 {
    abort_on_panic(|| {
        let mach_server_name = String::from_utf8_lossy(mach_server_name.as_slice());
        let Some(prepared) = PREPARED_SERVER.with(|slot| slot.borrow_mut().take()) else {
            ak::warnln!("WebGPUServer: runtime was not prepared prior to initialization");
            return 1;
        };
        let transport = match take_over_startup_transport(&mach_server_name) {
            Ok(t) => t,
            Err(error) => {
                ak::warnln!("WebGPUServer: failed to take over startup transport: {error}");
                return 1;
            }
        };
        let control = ControlConnection::construct(
            transport,
            CoreEventLoop::current(),
            prepared.runtime,
            prepared.outbound_registry,
            terminate_immediately,
        );
        CONTROL_CONNECTION.set(Some(control));
        0
    })
}
