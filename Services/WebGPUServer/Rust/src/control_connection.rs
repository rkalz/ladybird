/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use std::sync::Arc;

use libcore_rust::event_loop_handle::{EventLoopHandle, LoopBoundWeak};
use libipc_rust::DispatcherSlot;
use libipc_rust::transport::Transport;
use libipc_rust::wire::Misbehavior;
use libwebgpu_rust::WebGpuRuntime;
use libwebgpu_wire::ClientId;

use crate::client_connection::WebGpuServerClientConnection;
use crate::entry::OutboundRegistry;
use crate::ipc_types::{
    web_gpuserver_control as web_gpu_server_control, web_gpuserver_control_client as web_gpu_server_control_client,
};

type ControlDispatcherSlot = DispatcherSlot<web_gpu_server_control::Endpoint, web_gpu_server_control_client::Endpoint>;

/// Control connection spoken only by the Browser/Hub over the startup socket.
/// Connects isolated renderer and worker clients and terminates the process once all clients disconnect.
pub struct ControlConnection {
    event_loop: EventLoopHandle,
    dispatcher: ControlDispatcherSlot,
    runtime: Arc<WebGpuRuntime>,
    outbound_registry: OutboundRegistry,
    terminate_immediately: fn(status: i32),
    next_client_id: Cell<u64>,
    clients: RefCell<HashMap<ClientId, Rc<WebGpuServerClientConnection>>>,
}

impl ControlConnection {
    pub fn construct(
        transport: Transport,
        event_loop: EventLoopHandle,
        runtime: Arc<WebGpuRuntime>,
        outbound_registry: OutboundRegistry,
        terminate_immediately: fn(status: i32),
    ) -> Rc<Self> {
        Rc::new_cyclic(|weak_self: &Weak<Self>| {
            let loop_weak = LoopBoundWeak::new(event_loop.clone(), weak_self.clone());
            let (_, dispatcher) = ControlDispatcherSlot::connect(transport, move || {
                loop_weak.post(|control| control.dispatch());
            });
            Self {
                event_loop,
                dispatcher,
                runtime,
                outbound_registry,
                terminate_immediately,
                next_client_id: Cell::new(1),
                clients: RefCell::new(HashMap::new()),
            }
        })
    }

    fn dispatch(self: &Rc<Self>) {
        let mut handler = Rc::clone(self);
        self.dispatcher.dispatch_arrived(&mut handler);
    }

    fn on_client_disconnected(self: &Rc<Self>, client_id: ClientId) {
        self.outbound_registry.lock().unwrap().remove(&client_id);
        self.runtime.remove_client(client_id);
        let is_now_empty = {
            let mut clients = self.clients.borrow_mut();
            clients.remove(&client_id);
            clients.is_empty()
        };
        if is_now_empty {
            (self.terminate_immediately)(0);
        }
    }

    fn die(&self) {
        (self.terminate_immediately)(0);
    }
}

impl web_gpu_server_control::Handler for Rc<ControlConnection> {
    fn connect_new_client(
        &mut self,
        message: web_gpu_server_control::messages::ConnectNewClient,
    ) -> Result<(), Misbehavior> {
        let transport = match Transport::from_handle(message.handle.0) {
            Ok(t) => t,
            Err(error) => {
                ak::warnln!("WebGPUServer: failed to adopt client transport handle: {error}");
                return Ok(());
            }
        };

        let raw_id = self.next_client_id.get();
        self.next_client_id.set(raw_id.saturating_add(1));
        let client_id = ClientId(raw_id);

        let weak_ctrl = Rc::downgrade(self);
        let client_conn = WebGpuServerClientConnection::construct(
            client_id,
            transport,
            self.event_loop.clone(),
            Arc::clone(&self.runtime),
            Box::new(move |cid| {
                if let Some(ctrl) = weak_ctrl.upgrade() {
                    ctrl.on_client_disconnected(cid);
                }
            }),
        );
        self.outbound_registry
            .lock()
            .unwrap()
            .insert(client_id, Arc::downgrade(client_conn.outbound()));
        self.clients.borrow_mut().insert(client_id, client_conn);
        Ok(())
    }

    fn peer_disconnected(&mut self) {
        self.die();
    }
}
