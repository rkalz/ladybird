/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Per-device and per-client memory, shared-memory slab, and in-flight operation quota tracking.

use std::collections::HashMap;

use libwebgpu_wire::{ClientId, DeviceId, MemoryQuotaConfig, MemoryQuotaSnapshot};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuotaError {
    DeviceMemoryExceeded { requested: u64, current: u64, limit: u64 },
    ClientMemoryExceeded { requested: u64, current: u64, limit: u64 },
    ClientSlabExceeded { requested: u64, current: u64, limit: u64 },
    InFlightOpsExceeded { current: u32, limit: u32 },
}

impl QuotaError {
    pub fn describe(&self) -> String {
        match self {
            Self::DeviceMemoryExceeded {
                requested,
                current,
                limit,
            } => format!(
                "Out of memory: allocation of {requested} bytes exceeds GPUDevice memory budget ({current} + {requested} > {limit})"
            ),
            Self::ClientMemoryExceeded {
                requested,
                current,
                limit,
            } => format!(
                "Out of memory: allocation of {requested} bytes exceeds client WebGPU memory budget ({current} + {requested} > {limit})"
            ),
            Self::ClientSlabExceeded {
                requested,
                current,
                limit,
            } => format!(
                "Out of memory: shared-memory staging slab of {requested} bytes exceeds client slab budget ({current} + {requested} > {limit})"
            ),
            Self::InFlightOpsExceeded { current, limit } => {
                format!("Out of memory: in-flight GPU operations ({current}) reached device cap ({limit})")
            }
        }
    }
}

#[derive(Default)]
struct DeviceUsage {
    gpu_bytes: u64,
    in_flight_ops: u32,
}

#[derive(Default)]
struct ClientUsage {
    gpu_bytes: u64,
    slab_bytes: u64,
    config: Option<MemoryQuotaConfig>,
    devices: HashMap<DeviceId, DeviceUsage>,
}

pub struct QuotaTracker {
    default_config: MemoryQuotaConfig,
    clients: HashMap<ClientId, ClientUsage>,
}

impl QuotaTracker {
    pub fn new(default_config: MemoryQuotaConfig) -> Self {
        Self {
            default_config,
            clients: HashMap::new(),
        }
    }

    pub fn set_default_config(&mut self, config: MemoryQuotaConfig) {
        self.default_config = config;
    }

    pub fn set_client_config(&mut self, client_id: ClientId, config: MemoryQuotaConfig) {
        self.clients.entry(client_id).or_default().config = Some(config);
    }

    pub fn effective_config(&self, client_id: ClientId) -> MemoryQuotaConfig {
        self.clients
            .get(&client_id)
            .and_then(|c| c.config)
            .unwrap_or(self.default_config)
    }

    pub fn try_reserve_gpu_bytes(
        &mut self,
        client_id: ClientId,
        device_id: DeviceId,
        bytes: u64,
    ) -> Result<(), QuotaError> {
        let cfg = self.effective_config(client_id);
        let client = self.clients.entry(client_id).or_default();
        let device = client.devices.entry(device_id).or_default();

        let next_dev = device.gpu_bytes.saturating_add(bytes);
        if next_dev > cfg.max_device_bytes {
            return Err(QuotaError::DeviceMemoryExceeded {
                requested: bytes,
                current: device.gpu_bytes,
                limit: cfg.max_device_bytes,
            });
        }
        let next_client = client.gpu_bytes.saturating_add(bytes);
        if next_client > cfg.max_client_gpu_bytes {
            return Err(QuotaError::ClientMemoryExceeded {
                requested: bytes,
                current: client.gpu_bytes,
                limit: cfg.max_client_gpu_bytes,
            });
        }

        device.gpu_bytes = next_dev;
        client.gpu_bytes = next_client;
        Ok(())
    }

    pub fn release_gpu_bytes(&mut self, client_id: ClientId, device_id: DeviceId, bytes: u64) {
        let Some(client) = self.clients.get_mut(&client_id) else {
            return;
        };
        if let Some(device) = client.devices.get_mut(&device_id) {
            device.gpu_bytes = device.gpu_bytes.saturating_sub(bytes);
        }
        client.gpu_bytes = client.gpu_bytes.saturating_sub(bytes);
    }

    pub fn try_reserve_slab_bytes(&mut self, client_id: ClientId, bytes: u64) -> Result<(), QuotaError> {
        let cfg = self.effective_config(client_id);
        let client = self.clients.entry(client_id).or_default();
        let next = client.slab_bytes.saturating_add(bytes);
        if next > cfg.max_client_slab_bytes {
            return Err(QuotaError::ClientSlabExceeded {
                requested: bytes,
                current: client.slab_bytes,
                limit: cfg.max_client_slab_bytes,
            });
        }
        client.slab_bytes = next;
        Ok(())
    }

    pub fn release_slab_bytes(&mut self, client_id: ClientId, bytes: u64) {
        if let Some(client) = self.clients.get_mut(&client_id) {
            client.slab_bytes = client.slab_bytes.saturating_sub(bytes);
        }
    }

    pub fn try_begin_in_flight_op(&mut self, client_id: ClientId, device_id: DeviceId) -> Result<(), QuotaError> {
        let cfg = self.effective_config(client_id);
        let client = self.clients.entry(client_id).or_default();
        let device = client.devices.entry(device_id).or_default();
        if device.in_flight_ops >= cfg.max_in_flight_ops {
            return Err(QuotaError::InFlightOpsExceeded {
                current: device.in_flight_ops,
                limit: cfg.max_in_flight_ops,
            });
        }
        device.in_flight_ops += 1;
        Ok(())
    }

    pub fn finish_in_flight_op(&mut self, client_id: ClientId, device_id: DeviceId) {
        if let Some(client) = self.clients.get_mut(&client_id)
            && let Some(device) = client.devices.get_mut(&device_id)
        {
            device.in_flight_ops = device.in_flight_ops.saturating_sub(1);
        }
    }

    /// Reclaim all GPU allocations and in-flight op slots tracked for a destroyed or lost device.
    pub fn release_device(&mut self, client_id: ClientId, device_id: DeviceId) {
        let Some(client) = self.clients.get_mut(&client_id) else {
            return;
        };
        if let Some(removed) = client.devices.remove(&device_id) {
            client.gpu_bytes = client.gpu_bytes.saturating_sub(removed.gpu_bytes);
        }
    }

    /// Reclaim all GPU allocations, shared-memory slabs, and devices on client/worker teardown.
    pub fn release_client(&mut self, client_id: ClientId) {
        self.clients.remove(&client_id);
    }

    pub fn snapshot(&self, client_id: ClientId, device_id: DeviceId) -> MemoryQuotaSnapshot {
        let Some(client) = self.clients.get(&client_id) else {
            return MemoryQuotaSnapshot::default();
        };
        let (device_gpu_bytes, in_flight_ops) = client
            .devices
            .get(&device_id)
            .map_or((0, 0), |d| (d.gpu_bytes, d.in_flight_ops));
        MemoryQuotaSnapshot {
            device_gpu_bytes,
            client_gpu_bytes: client.gpu_bytes,
            client_slab_bytes: client.slab_bytes,
            in_flight_ops,
        }
    }
}
