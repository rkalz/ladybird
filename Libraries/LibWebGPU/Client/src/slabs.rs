/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Reusable `AnonymousBuffer` shared-memory staging slabs for zero-churn WebGPU uploads and readbacks.

use std::collections::HashMap;

use libcore_rust::anonymous_buffer::{AnonymousBuffer, SharedMemoryMapping, WritableSharedMemoryMapping};
use libwebgpu_wire::{BufferId, DeviceId, SlabId};

/// Writes up to 1 KiB travel inline inside the single `SubmitBatch` IPC message; larger writes go via shared-memory slabs.
pub const INLINE_WRITE_THRESHOLD_BYTES: usize = 1024;

/// Default size of each reusable shared-memory upload ring slab (16 MiB).
pub const DEFAULT_UPLOAD_RING_BYTES: usize = 16 * 1024 * 1024;

/// Shared readback slab size used to pack `MAP_READ` buffers up to 1 MiB without per-buffer FD churn (4 MiB).
pub const SHARED_READBACK_SLAB_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_PACKED_READBACK_BUFFER_BYTES: usize = 1024 * 1024;

/// Dedicated upload slabs larger than 32 MiB (e.g. initial 555 MB LLM weight loads) are unregistered after submission
/// so resting shared-memory footprint stays compact.
const TRANSIENT_OVERSIZED_UPLOAD_THRESHOLD: usize = 32 * 1024 * 1024;

struct UploadRingSlab {
    slab_id: SlabId,
    capacity: usize,
    cursor: usize,
    mapping: WritableSharedMemoryMapping,
}

pub struct AllocatedUploadSlice {
    pub slab_id: SlabId,
    pub slab_offset: u64,
    /// True if the caller must flush the current `SubmitBatch` BEFORE allocating from the ring again because a
    /// dedicated one-shot oversized slab was allocated or the ring wrapped.
    pub wrapped_previous_ring: bool,
    pub transient_slab_to_retire: Option<SlabId>,
}

struct ReadbackSlabPoolEntry {
    slab_id: SlabId,
    capacity: usize,
    next_offset: usize,
    active_allocations: usize,
    mapping: SharedMemoryMapping,
}

#[derive(Clone, Copy, Debug)]
pub struct ReadbackAllocation {
    pub device_id: DeviceId,
    pub slab_id: SlabId,
    pub slab_offset: u64,
    pub byte_len: u64,
    pub dedicated: bool,
}

pub struct SharedSlabPool {
    next_slab_id: u64,
    active_ring: Option<UploadRingSlab>,
    standby_ring: Option<UploadRingSlab>,
    packed_readback_slabs: Vec<ReadbackSlabPoolEntry>,
    dedicated_readback_mappings: HashMap<SlabId, SharedMemoryMapping>,
    buffer_readbacks: HashMap<BufferId, ReadbackAllocation>,
}

impl Default for SharedSlabPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedSlabPool {
    pub fn new() -> Self {
        Self {
            next_slab_id: 1,
            active_ring: None,
            standby_ring: None,
            packed_readback_slabs: Vec::new(),
            dedicated_readback_mappings: HashMap::new(),
            buffer_readbacks: HashMap::new(),
        }
    }

    fn alloc_slab_id(&mut self) -> SlabId {
        let id = self.next_slab_id;
        self.next_slab_id = id.wrapping_add(1).max(1);
        SlabId(id)
    }

    fn align_up(val: usize, align: usize) -> usize {
        (val.saturating_add(align - 1)) & !(align - 1)
    }

    /// Copy `bytes` into a reusable shared-memory upload slab, invoking `register_on_server` only when a new
    /// `AnonymousBuffer` backing slab is first created.
    ///
    /// If the active 16 MiB ring does not have enough room left, invokes `on_before_ring_wrap()` so the client
    /// flushes queued writes referencing the current ring window, then swaps to the standby 16 MiB ring!
    pub fn stage_upload_bytes(
        &mut self,
        bytes: &[u8],
        mut register_on_server: impl FnMut(SlabId, AnonymousBuffer, bool),
        mut on_before_ring_wrap: impl FnMut(),
    ) -> Result<AllocatedUploadSlice, String> {
        let len = bytes.len();
        if len == 0 {
            return Ok(AllocatedUploadSlice {
                slab_id: SlabId(0),
                slab_offset: 0,
                wrapped_previous_ring: false,
                transient_slab_to_retire: None,
            });
        }

        // Oversized single upload (> 16 MiB): allocate a page-aligned dedicated shared-memory slab.
        if len > DEFAULT_UPLOAD_RING_BYTES {
            let cap = Self::align_up(len, 4096);
            let anon =
                AnonymousBuffer::create(cap).map_err(|e| format!("Failed to allocate upload slab ({cap} B): {e}"))?;
            let mapping = anon
                .map_read_write()
                .map_err(|e| format!("Failed to map upload slab ({cap} B): {e}"))?;
            mapping
                .copy_from(0, bytes)
                .map_err(|_| "Failed to copy into upload slab: out of bounds".to_owned())?;
            let slab_id = self.alloc_slab_id();
            register_on_server(slab_id, anon, false);
            let retire = (cap >= TRANSIENT_OVERSIZED_UPLOAD_THRESHOLD).then_some(slab_id);
            return Ok(AllocatedUploadSlice {
                slab_id,
                slab_offset: 0,
                wrapped_previous_ring: false,
                transient_slab_to_retire: retire,
            });
        }

        if self.active_ring.is_none() {
            let ring = self.create_ring_slab(&mut register_on_server)?;
            self.active_ring = Some(ring);
        }

        let mut wrapped = false;
        {
            let ring = self.active_ring.as_ref().unwrap();
            let aligned = Self::align_up(ring.cursor, 8);
            if aligned.saturating_add(len) > ring.capacity {
                wrapped = true;
            }
        }

        if wrapped {
            // Flush queued writes that point into `active_ring` before rotating to `standby_ring`.
            on_before_ring_wrap();
            let mut old_active = self.active_ring.take().unwrap();
            old_active.cursor = 0;
            let next_active = match self.standby_ring.take() {
                Some(mut standby) => {
                    standby.cursor = 0;
                    standby
                }
                None => self.create_ring_slab(&mut register_on_server)?,
            };
            self.standby_ring = Some(old_active);
            self.active_ring = Some(next_active);
        }

        let ring = self.active_ring.as_mut().unwrap();
        let offset = Self::align_up(ring.cursor, 8);
        ring.mapping
            .copy_from(offset, bytes)
            .map_err(|_| "Failed to write into shared upload ring: out of bounds".to_owned())?;
        ring.cursor = offset + len;

        Ok(AllocatedUploadSlice {
            slab_id: ring.slab_id,
            slab_offset: offset as u64,
            wrapped_previous_ring: wrapped,
            transient_slab_to_retire: None,
        })
    }

    fn create_ring_slab(
        &mut self,
        register_on_server: &mut impl FnMut(SlabId, AnonymousBuffer, bool),
    ) -> Result<UploadRingSlab, String> {
        let anon = AnonymousBuffer::create(DEFAULT_UPLOAD_RING_BYTES)
            .map_err(|e| format!("Failed to allocate 16 MiB WebGPU upload ring: {e}"))?;
        let mapping = anon
            .map_read_write()
            .map_err(|e| format!("Failed to map 16 MiB WebGPU upload ring: {e}"))?;
        let slab_id = self.alloc_slab_id();
        register_on_server(slab_id, anon, false);
        Ok(UploadRingSlab {
            slab_id,
            capacity: DEFAULT_UPLOAD_RING_BYTES,
            cursor: 0,
            mapping,
        })
    }

    /// Ensure `buffer_id` (a `MAP_READ` buffer of `buffer_size` bytes) has a persistent shared-memory readback window,
    /// reusing existing allocation on repeated `mapAsync(READ)` calls with zero syscall churn.
    pub fn ensure_readback_slot(
        &mut self,
        device_id: DeviceId,
        buffer_id: BufferId,
        buffer_size: u64,
        mut register_on_server: impl FnMut(SlabId, AnonymousBuffer, bool),
    ) -> Result<ReadbackAllocation, String> {
        if let Some(&existing) = self.buffer_readbacks.get(&buffer_id) {
            return Ok(existing);
        }

        let size_usize = usize::try_from(buffer_size).map_err(|_| "Readback buffer size overflows usize".to_owned())?;
        let alloc_len = size_usize.max(8);

        if alloc_len <= MAX_PACKED_READBACK_BUFFER_BYTES {
            for entry in &mut self.packed_readback_slabs {
                let aligned = Self::align_up(entry.next_offset, 8);
                if aligned.saturating_add(alloc_len) <= entry.capacity {
                    entry.next_offset = aligned + alloc_len;
                    entry.active_allocations += 1;
                    let alloc = ReadbackAllocation {
                        device_id,
                        slab_id: entry.slab_id,
                        slab_offset: aligned as u64,
                        byte_len: buffer_size,
                        dedicated: false,
                    };
                    self.buffer_readbacks.insert(buffer_id, alloc);
                    return Ok(alloc);
                }
            }

            let anon = AnonymousBuffer::create(SHARED_READBACK_SLAB_BYTES)
                .map_err(|e| format!("Failed to allocate 4 MiB shared readback slab: {e}"))?;
            let mapping = anon
                .map_read_only()
                .map_err(|e| format!("Failed to map 4 MiB shared readback slab: {e}"))?;
            let slab_id = self.alloc_slab_id();
            register_on_server(slab_id, anon, true);
            self.packed_readback_slabs.push(ReadbackSlabPoolEntry {
                slab_id,
                capacity: SHARED_READBACK_SLAB_BYTES,
                next_offset: alloc_len,
                active_allocations: 1,
                mapping,
            });
            let alloc = ReadbackAllocation {
                device_id,
                slab_id,
                slab_offset: 0,
                byte_len: buffer_size,
                dedicated: false,
            };
            self.buffer_readbacks.insert(buffer_id, alloc);
            return Ok(alloc);
        }

        let cap = Self::align_up(alloc_len, 4096);
        let anon = AnonymousBuffer::create(cap)
            .map_err(|e| format!("Failed to allocate dedicated readback slab ({cap} B): {e}"))?;
        let mapping = anon
            .map_read_only()
            .map_err(|e| format!("Failed to map dedicated readback slab: {e}"))?;
        let slab_id = self.alloc_slab_id();
        register_on_server(slab_id, anon, true);
        self.dedicated_readback_mappings.insert(slab_id, mapping);
        let alloc = ReadbackAllocation {
            device_id,
            slab_id,
            slab_offset: 0,
            byte_len: buffer_size,
            dedicated: true,
        };
        self.buffer_readbacks.insert(buffer_id, alloc);
        Ok(alloc)
    }

    /// Copy `[buffer_offset, buffer_offset + dst.len())` from `buffer_id`'s shared-memory readback window into `dst`.
    pub fn copy_from_readback(&self, buffer_id: BufferId, buffer_offset: u64, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let Some(alloc) = self.buffer_readbacks.get(&buffer_id) else {
            return Err("No shared-memory readback slot registered for GPUBuffer".to_owned());
        };
        let end = buffer_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| "Readback offset overflow".to_owned())?;
        if end > alloc.byte_len {
            return Err("Readback range exceeds GPUBuffer size".to_owned());
        }
        let total_off = usize::try_from(alloc.slab_offset + buffer_offset)
            .map_err(|_| "Readback slab offset overflow".to_owned())?;

        if alloc.dedicated {
            let mapping = self
                .dedicated_readback_mappings
                .get(&alloc.slab_id)
                .ok_or_else(|| "Missing dedicated readback slab mapping".to_owned())?;
            mapping
                .copy_to(total_off, dst)
                .map_err(|_| "Failed reading dedicated readback slab: out of bounds".to_owned())
        } else {
            let entry = self
                .packed_readback_slabs
                .iter()
                .find(|e| e.slab_id == alloc.slab_id)
                .ok_or_else(|| "Missing packed readback slab mapping".to_owned())?;
            entry
                .mapping
                .copy_to(total_off, dst)
                .map_err(|_| "Failed reading packed readback slab: out of bounds".to_owned())
        }
    }

    pub fn release_buffer_readback(&mut self, buffer_id: BufferId, mut unregister_on_server: impl FnMut(SlabId)) {
        let Some(alloc) = self.buffer_readbacks.remove(&buffer_id) else {
            return;
        };
        if alloc.dedicated {
            self.dedicated_readback_mappings.remove(&alloc.slab_id);
            unregister_on_server(alloc.slab_id);
        } else if let Some(idx) = self
            .packed_readback_slabs
            .iter()
            .position(|e| e.slab_id == alloc.slab_id)
        {
            let entry = &mut self.packed_readback_slabs[idx];
            entry.active_allocations = entry.active_allocations.saturating_sub(1);
            if entry.active_allocations == 0 {
                // Reset bump pointer when empty; keep at most 1 idle packed readback slab warm for staging reuse.
                entry.next_offset = 0;
                let idle_count = self
                    .packed_readback_slabs
                    .iter()
                    .filter(|e| e.active_allocations == 0)
                    .count();
                if idle_count > 1 {
                    let removed = self.packed_readback_slabs.remove(idx);
                    unregister_on_server(removed.slab_id);
                }
            }
        }
    }

    pub fn release_device_readbacks(&mut self, device_id: DeviceId, mut unregister_on_server: impl FnMut(SlabId)) {
        let matching: Vec<BufferId> = self
            .buffer_readbacks
            .iter()
            .filter_map(|(&bid, alloc)| (alloc.device_id == device_id).then_some(bid))
            .collect();
        for bid in matching {
            self.release_buffer_readback(bid, &mut unregister_on_server);
        }
    }
}
