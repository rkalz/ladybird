/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#include <AK/Checked.h>
#include <AK/NeverDestroyed.h>
#include <AK/ScopeGuard.h>
#include <LibCore/System.h>
#include <LibGC/PrimitiveStorage.h>

extern "C" {
GC_API FlatPtr js_primitive_storage_cage_base = 0;
}

namespace GC {

static constexpr size_t small_slab_size = 64 * KiB;
static constexpr size_t minimum_small_slot_size = 16;
static constexpr size_t maximum_small_slot_size = 64 * KiB;
static constexpr auto primitive_storage_tag = balanced_external_entity_table_tag(0);

static size_t round_up_to_page(size_t value)
{
    auto page = static_cast<size_t>(PAGE_SIZE);
    return align_up_to(value, page);
}

static Optional<u16> small_size_class_index(size_t size)
{
    auto slot_size = max(size, minimum_small_slot_size);
    if (slot_size > maximum_small_slot_size)
        return {};

    size_t class_size = minimum_small_slot_size;
    u16 index = 0;
    while (class_size < slot_size) {
        class_size <<= 1;
        ++index;
    }
    return index;
}

static size_t small_slot_size_for_class(u16 index)
{
    return minimum_small_slot_size << index;
}

PrimitiveStorage& PrimitiveStorage::the()
{
    static NeverDestroyed<PrimitiveStorage> storage;
    return *storage;
}

ErrorOr<void> PrimitiveStorage::ensure_cage()
{
    MutexLocker locker { m_mutex };
    return m_allocator.ensure_cage();
}

size_t PrimitiveStorage::Allocator::page_size()
{
    return static_cast<size_t>(PAGE_SIZE);
}

ErrorOr<void> PrimitiveStorage::Allocator::ensure_cage()
{
    if (m_cage_base.load(AK::memory_order_relaxed))
        return {};

    if constexpr (sizeof(FlatPtr) < sizeof(u64))
        return Error::from_errno(ENOMEM);

    // Leave inaccessible memory after the logical cage, so that neither a
    // masked fixed-width access at the top edge nor a JIT access at a masked
    // offset plus a scaled 32-bit index can reach an unrelated mapping.
    // NB: An address space too small for the whole cage, such as the 512 GiB of a 39-bit one, gets the largest cage that
    //     fits, down to the minimum. Allocations stay below its size, but a corrupted offset, masked to the whole cage's
    //     size, can reach past it, into an unrelated mapping.
    for (size_t cage_size = PrimitiveStorage::default_cage_size;; cage_size /= 2) {
        auto mapping = Core::System::reserve_address_space(cage_size + PrimitiveStorage::cage_guard_size, Core::System::MemoryTag::GarbageCollector);
        if (mapping.is_error()) {
            if (cage_size <= PrimitiveStorage::minimum_cage_size)
                return mapping.release_error();
            continue;
        }
        auto* base = static_cast<u8*>(mapping.value());
        m_cage_size.store(cage_size, AK::memory_order_relaxed);
        m_cage_base.store(base, AK::memory_order_release);
        js_primitive_storage_cage_base = bit_cast<FlatPtr>(base);
        return {};
    }
}

ErrorOr<PrimitiveStorage::Allocator::Allocation> PrimitiveStorage::Allocator::allocate(size_t size, size_t capacity, ZeroFillNewBytes zero_fill_new_bytes, size_t guard_size, bool force_large)
{
    VERIFY(size <= capacity);
    if (!force_large && guard_size == 0 && size == capacity && small_size_class_index(size).has_value())
        return allocate_small_storage(size, zero_fill_new_bytes);
    return allocate_large_storage(size, capacity, guard_size);
}

ErrorOr<PrimitiveStorage::Allocator::Allocation> PrimitiveStorage::Allocator::allocate_small_storage(size_t size, ZeroFillNewBytes zero_fill_new_bytes)
{
    auto size_class_index = small_size_class_index(size);
    VERIFY(size_class_index.has_value());

    TRY(ensure_cage());

    auto slot_size = small_slot_size_for_class(*size_class_index);
    auto& slabs_with_free_slots = m_small_slabs_with_free_slots[*size_class_index];
    if (slabs_with_free_slots.is_empty())
        return allocate_from_new_slab(*size_class_index, slot_size);

    auto slab_index = slabs_with_free_slots.last();
    auto& slab = m_small_slabs[*size_class_index][slab_index];
    auto slot_index = slab.free_slots.take_last();
    if (slab.free_slots.is_empty())
        slabs_with_free_slots.take_last();
    ++slab.used_slot_count;
    auto offset = slab.offset + slot_index * slot_size;
    if (zero_fill_new_bytes == ZeroFillNewBytes::Yes)
        __builtin_memset(cage_base() + offset, 0, size);
    return Allocation {
        .offset = offset,
        .capacity = slot_size,
        .reservation_size = slot_size,
        .committed_size = slot_size,
        .small_allocation = SmallAllocation { *size_class_index, slab_index, slot_index },
    };
}

ErrorOr<PrimitiveStorage::Allocator::Allocation> PrimitiveStorage::Allocator::allocate_from_new_slab(u16 size_class_index, size_t slot_size)
{
    auto& slabs = m_small_slabs[size_class_index];
    auto& reusable_slab_indices = m_reusable_small_slab_indices[size_class_index];
    auto reusing_slab = !reusable_slab_indices.is_empty();
    if (!reusing_slab && slabs.size() >= NumericLimits<u16>::max())
        return Error::from_errno(ENOMEM);

    // Every slab of the class can be on either list at once, and deallocation must not fail to put one there.
    auto& slabs_with_free_slots = m_small_slabs_with_free_slots[size_class_index];
    if (!reusing_slab) {
        TRY(slabs_with_free_slots.try_ensure_capacity(slabs.size() + 1));
        TRY(reusable_slab_indices.try_ensure_capacity(slabs.size() + 1));
    }

    Slab slab;
    slab.slot_size = slot_size;
    slab.slot_count = static_cast<u32>(small_slab_size / slot_size);
    slab.used_slot_count = 1;
    TRY(slab.free_slots.try_ensure_capacity(slab.slot_count));
    for (u32 slot = slab.slot_count - 1; slot > 0; --slot)
        slab.free_slots.unchecked_append(slot);

    auto slab_offset = TRY(allocate_cage_range(small_slab_size));
    auto commit_result = Core::System::commit_memory(cage_base() + slab_offset, small_slab_size, Core::System::MemoryTag::GarbageCollector);
    if (commit_result.is_error()) {
        release_cage_range(slab_offset, small_slab_size);
        return commit_result.release_error();
    }
    slab.offset = slab_offset;

    u16 slab_index = 0;
    if (reusing_slab) {
        slab_index = reusable_slab_indices.take_last();
        slabs[slab_index] = move(slab);
    } else {
        auto release_slab_on_error = ArmedScopeGuard([&] {
            MUST(Core::System::decommit_memory(cage_base() + slab_offset, small_slab_size, Core::System::MemoryTag::GarbageCollector));
            release_cage_range(slab_offset, small_slab_size);
        });
        slab_index = static_cast<u16>(slabs.size());
        TRY(slabs.try_append(move(slab)));
        release_slab_on_error.disarm();
    }
    if (!slabs[slab_index].free_slots.is_empty())
        slabs_with_free_slots.unchecked_append(slab_index);

    // NB: The pages of a new slab were just committed, so its first slot needs no zero fill.
    return Allocation {
        .offset = slab_offset,
        .capacity = slot_size,
        .reservation_size = slot_size,
        .committed_size = slot_size,
        .small_allocation = SmallAllocation { size_class_index, slab_index, 0 },
    };
}

ErrorOr<PrimitiveStorage::Allocator::Allocation> PrimitiveStorage::Allocator::allocate_large_storage(size_t size, size_t capacity, size_t guard_size)
{
    TRY(ensure_cage());

    auto rounded_capacity = round_up_to_page(capacity);
    auto rounded_guard_size = round_up_to_page(guard_size);
    Checked<size_t> reservation_size = rounded_capacity;
    reservation_size += rounded_guard_size;
    if (reservation_size.has_overflow())
        return Error::from_errno(ENOMEM);

    auto offset = TRY(allocate_cage_range(reservation_size.value()));
    auto committed_size = round_up_to_page(size);
    if (committed_size > 0) {
        auto commit_result = Core::System::commit_memory(cage_base() + offset, committed_size, Core::System::MemoryTag::GarbageCollector);
        if (commit_result.is_error()) {
            release_cage_range(offset, reservation_size.value());
            return commit_result.release_error();
        }
    }

    return Allocation {
        .offset = offset,
        .capacity = capacity,
        .reservation_size = reservation_size.value(),
        .committed_size = committed_size,
        .small_allocation = {},
    };
}

ErrorOr<size_t> PrimitiveStorage::Allocator::allocate_cage_range(size_t reservation_size)
{
    VERIFY(cage_base());
    reservation_size = round_up_to_page(reservation_size);
    if (reservation_size == 0)
        return m_next_offset;

    for (size_t i = 0; i < m_free_ranges.size(); ++i) {
        auto range = m_free_ranges[i];
        if (range.size < reservation_size)
            continue;

        auto offset = range.offset;
        m_free_ranges[i].offset += reservation_size;
        m_free_ranges[i].size -= reservation_size;
        if (m_free_ranges[i].size == 0)
            m_free_ranges.remove(i);
        return offset;
    }

    auto next_offset = align_up_to(m_next_offset, page_size());
    Checked<size_t> new_next_offset = next_offset;
    new_next_offset += reservation_size;
    if (new_next_offset.has_overflow() || new_next_offset.value() > cage_size())
        return Error::from_errno(ENOMEM);

    m_next_offset = new_next_offset.value();
    return next_offset;
}

ErrorOr<void> PrimitiveStorage::Allocator::resize(Allocation& allocation, size_t old_size, size_t new_size, ZeroFillNewBytes zero_fill_new_bytes)
{
    VERIFY(new_size <= allocation.capacity);

    auto old_committed_size = allocation.committed_size;
    if (!allocation.small_allocation.has_value())
        TRY(commit_large_storage(allocation, new_size));

    auto zero_fill_end = min(new_size, old_committed_size);
    if (zero_fill_new_bytes == ZeroFillNewBytes::Yes && zero_fill_end > old_size)
        __builtin_memset(data(allocation, old_size), 0, zero_fill_end - old_size);

    return {};
}

ErrorOr<void> PrimitiveStorage::Allocator::commit_large_storage(Allocation& allocation, size_t new_size)
{
    VERIFY(!allocation.small_allocation.has_value());
    VERIFY(new_size <= allocation.capacity);

    auto new_committed_size = round_up_to_page(new_size);
    if (new_committed_size > allocation.committed_size) {
        TRY(Core::System::commit_memory(cage_base() + allocation.offset + allocation.committed_size, new_committed_size - allocation.committed_size, Core::System::MemoryTag::GarbageCollector));
        allocation.committed_size = new_committed_size;
    }

    return {};
}

void PrimitiveStorage::Allocator::decommit_large_storage(Allocation const& allocation)
{
    VERIFY(!allocation.small_allocation.has_value());
    if (allocation.committed_size == 0)
        return;
    MUST(Core::System::decommit_memory(cage_base() + allocation.offset, allocation.committed_size, Core::System::MemoryTag::GarbageCollector));
}

ErrorOr<PrimitiveStorage::Allocator::Allocation> PrimitiveStorage::Allocator::reallocate(Allocation const& old_allocation, size_t old_size, size_t new_size, size_t new_capacity, ZeroFillNewBytes zero_fill_new_bytes, bool force_large)
{
    VERIFY(new_size <= new_capacity);

    auto allocation = TRY(allocate(new_size, new_capacity, ZeroFillNewBytes::No, 0, force_large));
    auto bytes_to_copy = min(old_size, new_size);
    auto* base = cage_base();
    if (bytes_to_copy > 0)
        __builtin_memcpy(base + allocation.offset, base + old_allocation.offset, bytes_to_copy);
    if (zero_fill_new_bytes == ZeroFillNewBytes::Yes && new_size > old_size && allocation.small_allocation.has_value())
        __builtin_memset(base + allocation.offset + old_size, 0, new_size - old_size);

    return allocation;
}

void PrimitiveStorage::Allocator::deallocate(Allocation& allocation)
{
    if (auto small_allocation = allocation.small_allocation; small_allocation.has_value()) {
        auto size_class_index = small_allocation->size_class_index;
        auto slab_index = small_allocation->slab_index;
        auto& slabs = m_small_slabs[size_class_index];
        VERIFY(slab_index < slabs.size());
        auto& slab = slabs[slab_index];
        VERIFY(slab.free_slots.size() < slab.slot_count);
        auto& slabs_with_free_slots = m_small_slabs_with_free_slots[size_class_index];
        auto was_full = slab.free_slots.is_empty();
        VERIFY(slab.used_slot_count > 0);
        --slab.used_slot_count;

        // NB: Keep at most one warm slab with free slots per size class; decommit and release any other slab that
        //     becomes completely empty so transient spikes of small ArrayBuffers do not stay dirty in the cage forever.
        if (slab.used_slot_count == 0 && slabs_with_free_slots.size() > (was_full ? 0u : 1u)) {
            if (!was_full) {
                auto removed = slabs_with_free_slots.remove_first_matching([slab_index](u16 index) { return index == slab_index; });
                VERIFY(removed);
            }
            MUST(Core::System::decommit_memory(cage_base() + slab.offset, small_slab_size, Core::System::MemoryTag::GarbageCollector));
            release_cage_range(slab.offset, small_slab_size);
            slab = {};
            m_reusable_small_slab_indices[size_class_index].unchecked_append(slab_index);
            allocation = {};
            return;
        }

        if (was_full)
            slabs_with_free_slots.unchecked_append(slab_index);
        slab.free_slots.unchecked_append(small_allocation->slot_index);
        allocation = {};
        return;
    }

    if (allocation.reservation_size > 0) {
        decommit_large_storage(allocation);
        release_cage_range(allocation.offset, allocation.reservation_size);
    }
    allocation = {};
}

void PrimitiveStorage::Allocator::release_cage_range(size_t offset, size_t size)
{
    size = round_up_to_page(size);
    if (size == 0)
        return;

    if (offset <= m_next_offset && size == m_next_offset - offset) {
        m_next_offset = offset;
        reclaim_free_ranges_at_top();
        return;
    }

    free_cage_range(offset, size);
}

void PrimitiveStorage::Allocator::free_cage_range(size_t offset, size_t size)
{
    size = round_up_to_page(size);
    if (size == 0)
        return;

    size_t insert_before = 0;
    while (insert_before < m_free_ranges.size() && m_free_ranges[insert_before].offset < offset)
        ++insert_before;

    m_free_ranges.insert(insert_before, FreeRange { offset, size });

    if (insert_before > 0) {
        auto& previous = m_free_ranges[insert_before - 1];
        auto& current = m_free_ranges[insert_before];
        if (previous.offset + previous.size == current.offset) {
            previous.size += current.size;
            m_free_ranges.remove(insert_before);
            --insert_before;
        }
    }

    if (insert_before + 1 < m_free_ranges.size()) {
        auto& current = m_free_ranges[insert_before];
        auto& next = m_free_ranges[insert_before + 1];
        if (current.offset + current.size == next.offset) {
            current.size += next.size;
            m_free_ranges.remove(insert_before + 1);
        }
    }

    reclaim_free_ranges_at_top();
}

void PrimitiveStorage::Allocator::reclaim_free_ranges_at_top()
{
    while (!m_free_ranges.is_empty()) {
        auto range = m_free_ranges.last();
        if (range.offset > m_next_offset || range.size != m_next_offset - range.offset)
            return;

        m_next_offset = range.offset;
        m_free_ranges.remove(m_free_ranges.size() - 1);
    }
}

bool PrimitiveStorage::Allocator::contains(void const* address, size_t size) const
{
    auto* cage_ptr = cage_base();
    if (!cage_ptr || !address)
        return false;
    auto address_value = bit_cast<FlatPtr>(address);
    auto base = bit_cast<FlatPtr>(cage_ptr);
    if (address_value < base)
        return false;
    auto offset = address_value - base;
    auto current_cage_size = cage_size();
    return offset <= current_cage_size && size <= current_cage_size - offset;
}

bool PrimitiveStorage::Allocator::contains(Allocation const& allocation, void const* address, size_t size) const
{
    if (!address || allocation.offset == invalid_offset)
        return false;
    auto* cage_ptr = cage_base();
    auto address_value = bit_cast<FlatPtr>(address);
    auto base = bit_cast<FlatPtr>(cage_ptr);
    if (!cage_ptr || address_value < base)
        return false;
    auto offset = address_value - base;
    if (offset < allocation.offset)
        return false;
    auto allocation_offset = offset - allocation.offset;
    return allocation_offset <= allocation.reservation_size && size <= allocation.reservation_size - allocation_offset;
}

u8* PrimitiveStorage::Allocator::data(Allocation const& allocation, size_t byte_offset) const
{
    auto* cage_ptr = m_cage_base.load(AK::memory_order_acquire);
    VERIFY(cage_ptr);
    VERIFY(allocation.offset != invalid_offset);
    return cage_ptr + PrimitiveStorage::mask_offset(allocation.offset + byte_offset);
}

ErrorOr<PrimitiveStorageHandle> PrimitiveStorage::try_allocate(size_t size, ZeroFillNewBytes zero_fill_new_bytes)
{
    MutexLocker locker { m_mutex };
    auto allocation = TRY(m_allocator.allocate(size, size, zero_fill_new_bytes, 0, false));
    return install_allocation(move(allocation), size);
}

ErrorOr<PrimitiveStorageHandle> PrimitiveStorage::try_reserve(size_t size, size_t capacity, ZeroFillNewBytes zero_fill_new_bytes, size_t guard_size)
{
    MutexLocker locker { m_mutex };
    if (size > capacity)
        return Error::from_errno(ENOMEM);

    auto allocation = TRY(m_allocator.allocate(size, capacity, zero_fill_new_bytes, guard_size, true));
    return install_allocation(move(allocation), size);
}

PrimitiveStorageHandle PrimitiveStorage::install_allocation(Allocator::Allocation allocation, size_t size)
{
    auto handle = allocate_entry(primitive_storage_tag);
    auto& entry = ensure_entry_slot(handle.index);
    entry.writer_size = size;
    entry.allocation = move(allocation);
    publish_entry(entry, handle.generation, entry.allocation.offset, entry.writer_size, entry.allocation.capacity, entry.allocation.reservation_size);

    return handle;
}

PrimitiveStorage::Entry& PrimitiveStorage::ensure_entry_slot(u32 index)
{
    size_t chunk_index = index >> entries_per_chunk_shift;
    VERIFY(chunk_index < max_chunks);
    auto* chunk = m_chunks[chunk_index].load(AK::memory_order_relaxed);
    if (!chunk) {
        chunk = new EntryChunk();
        m_chunks[chunk_index].store(chunk, AK::memory_order_release);
    }
    return chunk->entries[index & (entries_per_chunk - 1)];
}

void PrimitiveStorage::publish_entry(Entry& entry, u32 generation, size_t offset, size_t size, size_t capacity, size_t reservation_size)
{
    u32 seq = entry.seq.load(AK::memory_order_relaxed);
    entry.seq.store(seq + 1, AK::memory_order_relaxed);
    AK::atomic_thread_fence(AK::memory_order_release);
    entry.generation.store(generation, AK::memory_order_relaxed);
    entry.offset.store(offset, AK::memory_order_relaxed);
    entry.size.store(size, AK::memory_order_relaxed);
    entry.capacity.store(capacity, AK::memory_order_relaxed);
    entry.reservation_size.store(reservation_size, AK::memory_order_relaxed);
    entry.seq.store(seq + 2, AK::memory_order_release);
}

bool PrimitiveStorage::read_snapshot(PrimitiveStorageHandle handle, EntrySnapshot& out) const
{
    if (!handle.is_valid())
        return false;

    size_t chunk_index = handle.index >> entries_per_chunk_shift;
    if (chunk_index >= max_chunks)
        return false;

    auto const* chunk = m_chunks[chunk_index].load(AK::memory_order_acquire);
    if (!chunk)
        return false;

    auto const& entry = chunk->entries[handle.index & (entries_per_chunk - 1)];
    for (;;) {
        u32 seq1 = entry.seq.load(AK::memory_order_acquire);
        if (seq1 & 1u)
            continue;

        u32 generation = entry.generation.load(AK::memory_order_relaxed);
        size_t offset = entry.offset.load(AK::memory_order_relaxed);
        size_t size = entry.size.load(AK::memory_order_relaxed);
        size_t capacity = entry.capacity.load(AK::memory_order_relaxed);
        size_t reservation_size = entry.reservation_size.load(AK::memory_order_relaxed);
        AK::atomic_thread_fence(AK::memory_order_acquire);
        u32 seq2 = entry.seq.load(AK::memory_order_relaxed);
        if (seq1 != seq2)
            continue;

        if (generation == 0 || generation != handle.generation)
            return false;

        out = {
            .offset = offset,
            .size = size,
            .capacity = capacity,
            .reservation_size = reservation_size,
        };
        return true;
    }
}

bool PrimitiveStorage::is_valid(PrimitiveStorageHandle handle) const
{
    EntrySnapshot snapshot;
    return read_snapshot(handle, snapshot);
}

bool PrimitiveStorage::contains(void const* address, size_t size) const
{
    return m_allocator.contains(address, size);
}

bool PrimitiveStorage::contains(PrimitiveStorageHandle handle, void const* address, size_t size) const
{
    if (!address)
        return false;
    EntrySnapshot snapshot;
    if (!read_snapshot(handle, snapshot) || snapshot.offset == invalid_offset)
        return false;
    auto* cage_ptr = m_allocator.cage_base();
    if (!cage_ptr)
        return false;
    auto address_value = bit_cast<FlatPtr>(address);
    auto base = bit_cast<FlatPtr>(cage_ptr);
    if (address_value < base)
        return false;
    auto offset = address_value - base;
    if (offset < snapshot.offset)
        return false;
    auto allocation_offset = offset - snapshot.offset;
    return allocation_offset <= snapshot.reservation_size && size <= snapshot.reservation_size - allocation_offset;
}

size_t PrimitiveStorage::offset(PrimitiveStorageHandle handle) const
{
    EntrySnapshot snapshot;
    return read_snapshot(handle, snapshot) ? snapshot.offset : invalid_offset;
}

size_t PrimitiveStorage::size(PrimitiveStorageHandle handle) const
{
    EntrySnapshot snapshot;
    return read_snapshot(handle, snapshot) ? snapshot.size : 0;
}

size_t PrimitiveStorage::capacity(PrimitiveStorageHandle handle) const
{
    EntrySnapshot snapshot;
    return read_snapshot(handle, snapshot) ? snapshot.capacity : 0;
}

PrimitiveStorage::Layout PrimitiveStorage::layout(PrimitiveStorageHandle handle) const
{
    EntrySnapshot snapshot;
    if (!read_snapshot(handle, snapshot))
        return {};
    return { .offset = snapshot.offset, .size = snapshot.size, .capacity = snapshot.capacity };
}

u8* PrimitiveStorage::data(PrimitiveStorageHandle handle)
{
    return data(handle, 0);
}

u8 const* PrimitiveStorage::data(PrimitiveStorageHandle handle) const
{
    return const_cast<PrimitiveStorage&>(*this).data(handle);
}

u8* PrimitiveStorage::data(PrimitiveStorageHandle handle, size_t byte_offset)
{
    EntrySnapshot snapshot;
    if (!read_snapshot(handle, snapshot))
        return nullptr;
    auto* cage_ptr = m_allocator.cage_base();
    VERIFY(cage_ptr);
    VERIFY(snapshot.offset != invalid_offset);
    return cage_ptr + mask_offset(snapshot.offset + byte_offset);
}

u8 const* PrimitiveStorage::data(PrimitiveStorageHandle handle, size_t byte_offset) const
{
    return const_cast<PrimitiveStorage&>(*this).data(handle, byte_offset);
}

ErrorOr<void> PrimitiveStorage::try_resize(PrimitiveStorageHandle handle, size_t new_size, ZeroFillNewBytes zero_fill_new_bytes)
{
    MutexLocker locker { m_mutex };
    auto* entry = entry_for(handle);
    if (!entry)
        return Error::from_errno(EINVAL);

    if (new_size <= entry->allocation.capacity) {
        TRY(m_allocator.resize(entry->allocation, entry->writer_size, new_size, zero_fill_new_bytes));
        entry->writer_size = new_size;
        publish_entry(*entry, handle.generation, entry->allocation.offset, entry->writer_size, entry->allocation.capacity, entry->allocation.reservation_size);
        return {};
    }

    return reallocate_entry(*entry, handle.generation, new_size, new_size, zero_fill_new_bytes, false);
}

ErrorOr<void> PrimitiveStorage::try_reserve(PrimitiveStorageHandle handle, size_t new_capacity)
{
    MutexLocker locker { m_mutex };
    auto* entry = entry_for(handle);
    if (!entry)
        return Error::from_errno(EINVAL);
    if (new_capacity <= entry->allocation.capacity)
        return {};

    return reallocate_entry(*entry, handle.generation, entry->writer_size, new_capacity, ZeroFillNewBytes::No, true);
}

ErrorOr<void> PrimitiveStorage::try_resize_and_reserve(PrimitiveStorageHandle handle, size_t new_size, size_t new_capacity, ZeroFillNewBytes zero_fill_new_bytes)
{
    MutexLocker locker { m_mutex };
    if (new_size > new_capacity)
        return Error::from_errno(ENOMEM);

    auto* entry = entry_for(handle);
    if (!entry)
        return Error::from_errno(EINVAL);

    if (new_capacity <= entry->allocation.capacity) {
        TRY(m_allocator.resize(entry->allocation, entry->writer_size, new_size, zero_fill_new_bytes));
        entry->writer_size = new_size;
        publish_entry(*entry, handle.generation, entry->allocation.offset, entry->writer_size, entry->allocation.capacity, entry->allocation.reservation_size);
        return {};
    }

    return reallocate_entry(*entry, handle.generation, new_size, new_capacity, zero_fill_new_bytes, true);
}

ErrorOr<void> PrimitiveStorage::reallocate_entry(Entry& entry, u32 generation, size_t new_size, size_t new_capacity, ZeroFillNewBytes zero_fill_new_bytes, bool force_large)
{
    VERIFY(new_size <= new_capacity);
    auto allocation = TRY(m_allocator.reallocate(entry.allocation, entry.writer_size, new_size, new_capacity, zero_fill_new_bytes, force_large));
    auto old_allocation = move(entry.allocation);
    entry.allocation = move(allocation);
    entry.writer_size = new_size;
    publish_entry(entry, generation, entry.allocation.offset, entry.writer_size, entry.allocation.capacity, entry.allocation.reservation_size);
    m_allocator.deallocate(old_allocation);
    return {};
}

void PrimitiveStorage::free(PrimitiveStorageHandle handle)
{
    MutexLocker locker { m_mutex };
    auto* entry = entry_for(handle);
    if (!entry)
        return;

    publish_entry(*entry, 0, invalid_offset, 0, 0, 0);
    m_allocator.deallocate(entry->allocation);
    entry->writer_size = 0;
    free_entry(handle, primitive_storage_tag);
}

PrimitiveStorage::Entry* PrimitiveStorage::entry_for(PrimitiveStorageHandle handle)
{
    if (!ExternalEntityTable::is_valid(handle, primitive_storage_tag))
        return nullptr;
    size_t chunk_index = handle.index >> entries_per_chunk_shift;
    VERIFY(chunk_index < max_chunks);
    auto* chunk = m_chunks[chunk_index].load(AK::memory_order_relaxed);
    VERIFY(chunk);
    return &chunk->entries[handle.index & (entries_per_chunk - 1)];
}

}
