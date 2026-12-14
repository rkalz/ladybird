/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUSupportedFeatures, https://www.w3.org/TR/webgpu/#gpusupportedfeatures

use libjs_rust::api::{Gc, PrimitiveString, Set, Trace, Value, Vm};
use libwebgpu_wire::features;

use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::setlike::{Setlike, WorldEntries};
use crate::bindings::world::BrandedCallContext;

#[derive(Trace)]
pub(crate) struct GPUSupportedFeatures {
    #[gc(untraced)]
    mask: u32,
    set_entries: WorldEntries<Set>,
}

impl Wrappable for GPUSupportedFeatures {}

impl GPUSupportedFeatures {
    pub(crate) fn create(vm: &Vm, mask: u32) -> Ref<Self> {
        allocate(vm, |_| Self {
            mask,
            set_entries: WorldEntries::default(),
        })
    }

    pub(crate) fn mask(&self) -> u32 {
        self.mask
    }
}

impl Setlike for GPUSupportedFeatures {
    fn set_entries(&self, cx: &BrandedCallContext<'_>) -> Gc<Set> {
        self.set_entries.get_or_create(cx, || {
            let set = Set::create(cx.vm(), cx.realm());
            for name in features::names_from_mask(self.mask) {
                let val = Value::from_string(PrimitiveString::create_from_utf8(cx.vm(), name));
                set.set_add(cx.vm(), val);
            }
            set
        })
    }

    fn set_entries_size(&self) -> usize {
        features::names_from_mask(self.mask).len()
    }

    fn set_entries_contain(&self, value: Value) -> bool {
        let binding = value.as_string();
        let s = binding.utf16_string_in_place();
        features::names_from_mask(self.mask).into_iter().any(|name| s == name)
    }
}
