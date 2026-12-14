/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! WGSLLanguageFeatures, https://www.w3.org/TR/webgpu/#wgsllanguagefeatures

use libjs_rust::api::{Gc, PrimitiveString, Set, Trace, Value, Vm};

use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::setlike::{Setlike, WorldEntries};
use crate::bindings::world::BrandedCallContext;

const WGSL_LANGUAGE_FEATURES: [&str; 4] = [
    "readonly_and_readwrite_storage_textures",
    "packed_4x8_integer_dot_product",
    "unrestricted_pointer_parameters",
    "pointer_composite_access",
];

#[derive(Trace)]
pub(crate) struct WGSLLanguageFeatures {
    set_entries: WorldEntries<Set>,
}

impl Wrappable for WGSLLanguageFeatures {}

impl WGSLLanguageFeatures {
    pub(crate) fn create(vm: &Vm) -> Ref<Self> {
        allocate(vm, |_| Self {
            set_entries: WorldEntries::default(),
        })
    }
}

impl Setlike for WGSLLanguageFeatures {
    fn set_entries(&self, cx: &BrandedCallContext<'_>) -> Gc<Set> {
        self.set_entries.get_or_create(cx, || {
            let set = Set::create(cx.vm(), cx.realm());
            for name in WGSL_LANGUAGE_FEATURES {
                let s = Value::from_string(PrimitiveString::create_from_utf8(cx.vm(), name));
                set.set_add(cx.vm(), s);
            }
            set
        })
    }

    fn set_entries_size(&self) -> usize {
        WGSL_LANGUAGE_FEATURES.len()
    }

    fn set_entries_contain(&self, value: Value) -> bool {
        let binding = value.as_string();
        let s = binding.utf16_string_in_place();
        WGSL_LANGUAGE_FEATURES.iter().any(|&name| s == name)
    }
}
