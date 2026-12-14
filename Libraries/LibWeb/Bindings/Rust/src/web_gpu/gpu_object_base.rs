/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

use crate::bindings::conversions::UsvString;

/// https://www.w3.org/TR/webgpu/#dictdef-gpuobjectdescriptorbase
#[derive(Clone)]
pub(crate) struct GPUObjectDescriptorBase {
    pub(crate) label: UsvString,
}

impl Default for GPUObjectDescriptorBase {
    fn default() -> Self {
        Self {
            label: UsvString::from_ascii(b""),
        }
    }
}
