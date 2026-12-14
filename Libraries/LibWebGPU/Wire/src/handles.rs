/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Opaque 64-bit identifiers for WebGPU objects across process and language boundaries.
//! Raw `wgpu` types never cross out of `libwebgpu_rust`.

macro_rules! define_handle {
    ($name:ident) => {
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u64);

        impl $name {
            pub const INVALID: Self = Self(0);

            pub const fn is_valid(self) -> bool {
                self.0 != 0
            }
        }
    };
}

define_handle!(ClientId);
define_handle!(AdapterId);
define_handle!(DeviceId);
define_handle!(QueueId);
define_handle!(BufferId);
define_handle!(TextureId);
define_handle!(TextureViewId);
define_handle!(SamplerId);
define_handle!(ShaderModuleId);
define_handle!(BindGroupLayoutId);
define_handle!(PipelineLayoutId);
define_handle!(BindGroupId);
define_handle!(ComputePipelineId);
define_handle!(RenderPipelineId);
define_handle!(RenderBundleId);
define_handle!(CommandBufferId);
define_handle!(QuerySetId);
define_handle!(SlabId);
define_handle!(SharedSurfaceId);
