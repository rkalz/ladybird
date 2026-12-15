/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUSampler, https://www.w3.org/TR/webgpu/#gpusampler

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{AddressMode, CompareFunction, FilterMode, ResourceKind, SamplerId};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard};
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUAddressMode {
    ClampToEdge,
    Repeat,
    MirrorRepeat,
}

impl From<GPUAddressMode> for AddressMode {
    fn from(m: GPUAddressMode) -> Self {
        match m {
            GPUAddressMode::ClampToEdge => Self::ClampToEdge,
            GPUAddressMode::Repeat => Self::Repeat,
            GPUAddressMode::MirrorRepeat => Self::MirrorRepeat,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUFilterMode {
    Nearest,
    Linear,
}

impl From<GPUFilterMode> for FilterMode {
    fn from(m: GPUFilterMode) -> Self {
        match m {
            GPUFilterMode::Nearest => Self::Nearest,
            GPUFilterMode::Linear => Self::Linear,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUMipmapFilterMode {
    Nearest,
    Linear,
}

impl From<GPUMipmapFilterMode> for FilterMode {
    fn from(m: GPUMipmapFilterMode) -> Self {
        match m {
            GPUMipmapFilterMode::Nearest => Self::Nearest,
            GPUMipmapFilterMode::Linear => Self::Linear,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUCompareFunction {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl From<GPUCompareFunction> for CompareFunction {
    fn from(c: GPUCompareFunction) -> Self {
        match c {
            GPUCompareFunction::Never => Self::Never,
            GPUCompareFunction::Less => Self::Less,
            GPUCompareFunction::Equal => Self::Equal,
            GPUCompareFunction::LessEqual => Self::LessEqual,
            GPUCompareFunction::Greater => Self::Greater,
            GPUCompareFunction::NotEqual => Self::NotEqual,
            GPUCompareFunction::GreaterEqual => Self::GreaterEqual,
            GPUCompareFunction::Always => Self::Always,
        }
    }
}

pub(crate) struct GPUSamplerDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) address_mode_u: GPUAddressMode,
    pub(crate) address_mode_v: GPUAddressMode,
    pub(crate) address_mode_w: GPUAddressMode,
    pub(crate) mag_filter: GPUFilterMode,
    pub(crate) min_filter: GPUFilterMode,
    pub(crate) mipmap_filter: GPUMipmapFilterMode,
    pub(crate) lod_min_clamp: f32,
    pub(crate) lod_max_clamp: f32,
    pub(crate) compare: Option<GPUCompareFunction>,
    pub(crate) max_anisotropy: u16,
}

#[derive(Trace)]
pub(crate) struct GPUSampler {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    sampler_id: SamplerId,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUSampler {}

impl GPUSampler {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        sampler_id: SamplerId,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if sampler_id.is_valid() { sampler_id.0 } else { 0 };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            sampler_id,
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::Sampler, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> SamplerId {
        self.sampler_id
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }
}
