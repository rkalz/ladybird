/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUBindGroupLayout, https://www.w3.org/TR/webgpu/#gpubindgrouplayout

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{BindGroupLayoutEntryDesc, BindGroupLayoutId, BindingLayoutKindDesc, BufferBindingKind};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::LabelSlot;
use crate::web_gpu::gpu::GPUTextureFormat;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUBufferBindingType {
    Uniform,
    Storage,
    ReadOnlyStorage,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUSamplerBindingType {
    Filtering,
    NonFiltering,
    Comparison,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUTextureSampleType {
    Float,
    UnfilterableFloat,
    Depth,
    Sint,
    Uint,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUTextureViewDimension {
    _1d,
    _2d,
    _2dArray,
    Cube,
    CubeArray,
    _3d,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUStorageTextureAccess {
    WriteOnly,
    ReadOnly,
    ReadWrite,
}

pub(crate) struct GPUBufferBindingLayout {
    pub(crate) has_dynamic_offset: bool,
    pub(crate) min_binding_size: u64,
    pub(crate) r#type: GPUBufferBindingType,
}

pub(crate) struct GPUSamplerBindingLayout {
    pub(crate) r#type: GPUSamplerBindingType,
}

pub(crate) struct GPUTextureBindingLayout {
    pub(crate) multisampled: bool,
    pub(crate) sample_type: GPUTextureSampleType,
    pub(crate) view_dimension: GPUTextureViewDimension,
}

pub(crate) struct GPUStorageTextureBindingLayout {
    pub(crate) access: GPUStorageTextureAccess,
    pub(crate) format: GPUTextureFormat,
    pub(crate) view_dimension: GPUTextureViewDimension,
}

pub(crate) struct GPUBindGroupLayoutEntry {
    pub(crate) binding: u32,
    pub(crate) buffer: Option<GPUBufferBindingLayout>,
    pub(crate) sampler: Option<GPUSamplerBindingLayout>,
    pub(crate) storage_texture: Option<GPUStorageTextureBindingLayout>,
    pub(crate) texture: Option<GPUTextureBindingLayout>,
    pub(crate) visibility: u32,
}

pub(crate) struct GPUBindGroupLayoutDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) entries: Vec<GPUBindGroupLayoutEntry>,
}

fn view_dim_code(dim: GPUTextureViewDimension) -> u8 {
    match dim {
        GPUTextureViewDimension::_1d => 0,
        GPUTextureViewDimension::_2d => 1,
        GPUTextureViewDimension::_2dArray => 2,
        GPUTextureViewDimension::Cube => 3,
        GPUTextureViewDimension::CubeArray => 4,
        GPUTextureViewDimension::_3d => 5,
    }
}

fn texture_format_name(fmt: GPUTextureFormat) -> &'static str {
    match fmt {
        GPUTextureFormat::R8unorm => "r8unorm",
        GPUTextureFormat::R8snorm => "r8snorm",
        GPUTextureFormat::R8uint => "r8uint",
        GPUTextureFormat::R8sint => "r8sint",
        GPUTextureFormat::R16uint => "r16uint",
        GPUTextureFormat::R16sint => "r16sint",
        GPUTextureFormat::R16float => "r16float",
        GPUTextureFormat::Rg8unorm => "rg8unorm",
        GPUTextureFormat::Rg8snorm => "rg8snorm",
        GPUTextureFormat::Rg8uint => "rg8uint",
        GPUTextureFormat::Rg8sint => "rg8sint",
        GPUTextureFormat::R32uint => "r32uint",
        GPUTextureFormat::R32sint => "r32sint",
        GPUTextureFormat::R32float => "r32float",
        GPUTextureFormat::Rg16uint => "rg16uint",
        GPUTextureFormat::Rg16sint => "rg16sint",
        GPUTextureFormat::Rg16float => "rg16float",
        GPUTextureFormat::Rgba8unorm => "rgba8unorm",
        GPUTextureFormat::Rgba8unormSrgb => "rgba8unorm-srgb",
        GPUTextureFormat::Rgba8snorm => "rgba8snorm",
        GPUTextureFormat::Rgba8uint => "rgba8uint",
        GPUTextureFormat::Rgba8sint => "rgba8sint",
        GPUTextureFormat::Bgra8unorm => "bgra8unorm",
        GPUTextureFormat::Bgra8unormSrgb => "bgra8unorm-srgb",
        GPUTextureFormat::Rgb9e5ufloat => "rgb9e5ufloat",
        GPUTextureFormat::Rgb10a2uint => "rgb10a2uint",
        GPUTextureFormat::Rgb10a2unorm => "rgb10a2unorm",
        GPUTextureFormat::Rg11b10ufloat => "rg11b10ufloat",
        GPUTextureFormat::Rg32uint => "rg32uint",
        GPUTextureFormat::Rg32sint => "rg32sint",
        GPUTextureFormat::Rg32float => "rg32float",
        GPUTextureFormat::Rgba16uint => "rgba16uint",
        GPUTextureFormat::Rgba16sint => "rgba16sint",
        GPUTextureFormat::Rgba16float => "rgba16float",
        GPUTextureFormat::Rgba32uint => "rgba32uint",
        GPUTextureFormat::Rgba32sint => "rgba32sint",
        GPUTextureFormat::Rgba32float => "rgba32float",
        GPUTextureFormat::Stencil8 => "stencil8",
        GPUTextureFormat::Depth16unorm => "depth16unorm",
        GPUTextureFormat::Depth24plus => "depth24plus",
        GPUTextureFormat::Depth24plusStencil8 => "depth24plus-stencil8",
        GPUTextureFormat::Depth32float => "depth32float",
        GPUTextureFormat::Depth32floatStencil8 => "depth32float-stencil8",
    }
}

pub(crate) fn convert_layout_entries(
    entries: &[GPUBindGroupLayoutEntry],
) -> Result<Vec<BindGroupLayoutEntryDesc>, String> {
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let present_count = usize::from(entry.buffer.is_some())
            + usize::from(entry.sampler.is_some())
            + usize::from(entry.texture.is_some())
            + usize::from(entry.storage_texture.is_some());
        if present_count != 1 {
            return Err(format!(
                "GPUBindGroupLayoutEntry (binding={}) must specify exactly one of buffer, sampler, texture, or storageTexture (got {present_count})",
                entry.binding
            ));
        }

        let kind = if let Some(buf) = &entry.buffer {
            BindingLayoutKindDesc::Buffer {
                ty: match buf.r#type {
                    GPUBufferBindingType::Uniform => BufferBindingKind::Uniform,
                    GPUBufferBindingType::Storage => BufferBindingKind::Storage,
                    GPUBufferBindingType::ReadOnlyStorage => BufferBindingKind::ReadOnlyStorage,
                },
                has_dynamic_offset: buf.has_dynamic_offset,
                min_binding_size: buf.min_binding_size,
            }
        } else if let Some(samp) = &entry.sampler {
            BindingLayoutKindDesc::Sampler {
                ty: match samp.r#type {
                    GPUSamplerBindingType::Filtering => 0,
                    GPUSamplerBindingType::NonFiltering => 1,
                    GPUSamplerBindingType::Comparison => 2,
                },
            }
        } else if let Some(tex) = &entry.texture {
            BindingLayoutKindDesc::Texture {
                sample_type: match tex.sample_type {
                    GPUTextureSampleType::Float => 0,
                    GPUTextureSampleType::UnfilterableFloat => 1,
                    GPUTextureSampleType::Depth => 2,
                    GPUTextureSampleType::Sint => 3,
                    GPUTextureSampleType::Uint => 4,
                },
                view_dimension: view_dim_code(tex.view_dimension),
                multisampled: tex.multisampled,
            }
        } else if let Some(st) = &entry.storage_texture {
            BindingLayoutKindDesc::StorageTexture {
                access: match st.access {
                    GPUStorageTextureAccess::WriteOnly => 0,
                    GPUStorageTextureAccess::ReadOnly => 1,
                    GPUStorageTextureAccess::ReadWrite => 2,
                },
                format: texture_format_name(st.format).to_owned(),
                view_dimension: view_dim_code(st.view_dimension),
            }
        } else {
            unreachable!()
        };

        out.push(BindGroupLayoutEntryDesc {
            binding: entry.binding,
            visibility: entry.visibility,
            kind,
        });
    }
    Ok(out)
}

#[derive(Trace)]
pub(crate) struct GPUBindGroupLayout {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    layout_id: BindGroupLayoutId,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPUBindGroupLayout {}

impl GPUBindGroupLayout {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        layout_id: BindGroupLayoutId,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        allocate(vm, |_| Self {
            device,
            layout_id,
            invalid,
            label: LabelSlot::new(label),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> BindGroupLayoutId {
        self.layout_id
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
