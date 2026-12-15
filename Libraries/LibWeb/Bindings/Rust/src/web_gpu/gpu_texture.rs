/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUTexture, https://www.w3.org/TR/webgpu/#gputexture

use core::cell::Cell;

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{
    Extent3D, Origin3D, ResourceKind, TextureDesc, TextureDimension as WireTextureDimension,
    TextureFormat as WireTextureFormat, TextureId, TextureViewDesc, TextureViewDimension as WireTextureViewDimension,
};

use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::bindings::{Exception, WebIdlResult};
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard};
use crate::web_gpu::gpu::GPUTextureFormat;
use crate::web_gpu::gpu_bind_group_layout::GPUTextureViewDimension;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;
use crate::web_gpu::gpu_texture_view::{GPUTextureView, GPUTextureViewDescriptor};

pub(crate) struct GPUExtent3DDict {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth_or_array_layers: u32,
}

pub(crate) enum GPUExtent3D {
    Sequence(Vec<u32>),
    GPUExtent3DDict(GPUExtent3DDict),
}

pub(crate) fn convert_extent_3d(extent: &GPUExtent3D) -> WebIdlResult<Extent3D> {
    match extent {
        GPUExtent3D::GPUExtent3DDict(d) => Ok(Extent3D {
            width: d.width,
            height: d.height,
            depth_or_array_layers: d.depth_or_array_layers,
        }),
        GPUExtent3D::Sequence(vals) => {
            if vals.is_empty() || vals.len() > 3 {
                return Err(Exception::TypeError(Utf16String::from_utf8(
                    "GPUExtent3D sequence must have 1 to 3 elements",
                )));
            }
            Ok(Extent3D {
                width: vals[0],
                height: vals.get(1).copied().unwrap_or(1),
                depth_or_array_layers: vals.get(2).copied().unwrap_or(1),
            })
        }
    }
}

pub(crate) struct GPUOrigin3DDict {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) z: u32,
}

pub(crate) enum GPUOrigin3D {
    Sequence(Vec<u32>),
    GPUOrigin3DDict(GPUOrigin3DDict),
}

pub(crate) fn convert_origin_3d(origin: &GPUOrigin3D) -> WebIdlResult<Origin3D> {
    match origin {
        GPUOrigin3D::GPUOrigin3DDict(d) => Ok(Origin3D { x: d.x, y: d.y, z: d.z }),
        GPUOrigin3D::Sequence(vals) => {
            if vals.len() > 3 {
                return Err(Exception::TypeError(Utf16String::from_utf8(
                    "GPUOrigin3D sequence must have 0 to 3 elements",
                )));
            }
            Ok(Origin3D {
                x: vals.first().copied().unwrap_or(0),
                y: vals.get(1).copied().unwrap_or(0),
                z: vals.get(2).copied().unwrap_or(0),
            })
        }
    }
}

pub(crate) struct GPUOrigin2DDict {
    pub(crate) x: u32,
    pub(crate) y: u32,
}

pub(crate) enum GPUOrigin2D {
    Sequence(Vec<u32>),
    GPUOrigin2DDict(GPUOrigin2DDict),
}

pub(crate) fn convert_origin_2d(origin: &GPUOrigin2D) -> WebIdlResult<(u32, u32)> {
    match origin {
        GPUOrigin2D::GPUOrigin2DDict(d) => Ok((d.x, d.y)),
        GPUOrigin2D::Sequence(vals) => {
            if vals.len() > 2 {
                return Err(Exception::TypeError(Utf16String::from_utf8(
                    "GPUOrigin2D sequence must have 0 to 2 elements",
                )));
            }
            Ok((vals.first().copied().unwrap_or(0), vals.get(1).copied().unwrap_or(0)))
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUTextureDimension {
    _1d,
    _2d,
    _3d,
}

impl From<GPUTextureDimension> for WireTextureDimension {
    fn from(d: GPUTextureDimension) -> Self {
        match d {
            GPUTextureDimension::_1d => Self::D1,
            GPUTextureDimension::_2d => Self::D2,
            GPUTextureDimension::_3d => Self::D3,
        }
    }
}

pub(crate) struct GPUTextureDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) size: GPUExtent3D,
    pub(crate) mip_level_count: u32,
    pub(crate) sample_count: u32,
    pub(crate) dimension: GPUTextureDimension,
    pub(crate) format: GPUTextureFormat,
    pub(crate) usage: u32,
    pub(crate) view_formats: Vec<GPUTextureFormat>,
    pub(crate) texture_binding_view_dimension: Option<GPUTextureViewDimension>,
}

#[derive(Trace)]
pub(crate) struct GPUTexture {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    texture_id: Cell<TextureId>,
    #[gc(untraced)]
    width: u32,
    #[gc(untraced)]
    height: u32,
    #[gc(untraced)]
    depth_or_array_layers: u32,
    #[gc(untraced)]
    mip_level_count: u32,
    #[gc(untraced)]
    sample_count: u32,
    #[gc(untraced)]
    dimension: GPUTextureDimension,
    #[gc(untraced)]
    format: GPUTextureFormat,
    #[gc(untraced)]
    usage: u32,
    #[gc(untraced)]
    texture_binding_view_dimension: Option<GPUTextureViewDimension>,
    #[gc(untraced)]
    destroyed: Cell<bool>,
    #[gc(untraced)]
    invalid: Cell<bool>,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUTexture {}

impl GPUTexture {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        texture_id: TextureId,
        desc: &TextureDesc,
        format: GPUTextureFormat,
        dimension: GPUTextureDimension,
        texture_binding_view_dimension: Option<GPUTextureViewDimension>,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if texture_id.is_valid() { texture_id.0 } else { 0 };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            texture_id: Cell::new(texture_id),
            width: desc.size.width,
            height: desc.size.height,
            depth_or_array_layers: desc.size.depth_or_array_layers,
            mip_level_count: desc.mip_level_count,
            sample_count: desc.sample_count,
            dimension,
            format,
            usage: desc.usage,
            texture_binding_view_dimension,
            destroyed: Cell::new(false),
            invalid: Cell::new(invalid),
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::Texture, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> TextureId {
        self.texture_id.get()
    }

    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.get()
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid.get()
    }

    pub(crate) fn wire_format(&self) -> WireTextureFormat {
        self.format.into()
    }

    pub(crate) fn usage_flags(&self) -> u32 {
        self.usage
    }

    pub(crate) fn expire_canvas_texture(&self) {
        if !self.destroyed.replace(true) {
            let tid = self.texture_id.get();
            if tid.is_valid()
                && let Some(client) = self.device.live_client()
            {
                client.destroy_texture(tid);
            }
        }
    }

    pub(crate) fn create_default_view(this: &Ref<Self>, vm: &Vm) -> Ref<GPUTextureView> {
        let view_id = if let Some(client) = this.device.live_client()
            && this.texture_id.get().is_valid()
            && !this.invalid.get()
        {
            client.create_texture_view(
                this.texture_id.get(),
                &TextureViewDesc {
                    label: String::new(),
                    format: None,
                    dimension: None,
                    usage: 0,
                    aspect: libwebgpu_wire::TextureAspect::All,
                    base_mip_level: 0,
                    mip_level_count: None,
                    base_array_layer: 0,
                    array_layer_count: None,
                    swizzle: libwebgpu_wire::IDENTITY_SWIZZLE,
                },
            )
        } else {
            libwebgpu_wire::TextureViewId::INVALID
        };
        GPUTextureView::create(
            vm,
            this.device,
            *this,
            view_id,
            this.invalid.get(),
            &UsvString::from_ascii(b""),
        )
    }

    pub(crate) fn create_view(
        this: &Ref<Self>,
        cx: &BrandedCallContext<'_>,
        descriptor: GPUTextureViewDescriptor,
    ) -> WebIdlResult<Ref<GPUTextureView>> {
        let vm = cx.vm();
        let swizzle_utf8 = UsvString::from_utf16_string(&descriptor.swizzle).to_utf8();
        let swizzle_bytes = swizzle_utf8.as_bytes();
        if swizzle_bytes.len() != 4
            || !swizzle_bytes
                .iter()
                .all(|b| matches!(b, b'r' | b'g' | b'b' | b'a' | b'0' | b'1'))
        {
            return Err(Exception::TypeError(Utf16String::from_utf8(
                "Invalid GPUTextureComponentSwizzle: must be 4 characters from [rgba01]",
            )));
        }
        let swizzle = [
            swizzle_bytes[0],
            swizzle_bytes[1],
            swizzle_bytes[2],
            swizzle_bytes[3],
        ];
        let label_str = descriptor.parent.label.to_utf8();
        let view_desc = TextureViewDesc {
            label: label_str,
            format: descriptor.format.map(WireTextureFormat::from),
            dimension: descriptor.dimension.map(WireTextureViewDimension::from),
            usage: descriptor.usage,
            aspect: descriptor.aspect.into(),
            base_mip_level: descriptor.base_mip_level,
            mip_level_count: descriptor.mip_level_count,
            base_array_layer: descriptor.base_array_layer,
            array_layer_count: descriptor.array_layer_count,
            swizzle,
        };
        let invalid = this.invalid.get();
        let view_id = if let Some(client) = this.device.live_client()
            && this.texture_id.get().is_valid()
        {
            client.create_texture_view(this.texture_id.get(), &view_desc)
        } else {
            libwebgpu_wire::TextureViewId::INVALID
        };
        Ok(GPUTextureView::create(
            vm,
            this.device,
            *this,
            view_id,
            invalid,
            &descriptor.parent.label,
        ))
    }

    pub(crate) fn destroy(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        self.expire_canvas_texture();
        Ok(())
    }

    pub(crate) fn width(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.width)
    }

    pub(crate) fn height(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.height)
    }

    pub(crate) fn depth_or_array_layers(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.depth_or_array_layers)
    }

    pub(crate) fn mip_level_count(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.mip_level_count)
    }

    pub(crate) fn sample_count(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.sample_count)
    }

    pub(crate) fn dimension(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<GPUTextureDimension> {
        Ok(self.dimension)
    }

    pub(crate) fn format(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<GPUTextureFormat> {
        Ok(self.format)
    }

    pub(crate) fn usage(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.usage)
    }

    pub(crate) fn texture_binding_view_dimension(
        &self,
        _: &BrandedCallContext<'_>,
    ) -> WebIdlResult<Option<GPUTextureViewDimension>> {
        Ok(self.texture_binding_view_dimension)
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }
}
