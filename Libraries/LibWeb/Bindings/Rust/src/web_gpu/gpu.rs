/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPU, https://www.w3.org/TR/webgpu/#gpu-interface

use core::cell::OnceCell;

use ak::Utf16String;
use libjs_rust::api::{Trace, Vm};
use libwebgpu_client::WebGpuClient;
use libwebgpu_wire::PowerPreference;

use crate::bindings::WebIdlResult;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::{self, BrandedCallContext, StoredPromise};
use crate::web_gpu::RootedPromise;
use crate::web_gpu::gpu_adapter::GPUAdapter;
use crate::web_gpu::wgsl_language_features::WGSLLanguageFeatures;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUPowerPreference {
    LowPower,
    HighPerformance,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUTextureFormat {
    R8unorm,
    R8snorm,
    R8uint,
    R8sint,
    R16unorm,
    R16snorm,
    R16uint,
    R16sint,
    R16float,
    Rg8unorm,
    Rg8snorm,
    Rg8uint,
    Rg8sint,
    R32uint,
    R32sint,
    R32float,
    Rg16unorm,
    Rg16snorm,
    Rg16uint,
    Rg16sint,
    Rg16float,
    Rgba8unorm,
    Rgba8unormSrgb,
    Rgba8snorm,
    Rgba8uint,
    Rgba8sint,
    Bgra8unorm,
    Bgra8unormSrgb,
    Rgb9e5ufloat,
    Rgb10a2uint,
    Rgb10a2unorm,
    Rg11b10ufloat,
    Rg32uint,
    Rg32sint,
    Rg32float,
    Rgba16unorm,
    Rgba16snorm,
    Rgba16uint,
    Rgba16sint,
    Rgba16float,
    Rgba32uint,
    Rgba32sint,
    Rgba32float,
    Stencil8,
    Depth16unorm,
    Depth24plus,
    Depth24plusStencil8,
    Depth32float,
    Depth32floatStencil8,
    Bc1RgbaUnorm,
    Bc1RgbaUnormSrgb,
    Bc2RgbaUnorm,
    Bc2RgbaUnormSrgb,
    Bc3RgbaUnorm,
    Bc3RgbaUnormSrgb,
    Bc4RUnorm,
    Bc4RSnorm,
    Bc5RgUnorm,
    Bc5RgSnorm,
    Bc6hRgbUfloat,
    Bc6hRgbFloat,
    Bc7RgbaUnorm,
    Bc7RgbaUnormSrgb,
    Etc2Rgb8unorm,
    Etc2Rgb8unormSrgb,
    Etc2Rgb8a1unorm,
    Etc2Rgb8a1unormSrgb,
    Etc2Rgba8unorm,
    Etc2Rgba8unormSrgb,
    EacR11unorm,
    EacR11snorm,
    EacRg11unorm,
    EacRg11snorm,
    Astc4x4Unorm,
    Astc4x4UnormSrgb,
    Astc5x4Unorm,
    Astc5x4UnormSrgb,
    Astc5x5Unorm,
    Astc5x5UnormSrgb,
    Astc6x5Unorm,
    Astc6x5UnormSrgb,
    Astc6x6Unorm,
    Astc6x6UnormSrgb,
    Astc8x5Unorm,
    Astc8x5UnormSrgb,
    Astc8x6Unorm,
    Astc8x6UnormSrgb,
    Astc8x8Unorm,
    Astc8x8UnormSrgb,
    Astc10x5Unorm,
    Astc10x5UnormSrgb,
    Astc10x6Unorm,
    Astc10x6UnormSrgb,
    Astc10x8Unorm,
    Astc10x8UnormSrgb,
    Astc10x10Unorm,
    Astc10x10UnormSrgb,
    Astc12x10Unorm,
    Astc12x10UnormSrgb,
    Astc12x12Unorm,
    Astc12x12UnormSrgb,
}

impl From<GPUTextureFormat> for libwebgpu_wire::TextureFormat {
    fn from(f: GPUTextureFormat) -> Self {
        match f {
            GPUTextureFormat::R8unorm => Self::R8Unorm,
            GPUTextureFormat::R8snorm => Self::R8Snorm,
            GPUTextureFormat::R8uint => Self::R8Uint,
            GPUTextureFormat::R8sint => Self::R8Sint,
            GPUTextureFormat::R16unorm => Self::R16Unorm,
            GPUTextureFormat::R16snorm => Self::R16Snorm,
            GPUTextureFormat::R16uint => Self::R16Uint,
            GPUTextureFormat::R16sint => Self::R16Sint,
            GPUTextureFormat::R16float => Self::R16Float,
            GPUTextureFormat::Rg8unorm => Self::Rg8Unorm,
            GPUTextureFormat::Rg8snorm => Self::Rg8Snorm,
            GPUTextureFormat::Rg8uint => Self::Rg8Uint,
            GPUTextureFormat::Rg8sint => Self::Rg8Sint,
            GPUTextureFormat::R32uint => Self::R32Uint,
            GPUTextureFormat::R32sint => Self::R32Sint,
            GPUTextureFormat::R32float => Self::R32Float,
            GPUTextureFormat::Rg16unorm => Self::Rg16Unorm,
            GPUTextureFormat::Rg16snorm => Self::Rg16Snorm,
            GPUTextureFormat::Rg16uint => Self::Rg16Uint,
            GPUTextureFormat::Rg16sint => Self::Rg16Sint,
            GPUTextureFormat::Rg16float => Self::Rg16Float,
            GPUTextureFormat::Rgba8unorm => Self::Rgba8Unorm,
            GPUTextureFormat::Rgba8unormSrgb => Self::Rgba8UnormSrgb,
            GPUTextureFormat::Rgba8snorm => Self::Rgba8Snorm,
            GPUTextureFormat::Rgba8uint => Self::Rgba8Uint,
            GPUTextureFormat::Rgba8sint => Self::Rgba8Sint,
            GPUTextureFormat::Bgra8unorm => Self::Bgra8Unorm,
            GPUTextureFormat::Bgra8unormSrgb => Self::Bgra8UnormSrgb,
            GPUTextureFormat::Rgb9e5ufloat => Self::Rgb9e5Ufloat,
            GPUTextureFormat::Rgb10a2uint => Self::Rgb10a2Uint,
            GPUTextureFormat::Rgb10a2unorm => Self::Rgb10a2Unorm,
            GPUTextureFormat::Rg11b10ufloat => Self::Rg11b10Ufloat,
            GPUTextureFormat::Rg32uint => Self::Rg32Uint,
            GPUTextureFormat::Rg32sint => Self::Rg32Sint,
            GPUTextureFormat::Rg32float => Self::Rg32Float,
            GPUTextureFormat::Rgba16unorm => Self::Rgba16Unorm,
            GPUTextureFormat::Rgba16snorm => Self::Rgba16Snorm,
            GPUTextureFormat::Rgba16uint => Self::Rgba16Uint,
            GPUTextureFormat::Rgba16sint => Self::Rgba16Sint,
            GPUTextureFormat::Rgba16float => Self::Rgba16Float,
            GPUTextureFormat::Rgba32uint => Self::Rgba32Uint,
            GPUTextureFormat::Rgba32sint => Self::Rgba32Sint,
            GPUTextureFormat::Rgba32float => Self::Rgba32Float,
            GPUTextureFormat::Stencil8 => Self::Stencil8,
            GPUTextureFormat::Depth16unorm => Self::Depth16Unorm,
            GPUTextureFormat::Depth24plus => Self::Depth24Plus,
            GPUTextureFormat::Depth24plusStencil8 => Self::Depth24PlusStencil8,
            GPUTextureFormat::Depth32float => Self::Depth32Float,
            GPUTextureFormat::Depth32floatStencil8 => Self::Depth32FloatStencil8,
            GPUTextureFormat::Bc1RgbaUnorm => Self::Bc1RgbaUnorm,
            GPUTextureFormat::Bc1RgbaUnormSrgb => Self::Bc1RgbaUnormSrgb,
            GPUTextureFormat::Bc2RgbaUnorm => Self::Bc2RgbaUnorm,
            GPUTextureFormat::Bc2RgbaUnormSrgb => Self::Bc2RgbaUnormSrgb,
            GPUTextureFormat::Bc3RgbaUnorm => Self::Bc3RgbaUnorm,
            GPUTextureFormat::Bc3RgbaUnormSrgb => Self::Bc3RgbaUnormSrgb,
            GPUTextureFormat::Bc4RUnorm => Self::Bc4RUnorm,
            GPUTextureFormat::Bc4RSnorm => Self::Bc4RSnorm,
            GPUTextureFormat::Bc5RgUnorm => Self::Bc5RgUnorm,
            GPUTextureFormat::Bc5RgSnorm => Self::Bc5RgSnorm,
            GPUTextureFormat::Bc6hRgbUfloat => Self::Bc6hRgbUfloat,
            GPUTextureFormat::Bc6hRgbFloat => Self::Bc6hRgbFloat,
            GPUTextureFormat::Bc7RgbaUnorm => Self::Bc7RgbaUnorm,
            GPUTextureFormat::Bc7RgbaUnormSrgb => Self::Bc7RgbaUnormSrgb,
            GPUTextureFormat::Etc2Rgb8unorm => Self::Etc2Rgb8Unorm,
            GPUTextureFormat::Etc2Rgb8unormSrgb => Self::Etc2Rgb8UnormSrgb,
            GPUTextureFormat::Etc2Rgb8a1unorm => Self::Etc2Rgb8A1Unorm,
            GPUTextureFormat::Etc2Rgb8a1unormSrgb => Self::Etc2Rgb8A1UnormSrgb,
            GPUTextureFormat::Etc2Rgba8unorm => Self::Etc2Rgba8Unorm,
            GPUTextureFormat::Etc2Rgba8unormSrgb => Self::Etc2Rgba8UnormSrgb,
            GPUTextureFormat::EacR11unorm => Self::EacR11Unorm,
            GPUTextureFormat::EacR11snorm => Self::EacR11Snorm,
            GPUTextureFormat::EacRg11unorm => Self::EacRg11Unorm,
            GPUTextureFormat::EacRg11snorm => Self::EacRg11Snorm,
            GPUTextureFormat::Astc4x4Unorm => Self::Astc4x4Unorm,
            GPUTextureFormat::Astc4x4UnormSrgb => Self::Astc4x4UnormSrgb,
            GPUTextureFormat::Astc5x4Unorm => Self::Astc5x4Unorm,
            GPUTextureFormat::Astc5x4UnormSrgb => Self::Astc5x4UnormSrgb,
            GPUTextureFormat::Astc5x5Unorm => Self::Astc5x5Unorm,
            GPUTextureFormat::Astc5x5UnormSrgb => Self::Astc5x5UnormSrgb,
            GPUTextureFormat::Astc6x5Unorm => Self::Astc6x5Unorm,
            GPUTextureFormat::Astc6x5UnormSrgb => Self::Astc6x5UnormSrgb,
            GPUTextureFormat::Astc6x6Unorm => Self::Astc6x6Unorm,
            GPUTextureFormat::Astc6x6UnormSrgb => Self::Astc6x6UnormSrgb,
            GPUTextureFormat::Astc8x5Unorm => Self::Astc8x5Unorm,
            GPUTextureFormat::Astc8x5UnormSrgb => Self::Astc8x5UnormSrgb,
            GPUTextureFormat::Astc8x6Unorm => Self::Astc8x6Unorm,
            GPUTextureFormat::Astc8x6UnormSrgb => Self::Astc8x6UnormSrgb,
            GPUTextureFormat::Astc8x8Unorm => Self::Astc8x8Unorm,
            GPUTextureFormat::Astc8x8UnormSrgb => Self::Astc8x8UnormSrgb,
            GPUTextureFormat::Astc10x5Unorm => Self::Astc10x5Unorm,
            GPUTextureFormat::Astc10x5UnormSrgb => Self::Astc10x5UnormSrgb,
            GPUTextureFormat::Astc10x6Unorm => Self::Astc10x6Unorm,
            GPUTextureFormat::Astc10x6UnormSrgb => Self::Astc10x6UnormSrgb,
            GPUTextureFormat::Astc10x8Unorm => Self::Astc10x8Unorm,
            GPUTextureFormat::Astc10x8UnormSrgb => Self::Astc10x8UnormSrgb,
            GPUTextureFormat::Astc10x10Unorm => Self::Astc10x10Unorm,
            GPUTextureFormat::Astc10x10UnormSrgb => Self::Astc10x10UnormSrgb,
            GPUTextureFormat::Astc12x10Unorm => Self::Astc12x10Unorm,
            GPUTextureFormat::Astc12x10UnormSrgb => Self::Astc12x10UnormSrgb,
            GPUTextureFormat::Astc12x12Unorm => Self::Astc12x12Unorm,
            GPUTextureFormat::Astc12x12UnormSrgb => Self::Astc12x12UnormSrgb,
        }
    }
}

pub(crate) struct GPURequestAdapterOptions {
    pub(crate) feature_level: Utf16String,
    pub(crate) force_fallback_adapter: bool,
    pub(crate) power_preference: Option<GPUPowerPreference>,
    pub(crate) xr_compatible: bool,
}

#[derive(Trace)]
#[allow(clippy::upper_case_acronyms)]
pub(crate) struct GPU {
    wgsl_language_features: OnceCell<Ref<WGSLLanguageFeatures>>,
}

impl Wrappable for GPU {}

impl GPU {
    pub(crate) fn create(vm: &Vm) -> Ref<Self> {
        allocate(vm, |_| Self {
            wgsl_language_features: OnceCell::new(),
        })
    }

    pub(crate) fn wgsl_language_features(
        &self,
        cx: &BrandedCallContext<'_>,
    ) -> WebIdlResult<Ref<WGSLLanguageFeatures>> {
        Ok(*self
            .wgsl_language_features
            .get_or_init(|| WGSLLanguageFeatures::create(cx.vm())))
    }

    pub(crate) fn get_preferred_canvas_format(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<GPUTextureFormat> {
        if cfg!(target_os = "macos") {
            Ok(GPUTextureFormat::Bgra8unorm)
        } else {
            Ok(GPUTextureFormat::Rgba8unorm)
        }
    }

    pub(crate) fn request_adapter<'w>(
        &self,
        cx: &mut BrandedCallContext<'w>,
        options: GPURequestAdapterOptions,
    ) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let promise = StoredPromise::create(vm, cx.realm());
        let _ = options.xr_compatible;

        // Per W3C WebGPU §5.1, an unrecognized `featureLevel` resolves with `null` rather than throwing.
        if options.feature_level != "core" && options.feature_level != "compatibility" {
            promise.resolve(vm, Option::<Ref<GPUAdapter>>::None);
            return Ok(promise.load(cx));
        }

        let Ok(client) = WebGpuClient::acquire() else {
            promise.resolve(vm, Option::<Ref<GPUAdapter>>::None);
            return Ok(promise.load(cx));
        };

        let power_pref = match options.power_preference {
            None => PowerPreference::None,
            Some(GPUPowerPreference::LowPower) => PowerPreference::LowPower,
            Some(GPUPowerPreference::HighPerformance) => PowerPreference::HighPerformance,
        };
        let client_generation = client.generation();
        let rooted_promise = RootedPromise::new(vm, promise);

        client.request_adapter(
            power_pref,
            options.force_fallback_adapter,
            Box::new(move |result| {
                rooted_promise.settle(|vm, promise| match result {
                    Some((adapter_id, summary)) => {
                        let adapter = GPUAdapter::create(vm, adapter_id, client_generation, &summary);
                        promise.resolve(vm, Some(adapter));
                    }
                    None => {
                        promise.resolve(vm, Option::<Ref<GPUAdapter>>::None);
                    }
                });
            }),
        );

        Ok(promise.load(cx))
    }
}
