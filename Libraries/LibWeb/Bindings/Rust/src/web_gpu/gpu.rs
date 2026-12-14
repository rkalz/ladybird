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
