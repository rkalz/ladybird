/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! macOS `IOSurface` import into `wgpu::Texture` via `wgpu-hal` Metal (`create_texture_from_hal`).

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2_metal::{MTLPixelFormat, MTLStorageMode, MTLTexture, MTLTextureType, MTLTextureUsage};

#[allow(clippy::duplicated_attributes)]
#[link(name = "IOSurface", kind = "framework")]
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn IOSurfaceLookupFromMachPort(port: u32) -> *mut c_void;
    fn IOSurfaceGetWidth(buffer: *const c_void) -> usize;
    fn IOSurfaceGetHeight(buffer: *const c_void) -> usize;
    fn IOSurfaceGetPixelFormat(buffer: *const c_void) -> u32;
    fn CFRelease(cf: *const c_void);
}

#[derive(Debug)]
pub struct OwnedIOSurface {
    raw: NonNull<c_void>,
}

// SAFETY: `IOSurfaceRef` is a kernel-backed CoreFoundation object whose reference count is atomic.
unsafe impl Send for OwnedIOSurface {}
// SAFETY: `IOSurfaceRef` can be safely shared across threads for lookup/texture binding.
unsafe impl Sync for OwnedIOSurface {}

impl Drop for OwnedIOSurface {
    fn drop(&mut self) {
        // SAFETY: `raw` is a retained `IOSurfaceRef` owned by this struct.
        unsafe { CFRelease(self.raw.as_ptr()) };
    }
}

impl OwnedIOSurface {
    /// Adopt a `IOSurfaceRef` looked up from a Mach send right port.
    pub fn from_mach_port_name(port_name: u32) -> Result<Self, String> {
        if port_name == 0 {
            return Err("Null Mach port for IOSurface".to_owned());
        }
        // SAFETY: `IOSurfaceLookupFromMachPort` returns a retained `IOSurfaceRef` or null.
        let ptr = unsafe { IOSurfaceLookupFromMachPort(port_name) };
        let raw = NonNull::new(ptr).ok_or_else(|| "Mach port does not name an IOSurface".to_owned())?;
        Ok(Self { raw })
    }

    pub fn width(&self) -> usize {
        // SAFETY: `raw` is a live `IOSurfaceRef`.
        unsafe { IOSurfaceGetWidth(self.raw.as_ptr()) }
    }

    pub fn height(&self) -> usize {
        // SAFETY: `raw` is a live `IOSurfaceRef`.
        unsafe { IOSurfaceGetHeight(self.raw.as_ptr()) }
    }

    pub fn pixel_format(&self) -> u32 {
        // SAFETY: `raw` is a live `IOSurfaceRef`.
        unsafe { IOSurfaceGetPixelFormat(self.raw.as_ptr()) }
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.raw.as_ptr()
    }
}

fn mtl_pixel_format_for_wgpu(format: wgpu::TextureFormat) -> Result<(MTLPixelFormat, u32), String> {
    const BGRA: u32 = u32::from_be_bytes(*b"BGRA");
    const RGBA: u32 = u32::from_be_bytes(*b"RGBA");
    match format {
        wgpu::TextureFormat::Bgra8Unorm => Ok((MTLPixelFormat::BGRA8Unorm, BGRA)),
        wgpu::TextureFormat::Bgra8UnormSrgb => Ok((MTLPixelFormat::BGRA8Unorm_sRGB, BGRA)),
        wgpu::TextureFormat::Rgba8Unorm => Ok((MTLPixelFormat::RGBA8Unorm, RGBA)),
        wgpu::TextureFormat::Rgba8UnormSrgb => Ok((MTLPixelFormat::RGBA8Unorm_sRGB, RGBA)),
        _ => Err(format!("Unsupported IOSurface texture format {format:?}")),
    }
}

fn mtl_usage_for_wgpu(usage: wgpu::TextureUsages) -> MTLTextureUsage {
    let mut out = MTLTextureUsage::Unknown;
    if usage.contains(wgpu::TextureUsages::TEXTURE_BINDING) {
        out |= MTLTextureUsage::ShaderRead;
    }
    if usage.contains(wgpu::TextureUsages::STORAGE_BINDING) {
        out |= MTLTextureUsage::ShaderWrite;
    }
    if usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        out |= MTLTextureUsage::RenderTarget;
    }
    if out == MTLTextureUsage::Unknown {
        out = MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead;
    }
    out
}

pub fn create_wgpu_texture_from_iosurface(
    device: &wgpu::Device,
    surface: &OwnedIOSurface,
    desc: &wgpu::TextureDescriptor<'_>,
) -> Result<wgpu::Texture, String> {
    let (mtl_format, expected_fourcc) = mtl_pixel_format_for_wgpu(desc.format)?;
    if surface.width() != desc.size.width as usize || surface.height() != desc.size.height as usize {
        return Err(format!(
            "IOSurface size {}x{} does not match descriptor {}x{}",
            surface.width(),
            surface.height(),
            desc.size.width,
            desc.size.height
        ));
    }
    if surface.pixel_format() != expected_fourcc {
        return Err(format!(
            "IOSurface pixel format {:#x} does not match expected {:#x}",
            surface.pixel_format(),
            expected_fourcc
        ));
    }

    // SAFETY: We only access `Metal` HAL when the device is backed by Metal.
    let Some(hal_device) = (unsafe { device.as_hal::<wgpu::hal::api::Metal>() }) else {
        return Err("WebGPU device is not backed by Metal".to_owned());
    };
    let mtl_device = hal_device.raw_device();

    let mtl_desc_cls =
        AnyClass::get(c"MTLTextureDescriptor").ok_or_else(|| "MTLTextureDescriptor class not found".to_owned())?;

    // SAFETY: Standard Objective-C class method creating an autoreleased `MTLTextureDescriptor`.
    let mtl_desc: Retained<AnyObject> = unsafe {
        msg_send![
            mtl_desc_cls,
            texture2DDescriptorWithPixelFormat: mtl_format,
            width: desc.size.width as usize,
            height: desc.size.height as usize,
            mipmapped: false
        ]
    };
    // SAFETY: Configuring `MTLTextureDescriptor` properties before `newTextureWithDescriptor:iosurface:plane:`.
    unsafe {
        let _: () = msg_send![&*mtl_desc, setStorageMode: MTLStorageMode::Shared];
        let _: () = msg_send![&*mtl_desc, setUsage: mtl_usage_for_wgpu(desc.usage)];
    }

    // SAFETY: `mtl_device` is a live `MTLDevice` and `surface.as_ptr()` is a live `IOSurfaceRef`.
    let raw_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>> = unsafe {
        msg_send![
            &**mtl_device,
            newTextureWithDescriptor: &*mtl_desc,
            iosurface: surface.as_ptr(),
            plane: 0usize
        ]
    };
    let raw_texture = raw_texture.ok_or_else(|| "Metal failed to wrap IOSurface as MTLTexture".to_owned())?;

    // SAFETY: `raw_texture` matches `desc` and stays valid for the lifetime of `wgpu::Texture`.
    let hal_tex = unsafe {
        wgpu::hal::metal::Device::texture_from_raw(
            raw_texture,
            desc.format,
            MTLTextureType::Type2D,
            1,
            1,
            wgpu::hal::CopyExtent {
                width: desc.size.width,
                height: desc.size.height,
                depth: 1,
            },
            None,
        )
    };
    // SAFETY: `hal_tex` was just created on `device`'s underlying `MTLDevice`.
    Ok(unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Metal>(hal_tex, desc, wgpu::TextureUses::empty(), true)
    })
}

pub struct MetalScheduledFence {
    cmd_buf: Retained<AnyObject>,
}

// SAFETY: Once committed via `[MTLCommandBuffer commit]`, Metal permits calling
// `waitUntilScheduled` and releasing the `MTLCommandBuffer` from another thread.
unsafe impl Send for MetalScheduledFence {}

impl MetalScheduledFence {
    pub fn wait_until_scheduled(self) {
        objc2::rc::autoreleasepool(|_| unsafe {
            let _: () = msg_send![&*self.cmd_buf, waitUntilScheduled];
        });
    }
}

pub fn commit_metal_queue_schedule_fence(queue: &wgpu::Queue) -> Option<MetalScheduledFence> {
    // SAFETY: We only access the Metal HAL queue when `queue` is backed by Metal.
    let hal_queue = unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }?;
    let raw_queue = hal_queue.as_raw();
    // Match Services/Compositor/CompositorState.cpp:1521: cross-process Metal IOSurface reads wait on GPU
    // writes that have been scheduled with the kernel driver (~20-50 us), avoiding a full GPU finish stall.
    objc2::rc::autoreleasepool(|_| unsafe {
        let cmd_buf: Option<Retained<AnyObject>> =
            msg_send![raw_queue, commandBufferWithUnretainedReferences];
        cmd_buf.map(|cb| {
            let _: () = msg_send![&*cb, commit];
            MetalScheduledFence { cmd_buf: cb }
        })
    })
}
