/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUQueue, https://www.w3.org/TR/webgpu/#gpuqueue

use core::cell::{Cell, OnceCell};

use ak::Utf16String;
use libgfx_rust::IntSize;
use libjs_rust::api::{MarkedVec, Trace, Vm};
use libwebgpu_wire::{
    QueueId, TexelCopyBufferLayoutDesc, TexelCopyTextureInfoDesc, TextureFormat as WireTextureFormat, buffer_usage,
    texture_usage,
};

use crate::bindings::conversions::{BufferSource, CppInterface, UsvString, with_bytes_of_buffer};
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::{self, BrandedCallContext, StoredPromise};
use crate::bindings::{Exception, WebIdlResult};
use crate::canvas_2d::canvas::CanvasImageSourceKind;
use crate::html::image_bitmap::ImageBitmap;
use crate::html::image_data::ImageData;
use crate::html::offscreen_canvas::OffscreenCanvas;
use crate::html::predefined_color_space::PredefinedColorSpace;
use crate::web_gpu::gpu_buffer::GPUBuffer;
use crate::web_gpu::gpu_command_buffer::GPUCommandBuffer;
use crate::web_gpu::gpu_command_encoder::{GPUTexelCopyBufferLayout, GPUTexelCopyTextureInfo};
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_texture::{GPUExtent3D, GPUOrigin2D, convert_extent_3d, convert_origin_2d, convert_origin_3d};
use crate::web_gpu::{LabelSlot, RootedPromise};
use crate::webidl::buffers::AllowSharedBufferSource;

#[expect(clippy::enum_variant_names, reason = "the variants have the WebIDL types' names")]
pub(crate) enum GPUCopyExternalImageSource {
    ImageBitmap(Ref<ImageBitmap>),
    ImageData(Ref<ImageData>),
    HTMLImageElement(CppInterface),
    HTMLVideoElement(CppInterface),
    HTMLCanvasElement(CppInterface),
    OffscreenCanvas(Ref<OffscreenCanvas>),
}

pub(crate) struct GPUCopyExternalImageSourceInfo {
    pub(crate) source: GPUCopyExternalImageSource,
    pub(crate) origin: GPUOrigin2D,
    pub(crate) flip_y: bool,
}

pub(crate) struct GPUCopyExternalImageDestInfo {
    pub(crate) parent: GPUTexelCopyTextureInfo,
    pub(crate) color_space: PredefinedColorSpace,
    pub(crate) premultiplied_alpha: bool,
}

#[derive(Trace)]
pub(crate) struct GPUQueue {
    device: OnceCell<Ref<GPUDevice>>,
    #[gc(untraced)]
    queue_id: Cell<QueueId>,
    #[gc(untraced)]
    label: LabelSlot,
}

impl Wrappable for GPUQueue {}

impl GPUQueue {
    pub(crate) fn create(vm: &Vm, queue_id: QueueId, label: &UsvString) -> Ref<Self> {
        allocate(vm, |_| Self {
            device: OnceCell::new(),
            queue_id: Cell::new(queue_id),
            label: LabelSlot::new(label),
        })
    }

    pub(crate) fn bind_device(&self, device: Ref<GPUDevice>) {
        let _ = self.device.set(device);
    }

    fn device(&self) -> Ref<GPUDevice> {
        *self.device.get().expect("GPUQueue is bound to its owning GPUDevice")
    }

    pub(crate) fn set_id(&self, id: QueueId) {
        self.queue_id.set(id);
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }

    pub(crate) fn submit(
        &self,
        cx: &BrandedCallContext<'_>,
        command_buffers: MarkedVec<'_, Ref<GPUCommandBuffer>>,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let dev = self.device();

        // Per W3C WebGPU §16.1, ALL passed command buffers become consumed on `submit()`, even if one fails validation.
        let mut cmd_buf_ids = Vec::with_capacity(command_buffers.len());
        let mut validation_error: Option<String> = None;

        for cmd_buf in command_buffers.values().iter() {
            if cmd_buf.device() != dev && validation_error.is_none() {
                validation_error = Some("GPUQueue.submit() command buffer belongs to another GPUDevice".to_owned());
            }
            if cmd_buf.is_invalid() && validation_error.is_none() {
                validation_error = Some("GPUQueue.submit() command buffer is invalid".to_owned());
            }
            for buf in cmd_buf.release_referenced_buffers(vm) {
                if !buf.is_unmapped_for_submission() && validation_error.is_none() {
                    validation_error = Some(
                        "GPUQueue.submit() references a GPUBuffer that is currently mapped or pending mapping"
                            .to_owned(),
                    );
                }
            }
            match cmd_buf.mark_consumed_and_take_id(vm) {
                Some(cb_id) => {
                    if !cb_id.is_valid() && validation_error.is_none() {
                        validation_error = Some("GPUQueue.submit() command buffer is invalid".to_owned());
                    }
                    cmd_buf_ids.push(cb_id);
                }
                None => {
                    if validation_error.is_none() {
                        validation_error =
                            Some("GPUQueue.submit() command buffer has already been submitted".to_owned());
                    }
                }
            }
        }

        if let Some(err_msg) = validation_error {
            dev.record_client_validation_error(vm, &err_msg);
            return Ok(());
        }

        if let Some(client) = dev.live_client() {
            client.submit_finished_command_buffers(self.queue_id.get(), cmd_buf_ids);
        }
        Ok(())
    }

    pub(crate) fn on_submitted_work_done<'w>(
        &self,
        cx: &mut BrandedCallContext<'w>,
    ) -> WebIdlResult<world::Promise<'w>> {
        let vm = cx.vm();
        let promise = StoredPromise::create(vm, cx.realm());
        let dev = self.device();
        let Some(client) = dev.live_client() else {
            promise.resolve(vm, ());
            return Ok(promise.load(cx));
        };

        let rooted_promise = RootedPromise::new(vm, promise);
        client.on_submitted_work_done(
            self.queue_id.get(),
            Box::new(move || {
                rooted_promise.settle(|vm, promise| {
                    promise.resolve(vm, ());
                });
            }),
        );
        Ok(promise.load(cx))
    }

    pub(crate) fn write_buffer(
        &self,
        cx: &BrandedCallContext<'_>,
        buffer: Ref<GPUBuffer>,
        buffer_offset: u64,
        data: AllowSharedBufferSource,
        data_offset: u64,
        opt_size: Option<u64>,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let dev = self.device();

        let source = BufferSource::from(data);
        let extent = source.extent();
        let stride = extent.element_size as u64;

        // 1. Validate source buffer bounds first; WebGPU §16.2 throws `OperationError` synchronously on source OOB or
        //    unaligned byte size.
        if (extent.is_out_of_bounds || extent.buffer.is_detached())
            && (data_offset != 0 || opt_size.is_some_and(|s| s != 0))
        {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() source buffer is detached or out of bounds"),
            ));
        }

        let total_units = if extent.is_out_of_bounds || extent.buffer.is_detached() {
            0
        } else {
            (extent.byte_length as u64) / stride
        };

        if data_offset > total_units {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() dataOffset exceeds source length"),
            ));
        }
        let unit_size = match opt_size {
            Some(s) => s,
            None => total_units - data_offset,
        };
        if unit_size > total_units - data_offset {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() dataOffset + size exceeds source length"),
            ));
        }

        let Some(byte_size) = unit_size.checked_mul(stride) else {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() byte size overflows"),
            ));
        };
        if !byte_size.is_multiple_of(4) {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeBuffer() write byte size must be a multiple of 4"),
            ));
        }

        // 2. Device-timeline validation checks surface via GPUDevice error scopes rather than throwing JS exceptions.
        if buffer.device() != dev {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() buffer belongs to another GPUDevice");
            return Ok(());
        }
        if buffer.is_invalid() {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() called on an invalid GPUBuffer");
            return Ok(());
        }
        if buffer.is_destroyed() {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() called on a destroyed GPUBuffer");
            return Ok(());
        }
        if !buffer.is_unmapped_for_submission() {
            dev.record_client_validation_error(
                vm,
                "GPUQueue.writeBuffer() called while destination GPUBuffer is mapped or pending mapAsync",
            );
            return Ok(());
        }
        if (buffer.usage_flags() & buffer_usage::COPY_DST) == 0 {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() destination lacks COPY_DST usage");
            return Ok(());
        }
        if !buffer_offset.is_multiple_of(4) {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() bufferOffset must be a multiple of 4 bytes");
            return Ok(());
        }
        let Some(dst_end) = buffer_offset.checked_add(byte_size) else {
            dev.record_client_validation_error(vm, "GPUQueue.writeBuffer() destination range overflows u64");
            return Ok(());
        };
        if dst_end > buffer.byte_size() {
            dev.record_client_validation_error(
                vm,
                "GPUQueue.writeBuffer() bufferOffset + size exceeds destination buffer size",
            );
            return Ok(());
        }

        let Some(client) = dev.live_client() else {
            return Ok(());
        };

        if byte_size == 0 {
            return Ok(());
        }

        let byte_start = extent
            .byte_offset
            .saturating_add((data_offset.saturating_mul(stride)) as usize);
        let byte_end = byte_start.saturating_add(byte_size as usize);

        // SAFETY: Staging bytes into the `AnonymousBuffer` upload ring neither runs script nor allocates a GC cell.
        let stage_res = unsafe {
            with_bytes_of_buffer(&extent.buffer, byte_start..byte_end, |bytes| {
                client.queue_write_buffer(self.queue_id.get(), buffer.id(), buffer_offset, bytes)
            })
        };

        match stage_res {
            Some(Ok(())) => {}
            Some(Err(oom_msg)) => {
                dev.record_client_oom_error(vm, &oom_msg);
            }
            None => {
                return Err(Exception::Dom(
                    "OperationError",
                    Utf16String::from_ascii(b"GPUQueue.writeBuffer() failed to read source buffer slice"),
                ));
            }
        }

        Ok(())
    }

    pub(crate) fn write_texture(
        &self,
        cx: &BrandedCallContext<'_>,
        destination: GPUTexelCopyTextureInfo,
        data: AllowSharedBufferSource,
        data_layout: GPUTexelCopyBufferLayout,
        size: GPUExtent3D,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let dev = self.device();
        let origin = convert_origin_3d(&destination.origin)?;
        let extent_size = convert_extent_3d(&size)?;

        let source = BufferSource::from(data);
        let extent = source.extent();
        let available_bytes = if extent.is_out_of_bounds || extent.buffer.is_detached() {
            0
        } else {
            extent.byte_length
        };

        if destination.texture.device() != dev {
            dev.record_client_validation_error(vm, "GPUQueue.writeTexture() texture belongs to another GPUDevice");
            return Ok(());
        }
        if destination.texture.is_invalid() {
            dev.record_client_validation_error(vm, "GPUQueue.writeTexture() called on an invalid GPUTexture");
            return Ok(());
        }
        if destination.texture.is_destroyed() {
            dev.record_client_validation_error(vm, "GPUQueue.writeTexture() called on a destroyed GPUTexture");
            return Ok(());
        }
        if data_layout.offset > available_bytes as u64 {
            dev.record_client_validation_error(vm, "GPUQueue.writeTexture() offset exceeds source data size");
            return Ok(());
        }

        let Some(client) = dev.live_client() else {
            return Ok(());
        };

        let tex_info = TexelCopyTextureInfoDesc {
            texture_id: destination.texture.id(),
            mip_level: destination.mip_level,
            origin,
            aspect: destination.aspect.into(),
        };
        let wire_layout = TexelCopyBufferLayoutDesc {
            offset: 0,
            bytes_per_row: data_layout.bytes_per_row,
            rows_per_image: data_layout.rows_per_image,
        };

        if available_bytes == 0 {
            client.write_texture(self.queue_id.get(), tex_info, &[], wire_layout, extent_size);
            return Ok(());
        }

        let byte_start = extent.byte_offset.saturating_add(data_layout.offset as usize);
        let byte_end = extent.byte_offset.saturating_add(available_bytes);
        // SAFETY: Staging bytes into the `AnonymousBuffer` upload ring neither runs script nor allocates a GC cell.
        let stage_res = unsafe {
            with_bytes_of_buffer(&extent.buffer, byte_start..byte_end, |bytes| {
                client.write_texture(self.queue_id.get(), tex_info, bytes, wire_layout, extent_size);
            })
        };
        if stage_res.is_none() {
            return Err(Exception::Dom(
                "OperationError",
                Utf16String::from_ascii(b"GPUQueue.writeTexture() failed to read source buffer slice"),
            ));
        }
        Ok(())
    }

    pub(crate) fn copy_external_image_to_texture(
        &self,
        cx: &BrandedCallContext<'_>,
        source: GPUCopyExternalImageSourceInfo,
        destination: GPUCopyExternalImageDestInfo,
        copy_size: GPUExtent3D,
    ) -> WebIdlResult<()> {
        let vm = cx.vm();
        let dev = self.device();
        let (src_x, src_y) = convert_origin_2d(&source.origin)?;
        let dst_origin = convert_origin_3d(&destination.parent.origin)?;
        let size = convert_extent_3d(&copy_size)?;
        let _ = destination.color_space;

        // Extract source pixels in BGRA8888 / RGBA8888 layout with source premultiplication state.
        // `src_is_bgra == true` means byte order [B, G, R, A]; `false` means [R, G, B, A].
        enum ExtractedSource {
            Frame {
                frame: libgfx_rust::image_frame::ImageFrameHandle,
            },
            OwnedRgba {
                width: u32,
                height: u32,
                bytes: Vec<u8>,
            },
        }

        let extracted = match source.source {
            GPUCopyExternalImageSource::ImageBitmap(bmp) => {
                if bmp.is_detached() {
                    return Err(Exception::Dom(
                        "InvalidStateError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source ImageBitmap is detached"),
                    ));
                }
                if !bmp.origin_clean() {
                    return Err(Exception::Dom(
                        "SecurityError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source ImageBitmap is not origin-clean"),
                    ));
                }
                let Some(frame) = bmp.frame() else {
                    return Err(Exception::Dom(
                        "InvalidStateError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source ImageBitmap has no bitmap data"),
                    ));
                };
                ExtractedSource::Frame { frame }
            }
            GPUCopyExternalImageSource::ImageData(img) => {
                if img.is_detached() {
                    return Err(Exception::Dom(
                        "InvalidStateError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source ImageData is detached"),
                    ));
                }
                let (w, h) = img.size();
                let Some(ptr) = img.pixels() else {
                    return Err(Exception::Dom(
                        "InvalidStateError",
                        Utf16String::from_ascii(
                            b"copyExternalImageToTexture() source ImageData buffer is out of bounds",
                        ),
                    ));
                };
                let byte_len = (w as usize).saturating_mul(h as usize).saturating_mul(4);
                // SAFETY: `pixels()` verified the underlying buffer covers `w * h * 4` bytes and no script runs here.
                let bytes = unsafe { ak::slice_from_raw_parts(ptr.as_ptr(), byte_len) }.to_vec();
                ExtractedSource::OwnedRgba {
                    width: w,
                    height: h,
                    bytes,
                }
            }
            GPUCopyExternalImageSource::OffscreenCanvas(oc) => {
                if !oc.is_origin_clean() {
                    return Err(Exception::Dom(
                        "SecurityError",
                        Utf16String::from_ascii(
                            b"copyExternalImageToTexture() source OffscreenCanvas is not origin-clean",
                        ),
                    ));
                }
                if oc.has_zero_dimension() {
                    ExtractedSource::OwnedRgba {
                        width: 0,
                        height: 0,
                        bytes: Vec::new(),
                    }
                } else if let Some(frame) = oc.get_srgb_frame_from_surface() {
                    ExtractedSource::Frame { frame }
                } else {
                    return Err(Exception::Dom(
                        "InvalidStateError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source OffscreenCanvas has no frame"),
                    ));
                }
            }
            GPUCopyExternalImageSource::HTMLCanvasElement(el) => {
                let kind = CanvasImageSourceKind::HTMLCanvasElement;
                if kind.is_not_origin_clean(el) {
                    return Err(Exception::Dom(
                        "SecurityError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source canvas is not origin-clean"),
                    ));
                }
                let (w, h) = kind.size(el, IntSize::default());
                if w <= 0 || h <= 0 {
                    ExtractedSource::OwnedRgba {
                        width: 0,
                        height: 0,
                        bytes: Vec::new(),
                    }
                } else if let Some(frame) = kind.frame(el) {
                    ExtractedSource::Frame { frame }
                } else {
                    return Err(Exception::Dom(
                        "InvalidStateError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source canvas has no bitmap"),
                    ));
                }
            }
            GPUCopyExternalImageSource::HTMLImageElement(el) => {
                let kind = CanvasImageSourceKind::HTMLImageElement;
                if kind.is_not_origin_clean(el) {
                    return Err(Exception::Dom(
                        "SecurityError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source image is not origin-clean"),
                    ));
                }
                let Some(frame) = kind.frame(el) else {
                    return Err(Exception::Dom(
                        "InvalidStateError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source image is not loaded"),
                    ));
                };
                ExtractedSource::Frame { frame }
            }
            GPUCopyExternalImageSource::HTMLVideoElement(el) => {
                let kind = CanvasImageSourceKind::HTMLVideoElement;
                if kind.is_not_origin_clean(el) {
                    return Err(Exception::Dom(
                        "SecurityError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source video is not origin-clean"),
                    ));
                }
                let Some(frame) = kind.frame(el) else {
                    return Err(Exception::Dom(
                        "InvalidStateError",
                        Utf16String::from_ascii(b"copyExternalImageToTexture() source video has no current frame"),
                    ));
                };
                ExtractedSource::Frame { frame }
            }
        };

        let (src_w, src_h) = match &extracted {
            ExtractedSource::Frame { frame } => (frame.width().max(0) as u32, frame.height().max(0) as u32),
            ExtractedSource::OwnedRgba { width, height, .. } => (*width, *height),
        };

        if src_x.checked_add(size.width).is_none_or(|e| e > src_w)
            || src_y.checked_add(size.height).is_none_or(|e| e > src_h)
            || size.depth_or_array_layers > 1
        {
            dev.record_client_validation_error(
                vm,
                "GPUQueue.copyExternalImageToTexture() copy region exceeds source dimensions",
            );
            return Ok(());
        }

        let dst_tex = destination.parent.texture;
        if dst_tex.device() != dev {
            dev.record_client_validation_error(
                vm,
                "GPUQueue.copyExternalImageToTexture() destination texture belongs to another GPUDevice",
            );
            return Ok(());
        }
        if dst_tex.is_invalid() || dst_tex.is_destroyed() {
            dev.record_client_validation_error(
                vm,
                "GPUQueue.copyExternalImageToTexture() destination texture is invalid or destroyed",
            );
            return Ok(());
        }
        let required_usage = texture_usage::COPY_DST | texture_usage::RENDER_ATTACHMENT;
        if (dst_tex.usage_flags() & required_usage) != required_usage {
            dev.record_client_validation_error(
                vm,
                "GPUQueue.copyExternalImageToTexture() destination texture lacks COPY_DST | RENDER_ATTACHMENT usage",
            );
            return Ok(());
        }

        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            return Ok(());
        }

        let Some(client) = dev.live_client() else {
            return Ok(());
        };

        // Gfx::BitmapFormat values: 1=BGRx8888, 2=BGRA8888, 3=RGBx8888, 4=RGBA8888.
        // Gfx::AlphaType values: 0=Premultiplied, 1=Unpremultiplied.
        let (src_bytes, src_pitch, src_is_bgra, src_has_alpha, src_premultiplied): (&[u8], usize, bool, bool, bool) =
            match &extracted {
                ExtractedSource::Frame { frame } => {
                    let fmt = frame.bitmap_format_value();
                    let is_bgra = fmt == 1 || fmt == 2;
                    let has_alpha = fmt == 2 || fmt == 4;
                    let premul = frame.alpha_type_value() == 0;
                    // SAFETY: `frame` keeps its pixel buffer alive for the duration of this scope.
                    let slice = unsafe { ak::slice_from_raw_parts(frame.pixels().as_ptr(), frame.size_in_bytes()) };
                    (slice, frame.pitch(), is_bgra, has_alpha, premul)
                }
                ExtractedSource::OwnedRgba { width, bytes, .. } => {
                    (bytes.as_slice(), (*width as usize) * 4, false, true, false)
                }
            };

        let dst_is_bgra = matches!(
            dst_tex.wire_format(),
            WireTextureFormat::Bgra8Unorm | WireTextureFormat::Bgra8UnormSrgb
        );
        let dst_premul = destination.premultiplied_alpha;
        let row_bytes = (size.width as usize) * 4;
        let mut out_bytes = vec![0u8; row_bytes * (size.height as usize)];

        for row in 0..size.height {
            let sy = if source.flip_y {
                src_y + (size.height - 1 - row)
            } else {
                src_y + row
            };
            let src_row_off = (sy as usize) * src_pitch + (src_x as usize) * 4;
            let dst_row_off = (row as usize) * row_bytes;
            for col in 0..size.width as usize {
                let s = src_row_off + col * 4;
                let d = dst_row_off + col * 4;
                if s + 4 > src_bytes.len() {
                    break;
                }
                let (mut r, mut g, mut b, mut a) = if src_is_bgra {
                    (src_bytes[s + 2], src_bytes[s + 1], src_bytes[s], src_bytes[s + 3])
                } else {
                    (src_bytes[s], src_bytes[s + 1], src_bytes[s + 2], src_bytes[s + 3])
                };
                if !src_has_alpha {
                    a = 255;
                }
                if src_premultiplied && !dst_premul && a > 0 && a < 255 {
                    let af = a as u16;
                    r = ((r as u16 * 255 + af / 2) / af).min(255) as u8;
                    g = ((g as u16 * 255 + af / 2) / af).min(255) as u8;
                    b = ((b as u16 * 255 + af / 2) / af).min(255) as u8;
                } else if !src_premultiplied && dst_premul && a < 255 {
                    let af = a as u16;
                    r = ((r as u16 * af + 127) / 255) as u8;
                    g = ((g as u16 * af + 127) / 255) as u8;
                    b = ((b as u16 * af + 127) / 255) as u8;
                }
                if dst_is_bgra {
                    out_bytes[d] = b;
                    out_bytes[d + 1] = g;
                    out_bytes[d + 2] = r;
                    out_bytes[d + 3] = a;
                } else {
                    out_bytes[d] = r;
                    out_bytes[d + 1] = g;
                    out_bytes[d + 2] = b;
                    out_bytes[d + 3] = a;
                }
            }
        }

        let tex_info = TexelCopyTextureInfoDesc {
            texture_id: dst_tex.id(),
            mip_level: destination.parent.mip_level,
            origin: dst_origin,
            aspect: destination.parent.aspect.into(),
        };
        let wire_layout = TexelCopyBufferLayoutDesc {
            offset: 0,
            bytes_per_row: Some(row_bytes as u32),
            rows_per_image: Some(size.height),
        };
        client.write_texture(self.queue_id.get(), tex_info, &out_bytes, wire_layout, size);

        Ok(())
    }
}
