/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUCanvasContext, https://www.w3.org/TR/webgpu/#gpucanvascontext

use core::ffi::c_void;
use std::os::fd::FromRawFd;

use ak::Utf16String;
use libcore_rust::anonymous_buffer::AnonymousBuffer;
use libgfx_rust::IntSize;
use libgfx_rust::image_frame::ImageFrameHandle;
use libjs_rust::api::{CellRoot, DeferGc, EmbedderCell, ForeignCellSlot, Gc, GcRefCell, Realm, Trace};
use libwebgpu_wire::{
    Extent3D, SharedSurfaceId, TextureDesc, TextureDimension as WireTextureDimension,
    TextureFormat as WireTextureFormat, texture_usage,
};

use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{InterfaceCell, Ref, Wrapped};
use crate::bindings::world::BrandedCallContext;
use crate::bindings::{Exception, WebIdlResult};
use crate::canvas_2d::canvas::Canvas;
use crate::html::offscreen_canvas::OffscreenCanvas;
use crate::html::predefined_color_space::PredefinedColorSpace;
use crate::web_gl::web_gl_rendering_context_base::HTMLCanvasElementOrOffscreenCanvas;
use crate::web_gpu::gpu::GPUTextureFormat;
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_texture::{GPUTexture, GPUTextureDimension};

const SWAPCHAIN_SLOT_COUNT: usize = 4;

unsafe extern "C" {
    fn web_gpu_create_iosurface_backing(
        width: i32,
        height: i32,
        is_bgra: bool,
        premultiplied: bool,
        out_mach_port: *mut u32,
        out_bytes_per_row: *mut u32,
    ) -> *mut c_void;

    fn web_gpu_create_shm_backing(
        width: i32,
        height: i32,
        is_bgra: bool,
        premultiplied: bool,
        out_fd: *mut i32,
        out_byte_len: *mut usize,
        out_bytes_per_row: *mut u32,
    ) -> *mut c_void;

    fn web_gpu_refresh_frame_id(frame: *const c_void) -> *mut c_void;

    fn web_gpu_canvas_did_present_frame(canvas_node: *mut c_void);
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUCanvasAlphaMode {
    Opaque,
    Premultiplied,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUCanvasToneMappingMode {
    Standard,
    Extended,
}

#[derive(Clone, Copy)]
pub(crate) struct GPUCanvasToneMapping {
    pub(crate) mode: GPUCanvasToneMappingMode,
}

pub(crate) struct GPUCanvasConfiguration {
    pub(crate) device: Ref<GPUDevice>,
    pub(crate) format: GPUTextureFormat,
    pub(crate) usage: u32,
    pub(crate) view_formats: Vec<GPUTextureFormat>,
    pub(crate) color_space: PredefinedColorSpace,
    pub(crate) tone_mapping: GPUCanvasToneMapping,
    pub(crate) alpha_mode: GPUCanvasAlphaMode,
}

#[derive(Clone, Copy, Trace)]
pub(crate) enum CanvasTarget {
    Element(#[gc(untraced = "canvas_cell keeps the canvas alive")] Canvas),
    Offscreen(Ref<OffscreenCanvas>),
}

impl CanvasTarget {
    fn relevant_realm(&self) -> Option<Gc<Realm>> {
        match self {
            Self::Element(canvas) => canvas.relevant_realm(),
            Self::Offscreen(oc) => Some(oc.realm()),
        }
    }

    fn did_change_content(&self) {
        match self {
            Self::Element(canvas) => canvas.did_change_content(),
            Self::Offscreen(oc) => OffscreenCanvas::did_change_canvas_content(*oc),
        }
    }

    fn did_present_frame(&self) {
        match self {
            Self::Element(canvas) => unsafe { web_gpu_canvas_did_present_frame(canvas.cell().as_ptr()) },
            Self::Offscreen(oc) => OffscreenCanvas::did_change_canvas_content(*oc),
        }
    }
}

#[derive(Trace)]
struct StoredConfiguration {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    format: GPUTextureFormat,
    #[gc(untraced)]
    usage: u32,
    #[gc(untraced)]
    view_formats: Vec<GPUTextureFormat>,
    #[gc(untraced)]
    color_space: PredefinedColorSpace,
    #[gc(untraced)]
    tone_mapping_mode: GPUCanvasToneMappingMode,
    #[gc(untraced)]
    alpha_mode: GPUCanvasAlphaMode,
}

struct SwapchainSlot {
    surface_id: SharedSurfaceId,
    frame: ImageFrameHandle,
    is_iosurface: bool,
    needs_cpu_sync: bool,
}

#[derive(Trace)]
struct CanvasContextState {
    #[gc(untraced)]
    size: IntSize,
    config: Option<StoredConfiguration>,
    #[gc(untraced)]
    slots: Vec<SwapchainSlot>,
    #[gc(untraced)]
    next_slot: usize,
    #[gc(untraced)]
    presented_slot: Option<usize>,
    #[gc(untraced)]
    pending_present: Option<(usize, libwebgpu_wire::TextureId)>,
    #[gc(untraced)]
    in_flight_presents: u32,
    #[gc(untraced)]
    present_generation: u64,
    current_texture: Option<Ref<GPUTexture>>,
    current_slot: Option<usize>,
}

#[derive(Trace)]
pub(crate) struct GPUCanvasContext {
    canvas_cell: ForeignCellSlot,
    canvas: CanvasTarget,
    state: GcRefCell<CanvasContextState>,
}

impl Wrappable for GPUCanvasContext {
    fn relevant_realm(&self) -> Option<Gc<Realm>> {
        self.canvas.relevant_realm()
    }
}

use crate::bindings::interface::Wrappable;

fn is_supported_canvas_format(format: GPUTextureFormat) -> bool {
    matches!(
        format,
        GPUTextureFormat::Bgra8unorm | GPUTextureFormat::Rgba8unorm | GPUTextureFormat::Rgba16float
    )
}

fn allocate_swapchain_slots(
    device: Ref<GPUDevice>,
    format: GPUTextureFormat,
    alpha_mode: GPUCanvasAlphaMode,
    size: IntSize,
) -> Vec<SwapchainSlot> {
    if size.width <= 0 || size.height <= 0 {
        return Vec::new();
    }
    let Some(client) = device.live_client() else {
        return Vec::new();
    };
    let wire_format: WireTextureFormat = format.into();
    let is_bgra = format == GPUTextureFormat::Bgra8unorm;
    let premultiplied = alpha_mode == GPUCanvasAlphaMode::Premultiplied;
    let mut slots = Vec::with_capacity(SWAPCHAIN_SLOT_COUNT);

    for _ in 0..SWAPCHAIN_SLOT_COUNT {
        let mut mach_port = 0u32;
        let mut bytes_per_row = 0u32;
        if format != GPUTextureFormat::Rgba16float {
            // SAFETY: Pointers are valid stack out-params; returned frame is newly allocated on C++ heap.
            let raw_frame = unsafe {
                web_gpu_create_iosurface_backing(
                    size.width,
                    size.height,
                    is_bgra,
                    premultiplied,
                    &raw mut mach_port,
                    &raw mut bytes_per_row,
                )
            };
            if !raw_frame.is_null() {
                // SAFETY: `raw_frame` was just allocated with `new Gfx::DecodedImageFrame` for us to adopt.
                let frame = unsafe { ImageFrameHandle::adopt(raw_frame) };
                let surface_id = client.register_shared_surface_iosurface(
                    mach_port,
                    size.width as u32,
                    size.height as u32,
                    bytes_per_row,
                    wire_format,
                );
                slots.push(SwapchainSlot {
                    surface_id,
                    frame,
                    is_iosurface: true,
                    needs_cpu_sync: false,
                });
                continue;
            }
        }

        let mut fd = -1i32;
        let mut byte_len = 0usize;
        // SAFETY: Pointers are valid stack out-params; returned frame is newly allocated on C++ heap.
        let raw_frame = unsafe {
            web_gpu_create_shm_backing(
                size.width,
                size.height,
                is_bgra,
                premultiplied,
                &raw mut fd,
                &raw mut byte_len,
                &raw mut bytes_per_row,
            )
        };
        if raw_frame.is_null() || fd < 0 {
            break;
        }
        // SAFETY: `raw_frame` was just allocated with `new Gfx::DecodedImageFrame` and `fd` is a valid dup'd fd.
        let frame = unsafe { ImageFrameHandle::adopt(raw_frame) };
        // SAFETY: `fd` is an owned file descriptor returned by `dup` in `web_gpu_create_shm_backing`.
        let owned_fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) };
        let anon = AnonymousBuffer {
            shared_memory: Some((byte_len as u64, owned_fd)),
        };
        let surface_id = client.register_shared_surface_slab(
            anon,
            size.width as u32,
            size.height as u32,
            bytes_per_row,
            wire_format,
        );
        slots.push(SwapchainSlot {
            surface_id,
            frame,
            is_iosurface: false,
            needs_cpu_sync: false,
        });
    }
    slots
}

impl GPUCanvasContext {
    pub(crate) fn new_for_element(_: &DeferGc<'_>, canvas: Canvas, size: IntSize) -> Self {
        let canvas_cell = ForeignCellSlot::empty();
        // SAFETY: The canvas element is a live GC cell.
        unsafe { canvas_cell.set(Some(canvas.cell())) };
        Self {
            canvas_cell,
            canvas: CanvasTarget::Element(canvas),
            state: GcRefCell::new(CanvasContextState {
                size,
                config: None,
                slots: Vec::new(),
                next_slot: 0,
                presented_slot: None,
                pending_present: None,
                in_flight_presents: 0,
                present_generation: 0,
                current_texture: None,
                current_slot: None,
            }),
        }
    }

    pub(crate) fn new_for_offscreen(_: &DeferGc<'_>, offscreen: Ref<OffscreenCanvas>, size: IntSize) -> Self {
        let canvas_cell = ForeignCellSlot::empty();
        Self {
            canvas_cell,
            canvas: CanvasTarget::Offscreen(offscreen),
            state: GcRefCell::new(CanvasContextState {
                size,
                config: None,
                slots: Vec::new(),
                next_slot: 0,
                presented_slot: None,
                pending_present: None,
                in_flight_presents: 0,
                present_generation: 0,
                current_texture: None,
                current_slot: None,
            }),
        }
    }

    pub(crate) fn canvas(&self, cx: &BrandedCallContext<'_>) -> WebIdlResult<HTMLCanvasElementOrOffscreenCanvas> {
        Ok(match self.canvas {
            CanvasTarget::Element(canvas) => {
                HTMLCanvasElementOrOffscreenCanvas::HTMLCanvasElement(canvas.element_wrapper(cx.realm()))
            }
            CanvasTarget::Offscreen(offscreen) => HTMLCanvasElementOrOffscreenCanvas::OffscreenCanvas(offscreen),
        })
    }

    pub(crate) fn configure(
        &self,
        cx: &BrandedCallContext<'_>,
        configuration: GPUCanvasConfiguration,
    ) -> WebIdlResult<()> {
        if !is_supported_canvas_format(configuration.format) {
            return Err(Exception::TypeError(Utf16String::from_utf8(
                "Unsupported GPUCanvasContext texture format",
            )));
        }

        let vm = cx.vm();
        let dev = configuration.device;
        let view_formats = configuration.view_formats;
        let allowed_usage = texture_usage::COPY_SRC
            | texture_usage::COPY_DST
            | texture_usage::TEXTURE_BINDING
            | texture_usage::STORAGE_BINDING
            | texture_usage::RENDER_ATTACHMENT
            | texture_usage::TRANSIENT_ATTACHMENT;
        if configuration.usage == 0 || (configuration.usage & !allowed_usage) != 0 {
            dev.record_client_validation_error(vm, "GPUCanvasContext.configure() invalid usage flags");
        }

        self.unconfigure_internal(vm);

        let size = self.state.borrow().size;
        let slots = allocate_swapchain_slots(dev, configuration.format, configuration.alpha_mode, size);
        let mut st = self.state.borrow_mut(vm);
        st.config = Some(StoredConfiguration {
            device: dev,
            format: configuration.format,
            usage: configuration.usage,
            view_formats,
            color_space: configuration.color_space,
            tone_mapping_mode: configuration.tone_mapping.mode,
            alpha_mode: configuration.alpha_mode,
        });
        st.slots = slots;
        st.next_slot = 0;
        st.presented_slot = None;
        st.pending_present = None;
        st.present_generation = st.present_generation.wrapping_add(1);
        drop(st);

        self.canvas.did_present_frame();
        Ok(())
    }

    pub(crate) fn unconfigure(&self, cx: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        self.unconfigure_internal(cx.vm());
        self.canvas.did_present_frame();
        Ok(())
    }

    fn unconfigure_internal(&self, vm: &libjs_rust::api::Vm) {
        let mut st = self.state.borrow_mut(vm);
        if let Some(tex) = st.current_texture.take() {
            tex.expire_canvas_texture();
        }
        st.current_slot = None;
        st.presented_slot = None;
        st.pending_present = None;
        st.present_generation = st.present_generation.wrapping_add(1);
        if let Some(ref cfg) = st.config
            && let Some(client) = cfg.device.live_client()
        {
            for slot in st.slots.drain(..) {
                client.unregister_shared_surface(slot.surface_id);
            }
        } else {
            st.slots.clear();
        }
        st.config = None;
    }

    pub(crate) fn get_configuration(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<Option<GPUCanvasConfiguration>> {
        let st = self.state.borrow();
        let Some(ref cfg) = st.config else {
            return Ok(None);
        };
        Ok(Some(GPUCanvasConfiguration {
            device: cfg.device,
            format: cfg.format,
            usage: cfg.usage,
            view_formats: cfg.view_formats.clone(),
            color_space: cfg.color_space,
            tone_mapping: GPUCanvasToneMapping {
                mode: cfg.tone_mapping_mode,
            },
            alpha_mode: cfg.alpha_mode,
        }))
    }

    pub(crate) fn get_current_texture(&self, cx: &BrandedCallContext<'_>) -> WebIdlResult<Ref<GPUTexture>> {
        let vm = cx.vm();
        let mut st = self.state.borrow_mut(vm);
        if let Some(tex) = st.current_texture {
            return Ok(tex);
        }
        let Some(ref cfg) = st.config else {
            return Err(Exception::Dom(
                "InvalidStateError",
                Utf16String::from_ascii(b"GPUCanvasContext is not configured"),
            ));
        };

        let dev = cfg.device;
        let format = cfg.format;
        let usage = cfg.usage;
        let view_formats: Vec<WireTextureFormat> = cfg.view_formats.iter().copied().map(Into::into).collect();
        let size = st.size;
        let desc = TextureDesc {
            label: String::new(),
            size: Extent3D {
                width: size.width.max(0) as u32,
                height: size.height.max(0) as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: WireTextureDimension::D2,
            format: format.into(),
            usage,
            view_formats,
            texture_binding_view_dimension: None,
        };

        let (tex_id, slot_idx, invalid) = if st.slots.is_empty() || size.width <= 0 || size.height <= 0 {
            dev.record_client_validation_error(
                vm,
                "GPUCanvasContext.getCurrentTexture() called with zero-sized or unavailable canvas surface",
            );
            (libwebgpu_wire::TextureId::INVALID, None, true)
        } else if let Some(client) = dev.live_client() {
            let slot_count = st.slots.len();
            let pending_idx = st.pending_present.map(|(p, _)| p);
            let mut idx = st.next_slot % slot_count;
            for offset in 0..slot_count {
                let cand = (st.next_slot + offset) % slot_count;
                if Some(cand) != st.presented_slot && pending_idx != Some(cand) {
                    idx = cand;
                    break;
                }
            }
            st.next_slot = (idx + 1) % slot_count;
            let surface_id = st.slots[idx].surface_id;
            let tid = client.create_canvas_texture(dev.id(), surface_id, &desc);
            (tid, Some(idx), !tid.is_valid())
        } else {
            (libwebgpu_wire::TextureId::INVALID, None, true)
        };

        let texture = GPUTexture::create(
            vm,
            dev,
            tex_id,
            &desc,
            format,
            GPUTextureDimension::_2d,
            None,
            invalid,
            &UsvString::from_ascii(b""),
        );
        st.current_texture = Some(texture);
        st.current_slot = slot_idx;
        drop(st);

        self.canvas.did_change_content();
        Ok(texture)
    }

    pub(crate) fn prepare_for_compositing(this: Ref<Self>) {
        let vm = libjs_rust::api::Vm::of_this_thread();
        let mut st = this.state.borrow_mut(vm);
        let Some(tex) = st.current_texture.take() else {
            return;
        };
        let slot_idx = st.current_slot.take();
        let async_job = if let (Some(idx), Some(cfg)) = (slot_idx, st.config.as_ref())
            && idx < st.slots.len()
            && tex.id().is_valid()
            && !tex.is_destroyed()
            && let Some(client) = cfg.device.live_client()
        {
            let device_id = cfg.device.id();
            let realm = cfg.device.realm();
            let tex_id = tex.id();
            let surface_id = st.slots[idx].surface_id;
            let expected_gen = st.present_generation;
            st.pending_present = Some((idx, tex_id));
            st.in_flight_presents += 1;
            Some((client, device_id, realm, idx, tex_id, surface_id, expected_gen))
        } else {
            None
        };
        drop(st);

        if let Some((client, device_id, realm, idx, tex_id, surface_id, expected_gen)) = async_job {
            let ctx_root: CellRoot<EmbedderCell<Wrapped<Self>>> = CellRoot::new(this);
            client.present_canvas_texture(
                device_id,
                tex_id,
                surface_id,
                Box::new(move |ok| {
                    let ctx = ctx_root.cell();
                    crate::web_gpu::settle_in_webgpu_realm(realm, |vm| {
                        let notify_canvas = {
                            let mut st = ctx.state.borrow_mut(vm);
                            st.in_flight_presents = st.in_flight_presents.saturating_sub(1);
                            if ok && st.present_generation == expected_gen && idx < st.slots.len() {
                                if st.pending_present == Some((idx, tex_id)) {
                                    st.pending_present = None;
                                }
                                st.slots[idx].needs_cpu_sync = st.slots[idx].is_iosurface;
                                // SAFETY: `st.slots[idx].frame` is a live `ImageFrameHandle`; `web_gpu_refresh_frame_id` returns a new
                                // `DecodedImageFrame` with a fresh compositor cache ID sharing the same backing.
                                let refreshed = unsafe { web_gpu_refresh_frame_id(st.slots[idx].frame.as_raw()) };
                                if !refreshed.is_null() {
                                    st.slots[idx].frame = unsafe { ImageFrameHandle::adopt(refreshed) };
                                }
                                st.presented_slot = Some(idx);
                                true
                            } else {
                                false
                            }
                        };
                        if notify_canvas {
                            ctx.canvas.did_present_frame();
                        }
                    });
                }),
            );
        }
        tex.expire_canvas_texture();
    }

    fn sync_current_slot_for_readback(&self) {
        let vm = libjs_rust::api::Vm::of_this_thread();
        let mut st = self.state.borrow_mut(vm);
        let Some(tex) = st.current_texture else {
            return;
        };
        let slot_idx = st.current_slot;
        let mut presented_updated = false;
        if let (Some(idx), Some(cfg)) = (slot_idx, st.config.as_ref())
            && idx < st.slots.len()
            && tex.id().is_valid()
            && !tex.is_destroyed()
            && let Some(client) = cfg.device.live_client()
        {
            let surface_id = st.slots[idx].surface_id;
            if client.sync_canvas_surface_for_readback(cfg.device.id(), tex.id(), surface_id) {
                st.slots[idx].needs_cpu_sync = false;
                // SAFETY: `st.slots[idx].frame` is a live `ImageFrameHandle`; `web_gpu_refresh_frame_id` returns a new
                // `DecodedImageFrame` with a fresh compositor cache ID sharing the same backing.
                let refreshed = unsafe { web_gpu_refresh_frame_id(st.slots[idx].frame.as_raw()) };
                if !refreshed.is_null() {
                    st.slots[idx].frame = unsafe { ImageFrameHandle::adopt(refreshed) };
                }
                st.presented_slot = Some(idx);
                if st.pending_present.is_some_and(|(p, _)| p == idx) {
                    st.pending_present = None;
                }
                presented_updated = true;
            }
        }
        drop(st);
        if presented_updated {
            self.canvas.did_present_frame();
        }
    }

    pub(crate) fn snapshot_frame(&self) -> Option<ImageFrameHandle> {
        self.sync_current_slot_for_readback();
        let vm = libjs_rust::api::Vm::of_this_thread();
        let (frame, notify_canvas) = {
            let mut st = self.state.borrow_mut(vm);
            let mut notify_canvas = false;
            if let Some((pending_idx, _pending_tex_id)) = st.pending_present.take() {
                st.present_generation = st.present_generation.wrapping_add(1);
                if pending_idx < st.slots.len()
                    && let Some(ref cfg) = st.config
                    && let Some(client) = cfg.device.live_client()
                    && client.sync_canvas_surface_for_readback(
                        cfg.device.id(),
                        libwebgpu_wire::TextureId::INVALID,
                        st.slots[pending_idx].surface_id,
                    )
                {
                    st.slots[pending_idx].needs_cpu_sync = false;
                    // SAFETY: `st.slots[pending_idx].frame` is a live `ImageFrameHandle`.
                    let refreshed = unsafe { web_gpu_refresh_frame_id(st.slots[pending_idx].frame.as_raw()) };
                    if !refreshed.is_null() {
                        st.slots[pending_idx].frame = unsafe { ImageFrameHandle::adopt(refreshed) };
                    }
                    st.presented_slot = Some(pending_idx);
                    notify_canvas = true;
                }
            }
            let idx = st.presented_slot?;
            if let Some(slot) = st.slots.get(idx)
                && slot.needs_cpu_sync
                && let Some(ref cfg) = st.config
                && let Some(client) = cfg.device.live_client()
                && client.sync_canvas_surface_for_readback(
                    cfg.device.id(),
                    libwebgpu_wire::TextureId::INVALID,
                    slot.surface_id,
                )
            {
                st.slots[idx].needs_cpu_sync = false;
            }
            (st.slots.get(idx).map(|s| s.frame.clone()), notify_canvas)
        };
        if notify_canvas {
            self.canvas.did_present_frame();
        }
        frame
    }

    pub(crate) fn raw_frame(&self) -> *const c_void {
        let st = self.state.borrow();
        let Some(idx) = st.presented_slot else {
            return core::ptr::null();
        };
        st.slots.get(idx).map_or(core::ptr::null(), |s| s.frame.as_raw())
    }

    pub(crate) fn expire_after_transfer(&self) {
        let vm = libjs_rust::api::Vm::of_this_thread();
        let mut st = self.state.borrow_mut(vm);
        if let Some(tex) = st.current_texture.take() {
            tex.expire_canvas_texture();
        }
        st.current_slot = None;
        st.presented_slot = None;
        st.pending_present = None;
        st.present_generation = st.present_generation.wrapping_add(1);
    }

    pub(crate) fn set_size(&self, new_size: IntSize) {
        let vm = libjs_rust::api::Vm::of_this_thread();
        let mut st = self.state.borrow_mut(vm);
        if let Some(tex) = st.current_texture.take() {
            tex.expire_canvas_texture();
        }
        st.current_slot = None;
        st.presented_slot = None;
        st.pending_present = None;
        st.present_generation = st.present_generation.wrapping_add(1);
        if st.size == new_size {
            return;
        }
        st.size = new_size;

        let Some(ref cfg) = st.config else {
            return;
        };
        let dev = cfg.device;
        let format = cfg.format;
        let alpha_mode = cfg.alpha_mode;
        if let Some(client) = dev.live_client() {
            for slot in st.slots.drain(..) {
                client.unregister_shared_surface(slot.surface_id);
            }
        } else {
            st.slots.clear();
        }
        st.slots = allocate_swapchain_slots(dev, format, alpha_mode, new_size);
        st.next_slot = 0;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn web_gpu_canvas_context_frame(context: &InterfaceCell) -> *const c_void {
    context.object::<GPUCanvasContext>().raw_frame()
}

#[unsafe(no_mangle)]
pub extern "C" fn web_gpu_canvas_context_prepare_snapshot(context: &InterfaceCell) {
    let _ = context.object::<GPUCanvasContext>().snapshot_frame();
}

#[unsafe(no_mangle)]
pub extern "C" fn web_gpu_canvas_context_prepare_for_compositing(context: &InterfaceCell) {
    GPUCanvasContext::prepare_for_compositing(context.object::<GPUCanvasContext>());
}

#[unsafe(no_mangle)]
pub extern "C" fn web_gpu_canvas_context_set_size(context: &InterfaceCell, width: i32, height: i32) {
    context.object::<GPUCanvasContext>().set_size(IntSize { width, height });
}
