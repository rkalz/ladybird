/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#include <AK/Checked.h>
#include <LibCore/AnonymousBuffer.h>
#include <LibGfx/Bitmap.h>
#include <LibGfx/DecodedImageFrame.h>
#include <LibWeb/HTML/HTMLCanvasElement.h>
#include <LibWeb/WebGPU/GPUCanvasContext.h>
#include <unistd.h>

#ifdef AK_OS_MACOS
#    include <LibCore/IOSurface.h>
#endif

namespace Web::WebGPU {

extern "C" {
// Defined in Bindings/Rust/src/web_gpu/gpu_canvas_context.rs.
Gfx::DecodedImageFrame const* web_gpu_canvas_context_frame(void const* context);
void web_gpu_canvas_context_prepare_snapshot(void const* context);
void web_gpu_canvas_context_prepare_for_compositing(void* context);
void web_gpu_canvas_context_set_size(void* context, i32 width, i32 height);

Gfx::DecodedImageFrame* web_gpu_create_iosurface_backing(i32 width, i32 height, bool is_bgra, bool premultiplied, u32* out_mach_port, u32* out_bytes_per_row);
Gfx::DecodedImageFrame* web_gpu_create_shm_backing(i32 width, i32 height, bool is_bgra, bool premultiplied, i32* out_fd, size_t* out_byte_len, u32* out_bytes_per_row);
Gfx::DecodedImageFrame* web_gpu_refresh_frame_id(Gfx::DecodedImageFrame const* frame);
void web_gpu_canvas_did_present_frame(Web::DOM::Node* canvas_node);
}

Gfx::DecodedImageFrame const* GPUCanvasContext::frame() const
{
    return web_gpu_canvas_context_frame(this);
}

void GPUCanvasContext::prepare_snapshot() const
{
    web_gpu_canvas_context_prepare_snapshot(this);
}

void GPUCanvasContext::prepare_for_compositing()
{
    web_gpu_canvas_context_prepare_for_compositing(this);
}

void GPUCanvasContext::set_size(Gfx::IntSize size)
{
    web_gpu_canvas_context_set_size(this, size.width(), size.height());
}

Gfx::DecodedImageFrame* web_gpu_create_iosurface_backing([[maybe_unused]] i32 width, [[maybe_unused]] i32 height, [[maybe_unused]] bool is_bgra, [[maybe_unused]] bool premultiplied, [[maybe_unused]] u32* out_mach_port, [[maybe_unused]] u32* out_bytes_per_row)
{
#ifdef AK_OS_MACOS
    if (width < 16 || height <= 0)
        return nullptr;

    u32 pixel_format = is_bgra ? 'BGRA' : 'RGBA';
    auto iosurface = Core::IOSurfaceHandle::try_create_with_four_bytes_per_pixel(width, height, pixel_format);
    if (iosurface.is_error())
        return nullptr;

    auto bytes_per_row = iosurface.value().bytes_per_row();
    if (bytes_per_row == 0 || bytes_per_row > static_cast<size_t>(width) * 8)
        return nullptr;

    auto mach_port = iosurface.value().create_mach_port();
    if (!MACH_PORT_VALID(mach_port.port()))
        return nullptr;

    auto format = is_bgra ? Gfx::BitmapFormat::BGRA8888 : Gfx::BitmapFormat::RGBA8888;
    auto alpha_type = premultiplied ? Gfx::AlphaType::Premultiplied : Gfx::AlphaType::Unpremultiplied;
    auto frame = Gfx::DecodedImageFrame::create_over_iosurface(iosurface.release_value(), { width, height }, format, alpha_type, {});
    if (frame.is_error())
        return nullptr;

    *out_mach_port = mach_port.release();
    *out_bytes_per_row = static_cast<u32>(bytes_per_row);
    return new Gfx::DecodedImageFrame { frame.release_value() };
#else
    return nullptr;
#endif
}

Gfx::DecodedImageFrame* web_gpu_create_shm_backing(i32 width, i32 height, bool is_bgra, bool premultiplied, i32* out_fd, size_t* out_byte_len, u32* out_bytes_per_row)
{
    if (width <= 0 || height <= 0)
        return nullptr;

    Checked<size_t> row_bytes = static_cast<size_t>(width);
    row_bytes *= 4;
    if (row_bytes.has_overflow())
        return nullptr;

    size_t pitch = row_bytes.value();
    Checked<size_t> total_bytes = pitch;
    total_bytes *= static_cast<size_t>(height);
    if (total_bytes.has_overflow())
        return nullptr;

    auto buffer = Core::AnonymousBuffer::create_with_size(total_bytes.value());
    if (buffer.is_error())
        return nullptr;

    int dup_fd = ::dup(buffer.value().fd());
    if (dup_fd < 0)
        return nullptr;

    auto format = is_bgra ? Gfx::BitmapFormat::BGRA8888 : Gfx::BitmapFormat::RGBA8888;
    auto alpha_type = premultiplied ? Gfx::AlphaType::Premultiplied : Gfx::AlphaType::Unpremultiplied;
    auto frame = Gfx::DecodedImageFrame::create_over_shared_memory(buffer.release_value(), 0, { width, height }, format, alpha_type, {});
    if (frame.is_error()) {
        ::close(dup_fd);
        return nullptr;
    }

    *out_fd = dup_fd;
    *out_byte_len = total_bytes.value();
    *out_bytes_per_row = static_cast<u32>(pitch);
    return new Gfx::DecodedImageFrame { frame.release_value() };
}

Gfx::DecodedImageFrame* web_gpu_refresh_frame_id(Gfx::DecodedImageFrame const* frame)
{
    if (!frame)
        return nullptr;
    return new Gfx::DecodedImageFrame { frame->with_new_id() };
}

extern "C" void web_gpu_canvas_did_present_frame(Web::DOM::Node* canvas_node)
{
    if (!canvas_node)
        return;
    static_cast<Web::HTML::HTMLCanvasElement&>(*canvas_node).did_present_webgpu_frame();
}

}
