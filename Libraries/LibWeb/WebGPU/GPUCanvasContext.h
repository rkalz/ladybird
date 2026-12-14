/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#pragma once

#include <LibGfx/Forward.h>
#include <LibWeb/Bindings/GPUCanvasContext.h>
#include <LibWeb/Bindings/RustInterface.h>
#include <LibWeb/Export.h>
#include <LibWeb/Forward.h>

namespace Web::WebGPU {

// https://gpuweb.github.io/gpuweb/#gpucanvascontext
// The C++ side of a GPUCanvasContext, which is implemented in Rust
// (Libraries/LibWeb/Bindings/Rust/src/web_gpu/gpu_canvas_context.rs).
class WEB_API GPUCanvasContext final : public Bindings::RustInterfaceCell {
    WEB_RUST_INTERFACE(GPUCanvasContext, gpu_canvas_context)

public:
    Gfx::DecodedImageFrame const* frame() const;
    void prepare_snapshot() const;
    void prepare_for_compositing();
    void set_size(Gfx::IntSize);
};

}
