/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#pragma once

#include <LibWeb/Bindings/GPUPipelineError.h>
#include <LibWeb/WebIDL/DOMException.h>

namespace Web::WebGPU {

class GPUPipelineError final : public WebIDL::DOMException {
    WEB_WRAPPABLE(GPUPipelineError, WebIDL::DOMException);
    GC_DECLARE_ALLOCATOR(GPUPipelineError);

public:
    [[nodiscard]] static GC::Ref<GPUPipelineError> create(Utf16String message, u8 reason);
    virtual ~GPUPipelineError() override;

    u8 reason() const { return m_reason; }

private:
    GPUPipelineError(Utf16String message, u8 reason);

    u8 m_reason { 0 };
};

}
