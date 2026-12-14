/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#include <LibGC/Heap.h>
#include <LibWeb/WebGPU/GPUPipelineError.h>

namespace Web::WebGPU {

GC_DEFINE_ALLOCATOR(GPUPipelineError);

GC::Ref<GPUPipelineError> GPUPipelineError::create(Utf16String message, u8 reason)
{
    return GC::Heap::the().allocate<GPUPipelineError>(move(message), reason);
}

GPUPipelineError::GPUPipelineError(Utf16String message, u8 reason)
    : WebIDL::DOMException("GPUPipelineError"_utf16_fly_string, move(message))
    , m_reason(reason)
{
}

GPUPipelineError::~GPUPipelineError() = default;

extern "C" {

WEB_API GPUPipelineError* web_gpu_pipeline_error_create_for_constructor(Utf16String const* message, u8 reason);
WEB_API u8 web_gpu_pipeline_error_reason(GPUPipelineError const* error);

GPUPipelineError* web_gpu_pipeline_error_create_for_constructor(Utf16String const* message, u8 reason)
{
    return GPUPipelineError::create(message ? *message : Utf16String {}, reason).ptr();
}

u8 web_gpu_pipeline_error_reason(GPUPipelineError const* error)
{
    return error->reason();
}

}

}
