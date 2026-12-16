/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#include <AK/ByteString.h>
#include <AK/NeverDestroyed.h>
#include <LibIPC/TransportHandleFFI.h>
#include <LibWeb/WebGPUClient/Client.h>

namespace Web::WebGPUClient {

static thread_local NeverDestroyed<Client::TransportFactory> s_transport_factory;
static thread_local NeverDestroyed<Client::ReleaseNotify> s_release_notify;

void Client::set_transport_factory(TransportFactory factory, ReleaseNotify on_release)
{
    bool clearing = !factory;
    if (clearing) {
        RustFFI::webgpu_client_forget_client_of_this_thread();
        *s_transport_factory = nullptr;
        *s_release_notify = nullptr;
    } else {
        *s_transport_factory = move(factory);
        *s_release_notify = move(on_release);
    }
}

static ErrorOr<void> hand_webgpu_server_transport_to_rust(Function<void(LadybirdIPCTransportHandle)> const& hand_over)
{
    if (!*s_transport_factory)
        return Error::from_string_literal("No WebGPUServer transport factory is installed");
    auto handle = TRY((*s_transport_factory)());
    return handle.hand_over_to_rust(hand_over);
}

void RustFFI::webgpu_client_request_server_transport(
    void* receiver,
    void (*receive)(void* receiver, LadybirdIPCTransportHandle handle),
    void (*fail)(void* receiver, ReadonlyBytes error))
{
    auto result = hand_webgpu_server_transport_to_rust([&](LadybirdIPCTransportHandle handle) {
        receive(receiver, handle);
    });
    if (result.is_error()) {
        auto description = ByteString::formatted("{}", result.error());
        fail(receiver, description.bytes());
    }
}

void RustFFI::webgpu_client_did_release_server()
{
    if (*s_release_notify)
        (*s_release_notify)();
}

}
