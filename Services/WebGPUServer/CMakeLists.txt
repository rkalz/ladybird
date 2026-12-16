import_rust_crate(MANIFEST_PATH Rust/Cargo.toml CRATE_NAME webgpuserver_service FEATURES allocator)
target_link_libraries(webgpuserver_service INTERFACE LibCore LibIPC)
if (APPLE)
    target_link_libraries(webgpuserver_service INTERFACE "-framework Metal" "-framework QuartzCore" "-framework CoreGraphics" "-framework CoreFoundation" "-framework Foundation")
endif()

add_executable(WebGPUServer main.cpp)

if (LINUX)
    target_sources(WebGPUServer PRIVATE SandboxLinux.cpp)
elseif (APPLE)
    target_sources(WebGPUServer PRIVATE SandboxMacOS.cpp)
endif()

target_include_directories(WebGPUServer PRIVATE ${LADYBIRD_SOURCE_DIR}/Services/)

target_link_libraries(WebGPUServer PRIVATE webgpuserver_service LibCore LibIPC LibMain LibSandbox)

if (WIN32)
    ladybird_windows_bin(WebGPUServer CONSOLE)
endif()

set_target_properties(WebGPUServer PROPERTIES OUTPUT_NAME ladybird-webgpu)
ladybird_sign_helper_process(WebGPUServer)
