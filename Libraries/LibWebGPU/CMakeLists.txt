import_rust_crate(
    MANIFEST_PATH Rust/Cargo.toml
    CRATE_NAME libwebgpu_rust
    FEATURES allocator
    FFI_HEADER RustFFI.h
    PANIC_UNWIND
)

if (APPLE)
    target_link_libraries(libwebgpu_rust INTERFACE "-framework Metal" "-framework QuartzCore" "-framework CoreGraphics" "-framework Foundation")
endif()

test_rust_crate(MANIFEST_PATH Wire/Cargo.toml CRATE_NAME libwebgpu_wire)
test_rust_crate(
    MANIFEST_PATH Rust/Cargo.toml
    CRATE_NAME libwebgpu_rust
    ENVIRONMENT "LADYBIRD_BUILD_DIRECTORY=${CMAKE_BINARY_DIR}" "LADYBIRD_LIBRARY_DIRECTORY=$<TARGET_LINKER_FILE_DIR:AK>"
)
add_dependencies(libwebgpu_rust-test AK LibCore)
