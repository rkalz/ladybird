test_rust_crate(MANIFEST_PATH Wire/Cargo.toml CRATE_NAME libwebgpu_wire)
test_rust_crate(
    MANIFEST_PATH Rust/Cargo.toml
    CRATE_NAME libwebgpu_rust
    ENVIRONMENT "LADYBIRD_BUILD_DIRECTORY=${CMAKE_BINARY_DIR}" "LADYBIRD_LIBRARY_DIRECTORY=$<TARGET_LINKER_FILE_DIR:AK>"
)
add_dependencies(libwebgpu_rust-test AK LibCore)
test_rust_crate(
    MANIFEST_PATH Client/Cargo.toml
    CRATE_NAME libwebgpu_client
    ENVIRONMENT "LADYBIRD_BUILD_DIRECTORY=${CMAKE_BINARY_DIR}" "LADYBIRD_LIBRARY_DIRECTORY=$<TARGET_LINKER_FILE_DIR:LibIPC>"
)
add_dependencies(libwebgpu_client-test AK LibCore LibIPC)
