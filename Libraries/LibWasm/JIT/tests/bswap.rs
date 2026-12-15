/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! 32- and 64-bit byte-swap recognition (`Op::Bswap` -> `rev` / `bswap`), including Clang/GCC idioms, compound
//! expressions, and near-miss patterns that must not match.

#![cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(windows))))]

mod harness;

use std::sync::Arc;

use harness::script::outcome;
use harness::{CompiledModule, TestBinding};
use libwasm_engine::runtime::{ExternValue, Store, Value};

fn script() -> &'static str {
    "(module
      ;; Clang bswap32: (x ^ rotr(x, 16)) & 0xff00ff00 >> 8 ^ rotr(x, 8)
      (func (export \"clang_bswap32\") (param $x i32) (result i32)
        (i32.xor
          (i32.shr_u
            (i32.and
              (i32.xor (local.get $x) (i32.rotr (local.get $x) (i32.const 16)))
              (i32.const -16711936))
            (i32.const 8))
          (i32.rotr (local.get $x) (i32.const 8))))

      ;; GCC bswap32: ((x & 0xff) << 24) | ((x & 0xff00) << 8) | ((x >> 8) & 0xff00) | (x >>> 24)
      (func (export \"gcc_bswap32\") (param $x i32) (result i32)
        (i32.or
          (i32.or
            (i32.shl (local.get $x) (i32.const 24))
            (i32.shl (i32.and (local.get $x) (i32.const 65280)) (i32.const 8)))
          (i32.or
            (i32.and (i32.shr_u (local.get $x) (i32.const 8)) (i32.const 65280))
            (i32.shr_u (local.get $x) (i32.const 24)))))

      ;; Clang bswap64: 21-op shift/and/or tree
      (func (export \"clang_bswap64\") (param $x i64) (result i64)
        (i64.or
          (i64.or
            (i64.or
              (i64.shl (local.get $x) (i64.const 56))
              (i64.shl (i64.and (local.get $x) (i64.const 65280)) (i64.const 40)))
            (i64.or
              (i64.shl (i64.and (local.get $x) (i64.const 16711680)) (i64.const 24))
              (i64.shl (i64.and (local.get $x) (i64.const 4278190080)) (i64.const 8))))
          (i64.or
            (i64.or
              (i64.and (i64.shr_u (local.get $x) (i64.const 8)) (i64.const 4278190080))
              (i64.and (i64.shr_u (local.get $x) (i64.const 24)) (i64.const 16711680)))
            (i64.or
              (i64.and (i64.shr_u (local.get $x) (i64.const 40)) (i64.const 65280))
              (i64.shr_u (local.get $x) (i64.const 56))))))

      ;; bswap32 of compound expressions (a ^ b, a | b)
      (func (export \"bswap32_xor\") (param $a i32) (param $b i32) (result i32)
        (local $x i32)
        (local.set $x (i32.xor (local.get $a) (local.get $b)))
        (i32.xor
          (i32.shr_u
            (i32.and
              (i32.xor (local.get $x) (i32.rotr (local.get $x) (i32.const 16)))
              (i32.const -16711936))
            (i32.const 8))
          (i32.rotr (local.get $x) (i32.const 8))))

      (func (export \"bswap32_or\") (param $a i32) (param $b i32) (result i32)
        (local $x i32)
        (local.set $x (i32.or (local.get $a) (local.get $b)))
        (i32.xor
          (i32.shr_u
            (i32.and
              (i32.xor (local.get $x) (i32.rotr (local.get $x) (i32.const 16)))
              (i32.const -16711936))
            (i32.const 8))
          (i32.rotr (local.get $x) (i32.const 8))))

      ;; Near-miss: wrong mask (0xfe00ff00) must NOT be rewritten to bswap.
      (func (export \"near_miss_mask\") (param $x i32) (result i32)
        (i32.xor
          (i32.shr_u
            (i32.and
              (i32.xor (local.get $x) (i32.rotr (local.get $x) (i32.const 16)))
              (i32.const -33489152))
            (i32.const 8))
          (i32.rotr (local.get $x) (i32.const 8))))

      ;; Near-miss: non-byte-aligned shift (7 instead of 8) must NOT be rewritten to bswap.
      (func (export \"near_miss_shift\") (param $x i32) (result i32)
        (i32.xor
          (i32.shr_u
            (i32.and
              (i32.xor (local.get $x) (i32.rotr (local.get $x) (i32.const 16)))
              (i32.const -16711936))
            (i32.const 7))
          (i32.rotr (local.get $x) (i32.const 8))))
    )"
}

#[test]
fn bswap_patterns_match_interpreter() {
    let panics = harness::panics();
    let directory = std::env::temp_dir().join(format!("libwasm-bswap-{}", std::process::id()));
    let Some(json) = harness::script::write_wast(&directory, "bswap", script()) else {
        eprintln!("no wasm-tools; skipped");
        return;
    };
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(json).unwrap()).unwrap();
    let path = directory.join(json["commands"][0]["filename"].as_str().unwrap());
    let module = Arc::new(libwasm_engine::compile(&std::fs::read(path).unwrap()).unwrap());

    for stress_registers in [false, true] {
        let options = libwasm_jit::Options {
            verify_ir: true,
            stress_registers,
            ..Default::default()
        };
        let mut interpreted = Store::new();
        interpreted.disable_jit();
        let mut jit = Store::new();
        let interpreted_instance = interpreted.instantiate(module.clone(), &[]).unwrap();
        let jit_instance = jit.instantiate(module.clone(), &[]).unwrap();
        let compiled = CompiledModule::compile(module.clone(), options);
        assert!(compiled.runnable.iter().all(|runnable| *runnable));
        let mut binding = TestBinding::new(&compiled, &jit, jit_instance);

        let mut check = |name: &str, args: &[Value]| {
            let ExternValue::Function(reference) = interpreted.instance(interpreted_instance).export(name).unwrap() else {
                panic!("no {name} export");
            };
            let ExternValue::Function(function) = jit.instance(jit_instance).export(name).unwrap() else {
                panic!("no {name} export");
            };
            let index = harness::function_index(&jit, function, jit_instance).unwrap();
            let expected = outcome(interpreted.invoke(reference, args));
            let actual = binding.call(&mut jit, &compiled, index, args);
            assert_eq!(actual, expected, "{name}{args:?}, stress={stress_registers}");
        };

        for x in [0u32, 1, 0x1234_5678, 0x8000_00ff, 0xffff_ffff, 0xa1b2_c3d4] {
            for name in [
                "clang_bswap32",
                "gcc_bswap32",
                "near_miss_mask",
                "near_miss_shift",
            ] {
                check(name, &[Value::I32(x as i32)]);
            }
            check("bswap32_xor", &[Value::I32(x as i32), Value::I32(0x55aa_1122u32 as i32)]);
            check("bswap32_or", &[Value::I32(x as i32), Value::I32(0x0010_2000u32 as i32)]);
        }

        for x in [
            0u64,
            1,
            0x0102_0304_0506_0708,
            0x8899_aabb_ccdd_eeff,
            0xffff_ffff_ffff_ffff,
        ] {
            check("clang_bswap64", &[Value::I64(x as i64)]);
        }
    }

    let _ = std::fs::remove_dir_all(&directory);
    assert_eq!(
        panics.load(std::sync::atomic::Ordering::Relaxed),
        0,
        "a compiled thread panicked"
    );
}
