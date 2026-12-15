/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Memory64 bounds checking and guard-page faulting against the interpreter, including value-numbered `CheckIndex`,
//! `memory.grow`, zero-max memories, and imported memories whose actual capacity is smaller than the importer's.

#![cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(windows))))]

mod harness;

use std::fmt::Write as _;
use std::sync::Arc;

use harness::script::outcome;
use harness::{CompiledModule, Outcome, TestBinding};
use libwasm_engine::runtime::{ExternValue, Store, Value};
use libwasm_module::abi::MEMORY64_GUARD_SIZE;

const OFFSETS: [u64; 8] = [
    0,
    8,
    4095,
    65535,
    MEMORY64_GUARD_SIZE - 8,
    MEMORY64_GUARD_SIZE - 7,
    1 << 32,
    MEMORY64_GUARD_SIZE - 16,
];

fn main_script() -> String {
    let g_minus_8 = MEMORY64_GUARD_SIZE - 8;
    let g_minus_7 = MEMORY64_GUARD_SIZE - 7;
    let g_minus_16 = MEMORY64_GUARD_SIZE - 16;
    let g_minus_15 = MEMORY64_GUARD_SIZE - 15;
    let two_pow_32 = 1u64 << 32;

    let mut text = String::from("(module\n  (memory i64 1 4)\n");
    for (name, offset) in [
        ("off_0", 0u64),
        ("off_8", 8),
        ("off_4095", 4095),
        ("off_65535", 65535),
        ("off_g_8", g_minus_8),
        ("off_g_7", g_minus_7),
        ("off_2p32", two_pow_32),
    ] {
        writeln!(
            text,
            "  (func (export \"load_i32_{name}\") (param i64) (result i32) (i32.load offset={offset} (local.get 0)))\n  \
             (func (export \"store_i32_{name}\") (param i64 i32) (i32.store offset={offset} (local.get 0) (local.get 1)))\n  \
             (func (export \"load_i64_{name}\") (param i64) (result i64) (i64.load offset={offset} (local.get 0)))\n  \
             (func (export \"store_i64_{name}\") (param i64 i64) (i64.store offset={offset} (local.get 0) (local.get 1)))\n  \
             (func (export \"load_f32_{name}\") (param i64) (result f32) (f32.load offset={offset} (local.get 0)))\n  \
             (func (export \"store_f32_{name}\") (param i64 f32) (f32.store offset={offset} (local.get 0) (local.get 1)))\n  \
             (func (export \"load_f64_{name}\") (param i64) (result f64) (f64.load offset={offset} (local.get 0)))\n  \
             (func (export \"store_f64_{name}\") (param i64 f64) (f64.store offset={offset} (local.get 0) (local.get 1)))"
        )
        .unwrap();
    }
    for (name, offset) in [
        ("off_0", 0u64),
        ("off_8", 8),
        ("off_4095", 4095),
        ("off_65535", 65535),
        ("off_g_16", g_minus_16),
        ("off_g_15", g_minus_15),
        ("off_2p32", two_pow_32),
    ] {
        writeln!(
            text,
            "  (func (export \"load_v128_{name}\") (param i64) (result i64) \
                 (i64x2.extract_lane 0 (v128.load offset={offset} (local.get 0))))\n  \
             (func (export \"store_v128_{name}\") (param i64 i64) \
                 (v128.store offset={offset} (local.get 0) (i64x2.splat (local.get 1))))"
        )
        .unwrap();
    }
    // Value-numbering edge case: two loads sharing the same index with different offsets.
    writeln!(
        text,
        "  (func (export \"vn_pair\") (param i64) (result i64)\n    \
             (i64.add (i64.load offset=0 (local.get 0)) (i64.load offset=8 (local.get 0))))\n  \
         (func (export \"vn_guard_edge\") (param i64) (result i64)\n    \
             (i64.add (i64.load offset=0 (local.get 0)) (i64.load offset={g_minus_8} (local.get 0))))\n  \
         (func (export \"bounded_seg\") (param i32) (result i64)\n    \
             (i64.load offset=1072 (i64.shl (i64.extend_i32_u (i32.shr_u (local.get 0) (i32.const 29))) (i64.const 3))))\n  \
         (func (export \"bounded_const_ok\") (result i64) (i64.load (i64.const 0)))\n  \
         (func (export \"bounded_const_oob\") (result i64) (i64.load (i64.const 65536)))\n  \
         (func (export \"bounded_shl_overflow\") (param i32) (result i64)\n    \
             (i64.load (i64.extend_i32_u (i32.shl (i32.and (local.get 0) (i32.const 255)) (i32.const 25)))))\n  \
         (func (export \"grow\") (param i64) (result i64) (memory.grow (local.get 0)))"
    )
    .unwrap();
    text.push_str(")\n");
    text
}

fn zero_max_script() -> &'static str {
    "(module
      (memory i64 0 0)
      (func (export \"load_i64\") (param i64) (result i64) (i64.load (local.get 0)))
      (func (export \"store_i64\") (param i64 i64) (i64.store (local.get 0) (local.get 1)))
      (func (export \"bounded_and_load\") (param i64) (result i64) (i64.load (i64.and (local.get 0) (i64.const 56))))
    )"
}

fn exporter_script() -> &'static str {
    "(module
      (memory (export \"mem\") i64 1 2)
    )"
}

fn importer_script() -> &'static str {
    "(module
      (import \"a\" \"mem\" (memory i64 1))
      (func (export \"load_i64\") (param i64) (result i64) (i64.load (local.get 0)))
      (func (export \"store_i64\") (param i64 i64) (i64.store (local.get 0) (local.get 1)))
    )"
}

fn compile_wat(directory: &std::path::Path, name: &str, text: &str) -> Option<Arc<libwasm_engine::Module>> {
    let json = harness::script::write_wast(directory, name, text)?;
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(json).unwrap()).unwrap();
    let path = directory.join(json["commands"][0]["filename"].as_str().unwrap());
    Some(Arc::new(libwasm_engine::compile(&std::fs::read(path).unwrap()).unwrap()))
}

fn compare_call(
    interpreted: &mut Store,
    interpreted_instance: libwasm_engine::runtime::InstanceAddress,
    jit: &mut Store,
    jit_instance: libwasm_engine::runtime::InstanceAddress,
    compiled: &CompiledModule,
    binding: &mut TestBinding,
    name: &str,
    arguments: &[Value],
    context: &str,
) -> Outcome {
    let Some(ExternValue::Function(reference)) = interpreted.instance(interpreted_instance).export(name) else {
        panic!("no {name} export");
    };
    let Some(ExternValue::Function(function)) = jit.instance(jit_instance).export(name) else {
        panic!("no {name} export");
    };
    let index = harness::function_index(jit, function, jit_instance).unwrap();
    let expected = outcome(interpreted.invoke(reference, arguments));
    let actual = binding.call(jit, compiled, index, arguments);
    assert_eq!(actual, expected, "{context}: {name}{arguments:?}");
    actual
}

#[test]
fn memory64_bounds_and_guard_pages_match_interpreter() {
    let _ = OFFSETS;
    let panics = harness::panics();
    let directory = std::env::temp_dir().join(format!("libwasm-memory64-bounds-{}", std::process::id()));
    let Some(main_module) = compile_wat(&directory, "main", &main_script()) else {
        eprintln!("no wasm-tools; skipped");
        return;
    };
    let zero_max_module = compile_wat(&directory, "zero_max", zero_max_script()).unwrap();
    let exporter_module = compile_wat(&directory, "exporter", exporter_script()).unwrap();
    let importer_module = compile_wat(&directory, "importer", importer_script()).unwrap();

    for stress_registers in [false, true] {
        let options = libwasm_jit::Options {
            verify_ir: true,
            stress_registers,
            ..Default::default()
        };

        // 1. Main (memory i64 1 4): offsets, boundary indices, value-numbered checks, and memory.grow.
        let mut interpreted = Store::new();
        interpreted.disable_jit();
        let mut jit = Store::new();
        let interpreted_instance = interpreted.instantiate(main_module.clone(), &[]).unwrap();
        let jit_instance = jit.instantiate(main_module.clone(), &[]).unwrap();
        let compiled = CompiledModule::compile(main_module.clone(), options);
        assert!(compiled.runnable.iter().all(|runnable| *runnable));
        let mut binding = TestBinding::new(&compiled, &jit, jit_instance);

        let size: i64 = 65536;
        let capacity: i64 = 4 * 65536;
        let boundary_indices: [i64; 8] = [
            0,
            size - 8,
            size - 7,
            size,
            capacity - 1,
            capacity,
            i64::MIN,
            -1,
        ];

        for off_name in [
            "off_0",
            "off_8",
            "off_4095",
            "off_65535",
            "off_g_8",
            "off_g_7",
            "off_2p32",
        ] {
            for idx in boundary_indices {
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("store_i32_{off_name}"),
                    &[Value::I64(idx), Value::I32(0x1234_5678)],
                    &format!("stress={stress_registers}"),
                );
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("load_i32_{off_name}"),
                    &[Value::I64(idx)],
                    &format!("stress={stress_registers}"),
                );
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("store_i64_{off_name}"),
                    &[Value::I64(idx), Value::I64(0x0102_0304_0506_0708)],
                    &format!("stress={stress_registers}"),
                );
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("load_i64_{off_name}"),
                    &[Value::I64(idx)],
                    &format!("stress={stress_registers}"),
                );
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("store_f32_{off_name}"),
                    &[Value::I64(idx), Value::F32(1.5f32.to_bits())],
                    &format!("stress={stress_registers}"),
                );
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("load_f32_{off_name}"),
                    &[Value::I64(idx)],
                    &format!("stress={stress_registers}"),
                );
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("store_f64_{off_name}"),
                    &[Value::I64(idx), Value::F64(3.25f64.to_bits())],
                    &format!("stress={stress_registers}"),
                );
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("load_f64_{off_name}"),
                    &[Value::I64(idx)],
                    &format!("stress={stress_registers}"),
                );
            }
        }

        for off_name in [
            "off_0",
            "off_8",
            "off_4095",
            "off_65535",
            "off_g_16",
            "off_g_15",
            "off_2p32",
        ] {
            for idx in boundary_indices {
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("store_v128_{off_name}"),
                    &[Value::I64(idx), Value::I64(0x1122_3344_5566_7788)],
                    &format!("stress={stress_registers}"),
                );
                compare_call(
                    &mut interpreted,
                    interpreted_instance,
                    &mut jit,
                    jit_instance,
                    &compiled,
                    &mut binding,
                    &format!("load_v128_{off_name}"),
                    &[Value::I64(idx)],
                    &format!("stress={stress_registers}"),
                );
            }
        }

        // Value-numbering edge cases: first load succeeds, second load must trap.
        let r1 = compare_call(
            &mut interpreted,
            interpreted_instance,
            &mut jit,
            jit_instance,
            &compiled,
            &mut binding,
            "vn_pair",
            &[Value::I64(size - 8)],
            &format!("vn_pair stress={stress_registers}"),
        );
        assert!(matches!(r1, Outcome::Trap(_)));
        let r2 = compare_call(
            &mut interpreted,
            interpreted_instance,
            &mut jit,
            jit_instance,
            &compiled,
            &mut binding,
            "vn_guard_edge",
            &[Value::I64(capacity - 8)],
            &format!("vn_guard_edge stress={stress_registers}"),
        );
        assert!(matches!(r2, Outcome::Trap(_)));

        // Bounded-index elision checks (before grow, so 65536 traps by fault).
        for x in [0i32, 0x2000_0000, -1] {
            compare_call(
                &mut interpreted,
                interpreted_instance,
                &mut jit,
                jit_instance,
                &compiled,
                &mut binding,
                "bounded_seg",
                &[Value::I32(x)],
                &format!("bounded_seg stress={stress_registers}"),
            );
        }
        compare_call(
            &mut interpreted,
            interpreted_instance,
            &mut jit,
            jit_instance,
            &compiled,
            &mut binding,
            "bounded_const_ok",
            &[],
            &format!("bounded_const_ok stress={stress_registers}"),
        );
        let oob_const = compare_call(
            &mut interpreted,
            interpreted_instance,
            &mut jit,
            jit_instance,
            &compiled,
            &mut binding,
            "bounded_const_oob",
            &[],
            &format!("bounded_const_oob stress={stress_registers}"),
        );
        assert!(matches!(oob_const, Outcome::Trap(_)));
        let shl_ovf = compare_call(
            &mut interpreted,
            interpreted_instance,
            &mut jit,
            jit_instance,
            &compiled,
            &mut binding,
            "bounded_shl_overflow",
            &[Value::I32(1)],
            &format!("bounded_shl_overflow stress={stress_registers}"),
        );
        assert!(matches!(shl_ovf, Outcome::Trap(_)));

        // Grow by 1 page, then an index that trapped before succeeds.
        compare_call(
            &mut interpreted,
            interpreted_instance,
            &mut jit,
            jit_instance,
            &compiled,
            &mut binding,
            "grow",
            &[Value::I64(1)],
            &format!("grow stress={stress_registers}"),
        );
        let after_grow = compare_call(
            &mut interpreted,
            interpreted_instance,
            &mut jit,
            jit_instance,
            &compiled,
            &mut binding,
            "load_i64_off_0",
            &[Value::I64(size)],
            &format!("after_grow stress={stress_registers}"),
        );
        assert!(matches!(after_grow, Outcome::Values(_)));

        // 2. (memory i64 0 0): every access traps.
        let mut interp_z = Store::new();
        interp_z.disable_jit();
        let mut jit_z = Store::new();
        let interp_z_inst = interp_z.instantiate(zero_max_module.clone(), &[]).unwrap();
        let jit_z_inst = jit_z.instantiate(zero_max_module.clone(), &[]).unwrap();
        let compiled_z = CompiledModule::compile(zero_max_module.clone(), options);
        assert!(compiled_z.runnable.iter().all(|runnable| *runnable));
        let mut binding_z = TestBinding::new(&compiled_z, &jit_z, jit_z_inst);
        for idx in [0i64, 1, 65536] {
            let res = compare_call(
                &mut interp_z,
                interp_z_inst,
                &mut jit_z,
                jit_z_inst,
                &compiled_z,
                &mut binding_z,
                "load_i64",
                &[Value::I64(idx)],
                &format!("zero_max stress={stress_registers}"),
            );
            assert!(matches!(res, Outcome::Trap(_)));
            let res = compare_call(
                &mut interp_z,
                interp_z_inst,
                &mut jit_z,
                jit_z_inst,
                &compiled_z,
                &mut binding_z,
                "store_i64",
                &[Value::I64(idx), Value::I64(42)],
                &format!("zero_max store stress={stress_registers}"),
            );
            assert!(matches!(res, Outcome::Trap(_)));
        }
        let res = compare_call(
            &mut interp_z,
            interp_z_inst,
            &mut jit_z,
            jit_z_inst,
            &compiled_z,
            &mut binding_z,
            "bounded_and_load",
            &[Value::I64(8)],
            &format!("zero_max bounded_and_load stress={stress_registers}"),
        );
        assert!(matches!(res, Outcome::Trap(_)));

        // 3. Imported memory64: exporter max is 2 pages, importer declares no max.
        let mut interp_imp = Store::new();
        interp_imp.disable_jit();
        let mut jit_imp = Store::new();
        let interp_exp_inst = interp_imp.instantiate(exporter_module.clone(), &[]).unwrap();
        let jit_exp_inst = jit_imp.instantiate(exporter_module.clone(), &[]).unwrap();
        let interp_mem = interp_imp.instance(interp_exp_inst).export("mem").unwrap();
        let jit_mem = jit_imp.instance(jit_exp_inst).export("mem").unwrap();
        let interp_imp_inst = interp_imp.instantiate(importer_module.clone(), &[interp_mem]).unwrap();
        let jit_imp_inst = jit_imp.instantiate(importer_module.clone(), &[jit_mem]).unwrap();
        let compiled_imp = CompiledModule::compile(importer_module.clone(), options);
        assert!(compiled_imp.runnable.iter().all(|runnable| *runnable));
        let mut binding_imp = TestBinding::new(&compiled_imp, &jit_imp, jit_imp_inst);
        for idx in [0i64, 65528, 65536, 2 * 65536, 4 * 65536] {
            compare_call(
                &mut interp_imp,
                interp_imp_inst,
                &mut jit_imp,
                jit_imp_inst,
                &compiled_imp,
                &mut binding_imp,
                "store_i64",
                &[Value::I64(idx), Value::I64(99)],
                &format!("imported store stress={stress_registers}"),
            );
            let res = compare_call(
                &mut interp_imp,
                interp_imp_inst,
                &mut jit_imp,
                jit_imp_inst,
                &compiled_imp,
                &mut binding_imp,
                "load_i64",
                &[Value::I64(idx)],
                &format!("imported load stress={stress_registers}"),
            );
            if idx >= 65536 {
                assert!(matches!(res, Outcome::Trap(_)));
            }
        }
    }

    let _ = std::fs::remove_dir_all(&directory);
    assert_eq!(
        panics.load(std::sync::atomic::Ordering::Relaxed),
        0,
        "a compiled thread panicked"
    );
}
