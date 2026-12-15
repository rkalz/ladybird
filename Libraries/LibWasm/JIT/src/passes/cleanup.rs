/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Cleanup after building: removes the phis that turned out trivial, to a fixed point, rewrites every use of a
//! forwarded phi, removes pure nodes nobody uses, and fuses branches and integer selects with the comparisons only
//! they use.

use crate::ir::{Effect, Func, IntCondition, NONE, Node, Op, SELECT_TEST, Shape, Type, Value};

/// What cleanup leaves for the later phases: which nodes are gone, and how often each value is used.
#[derive(Default)]
pub struct Liveliness {
    pub dead: Vec<bool>,
    pub uses: Vec<u32>,
    worklist: Vec<Value>,
}

impl Liveliness {
    pub fn is_dead(&self, value: Value) -> bool {
        self.dead[value as usize]
    }
}

pub fn cleanup(func: &mut Func, state: &mut Liveliness) {
    // Trivial phis, to a fixed point over the phis only.
    loop {
        let mut changed = false;
        for block in 0..func.blocks.len() as u32 {
            let mut phi = func.blocks[block as usize].first_phi;
            while phi != NONE {
                let next = func.nodes[phi as usize].args[2];
                if func.nodes[phi as usize].op == Op::Phi
                    && let Some(value) = func.trivial_phi_input(phi)
                {
                    func.forward(phi, value);
                    changed = true;
                }
                phi = next;
            }
        }
        if !changed {
            break;
        }
    }
    // Every use of a forwarded phi becomes a use of its value, and every use is counted.
    let count = func.nodes.len();
    state.dead.clear();
    state.dead.resize(count, false);
    state.uses.clear();
    state.uses.resize(count, 0);
    for index in 0..count {
        let node = func.nodes[index];
        if node.op == Op::Forward {
            state.dead[index] = true;
            continue;
        }
        match node.op.shape() {
            Shape::Fixed(inputs) => {
                for slot in 0..inputs as usize {
                    let input = func.resolve(node.args[slot]);
                    func.nodes[index].args[slot] = input;
                    state.uses[input as usize] += 1;
                }
            }
            Shape::Variadic => {
                let start = node.args[0] as usize;
                for slot in start..start + node.args[1] as usize {
                    let input = func.resolve(func.operands[slot]);
                    func.operands[slot] = input;
                    state.uses[input as usize] += 1;
                }
            }
        }
    }

    fold_bswaps(func, state);

    // Dead code: pure nodes without uses.
    state.worklist.clear();
    for index in 0..count {
        // NB: Unused results of calls stay, since they tell how the call returns its results.
        let node = &func.nodes[index];
        if state.uses[index] == 0 && !state.dead[index] && node.effect() == Effect::Pure && node.op != Op::CallResult {
            state.worklist.push(index as Value);
        }
    }
    while let Some(value) = state.worklist.pop() {
        if state.dead[value as usize] {
            continue;
        }
        state.dead[value as usize] = true;
        for input_index in 0..func.inputs(value).len() {
            let input = func.inputs(value)[input_index];
            let uses = &mut state.uses[input as usize];
            *uses -= 1;
            let input_node = &func.nodes[input as usize];
            if *uses == 0 && input_node.effect() == Effect::Pure && input_node.op != Op::CallResult {
                state.worklist.push(input);
            }
        }
    }

    // Forwarded and dead phis leave their blocks.
    for block in 0..func.blocks.len() {
        let mut previous = NONE;
        let mut phi = func.blocks[block].first_phi;
        while phi != NONE {
            let next = func.nodes[phi as usize].args[2];
            if state.dead[phi as usize] {
                if previous == NONE {
                    func.blocks[block].first_phi = next;
                } else {
                    func.nodes[previous as usize].args[2] = next;
                }
            } else {
                previous = phi;
            }
            phi = next;
        }
    }

    fuse_branches(func, state);
    fuse_selects(func, state);
    if cfg!(target_arch = "aarch64") {
        fuse_check_base(func, state);
    }
}

/// A select of integers on a comparison, an `eqz` or an `and` that only selects use, in the same block, compares (or
/// tests) itself, so that it becomes a compare and a conditional move.
fn fuse_selects(func: &mut Func, state: &mut Liveliness) {
    let fusable = |func: &Func, state: &Liveliness, block_start: u32, value: usize| {
        let node = func.nodes[value];
        let condition = node.args[0];
        node.op == Op::Select
            && !state.dead[value]
            && !node.ty.uses_xmm()
            && (block_start..value as Value).contains(&condition)
            && matches!(func.nodes[condition as usize].op, Op::Compare | Op::And | Op::Eqz)
    };
    // NB: `worklist` counts the selects of each condition here.
    let count = func.nodes.len();
    state.worklist.clear();
    state.worklist.resize(count, 0);
    for block in &func.blocks {
        for value in block.start as usize..block.end as usize {
            if fusable(func, state, block.start, value) {
                state.worklist[func.nodes[value].args[0] as usize] += 1;
            }
        }
    }
    for block in 0..func.blocks.len() {
        let block_start = func.blocks[block].start;
        for value in block_start as usize..func.blocks[block].end as usize {
            if fusable(func, state, block_start, value) {
                fuse_select(func, state, block_start, value);
            }
        }
    }
    state.worklist.clear();
}

fn fuse_select(func: &mut Func, state: &mut Liveliness, block_start: Value, value: usize) {
    {
        let node = func.nodes[value];
        let [condition, if_true, if_false] = node.args;
        if state.worklist[condition as usize] != state.uses[condition as usize] {
            return;
        }
        let condition_node = func.nodes[condition as usize];
        let mut tested_and = NONE;
        let (flags, lhs, rhs) = match condition_node.op {
            Op::Compare => (condition_node.flags, condition_node.args[0], condition_node.args[1]),
            Op::And => (
                SELECT_TEST | IntCondition::Ne as u8,
                condition_node.args[0],
                condition_node.args[1],
            ),
            _ => {
                let operand = condition_node.args[0];
                let operand_node = func.nodes[operand as usize];
                // NB: An `and` from another block stays, so that only its result lives up to the select.
                if operand_node.op == Op::And
                    && state.uses[operand as usize] == 1
                    && (block_start..condition).contains(&operand)
                {
                    tested_and = operand;
                    (
                        SELECT_TEST | IntCondition::Eq as u8,
                        operand_node.args[0],
                        operand_node.args[1],
                    )
                } else {
                    let zero = if operand_node.ty.is_64() {
                        Node::new(Op::Const64, operand_node.ty, 0, [0, 0, 0])
                    } else {
                        Node::new(Op::Const32, Type::I32, 0, [0, 0, 0])
                    };
                    func.nodes.push(zero);
                    state.dead.push(false);
                    state.uses.push(0);
                    (IntCondition::Eq as u8, operand, func.nodes.len() as Value - 1)
                }
            }
        };
        let start = func.operands.len() as Value;
        func.operands.extend_from_slice(&[if_false, lhs, rhs, if_true]);
        func.nodes[value] = Node::new(Op::SelectCompare, node.ty, flags, [start, 4, 0]);
        state.uses[lhs as usize] += 1;
        state.uses[rhs as usize] += 1;
        // The condition goes once its last select reads its inputs instead.
        state.uses[condition as usize] -= 1;
        state.worklist[condition as usize] -= 1;
        if state.uses[condition as usize] == 0 {
            state.dead[condition as usize] = true;
            let dying = if tested_and != NONE {
                state.dead[tested_and as usize] = true;
                state.uses[tested_and as usize] = 0;
                tested_and
            } else {
                condition
            };
            for index in 0..func.inputs(dying).len() {
                let input = func.inputs(dying)[index];
                state.uses[input as usize] -= 1;
            }
        }
    }
}

/// A branch on a comparison that only it uses, in the same block, compares itself.
fn fuse_branches(func: &mut Func, state: &mut Liveliness) {
    for block in 0..func.blocks.len() {
        let terminator = func.blocks[block].end - 1;
        let node = func.nodes[terminator as usize];
        if node.op != Op::Branch {
            continue;
        }
        let condition = node.args[0];
        let condition_node = func.nodes[condition as usize];
        let in_block = condition >= func.blocks[block].start && condition < terminator;
        if !in_block || state.uses[condition as usize] != 1 {
            continue;
        }
        let fused = match condition_node.op {
            Op::Compare => Node::new(
                Op::BranchCompare,
                Type::None,
                condition_node.flags,
                [condition_node.args[0], condition_node.args[1], 0],
            ),
            Op::FloatCompare => Node::new(
                Op::BranchFloatCompare,
                Type::None,
                condition_node.flags,
                [condition_node.args[0], condition_node.args[1], 0],
            ),
            Op::Eqz => {
                let operand = condition_node.args[0];
                let ty = func.nodes[operand as usize].ty;
                let zero = if ty.is_64() {
                    Node::new(Op::Const64, ty, 0, [0, 0, 0])
                } else {
                    Node::new(Op::Const32, Type::I32, 0, [0, 0, 0])
                };
                func.nodes.push(zero);
                state.dead.push(false);
                state.uses.push(1);
                let zero = func.nodes.len() as Value - 1;
                Node::new(
                    Op::BranchCompare,
                    Type::None,
                    IntCondition::Eq as u8,
                    [operand, zero, 0],
                )
            }
            _ => continue,
        };
        func.nodes[terminator as usize] = fused;
        // The comparison's inputs are now the branch's.
        state.dead[condition as usize] = true;
        state.uses[condition as usize] = 0;
    }
}

/// Rewrites 32- and 64-bit byte-swap trees (`Or`/`Xor` combinations of byte-aligned shifts, rotates, and byte masks)
/// into `Op::Bswap`, leaving dead intermediates for the DCE pass.
fn fold_bswaps(func: &mut Func, state: &mut Liveliness) {
    let count = func.nodes.len();
    for index in 0..count {
        if state.dead[index] || state.uses[index] == 0 {
            continue;
        }
        let node = func.nodes[index];
        if !matches!(node.op, Op::Or | Op::Xor) || !matches!(node.ty, Type::I32 | Type::I64) {
            continue;
        }
        let (a0, a1) = (node.args[0], node.args[1]);
        let (n0, n1) = (&func.nodes[a0 as usize], &func.nodes[a1 as usize]);
        if n0.constant().is_some() || n1.constant().is_some() {
            continue;
        }
        let is_bswap_op = |op: Op| matches!(op, Op::Shl | Op::ShrU | Op::Rotl | Op::Rotr | Op::And | Op::Or | Op::Xor);
        if !is_bswap_op(n0.op) && !is_bswap_op(n1.op) {
            continue;
        }

        let ty = node.ty;
        let n_bytes = if ty == Type::I64 { 8 } else { 4 };
        let mut candidates = [NONE; 4];
        let mut candidate_count = 0usize;
        collect_bswap_sources(func, a0, ty, 4, &mut candidates, &mut candidate_count);
        collect_bswap_sources(func, a1, ty, 4, &mut candidates, &mut candidate_count);

        for &src in &candidates[..candidate_count] {
            let mut budget = 32u8;
            let Some(lanes) = eval_bswap_bytes(func, index as Value, src, ty, n_bytes, 8, &mut budget) else {
                continue;
            };
            if (0..n_bytes).all(|i| lanes[i] == (1u8 << (n_bytes - 1 - i))) {
                func.nodes[index] = Node::new(Op::Bswap, ty, 0, [src, 0, 0]);
                state.uses[a0 as usize] -= 1;
                state.uses[a1 as usize] -= 1;
                state.uses[src as usize] += 1;
                break;
            }
        }
    }
}

fn push_bswap_candidate(candidates: &mut [Value; 4], count: &mut usize, value: Value) {
    if *count >= candidates.len() || candidates[..*count].contains(&value) {
        return;
    }
    candidates[*count] = value;
    *count += 1;
}

fn collect_bswap_sources(
    func: &Func,
    value: Value,
    ty: Type,
    depth: u8,
    candidates: &mut [Value; 4],
    count: &mut usize,
) {
    if depth == 0 || *count >= candidates.len() {
        return;
    }
    let node = &func.nodes[value as usize];
    if node.ty != ty {
        return;
    }
    match node.op {
        Op::Shl | Op::ShrU | Op::Rotl | Op::Rotr => {
            if func.nodes[node.args[1] as usize].constant().is_some() {
                let src = node.args[0];
                if func.nodes[src as usize].ty == ty && func.nodes[src as usize].constant().is_none() {
                    push_bswap_candidate(candidates, count, src);
                }
                collect_bswap_sources(func, src, ty, depth - 1, candidates, count);
            }
        }
        Op::And => {
            for side in [0, 1] {
                if func.nodes[node.args[side ^ 1] as usize].constant().is_some() {
                    let src = node.args[side];
                    if func.nodes[src as usize].ty == ty && func.nodes[src as usize].constant().is_none() {
                        push_bswap_candidate(candidates, count, src);
                    }
                    collect_bswap_sources(func, src, ty, depth - 1, candidates, count);
                    break;
                }
            }
        }
        Op::Or | Op::Xor => {
            collect_bswap_sources(func, node.args[0], ty, depth - 1, candidates, count);
            collect_bswap_sources(func, node.args[1], ty, depth - 1, candidates, count);
        }
        _ => {}
    }
}

/// Evaluates `value` as a byte-lane expression in terms of `src`'s bytes (`1 << i` for byte `i` of `src`, 0 for zero).
fn eval_bswap_bytes(
    func: &Func,
    value: Value,
    src: Value,
    ty: Type,
    n_bytes: usize,
    depth: u8,
    budget: &mut u8,
) -> Option<[u8; 8]> {
    if value == src {
        let mut identity = [0u8; 8];
        for (i, lane) in identity[..n_bytes].iter_mut().enumerate() {
            *lane = 1u8 << i;
        }
        return Some(identity);
    }
    if depth == 0 || *budget == 0 {
        return None;
    }
    *budget -= 1;

    let node = &func.nodes[value as usize];
    if node.ty != ty {
        return None;
    }
    match node.op {
        Op::And => {
            let (other, mask) = if let Some(c) = func.nodes[node.args[1] as usize].constant() {
                (node.args[0], c)
            } else if let Some(c) = func.nodes[node.args[0] as usize].constant() {
                (node.args[1], c)
            } else {
                return None;
            };
            let mut lanes = eval_bswap_bytes(func, other, src, ty, n_bytes, depth - 1, budget)?;
            for (i, lane) in lanes[..n_bytes].iter_mut().enumerate() {
                match (mask >> (i * 8)) & 0xff {
                    0x00 => *lane = 0,
                    0xff => {}
                    _ => return None,
                }
            }
            Some(lanes)
        }
        Op::Shl | Op::ShrU | Op::Rotl | Op::Rotr => {
            let shift = func.nodes[node.args[1] as usize].constant()?;
            let bits = (shift as usize) & (n_bytes * 8 - 1);
            if !bits.is_multiple_of(8) {
                return None;
            }
            let k = bits / 8;
            let input = eval_bswap_bytes(func, node.args[0], src, ty, n_bytes, depth - 1, budget)?;
            let mut out = [0u8; 8];
            match node.op {
                Op::Shl => {
                    for i in k..n_bytes {
                        out[i] = input[i - k];
                    }
                }
                Op::ShrU => {
                    for i in 0..(n_bytes - k) {
                        out[i] = input[i + k];
                    }
                }
                Op::Rotl => {
                    for i in 0..n_bytes {
                        out[i] = input[(i + n_bytes - k) % n_bytes];
                    }
                }
                Op::Rotr => {
                    for i in 0..n_bytes {
                        out[i] = input[(i + k) % n_bytes];
                    }
                }
                _ => unreachable!(),
            }
            Some(out)
        }
        Op::Xor => {
            let a = eval_bswap_bytes(func, node.args[0], src, ty, n_bytes, depth - 1, budget)?;
            let b = eval_bswap_bytes(func, node.args[1], src, ty, n_bytes, depth - 1, budget)?;
            let mut out = [0u8; 8];
            for i in 0..n_bytes {
                out[i] = a[i] ^ b[i];
            }
            Some(out)
        }
        Op::Or => {
            let a = eval_bswap_bytes(func, node.args[0], src, ty, n_bytes, depth - 1, budget)?;
            let b = eval_bswap_bytes(func, node.args[1], src, ty, n_bytes, depth - 1, budget)?;
            let mut out = [0u8; 8];
            for i in 0..n_bytes {
                if a[i] != 0 && b[i] != 0 {
                    return None;
                }
                out[i] = a[i] | b[i];
            }
            Some(out)
        }
        _ => None,
    }
}

/// Folds `CheckIndex` + entry-value `base` into `CheckBase` when every use of the checked index is a memory access
/// sharing the same entry-value base and at least one has a nonzero offset. On AArch64, this turns `add x17, idx, #off`
/// + `ldr/str [base, x17]` into a single `ldr/str [ptr, #off]` for struct/context accesses.
fn fuse_check_base(func: &mut Func, state: &mut Liveliness) {
    let count = func.nodes.len();
    let mut mem_uses = vec![0u32; count];
    let mut mem_base = vec![NONE; count];
    let mut has_nonzero_offset = vec![false; count];
    const CONFLICT: Value = NONE - 1;

    for index in 0..count {
        if state.dead[index] {
            continue;
        }
        let node = func.nodes[index];
        let (base, idx, offset) = match node.op {
            Op::Load | Op::VectorLoad => (node.args[0], node.args[1], node.args[2]),
            Op::Store => {
                let ops = &func.operands[node.args[0] as usize..];
                (ops[0], ops[1], node.args[2])
            }
            _ => continue,
        };
        if (idx as usize) >= count || func.nodes[idx as usize].op != Op::CheckIndex {
            continue;
        }
        let c = idx as usize;
        mem_uses[c] += 1;
        if mem_base[c] == NONE {
            mem_base[c] = base;
        } else if mem_base[c] != base {
            mem_base[c] = CONFLICT;
        }
        if offset != 0 {
            has_nonzero_offset[c] = true;
        }
    }

    let mut converted = vec![false; count];
    let mut any_converted = false;
    for c in 0..count {
        if state.dead[c] || state.uses[c] == 0 || mem_uses[c] != state.uses[c] || !has_nonzero_offset[c] {
            continue;
        }
        let base = mem_base[c];
        if (base as usize) >= count || !func.nodes[base as usize].op.is_entry_value() {
            continue;
        }
        let old = func.nodes[c];
        func.nodes[c] = Node::new(Op::CheckBase, Type::Pointer, 0, [base, old.args[0], old.args[1]]);
        state.uses[base as usize] += 1;
        converted[c] = true;
        any_converted = true;
    }

    if !any_converted {
        return;
    }

    let zero = func.nodes.len() as Value;
    func.nodes.push(Node::new(Op::Const32, Type::I32, 0, [0, 0, 0]));
    state.dead.push(false);
    state.uses.push(0);

    for index in 0..count {
        if state.dead[index] {
            continue;
        }
        let node = func.nodes[index];
        match node.op {
            Op::Load | Op::VectorLoad => {
                let idx = node.args[1];
                if (idx as usize) < count && converted[idx as usize] {
                    let base = node.args[0];
                    func.nodes[index].args[0] = idx;
                    func.nodes[index].args[1] = zero;
                    state.uses[base as usize] -= 1;
                    state.uses[zero as usize] += 1;
                }
            }
            Op::Store => {
                let start = node.args[0] as usize;
                let idx = func.operands[start + 1];
                if (idx as usize) < count && converted[idx as usize] {
                    let base = func.operands[start];
                    func.operands[start] = idx;
                    func.operands[start + 1] = zero;
                    state.uses[base as usize] -= 1;
                    state.uses[zero as usize] += 1;
                }
            }
            _ => {}
        }
    }
}
