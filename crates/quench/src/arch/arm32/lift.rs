//! ARMv6K + Thumb-1 + VFPv2 -> flat basic-block micro-IR lifter for Quench Stage 2.
//!
//! Lifts a single [`discover::Function`] into self-contained per-block SSA [`IrOp`]s
//! inside a reusable [`IrArena`], matching Stage 1 (`emit_x64` / `emit_a64`) semantics
//! across ARM, Thumb-1, and VFPv2 edge cases.
//!
//! ## `guest_to_block` keying convention
//! Because a single [`discover::Function`] has one [`Mode`], `arena.guest_to_block` stores
//! `(guest_addr, block_id)` using the raw aligned instruction address (without the Thumb
//! bit) for every guest block header (each address in `func.labels`, plus any continuation
//! block opened immediately after an `IrOp::Interpret` mid-block). Entries are sorted by
//! `guest_addr`. Synthetic diamond micro-blocks (`then_bb` / `cont_bb`) and any entry
//! trampoline block are omitted from `guest_to_block`.
//!
//! `arena.entry_guest_pc` is set to `entry`, `arena.entry_thumb` to `func.mode == Mode::Thumb`,
//! `arena.func_idx` to `func_idx`, and `arena.is_entry` to `func.labels.contains(&entry)`.

use crate::arch::arm32::discover::{self, decode_thumb, key, Mode};
use crate::binary::Segment;
use crate::ir::{
    AluOp, FlagMask, FpBinOp, FpCvtKind, FpMlaOp, FpUnaryOp, GuestReg, IrArena, IrCond, IrOp,
    IrWidth, SatOp, ShiftKind, VReg, NO_PAGE_GROUP,
};
use crate::runtime::{CompileOptions, MemoryMode};

/// Returns `true` iff starting at `entry` in `insns`, up to 16 contiguous straight-line
/// flag-neutral instructions reach an unconditional full-`NZCV` writer before any flag read,
/// branch, call, or non-fallthrough instruction.
pub(crate) fn fn_kills_flags_on_entry(
    text: &Segment,
    entry: u32,
    mode: Mode,
    insns: &[u32],
) -> bool {
    let Ok(start_idx) = insns.binary_search(&entry) else {
        return false;
    };
    let mut expected = entry;
    for &addr in &insns[start_idx..insns.len().min(start_idx + 16)] {
        if addr != expected {
            return false;
        }
        match mode {
            Mode::Arm => {
                let Some(op) = text.read32(addr) else {
                    return false;
                };
                if (op >> 28) != 0xE {
                    return false;
                }
                let group = (op >> 25) & 7;
                match group {
                    0b000 | 0b001 => {
                        if group == 0b000 && (op & 0x90) == 0x90 {
                            return false;
                        }
                        if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
                            return false;
                        }
                        let opcode = (op >> 21) & 0xF;
                        let s = (op & (1 << 20)) != 0;
                        let rd = (op >> 12) & 0xF;
                        let cmp = (8..=11).contains(&opcode);
                        if rd == 15 && !cmp {
                            return false;
                        }
                        // Reject carry-reading opcodes (ADC/SBC/RSC) and RRX shifts.
                        if matches!(opcode, 5..=7) {
                            return false;
                        }
                        if group == 0b000
                            && (op & (1 << 4)) == 0
                            && ((op >> 5) & 3) == 3
                            && ((op >> 7) & 0x1F) == 0
                        {
                            return false;
                        }
                        if s {
                            return matches!(opcode, 2..=4 | 10 | 11);
                        }
                        // Non-S data processing with Rd != 15 preserves NZCV.
                        expected = addr.wrapping_add(4);
                    }
                    0b010 | 0b011 => {
                        if group == 0b011 && (op & (1 << 4)) != 0 {
                            return false;
                        }
                        let rn = (op >> 16) & 0xF;
                        let rd = (op >> 12) & 0xF;
                        let pre = (op & (1 << 24)) != 0;
                        let wb = !pre || (op & (1 << 21)) != 0;
                        let load = (op & (1 << 20)) != 0;
                        if (wb && rn == 15) || (load && rd == 15) {
                            return false;
                        }
                        if group == 0b011 && ((op >> 5) & 3) == 3 && ((op >> 7) & 0x1F) == 0 {
                            return false;
                        }
                        expected = addr.wrapping_add(4);
                    }
                    0b100 => {
                        let rn = (op >> 16) & 0xF;
                        let load = (op & (1 << 20)) != 0;
                        let list = op & 0xFFFF;
                        if (op & (1 << 22)) != 0 || rn == 15 || (load && (list & (1 << 15)) != 0) {
                            return false;
                        }
                        expected = addr.wrapping_add(4);
                    }
                    _ => return false,
                }
            }
            Mode::Thumb => {
                let Some(hw) = text.read16(addr) else {
                    return false;
                };
                // Thumb-1 unconditional full-NZCV writers: CMP #imm8, ADDS/SUBS imm8, ADDS/SUBS imm3/reg.
                if (hw & 0xF800) == 0x2800
                    || (hw & 0xF000) == 0x3000
                    || (hw & 0xF800) == 0x1800
                    || (hw & 0xFFC0) == 0x4280
                    || (hw & 0xFFC0) == 0x42C0
                {
                    return true;
                }
                // Flag-neutral: PUSH {rlist} (no PC/LR trap needed), ADD/SUB sp, MOV high-reg (Rd != 15).
                if (hw & 0xFE00) == 0xB400
                    || (hw & 0xFF00) == 0xB000
                    || ((hw & 0xFF00) == 0x4600 && ((hw & 7) | ((hw >> 4) & 8)) != 15)
                {
                    expected = addr.wrapping_add(2);
                } else {
                    return false;
                }
            }
        }
    }
    false
}

/// Lifts a discovered ARM32/Thumb-1 function into flat basic-block micro-IR in `arena`.
pub fn lift_function(
    entry: u32,
    func: &discover::Function,
    func_idx: u32,
    text: &Segment,
    known_entries: &impl Fn(u32) -> bool,
    options: CompileOptions,
    arena: &mut IrArena,
) {
    lift_function_with_kills_flags(
        entry,
        func,
        func_idx,
        text,
        known_entries,
        &|_| false,
        options,
        arena,
    );
}

/// Reusable scratch buffers for [`lift_function_with_scratch`] to avoid per-function heap churn.
#[derive(Default)]
pub(crate) struct LiftScratch {
    labels: Vec<u32>,
    label_to_block: Vec<(u32, u32)>,
    patches: Vec<PendingPatch>,
}

impl LiftScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn clear(&mut self) {
        self.labels.clear();
        self.label_to_block.clear();
        self.patches.clear();
    }
}

/// Like [`lift_function`], but marks direct calls whose callees unconditionally overwrite
/// `NZCV` on entry before reading flags so callers skip dead flag packing.
#[allow(clippy::too_many_arguments)]
pub fn lift_function_with_kills_flags(
    entry: u32,
    func: &discover::Function,
    func_idx: u32,
    text: &Segment,
    known_entries: &impl Fn(u32) -> bool,
    callee_kills_flags: &impl Fn(u32) -> bool,
    options: CompileOptions,
    arena: &mut IrArena,
) {
    let mut scratch = LiftScratch::new();
    lift_function_with_scratch(
        entry,
        func,
        func_idx,
        text,
        known_entries,
        callee_kills_flags,
        options,
        arena,
        &mut scratch,
    );
}

/// Like [`lift_function_with_kills_flags`], reusing caller-owned [`LiftScratch`] buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lift_function_with_scratch(
    entry: u32,
    func: &discover::Function,
    func_idx: u32,
    text: &Segment,
    known_entries: &impl Fn(u32) -> bool,
    callee_kills_flags: &impl Fn(u32) -> bool,
    options: CompileOptions,
    arena: &mut IrArena,
    scratch: &mut LiftScratch,
) {
    arena.clear();
    scratch.clear();
    let thumb = func.mode == Mode::Thumb;
    arena.entry_guest_pc = entry;
    arena.entry_thumb = thumb;
    arena.func_idx = func_idx;
    arena.is_entry = func.labels.contains(&entry);

    let insns = &func.instructions;
    if insns.is_empty() {
        let opcode = if thumb {
            text.read16(entry).map_or(0, |h| h as u32)
        } else {
            text.read32(entry).unwrap_or(0)
        };
        let b0 = arena.begin_block(entry, thumb);
        if options.emit_stale_checks {
            arena.push_op(IrOp::StaleCheck { guest_pc: entry });
        }
        arena.push_op(IrOp::Interpret { guest_pc: entry, opcode });
        arena.end_block(b0);
        return;
    }

    // Only treat a label as an internal branch target if it actually appears in `insns`,
    // ensuring every deferred `Branch`/`BranchCond` patch resolves cleanly.
    let mut ci = 0usize;
    scratch.labels.reserve(func.labels.len());
    for &lbl in &func.labels {
        while ci < insns.len() && insns[ci] < lbl {
            ci += 1;
        }
        if ci < insns.len() && insns[ci] == lbl {
            scratch.labels.push(lbl);
            ci += 1;
        }
    }

    let mut lifter = Lifter {
        mode: func.mode,
        thumb,
        text,
        known_entries,
        callee_kills_flags,
        options,
        labels: &mut scratch.labels,
        label_to_block: &mut scratch.label_to_block,
        patches: &mut scratch.patches,
        cur_block: 0,
        block_open: false,
        cur_budget_op: None,
        cur_block_insns: 0,
        last_was_interpret: false,
    };

    let mut stale_emitted = false;
    let entry_is_label = lifter.has_label(entry);
    if entry_is_label && insns[0] != entry {
        let tramp = lifter.begin_synthetic_block(arena, entry);
        if options.emit_stale_checks {
            arena.push_op(IrOp::StaleCheck { guest_pc: entry });
            stale_emitted = true;
        }
        lifter.emit_local_branch(arena, entry);
        arena.end_block(tramp);
    }

    let mut lbl_cursor = 0usize;
    let mut i = 0usize;
    while i < insns.len() {
        let addr = insns[i];
        while lbl_cursor < lifter.labels.len() && lifter.labels[lbl_cursor] < addr {
            lbl_cursor += 1;
        }
        let is_label = lbl_cursor < lifter.labels.len() && lifter.labels[lbl_cursor] == addr;
        let force_post_interpret = lifter.last_was_interpret && !is_label;
        lifter.last_was_interpret = false;

        if is_label || (!lifter.block_open && (i == 0 || force_post_interpret)) {
            if lifter.block_open {
                lifter.emit_local_branch(arena, addr);
                lifter.close_block(arena);
            }
            lifter.finalize_budget(arena);
            let bid = arena.begin_block(addr, thumb);
            if is_label {
                lifter.label_to_block.push((addr, bid));
            }
            lifter.cur_block = bid;
            lifter.block_open = true;
            if addr == entry && !stale_emitted && options.emit_stale_checks {
                arena.push_op(IrOp::StaleCheck { guest_pc: entry });
                stale_emitted = true;
            }
            if options.emit_budget_checks {
                let b_idx = arena.ops.len();
                arena.push_op(IrOp::BudgetCheck { guest_pc: addr, count: 0 });
                lifter.cur_budget_op = Some(b_idx);
                lifter.cur_block_insns = 0;
            }
        } else if !lifter.block_open {
            // Unreachable tail after an unconditional terminator with no incoming label.
            i += 1;
            continue;
        }

        let (op_opt, second, size) = if thumb {
            let op16 = text.read16(addr);
            let sec16 = addr.checked_add(2).and_then(|n| text.read16(n));
            let sz = op16.map_or(2, |h| decode_thumb(h, sec16, addr).1);
            (op16.map(|h| h as u32), sec16.unwrap_or(0) as u32, sz)
        } else {
            (text.read32(addr), 0u32, 4u32)
        };

        lifter.cur_block_insns = lifter.cur_block_insns.saturating_add(1);
        let next_addr = addr.wrapping_add(size);

        let fell_through = if let Some(op) = op_opt {
            let next_is_label = i + 1 < insns.len()
                && insns[i + 1] == next_addr
                && lifter.has_label(next_addr);
            if thumb {
                lifter.lower_thumb(arena, addr, op, second, next_is_label)
            } else {
                lifter.lower_arm(arena, addr, op, next_is_label)
            }
        } else {
            lifter.emit_interpret(arena, addr, 0);
            lifter.last_was_interpret = true;
            false
        };

        if !fell_through {
            if lifter.block_open {
                lifter.close_block(arena);
            }
            // Note: if `lower_arm` emitted `Interpret` inside a conditional diamond `then_bb`,
            // `cont_bb` stays open and `last_was_interpret` remains `false`.
            if lifter.last_was_interpret {
                lifter.finalize_budget(arena);
            }
        } else if i + 1 < insns.len() && insns[i + 1] != next_addr {
            // Non-contiguous fallthrough inside `insns`: jump to `next_addr` explicitly.
            lifter.emit_jump(arena, next_addr, thumb);
            lifter.close_block(arena);
        }

        i += 1;
    }

    if lifter.block_open {
        let last_addr = insns[insns.len() - 1];
        let fallthrough = if thumb {
            let op16 = text.read16(last_addr);
            let sec16 = last_addr.checked_add(2).and_then(|n| text.read16(n));
            let sz = op16.map_or(2, |h| decode_thumb(h, sec16, last_addr).1);
            last_addr.wrapping_add(sz)
        } else {
            last_addr.wrapping_add(4)
        };
        lifter.emit_jump(arena, fallthrough, thumb);
        lifter.close_block(arena);
    }
    lifter.finalize_budget(arena);

    // Resolve all deferred guest-label branch targets.
    for patch in lifter.patches.iter() {
        let Ok(pos) = lifter
            .label_to_block
            .binary_search_by_key(&patch.target_pc, |&(pc, _)| pc)
        else {
            panic!(
                "ARM32 lifter internal error: unresolved local label 0x{:08X} in func 0x{:08X}",
                patch.target_pc, entry
            );
        };
        let target_bid = lifter.label_to_block[pos].1;
        match &mut arena.ops[patch.op_idx] {
            IrOp::Branch { target_block } => *target_block = target_bid,
            IrOp::BranchCond { target_block, fallthrough_block, .. } => {
                if patch.is_fallthrough {
                    *fallthrough_block = target_bid;
                } else {
                    *target_block = target_bid;
                }
            }
            other => panic!("ARM32 lifter internal error: bad patch op {other:?}"),
        }
    }

    arena.guest_to_block.sort_unstable_by_key(|&(pc, _)| pc);
}

#[derive(Clone, Copy)]
struct PendingPatch {
    op_idx: usize,
    target_pc: u32,
    is_fallthrough: bool,
}

struct Lifter<'a, 's, F, K> {
    mode: Mode,
    thumb: bool,
    text: &'a Segment,
    known_entries: &'a F,
    callee_kills_flags: &'a K,
    options: CompileOptions,
    labels: &'s mut Vec<u32>,
    label_to_block: &'s mut Vec<(u32, u32)>,
    patches: &'s mut Vec<PendingPatch>,
    cur_block: u32,
    block_open: bool,
    cur_budget_op: Option<usize>,
    cur_block_insns: u32,
    last_was_interpret: bool,
}

impl<F: Fn(u32) -> bool, K: Fn(u32) -> bool> Lifter<'_, '_, F, K> {
    #[inline]
    fn has_label(&self, addr: u32) -> bool {
        self.labels.binary_search(&addr).is_ok()
    }

    #[inline]
    fn begin_synthetic_block(&self, arena: &mut IrArena, guest_pc: u32) -> u32 {
        let saved = arena.guest_to_block.len();
        let bid = arena.begin_block(guest_pc, self.thumb);
        arena.guest_to_block.truncate(saved);
        bid
    }

    #[inline]
    fn close_block(&mut self, arena: &mut IrArena) {
        if self.block_open {
            arena.end_block(self.cur_block);
            self.block_open = false;
        }
    }

    #[inline]
    fn finalize_budget(&mut self, arena: &mut IrArena) {
        if let Some(op_idx) = self.cur_budget_op.take() {
            if let IrOp::BudgetCheck { count, .. } = &mut arena.ops[op_idx] {
                *count = self.cur_block_insns.max(1);
            }
        }
        self.cur_block_insns = 0;
    }

    #[inline]
    fn emit_const32(&self, arena: &mut IrArena, val: u32) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::Const { dst, val: val as u64, width: IrWidth::W32 });
        dst
    }

    #[inline]
    fn emit_const64(&self, arena: &mut IrArena, val: u64) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::Const { dst, val, width: IrWidth::W64 });
        dst
    }

    #[inline]
    fn read_gpr(&self, arena: &mut IrArena, reg: u32, pc_val: u32) -> VReg {
        if reg == 15 {
            self.emit_const32(arena, pc_val)
        } else {
            let dst = arena.alloc_vreg();
            arena.push_op(IrOp::ReadGuestGpr { dst, reg: GuestReg(reg as u8) });
            dst
        }
    }

    #[inline]
    fn write_gpr(&self, arena: &mut IrArena, reg: u32, src: VReg) {
        debug_assert!(reg < 15);
        arena.push_op(IrOp::WriteGuestGpr { reg: GuestReg(reg as u8), src });
    }

    #[inline]
    fn read_fp(&self, arena: &mut IrArena, reg: u8, double: bool) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::ReadGuestFp { dst, reg, double });
        dst
    }

    #[inline]
    fn write_fp(&self, arena: &mut IrArena, reg: u8, src: VReg, double: bool) {
        arena.push_op(IrOp::WriteGuestFp { reg, src, double });
    }

    #[inline]
    fn read_flags(&self, arena: &mut IrArena) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::ReadGuestFlags { dst });
        dst
    }

    #[inline]
    fn alu(
        &self,
        arena: &mut IrArena,
        op: AluOp,
        lhs: VReg,
        rhs: VReg,
        width: IrWidth,
        set_flags: FlagMask,
    ) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::Alu { dst, op, lhs, rhs, width, set_flags });
        dst
    }

    #[inline]
    fn alu_imm(
        &self,
        arena: &mut IrArena,
        op: AluOp,
        lhs: VReg,
        imm: i32,
        width: IrWidth,
        set_flags: FlagMask,
    ) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::AluImm { dst, op, lhs, imm, width, set_flags });
        dst
    }

    #[inline]
    fn shift_imm(
        &self,
        arena: &mut IrArena,
        kind: ShiftKind,
        src: VReg,
        amount: u8,
        width: IrWidth,
        set_flags: FlagMask,
    ) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::ShiftImm { dst, kind, src, amount, width, set_flags });
        dst
    }

    #[inline]
    fn emit_test_nz(&self, arena: &mut IrArena, val: VReg) {
        arena.push_op(IrOp::Alu {
            dst: VReg::NONE,
            op: AluOp::Test,
            lhs: val,
            rhs: val,
            width: IrWidth::W32,
            set_flags: FlagMask::NZ,
        });
    }

    #[inline]
    fn emit_load(
        &self,
        arena: &mut IrArena,
        base: VReg,
        disp: i32,
        width: IrWidth,
        signed: bool,
    ) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::Load {
            dst,
            base,
            disp,
            width,
            signed,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
        dst
    }

    #[inline]
    fn emit_store(&self, arena: &mut IrArena, base: VReg, disp: i32, src: VReg, width: IrWidth) {
        arena.push_op(IrOp::Store {
            base,
            disp,
            src,
            width,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
    }

    #[inline]
    fn emit_load_fp(&self, arena: &mut IrArena, base: VReg, disp: i32, double: bool) -> VReg {
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::LoadFp {
            dst,
            base,
            disp,
            double,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
        dst
    }

    #[inline]
    fn emit_store_fp(&self, arena: &mut IrArena, base: VReg, disp: i32, src: VReg, double: bool) {
        arena.push_op(IrOp::StoreFp {
            base,
            disp,
            src,
            double,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
    }

    #[inline]
    fn emit_local_branch(&mut self, arena: &mut IrArena, target_pc: u32) {
        let op_idx = arena.ops.len();
        arena.push_op(IrOp::Branch { target_block: 0 });
        self.patches.push(PendingPatch { op_idx, target_pc, is_fallthrough: false });
    }

    #[inline]
    fn emit_interpret(&mut self, arena: &mut IrArena, guest_pc: u32, opcode: u32) -> bool {
        arena.push_op(IrOp::Interpret { guest_pc, opcode });
        self.last_was_interpret = true;
        false
    }

    #[inline]
    fn emit_svc(&mut self, arena: &mut IrArena, next_pc: u32, imm: u32) -> bool {
        arena.push_op(IrOp::Svc { next_pc, imm });
        false
    }

    fn emit_call(&mut self, arena: &mut IrArena, link: u32, target: u32, callee_thumb: bool) {
        let caller_thumb = (link & 1) != 0;
        let lr_val = self.emit_const32(arena, link);
        self.write_gpr(arena, 14, lr_val);
        let t_key = key(target, if callee_thumb { Mode::Thumb } else { Mode::Arm });
        if (self.known_entries)(t_key) {
            let kills = (self.callee_kills_flags)(t_key);
            arena.push_op(IrOp::CallDirect {
                target_key: t_key,
                link_pc: link,
                caller_thumb,
                callee_thumb,
                callee_kills_flags: kills,
            });
        } else {
            let tv = self.emit_const32(arena, target | (callee_thumb as u32));
            arena.push_op(IrOp::CallIndirect { target: tv, link_pc: link, caller_thumb });
        }
    }

    fn emit_external_jump(&mut self, arena: &mut IrArena, target: u32, target_thumb: bool) {
        let caller_thumb = self.mode == Mode::Thumb;
        let t_key = key(target, if target_thumb { Mode::Thumb } else { Mode::Arm });
        if target_thumb != caller_thumb {
            arena.push_op(IrOp::WriteGuestThumb { thumb: target_thumb });
        }
        if (self.known_entries)(t_key) {
            arena.push_op(IrOp::TailJumpDirect { target_key: t_key, target_thumb });
        } else {
            let aligned = if target_thumb { target | 1 } else { target & !3 };
            let tv = self.emit_const32(arena, aligned);
            arena.push_op(IrOp::JumpIndirect { target: tv });
        }
    }

    fn emit_jump(&mut self, arena: &mut IrArena, target: u32, target_thumb: bool) -> bool {
        let same_mode =
            (target_thumb && self.mode == Mode::Thumb) || (!target_thumb && self.mode == Mode::Arm);
        if same_mode && self.has_label(target) {
            self.emit_local_branch(arena, target);
            return false;
        }
        self.emit_external_jump(arena, target, target_thumb);
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_cond_branch(
        &mut self,
        arena: &mut IrArena,
        addr: u32,
        next_addr: u32,
        cond: IrCond,
        target: u32,
        target_thumb: bool,
        next_is_label: bool,
    ) -> bool {
        let same_mode =
            (target_thumb && self.mode == Mode::Thumb) || (!target_thumb && self.mode == Mode::Arm);
        if same_mode && self.has_label(target) {
            if next_is_label {
                let op_idx = arena.ops.len();
                arena.push_op(IrOp::BranchCond {
                    cond,
                    target_block: 0,
                    fallthrough_block: 0,
                });
                self.patches.push(PendingPatch { op_idx, target_pc: target, is_fallthrough: false });
                self.patches.push(PendingPatch {
                    op_idx,
                    target_pc: next_addr,
                    is_fallthrough: true,
                });
                self.close_block(arena);
                return false;
            }
            let br_idx = arena.ops.len();
            arena.push_op(IrOp::BranchCond {
                cond,
                target_block: 0,
                fallthrough_block: 0,
            });
            self.patches.push(PendingPatch {
                op_idx: br_idx,
                target_pc: target,
                is_fallthrough: false,
            });
            self.close_block(arena);
            let cont_bb = self.begin_synthetic_block(arena, next_addr);
            if let IrOp::BranchCond { fallthrough_block, .. } = &mut arena.ops[br_idx] {
                *fallthrough_block = cont_bb;
            }
            self.cur_block = cont_bb;
            self.block_open = true;
            return true;
        }

        let br_idx = arena.ops.len();
        arena.push_op(IrOp::BranchCond {
            cond,
            target_block: 0,
            fallthrough_block: 0,
        });
        self.close_block(arena);

        let then_bb = self.begin_synthetic_block(arena, addr);
        self.cur_block = then_bb;
        self.block_open = true;
        self.emit_external_jump(arena, target, target_thumb);
        self.close_block(arena);

        if let IrOp::BranchCond { target_block, .. } = &mut arena.ops[br_idx] {
            *target_block = then_bb;
        }
        if next_is_label {
            if let IrOp::BranchCond { fallthrough_block, .. } = &mut arena.ops[br_idx] {
                *fallthrough_block = 0;
            }
            self.patches.push(PendingPatch {
                op_idx: br_idx,
                target_pc: next_addr,
                is_fallthrough: true,
            });
            return false;
        }

        let cont_bb = self.begin_synthetic_block(arena, next_addr);
        if let IrOp::BranchCond { fallthrough_block, .. } = &mut arena.ops[br_idx] {
            *fallthrough_block = cont_bb;
        }
        self.cur_block = cont_bb;
        self.block_open = true;
        true
    }

    fn emit_return_to_vreg(&mut self, arena: &mut IrArena, target: VReg) -> bool {
        arena.push_op(IrOp::Return { target });
        false
    }

    fn emit_jump_to_vreg(&mut self, arena: &mut IrArena, target: VReg) -> bool {
        arena.push_op(IrOp::JumpIndirect { target });
        false
    }

    /// Evaluates ARM immediate-shifted register offset for loads/stores (never sets flags).
    fn emit_mem_shifted_reg(&self, arena: &mut IrArena, op: u32, pc8: u32) -> VReg {
        let rm = self.read_gpr(arena, op & 0xF, pc8);
        let kind = (op >> 5) & 3;
        let amt = ((op >> 7) & 0x1F) as u8;
        match (kind, amt) {
            (0, 0) => rm,
            (0, n) => self.shift_imm(arena, ShiftKind::Lsl, rm, n, IrWidth::W32, FlagMask::NONE),
            (1, 0) => self.emit_const32(arena, 0),
            (1, n) => self.shift_imm(arena, ShiftKind::Lsr, rm, n, IrWidth::W32, FlagMask::NONE),
            (2, 0) => self.shift_imm(arena, ShiftKind::Asr, rm, 31, IrWidth::W32, FlagMask::NONE),
            (2, n) => self.shift_imm(arena, ShiftKind::Asr, rm, n, IrWidth::W32, FlagMask::NONE),
            (_, 0) => {
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::Rrx {
                    dst,
                    src: rm,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                dst
            }
            (_, n) => self.shift_imm(arena, ShiftKind::Ror, rm, n, IrWidth::W32, FlagMask::NONE),
        }
    }

    /// Sets `ctx.q = 1` if `val64` does not fit in signed 32 bits, preserving `NZCV`,
    /// and returns `val64 as u32`.
    fn emit_accumulate_q(&self, arena: &mut IrArena, val64: VReg) -> VReg {
        let trunc32 = arena.alloc_vreg();
        arena.push_op(IrOp::Extend {
            dst: trunc32,
            src: val64,
            from: IrWidth::W32,
            to: IrWidth::W32,
            signed: false,
        });
        let sext64 = arena.alloc_vreg();
        arena.push_op(IrOp::Extend {
            dst: sext64,
            src: trunc32,
            from: IrWidth::W32,
            to: IrWidth::W64,
            signed: true,
        });
        let saved_flags = self.read_flags(arena);
        let q_old = arena.alloc_vreg();
        arena.push_op(IrOp::ReadGuestQ { dst: q_old });
        let one = self.emit_const32(arena, 1);
        arena.push_op(IrOp::Alu {
            dst: VReg::NONE,
            op: AluOp::Cmp,
            lhs: sext64,
            rhs: val64,
            width: IrWidth::W64,
            set_flags: FlagMask::NZCV,
        });
        let q_new = arena.alloc_vreg();
        arena.push_op(IrOp::Select {
            dst: q_new,
            cond: IrCond::Ne,
            true_val: one,
            false_val: q_old,
            width: IrWidth::W32,
        });
        arena.push_op(IrOp::WriteGuestQ { src: q_new });
        arena.push_op(IrOp::WriteGuestFlags { src: saved_flags, mask: FlagMask::NZCV });
        trunc32
    }

    /// Saturates `val` to `bits` (`signed` or `unsigned`), handling `USAT`/`USAT16` with
    /// `bits == 0` without violating `verify_ir`'s `1..=32` invariant on `IrOp::Saturate`.
    fn emit_saturate_bits(
        &self,
        arena: &mut IrArena,
        val: VReg,
        bits: u32,
        unsigned: bool,
    ) -> VReg {
        if unsigned && bits == 0 {
            let saved_flags = self.read_flags(arena);
            let q_old = arena.alloc_vreg();
            arena.push_op(IrOp::ReadGuestQ { dst: q_old });
            let zero = self.emit_const32(arena, 0);
            let one = self.emit_const32(arena, 1);
            arena.push_op(IrOp::Alu {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: val,
                rhs: zero,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let q_new = arena.alloc_vreg();
            arena.push_op(IrOp::Select {
                dst: q_new,
                cond: IrCond::Ne,
                true_val: one,
                false_val: q_old,
                width: IrWidth::W32,
            });
            arena.push_op(IrOp::WriteGuestQ { src: q_new });
            arena.push_op(IrOp::WriteGuestFlags { src: saved_flags, mask: FlagMask::NZCV });
            return zero;
        }
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::Saturate {
            dst,
            op: if unsigned { SatOp::USat } else { SatOp::SSat },
            lhs: val,
            rhs: VReg::NONE,
            width_bits: bits as u8,
        });
        dst
    }

    // -----------------------------------------------------------------------
    // ARMv6K Instruction Lowering
    // -----------------------------------------------------------------------

    fn lower_arm(&mut self, arena: &mut IrArena, a: u32, op: u32, next_is_label: bool) -> bool {
        let cond_raw = op >> 28;
        if cond_raw == 0xF {
            return self.arm_unconditional(arena, a, op);
        }
        if cond_raw == 0xE {
            return self.arm_body(arena, a, op);
        }
        let cond = IrCond::from_u32(cond_raw).unwrap();
        let next_addr = a.wrapping_add(4);

        // Conditional local/external branch `B<cond> target`.
        if (op >> 25) & 7 == 0b101 && (op & (1 << 24)) == 0 {
            let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
            let target = a.wrapping_add(8).wrapping_add(s24 << 2);
            return self.emit_cond_branch(arena, a, next_addr, cond, target, false, next_is_label);
        }

        // Branchless `IrOp::Select` for pure `S=0`, `Rd != 15`, non-reg-shift ARM data processing.
        if self.try_arm_select_dp(arena, a, op, cond) {
            return true;
        }

        // Conditional hint/NOP (`MSR` with `bit 21 == 1` and `mask == 0`).
        if (op >> 25) & 7 == 0b001
            && (op >> 23) & 3 == 0b10
            && (op & (1 << 20)) == 0
            && (op & (1 << 21)) != 0
            && ((op >> 16) & 0xF) == 0
        {
            return true;
        }

        // General conditional ARM instruction via diamond micro-blocks (`then_bb` / `cont_bb`).
        // The `last_was_interpret` flag is scoped to `then_bb` so an interpreted conditional
        // instruction still falls through cleanly on the false edge.
        let br_idx = arena.ops.len();
        arena.push_op(IrOp::BranchCond { cond, target_block: 0, fallthrough_block: 0 });
        self.close_block(arena);

        let saved_interpret = self.last_was_interpret;
        self.last_was_interpret = false;
        let then_bb = self.begin_synthetic_block(arena, a);
        self.cur_block = then_bb;
        self.block_open = true;
        let then_falls_through = self.arm_body(arena, a, op);
        self.last_was_interpret = saved_interpret;

        let then_br_idx = if then_falls_through && self.block_open {
            let idx = arena.ops.len();
            arena.push_op(IrOp::Branch { target_block: 0 });
            Some(idx)
        } else {
            None
        };
        self.close_block(arena);

        if let IrOp::BranchCond { target_block, .. } = &mut arena.ops[br_idx] {
            *target_block = then_bb;
        }

        if next_is_label {
            if let Some(idx) = then_br_idx {
                self.patches.push(PendingPatch {
                    op_idx: idx,
                    target_pc: next_addr,
                    is_fallthrough: false,
                });
            }
            self.patches.push(PendingPatch {
                op_idx: br_idx,
                target_pc: next_addr,
                is_fallthrough: true,
            });
            return false;
        }

        let cont_bb = self.begin_synthetic_block(arena, next_addr);
        if let Some(idx) = then_br_idx {
            if let IrOp::Branch { target_block } = &mut arena.ops[idx] {
                *target_block = cont_bb;
            }
        }
        if let IrOp::BranchCond { fallthrough_block, .. } = &mut arena.ops[br_idx] {
            *fallthrough_block = cont_bb;
        }
        self.cur_block = cont_bb;
        self.block_open = true;
        true
    }

    fn try_arm_select_dp(&self, arena: &mut IrArena, a: u32, op: u32, cond: IrCond) -> bool {
        let group = (op >> 25) & 7;
        let is_imm = group == 0b001;
        let is_imm_shift_reg = group == 0b000 && (op & 0x90) != 0x90 && (op & (1 << 4)) == 0;
        if !is_imm && !is_imm_shift_reg {
            return false;
        }
        if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
            return false;
        }
        let set_flags = (op & (1 << 20)) != 0;
        let opcode = (op >> 21) & 0xF;
        let rd = (op >> 12) & 0xF;
        if set_flags || (8..=11).contains(&opcode) || rd == 15 {
            return false;
        }
        let rn = (op >> 16) & 0xF;
        let pc8 = a.wrapping_add(8);
        let new_val = if is_imm {
            let imm = (op & 0xFF).rotate_right(((op >> 8) & 0xF) * 2);
            match opcode {
                13 => self.emit_const32(arena, imm),
                15 => self.emit_const32(arena, !imm),
                _ => {
                    let lhs = self.read_gpr(arena, rn, pc8);
                    match opcode {
                        0 => self.alu_imm(arena, AluOp::And, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        1 => self.alu_imm(arena, AluOp::Xor, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        2 => self.alu_imm(arena, AluOp::Sub, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        3 => self.alu_imm(arena, AluOp::Rsb, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        4 => self.alu_imm(arena, AluOp::Add, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        5 => self.alu_imm(arena, AluOp::Adc, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        6 => self.alu_imm(arena, AluOp::Sbc, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        7 => self.alu_imm(arena, AluOp::Rsc, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        12 => self.alu_imm(arena, AluOp::Or, lhs, imm as i32, IrWidth::W32, FlagMask::NONE),
                        14 => self.alu_imm(arena, AluOp::And, lhs, (!imm) as i32, IrWidth::W32, FlagMask::NONE),
                        _ => return false,
                    }
                }
            }
        } else {
            let rhs = self.emit_mem_shifted_reg(arena, op, pc8);
            match opcode {
                13 => rhs,
                15 => self.alu(arena, AluOp::Not, rhs, VReg::NONE, IrWidth::W32, FlagMask::NONE),
                _ => {
                    let lhs = self.read_gpr(arena, rn, pc8);
                    let aop = match opcode {
                        0 => AluOp::And,
                        1 => AluOp::Xor,
                        2 => AluOp::Sub,
                        3 => AluOp::Rsb,
                        4 => AluOp::Add,
                        5 => AluOp::Adc,
                        6 => AluOp::Sbc,
                        7 => AluOp::Rsc,
                        12 => AluOp::Or,
                        14 => AluOp::Bic,
                        _ => return false,
                    };
                    self.alu(arena, aop, lhs, rhs, IrWidth::W32, FlagMask::NONE)
                }
            }
        };
        let old_val = self.read_gpr(arena, rd, pc8);
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::Select {
            dst,
            cond,
            true_val: new_val,
            false_val: old_val,
            width: IrWidth::W32,
        });
        self.write_gpr(arena, rd, dst);
        true
    }

    fn arm_exclusive(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        let rm = op & 0xF;
        let rn = (op >> 16) & 0xF;
        let size = (op >> 21) & 3;
        let load = (op & (1 << 20)) != 0;
        if rd == 15 || (size == 0b01 && (if load { rd } else { rm }) >= 14) {
            return self.emit_interpret(arena, a, op);
        }

        let pc8 = a.wrapping_add(8);
        if load {
            let addr = self.read_gpr(arena, rn, pc8);
            arena.push_op(IrOp::SetExclusive { addr });
            match size {
                0b00 => {
                    let v = arena.alloc_vreg();
                    arena.push_op(IrOp::Load {
                        dst: v,
                        base: addr,
                        disp: 0,
                        width: IrWidth::W32,
                        signed: false,
                        big_endian: false,
                        page_group: NO_PAGE_GROUP,
                    });
                    self.write_gpr(arena, rd, v);
                }
                0b01 => {
                    let v0 = arena.alloc_vreg();
                    arena.push_op(IrOp::Load {
                        dst: v0,
                        base: addr,
                        disp: 0,
                        width: IrWidth::W32,
                        signed: false,
                        big_endian: false,
                        page_group: NO_PAGE_GROUP,
                    });
                    self.write_gpr(arena, rd, v0);
                    let addr4 = arena.alloc_vreg();
                    arena.push_op(IrOp::AluImm {
                        dst: addr4,
                        op: AluOp::Add,
                        lhs: addr,
                        imm: 4,
                        width: IrWidth::W32,
                        set_flags: FlagMask::NONE,
                    });
                    let v1 = arena.alloc_vreg();
                    arena.push_op(IrOp::Load {
                        dst: v1,
                        base: addr4,
                        disp: 0,
                        width: IrWidth::W32,
                        signed: false,
                        big_endian: false,
                        page_group: NO_PAGE_GROUP,
                    });
                    self.write_gpr(arena, rd + 1, v1);
                }
                0b10 => {
                    let v = arena.alloc_vreg();
                    arena.push_op(IrOp::Load {
                        dst: v,
                        base: addr,
                        disp: 0,
                        width: IrWidth::W8,
                        signed: false,
                        big_endian: false,
                        page_group: NO_PAGE_GROUP,
                    });
                    self.write_gpr(arena, rd, v);
                }
                _ => {
                    let v = arena.alloc_vreg();
                    arena.push_op(IrOp::Load {
                        dst: v,
                        base: addr,
                        disp: 0,
                        width: IrWidth::W16,
                        signed: false,
                        big_endian: false,
                        page_group: NO_PAGE_GROUP,
                    });
                    self.write_gpr(arena, rd, v);
                }
            }
            return true;
        }

        // STREX* / STREXD / STREXB / STREXH: check-and-clear monitor without touching CPSR.NZCV.
        let addr = self.read_gpr(arena, rn, pc8);
        let ok = arena.alloc_vreg();
        arena.push_op(IrOp::CheckAndClearExclusive { dst: ok, addr });
        let br_idx = arena.ops.len();
        arena.push_op(IrOp::BranchZero {
            src: ok,
            invert: false,
            width: IrWidth::W32,
            target_block: 0,
            fallthrough_block: 0,
        });
        self.close_block(arena);

        let store_bb = self.begin_synthetic_block(arena, a);
        self.cur_block = store_bb;
        self.block_open = true;
        let s_addr = self.read_gpr(arena, rn, pc8);
        let val0 = self.read_gpr(arena, rm, pc8);
        match size {
            0b00 => arena.push_op(IrOp::Store {
                base: s_addr,
                disp: 0,
                src: val0,
                width: IrWidth::W32,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            }),
            0b01 => {
                let val1 = self.read_gpr(arena, rm + 1, pc8);
                arena.push_op(IrOp::Store {
                    base: s_addr,
                    disp: 0,
                    src: val0,
                    width: IrWidth::W32,
                    big_endian: false,
                    page_group: NO_PAGE_GROUP,
                });
                let addr4 = arena.alloc_vreg();
                arena.push_op(IrOp::AluImm {
                    dst: addr4,
                    op: AluOp::Add,
                    lhs: s_addr,
                    imm: 4,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                arena.push_op(IrOp::Store {
                    base: addr4,
                    disp: 0,
                    src: val1,
                    width: IrWidth::W32,
                    big_endian: false,
                    page_group: NO_PAGE_GROUP,
                });
            }
            0b10 => arena.push_op(IrOp::Store {
                base: s_addr,
                disp: 0,
                src: val0,
                width: IrWidth::W8,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            }),
            _ => arena.push_op(IrOp::Store {
                base: s_addr,
                disp: 0,
                src: val0,
                width: IrWidth::W16,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            }),
        }
        let zero = self.emit_const32(arena, 0);
        self.write_gpr(arena, rd, zero);
        let store_br_idx = arena.ops.len();
        arena.push_op(IrOp::Branch { target_block: 0 });
        self.close_block(arena);

        let fail_bb = self.begin_synthetic_block(arena, a);
        self.cur_block = fail_bb;
        self.block_open = true;
        let one = self.emit_const32(arena, 1);
        self.write_gpr(arena, rd, one);
        let fail_br_idx = arena.ops.len();
        arena.push_op(IrOp::Branch { target_block: 0 });
        self.close_block(arena);

        let done_bb = self.begin_synthetic_block(arena, a);
        self.cur_block = done_bb;
        self.block_open = true;
        if let IrOp::BranchZero { target_block, fallthrough_block, .. } = &mut arena.ops[br_idx] {
            *target_block = fail_bb;
            *fallthrough_block = store_bb;
        }
        if let IrOp::Branch { target_block } = &mut arena.ops[store_br_idx] {
            *target_block = done_bb;
        }
        if let IrOp::Branch { target_block } = &mut arena.ops[fail_br_idx] {
            *target_block = done_bb;
        }
        true
    }

    fn arm_unconditional(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        if op & 0xFE00_0000 == 0xFA00_0000 {
            let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
            let offset = (s24 << 2) | (((op >> 24) & 1) << 1);
            self.emit_call(arena, a.wrapping_add(4), a.wrapping_add(8).wrapping_add(offset) & !1, true);
            return true;
        }
        if op & 0xFFF0_00F0 == 0xF570_0010 {
            arena.push_op(IrOp::ClearExclusive);
            return true;
        }
        if matches!((op >> 25) & 7, 0b010 | 0b011) {
            return true; // PLD / memory barriers (matches Stage 1)
        }
        self.emit_interpret(arena, a, op)
    }

    fn arm_body(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        match (op >> 25) & 7 {
            0b000 => self.arm_register_space(arena, a, op),
            0b001 if (op >> 23) & 3 == 0b10 && (op & (1 << 20)) == 0 => {
                if (op & (1 << 21)) != 0 && ((op >> 16) & 0xF) == 0 {
                    true // NOP / yield / hints
                } else {
                    self.arm_status_register(arena, a, op)
                }
            }
            0b001 => self.arm_data_processing(arena, a, op),
            0b010 => self.arm_single_transfer(arena, a, op),
            0b011 if (op & 0x10) != 0 => self.arm_media(arena, a, op),
            0b011 => self.arm_single_transfer(arena, a, op),
            0b100 => self.arm_block_transfer(arena, a, op),
            0b101 => {
                let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
                let target = a.wrapping_add(8).wrapping_add(s24 << 2);
                if (op & (1 << 24)) != 0 {
                    self.emit_call(arena, a.wrapping_add(4), target, false);
                    true
                } else {
                    self.emit_jump(arena, target, false)
                }
            }
            0b110 => self.vfp_load_store(arena, a, op),
            0b111 if (op & (1 << 24)) != 0 => self.emit_svc(arena, a.wrapping_add(4), op & 0x00FF_FFFF),
            0b111 if (op & 0x10) != 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
                self.vfp_register_transfer(arena, a, op)
            }
            0b111 if (op & 0x10) != 0 => {
                let rd = (op >> 12) & 0xF;
                let data_cache = (op & 0x0FFF_0F10) == 0x0E07_0F10 && !matches!(op & 0xF, 5 | 7 | 13);
                if (op & 0x0FFF_0FFF) == 0x0E1D_0F70 && rd != 15 {
                    let tls = arena.alloc_vreg();
                    arena.push_op(IrOp::ReadGuestTls { dst: tls });
                    self.write_gpr(arena, rd, tls);
                    true
                } else if data_cache {
                    true
                } else {
                    self.emit_interpret(arena, a, op)
                }
            }
            _ => self.vfp_data_processing(arena, a, op),
        }
    }

    fn arm_register_space(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        if (op & 0x90) == 0x90 {
            if ((op >> 5) & 3) != 0 {
                return self.arm_extra_transfer(arena, a, op);
            }
            if (op & (1 << 24)) != 0 {
                return if (op & (1 << 23)) != 0 {
                    self.arm_exclusive(arena, a, op)
                } else {
                    self.arm_swap(arena, a, op)
                };
            }
            return match (op >> 21) & 7 {
                0b000 | 0b001 => self.arm_multiply(arena, a, op),
                0b010 | 0b100..=0b111 => self.arm_multiply_long(arena, a, op),
                _ => self.emit_interpret(arena, a, op),
            };
        }
        if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
            return match (op >> 4) & 0xF {
                0b0000 => self.arm_status_register(arena, a, op),
                0b0001 if ((op >> 21) & 3) == 0b11 => {
                    let rd = (op >> 12) & 0xF;
                    if rd == 15 {
                        return self.emit_interpret(arena, a, op);
                    }
                    let src = self.read_gpr(arena, op & 0xF, a.wrapping_add(8));
                    let dst = arena.alloc_vreg();
                    arena.push_op(IrOp::Clz { dst, src, width: IrWidth::W32 });
                    self.write_gpr(arena, rd, dst);
                    true
                }
                0b0001 | 0b0011 => self.arm_branch_exchange(arena, a, op),
                0b0101 => self.arm_saturating(arena, a, op),
                kind if (kind & 0b1001) == 0b1000 => self.arm_halfword_multiply(arena, a, op),
                _ => self.emit_interpret(arena, a, op),
            };
        }
        self.arm_data_processing(arena, a, op)
    }

    fn arm_status_register(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        if (op & (1 << 22)) != 0 {
            return self.emit_interpret(arena, a, op);
        }
        if (op & (1 << 21)) == 0 {
            // MRS Rd, CPSR
            let rd = (op >> 12) & 0xF;
            if rd == 15 {
                return self.emit_interpret(arena, a, op);
            }
            let flags = self.read_flags(arena);
            let mode_bits = self.alu_imm(arena, AluOp::Or, flags, 0x1F, IrWidth::W32, FlagMask::NONE);
            let q_raw = arena.alloc_vreg();
            arena.push_op(IrOp::ReadGuestQ { dst: q_raw });
            let q_bit = self.alu_imm(arena, AluOp::And, q_raw, 1, IrWidth::W32, FlagMask::NONE);
            let q_sh = self.shift_imm(arena, ShiftKind::Lsl, q_bit, 27, IrWidth::W32, FlagMask::NONE);
            let with_q = self.alu(arena, AluOp::Or, mode_bits, q_sh, IrWidth::W32, FlagMask::NONE);
            let ge_raw = arena.alloc_vreg();
            arena.push_op(IrOp::ReadGuestGe { dst: ge_raw });
            let ge_mask = self.alu_imm(arena, AluOp::And, ge_raw, 0xF, IrWidth::W32, FlagMask::NONE);
            let ge_sh = self.shift_imm(arena, ShiftKind::Lsl, ge_mask, 16, IrWidth::W32, FlagMask::NONE);
            let res = self.alu(arena, AluOp::Or, with_q, ge_sh, IrWidth::W32, FlagMask::NONE);
            self.write_gpr(arena, rd, res);
            return true;
        }
        let mask = (op >> 16) & 0xF;
        if (mask & 0b0011) != 0 {
            return self.emit_interpret(arena, a, op);
        }
        let val = if (op & (1 << 25)) != 0 {
            let imm = (op & 0xFF).rotate_right(((op >> 8) & 0xF) * 2);
            self.emit_const32(arena, imm)
        } else {
            self.read_gpr(arena, op & 0xF, a.wrapping_add(8))
        };
        if (mask & 0b1000) != 0 {
            arena.push_op(IrOp::WriteGuestFlags { src: val, mask: FlagMask::NZCV });
            let q_sh = self.shift_imm(arena, ShiftKind::Lsr, val, 27, IrWidth::W32, FlagMask::NONE);
            let q_val = self.alu_imm(arena, AluOp::And, q_sh, 1, IrWidth::W32, FlagMask::NONE);
            arena.push_op(IrOp::WriteGuestQ { src: q_val });
        }
        if (mask & 0b0100) != 0 {
            let ge_sh = self.shift_imm(arena, ShiftKind::Lsr, val, 16, IrWidth::W32, FlagMask::NONE);
            let ge_val = self.alu_imm(arena, AluOp::And, ge_sh, 0xF, IrWidth::W32, FlagMask::NONE);
            arena.push_op(IrOp::WriteGuestGe { src: ge_val });
        }
        true
    }

    /// Evaluates ARM register/shifted-register operand; writes carry to CPSR `C` iff `write_carry`.
    fn emit_arm_shifter_reg(
        &self,
        arena: &mut IrArena,
        a: u32,
        op: u32,
        write_carry: bool,
    ) -> VReg {
        let rm_idx = op & 0xF;
        let kind = (op >> 5) & 3;
        let carry_mask = if write_carry { FlagMask::C } else { FlagMask::NONE };

        if (op & (1 << 4)) != 0 {
            // Register-specified shift: ARM reads PC as `a + 12` for Rm, Rs, and Rn.
            let pc12 = a.wrapping_add(12);
            let rm = self.read_gpr(arena, rm_idx, pc12);
            let rs = self.read_gpr(arena, (op >> 8) & 0xF, pc12);
            let skind = match kind {
                0 => ShiftKind::Lsl,
                1 => ShiftKind::Lsr,
                2 => ShiftKind::Asr,
                _ => ShiftKind::Ror,
            };
            let dst = arena.alloc_vreg();
            arena.push_op(IrOp::ShiftCarry {
                dst,
                kind: skind,
                src: rm,
                amount: rs,
                width: IrWidth::W32,
                set_flags: carry_mask,
            });
            return dst;
        }

        let rm = self.read_gpr(arena, rm_idx, a.wrapping_add(8));
        let amt = ((op >> 7) & 0x1F) as u8;
        match (kind, amt) {
            (0, 0) => rm, // LSL #0 preserves C
            (0, n) => self.shift_imm(arena, ShiftKind::Lsl, rm, n, IrWidth::W32, carry_mask),
            (1, 0) => {
                // LSR #32 -> 0, carry = bit 31 of Rm (via LSR #1 on (rm >> 31)).
                if write_carry {
                    let b31 =
                        self.shift_imm(arena, ShiftKind::Lsr, rm, 31, IrWidth::W32, FlagMask::NONE);
                    let _ = self.shift_imm(arena, ShiftKind::Lsr, b31, 1, IrWidth::W32, FlagMask::C);
                }
                self.emit_const32(arena, 0)
            }
            (1, n) => self.shift_imm(arena, ShiftKind::Lsr, rm, n, IrWidth::W32, carry_mask),
            (2, 0) => {
                // ASR #32 -> sign-mask, carry = bit 31 of Rm.
                if write_carry {
                    let b31 =
                        self.shift_imm(arena, ShiftKind::Lsr, rm, 31, IrWidth::W32, FlagMask::NONE);
                    let _ = self.shift_imm(arena, ShiftKind::Lsr, b31, 1, IrWidth::W32, FlagMask::C);
                }
                self.shift_imm(arena, ShiftKind::Asr, rm, 31, IrWidth::W32, FlagMask::NONE)
            }
            (2, n) => self.shift_imm(arena, ShiftKind::Asr, rm, n, IrWidth::W32, carry_mask),
            (_, 0) => {
                // RRX: `(old_c << 31) | (rm >> 1)`, carry_out = `rm & 1`.
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::Rrx {
                    dst,
                    src: rm,
                    width: IrWidth::W32,
                    set_flags: carry_mask,
                });
                dst
            }
            (_, n) => self.shift_imm(arena, ShiftKind::Ror, rm, n, IrWidth::W32, carry_mask),
        }
    }

    fn arm_data_processing(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let opcode = (op >> 21) & 0xF;
        let set_flags = (op & (1 << 20)) != 0;
        let rn = (op >> 16) & 0xF;
        let rd = (op >> 12) & 0xF;
        let compare = (8..=11).contains(&opcode);
        if set_flags && rd == 15 && !compare {
            return self.emit_interpret(arena, a, op);
        }
        let is_imm = (op & (1 << 25)) != 0;
        let register_shift = !is_imm && (op & (1 << 4)) != 0;
        let logical = matches!(opcode, 0 | 1 | 8 | 9 | 12..=15);
        let pc_rn = if register_shift {
            a.wrapping_add(12)
        } else {
            a.wrapping_add(8)
        };
        let nz_mask = if set_flags { FlagMask::NZ } else { FlagMask::NONE };
        let nzcv_mask = if set_flags { FlagMask::NZCV } else { FlagMask::NONE };

        let result_opt = if is_imm {
            let rotate = ((op >> 8) & 0xF) * 2;
            let imm = (op & 0xFF).rotate_right(rotate);
            let res = match opcode {
                0 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::And, lhs, imm as i32, IrWidth::W32, nz_mask))
                }
                1 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::Xor, lhs, imm as i32, IrWidth::W32, nz_mask))
                }
                2 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::Sub, lhs, imm as i32, IrWidth::W32, nzcv_mask))
                }
                3 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::Rsb, lhs, imm as i32, IrWidth::W32, nzcv_mask))
                }
                4 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::Add, lhs, imm as i32, IrWidth::W32, nzcv_mask))
                }
                5 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::Adc, lhs, imm as i32, IrWidth::W32, nzcv_mask))
                }
                6 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::Sbc, lhs, imm as i32, IrWidth::W32, nzcv_mask))
                }
                7 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::Rsc, lhs, imm as i32, IrWidth::W32, nzcv_mask))
                }
                8 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Test,
                        lhs,
                        imm: imm as i32,
                        width: IrWidth::W32,
                        set_flags: nz_mask,
                    });
                    None
                }
                9 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Teq,
                        lhs,
                        imm: imm as i32,
                        width: IrWidth::W32,
                        set_flags: nz_mask,
                    });
                    None
                }
                10 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Cmp,
                        lhs,
                        imm: imm as i32,
                        width: IrWidth::W32,
                        set_flags: nzcv_mask,
                    });
                    None
                }
                11 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Cmn,
                        lhs,
                        imm: imm as i32,
                        width: IrWidth::W32,
                        set_flags: nzcv_mask,
                    });
                    None
                }
                12 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::Or, lhs, imm as i32, IrWidth::W32, nz_mask))
                }
                13 => {
                    let v = self.emit_const32(arena, imm);
                    if set_flags {
                        self.emit_test_nz(arena, v);
                    }
                    Some(v)
                }
                14 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu_imm(arena, AluOp::And, lhs, (!imm) as i32, IrWidth::W32, nz_mask))
                }
                _ => {
                    let v = self.emit_const32(arena, !imm);
                    if set_flags {
                        self.emit_test_nz(arena, v);
                    }
                    Some(v)
                }
            };
            // Emit SetCarry AFTER AluImm { set_flags: NZ } so C is cleanly updated.
            if set_flags && logical && rotate != 0 {
                arena.push_op(IrOp::SetCarry { val: (imm >> 31) != 0 });
            }
            res
        } else {
            let rhs = self.emit_arm_shifter_reg(arena, a, op, set_flags && logical);
            match opcode {
                0 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::And, lhs, rhs, IrWidth::W32, nz_mask))
                }
                1 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Xor, lhs, rhs, IrWidth::W32, nz_mask))
                }
                2 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Sub, lhs, rhs, IrWidth::W32, nzcv_mask))
                }
                3 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Rsb, lhs, rhs, IrWidth::W32, nzcv_mask))
                }
                4 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Add, lhs, rhs, IrWidth::W32, nzcv_mask))
                }
                5 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Adc, lhs, rhs, IrWidth::W32, nzcv_mask))
                }
                6 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Sbc, lhs, rhs, IrWidth::W32, nzcv_mask))
                }
                7 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Rsc, lhs, rhs, IrWidth::W32, nzcv_mask))
                }
                8 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    arena.push_op(IrOp::Alu {
                        dst: VReg::NONE,
                        op: AluOp::Test,
                        lhs,
                        rhs,
                        width: IrWidth::W32,
                        set_flags: nz_mask,
                    });
                    None
                }
                9 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    arena.push_op(IrOp::Alu {
                        dst: VReg::NONE,
                        op: AluOp::Teq,
                        lhs,
                        rhs,
                        width: IrWidth::W32,
                        set_flags: nz_mask,
                    });
                    None
                }
                10 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    arena.push_op(IrOp::Alu {
                        dst: VReg::NONE,
                        op: AluOp::Cmp,
                        lhs,
                        rhs,
                        width: IrWidth::W32,
                        set_flags: nzcv_mask,
                    });
                    None
                }
                11 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    arena.push_op(IrOp::Alu {
                        dst: VReg::NONE,
                        op: AluOp::Cmn,
                        lhs,
                        rhs,
                        width: IrWidth::W32,
                        set_flags: nzcv_mask,
                    });
                    None
                }
                12 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Or, lhs, rhs, IrWidth::W32, nz_mask))
                }
                13 => {
                    if set_flags {
                        self.emit_test_nz(arena, rhs);
                    }
                    Some(rhs)
                }
                14 => {
                    let lhs = self.read_gpr(arena, rn, pc_rn);
                    Some(self.alu(arena, AluOp::Bic, lhs, rhs, IrWidth::W32, nz_mask))
                }
                _ => {
                    let v = self.alu(arena, AluOp::Not, rhs, VReg::NONE, IrWidth::W32, FlagMask::NONE);
                    if set_flags {
                        self.emit_test_nz(arena, v);
                    }
                    Some(v)
                }
            }
        };

        let Some(res) = result_opt else {
            return true;
        };
        if rd != 15 {
            self.write_gpr(arena, rd, res);
            return true;
        }
        // Non-interworking ARM PC write clears low 2 bits so Thumb stays 0.
        let aligned = self.alu_imm(arena, AluOp::And, res, !3u32 as i32, IrWidth::W32, FlagMask::NONE);
        if opcode == 13 && (op & 0x0200_0FFF) == 14 {
            self.emit_return_to_vreg(arena, aligned)
        } else {
            self.emit_jump_to_vreg(arena, aligned)
        }
    }

    fn arm_single_transfer(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rn = (op >> 16) & 0xF;
        let rd = (op >> 12) & 0xF;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let byte = (op & (1 << 22)) != 0;
        let writeback = !pre || (op & (1 << 21)) != 0;
        let load = (op & (1 << 20)) != 0;
        if writeback && rn == 15 {
            return self.emit_interpret(arena, a, op);
        }

        let reg_offset = (op & (1 << 25)) != 0;
        let pc8 = a.wrapping_add(8);

        // PC-relative literal folding from mapped immutable `.text` only.
        if self.options.fold_text_literals && load && rn == 15 && pre && !writeback && !reg_offset {
            let imm = op & 0xFFF;
            let lit = if up { pc8.wrapping_add(imm) } else { pc8.wrapping_sub(imm) };
            let folded = if byte {
                self.text.read8(lit).map(|v| v as u32)
            } else if lit >= self.text.base
                && lit.checked_add(4).is_some_and(|end| end <= self.text.end())
            {
                self.text.read32(lit)
            } else {
                None
            };
            if let Some(val) = folded {
                if rd == 15 {
                    let thumb = (val & 1) != 0;
                    let target = val & if thumb { !1 } else { !3 };
                    return self.emit_jump(arena, target, thumb);
                }
                let cv = self.emit_const32(arena, val);
                self.write_gpr(arena, rd, cv);
                return true;
            }
        }

        let base = self.read_gpr(arena, rn, pc8);
        let width = if byte { IrWidth::W8 } else { IrWidth::W32 };
        if !pre && !reg_offset {
            // Sink post-indexed immediate writeback computation past the memory op so `wb` can
            // coalesce directly into `rn` without keeping both old and new bases live.
            let imm = op & 0xFFF;
            let delta = if up { imm as i32 } else { (imm as i32).wrapping_neg() };
            if load {
                let val = self.emit_load(arena, base, 0, width, false);
                if rn != rd {
                    let wb = if delta == 0 {
                        base
                    } else {
                        self.alu_imm(arena, AluOp::Add, base, delta, IrWidth::W32, FlagMask::NONE)
                    };
                    self.write_gpr(arena, rn, wb);
                }
                if rd == 15 {
                    let pop = rn == 13 && up && imm == 4;
                    return if pop {
                        self.emit_return_to_vreg(arena, val)
                    } else {
                        self.emit_jump_to_vreg(arena, val)
                    };
                }
                self.write_gpr(arena, rd, val);
            } else {
                // ARM STR/STRB reads PC as `a + 12` when Rd == 15.
                let src = self.read_gpr(arena, rd, a.wrapping_add(12));
                self.emit_store(arena, base, 0, src, width);
                let wb = if delta == 0 {
                    base
                } else {
                    self.alu_imm(arena, AluOp::Add, base, delta, IrWidth::W32, FlagMask::NONE)
                };
                self.write_gpr(arena, rn, wb);
            }
            return true;
        }

        let (eff_base, eff_disp, wb_val) = if reg_offset {
            let off = self.emit_mem_shifted_reg(arena, op, pc8);
            let aop = if up { AluOp::Add } else { AluOp::Sub };
            let updated = self.alu(arena, aop, base, off, IrWidth::W32, FlagMask::NONE);
            if pre {
                (updated, 0, writeback.then_some(updated))
            } else {
                (base, 0, Some(updated))
            }
        } else {
            let imm = op & 0xFFF;
            let delta = if up { imm as i32 } else { (imm as i32).wrapping_neg() };
            if pre && !writeback {
                (base, delta, None)
            } else {
                let updated = if delta == 0 {
                    base
                } else {
                    self.alu_imm(arena, AluOp::Add, base, delta, IrWidth::W32, FlagMask::NONE)
                };
                (updated, 0, Some(updated))
            }
        };

        if load {
            let val = self.emit_load(arena, eff_base, eff_disp, width, false);
            if let Some(wb) = wb_val {
                if rn != rd {
                    self.write_gpr(arena, rn, wb);
                }
            }
            if rd == 15 {
                let pop = rn == 13 && !pre && up && !reg_offset && (op & 0xFFF) == 4;
                return if pop {
                    self.emit_return_to_vreg(arena, val)
                } else {
                    self.emit_jump_to_vreg(arena, val)
                };
            }
            self.write_gpr(arena, rd, val);
        } else {
            // ARM STR/STRB reads PC as `a + 12` when Rd == 15.
            let src = self.read_gpr(arena, rd, a.wrapping_add(12));
            self.emit_store(arena, eff_base, eff_disp, src, width);
            if let Some(wb) = wb_val {
                self.write_gpr(arena, rn, wb);
            }
        }
        true
    }

    fn arm_extra_transfer(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rn = (op >> 16) & 0xF;
        let rd = (op >> 12) & 0xF;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let load = (op & (1 << 20)) != 0;
        let writeback = !pre || (op & (1 << 21)) != 0;
        let kind = (op >> 5) & 3;
        let pair = kind >= 2 && !load;
        if (writeback && rn == 15) || (load && rd == 15) || (pair && ((rd & 1) != 0 || rd == 14)) {
            return self.emit_interpret(arena, a, op);
        }

        let is_imm = (op & (1 << 22)) != 0;
        let pc8 = a.wrapping_add(8);
        let base = self.read_gpr(arena, rn, pc8);
        if !pre && is_imm && !pair {
            // Sink post-indexed immediate writeback computation past single-register memory ops.
            let imm = ((op >> 4) & 0xF0) | (op & 0xF);
            let delta = if up { imm as i32 } else { (imm as i32).wrapping_neg() };
            let emit_wb = |lifter: &Self, arena: &mut IrArena| {
                let wb = if delta == 0 {
                    base
                } else {
                    lifter.alu_imm(arena, AluOp::Add, base, delta, IrWidth::W32, FlagMask::NONE)
                };
                lifter.write_gpr(arena, rn, wb);
            };
            match (kind, load) {
                (1, true) => {
                    let val = self.emit_load(arena, base, 0, IrWidth::W16, false);
                    if rn != rd {
                        emit_wb(self, arena);
                    }
                    self.write_gpr(arena, rd, val);
                }
                (1, false) => {
                    let src = self.read_gpr(arena, rd, pc8);
                    self.emit_store(arena, base, 0, src, IrWidth::W16);
                    emit_wb(self, arena);
                }
                (2, true) => {
                    let val = self.emit_load(arena, base, 0, IrWidth::W8, true);
                    if rn != rd {
                        emit_wb(self, arena);
                    }
                    self.write_gpr(arena, rd, val);
                }
                (_, true) => {
                    let val = self.emit_load(arena, base, 0, IrWidth::W16, true);
                    if rn != rd {
                        emit_wb(self, arena);
                    }
                    self.write_gpr(arena, rd, val);
                }
                _ => unreachable!("pair forms excluded above"),
            }
            return true;
        }

        let (eff_base, eff_disp, wb_val) = if is_imm {
            let imm = ((op >> 4) & 0xF0) | (op & 0xF);
            let delta = if up { imm as i32 } else { (imm as i32).wrapping_neg() };
            if pre && !writeback {
                (base, delta, None)
            } else {
                let updated = if delta == 0 {
                    base
                } else {
                    self.alu_imm(arena, AluOp::Add, base, delta, IrWidth::W32, FlagMask::NONE)
                };
                if pre {
                    (updated, 0, Some(updated))
                } else {
                    (base, 0, Some(updated))
                }
            }
        } else {
            let off = self.read_gpr(arena, op & 0xF, pc8);
            let aop = if up { AluOp::Add } else { AluOp::Sub };
            let updated = self.alu(arena, aop, base, off, IrWidth::W32, FlagMask::NONE);
            if pre {
                (updated, 0, writeback.then_some(updated))
            } else {
                (base, 0, Some(updated))
            }
        };

        match (kind, load) {
            (1, true) => {
                let val = self.emit_load(arena, eff_base, eff_disp, IrWidth::W16, false);
                if let Some(wb) = wb_val {
                    if rn != rd {
                        self.write_gpr(arena, rn, wb);
                    }
                }
                self.write_gpr(arena, rd, val);
            }
            (1, false) => {
                let src = self.read_gpr(arena, rd, pc8);
                self.emit_store(arena, eff_base, eff_disp, src, IrWidth::W16);
                if let Some(wb) = wb_val {
                    self.write_gpr(arena, rn, wb);
                }
            }
            (2, true) => {
                let val = self.emit_load(arena, eff_base, eff_disp, IrWidth::W8, true);
                if let Some(wb) = wb_val {
                    if rn != rd {
                        self.write_gpr(arena, rn, wb);
                    }
                }
                self.write_gpr(arena, rd, val);
            }
            (_, true) => {
                let val = self.emit_load(arena, eff_base, eff_disp, IrWidth::W16, true);
                if let Some(wb) = wb_val {
                    if rn != rd {
                        self.write_gpr(arena, rn, wb);
                    }
                }
                self.write_gpr(arena, rd, val);
            }
            (2, false) => {
                // LDRD: write back base before storing Rd/Rd+1 so loaded values win when Rn overlaps.
                if let Some(wb) = wb_val {
                    self.write_gpr(arena, rn, wb);
                }
                let v0 = self.emit_load(arena, eff_base, eff_disp, IrWidth::W32, false);
                self.write_gpr(arena, rd, v0);
                let v1 = self.emit_load(
                    arena,
                    eff_base,
                    eff_disp.wrapping_add(4),
                    IrWidth::W32,
                    false,
                );
                self.write_gpr(arena, rd + 1, v1);
            }
            (_, false) => {
                // STRD
                let v0 = self.read_gpr(arena, rd, pc8);
                self.emit_store(arena, eff_base, eff_disp, v0, IrWidth::W32);
                let v1 = self.read_gpr(arena, rd + 1, pc8);
                self.emit_store(arena, eff_base, eff_disp.wrapping_add(4), v1, IrWidth::W32);
                if let Some(wb) = wb_val {
                    self.write_gpr(arena, rn, wb);
                }
            }
        }
        true
    }

    fn arm_block_transfer(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rn = (op >> 16) & 0xF;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let load = (op & (1 << 20)) != 0;
        let list = op & 0xFFFF;
        if (op & (1 << 22)) != 0 || list == 0 || rn == 15 {
            return self.emit_interpret(arena, a, op);
        }

        let span = list.count_ones() * 4;
        let p_delta: u32 = match (up, pre) {
            (true, false) => 0,
            (true, true) => 4,
            (false, false) => (span - 4).wrapping_neg(),
            (false, true) => span.wrapping_neg(),
        };
        let fin_delta: u32 = if up { span } else { span.wrapping_neg() };
        let pc8 = a.wrapping_add(8);
        let old_rn = self.read_gpr(arena, rn, pc8);
        let start_addr = if p_delta == 0 {
            old_rn
        } else {
            self.alu_imm(arena, AluOp::Add, old_rn, p_delta as i32, IrWidth::W32, FlagMask::NONE)
        };

        if load {
            let defer_wb =
                writeback && (list & (1 << rn)) == 0 && self.options.memory_mode != MemoryMode::PageTable;
            if writeback && (list & (1 << rn)) == 0 && !defer_wb {
                let fin_addr = if fin_delta == p_delta {
                    start_addr
                } else {
                    self.alu_imm(arena, AluOp::Add, old_rn, fin_delta as i32, IrWidth::W32, FlagMask::NONE)
                };
                self.write_gpr(arena, rn, fin_addr);
            }
            let mut pc_val = None;
            let mut idx = 0i32;
            for r in 0..16u32 {
                if (list & (1 << r)) == 0 {
                    continue;
                }
                let val = self.emit_load(arena, start_addr, idx * 4, IrWidth::W32, false);
                if r == 15 {
                    pc_val = Some(val);
                } else {
                    self.write_gpr(arena, r, val);
                }
                idx += 1;
            }
            if defer_wb {
                let fin_addr = if fin_delta == p_delta {
                    start_addr
                } else {
                    self.alu_imm(arena, AluOp::Add, old_rn, fin_delta as i32, IrWidth::W32, FlagMask::NONE)
                };
                self.write_gpr(arena, rn, fin_addr);
            }
            if let Some(target) = pc_val {
                return if rn == 13 {
                    self.emit_return_to_vreg(arena, target)
                } else {
                    self.emit_jump_to_vreg(arena, target)
                };
            }
        } else {
            // ARMv6 STM: if Rn is in reglist and NOT the lowest register, store the written-back value.
            let rn_in_non_lowest =
                writeback && (list & (1 << rn)) != 0 && (list & ((1 << rn) - 1)) != 0;
            let early_fin_addr = if rn_in_non_lowest {
                Some(if fin_delta == p_delta {
                    start_addr
                } else {
                    self.alu_imm(arena, AluOp::Add, old_rn, fin_delta as i32, IrWidth::W32, FlagMask::NONE)
                })
            } else {
                None
            };
            let pc12 = a.wrapping_add(12);
            let mut idx = 0i32;
            for r in 0..16u32 {
                if (list & (1 << r)) == 0 {
                    continue;
                }
                let val = if r == 15 {
                    self.emit_const32(arena, pc12)
                } else if r == rn && rn_in_non_lowest {
                    early_fin_addr.unwrap()
                } else if r == rn {
                    old_rn
                } else {
                    self.read_gpr(arena, r, pc8)
                };
                self.emit_store(arena, start_addr, idx * 4, val, IrWidth::W32);
                idx += 1;
            }
            if writeback {
                let fin_addr = early_fin_addr.unwrap_or_else(|| {
                    if fin_delta == p_delta {
                        start_addr
                    } else {
                        self.alu_imm(arena, AluOp::Add, old_rn, fin_delta as i32, IrWidth::W32, FlagMask::NONE)
                    }
                });
                self.write_gpr(arena, rn, fin_addr);
            }
        }
        true
    }

    fn arm_swap(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(arena, a, op);
        }
        let pc8 = a.wrapping_add(8);
        let addr = self.read_gpr(arena, (op >> 16) & 0xF, pc8);
        let src = self.read_gpr(arena, op & 0xF, pc8);
        let width = if (op & (1 << 22)) != 0 {
            IrWidth::W8
        } else {
            IrWidth::W32
        };
        let old = self.emit_load(arena, addr, 0, width, false);
        self.write_gpr(arena, rd, old);
        self.emit_store(arena, addr, 0, src, width);
        true
    }

    fn arm_multiply(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        if rd == 15 {
            return self.emit_interpret(arena, a, op);
        }
        let pc8 = a.wrapping_add(8);
        let rm = self.read_gpr(arena, op & 0xF, pc8);
        let rs = self.read_gpr(arena, (op >> 8) & 0xF, pc8);
        let prod = self.alu(arena, AluOp::Mul, rm, rs, IrWidth::W32, FlagMask::NONE);
        let res = if (op & (1 << 21)) != 0 {
            let ra = self.read_gpr(arena, (op >> 12) & 0xF, pc8);
            self.alu(arena, AluOp::Add, prod, ra, IrWidth::W32, FlagMask::NONE)
        } else {
            prod
        };
        if (op & (1 << 20)) != 0 {
            self.emit_test_nz(arena, res);
        }
        self.write_gpr(arena, rd, res);
        true
    }

    fn arm_multiply_long(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let hi = (op >> 16) & 0xF;
        let lo = (op >> 12) & 0xF;
        if hi == 15 || lo == 15 {
            return self.emit_interpret(arena, a, op);
        }
        let pc8 = a.wrapping_add(8);
        let rm = self.read_gpr(arena, op & 0xF, pc8);
        let rs = self.read_gpr(arena, (op >> 8) & 0xF, pc8);
        let kind = (op >> 21) & 7;
        let signed = kind >= 0b110;
        let set_flags = if kind != 0b010 && (op & (1 << 20)) != 0 {
            FlagMask::NZ
        } else {
            FlagMask::NONE
        };

        if kind == 0b010 {
            // UMAAL: u64(rm) * u64(rs) + u64(lo) + u64(hi) (never sets flags).
            let rm64 = arena.alloc_vreg();
            arena.push_op(IrOp::Extend {
                dst: rm64,
                src: rm,
                from: IrWidth::W32,
                to: IrWidth::W64,
                signed: false,
            });
            let rs64 = arena.alloc_vreg();
            arena.push_op(IrOp::Extend {
                dst: rs64,
                src: rs,
                from: IrWidth::W32,
                to: IrWidth::W64,
                signed: false,
            });
            let prod = self.alu(arena, AluOp::Mul, rm64, rs64, IrWidth::W64, FlagMask::NONE);
            let lo_v = self.read_gpr(arena, lo, pc8);
            let lo64 = arena.alloc_vreg();
            arena.push_op(IrOp::Extend {
                dst: lo64,
                src: lo_v,
                from: IrWidth::W32,
                to: IrWidth::W64,
                signed: false,
            });
            let hi_v = self.read_gpr(arena, hi, pc8);
            let hi64 = arena.alloc_vreg();
            arena.push_op(IrOp::Extend {
                dst: hi64,
                src: hi_v,
                from: IrWidth::W32,
                to: IrWidth::W64,
                signed: false,
            });
            let s1 = self.alu(arena, AluOp::Add, prod, lo64, IrWidth::W64, FlagMask::NONE);
            let s2 = self.alu(arena, AluOp::Add, s1, hi64, IrWidth::W64, FlagMask::NONE);
            let out_lo = arena.alloc_vreg();
            arena.push_op(IrOp::Extend {
                dst: out_lo,
                src: s2,
                from: IrWidth::W32,
                to: IrWidth::W32,
                signed: false,
            });
            let s2_hi = self.shift_imm(arena, ShiftKind::Lsr, s2, 32, IrWidth::W64, FlagMask::NONE);
            let out_hi = arena.alloc_vreg();
            arena.push_op(IrOp::Extend {
                dst: out_hi,
                src: s2_hi,
                from: IrWidth::W32,
                to: IrWidth::W32,
                signed: false,
            });
            self.write_gpr(arena, lo, out_lo);
            self.write_gpr(arena, hi, out_hi);
            return true;
        }

        let (acc_lo, acc_hi) = if matches!(kind, 0b101 | 0b111) {
            (self.read_gpr(arena, lo, pc8), self.read_gpr(arena, hi, pc8))
        } else {
            (VReg::NONE, VReg::NONE)
        };
        let dst_lo = arena.alloc_vreg();
        let dst_hi = arena.alloc_vreg();
        arena.push_op(IrOp::MulWide {
            dst_lo,
            dst_hi,
            lhs: rm,
            rhs: rs,
            acc_lo,
            acc_hi,
            signed,
            set_flags,
        });
        self.write_gpr(arena, lo, dst_lo);
        self.write_gpr(arena, hi, dst_hi);
        true
    }

    fn emit_extract_half_s64(&self, arena: &mut IrArena, val: VReg, top: bool) -> VReg {
        let half32 = if top {
            self.shift_imm(arena, ShiftKind::Asr, val, 16, IrWidth::W32, FlagMask::NONE)
        } else {
            let ext = arena.alloc_vreg();
            arena.push_op(IrOp::Extend {
                dst: ext,
                src: val,
                from: IrWidth::W16,
                to: IrWidth::W32,
                signed: true,
            });
            ext
        };
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::Extend {
            dst,
            src: half32,
            from: IrWidth::W32,
            to: IrWidth::W64,
            signed: true,
        });
        dst
    }

    fn arm_halfword_multiply(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        let rn = (op >> 12) & 0xF;
        let kind = (op >> 21) & 3;
        if rd == 15 || (kind == 0b10 && rn == 15) {
            return self.emit_interpret(arena, a, op);
        }
        let x = (op & (1 << 5)) != 0;
        let y = (op & (1 << 6)) != 0;
        let pc8 = a.wrapping_add(8);
        let rm = self.read_gpr(arena, op & 0xF, pc8);
        let rs = self.read_gpr(arena, (op >> 8) & 0xF, pc8);

        match kind {
            0b00 => {
                // SMLAxy
                let hx = self.emit_extract_half_s64(arena, rm, x);
                let hy = self.emit_extract_half_s64(arena, rs, y);
                let prod = self.alu(arena, AluOp::Mul, hx, hy, IrWidth::W64, FlagMask::NONE);
                let rn_v = self.read_gpr(arena, rn, pc8);
                let acc = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: acc,
                    src: rn_v,
                    from: IrWidth::W32,
                    to: IrWidth::W64,
                    signed: true,
                });
                let sum = self.alu(arena, AluOp::Add, prod, acc, IrWidth::W64, FlagMask::NONE);
                let out = self.emit_accumulate_q(arena, sum);
                self.write_gpr(arena, rd, out);
            }
            0b01 => {
                // SMLAWy (x=0) / SMULWy (x=1)
                let m64 = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: m64,
                    src: rm,
                    from: IrWidth::W32,
                    to: IrWidth::W64,
                    signed: true,
                });
                let hy = self.emit_extract_half_s64(arena, rs, y);
                let prod = self.alu(arena, AluOp::Mul, m64, hy, IrWidth::W64, FlagMask::NONE);
                let scaled = self.shift_imm(arena, ShiftKind::Asr, prod, 16, IrWidth::W64, FlagMask::NONE);
                if x {
                    let out = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: out,
                        src: scaled,
                        from: IrWidth::W32,
                        to: IrWidth::W32,
                        signed: false,
                    });
                    self.write_gpr(arena, rd, out);
                } else {
                    let rn_v = self.read_gpr(arena, rn, pc8);
                    let acc = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: acc,
                        src: rn_v,
                        from: IrWidth::W32,
                        to: IrWidth::W64,
                        signed: true,
                    });
                    let sum = self.alu(arena, AluOp::Add, scaled, acc, IrWidth::W64, FlagMask::NONE);
                    let out = self.emit_accumulate_q(arena, sum);
                    self.write_gpr(arena, rd, out);
                }
            }
            0b10 => {
                // SMLALxy
                let hx = self.emit_extract_half_s64(arena, rm, x);
                let hy = self.emit_extract_half_s64(arena, rs, y);
                let prod = self.alu(arena, AluOp::Mul, hx, hy, IrWidth::W64, FlagMask::NONE);
                let lo_v = self.read_gpr(arena, rn, pc8);
                let hi_v = self.read_gpr(arena, rd, pc8);
                let lo64 = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: lo64,
                    src: lo_v,
                    from: IrWidth::W32,
                    to: IrWidth::W64,
                    signed: false,
                });
                let hi64 = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: hi64,
                    src: hi_v,
                    from: IrWidth::W32,
                    to: IrWidth::W64,
                    signed: false,
                });
                let hi_sh = self.shift_imm(arena, ShiftKind::Lsl, hi64, 32, IrWidth::W64, FlagMask::NONE);
                let acc = self.alu(arena, AluOp::Or, lo64, hi_sh, IrWidth::W64, FlagMask::NONE);
                let sum = self.alu(arena, AluOp::Add, prod, acc, IrWidth::W64, FlagMask::NONE);
                let out_lo = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: out_lo,
                    src: sum,
                    from: IrWidth::W32,
                    to: IrWidth::W32,
                    signed: false,
                });
                let sum_hi = self.shift_imm(arena, ShiftKind::Lsr, sum, 32, IrWidth::W64, FlagMask::NONE);
                let out_hi = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: out_hi,
                    src: sum_hi,
                    from: IrWidth::W32,
                    to: IrWidth::W32,
                    signed: false,
                });
                self.write_gpr(arena, rn, out_lo);
                self.write_gpr(arena, rd, out_hi);
            }
            _ => {
                // SMULxy
                let hx = if x {
                    self.shift_imm(arena, ShiftKind::Asr, rm, 16, IrWidth::W32, FlagMask::NONE)
                } else {
                    let ext = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: ext,
                        src: rm,
                        from: IrWidth::W16,
                        to: IrWidth::W32,
                        signed: true,
                    });
                    ext
                };
                let hy = if y {
                    self.shift_imm(arena, ShiftKind::Asr, rs, 16, IrWidth::W32, FlagMask::NONE)
                } else {
                    let ext = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: ext,
                        src: rs,
                        from: IrWidth::W16,
                        to: IrWidth::W32,
                        signed: true,
                    });
                    ext
                };
                let prod = self.alu(arena, AluOp::Mul, hx, hy, IrWidth::W32, FlagMask::NONE);
                self.write_gpr(arena, rd, prod);
            }
        }
        true
    }

    fn arm_saturating(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(arena, a, op);
        }
        let sop = match (op >> 21) & 3 {
            0 => SatOp::QAdd,
            1 => SatOp::QSub,
            2 => SatOp::QDAdd,
            _ => SatOp::QDSub,
        };
        let pc8 = a.wrapping_add(8);
        let rm = self.read_gpr(arena, op & 0xF, pc8);
        let rn = self.read_gpr(arena, (op >> 16) & 0xF, pc8);
        let dst = arena.alloc_vreg();
        arena.push_op(IrOp::Saturate {
            dst,
            op: sop,
            lhs: rm,
            rhs: rn,
            width_bits: 32,
        });
        self.write_gpr(arena, rd, dst);
        true
    }

    fn arm_branch_exchange(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rm = op & 0xF;
        let pc8 = a.wrapping_add(8);
        if ((op >> 4) & 0xF) == 0b0011 {
            // BLX Rm
            let pc4 = a.wrapping_add(4);
            let target = self.read_gpr(arena, rm, pc8);
            let lr_v = self.emit_const32(arena, pc4);
            self.write_gpr(arena, 14, lr_v);
            arena.push_op(IrOp::CallIndirect { target, link_pc: pc4, caller_thumb: false });
            return true;
        }
        let target = self.read_gpr(arena, rm, pc8);
        if rm == 14 {
            self.emit_return_to_vreg(arena, target)
        } else {
            self.emit_jump_to_vreg(arena, target)
        }
    }

    fn arm_media(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let op1 = (op >> 20) & 0x1F;
        let op2 = (op >> 5) & 7;
        match op1 >> 3 {
            0b00 => {
                let rd = (op >> 12) & 0xF;
                if rd == 15 || (op1 & 3) == 0 || matches!(op2, 5 | 6) {
                    self.emit_interpret(arena, a, op)
                } else {
                    arena.push_op(IrOp::ArmMediaParallel { guest_pc: a, opcode: op });
                    true
                }
            }
            0b01 => self.arm_pack_saturate_extend(arena, a, op, op1, op2),
            0b10 => self.arm_dual_multiply(arena, a, op, op1),
            _ if op1 == 0b11000 && op2 == 0 => self.arm_usad8(arena, a, op),
            _ => self.emit_interpret(arena, a, op),
        }
    }

    fn arm_pack_saturate_extend(
        &mut self,
        arena: &mut IrArena,
        a: u32,
        op: u32,
        op1: u32,
        op2: u32,
    ) -> bool {
        let rd = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(arena, a, op);
        }
        let rn = (op >> 16) & 0xF;
        let shift = ((op >> 7) & 0x1F) as u8;
        let unsigned = (op1 & 0b100) != 0;
        let pc8 = a.wrapping_add(8);

        match (op1 & 7, op2) {
            (0b000, 0 | 2 | 4 | 6) if op1 == 0b01000 => {
                // PKHBT / PKHTB
                let tb = (op & (1 << 6)) != 0;
                let s = if tb && shift == 0 { 31 } else { shift };
                let lhs = self.read_gpr(arena, rn, pc8);
                let rhs = self.read_gpr(arena, op & 0xF, pc8);
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::Pkh { dst, lhs, rhs, tb, shift: s });
                self.write_gpr(arena, rd, dst);
            }
            (_, 0b011) => {
                // SXTB16 / UXTB16 / SXTB / SXTH / UXTB / UXTH (+ optional accumulate with Rn)
                let raw = self.read_gpr(arena, op & 0xF, pc8);
                let rotate = (((op >> 10) & 3) * 8) as u8;
                let rotated = if rotate != 0 {
                    self.shift_imm(arena, ShiftKind::Ror, raw, rotate, IrWidth::W32, FlagMask::NONE)
                } else {
                    raw
                };
                let (ext, packed) = match op1 & 7 {
                    0b000 => {
                        let lo8 = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: lo8,
                            src: rotated,
                            from: IrWidth::W8,
                            to: IrWidth::W32,
                            signed: true,
                        });
                        let lo16 = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: lo16,
                            src: lo8,
                            from: IrWidth::W16,
                            to: IrWidth::W32,
                            signed: false,
                        });
                        let hi_in = self.shift_imm(
                            arena,
                            ShiftKind::Lsr,
                            rotated,
                            16,
                            IrWidth::W32,
                            FlagMask::NONE,
                        );
                        let hi8 = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: hi8,
                            src: hi_in,
                            from: IrWidth::W8,
                            to: IrWidth::W32,
                            signed: true,
                        });
                        let hi16 = self.shift_imm(
                            arena,
                            ShiftKind::Lsl,
                            hi8,
                            16,
                            IrWidth::W32,
                            FlagMask::NONE,
                        );
                        (self.alu(arena, AluOp::Or, lo16, hi16, IrWidth::W32, FlagMask::NONE), true)
                    }
                    0b010 => {
                        let v = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: v,
                            src: rotated,
                            from: IrWidth::W8,
                            to: IrWidth::W32,
                            signed: true,
                        });
                        (v, false)
                    }
                    0b011 => {
                        let v = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: v,
                            src: rotated,
                            from: IrWidth::W16,
                            to: IrWidth::W32,
                            signed: true,
                        });
                        (v, false)
                    }
                    0b100 => (
                        self.alu_imm(
                            arena,
                            AluOp::And,
                            rotated,
                            0x00FF_00FF,
                            IrWidth::W32,
                            FlagMask::NONE,
                        ),
                        true,
                    ),
                    0b110 => {
                        let v = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: v,
                            src: rotated,
                            from: IrWidth::W8,
                            to: IrWidth::W32,
                            signed: false,
                        });
                        (v, false)
                    }
                    0b111 => {
                        let v = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: v,
                            src: rotated,
                            from: IrWidth::W16,
                            to: IrWidth::W32,
                            signed: false,
                        });
                        (v, false)
                    }
                    _ => return self.emit_interpret(arena, a, op),
                };
                let res = match (rn, packed) {
                    (15, _) => ext,
                    (_, true) => {
                        let rn_v = self.read_gpr(arena, rn, pc8);
                        let lo_sum = self.alu(arena, AluOp::Add, rn_v, ext, IrWidth::W32, FlagMask::NONE);
                        let lo_mask = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: lo_mask,
                            src: lo_sum,
                            from: IrWidth::W16,
                            to: IrWidth::W32,
                            signed: false,
                        });
                        let rn_hi = self.shift_imm(arena, ShiftKind::Lsr, rn_v, 16, IrWidth::W32, FlagMask::NONE);
                        let ex_hi = self.shift_imm(arena, ShiftKind::Lsr, ext, 16, IrWidth::W32, FlagMask::NONE);
                        let hi_sum = self.alu(arena, AluOp::Add, rn_hi, ex_hi, IrWidth::W32, FlagMask::NONE);
                        let hi_sh = self.shift_imm(arena, ShiftKind::Lsl, hi_sum, 16, IrWidth::W32, FlagMask::NONE);
                        self.alu(arena, AluOp::Or, lo_mask, hi_sh, IrWidth::W32, FlagMask::NONE)
                    }
                    (_, false) => {
                        let rn_v = self.read_gpr(arena, rn, pc8);
                        self.alu(arena, AluOp::Add, rn_v, ext, IrWidth::W32, FlagMask::NONE)
                    }
                };
                self.write_gpr(arena, rd, res);
            }
            (0b000, 0b101) if op1 == 0b01000 => {
                // SEL Rd, Rn, Rm: expand GE[3:0] to a 4-byte mask and blend `((n ^ m) & mask) ^ m`.
                let ge = arena.alloc_vreg();
                arena.push_op(IrOp::ReadGuestGe { dst: ge });
                let ge4 = self.alu_imm(arena, AluOp::And, ge, 0xF, IrWidth::W32, FlagMask::NONE);
                let mult = self.alu_imm(
                    arena,
                    AluOp::Mul,
                    ge4,
                    0x0020_4081,
                    IrWidth::W32,
                    FlagMask::NONE,
                );
                let bits = self.alu_imm(
                    arena,
                    AluOp::And,
                    mult,
                    0x0101_0101,
                    IrWidth::W32,
                    FlagMask::NONE,
                );
                let sh8 = self.shift_imm(arena, ShiftKind::Lsl, bits, 8, IrWidth::W32, FlagMask::NONE);
                let mask = self.alu(arena, AluOp::Sub, sh8, bits, IrWidth::W32, FlagMask::NONE);
                let n = self.read_gpr(arena, rn, pc8);
                let m = self.read_gpr(arena, op & 0xF, pc8);
                let x = self.alu(arena, AluOp::Xor, n, m, IrWidth::W32, FlagMask::NONE);
                let masked = self.alu(arena, AluOp::And, x, mask, IrWidth::W32, FlagMask::NONE);
                let res = self.alu(arena, AluOp::Xor, masked, m, IrWidth::W32, FlagMask::NONE);
                self.write_gpr(arena, rd, res);
            }
            (0b011, 0b001) if op1 == 0b01011 => {
                let src = self.read_gpr(arena, op & 0xF, pc8);
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::Bswap { dst, src, width: IrWidth::W32 });
                self.write_gpr(arena, rd, dst);
            }
            (0b011, 0b101) if op1 == 0b01011 => {
                let src = self.read_gpr(arena, op & 0xF, pc8);
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::Rev16 { dst, src });
                self.write_gpr(arena, rd, dst);
            }
            (0b111, 0b001) if op1 == 0b01111 => {
                // RBIT via Bswap + nibble/crumb/bit swaps.
                let src = self.read_gpr(arena, op & 0xF, pc8);
                let mut cur = arena.alloc_vreg();
                arena.push_op(IrOp::Bswap { dst: cur, src, width: IrWidth::W32 });
                for &(lo_mask, hi_mask, sh) in &[
                    (0x0F0F_0F0Fu32, 0xF0F0_F0F0u32, 4u8),
                    (0x3333_3333u32, 0xCCCC_CCCCu32, 2u8),
                    (0x5555_5555u32, 0xAAAA_AAAAu32, 1u8),
                ] {
                    let lo = self.alu_imm(
                        arena,
                        AluOp::And,
                        cur,
                        lo_mask as i32,
                        IrWidth::W32,
                        FlagMask::NONE,
                    );
                    let lo_s = self.shift_imm(arena, ShiftKind::Lsl, lo, sh, IrWidth::W32, FlagMask::NONE);
                    let hi = self.alu_imm(
                        arena,
                        AluOp::And,
                        cur,
                        hi_mask as i32,
                        IrWidth::W32,
                        FlagMask::NONE,
                    );
                    let hi_s = self.shift_imm(arena, ShiftKind::Lsr, hi, sh, IrWidth::W32, FlagMask::NONE);
                    cur = self.alu(arena, AluOp::Or, lo_s, hi_s, IrWidth::W32, FlagMask::NONE);
                }
                self.write_gpr(arena, rd, cur);
            }
            (0b111, 0b101) if op1 == 0b01111 => {
                let src = self.read_gpr(arena, op & 0xF, pc8);
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::RevSh { dst, src });
                self.write_gpr(arena, rd, dst);
            }
            (0b010 | 0b110, 0b001) => {
                // SSAT16 / USAT16
                let bits = ((op >> 16) & 0xF) + (!unsigned as u32);
                let raw = self.read_gpr(arena, op & 0xF, pc8);
                let lo_in = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: lo_in,
                    src: raw,
                    from: IrWidth::W16,
                    to: IrWidth::W32,
                    signed: true,
                });
                let lo_sat = self.emit_saturate_bits(arena, lo_in, bits, unsigned);
                let lo_out = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: lo_out,
                    src: lo_sat,
                    from: IrWidth::W16,
                    to: IrWidth::W32,
                    signed: false,
                });
                let hi_in = self.shift_imm(arena, ShiftKind::Asr, raw, 16, IrWidth::W32, FlagMask::NONE);
                let hi_sat = self.emit_saturate_bits(arena, hi_in, bits, unsigned);
                let hi_out = self.shift_imm(arena, ShiftKind::Lsl, hi_sat, 16, IrWidth::W32, FlagMask::NONE);
                let res = self.alu(arena, AluOp::Or, lo_out, hi_out, IrWidth::W32, FlagMask::NONE);
                self.write_gpr(arena, rd, res);
            }
            (_, o) if (o & 1) == 0 && matches!((op1 >> 2) & 0b111, 0b010 | 0b011) => {
                // SSAT / USAT
                let bits = ((op >> 16) & 0x1F) + (!unsigned as u32);
                let raw = self.read_gpr(arena, op & 0xF, pc8);
                let shifted = if (op & (1 << 6)) != 0 {
                    let s = if shift == 0 { 31 } else { shift };
                    self.shift_imm(arena, ShiftKind::Asr, raw, s, IrWidth::W32, FlagMask::NONE)
                } else if shift != 0 {
                    self.shift_imm(arena, ShiftKind::Lsl, raw, shift, IrWidth::W32, FlagMask::NONE)
                } else {
                    raw
                };
                let res = self.emit_saturate_bits(arena, shifted, bits, unsigned);
                self.write_gpr(arena, rd, res);
            }
            _ => return self.emit_interpret(arena, a, op),
        }
        true
    }

    fn arm_dual_multiply(&mut self, arena: &mut IrArena, a: u32, op: u32, op1: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        let ra = (op >> 12) & 0xF;
        if rd == 15 || (op1 == 0b10100 && ra == 15) {
            return self.emit_interpret(arena, a, op);
        }
        let bit5 = (op & (1 << 5)) != 0;
        let subtract = (op & (1 << 6)) != 0;
        let pc8 = a.wrapping_add(8);
        let rm = self.read_gpr(arena, op & 0xF, pc8);
        let rs_raw = self.read_gpr(arena, (op >> 8) & 0xF, pc8);

        match op1 {
            0b10000 | 0b10100 => {
                // SMLAD / SMUAD / SMLSD / SMUSD / SMLALD / SMLSLD
                let rs = if bit5 {
                    self.shift_imm(arena, ShiftKind::Ror, rs_raw, 16, IrWidth::W32, FlagMask::NONE)
                } else {
                    rs_raw
                };
                let p0_m = self.emit_extract_half_s64(arena, rm, false);
                let p0_s = self.emit_extract_half_s64(arena, rs, false);
                let p0 = self.alu(arena, AluOp::Mul, p0_m, p0_s, IrWidth::W64, FlagMask::NONE);
                let p1_m = self.emit_extract_half_s64(arena, rm, true);
                let p1_s = self.emit_extract_half_s64(arena, rs, true);
                let p1 = self.alu(arena, AluOp::Mul, p1_m, p1_s, IrWidth::W64, FlagMask::NONE);
                let mut total = self.alu(
                    arena,
                    if subtract { AluOp::Sub } else { AluOp::Add },
                    p0,
                    p1,
                    IrWidth::W64,
                    FlagMask::NONE,
                );
                if op1 == 0b10000 {
                    if ra != 15 {
                        let ra_v = self.read_gpr(arena, ra, pc8);
                        let acc = arena.alloc_vreg();
                        arena.push_op(IrOp::Extend {
                            dst: acc,
                            src: ra_v,
                            from: IrWidth::W32,
                            to: IrWidth::W64,
                            signed: true,
                        });
                        total = self.alu(arena, AluOp::Add, total, acc, IrWidth::W64, FlagMask::NONE);
                    }
                    let out = self.emit_accumulate_q(arena, total);
                    self.write_gpr(arena, rd, out);
                } else {
                    let lo_v = self.read_gpr(arena, ra, pc8);
                    let hi_v = self.read_gpr(arena, rd, pc8);
                    let lo64 = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: lo64,
                        src: lo_v,
                        from: IrWidth::W32,
                        to: IrWidth::W64,
                        signed: false,
                    });
                    let hi64 = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: hi64,
                        src: hi_v,
                        from: IrWidth::W32,
                        to: IrWidth::W64,
                        signed: false,
                    });
                    let hi_sh = self.shift_imm(arena, ShiftKind::Lsl, hi64, 32, IrWidth::W64, FlagMask::NONE);
                    let acc = self.alu(arena, AluOp::Or, lo64, hi_sh, IrWidth::W64, FlagMask::NONE);
                    let sum = self.alu(arena, AluOp::Add, acc, total, IrWidth::W64, FlagMask::NONE);
                    let out_lo = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: out_lo,
                        src: sum,
                        from: IrWidth::W32,
                        to: IrWidth::W32,
                        signed: false,
                    });
                    let sum_hi = self.shift_imm(arena, ShiftKind::Lsr, sum, 32, IrWidth::W64, FlagMask::NONE);
                    let out_hi = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: out_hi,
                        src: sum_hi,
                        from: IrWidth::W32,
                        to: IrWidth::W32,
                        signed: false,
                    });
                    self.write_gpr(arena, ra, out_lo);
                    self.write_gpr(arena, rd, out_hi);
                }
            }
            0b10101 => {
                // SMMUL(R) / SMMLA(R) / SMMLS(R)
                let m64 = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: m64,
                    src: rm,
                    from: IrWidth::W32,
                    to: IrWidth::W64,
                    signed: true,
                });
                let s64 = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: s64,
                    src: rs_raw,
                    from: IrWidth::W32,
                    to: IrWidth::W64,
                    signed: true,
                });
                let mut acc = self.alu(arena, AluOp::Mul, m64, s64, IrWidth::W64, FlagMask::NONE);
                if ra != 15 {
                    let ra_v = self.read_gpr(arena, ra, pc8);
                    let ra64 = arena.alloc_vreg();
                    arena.push_op(IrOp::Extend {
                        dst: ra64,
                        src: ra_v,
                        from: IrWidth::W32,
                        to: IrWidth::W64,
                        signed: false,
                    });
                    let ra_sh = self.shift_imm(arena, ShiftKind::Lsl, ra64, 32, IrWidth::W64, FlagMask::NONE);
                    acc = if subtract {
                        self.alu(arena, AluOp::Sub, ra_sh, acc, IrWidth::W64, FlagMask::NONE)
                    } else {
                        self.alu(arena, AluOp::Add, ra_sh, acc, IrWidth::W64, FlagMask::NONE)
                    };
                } else if subtract {
                    let zero64 = self.emit_const64(arena, 0);
                    acc = self.alu(arena, AluOp::Sub, zero64, acc, IrWidth::W64, FlagMask::NONE);
                }
                if bit5 {
                    let round = self.emit_const64(arena, 0x8000_0000);
                    acc = self.alu(arena, AluOp::Add, acc, round, IrWidth::W64, FlagMask::NONE);
                }
                let hi = self.shift_imm(arena, ShiftKind::Lsr, acc, 32, IrWidth::W64, FlagMask::NONE);
                let out = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: out,
                    src: hi,
                    from: IrWidth::W32,
                    to: IrWidth::W32,
                    signed: false,
                });
                self.write_gpr(arena, rd, out);
            }
            _ => return self.emit_interpret(arena, a, op),
        }
        true
    }

    fn arm_usad8(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        let ra = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(arena, a, op);
        }
        let pc8 = a.wrapping_add(8);
        let m = self.read_gpr(arena, op & 0xF, pc8);
        let s = self.read_gpr(arena, (op >> 8) & 0xF, pc8);
        let mut sum = self.emit_const32(arena, 0);
        for i in 0..4u8 {
            let m_lane = if i == 0 {
                m
            } else {
                self.shift_imm(arena, ShiftKind::Lsr, m, i * 8, IrWidth::W32, FlagMask::NONE)
            };
            let s_lane = if i == 0 {
                s
            } else {
                self.shift_imm(arena, ShiftKind::Lsr, s, i * 8, IrWidth::W32, FlagMask::NONE)
            };
            let b_m = self.alu_imm(arena, AluOp::And, m_lane, 0xFF, IrWidth::W32, FlagMask::NONE);
            let b_s = self.alu_imm(arena, AluOp::And, s_lane, 0xFF, IrWidth::W32, FlagMask::NONE);
            let diff = self.alu(arena, AluOp::Sub, b_m, b_s, IrWidth::W32, FlagMask::NONE);
            // Branchless abs(diff) without touching NZCV flags.
            let sign = self.shift_imm(arena, ShiftKind::Asr, diff, 31, IrWidth::W32, FlagMask::NONE);
            let flipped = self.alu(arena, AluOp::Xor, diff, sign, IrWidth::W32, FlagMask::NONE);
            let abs = self.alu(arena, AluOp::Sub, flipped, sign, IrWidth::W32, FlagMask::NONE);
            sum = self.alu(arena, AluOp::Add, sum, abs, IrWidth::W32, FlagMask::NONE);
        }
        if ra != 15 {
            let acc = self.read_gpr(arena, ra, pc8);
            sum = self.alu(arena, AluOp::Add, sum, acc, IrWidth::W32, FlagMask::NONE);
        }
        self.write_gpr(arena, rd, sum);
        true
    }

    // -----------------------------------------------------------------------
    // VFPv2 Lowering
    // -----------------------------------------------------------------------

    #[inline(always)]
    fn sreg(vd: u32, extra: bool) -> u8 {
        (((vd << 1) | (extra as u32)) & 31) as u8
    }

    #[inline(always)]
    fn dreg(vd: u32, extra: bool) -> u8 {
        ((((extra as u32) << 4) | vd) & 15) as u8
    }

    #[inline]
    fn maybe_emit_vfp_vector_guard(
        &self,
        arena: &mut IrArena,
        a: u32,
        op: u32,
        double: bool,
        rd: u8,
    ) {
        let bank = if double { 4 } else { 8 };
        if self.options.emit_vfp_vectors && rd >= bank {
            arena.push_op(IrOp::ArmVfpVectorGuard { guest_pc: a, opcode: op });
        }
    }

    fn vfp_data_processing(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let coproc = (op >> 8) & 0xF;
        if coproc != 10 && coproc != 11 {
            return self.emit_interpret(arena, a, op);
        }
        let double = coproc == 11;
        let (vd, vn, vm) = ((op >> 12) & 0xF, (op >> 16) & 0xF, op & 0xF);
        let (d_bit, n_bit, m_bit) = (
            (op & (1 << 22)) != 0,
            (op & (1 << 7)) != 0,
            (op & (1 << 5)) != 0,
        );
        let (rd, rn, rm) = if double {
            (Self::dreg(vd, d_bit), Self::dreg(vn, n_bit), Self::dreg(vm, m_bit))
        } else {
            (Self::sreg(vd, d_bit), Self::sreg(vn, n_bit), Self::sreg(vm, m_bit))
        };
        let negate = (op & (1 << 6)) != 0;
        let vop = match ((op >> 20) & 0b1011, negate) {
            (0b0000, false) => 0, // VMLA
            (0b0000, true) => 1,  // VMLS
            (0b0001, false) => 2, // VNMLS
            (0b0001, true) => 3,  // VNMLA
            (0b0010, false) => 4, // VMUL
            (0b0010, true) => 5,  // VNMUL
            (0b0011, false) => 6, // VADD
            (0b0011, true) => 7,  // VSUB
            (0b1000, false) => 8, // VDIV
            (0b1011, true) => return self.vfp_extension(arena, a, op, double, rd, rm),
            _ => return self.emit_interpret(arena, a, op),
        };

        self.maybe_emit_vfp_vector_guard(arena, a, op, double, rd);
        let lhs = self.read_fp(arena, rn, double);
        let rhs = self.read_fp(arena, rm, double);
        let dst = arena.alloc_vreg();
        if vop <= 3 {
            let acc = self.read_fp(arena, rd, double);
            let mla_op = match vop {
                0 => FpMlaOp::Mla,
                1 => FpMlaOp::Mls,
                2 => FpMlaOp::NMls,
                _ => FpMlaOp::NMla,
            };
            arena.push_op(IrOp::FpMla { dst, op: mla_op, acc, lhs, rhs, double });
        } else {
            let bin_op = match vop {
                4 => FpBinOp::Mul,
                5 => FpBinOp::NMul,
                6 => FpBinOp::Add,
                7 => FpBinOp::Sub,
                _ => FpBinOp::Div,
            };
            arena.push_op(IrOp::FpBin { dst, op: bin_op, lhs, rhs, double });
        }
        self.write_fp(arena, rd, dst, double);
        true
    }

    fn vfp_extension(
        &mut self,
        arena: &mut IrArena,
        a: u32,
        op: u32,
        double: bool,
        rd: u8,
        rm: u8,
    ) -> bool {
        let top = (op & (1 << 7)) != 0;
        match ((op >> 16) & 0xF, top) {
            (0b0000 | 0b0001, _) => {
                let second = ((op >> 16) & 1) != 0;
                let uop = match (second, top) {
                    (false, false) => FpUnaryOp::Mov,
                    (false, true) => FpUnaryOp::Abs,
                    (true, false) => FpUnaryOp::Neg,
                    (true, true) => FpUnaryOp::Sqrt,
                };
                self.maybe_emit_vfp_vector_guard(arena, a, op, double, rd);
                let src = self.read_fp(arena, rm, double);
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst, op: uop, src, double });
                self.write_fp(arena, rd, dst, double);
                true
            }
            (0b0100 | 0b0101, _) => {
                let cmp_zero = ((op >> 16) & 0xF) == 0b0101;
                let lhs = self.read_fp(arena, rd, double);
                let rhs = if cmp_zero {
                    VReg::NONE
                } else {
                    self.read_fp(arena, rm, double)
                };
                // ARM VFPv2: bit 7 == 0 is VCMP (quiet), bit 7 == 1 is VCMPE (signaling).
                arena.push_op(IrOp::FpCmp { lhs, rhs, double, quiet: !top });
                true
            }
            (0b0111, true) => {
                // VCVT.F32.F64 / VCVT.F64.F32
                let (vd, vm) = ((op >> 12) & 0xF, op & 0xF);
                let (d_bit, m_bit) = ((op & (1 << 22)) != 0, (op & (1 << 5)) != 0);
                if double {
                    let sd = Self::sreg(vd, d_bit);
                    let src = self.read_fp(arena, rm, true);
                    let dst = arena.alloc_vreg();
                    arena.push_op(IrOp::FpCvt { dst, src, kind: FpCvtKind::F64ToF32 });
                    self.write_fp(arena, sd, dst, false);
                } else {
                    let sm = Self::sreg(vm, m_bit);
                    let dd = Self::dreg(vd, d_bit);
                    let src = self.read_fp(arena, sm, false);
                    let dst = arena.alloc_vreg();
                    arena.push_op(IrOp::FpCvt { dst, src, kind: FpCvtKind::F32ToF64 });
                    self.write_fp(arena, dd, dst, true);
                }
                true
            }
            (0b1000, _) => {
                // VCVT from S32/U32 stored in FP single register `Sm` into `Sd`/`Dd`.
                // `FpCvt` consumes the FP single `VReg` directly (matches `backend::ir_x64::emit_fp_cvt`).
                let sm = Self::sreg(op & 0xF, (op & (1 << 5)) != 0);
                let fp_src = self.read_fp(arena, sm, false);
                let kind = match (double, top) {
                    (false, true) => FpCvtKind::S32ToF32,
                    (false, false) => FpCvtKind::U32ToF32,
                    (true, true) => FpCvtKind::S32ToF64,
                    (true, false) => FpCvtKind::U32ToF64,
                };
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::FpCvt { dst, src: fp_src, kind });
                self.write_fp(arena, rd, dst, double);
                true
            }
            (0b1100 | 0b1101, _) => {
                // Exact ARM VFPv2 float-to-integer conversion (NaN -> 0, FPSCR.RMode, saturation).
                arena.push_op(IrOp::ArmVfpToInt { guest_pc: a, opcode: op });
                true
            }
            _ => self.emit_interpret(arena, a, op),
        }
    }

    fn vfp_register_transfer(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let coproc = (op >> 8) & 0xF;
        let load = (op & (1 << 20)) != 0;
        let rt = (op >> 12) & 0xF;
        match (coproc, (op >> 21) & 7) {
            (10 | 11, 7) if ((op >> 16) & 0xF) == 1 => {
                if !load {
                    let val = self.read_gpr(arena, rt, a.wrapping_add(8));
                    arena.push_op(IrOp::WriteGuestFpscr { src: val });
                } else if rt == 15 {
                    let fpscr = arena.alloc_vreg();
                    arena.push_op(IrOp::ReadGuestFpscr { dst: fpscr });
                    arena.push_op(IrOp::WriteGuestFlags { src: fpscr, mask: FlagMask::NZCV });
                } else {
                    let fpscr = arena.alloc_vreg();
                    arena.push_op(IrOp::ReadGuestFpscr { dst: fpscr });
                    self.write_gpr(arena, rt, fpscr);
                }
                true
            }
            (10 | 11, 0) | (11, 1) if rt != 15 => {
                let sn = Self::sreg(
                    (op >> 16) & 0xF,
                    (coproc == 11 && ((op >> 21) & 7) == 1) || (op & (1 << 7)) != 0,
                );
                if load {
                    let fp = self.read_fp(arena, sn, false);
                    let gpr = arena.alloc_vreg();
                    arena.push_op(IrOp::GprFromFp {
                        dst_lo: gpr,
                        dst_hi: VReg::NONE,
                        src: fp,
                        double: false,
                    });
                    self.write_gpr(arena, rt, gpr);
                } else {
                    let gpr = self.read_gpr(arena, rt, a.wrapping_add(8));
                    let fp = arena.alloc_vreg();
                    arena.push_op(IrOp::FpFromGpr {
                        dst: fp,
                        src_lo: gpr,
                        src_hi: VReg::NONE,
                        double: false,
                    });
                    self.write_fp(arena, sn, fp, false);
                }
                true
            }
            _ => self.emit_interpret(arena, a, op),
        }
    }

    fn vfp_load_store(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let coproc = (op >> 8) & 0xF;
        if coproc != 10 && coproc != 11 {
            return self.emit_interpret(arena, a, op);
        }
        let double = coproc == 11;
        if ((op >> 21) & 0x7F) == 0b110_0010 {
            return self.vfp_move_pair(arena, a, op, double);
        }
        let load = (op & (1 << 20)) != 0;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let rn = (op >> 16) & 0xF;
        if writeback && rn == 15 {
            return self.emit_interpret(arena, a, op);
        }
        let imm8 = op & 0xFF;
        let offset = imm8 * 4;
        let (vd, d_bit) = ((op >> 12) & 0xF, (op & (1 << 22)) != 0);
        let first = if double {
            Self::dreg(vd, d_bit) as u32
        } else {
            Self::sreg(vd, d_bit) as u32
        };
        let is_scalar = pre && !writeback;
        if !is_scalar && (imm8 == 0 || (double && imm8 <= 1)) {
            return self.emit_interpret(arena, a, op);
        }
        let count = if is_scalar {
            1
        } else if double {
            imm8 / 2
        } else {
            imm8
        };

        let pc8 = a.wrapping_add(8);
        // PC-relative VFP literal folding from mapped immutable `.text` only.
        if self.options.fold_text_literals && load && rn == 15 && is_scalar {
            let lit = if up { pc8.wrapping_add(offset) } else { pc8.wrapping_sub(offset) };
            let bytes = if double { 8u32 } else { 4u32 };
            if lit >= self.text.base
                && lit.checked_add(bytes).is_some_and(|end| end <= self.text.end())
            {
                if !double {
                    if let Some(bits) = self.text.read32(lit) {
                        let lo = self.emit_const32(arena, bits);
                        let fp = arena.alloc_vreg();
                        arena.push_op(IrOp::FpFromGpr {
                            dst: fp,
                            src_lo: lo,
                            src_hi: VReg::NONE,
                            double: false,
                        });
                        self.write_fp(arena, (first & 31) as u8, fp, false);
                        return true;
                    }
                } else if let (Some(lo_bits), Some(hi_bits)) = (
                    self.text.read32(lit),
                    lit.checked_add(4).and_then(|n| self.text.read32(n)),
                ) {
                    let lo = self.emit_const32(arena, lo_bits);
                    let hi = self.emit_const32(arena, hi_bits);
                    let fp = arena.alloc_vreg();
                    arena.push_op(IrOp::FpFromGpr {
                        dst: fp,
                        src_lo: lo,
                        src_hi: hi,
                        double: true,
                    });
                    self.write_fp(arena, (first & 15) as u8, fp, true);
                    return true;
                }
            }
        }

        let base = self.read_gpr(arena, rn, pc8);
        if is_scalar {
            let disp = if up {
                offset as i32
            } else {
                (offset as i32).wrapping_neg()
            };
            let reg = if double {
                (first & 15) as u8
            } else {
                (first & 31) as u8
            };
            if load {
                let fp = self.emit_load_fp(arena, base, disp, double);
                self.write_fp(arena, reg, fp, double);
            } else {
                let fp = self.read_fp(arena, reg, double);
                self.emit_store_fp(arena, base, disp, fp, double);
            }
            return true;
        }

        let p_delta = if up { 0u32 } else { offset.wrapping_neg() };
        let start_addr = if p_delta == 0 {
            base
        } else {
            self.alu_imm(arena, AluOp::Add, base, p_delta as i32, IrWidth::W32, FlagMask::NONE)
        };
        let elem_bytes = if double { 8i32 } else { 4i32 };
        let mask = if double { 15u32 } else { 31u32 };
        for i in 0..count {
            let reg = ((first + i) & mask) as u8;
            let disp = (i as i32) * elem_bytes;
            if load {
                let fp = self.emit_load_fp(arena, start_addr, disp, double);
                self.write_fp(arena, reg, fp, double);
            } else {
                let fp = self.read_fp(arena, reg, double);
                self.emit_store_fp(arena, start_addr, disp, fp, double);
            }
        }
        if writeback {
            let fin_delta = if up {
                offset as i32
            } else {
                (offset as i32).wrapping_neg()
            };
            let wb = self.alu_imm(arena, AluOp::Add, base, fin_delta, IrWidth::W32, FlagMask::NONE);
            self.write_gpr(arena, rn, wb);
        }
        true
    }

    fn vfp_move_pair(&mut self, arena: &mut IrArena, a: u32, op: u32, double: bool) -> bool {
        let load = (op & (1 << 20)) != 0;
        let rt = (op >> 12) & 0xF;
        let rt2 = (op >> 16) & 0xF;
        if rt == 15 || rt2 == 15 {
            return self.emit_interpret(arena, a, op);
        }
        let (vm, m_bit) = (op & 0xF, (op & (1 << 5)) != 0);
        if double {
            let dm = Self::dreg(vm, m_bit);
            if load {
                let fp = self.read_fp(arena, dm, true);
                let lo = arena.alloc_vreg();
                let hi = arena.alloc_vreg();
                arena.push_op(IrOp::GprFromFp { dst_lo: lo, dst_hi: hi, src: fp, double: true });
                self.write_gpr(arena, rt, lo);
                self.write_gpr(arena, rt2, hi);
            } else {
                let pc8 = a.wrapping_add(8);
                let lo = self.read_gpr(arena, rt, pc8);
                let hi = self.read_gpr(arena, rt2, pc8);
                let fp = arena.alloc_vreg();
                arena.push_op(IrOp::FpFromGpr {
                    dst: fp,
                    src_lo: lo,
                    src_hi: hi,
                    double: true,
                });
                self.write_fp(arena, dm, fp, true);
            }
        } else {
            let sm = Self::sreg(vm, m_bit);
            let high = (sm + 1) & 31;
            if load {
                let fp0 = self.read_fp(arena, sm, false);
                let lo = arena.alloc_vreg();
                arena.push_op(IrOp::GprFromFp {
                    dst_lo: lo,
                    dst_hi: VReg::NONE,
                    src: fp0,
                    double: false,
                });
                self.write_gpr(arena, rt, lo);
                let fp1 = self.read_fp(arena, high, false);
                let hi = arena.alloc_vreg();
                arena.push_op(IrOp::GprFromFp {
                    dst_lo: hi,
                    dst_hi: VReg::NONE,
                    src: fp1,
                    double: false,
                });
                self.write_gpr(arena, rt2, hi);
            } else {
                let pc8 = a.wrapping_add(8);
                let lo = self.read_gpr(arena, rt, pc8);
                let fp0 = arena.alloc_vreg();
                arena.push_op(IrOp::FpFromGpr {
                    dst: fp0,
                    src_lo: lo,
                    src_hi: VReg::NONE,
                    double: false,
                });
                self.write_fp(arena, sm, fp0, false);
                let hi = self.read_gpr(arena, rt2, pc8);
                let fp1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpFromGpr {
                    dst: fp1,
                    src_lo: hi,
                    src_hi: VReg::NONE,
                    double: false,
                });
                self.write_fp(arena, high, fp1, false);
            }
        }
        true
    }

    // -----------------------------------------------------------------------
    // Thumb-1 Instruction Lowering
    // -----------------------------------------------------------------------

    fn lower_thumb(
        &mut self,
        arena: &mut IrArena,
        a: u32,
        op: u32,
        second: u32,
        next_is_label: bool,
    ) -> bool {
        let pc4 = a.wrapping_add(4);
        match op >> 13 {
            0b000 if ((op >> 11) & 3) == 0b11 => {
                // ADD / SUB 3-reg or 3-bit imm
                let field = (op >> 6) & 7;
                let rn = (op >> 3) & 7;
                let rd = op & 7;
                let aop = if (op & (1 << 9)) != 0 {
                    AluOp::Sub
                } else {
                    AluOp::Add
                };
                let lhs = self.read_gpr(arena, rn, pc4);
                let res = if (op & (1 << 10)) != 0 {
                    self.alu_imm(arena, aop, lhs, field as i32, IrWidth::W32, FlagMask::NZCV)
                } else {
                    let rhs = self.read_gpr(arena, field, pc4);
                    self.alu(arena, aop, lhs, rhs, IrWidth::W32, FlagMask::NZCV)
                };
                self.write_gpr(arena, rd, res);
                true
            }
            0b000 => {
                // LSL / LSR / ASR imm5
                let amt = ((op >> 6) & 0x1F) as u8;
                let rm = self.read_gpr(arena, (op >> 3) & 7, pc4);
                let rd = op & 7;
                let res = match ((op >> 11) & 3, amt) {
                    (0, 0) => rm,
                    (0, n) => self.shift_imm(arena, ShiftKind::Lsl, rm, n, IrWidth::W32, FlagMask::C),
                    (1, 0) => {
                        let b31 = self.shift_imm(arena, ShiftKind::Lsr, rm, 31, IrWidth::W32, FlagMask::NONE);
                        let _ = self.shift_imm(arena, ShiftKind::Lsr, b31, 1, IrWidth::W32, FlagMask::C);
                        self.emit_const32(arena, 0)
                    }
                    (1, n) => self.shift_imm(arena, ShiftKind::Lsr, rm, n, IrWidth::W32, FlagMask::C),
                    (_, 0) => {
                        let b31 = self.shift_imm(arena, ShiftKind::Lsr, rm, 31, IrWidth::W32, FlagMask::NONE);
                        let _ = self.shift_imm(arena, ShiftKind::Lsr, b31, 1, IrWidth::W32, FlagMask::C);
                        self.shift_imm(arena, ShiftKind::Asr, rm, 31, IrWidth::W32, FlagMask::NONE)
                    }
                    (_, n) => self.shift_imm(arena, ShiftKind::Asr, rm, n, IrWidth::W32, FlagMask::C),
                };
                self.emit_test_nz(arena, res);
                self.write_gpr(arena, rd, res);
                true
            }
            0b001 => {
                // MOV / CMP / ADD / SUB imm8
                let rd = (op >> 8) & 7;
                let imm = op & 0xFF;
                match (op >> 11) & 3 {
                    0 => {
                        let v = self.emit_const32(arena, imm);
                        self.emit_test_nz(arena, v);
                        self.write_gpr(arena, rd, v);
                    }
                    1 => {
                        let lhs = self.read_gpr(arena, rd, pc4);
                        arena.push_op(IrOp::AluImm {
                            dst: VReg::NONE,
                            op: AluOp::Cmp,
                            lhs,
                            imm: imm as i32,
                            width: IrWidth::W32,
                            set_flags: FlagMask::NZCV,
                        });
                    }
                    2 => {
                        let lhs = self.read_gpr(arena, rd, pc4);
                        let res = self.alu_imm(arena, AluOp::Add, lhs, imm as i32, IrWidth::W32, FlagMask::NZCV);
                        self.write_gpr(arena, rd, res);
                    }
                    _ => {
                        let lhs = self.read_gpr(arena, rd, pc4);
                        let res = self.alu_imm(arena, AluOp::Sub, lhs, imm as i32, IrWidth::W32, FlagMask::NZCV);
                        self.write_gpr(arena, rd, res);
                    }
                }
                true
            }
            0b010 if (op & (1 << 12)) != 0 => {
                // Reg-offset load/store
                let rd = op & 7;
                let rb = self.read_gpr(arena, (op >> 3) & 7, pc4);
                let ro = self.read_gpr(arena, (op >> 6) & 7, pc4);
                let addr = self.alu(arena, AluOp::Add, rb, ro, IrWidth::W32, FlagMask::NONE);
                let signed = (op & (1 << 9)) != 0;
                match ((op >> 10) & 3, signed) {
                    (0, true) => {
                        let v = self.read_gpr(arena, rd, pc4);
                        self.emit_store(arena, addr, 0, v, IrWidth::W16);
                    }
                    (1, true) => {
                        let v = self.emit_load(arena, addr, 0, IrWidth::W8, true);
                        self.write_gpr(arena, rd, v);
                    }
                    (2, true) => {
                        let v = self.emit_load(arena, addr, 0, IrWidth::W16, false);
                        self.write_gpr(arena, rd, v);
                    }
                    (_, true) => {
                        let v = self.emit_load(arena, addr, 0, IrWidth::W16, true);
                        self.write_gpr(arena, rd, v);
                    }
                    (0, false) => {
                        let v = self.read_gpr(arena, rd, pc4);
                        self.emit_store(arena, addr, 0, v, IrWidth::W32);
                    }
                    (1, false) => {
                        let v = self.read_gpr(arena, rd, pc4);
                        self.emit_store(arena, addr, 0, v, IrWidth::W8);
                    }
                    (2, false) => {
                        let v = self.emit_load(arena, addr, 0, IrWidth::W32, false);
                        self.write_gpr(arena, rd, v);
                    }
                    (_, false) => {
                        let v = self.emit_load(arena, addr, 0, IrWidth::W8, false);
                        self.write_gpr(arena, rd, v);
                    }
                }
                true
            }
            0b010 if (op & (1 << 11)) != 0 => {
                // LDR Rd, [PC, #imm8*4]
                let rd = (op >> 8) & 7;
                let lit = (pc4 & !3).wrapping_add((op & 0xFF) * 4);
                if self.options.fold_text_literals
                    && lit >= self.text.base
                    && lit.checked_add(4).is_some_and(|end| end <= self.text.end())
                {
                    if let Some(val) = self.text.read32(lit) {
                        let v = self.emit_const32(arena, val);
                        self.write_gpr(arena, rd, v);
                        return true;
                    }
                }
                let base = self.emit_const32(arena, lit);
                let val = self.emit_load(arena, base, 0, IrWidth::W32, false);
                self.write_gpr(arena, rd, val);
                true
            }
            0b010 if (op & (1 << 10)) != 0 => self.thumb_high_register(arena, a, op),
            0b010 => self.thumb_alu(arena, a, op),
            0b011 => {
                let rd = op & 7;
                let rb = self.read_gpr(arena, (op >> 3) & 7, pc4);
                let byte = (op & (1 << 12)) != 0;
                let off = (((op >> 6) & 0x1F) * if byte { 1 } else { 4 }) as i32;
                let width = if byte { IrWidth::W8 } else { IrWidth::W32 };
                if (op & (1 << 11)) != 0 {
                    let v = self.emit_load(arena, rb, off, width, false);
                    self.write_gpr(arena, rd, v);
                } else {
                    let v = self.read_gpr(arena, rd, pc4);
                    self.emit_store(arena, rb, off, v, width);
                }
                true
            }
            0b100 if (op & (1 << 12)) != 0 => {
                // LDR / STR Rd, [SP, #imm8*4]
                let rd = (op >> 8) & 7;
                let off = ((op & 0xFF) * 4) as i32;
                let sp = self.read_gpr(arena, 13, pc4);
                if (op & (1 << 11)) != 0 {
                    let v = self.emit_load(arena, sp, off, IrWidth::W32, false);
                    self.write_gpr(arena, rd, v);
                } else {
                    let v = self.read_gpr(arena, rd, pc4);
                    self.emit_store(arena, sp, off, v, IrWidth::W32);
                }
                true
            }
            0b100 => {
                // LDRH / STRH Rd, [Rb, #imm5*2]
                let rd = op & 7;
                let rb = self.read_gpr(arena, (op >> 3) & 7, pc4);
                let off = (((op >> 6) & 0x1F) * 2) as i32;
                if (op & (1 << 11)) != 0 {
                    let v = self.emit_load(arena, rb, off, IrWidth::W16, false);
                    self.write_gpr(arena, rd, v);
                } else {
                    let v = self.read_gpr(arena, rd, pc4);
                    self.emit_store(arena, rb, off, v, IrWidth::W16);
                }
                true
            }
            0b101 if (op & (1 << 12)) != 0 => self.thumb_misc(arena, a, op),
            0b101 => {
                // ADD Rd, SP / PC, #imm8*4
                let rd = (op >> 8) & 7;
                let off = (op & 0xFF) * 4;
                let res = if (op & (1 << 11)) != 0 {
                    let sp = self.read_gpr(arena, 13, pc4);
                    if off == 0 {
                        sp
                    } else {
                        self.alu_imm(arena, AluOp::Add, sp, off as i32, IrWidth::W32, FlagMask::NONE)
                    }
                } else {
                    self.emit_const32(arena, (pc4 & !3).wrapping_add(off))
                };
                self.write_gpr(arena, rd, res);
                true
            }
            0b110 if (op & (1 << 12)) != 0 => match (op >> 8) & 0xF {
                0xF => self.emit_svc(arena, a.wrapping_add(2), op & 0xFF),
                0xE => self.emit_interpret(arena, a, op),
                c => {
                    let cond = IrCond::from_u32(c).unwrap();
                    let s8 = (((op & 0xFF) << 24) as i32 >> 24) as u32;
                    let target = pc4.wrapping_add(s8 << 1);
                    self.emit_cond_branch(arena, a, a.wrapping_add(2), cond, target, true, next_is_label)
                }
            },
            0b110 => {
                // LDMIA / STMIA
                let rb = (op >> 8) & 7;
                let list = op & 0xFF;
                let base = self.read_gpr(arena, rb, pc4);
                if list == 0 {
                    let updated = self.alu_imm(arena, AluOp::Add, base, 0x40, IrWidth::W32, FlagMask::NONE);
                    self.write_gpr(arena, rb, updated);
                    return true;
                }
                let load = (op & (1 << 11)) != 0;
                let span = list.count_ones() * 4;
                let mut idx = 0i32;
                for r in 0..8u32 {
                    if (list & (1 << r)) == 0 {
                        continue;
                    }
                    if load {
                        let v = self.emit_load(arena, base, idx * 4, IrWidth::W32, false);
                        self.write_gpr(arena, r, v);
                    } else {
                        let v = if r == rb {
                            base
                        } else {
                            self.read_gpr(arena, r, pc4)
                        };
                        self.emit_store(arena, base, idx * 4, v, IrWidth::W32);
                    }
                    idx += 1;
                }
                if !(load && (list & (1 << rb)) != 0) {
                    let updated = self.alu_imm(arena, AluOp::Add, base, span as i32, IrWidth::W32, FlagMask::NONE);
                    self.write_gpr(arena, rb, updated);
                }
                true
            }
            _ => match op >> 11 {
                0b11100 => {
                    let s11 = (((op & 0x7FF) << 21) as i32 >> 21) as u32;
                    self.emit_jump(arena, pc4.wrapping_add(s11 << 1), true)
                }
                0b11110 if matches!(second >> 11, 0b11111 | 0b11101) => {
                    let high = ((((op & 0x7FF) << 21) as i32 >> 21) << 12) as u32;
                    let target = pc4.wrapping_add(high).wrapping_add((second & 0x7FF) << 1);
                    if (second >> 11) == 0b11111 {
                        self.emit_call(arena, pc4 | 1, target, true);
                    } else {
                        self.emit_call(arena, pc4 | 1, target & !3, false);
                    }
                    true
                }
                _ => self.emit_interpret(arena, a, op),
            },
        }
    }

    fn thumb_alu(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = op & 7;
        let rs = (op >> 3) & 7;
        let pc4 = a.wrapping_add(4);
        match (op >> 6) & 0xF {
            0x0 => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::And, lhs, rhs, IrWidth::W32, FlagMask::NZ);
                self.write_gpr(arena, rd, res);
            }
            0x1 => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Xor, lhs, rhs, IrWidth::W32, FlagMask::NZ);
                self.write_gpr(arena, rd, res);
            }
            kind @ (0x2 | 0x3 | 0x4 | 0x7) => {
                let src = self.read_gpr(arena, rd, pc4);
                let amt = self.read_gpr(arena, rs, pc4);
                let skind = match kind {
                    0x2 => ShiftKind::Lsl,
                    0x3 => ShiftKind::Lsr,
                    0x4 => ShiftKind::Asr,
                    _ => ShiftKind::Ror,
                };
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::ShiftCarry {
                    dst,
                    kind: skind,
                    src,
                    amount: amt,
                    width: IrWidth::W32,
                    set_flags: FlagMask::C,
                });
                self.emit_test_nz(arena, dst);
                self.write_gpr(arena, rd, dst);
            }
            0x5 => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Adc, lhs, rhs, IrWidth::W32, FlagMask::NZCV);
                self.write_gpr(arena, rd, res);
            }
            0x6 => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Sbc, lhs, rhs, IrWidth::W32, FlagMask::NZCV);
                self.write_gpr(arena, rd, res);
            }
            0x8 => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                arena.push_op(IrOp::Alu {
                    dst: VReg::NONE,
                    op: AluOp::Test,
                    lhs,
                    rhs,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZ,
                });
            }
            0x9 => {
                let zero = self.emit_const32(arena, 0);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Sub, zero, rhs, IrWidth::W32, FlagMask::NZCV);
                self.write_gpr(arena, rd, res);
            }
            0xA => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                arena.push_op(IrOp::Alu {
                    dst: VReg::NONE,
                    op: AluOp::Cmp,
                    lhs,
                    rhs,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
            }
            0xB => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                arena.push_op(IrOp::Alu {
                    dst: VReg::NONE,
                    op: AluOp::Cmn,
                    lhs,
                    rhs,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
            }
            0xC => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Or, lhs, rhs, IrWidth::W32, FlagMask::NZ);
                self.write_gpr(arena, rd, res);
            }
            0xD => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Mul, lhs, rhs, IrWidth::W32, FlagMask::NONE);
                self.emit_test_nz(arena, res);
                self.write_gpr(arena, rd, res);
            }
            0xE => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Bic, lhs, rhs, IrWidth::W32, FlagMask::NZ);
                self.write_gpr(arena, rd, res);
            }
            _ => {
                let src = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Not, src, VReg::NONE, IrWidth::W32, FlagMask::NONE);
                self.emit_test_nz(arena, res);
                self.write_gpr(arena, rd, res);
            }
        }
        true
    }

    fn thumb_high_register(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = (op & 7) | ((op >> 4) & 8);
        let rs = (op >> 3) & 0xF;
        let pc4 = a.wrapping_add(4);
        match (op >> 8) & 3 {
            0 if rd == 15 => {
                let src = self.read_gpr(arena, rs, pc4);
                let sum = self.alu_imm(arena, AluOp::Add, src, pc4 as i32, IrWidth::W32, FlagMask::NONE);
                // Non-interworking Thumb PC write keeps Thumb bit = 1.
                let tagged = self.alu_imm(arena, AluOp::Or, sum, 1, IrWidth::W32, FlagMask::NONE);
                self.emit_jump_to_vreg(arena, tagged)
            }
            0 => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                let res = self.alu(arena, AluOp::Add, lhs, rhs, IrWidth::W32, FlagMask::NONE);
                self.write_gpr(arena, rd, res);
                true
            }
            1 => {
                let lhs = self.read_gpr(arena, rd, pc4);
                let rhs = self.read_gpr(arena, rs, pc4);
                arena.push_op(IrOp::Alu {
                    dst: VReg::NONE,
                    op: AluOp::Cmp,
                    lhs,
                    rhs,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
                true
            }
            2 if rd == 15 && rs == 14 => {
                let lr = self.read_gpr(arena, 14, pc4);
                let tagged = self.alu_imm(arena, AluOp::Or, lr, 1, IrWidth::W32, FlagMask::NONE);
                self.emit_return_to_vreg(arena, tagged)
            }
            2 if rd == 15 => {
                let src = self.read_gpr(arena, rs, pc4);
                let tagged = self.alu_imm(arena, AluOp::Or, src, 1, IrWidth::W32, FlagMask::NONE);
                self.emit_jump_to_vreg(arena, tagged)
            }
            2 => {
                let src = self.read_gpr(arena, rs, pc4);
                self.write_gpr(arena, rd, src);
                true
            }
            _ if (op & (1 << 7)) != 0 => {
                // Thumb BLX Rm
                let next = a.wrapping_add(2);
                let link = next | 1;
                let target = self.read_gpr(arena, rs, pc4);
                let lr_v = self.emit_const32(arena, link);
                self.write_gpr(arena, 14, lr_v);
                arena.push_op(IrOp::CallIndirect { target, link_pc: link, caller_thumb: true });
                true
            }
            _ if rs == 14 => {
                let lr = self.read_gpr(arena, 14, pc4);
                self.emit_return_to_vreg(arena, lr)
            }
            _ => {
                let target = self.read_gpr(arena, rs, pc4);
                self.emit_jump_to_vreg(arena, target)
            }
        }
    }

    fn thumb_misc(&mut self, arena: &mut IrArena, a: u32, op: u32) -> bool {
        let rd = op & 7;
        let rm = (op >> 3) & 7;
        let pc4 = a.wrapping_add(4);
        match (op >> 8) & 0xF {
            0b0000 => {
                let off = ((op & 0x7F) * 4) as i32;
                let sp = self.read_gpr(arena, 13, pc4);
                let aop = if (op & (1 << 7)) != 0 {
                    AluOp::Sub
                } else {
                    AluOp::Add
                };
                let res = self.alu_imm(arena, aop, sp, off, IrWidth::W32, FlagMask::NONE);
                self.write_gpr(arena, 13, res);
                true
            }
            0b0010 => {
                let src = self.read_gpr(arena, rm, pc4);
                let (from, signed) = match (op >> 6) & 3 {
                    0 => (IrWidth::W16, true),
                    1 => (IrWidth::W8, true),
                    2 => (IrWidth::W16, false),
                    _ => (IrWidth::W8, false),
                };
                let dst = arena.alloc_vreg();
                arena.push_op(IrOp::Extend { dst, src, from, to: IrWidth::W32, signed });
                self.write_gpr(arena, rd, dst);
                true
            }
            0b1010 => {
                let src = self.read_gpr(arena, rm, pc4);
                let dst = arena.alloc_vreg();
                match (op >> 6) & 3 {
                    0 => arena.push_op(IrOp::Bswap { dst, src, width: IrWidth::W32 }),
                    1 => arena.push_op(IrOp::Rev16 { dst, src }),
                    3 => arena.push_op(IrOp::RevSh { dst, src }),
                    _ => return self.emit_interpret(arena, a, op),
                }
                self.write_gpr(arena, rd, dst);
                true
            }
            0b0110 | 0b1111 => true, // CPS / SETEND / NOP hints (matches Stage 1)
            0b0100 | 0b0101 | 0b1100 | 0b1101 => {
                let list = op & 0xFF;
                let extra = (op & (1 << 8)) != 0;
                let count = list.count_ones() + (extra as u32);
                if count == 0 {
                    return self.emit_interpret(arena, a, op);
                }
                let sp = self.read_gpr(arena, 13, pc4);
                let delta = (count * 4) as i32;
                if (op & (1 << 11)) != 0 {
                    // POP {rlist, pc}
                    let new_sp = self.alu_imm(arena, AluOp::Add, sp, delta, IrWidth::W32, FlagMask::NONE);
                    let mut idx = 0i32;
                    for r in 0..8u32 {
                        if (list & (1 << r)) != 0 {
                            let v = self.emit_load(arena, sp, idx * 4, IrWidth::W32, false);
                            self.write_gpr(arena, r, v);
                            idx += 1;
                        }
                    }
                    let pc_val = extra.then(|| self.emit_load(arena, sp, idx * 4, IrWidth::W32, false));
                    self.write_gpr(arena, 13, new_sp);
                    if let Some(target) = pc_val {
                        return self.emit_return_to_vreg(arena, target);
                    }
                } else {
                    // PUSH {rlist, lr}
                    let new_sp = self.alu_imm(arena, AluOp::Sub, sp, delta, IrWidth::W32, FlagMask::NONE);
                    let mut idx = 0i32;
                    for r in 0..8u32 {
                        if (list & (1 << r)) != 0 {
                            let v = self.read_gpr(arena, r, pc4);
                            self.emit_store(arena, new_sp, idx * 4, v, IrWidth::W32);
                            idx += 1;
                        }
                    }
                    if extra {
                        let lr = self.read_gpr(arena, 14, pc4);
                        self.emit_store(arena, new_sp, idx * 4, lr, IrWidth::W32);
                    }
                    self.write_gpr(arena, 13, new_sp);
                }
                true
            }
            _ => self.emit_interpret(arena, a, op),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::arm32::discover::{Function, Source};
    use crate::ir::verify_ir;
    use std::collections::BTreeSet;

    fn arm_seg(base: u32, words: &[u32]) -> Segment {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Segment::new(base, bytes)
    }

    fn thumb_seg(base: u32, hws: &[u16]) -> Segment {
        let mut bytes = Vec::with_capacity(hws.len() * 2);
        for &h in hws {
            bytes.extend_from_slice(&h.to_le_bytes());
        }
        Segment::new(base, bytes)
    }

    #[test]
    fn lifts_arm_dp_cond_mem_and_media() {
        let base = 0x0010_0000u32;
        let words = [
            0xE280_1004, // 0x00: add r1, r0, #4
            0xE351_000A, // 0x04: cmp r1, #10
            0x03A0_0001, // 0x08: moveq r0, #1 (Select fast path)
            0x1581_0000, // 0x0C: strne r0, [r1] (diamond micro-block)
            0xE6BF_2F31, // 0x10: rev r2, r1
            0xE610_3F91, // 0x14: sadd8 r3, r0, r1 (ArmMediaParallel)
            0xE12F_FF1E, // 0x18: bx lr
        ];
        let seg = arm_seg(base, &words);
        let insns: Vec<u32> = (0..words.len()).map(|i| base + (i as u32) * 4).collect();
        let mut labels = BTreeSet::new();
        labels.insert(base);
        let func = Function {
            source: Source::Entry,
            mode: Mode::Arm,
            instructions: insns,
            labels,
        };
        let mut arena = IrArena::new();
        lift_function(base, &func, 0, &seg, &|_| false, CompileOptions::ir_default(), &mut arena);
        assert!(verify_ir(&arena).is_ok(), "{:?}", verify_ir(&arena));
        assert_eq!(arena.entry_guest_pc, base);
        assert!(!arena.entry_thumb);
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Select { .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::ArmMediaParallel { .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Bswap { .. })));
    }

    #[test]
    fn lifts_arm_shifts_carry_and_imm_rotate() {
        let base = 0x0010_1000u32;
        let words = [
            0xE3B0_0C01, // movs r0, #0x100 (rot=24 != 0 -> SetCarry)
            0xE1B0_1020, // movs r1, r0, lsr #32 (C = bit 31)
            0xE1B0_2061, // movs r2, r1, rrx
            0xE1B0_3412, // movs r3, r2, lsl r4 (reg shift -> ShiftCarry)
            0xE12F_FF1E, // bx lr
        ];
        let seg = arm_seg(base, &words);
        let insns: Vec<u32> = (0..words.len()).map(|i| base + (i as u32) * 4).collect();
        let mut labels = BTreeSet::new();
        labels.insert(base);
        let func = Function {
            source: Source::Entry,
            mode: Mode::Arm,
            instructions: insns,
            labels,
        };
        let mut arena = IrArena::new();
        lift_function(base, &func, 0, &seg, &|_| false, CompileOptions::ir_default(), &mut arena);
        assert!(verify_ir(&arena).is_ok(), "{:?}", verify_ir(&arena));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::SetCarry { .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Rrx { .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::ShiftCarry { .. })));
    }

    #[test]
    fn lifts_arm_vfp_and_vldm_imm0_interpret() {
        let base = 0x0010_2000u32;
        let words = [
            0xEE34_4A05, // 0x00: vadd.f32 s8, s8, s10 (s8 >= bank 8 -> guard)
            0xEEBD_0BC0, // 0x04: vcvt.s32.f64 s0, d0 (ArmVfpToInt)
            0xECBD_0A00, // 0x08: vpop {imm8=0} -> Interpret mid-block
            0xE12F_FF1E, // 0x0C: bx lr (must be lifted in continuation block!)
        ];
        let seg = arm_seg(base, &words);
        let insns: Vec<u32> = (0..words.len()).map(|i| base + (i as u32) * 4).collect();
        let mut labels = BTreeSet::new();
        labels.insert(base);
        let func = Function {
            source: Source::Entry,
            mode: Mode::Arm,
            instructions: insns,
            labels,
        };
        let mut arena = IrArena::new();
        lift_function(base, &func, 0, &seg, &|_| false, CompileOptions::ir_default(), &mut arena);
        assert!(verify_ir(&arena).is_ok(), "{:?}", verify_ir(&arena));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::ArmVfpVectorGuard { .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::ArmVfpToInt { .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Interpret { guest_pc: 0x0010_2008, .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Return { .. })));
        assert!(arena.guest_to_block.iter().any(|&(pc, _)| pc == 0x0010_200C));
    }

    #[test]
    fn lifts_thumb_function_and_bl() {
        let base = 0x0020_0000u32;
        let hws = [
            0xB510, // 0x00: push {r4, lr}
            0x2005, // 0x02: movs r0, #5
            0x4802, // 0x04: ldr r0, [pc, #8]
            0xF000, // 0x06: bl +0x10
            0xF808, // 0x08: (bl low halfword)
            0xBD10, // 0x0A: pop {r4, pc}
            0x0000, // 0x0C: pad
            0x0000, // 0x0E: lit = 0x12345678
            0x1234, // 0x10: (lit hi)
        ];
        let seg = thumb_seg(base, &hws);
        let insns = vec![base, base + 0x02, base + 0x04, base + 0x06, base + 0x0A];
        let mut labels = BTreeSet::new();
        labels.insert(base);
        labels.insert(base + 0x0A);
        let func = Function {
            source: Source::Entry,
            mode: Mode::Thumb,
            instructions: insns,
            labels,
        };
        let mut arena = IrArena::new();
        lift_function(
            base,
            &func,
            0,
            &seg,
            &|k| k == (base + 0x1A) | 1,
            CompileOptions::ir_default(),
            &mut arena,
        );
        assert!(verify_ir(&arena).is_ok(), "{:?}", verify_ir(&arena));
        assert!(arena.entry_thumb);
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::CallDirect { caller_thumb: true, callee_thumb: true, .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Return { .. })));
    }

    #[test]
    fn lifts_arm_block_transfer_usat0_dual_mul_and_trampoline() {
        let base = 0x0010_3000u32;
        let entry = base + 0x04;
        let words = [
            0xE92D_4010, // 0x00: push {r4, lr}
            0xE8BD_8010, // 0x04: entry: pop {r4, pc} (insns[0] != entry -> trampoline)
            0xE920_0003, // 0x08: stmdb r0!, {r0, r1} (rn lowest)
            0xE921_0003, // 0x0C: stmdb r1!, {r0, r1} (rn non-lowest -> stores fin)
            0xE6E0_2011, // 0x10: usat r2, #0, r1 (avoids width_bits == 0)
            0xE703_F112, // 0x14: smuad r3, r2, r1 (op1=10000, ra=15)
            0xE12F_FF1E, // 0x18: bx lr
        ];
        let seg = arm_seg(base, &words);
        let insns: Vec<u32> = (0..words.len()).map(|i| base + (i as u32) * 4).collect();
        let mut labels = BTreeSet::new();
        labels.insert(base);
        labels.insert(entry);
        labels.insert(base + 0x08);
        let func = Function {
            source: Source::Entry,
            mode: Mode::Arm,
            instructions: insns,
            labels,
        };
        let mut arena = IrArena::new();
        lift_function(entry, &func, 7, &seg, &|_| false, CompileOptions::ir_default(), &mut arena);
        assert!(verify_ir(&arena).is_ok(), "{:?}", verify_ir(&arena));
        assert_eq!(arena.func_idx, 7);
        assert!(arena.is_entry);
        assert!(arena.guest_to_block.iter().any(|&(pc, _)| pc == entry));
        assert!(!arena.ops.iter().any(|op| matches!(
            op,
            IrOp::Saturate { op: SatOp::SSat | SatOp::USat, width_bits: 0, .. }
        )));
    }
}
