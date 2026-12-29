//! PowerPC 32-bit (GameCube Gekko / Wii Broadway) -> flat basic-block micro-IR lifter.
//!
//! Lifts a single [`discover::Function`] into self-contained per-block SSA [`IrOp`]s
//! inside a reusable [`IrArena`], targeting [`Ppc32Context`](super::abi::Ppc32Context)
//! and [`ppc_helper`](super::helpers::ppc_helper).
//!
//! ## Guest register mapping (`GuestReg`, 1:1 with `Ppc32Context` byte offsets)
//! - `0..32`: `r0..r31`
//! - `32`: `PC`
//! - `33`: `LR`
//! - `34`: `CTR`
//! - `35`: `XER` (`bit 31 = SO`, `bit 30 = OV`, `bit 29 = CA`, `bits 6..0 = byte count`)
//! - `36..44`: `CR0..CR7` (4-bit field `0..15`: bit 3 = LT/FX, bit 2 = GT/FEX, bit 1 = EQ/VX, bit 0 = SO/OX)
//! - `44..52`: `GQR0..GQR7`
//! - `52`: `HID2` (`HID2_PSE = 1 << 29`, `HID2_LSQE = 1 << 28`)
//! - `53`: `FPSCR` (accessed via `IrOp::ReadGuestFpscr` / `IrOp::WriteGuestFpscr` so host MXCSR/FPCR stay synced)
//! - `54`: `MSR` (`MSR_POW = 1 << 18`, `MSR_EE = 1 << 15`, `MSR_PR = 1 << 14`, `MSR_FP = 1 << 13`, `MSR_ME = 1 << 12`, `MSR_IR = 1 << 5`, `MSR_DR = 1 << 4`, `MSR_RI = 1 << 1`)
//! - `55`: `TB_LO` (lower 32 bits of timebase, `mftb` TBR 268)
//! - `56`: `TB_HI` (upper 32 bits of timebase, `mftb` TBR 269)
//! - `57`: `SRR0` (SPR 26)
//! - `58`: `SRR1` (SPR 27)
//!
//! ## FP register mapping (`f0..f31`, always `double: true`)
//! - `ps0(fr) = (fr * 2) as u8` (offset `fr * 16` inside `fpr: [[f64; 2]; 32]`)
//! - `ps1(fr) = (fr * 2 + 1) as u8` (offset `fr * 16 + 8`)

use crate::arch::ppc32::abi::{
    HID2_PSE, MSR_FP, MSR_POW, MSR_PR, MSR_RFI_MASK, MSR_SAFE_INLINE_MASK, XER_CA, XER_OV,
};
use crate::arch::ppc32::discover;
use crate::binary::Segment;
use crate::ir::{
    AluOp, FlagMask, FpBinOp, FpCvtKind, FpMlaOp, FpUnaryOp, GuestReg, IrArena, IrCond, IrOp,
    IrWidth, PpcHelperKind, ShiftKind, VReg, NO_PAGE_GROUP,
};
use crate::runtime::CompileOptions;

const REG_LR: GuestReg = GuestReg(33);
const REG_CTR: GuestReg = GuestReg(34);
const REG_XER: GuestReg = GuestReg(35);
const REG_CR0: u8 = 36;
const REG_GQR0: u8 = 44;
const REG_HID2: GuestReg = GuestReg(52);
const REG_MSR: GuestReg = GuestReg(54);
const REG_TB_LO: GuestReg = GuestReg(55);
const REG_TB_HI: GuestReg = GuestReg(56);
const REG_SRR0: GuestReg = GuestReg(57);
const REG_SRR1: GuestReg = GuestReg(58);

#[inline]
fn is_ppc_fp_insn(insn: u32) -> bool {
    let op = insn >> 26;
    match op {
        4 => ((insn >> 1) & 0x3FF) != 1014,
        48..=57 | 59..=61 | 63 => true,
        31 => matches!(
            (insn >> 1) & 0x3FF,
            535 | 567 | 599 | 631 | 663 | 695 | 727 | 759 | 983
        ),
        _ => false,
    }
}

const F64_ONE_HI: u32 = 0x3FF0_0000;
const F64_HALF_HI: u32 = 0x3FE0_0000;
const FCTIW_UPPER: u32 = 0xFFF8_0000;
/// `FPSCR` bits cleared by `mcrfs` (IBM bits 0, 3, 4..12, 21..23).
const MCRFS_CLEAR_MASK: u32 = 0x9FF8_0700;

#[inline(always)]
const fn gpr(r: u8) -> GuestReg {
    GuestReg(r)
}

#[inline(always)]
const fn cr_reg(field: u8) -> GuestReg {
    GuestReg(REG_CR0 + field)
}

#[inline(always)]
const fn gqr_reg(idx: u8) -> GuestReg {
    GuestReg(REG_GQR0 + idx)
}

#[inline(always)]
const fn ps0(fr: u8) -> u8 {
    fr * 2
}

#[inline(always)]
const fn ps1(fr: u8) -> u8 {
    fr * 2 + 1
}

/// Computes the PowerPC bitmask covering IBM bits `mb..=me` inclusive (bit 0 = MSB).
#[inline(always)]
const fn ppc_mask(mb: u8, me: u8) -> u32 {
    let start = 0xFFFF_FFFFu32 >> mb;
    let end = 0xFFFF_FFFFu32 << (31 - me);
    if mb <= me {
        start & end
    } else {
        start | end
    }
}

#[derive(Clone, Copy)]
struct PendingPatch {
    op_idx: usize,
    target_pc: u32,
    is_fallthrough: bool,
}

#[derive(Clone, Copy)]
struct LastCmp {
    bf: u8,
    unsigned: bool,
    lhs: VReg,
    rhs: VReg,
    imm_opt: Option<i32>,
}

/// Reusable scratch buffers for [`lift_function_with_scratch`] to avoid per-function heap churn.
#[derive(Default)]
pub struct LiftScratch {
    sorted_addrs: Vec<u32>,
    labels: Vec<u32>,
    label_to_block: Vec<(u32, u32)>,
    patches: Vec<PendingPatch>,
    deferred_traps: Vec<(usize, u32, u32)>,
    deferred_yields: Vec<(usize, u32)>,
}

impl LiftScratch {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn clear(&mut self) {
        self.sorted_addrs.clear();
        self.labels.clear();
        self.label_to_block.clear();
        self.patches.clear();
        self.deferred_traps.clear();
        self.deferred_yields.clear();
    }
}

/// Convenience wrapper around [`lift_function_with_scratch`] for single-call lifting and tests.
pub fn lift_function(
    entry: u32,
    func: &discover::Function,
    func_idx: u32,
    text: &Segment,
    known_targets: &dyn Fn(u32) -> bool,
    options: CompileOptions,
    arena: &mut IrArena,
) {
    let mut scratch = LiftScratch::new();
    lift_function_with_scratch(
        entry,
        func,
        func_idx,
        text,
        known_targets,
        &[],
        options,
        arena,
        &mut scratch,
    );
}

/// Lifts a discovered PPC32 function into flat basic-block micro-IR in `arena`,
/// reusing caller-owned [`LiftScratch`] buffers.
#[allow(clippy::too_many_arguments)]
pub fn lift_function_with_scratch(
    entry: u32,
    func: &discover::Function,
    func_idx: u32,
    text: &Segment,
    known_targets: &dyn Fn(u32) -> bool,
    yield_pcs: &[u32],
    options: CompileOptions,
    arena: &mut IrArena,
    scratch: &mut LiftScratch,
) {
    arena.clear();
    scratch.clear();
    arena.entry_guest_pc = entry;
    arena.entry_thumb = false;
    arena.func_idx = func_idx;
    arena.is_entry = func.labels.contains(&entry);

    let insns = &func.instructions;
    if insns.is_empty() {
        let opcode = text.read32_be(entry).unwrap_or(0);
        let b0 = arena.begin_block(entry, false);
        if options.emit_stale_checks {
            arena.push_op(IrOp::StaleCheck { guest_pc: entry });
        }
        arena.push_op(IrOp::Interpret { guest_pc: entry, opcode });
        arena.end_block(b0);
        return;
    }

    // Collect internal branch labels that actually exist in `insns`.
    let mut sorted = true;
    for w in insns.windows(2) {
        if w[0].0 >= w[1].0 {
            sorted = false;
            break;
        }
    }
    scratch.labels.reserve(func.labels.len());
    if sorted {
        let mut ci = 0usize;
        for &lbl in &func.labels {
            while ci < insns.len() && insns[ci].0 < lbl {
                ci += 1;
            }
            if ci < insns.len() && insns[ci].0 == lbl {
                scratch.labels.push(lbl);
                ci += 1;
            }
        }
    } else {
        scratch.sorted_addrs.reserve(insns.len());
        for &(a, _) in insns {
            scratch.sorted_addrs.push(a);
        }
        scratch.sorted_addrs.sort_unstable();
        scratch.sorted_addrs.dedup();
        let mut ci = 0usize;
        for &lbl in &func.labels {
            while ci < scratch.sorted_addrs.len() && scratch.sorted_addrs[ci] < lbl {
                ci += 1;
            }
            if ci < scratch.sorted_addrs.len() && scratch.sorted_addrs[ci] == lbl {
                scratch.labels.push(lbl);
                ci += 1;
            }
        }
    }

    let mut lifter = Lifter {
        known_targets,
        yield_pcs,
        labels: &mut scratch.labels,
        label_to_block: &mut scratch.label_to_block,
        patches: &mut scratch.patches,
        deferred_traps: &mut scratch.deferred_traps,
        deferred_yields: &mut scratch.deferred_yields,
        check_msr_fp: options.check_ppc_msr_fp,
        fp_checked: false,
        cur_block: 0,
        block_open: false,
        cur_budget_op: None,
        cur_block_insns: 0,
        last_was_interpret: false,
        last_cmp: None,
        last_cr0_res: None,
        known_single_fp: 0,
    };

    let mut stale_emitted = false;
    if lifter.has_label(entry) && insns[0].0 != entry {
        let tramp = lifter.begin_synthetic_block(arena, entry);
        if options.emit_stale_checks {
            arena.push_op(IrOp::StaleCheck { guest_pc: entry });
            stale_emitted = true;
        }
        lifter.emit_local_branch(arena, entry);
        lifter.close_block(arena);
        let _ = tramp;
    }

    let mut i = 0usize;
    while i < insns.len() {
        let (addr, insn) = insns[i];
        let is_label = lifter.has_label(addr);
        let force_post_interpret = lifter.last_was_interpret && !is_label;
        lifter.last_was_interpret = false;

        if is_label || (!lifter.block_open && (i == 0 || force_post_interpret)) {
            if lifter.block_open {
                lifter.emit_local_branch(arena, addr);
                lifter.close_block(arena);
            }
            lifter.finalize_budget(arena);
            let bid = arena.begin_block(addr, false);
            if is_label {
                lifter.label_to_block.push((addr, bid));
            }
            lifter.cur_block = bid;
            lifter.block_open = true;
            lifter.last_cmp = None;
            lifter.last_cr0_res = None;
            lifter.known_single_fp = 0;
            lifter.fp_checked = false;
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
            i += 1;
            continue;
        }

        lifter.cur_block_insns = lifter.cur_block_insns.saturating_add(1);
        let next_addr = addr.wrapping_add(4);
        let next_is_label =
            i + 1 < insns.len() && insns[i + 1].0 == next_addr && lifter.has_label(next_addr);

        let fell_through = lifter.lower_insn(arena, addr, insn, next_is_label);

        if !fell_through {
            if lifter.block_open {
                lifter.close_block(arena);
            }
            if lifter.last_was_interpret {
                lifter.finalize_budget(arena);
            }
        } else if i + 1 < insns.len() && insns[i + 1].0 != next_addr {
            lifter.emit_branch_or_tail(arena, next_addr);
            lifter.close_block(arena);
        }

        i += 1;
    }

    if lifter.block_open {
        let fallthrough = insns[insns.len() - 1].0.wrapping_add(4);
        lifter.emit_branch_or_tail(arena, fallthrough);
        lifter.close_block(arena);
    }
    lifter.finalize_budget(arena);

    for (br_idx, trap_pc, trap_insn) in lifter.deferred_traps.drain(..) {
        let trap_bb = arena.begin_block(trap_pc, false);
        arena.guest_to_block.pop();
        arena.push_op(IrOp::Interpret { guest_pc: trap_pc, opcode: trap_insn });
        arena.end_block(trap_bb);
        match &mut arena.ops[br_idx] {
            IrOp::BranchZero { target_block, .. } => *target_block = trap_bb,
            other => panic!("PPC32 lifter internal error: bad deferred trap op {other:?}"),
        }
    }

    for (br_idx, yield_pc) in lifter.deferred_yields.drain(..) {
        let yield_bb = arena.begin_block(yield_pc, false);
        arena.guest_to_block.pop();
        arena.push_op(IrOp::Yield { guest_pc: yield_pc });
        arena.end_block(yield_bb);
        match &mut arena.ops[br_idx] {
            IrOp::BranchCond { target_block, .. }
            | IrOp::BranchZero { target_block, .. } => *target_block = yield_bb,
            other => panic!("PPC32 lifter internal error: bad deferred yield op {other:?}"),
        }
    }

    lifter.label_to_block.sort_unstable_by_key(|&(pc, _)| pc);
    for patch in lifter.patches.iter() {
        let Ok(pos) = lifter
            .label_to_block
            .binary_search_by_key(&patch.target_pc, |&(pc, _)| pc)
        else {
            panic!(
                "PPC32 lifter internal error: unresolved local label 0x{:08X} in func 0x{:08X}",
                patch.target_pc, entry
            );
        };
        let target_bid = lifter.label_to_block[pos].1;
        match &mut arena.ops[patch.op_idx] {
            IrOp::Branch { target_block } => *target_block = target_bid,
            IrOp::BranchCond { target_block, fallthrough_block, .. }
            | IrOp::BranchZero { target_block, fallthrough_block, .. } => {
                if patch.is_fallthrough {
                    *fallthrough_block = target_bid;
                } else {
                    *target_block = target_bid;
                }
            }
            other => panic!("PPC32 lifter internal error: bad patch op {other:?}"),
        }
    }

    arena.guest_to_block.sort_unstable_by_key(|&(pc, _)| pc);
}

struct Lifter<'a> {
    known_targets: &'a dyn Fn(u32) -> bool,
    yield_pcs: &'a [u32],
    labels: &'a [u32],
    label_to_block: &'a mut Vec<(u32, u32)>,
    patches: &'a mut Vec<PendingPatch>,
    deferred_traps: &'a mut Vec<(usize, u32, u32)>,
    deferred_yields: &'a mut Vec<(usize, u32)>,
    check_msr_fp: bool,
    fp_checked: bool,
    cur_block: u32,
    block_open: bool,
    cur_budget_op: Option<usize>,
    cur_block_insns: u32,
    last_was_interpret: bool,
    last_cmp: Option<LastCmp>,
    last_cr0_res: Option<VReg>,
    /// Bitmask of FPR lanes (`0..32` = `ps0`, `32..64` = `ps1`) known to hold `f32`-exact values.
    known_single_fp: u64,
}

impl<'a> Lifter<'a> {
    #[inline]
    fn has_label(&self, addr: u32) -> bool {
        self.labels.binary_search(&addr).is_ok()
    }

    #[inline]
    fn is_yield_pc(&self, addr: u32) -> bool {
        !self.yield_pcs.is_empty() && self.yield_pcs.binary_search(&(addr & !3)).is_ok()
    }

    #[inline]
    fn begin_synthetic_block(&mut self, arena: &mut IrArena, guest_pc: u32) -> u32 {
        let bid = arena.begin_block(guest_pc, false);
        arena.guest_to_block.pop();
        self.cur_block = bid;
        self.block_open = true;
        self.last_cmp = None;
        self.last_cr0_res = None;
        self.known_single_fp = 0;
        bid
    }

    #[inline]
    fn close_block(&mut self, arena: &mut IrArena) {
        arena.end_block(self.cur_block);
        self.block_open = false;
        self.last_cmp = None;
        self.last_cr0_res = None;
        self.known_single_fp = 0;
    }

    #[inline]
    fn finalize_budget(&mut self, arena: &mut IrArena) {
        if let Some(idx) = self.cur_budget_op.take() {
            if let IrOp::BudgetCheck { count, .. } = &mut arena.ops[idx] {
                *count = self.cur_block_insns;
            }
        }
        self.cur_block_insns = 0;
    }

    #[inline]
    fn emit_const(&self, arena: &mut IrArena, val: u32) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::Const { dst: d, val: val as u64, width: IrWidth::W32 });
        d
    }

    #[inline]
    fn emit_read_gpr(&self, arena: &mut IrArena, r: u8) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::ReadGuestGpr { dst: d, reg: gpr(r) });
        d
    }

    #[inline]
    fn emit_read_reg(&self, arena: &mut IrArena, reg: GuestReg) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::ReadGuestGpr { dst: d, reg });
        d
    }

    #[inline]
    fn emit_write_gpr(&self, arena: &mut IrArena, r: u8, src: VReg) {
        arena.push_op(IrOp::WriteGuestGpr { reg: gpr(r), src });
    }

    #[inline]
    fn emit_write_reg(&mut self, arena: &mut IrArena, reg: GuestReg, src: VReg) {
        if reg.0 >= REG_CR0 && reg.0 < REG_CR0 + 8 {
            self.invalidate_cr(reg.0 - REG_CR0);
        }
        arena.push_op(IrOp::WriteGuestGpr { reg, src });
    }

    #[inline]
    fn invalidate_cr(&mut self, field: u8) {
        if self.last_cmp.is_some_and(|c| c.bf == field) {
            self.last_cmp = None;
        }
        if field == 0 {
            self.last_cr0_res = None;
        }
    }

    #[inline]
    fn emit_read_base(&self, arena: &mut IrArena, ra: u8) -> VReg {
        if ra == 0 {
            self.emit_const(arena, 0)
        } else {
            self.emit_read_gpr(arena, ra)
        }
    }

    #[inline]
    fn emit_read_fp(&self, arena: &mut IrArena, slot: u8) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::ReadGuestFp { dst: d, reg: slot, double: true });
        d
    }

    #[inline]
    fn emit_write_fp(&self, arena: &mut IrArena, slot: u8, src: VReg) {
        arena.push_op(IrOp::WriteGuestFp { reg: slot, src, double: true });
    }

    #[inline]
    fn emit_read_fpscr(&self, arena: &mut IrArena) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::ReadGuestFpscr { dst: d });
        d
    }

    #[inline]
    fn emit_write_fpscr(&self, arena: &mut IrArena, src: VReg) {
        arena.push_op(IrOp::WriteGuestFpscr { src });
    }

    #[inline]
    fn emit_f64_const_bits(&self, arena: &mut IrArena, lo: u32, hi: u32) -> VReg {
        let v_lo = self.emit_const(arena, lo);
        let v_hi = self.emit_const(arena, hi);
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::FpFromGpr { dst: d, src_lo: v_lo, src_hi: v_hi, double: true });
        d
    }

    #[inline]
    fn emit_round_f32(&self, arena: &mut IrArena, val: VReg) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::FpCvt { dst: d, src: val, kind: FpCvtKind::RoundF32 });
        d
    }

    #[inline]
    fn is_fp_single(&self, slot: u8) -> bool {
        (self.known_single_fp & (1u64 << slot)) != 0
    }

    #[inline]
    fn mark_fp_single(&mut self, slot: u8) {
        self.known_single_fp |= 1u64 << slot;
    }

    #[inline]
    fn clear_fp_single(&mut self, slot: u8) {
        self.known_single_fp &= !(1u64 << slot);
    }

    #[inline]
    fn set_fp_single(&mut self, slot: u8, single: bool) {
        if single {
            self.mark_fp_single(slot);
        } else {
            self.clear_fp_single(slot);
        }
    }

    #[inline]
    fn emit_force_25_bit(&self, arena: &mut IrArena, val: VReg, slot: u8) -> VReg {
        if self.is_fp_single(slot) {
            return val;
        }
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::FpCvt { dst: d, src: val, kind: FpCvtKind::Force25Bit });
        d
    }

    #[inline]
    fn emit_alu(&self, arena: &mut IrArena, op: AluOp, lhs: VReg, rhs: VReg, flags: FlagMask) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::Alu {
            dst: d,
            op,
            lhs,
            rhs,
            width: IrWidth::W32,
            set_flags: flags,
        });
        d
    }

    #[inline]
    fn emit_alu_imm(
        &self,
        arena: &mut IrArena,
        op: AluOp,
        lhs: VReg,
        imm: i32,
        flags: FlagMask,
    ) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::AluImm {
            dst: d,
            op,
            lhs,
            imm,
            width: IrWidth::W32,
            set_flags: flags,
        });
        d
    }

    #[inline]
    fn emit_shift_imm(&self, arena: &mut IrArena, kind: ShiftKind, src: VReg, amount: u8) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::ShiftImm {
            dst: d,
            kind,
            src,
            amount,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        d
    }

    #[inline]
    fn emit_select(&self, arena: &mut IrArena, cond: IrCond, t: u32, f: u32) -> VReg {
        let vt = self.emit_const(arena, t);
        let vf = self.emit_const(arena, f);
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::Select {
            dst: d,
            cond,
            true_val: vt,
            false_val: vf,
            width: IrWidth::W32,
        });
        d
    }

    #[inline]
    fn emit_select_vreg(&self, arena: &mut IrArena, cond: IrCond, t: VReg, f: VReg) -> VReg {
        let d = arena.alloc_vreg();
        arena.push_op(IrOp::Select {
            dst: d,
            cond,
            true_val: t,
            false_val: f,
            width: IrWidth::W32,
        });
        d
    }

    #[inline]
    fn emit_local_branch(&mut self, arena: &mut IrArena, target_pc: u32) {
        let op_idx = arena.ops.len();
        arena.push_op(IrOp::Branch { target_block: 0 });
        self.patches.push(PendingPatch { op_idx, target_pc, is_fallthrough: false });
    }

    #[inline]
    fn emit_branch_or_tail(&mut self, arena: &mut IrArena, target_pc: u32) {
        if self.has_label(target_pc) {
            self.emit_local_branch(arena, target_pc);
        } else {
            arena.push_op(IrOp::TailJumpDirect { target_key: target_pc, target_thumb: false });
        }
    }

    #[inline]
    fn emit_interpret(&mut self, arena: &mut IrArena, pc: u32, insn: u32) {
        arena.push_op(IrOp::Interpret { guest_pc: pc, opcode: insn });
        self.last_cmp = None;
        self.last_cr0_res = None;
        self.known_single_fp = 0;
        self.fp_checked = false;
    }

    #[inline]
    fn emit_call(&mut self, arena: &mut IrArena, target: u32, link_pc: u32) {
        if (self.known_targets)(target) {
            arena.push_op(IrOp::CallDirect {
                target_key: target,
                link_pc,
                caller_thumb: false,
                callee_thumb: false,
                callee_kills_flags: false,
            });
        } else {
            let t = self.emit_const(arena, target);
            arena.push_op(IrOp::CallIndirect { target: t, link_pc, caller_thumb: false });
        }
        self.last_cmp = None;
        self.last_cr0_res = None;
        self.known_single_fp = 0;
        self.fp_checked = false;
    }

    fn emit_msr_fp_guard(&mut self, arena: &mut IrArena, pc: u32, insn: u32) {
        let msr = self.emit_read_reg(arena, REG_MSR);
        let fp_bit = self.emit_alu_imm(arena, AluOp::And, msr, MSR_FP as i32, FlagMask::NONE);
        let br_idx = arena.ops.len();
        arena.push_op(IrOp::BranchZero {
            src: fp_bit,
            invert: false,
            width: IrWidth::W32,
            target_block: 0,
            fallthrough_block: 0,
        });
        self.close_block(arena);
        let cont_bb = self.begin_synthetic_block(arena, pc);
        if let IrOp::BranchZero { fallthrough_block, .. } = &mut arena.ops[br_idx] {
            *fallthrough_block = cont_bb;
        }
        self.deferred_traps.push((br_idx, pc, insn));
        self.fp_checked = true;
    }

    #[inline]
    fn emit_read_xer_ca(&self, arena: &mut IrArena) -> VReg {
        let xer = self.emit_read_reg(arena, REG_XER);
        let sh = self.emit_shift_imm(arena, ShiftKind::Lsr, xer, 29);
        self.emit_alu_imm(arena, AluOp::And, sh, 1, FlagMask::NONE)
    }

    fn emit_update_xer_ca(&self, arena: &mut IrArena, ca_01: VReg) {
        let xer = self.emit_read_reg(arena, REG_XER);
        let clr = self.emit_alu_imm(arena, AluOp::And, xer, (!XER_CA) as i32, FlagMask::NONE);
        let bit = self.emit_shift_imm(arena, ShiftKind::Lsl, ca_01, 29);
        let nv = self.emit_alu(arena, AluOp::Or, clr, bit, FlagMask::NONE);
        arena.push_op(IrOp::WriteGuestGpr { reg: REG_XER, src: nv });
    }

    fn emit_update_xer_ov(&self, arena: &mut IrArena, ov_01: VReg) {
        let xer = self.emit_read_reg(arena, REG_XER);
        let clr = self.emit_alu_imm(arena, AluOp::And, xer, (!XER_OV) as i32, FlagMask::NONE);
        let ov_bit = self.emit_shift_imm(arena, ShiftKind::Lsl, ov_01, 30);
        let so_bit = self.emit_shift_imm(arena, ShiftKind::Lsl, ov_01, 31);
        let t = self.emit_alu(arena, AluOp::Or, clr, ov_bit, FlagMask::NONE);
        let nv = self.emit_alu(arena, AluOp::Or, t, so_bit, FlagMask::NONE);
        arena.push_op(IrOp::WriteGuestGpr { reg: REG_XER, src: nv });
    }

    fn emit_update_xer_ca_ov(&self, arena: &mut IrArena, ca_01: VReg, ov_01: VReg) {
        let xer = self.emit_read_reg(arena, REG_XER);
        let clr = self.emit_alu_imm(
            arena,
            AluOp::And,
            xer,
            (!(XER_CA | XER_OV)) as i32,
            FlagMask::NONE,
        );
        let ca_bit = self.emit_shift_imm(arena, ShiftKind::Lsl, ca_01, 29);
        let ov_bit = self.emit_shift_imm(arena, ShiftKind::Lsl, ov_01, 30);
        let so_bit = self.emit_shift_imm(arena, ShiftKind::Lsl, ov_01, 31);
        let t0 = self.emit_alu(arena, AluOp::Or, clr, ca_bit, FlagMask::NONE);
        let t1 = self.emit_alu(arena, AluOp::Or, t0, ov_bit, FlagMask::NONE);
        let nv = self.emit_alu(arena, AluOp::Or, t1, so_bit, FlagMask::NONE);
        arena.push_op(IrOp::WriteGuestGpr { reg: REG_XER, src: nv });
    }

    fn emit_update_cr0(&mut self, arena: &mut IrArena, res: VReg) {
        let xer = self.emit_read_reg(arena, REG_XER);
        let so = self.emit_shift_imm(arena, ShiftKind::Lsr, xer, 31);
        arena.push_op(IrOp::AluImm {
            dst: VReg::NONE,
            op: AluOp::Cmp,
            lhs: res,
            imm: 0,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        let lt = self.emit_select(arena, IrCond::Lt, 8, 0);
        let gt = self.emit_select(arena, IrCond::Gt, 4, 0);
        let eq = self.emit_select(arena, IrCond::Eq, 2, 0);
        let t0 = self.emit_alu(arena, AluOp::Or, lt, gt, FlagMask::NONE);
        let t1 = self.emit_alu(arena, AluOp::Or, t0, eq, FlagMask::NONE);
        let cr = self.emit_alu(arena, AluOp::Or, t1, so, FlagMask::NONE);
        self.emit_write_reg(arena, cr_reg(0), cr);
        self.last_cr0_res = Some(res);
    }

    fn emit_update_cr1_from_fpscr(&mut self, arena: &mut IrArena) {
        let fpscr = self.emit_read_fpscr(arena);
        let cr1 = self.emit_shift_imm(arena, ShiftKind::Lsr, fpscr, 28);
        self.emit_write_reg(arena, cr_reg(1), cr1);
    }

    fn emit_cmp_cr(
        &mut self,
        arena: &mut IrArena,
        bf: u8,
        lhs: VReg,
        rhs: VReg,
        imm_opt: Option<i32>,
        unsigned: bool,
    ) {
        let xer = self.emit_read_reg(arena, REG_XER);
        let so = self.emit_shift_imm(arena, ShiftKind::Lsr, xer, 31);
        if let Some(imm) = imm_opt {
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs,
                imm,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
        } else {
            arena.push_op(IrOp::Alu {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs,
                rhs,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
        }
        let (lt_cc, gt_cc) = if unsigned {
            (IrCond::Cc, IrCond::Hi)
        } else {
            (IrCond::Lt, IrCond::Gt)
        };
        let lt = self.emit_select(arena, lt_cc, 8, 0);
        let gt = self.emit_select(arena, gt_cc, 4, 0);
        let eq = self.emit_select(arena, IrCond::Eq, 2, 0);
        let t0 = self.emit_alu(arena, AluOp::Or, lt, gt, FlagMask::NONE);
        let t1 = self.emit_alu(arena, AluOp::Or, t0, eq, FlagMask::NONE);
        let cr = self.emit_alu(arena, AluOp::Or, t1, so, FlagMask::NONE);
        self.emit_write_reg(arena, cr_reg(bf), cr);
        self.last_cmp = Some(LastCmp { bf, unsigned, lhs, rhs, imm_opt });
    }

    /// Evaluates `FpCmp` without clobbering `FPSCR[31:28]`, returning the raw backend
    /// comparison nibble (`0x8` = LT, `0x2` = GT, `0x6` = EQ, `0x3` = Unordered).
    fn emit_fp_cmp_raw_nibble(&self, arena: &mut IrArena, lhs: VReg, rhs: VReg) -> VReg {
        let old_fpscr = self.emit_read_fpscr(arena);
        arena.push_op(IrOp::FpCmp { lhs, rhs, double: true, quiet: true });
        let tmp_fpscr = self.emit_read_fpscr(arena);
        self.emit_write_fpscr(arena, old_fpscr);
        self.emit_shift_imm(arena, ShiftKind::Lsr, tmp_fpscr, 28)
    }

    /// Compares two `f64` values, updating `CR[bf]` and `FPSCR.FPCC` (`bits 15..12`)
    /// without corrupting `FPSCR[31:28]`.
    fn emit_fp_cmp_cr(&mut self, arena: &mut IrArena, bf: u8, lhs: VReg, rhs: VReg) {
        let old_fpscr = self.emit_read_fpscr(arena);
        arena.push_op(IrOp::FpCmp { lhs, rhs, double: true, quiet: true });
        let tmp_fpscr = self.emit_read_fpscr(arena);
        let nibble = self.emit_shift_imm(arena, ShiftKind::Lsr, tmp_fpscr, 28);

        // Map backend NZCV nibble (0x8=LT, 0x2=GT, 0x6=EQ, 0x3=Unordered) to PPC FPCC (8/4/2/1).
        let mut fpcc = self.emit_const(arena, 1); // default Unordered (0x3)
        arena.push_op(IrOp::AluImm {
            dst: VReg::NONE,
            op: AluOp::Cmp,
            lhs: nibble,
            imm: 0x8,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        let c8 = self.emit_const(arena, 8);
        fpcc = self.emit_select_vreg(arena, IrCond::Eq, c8, fpcc);
        arena.push_op(IrOp::AluImm {
            dst: VReg::NONE,
            op: AluOp::Cmp,
            lhs: nibble,
            imm: 0x2,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        let c4 = self.emit_const(arena, 4);
        fpcc = self.emit_select_vreg(arena, IrCond::Eq, c4, fpcc);
        arena.push_op(IrOp::AluImm {
            dst: VReg::NONE,
            op: AluOp::Cmp,
            lhs: nibble,
            imm: 0x6,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        let c2 = self.emit_const(arena, 2);
        fpcc = self.emit_select_vreg(arena, IrCond::Eq, c2, fpcc);

        let cleared =
            self.emit_alu_imm(arena, AluOp::And, old_fpscr, (!0xF000u32) as i32, FlagMask::NONE);
        let shifted = self.emit_shift_imm(arena, ShiftKind::Lsl, fpcc, 12);
        let new_fpscr = self.emit_alu(arena, AluOp::Or, cleared, shifted, FlagMask::NONE);
        self.emit_write_fpscr(arena, new_fpscr);
        self.emit_write_reg(arena, cr_reg(bf), fpcc);
    }

    /// Computes PPC `fsel` / lane select: `(a >= 0.0) ? c : b` (NaN selects `b`).
    fn emit_fp_sel(&self, arena: &mut IrArena, a: VReg, c: VReg, b: VReg) -> VReg {
        let nibble = self.emit_fp_cmp_raw_nibble(arena, a, VReg::NONE);
        // Backend nibble: 0x2 = GT, 0x6 = EQ, 0x8 = LT, 0x3 = Unordered (NaN).
        // `a >= 0.0` iff `(nibble & !0x4) == 0x2`.
        let masked = self.emit_alu_imm(arena, AluOp::And, nibble, !0x4, FlagMask::NONE);
        arena.push_op(IrOp::AluImm {
            dst: VReg::NONE,
            op: AluOp::Cmp,
            lhs: masked,
            imm: 0x2,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        let c_lo = arena.alloc_vreg();
        let c_hi = arena.alloc_vreg();
        arena.push_op(IrOp::GprFromFp { dst_lo: c_lo, dst_hi: c_hi, src: c, double: true });
        let b_lo = arena.alloc_vreg();
        let b_hi = arena.alloc_vreg();
        arena.push_op(IrOp::GprFromFp { dst_lo: b_lo, dst_hi: b_hi, src: b, double: true });
        let r_lo = self.emit_select_vreg(arena, IrCond::Eq, c_lo, b_lo);
        let r_hi = self.emit_select_vreg(arena, IrCond::Eq, c_hi, b_hi);
        let out = arena.alloc_vreg();
        arena.push_op(IrOp::FpFromGpr { dst: out, src_lo: r_lo, src_hi: r_hi, double: true });
        out
    }

    /// Duplicates `ps0(frd)` into `ps1(frd)` when `HID2.PSE != 0`.
    fn emit_dup_ps0_if_pse(&mut self, arena: &mut IrArena, pc: u32, frd: u8) {
        let hid2 = self.emit_read_reg(arena, REG_HID2);
        let pse = self.emit_alu_imm(arena, AluOp::And, hid2, HID2_PSE as i32, FlagMask::NONE);
        let br_idx = arena.ops.len();
        arena.push_op(IrOp::BranchZero {
            src: pse,
            invert: false,
            width: IrWidth::W32,
            target_block: 0,
            fallthrough_block: 0,
        });
        self.close_block(arena);

        let dup_bb = self.begin_synthetic_block(arena, pc);
        let v = self.emit_read_fp(arena, ps0(frd));
        self.emit_write_fp(arena, ps1(frd), v);
        let j_cont = arena.ops.len();
        arena.push_op(IrOp::Branch { target_block: 0 });
        self.close_block(arena);

        let cont_bb = self.begin_synthetic_block(arena, pc);
        if let IrOp::BranchZero { target_block, fallthrough_block, .. } = &mut arena.ops[br_idx] {
            *target_block = cont_bb;
            *fallthrough_block = dup_bb;
        }
        if let IrOp::Branch { target_block } = &mut arena.ops[j_cont] {
            *target_block = cont_bb;
        }
    }

    /// Emits `CR0` dot-form update when `rc` is true, and optional `XER.OV`/`SO` update.
    #[allow(clippy::too_many_arguments)]
    fn emit_finish_alu(
        &mut self,
        arena: &mut IrArena,
        rd: u8,
        res: VReg,
        oe: bool,
        rc: bool,
        ca_opt: Option<VReg>,
        ov_opt: Option<VReg>,
    ) {
        self.emit_write_gpr(arena, rd, res);
        match (ca_opt, ov_opt) {
            (Some(ca), Some(ov)) if oe => self.emit_update_xer_ca_ov(arena, ca, ov),
            (Some(ca), _) => self.emit_update_xer_ca(arena, ca),
            (None, Some(ov)) if oe => self.emit_update_xer_ov(arena, ov),
            _ => {}
        }
        if rc {
            self.emit_update_cr0(arena, res);
        }
    }

    /// Evaluates `CTR` decrement (if requested) and `CR` bit check (if requested),
    /// returning `Some(taken_vreg)` (`0` or `1`) when conditional, or `None` when unconditional.
    fn emit_bc_cond(&self, arena: &mut IrArena, bo: u8, bi: u8) -> Option<VReg> {
        let ctr_dec = (bo & 4) == 0;
        let cond_chk = (bo & 16) == 0;
        if !ctr_dec && !cond_chk {
            return None;
        }

        let mut taken: Option<VReg> = None;
        if ctr_dec {
            let ctr = self.emit_read_reg(arena, REG_CTR);
            let new_ctr = self.emit_alu_imm(arena, AluOp::Sub, ctr, 1, FlagMask::NZCV);
            arena.push_op(IrOp::WriteGuestGpr { reg: REG_CTR, src: new_ctr });
            let cc = if (bo & 2) != 0 { IrCond::Eq } else { IrCond::Ne };
            taken = Some(self.emit_select(arena, cc, 1, 0));
        }

        if cond_chk {
            let cr = self.emit_read_reg(arena, cr_reg(bi >> 2));
            let bit = self.emit_shift_imm(arena, ShiftKind::Lsr, cr, 3 - (bi & 3));
            let b01 = self.emit_alu_imm(arena, AluOp::And, bit, 1, FlagMask::NONE);
            let cond_ok = if (bo & 8) != 0 {
                b01
            } else {
                self.emit_alu_imm(arena, AluOp::Xor, b01, 1, FlagMask::NONE)
            };
            taken = Some(match taken {
                Some(prev) => self.emit_alu(arena, AluOp::And, prev, cond_ok, FlagMask::NONE),
                None => cond_ok,
            });
        }
        taken
    }

    /// Attempts to fuse a preceding `cmp`/`cmpl`/`cmpi`/`cmpli` or CR0-updating
    /// instruction in the same block with `bc`.
    fn try_fuse_cond(&self, bo: u8, bi: u8) -> Option<(LastCmp, IrCond)> {
        let ctr_dec = (bo & 4) == 0;
        let cond_chk = (bo & 16) == 0;
        if ctr_dec || !cond_chk {
            return None;
        }
        let cr_field = bi >> 2;
        let bi_bit = bi & 3;
        if bi_bit >= 3 {
            return None; // SO bit uses CR directly
        }
        let cmp = if let Some(cmp) = self.last_cmp.filter(|c| c.bf == cr_field) {
            cmp
        } else if cr_field == 0 {
            let res = self.last_cr0_res?;
            LastCmp { bf: 0, unsigned: false, lhs: res, rhs: VReg::NONE, imm_opt: Some(0) }
        } else {
            return None;
        };
        let branch_if_true = (bo & 8) != 0;
        let cond = match (cmp.unsigned, bi_bit, branch_if_true) {
            (false, 0, true) => IrCond::Lt,
            (false, 0, false) => IrCond::Ge,
            (false, 1, true) => IrCond::Gt,
            (false, 1, false) => IrCond::Le,
            (true, 0, true) => IrCond::Cc,
            (true, 0, false) => IrCond::Cs,
            (true, 1, true) => IrCond::Hi,
            (true, 1, false) => IrCond::Ls,
            (_, 2, true) => IrCond::Eq,
            (_, 2, false) => IrCond::Ne,
            _ => return None,
        };
        Some((cmp, cond))
    }

    /// Emits `IrOp::Alu(Cmp)` / `IrOp::AluImm(Cmp)` for a fused compare-branch.
    fn reemit_cmp(&self, arena: &mut IrArena, cmp: LastCmp) {
        if let Some(imm) = cmp.imm_opt {
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: cmp.lhs,
                imm,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
        } else {
            arena.push_op(IrOp::Alu {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: cmp.lhs,
                rhs: cmp.rhs,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
        }
    }

    /// Emits a quantized paired-single load or store with inline `GQR[i] == 0` fast path
    /// and cold [`IrOp::PpcHelper`] fallback.
    #[allow(clippy::too_many_arguments)]
    fn emit_psq_mem(
        &mut self,
        arena: &mut IrArena,
        pc: u32,
        fr: u8,
        ra: u8,
        rb_or_disp: PsqOffset,
        w: u8,
        gqr_idx: u8,
        is_store: bool,
        update: bool,
    ) {
        let gqr = self.emit_read_reg(arena, gqr_reg(gqr_idx));
        let br_idx = arena.ops.len();
        arena.push_op(IrOp::BranchZero {
            src: gqr,
            invert: false,
            width: IrWidth::W32,
            target_block: 0,
            fallthrough_block: 0,
        });
        self.close_block(arena);

        let compute_ea = |this: &Self, arena: &mut IrArena| -> VReg {
            let base = this.emit_read_base(arena, ra);
            match rb_or_disp {
                PsqOffset::Disp(d) => this.emit_alu_imm(arena, AluOp::Add, base, d, FlagMask::NONE),
                PsqOffset::Reg(rb) => {
                    let r_b = this.emit_read_gpr(arena, rb);
                    this.emit_alu(arena, AluOp::Add, base, r_b, FlagMask::NONE)
                }
            }
        };

        // Fast path: GQR[i] == 0 (unquantized big-endian f32 pair / single with ps1 = 1.0).
        let fast_bb = self.begin_synthetic_block(arena, pc);
        let ea_f = compute_ea(self, arena);
        if is_store {
            let d0 = self.emit_read_fp(arena, ps0(fr));
            let s0 = arena.alloc_vreg();
            arena.push_op(IrOp::FpCvt { dst: s0, src: d0, kind: FpCvtKind::F64ToF32 });
            arena.push_op(IrOp::StoreFp {
                base: ea_f,
                disp: 0,
                src: s0,
                double: false,
                big_endian: true,
                page_group: NO_PAGE_GROUP,
            });
            if w == 0 {
                let d1 = self.emit_read_fp(arena, ps1(fr));
                let s1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpCvt { dst: s1, src: d1, kind: FpCvtKind::F64ToF32 });
                arena.push_op(IrOp::StoreFp {
                    base: ea_f,
                    disp: 4,
                    src: s1,
                    double: false,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
            }
        } else {
            let s0 = arena.alloc_vreg();
            arena.push_op(IrOp::LoadFp {
                dst: s0,
                base: ea_f,
                disp: 0,
                double: false,
                big_endian: true,
                page_group: NO_PAGE_GROUP,
            });
            let d0 = arena.alloc_vreg();
            arena.push_op(IrOp::FpCvt { dst: d0, src: s0, kind: FpCvtKind::F32ToF64 });
            self.emit_write_fp(arena, ps0(fr), d0);
            if w != 0 {
                let one = self.emit_f64_const_bits(arena, 0, F64_ONE_HI);
                self.emit_write_fp(arena, ps1(fr), one);
            } else {
                let s1 = arena.alloc_vreg();
                arena.push_op(IrOp::LoadFp {
                    dst: s1,
                    base: ea_f,
                    disp: 4,
                    double: false,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                let d1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpCvt { dst: d1, src: s1, kind: FpCvtKind::F32ToF64 });
                self.emit_write_fp(arena, ps1(fr), d1);
            }
        }
        if update && ra != 0 {
            self.emit_write_gpr(arena, ra, ea_f);
        }
        let j_fast = arena.ops.len();
        arena.push_op(IrOp::Branch { target_block: 0 });
        self.close_block(arena);

        // Cold path: GQR[i] != 0 -> PpcHelper(PsqLoad / PsqStore).
        let slow_bb = self.begin_synthetic_block(arena, pc);
        let ea_s = compute_ea(self, arena);
        let gqr_s = self.emit_read_reg(arena, gqr_reg(gqr_idx));
        arena.push_op(IrOp::PpcHelper {
            kind: if is_store { PpcHelperKind::PsqStore } else { PpcHelperKind::PsqLoad },
            arg0: ea_s,
            arg1: gqr_s,
            imm: ((fr as u32) << 1) | (w as u32),
        });
        if update && ra != 0 {
            self.emit_write_gpr(arena, ra, ea_s);
        }
        let j_slow = arena.ops.len();
        arena.push_op(IrOp::Branch { target_block: 0 });
        self.close_block(arena);

        let cont_bb = self.begin_synthetic_block(arena, pc);
        if let IrOp::BranchZero { target_block, fallthrough_block, .. } = &mut arena.ops[br_idx] {
            *target_block = fast_bb;
            *fallthrough_block = slow_bb;
        }
        if let IrOp::Branch { target_block } = &mut arena.ops[j_fast] {
            *target_block = cont_bb;
        }
        if let IrOp::Branch { target_block } = &mut arena.ops[j_slow] {
            *target_block = cont_bb;
        }
        if !is_store {
            self.mark_fp_single(ps0(fr));
            self.mark_fp_single(ps1(fr));
        }
    }

    /// Emits `fctiw` / `fctiwz` returning an `f64` carrying `0xFFF8_0000_0000_0000 | (i32_res as u32)`.
    fn emit_fctiw(&self, arena: &mut IrArena, src: VReg, toward_zero: bool) -> VReg {
        let s32 = arena.alloc_vreg();
        arena.push_op(IrOp::FpCvt { dst: s32, src, kind: FpCvtKind::F64ToS32 });
        let t_int = arena.alloc_vreg();
        arena.push_op(IrOp::GprFromFp { dst_lo: t_int, dst_hi: VReg::NONE, src: s32, double: false });

        let result_lo = if toward_zero {
            t_int
        } else {
            // Exact rounding for all 4 PPC FPSCR.RN modes: 00=RN, 01=RZ, 10=+Inf, 11=-Inf.
            let t_f64 = arena.alloc_vreg();
            arena.push_op(IrOp::FpCvt { dst: t_f64, src: s32, kind: FpCvtKind::S32ToF64 });
            let frac = arena.alloc_vreg();
            arena.push_op(IrOp::FpBin {
                dst: frac,
                op: FpBinOp::Sub,
                lhs: src,
                rhs: t_f64,
                double: true,
            });
            let abs_frac = arena.alloc_vreg();
            arena.push_op(IrOp::FpUnary {
                dst: abs_frac,
                op: FpUnaryOp::Abs,
                src: frac,
                double: true,
            });
            let half = self.emit_f64_const_bits(arena, 0, F64_HALF_HI);
            let frac_n = self.emit_fp_cmp_raw_nibble(arena, frac, VReg::NONE);
            let abs_n = self.emit_fp_cmp_raw_nibble(arena, abs_frac, half);

            // Saturated t + 1 (if t != i32::MAX) and t - 1 (if t != i32::MIN).
            let t_plus_raw = self.emit_alu_imm(arena, AluOp::Add, t_int, 1, FlagMask::NONE);
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: t_int,
                imm: i32::MAX,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let t_plus = self.emit_select_vreg(arena, IrCond::Eq, t_int, t_plus_raw);

            let t_minus_raw = self.emit_alu_imm(arena, AluOp::Sub, t_int, 1, FlagMask::NONE);
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: t_int,
                imm: i32::MIN,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let t_minus = self.emit_select_vreg(arena, IrCond::Eq, t_int, t_minus_raw);

            // frac > 0 iff frac_n == 0x2; frac < 0 iff frac_n == 0x8.
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: frac_n,
                imm: 0x2,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let q_pos = self.emit_select_vreg(arena, IrCond::Eq, t_plus, t_int);
            let is_frac_pos = self.emit_select(arena, IrCond::Eq, 1, 0);

            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: frac_n,
                imm: 0x8,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let q_neg = self.emit_select_vreg(arena, IrCond::Eq, t_minus, t_int);
            let is_frac_neg = self.emit_select(arena, IrCond::Eq, 1, 0);

            // Round-to-nearest-even: away from zero when |frac| > 0.5, or |frac| == 0.5 && (t & 1) != 0.
            let away = self.emit_alu_imm(arena, AluOp::And, t_int, 1, FlagMask::NONE);
            let t_away = {
                arena.push_op(IrOp::AluImm {
                    dst: VReg::NONE,
                    op: AluOp::Cmp,
                    lhs: is_frac_pos,
                    imm: 1,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
                let p = self.emit_select_vreg(arena, IrCond::Eq, t_plus, t_int);
                arena.push_op(IrOp::AluImm {
                    dst: VReg::NONE,
                    op: AluOp::Cmp,
                    lhs: is_frac_neg,
                    imm: 1,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
                self.emit_select_vreg(arena, IrCond::Eq, t_minus, p)
            };
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: abs_n,
                imm: 0x2,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let gt_half = self.emit_select(arena, IrCond::Eq, 1, 0);
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: abs_n,
                imm: 0x6,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let eq_half = self.emit_select(arena, IrCond::Eq, 1, 0);
            let half_odd = self.emit_alu(arena, AluOp::And, eq_half, away, FlagMask::NONE);
            let bump = self.emit_alu(arena, AluOp::Or, gt_half, half_odd, FlagMask::NONE);
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: bump,
                imm: 1,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let q_rn = self.emit_select_vreg(arena, IrCond::Eq, t_away, t_int);

            let fpscr = self.emit_read_fpscr(arena);
            let rn = self.emit_alu_imm(arena, AluOp::And, fpscr, 3, FlagMask::NONE);
            let mut q = q_rn;
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: rn,
                imm: 1,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            q = self.emit_select_vreg(arena, IrCond::Eq, t_int, q);
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: rn,
                imm: 2,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            q = self.emit_select_vreg(arena, IrCond::Eq, q_pos, q);
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: rn,
                imm: 3,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            self.emit_select_vreg(arena, IrCond::Eq, q_neg, q)
        };

        // PowerPC maps NaN to 0x8000_0000 (whereas IR F64ToS32 maps NaN to 0).
        let nan_n = self.emit_fp_cmp_raw_nibble(arena, src, src);
        arena.push_op(IrOp::AluImm {
            dst: VReg::NONE,
            op: AluOp::Cmp,
            lhs: nan_n,
            imm: 0x3,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        let nan_val = self.emit_const(arena, 0x8000_0000);
        let final_lo = self.emit_select_vreg(arena, IrCond::Eq, nan_val, result_lo);
        // On Gekko/Broadway hardware, negative values rounding to 0 set bit 32 (0xFFF8_0001).
        let src_hi = arena.alloc_vreg();
        let src_lo_unused = arena.alloc_vreg();
        arena.push_op(IrOp::GprFromFp {
            dst_lo: src_lo_unused,
            dst_hi: src_hi,
            src,
            double: true,
        });
        let is_neg = self.emit_shift_imm(arena, ShiftKind::Lsr, src_hi, 31);
        arena.push_op(IrOp::AluImm {
            dst: VReg::NONE,
            op: AluOp::Cmp,
            lhs: final_lo,
            imm: 0,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        let is_zero = self.emit_select(arena, IrCond::Eq, 1, 0);
        let neg_zero = self.emit_alu(arena, AluOp::And, is_neg, is_zero, FlagMask::NONE);
        let upper = self.emit_alu_imm(arena, AluOp::Or, neg_zero, FCTIW_UPPER as i32, FlagMask::NONE);
        let out = arena.alloc_vreg();
        arena.push_op(IrOp::FpFromGpr { dst: out, src_lo: final_lo, src_hi: upper, double: true });
        out
    }

    /// Emits `op` for `fmadd[s]`/`fmsub[s]`/`fnmadd[s]`/`fnmsub[s]` with PPC operand order
    /// `(a * c) +/- b`, true IEEE-754 fused multiply-add, single-rounding for `single == true`,
    /// and post-rounding non-NaN negation for `fnmadd[s]`/`fnmsub[s]`.
    fn emit_ppc_fma(
        &self,
        arena: &mut IrArena,
        kind: PpcFmaKind,
        single: bool,
        a: VReg,
        c: VReg,
        b: VReg,
    ) -> VReg {
        let fop = match (kind, single) {
            (PpcFmaKind::Madd | PpcFmaKind::Nmadd, false) => FpMlaOp::Fma,
            (PpcFmaKind::Msub | PpcFmaKind::Nmsub, false) => FpMlaOp::Fms,
            (PpcFmaKind::Madd | PpcFmaKind::Nmadd, true) => FpMlaOp::FmaS,
            (PpcFmaKind::Msub | PpcFmaKind::Nmsub, true) => FpMlaOp::FmsS,
        };
        let t = arena.alloc_vreg();
        arena.push_op(IrOp::FpMla { dst: t, op: fop, acc: b, lhs: a, rhs: c, double: true });
        if matches!(kind, PpcFmaKind::Nmadd | PpcFmaKind::Nmsub) {
            let d = arena.alloc_vreg();
            arena.push_op(IrOp::FpUnary { dst: d, op: FpUnaryOp::PpcNeg, src: t, double: true });
            d
        } else {
            t
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_load_int(
        &self,
        arena: &mut IrArena,
        rd: u8,
        ra: u8,
        ea: VReg,
        disp: i32,
        width: IrWidth,
        signed: bool,
        big_endian: bool,
        update: bool,
    ) {
        let v = arena.alloc_vreg();
        arena.push_op(IrOp::Load {
            dst: v,
            base: ea,
            disp,
            width,
            signed,
            big_endian,
            page_group: NO_PAGE_GROUP,
        });
        self.emit_write_gpr(arena, rd, v);
        if update && ra != 0 {
            let new_ra = if disp == 0 {
                ea
            } else {
                self.emit_alu_imm(arena, AluOp::Add, ea, disp, FlagMask::NONE)
            };
            self.emit_write_gpr(arena, ra, new_ra);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_store_int(
        &self,
        arena: &mut IrArena,
        rs: u8,
        ra: u8,
        ea: VReg,
        disp: i32,
        width: IrWidth,
        big_endian: bool,
        update: bool,
    ) {
        let v = self.emit_read_gpr(arena, rs);
        arena.push_op(IrOp::Store {
            base: ea,
            disp,
            src: v,
            width,
            big_endian,
            page_group: NO_PAGE_GROUP,
        });
        if update && ra != 0 {
            let new_ra = if disp == 0 {
                ea
            } else {
                self.emit_alu_imm(arena, AluOp::Add, ea, disp, FlagMask::NONE)
            };
            self.emit_write_gpr(arena, ra, new_ra);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_trap(&mut self, arena: &mut IrArena, pc: u32, insn: u32, to: u8, a: VReg, b: VReg, imm_opt: Option<i32>) -> bool {
        if to == 0 {
            arena.push_op(IrOp::Nop);
            return true;
        }
        if to == 0x1F {
            self.emit_interpret(arena, pc, insn);
            self.last_was_interpret = true;
            return false;
        }
        if let Some(imm) = imm_opt {
            arena.push_op(IrOp::AluImm {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: a,
                imm,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
        } else {
            arena.push_op(IrOp::Alu {
                dst: VReg::NONE,
                op: AluOp::Cmp,
                lhs: a,
                rhs: b,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
        }
        let lt_s = self.emit_select(arena, IrCond::Lt, 16, 0);
        let gt_s = self.emit_select(arena, IrCond::Gt, 8, 0);
        let eq = self.emit_select(arena, IrCond::Eq, 4, 0);
        let lt_u = self.emit_select(arena, IrCond::Cc, 2, 0);
        let gt_u = self.emit_select(arena, IrCond::Hi, 1, 0);
        let c0 = self.emit_alu(arena, AluOp::Or, lt_s, gt_s, FlagMask::NONE);
        let c1 = self.emit_alu(arena, AluOp::Or, c0, eq, FlagMask::NONE);
        let c2 = self.emit_alu(arena, AluOp::Or, c1, lt_u, FlagMask::NONE);
        let c3 = self.emit_alu(arena, AluOp::Or, c2, gt_u, FlagMask::NONE);
        let hit = self.emit_alu_imm(arena, AluOp::And, c3, to as i32, FlagMask::NONE);

        let br_idx = arena.ops.len();
        arena.push_op(IrOp::BranchZero {
            src: hit,
            invert: false,
            width: IrWidth::W32,
            target_block: 0,
            fallthrough_block: 0,
        });
        self.close_block(arena);

        let trap_bb = self.begin_synthetic_block(arena, pc);
        arena.push_op(IrOp::Interpret { guest_pc: pc, opcode: insn });
        self.close_block(arena);

        let cont_bb = self.begin_synthetic_block(arena, pc);
        if let IrOp::BranchZero { target_block, fallthrough_block, .. } = &mut arena.ops[br_idx] {
            *target_block = cont_bb;
            *fallthrough_block = trap_bb;
        }
        true
    }

    /// Lowers a single 32-bit big-endian PPC32 instruction. Returns `true` if control
    /// may fall through inside the currently open basic block.
    fn lower_insn(&mut self, arena: &mut IrArena, pc: u32, insn: u32, next_is_label: bool) -> bool {
        if self.check_msr_fp && !self.fp_checked && is_ppc_fp_insn(insn) {
            self.emit_msr_fp_guard(arena, pc, insn);
        }
        let op = insn >> 26;
        let rd = ((insn >> 21) & 0x1F) as u8;
        let ra = ((insn >> 16) & 0x1F) as u8;
        let rb = ((insn >> 11) & 0x1F) as u8;
        let rc_reg = ((insn >> 6) & 0x1F) as u8;
        let simm = (insn as i16) as i32;
        let uimm = insn & 0xFFFF;
        let rc_bit = (insn & 1) != 0;
        let oe_bit = (insn & (1 << 10)) != 0;
        let xo_10 = (insn >> 1) & 0x3FF;
        let xo_9 = (insn >> 1) & 0x1FF;
        let xo_5 = (insn >> 1) & 0x1F;
        let next_pc = pc.wrapping_add(4);

        match op {
            // --- Trap immediate ---
            3 => {
                // twi TO, rA, SIMM
                let a = self.emit_read_gpr(arena, ra);
                self.emit_trap(arena, pc, insn, rd, a, VReg::NONE, Some(simm))
            }

            // --- Gekko Paired Singles (op 4) ---
            4 => self.lower_op4(arena, pc, insn, rd, ra, rb, rc_reg, xo_5, xo_10, rc_bit),

            // --- Integer immediate ALU ---
            7 => {
                // mulli rD, rA, SIMM
                let a = self.emit_read_gpr(arena, ra);
                let imm = self.emit_const(arena, simm as u32);
                let res = self.emit_alu(arena, AluOp::Mul, a, imm, FlagMask::NONE);
                self.emit_write_gpr(arena, rd, res);
                true
            }
            8 => {
                // subfic rD, rA, SIMM (`rD = SIMM - rA`, `CA = (SIMM >= rA unsigned)`)
                let a = self.emit_read_gpr(arena, ra);
                let res = self.emit_alu_imm(arena, AluOp::Rsb, a, simm, FlagMask::NZCV);
                let ca = self.emit_select(arena, IrCond::Cs, 1, 0);
                self.emit_write_gpr(arena, rd, res);
                self.emit_update_xer_ca(arena, ca);
                true
            }
            10 => {
                // cmpli bf, L, rA, UIMM
                let bf = ((insn >> 23) & 7) as u8;
                let a = self.emit_read_gpr(arena, ra);
                self.emit_cmp_cr(arena, bf, a, VReg::NONE, Some(uimm as i32), true);
                true
            }
            11 => {
                // cmpi bf, L, rA, SIMM
                let bf = ((insn >> 23) & 7) as u8;
                let a = self.emit_read_gpr(arena, ra);
                self.emit_cmp_cr(arena, bf, a, VReg::NONE, Some(simm), false);
                true
            }
            12 | 13 => {
                // addic / addic. rD, rA, SIMM
                let a = self.emit_read_gpr(arena, ra);
                let res = self.emit_alu_imm(arena, AluOp::Add, a, simm, FlagMask::NZCV);
                let ca = self.emit_select(arena, IrCond::Cs, 1, 0);
                self.emit_write_gpr(arena, rd, res);
                self.emit_update_xer_ca(arena, ca);
                if op == 13 {
                    self.emit_update_cr0(arena, res);
                }
                true
            }
            14 => {
                // addi rD, rA, SIMM (`rA == 0 => 0`)
                let res = if ra == 0 {
                    self.emit_const(arena, simm as u32)
                } else {
                    let a = self.emit_read_gpr(arena, ra);
                    self.emit_alu_imm(arena, AluOp::Add, a, simm, FlagMask::NONE)
                };
                self.emit_write_gpr(arena, rd, res);
                true
            }
            15 => {
                // addis rD, rA, SIMM (`rA == 0 => 0`)
                let hi = (simm as u32) << 16;
                let res = if ra == 0 {
                    self.emit_const(arena, hi)
                } else {
                    let a = self.emit_read_gpr(arena, ra);
                    self.emit_alu_imm(arena, AluOp::Add, a, hi as i32, FlagMask::NONE)
                };
                self.emit_write_gpr(arena, rd, res);
                true
            }

            // --- Branches & System ---
            16 => {
                // bc / bcl / bca / bcla
                let bo = rd;
                let bi = ra;
                let aa = (insn & 2) != 0;
                let lk = rc_bit;
                let bd = ((insn & 0xFFFC) as i32) << 16 >> 16;
                let target = if aa { bd as u32 } else { pc.wrapping_add(bd as u32) };

                if lk {
                    let lr_val = self.emit_const(arena, next_pc);
                    arena.push_op(IrOp::WriteGuestGpr { reg: REG_LR, src: lr_val });
                }

                // Unconditional bc
                if (bo & 4) != 0 && (bo & 16) != 0 {
                    if lk {
                        self.emit_call(arena, target, next_pc);
                        return true;
                    } else if self.is_yield_pc(target) {
                        arena.push_op(IrOp::Yield { guest_pc: target & !3 });
                        return false;
                    } else {
                        self.emit_branch_or_tail(arena, target);
                        return false;
                    }
                }

                // Fused intra-block compare-branch or pure CTR-decrement branch (`bdnz`/`bdz`, `lk == 0`).
                if !lk {
                    let ctr_dec = (bo & 4) == 0;
                    let cond_chk = (bo & 16) == 0;
                    let cond_opt = if let Some((cmp, cond)) = self.try_fuse_cond(bo, bi) {
                        self.reemit_cmp(arena, cmp);
                        Some(cond)
                    } else if ctr_dec && !cond_chk {
                        let ctr = self.emit_read_reg(arena, REG_CTR);
                        let new_ctr = self.emit_alu_imm(arena, AluOp::Sub, ctr, 1, FlagMask::NZCV);
                        arena.push_op(IrOp::WriteGuestGpr { reg: REG_CTR, src: new_ctr });
                        Some(if (bo & 2) != 0 { IrCond::Eq } else { IrCond::Ne })
                    } else {
                        None
                    };
                    if let Some(cond) = cond_opt {
                        let br_idx = arena.ops.len();
                        arena.push_op(IrOp::BranchCond {
                            cond,
                            target_block: 0,
                            fallthrough_block: 0,
                        });
                        self.close_block(arena);

                        if self.is_yield_pc(target) {
                            self.deferred_yields.push((br_idx, target & !3));
                        } else if self.has_label(target) {
                            self.patches.push(PendingPatch {
                                op_idx: br_idx,
                                target_pc: target,
                                is_fallthrough: false,
                            });
                        } else {
                            let tail_bb = self.begin_synthetic_block(arena, target);
                            arena.push_op(IrOp::TailJumpDirect {
                                target_key: target,
                                target_thumb: false,
                            });
                            self.close_block(arena);
                            if let IrOp::BranchCond { target_block, .. } = &mut arena.ops[br_idx] {
                                *target_block = tail_bb;
                            }
                        }

                        if next_is_label {
                            self.patches.push(PendingPatch {
                                op_idx: br_idx,
                                target_pc: next_pc,
                                is_fallthrough: true,
                            });
                            return false;
                        } else {
                            let cont_bb = self.begin_synthetic_block(arena, next_pc);
                            if let IrOp::BranchCond { fallthrough_block, .. } =
                                &mut arena.ops[br_idx]
                            {
                                *fallthrough_block = cont_bb;
                            }
                            return true;
                        }
                    }
                }

                let taken = self.emit_bc_cond(arena, bo, bi).expect("conditional bc");
                let br_idx = arena.ops.len();
                arena.push_op(IrOp::BranchZero {
                    src: taken,
                    invert: true,
                    width: IrWidth::W32,
                    target_block: 0,
                    fallthrough_block: 0,
                });
                self.close_block(arena);

                if lk {
                    let call_bb = self.begin_synthetic_block(arena, pc);
                    self.emit_call(arena, target, next_pc);
                    let j_after = arena.ops.len();
                    arena.push_op(IrOp::Branch { target_block: 0 });
                    self.close_block(arena);
                    if let IrOp::BranchZero { target_block, .. } = &mut arena.ops[br_idx] {
                        *target_block = call_bb;
                    }
                    if next_is_label {
                        self.patches.push(PendingPatch {
                            op_idx: br_idx,
                            target_pc: next_pc,
                            is_fallthrough: true,
                        });
                        self.patches.push(PendingPatch {
                            op_idx: j_after,
                            target_pc: next_pc,
                            is_fallthrough: false,
                        });
                        false
                    } else {
                        let cont_bb = self.begin_synthetic_block(arena, next_pc);
                        self.fp_checked = false;
                        if let IrOp::BranchZero { fallthrough_block, .. } = &mut arena.ops[br_idx] {
                            *fallthrough_block = cont_bb;
                        }
                        if let IrOp::Branch { target_block } = &mut arena.ops[j_after] {
                            *target_block = cont_bb;
                        }
                        true
                    }
                } else {
                    if self.is_yield_pc(target) {
                        self.deferred_yields.push((br_idx, target & !3));
                    } else if self.has_label(target) {
                        self.patches.push(PendingPatch {
                            op_idx: br_idx,
                            target_pc: target,
                            is_fallthrough: false,
                        });
                    } else {
                        let tail_bb = self.begin_synthetic_block(arena, target);
                        arena.push_op(IrOp::TailJumpDirect {
                            target_key: target,
                            target_thumb: false,
                        });
                        self.close_block(arena);
                        if let IrOp::BranchZero { target_block, .. } = &mut arena.ops[br_idx] {
                            *target_block = tail_bb;
                        }
                    }

                    if next_is_label {
                        self.patches.push(PendingPatch {
                            op_idx: br_idx,
                            target_pc: next_pc,
                            is_fallthrough: true,
                        });
                        false
                    } else {
                        let cont_bb = self.begin_synthetic_block(arena, next_pc);
                        if let IrOp::BranchZero { fallthrough_block, .. } = &mut arena.ops[br_idx] {
                            *fallthrough_block = cont_bb;
                        }
                        true
                    }
                }
            }
            17 => {
                // sc
                arena.push_op(IrOp::Svc { next_pc, imm: 0 });
                self.last_cmp = None;
                self.last_cr0_res = None;
                self.fp_checked = false;
                false
            }
            18 => {
                // b / bl / ba / bla
                let aa = (insn & 2) != 0;
                let li = ((insn & 0x03FF_FFFC) as i32) << 6 >> 6;
                let target = if aa { li as u32 } else { pc.wrapping_add(li as u32) };
                if rc_bit {
                    let lr_val = self.emit_const(arena, next_pc);
                    arena.push_op(IrOp::WriteGuestGpr { reg: REG_LR, src: lr_val });
                    self.emit_call(arena, target, next_pc);
                    true
                } else if self.is_yield_pc(target) {
                    arena.push_op(IrOp::Yield { guest_pc: target & !3 });
                    false
                } else {
                    self.emit_branch_or_tail(arena, target);
                    false
                }
            }
            19 => self.lower_op19(arena, pc, insn, rd, ra, rb, xo_10, rc_bit, next_is_label),

            // --- Rotate / Mask ---
            20 => {
                // rlwimi[.] rA, rS, SH, MB, ME
                let sh = rb;
                let mb = rc_reg;
                let me = ((insn >> 1) & 0x1F) as u8;
                let mask = ppc_mask(mb, me);
                let s = self.emit_read_gpr(arena, rd);
                let a = self.emit_read_gpr(arena, ra);
                let rot = if sh == 0 {
                    s
                } else {
                    self.emit_shift_imm(arena, ShiftKind::Ror, s, 32 - sh)
                };
                let new_bits = self.emit_alu_imm(arena, AluOp::And, rot, mask as i32, FlagMask::NONE);
                let kept_bits =
                    self.emit_alu_imm(arena, AluOp::And, a, (!mask) as i32, FlagMask::NONE);
                let res = self.emit_alu(arena, AluOp::Or, new_bits, kept_bits, FlagMask::NONE);
                self.emit_write_gpr(arena, ra, res);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                true
            }
            21 => {
                // rlwinm[.] rA, rS, SH, MB, ME
                let sh = rb;
                let mb = rc_reg;
                let me = ((insn >> 1) & 0x1F) as u8;
                let s = self.emit_read_gpr(arena, rd);
                let res = if sh == 0 && mb == 0 && me == 31 {
                    s
                } else if mb == 0 && me == 31 - sh {
                    self.emit_shift_imm(arena, ShiftKind::Lsl, s, sh)
                } else if sh > 0 && mb == 32 - sh && me == 31 {
                    self.emit_shift_imm(arena, ShiftKind::Lsr, s, mb)
                } else {
                    let mask = ppc_mask(mb, me);
                    let rot = if sh == 0 {
                        s
                    } else {
                        self.emit_shift_imm(arena, ShiftKind::Ror, s, 32 - sh)
                    };
                    self.emit_alu_imm(arena, AluOp::And, rot, mask as i32, FlagMask::NONE)
                };
                self.emit_write_gpr(arena, ra, res);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                true
            }
            23 => {
                // rlwnm[.] rA, rS, rB, MB, ME
                let mb = rc_reg;
                let me = ((insn >> 1) & 0x1F) as u8;
                let mask = ppc_mask(mb, me);
                let s = self.emit_read_gpr(arena, rd);
                let b = self.emit_read_gpr(arena, rb);
                let neg_b = self.emit_alu(arena, AluOp::Neg, b, VReg::NONE, FlagMask::NONE);
                let ror_amt = self.emit_alu_imm(arena, AluOp::And, neg_b, 31, FlagMask::NONE);
                let rot = arena.alloc_vreg();
                arena.push_op(IrOp::Shift {
                    dst: rot,
                    kind: ShiftKind::Ror,
                    src: s,
                    amount: ror_amt,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                let res = self.emit_alu_imm(arena, AluOp::And, rot, mask as i32, FlagMask::NONE);
                self.emit_write_gpr(arena, ra, res);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                true
            }

            // --- Logical immediates ---
            24 => {
                // ori rA, rS, UIMM (`ori 0,0,0` -> Nop)
                if insn == 0x6000_0000 {
                    arena.push_op(IrOp::Nop);
                } else {
                    let s = self.emit_read_gpr(arena, rd);
                    let res = self.emit_alu_imm(arena, AluOp::Or, s, uimm as i32, FlagMask::NONE);
                    self.emit_write_gpr(arena, ra, res);
                }
                true
            }
            25 => {
                // oris rA, rS, UIMM
                let s = self.emit_read_gpr(arena, rd);
                let res =
                    self.emit_alu_imm(arena, AluOp::Or, s, (uimm << 16) as i32, FlagMask::NONE);
                self.emit_write_gpr(arena, ra, res);
                true
            }
            26 => {
                // xori rA, rS, UIMM
                let s = self.emit_read_gpr(arena, rd);
                let res = self.emit_alu_imm(arena, AluOp::Xor, s, uimm as i32, FlagMask::NONE);
                self.emit_write_gpr(arena, ra, res);
                true
            }
            27 => {
                // xoris rA, rS, UIMM
                let s = self.emit_read_gpr(arena, rd);
                let res =
                    self.emit_alu_imm(arena, AluOp::Xor, s, (uimm << 16) as i32, FlagMask::NONE);
                self.emit_write_gpr(arena, ra, res);
                true
            }
            28 => {
                // andi. rA, rS, UIMM (always updates CR0)
                let s = self.emit_read_gpr(arena, rd);
                let res = self.emit_alu_imm(arena, AluOp::And, s, uimm as i32, FlagMask::NONE);
                self.emit_write_gpr(arena, ra, res);
                self.emit_update_cr0(arena, res);
                true
            }
            29 => {
                // andis. rA, rS, UIMM (always updates CR0)
                let s = self.emit_read_gpr(arena, rd);
                let res =
                    self.emit_alu_imm(arena, AluOp::And, s, (uimm << 16) as i32, FlagMask::NONE);
                self.emit_write_gpr(arena, ra, res);
                self.emit_update_cr0(arena, res);
                true
            }

            // --- Extended integer / memory / SPR (op 31) ---
            31 => self.lower_op31(arena, pc, insn, rd, ra, rb, xo_9, xo_10, oe_bit, rc_bit),

            // --- Integer D-form loads & stores (big-endian, rA == 0 => base = 0) ---
            32 | 33 => {
                let ea = self.emit_read_base(arena, ra);
                self.emit_load_int(arena, rd, ra, ea, simm, IrWidth::W32, false, true, op == 33);
                true
            }
            34 | 35 => {
                let ea = self.emit_read_base(arena, ra);
                self.emit_load_int(arena, rd, ra, ea, simm, IrWidth::W8, false, true, op == 35);
                true
            }
            36 | 37 => {
                let ea = self.emit_read_base(arena, ra);
                self.emit_store_int(arena, rd, ra, ea, simm, IrWidth::W32, true, op == 37);
                true
            }
            38 | 39 => {
                let ea = self.emit_read_base(arena, ra);
                self.emit_store_int(arena, rd, ra, ea, simm, IrWidth::W8, true, op == 39);
                true
            }
            40 | 41 => {
                let ea = self.emit_read_base(arena, ra);
                self.emit_load_int(arena, rd, ra, ea, simm, IrWidth::W16, false, true, op == 41);
                true
            }
            42 | 43 => {
                let ea = self.emit_read_base(arena, ra);
                self.emit_load_int(arena, rd, ra, ea, simm, IrWidth::W16, true, true, op == 43);
                true
            }
            44 | 45 => {
                let ea = self.emit_read_base(arena, ra);
                self.emit_store_int(arena, rd, ra, ea, simm, IrWidth::W16, true, op == 45);
                true
            }
            46 => {
                // lmw rD, d(rA)
                let base = self.emit_read_base(arena, ra);
                let ea = if simm == 0 {
                    base
                } else {
                    self.emit_alu_imm(arena, AluOp::Add, base, simm, FlagMask::NONE)
                };
                for r in rd..=31 {
                    if ra != 0 && r == ra {
                        continue;
                    }
                    let v = arena.alloc_vreg();
                    arena.push_op(IrOp::Load {
                        dst: v,
                        base: ea,
                        disp: ((r - rd) as i32) * 4,
                        width: IrWidth::W32,
                        signed: false,
                        big_endian: true,
                        page_group: NO_PAGE_GROUP,
                    });
                    self.emit_write_gpr(arena, r, v);
                }
                true
            }
            47 => {
                // stmw rS, d(rA)
                let base = self.emit_read_base(arena, ra);
                let ea = if simm == 0 {
                    base
                } else {
                    self.emit_alu_imm(arena, AluOp::Add, base, simm, FlagMask::NONE)
                };
                for r in rd..=31 {
                    let v = self.emit_read_gpr(arena, r);
                    arena.push_op(IrOp::Store {
                        base: ea,
                        disp: ((r - rd) as i32) * 4,
                        src: v,
                        width: IrWidth::W32,
                        big_endian: true,
                        page_group: NO_PAGE_GROUP,
                    });
                }
                true
            }

            // --- Scalar FP D-form loads & stores ---
            48 | 49 => {
                // lfs / lfsu
                let ea = self.emit_read_base(arena, ra);
                let s = arena.alloc_vreg();
                arena.push_op(IrOp::LoadFp {
                    dst: s,
                    base: ea,
                    disp: simm,
                    double: false,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::FpCvt { dst: d, src: s, kind: FpCvtKind::F32ToF64 });
                self.emit_write_fp(arena, ps0(rd), d);
                if op == 49 && ra != 0 {
                    let new_ra = self.emit_alu_imm(arena, AluOp::Add, ea, simm, FlagMask::NONE);
                    self.emit_write_gpr(arena, ra, new_ra);
                }
                self.emit_dup_ps0_if_pse(arena, pc, rd);
                self.mark_fp_single(ps0(rd));
                true
            }
            50 | 51 => {
                // lfd / lfdu (ps1 untouched)
                let ea = self.emit_read_base(arena, ra);
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::LoadFp {
                    dst: d,
                    base: ea,
                    disp: simm,
                    double: true,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                self.emit_write_fp(arena, ps0(rd), d);
                self.clear_fp_single(ps0(rd));
                if op == 51 && ra != 0 {
                    let new_ra = self.emit_alu_imm(arena, AluOp::Add, ea, simm, FlagMask::NONE);
                    self.emit_write_gpr(arena, ra, new_ra);
                }
                true
            }
            52 | 53 => {
                // stfs / stfsu
                let ea = self.emit_read_base(arena, ra);
                let d = self.emit_read_fp(arena, ps0(rd));
                let s = arena.alloc_vreg();
                arena.push_op(IrOp::FpCvt { dst: s, src: d, kind: FpCvtKind::F64ToF32 });
                arena.push_op(IrOp::StoreFp {
                    base: ea,
                    disp: simm,
                    src: s,
                    double: false,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                if op == 53 && ra != 0 {
                    let new_ra = self.emit_alu_imm(arena, AluOp::Add, ea, simm, FlagMask::NONE);
                    self.emit_write_gpr(arena, ra, new_ra);
                }
                true
            }
            54 | 55 => {
                // stfd / stfdu
                let ea = self.emit_read_base(arena, ra);
                let d = self.emit_read_fp(arena, ps0(rd));
                arena.push_op(IrOp::StoreFp {
                    base: ea,
                    disp: simm,
                    src: d,
                    double: true,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                if op == 55 && ra != 0 {
                    let new_ra = self.emit_alu_imm(arena, AluOp::Add, ea, simm, FlagMask::NONE);
                    self.emit_write_gpr(arena, ra, new_ra);
                }
                true
            }

            // --- Quantized Paired-Single D-form loads & stores ---
            56 | 57 | 60 | 61 => {
                let w = ((insn >> 15) & 1) as u8;
                let gqr_idx = ((insn >> 12) & 7) as u8;
                let d = ((insn & 0xFFF) as i32) << 20 >> 20;
                self.emit_psq_mem(
                    arena,
                    pc,
                    rd,
                    ra,
                    PsqOffset::Disp(d),
                    w,
                    gqr_idx,
                    op >= 60,
                    op == 57 || op == 61,
                );
                true
            }

            // --- Single-precision scalar FP (op 59) ---
            59 => self.lower_op59(arena, pc, insn, rd, ra, rb, rc_reg, xo_5, rc_bit),

            // --- Double-precision scalar FP & FPSCR ops (op 63) ---
            63 => self.lower_op63(arena, pc, insn, rd, ra, rb, rc_reg, xo_5, xo_10, rc_bit),

            _ => {
                self.emit_interpret(arena, pc, insn);
                self.last_was_interpret = true;
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_op19(
        &mut self,
        arena: &mut IrArena,
        pc: u32,
        insn: u32,
        rd: u8,
        ra: u8,
        rb: u8,
        xo_10: u32,
        lk: bool,
        next_is_label: bool,
    ) -> bool {
        let next_pc = pc.wrapping_add(4);
        match xo_10 {
            0 => {
                // mcrf bf, bfa
                let bf = ((insn >> 23) & 7) as u8;
                let bfa = ((insn >> 18) & 7) as u8;
                let v = self.emit_read_reg(arena, cr_reg(bfa));
                self.emit_write_reg(arena, cr_reg(bf), v);
                true
            }
            16 | 528 => {
                // bclr[l] (16) / bcctr[l] (528)
                let is_ctr = xo_10 == 528;
                let bo = if is_ctr { rd | 4 } else { rd }; // bcctr ignores BO[2] (never decrements CTR)
                let bi = ra;
                let target_reg = if is_ctr { REG_CTR } else { REG_LR };

                // Unconditional bclr[l] / bcctr[l]
                if (bo & 4) != 0 && (bo & 16) != 0 {
                    let raw = self.emit_read_reg(arena, target_reg);
                    let masked = self.emit_alu_imm(arena, AluOp::And, raw, !3, FlagMask::NONE);
                    if lk {
                        let lr_val = self.emit_const(arena, next_pc);
                        arena.push_op(IrOp::WriteGuestGpr { reg: REG_LR, src: lr_val });
                        arena.push_op(IrOp::CallIndirect {
                            target: masked,
                            link_pc: next_pc,
                            caller_thumb: false,
                        });
                        self.last_cmp = None;
                        self.last_cr0_res = None;
                        self.known_single_fp = 0;
                        self.fp_checked = false;
                        return true;
                    } else if is_ctr {
                        arena.push_op(IrOp::JumpIndirect { target: masked });
                        self.last_cmp = None;
                        self.last_cr0_res = None;
                        return false;
                    } else {
                        arena.push_op(IrOp::Return { target: masked });
                        self.last_cmp = None;
                        self.last_cr0_res = None;
                        return false;
                    }
                }

                // Fused conditional `bclr` / `bcctr` (`lk == 0`, no CTR decrement).
                if !lk {
                    if let Some((cmp, cond)) = self.try_fuse_cond(bo, bi) {
                        self.reemit_cmp(arena, cmp);
                        let br_idx = arena.ops.len();
                        arena.push_op(IrOp::BranchCond {
                            cond,
                            target_block: 0,
                            fallthrough_block: 0,
                        });
                        self.close_block(arena);

                        let taken_bb = self.begin_synthetic_block(arena, pc);
                        let raw = self.emit_read_reg(arena, target_reg);
                        let masked = self.emit_alu_imm(arena, AluOp::And, raw, !3, FlagMask::NONE);
                        if is_ctr {
                            arena.push_op(IrOp::JumpIndirect { target: masked });
                        } else {
                            arena.push_op(IrOp::Return { target: masked });
                        }
                        self.close_block(arena);

                        if let IrOp::BranchCond { target_block, .. } = &mut arena.ops[br_idx] {
                            *target_block = taken_bb;
                        }
                        if next_is_label {
                            self.patches.push(PendingPatch {
                                op_idx: br_idx,
                                target_pc: next_pc,
                                is_fallthrough: true,
                            });
                            return false;
                        } else {
                            let cont_bb = self.begin_synthetic_block(arena, next_pc);
                            if let IrOp::BranchCond { fallthrough_block, .. } =
                                &mut arena.ops[br_idx]
                            {
                                *fallthrough_block = cont_bb;
                            }
                            return true;
                        }
                    }
                }

                // General path: keep each synthetic block self-contained so `old_lr` is read
                // BEFORE `LR = pc + 4` is written on the taken branch of `bclrl`.
                let taken = self.emit_bc_cond(arena, bo, bi).expect("conditional bclr/bcctr");
                let br_idx = arena.ops.len();
                arena.push_op(IrOp::BranchZero {
                    src: taken,
                    invert: true,
                    width: IrWidth::W32,
                    target_block: 0,
                    fallthrough_block: 0,
                });
                self.close_block(arena);

                let taken_bb = self.begin_synthetic_block(arena, pc);
                let raw = self.emit_read_reg(arena, target_reg);
                let masked = self.emit_alu_imm(arena, AluOp::And, raw, !3, FlagMask::NONE);
                if lk {
                    let lr_val = self.emit_const(arena, next_pc);
                    arena.push_op(IrOp::WriteGuestGpr { reg: REG_LR, src: lr_val });
                    arena.push_op(IrOp::CallIndirect {
                        target: masked,
                        link_pc: next_pc,
                        caller_thumb: false,
                    });
                    let j_after = arena.ops.len();
                    arena.push_op(IrOp::Branch { target_block: 0 });
                    self.close_block(arena);

                    let not_taken_bb = self.begin_synthetic_block(arena, pc);
                    let lr_val2 = self.emit_const(arena, next_pc);
                    arena.push_op(IrOp::WriteGuestGpr { reg: REG_LR, src: lr_val2 });
                    let j_nt = arena.ops.len();
                    arena.push_op(IrOp::Branch { target_block: 0 });
                    self.close_block(arena);

                    if let IrOp::BranchZero { target_block, fallthrough_block, .. } =
                        &mut arena.ops[br_idx]
                    {
                        *target_block = taken_bb;
                        *fallthrough_block = not_taken_bb;
                    }
                    if next_is_label {
                        self.patches.push(PendingPatch {
                            op_idx: j_after,
                            target_pc: next_pc,
                            is_fallthrough: false,
                        });
                        self.patches.push(PendingPatch {
                            op_idx: j_nt,
                            target_pc: next_pc,
                            is_fallthrough: false,
                        });
                        false
                    } else {
                        let cont_bb = self.begin_synthetic_block(arena, next_pc);
                        self.fp_checked = false;
                        if let IrOp::Branch { target_block } = &mut arena.ops[j_after] {
                            *target_block = cont_bb;
                        }
                        if let IrOp::Branch { target_block } = &mut arena.ops[j_nt] {
                            *target_block = cont_bb;
                        }
                        true
                    }
                } else {
                    if is_ctr {
                        arena.push_op(IrOp::JumpIndirect { target: masked });
                    } else {
                        arena.push_op(IrOp::Return { target: masked });
                    }
                    self.close_block(arena);
                    if let IrOp::BranchZero { target_block, .. } = &mut arena.ops[br_idx] {
                        *target_block = taken_bb;
                    }
                    if next_is_label {
                        self.patches.push(PendingPatch {
                            op_idx: br_idx,
                            target_pc: next_pc,
                            is_fallthrough: true,
                        });
                        false
                    } else {
                        let cont_bb = self.begin_synthetic_block(arena, next_pc);
                        if let IrOp::BranchZero { fallthrough_block, .. } = &mut arena.ops[br_idx] {
                            *fallthrough_block = cont_bb;
                        }
                        true
                    }
                }
            }
            50 => {
                // rfi — inline when MSR.PR == 0 and only MSR.EE|FP|ME|RI change; trap otherwise.
                let old_msr = self.emit_read_reg(arena, REG_MSR);
                let srr1 = self.emit_read_reg(arena, REG_SRR1);
                let kept = self.emit_alu_imm(
                    arena,
                    AluOp::And,
                    old_msr,
                    (!(MSR_RFI_MASK | MSR_POW)) as i32,
                    FlagMask::NONE,
                );
                let from_srr1 =
                    self.emit_alu_imm(arena, AluOp::And, srr1, MSR_RFI_MASK as i32, FlagMask::NONE);
                let new_msr = self.emit_alu(arena, AluOp::Or, kept, from_srr1, FlagMask::NONE);
                let diff = self.emit_alu(arena, AluOp::Xor, old_msr, new_msr, FlagMask::NONE);
                let bad = self.emit_alu_imm(
                    arena,
                    AluOp::And,
                    diff,
                    (!MSR_SAFE_INLINE_MASK) as i32,
                    FlagMask::NONE,
                );
                let priv_bit =
                    self.emit_alu_imm(arena, AluOp::And, old_msr, MSR_PR as i32, FlagMask::NONE);
                let trap_cond = self.emit_alu(arena, AluOp::Or, bad, priv_bit, FlagMask::NONE);
                let br_idx = arena.ops.len();
                arena.push_op(IrOp::BranchZero {
                    src: trap_cond,
                    invert: true,
                    width: IrWidth::W32,
                    target_block: 0,
                    fallthrough_block: 0,
                });
                self.close_block(arena);

                let cont_bb = self.begin_synthetic_block(arena, pc);
                if let IrOp::BranchZero { fallthrough_block, .. } = &mut arena.ops[br_idx] {
                    *fallthrough_block = cont_bb;
                }
                self.deferred_traps.push((br_idx, pc, insn));
                let old_msr_h = self.emit_read_reg(arena, REG_MSR);
                let srr1_h = self.emit_read_reg(arena, REG_SRR1);
                let kept_h = self.emit_alu_imm(
                    arena,
                    AluOp::And,
                    old_msr_h,
                    (!(MSR_RFI_MASK | MSR_POW)) as i32,
                    FlagMask::NONE,
                );
                let from_srr1_h = self.emit_alu_imm(
                    arena,
                    AluOp::And,
                    srr1_h,
                    MSR_RFI_MASK as i32,
                    FlagMask::NONE,
                );
                let new_msr_h = self.emit_alu(arena, AluOp::Or, kept_h, from_srr1_h, FlagMask::NONE);
                self.emit_write_reg(arena, REG_MSR, new_msr_h);
                let srr0 = self.emit_read_reg(arena, REG_SRR0);
                let target = self.emit_alu_imm(arena, AluOp::And, srr0, !3, FlagMask::NONE);
                arena.push_op(IrOp::ResetJumpIndirect { target });
                self.last_cmp = None;
                self.last_cr0_res = None;
                self.fp_checked = false;
                false
            }
            150 => {
                // isync
                arena.push_op(IrOp::Nop);
                true
            }
            33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => {
                // CR logicals: crnor(33), crandc(129), crxor(193), crnand(225),
                // crand(257), creqv(289), crorc(417), cror(449).
                let bt = rd;
                let ba = ra;
                let bb = rb;
                let ca_reg = self.emit_read_reg(arena, cr_reg(ba >> 2));
                let cb_reg = self.emit_read_reg(arena, cr_reg(bb >> 2));
                let sa = self.emit_shift_imm(arena, ShiftKind::Lsr, ca_reg, 3 - (ba & 3));
                let sb = self.emit_shift_imm(arena, ShiftKind::Lsr, cb_reg, 3 - (bb & 3));
                let a = self.emit_alu_imm(arena, AluOp::And, sa, 1, FlagMask::NONE);
                let b = self.emit_alu_imm(arena, AluOp::And, sb, 1, FlagMask::NONE);
                let bit = match xo_10 {
                    257 => self.emit_alu(arena, AluOp::And, a, b, FlagMask::NONE),
                    129 => self.emit_alu(arena, AluOp::Bic, a, b, FlagMask::NONE),
                    289 => {
                        let x = self.emit_alu(arena, AluOp::Xor, a, b, FlagMask::NONE);
                        self.emit_alu_imm(arena, AluOp::Xor, x, 1, FlagMask::NONE)
                    }
                    225 => {
                        let x = self.emit_alu(arena, AluOp::And, a, b, FlagMask::NONE);
                        self.emit_alu_imm(arena, AluOp::Xor, x, 1, FlagMask::NONE)
                    }
                    33 => {
                        let x = self.emit_alu(arena, AluOp::Or, a, b, FlagMask::NONE);
                        self.emit_alu_imm(arena, AluOp::Xor, x, 1, FlagMask::NONE)
                    }
                    449 => self.emit_alu(arena, AluOp::Or, a, b, FlagMask::NONE),
                    417 => {
                        let nb = self.emit_alu_imm(arena, AluOp::Xor, b, 1, FlagMask::NONE);
                        self.emit_alu(arena, AluOp::Or, a, nb, FlagMask::NONE)
                    }
                    _ => self.emit_alu(arena, AluOp::Xor, a, b, FlagMask::NONE),
                };
                let dst_field = bt >> 2;
                let dst_shift = 3 - (bt & 3);
                let cur = self.emit_read_reg(arena, cr_reg(dst_field));
                let clr = self.emit_alu_imm(
                    arena,
                    AluOp::And,
                    cur,
                    (!(1u32 << dst_shift)) as i32,
                    FlagMask::NONE,
                );
                let ins = self.emit_shift_imm(arena, ShiftKind::Lsl, bit, dst_shift);
                let nv = self.emit_alu(arena, AluOp::Or, clr, ins, FlagMask::NONE);
                self.emit_write_reg(arena, cr_reg(dst_field), nv);
                true
            }
            _ => {
                self.emit_interpret(arena, pc, insn);
                self.last_was_interpret = true;
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_op31(
        &mut self,
        arena: &mut IrArena,
        pc: u32,
        insn: u32,
        rd: u8,
        ra: u8,
        rb: u8,
        xo_9: u32,
        xo_10: u32,
        oe_bit: bool,
        rc_bit: bool,
    ) -> bool {
        // Match full 10-bit XO instructions first so OE bit never aliases non-OE opcodes.
        match xo_10 {
            // --- Compare ---
            0 => {
                let bf = ((insn >> 23) & 7) as u8;
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                self.emit_cmp_cr(arena, bf, a, b, None, false);
                return true;
            }
            32 => {
                let bf = ((insn >> 23) & 7) as u8;
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                self.emit_cmp_cr(arena, bf, a, b, None, true);
                return true;
            }
            // --- Trap ---
            4 => {
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                return self.emit_trap(arena, pc, insn, rd, a, b, None);
            }
            // --- CR register move ---
            19 => {
                // mfcr rD
                let cr0 = self.emit_read_reg(arena, cr_reg(0));
                let mut acc = self.emit_shift_imm(arena, ShiftKind::Lsl, cr0, 28);
                for i in 1..8u8 {
                    let f = self.emit_read_reg(arena, cr_reg(i));
                    let s = self.emit_shift_imm(arena, ShiftKind::Lsl, f, (7 - i) * 4);
                    acc = self.emit_alu(arena, AluOp::Or, acc, s, FlagMask::NONE);
                }
                self.emit_write_gpr(arena, rd, acc);
                return true;
            }
            144 => {
                // mtcrf FXM, rS
                let fxm = (insn >> 12) & 0xFF;
                let s = self.emit_read_gpr(arena, rd);
                for i in 0..8u8 {
                    if ((fxm >> (7 - i)) & 1) != 0 {
                        let sh = self.emit_shift_imm(arena, ShiftKind::Lsr, s, (7 - i) * 4);
                        let f = self.emit_alu_imm(arena, AluOp::And, sh, 0xF, FlagMask::NONE);
                        self.emit_write_reg(arena, cr_reg(i), f);
                    }
                }
                return true;
            }
            // --- Logical (dst = rA, src = rS/rd) ---
            28 | 444 | 316 | 476 | 124 | 284 | 60 | 412 => {
                let s = self.emit_read_gpr(arena, rd);
                let b = self.emit_read_gpr(arena, rb);
                let res = match xo_10 {
                    28 => self.emit_alu(arena, AluOp::And, s, b, FlagMask::NONE),
                    444 => self.emit_alu(arena, AluOp::Or, s, b, FlagMask::NONE),
                    316 => self.emit_alu(arena, AluOp::Xor, s, b, FlagMask::NONE),
                    476 => {
                        let t = self.emit_alu(arena, AluOp::And, s, b, FlagMask::NONE);
                        self.emit_alu(arena, AluOp::Not, t, VReg::NONE, FlagMask::NONE)
                    }
                    124 => {
                        let t = self.emit_alu(arena, AluOp::Or, s, b, FlagMask::NONE);
                        self.emit_alu(arena, AluOp::Not, t, VReg::NONE, FlagMask::NONE)
                    }
                    284 => {
                        let t = self.emit_alu(arena, AluOp::Xor, s, b, FlagMask::NONE);
                        self.emit_alu(arena, AluOp::Not, t, VReg::NONE, FlagMask::NONE)
                    }
                    60 => self.emit_alu(arena, AluOp::Bic, s, b, FlagMask::NONE),
                    _ => {
                        let nb = self.emit_alu(arena, AluOp::Not, b, VReg::NONE, FlagMask::NONE);
                        self.emit_alu(arena, AluOp::Or, s, nb, FlagMask::NONE)
                    }
                };
                self.emit_write_gpr(arena, ra, res);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                return true;
            }
            // --- Extend & CLZ (dst = rA, src = rS/rd) ---
            954 | 922 => {
                let s = self.emit_read_gpr(arena, rd);
                let res = arena.alloc_vreg();
                arena.push_op(IrOp::Extend {
                    dst: res,
                    src: s,
                    from: if xo_10 == 954 { IrWidth::W8 } else { IrWidth::W16 },
                    to: IrWidth::W32,
                    signed: true,
                });
                self.emit_write_gpr(arena, ra, res);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                return true;
            }
            26 => {
                let s = self.emit_read_gpr(arena, rd);
                let res = arena.alloc_vreg();
                arena.push_op(IrOp::Clz { dst: res, src: s, width: IrWidth::W32 });
                self.emit_write_gpr(arena, ra, res);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                return true;
            }
            // --- Shifts (6-bit count `rB & 0x3F`; count >= 32 yields 0 or sign-fill) ---
            24 | 536 => {
                let s = self.emit_read_gpr(arena, rd);
                let b = self.emit_read_gpr(arena, rb);
                let sh = self.emit_alu_imm(arena, AluOp::And, b, 0x3F, FlagMask::NONE);
                let res = arena.alloc_vreg();
                arena.push_op(IrOp::Shift {
                    dst: res,
                    kind: if xo_10 == 24 { ShiftKind::Lsl } else { ShiftKind::Lsr },
                    src: s,
                    amount: sh,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                self.emit_write_gpr(arena, ra, res);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                return true;
            }
            792 => {
                // sraw[.] rA, rS, rB
                let s = self.emit_read_gpr(arena, rd);
                let b = self.emit_read_gpr(arena, rb);
                let sh = self.emit_alu_imm(arena, AluOp::And, b, 0x3F, FlagMask::NONE);
                let res = arena.alloc_vreg();
                arena.push_op(IrOp::Shift {
                    dst: res,
                    kind: ShiftKind::Asr,
                    src: s,
                    amount: sh,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                // Exact dropped-bit mask for all `sh in 0..=63`: `(1u32 << sh) - 1`.
                let one = self.emit_const(arena, 1);
                let p = arena.alloc_vreg();
                arena.push_op(IrOp::Shift {
                    dst: p,
                    kind: ShiftKind::Lsl,
                    src: one,
                    amount: sh,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                let mask = self.emit_alu_imm(arena, AluOp::Sub, p, 1, FlagMask::NONE);
                let lost = self.emit_alu(arena, AluOp::And, s, mask, FlagMask::NZCV);
                let lost_nz = self.emit_select(arena, IrCond::Ne, 1, 0);
                let is_neg = self.emit_shift_imm(arena, ShiftKind::Lsr, s, 31);
                let ca = self.emit_alu(arena, AluOp::And, is_neg, lost_nz, FlagMask::NONE);
                let _ = lost;
                self.emit_write_gpr(arena, ra, res);
                self.emit_update_xer_ca(arena, ca);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                return true;
            }
            824 => {
                // srawi[.] rA, rS, SH
                let sh = rb;
                let s = self.emit_read_gpr(arena, rd);
                let (res, ca) = if sh == 0 {
                    (s, self.emit_const(arena, 0))
                } else {
                    let r = self.emit_shift_imm(arena, ShiftKind::Asr, s, sh);
                    let mask = (1u32 << sh) - 1;
                    self.emit_alu_imm(arena, AluOp::Test, s, mask as i32, FlagMask::NZ);
                    let lost_nz = self.emit_select(arena, IrCond::Ne, 1, 0);
                    let is_neg = self.emit_shift_imm(arena, ShiftKind::Lsr, s, 31);
                    let c = self.emit_alu(arena, AluOp::And, is_neg, lost_nz, FlagMask::NONE);
                    (r, c)
                };
                self.emit_write_gpr(arena, ra, res);
                self.emit_update_xer_ca(arena, ca);
                if rc_bit {
                    self.emit_update_cr0(arena, res);
                }
                return true;
            }
            // --- Mul high ---
            75 | 11 => {
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let lo = arena.alloc_vreg();
                let hi = arena.alloc_vreg();
                arena.push_op(IrOp::MulWide {
                    dst_lo: lo,
                    dst_hi: hi,
                    lhs: a,
                    rhs: b,
                    acc_lo: VReg::NONE,
                    acc_hi: VReg::NONE,
                    signed: xo_10 == 75,
                    set_flags: FlagMask::NONE,
                });
                self.emit_write_gpr(arena, rd, hi);
                if rc_bit {
                    self.emit_update_cr0(arena, hi);
                }
                return true;
            }
            // --- Indexed integer loads & stores (rA == 0 => base = 0) ---
            23 | 55 | 87 | 119 | 279 | 311 | 343 | 375 | 534 | 790 => {
                let (width, signed, be, update) = match xo_10 {
                    23 => (IrWidth::W32, false, true, false),
                    55 => (IrWidth::W32, false, true, true),
                    87 => (IrWidth::W8, false, true, false),
                    119 => (IrWidth::W8, false, true, true),
                    279 => (IrWidth::W16, false, true, false),
                    311 => (IrWidth::W16, false, true, true),
                    343 => (IrWidth::W16, true, true, false),
                    375 => (IrWidth::W16, true, true, true),
                    534 => (IrWidth::W32, false, false, false),
                    _ => (IrWidth::W16, false, false, false),
                };
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                self.emit_load_int(arena, rd, ra, ea, 0, width, signed, be, update);
                return true;
            }
            151 | 183 | 215 | 247 | 407 | 439 | 662 | 918 => {
                let (width, be, update) = match xo_10 {
                    151 => (IrWidth::W32, true, false),
                    183 => (IrWidth::W32, true, true),
                    215 => (IrWidth::W8, true, false),
                    247 => (IrWidth::W8, true, true),
                    407 => (IrWidth::W16, true, false),
                    439 => (IrWidth::W16, true, true),
                    662 => (IrWidth::W32, false, false),
                    _ => (IrWidth::W16, false, false),
                };
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                self.emit_store_int(arena, rd, ra, ea, 0, width, be, update);
                return true;
            }
            // --- Exclusive monitor ---
            20 => {
                // lwarx rD, rA, rB
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                let v = arena.alloc_vreg();
                arena.push_op(IrOp::Load {
                    dst: v,
                    base: ea,
                    disp: 0,
                    width: IrWidth::W32,
                    signed: false,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                self.emit_write_gpr(arena, rd, v);
                arena.push_op(IrOp::SetExclusive { addr: ea });
                return true;
            }
            150 => {
                // stwcx. rS, rA, rB
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                let ok = arena.alloc_vreg();
                arena.push_op(IrOp::CheckAndClearExclusive { dst: ok, addr: ea });
                let xer = self.emit_read_reg(arena, REG_XER);
                let so = self.emit_shift_imm(arena, ShiftKind::Lsr, xer, 31);
                let eq = self.emit_shift_imm(arena, ShiftKind::Lsl, ok, 1);
                let cr0 = self.emit_alu(arena, AluOp::Or, eq, so, FlagMask::NONE);
                self.emit_write_reg(arena, cr_reg(0), cr0);

                let br_idx = arena.ops.len();
                arena.push_op(IrOp::BranchZero {
                    src: ok,
                    invert: false,
                    width: IrWidth::W32,
                    target_block: 0,
                    fallthrough_block: 0,
                });
                self.close_block(arena);

                let store_bb = self.begin_synthetic_block(arena, pc);
                let s_base = self.emit_read_base(arena, ra);
                let s_b = self.emit_read_gpr(arena, rb);
                let s_ea = self.emit_alu(arena, AluOp::Add, s_base, s_b, FlagMask::NONE);
                let val = self.emit_read_gpr(arena, rd);
                arena.push_op(IrOp::Store {
                    base: s_ea,
                    disp: 0,
                    src: val,
                    width: IrWidth::W32,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                let j_cont = arena.ops.len();
                arena.push_op(IrOp::Branch { target_block: 0 });
                self.close_block(arena);

                let cont_bb = self.begin_synthetic_block(arena, pc);
                if let IrOp::BranchZero { target_block, fallthrough_block, .. } =
                    &mut arena.ops[br_idx]
                {
                    *target_block = cont_bb;
                    *fallthrough_block = store_bb;
                }
                if let IrOp::Branch { target_block } = &mut arena.ops[j_cont] {
                    *target_block = cont_bb;
                }
                return true;
            }
            // --- Indexed FP loads & stores ---
            535 | 567 => {
                // lfsx / lfsux
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                let s = arena.alloc_vreg();
                arena.push_op(IrOp::LoadFp {
                    dst: s,
                    base: ea,
                    disp: 0,
                    double: false,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::FpCvt { dst: d, src: s, kind: FpCvtKind::F32ToF64 });
                self.emit_write_fp(arena, ps0(rd), d);
                if xo_10 == 567 && ra != 0 {
                    self.emit_write_gpr(arena, ra, ea);
                }
                self.emit_dup_ps0_if_pse(arena, pc, rd);
                self.mark_fp_single(ps0(rd));
                return true;
            }
            599 | 631 => {
                // lfdx / lfdux
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::LoadFp {
                    dst: d,
                    base: ea,
                    disp: 0,
                    double: true,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                self.emit_write_fp(arena, ps0(rd), d);
                self.clear_fp_single(ps0(rd));
                if xo_10 == 631 && ra != 0 {
                    self.emit_write_gpr(arena, ra, ea);
                }
                return true;
            }
            663 | 695 => {
                // stfsx / stfsux
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                let d = self.emit_read_fp(arena, ps0(rd));
                let s = arena.alloc_vreg();
                arena.push_op(IrOp::FpCvt { dst: s, src: d, kind: FpCvtKind::F64ToF32 });
                arena.push_op(IrOp::StoreFp {
                    base: ea,
                    disp: 0,
                    src: s,
                    double: false,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                if xo_10 == 695 && ra != 0 {
                    self.emit_write_gpr(arena, ra, ea);
                }
                return true;
            }
            727 | 759 => {
                // stfdx / stfdux
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                let d = self.emit_read_fp(arena, ps0(rd));
                arena.push_op(IrOp::StoreFp {
                    base: ea,
                    disp: 0,
                    src: d,
                    double: true,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                if xo_10 == 759 && ra != 0 {
                    self.emit_write_gpr(arena, ra, ea);
                }
                return true;
            }
            983 => {
                // stfiwx frS, rA, rB
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                let d = self.emit_read_fp(arena, ps0(rd));
                let lo = arena.alloc_vreg();
                arena.push_op(IrOp::GprFromFp { dst_lo: lo, dst_hi: VReg::NONE, src: d, double: true });
                arena.push_op(IrOp::Store {
                    base: ea,
                    disp: 0,
                    src: lo,
                    width: IrWidth::W32,
                    big_endian: true,
                    page_group: NO_PAGE_GROUP,
                });
                return true;
            }
            // --- Cache / Sync ---
            1014 => {
                // dcbz rA, rB
                let base = self.emit_read_base(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ea = self.emit_alu(arena, AluOp::Add, base, b, FlagMask::NONE);
                let z = self.emit_const(arena, 0);
                arena.push_op(IrOp::PpcHelper {
                    kind: PpcHelperKind::Dcbz,
                    arg0: ea,
                    arg1: z,
                    imm: 0,
                });
                self.last_cmp = None;
                self.last_cr0_res = None;
                return true;
            }
            54 | 86 | 246 | 278 | 470 | 598 | 854 => {
                arena.push_op(IrOp::Nop);
                return true;
            }
            982 => {
                // icbi: trap to host so emulators / overlay loaders can invalidate icache & SMC state.
                self.emit_interpret(arena, pc, insn);
                self.last_was_interpret = true;
                return false;
            }
            // --- SPRs (split halves: low 5 bits at 20..16, high 5 bits at 15..11) ---
            339 | 467 => {
                let spr = ((insn >> 16) & 0x1F) | (((insn >> 11) & 0x1F) << 5);
                let reg = match spr {
                    1 => REG_XER,
                    8 => REG_LR,
                    9 => REG_CTR,
                    26 => REG_SRR0,
                    27 => REG_SRR1,
                    912..=919 => gqr_reg((spr - 912) as u8),
                    920 => REG_HID2,
                    _ => {
                        self.emit_interpret(arena, pc, insn);
                        self.last_was_interpret = true;
                        return false;
                    }
                };
                if xo_10 == 339 {
                    let v = self.emit_read_reg(arena, reg);
                    self.emit_write_gpr(arena, rd, v);
                } else {
                    let v = self.emit_read_gpr(arena, rd);
                    arena.push_op(IrOp::WriteGuestGpr { reg, src: v });
                }
                return true;
            }
            83 => {
                // mfmsr rD
                let v = self.emit_read_reg(arena, REG_MSR);
                self.emit_write_gpr(arena, rd, v);
                return true;
            }
            146 => {
                // mtmsr rS — update inline when MSR.PR == 0 and only MSR.EE|FP|ME|RI change; trap otherwise.
                let old_msr = self.emit_read_reg(arena, REG_MSR);
                let new_msr = self.emit_read_gpr(arena, rd);
                let diff = self.emit_alu(arena, AluOp::Xor, old_msr, new_msr, FlagMask::NONE);
                let bad = self.emit_alu_imm(
                    arena,
                    AluOp::And,
                    diff,
                    (!MSR_SAFE_INLINE_MASK) as i32,
                    FlagMask::NONE,
                );
                let priv_bit =
                    self.emit_alu_imm(arena, AluOp::And, old_msr, MSR_PR as i32, FlagMask::NONE);
                let trap_cond = self.emit_alu(arena, AluOp::Or, bad, priv_bit, FlagMask::NONE);
                let br_idx = arena.ops.len();
                arena.push_op(IrOp::BranchZero {
                    src: trap_cond,
                    invert: true,
                    width: IrWidth::W32,
                    target_block: 0,
                    fallthrough_block: 0,
                });
                self.close_block(arena);

                let cont_bb = self.begin_synthetic_block(arena, pc.wrapping_add(4));
                if let IrOp::BranchZero { fallthrough_block, .. } = &mut arena.ops[br_idx] {
                    *fallthrough_block = cont_bb;
                }
                self.deferred_traps.push((br_idx, pc, insn));
                let new_msr_hot = self.emit_read_gpr(arena, rd);
                self.emit_write_reg(arena, REG_MSR, new_msr_hot);
                self.fp_checked = false;
                return true;
            }
            371 => {
                // mftb rD, TBR
                let tbr = ((insn >> 16) & 0x1F) | (((insn >> 11) & 0x1F) << 5);
                let reg = match tbr {
                    268 => REG_TB_LO,
                    269 => REG_TB_HI,
                    _ => {
                        self.emit_interpret(arena, pc, insn);
                        self.last_was_interpret = true;
                        return false;
                    }
                };
                let v = self.emit_read_reg(arena, reg);
                self.emit_write_gpr(arena, rd, v);
                return true;
            }
            _ => {}
        }

        // XO-form integer ALU (9-bit XO, bit 10 = OE).
        match xo_9 {
            266 => {
                // add[o][.]
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let flags = if oe_bit { FlagMask::NZCV } else { FlagMask::NONE };
                let res = self.emit_alu(arena, AluOp::Add, a, b, flags);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, None, ov);
                true
            }
            10 => {
                // addc[o][.]
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let res = self.emit_alu(arena, AluOp::Add, a, b, FlagMask::NZCV);
                let ca = self.emit_select(arena, IrCond::Cs, 1, 0);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, Some(ca), ov);
                true
            }
            138 => {
                // adde[o][.]
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ca_in = self.emit_read_xer_ca(arena);
                arena.push_op(IrOp::AluImm {
                    dst: VReg::NONE,
                    op: AluOp::Cmp,
                    lhs: ca_in,
                    imm: 1,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
                let res = self.emit_alu(arena, AluOp::Adc, a, b, FlagMask::NZCV);
                let ca = self.emit_select(arena, IrCond::Cs, 1, 0);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, Some(ca), ov);
                true
            }
            202 => {
                // addze[o][.] (`rA + CA`)
                let a = self.emit_read_gpr(arena, ra);
                let ca_in = self.emit_read_xer_ca(arena);
                let res = self.emit_alu(arena, AluOp::Add, a, ca_in, FlagMask::NZCV);
                let ca = self.emit_select(arena, IrCond::Cs, 1, 0);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, Some(ca), ov);
                true
            }
            234 => {
                // addme[o][.] (`rA + CA - 1`, `CA = (a != 0 || ca != 0)`, `OV = (a == INT_MIN && ca == 0)`)
                let a = self.emit_read_gpr(arena, ra);
                let ca_in = self.emit_read_xer_ca(arena);
                let t = self.emit_alu(arena, AluOp::Add, a, ca_in, FlagMask::NONE);
                let res = self.emit_alu_imm(arena, AluOp::Add, t, -1, FlagMask::NONE);
                let any = self.emit_alu(arena, AluOp::Or, a, ca_in, FlagMask::NZCV);
                let _ = any;
                let ca = self.emit_select(arena, IrCond::Ne, 1, 0);
                let ov = oe_bit.then(|| {
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Cmp,
                        lhs: a,
                        imm: i32::MIN,
                        width: IrWidth::W32,
                        set_flags: FlagMask::NZCV,
                    });
                    let is_min = self.emit_select(arena, IrCond::Eq, 1, 0);
                    let ca_zero = self.emit_alu_imm(arena, AluOp::Xor, ca_in, 1, FlagMask::NONE);
                    self.emit_alu(arena, AluOp::And, is_min, ca_zero, FlagMask::NONE)
                });
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, Some(ca), ov);
                true
            }
            40 => {
                // subf[o][.] (`rB - rA`)
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let flags = if oe_bit { FlagMask::NZCV } else { FlagMask::NONE };
                let res = self.emit_alu(arena, AluOp::Sub, b, a, flags);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, None, ov);
                true
            }
            8 => {
                // subfc[o][.] (`rB - rA`, `CA = (rB >= rA unsigned)`)
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let res = self.emit_alu(arena, AluOp::Sub, b, a, FlagMask::NZCV);
                let ca = self.emit_select(arena, IrCond::Cs, 1, 0);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, Some(ca), ov);
                true
            }
            136 => {
                // subfe[o][.] (`rB + ~rA + CA` == `rB - rA - !CA`)
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let ca_in = self.emit_read_xer_ca(arena);
                arena.push_op(IrOp::AluImm {
                    dst: VReg::NONE,
                    op: AluOp::Cmp,
                    lhs: ca_in,
                    imm: 1,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
                let res = self.emit_alu(arena, AluOp::Sbc, b, a, FlagMask::NZCV);
                let ca = self.emit_select(arena, IrCond::Cs, 1, 0);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, Some(ca), ov);
                true
            }
            200 => {
                // subfze[o][.] (`~rA + CA`)
                let a = self.emit_read_gpr(arena, ra);
                let inv = self.emit_alu(arena, AluOp::Not, a, VReg::NONE, FlagMask::NONE);
                let ca_in = self.emit_read_xer_ca(arena);
                let res = self.emit_alu(arena, AluOp::Add, inv, ca_in, FlagMask::NZCV);
                let ca = self.emit_select(arena, IrCond::Cs, 1, 0);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, Some(ca), ov);
                true
            }
            232 => {
                // subfme[o][.] (`~rA + CA - 1`, `CA = (rA != MAX || ca != 0)`, `OV = (rA == INT_MAX && ca == 0)`)
                let a = self.emit_read_gpr(arena, ra);
                let inv = self.emit_alu(arena, AluOp::Not, a, VReg::NONE, FlagMask::NONE);
                let ca_in = self.emit_read_xer_ca(arena);
                let t = self.emit_alu(arena, AluOp::Add, inv, ca_in, FlagMask::NONE);
                let res = self.emit_alu_imm(arena, AluOp::Add, t, -1, FlagMask::NONE);
                let any = self.emit_alu(arena, AluOp::Or, inv, ca_in, FlagMask::NZCV);
                let _ = any;
                let ca = self.emit_select(arena, IrCond::Ne, 1, 0);
                let ov = oe_bit.then(|| {
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Cmp,
                        lhs: a,
                        imm: i32::MAX,
                        width: IrWidth::W32,
                        set_flags: FlagMask::NZCV,
                    });
                    let is_max = self.emit_select(arena, IrCond::Eq, 1, 0);
                    let ca_zero = self.emit_alu_imm(arena, AluOp::Xor, ca_in, 1, FlagMask::NONE);
                    self.emit_alu(arena, AluOp::And, is_max, ca_zero, FlagMask::NONE)
                });
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, Some(ca), ov);
                true
            }
            104 => {
                // neg[o][.] (`0 - rA`)
                let a = self.emit_read_gpr(arena, ra);
                let flags = if oe_bit { FlagMask::NZCV } else { FlagMask::NONE };
                let res = self.emit_alu(arena, AluOp::Neg, a, VReg::NONE, flags);
                let ov = oe_bit.then(|| self.emit_select(arena, IrCond::Vs, 1, 0));
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, None, ov);
                true
            }
            235 => {
                // mullw[o][.]
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let (res, ov) = if oe_bit {
                    let lo = arena.alloc_vreg();
                    let hi = arena.alloc_vreg();
                    arena.push_op(IrOp::MulWide {
                        dst_lo: lo,
                        dst_hi: hi,
                        lhs: a,
                        rhs: b,
                        acc_lo: VReg::NONE,
                        acc_hi: VReg::NONE,
                        signed: true,
                        set_flags: FlagMask::NONE,
                    });
                    let sgn = self.emit_shift_imm(arena, ShiftKind::Asr, lo, 31);
                    arena.push_op(IrOp::Alu {
                        dst: VReg::NONE,
                        op: AluOp::Cmp,
                        lhs: hi,
                        rhs: sgn,
                        width: IrWidth::W32,
                        set_flags: FlagMask::NZCV,
                    });
                    (lo, Some(self.emit_select(arena, IrCond::Ne, 1, 0)))
                } else {
                    (self.emit_alu(arena, AluOp::Mul, a, b, FlagMask::NONE), None)
                };
                self.emit_finish_alu(arena, rd, res, oe_bit, rc_bit, None, ov);
                true
            }
            491 => {
                // divw[o][.] (IR Div gives q=0 on /0, q=INT_MIN on INT_MIN/-1)
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let q_raw = arena.alloc_vreg();
                arena.push_op(IrOp::Div {
                    dst_q: q_raw,
                    dst_r: VReg::NONE,
                    lhs: a,
                    rhs: b,
                    signed: true,
                    width: IrWidth::W32,
                });
                // Gekko 750CL hardware: rA / 0 yields 0xFFFF_FFFF when (rA as i32) < 0, else 0.
                let div0_res = self.emit_shift_imm(arena, ShiftKind::Asr, a, 31);
                arena.push_op(IrOp::AluImm {
                    dst: VReg::NONE,
                    op: AluOp::Cmp,
                    lhs: b,
                    imm: 0,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
                let div0 = oe_bit.then(|| self.emit_select(arena, IrCond::Eq, 1, 0));
                let q = self.emit_select_vreg(arena, IrCond::Eq, div0_res, q_raw);
                let ov = div0.map(|div0| {
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Cmp,
                        lhs: a,
                        imm: i32::MIN,
                        width: IrWidth::W32,
                        set_flags: FlagMask::NZCV,
                    });
                    let is_min = self.emit_select(arena, IrCond::Eq, 1, 0);
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Cmp,
                        lhs: b,
                        imm: -1,
                        width: IrWidth::W32,
                        set_flags: FlagMask::NZCV,
                    });
                    let is_neg1 = self.emit_select(arena, IrCond::Eq, 1, 0);
                    let min_neg1 = self.emit_alu(arena, AluOp::And, is_min, is_neg1, FlagMask::NONE);
                    self.emit_alu(arena, AluOp::Or, div0, min_neg1, FlagMask::NONE)
                });
                self.emit_finish_alu(arena, rd, q, oe_bit, rc_bit, None, ov);
                true
            }
            459 => {
                // divwu[o][.]
                let a = self.emit_read_gpr(arena, ra);
                let b = self.emit_read_gpr(arena, rb);
                let q = arena.alloc_vreg();
                arena.push_op(IrOp::Div {
                    dst_q: q,
                    dst_r: VReg::NONE,
                    lhs: a,
                    rhs: b,
                    signed: false,
                    width: IrWidth::W32,
                });
                let ov = oe_bit.then(|| {
                    arena.push_op(IrOp::AluImm {
                        dst: VReg::NONE,
                        op: AluOp::Cmp,
                        lhs: b,
                        imm: 0,
                        width: IrWidth::W32,
                        set_flags: FlagMask::NZCV,
                    });
                    self.emit_select(arena, IrCond::Eq, 1, 0)
                });
                self.emit_finish_alu(arena, rd, q, oe_bit, rc_bit, None, ov);
                true
            }
            _ => {
                self.emit_interpret(arena, pc, insn);
                self.last_was_interpret = true;
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_op59(
        &mut self,
        arena: &mut IrArena,
        pc: u32,
        insn: u32,
        frd: u8,
        fra: u8,
        frb: u8,
        frc: u8,
        xo_5: u32,
        rc_bit: bool,
    ) -> bool {
        let res = match xo_5 {
            21 | 20 | 25 | 18 => {
                let a = self.emit_read_fp(arena, ps0(fra));
                let other_raw = self.emit_read_fp(arena, ps0(if xo_5 == 25 { frc } else { frb }));
                let other = if xo_5 == 25 {
                    self.emit_force_25_bit(arena, other_raw, ps0(frc))
                } else {
                    other_raw
                };
                let fop = match xo_5 {
                    21 => FpBinOp::Add,
                    20 => FpBinOp::Sub,
                    25 => FpBinOp::Mul,
                    _ => FpBinOp::Div,
                };
                let t = arena.alloc_vreg();
                arena.push_op(IrOp::FpBin { dst: t, op: fop, lhs: a, rhs: other, double: true });
                self.emit_round_f32(arena, t)
            }
            28..=31 => {
                let a = self.emit_read_fp(arena, ps0(fra));
                let b = self.emit_read_fp(arena, ps0(frb));
                let c_raw = self.emit_read_fp(arena, ps0(frc));
                let c = self.emit_force_25_bit(arena, c_raw, ps0(frc));
                let kind = match xo_5 {
                    29 => PpcFmaKind::Madd,
                    28 => PpcFmaKind::Msub,
                    31 => PpcFmaKind::Nmadd,
                    _ => PpcFmaKind::Nmsub,
                };
                self.emit_ppc_fma(arena, kind, true, a, c, b)
            }
            24 => {
                // fres[.]
                let z = self.emit_const(arena, 0);
                arena.push_op(IrOp::PpcHelper {
                    kind: PpcHelperKind::Fres,
                    arg0: z,
                    arg1: z,
                    imm: ((frd as u32) << 6) | ((frb as u32) << 1),
                });
                self.last_cmp = None;
                self.last_cr0_res = None;
                self.emit_dup_ps0_if_pse(arena, pc, frd);
                self.mark_fp_single(ps0(frd));
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                return true;
            }
            _ => {
                self.emit_interpret(arena, pc, insn);
                self.last_was_interpret = true;
                return false;
            }
        };
        self.emit_write_fp(arena, ps0(frd), res);
        self.emit_dup_ps0_if_pse(arena, pc, frd);
        self.mark_fp_single(ps0(frd));
        if rc_bit {
            self.emit_update_cr1_from_fpscr(arena);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_op63(
        &mut self,
        arena: &mut IrArena,
        pc: u32,
        insn: u32,
        frd: u8,
        fra: u8,
        frb: u8,
        frc: u8,
        xo_5: u32,
        xo_10: u32,
        rc_bit: bool,
    ) -> bool {
        // A-form double-precision ops (5-bit XO)
        let handled_a = match xo_5 {
            21 | 20 | 25 | 18 => {
                let a = self.emit_read_fp(arena, ps0(fra));
                let other = self.emit_read_fp(arena, ps0(if xo_5 == 25 { frc } else { frb }));
                let fop = match xo_5 {
                    21 => FpBinOp::Add,
                    20 => FpBinOp::Sub,
                    25 => FpBinOp::Mul,
                    _ => FpBinOp::Div,
                };
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::FpBin { dst: d, op: fop, lhs: a, rhs: other, double: true });
                self.emit_write_fp(arena, ps0(frd), d);
                self.clear_fp_single(ps0(frd));
                true
            }
            28..=31 => {
                let a = self.emit_read_fp(arena, ps0(fra));
                let b = self.emit_read_fp(arena, ps0(frb));
                let c = self.emit_read_fp(arena, ps0(frc));
                let kind = match xo_5 {
                    29 => PpcFmaKind::Madd,
                    28 => PpcFmaKind::Msub,
                    31 => PpcFmaKind::Nmadd,
                    _ => PpcFmaKind::Nmsub,
                };
                let d = self.emit_ppc_fma(arena, kind, false, a, c, b);
                self.emit_write_fp(arena, ps0(frd), d);
                self.clear_fp_single(ps0(frd));
                true
            }
            23 => {
                // fsel[.] frD, frA, frC, frB
                let a = self.emit_read_fp(arena, ps0(fra));
                let c = self.emit_read_fp(arena, ps0(frc));
                let b = self.emit_read_fp(arena, ps0(frb));
                let both_single = self.is_fp_single(ps0(frc)) && self.is_fp_single(ps0(frb));
                let d = self.emit_fp_sel(arena, a, c, b);
                self.emit_write_fp(arena, ps0(frd), d);
                self.set_fp_single(ps0(frd), both_single);
                true
            }
            26 => {
                // frsqrte[.]
                let z = self.emit_const(arena, 0);
                arena.push_op(IrOp::PpcHelper {
                    kind: PpcHelperKind::Frsqrte,
                    arg0: z,
                    arg1: z,
                    imm: ((frd as u32) << 6) | ((frb as u32) << 1),
                });
                self.last_cmp = None;
                self.last_cr0_res = None;
                self.clear_fp_single(ps0(frd));
                true
            }
            _ => false,
        };
        if handled_a {
            if rc_bit {
                self.emit_update_cr1_from_fpscr(arena);
            }
            return true;
        }

        // X-form double-precision & FPSCR ops (10-bit XO)
        match xo_10 {
            0 | 32 => {
                // fcmpu / fcmpo
                let bf = ((insn >> 23) & 7) as u8;
                let a = self.emit_read_fp(arena, ps0(fra));
                let b = self.emit_read_fp(arena, ps0(frb));
                self.emit_fp_cmp_cr(arena, bf, a, b);
                true
            }
            72 => {
                // fmr[.]
                let src_single = self.is_fp_single(ps0(frb));
                let b = self.emit_read_fp(arena, ps0(frb));
                self.emit_write_fp(arena, ps0(frd), b);
                self.set_fp_single(ps0(frd), src_single);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            264 => {
                // fabs[.]
                let src_single = self.is_fp_single(ps0(frb));
                let b = self.emit_read_fp(arena, ps0(frb));
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d, op: FpUnaryOp::Abs, src: b, double: true });
                self.emit_write_fp(arena, ps0(frd), d);
                self.set_fp_single(ps0(frd), src_single);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            40 => {
                // fneg[.]
                let src_single = self.is_fp_single(ps0(frb));
                let b = self.emit_read_fp(arena, ps0(frb));
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d, op: FpUnaryOp::Neg, src: b, double: true });
                self.emit_write_fp(arena, ps0(frd), d);
                self.set_fp_single(ps0(frd), src_single);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            136 => {
                // fnabs[.]
                let src_single = self.is_fp_single(ps0(frb));
                let b = self.emit_read_fp(arena, ps0(frb));
                let t = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: t, op: FpUnaryOp::Abs, src: b, double: true });
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d, op: FpUnaryOp::Neg, src: t, double: true });
                self.emit_write_fp(arena, ps0(frd), d);
                self.set_fp_single(ps0(frd), src_single);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            12 => {
                // frsp[.] (duplicates ps0 -> ps1 when HID2.PSE is set, matching Gekko hardware)
                let b = self.emit_read_fp(arena, ps0(frb));
                let d = self.emit_round_f32(arena, b);
                self.emit_write_fp(arena, ps0(frd), d);
                self.emit_dup_ps0_if_pse(arena, pc, frd);
                self.mark_fp_single(ps0(frd));
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            14 | 15 => {
                // fctiw[.] (14) / fctiwz[.] (15)
                let b = self.emit_read_fp(arena, ps0(frb));
                let d = self.emit_fctiw(arena, b, xo_10 == 15);
                self.emit_write_fp(arena, ps0(frd), d);
                self.clear_fp_single(ps0(frd));
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            583 => {
                // mffs[.] frD
                let fpscr = self.emit_read_fpscr(arena);
                let zero = self.emit_const(arena, 0);
                let d = arena.alloc_vreg();
                arena.push_op(IrOp::FpFromGpr {
                    dst: d,
                    src_lo: fpscr,
                    src_hi: zero,
                    double: true,
                });
                self.emit_write_fp(arena, ps0(frd), d);
                self.clear_fp_single(ps0(frd));
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            711 => {
                // mtfsf[.] FM, frB (PowerPC Book I: FEX=bit 1 and VX=bit 2 are read-only)
                let fm = (insn >> 17) & 0xFF;
                let mut mask = 0u32;
                for i in 0..8u32 {
                    if ((fm >> (7 - i)) & 1) != 0 {
                        mask |= 0xFu32 << ((7 - i) * 4);
                    }
                }
                mask &= !0x6000_0000;
                if mask != 0 {
                    let b = self.emit_read_fp(arena, ps0(frb));
                    let lo = arena.alloc_vreg();
                    arena.push_op(IrOp::GprFromFp { dst_lo: lo, dst_hi: VReg::NONE, src: b, double: true });
                    let old = self.emit_read_fpscr(arena);
                    let kept = self.emit_alu_imm(arena, AluOp::And, old, (!mask) as i32, FlagMask::NONE);
                    let ins = self.emit_alu_imm(arena, AluOp::And, lo, mask as i32, FlagMask::NONE);
                    let nv = self.emit_alu(arena, AluOp::Or, kept, ins, FlagMask::NONE);
                    self.emit_write_fpscr(arena, nv);
                }
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            134 => {
                // mtfsfi[.] bf, U (PowerPC Book I: FEX=bit 1 and VX=bit 2 are read-only)
                let bf = (insn >> 23) & 7;
                let imm = (insn >> 12) & 0xF;
                let shift = (7 - bf) * 4;
                let mask = (0xFu32 << shift) & !0x6000_0000;
                if mask != 0 {
                    let old = self.emit_read_fpscr(arena);
                    let kept = self.emit_alu_imm(arena, AluOp::And, old, (!mask) as i32, FlagMask::NONE);
                    let nv = self.emit_alu_imm(
                        arena,
                        AluOp::Or,
                        kept,
                        ((imm << shift) & mask) as i32,
                        FlagMask::NONE,
                    );
                    self.emit_write_fpscr(arena, nv);
                }
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            70 | 38 => {
                // mtfsb0[.] (70) / mtfsb1[.] (38) — FEX (bit 1) and VX (bit 2) are read-only
                if frd != 1 && frd != 2 {
                    let bit = 1u32 << (31 - frd);
                    let old = self.emit_read_fpscr(arena);
                    let nv = if xo_10 == 70 {
                        self.emit_alu_imm(arena, AluOp::And, old, (!bit) as i32, FlagMask::NONE)
                    } else {
                        self.emit_alu_imm(arena, AluOp::Or, old, bit as i32, FlagMask::NONE)
                    };
                    self.emit_write_fpscr(arena, nv);
                }
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            64 => {
                // mcrfs bf, bfa
                let bf = ((insn >> 23) & 7) as u8;
                let bfa = (insn >> 18) & 7;
                let shift = (7 - bfa) * 4;
                let old = self.emit_read_fpscr(arena);
                let sh = self.emit_shift_imm(arena, ShiftKind::Lsr, old, shift as u8);
                let field = self.emit_alu_imm(arena, AluOp::And, sh, 0xF, FlagMask::NONE);
                self.emit_write_reg(arena, cr_reg(bf), field);
                let clr_mask = (0xFu32 << shift) & MCRFS_CLEAR_MASK;
                if clr_mask != 0 {
                    let nv = self.emit_alu_imm(
                        arena,
                        AluOp::And,
                        old,
                        (!clr_mask) as i32,
                        FlagMask::NONE,
                    );
                    self.emit_write_fpscr(arena, nv);
                }
                true
            }
            _ => {
                self.emit_interpret(arena, pc, insn);
                self.last_was_interpret = true;
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_op4(
        &mut self,
        arena: &mut IrArena,
        pc: u32,
        insn: u32,
        frd: u8,
        fra: u8,
        frb: u8,
        frc: u8,
        xo_5: u32,
        xo_10: u32,
        rc_bit: bool,
    ) -> bool {
        // Indexed quantized loads/stores: 6-bit XO (`bits 25..30`, bit 31 = 0).
        let xo_6 = (insn >> 1) & 0x3F;
        if !rc_bit && matches!(xo_6, 6 | 38 | 7 | 39) {
            let w = ((insn >> 10) & 1) as u8;
            let gqr_idx = ((insn >> 7) & 7) as u8;
            self.emit_psq_mem(
                arena,
                pc,
                frd,
                fra,
                PsqOffset::Reg(frb),
                w,
                gqr_idx,
                xo_6 == 7 || xo_6 == 39,
                xo_6 == 38 || xo_6 == 39,
            );
            return true;
        }

        // A-form Paired-Single ops (5-bit XO). Always read ALL source lanes BEFORE writing frD.
        let handled_a = match xo_5 {
            21 | 20 | 18 => {
                // ps_add, ps_sub, ps_div
                let a0 = self.emit_read_fp(arena, ps0(fra));
                let a1 = self.emit_read_fp(arena, ps1(fra));
                let b0 = self.emit_read_fp(arena, ps0(frb));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                let fop = match xo_5 {
                    21 => FpBinOp::Add,
                    20 => FpBinOp::Sub,
                    _ => FpBinOp::Div,
                };
                let t0 = arena.alloc_vreg();
                arena.push_op(IrOp::FpBin { dst: t0, op: fop, lhs: a0, rhs: b0, double: true });
                let t1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpBin { dst: t1, op: fop, lhs: a1, rhs: b1, double: true });
                let d0 = self.emit_round_f32(arena, t0);
                let d1 = self.emit_round_f32(arena, t1);
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.mark_fp_single(ps0(frd));
                self.mark_fp_single(ps1(frd));
                true
            }
            25 | 12 | 13 => {
                // ps_mul, ps_muls0, ps_muls1
                let a0 = self.emit_read_fp(arena, ps0(fra));
                let a1 = self.emit_read_fp(arena, ps1(fra));
                let (c0, c1) = match xo_5 {
                    25 => (
                        {
                            let r0 = self.emit_read_fp(arena, ps0(frc));
                            self.emit_force_25_bit(arena, r0, ps0(frc))
                        },
                        {
                            let r1 = self.emit_read_fp(arena, ps1(frc));
                            self.emit_force_25_bit(arena, r1, ps1(frc))
                        },
                    ),
                    12 => {
                        let r0 = self.emit_read_fp(arena, ps0(frc));
                        let c = self.emit_force_25_bit(arena, r0, ps0(frc));
                        (c, c)
                    }
                    _ => {
                        let r1 = self.emit_read_fp(arena, ps1(frc));
                        let c = self.emit_force_25_bit(arena, r1, ps1(frc));
                        (c, c)
                    }
                };
                let t0 = arena.alloc_vreg();
                arena.push_op(IrOp::FpBin {
                    dst: t0,
                    op: FpBinOp::Mul,
                    lhs: a0,
                    rhs: c0,
                    double: true,
                });
                let t1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpBin {
                    dst: t1,
                    op: FpBinOp::Mul,
                    lhs: a1,
                    rhs: c1,
                    double: true,
                });
                let d0 = self.emit_round_f32(arena, t0);
                let d1 = self.emit_round_f32(arena, t1);
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.mark_fp_single(ps0(frd));
                self.mark_fp_single(ps1(frd));
                true
            }
            28..=31 | 14 | 15 => {
                // ps_msub, ps_madd, ps_nmsub, ps_nmadd, ps_madds0, ps_madds1
                let a0 = self.emit_read_fp(arena, ps0(fra));
                let a1 = self.emit_read_fp(arena, ps1(fra));
                let b0 = self.emit_read_fp(arena, ps0(frb));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                let (c0, c1) = match xo_5 {
                    14 => {
                        let r0 = self.emit_read_fp(arena, ps0(frc));
                        let c = self.emit_force_25_bit(arena, r0, ps0(frc));
                        (c, c)
                    }
                    15 => {
                        let r1 = self.emit_read_fp(arena, ps1(frc));
                        let c = self.emit_force_25_bit(arena, r1, ps1(frc));
                        (c, c)
                    }
                    _ => (
                        {
                            let r0 = self.emit_read_fp(arena, ps0(frc));
                            self.emit_force_25_bit(arena, r0, ps0(frc))
                        },
                        {
                            let r1 = self.emit_read_fp(arena, ps1(frc));
                            self.emit_force_25_bit(arena, r1, ps1(frc))
                        },
                    ),
                };
                let kind = match xo_5 {
                    28 => PpcFmaKind::Msub,
                    30 => PpcFmaKind::Nmsub,
                    31 => PpcFmaKind::Nmadd,
                    _ => PpcFmaKind::Madd,
                };
                let d0 = self.emit_ppc_fma(arena, kind, true, a0, c0, b0);
                let d1 = self.emit_ppc_fma(arena, kind, true, a1, c1, b1);
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.mark_fp_single(ps0(frd));
                self.mark_fp_single(ps1(frd));
                true
            }
            10 => {
                // ps_sum0: ps0 = round_f32(frA.0 + frB.1), ps1 = round_f32(frC.1)
                let a0 = self.emit_read_fp(arena, ps0(fra));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                let c1 = self.emit_read_fp(arena, ps1(frc));
                let t0 = arena.alloc_vreg();
                arena.push_op(IrOp::FpBin {
                    dst: t0,
                    op: FpBinOp::Add,
                    lhs: a0,
                    rhs: b1,
                    double: true,
                });
                let d0 = self.emit_round_f32(arena, t0);
                let d1 = self.emit_round_f32(arena, c1);
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.mark_fp_single(ps0(frd));
                self.mark_fp_single(ps1(frd));
                true
            }
            11 => {
                // ps_sum1: ps0 = round_f32(frC.0), ps1 = round_f32(frA.0 + frB.1)
                let a0 = self.emit_read_fp(arena, ps0(fra));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                let c0 = self.emit_read_fp(arena, ps0(frc));
                let t1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpBin {
                    dst: t1,
                    op: FpBinOp::Add,
                    lhs: a0,
                    rhs: b1,
                    double: true,
                });
                let d0 = self.emit_round_f32(arena, c0);
                let d1 = self.emit_round_f32(arena, t1);
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.mark_fp_single(ps0(frd));
                self.mark_fp_single(ps1(frd));
                true
            }
            23 => {
                // ps_sel (no rounding)
                let s0 = self.is_fp_single(ps0(frc)) && self.is_fp_single(ps0(frb));
                let s1 = self.is_fp_single(ps1(frc)) && self.is_fp_single(ps1(frb));
                let a0 = self.emit_read_fp(arena, ps0(fra));
                let a1 = self.emit_read_fp(arena, ps1(fra));
                let b0 = self.emit_read_fp(arena, ps0(frb));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                let c0 = self.emit_read_fp(arena, ps0(frc));
                let c1 = self.emit_read_fp(arena, ps1(frc));
                let d0 = self.emit_fp_sel(arena, a0, c0, b0);
                let d1 = self.emit_fp_sel(arena, a1, c1, b1);
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.set_fp_single(ps0(frd), s0);
                self.set_fp_single(ps1(frd), s1);
                true
            }
            24 | 26 => {
                // ps_res (24) / ps_rsqrte (26)
                let z = self.emit_const(arena, 0);
                arena.push_op(IrOp::PpcHelper {
                    kind: if xo_5 == 24 {
                        PpcHelperKind::Fres
                    } else {
                        PpcHelperKind::Frsqrte
                    },
                    arg0: z,
                    arg1: z,
                    imm: ((frd as u32) << 6) | ((frb as u32) << 1) | 1,
                });
                self.last_cmp = None;
                self.last_cr0_res = None;
                self.mark_fp_single(ps0(frd));
                self.mark_fp_single(ps1(frd));
                true
            }
            _ => false,
        };
        if handled_a {
            if rc_bit {
                self.emit_update_cr1_from_fpscr(arena);
            }
            return true;
        }

        // X-form Paired-Single ops (10-bit XO).
        match xo_10 {
            0 | 32 => {
                // ps_cmpu0 / ps_cmpo0
                let bf = ((insn >> 23) & 7) as u8;
                let a0 = self.emit_read_fp(arena, ps0(fra));
                let b0 = self.emit_read_fp(arena, ps0(frb));
                self.emit_fp_cmp_cr(arena, bf, a0, b0);
                true
            }
            64 | 96 => {
                // ps_cmpu1 / ps_cmpo1
                let bf = ((insn >> 23) & 7) as u8;
                let a1 = self.emit_read_fp(arena, ps1(fra));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                self.emit_fp_cmp_cr(arena, bf, a1, b1);
                true
            }
            72 => {
                // ps_mr (no rounding)
                let s0 = self.is_fp_single(ps0(frb));
                let s1 = self.is_fp_single(ps1(frb));
                let b0 = self.emit_read_fp(arena, ps0(frb));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                self.emit_write_fp(arena, ps0(frd), b0);
                self.emit_write_fp(arena, ps1(frd), b1);
                self.set_fp_single(ps0(frd), s0);
                self.set_fp_single(ps1(frd), s1);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            264 => {
                // ps_abs (no rounding)
                let s0 = self.is_fp_single(ps0(frb));
                let s1 = self.is_fp_single(ps1(frb));
                let b0 = self.emit_read_fp(arena, ps0(frb));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                let d0 = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d0, op: FpUnaryOp::Abs, src: b0, double: true });
                let d1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d1, op: FpUnaryOp::Abs, src: b1, double: true });
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.set_fp_single(ps0(frd), s0);
                self.set_fp_single(ps1(frd), s1);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            136 => {
                // ps_nabs (no rounding)
                let s0 = self.is_fp_single(ps0(frb));
                let s1 = self.is_fp_single(ps1(frb));
                let b0 = self.emit_read_fp(arena, ps0(frb));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                let t0 = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: t0, op: FpUnaryOp::Abs, src: b0, double: true });
                let d0 = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d0, op: FpUnaryOp::Neg, src: t0, double: true });
                let t1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: t1, op: FpUnaryOp::Abs, src: b1, double: true });
                let d1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d1, op: FpUnaryOp::Neg, src: t1, double: true });
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.set_fp_single(ps0(frd), s0);
                self.set_fp_single(ps1(frd), s1);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            40 => {
                // ps_neg (no rounding)
                let s0 = self.is_fp_single(ps0(frb));
                let s1 = self.is_fp_single(ps1(frb));
                let b0 = self.emit_read_fp(arena, ps0(frb));
                let b1 = self.emit_read_fp(arena, ps1(frb));
                let d0 = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d0, op: FpUnaryOp::Neg, src: b0, double: true });
                let d1 = arena.alloc_vreg();
                arena.push_op(IrOp::FpUnary { dst: d1, op: FpUnaryOp::Neg, src: b1, double: true });
                self.emit_write_fp(arena, ps0(frd), d0);
                self.emit_write_fp(arena, ps1(frd), d1);
                self.set_fp_single(ps0(frd), s0);
                self.set_fp_single(ps1(frd), s1);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            528 | 560 | 592 | 624 => {
                // ps_merge00 / ps_merge01 / ps_merge10 / ps_merge11 (no rounding)
                let a_slot = if xo_10 == 528 || xo_10 == 560 { ps0(fra) } else { ps1(fra) };
                let b_slot = if xo_10 == 528 || xo_10 == 592 { ps0(frb) } else { ps1(frb) };
                let s0 = self.is_fp_single(a_slot);
                let s1 = self.is_fp_single(b_slot);
                let v0 = self.emit_read_fp(arena, a_slot);
                let v1 = self.emit_read_fp(arena, b_slot);
                self.emit_write_fp(arena, ps0(frd), v0);
                self.emit_write_fp(arena, ps1(frd), v1);
                self.set_fp_single(ps0(frd), s0);
                self.set_fp_single(ps1(frd), s1);
                if rc_bit {
                    self.emit_update_cr1_from_fpscr(arena);
                }
                true
            }
            _ => {
                self.emit_interpret(arena, pc, insn);
                self.last_was_interpret = true;
                false
            }
        }
    }
}

#[derive(Clone, Copy)]
enum PsqOffset {
    Disp(i32),
    Reg(u8),
}

#[derive(Clone, Copy)]
enum PpcFmaKind {
    Madd,
    Msub,
    Nmadd,
    Nmsub,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::verify_ir;
    use std::collections::BTreeSet;

    fn lift_words(base: u32, words: &[u32], labels: &[u32]) -> IrArena {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        let mut instructions = Vec::with_capacity(words.len());
        for (i, &w) in words.iter().enumerate() {
            bytes.extend_from_slice(&w.to_be_bytes());
            instructions.push((base + (i as u32) * 4, w));
        }
        let seg = Segment::new(base, bytes);
        let mut lbls = BTreeSet::new();
        lbls.insert(base);
        for &l in labels {
            lbls.insert(l);
        }
        let func = discover::Function {
            entry: base,
            instructions,
            labels: lbls,
            jump_tables: Vec::new(),
        };
        let mut arena = IrArena::new();
        let opts = CompileOptions {
            emit_budget_checks: true,
            emit_stale_checks: true,
            ..CompileOptions::default()
        };
        lift_function(base, &func, 0, &seg, &|a| a == 0x8000_1000, opts, &mut arena);
        if let Err(e) = verify_ir(&arena) {
            panic!("verify_ir failed: {e}");
        }
        arena
    }

    const fn xo31(op_d: u32, a: u32, b: u32, oe: u32, xo: u32, rc: u32) -> u32 {
        (31 << 26) | (op_d << 21) | (a << 16) | (b << 11) | (oe << 10) | (xo << 1) | rc
    }

    const fn op_d(op: u32, d: u32, a: u32, imm: u16) -> u32 {
        (op << 26) | (d << 21) | (a << 16) | (imm as u32)
    }

    const fn op_a(op: u32, d: u32, a: u32, b: u32, c: u32, xo: u32, rc: u32) -> u32 {
        (op << 26) | (d << 21) | (a << 16) | (b << 11) | (c << 6) | (xo << 1) | rc
    }

    const fn op_x(op: u32, d: u32, a: u32, b: u32, xo: u32, rc: u32) -> u32 {
        (op << 26) | (d << 21) | (a << 16) | (b << 11) | (xo << 1) | rc
    }

    #[test]
    fn ppc_mask_edges() {
        assert_eq!(ppc_mask(0, 31), 0xFFFF_FFFF);
        assert_eq!(ppc_mask(0, 0), 0x8000_0000);
        assert_eq!(ppc_mask(31, 31), 0x0000_0001);
        assert_eq!(ppc_mask(28, 3), 0xF000_000F);
        assert_eq!(ppc_mask(8, 15), 0x00FF_0000);
    }

    #[test]
    fn lifts_alu_shifts_rotates_and_cr() {
        let base = 0x8000_0100;
        let words = [
            op_d(14, 3, 0, 0x0005), // li r3, 5
            op_d(15, 4, 3, 0x0001), // addis r4, r3, 1
            op_d(12, 5, 4, 0xFFFF), // addic r5, r4, -1
            op_d(13, 6, 5, 0x0002), // addic. r6, r5, 2
            op_d(8, 7, 6, 0x0010),  // subfic r7, r6, 16
            op_d(7, 8, 7, 0x0003),  // mulli r8, r7, 3
            xo31(9, 3, 4, 1, 266, 1),  // addo. r9, r3, r4
            xo31(10, 3, 4, 1, 10, 1),  // addco.
            xo31(11, 3, 4, 1, 138, 1), // addeo.
            xo31(12, 3, 0, 1, 202, 1), // addzeo.
            xo31(13, 3, 0, 1, 234, 1), // addmeo.
            xo31(14, 3, 4, 1, 40, 1),  // subfo.
            xo31(15, 3, 4, 1, 8, 1),   // subfco.
            xo31(16, 3, 4, 1, 136, 1), // subfeo.
            xo31(17, 3, 0, 1, 200, 1), // subfzeo.
            xo31(18, 3, 0, 1, 232, 1), // subfmeo.
            xo31(19, 3, 0, 1, 104, 1), // nego.
            xo31(20, 3, 4, 1, 235, 1), // mullwo.
            op_x(31, 21, 3, 4, 75, 1), // mulhw.
            op_x(31, 22, 3, 4, 11, 1), // mulhwu.
            xo31(23, 3, 4, 1, 491, 1), // divwo.
            xo31(24, 3, 4, 1, 459, 1), // divwuo.
            0x6000_0000,               // ori 0,0,0 (nop)
            op_d(24, 3, 4, 0x00FF),    // ori
            op_d(25, 3, 4, 0x00FF),    // oris
            op_d(26, 3, 4, 0x00FF),    // xori
            op_d(27, 3, 4, 0x00FF),    // xoris
            op_d(28, 3, 4, 0x00FF),    // andi.
            op_d(29, 3, 4, 0x00FF),    // andis.
            op_x(31, 3, 4, 5, 28, 1),  // and.
            op_x(31, 3, 4, 5, 444, 1), // or.
            op_x(31, 3, 4, 5, 316, 1), // xor.
            op_x(31, 3, 4, 5, 476, 1), // nand.
            op_x(31, 3, 4, 5, 124, 1), // nor.
            op_x(31, 3, 4, 5, 284, 1), // eqv.
            op_x(31, 3, 4, 5, 60, 1),  // andc.
            op_x(31, 3, 4, 5, 412, 1), // orc.
            op_x(31, 3, 4, 0, 954, 1), // extsb.
            op_x(31, 3, 4, 0, 922, 1), // extsh.
            op_x(31, 3, 4, 0, 26, 1),  // cntlzw.
            op_x(31, 3, 4, 5, 24, 1),  // slw.
            op_x(31, 3, 4, 5, 536, 1), // srw.
            op_x(31, 3, 4, 5, 792, 1), // sraw.
            op_x(31, 3, 4, 5, 824, 1), // srawi.
            op_a(21, 3, 4, 2, 0, 14, 1), // rlwinm.
            op_a(23, 3, 4, 5, 4, 27, 1), // rlwnm.
            op_a(20, 3, 4, 8, 8, 23, 1), // rlwimi.
            op_d(11, 0, 3, 0x000A),      // cmpwi cr0, r3, 10
            op_d(10, 1, 3, 0x000A),      // cmplwi cr1, r3, 10
            op_x(31, 2 << 2, 3, 4, 0, 0),  // cmpw cr2, r3, r4
            op_x(31, 3 << 2, 3, 4, 32, 0), // cmplw cr3, r3, r4
            op_x(19, 1 << 2, 2 << 2, 0, 0, 0), // mcrf cr1, cr2
            op_x(19, 0, 1, 2, 257, 0),   // crand
            op_x(19, 3, 1, 2, 193, 0),   // crxor
            op_x(31, 25, 0, 0, 19, 0),   // mfcr r25
            (31 << 26) | (25 << 21) | (0xFF << 12) | (144 << 1), // mtcrf 0xFF, r25
            0x4E80_0020,                 // blr
        ];
        let arena = lift_words(base, &words, &[]);
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::MulWide { .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Div { signed: true, .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Clz { .. })));
    }

    #[test]
    fn lifts_memory_exclusive_and_dcbz() {
        let base = 0x8000_0200;
        let words = [
            op_d(32, 3, 1, 0x0004),     // lwz
            op_d(33, 4, 1, 0x0008),     // lwzu
            op_d(34, 5, 1, 0x000C),     // lbz
            op_d(40, 6, 1, 0x000E),     // lhz
            op_d(42, 7, 1, 0x0010),     // lha
            op_d(36, 3, 1, 0x0014),     // stw
            op_d(37, 4, 1, 0x0018),     // stwu
            op_d(38, 5, 1, 0x001C),     // stb
            op_d(44, 6, 1, 0x001E),     // sth
            op_x(31, 8, 1, 2, 534, 0),  // lwbrx
            op_x(31, 9, 1, 2, 790, 0),  // lhbrx
            op_x(31, 8, 1, 2, 662, 0),  // stwbrx
            op_x(31, 9, 1, 2, 918, 0),  // sthbrx
            op_d(46, 28, 1, 0x0020),    // lmw r28, 0x20(r1)
            op_d(47, 28, 1, 0x0040),    // stmw r28, 0x40(r1)
            op_x(31, 10, 1, 2, 20, 0),  // lwarx
            op_x(31, 10, 1, 2, 150, 1), // stwcx.
            op_x(31, 0, 1, 2, 1014, 0), // dcbz
            op_x(31, 0, 0, 0, 598, 0),  // sync
            op_x(19, 0, 0, 0, 150, 0),  // isync
            0x4E80_0020,                // blr
        ];
        let arena = lift_words(base, &words, &[]);
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::SetExclusive { .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::CheckAndClearExclusive { .. })));
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::PpcHelper { kind: PpcHelperKind::Dcbz, .. }
        )));
    }

    #[test]
    fn lifts_branches_spr_and_system() {
        let base = 0x8000_0300;
        let target = base + 20;
        let words = [
            0x7C08_02A6,                                     // mflr r0
            (31 << 26) | (8 << 16) | (467 << 1), // mtlr r0
            (31 << 26) | (3 << 21) | (9 << 16) | (467 << 1), // mtctr r3
            (31 << 26) | (4 << 21) | (16 << 16) | (28 << 11) | (467 << 1), // mtgqr 0, r4 (spr=912)
            (31 << 26) | (5 << 21) | (24 << 16) | (28 << 11) | (339 << 1), // mfh2 r5 (spr=920)
            op_d(11, 0, 3, 0),                               // cmpwi cr0, r3, 0 (target=base+20)
            (16 << 26) | (12 << 21) | (2 << 16) | 12,        // beq +12 (to base+36)
            (18 << 26) | (0x8000_1000u32.wrapping_sub(base + 28) & 0x03FF_FFFC) | 1, // bl 0x80001000
            (19 << 26) | (12 << 21) | (2 << 16) | (16 << 1) | 1, // beqlrl
            (19 << 26) | (20 << 21) | (528 << 1) | 1,            // bctrl (base+36)
            op_d(3, 4, 3, 0),                                    // tweqi r3, 0
            (17 << 26) | 2,                                      // sc
            0x4E80_0020,                                         // blr
        ];
        let arena = lift_words(base, &words, &[target, base + 36]);
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::BranchCond { cond: IrCond::Eq, .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::CallDirect { target_key: 0x8000_1000, .. })));
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::Svc { .. })));
        // Confirm `mflr` decoded SPR=8 -> REG_LR (GuestReg(33)).
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::ReadGuestGpr { reg: GuestReg(33), .. })));
        // Confirm `mtgqr 0` decoded SPR=912 -> GuestReg(44).
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::WriteGuestGpr { reg: GuestReg(44), .. })));
        // Confirm `mfh2` decoded SPR=920 -> GuestReg(52).
        assert!(arena.ops.iter().any(|op| matches!(op, IrOp::ReadGuestGpr { reg: GuestReg(52), .. })));
    }

    #[test]
    fn lifts_scalar_fp_and_fpscr() {
        let base = 0x8000_0400;
        let words = [
            op_d(48, 1, 3, 0),           // lfs f1, 0(r3)
            op_d(50, 2, 3, 4),           // lfd f2, 4(r3)
            op_d(52, 1, 3, 12),          // stfs f1, 12(r3)
            op_d(54, 2, 3, 16),          // stfd f2, 16(r3)
            op_x(31, 2, 3, 4, 983, 0),   // stfiwx f2, r3, r4
            op_a(59, 3, 1, 2, 0, 21, 1), // fadds.
            op_a(59, 4, 1, 2, 3, 29, 0), // fmadds
            op_a(59, 5, 1, 2, 3, 30, 0), // fnmsubs
            op_a(59, 6, 0, 1, 0, 24, 0), // fres
            op_a(63, 7, 1, 2, 0, 20, 0), // fsub
            op_a(63, 8, 1, 2, 3, 28, 0), // fmsub
            op_a(63, 9, 1, 2, 3, 31, 0), // fnmadd
            op_a(63, 10, 1, 2, 3, 23, 0), // fsel
            op_a(63, 11, 0, 2, 0, 26, 0), // frsqrte
            op_x(63, 12, 0, 2, 72, 0),   // fmr
            op_x(63, 13, 0, 2, 264, 0),  // fabs
            op_x(63, 14, 0, 2, 40, 0),   // fneg
            op_x(63, 15, 0, 2, 136, 0),  // fnabs
            op_x(63, 16, 0, 2, 12, 0),   // frsp
            op_x(63, 17, 0, 2, 14, 0),   // fctiw
            op_x(63, 18, 0, 2, 15, 0),   // fctiwz
            op_x(63, 0, 1, 2, 0, 0),     // fcmpu cr0, f1, f2
            op_x(63, 1 << 2, 1, 2, 32, 0), // fcmpo cr1, f1, f2
            op_x(63, 19, 0, 0, 583, 0),  // mffs f19
            (63 << 26) | (0xFF << 17) | (19 << 11) | (711 << 1), // mtfsf 0xFF, f19
            (63 << 26) | (2 << 23) | (0x3 << 12) | (134 << 1),   // mtfsfi 2, 3
            op_x(63, 31, 0, 0, 70, 0),   // mtfsb0 31
            op_x(63, 31, 0, 0, 38, 0),   // mtfsb1 31
            op_x(63, 2 << 2, 1 << 2, 0, 64, 0), // mcrfs cr2, cr1
            0x4E80_0020,                 // blr
        ];
        let arena = lift_words(base, &words, &[]);
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::PpcHelper { kind: PpcHelperKind::Fres, imm, .. } if (*imm & 1) == 0
        )));
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::PpcHelper { kind: PpcHelperKind::Frsqrte, imm, .. } if (*imm & 1) == 0
        )));
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::FpMla { op: FpMlaOp::Fms, .. }
        )));
    }

    #[test]
    fn lifts_paired_singles_and_psq_d_and_x() {
        let base = 0x8000_0500;
        let words = [
            // D-form psq_l / psq_lu / psq_st / psq_stu (w=1, i=2, d=-8)
            (56 << 26) | (1 << 21) | (3 << 16) | (1 << 15) | (2 << 12) | 0xFF8,
            (57 << 26) | (2 << 21) | (3 << 16) | 0x008,
            (60 << 26) | (1 << 21) | (3 << 16) | (1 << 15) | (2 << 12) | 0x010,
            (61 << 26) | (2 << 21) | (3 << 16) | (1 << 12) | 0x018,
            // X-form psq_lx / psq_lux / psq_stx / psq_stux (w=1, i=3, xo6=6,38,7,39)
            (4 << 26) | (3 << 21) | (3 << 16) | (4 << 11) | (1 << 10) | (3 << 7) | (6 << 1),
            (4 << 26) | (3 << 21) | (3 << 16) | (4 << 11) | (38 << 1),
            (4 << 26) | (3 << 21) | (3 << 16) | (4 << 11) | (1 << 10) | (3 << 7) | (7 << 1),
            (4 << 26) | (3 << 21) | (3 << 16) | (4 << 11) | (1 << 7) | (39 << 1),
            // Paired single arithmetic, aliasing f0,f0,f0, merges, compares, estimates
            op_a(4, 0, 0, 0, 0, 21, 0),  // ps_add
            op_a(4, 0, 0, 0, 0, 20, 0),  // ps_sub
            op_a(4, 0, 0, 0, 0, 25, 0),  // ps_mul
            op_a(4, 0, 0, 0, 0, 18, 0),  // ps_div
            op_a(4, 0, 0, 0, 0, 29, 0),  // ps_madd
            op_a(4, 0, 0, 0, 0, 28, 0),  // ps_msub
            op_a(4, 0, 0, 0, 0, 31, 0),  // ps_nmadd
            op_a(4, 0, 0, 0, 0, 30, 0),  // ps_nmsub
            op_a(4, 0, 0, 0, 0, 14, 0),  // ps_madds0
            op_a(4, 0, 0, 0, 0, 15, 0),  // ps_madds1
            op_a(4, 0, 0, 0, 0, 12, 0),  // ps_muls0
            op_a(4, 0, 0, 0, 0, 13, 0),  // ps_muls1
            op_a(4, 0, 0, 0, 0, 10, 0),  // ps_sum0
            op_a(4, 0, 0, 0, 0, 11, 0),  // ps_sum1
            op_a(4, 0, 0, 0, 0, 23, 0),  // ps_sel
            op_a(4, 1, 0, 2, 0, 24, 1),  // ps_res.
            op_a(4, 2, 0, 3, 0, 26, 0),  // ps_rsqrte
            op_x(4, 0, 0, 0, 72, 0),     // ps_mr
            op_x(4, 0, 0, 0, 264, 0),    // ps_abs
            op_x(4, 0, 0, 0, 136, 0),    // ps_nabs
            op_x(4, 0, 0, 0, 40, 0),     // ps_neg
            op_x(4, 0, 0, 0, 528, 0),    // ps_merge00
            op_x(4, 0, 0, 0, 560, 0),    // ps_merge01
            op_x(4, 0, 0, 0, 592, 0),    // ps_merge10
            op_x(4, 0, 0, 0, 624, 0),    // ps_merge11
            op_x(4, 0, 1, 2, 0, 0),      // ps_cmpu0
            op_x(4, 1 << 2, 1, 2, 32, 0), // ps_cmpo0
            op_x(4, 2 << 2, 1, 2, 64, 0), // ps_cmpu1
            op_x(4, 3 << 2, 1, 2, 96, 0), // ps_cmpo1
            0x4E80_0020,                 // blr
        ];
        let arena = lift_words(base, &words, &[]);
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::PpcHelper { kind: PpcHelperKind::PsqLoad, imm, .. } if *imm == ((1 << 1) | 1)
        )));
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::PpcHelper { kind: PpcHelperKind::PsqStore, imm, .. } if *imm == ((3 << 1) | 1)
        )));
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::PpcHelper { kind: PpcHelperKind::Fres, imm, .. } if (*imm & 1) == 1
        )));
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::PpcHelper { kind: PpcHelperKind::Frsqrte, imm, .. } if (*imm & 1) == 1
        )));
    }

    #[test]
    fn lifts_wave4_soundness_and_opt_paths() {
        let base = 0x8000_0600u32;
        let words = [
            // 0x00: addic. r3, r3, -1; bne base (fuses CR0 via last_cr0_res -> BranchCond::Ne)
            op_d(13, 3, 3, 0xFFFF),
            (16 << 26) | (4 << 21) | (2 << 16) | 0xFFFC,
            // 0x08: bdnz base + 0x08 (pure CTR-dec -> Sub + Write CTR + BranchCond::Ne)
            (16 << 26) | (16 << 21),
            // 0x0C: bdz base + 0x08 (pure CTR-dec -> Sub + Write CTR + BranchCond::Eq)
            (16 << 26) | (18 << 21) | 0xFFFC,
            // 0x10: divwo. r5, r3, r4 (branchless Gekko /0 fixup)
            xo31(5, 3, 4, 1, 491, 1),
            // 0x14: frsp f1, f2 (single RoundF32 op)
            op_x(63, 1, 0, 2, 12, 0),
            // 0x18: mtfsb1. 1 (FEX read-only -> no WriteGuestFpscr, CR1 still updated)
            op_x(63, 1, 0, 0, 38, 1),
            // 0x1C: mtfsb0. 2 (VX read-only -> no WriteGuestFpscr, CR1 still updated)
            op_x(63, 2, 0, 0, 70, 1),
            // 0x20: mtfsfi. 0, 0xF (masks FEX/VX -> only 0x9000_0000 writable)
            (63 << 26) | (0xF << 12) | (134 << 1) | 1,
            // 0x24: mtfsf 0x80, f1 (masks FEX/VX -> only 0x9000_0000 writable)
            (63 << 26) | (0x80 << 17) | (1 << 11) | (711 << 1),
            0x4E80_0020,
        ];
        let arena = lift_words(base, &words, &[base, base + 0x08]);
        assert!(arena
            .ops
            .iter()
            .any(|op| matches!(op, IrOp::BranchCond { cond: IrCond::Ne, .. })));
        assert!(arena
            .ops
            .iter()
            .any(|op| matches!(op, IrOp::BranchCond { cond: IrCond::Eq, .. })));
        // Only `frsp`'s `HID2.PSE` duplication guard emits a single `BranchZero`;
        // `addic./bne`, `bdnz`, and `bdz` all lower directly to `BranchCond`.
        assert_eq!(
            arena
                .ops
                .iter()
                .filter(|op| matches!(op, IrOp::BranchZero { .. }))
                .count(),
            1
        );
        assert!(arena
            .ops
            .iter()
            .any(|op| matches!(op, IrOp::FpCvt { kind: FpCvtKind::RoundF32, .. })));
        assert!(!arena.ops.iter().any(|op| matches!(
            op,
            IrOp::FpCvt { kind: FpCvtKind::F64ToF32 | FpCvtKind::F32ToF64, .. }
        )));
        // `mtfsfi. 0, 0xF` must mask imm against `!0x6000_0000` -> `0x9000_0000`.
        assert!(arena.ops.iter().any(|op| matches!(
            op,
            IrOp::AluImm { op: AluOp::Or, imm, .. } if *imm == (0x9000_0000u32 as i32)
        )));
        // Only mtfsfi. and mtfsf should emit WriteGuestFpscr (mtfsb1 1 and mtfsb0 2 are no-ops).
        let fpscr_writes = arena
            .ops
            .iter()
            .filter(|op| matches!(op, IrOp::WriteGuestFpscr { .. }))
            .count();
        assert_eq!(fpscr_writes, 2);
        // `divwo.` emits `Asr` by 31 for the Gekko negative-dividend / 0 quotient.
        assert!(arena
            .ops
            .iter()
            .any(|op| matches!(op, IrOp::ShiftImm { kind: ShiftKind::Asr, amount: 31, .. })));
    }
}
