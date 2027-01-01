//! Zero-churn multi-pass optimizer over flat [`IrFunction`] basic blocks.
//!
//! Passes:
//! 1. Forward per-block copy propagation, guest-GPR value numbering/forwarding, constant
//!    propagation/folding, algebraic identities, `Alu` -> `AluImm` canonicalization, and
//!    `PageTable`-only displacement folding.
//! 2. Inter-block backward flag liveness, dead-flag elimination, cascading DCE, and dead
//!    `WriteGuestGpr` elimination (preserving writes across `PageTable` memory ops).
//! 3. `LoadFusedAlu` peephole (exclusively for `MemoryMode::Fastmem { mask: None }`), reusing
//!    use counts from pass 2 so dead `WriteGuestGpr` elimination can unlock fusion.
//! 4. `PageTable` single-page `page_group` coalescing (separating reads from writes).

use crate::ir::{
    AluOp, FlagMask, FusedAluOp, GuestReg, IrFunction, IrOp, IrWidth, PageGroupInfo, ShiftKind,
    VReg, MAX_GUEST_REGS, NO_PAGE_GROUP,
};
use crate::runtime::{CompileOptions, MemoryMode};

const MAX_FLAG_LIVENESS_ITERS: usize = 16;
const MAX_PAGE_GROUP_SPAN: i64 = 4096;

/// Reusable scratch buffers for [`optimize_function`] using generation counters to avoid
/// per-block O(VReg) memsets.
#[derive(Debug)]
pub struct IrOptScratch {
    const_val: Vec<u64>,
    const_width: Vec<IrWidth>,
    const_gen: Vec<u32>,
    vreg_width: Vec<IrWidth>,
    vreg_width_gen: Vec<u32>,
    vreg_gpr_gen: Vec<u32>,
    alias: Vec<VReg>,
    alias_gen: Vec<u32>,
    use_count: Vec<u32>,
    use_gen: Vec<u32>,
    addr_base: Vec<VReg>,
    addr_disp: Vec<i32>,
    addr_gen: Vec<u32>,
    guest_val: [VReg; MAX_GUEST_REGS],
    guest_val_gen: [u32; MAX_GUEST_REGS],
    guest_epoch: u32,
    use_epoch: u32,
    any_alias: bool,
    gen: u32,
    scratch_ops: Vec<IrOp>,
    live_in_flags: Vec<FlagMask>,
    live_out_flags: Vec<FlagMask>,
    block_gen: Vec<FlagMask>,
    block_kill: Vec<FlagMask>,
    block_succ0: Vec<u32>,
    block_succ1: Vec<u32>,
    run_indices: Vec<usize>,
}

impl Default for IrOptScratch {
    fn default() -> Self {
        Self {
            const_val: Vec::new(),
            const_width: Vec::new(),
            const_gen: Vec::new(),
            vreg_width: Vec::new(),
            vreg_width_gen: Vec::new(),
            vreg_gpr_gen: Vec::new(),
            alias: Vec::new(),
            alias_gen: Vec::new(),
            use_count: Vec::new(),
            use_gen: Vec::new(),
            addr_base: Vec::new(),
            addr_disp: Vec::new(),
            addr_gen: Vec::new(),
            guest_val: [VReg::NONE; MAX_GUEST_REGS],
            guest_val_gen: [0; MAX_GUEST_REGS],
            guest_epoch: 0,
            use_epoch: 0,
            any_alias: false,
            gen: 0,
            scratch_ops: Vec::new(),
            live_in_flags: Vec::new(),
            live_out_flags: Vec::new(),
            block_gen: Vec::new(),
            block_kill: Vec::new(),
            block_succ0: Vec::new(),
            block_succ1: Vec::new(),
            run_indices: Vec::new(),
        }
    }
}

impl IrOptScratch {
    #[inline]
    pub(crate) fn live_in_flags(&self) -> &[FlagMask] {
        &self.live_in_flags
    }

    pub fn new() -> Self {
        Self {
            gen: 1,
            guest_epoch: 1,
            use_epoch: 1,
            ..Self::default()
        }
    }

    fn ensure_vregs(&mut self, count: usize) {
        if self.const_gen.len() < count {
            self.const_val.resize(count, 0);
            self.const_width.resize(count, IrWidth::W32);
            self.const_gen.resize(count, 0);
            self.vreg_width.resize(count, IrWidth::W32);
            self.vreg_width_gen.resize(count, 0);
            self.vreg_gpr_gen.resize(count, 0);
            self.alias.resize(count, VReg::NONE);
            self.alias_gen.resize(count, 0);
            self.use_count.resize(count, 0);
            self.use_gen.resize(count, 0);
            self.addr_base.resize(count, VReg::NONE);
            self.addr_disp.resize(count, 0);
            self.addr_gen.resize(count, 0);
        }
    }

    fn next_gen(&mut self) -> u32 {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.const_gen.fill(0);
            self.vreg_width_gen.fill(0);
            self.vreg_gpr_gen.fill(0);
            self.alias_gen.fill(0);
            self.addr_gen.fill(0);
            self.gen = 1;
        }
        self.gen
    }

    #[inline(always)]
    fn next_use_epoch(&mut self) -> u32 {
        self.use_epoch = self.use_epoch.wrapping_add(1);
        if self.use_epoch == 0 {
            self.use_gen.fill(0);
            self.use_epoch = 1;
        }
        self.use_epoch
    }

    #[inline(always)]
    fn inc_use(&mut self, v: VReg, use_gen: u32) {
        if v.is_some() {
            let idx = v.index();
            if self.use_gen[idx] != use_gen {
                self.use_gen[idx] = use_gen;
                self.use_count[idx] = 1;
            } else {
                self.use_count[idx] = self.use_count[idx].saturating_add(1);
            }
        }
    }

    #[inline(always)]
    fn next_guest_epoch(&mut self) -> u32 {
        self.guest_epoch = self.guest_epoch.wrapping_add(1);
        if self.guest_epoch == 0 {
            self.guest_val_gen.fill(0);
            self.guest_epoch = 1;
        }
        self.guest_epoch
    }

    #[inline(always)]
    fn get_guest_val(&self, reg: GuestReg, epoch: u32) -> Option<VReg> {
        let idx = reg.index();
        if idx < MAX_GUEST_REGS && self.guest_val_gen[idx] == epoch {
            let v = self.guest_val[idx];
            v.is_some().then_some(v)
        } else {
            None
        }
    }

    #[inline(always)]
    fn set_guest_val(&mut self, reg: GuestReg, v: VReg, epoch: u32) {
        let idx = reg.index();
        if idx < MAX_GUEST_REGS && v.is_some() {
            self.guest_val[idx] = v;
            self.guest_val_gen[idx] = epoch;
        }
    }

    #[inline(always)]
    fn clear_guest_val(&mut self, reg: GuestReg) {
        let idx = reg.index();
        if idx < MAX_GUEST_REGS {
            self.guest_val_gen[idx] = 0;
        }
    }

    #[inline(always)]
    fn is_guest_gpr(&self, v: VReg, g: u32) -> bool {
        v.is_some() && self.vreg_gpr_gen[v.index()] == g
    }

    #[inline(always)]
    fn set_guest_gpr(&mut self, v: VReg, g: u32) {
        if v.is_some() {
            self.vreg_gpr_gen[v.index()] = g;
        }
    }

    #[inline(always)]
    fn get_const(&self, v: VReg, g: u32) -> Option<(u64, IrWidth)> {
        if v.is_some() && self.const_gen[v.index()] == g {
            Some((self.const_val[v.index()], self.const_width[v.index()]))
        } else {
            None
        }
    }

    #[inline(always)]
    fn set_const(&mut self, v: VReg, val: u64, width: IrWidth, g: u32) {
        if v.is_some() {
            let idx = v.index();
            self.const_val[idx] = val & width.mask();
            self.const_width[idx] = width;
            self.const_gen[idx] = g;
            self.vreg_width[idx] = width;
            self.vreg_width_gen[idx] = g;
        }
    }

    #[inline(always)]
    fn get_width(&self, v: VReg, g: u32) -> Option<IrWidth> {
        if v.is_some() && self.vreg_width_gen[v.index()] == g {
            Some(self.vreg_width[v.index()])
        } else {
            None
        }
    }

    #[inline(always)]
    fn set_width(&mut self, v: VReg, width: IrWidth, g: u32) {
        if v.is_some() {
            let idx = v.index();
            self.vreg_width[idx] = width;
            self.vreg_width_gen[idx] = g;
        }
    }

    #[inline(always)]
    fn resolve_alias(&self, mut v: VReg, g: u32) -> VReg {
        while v.is_some() && self.alias_gen[v.index()] == g {
            let next = self.alias[v.index()];
            if next == v || next.is_none() {
                break;
            }
            v = next;
        }
        v
    }

    #[inline(always)]
    fn set_alias(&mut self, dst: VReg, src: VReg, g: u32) {
        if dst.is_some() && src.is_some() && dst != src {
            let idx = dst.index();
            self.alias[idx] = src;
            self.alias_gen[idx] = g;
            self.any_alias = true;
        }
    }

    #[inline(always)]
    fn get_addr(&self, v: VReg, g: u32) -> Option<(VReg, i32)> {
        if v.is_some() && self.addr_gen[v.index()] == g {
            Some((self.addr_base[v.index()], self.addr_disp[v.index()]))
        } else {
            None
        }
    }

    #[inline(always)]
    fn set_addr(&mut self, v: VReg, base: VReg, disp: i32, g: u32) {
        if v.is_some() && base.is_some() {
            let idx = v.index();
            self.addr_base[idx] = base;
            self.addr_disp[idx] = disp;
            self.addr_gen[idx] = g;
        }
    }

    #[allow(dead_code)]
    fn count_uses(&mut self, func: &IrFunction) -> u32 {
        let g = self.next_use_epoch();
        for b in &func.blocks {
            let start = b.op_start as usize;
            let end = start + b.op_len as usize;
            for op in &func.ops[start..end] {
                if matches!(op, IrOp::Nop) {
                    continue;
                }
                for v in op.use_vregs() {
                    self.inc_use(v, g);
                }
            }
        }
        g
    }

    #[inline(always)]
    fn get_uses(&self, v: VReg, g: u32) -> u32 {
        if v.is_some() && self.use_gen[v.index()] == g {
            self.use_count[v.index()]
        } else {
            0
        }
    }

    #[inline(always)]
    fn dec_use(&mut self, v: VReg, g: u32) {
        if v.is_some() && self.use_gen[v.index()] == g {
            self.use_count[v.index()] = self.use_count[v.index()].saturating_sub(1);
        }
    }
}

/// Runs all IR optimization passes soundly for `options`.
pub fn optimize_function(
    func: &mut IrFunction,
    options: CompileOptions,
    scratch: &mut IrOptScratch,
) {
    if func.blocks.is_empty() || func.ops.is_empty() {
        return;
    }
    scratch.ensure_vregs(func.next_vreg as usize);

    let (mut has_nops, use_gen) = pass1_forward_local(func, options.memory_mode, scratch);
    let p3_nops = pass3_liveness_and_dce(func, options, use_gen, scratch);
    has_nops |= p3_nops;
    has_nops |= pass2_fuse_load_alu(func, options.memory_mode, use_gen, scratch);
    if has_nops {
        compact_nops(func, scratch);
    }
    pass4_page_groups(func, options.memory_mode, scratch);
}

#[inline]
fn eval_alu_bin(op: AluOp, a: u64, b: u64, width: IrWidth) -> Option<u64> {
    let m = width.mask();
    let res = match op {
        AluOp::Add => a.wrapping_add(b),
        AluOp::Sub => a.wrapping_sub(b),
        AluOp::Rsb => b.wrapping_sub(a),
        AluOp::And => a & b,
        AluOp::Or => a | b,
        AluOp::Xor => a ^ b,
        AluOp::Bic => a & !b,
        AluOp::Mul => a.wrapping_mul(b),
        _ => return None,
    };
    Some(res & m)
}

#[inline]
fn eval_shift(kind: ShiftKind, a: u64, amount: u32, width: IrWidth) -> u64 {
    let bits = width.bits();
    let m = width.mask();
    let a = a & m;
    match kind {
        ShiftKind::Lsl => {
            if amount >= bits {
                0
            } else {
                (a << amount) & m
            }
        }
        ShiftKind::Lsr => {
            if amount >= bits {
                0
            } else {
                a >> amount
            }
        }
        ShiftKind::Asr => {
            let shift = 64 - bits;
            let signed = ((a << shift) as i64) >> shift;
            let amt = amount.min(bits - 1);
            ((signed >> amt) as u64) & m
        }
        ShiftKind::Ror => {
            let amt = amount % bits;
            if amt == 0 {
                a
            } else {
                ((a >> amt) | (a << (bits - amt))) & m
            }
        }
    }
}

#[inline]
fn fits_imm32_for_width(val: u64, width: IrWidth) -> Option<i32> {
    match width {
        IrWidth::W8 => Some(val as u8 as i8 as i32),
        IrWidth::W16 => Some(val as u16 as i16 as i32),
        IrWidth::W32 => Some(val as u32 as i32),
        IrWidth::W64 => {
            let s = val as i64;
            if s >= i32::MIN as i64 && s <= i32::MAX as i64 {
                Some(s as i32)
            } else {
                None
            }
        }
    }
}

#[inline]
fn imm32_for_width(imm: i32, width: IrWidth) -> u64 {
    (imm as i64 as u64) & width.mask()
}

fn pass1_forward_local(
    func: &mut IrFunction,
    memory_mode: MemoryMode,
    scratch: &mut IrOptScratch,
) -> (bool, u32) {
    let fold_disp = memory_mode == MemoryMode::PageTable;
    let use_gen = scratch.next_use_epoch();
    let mut has_nops = false;

    for b_idx in 0..func.blocks.len() {
        let g = scratch.next_gen();
        let mut ge = scratch.next_guest_epoch();
        scratch.any_alias = false;
        let start = func.blocks[b_idx].op_start as usize;
        let end = start + func.blocks[b_idx].op_len as usize;

        for idx in start..end {
            let mut op = func.ops[idx];
            if matches!(op, IrOp::Nop) {
                has_nops = true;
                continue;
            }

            // Rewrite source operands through copy aliases first.
            if scratch.any_alias {
                op.map_uses(|v| scratch.resolve_alias(v, g));
            }

            match op {
                IrOp::ReadGuestGpr { dst, reg } => {
                    if reg.is_valid() {
                        if let Some(prev) = scratch.get_guest_val(reg, ge) {
                            if prev != dst {
                                scratch.set_alias(dst, prev, g);
                                op = IrOp::Nop;
                                has_nops = true;
                            } else {
                                scratch.set_guest_gpr(dst, g);
                            }
                        } else {
                            scratch.set_guest_val(reg, dst, ge);
                            scratch.set_guest_gpr(dst, g);
                        }
                    }
                }
                IrOp::WriteGuestGpr { reg, src } => {
                    if reg.is_valid() {
                        if src.is_some()
                            && (scratch.get_width(src, g) == Some(IrWidth::W32)
                                || scratch.is_guest_gpr(src, g))
                        {
                            scratch.set_guest_val(reg, src, ge);
                        } else {
                            scratch.clear_guest_val(reg);
                        }
                    }
                }
                IrOp::CallDirect { .. }
                | IrOp::CallIndirect { .. }
                | IrOp::TailJumpDirect { .. }
                | IrOp::JumpIndirect { .. }
                | IrOp::ResetJumpIndirect { .. }
                | IrOp::Yield { .. }
                | IrOp::Return { .. }
                | IrOp::Svc { .. }
                | IrOp::Interpret { .. }
                | IrOp::ArmMediaParallel { .. }
                | IrOp::ArmVfpVectorGuard { .. }
                | IrOp::ArmVfpToInt { .. }
                | IrOp::PpcHelper { .. }
                | IrOp::BudgetCheck { .. }
                | IrOp::StaleCheck { .. } => {
                    ge = scratch.next_guest_epoch();
                }
                IrOp::Const { dst, val, width } => {
                    let masked = val & width.mask();
                    op = IrOp::Const { dst, val: masked, width };
                    scratch.set_const(dst, masked, width, g);
                }
                IrOp::Copy { dst, src, width } => {
                    if let Some((val, _)) = scratch.get_const(src, g) {
                        let masked = val & width.mask();
                        op = IrOp::Const { dst, val: masked, width };
                        scratch.set_const(dst, masked, width, g);
                    } else if scratch.get_width(src, g) == Some(width) {
                        scratch.set_alias(dst, src, g);
                        scratch.set_width(dst, width, g);
                        if fold_disp && width == IrWidth::W32 {
                            if let Some((base, disp)) = scratch.get_addr(src, g) {
                                scratch.set_addr(dst, base, disp, g);
                            }
                        }
                    } else {
                        scratch.set_width(dst, width, g);
                    }
                }
                IrOp::AluImm { dst, op: aop, lhs, imm, width, set_flags } => {
                    let imm_val = imm32_for_width(imm, width);
                    if set_flags.is_empty() && !aop.is_compare() {
                        if let Some((a, _)) = scratch.get_const(lhs, g) {
                            if let Some(res) = eval_alu_bin(aop, a, imm_val, width) {
                                op = IrOp::Const { dst, val: res, width };
                                scratch.set_const(dst, res, width, g);
                            } else {
                                scratch.set_width(dst, width, g);
                            }
                        } else if (matches!(aop, AluOp::Add | AluOp::Sub | AluOp::Or | AluOp::Xor | AluOp::Bic)
                            && imm_val == 0)
                            || (aop == AluOp::And && imm_val == width.mask())
                            || (aop == AluOp::Mul && imm_val == 1)
                        {
                            if scratch.get_width(lhs, g) == Some(width) {
                                op = IrOp::Copy { dst, src: lhs, width };
                                scratch.set_alias(dst, lhs, g);
                                scratch.set_width(dst, width, g);
                                if fold_disp && width == IrWidth::W32 {
                                    if let Some((base, disp)) = scratch.get_addr(lhs, g) {
                                        scratch.set_addr(dst, base, disp, g);
                                    }
                                }
                            } else {
                                op = IrOp::Copy { dst, src: lhs, width };
                                scratch.set_width(dst, width, g);
                            }
                        } else if (aop == AluOp::And || aop == AluOp::Mul) && imm_val == 0 {
                            op = IrOp::Const { dst, val: 0, width };
                            scratch.set_const(dst, 0, width, g);
                        } else {
                            if fold_disp && width == IrWidth::W32 {
                                let (base, base_disp) =
                                    scratch.get_addr(lhs, g).unwrap_or((lhs, 0));
                                let new_disp = match aop {
                                    AluOp::Add => base_disp.checked_add(imm),
                                    AluOp::Sub => base_disp.checked_sub(imm),
                                    _ => None,
                                };
                                if let Some(d) = new_disp {
                                    scratch.set_addr(dst, base, d, g);
                                }
                            }
                            scratch.set_width(dst, width, g);
                        }
                    } else if !aop.is_compare() {
                        scratch.set_width(dst, width, g);
                    }
                }
                IrOp::Alu { dst, op: aop, lhs, rhs, width, set_flags } => {
                    let lc = scratch.get_const(lhs, g).map(|(v, _)| v & width.mask());
                    let rc = scratch.get_const(rhs, g).map(|(v, _)| v & width.mask());
                    if set_flags.is_empty() && !aop.is_compare() {
                        if aop.is_unary() {
                            if let Some(a) = lc {
                                let res = match aop {
                                    AluOp::Not => !a & width.mask(),
                                    AluOp::Neg => 0u64.wrapping_sub(a) & width.mask(),
                                    _ => unreachable!(),
                                };
                                op = IrOp::Const { dst, val: res, width };
                                scratch.set_const(dst, res, width, g);
                            } else {
                                scratch.set_width(dst, width, g);
                            }
                        } else if let (Some(a), Some(b)) = (lc, rc) {
                            if let Some(res) = eval_alu_bin(aop, a, b, width) {
                                op = IrOp::Const { dst, val: res, width };
                                scratch.set_const(dst, res, width, g);
                            } else {
                                scratch.set_width(dst, width, g);
                            }
                        } else if lhs == rhs && matches!(aop, AluOp::Sub | AluOp::Rsb | AluOp::Xor | AluOp::Bic) {
                            op = IrOp::Const { dst, val: 0, width };
                            scratch.set_const(dst, 0, width, g);
                        } else if lhs == rhs && matches!(aop, AluOp::And | AluOp::Or) {
                            op = IrOp::Copy { dst, src: lhs, width };
                            if scratch.get_width(lhs, g) == Some(width) {
                                scratch.set_alias(dst, lhs, g);
                            }
                            scratch.set_width(dst, width, g);
                        } else if let Some(b) = rc {
                            if (matches!(aop, AluOp::Add | AluOp::Sub | AluOp::Or | AluOp::Xor | AluOp::Bic) && b == 0)
                                || (aop == AluOp::And && b == width.mask())
                                || (aop == AluOp::Mul && b == 1)
                            {
                                op = IrOp::Copy { dst, src: lhs, width };
                                if scratch.get_width(lhs, g) == Some(width) {
                                    scratch.set_alias(dst, lhs, g);
                                }
                                scratch.set_width(dst, width, g);
                                if fold_disp && width == IrWidth::W32 {
                                    if let Some((base, disp)) = scratch.get_addr(lhs, g) {
                                        scratch.set_addr(dst, base, disp, g);
                                    }
                                }
                            } else if (aop == AluOp::And || aop == AluOp::Mul) && b == 0 {
                                op = IrOp::Const { dst, val: 0, width };
                                scratch.set_const(dst, 0, width, g);
                            } else if matches!(
                                aop,
                                AluOp::Add | AluOp::Sub | AluOp::Rsb | AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Bic
                            ) {
                                if let Some(imm) = fits_imm32_for_width(b, width) {
                                    op = IrOp::AluImm { dst, op: aop, lhs, imm, width, set_flags };
                                    if fold_disp && width == IrWidth::W32 {
                                        let (base, base_disp) =
                                            scratch.get_addr(lhs, g).unwrap_or((lhs, 0));
                                        let new_disp = match aop {
                                            AluOp::Add => base_disp.checked_add(imm),
                                            AluOp::Sub => base_disp.checked_sub(imm),
                                            _ => None,
                                        };
                                        if let Some(d) = new_disp {
                                            scratch.set_addr(dst, base, d, g);
                                        }
                                    }
                                }
                                scratch.set_width(dst, width, g);
                            } else {
                                scratch.set_width(dst, width, g);
                            }
                        } else if let Some(a) = lc {
                            if (matches!(aop, AluOp::Add | AluOp::Or | AluOp::Xor) && a == 0)
                                || (aop == AluOp::And && a == width.mask())
                                || (aop == AluOp::Mul && a == 1)
                            {
                                op = IrOp::Copy { dst, src: rhs, width };
                                if scratch.get_width(rhs, g) == Some(width) {
                                    scratch.set_alias(dst, rhs, g);
                                }
                                scratch.set_width(dst, width, g);
                            } else if (aop == AluOp::And || aop == AluOp::Mul) && a == 0 {
                                op = IrOp::Const { dst, val: 0, width };
                                scratch.set_const(dst, 0, width, g);
                            } else if matches!(aop, AluOp::Add | AluOp::And | AluOp::Or | AluOp::Xor) {
                                if let Some(imm) = fits_imm32_for_width(a, width) {
                                    op = IrOp::AluImm { dst, op: aop, lhs: rhs, imm, width, set_flags };
                                    if fold_disp && width == IrWidth::W32 && aop == AluOp::Add {
                                        let (base, base_disp) =
                                            scratch.get_addr(rhs, g).unwrap_or((rhs, 0));
                                        if let Some(d) = base_disp.checked_add(imm) {
                                            scratch.set_addr(dst, base, d, g);
                                        }
                                    }
                                }
                                scratch.set_width(dst, width, g);
                            } else if aop == AluOp::Sub {
                                if let Some(imm) = fits_imm32_for_width(a, width) {
                                    op = IrOp::AluImm {
                                        dst,
                                        op: AluOp::Rsb,
                                        lhs: rhs,
                                        imm,
                                        width,
                                        set_flags,
                                    };
                                }
                                scratch.set_width(dst, width, g);
                            } else {
                                scratch.set_width(dst, width, g);
                            }
                        } else {
                            scratch.set_width(dst, width, g);
                        }
                    } else if matches!(
                        aop,
                        AluOp::Add
                            | AluOp::Sub
                            | AluOp::Rsb
                            | AluOp::And
                            | AluOp::Or
                            | AluOp::Xor
                            | AluOp::Bic
                            | AluOp::Cmp
                            | AluOp::Cmn
                            | AluOp::Test
                            | AluOp::Teq
                    ) {
                        if let Some(b) = rc {
                            if let Some(imm) = fits_imm32_for_width(b, width) {
                                op = IrOp::AluImm { dst, op: aop, lhs, imm, width, set_flags };
                            }
                        } else if let Some(a) = lc {
                            if matches!(
                                aop,
                                AluOp::Add | AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Cmn | AluOp::Test | AluOp::Teq
                            ) {
                                if let Some(imm) = fits_imm32_for_width(a, width) {
                                    op = IrOp::AluImm {
                                        dst,
                                        op: aop,
                                        lhs: rhs,
                                        imm,
                                        width,
                                        set_flags,
                                    };
                                }
                            } else if aop == AluOp::Sub {
                                if let Some(imm) = fits_imm32_for_width(a, width) {
                                    op = IrOp::AluImm {
                                        dst,
                                        op: AluOp::Rsb,
                                        lhs: rhs,
                                        imm,
                                        width,
                                        set_flags,
                                    };
                                }
                            }
                        }
                        if !aop.is_compare() {
                            scratch.set_width(dst, width, g);
                        }
                    } else if !aop.is_compare() {
                        scratch.set_width(dst, width, g);
                    }
                }
                IrOp::ShiftImm { dst, kind, src, amount, width, set_flags } => {
                    if set_flags.is_empty() {
                        if let Some((a, _)) = scratch.get_const(src, g) {
                            let res = eval_shift(kind, a, amount as u32, width);
                            op = IrOp::Const { dst, val: res, width };
                            scratch.set_const(dst, res, width, g);
                        } else if amount == 0 {
                            op = IrOp::Copy { dst, src, width };
                            if scratch.get_width(src, g) == Some(width) {
                                scratch.set_alias(dst, src, g);
                            }
                            scratch.set_width(dst, width, g);
                        } else {
                            scratch.set_width(dst, width, g);
                        }
                    } else {
                        scratch.set_width(dst, width, g);
                    }
                }
                IrOp::Shift { dst, kind, src, amount, width, set_flags } => {
                    let amt_c = scratch.get_const(amount, g).map(|(v, _)| v);
                    if set_flags.is_empty() {
                        if let (Some((a, _)), Some(amt)) = (scratch.get_const(src, g), amt_c) {
                            let res = eval_shift(kind, a, amt.min(u32::MAX as u64) as u32, width);
                            op = IrOp::Const { dst, val: res, width };
                            scratch.set_const(dst, res, width, g);
                        } else if let Some(amt) = amt_c {
                            if amt < width.bits() as u64 {
                                if amt == 0 {
                                    op = IrOp::Copy { dst, src, width };
                                    if scratch.get_width(src, g) == Some(width) {
                                        scratch.set_alias(dst, src, g);
                                    }
                                } else {
                                    op = IrOp::ShiftImm {
                                        dst,
                                        kind,
                                        src,
                                        amount: amt as u8,
                                        width,
                                        set_flags,
                                    };
                                }
                            }
                            scratch.set_width(dst, width, g);
                        } else {
                            scratch.set_width(dst, width, g);
                        }
                    } else {
                        scratch.set_width(dst, width, g);
                    }
                }
                IrOp::Extend { dst, src, from, to, signed } => {
                    if let Some((a, _)) = scratch.get_const(src, g) {
                        let v = a & from.mask();
                        let extended = if signed {
                            let shift = 64 - from.bits();
                            (((v << shift) as i64) >> shift) as u64
                        } else {
                            v
                        };
                        let masked = extended & to.mask();
                        op = IrOp::Const { dst, val: masked, width: to };
                        scratch.set_const(dst, masked, to, g);
                    } else {
                        scratch.set_width(dst, to, g);
                    }
                }
                IrOp::Load { dst, base, disp, width, signed, big_endian, page_group } => {
                    if fold_disp {
                        if let Some((new_base, off)) = scratch.get_addr(base, g) {
                            if let Some(new_disp) = disp.checked_add(off) {
                                op = IrOp::Load {
                                    dst,
                                    base: new_base,
                                    disp: new_disp,
                                    width,
                                    signed,
                                    big_endian,
                                    page_group,
                                };
                            }
                        }
                    }
                    scratch.set_width(dst, width, g);
                }
                IrOp::Store { base, disp, src, width, big_endian, page_group } => {
                    if fold_disp {
                        if let Some((new_base, off)) = scratch.get_addr(base, g) {
                            if let Some(new_disp) = disp.checked_add(off) {
                                op = IrOp::Store {
                                    base: new_base,
                                    disp: new_disp,
                                    src,
                                    width,
                                    big_endian,
                                    page_group,
                                };
                            }
                        }
                    }
                }
                IrOp::LoadFp { dst, base, disp, double, big_endian, page_group } => {
                    if fold_disp {
                        if let Some((new_base, off)) = scratch.get_addr(base, g) {
                            if let Some(new_disp) = disp.checked_add(off) {
                                op = IrOp::LoadFp {
                                    dst,
                                    base: new_base,
                                    disp: new_disp,
                                    double,
                                    big_endian,
                                    page_group,
                                };
                            }
                        }
                    }
                }
                IrOp::StoreFp { base, disp, src, double, big_endian, page_group } => {
                    if fold_disp {
                        if let Some((new_base, off)) = scratch.get_addr(base, g) {
                            if let Some(new_disp) = disp.checked_add(off) {
                                op = IrOp::StoreFp {
                                    base: new_base,
                                    disp: new_disp,
                                    src,
                                    double,
                                    big_endian,
                                    page_group,
                                };
                            }
                        }
                    }
                }
                IrOp::PpcPsqLoad { dst0, dst1, base, disp, w, gqr_idx } => {
                    if fold_disp {
                        if let Some((new_base, off)) = scratch.get_addr(base, g) {
                            if let Some(new_disp) = disp.checked_add(off) {
                                op = IrOp::PpcPsqLoad {
                                    dst0,
                                    dst1,
                                    base: new_base,
                                    disp: new_disp,
                                    w,
                                    gqr_idx,
                                };
                            }
                        }
                    }
                }
                IrOp::PpcPsqStore { src0, src1, base, disp, w, gqr_idx } => {
                    if fold_disp {
                        if let Some((new_base, off)) = scratch.get_addr(base, g) {
                            if let Some(new_disp) = disp.checked_add(off) {
                                op = IrOp::PpcPsqStore {
                                    src0,
                                    src1,
                                    base: new_base,
                                    disp: new_disp,
                                    w,
                                    gqr_idx,
                                };
                            }
                        }
                    }
                }
                _ => {
                    if let Some(w) = op.def_width() {
                        for d in op.def_vregs() {
                            if d.is_some() {
                                scratch.set_width(d, w, g);
                            }
                        }
                    }
                }
            }

            func.ops[idx] = op;
            if !matches!(op, IrOp::Nop) {
                for v in op.use_vregs() {
                    scratch.inc_use(v, use_gen);
                }
            }
        }
    }
    (has_nops, use_gen)
}

fn pass2_fuse_load_alu(
    func: &mut IrFunction,
    memory_mode: MemoryMode,
    use_gen: u32,
    scratch: &mut IrOptScratch,
) -> bool {
    if memory_mode != (MemoryMode::Fastmem { mask: None }) {
        return false;
    }
    let mut has_nops = false;

    for b_idx in 0..func.blocks.len() {
        let start = func.blocks[b_idx].op_start as usize;
        let end = start + func.blocks[b_idx].op_len as usize;

        for i in start..end {
            let IrOp::Load {
                dst: t,
                base,
                disp: 0,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            } = func.ops[i]
            else {
                continue;
            };
            if t.is_none() || t == base || scratch.get_uses(t, use_gen) != 1 {
                continue;
            }

            for j in (i + 1)..end {
                let cand = func.ops[j];
                if matches!(cand, IrOp::Nop) {
                    continue;
                }
                let uses = cand.use_vregs();
                let uses_t = uses.contains(&t);
                if uses_t {
                    if let IrOp::Alu {
                        dst,
                        op: aop,
                        lhs,
                        rhs,
                        width: IrWidth::W32,
                        set_flags,
                    } = cand
                    {
                        if lhs != rhs {
                            if let Some(fused) = aop.to_fused() {
                                let acc = match fused {
                                    FusedAluOp::Sub | FusedAluOp::Cmp => {
                                        if rhs == t {
                                            Some(lhs)
                                        } else {
                                            None
                                        }
                                    }
                                    FusedAluOp::Add
                                    | FusedAluOp::And
                                    | FusedAluOp::Or
                                    | FusedAluOp::Xor => {
                                        if rhs == t {
                                            Some(lhs)
                                        } else if lhs == t {
                                            Some(rhs)
                                        } else {
                                            None
                                        }
                                    }
                                };
                                if let Some(acc) = acc {
                                    scratch.dec_use(t, use_gen);
                                    func.ops[i] = IrOp::Nop;
                                    func.ops[j] = IrOp::LoadFusedAlu {
                                        dst,
                                        op: fused,
                                        acc,
                                        base,
                                        disp: 0,
                                        width: IrWidth::W32,
                                        set_flags,
                                    };
                                    has_nops = true;
                                }
                            }
                        }
                    }
                    break;
                }

                // Do not move a load past any memory access (preserves MMIO order), barrier, or base def.
                if cand.is_mem_barrier()
                    || matches!(
                        cand,
                        IrOp::Load { .. }
                            | IrOp::LoadFp { .. }
                            | IrOp::LoadFusedAlu { .. }
                            | IrOp::PpcPsqLoad { .. }
                    )
                    || cand.def_vregs().contains(&base)
                {
                    break;
                }
            }
        }
    }
    has_nops
}

#[inline(always)]
fn op_flags_read(op: IrOp, verify_return_pc: bool) -> FlagMask {
    if matches!(op, IrOp::Return { .. }) && !verify_return_pc {
        FlagMask::NONE
    } else {
        op.flags_read()
    }
}

const SUCC_NONE: u32 = u32::MAX;
const SUCC_EXT_NZCV: u32 = u32::MAX - 1;
const SUCC_EXT_EMPTY: u32 = u32::MAX - 2;

#[inline(always)]
fn succ_live_in(succ: u32, live_in: &[FlagMask]) -> FlagMask {
    match succ {
        SUCC_NONE | SUCC_EXT_EMPTY => FlagMask::NONE,
        SUCC_EXT_NZCV => FlagMask::NZCV,
        idx => live_in.get(idx as usize).copied().unwrap_or(FlagMask::NZCV),
    }
}

fn compute_flag_liveness(func: &IrFunction, options: CompileOptions, scratch: &mut IrOptScratch) {
    let n = func.blocks.len();
    scratch.live_in_flags.clear();
    scratch.live_in_flags.resize(n, FlagMask::NONE);
    scratch.live_out_flags.clear();
    scratch.live_out_flags.resize(n, FlagMask::NONE);
    scratch.block_gen.clear();
    scratch.block_gen.resize(n, FlagMask::NONE);
    scratch.block_kill.clear();
    scratch.block_kill.resize(n, FlagMask::NONE);
    scratch.block_succ0.clear();
    scratch.block_succ0.resize(n, SUCC_EXT_NZCV);
    scratch.block_succ1.clear();
    scratch.block_succ1.resize(n, SUCC_NONE);

    // Iteration 0: summarize each block's `(gen, kill)` and successors in one backward scan.
    let mut is_dag = true;
    for b_idx in (0..n).rev() {
        let start = func.blocks[b_idx].op_start as usize;
        let end = start + func.blocks[b_idx].op_len as usize;
        let last = func.ops[start..end].iter().rev().find(|op| !matches!(op, IrOp::Nop));

        let (s0, s1) = match last {
            Some(&IrOp::Branch { target_block }) => {
                if (target_block as usize) <= b_idx {
                    is_dag = false;
                }
                (target_block, SUCC_NONE)
            }
            Some(&IrOp::BranchCond { target_block, fallthrough_block, .. })
            | Some(&IrOp::BranchZero { target_block, fallthrough_block, .. }) => {
                if (target_block as usize) <= b_idx || (fallthrough_block as usize) <= b_idx {
                    is_dag = false;
                }
                (target_block, fallthrough_block)
            }
            Some(&IrOp::Return { .. }) if !options.verify_return_pc => (SUCC_EXT_EMPTY, SUCC_NONE),
            _ => (SUCC_EXT_NZCV, SUCC_NONE),
        };
        scratch.block_succ0[b_idx] = s0;
        scratch.block_succ1[b_idx] = s1;

        let mut gen = FlagMask::NONE;
        let mut kill = FlagMask::NONE;
        for idx in (start..end).rev() {
            let op = func.ops[idx];
            if matches!(op, IrOp::Nop) {
                continue;
            }
            let w = op.flags_written();
            let r = op_flags_read(op, options.verify_return_pc);
            kill = kill.union(w);
            gen = gen.remove(w).union(r);
        }
        scratch.block_gen[b_idx] = gen;
        scratch.block_kill[b_idx] = kill;

        let live_out = succ_live_in(s0, &scratch.live_in_flags)
            .union(succ_live_in(s1, &scratch.live_in_flags));
        scratch.live_out_flags[b_idx] = live_out;
        scratch.live_in_flags[b_idx] = live_out.remove(kill).union(gen);
    }

    if is_dag {
        return;
    }

    // Subsequent iterations (cyclic CFGs only) operate purely on per-block summaries.
    let mut converged = false;
    for _ in 1..MAX_FLAG_LIVENESS_ITERS {
        let mut changed = false;
        for b_idx in (0..n).rev() {
            let live_out = succ_live_in(scratch.block_succ0[b_idx], &scratch.live_in_flags)
                .union(succ_live_in(scratch.block_succ1[b_idx], &scratch.live_in_flags));
            let live = live_out
                .remove(scratch.block_kill[b_idx])
                .union(scratch.block_gen[b_idx]);
            if scratch.live_out_flags[b_idx] != live_out {
                scratch.live_out_flags[b_idx] = live_out;
                changed = true;
            }
            if scratch.live_in_flags[b_idx] != live {
                scratch.live_in_flags[b_idx] = live;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }

    if !converged {
        scratch.live_in_flags.fill(FlagMask::NZCV);
        scratch.live_out_flags.fill(FlagMask::NZCV);
    }
}

#[inline]
fn mask_op_set_flags(op: &mut IrOp, live: FlagMask) {
    match op {
        IrOp::Alu { set_flags, .. }
        | IrOp::AluImm { set_flags, .. }
        | IrOp::MulWide { set_flags, .. }
        | IrOp::Shift { set_flags, .. }
        | IrOp::ShiftImm { set_flags, .. }
        | IrOp::ShiftCarry { set_flags, .. }
        | IrOp::Rrx { set_flags, .. }
        | IrOp::LoadFusedAlu { set_flags, .. } => {
            *set_flags = FlagMask(set_flags.0 & live.0);
        }
        IrOp::WriteGuestFlags { mask, .. } => {
            *mask = FlagMask(mask.0 & live.0);
        }
        _ => {}
    }
}

fn pass3_liveness_and_dce(
    func: &mut IrFunction,
    options: CompileOptions,
    use_gen: u32,
    scratch: &mut IrOptScratch,
) -> bool {
    compute_flag_liveness(func, options, scratch);
    let mut has_nops = false;

    for b_idx in (0..func.blocks.len()).rev() {
        let start = func.blocks[b_idx].op_start as usize;
        let end = start + func.blocks[b_idx].op_len as usize;
        let mut live_flags = scratch.live_out_flags[b_idx];
        let mut dead_gpr_mask = 0u64;

        for idx in (start..end).rev() {
            let mut op = func.ops[idx];
            if matches!(op, IrOp::Nop) {
                continue;
            }

            let orig_written = op.flags_written();
            mask_op_set_flags(&mut op, live_flags);

            // Drop dead `WriteGuestFlags` once all its bits are masked away.
            if matches!(op, IrOp::WriteGuestFlags { mask, .. } if mask.is_empty()) {
                for v in op.use_vregs() {
                    scratch.dec_use(v, use_gen);
                }
                func.ops[idx] = IrOp::Nop;
                has_nops = true;
                continue;
            }

            // Recompute liveness from the masked op (cleared flag bits were already dead).
            live_flags = live_flags
                .remove(orig_written)
                .union(op_flags_read(op, options.verify_return_pc));

            // Dead `WriteGuestGpr` elimination within the basic block.
            match op {
                IrOp::ReadGuestGpr { reg, .. } => {
                    dead_gpr_mask &= !reg.bit();
                }
                IrOp::WriteGuestGpr { reg, src } => {
                    let bit = reg.bit();
                    if bit != 0 && (dead_gpr_mask & bit) != 0 {
                        scratch.dec_use(src, use_gen);
                        func.ops[idx] = IrOp::Nop;
                        has_nops = true;
                        continue;
                    }
                    dead_gpr_mask |= bit;
                    func.ops[idx] = op;
                    continue;
                }
                IrOp::Load { .. }
                | IrOp::Store { .. }
                | IrOp::LoadFp { .. }
                | IrOp::StoreFp { .. }
                | IrOp::LoadFusedAlu { .. }
                | IrOp::PpcPsqLoad { .. }
                | IrOp::PpcPsqStore { .. }
                    if options.memory_mode == MemoryMode::PageTable =>
                {
                    // PageTable slow-path MMIO callbacks may inspect `ctx.r[g]`.
                    dead_gpr_mask = 0;
                }
                IrOp::CallDirect { .. }
                | IrOp::CallIndirect { .. }
                | IrOp::TailJumpDirect { .. }
                | IrOp::JumpIndirect { .. }
                | IrOp::ResetJumpIndirect { .. }
                | IrOp::Yield { .. }
                | IrOp::Return { .. }
                | IrOp::Svc { .. }
                | IrOp::Interpret { .. }
                | IrOp::ArmMediaParallel { .. }
                | IrOp::ArmVfpVectorGuard { .. }
                | IrOp::ArmVfpToInt { .. }
                | IrOp::PpcHelper { .. }
                | IrOp::BudgetCheck { .. }
                | IrOp::StaleCheck { .. }
                | IrOp::Branch { .. }
                | IrOp::BranchCond { .. }
                | IrOp::BranchZero { .. } => {
                    dead_gpr_mask = 0;
                }
                _ => {}
            }

            // Eliminate pure ops whose outputs and flags are all dead.
            if !op.has_side_effects() {
                let defs = op.def_vregs();
                let all_unused = defs
                    .iter()
                    .all(|&v| v.is_none() || scratch.get_uses(v, use_gen) == 0);
                if all_unused {
                    for v in op.use_vregs() {
                        scratch.dec_use(v, use_gen);
                    }
                    func.ops[idx] = IrOp::Nop;
                    has_nops = true;
                    continue;
                }
            }

            func.ops[idx] = op;
        }
    }

    has_nops
}

fn compact_nops(func: &mut IrFunction, scratch: &mut IrOptScratch) {
    scratch.scratch_ops.clear();
    scratch.scratch_ops.reserve(func.ops.len());

    for b in &mut func.blocks {
        let old_start = b.op_start as usize;
        let old_end = old_start + b.op_len as usize;
        let new_start = scratch.scratch_ops.len() as u32;
        for &op in &func.ops[old_start..old_end] {
            if !matches!(op, IrOp::Nop) {
                scratch.scratch_ops.push(op);
            }
        }
        b.op_start = new_start;
        b.op_len = (scratch.scratch_ops.len() as u32) - new_start;
    }

    std::mem::swap(&mut func.ops, &mut scratch.scratch_ops);
}

#[inline]
fn flush_page_run(func: &mut IrFunction, scratch: &mut IrOptScratch, base: VReg, min_disp: i64, max_end: i64, is_write: bool) {
    if scratch.run_indices.len() >= 2 && func.page_groups.len() < (NO_PAGE_GROUP as usize) {
        let gid = func.page_groups.len() as u16;
        let span = (max_end - min_disp) as u16;
        let count = scratch.run_indices.len().min(u16::MAX as usize) as u16;
        func.page_groups.push(PageGroupInfo {
            base,
            min_disp: min_disp as i32,
            span,
            is_write,
            count,
        });
        for &idx in &scratch.run_indices {
            match &mut func.ops[idx] {
                IrOp::Load { page_group, .. }
                | IrOp::Store { page_group, .. }
                | IrOp::LoadFp { page_group, .. }
                | IrOp::StoreFp { page_group, .. } => *page_group = gid,
                _ => {}
            }
        }
    }
    scratch.run_indices.clear();
}

fn pass4_page_groups(func: &mut IrFunction, memory_mode: MemoryMode, scratch: &mut IrOptScratch) {
    if !func.page_groups.is_empty() {
        func.page_groups.clear();
        for op in &mut func.ops {
            match op {
                IrOp::Load { page_group, .. }
                | IrOp::Store { page_group, .. }
                | IrOp::LoadFp { page_group, .. }
                | IrOp::StoreFp { page_group, .. } => *page_group = NO_PAGE_GROUP,
                _ => {}
            }
        }
    }
    if memory_mode != MemoryMode::PageTable {
        return;
    }

    for b_idx in 0..func.blocks.len() {
        let start = func.blocks[b_idx].op_start as usize;
        let end = start + func.blocks[b_idx].op_len as usize;

        scratch.run_indices.clear();
        let mut run_base = VReg::NONE;
        let mut run_is_write = false;
        let mut run_min = 0i64;
        let mut run_max_end = 0i64;

        for idx in start..end {
            let op = func.ops[idx];
            let access = match op {
                IrOp::Load { base, disp, width, .. } => Some((base, disp, width.bytes() as i64, false)),
                IrOp::Store { base, disp, width, .. } => Some((base, disp, width.bytes() as i64, true)),
                IrOp::LoadFp { base, disp, double, .. } => {
                    Some((base, disp, if double { 8 } else { 4 }, false))
                }
                IrOp::StoreFp { base, disp, double, .. } => {
                    Some((base, disp, if double { 8 } else { 4 }, true))
                }
                _ => None,
            };

            if let Some((base, disp, bytes, is_write)) = access {
                let d_lo = disp as i64;
                let d_hi = d_lo + bytes;
                if !scratch.run_indices.is_empty() && run_base == base && run_is_write == is_write {
                    let new_min = run_min.min(d_lo);
                    let new_max = run_max_end.max(d_hi);
                    if new_min >= i32::MIN as i64
                        && new_max <= i32::MAX as i64
                        && (new_max - new_min) <= MAX_PAGE_GROUP_SPAN
                    {
                        run_min = new_min;
                        run_max_end = new_max;
                        scratch.run_indices.push(idx);
                        continue;
                    }
                }
                flush_page_run(func, scratch, run_base, run_min, run_max_end, run_is_write);
                run_base = base;
                run_is_write = is_write;
                run_min = d_lo;
                run_max_end = d_hi;
                scratch.run_indices.push(idx);
            } else if op.is_mem_barrier()
                || matches!(op, IrOp::LoadFusedAlu { .. } | IrOp::PpcPsqLoad { .. })
                || (!scratch.run_indices.is_empty() && op.def_vregs().contains(&run_base))
            {
                flush_page_run(func, scratch, run_base, run_min, run_max_end, run_is_write);
                run_base = VReg::NONE;
            }
        }
        flush_page_run(func, scratch, run_base, run_min, run_max_end, run_is_write);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{verify_ir, GuestReg, IrCond};

    fn opts_with(memory_mode: MemoryMode) -> CompileOptions {
        CompileOptions { memory_mode, ..CompileOptions::default() }
    }

    #[test]
    fn copy_const_movw_movt_and_identities() {
        let mut func = IrFunction::new();
        let mut scratch = IrOptScratch::new();
        let b = func.begin_block(0x1000, false);

        let lo = func.alloc_vreg();
        let hi = func.alloc_vreg();
        let full = func.alloc_vreg();
        let full_copy = func.alloc_vreg();
        let r0 = func.alloc_vreg();
        let base = func.alloc_vreg();
        let zero = func.alloc_vreg();
        let add0 = func.alloc_vreg();
        func.push_op(IrOp::Const { dst: lo, val: 0x5678, width: IrWidth::W32 });
        func.push_op(IrOp::Const { dst: hi, val: 0x1234_0000, width: IrWidth::W32 });
        func.push_op(IrOp::Alu {
            dst: full,
            op: AluOp::Or,
            lhs: lo,
            rhs: hi,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::Copy { dst: full_copy, src: full, width: IrWidth::W32 });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: full_copy });
        func.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(1) });
        func.push_op(IrOp::Load {
            dst: r0,
            base,
            disp: 0,
            width: IrWidth::W32,
            signed: false,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
        func.push_op(IrOp::Const { dst: zero, val: 0, width: IrWidth::W32 });
        func.push_op(IrOp::Alu {
            dst: add0,
            op: AluOp::Add,
            lhs: r0,
            rhs: zero,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: add0 });
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b);

        optimize_function(&mut func, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&func).is_ok());

        let ops = func.block_ops(b);
        assert!(ops.iter().any(|op| matches!(op, IrOp::Const { val: 0x1234_5678, width: IrWidth::W32, .. })));
        assert!(!ops.iter().any(|op| matches!(op, IrOp::Alu { op: AluOp::Or | AluOp::Add, .. })));
        assert!(!ops.iter().any(|op| matches!(op, IrOp::Copy { .. })));
    }

    #[test]
    fn disp_folding_page_table_only() {
        let build = || {
            let mut func = IrFunction::new();
            let b = func.begin_block(0x2000, false);
            let base = func.alloc_vreg();
            let addr1 = func.alloc_vreg();
            let addr2 = func.alloc_vreg();
            let val = func.alloc_vreg();
            func.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(0) });
            func.push_op(IrOp::AluImm {
                dst: addr1,
                op: AluOp::Add,
                lhs: base,
                imm: 8,
                width: IrWidth::W32,
                set_flags: FlagMask::NONE,
            });
            func.push_op(IrOp::AluImm {
                dst: addr2,
                op: AluOp::Sub,
                lhs: addr1,
                imm: 4,
                width: IrWidth::W32,
                set_flags: FlagMask::NONE,
            });
            func.push_op(IrOp::Load {
                dst: val,
                base: addr2,
                disp: 12,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
            func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(1), src: val });
            let lr = func.alloc_vreg();
            func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            func.push_op(IrOp::Return { target: lr });
            func.end_block(b);
            func
        };

        let mut scratch = IrOptScratch::new();
        let mut pt = build();
        optimize_function(&mut pt, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&pt).is_ok());
        assert!(pt.block_ops(0).iter().any(|op| matches!(op, IrOp::Load { disp: 16, .. })));
        assert!(!pt.block_ops(0).iter().any(|op| matches!(op, IrOp::AluImm { .. })));

        let mut fm = build();
        optimize_function(&mut fm, opts_with(MemoryMode::Fastmem { mask: None }), &mut scratch);
        assert!(verify_ir(&fm).is_ok());
        assert!(fm.block_ops(0).iter().any(|op| matches!(op, IrOp::Load { disp: 12, .. })));
    }

    #[test]
    fn load_fused_alu_positive_and_negative() {
        let mut scratch = IrOptScratch::new();

        for (alu_op, expected, lhs_is_load) in [
            (AluOp::Add, FusedAluOp::Add, true),
            (AluOp::Sub, FusedAluOp::Sub, false),
            (AluOp::And, FusedAluOp::And, false),
            (AluOp::Or, FusedAluOp::Or, true),
            (AluOp::Xor, FusedAluOp::Xor, false),
            (AluOp::Cmp, FusedAluOp::Cmp, false),
        ] {
            let mut func = IrFunction::new();
            let b = func.begin_block(0x3000, false);
            let base = func.alloc_vreg();
            let acc = func.alloc_vreg();
            let ld = func.alloc_vreg();
            let dst = if alu_op.is_compare() { VReg::NONE } else { func.alloc_vreg() };
            func.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(0) });
            func.push_op(IrOp::ReadGuestGpr { dst: acc, reg: GuestReg(1) });
            func.push_op(IrOp::Load {
                dst: ld,
                base,
                disp: 0,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
            let (lhs, rhs) = if lhs_is_load { (ld, acc) } else { (acc, ld) };
            func.push_op(IrOp::Alu {
                dst,
                op: alu_op,
                lhs,
                rhs,
                width: IrWidth::W32,
                set_flags: if alu_op.is_compare() { FlagMask::NZCV } else { FlagMask::NONE },
            });
            if dst.is_some() {
                func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: dst });
            }
            let lr = func.alloc_vreg();
            func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            func.push_op(IrOp::Return { target: lr });
            func.end_block(b);

            optimize_function(&mut func, opts_with(MemoryMode::Fastmem { mask: None }), &mut scratch);
            assert!(verify_ir(&func).is_ok());
            assert!(
                func.block_ops(b).iter().any(|op| matches!(op, IrOp::LoadFusedAlu { op: f, .. } if *f == expected)),
                "expected fusion for {alu_op:?}"
            );
        }

        // Negative cases: PageTable, masked Fastmem, disp != 0, reversed Sub, use_count > 1, store barrier, call barrier.
        let make_neg = |mode: MemoryMode, disp: i32, rev_sub: bool, extra_use: bool, store_between: bool, call_between: bool| {
            let mut func = IrFunction::new();
            let b = func.begin_block(0x3100, false);
            let base = func.alloc_vreg();
            let acc = func.alloc_vreg();
            let ld = func.alloc_vreg();
            let dst = func.alloc_vreg();
            func.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(0) });
            func.push_op(IrOp::ReadGuestGpr { dst: acc, reg: GuestReg(1) });
            func.push_op(IrOp::Load {
                dst: ld,
                base,
                disp,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
            if store_between {
                func.push_op(IrOp::Store {
                    base,
                    disp: 0,
                    src: acc,
                    width: IrWidth::W32,
                    big_endian: false,
                    page_group: NO_PAGE_GROUP,
                });
            }
            if call_between {
                func.push_op(IrOp::CallDirect {
                    target_key: 0x4000,
                    link_pc: 0x3108,
                    caller_thumb: false,
                    callee_thumb: false,
                    callee_kills_flags: false,
                });
            }
            let (op_k, lhs, rhs) = if rev_sub {
                (AluOp::Sub, ld, acc)
            } else {
                (AluOp::Add, acc, ld)
            };
            func.push_op(IrOp::Alu { dst, op: op_k, lhs, rhs, width: IrWidth::W32, set_flags: FlagMask::NONE });
            func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: dst });
            if extra_use {
                func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(3), src: ld });
            }
            let lr = func.alloc_vreg();
            func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            func.push_op(IrOp::Return { target: lr });
            func.end_block(b);

            let mut sc = IrOptScratch::new();
            optimize_function(&mut func, opts_with(mode), &mut sc);
            assert!(verify_ir(&func).is_ok());
            func.block_ops(b).iter().any(|op| matches!(op, IrOp::LoadFusedAlu { .. }))
        };

        assert!(!make_neg(MemoryMode::PageTable, 0, false, false, false, false));
        assert!(!make_neg(MemoryMode::Fastmem { mask: Some(0x00FF_FFFF) }, 0, false, false, false, false));
        assert!(!make_neg(MemoryMode::Fastmem { mask: None }, 4, false, false, false, false));
        assert!(!make_neg(MemoryMode::Fastmem { mask: None }, 0, true, false, false, false));
        assert!(!make_neg(MemoryMode::Fastmem { mask: None }, 0, false, true, false, false));
        assert!(!make_neg(MemoryMode::Fastmem { mask: None }, 0, false, false, true, false));
        assert!(!make_neg(MemoryMode::Fastmem { mask: None }, 0, false, false, false, true));
    }

    #[test]
    fn dead_flags_and_live_flag_consumers() {
        let mut scratch = IrOptScratch::new();

        // First set_flags overwritten before any reader -> cleared; second feeds Return -> kept.
        let mut func = IrFunction::new();
        let b = func.begin_block(0x4000, false);
        let a = func.alloc_vreg();
        let c = func.alloc_vreg();
        let d = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: a, reg: GuestReg(0) });
        func.push_op(IrOp::AluImm {
            dst: c,
            op: AluOp::Add,
            lhs: a,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        func.push_op(IrOp::AluImm {
            dst: d,
            op: AluOp::Sub,
            lhs: c,
            imm: 2,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: d });
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b);

        optimize_function(&mut func, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&func).is_ok());
        let ops = func.block_ops(b);
        assert!(matches!(ops[1], IrOp::AluImm { op: AluOp::Add, set_flags: FlagMask::NONE, .. }));
        assert!(matches!(ops[2], IrOp::AluImm { op: AluOp::Sub, set_flags: FlagMask::NZCV, .. }));

        // Verify Adc, Rrx, ShiftCarry, Select, BudgetCheck, CallDirect preserve required flags.
        let check_kept = |make_consumer: &dyn Fn(&mut IrFunction, VReg) -> IrOp,
                          clobber_after: bool,
                          expected_mask: FlagMask| {
            let mut f = IrFunction::new();
            let b0 = f.begin_block(0x5000, false);
            let x = f.alloc_vreg();
            let y = f.alloc_vreg();
            f.push_op(IrOp::ReadGuestGpr { dst: x, reg: GuestReg(0) });
            f.push_op(IrOp::AluImm {
                dst: y,
                op: AluOp::Add,
                lhs: x,
                imm: 5,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            let cons = make_consumer(&mut f, x);
            let cons_dst = cons.def_vregs()[0];
            f.push_op(cons);
            if cons_dst.is_some() {
                f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(1), src: cons_dst });
            }
            if clobber_after {
                let z = f.alloc_vreg();
                f.push_op(IrOp::AluImm {
                    dst: z,
                    op: AluOp::Xor,
                    lhs: y,
                    imm: 1,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZCV,
                });
                f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: z });
            } else {
                f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: y });
            }
            let lr = f.alloc_vreg();
            f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            f.push_op(IrOp::Return { target: lr });
            f.end_block(b0);
            let mut sc = IrOptScratch::new();
            optimize_function(&mut f, opts_with(MemoryMode::PageTable), &mut sc);
            assert!(verify_ir(&f).is_ok());
            match f.block_ops(b0)[1] {
                IrOp::AluImm { set_flags, .. } => set_flags.contains(expected_mask),
                _ => false,
            }
        };

        assert!(check_kept(
            &|f, x| {
                let out = f.alloc_vreg();
                IrOp::Alu {
                    dst: out,
                    op: AluOp::Adc,
                    lhs: x,
                    rhs: x,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                }
            },
            true,
            FlagMask::C
        ));
        assert!(check_kept(
            &|f, x| {
                let out = f.alloc_vreg();
                IrOp::Rrx { dst: out, src: x, width: IrWidth::W32, set_flags: FlagMask::NONE }
            },
            true,
            FlagMask::C
        ));
        assert!(check_kept(
            &|f, x| {
                let out = f.alloc_vreg();
                IrOp::ShiftCarry {
                    dst: out,
                    kind: ShiftKind::Lsl,
                    src: x,
                    amount: x,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZC,
                }
            },
            false,
            FlagMask::C
        ));
        assert!(check_kept(
            &|f, x| {
                let out = f.alloc_vreg();
                IrOp::Select {
                    dst: out,
                    cond: IrCond::Eq,
                    true_val: x,
                    false_val: x,
                    width: IrWidth::W32,
                }
            },
            true,
            FlagMask::Z
        ));
        assert!(!check_kept(
            &|_, _| IrOp::BudgetCheck { guest_pc: 0x5000, count: 4 },
            true,
            FlagMask::NZCV
        ));
        assert!(check_kept(
            &|_, _| IrOp::BudgetCheck { guest_pc: 0x5000, count: 4 },
            false,
            FlagMask::NZCV
        ));
        assert!(check_kept(
            &|_, _| IrOp::CallDirect {
                target_key: 0x6000,
                link_pc: 0x5008,
                caller_thumb: false,
                callee_thumb: false,
                callee_kills_flags: false,
            },
            true,
            FlagMask::NZCV
        ));

        // When ShiftCarry's flags are dead (overwritten before read), C is NOT kept live.
        assert!(!check_kept(
            &|f, x| {
                let out = f.alloc_vreg();
                IrOp::ShiftCarry {
                    dst: out,
                    kind: ShiftKind::Lsl,
                    src: x,
                    amount: x,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NZC,
                }
            },
            true,
            FlagMask::C
        ));

        // BranchCond reading Eq keeps only Z live when both successors overwrite NZCV.
        let mut bf = IrFunction::new();
        let b0 = bf.begin_block(0x5100, false);
        let vx = bf.alloc_vreg();
        let vy = bf.alloc_vreg();
        bf.push_op(IrOp::ReadGuestGpr { dst: vx, reg: GuestReg(0) });
        bf.push_op(IrOp::AluImm {
            dst: vy,
            op: AluOp::Add,
            lhs: vx,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        bf.push_op(IrOp::BranchCond { cond: IrCond::Eq, target_block: 1, fallthrough_block: 2 });
        bf.end_block(b0);
        let b1 = bf.begin_block(0x5104, false);
        let vz = bf.alloc_vreg();
        let lr1 = bf.alloc_vreg();
        bf.push_op(IrOp::AluImm { dst: vz, op: AluOp::Add, lhs: vx, imm: 2, width: IrWidth::W32, set_flags: FlagMask::NZCV });
        bf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: vz });
        bf.push_op(IrOp::ReadGuestGpr { dst: lr1, reg: GuestReg(14) });
        bf.push_op(IrOp::Return { target: lr1 });
        bf.end_block(b1);
        let b2 = bf.begin_block(0x5108, false);
        let vz2 = bf.alloc_vreg();
        let lr2 = bf.alloc_vreg();
        bf.push_op(IrOp::AluImm { dst: vz2, op: AluOp::Add, lhs: vx, imm: 3, width: IrWidth::W32, set_flags: FlagMask::NZCV });
        bf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: vz2 });
        bf.push_op(IrOp::ReadGuestGpr { dst: lr2, reg: GuestReg(14) });
        bf.push_op(IrOp::Return { target: lr2 });
        bf.end_block(b2);
        optimize_function(&mut bf, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&bf).is_ok());
        assert!(matches!(bf.block_ops(b0)[1], IrOp::AluImm { set_flags, .. } if set_flags == FlagMask::Z));
    }

    #[test]
    fn dead_write_guest_gpr() {
        let mut scratch = IrOptScratch::new();
        let mut func = IrFunction::new();
        let b = func.begin_block(0x6000, false);
        let v1 = func.alloc_vreg();
        let v2 = func.alloc_vreg();
        let v3 = func.alloc_vreg();
        let v4 = func.alloc_vreg();
        func.push_op(IrOp::Const { dst: v1, val: 1, width: IrWidth::W32 });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: v1 }); // dead
        func.push_op(IrOp::Const { dst: v2, val: 2, width: IrWidth::W32 });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: v2 }); // live (read below)
        func.push_op(IrOp::ReadGuestGpr { dst: v3, reg: GuestReg(5) });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(6), src: v3 }); // live (call below)
        func.push_op(IrOp::CallDirect {
            target_key: 0x7000,
            link_pc: 0x6010,
            caller_thumb: false,
            callee_thumb: false,
            callee_kills_flags: false,
        });
        func.push_op(IrOp::Const { dst: v4, val: 4, width: IrWidth::W32 });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(6), src: v4 }); // live (return)
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b);

        optimize_function(&mut func, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&func).is_ok());
        let writes_r5 = func.block_ops(b).iter().filter(|op| matches!(op, IrOp::WriteGuestGpr { reg: GuestReg(5), .. })).count();
        let writes_r6 = func.block_ops(b).iter().filter(|op| matches!(op, IrOp::WriteGuestGpr { reg: GuestReg(6), .. })).count();
        assert_eq!(writes_r5, 1);
        assert_eq!(writes_r6, 2);
        // The dead Const 1 should also be eliminated by cascading DCE.
        assert!(!func.block_ops(b).iter().any(|op| matches!(op, IrOp::Const { val: 1, .. })));
    }

    #[test]
    fn page_group_coalescing_positive_and_negative() {
        let mut scratch = IrOptScratch::new();

        // Positive: 4 reads (with negative displacements) then 4 writes.
        let mut func = IrFunction::new();
        let b = func.begin_block(0x7000, false);
        let base = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(0) });
        for (k, disp) in [-8, -4, 0, 4].into_iter().enumerate() {
            let v = func.alloc_vreg();
            func.push_op(IrOp::Load {
                dst: v,
                base,
                disp,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
            func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(k as u8 + 1), src: v });
        }
        for (k, disp) in [16, 20, 24, 28].into_iter().enumerate() {
            let v = func.alloc_vreg();
            func.push_op(IrOp::ReadGuestGpr { dst: v, reg: GuestReg(k as u8 + 1) });
            func.push_op(IrOp::Store {
                base,
                disp,
                src: v,
                width: IrWidth::W32,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
        }
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b);

        optimize_function(&mut func, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&func).is_ok());
        assert_eq!(func.page_groups.len(), 2);
        assert_eq!(func.page_groups[0], PageGroupInfo { base, min_disp: -8, span: 16, is_write: false, count: 4 });
        assert_eq!(func.page_groups[1], PageGroupInfo { base, min_disp: 16, span: 16, is_write: true, count: 4 });

        // Fastmem mode emits zero page groups.
        optimize_function(&mut func, opts_with(MemoryMode::Fastmem { mask: None }), &mut scratch);
        assert!(func.page_groups.is_empty());

        // Negative: span > 4096, mixed read+write, intervening call.
        let mut neg = IrFunction::new();
        let nb = neg.begin_block(0x7100, false);
        let nbase = neg.alloc_vreg();
        let v1 = neg.alloc_vreg();
        let v2 = neg.alloc_vreg();
        let v3 = neg.alloc_vreg();
        neg.push_op(IrOp::ReadGuestGpr { dst: nbase, reg: GuestReg(0) });
        neg.push_op(IrOp::Load { dst: v1, base: nbase, disp: 0, width: IrWidth::W32, signed: false, big_endian: false, page_group: NO_PAGE_GROUP });
        neg.push_op(IrOp::Store { base: nbase, disp: 4, src: v1, width: IrWidth::W32, big_endian: false, page_group: NO_PAGE_GROUP });
        neg.push_op(IrOp::Load { dst: v2, base: nbase, disp: 8, width: IrWidth::W32, signed: false, big_endian: false, page_group: NO_PAGE_GROUP });
        neg.push_op(IrOp::CallDirect { target_key: 0x8000, link_pc: 0x7110, caller_thumb: false, callee_thumb: false, callee_kills_flags: false });
        neg.push_op(IrOp::Load { dst: v3, base: nbase, disp: 12, width: IrWidth::W32, signed: false, big_endian: false, page_group: NO_PAGE_GROUP });
        let v4 = neg.alloc_vreg();
        neg.push_op(IrOp::Load { dst: v4, base: nbase, disp: 4108, width: IrWidth::W32, signed: false, big_endian: false, page_group: NO_PAGE_GROUP });
        neg.push_op(IrOp::WriteGuestGpr { reg: GuestReg(1), src: v2 });
        neg.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: v3 });
        neg.push_op(IrOp::WriteGuestGpr { reg: GuestReg(3), src: v4 });
        let lr = neg.alloc_vreg();
        neg.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        neg.push_op(IrOp::Return { target: lr });
        neg.end_block(nb);

        optimize_function(&mut neg, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&neg).is_ok());
        assert!(neg.page_groups.is_empty());
    }

    #[test]
    fn budget_check_propagates_live_and_elides_dead_flags() {
        let mut scratch = IrOptScratch::new();

        // Loop header starts with BudgetCheck then immediately overwrites NZCV -> dead flags elided.
        let mut dead_f = IrFunction::new();
        let b0 = dead_f.begin_block(0x8000, false);
        let r0 = dead_f.alloc_vreg();
        let r1 = dead_f.alloc_vreg();
        dead_f.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        dead_f.push_op(IrOp::AluImm {
            dst: r1,
            op: AluOp::Add,
            lhs: r0,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        dead_f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: r1 });
        dead_f.push_op(IrOp::Branch { target_block: 1 });
        dead_f.end_block(b0);

        let b1 = dead_f.begin_block(0x8004, false);
        let c0 = dead_f.alloc_vreg();
        let c1 = dead_f.alloc_vreg();
        dead_f.push_op(IrOp::BudgetCheck { guest_pc: 0x8004, count: 2 });
        dead_f.push_op(IrOp::ReadGuestGpr { dst: c0, reg: GuestReg(1) });
        dead_f.push_op(IrOp::AluImm {
            dst: c1,
            op: AluOp::Sub,
            lhs: c0,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        dead_f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(1), src: c1 });
        dead_f.push_op(IrOp::BranchCond { cond: IrCond::Ne, target_block: b1, fallthrough_block: 2 });
        dead_f.end_block(b1);

        let b2 = dead_f.begin_block(0x800C, false);
        let lr = dead_f.alloc_vreg();
        dead_f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        dead_f.push_op(IrOp::Return { target: lr });
        dead_f.end_block(b2);

        optimize_function(&mut dead_f, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&dead_f).is_ok());
        assert!(matches!(
            dead_f.block_ops(b0)[1],
            IrOp::AluImm { set_flags: FlagMask::NONE, .. }
        ));

        // When a flag IS read after BudgetCheck, it propagates backward across BudgetCheck.
        let build_live = || {
            let mut live_f = IrFunction::new();
            let lb0 = live_f.begin_block(0x8100, false);
            let lx = live_f.alloc_vreg();
            let ly = live_f.alloc_vreg();
            live_f.push_op(IrOp::ReadGuestGpr { dst: lx, reg: GuestReg(0) });
            live_f.push_op(IrOp::AluImm {
                dst: ly,
                op: AluOp::Add,
                lhs: lx,
                imm: 1,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            live_f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: ly });
            live_f.push_op(IrOp::Branch { target_block: 1 });
            live_f.end_block(lb0);

            let lb1 = live_f.begin_block(0x8104, false);
            let lres = live_f.alloc_vreg();
            let llr = live_f.alloc_vreg();
            live_f.push_op(IrOp::BudgetCheck { guest_pc: 0x8104, count: 2 });
            live_f.push_op(IrOp::Select {
                dst: lres,
                cond: IrCond::Eq,
                true_val: lx,
                false_val: ly,
                width: IrWidth::W32,
            });
            live_f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(1), src: lres });
            live_f.push_op(IrOp::ReadGuestGpr { dst: llr, reg: GuestReg(14) });
            live_f.push_op(IrOp::Return { target: llr });
            live_f.end_block(lb1);
            (live_f, lb0)
        };

        let (mut live_no_verify, lb0) = build_live();
        optimize_function(
            &mut live_no_verify,
            CompileOptions { verify_return_pc: false, ..opts_with(MemoryMode::PageTable) },
            &mut scratch,
        );
        assert!(verify_ir(&live_no_verify).is_ok());
        assert!(matches!(
            live_no_verify.block_ops(lb0)[1],
            IrOp::AluImm { set_flags, .. } if set_flags == FlagMask::Z
        ));

        let (mut live_verify, lb0) = build_live();
        optimize_function(
            &mut live_verify,
            CompileOptions { verify_return_pc: true, ..opts_with(MemoryMode::PageTable) },
            &mut scratch,
        );
        assert!(verify_ir(&live_verify).is_ok());
        assert!(matches!(
            live_verify.block_ops(lb0)[1],
            IrOp::AluImm { set_flags, .. } if set_flags == FlagMask::NZCV
        ));
    }

    #[test]
    fn guest_val_forwarding_cse_and_page_group_unlock() {
        let mut scratch = IrOptScratch::new();

        // Repeated ReadGuestGpr(r4) across loads/stores gets CSE'd to one base VReg -> page groups!
        // Also WriteGuestGpr(r5, loaded) -> ReadGuestGpr(r5) forwards the loaded W32 value.
        let mut func = IrFunction::new();
        let b = func.begin_block(0x9000, false);
        for (idx, disp) in [0, 4, 8].into_iter().enumerate() {
            let base = func.alloc_vreg();
            let val = func.alloc_vreg();
            func.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(4) });
            func.push_op(IrOp::Load {
                dst: val,
                base,
                disp,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
            func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5 + idx as u8), src: val });
        }
        for (idx, disp) in [16, 20, 24].into_iter().enumerate() {
            let base = func.alloc_vreg();
            let val = func.alloc_vreg();
            func.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(4) });
            func.push_op(IrOp::ReadGuestGpr { dst: val, reg: GuestReg(5 + idx as u8) });
            func.push_op(IrOp::Store {
                base,
                disp,
                src: val,
                width: IrWidth::W32,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
        }
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b);

        optimize_function(&mut func, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&func).is_ok());
        assert_eq!(func.page_groups.len(), 2);
        assert_eq!(func.page_groups[0].count, 3);
        assert!(!func.page_groups[0].is_write);
        assert_eq!(func.page_groups[1].count, 3);
        assert!(func.page_groups[1].is_write);
        assert_eq!(func.page_groups[0].base, func.page_groups[1].base);
        // Only the first ReadGuestGpr(r4) and ReadGuestGpr(r14) remain.
        let r4_reads = func
            .block_ops(b)
            .iter()
            .filter(|op| matches!(op, IrOp::ReadGuestGpr { reg: GuestReg(4), .. }))
            .count();
        assert_eq!(r4_reads, 1);

        // Width safety: W64 / W8 values written to a guest GPR are not aliased into ReadGuestGpr.
        let mut wf = IrFunction::new();
        let wb = wf.begin_block(0x9100, false);
        let wide = wf.alloc_vreg();
        let r_wide = wf.alloc_vreg();
        let byte_v = wf.alloc_vreg();
        let r_byte = wf.alloc_vreg();
        let wbase = wf.alloc_vreg();
        wf.push_op(IrOp::Const { dst: wide, val: 0x1_0000_0001, width: IrWidth::W64 });
        wf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(7), src: wide });
        wf.push_op(IrOp::ReadGuestGpr { dst: r_wide, reg: GuestReg(7) });
        wf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(8), src: r_wide });
        wf.push_op(IrOp::ReadGuestGpr { dst: wbase, reg: GuestReg(0) });
        wf.push_op(IrOp::Load {
            dst: byte_v,
            base: wbase,
            disp: 0,
            width: IrWidth::W8,
            signed: false,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
        wf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(9), src: byte_v });
        wf.push_op(IrOp::ReadGuestGpr { dst: r_byte, reg: GuestReg(9) });
        wf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(10), src: r_byte });
        let wlr = wf.alloc_vreg();
        wf.push_op(IrOp::ReadGuestGpr { dst: wlr, reg: GuestReg(14) });
        wf.push_op(IrOp::Return { target: wlr });
        wf.end_block(wb);
        optimize_function(&mut wf, opts_with(MemoryMode::Fastmem { mask: None }), &mut scratch);
        assert!(verify_ir(&wf).is_ok());
        assert!(wf
            .block_ops(wb)
            .iter()
            .any(|op| matches!(op, IrOp::ReadGuestGpr { reg: GuestReg(7), .. })));
        assert!(wf
            .block_ops(wb)
            .iter()
            .any(|op| matches!(op, IrOp::ReadGuestGpr { reg: GuestReg(9), .. })));

        // Fastmem: dead WriteGuestGpr(r6, ld) eliminated in pass3 unlocks LoadFusedAlu in pass2;
        // live-out WriteGuestGpr(r6, ld) keeps use_count == 2 and soundly blocks fusion.
        let build_load_write_read_alu = |overwrite_r6: bool| {
            let mut f = IrFunction::new();
            let bb = f.begin_block(0x9200, false);
            let base = f.alloc_vreg();
            let acc = f.alloc_vreg();
            let ld = f.alloc_vreg();
            let rd = f.alloc_vreg();
            let sum = f.alloc_vreg();
            let lr = f.alloc_vreg();
            f.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(4) });
            f.push_op(IrOp::ReadGuestGpr { dst: acc, reg: GuestReg(3) });
            f.push_op(IrOp::Load {
                dst: ld,
                base,
                disp: 0,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(6), src: ld });
            f.push_op(IrOp::ReadGuestGpr { dst: rd, reg: GuestReg(6) });
            f.push_op(IrOp::Alu {
                dst: sum,
                op: AluOp::Add,
                lhs: acc,
                rhs: rd,
                width: IrWidth::W32,
                set_flags: FlagMask::NONE,
            });
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(3), src: sum });
            if overwrite_r6 {
                f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(6), src: sum });
            }
            f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            f.push_op(IrOp::Return { target: lr });
            f.end_block(bb);
            let mut sc = IrOptScratch::new();
            optimize_function(&mut f, opts_with(MemoryMode::Fastmem { mask: None }), &mut sc);
            assert!(verify_ir(&f).is_ok());
            f.block_ops(bb).iter().any(|op| matches!(op, IrOp::LoadFusedAlu { .. }))
        };
        assert!(build_load_write_read_alu(true));
        assert!(!build_load_write_read_alu(false));
    }

    #[test]
    fn dead_gpr_mask_preserved_across_pagetable_mem_ops() {
        let mut scratch = IrOptScratch::new();
        let build = || {
            let mut f = IrFunction::new();
            let b = f.begin_block(0xA000, false);
            let base = f.alloc_vreg();
            let v1 = f.alloc_vreg();
            let v2 = f.alloc_vreg();
            let ld = f.alloc_vreg();
            let lr = f.alloc_vreg();
            f.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(0) });
            f.push_op(IrOp::Const { dst: v1, val: 0x11, width: IrWidth::W32 });
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: v1 });
            f.push_op(IrOp::Load {
                dst: ld,
                base,
                disp: 0,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
            f.push_op(IrOp::Const { dst: v2, val: 0x22, width: IrWidth::W32 });
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: v2 });
            f.push_op(IrOp::Store {
                base,
                disp: 4,
                src: ld,
                width: IrWidth::W32,
                big_endian: false,
                page_group: NO_PAGE_GROUP,
            });
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: ld });
            f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            f.push_op(IrOp::Return { target: lr });
            f.end_block(b);
            f
        };

        let mut pt = build();
        optimize_function(&mut pt, opts_with(MemoryMode::PageTable), &mut scratch);
        assert!(verify_ir(&pt).is_ok());
        let pt_writes = pt
            .block_ops(0)
            .iter()
            .filter(|op| matches!(op, IrOp::WriteGuestGpr { reg: GuestReg(5), .. }))
            .count();
        assert_eq!(pt_writes, 3);

        let mut fm = build();
        optimize_function(&mut fm, opts_with(MemoryMode::Fastmem { mask: None }), &mut scratch);
        assert!(verify_ir(&fm).is_ok());
        let fm_writes = fm
            .block_ops(0)
            .iter()
            .filter(|op| matches!(op, IrOp::WriteGuestGpr { reg: GuestReg(5), .. }))
            .count();
        assert_eq!(fm_writes, 1);
    }

    #[test]
    fn return_flags_dead_without_verify_return_pc() {
        let mut scratch = IrOptScratch::new();
        let build = || {
            let mut f = IrFunction::new();
            let b = f.begin_block(0xB000, false);
            let x = f.alloc_vreg();
            let y = f.alloc_vreg();
            let lr = f.alloc_vreg();
            f.push_op(IrOp::ReadGuestGpr { dst: x, reg: GuestReg(0) });
            f.push_op(IrOp::AluImm {
                dst: y,
                op: AluOp::Add,
                lhs: x,
                imm: 7,
                width: IrWidth::W32,
                set_flags: FlagMask::NZCV,
            });
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: y });
            f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            f.push_op(IrOp::Return { target: lr });
            f.end_block(b);
            f
        };

        let mut verify_on = build();
        optimize_function(&mut verify_on, CompileOptions::default(), &mut scratch);
        assert!(verify_ir(&verify_on).is_ok());
        assert!(matches!(
            verify_on.block_ops(0)[1],
            IrOp::AluImm { set_flags: FlagMask::NZCV, .. }
        ));

        let mut verify_off = build();
        optimize_function(
            &mut verify_off,
            CompileOptions { verify_return_pc: false, ..CompileOptions::default() },
            &mut scratch,
        );
        assert!(verify_ir(&verify_off).is_ok());
        assert!(matches!(
            verify_off.block_ops(0)[1],
            IrOp::AluImm { set_flags: FlagMask::NONE, .. }
        ));
    }
}
