//! Console-agnostic, guest-ISA-agnostic flat basic-block micro-IR for Quench Stage 2.
//!
//! All IR storage lives in flat, reusable `Vec`s inside [`IrFunction`] (aliased as [`IrArena`])
//! with zero per-instruction heap allocations. Up to 64 guest GPRs (`u64` masks — ready for
//! 32-GPR MIPS + HI/LO and PowerPC + LR/CTR) and 64 guest FP registers are supported.
//!
//! Virtual registers use `u32` indices ([`VReg`]) so giant functions (> 16k guest instructions)
//! never overflow `u16` while keeping [`IrOp`] compact (`<= 32` bytes, `Copy`).

/// Maximum number of guest general-purpose registers addressable via `u64` masks.
pub const MAX_GUEST_REGS: usize = 64;

/// Maximum number of guest floating-point registers.
pub const MAX_GUEST_FP_REGS: usize = 64;

/// Sentinel indicating an instruction does not belong to any coalesced page group.
pub const NO_PAGE_GROUP: u16 = u16::MAX;

/// Virtual register handle (`u32` to avoid overflow on giant functions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);

impl VReg {
    /// Sentinel representing an absent / unused virtual register operand or destination.
    pub const NONE: VReg = VReg(u32::MAX);

    #[inline(always)]
    pub const fn is_none(self) -> bool {
        self.0 == u32::MAX
    }

    #[inline(always)]
    pub const fn is_some(self) -> bool {
        self.0 != u32::MAX
    }

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Guest general-purpose register index (`0..64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GuestReg(pub u8);

impl GuestReg {
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline(always)]
    pub const fn is_valid(self) -> bool {
        (self.0 as usize) < MAX_GUEST_REGS
    }

    #[inline(always)]
    pub const fn bit(self) -> u64 {
        if (self.0 as usize) < MAX_GUEST_REGS {
            1u64 << self.0
        } else {
            0
        }
    }
}

/// Operand or memory-access bit width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrWidth {
    W8 = 0,
    W16 = 1,
    W32 = 2,
    W64 = 3,
}

impl IrWidth {
    #[inline(always)]
    pub const fn bytes(self) -> u32 {
        match self {
            IrWidth::W8 => 1,
            IrWidth::W16 => 2,
            IrWidth::W32 => 4,
            IrWidth::W64 => 8,
        }
    }

    #[inline(always)]
    pub const fn bits(self) -> u32 {
        self.bytes() * 8
    }

    #[inline(always)]
    pub const fn mask(self) -> u64 {
        match self {
            IrWidth::W8 => 0xFF,
            IrWidth::W16 => 0xFFFF,
            IrWidth::W32 => 0xFFFF_FFFF,
            IrWidth::W64 => u64::MAX,
        }
    }
}

/// Bitmask over condition flags (`N`, `Z`, `C`, `V`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FlagMask(pub u8);

impl FlagMask {
    pub const NONE: FlagMask = FlagMask(0);
    pub const N: FlagMask = FlagMask(1);
    pub const Z: FlagMask = FlagMask(2);
    pub const C: FlagMask = FlagMask(4);
    pub const V: FlagMask = FlagMask(8);
    pub const NZ: FlagMask = FlagMask(Self::N.0 | Self::Z.0);
    pub const NZC: FlagMask = FlagMask(Self::N.0 | Self::Z.0 | Self::C.0);
    pub const NZCV: FlagMask = FlagMask(Self::N.0 | Self::Z.0 | Self::C.0 | Self::V.0);

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub const fn contains(self, other: FlagMask) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline(always)]
    pub const fn union(self, other: FlagMask) -> FlagMask {
        FlagMask(self.0 | other.0)
    }

    #[inline(always)]
    pub const fn remove(self, other: FlagMask) -> FlagMask {
        FlagMask(self.0 & !other.0)
    }

    #[inline(always)]
    pub const fn intersects(self, other: FlagMask) -> bool {
        (self.0 & other.0) != 0
    }
}

/// Condition code for conditional selects and branches (ARM / generic NZCV encoding).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrCond {
    Eq = 0,
    Ne = 1,
    Cs = 2,
    Cc = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
    Al = 14,
}

impl IrCond {
    #[inline(always)]
    pub const fn from_u32(val: u32) -> Option<Self> {
        match val {
            0 => Some(IrCond::Eq),
            1 => Some(IrCond::Ne),
            2 => Some(IrCond::Cs),
            3 => Some(IrCond::Cc),
            4 => Some(IrCond::Mi),
            5 => Some(IrCond::Pl),
            6 => Some(IrCond::Vs),
            7 => Some(IrCond::Vc),
            8 => Some(IrCond::Hi),
            9 => Some(IrCond::Ls),
            10 => Some(IrCond::Ge),
            11 => Some(IrCond::Lt),
            12 => Some(IrCond::Gt),
            13 => Some(IrCond::Le),
            14 => Some(IrCond::Al),
            _ => None,
        }
    }

    #[inline(always)]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    /// Returns the negated condition code. `IrCond::Al` has no `Nv` counterpart and returns `Al`.
    #[inline(always)]
    pub const fn invert(self) -> Self {
        match self {
            IrCond::Eq => IrCond::Ne,
            IrCond::Ne => IrCond::Eq,
            IrCond::Cs => IrCond::Cc,
            IrCond::Cc => IrCond::Cs,
            IrCond::Mi => IrCond::Pl,
            IrCond::Pl => IrCond::Mi,
            IrCond::Vs => IrCond::Vc,
            IrCond::Vc => IrCond::Vs,
            IrCond::Hi => IrCond::Ls,
            IrCond::Ls => IrCond::Hi,
            IrCond::Ge => IrCond::Lt,
            IrCond::Lt => IrCond::Ge,
            IrCond::Gt => IrCond::Le,
            IrCond::Le => IrCond::Gt,
            IrCond::Al => IrCond::Al,
        }
    }

    #[inline(always)]
    pub const fn reads_flags(self) -> FlagMask {
        match self {
            IrCond::Eq | IrCond::Ne => FlagMask::Z,
            IrCond::Cs | IrCond::Cc => FlagMask::C,
            IrCond::Mi | IrCond::Pl => FlagMask::N,
            IrCond::Vs | IrCond::Vc => FlagMask::V,
            IrCond::Hi | IrCond::Ls => FlagMask(FlagMask::Z.0 | FlagMask::C.0),
            IrCond::Ge | IrCond::Lt => FlagMask(FlagMask::N.0 | FlagMask::V.0),
            IrCond::Gt | IrCond::Le => FlagMask(FlagMask::N.0 | FlagMask::Z.0 | FlagMask::V.0),
            IrCond::Al => FlagMask::NONE,
        }
    }
}

/// Integer ALU operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AluOp {
    Add,
    Sub,
    Rsb,
    Adc,
    Sbc,
    Rsc,
    And,
    Or,
    Xor,
    Bic,
    Mul,
    Not,
    Neg,
    Cmp,
    Cmn,
    Test,
    Teq,
}

impl AluOp {
    #[inline(always)]
    pub const fn reads_carry(self) -> bool {
        matches!(self, AluOp::Adc | AluOp::Sbc | AluOp::Rsc)
    }

    #[inline(always)]
    pub const fn is_compare(self) -> bool {
        matches!(self, AluOp::Cmp | AluOp::Cmn | AluOp::Test | AluOp::Teq)
    }

    #[inline(always)]
    pub const fn is_unary(self) -> bool {
        matches!(self, AluOp::Not | AluOp::Neg)
    }

    #[inline(always)]
    pub const fn is_logical(self) -> bool {
        matches!(
            self,
            AluOp::And
                | AluOp::Or
                | AluOp::Xor
                | AluOp::Bic
                | AluOp::Not
                | AluOp::Test
                | AluOp::Teq
        )
    }

    #[inline(always)]
    pub const fn is_commutative(self) -> bool {
        matches!(
            self,
            AluOp::Add
                | AluOp::Adc
                | AluOp::And
                | AluOp::Or
                | AluOp::Xor
                | AluOp::Mul
                | AluOp::Cmn
                | AluOp::Test
                | AluOp::Teq
        )
    }

    #[inline(always)]
    pub const fn to_fused(self) -> Option<FusedAluOp> {
        match self {
            AluOp::Add => Some(FusedAluOp::Add),
            AluOp::Sub => Some(FusedAluOp::Sub),
            AluOp::And => Some(FusedAluOp::And),
            AluOp::Or => Some(FusedAluOp::Or),
            AluOp::Xor => Some(FusedAluOp::Xor),
            AluOp::Cmp => Some(FusedAluOp::Cmp),
            _ => None,
        }
    }
}

/// Memory-operand ALU operation produced by [`IrOp::LoadFusedAlu`] in unmasked fastmem mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FusedAluOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Cmp,
}

/// Bit-shift / rotate kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

/// Saturating arithmetic operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SatOp {
    QAdd,
    QSub,
    QDAdd,
    QDSub,
    SSat,
    USat,
}

/// Binary floating-point operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FpBinOp {
    Add,
    Sub,
    Mul,
    Div,
    NMul,
}

/// Unary floating-point operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FpUnaryOp {
    Mov,
    Abs,
    Neg,
    Sqrt,
    /// PowerPC negation: flips sign bit on finite/Inf/zero values, leaves NaN bits unchanged.
    PpcNeg,
}

/// Fused/non-fused floating-point multiply-accumulate kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FpMlaOp {
    Mla,
    Mls,
    NMla,
    NMls,
    /// IEEE-754 single-rounding `f64` fused multiply-add: `fma(lhs, rhs, acc)`.
    Fma,
    /// IEEE-754 single-rounding `f64` fused multiply-subtract: `fma(lhs, rhs, -acc)`.
    Fms,
    /// Exact single-rounding single-precision FMA (`f64` inputs -> single rounding to `f32` -> `f64`).
    FmaS,
    /// Exact single-rounding single-precision FMS (`f64` inputs -> single rounding to `f32` -> `f64`).
    FmsS,
}

/// Floating-point <-> floating-point / integer conversion kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FpCvtKind {
    F32ToF64,
    F64ToF32,
    F32ToS32,
    F32ToU32,
    F64ToS32,
    F64ToU32,
    S32ToF32,
    U32ToF32,
    S32ToF64,
    U32ToF64,
    /// Single-op `f64 -> f32 -> f64` rounding, bit-exact with `F64ToF32` followed by `F32ToF64`.
    RoundF32,
    /// Gekko/Broadway 25-bit mantissa rounding for `frC` before single-precision multiplies/FMAs.
    Force25Bit,
}

/// PowerPC helper callback kind invoked via [`IrOp::PpcHelper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PpcHelperKind {
    PsqLoad = 0,
    PsqStore = 1,
    Fres = 2,
    Frsqrte = 3,
    Dcbz = 4,
    SoftFma = 5,
}

/// Flat micro-IR instruction. Kept `Copy` and `<= 32` bytes for cache-friendly arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrOp {
    // --- Guest state ---
    ReadGuestGpr { dst: VReg, reg: GuestReg },
    WriteGuestGpr { reg: GuestReg, src: VReg },
    ReadGuestFp { dst: VReg, reg: u8, double: bool },
    WriteGuestFp { reg: u8, src: VReg, double: bool },
    ReadGuestFlags { dst: VReg },
    WriteGuestFlags { src: VReg, mask: FlagMask },
    ReadGuestQ { dst: VReg },
    WriteGuestQ { src: VReg },
    ReadGuestGe { dst: VReg },
    WriteGuestGe { src: VReg },
    ReadGuestTls { dst: VReg },
    ReadGuestFpscr { dst: VReg },
    WriteGuestFpscr { src: VReg },
    WriteGuestThumb { thumb: bool },

    // --- Constants & dataflow ---
    Const { dst: VReg, val: u64, width: IrWidth },
    Copy { dst: VReg, src: VReg, width: IrWidth },
    Select { dst: VReg, cond: IrCond, true_val: VReg, false_val: VReg, width: IrWidth },

    // --- Integer ALU / Mul / Div / Shifts / Bit ---
    Alu { dst: VReg, op: AluOp, lhs: VReg, rhs: VReg, width: IrWidth, set_flags: FlagMask },
    AluImm { dst: VReg, op: AluOp, lhs: VReg, imm: i32, width: IrWidth, set_flags: FlagMask },
    /// When `acc_lo`/`acc_hi` are `VReg::NONE`, pure multiply; otherwise multiply-accumulate.
    MulWide {
        dst_lo: VReg,
        dst_hi: VReg,
        lhs: VReg,
        rhs: VReg,
        acc_lo: VReg,
        acc_hi: VReg,
        signed: bool,
        set_flags: FlagMask,
    },
    Div { dst_q: VReg, dst_r: VReg, lhs: VReg, rhs: VReg, signed: bool, width: IrWidth },
    Shift {
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: VReg,
        width: IrWidth,
        set_flags: FlagMask,
    },
    ShiftImm {
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: u8,
        width: IrWidth,
        set_flags: FlagMask,
    },
    /// ARM register-shifted carry semantics, including `amount >= 32` and `amount == 0` preserving `C`.
    ShiftCarry {
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: VReg,
        width: IrWidth,
        set_flags: FlagMask,
    },
    Rrx { dst: VReg, src: VReg, width: IrWidth, set_flags: FlagMask },
    Clz { dst: VReg, src: VReg, width: IrWidth },
    Bswap { dst: VReg, src: VReg, width: IrWidth },
    Rev16 { dst: VReg, src: VReg },
    RevSh { dst: VReg, src: VReg },
    Extend { dst: VReg, src: VReg, from: IrWidth, to: IrWidth, signed: bool },
    BitExtract { dst: VReg, src: VReg, lsb: u8, width: u8, signed: bool },
    BitInsert { dst: VReg, dst_in: VReg, src: VReg, lsb: u8, width: u8 },
    /// For `QAdd`/`QSub`/`QDAdd`/`QDSub`, `lhs` & `rhs` are operands; for `SSat`/`USat`,
    /// `lhs` is input, `rhs` is `VReg::NONE`, and `width_bits` is `1..=32`.
    Saturate { dst: VReg, op: SatOp, lhs: VReg, rhs: VReg, width_bits: u8 },
    Pkh { dst: VReg, lhs: VReg, rhs: VReg, tb: bool, shift: u8 },
    SetCarry { val: bool },

    // --- Memory ---
    Load {
        dst: VReg,
        base: VReg,
        disp: i32,
        width: IrWidth,
        signed: bool,
        big_endian: bool,
        page_group: u16,
    },
    Store {
        base: VReg,
        disp: i32,
        src: VReg,
        width: IrWidth,
        big_endian: bool,
        page_group: u16,
    },
    /// Unmasked-fastmem fused load-ALU operation (`acc op [base + disp]`).
    LoadFusedAlu {
        dst: VReg,
        op: FusedAluOp,
        acc: VReg,
        base: VReg,
        disp: i32,
        width: IrWidth,
        set_flags: FlagMask,
    },
    LoadFp {
        dst: VReg,
        base: VReg,
        disp: i32,
        double: bool,
        big_endian: bool,
        page_group: u16,
    },
    StoreFp {
        base: VReg,
        disp: i32,
        src: VReg,
        double: bool,
        big_endian: bool,
        page_group: u16,
    },
    /// PowerPC paired-single load (`psq_l`/`psq_lu`/`psq_lx`/`psq_lux`).
    /// Fast path executes inline when `GQR[gqr_idx].LD_TYPE == 0` (float);
    /// non-zero types invoke the shared `PsqLoadQuant` runtime stub.
    PpcPsqLoad {
        dst0: VReg,
        dst1: VReg,
        base: VReg,
        disp: i32,
        w: bool,
        gqr_idx: u8,
    },
    /// PowerPC paired-single store (`psq_st`/`psq_stu`/`psq_stx`/`psq_stux`).
    /// Fast path executes inline when `GQR[gqr_idx].ST_TYPE == 0` (float);
    /// non-zero types invoke the shared `PsqStoreQuant` runtime stub.
    /// `src1` is `VReg::NONE` when `w == true`.
    PpcPsqStore {
        src0: VReg,
        src1: VReg,
        base: VReg,
        disp: i32,
        w: bool,
        gqr_idx: u8,
    },

    // --- Floating-point ---
    FpBin { dst: VReg, op: FpBinOp, lhs: VReg, rhs: VReg, double: bool },
    FpUnary { dst: VReg, op: FpUnaryOp, src: VReg, double: bool },
    FpMla { dst: VReg, op: FpMlaOp, acc: VReg, lhs: VReg, rhs: VReg, double: bool },
    /// When `rhs == VReg::NONE`, compares `lhs` against `+0.0`.
    FpCmp { lhs: VReg, rhs: VReg, double: bool, quiet: bool },
    FpCvt { dst: VReg, src: VReg, kind: FpCvtKind },
    FpFromGpr { dst: VReg, src_lo: VReg, src_hi: VReg, double: bool },
    GprFromFp { dst_lo: VReg, dst_hi: VReg, src: VReg, double: bool },

    // --- Runtime & control ---
    BudgetCheck { guest_pc: u32, count: u32 },
    StaleCheck { guest_pc: u32 },
    ArmMediaParallel { guest_pc: u32, opcode: u32 },
    ArmVfpVectorGuard { guest_pc: u32, opcode: u32 },
    ArmVfpToInt { guest_pc: u32, opcode: u32 },
    PpcHelper { kind: PpcHelperKind, arg0: VReg, arg1: VReg, imm: u32 },
    Interpret { guest_pc: u32, opcode: u32 },
    Svc { next_pc: u32, imm: u32 },
    Branch { target_block: u32 },
    BranchCond { cond: IrCond, target_block: u32, fallthrough_block: u32 },
    CallDirect {
        target_key: u32,
        link_pc: u32,
        caller_thumb: bool,
        callee_thumb: bool,
        callee_kills_flags: bool,
    },
    TailJumpDirect { target_key: u32, target_thumb: bool },
    CallIndirect { target: VReg, link_pc: u32, caller_thumb: bool },
    JumpIndirect { target: VReg },
    /// Resets the host stack frame back to `enter_rsp` and `ctx.depth = 0`,
    /// then performs an indirect jump (used for PPC32 `rfi` context switches).
    ResetJumpIndirect { target: VReg },
    /// Yields back to the host with `EXIT_BUDGET` and `ctx.pc = guest_pc`.
    Yield { guest_pc: u32 },
    Return { target: VReg },
    /// Clears the local exclusive monitor (`ctx.exclusive = 0`).
    ClearExclusive,
    /// Arms the local exclusive monitor (`ctx.exclusive = 1; ctx.exclusive_address = addr`).
    SetExclusive { addr: VReg },
    /// Tests `(ctx.exclusive != 0 && ctx.exclusive_address == addr)`, always clears
    /// `ctx.exclusive = 0`, and writes `1` (matched) or `0` (failed) to `dst` (`W32`).
    /// Must never modify guest `CPSR.NZCV`.
    CheckAndClearExclusive { dst: VReg, addr: VReg },
    /// Branches without reading or modifying guest `CPSR.NZCV`.
    /// Jumps to `target_block` when `(!invert && src == 0) || (invert && src != 0)`.
    BranchZero {
        src: VReg,
        invert: bool,
        width: IrWidth,
        target_block: u32,
        fallthrough_block: u32,
    },
    Nop,
}

impl IrOp {
    /// Returns up to two destination [`VReg`]s defined by this op (`VReg::NONE` if absent).
    #[inline]
    pub const fn def_vregs(&self) -> [VReg; 2] {
        match *self {
            IrOp::ReadGuestGpr { dst, .. }
            | IrOp::ReadGuestFp { dst, .. }
            | IrOp::ReadGuestFlags { dst }
            | IrOp::ReadGuestQ { dst }
            | IrOp::ReadGuestGe { dst }
            | IrOp::ReadGuestTls { dst }
            | IrOp::ReadGuestFpscr { dst }
            | IrOp::Const { dst, .. }
            | IrOp::Copy { dst, .. }
            | IrOp::Select { dst, .. }
            | IrOp::Alu { dst, .. }
            | IrOp::AluImm { dst, .. }
            | IrOp::Shift { dst, .. }
            | IrOp::ShiftImm { dst, .. }
            | IrOp::ShiftCarry { dst, .. }
            | IrOp::Rrx { dst, .. }
            | IrOp::Clz { dst, .. }
            | IrOp::Bswap { dst, .. }
            | IrOp::Rev16 { dst, .. }
            | IrOp::RevSh { dst, .. }
            | IrOp::Extend { dst, .. }
            | IrOp::BitExtract { dst, .. }
            | IrOp::BitInsert { dst, .. }
            | IrOp::Saturate { dst, .. }
            | IrOp::Pkh { dst, .. }
            | IrOp::Load { dst, .. }
            | IrOp::LoadFusedAlu { dst, .. }
            | IrOp::LoadFp { dst, .. }
            | IrOp::FpBin { dst, .. }
            | IrOp::FpUnary { dst, .. }
            | IrOp::FpMla { dst, .. }
            | IrOp::FpCvt { dst, .. }
            | IrOp::FpFromGpr { dst, .. }
            | IrOp::CheckAndClearExclusive { dst, .. } => [dst, VReg::NONE],
            IrOp::MulWide { dst_lo, dst_hi, .. } => [dst_lo, dst_hi],
            IrOp::Div { dst_q, dst_r, .. } => [dst_q, dst_r],
            IrOp::GprFromFp { dst_lo, dst_hi, .. } => [dst_lo, dst_hi],
            IrOp::PpcPsqLoad { dst0, dst1, .. } => [dst0, dst1],
            IrOp::WriteGuestGpr { .. }
            | IrOp::WriteGuestFp { .. }
            | IrOp::WriteGuestFlags { .. }
            | IrOp::WriteGuestQ { .. }
            | IrOp::WriteGuestGe { .. }
            | IrOp::WriteGuestFpscr { .. }
            | IrOp::WriteGuestThumb { .. }
            | IrOp::SetCarry { .. }
            | IrOp::Store { .. }
            | IrOp::StoreFp { .. }
            | IrOp::PpcPsqStore { .. }
            | IrOp::FpCmp { .. }
            | IrOp::BudgetCheck { .. }
            | IrOp::StaleCheck { .. }
            | IrOp::ArmMediaParallel { .. }
            | IrOp::ArmVfpVectorGuard { .. }
            | IrOp::ArmVfpToInt { .. }
            | IrOp::PpcHelper { .. }
            | IrOp::Interpret { .. }
            | IrOp::Svc { .. }
            | IrOp::Yield { .. }
            | IrOp::Branch { .. }
            | IrOp::BranchCond { .. }
            | IrOp::CallDirect { .. }
            | IrOp::TailJumpDirect { .. }
            | IrOp::CallIndirect { .. }
            | IrOp::JumpIndirect { .. }
            | IrOp::ResetJumpIndirect { .. }
            | IrOp::Return { .. }
            | IrOp::ClearExclusive
            | IrOp::SetExclusive { .. }
            | IrOp::BranchZero { .. }
            | IrOp::Nop => [VReg::NONE, VReg::NONE],
        }
    }

    /// Returns up to four source [`VReg`]s read by this op (`VReg::NONE` if absent).
    #[inline]
    pub const fn use_vregs(&self) -> [VReg; 4] {
        match *self {
            IrOp::WriteGuestGpr { src, .. }
            | IrOp::WriteGuestFp { src, .. }
            | IrOp::WriteGuestFlags { src, .. }
            | IrOp::WriteGuestQ { src }
            | IrOp::WriteGuestGe { src }
            | IrOp::WriteGuestFpscr { src }
            | IrOp::Copy { src, .. }
            | IrOp::ShiftImm { src, .. }
            | IrOp::Rrx { src, .. }
            | IrOp::Clz { src, .. }
            | IrOp::Bswap { src, .. }
            | IrOp::Rev16 { src, .. }
            | IrOp::RevSh { src, .. }
            | IrOp::Extend { src, .. }
            | IrOp::BitExtract { src, .. }
            | IrOp::FpUnary { src, .. }
            | IrOp::FpCvt { src, .. }
            | IrOp::GprFromFp { src, .. } => [src, VReg::NONE, VReg::NONE, VReg::NONE],
            IrOp::AluImm { lhs, .. } => [lhs, VReg::NONE, VReg::NONE, VReg::NONE],
            IrOp::Load { base, .. }
            | IrOp::LoadFp { base, .. }
            | IrOp::PpcPsqLoad { base, .. } => [base, VReg::NONE, VReg::NONE, VReg::NONE],
            IrOp::CallIndirect { target, .. }
            | IrOp::JumpIndirect { target }
            | IrOp::ResetJumpIndirect { target }
            | IrOp::Return { target } => [target, VReg::NONE, VReg::NONE, VReg::NONE],
            IrOp::SetExclusive { addr } | IrOp::CheckAndClearExclusive { addr, .. } => {
                [addr, VReg::NONE, VReg::NONE, VReg::NONE]
            }
            IrOp::BranchZero { src, .. } => [src, VReg::NONE, VReg::NONE, VReg::NONE],
            IrOp::Select { true_val, false_val, .. } => {
                [true_val, false_val, VReg::NONE, VReg::NONE]
            }
            IrOp::Alu { lhs, rhs, .. }
            | IrOp::Div { lhs, rhs, .. }
            | IrOp::Saturate { lhs, rhs, .. }
            | IrOp::Pkh { lhs, rhs, .. }
            | IrOp::FpBin { lhs, rhs, .. }
            | IrOp::FpCmp { lhs, rhs, .. } => [lhs, rhs, VReg::NONE, VReg::NONE],
            IrOp::Shift { src, amount, .. } | IrOp::ShiftCarry { src, amount, .. } => {
                [src, amount, VReg::NONE, VReg::NONE]
            }
            IrOp::BitInsert { dst_in, src, .. } => [dst_in, src, VReg::NONE, VReg::NONE],
            IrOp::PpcHelper { arg0, arg1, .. } => [arg0, arg1, VReg::NONE, VReg::NONE],
            IrOp::Store { base, src, .. } | IrOp::StoreFp { base, src, .. } => {
                [base, src, VReg::NONE, VReg::NONE]
            }
            IrOp::PpcPsqStore { base, src0, src1, .. } => [base, src0, src1, VReg::NONE],
            IrOp::LoadFusedAlu { acc, base, .. } => [acc, base, VReg::NONE, VReg::NONE],
            IrOp::FpFromGpr { src_lo, src_hi, .. } => [src_lo, src_hi, VReg::NONE, VReg::NONE],
            IrOp::FpMla { acc, lhs, rhs, .. } => [acc, lhs, rhs, VReg::NONE],
            IrOp::MulWide { lhs, rhs, acc_lo, acc_hi, .. } => [lhs, rhs, acc_lo, acc_hi],
            IrOp::ReadGuestGpr { .. }
            | IrOp::ReadGuestFp { .. }
            | IrOp::ReadGuestFlags { .. }
            | IrOp::ReadGuestQ { .. }
            | IrOp::ReadGuestGe { .. }
            | IrOp::ReadGuestTls { .. }
            | IrOp::ReadGuestFpscr { .. }
            | IrOp::WriteGuestThumb { .. }
            | IrOp::Const { .. }
            | IrOp::SetCarry { .. }
            | IrOp::BudgetCheck { .. }
            | IrOp::StaleCheck { .. }
            | IrOp::ArmMediaParallel { .. }
            | IrOp::ArmVfpVectorGuard { .. }
            | IrOp::ArmVfpToInt { .. }
            | IrOp::Interpret { .. }
            | IrOp::Svc { .. }
            | IrOp::Yield { .. }
            | IrOp::Branch { .. }
            | IrOp::BranchCond { .. }
            | IrOp::CallDirect { .. }
            | IrOp::TailJumpDirect { .. }
            | IrOp::ClearExclusive
            | IrOp::Nop => [VReg::NONE, VReg::NONE, VReg::NONE, VReg::NONE],
        }
    }

    /// Rewrites every used [`VReg`] in place via `f`.
    #[inline]
    pub fn map_uses(&mut self, mut f: impl FnMut(VReg) -> VReg) {
        let remap = |v: &mut VReg, f: &mut dyn FnMut(VReg) -> VReg| {
            if v.is_some() {
                *v = f(*v);
            }
        };
        match self {
            IrOp::WriteGuestGpr { src, .. }
            | IrOp::WriteGuestFp { src, .. }
            | IrOp::WriteGuestFlags { src, .. }
            | IrOp::WriteGuestQ { src }
            | IrOp::WriteGuestGe { src }
            | IrOp::WriteGuestFpscr { src }
            | IrOp::Copy { src, .. }
            | IrOp::ShiftImm { src, .. }
            | IrOp::Rrx { src, .. }
            | IrOp::Clz { src, .. }
            | IrOp::Bswap { src, .. }
            | IrOp::Rev16 { src, .. }
            | IrOp::RevSh { src, .. }
            | IrOp::Extend { src, .. }
            | IrOp::BitExtract { src, .. }
            | IrOp::FpUnary { src, .. }
            | IrOp::FpCvt { src, .. }
            | IrOp::GprFromFp { src, .. } => remap(src, &mut f),
            IrOp::AluImm { lhs, .. } => remap(lhs, &mut f),
            IrOp::Load { base, .. }
            | IrOp::LoadFp { base, .. }
            | IrOp::PpcPsqLoad { base, .. } => remap(base, &mut f),
            IrOp::CallIndirect { target, .. }
            | IrOp::JumpIndirect { target }
            | IrOp::ResetJumpIndirect { target }
            | IrOp::Return { target } => remap(target, &mut f),
            IrOp::SetExclusive { addr } | IrOp::CheckAndClearExclusive { addr, .. } => {
                remap(addr, &mut f)
            }
            IrOp::BranchZero { src, .. } => remap(src, &mut f),
            IrOp::Select { true_val, false_val, .. } => {
                remap(true_val, &mut f);
                remap(false_val, &mut f);
            }
            IrOp::Alu { lhs, rhs, .. }
            | IrOp::Div { lhs, rhs, .. }
            | IrOp::Saturate { lhs, rhs, .. }
            | IrOp::Pkh { lhs, rhs, .. }
            | IrOp::FpBin { lhs, rhs, .. }
            | IrOp::FpCmp { lhs, rhs, .. } => {
                remap(lhs, &mut f);
                remap(rhs, &mut f);
            }
            IrOp::Shift { src, amount, .. } | IrOp::ShiftCarry { src, amount, .. } => {
                remap(src, &mut f);
                remap(amount, &mut f);
            }
            IrOp::BitInsert { dst_in, src, .. } => {
                remap(dst_in, &mut f);
                remap(src, &mut f);
            }
            IrOp::PpcHelper { arg0, arg1, .. } => {
                remap(arg0, &mut f);
                remap(arg1, &mut f);
            }
            IrOp::Store { base, src, .. } | IrOp::StoreFp { base, src, .. } => {
                remap(base, &mut f);
                remap(src, &mut f);
            }
            IrOp::PpcPsqStore { base, src0, src1, .. } => {
                remap(base, &mut f);
                remap(src0, &mut f);
                remap(src1, &mut f);
            }
            IrOp::LoadFusedAlu { acc, base, .. } => {
                remap(acc, &mut f);
                remap(base, &mut f);
            }
            IrOp::FpFromGpr { src_lo, src_hi, .. } => {
                remap(src_lo, &mut f);
                remap(src_hi, &mut f);
            }
            IrOp::FpMla { acc, lhs, rhs, .. } => {
                remap(acc, &mut f);
                remap(lhs, &mut f);
                remap(rhs, &mut f);
            }
            IrOp::MulWide { lhs, rhs, acc_lo, acc_hi, .. } => {
                remap(lhs, &mut f);
                remap(rhs, &mut f);
                remap(acc_lo, &mut f);
                remap(acc_hi, &mut f);
            }
            IrOp::ReadGuestGpr { .. }
            | IrOp::ReadGuestFp { .. }
            | IrOp::ReadGuestFlags { .. }
            | IrOp::ReadGuestQ { .. }
            | IrOp::ReadGuestGe { .. }
            | IrOp::ReadGuestTls { .. }
            | IrOp::ReadGuestFpscr { .. }
            | IrOp::WriteGuestThumb { .. }
            | IrOp::Const { .. }
            | IrOp::SetCarry { .. }
            | IrOp::BudgetCheck { .. }
            | IrOp::StaleCheck { .. }
            | IrOp::ArmMediaParallel { .. }
            | IrOp::ArmVfpVectorGuard { .. }
            | IrOp::ArmVfpToInt { .. }
            | IrOp::Interpret { .. }
            | IrOp::Svc { .. }
            | IrOp::Yield { .. }
            | IrOp::Branch { .. }
            | IrOp::BranchCond { .. }
            | IrOp::CallDirect { .. }
            | IrOp::TailJumpDirect { .. }
            | IrOp::ClearExclusive
            | IrOp::Nop => {}
        }
    }

    /// Returns the integer width produced by this op when well-defined.
    #[inline]
    pub const fn def_width(&self) -> Option<IrWidth> {
        match *self {
            IrOp::Const { width, .. }
            | IrOp::Copy { width, .. }
            | IrOp::Select { width, .. }
            | IrOp::Alu { width, .. }
            | IrOp::AluImm { width, .. }
            | IrOp::Shift { width, .. }
            | IrOp::ShiftImm { width, .. }
            | IrOp::ShiftCarry { width, .. }
            | IrOp::Rrx { width, .. }
            | IrOp::Clz { width, .. }
            | IrOp::Bswap { width, .. }
            | IrOp::Load { width, .. }
            | IrOp::LoadFusedAlu { width, .. } => Some(width),
            IrOp::Extend { to, .. } => Some(to),
            IrOp::Rev16 { .. }
            | IrOp::RevSh { .. }
            | IrOp::Pkh { .. }
            | IrOp::ReadGuestFlags { .. }
            | IrOp::ReadGuestQ { .. }
            | IrOp::ReadGuestGe { .. }
            | IrOp::ReadGuestTls { .. }
            | IrOp::ReadGuestFpscr { .. }
            | IrOp::CheckAndClearExclusive { .. } => Some(IrWidth::W32),
            _ => None,
        }
    }

    /// Returns `true` if this op ends a basic block's control flow.
    #[inline]
    pub const fn is_terminator(&self) -> bool {
        matches!(
            self,
            IrOp::Branch { .. }
                | IrOp::BranchCond { .. }
                | IrOp::BranchZero { .. }
                | IrOp::TailJumpDirect { .. }
                | IrOp::JumpIndirect { .. }
                | IrOp::ResetJumpIndirect { .. }
                | IrOp::Yield { .. }
                | IrOp::Return { .. }
                | IrOp::Svc { .. }
                | IrOp::Interpret { .. }
        )
    }

    /// Returns `true` if this op has observable effects beyond its `def_vregs()`
    /// (memory access, guest state mutation, requested flag updates, saturation sticky `Q`,
    /// runtime checks, calls, or control flow).
    #[inline]
    pub const fn has_side_effects(&self) -> bool {
        match *self {
            IrOp::Alu { set_flags, .. }
            | IrOp::AluImm { set_flags, .. }
            | IrOp::MulWide { set_flags, .. }
            | IrOp::Shift { set_flags, .. }
            | IrOp::ShiftImm { set_flags, .. }
            | IrOp::ShiftCarry { set_flags, .. }
            | IrOp::Rrx { set_flags, .. } => !set_flags.is_empty(),
            IrOp::ReadGuestGpr { .. }
            | IrOp::ReadGuestFp { .. }
            | IrOp::ReadGuestFlags { .. }
            | IrOp::ReadGuestQ { .. }
            | IrOp::ReadGuestGe { .. }
            | IrOp::ReadGuestTls { .. }
            | IrOp::ReadGuestFpscr { .. }
            | IrOp::Const { .. }
            | IrOp::Copy { .. }
            | IrOp::Select { .. }
            | IrOp::Div { .. }
            | IrOp::Clz { .. }
            | IrOp::Bswap { .. }
            | IrOp::Rev16 { .. }
            | IrOp::RevSh { .. }
            | IrOp::Extend { .. }
            | IrOp::BitExtract { .. }
            | IrOp::BitInsert { .. }
            | IrOp::Pkh { .. }
            | IrOp::FpBin { .. }
            | IrOp::FpUnary { .. }
            | IrOp::FpMla { .. }
            | IrOp::FpCvt { .. }
            | IrOp::FpFromGpr { .. }
            | IrOp::GprFromFp { .. }
            | IrOp::Nop => false,
            // Memory reads are kept conservative to avoid dropping MMIO side effects.
            IrOp::Load { .. }
            | IrOp::LoadFp { .. }
            | IrOp::LoadFusedAlu { .. }
            | IrOp::PpcPsqLoad { .. }
            | IrOp::Store { .. }
            | IrOp::StoreFp { .. }
            | IrOp::PpcPsqStore { .. }
            | IrOp::Saturate { .. }
            | IrOp::WriteGuestGpr { .. }
            | IrOp::WriteGuestFp { .. }
            | IrOp::WriteGuestFlags { .. }
            | IrOp::WriteGuestQ { .. }
            | IrOp::WriteGuestGe { .. }
            | IrOp::WriteGuestFpscr { .. }
            | IrOp::WriteGuestThumb { .. }
            | IrOp::SetCarry { .. }
            | IrOp::FpCmp { .. }
            | IrOp::BudgetCheck { .. }
            | IrOp::StaleCheck { .. }
            | IrOp::ArmMediaParallel { .. }
            | IrOp::ArmVfpVectorGuard { .. }
            | IrOp::ArmVfpToInt { .. }
            | IrOp::PpcHelper { .. }
            | IrOp::Interpret { .. }
            | IrOp::Svc { .. }
            | IrOp::Yield { .. }
            | IrOp::Branch { .. }
            | IrOp::BranchCond { .. }
            | IrOp::BranchZero { .. }
            | IrOp::ClearExclusive
            | IrOp::SetExclusive { .. }
            | IrOp::CheckAndClearExclusive { .. }
            | IrOp::CallDirect { .. }
            | IrOp::TailJumpDirect { .. }
            | IrOp::CallIndirect { .. }
            | IrOp::JumpIndirect { .. }
            | IrOp::ResetJumpIndirect { .. }
            | IrOp::Return { .. } => true,
        }
    }

    /// Returns `true` if memory accesses may not be reordered or coalesced across this op.
    #[inline]
    pub const fn is_mem_barrier(&self) -> bool {
        matches!(
            self,
            IrOp::Store { .. }
                | IrOp::StoreFp { .. }
                | IrOp::PpcPsqStore { .. }
                | IrOp::WriteGuestFpscr { .. }
                | IrOp::BudgetCheck { .. }
                | IrOp::StaleCheck { .. }
                | IrOp::ArmMediaParallel { .. }
                | IrOp::ArmVfpVectorGuard { .. }
                | IrOp::ArmVfpToInt { .. }
                | IrOp::PpcHelper { .. }
                | IrOp::Interpret { .. }
                | IrOp::Svc { .. }
                | IrOp::Branch { .. }
                | IrOp::BranchCond { .. }
                | IrOp::BranchZero { .. }
                | IrOp::ClearExclusive
                | IrOp::SetExclusive { .. }
                | IrOp::CheckAndClearExclusive { .. }
                | IrOp::CallDirect { .. }
                | IrOp::TailJumpDirect { .. }
                | IrOp::CallIndirect { .. }
                | IrOp::JumpIndirect { .. }
                | IrOp::ResetJumpIndirect { .. }
                | IrOp::Yield { .. }
                | IrOp::Return { .. }
        )
    }

    /// Returns the condition flags observed (read) by this op.
    #[inline]
    pub const fn flags_read(&self) -> FlagMask {
        match *self {
            IrOp::ReadGuestFlags { .. } => FlagMask::NZCV,
            IrOp::Select { cond, .. } | IrOp::BranchCond { cond, .. } => cond.reads_flags(),
            IrOp::Alu { op, .. } | IrOp::AluImm { op, .. } => {
                if op.reads_carry() {
                    FlagMask::C
                } else {
                    FlagMask::NONE
                }
            }
            IrOp::Rrx { .. } => FlagMask::C,
            IrOp::Shift { set_flags, .. } | IrOp::ShiftCarry { set_flags, .. } => {
                // Register shift with amount == 0 preserves C rather than replacing it.
                if set_flags.contains(FlagMask::C) {
                    FlagMask::C
                } else {
                    FlagMask::NONE
                }
            }
            IrOp::ShiftImm { amount, set_flags, .. } => {
                if amount == 0 && set_flags.contains(FlagMask::C) {
                    FlagMask::C
                } else {
                    FlagMask::NONE
                }
            }
            IrOp::StaleCheck { .. }
            | IrOp::ArmMediaParallel { .. }
            | IrOp::ArmVfpVectorGuard { .. }
            | IrOp::ArmVfpToInt { .. }
            | IrOp::PpcHelper { .. }
            | IrOp::Interpret { .. }
            | IrOp::Svc { .. }
            | IrOp::TailJumpDirect { .. }
            | IrOp::CallIndirect { .. }
            | IrOp::JumpIndirect { .. }
            | IrOp::ResetJumpIndirect { .. }
            | IrOp::Yield { .. }
            | IrOp::Return { .. } => FlagMask::NZCV,
            IrOp::CallDirect { callee_kills_flags, .. } => {
                if callee_kills_flags {
                    FlagMask::NONE
                } else {
                    FlagMask::NZCV
                }
            }
            _ => FlagMask::NONE,
        }
    }

    /// Returns the condition flags **unconditionally overwritten** by this op.
    ///
    /// Shift ops that preserve `C` when `amount == 0` exclude `C` here so backward
    /// flag liveness stays sound.
    #[inline]
    pub const fn flags_written(&self) -> FlagMask {
        match *self {
            IrOp::WriteGuestFlags { mask, .. } => mask,
            IrOp::Alu { set_flags, .. }
            | IrOp::AluImm { set_flags, .. }
            | IrOp::MulWide { set_flags, .. }
            | IrOp::Rrx { set_flags, .. }
            | IrOp::LoadFusedAlu { set_flags, .. } => set_flags,
            IrOp::Shift { set_flags, .. } | IrOp::ShiftCarry { set_flags, .. } => {
                set_flags.remove(FlagMask::C)
            }
            IrOp::ShiftImm { amount, set_flags, .. } => {
                if amount == 0 {
                    set_flags.remove(FlagMask::C)
                } else {
                    set_flags
                }
            }
            IrOp::SetCarry { .. } => FlagMask::C,
            IrOp::CallDirect { callee_kills_flags, .. } => {
                if callee_kills_flags {
                    FlagMask::NZCV
                } else {
                    FlagMask::NONE
                }
            }
            _ => FlagMask::NONE,
        }
    }
}

/// Metadata describing a coalesced single-page run of `PageTable` memory accesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageGroupInfo {
    pub base: VReg,
    pub min_disp: i32,
    pub span: u16,
    pub is_write: bool,
    pub count: u16,
}

/// Flat basic-block descriptor indexing into [`IrFunction::ops`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrBlock {
    pub id: u32,
    pub guest_pc: u32,
    pub thumb: bool,
    pub op_start: u32,
    pub op_len: u32,
    pub preds_count: u16,
    pub is_loop_header: bool,
}

/// Flat, reusable basic-block IR container for a single compiled guest function.
#[derive(Debug, Default)]
pub struct IrFunction {
    pub ops: Vec<IrOp>,
    pub blocks: Vec<IrBlock>,
    pub page_groups: Vec<PageGroupInfo>,
    pub guest_to_block: Vec<(u32, u32)>,
    pub next_vreg: u32,
    pub entry_guest_pc: u32,
    pub entry_thumb: bool,
    pub func_idx: u32,
    pub is_entry: bool,
}

/// Reusable arena alias for [`IrFunction`].
pub type IrArena = IrFunction;

impl IrFunction {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all blocks, ops, page groups, and metadata while retaining `Vec` capacity.
    pub fn clear(&mut self) {
        self.ops.clear();
        self.blocks.clear();
        self.page_groups.clear();
        self.guest_to_block.clear();
        self.next_vreg = 0;
        self.entry_guest_pc = 0;
        self.entry_thumb = false;
        self.func_idx = 0;
        self.is_entry = false;
    }

    /// Allocates a fresh virtual register index.
    #[inline]
    pub fn alloc_vreg(&mut self) -> VReg {
        let id = self.next_vreg;
        assert!(id < u32::MAX, "IR virtual register overflow");
        self.next_vreg = id + 1;
        VReg(id)
    }

    /// Begins a new basic block at the current end of `self.ops` and returns its block ID.
    #[inline]
    pub fn begin_block(&mut self, guest_pc: u32, thumb: bool) -> u32 {
        let id = self.blocks.len() as u32;
        let op_start = self.ops.len() as u32;
        self.blocks.push(IrBlock {
            id,
            guest_pc,
            thumb,
            op_start,
            op_len: 0,
            preds_count: 0,
            is_loop_header: false,
        });
        self.guest_to_block.push((guest_pc, id));
        id
    }

    /// Appends an instruction to the currently open block.
    #[inline]
    pub fn push_op(&mut self, op: IrOp) {
        self.ops.push(op);
    }

    /// Finalizes `block_id`'s `op_len` from the current length of `self.ops`.
    #[inline]
    pub fn end_block(&mut self, block_id: u32) {
        let b = &mut self.blocks[block_id as usize];
        b.op_len = (self.ops.len() as u32).saturating_sub(b.op_start);
    }

    /// Returns the instruction slice belonging to `block_id`.
    #[inline]
    pub fn block_ops(&self, block_id: u32) -> &[IrOp] {
        let b = &self.blocks[block_id as usize];
        let start = b.op_start as usize;
        &self.ops[start..start + b.op_len as usize]
    }

    /// Returns the mutable instruction slice belonging to `block_id`.
    #[inline]
    pub fn block_ops_mut(&mut self, block_id: u32) -> &mut [IrOp] {
        let b = &self.blocks[block_id as usize];
        let start = b.op_start as usize;
        &mut self.ops[start..start + b.op_len as usize]
    }

    /// Recomputes `preds_count` and `is_loop_header` from block terminators.
    ///
    /// A target block `t <= b` is conservatively marked as a loop header (handles self-loops
    /// and standard backward branches in emission order).
    pub fn compute_preds_and_loops(&mut self) {
        for b in &mut self.blocks {
            b.preds_count = 0;
            b.is_loop_header = false;
        }
        let n = self.blocks.len();
        for b_idx in 0..n {
            let start = self.blocks[b_idx].op_start as usize;
            let len = self.blocks[b_idx].op_len as usize;
            let Some(last) = self.ops[start..start + len]
                .iter()
                .rev()
                .find(|op| !matches!(op, IrOp::Nop))
            else {
                continue;
            };
            match *last {
                IrOp::Branch { target_block } => {
                    if let Some(t) = self.blocks.get_mut(target_block as usize) {
                        t.preds_count = t.preds_count.saturating_add(1);
                        if (target_block as usize) <= b_idx {
                            t.is_loop_header = true;
                        }
                    }
                }
                IrOp::BranchCond { target_block, fallthrough_block, .. }
                | IrOp::BranchZero { target_block, fallthrough_block, .. } => {
                    if let Some(t) = self.blocks.get_mut(target_block as usize) {
                        t.preds_count = t.preds_count.saturating_add(1);
                        if (target_block as usize) <= b_idx {
                            t.is_loop_header = true;
                        }
                    }
                    if let Some(f) = self.blocks.get_mut(fallthrough_block as usize) {
                        f.preds_count = f.preds_count.saturating_add(1);
                        if (fallthrough_block as usize) <= b_idx {
                            f.is_loop_header = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Validates structural invariants of `func` after lifting or optimization.
pub fn verify_ir(func: &IrFunction) -> Result<(), String> {
    let n_blocks = func.blocks.len();
    let n_ops = func.ops.len();
    let n_groups = func.page_groups.len();

    for &(guest_pc, block_id) in &func.guest_to_block {
        if block_id as usize >= n_blocks {
            return Err(format!(
                "guest_to_block entry 0x{guest_pc:08X} -> block {block_id} out of range ({n_blocks})"
            ));
        }
    }

    for (gid, g) in func.page_groups.iter().enumerate() {
        if g.base.is_none() || g.base.0 >= func.next_vreg {
            return Err(format!(
                "page_group {gid} has invalid base {:?}",
                g.base
            ));
        }
        if g.span == 0 || g.span > 4096 {
            return Err(format!("page_group {gid} has invalid span {}", g.span));
        }
        if g.count < 2 {
            return Err(format!("page_group {gid} has count {} (< 2)", g.count));
        }
    }

    for (idx, b) in func.blocks.iter().enumerate() {
        if b.id as usize != idx {
            return Err(format!("block {idx} has mismatched id {}", b.id));
        }
        let end = (b.op_start as usize).checked_add(b.op_len as usize);
        let Some(end) = end.filter(|&e| e <= n_ops) else {
            return Err(format!(
                "block {idx} range {}..+{} exceeds ops len {n_ops}",
                b.op_start, b.op_len
            ));
        };
        let slice = &func.ops[b.op_start as usize..end];
        let last_non_nop = slice.iter().rposition(|op| !matches!(op, IrOp::Nop));

        for (rel, op) in slice.iter().enumerate() {
            if matches!(op, IrOp::Nop) {
                continue;
            }
            if op.is_terminator() && Some(rel) != last_non_nop {
                return Err(format!(
                    "block {idx} has terminator at op {rel} before end of block"
                ));
            }
            for v in op.def_vregs() {
                if v.is_some() && v.0 >= func.next_vreg {
                    return Err(format!(
                        "block {idx} op {rel} defines out-of-range {:?} (next_vreg={})",
                        v, func.next_vreg
                    ));
                }
            }
            for v in op.use_vregs() {
                if v.is_some() && v.0 >= func.next_vreg {
                    return Err(format!(
                        "block {idx} op {rel} uses out-of-range {:?} (next_vreg={})",
                        v, func.next_vreg
                    ));
                }
            }
            match *op {
                IrOp::ReadGuestGpr { reg, .. } | IrOp::WriteGuestGpr { reg, .. }
                    if !reg.is_valid() =>
                {
                    return Err(format!(
                        "block {idx} op {rel} references invalid guest GPR {}",
                        reg.0
                    ));
                }
                IrOp::ReadGuestFp { reg, .. } | IrOp::WriteGuestFp { reg, .. }
                    if (reg as usize) >= MAX_GUEST_FP_REGS =>
                {
                    return Err(format!(
                        "block {idx} op {rel} references invalid guest FP reg {reg}"
                    ));
                }
                IrOp::BitExtract { lsb, width, .. } | IrOp::BitInsert { lsb, width, .. }
                    if width == 0 || (lsb as u16 + width as u16) > 64 =>
                {
                    return Err(format!(
                        "block {idx} op {rel} has invalid bit range lsb={lsb} width={width}"
                    ));
                }
                IrOp::Saturate { op: SatOp::SSat | SatOp::USat, width_bits, .. }
                    if width_bits == 0 || width_bits > 32 =>
                {
                    return Err(format!(
                        "block {idx} op {rel} has invalid saturate width_bits={width_bits}"
                    ));
                }
                IrOp::Load { page_group, .. }
                | IrOp::Store { page_group, .. }
                | IrOp::LoadFp { page_group, .. }
                | IrOp::StoreFp { page_group, .. }
                    if page_group != NO_PAGE_GROUP && (page_group as usize) >= n_groups =>
                {
                    return Err(format!(
                        "block {idx} op {rel} references out-of-range page_group {page_group}"
                    ));
                }
                IrOp::LoadFusedAlu { width, .. } if width != IrWidth::W32 => {
                    return Err(format!(
                        "block {idx} op {rel} LoadFusedAlu requires W32, got {width:?}"
                    ));
                }
                IrOp::PpcPsqLoad { gqr_idx, .. } | IrOp::PpcPsqStore { gqr_idx, .. }
                    if gqr_idx >= 8 =>
                {
                    return Err(format!(
                        "block {idx} op {rel} references invalid GQR index {gqr_idx}"
                    ));
                }
                IrOp::Branch { target_block } if target_block as usize >= n_blocks => {
                    return Err(format!(
                        "block {idx} op {rel} branches to out-of-range block {target_block}"
                    ));
                }
                IrOp::BranchCond { target_block, fallthrough_block, .. }
                | IrOp::BranchZero { target_block, fallthrough_block, .. }
                    if target_block as usize >= n_blocks
                        || fallthrough_block as usize >= n_blocks =>
                {
                    return Err(format!(
                        "block {idx} op {rel} branch targets ({target_block}, {fallthrough_block}) out of range ({n_blocks})"
                    ));
                }
                _ => {}
            }
        }

        if let Some(last_rel) = last_non_nop {
            if !slice[last_rel].is_terminator() {
                return Err(format!("block {idx} does not end with a terminator"));
            }
        }
    }

    Ok(())
}

pub mod opt;
pub mod regalloc;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ir_op_is_compact_copy() {
        assert!(std::mem::size_of::<IrOp>() <= 32, "IrOp size = {}", std::mem::size_of::<IrOp>());
    }

    #[test]
    fn flag_and_cond_helpers() {
        assert_eq!(IrCond::from_u32(0), Some(IrCond::Eq));
        assert_eq!(IrCond::from_u32(14), Some(IrCond::Al));
        assert_eq!(IrCond::from_u32(15), None);
        assert_eq!(IrCond::Lt.invert(), IrCond::Ge);
        assert_eq!(IrCond::Gt.reads_flags(), FlagMask(FlagMask::N.0 | FlagMask::Z.0 | FlagMask::V.0));
        assert_eq!(IrCond::Al.reads_flags(), FlagMask::NONE);
        assert!(FlagMask::NZCV.contains(FlagMask::NZ));
        assert!(!FlagMask::NZ.contains(FlagMask::C));
        assert_eq!(FlagMask::NZC.remove(FlagMask::C), FlagMask::NZ);
        let fp_cmp = IrOp::FpCmp { lhs: VReg(0), rhs: VReg(1), double: false, quiet: true };
        assert_eq!(fp_cmp.flags_written(), FlagMask::NONE);
        assert!(fp_cmp.has_side_effects());
        let budget = IrOp::BudgetCheck { guest_pc: 0x1000, count: 4 };
        assert_eq!(budget.flags_read(), FlagMask::NONE);
        assert_eq!(budget.flags_written(), FlagMask::NONE);
    }

    #[test]
    fn preds_loops_and_verify() {
        let mut func = IrFunction::new();
        let b0 = func.begin_block(0x1000, false);
        let r0 = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(32) });
        func.push_op(IrOp::Branch { target_block: 1 });
        func.end_block(b0);

        let b1 = func.begin_block(0x1004, false);
        let r1 = func.alloc_vreg();
        func.push_op(IrOp::AluImm {
            dst: r1,
            op: AluOp::Sub,
            lhs: r0,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(32), src: r1 });
        func.push_op(IrOp::BranchCond { cond: IrCond::Ne, target_block: b1, fallthrough_block: 2 });
        func.end_block(b1);

        let b2 = func.begin_block(0x1008, false);
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b2);

        func.compute_preds_and_loops();
        assert_eq!(func.blocks[0].preds_count, 0);
        assert!(!func.blocks[0].is_loop_header);
        assert_eq!(func.blocks[1].preds_count, 2);
        assert!(func.blocks[1].is_loop_header);
        assert_eq!(func.blocks[2].preds_count, 1);
        assert!(!func.blocks[2].is_loop_header);
        assert!(verify_ir(&func).is_ok());
    }
}
