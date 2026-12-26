//! Standalone 3-way differential fuzzer comparing Quench (`Direct` & `Ir`,
//! plus pure-lazy IR) against Dynarmic (`A32` / `ArchVersion::v6K`).
//!
//! Excluded from the root Cargo workspace so `crates/quench` stays 100% pure
//! Rust with zero C/C++/CMake/git dependencies.

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Arc;

use quench::binary::{Program, SeedSource, Segment};
#[cfg(target_pointer_width = "64")]
use quench::FastmemArena;
use quench::{
    compile_program, Arm32Code, Arm32Context, Arm32Host, CodeReader, CompileOptions,
    CompiledImage, LazyConfig, LoadedModule, MemoryMode, EXIT_BUDGET, EXIT_NONE, EXIT_SVC,
    EXIT_UNWIND,
};

pub const PAGE_SIZE: usize = 0x1000;
pub const CODE_BASE: u32 = 0x0010_0000;
pub const RETURN_ADDR: u32 = 0xFFFF_FFF0;

/// Four contiguous mapped RAM pages (`0x0800_0000..0x0800_4000`).
pub const HEAP_BASE: u32 = 0x0800_0000;
pub const HEAP_SIZE: usize = 0x4000;

/// Four contiguous mapped stack pages (`0x0FFF_C000..0x1000_0000`).
pub const STACK_BASE: u32 = 0x0FFF_C000;
pub const STACK_SIZE: usize = 0x4000;
pub const STACK_TOP: u32 = STACK_BASE + STACK_SIZE as u32;

/// Two unmapped (`null` in Quench PageTable) slow/MMIO pages.
pub const SLOW_BASE: u32 = 0x0600_0000;
pub const SLOW_SIZE: usize = 0x2000;

/// Two adjacent pages where page 0 (`0x0700_0000..0x0700_1000`) is mapped fast RAM
/// and page 1 (`0x0700_1000..0x0700_2000`) is unmapped (`null`) slow MMIO.
pub const MIXED_BASE: u32 = 0x0700_0000;
pub const MIXED_SIZE: usize = 0x2000;
pub const MIXED_SLOW_START: u32 = MIXED_BASE + PAGE_SIZE as u32;

/// Masked fastmem arena size (`256 KiB`, `mask = 0x3_FFFF`).
pub const MASKED_SIZE: usize = 0x4_0000;
pub const MASKED_MASK: u32 = (MASKED_SIZE - 1) as u32;

/// RunFast FPSCR (`DN=1, FZ=1`).
pub const FPSCR_RUNFAST: u32 = 0x0300_0000;
/// IEEE default FPSCR (`DN=0, FZ=0, RMode=RN`).
pub const FPSCR_DEFAULT: u32 = 0x0000_0000;

/// FPSCR bits compared strictly (`NZCV[31:28]`, `DN[25]`, `FZ[24]`, `RMode[23:22]`,
/// `Stride[21:20]`, `Len[18:16]`); excludes sticky IEEE exception flags `[7:0]`
/// and unimplemented `QC[27]`/`AHP[26]` bits.
pub const FPSCR_CMP_MASK: u32 = 0xF3F7_0000;

pub const QD_HALT_RETURN: u32 = 0;
pub const QD_HALT_SVC: u32 = 1;
pub const QD_HALT_BUDGET: u32 = 2;
pub const QD_HALT_EXCEPTION: u32 = 3;
pub const QD_HALT_INTERPRETER_FALLBACK: u32 = 4;

// ---------------------------------------------------------------------------
// Raw FFI to `quench_dynarmic_shim`
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct QdCallbacks {
    pub user: *mut c_void,
    pub read_code: Option<unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> bool>,
    pub read8: Option<unsafe extern "C" fn(*mut c_void, u32) -> u8>,
    pub read16: Option<unsafe extern "C" fn(*mut c_void, u32) -> u16>,
    pub read32: Option<unsafe extern "C" fn(*mut c_void, u32) -> u32>,
    pub read64: Option<unsafe extern "C" fn(*mut c_void, u32) -> u64>,
    pub write8: Option<unsafe extern "C" fn(*mut c_void, u32, u8)>,
    pub write16: Option<unsafe extern "C" fn(*mut c_void, u32, u16)>,
    pub write32: Option<unsafe extern "C" fn(*mut c_void, u32, u32)>,
    pub write64: Option<unsafe extern "C" fn(*mut c_void, u32, u64)>,
    pub svc: Option<unsafe extern "C" fn(*mut c_void, u32)>,
    pub tls_ptr: *const u32,
}

#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct QdState {
    pub r: [u32; 16],
    pub ext_regs: [u32; 32],
    pub cpsr: u32,
    pub fpscr: u32,
    pub ticks_executed: u64,
    pub halt_kind: u32,
    pub svc_imm: u32,
    pub exception_pc: u32,
    pub exception_code: u32,
}

#[repr(C)]
pub struct QdJit {
    _private: [u8; 0],
}

extern "C" {
    fn qd_jit_create(cbs: *const QdCallbacks, return_addr: u32) -> *mut QdJit;
    fn qd_jit_destroy(jit: *mut QdJit);
    fn qd_jit_clear_cache(jit: *mut QdJit);
    fn qd_jit_run(jit: *mut QdJit, state: *mut QdState, tick_budget: u64) -> i32;
}

pub struct DynarmicJit {
    ptr: *mut QdJit,
}

impl DynarmicJit {
    pub fn new(cbs: &QdCallbacks, return_addr: u32) -> Self {
        let ptr = unsafe { qd_jit_create(cbs, return_addr) };
        assert!(!ptr.is_null(), "qd_jit_create failed");
        Self { ptr }
    }

    pub fn clear_cache(&mut self) {
        unsafe { qd_jit_clear_cache(self.ptr) };
    }

    pub fn run(&mut self, state: &mut QdState, tick_budget: u64) {
        let rc = unsafe { qd_jit_run(self.ptr, state, tick_budget) };
        assert_eq!(rc, 0, "qd_jit_run returned error {rc}");
    }
}

impl Drop for DynarmicJit {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { qd_jit_destroy(self.ptr) };
            self.ptr = null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (`SplitMix64`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    pub fn range(&mut self, n: u32) -> u32 {
        debug_assert!(n > 0);
        self.next_u32() % n
    }

    pub fn range_usize(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        (self.next_u64() as usize) % n
    }

    pub fn bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }

    pub fn choose<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        &slice[self.range_usize(slice.len())]
    }
}

// ---------------------------------------------------------------------------
// ARM32 / Thumb-1 / VFPv2 Encoding Helpers
// ---------------------------------------------------------------------------

pub const AL: u32 = 14;
pub const EQ: u32 = 0;
pub const NE: u32 = 1;
pub const CS: u32 = 2;
pub const CC: u32 = 3;
pub const MI: u32 = 4;
pub const PL: u32 = 5;
pub const VS: u32 = 6;
pub const VC: u32 = 7;
pub const HI: u32 = 8;
pub const LS: u32 = 9;
pub const GE: u32 = 10;
pub const LT: u32 = 11;
pub const GT: u32 = 12;
pub const LE: u32 = 13;

pub const LSL: u32 = 0;
pub const LSR: u32 = 1;
pub const ASR: u32 = 2;
pub const ROR: u32 = 3;

pub const OP_AND: u32 = 0;
pub const OP_EOR: u32 = 1;
pub const OP_SUB: u32 = 2;
pub const OP_RSB: u32 = 3;
pub const OP_ADD: u32 = 4;
pub const OP_ADC: u32 = 5;
pub const OP_SBC: u32 = 6;
pub const OP_RSC: u32 = 7;
pub const OP_TST: u32 = 8;
pub const OP_TEQ: u32 = 9;
pub const OP_CMP: u32 = 10;
pub const OP_CMN: u32 = 11;
pub const OP_ORR: u32 = 12;
pub const OP_MOV: u32 = 13;
pub const OP_BIC: u32 = 14;
pub const OP_MVN: u32 = 15;

pub const fn dp_imm(cond: u32, op: u32, s: bool, rn: u32, rd: u32, imm8: u32, rot4: u32) -> u32 {
    (cond << 28)
        | (1 << 25)
        | (op << 21)
        | ((s as u32) << 20)
        | ((rn & 15) << 16)
        | ((rd & 15) << 12)
        | ((rot4 & 15) << 8)
        | (imm8 & 0xFF)
}

#[allow(clippy::too_many_arguments)]
pub const fn dp_reg_imm(
    cond: u32,
    op: u32,
    s: bool,
    rn: u32,
    rd: u32,
    rm: u32,
    st: u32,
    imm5: u32,
) -> u32 {
    (cond << 28)
        | (op << 21)
        | ((s as u32) << 20)
        | ((rn & 15) << 16)
        | ((rd & 15) << 12)
        | ((imm5 & 31) << 7)
        | ((st & 3) << 5)
        | (rm & 15)
}

#[allow(clippy::too_many_arguments)]
pub const fn dp_reg_reg(
    cond: u32,
    op: u32,
    s: bool,
    rn: u32,
    rd: u32,
    rm: u32,
    st: u32,
    rs: u32,
) -> u32 {
    (cond << 28)
        | (op << 21)
        | ((s as u32) << 20)
        | ((rn & 15) << 16)
        | ((rd & 15) << 12)
        | ((rs & 15) << 8)
        | ((st & 3) << 5)
        | 0x10
        | (rm & 15)
}

pub const fn movw(cond: u32, rd: u32, imm16: u16) -> u32 {
    let imm4 = ((imm16 >> 12) & 0xF) as u32;
    let imm12 = (imm16 & 0xFFF) as u32;
    (cond << 28) | 0x0300_0000 | (imm4 << 16) | ((rd & 15) << 12) | imm12
}

pub const fn movt(cond: u32, rd: u32, imm16: u16) -> u32 {
    let imm4 = ((imm16 >> 12) & 0xF) as u32;
    let imm12 = (imm16 & 0xFFF) as u32;
    (cond << 28) | 0x0340_0000 | (imm4 << 16) | ((rd & 15) << 12) | imm12
}

pub const fn mul(cond: u32, s: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    (cond << 28) | ((s as u32) << 20) | ((rd & 15) << 16) | ((rm & 15) << 8) | 0x90 | (rn & 15)
}

pub const fn mla(cond: u32, s: bool, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    (cond << 28)
        | (1 << 21)
        | ((s as u32) << 20)
        | ((rd & 15) << 16)
        | ((ra & 15) << 12)
        | ((rm & 15) << 8)
        | 0x90
        | (rn & 15)
}

#[allow(clippy::too_many_arguments)]
pub const fn mull(
    cond: u32,
    signed: bool,
    acc: bool,
    s: bool,
    rdlo: u32,
    rdhi: u32,
    rn: u32,
    rm: u32,
) -> u32 {
    (cond << 28)
        | (1 << 23)
        | ((signed as u32) << 22)
        | ((acc as u32) << 21)
        | ((s as u32) << 20)
        | ((rdhi & 15) << 16)
        | ((rdlo & 15) << 12)
        | ((rm & 15) << 8)
        | 0x90
        | (rn & 15)
}

pub const fn b_cond(cond: u32, cur: u32, target: u32) -> u32 {
    let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
    (cond << 28) | 0x0A00_0000 | ((off as u32) & 0x00FF_FFFF)
}

pub const fn bl_cond(cond: u32, cur: u32, target: u32) -> u32 {
    let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
    (cond << 28) | 0x0B00_0000 | ((off as u32) & 0x00FF_FFFF)
}

pub const fn blx_thumb(cur: u32, target_thumb: u32) -> u32 {
    let diff = target_thumb.wrapping_sub(cur.wrapping_add(8)) as i32;
    let h = ((diff >> 1) & 1) as u32;
    let imm24 = ((diff >> 2) as u32) & 0x00FF_FFFF;
    0xFA00_0000 | (h << 24) | imm24
}

pub const fn bx(cond: u32, rm: u32) -> u32 {
    (cond << 28) | 0x012F_FF10 | (rm & 15)
}

pub const fn blx_reg(cond: u32, rm: u32) -> u32 {
    (cond << 28) | 0x012F_FF30 | (rm & 15)
}

pub const fn svc(cond: u32, imm24: u32) -> u32 {
    (cond << 28) | 0x0F00_0000 | (imm24 & 0x00FF_FFFF)
}

pub const fn mrs_cpsr(cond: u32, rd: u32) -> u32 {
    (cond << 28) | 0x010F_0000 | ((rd & 15) << 12)
}

pub const fn msr_cpsr_f_reg(cond: u32, rn: u32) -> u32 {
    (cond << 28) | 0x0128_F000 | (rn & 15)
}

pub const fn msr_cpsr_f_imm(cond: u32, imm8: u32, rot4: u32) -> u32 {
    (cond << 28) | 0x0328_F000 | ((rot4 & 15) << 8) | (imm8 & 0xFF)
}

pub const fn mrc_tpidruro(cond: u32, rt: u32) -> u32 {
    (cond << 28) | 0x0E1D_0F70 | ((rt & 15) << 12)
}

pub const fn qadd_sub(cond: u32, op: u32, rd: u32, rm: u32, rn: u32) -> u32 {
    // op: 0=QADD, 1=QSUB, 2=QDADD, 3=QDSUB
    (cond << 28) | 0x0100_0050 | ((op & 3) << 21) | ((rn & 15) << 16) | ((rd & 15) << 12) | (rm & 15)
}

pub const fn ssat(cond: u32, sat_imm: u32, rd: u32, rn: u32, sh_asr: bool, imm5: u32) -> u32 {
    (cond << 28)
        | 0x06A0_0010
        | ((sat_imm & 31) << 16)
        | ((rd & 15) << 12)
        | ((imm5 & 31) << 7)
        | ((sh_asr as u32) << 6)
        | (rn & 15)
}

pub const fn usat(cond: u32, sat_imm: u32, rd: u32, rn: u32, sh_asr: bool, imm5: u32) -> u32 {
    (cond << 28)
        | 0x06E0_0010
        | ((sat_imm & 31) << 16)
        | ((rd & 15) << 12)
        | ((imm5 & 31) << 7)
        | ((sh_asr as u32) << 6)
        | (rn & 15)
}

pub const fn media_par(cond: u32, op1: u32, rn: u32, rd: u32, op2: u32, rm: u32) -> u32 {
    (cond << 28)
        | 0x0600_0F10
        | ((op1 & 7) << 20)
        | ((rn & 15) << 16)
        | ((rd & 15) << 12)
        | ((op2 & 7) << 5)
        | (rm & 15)
}

pub const fn sel(cond: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (cond << 28) | 0x0680_0FB0 | ((rn & 15) << 16) | ((rd & 15) << 12) | (rm & 15)
}

pub const fn clrex() -> u32 {
    0xF57F_F01F
}

pub const fn ldrex(cond: u32, size: u32, rn: u32, rd: u32) -> u32 {
    (cond << 28) | 0x0190_0F9F | ((size & 3) << 21) | ((rn & 15) << 16) | ((rd & 15) << 12)
}

pub const fn strex(cond: u32, size: u32, rn: u32, rd: u32, rm: u32) -> u32 {
    (cond << 28)
        | 0x0180_0F90
        | ((size & 3) << 21)
        | ((rn & 15) << 16)
        | ((rd & 15) << 12)
        | (rm & 15)
}

#[allow(clippy::too_many_arguments)]
pub const fn ldr_str_imm(
    cond: u32,
    load: bool,
    byte: bool,
    pre: bool,
    up: bool,
    wb: bool,
    rn: u32,
    rd: u32,
    off: u32,
) -> u32 {
    (cond << 28)
        | (1 << 26)
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | ((byte as u32) << 22)
        | ((wb as u32) << 21)
        | ((load as u32) << 20)
        | ((rn & 15) << 16)
        | ((rd & 15) << 12)
        | (off & 0xFFF)
}

#[allow(clippy::too_many_arguments)]
pub const fn extra_mem_imm(
    cond: u32,
    pre: bool,
    up: bool,
    wb: bool,
    load: bool,
    sh: u32,
    rn: u32,
    rd: u32,
    off: u32,
) -> u32 {
    (cond << 28)
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | (1 << 22)
        | ((wb as u32) << 21)
        | ((load as u32) << 20)
        | ((rn & 15) << 16)
        | ((rd & 15) << 12)
        | (((off >> 4) & 0xF) << 8)
        | (1 << 7)
        | ((sh & 3) << 5)
        | (1 << 4)
        | (off & 0xF)
}

#[allow(clippy::too_many_arguments)]
pub const fn ldrd_strd_imm(
    cond: u32,
    pre: bool,
    up: bool,
    wb: bool,
    store: bool,
    rn: u32,
    rt: u32,
    off: u32,
) -> u32 {
    // ARMv6K: L=0, SH=10 for LDRD, SH=11 for STRD.
    let sh = if store { 3 } else { 2 };
    extra_mem_imm(cond, pre, up, wb, false, sh, rn, rt, off)
}

#[allow(clippy::too_many_arguments)]
pub const fn ldm_stm(cond: u32, pre: bool, up: bool, wb: bool, load: bool, rn: u32, list: u16) -> u32 {
    (cond << 28)
        | (0b100 << 25)
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | ((wb as u32) << 21)
        | ((load as u32) << 20)
        | ((rn & 15) << 16)
        | (list as u32)
}

pub const fn vfp_dp(cond: u32, double: bool, opc1: u32, neg: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
    let (vn, nb) = if double { (rn & 0xF, (rn >> 4) & 1) } else { ((rn >> 1) & 0xF, rn & 1) };
    let (vm, mb) = if double { (rm & 0xF, (rm >> 4) & 1) } else { ((rm >> 1) & 0xF, rm & 1) };
    (cond << 28)
        | 0x0E00_0A00
        | ((double as u32) << 8)
        | ((opc1 & 0xB) << 20)
        | (db << 22)
        | (vn << 16)
        | (vd << 12)
        | (nb << 7)
        | ((neg as u32) << 6)
        | (mb << 5)
        | vm
}

#[allow(clippy::too_many_arguments)]
pub const fn vfp_ext_sd(cond: u32, double: bool, opc2: u32, top: bool, rd: u32, rm: u32) -> u32 {
    let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
    let (vm, mb) = if double { (rm & 0xF, (rm >> 4) & 1) } else { ((rm >> 1) & 0xF, rm & 1) };
    (cond << 28)
        | 0x0EB0_0A40
        | ((double as u32) << 8)
        | (db << 22)
        | ((opc2 & 0xF) << 16)
        | (vd << 12)
        | ((top as u32) << 7)
        | (mb << 5)
        | vm
}

pub const fn vfp_vcmp(cond: u32, double: bool, e: bool, zero: bool, sd: u32, sm: u32) -> u32 {
    let opc2 = if zero { 5 } else { 4 };
    vfp_ext_sd(cond, double, opc2, e, sd, sm)
}

pub const fn vmrs_apsr(cond: u32) -> u32 {
    (cond << 28) | 0x0EF1_FA10
}

pub const fn vmsr_fpscr(cond: u32, rt: u32) -> u32 {
    (cond << 28) | 0x0EE1_0A10 | ((rt & 15) << 12)
}

pub const fn vmrs_fpscr(cond: u32, rt: u32) -> u32 {
    (cond << 28) | 0x0EF1_0A10 | ((rt & 15) << 12)
}

pub const fn vfp_cvt_f64_f32(dd: u32, sm: u32) -> u32 {
    let (vd, db) = (dd & 0xF, (dd >> 4) & 1);
    let (vm, mb) = ((sm >> 1) & 0xF, sm & 1);
    0xEEB7_0AC0 | (db << 22) | (vd << 12) | (mb << 5) | vm
}

pub const fn vfp_cvt_f32_f64(sd: u32, dm: u32) -> u32 {
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    let (vm, mb) = (dm & 0xF, (dm >> 4) & 1);
    0xEEB7_0BC0 | (db << 22) | (vd << 12) | (mb << 5) | vm
}

pub const fn vfp_cvt_int_f(double: bool, signed: bool, rz: bool, sd: u32, rm: u32) -> u32 {
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    let (vm, mb) = if double { (rm & 0xF, (rm >> 4) & 1) } else { ((rm >> 1) & 0xF, rm & 1) };
    let opc2 = if signed { 13 } else { 12 };
    0xEEB0_0A40
        | ((double as u32) << 8)
        | (db << 22)
        | (opc2 << 16)
        | (vd << 12)
        | ((rz as u32) << 7)
        | (mb << 5)
        | vm
}

pub const fn vfp_cvt_f_int(double: bool, signed: bool, rd: u32, sm: u32) -> u32 {
    let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
    let (vm, mb) = ((sm >> 1) & 0xF, sm & 1);
    0xEEB8_0A40
        | ((double as u32) << 8)
        | (db << 22)
        | (vd << 12)
        | ((signed as u32) << 7)
        | (mb << 5)
        | vm
}

pub const fn vfp_vldr_s(cond: u32, sd: u32, rn: u32, up: bool, off: u32) -> u32 {
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    (cond << 28)
        | 0x0D10_0A00
        | ((up as u32) << 23)
        | (db << 22)
        | ((rn & 15) << 16)
        | (vd << 12)
        | ((off / 4) & 0xFF)
}

pub const fn vfp_vstr_s(cond: u32, sd: u32, rn: u32, up: bool, off: u32) -> u32 {
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    (cond << 28)
        | 0x0D00_0A00
        | ((up as u32) << 23)
        | (db << 22)
        | ((rn & 15) << 16)
        | (vd << 12)
        | ((off / 4) & 0xFF)
}

pub const fn vfp_vldr_d(cond: u32, dd: u32, rn: u32, up: bool, off: u32) -> u32 {
    let (vd, db) = (dd & 0xF, (dd >> 4) & 1);
    (cond << 28)
        | 0x0D10_0B00
        | ((up as u32) << 23)
        | (db << 22)
        | ((rn & 15) << 16)
        | (vd << 12)
        | ((off / 4) & 0xFF)
}

pub const fn vfp_vstr_d(cond: u32, dd: u32, rn: u32, up: bool, off: u32) -> u32 {
    let (vd, db) = (dd & 0xF, (dd >> 4) & 1);
    (cond << 28)
        | 0x0D00_0B00
        | ((up as u32) << 23)
        | (db << 22)
        | ((rn & 15) << 16)
        | (vd << 12)
        | ((off / 4) & 0xFF)
}

#[allow(clippy::too_many_arguments)]
pub const fn vfp_vldm_s(cond: u32, up: bool, wb: bool, rn: u32, sd: u32, count: u32) -> u32 {
    // VLDMIA (up=1, pre=0) or VLDMDB (up=0, pre=1, wb=1).
    let pre = !up;
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    (cond << 28)
        | 0x0C10_0A00
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | (db << 22)
        | ((wb as u32) << 21)
        | ((rn & 15) << 16)
        | (vd << 12)
        | (count & 0xFF)
}

#[allow(clippy::too_many_arguments)]
pub const fn vfp_vstm_s(cond: u32, up: bool, wb: bool, rn: u32, sd: u32, count: u32) -> u32 {
    let pre = !up;
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    (cond << 28)
        | 0x0C00_0A00
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | (db << 22)
        | ((wb as u32) << 21)
        | ((rn & 15) << 16)
        | (vd << 12)
        | (count & 0xFF)
}

#[allow(clippy::too_many_arguments)]
pub const fn vfp_vldm_d(cond: u32, up: bool, wb: bool, rn: u32, dd: u32, count: u32) -> u32 {
    let pre = !up;
    let (vd, db) = (dd & 0xF, (dd >> 4) & 1);
    (cond << 28)
        | 0x0C10_0B00
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | (db << 22)
        | ((wb as u32) << 21)
        | ((rn & 15) << 16)
        | (vd << 12)
        | ((count * 2) & 0xFF)
}

#[allow(clippy::too_many_arguments)]
pub const fn vfp_vstm_d(cond: u32, up: bool, wb: bool, rn: u32, dd: u32, count: u32) -> u32 {
    let pre = !up;
    let (vd, db) = (dd & 0xF, (dd >> 4) & 1);
    (cond << 28)
        | 0x0C00_0B00
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | (db << 22)
        | ((wb as u32) << 21)
        | ((rn & 15) << 16)
        | (vd << 12)
        | ((count * 2) & 0xFF)
}

pub const fn vmov_s_rt(sn: u32, rt: u32) -> u32 {
    0xEE00_0A10 | ((sn >> 1) << 16) | ((rt & 15) << 12) | ((sn & 1) << 7)
}

pub const fn vmov_rt_s(rt: u32, sn: u32) -> u32 {
    0xEE10_0A10 | ((sn >> 1) << 16) | ((rt & 15) << 12) | ((sn & 1) << 7)
}

pub struct Builder {
    pub base: u32,
    pub bytes: Vec<u8>,
}

impl Builder {
    pub fn new(base: u32) -> Self {
        Self { base, bytes: Vec::new() }
    }

    pub fn addr(&self) -> u32 {
        self.base + self.bytes.len() as u32
    }

    pub fn align4(&mut self) {
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.extend_from_slice(&0x46C0u16.to_le_bytes());
        }
    }

    pub fn arm(&mut self, w: u32) -> u32 {
        let a = self.addr();
        self.bytes.extend_from_slice(&w.to_le_bytes());
        a
    }

    pub fn load_imm32(&mut self, rd: u32, val: u32) {
        // Pure ARMv6K immediate materialization (no ARMv6T2/v7 MOVW/MOVT).
        self.arm(dp_imm(AL, OP_MOV, false, 0, rd, val & 0xFF, 0));
        for shift in [8u32, 16, 24] {
            let byte = (val >> shift) & 0xFF;
            if byte != 0 {
                let rot4 = (32 - shift) / 2;
                self.arm(dp_imm(AL, OP_ORR, false, rd, rd, byte, rot4));
            }
        }
    }

    pub fn patch_arm(&mut self, addr: u32, w: u32) {
        let off = (addr - self.base) as usize;
        self.bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }

    pub fn thumb(&mut self, hw: u16) -> u32 {
        let a = self.addr();
        self.bytes.extend_from_slice(&hw.to_le_bytes());
        a
    }

    pub fn patch_thumb(&mut self, addr: u32, hw: u16) {
        let off = (addr - self.base) as usize;
        self.bytes[off..off + 2].copy_from_slice(&hw.to_le_bytes());
    }

    pub fn thumb_bl(&mut self, target_thumb: u32) -> u32 {
        let cur = self.addr();
        let diff = target_thumb.wrapping_sub(cur.wrapping_add(4)) as i32;
        self.thumb(0xF000 | (((diff >> 12) as u16) & 0x7FF));
        self.thumb(0xF800 | (((diff >> 1) as u16) & 0x7FF));
        cur
    }

    pub fn thumb_blx_arm(&mut self, target_arm: u32) -> u32 {
        let cur = self.addr();
        let pc_al = cur.wrapping_add(4) & !3;
        let diff = target_arm.wrapping_sub(pc_al) as i32;
        self.thumb(0xF000 | (((diff >> 12) as u16) & 0x7FF));
        self.thumb(0xE800 | (((diff >> 1) as u16) & 0x7FE));
        cur
    }

    pub fn into_program(self, seeds: Vec<(u32, SeedSource)>) -> Program {
        Program::new(Segment::new(self.base, self.bytes), seeds)
    }

    pub fn format_hex(&self) -> String {
        let mut s = String::new();
        for (i, chunk) in self.bytes.chunks(4).enumerate() {
            let addr = self.base + (i * 4) as u32;
            if chunk.len() == 4 {
                let w = u32::from_le_bytes(chunk.try_into().unwrap());
                s.push_str(&format!("  {addr:#010x}: {w:#010x}\n"));
            } else {
                let h = u16::from_le_bytes([chunk[0], chunk[1]]);
                s.push_str(&format!("  {addr:#010x}: {h:#06x}\n"));
            }
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Shared Memory Model, MMIO Trace & Initial/Final State
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmioEvent {
    pub is_write: bool,
    pub addr: u32,
    pub width: u8,
    pub value: u32,
}

#[derive(Clone, Debug)]
pub struct RamInit {
    pub heap: Vec<u8>,
    pub stack: Vec<u8>,
    pub slow: Vec<u8>,
    pub mixed: Vec<u8>,
}

impl Default for RamInit {
    fn default() -> Self {
        Self {
            heap: vec![0u8; HEAP_SIZE],
            stack: vec![0u8; STACK_SIZE],
            slow: vec![0u8; SLOW_SIZE],
            mixed: vec![0u8; MIXED_SIZE],
        }
    }
}

impl RamInit {
    pub fn seeded(rng: &mut Rng) -> Self {
        let mut r = Self::default();
        for buf in [&mut r.heap, &mut r.stack, &mut r.slow, &mut r.mixed] {
            for chunk in buf.chunks_exact_mut(4) {
                chunk.copy_from_slice(&rng.next_u32().to_le_bytes());
            }
        }
        r
    }

    pub fn write_u32(&mut self, addr: u32, val: u32) {
        let bytes = val.to_le_bytes();
        for (i, b) in bytes.into_iter().enumerate() {
            let a = addr.wrapping_add(i as u32);
            if a >= HEAP_BASE && a < HEAP_BASE + HEAP_SIZE as u32 {
                self.heap[(a - HEAP_BASE) as usize] = b;
            } else if a >= STACK_BASE && a < STACK_BASE + STACK_SIZE as u32 {
                self.stack[(a - STACK_BASE) as usize] = b;
            } else if a >= SLOW_BASE && a < SLOW_BASE + SLOW_SIZE as u32 {
                self.slow[(a - SLOW_BASE) as usize] = b;
            } else if a >= MIXED_BASE && a < MIXED_BASE + MIXED_SIZE as u32 {
                self.mixed[(a - MIXED_BASE) as usize] = b;
            } else {
                panic!("write_u32 out of test RAM: {a:#010x}");
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct InitState {
    pub r: [u32; 16],
    pub n: u8,
    pub z: u8,
    pub c: u8,
    pub v: u8,
    pub q: u8,
    pub ge: u8,
    pub vfp: [u32; 32],
    pub fpscr: u32,
    pub tls: u32,
    pub budget: i32,
}

impl Default for InitState {
    fn default() -> Self {
        Self {
            r: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, STACK_TOP - 0x80, RETURN_ADDR, 0],
            n: 0,
            z: 0,
            c: 0,
            v: 0,
            q: 0,
            ge: 0,
            vfp: [0u32; 32],
            fpscr: FPSCR_RUNFAST,
            tls: 0x1234_5678,
            budget: 100_000,
        }
    }
}

impl InitState {
    pub fn cpsr(&self, thumb: bool) -> u32 {
        ((self.n as u32 & 1) << 31)
            | ((self.z as u32 & 1) << 30)
            | ((self.c as u32 & 1) << 29)
            | ((self.v as u32 & 1) << 28)
            | ((self.q as u32 & 1) << 27)
            | ((self.ge as u32 & 0xF) << 16)
            | ((thumb as u32) << 5)
            | 0x1F // System mode (matches Quench MRS CPSR)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitKind {
    Return,
    Svc(u32),
    Budget,
    Other(u32),
}

#[derive(Clone, Debug)]
pub struct ExecSnapshot {
    pub exit: ExitKind,
    pub r: [u32; 16],
    pub n: u8,
    pub z: u8,
    pub c: u8,
    pub v: u8,
    pub q: u8,
    pub ge: u8,
    pub thumb: u8,
    pub vfp: [u32; 32],
    pub fpscr: u32,
    pub heap: Vec<u8>,
    pub stack: Vec<u8>,
    pub slow: Vec<u8>,
    pub mixed: Vec<u8>,
    pub mmio_log: Vec<MmioEvent>,
    pub slow_callbacks_hit: u64,
    pub interpreted: Vec<(u32, u32)>,
    pub exception_info: Option<(u32, u32)>,
    pub ticks: u64,
}

#[inline]
fn touches_unmapped_region(addr: u32, width: u32) -> bool {
    for i in 0..width {
        let a = addr.wrapping_add(i);
        if (a >= SLOW_BASE && a < SLOW_BASE + SLOW_SIZE as u32)
            || (a >= MIXED_SLOW_START && a < MIXED_BASE + MIXED_SIZE as u32)
        {
            return true;
        }
    }
    false
}

struct SharedMem {
    code_base: u32,
    code: Vec<u8>,
    heap: Vec<u8>,
    stack: Vec<u8>,
    slow: Vec<u8>,
    mixed: Vec<u8>,
    read_pages: Vec<*mut u8>,
    write_pages: Vec<*mut u8>,
    mmio_log: Vec<MmioEvent>,
    slow_callbacks_hit: u64,
    interpreted: Vec<(u32, u32)>,
    tls: u32,
    last_svc: u32,
}

impl SharedMem {
    fn new(ram: &RamInit, code_base: u32, code: &[u8], tls: u32) -> Box<Self> {
        let mut s = Box::new(Self {
            code_base,
            code: code.to_vec(),
            heap: ram.heap.clone(),
            stack: ram.stack.clone(),
            slow: ram.slow.clone(),
            mixed: ram.mixed.clone(),
            read_pages: vec![null_mut(); 1 << 20],
            write_pages: vec![null_mut(); 1 << 20],
            mmio_log: Vec::new(),
            slow_callbacks_hit: 0,
            interpreted: Vec::new(),
            tls,
            last_svc: 0,
        });
        for (i, page) in s.heap.chunks_mut(PAGE_SIZE).enumerate() {
            let idx = (HEAP_BASE as usize >> 12) + i;
            s.read_pages[idx] = page.as_mut_ptr();
            s.write_pages[idx] = page.as_mut_ptr();
        }
        for (i, page) in s.stack.chunks_mut(PAGE_SIZE).enumerate() {
            let idx = (STACK_BASE as usize >> 12) + i;
            s.read_pages[idx] = page.as_mut_ptr();
            s.write_pages[idx] = page.as_mut_ptr();
        }
        // Only page 0 of MIXED_BASE is mapped in Quench's page table; page 1 stays null.
        let mixed0 = s.mixed[..PAGE_SIZE].as_mut_ptr();
        let mixed_idx = MIXED_BASE as usize >> 12;
        s.read_pages[mixed_idx] = mixed0;
        s.write_pages[mixed_idx] = mixed0;
        // SLOW_BASE stays unmapped (null) in Quench's page table.
        s
    }

    fn reset(&mut self, ram: &RamInit, code_base: u32, code: &[u8], tls: u32) {
        self.code_base = code_base;
        self.code.clear();
        self.code.extend_from_slice(code);
        self.heap.copy_from_slice(&ram.heap);
        self.stack.copy_from_slice(&ram.stack);
        self.slow.copy_from_slice(&ram.slow);
        self.mixed.copy_from_slice(&ram.mixed);
        self.mmio_log.clear();
        self.slow_callbacks_hit = 0;
        self.interpreted.clear();
        self.tls = tls;
        self.last_svc = 0;
    }

    #[inline]
    fn read_byte(&self, addr: u32) -> u8 {
        if addr >= HEAP_BASE && addr < HEAP_BASE + HEAP_SIZE as u32 {
            self.heap[(addr - HEAP_BASE) as usize]
        } else if addr >= STACK_BASE && addr < STACK_BASE + STACK_SIZE as u32 {
            self.stack[(addr - STACK_BASE) as usize]
        } else if addr >= SLOW_BASE && addr < SLOW_BASE + SLOW_SIZE as u32 {
            self.slow[(addr - SLOW_BASE) as usize]
        } else if addr >= MIXED_BASE && addr < MIXED_BASE + MIXED_SIZE as u32 {
            self.mixed[(addr - MIXED_BASE) as usize]
        } else if addr >= self.code_base && ((addr - self.code_base) as usize) < self.code.len() {
            self.code[(addr - self.code_base) as usize]
        } else {
            0
        }
    }

    #[inline]
    fn write_byte(&mut self, addr: u32, val: u8) {
        if addr >= HEAP_BASE && addr < HEAP_BASE + HEAP_SIZE as u32 {
            self.heap[(addr - HEAP_BASE) as usize] = val;
        } else if addr >= STACK_BASE && addr < STACK_BASE + STACK_SIZE as u32 {
            self.stack[(addr - STACK_BASE) as usize] = val;
        } else if addr >= SLOW_BASE && addr < SLOW_BASE + SLOW_SIZE as u32 {
            self.slow[(addr - SLOW_BASE) as usize] = val;
        } else if addr >= MIXED_BASE && addr < MIXED_BASE + MIXED_SIZE as u32 {
            self.mixed[(addr - MIXED_BASE) as usize] = val;
        }
    }

    #[inline]
    fn read_u8_logged(&mut self, addr: u32) -> u8 {
        let v = self.read_byte(addr);
        if touches_unmapped_region(addr, 1) {
            self.mmio_log.push(MmioEvent { is_write: false, addr, width: 1, value: v as u32 });
        }
        v
    }

    #[inline]
    fn read_u16_logged(&mut self, addr: u32) -> u16 {
        let v = u16::from_le_bytes([self.read_byte(addr), self.read_byte(addr.wrapping_add(1))]);
        if touches_unmapped_region(addr, 2) {
            self.mmio_log.push(MmioEvent { is_write: false, addr, width: 2, value: v as u32 });
        }
        v
    }

    #[inline]
    fn read_u32_logged(&mut self, addr: u32) -> u32 {
        let v = u32::from_le_bytes([
            self.read_byte(addr),
            self.read_byte(addr.wrapping_add(1)),
            self.read_byte(addr.wrapping_add(2)),
            self.read_byte(addr.wrapping_add(3)),
        ]);
        if touches_unmapped_region(addr, 4) {
            self.mmio_log.push(MmioEvent { is_write: false, addr, width: 4, value: v });
        }
        v
    }

    #[inline]
    fn write_u8_logged(&mut self, addr: u32, val: u8) {
        self.write_byte(addr, val);
        if touches_unmapped_region(addr, 1) {
            self.mmio_log.push(MmioEvent { is_write: true, addr, width: 1, value: val as u32 });
        }
    }

    #[inline]
    fn write_u16_logged(&mut self, addr: u32, val: u16) {
        for (i, b) in val.to_le_bytes().into_iter().enumerate() {
            self.write_byte(addr.wrapping_add(i as u32), b);
        }
        if touches_unmapped_region(addr, 2) {
            self.mmio_log.push(MmioEvent { is_write: true, addr, width: 2, value: val as u32 });
        }
    }

    #[inline]
    fn write_u32_logged(&mut self, addr: u32, val: u32) {
        for (i, b) in val.to_le_bytes().into_iter().enumerate() {
            self.write_byte(addr.wrapping_add(i as u32), b);
        }
        if touches_unmapped_region(addr, 4) {
            self.mmio_log.push(MmioEvent { is_write: true, addr, width: 4, value: val });
        }
    }
}

// Dynarmic callbacks
unsafe extern "C" fn dyn_read_code(user: *mut c_void, addr: u32, out: *mut u32) -> bool {
    let m = &*(user as *const SharedMem);
    if addr < m.code_base {
        return false;
    }
    let off = (addr - m.code_base) as usize;
    if off >= m.code.len() {
        return false;
    }
    // Always supply 4 bytes when available (zero-padded past end of code slice for Thumb tail fetch).
    let mut bytes = [0u8; 4];
    for (i, slot) in bytes.iter_mut().enumerate() {
        if off + i < m.code.len() {
            *slot = m.code[off + i];
        }
    }
    *out = u32::from_le_bytes(bytes);
    true
}
unsafe extern "C" fn dyn_read8(user: *mut c_void, addr: u32) -> u8 {
    (*(user as *mut SharedMem)).read_u8_logged(addr)
}
unsafe extern "C" fn dyn_read16(user: *mut c_void, addr: u32) -> u16 {
    (*(user as *mut SharedMem)).read_u16_logged(addr)
}
unsafe extern "C" fn dyn_read32(user: *mut c_void, addr: u32) -> u32 {
    (*(user as *mut SharedMem)).read_u32_logged(addr)
}
unsafe extern "C" fn dyn_read64(user: *mut c_void, addr: u32) -> u64 {
    // Split into two ascending 32-bit calls matching Quench's Arm32Host slow callbacks.
    let m = &mut *(user as *mut SharedMem);
    let lo = m.read_u32_logged(addr) as u64;
    let hi = m.read_u32_logged(addr.wrapping_add(4)) as u64;
    lo | (hi << 32)
}
unsafe extern "C" fn dyn_write8(user: *mut c_void, addr: u32, val: u8) {
    (*(user as *mut SharedMem)).write_u8_logged(addr, val);
}
unsafe extern "C" fn dyn_write16(user: *mut c_void, addr: u32, val: u16) {
    (*(user as *mut SharedMem)).write_u16_logged(addr, val);
}
unsafe extern "C" fn dyn_write32(user: *mut c_void, addr: u32, val: u32) {
    (*(user as *mut SharedMem)).write_u32_logged(addr, val);
}
unsafe extern "C" fn dyn_write64(user: *mut c_void, addr: u32, val: u64) {
    let m = &mut *(user as *mut SharedMem);
    m.write_u32_logged(addr, val as u32);
    m.write_u32_logged(addr.wrapping_add(4), (val >> 32) as u32);
}
unsafe extern "C" fn dyn_svc(user: *mut c_void, swi: u32) {
    (*(user as *mut SharedMem)).last_svc = swi;
}

// Quench callbacks
unsafe fn q_mem<'a>(ctx: *mut Arm32Context) -> &'a mut SharedMem {
    &mut *((*ctx).user as *mut SharedMem)
}
unsafe extern "C" fn q_read8(ctx: *mut Arm32Context, addr: u32) -> u8 {
    let m = q_mem(ctx);
    m.slow_callbacks_hit += 1;
    m.read_u8_logged(addr)
}
unsafe extern "C" fn q_read16(ctx: *mut Arm32Context, addr: u32) -> u16 {
    let m = q_mem(ctx);
    m.slow_callbacks_hit += 1;
    m.read_u16_logged(addr)
}
unsafe extern "C" fn q_read32(ctx: *mut Arm32Context, addr: u32) -> u32 {
    let m = q_mem(ctx);
    m.slow_callbacks_hit += 1;
    m.read_u32_logged(addr)
}
unsafe extern "C" fn q_write8(ctx: *mut Arm32Context, addr: u32, val: u8) {
    let m = q_mem(ctx);
    m.slow_callbacks_hit += 1;
    m.write_u8_logged(addr, val);
}
unsafe extern "C" fn q_write16(ctx: *mut Arm32Context, addr: u32, val: u16) {
    let m = q_mem(ctx);
    m.slow_callbacks_hit += 1;
    m.write_u16_logged(addr, val);
}
unsafe extern "C" fn q_write32(ctx: *mut Arm32Context, addr: u32, val: u32) {
    let m = q_mem(ctx);
    m.slow_callbacks_hit += 1;
    m.write_u32_logged(addr, val);
}
unsafe extern "C" fn q_interpret(ctx: *mut Arm32Context, addr: u32, opcode: u32) {
    let m = q_mem(ctx);
    m.interpreted.push((addr, opcode));
    (*ctx).exit = EXIT_UNWIND;
}
unsafe extern "C" fn q_lookup(_ctx: *mut Arm32Context, _addr: u32) -> Option<Arm32Code> {
    None
}

static QUENCH_HOST: Arm32Host = Arm32Host {
    read8: q_read8,
    read16: q_read16,
    read32: q_read32,
    write8: q_write8,
    write16: q_write16,
    write32: q_write32,
    interpret: q_interpret,
    lookup: q_lookup,
};

// ---------------------------------------------------------------------------
// Reusable 3-Way Harness (`Dynarmic` + `Quench Direct` + `Quench IR`)
// ---------------------------------------------------------------------------

pub struct DiffHarness {
    // Drop `jit` BEFORE `mem` so `qd_jit_destroy` never sees dangling `user`/`tls_ptr`.
    jit: DynarmicJit,
    mem: Box<SharedMem>,
    #[cfg(target_pointer_width = "64")]
    arena: FastmemArena,
}

impl Default for DiffHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl DiffHarness {
    pub fn new() -> Self {
        let mem = SharedMem::new(&RamInit::default(), CODE_BASE, &[], 0);
        let mem_ptr: *mut SharedMem = mem.as_ref() as *const SharedMem as *mut SharedMem;
        let tls_ptr: *const u32 = unsafe { &(*mem_ptr).tls };
        let cbs = QdCallbacks {
            user: mem_ptr.cast(),
            read_code: Some(dyn_read_code),
            read8: Some(dyn_read8),
            read16: Some(dyn_read16),
            read32: Some(dyn_read32),
            read64: Some(dyn_read64),
            write8: Some(dyn_write8),
            write16: Some(dyn_write16),
            write32: Some(dyn_write32),
            write64: Some(dyn_write64),
            svc: Some(dyn_svc),
            tls_ptr,
        };
        let jit = DynarmicJit::new(&cbs, RETURN_ADDR);
        #[cfg(target_pointer_width = "64")]
        let arena = {
            let mut a = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
            a.map_ram(HEAP_BASE, HEAP_SIZE).expect("map heap");
            a.map_ram(STACK_BASE, STACK_SIZE).expect("map stack");
            a.map_ram(MIXED_BASE, MIXED_SIZE).expect("map mixed");
            a.map_ram(SLOW_BASE, SLOW_SIZE).expect("map slow");
            a
        };
        Self {
            jit,
            mem,
            #[cfg(target_pointer_width = "64")]
            arena,
        }
    }

    pub fn run_dynarmic(
        &mut self,
        program: &Program,
        entry_key: u32,
        init: &InitState,
        ram: &RamInit,
    ) -> ExecSnapshot {
        self.mem.reset(ram, program.text.base, &program.text.bytes, init.tls);
        self.jit.clear_cache();

        let thumb = (entry_key & 1) != 0;
        let mut st = QdState {
            r: init.r,
            ext_regs: init.vfp,
            cpsr: init.cpsr(thumb),
            fpscr: init.fpscr,
            ..Default::default()
        };
        st.r[14] = RETURN_ADDR;
        st.r[15] = entry_key & !1;

        self.jit.run(&mut st, init.budget.max(1) as u64);

        let exit = match st.halt_kind {
            QD_HALT_RETURN => ExitKind::Return,
            QD_HALT_SVC => ExitKind::Svc(st.svc_imm),
            QD_HALT_BUDGET => ExitKind::Budget,
            other => ExitKind::Other(other),
        };
        let exception_info = if st.halt_kind == QD_HALT_EXCEPTION
            || st.halt_kind == QD_HALT_INTERPRETER_FALLBACK
        {
            Some((st.exception_pc, st.exception_code))
        } else {
            None
        };
        // On RETURN, Dynarmic's ExceptionRaised reports the exact faulting PC (`RETURN_ADDR`).
        let mut r = st.r;
        if exit == ExitKind::Return {
            r[15] = st.exception_pc & !1;
        }
        ExecSnapshot {
            exit,
            r,
            n: ((st.cpsr >> 31) & 1) as u8,
            z: ((st.cpsr >> 30) & 1) as u8,
            c: ((st.cpsr >> 29) & 1) as u8,
            v: ((st.cpsr >> 28) & 1) as u8,
            q: ((st.cpsr >> 27) & 1) as u8,
            ge: ((st.cpsr >> 16) & 0xF) as u8,
            thumb: ((st.cpsr >> 5) & 1) as u8,
            vfp: st.ext_regs,
            fpscr: st.fpscr,
            heap: self.mem.heap.clone(),
            stack: self.mem.stack.clone(),
            slow: self.mem.slow.clone(),
            mixed: self.mem.mixed.clone(),
            mmio_log: self.mem.mmio_log.clone(),
            slow_callbacks_hit: 0,
            interpreted: Vec::new(),
            exception_info,
            ticks: st.ticks_executed,
        }
    }

    pub fn run_dynarmic_resuming(
        &mut self,
        program: &Program,
        entry_key: u32,
        init: &InitState,
        ram: &RamInit,
        max_slices: usize,
    ) -> (ExecSnapshot, usize) {
        self.mem.reset(ram, program.text.base, &program.text.bytes, init.tls);
        self.jit.clear_cache();

        let thumb = (entry_key & 1) != 0;
        let mut st = QdState {
            r: init.r,
            ext_regs: init.vfp,
            cpsr: init.cpsr(thumb),
            fpscr: init.fpscr,
            ..Default::default()
        };
        st.r[14] = RETURN_ADDR;
        st.r[15] = entry_key & !1;

        let mut budget_exits = 0usize;
        let mut total_ticks = 0u64;
        for _ in 0..max_slices {
            self.jit.run(&mut st, init.budget.max(1) as u64);
            total_ticks += st.ticks_executed;
            if st.halt_kind == QD_HALT_BUDGET {
                budget_exits += 1;
                continue;
            }
            break;
        }
        let exit = match st.halt_kind {
            QD_HALT_RETURN => ExitKind::Return,
            QD_HALT_SVC => ExitKind::Svc(st.svc_imm),
            QD_HALT_BUDGET => ExitKind::Budget,
            other => ExitKind::Other(other),
        };
        let mut r = st.r;
        if exit == ExitKind::Return {
            r[15] = st.exception_pc & !1;
        }
        (
            ExecSnapshot {
                exit,
                r,
                n: ((st.cpsr >> 31) & 1) as u8,
                z: ((st.cpsr >> 30) & 1) as u8,
                c: ((st.cpsr >> 29) & 1) as u8,
                v: ((st.cpsr >> 28) & 1) as u8,
                q: ((st.cpsr >> 27) & 1) as u8,
                ge: ((st.cpsr >> 16) & 0xF) as u8,
                thumb: ((st.cpsr >> 5) & 1) as u8,
                vfp: st.ext_regs,
                fpscr: st.fpscr,
                heap: self.mem.heap.clone(),
                stack: self.mem.stack.clone(),
                slow: self.mem.slow.clone(),
                mixed: self.mem.mixed.clone(),
                mmio_log: self.mem.mmio_log.clone(),
                slow_callbacks_hit: 0,
                interpreted: Vec::new(),
                exception_info: None,
                ticks: total_ticks,
            },
            budget_exits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_quench_resuming(
        &mut self,
        module: &LoadedModule,
        program: &Program,
        entry_key: u32,
        init: &InitState,
        ram: &RamInit,
        lazy: bool,
        max_slices: usize,
    ) -> (ExecSnapshot, usize) {
        self.mem.reset(ram, program.text.base, &program.text.bytes, init.tls);
        let mut vfp = Box::new(init.vfp);
        let mut fpscr = Box::new(init.fpscr);
        let mut ctx = Arm32Context {
            r: init.r,
            n: init.n,
            z: init.z,
            c: init.c,
            v: init.v,
            q: init.q,
            thumb: (entry_key & 1) as u8,
            ge: init.ge,
            exclusive: 0,
            budget: init.budget,
            exit: EXIT_NONE,
            svc: 0,
            depth: 0,
            exclusive_address: 0,
            tls: init.tls,
            read_pages: self.mem.read_pages.as_ptr(),
            write_pages: self.mem.write_pages.as_ptr(),
            vfp: vfp.as_mut_ptr(),
            fpscr: fpscr.as_mut(),
            host: &QUENCH_HOST,
            user: (self.mem.as_mut() as *mut SharedMem).cast(),
        };
        ctx.r[14] = RETURN_ADDR;
        ctx.r[15] = entry_key & !1;

        let mut budget_exits = 0usize;
        let mut total_ticks = 0u64;
        for _ in 0..max_slices {
            ctx.budget = init.budget;
            ctx.exit = EXIT_NONE;
            let resume_key = ctx.r[15] | (ctx.thumb as u32);
            if lazy {
                assert!(unsafe { module.enter_pc(&mut ctx, resume_key) });
            } else {
                let rx = module
                    .lookup(resume_key)
                    .unwrap_or_else(|| panic!("resume key {resume_key:#010x} missing"));
                unsafe { module.enter(&mut ctx, rx) };
            }
            total_ticks += (init.budget - ctx.budget).max(0) as u64;
            if ctx.exit == EXIT_BUDGET {
                budget_exits += 1;
                continue;
            }
            break;
        }
        let exit = match ctx.exit {
            EXIT_NONE => ExitKind::Return,
            EXIT_SVC => ExitKind::Svc(ctx.svc),
            EXIT_BUDGET => ExitKind::Budget,
            other => ExitKind::Other(other),
        };
        (
            ExecSnapshot {
                exit,
                r: ctx.r,
                n: ctx.n,
                z: ctx.z,
                c: ctx.c,
                v: ctx.v,
                q: ctx.q,
                ge: ctx.ge,
                thumb: ctx.thumb,
                vfp: *vfp,
                fpscr: *fpscr,
                heap: self.mem.heap.clone(),
                stack: self.mem.stack.clone(),
                slow: self.mem.slow.clone(),
                mixed: self.mem.mixed.clone(),
                mmio_log: self.mem.mmio_log.clone(),
                slow_callbacks_hit: self.mem.slow_callbacks_hit,
                interpreted: self.mem.interpreted.clone(),
                exception_info: None,
                ticks: total_ticks,
            },
            budget_exits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_quench(
        &mut self,
        module: &LoadedModule,
        program: &Program,
        entry_key: u32,
        init: &InitState,
        ram: &RamInit,
        mode: MemoryMode,
        lazy: bool,
    ) -> ExecSnapshot {
        self.mem.reset(ram, program.text.base, &program.text.bytes, init.tls);
        let mut vfp = Box::new(init.vfp);
        let mut fpscr = Box::new(init.fpscr);
        let mut ctx = Arm32Context {
            r: init.r,
            n: init.n,
            z: init.z,
            c: init.c,
            v: init.v,
            q: init.q,
            thumb: (entry_key & 1) as u8,
            ge: init.ge,
            exclusive: 0,
            budget: init.budget,
            exit: EXIT_NONE,
            svc: 0,
            depth: 0,
            exclusive_address: 0,
            tls: init.tls,
            read_pages: self.mem.read_pages.as_ptr(),
            write_pages: self.mem.write_pages.as_ptr(),
            vfp: vfp.as_mut_ptr(),
            fpscr: fpscr.as_mut(),
            host: &QUENCH_HOST,
            user: (self.mem.as_mut() as *mut SharedMem).cast(),
        };
        ctx.r[14] = RETURN_ADDR;
        ctx.r[15] = entry_key & !1;

        match mode {
            MemoryMode::PageTable => {
                if lazy {
                    assert!(
                        unsafe { module.enter_pc(&mut ctx, entry_key) },
                        "lazy enter_pc failed for {entry_key:#010x}"
                    );
                } else {
                    let rx = module.lookup(entry_key).expect("entry missing from module");
                    unsafe { module.enter(&mut ctx, rx) };
                }
            }
            MemoryMode::Fastmem { mask: None } => {
                #[cfg(target_pointer_width = "64")]
                {
                    self.arena.write_slice(HEAP_BASE, &ram.heap).expect("write heap");
                    self.arena.write_slice(STACK_BASE, &ram.stack).expect("write stack");
                    self.arena.write_slice(MIXED_BASE, &ram.mixed).expect("write mixed");
                    self.arena.write_slice(SLOW_BASE, &ram.slow).expect("write slow");
                    ctx.read_pages = self.arena.base_ptr() as *const *mut u8;
                    ctx.write_pages = self.arena.base_ptr() as *const *mut u8;
                    if lazy {
                        assert!(unsafe { module.enter_pc(&mut ctx, entry_key) });
                    } else {
                        let rx = module.lookup(entry_key).expect("entry missing");
                        unsafe { module.enter(&mut ctx, rx) };
                    }
                    self.arena.read_slice(HEAP_BASE, &mut self.mem.heap).expect("read heap");
                    self.arena.read_slice(STACK_BASE, &mut self.mem.stack).expect("read stack");
                    self.arena.read_slice(MIXED_BASE, &mut self.mem.mixed).expect("read mixed");
                    self.arena.read_slice(SLOW_BASE, &mut self.mem.slow).expect("read slow");
                }
                #[cfg(not(target_pointer_width = "64"))]
                {
                    unreachable!("64-bit host required for unmasked FastmemArena");
                }
            }
            MemoryMode::Fastmem { mask: Some(_) } => {
                panic!("use PageTable or unmasked Fastmem on DiffHarness");
            }
        }

        let exit = match ctx.exit {
            EXIT_NONE => ExitKind::Return,
            EXIT_SVC => ExitKind::Svc(ctx.svc),
            EXIT_BUDGET => ExitKind::Budget,
            other => ExitKind::Other(other),
        };
        ExecSnapshot {
            exit,
            r: ctx.r,
            n: ctx.n,
            z: ctx.z,
            c: ctx.c,
            v: ctx.v,
            q: ctx.q,
            ge: ctx.ge,
            thumb: ctx.thumb,
            vfp: *vfp,
            fpscr: *fpscr,
            heap: self.mem.heap.clone(),
            stack: self.mem.stack.clone(),
            slow: self.mem.slow.clone(),
            mixed: self.mem.mixed.clone(),
            mmio_log: self.mem.mmio_log.clone(),
            slow_callbacks_hit: self.mem.slow_callbacks_hit,
            interpreted: self.mem.interpreted.clone(),
            exception_info: None,
            ticks: (init.budget - ctx.budget).max(0) as u64,
        }
    }

    pub fn compile_loaded(program: &Program, opts: CompileOptions) -> (CompiledImage, LoadedModule) {
        let image = compile_program(1, 2, program, &[], opts, |_, _| {});
        let cloned = CompiledImage {
            guest_arch: image.guest_arch,
            host_arch: image.host_arch,
            flags: image.flags,
            program_id: image.program_id,
            text_hash: image.text_hash,
            enter_offset: image.enter_offset,
            code: image.code.clone(),
            entries: image.entries.clone(),
            origins: image.origins.clone(),
            override_keys: image.override_keys.clone(),
            fastmem_mask: image.fastmem_mask,
        };
        let loaded = cloned.into_loaded_exec().expect("into_loaded_exec failed");
        (image, loaded)
    }

    pub fn compile_lazy_ir(program: &Program, opts: CompileOptions) -> LoadedModule {
        let code_arc: Arc<[u8]> = Arc::from(program.text.bytes.as_slice());
        LoadedModule::empty_lazy(
            opts,
            LazyConfig::default().with_reader(CodeReader::StaticSlice {
                base: program.text.base,
                bytes: code_arc,
            }),
        )
        .expect("empty_lazy failed")
    }

    /// Runs `Dynarmic`, `Direct(Default)`, `IR(Default)`, and `IR(Lazy Default)` —
    /// plus `Direct(Turbo)` & `IR(Turbo)` when `check_turbo` is true — and asserts exact match.
    pub fn check_3way(
        &mut self,
        label: &str,
        program: &Program,
        entry_key: u32,
        init: &InitState,
        ram: &RamInit,
        cfg: CheckConfig,
    ) -> CheckStats {
        let dyn_snap = self.run_dynarmic(program, entry_key, init, ram);
        if dyn_snap.exception_info.is_some() || matches!(dyn_snap.exit, ExitKind::Other(_)) {
            panic!(
                "[{label}] Dynarmic raised unexpected exception/halt: {:?} (info={:?})\n{}",
                dyn_snap.exit,
                dyn_snap.exception_info,
                dump_program(program)
            );
        }

        let (_, direct_def) =
            Self::compile_loaded(program, CompileOptions::legacy_direct_default());
        let d_def = self.run_quench(
            &direct_def,
            program,
            entry_key,
            init,
            ram,
            MemoryMode::PageTable,
            false,
        );
        assert_match(label, "LegacyDirect(Default)", program, &dyn_snap, &d_def, cfg);

        let (_, ir_def) = Self::compile_loaded(program, CompileOptions::ir_default());
        let i_def = self.run_quench(
            &ir_def,
            program,
            entry_key,
            init,
            ram,
            MemoryMode::PageTable,
            false,
        );
        assert_match(label, "IR(Default)", program, &dyn_snap, &i_def, cfg);

        let mut lazy_compiled = 0usize;
        let mut ir_lazy_slow_hits = 0u64;
        if cfg.check_lazy {
            let ir_lazy = Self::compile_lazy_ir(program, CompileOptions::ir_default());
            let i_lazy = self.run_quench(
                &ir_lazy,
                program,
                entry_key,
                init,
                ram,
                MemoryMode::PageTable,
                true,
            );
            lazy_compiled = ir_lazy.lazy_stats().compiled_functions as usize;
            ir_lazy_slow_hits = i_lazy.slow_callbacks_hit;
            assert!(
                lazy_compiled >= 1,
                "[{label}] expected IR(Lazy) to compile at least 1 function"
            );
            assert_match(label, "IR(Lazy Default)", program, &dyn_snap, &i_lazy, cfg);
        }

        if cfg.check_turbo {
            let turbo_cfg = CheckConfig {
                turbo_abi: true,
                check_mmio: false,
                ..cfg
            };
            let (_, direct_turbo) =
                Self::compile_loaded(program, CompileOptions::legacy_direct_turbo_fastmem(None));
            let d_turbo = self.run_quench(
                &direct_turbo,
                program,
                entry_key,
                init,
                ram,
                MemoryMode::Fastmem { mask: None },
                false,
            );
            assert_match(label, "LegacyDirect(Turbo)", program, &dyn_snap, &d_turbo, turbo_cfg);

            let (_, ir_turbo) =
                Self::compile_loaded(program, CompileOptions::ir_turbo_fastmem(None));
            let i_turbo = self.run_quench(
                &ir_turbo,
                program,
                entry_key,
                init,
                ram,
                MemoryMode::Fastmem { mask: None },
                false,
            );
            assert_match(label, "IR(Turbo)", program, &dyn_snap, &i_turbo, turbo_cfg);
        }

        CheckStats {
            dyn_mmio_events: dyn_snap.mmio_log.len(),
            direct_slow_hits: d_def.slow_callbacks_hit,
            ir_slow_hits: i_def.slow_callbacks_hit,
            ir_lazy_slow_hits,
            lazy_compiled,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CheckConfig {
    pub check_turbo: bool,
    pub check_lazy: bool,
    pub check_mmio: bool,
    pub allow_nan_payload_diff: bool,
    pub allow_f64_nan_diff: bool,
    pub turbo_abi: bool,
    pub ignore_r15_on_svc: bool,
}

impl Default for CheckConfig {
    fn default() -> Self {
        Self {
            check_turbo: true,
            check_lazy: true,
            check_mmio: true,
            allow_nan_payload_diff: false,
            allow_f64_nan_diff: false,
            turbo_abi: false,
            ignore_r15_on_svc: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CheckStats {
    pub dyn_mmio_events: usize,
    pub direct_slow_hits: u64,
    pub ir_slow_hits: u64,
    pub ir_lazy_slow_hits: u64,
    pub lazy_compiled: usize,
}

fn dump_program(program: &Program) -> String {
    let mut s = format!("Program base={:#010x} len={} bytes:\n", program.text.base, program.text.bytes.len());
    for (i, chunk) in program.text.bytes.chunks(4).enumerate() {
        let addr = program.text.base + (i * 4) as u32;
        if chunk.len() == 4 {
            let w = u32::from_le_bytes(chunk.try_into().unwrap());
            s.push_str(&format!("  {addr:#010x}: {w:#010x}\n"));
        } else {
            let h = u16::from_le_bytes([chunk[0], chunk[1]]);
            s.push_str(&format!("  {addr:#010x}: {h:#06x}\n"));
        }
    }
    s
}

fn first_diff(a: &[u8], b: &[u8], base: u32) -> Option<String> {
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        if x != y {
            return Some(format!("offset {:#x} (addr {:#010x}): dyn={x:#04x} quench={y:#04x}", i, base + i as u32));
        }
    }
    None
}

pub fn assert_match(
    label: &str,
    backend: &str,
    program: &Program,
    dyn_s: &ExecSnapshot,
    q_s: &ExecSnapshot,
    cfg: CheckConfig,
) {
    let fail = |msg: String| -> ! {
        panic!(
            "[{label}] {backend} != Dynarmic: {msg}\n  dyn: exit={:?} r={:08x?} NZCV={}{}{}{} Q={} GE={:#x} T={} fpscr={:#010x}\n  qch: exit={:?} r={:08x?} NZCV={}{}{}{} Q={} GE={:#x} T={} fpscr={:#010x}\n{}",
            dyn_s.exit, dyn_s.r, dyn_s.n, dyn_s.z, dyn_s.c, dyn_s.v, dyn_s.q, dyn_s.ge, dyn_s.thumb, dyn_s.fpscr,
            q_s.exit, q_s.r, q_s.n, q_s.z, q_s.c, q_s.v, q_s.q, q_s.ge, q_s.thumb, q_s.fpscr,
            dump_program(program)
        );
    };

    if dyn_s.exit != q_s.exit {
        fail(format!("exit mismatch: dyn={:?} quench={:?}", dyn_s.exit, q_s.exit));
    }
    if !q_s.interpreted.is_empty() {
        fail(format!("unexpected interpret fallback: {:?}", q_s.interpreted));
    }

    // In BUDGET exit mid-loop, PC/GPRs depend on exact tick counting granularity;
    // compare exit kind only unless caller runs to completion afterwards.
    if dyn_s.exit == ExitKind::Budget {
        return;
    }

    let gpr_end = if cfg.turbo_abi {
        14
    } else if matches!(dyn_s.exit, ExitKind::Svc(_)) && cfg.ignore_r15_on_svc {
        15
    } else {
        16
    };
    for i in 0..gpr_end {
        if dyn_s.r[i] != q_s.r[i] {
            fail(format!("r[{i}] mismatch: dyn={:#010x} quench={:#010x}", dyn_s.r[i], q_s.r[i]));
        }
    }

    if !cfg.turbo_abi {
        if (dyn_s.n, dyn_s.z, dyn_s.c, dyn_s.v) != (q_s.n, q_s.z, q_s.c, q_s.v) {
            fail(format!(
                "NZCV mismatch: dyn={}{}{}{} quench={}{}{}{}",
                dyn_s.n, dyn_s.z, dyn_s.c, dyn_s.v, q_s.n, q_s.z, q_s.c, q_s.v
            ));
        }
        if dyn_s.thumb != q_s.thumb {
            fail(format!("thumb mismatch: dyn={} quench={}", dyn_s.thumb, q_s.thumb));
        }
    }
    if dyn_s.q != q_s.q {
        fail(format!("Q mismatch: dyn={} quench={}", dyn_s.q, q_s.q));
    }
    if dyn_s.ge != q_s.ge {
        fail(format!("GE mismatch: dyn={:#x} quench={:#x}", dyn_s.ge, q_s.ge));
    }

    if (dyn_s.fpscr & FPSCR_CMP_MASK) != (q_s.fpscr & FPSCR_CMP_MASK) {
        fail(format!(
            "FPSCR mismatch (masked {FPSCR_CMP_MASK:#010x}): dyn={:#010x} quench={:#010x}",
            dyn_s.fpscr, q_s.fpscr
        ));
    }

    for i in 0..32 {
        let a = dyn_s.vfp[i];
        let b = q_s.vfp[i];
        if a != b {
            let fa = f32::from_bits(a);
            let fb = f32::from_bits(b);
            let f32_nan_ok = cfg.allow_nan_payload_diff && fa.is_nan() && fb.is_nan();
            let f64_nan_ok = if cfg.allow_f64_nan_diff {
                let pair = i & !1;
                let da = f64::from_bits(
                    (dyn_s.vfp[pair] as u64) | ((dyn_s.vfp[pair + 1] as u64) << 32),
                );
                let db = f64::from_bits(
                    (q_s.vfp[pair] as u64) | ((q_s.vfp[pair + 1] as u64) << 32),
                );
                da.is_nan() && db.is_nan()
            } else {
                false
            };
            if !(f32_nan_ok || f64_nan_ok) {
                fail(format!("vfp[s{i}] mismatch: dyn={a:#010x} ({fa}) quench={b:#010x} ({fb})"));
            }
        }
    }

    if let Some(d) = first_diff(&dyn_s.heap, &q_s.heap, HEAP_BASE) {
        fail(format!("heap RAM mismatch at {d}"));
    }
    if let Some(d) = first_diff(&dyn_s.stack, &q_s.stack, STACK_BASE) {
        fail(format!("stack RAM mismatch at {d}"));
    }
    if let Some(d) = first_diff(&dyn_s.slow, &q_s.slow, SLOW_BASE) {
        fail(format!("slow RAM mismatch at {d}"));
    }
    if let Some(d) = first_diff(&dyn_s.mixed, &q_s.mixed, MIXED_BASE) {
        fail(format!("mixed RAM mismatch at {d}"));
    }

    if cfg.check_mmio {
        if dyn_s.mmio_log != q_s.mmio_log {
            fail(format!(
                "MMIO trace mismatch:\n  dyn ({}): {:?}\n  qch ({}): {:?}",
                dyn_s.mmio_log.len(),
                dyn_s.mmio_log,
                q_s.mmio_log.len(),
                q_s.mmio_log
            ));
        }
    } else if !cfg.turbo_abi && (!dyn_s.mmio_log.is_empty() || !q_s.mmio_log.is_empty()) {
        fail(format!(
            "unexpected MMIO events when check_mmio=false: dyn={} qch={}",
            dyn_s.mmio_log.len(),
            q_s.mmio_log.len()
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_dynarmic_arm_thumb_svc_budget_cp15() {
        let mut h = DiffHarness::new();
        let ram = RamInit::default();

        // ARM: add r0, r0, r1; mrc p15, 0, r2, c13, c0, 3; bx lr
        let mut b = Builder::new(CODE_BASE);
        b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 1, LSL, 0));
        b.arm(mrc_tpidruro(AL, 2));
        b.arm(bx(AL, 14));
        let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
        let mut init = InitState::default();
        init.r[0] = 40;
        init.r[1] = 2;
        init.tls = 0xCAFE_BABE;
        let dyn_s = h.run_dynarmic(&prog, CODE_BASE, &init, &ram);
        assert_eq!(dyn_s.exit, ExitKind::Return);
        assert_eq!(dyn_s.r[0], 42);
        assert_eq!(dyn_s.r[2], 0xCAFE_BABE);
        assert_eq!(dyn_s.r[15], RETURN_ADDR);

        // Thumb: adds r0, #5; bx lr
        let mut b = Builder::new(CODE_BASE);
        b.thumb(0x3005);
        b.thumb(0x4770);
        let prog = b.into_program(vec![(CODE_BASE | 1, SeedSource::Entry)]);
        let mut init = InitState::default();
        init.r[0] = 10;
        let dyn_s = h.run_dynarmic(&prog, CODE_BASE | 1, &init, &ram);
        assert_eq!(dyn_s.exit, ExitKind::Return);
        assert_eq!(dyn_s.r[0], 15);
        assert_eq!(dyn_s.r[15], RETURN_ADDR);

        // SVC #0x23
        let mut b = Builder::new(CODE_BASE);
        b.arm(svc(AL, 0x23));
        b.arm(bx(AL, 14));
        let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
        let dyn_s = h.run_dynarmic(&prog, CODE_BASE, &InitState::default(), &ram);
        assert_eq!(dyn_s.exit, ExitKind::Svc(0x23));
        println!("SVC r[15] = {:#010x} (CODE_BASE={CODE_BASE:#010x})", dyn_s.r[15]);

        // Budget exhaustion
        let mut b = Builder::new(CODE_BASE);
        b.arm(0xEAFF_FFFE); // b .
        let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
        let init = InitState { budget: 50, ..Default::default() };
        let dyn_s = h.run_dynarmic(&prog, CODE_BASE, &init, &ram);
        assert_eq!(dyn_s.exit, ExitKind::Budget);
        assert!(dyn_s.ticks >= 50);
    }
}
