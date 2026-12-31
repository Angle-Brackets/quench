//! Standalone differential fuzzer comparing Quench PPC32 (`Default`,
//! `Lazy Default`, and `Turbo` fastmem) against Unicorn (`Arch::PPC`,
//! `Mode::PPC32 | Mode::BIG_ENDIAN`), plus a pure-Rust reference checker for
//! GameCube Gekko / Wii Broadway Paired-Singles (`op 4`) and quantized
//! load/store (`psq_l*`, `psq_st*`) instructions.
//!
//! Excluded from the root Cargo workspace so `crates/quench` stays 100% pure
//! Rust with zero C/C++/CMake/bindgen dependencies.

use std::ptr::null_mut;
use std::sync::Arc;

use quench::arch::ppc32::fp::{
    force_25_bit, ppc_neg_f64, round_f64_to_f32_rn, soft_fma_f32_single, soft_fma_f64,
};
use quench::binary::{Program, SeedSource, Segment};
#[cfg(target_pointer_width = "64")]
use quench::FastmemArena;
use quench::{
    compile_ppc32_program, CodeReader, CompileOptions, CompiledImage, GuestArch, LazyConfig,
    LoadedModule, MemoryMode, Ppc32Code, Ppc32Context, Ppc32Host, EXIT_BUDGET, EXIT_NONE, EXIT_SVC,
    EXIT_UNWIND,
};
use unicorn_engine::{Arch, Mode, Prot, RegisterPPC, Unicorn};

pub const PAGE_SIZE: usize = 0x1000;
pub const CODE_BASE: u32 = 0x0010_0000;
pub const CODE_MAP_SIZE: usize = 0x0001_0000;
/// Auxiliary Unicorn trampoline page for architectural `mtxer`/`mfxer` sync
/// (QEMU's `uc_reg_read`/`uc_reg_write(UC_PPC_REG_XER)` may bypass split `SO`/`OV`/`CA`).
const UC_AUX_BASE: u32 = 0x001F_0000;
const UC_AUX_SIZE: usize = 0x1000;
pub const RAM_BASE: u32 = 0x0020_0000;
pub const RAM_SIZE: usize = 0x0001_0000;
pub const STACK_BASE: u32 = 0x0030_0000;
pub const STACK_SIZE: usize = 0x0001_0000;
pub const STACK_TOP: u32 = STACK_BASE + STACK_SIZE as u32;
pub const RET_SENTINEL: u32 = 0x00FF_0000;

/// PowerPC `MSR.FP` (IBM bit 18 = `1 << (31 - 18)`) required by QEMU/Unicorn
/// to execute floating-point instructions without raising FP-unavailable.
pub const MSR_FP: u64 = 1 << 13;

pub const XER_SO: u32 = 1 << 31;
pub const XER_OV: u32 = 1 << 30;
pub const XER_CA: u32 = 1 << 29;

pub const HID2_PSE: u32 = 1 << 29;
pub const HID2_LSQE: u32 = 1 << 28;

pub const PPC_GPR_REGS: [RegisterPPC; 32] = [
    RegisterPPC::R0,
    RegisterPPC::R1,
    RegisterPPC::R2,
    RegisterPPC::R3,
    RegisterPPC::R4,
    RegisterPPC::R5,
    RegisterPPC::R6,
    RegisterPPC::R7,
    RegisterPPC::R8,
    RegisterPPC::R9,
    RegisterPPC::R10,
    RegisterPPC::R11,
    RegisterPPC::R12,
    RegisterPPC::R13,
    RegisterPPC::R14,
    RegisterPPC::R15,
    RegisterPPC::R16,
    RegisterPPC::R17,
    RegisterPPC::R18,
    RegisterPPC::R19,
    RegisterPPC::R20,
    RegisterPPC::R21,
    RegisterPPC::R22,
    RegisterPPC::R23,
    RegisterPPC::R24,
    RegisterPPC::R25,
    RegisterPPC::R26,
    RegisterPPC::R27,
    RegisterPPC::R28,
    RegisterPPC::R29,
    RegisterPPC::R30,
    RegisterPPC::R31,
];

pub const PPC_FPR_REGS: [RegisterPPC; 32] = [
    RegisterPPC::FPR0,
    RegisterPPC::FPR1,
    RegisterPPC::FPR2,
    RegisterPPC::FPR3,
    RegisterPPC::FPR4,
    RegisterPPC::FPR5,
    RegisterPPC::FPR6,
    RegisterPPC::FPR7,
    RegisterPPC::FPR8,
    RegisterPPC::FPR9,
    RegisterPPC::FPR10,
    RegisterPPC::FPR11,
    RegisterPPC::FPR12,
    RegisterPPC::FPR13,
    RegisterPPC::FPR14,
    RegisterPPC::FPR15,
    RegisterPPC::FPR16,
    RegisterPPC::FPR17,
    RegisterPPC::FPR18,
    RegisterPPC::FPR19,
    RegisterPPC::FPR20,
    RegisterPPC::FPR21,
    RegisterPPC::FPR22,
    RegisterPPC::FPR23,
    RegisterPPC::FPR24,
    RegisterPPC::FPR25,
    RegisterPPC::FPR26,
    RegisterPPC::FPR27,
    RegisterPPC::FPR28,
    RegisterPPC::FPR29,
    RegisterPPC::FPR30,
    RegisterPPC::FPR31,
];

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
// PowerPC 32-bit + Gekko Paired-Singles Encoding Helpers
// ---------------------------------------------------------------------------

pub const fn op_d(op: u32, rd: u32, ra: u32, imm: u16) -> u32 {
    (op << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | (imm as u32)
}

pub const fn op_x(op: u32, rd: u32, ra: u32, rb: u32, xo: u32, rc: bool) -> u32 {
    (op << 26)
        | ((rd & 31) << 21)
        | ((ra & 31) << 16)
        | ((rb & 31) << 11)
        | ((xo & 0x3FF) << 1)
        | (rc as u32)
}

pub const fn op_xo(op: u32, rd: u32, ra: u32, rb: u32, oe: bool, xo: u32, rc: bool) -> u32 {
    (op << 26)
        | ((rd & 31) << 21)
        | ((ra & 31) << 16)
        | ((rb & 31) << 11)
        | ((oe as u32) << 10)
        | ((xo & 0x1FF) << 1)
        | (rc as u32)
}

pub const fn op_a(op: u32, rd: u32, ra: u32, rb: u32, rc_reg: u32, xo: u32, rc: bool) -> u32 {
    (op << 26)
        | ((rd & 31) << 21)
        | ((ra & 31) << 16)
        | ((rb & 31) << 11)
        | ((rc_reg & 31) << 6)
        | ((xo & 0x1F) << 1)
        | (rc as u32)
}

pub const fn op_m(op: u32, rs: u32, ra: u32, sh_or_rb: u32, mb: u32, me: u32, rc: bool) -> u32 {
    (op << 26)
        | ((rs & 31) << 21)
        | ((ra & 31) << 16)
        | ((sh_or_rb & 31) << 11)
        | ((mb & 31) << 6)
        | ((me & 31) << 1)
        | (rc as u32)
}

pub const fn op_b(bo: u32, bi: u32, bd_bytes: i32, aa: bool, lk: bool) -> u32 {
    (16 << 26)
        | ((bo & 31) << 21)
        | ((bi & 31) << 16)
        | ((bd_bytes as u32) & 0xFFFC)
        | ((aa as u32) << 1)
        | (lk as u32)
}

pub const fn op_i(li_bytes: i32, aa: bool, lk: bool) -> u32 {
    (18 << 26) | ((li_bytes as u32) & 0x03FF_FFFC) | ((aa as u32) << 1) | (lk as u32)
}

pub const fn op_xl(bo: u32, bi: u32, bh: u32, xo: u32, lk: bool) -> u32 {
    (19 << 26)
        | ((bo & 31) << 21)
        | ((bi & 31) << 16)
        | ((bh & 3) << 11)
        | ((xo & 0x3FF) << 1)
        | (lk as u32)
}

pub const fn b_rel(cur: u32, target: u32) -> u32 {
    op_i(target.wrapping_sub(cur) as i32, false, false)
}

pub const fn bl_rel(cur: u32, target: u32) -> u32 {
    op_i(target.wrapping_sub(cur) as i32, false, true)
}

pub const fn bc_rel(bo: u32, bi: u32, cur: u32, target: u32, lk: bool) -> u32 {
    op_b(bo, bi, target.wrapping_sub(cur) as i32, false, lk)
}

pub const fn blr() -> u32 {
    op_xl(20, 0, 0, 16, false)
}

pub const fn bctr() -> u32 {
    op_xl(20, 0, 0, 528, false)
}

pub const fn bctrl() -> u32 {
    op_xl(20, 0, 0, 528, true)
}

pub const fn bclr(bo: u32, bi: u32, lk: bool) -> u32 {
    op_xl(bo, bi, 0, 16, lk)
}

pub const fn bcctr(bo: u32, bi: u32, lk: bool) -> u32 {
    op_xl(bo, bi, 0, 528, lk)
}

pub const fn nop() -> u32 {
    0x6000_0000
}

pub const fn li(rd: u32, imm: i16) -> u32 {
    op_d(14, rd, 0, imm as u16)
}

pub const fn lis(rd: u32, imm: i16) -> u32 {
    op_d(15, rd, 0, imm as u16)
}

pub const fn addi(rd: u32, ra: u32, imm: i16) -> u32 {
    op_d(14, rd, ra, imm as u16)
}

pub const fn addis(rd: u32, ra: u32, imm: i16) -> u32 {
    op_d(15, rd, ra, imm as u16)
}

pub const fn addic(rd: u32, ra: u32, imm: i16) -> u32 {
    op_d(12, rd, ra, imm as u16)
}

pub const fn addic_rc(rd: u32, ra: u32, imm: i16) -> u32 {
    op_d(13, rd, ra, imm as u16)
}

pub const fn subfic(rd: u32, ra: u32, imm: i16) -> u32 {
    op_d(8, rd, ra, imm as u16)
}

pub const fn mulli(rd: u32, ra: u32, imm: i16) -> u32 {
    op_d(7, rd, ra, imm as u16)
}

pub const fn ori(ra: u32, rs: u32, imm: u16) -> u32 {
    op_d(24, rs, ra, imm)
}

pub const fn oris(ra: u32, rs: u32, imm: u16) -> u32 {
    op_d(25, rs, ra, imm)
}

pub const fn xori(ra: u32, rs: u32, imm: u16) -> u32 {
    op_d(26, rs, ra, imm)
}

pub const fn xoris(ra: u32, rs: u32, imm: u16) -> u32 {
    op_d(27, rs, ra, imm)
}

pub const fn andi_rc(ra: u32, rs: u32, imm: u16) -> u32 {
    op_d(28, rs, ra, imm)
}

pub const fn andis_rc(ra: u32, rs: u32, imm: u16) -> u32 {
    op_d(29, rs, ra, imm)
}

pub const fn cmpi(bf: u32, ra: u32, simm: i16) -> u32 {
    (11 << 26) | ((bf & 7) << 23) | ((ra & 31) << 16) | (simm as u16 as u32)
}

pub const fn cmpli(bf: u32, ra: u32, uimm: u16) -> u32 {
    (10 << 26) | ((bf & 7) << 23) | ((ra & 31) << 16) | (uimm as u32)
}

pub const fn cmp(bf: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | ((bf & 7) << 23) | ((ra & 31) << 16) | ((rb & 31) << 11)
}

pub const fn cmpl(bf: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | ((bf & 7) << 23) | ((ra & 31) << 16) | ((rb & 31) << 11) | (32 << 1)
}

pub const fn mtcrf(fxm: u32, rs: u32) -> u32 {
    (31 << 26) | ((rs & 31) << 21) | ((fxm & 0xFF) << 12) | (144 << 1)
}

pub const fn mfcr(rd: u32) -> u32 {
    op_x(31, rd, 0, 0, 19, false)
}

pub const fn mfspr(rd: u32, spr: u32) -> u32 {
    (31 << 26)
        | ((rd & 31) << 21)
        | ((spr & 0x1F) << 16)
        | (((spr >> 5) & 0x1F) << 11)
        | (339 << 1)
}

pub const fn mtspr(spr: u32, rs: u32) -> u32 {
    (31 << 26)
        | ((rs & 31) << 21)
        | ((spr & 0x1F) << 16)
        | (((spr >> 5) & 0x1F) << 11)
        | (467 << 1)
}

pub const fn mflr(rd: u32) -> u32 {
    mfspr(rd, 8)
}

pub const fn mtlr(rs: u32) -> u32 {
    mtspr(8, rs)
}

pub const fn mfctr(rd: u32) -> u32 {
    mfspr(rd, 9)
}

pub const fn mtctr(rs: u32) -> u32 {
    mtspr(9, rs)
}

pub const fn mfxer(rd: u32) -> u32 {
    mfspr(rd, 1)
}

pub const fn mtxer(rs: u32) -> u32 {
    mtspr(1, rs)
}

pub const fn mtgqr(idx: u32, rs: u32) -> u32 {
    mtspr(912 + (idx & 7), rs)
}

pub const fn mfgqr(rd: u32, idx: u32) -> u32 {
    mfspr(rd, 912 + (idx & 7))
}

pub const fn fcmpu(bf: u32, fra: u32, frb: u32) -> u32 {
    (63 << 26) | ((bf & 7) << 23) | ((fra & 31) << 16) | ((frb & 31) << 11)
}

pub const fn fcmpo(bf: u32, fra: u32, frb: u32) -> u32 {
    (63 << 26) | ((bf & 7) << 23) | ((fra & 31) << 16) | ((frb & 31) << 11) | (32 << 1)
}

pub const fn mtfsf(fm: u32, frb: u32, rc: bool) -> u32 {
    (63 << 26) | ((fm & 0xFF) << 17) | ((frb & 31) << 11) | (711 << 1) | (rc as u32)
}

pub const fn mtfsfi(bf: u32, imm: u32, rc: bool) -> u32 {
    (63 << 26) | ((bf & 7) << 23) | ((imm & 0xF) << 12) | (134 << 1) | (rc as u32)
}

pub const fn mtfsb0(crb: u32, rc: bool) -> u32 {
    (63 << 26) | ((crb & 31) << 21) | (70 << 1) | (rc as u32)
}

pub const fn mtfsb1(crb: u32, rc: bool) -> u32 {
    (63 << 26) | ((crb & 31) << 21) | (38 << 1) | (rc as u32)
}

pub const fn mcrfs(bf: u32, bfa: u32) -> u32 {
    (63 << 26) | ((bf & 7) << 23) | ((bfa & 7) << 18) | (64 << 1)
}

pub const fn psq_d(op: u32, fr: u32, ra: u32, w: u32, i: u32, disp: i16) -> u32 {
    (op << 26)
        | ((fr & 31) << 21)
        | ((ra & 31) << 16)
        | ((w & 1) << 15)
        | ((i & 7) << 12)
        | ((disp as u32) & 0xFFF)
}

pub const fn psq_x(fr: u32, ra: u32, rb: u32, w: u32, i: u32, xo6: u32) -> u32 {
    (4 << 26)
        | ((fr & 31) << 21)
        | ((ra & 31) << 16)
        | ((rb & 31) << 11)
        | ((w & 1) << 10)
        | ((i & 7) << 7)
        | ((xo6 & 0x3F) << 1)
}

pub const fn ps_cmp(bf: u32, fra: u32, frb: u32, xo10: u32) -> u32 {
    (4 << 26) | ((bf & 7) << 23) | ((fra & 31) << 16) | ((frb & 31) << 11) | ((xo10 & 0x3FF) << 1)
}

pub struct PpcBuilder {
    pub base: u32,
    pub words: Vec<u32>,
}

impl PpcBuilder {
    pub fn new(base: u32) -> Self {
        Self { base, words: Vec::new() }
    }

    pub fn addr(&self) -> u32 {
        self.base + (self.words.len() as u32) * 4
    }

    pub fn emit(&mut self, insn: u32) -> u32 {
        let a = self.addr();
        self.words.push(insn);
        a
    }

    pub fn patch(&mut self, addr: u32, insn: u32) {
        let idx = ((addr - self.base) / 4) as usize;
        self.words[idx] = insn;
    }

    pub fn load_imm32(&mut self, rd: u32, val: u32) {
        let lo = val as u16;
        let hi = (val >> 16) as u16;
        if (val as i32) >= -32768 && (val as i32) <= 32767 {
            self.emit(li(rd, lo as i16));
        } else if lo == 0 {
            self.emit(lis(rd, hi as i16));
        } else {
            self.emit(lis(rd, hi as i16));
            self.emit(ori(rd, rd, lo));
        }
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_be_bytes());
        }
        out
    }

    pub fn into_program(self, seeds: Vec<(u32, SeedSource)>) -> Program {
        Program::new(Segment::new(self.base, self.bytes()), seeds)
    }
}

pub fn dump_program(program: &Program) -> String {
    let mut s = format!(
        "Program base={:#010x} len={} bytes ({} insns):\n",
        program.text.base,
        program.text.bytes.len(),
        program.text.bytes.len() / 4
    );
    for (i, chunk) in program.text.bytes.chunks(4).enumerate() {
        let addr = program.text.base + (i * 4) as u32;
        if chunk.len() == 4 {
            let w = u32::from_be_bytes(chunk.try_into().unwrap());
            s.push_str(&format!("  {addr:#010x}: {w:#010x}\n"));
        }
    }
    s
}

// ---------------------------------------------------------------------------
// Shared Memory Model & Execution State
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RamInit {
    pub ram: Vec<u8>,
    pub stack: Vec<u8>,
}

impl Default for RamInit {
    fn default() -> Self {
        Self {
            ram: vec![0u8; RAM_SIZE],
            stack: vec![0u8; STACK_SIZE],
        }
    }
}

impl RamInit {
    pub fn seeded(rng: &mut Rng) -> Self {
        let mut r = Self::default();
        for buf in [&mut r.ram, &mut r.stack] {
            for chunk in buf.chunks_exact_mut(4) {
                chunk.copy_from_slice(&rng.next_u32().to_be_bytes());
            }
        }
        r
    }

    pub fn write_u32_be(&mut self, addr: u32, val: u32) {
        let bytes = val.to_be_bytes();
        for (i, b) in bytes.into_iter().enumerate() {
            let a = addr.wrapping_add(i as u32);
            if a >= RAM_BASE && a < RAM_BASE + RAM_SIZE as u32 {
                self.ram[(a - RAM_BASE) as usize] = b;
            } else if a >= STACK_BASE && a < STACK_BASE + STACK_SIZE as u32 {
                self.stack[(a - STACK_BASE) as usize] = b;
            } else {
                panic!("write_u32_be out of test RAM: {a:#010x}");
            }
        }
    }

    pub fn write_u64_be(&mut self, addr: u32, val: u64) {
        self.write_u32_be(addr, (val >> 32) as u32);
        self.write_u32_be(addr.wrapping_add(4), val as u32);
    }

    pub fn write_f32_be(&mut self, addr: u32, val: f32) {
        self.write_u32_be(addr, val.to_bits());
    }

    pub fn write_f64_be(&mut self, addr: u32, val: f64) {
        self.write_u64_be(addr, val.to_bits());
    }
}

#[derive(Clone, Debug)]
pub struct InitState {
    pub r: [u32; 32],
    pub lr: u32,
    pub ctr: u32,
    pub xer: u32,
    pub cr: u32,
    pub gqr: [u32; 8],
    pub hid2: u32,
    pub fpscr: u32,
    pub fpr: [[f64; 2]; 32],
    pub budget: i32,
    pub max_insns: usize,
}

impl Default for InitState {
    fn default() -> Self {
        let mut r = [0u32; 32];
        r[1] = STACK_TOP - 0x200;
        Self {
            r,
            lr: RET_SENTINEL,
            ctr: 0,
            xer: 0,
            cr: 0,
            gqr: [0; 8],
            hid2: HID2_PSE | HID2_LSQE,
            fpscr: 0,
            fpr: [[0.0; 2]; 32],
            budget: 100_000,
            max_insns: 100_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitKind {
    Return,
    Svc,
    Budget,
    Other(u32),
}

#[derive(Clone, Debug)]
pub struct ExecSnapshot {
    pub exit: ExitKind,
    pub r: [u32; 32],
    pub pc: u32,
    pub lr: u32,
    pub ctr: u32,
    pub xer: u32,
    pub cr: u32,
    pub fpscr: u32,
    pub fpr: [[u64; 2]; 32],
    pub ram: Vec<u8>,
    pub stack: Vec<u8>,
    pub slow_hits: u64,
    pub interpreted: Vec<(u32, u32)>,
}

struct PpcSharedMem {
    code_base: u32,
    code: Vec<u8>,
    ram: Vec<u8>,
    stack: Vec<u8>,
    read_pages: Vec<*mut u8>,
    write_pages: Vec<*mut u8>,
    slow_hits: u64,
    interpreted: Vec<(u32, u32)>,
}

impl PpcSharedMem {
    fn new(ram: &RamInit, code_base: u32, code: &[u8]) -> Box<Self> {
        let mut s = Box::new(Self {
            code_base,
            code: code.to_vec(),
            ram: ram.ram.clone(),
            stack: ram.stack.clone(),
            read_pages: vec![null_mut(); 1 << 20],
            write_pages: vec![null_mut(); 1 << 20],
            slow_hits: 0,
            interpreted: Vec::new(),
        });
        for (i, page) in s.ram.chunks_mut(PAGE_SIZE).enumerate() {
            let idx = (RAM_BASE as usize >> 12) + i;
            s.read_pages[idx] = page.as_mut_ptr();
            s.write_pages[idx] = page.as_mut_ptr();
        }
        for (i, page) in s.stack.chunks_mut(PAGE_SIZE).enumerate() {
            let idx = (STACK_BASE as usize >> 12) + i;
            s.read_pages[idx] = page.as_mut_ptr();
            s.write_pages[idx] = page.as_mut_ptr();
        }
        s
    }

    fn reset(&mut self, ram: &RamInit, code_base: u32, code: &[u8]) {
        self.code_base = code_base;
        self.code.clear();
        self.code.extend_from_slice(code);
        self.ram.copy_from_slice(&ram.ram);
        self.stack.copy_from_slice(&ram.stack);
        self.slow_hits = 0;
        self.interpreted.clear();
    }

    #[inline]
    fn read_byte(&self, addr: u32) -> u8 {
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            self.ram[(addr - RAM_BASE) as usize]
        } else if addr >= STACK_BASE && addr < STACK_BASE + STACK_SIZE as u32 {
            self.stack[(addr - STACK_BASE) as usize]
        } else if addr >= self.code_base && ((addr - self.code_base) as usize) < self.code.len() {
            self.code[(addr - self.code_base) as usize]
        } else {
            0
        }
    }

    #[inline]
    fn write_byte(&mut self, addr: u32, val: u8) {
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            self.ram[(addr - RAM_BASE) as usize] = val;
        } else if addr >= STACK_BASE && addr < STACK_BASE + STACK_SIZE as u32 {
            self.stack[(addr - STACK_BASE) as usize] = val;
        }
    }
}

unsafe fn q_mem<'a>(ctx: *mut Ppc32Context) -> &'a mut PpcSharedMem {
    &mut *((*ctx).user as *mut PpcSharedMem)
}

unsafe extern "C" fn q_read8(ctx: *mut Ppc32Context, addr: u32) -> u8 {
    let m = q_mem(ctx);
    m.slow_hits += 1;
    m.read_byte(addr)
}

unsafe extern "C" fn q_read16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
    let m = q_mem(ctx);
    m.slow_hits += 1;
    u16::from_be_bytes([m.read_byte(addr), m.read_byte(addr.wrapping_add(1))])
}

unsafe extern "C" fn q_read32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
    let m = q_mem(ctx);
    m.slow_hits += 1;
    u32::from_be_bytes([
        m.read_byte(addr),
        m.read_byte(addr.wrapping_add(1)),
        m.read_byte(addr.wrapping_add(2)),
        m.read_byte(addr.wrapping_add(3)),
    ])
}

unsafe extern "C" fn q_write8(ctx: *mut Ppc32Context, addr: u32, val: u8) {
    let m = q_mem(ctx);
    m.slow_hits += 1;
    m.write_byte(addr, val);
}

unsafe extern "C" fn q_write16(ctx: *mut Ppc32Context, addr: u32, val: u16) {
    let m = q_mem(ctx);
    m.slow_hits += 1;
    for (i, b) in val.to_be_bytes().into_iter().enumerate() {
        m.write_byte(addr.wrapping_add(i as u32), b);
    }
}

unsafe extern "C" fn q_write32(ctx: *mut Ppc32Context, addr: u32, val: u32) {
    let m = q_mem(ctx);
    m.slow_hits += 1;
    for (i, b) in val.to_be_bytes().into_iter().enumerate() {
        m.write_byte(addr.wrapping_add(i as u32), b);
    }
}

unsafe extern "C" fn q_interpret(ctx: *mut Ppc32Context, addr: u32, opcode: u32) {
    let m = q_mem(ctx);
    m.interpreted.push((addr, opcode));
    (*ctx).exit = EXIT_UNWIND;
}

unsafe extern "C" fn q_lookup(_ctx: *mut Ppc32Context, _key: u32) -> Option<Ppc32Code> {
    None
}

static QUENCH_PPC_HOST: Ppc32Host = Ppc32Host {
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
// Unicorn vs Quench 3-Mode Differential Harness
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct CheckConfig {
    pub check_turbo: bool,
    pub check_lazy: bool,
    pub check_pc: bool,
    pub turbo_abi: bool,
    pub xer_mask: u32,
    pub fpscr_mask: u32,
    pub compare_fpr_mask: u32,
    pub allow_nan_payload_diff: bool,
    pub ignore_fctiw_upper: bool,
    pub allow_fma_1ulp: bool,
    pub fma_1ulp_fpr_mask: u32,
}

impl Default for CheckConfig {
    fn default() -> Self {
        Self {
            check_turbo: true,
            check_lazy: true,
            check_pc: true,
            turbo_abi: false,
            xer_mask: 0xFFFF_FFFF,
            fpscr_mask: 0,
            compare_fpr_mask: u32::MAX,
            allow_nan_payload_diff: false,
            ignore_fctiw_upper: false,
            allow_fma_1ulp: false,
            fma_1ulp_fpr_mask: u32::MAX,
        }
    }
}

pub struct PpcDiffHarness {
    uc: Unicorn<'static, ()>,
    mem: Box<PpcSharedMem>,
    #[cfg(target_pointer_width = "64")]
    arena: FastmemArena,
    zero_code: Vec<u8>,
}

impl Default for PpcDiffHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl PpcDiffHarness {
    pub fn new() -> Self {
        let mut uc = Unicorn::new(Arch::PPC, Mode::PPC32 | Mode::BIG_ENDIAN)
            .expect("Unicorn::new(PPC, PPC32 | BIG_ENDIAN) failed");
        uc.mem_map(CODE_BASE as u64, CODE_MAP_SIZE as u64, Prot::ALL)
            .expect("map CODE_BASE");
        uc.mem_map(UC_AUX_BASE as u64, UC_AUX_SIZE as u64, Prot::ALL)
            .expect("map UC_AUX_BASE");
        let mut aux = [0u8; 16];
        aux[0..4].copy_from_slice(&mtxer(0).to_be_bytes());
        aux[4..8].copy_from_slice(&blr().to_be_bytes());
        aux[8..12].copy_from_slice(&mfxer(0).to_be_bytes());
        aux[12..16].copy_from_slice(&blr().to_be_bytes());
        uc.mem_write(UC_AUX_BASE as u64, &aux).expect("write UC_AUX_BASE");
        uc.mem_map(RAM_BASE as u64, RAM_SIZE as u64, Prot::ALL)
            .expect("map RAM_BASE");
        uc.mem_map(STACK_BASE as u64, STACK_SIZE as u64, Prot::ALL)
            .expect("map STACK_BASE");

        let mem = PpcSharedMem::new(&RamInit::default(), CODE_BASE, &[]);
        #[cfg(target_pointer_width = "64")]
        let arena = {
            let mut a = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
            a.map_ram(RAM_BASE, RAM_SIZE).expect("map RAM_BASE in FastmemArena");
            a.map_ram(STACK_BASE, STACK_SIZE).expect("map STACK_BASE in FastmemArena");
            a
        };

        Self {
            uc,
            mem,
            #[cfg(target_pointer_width = "64")]
            arena,
            zero_code: vec![0u8; CODE_MAP_SIZE],
        }
    }

    pub fn run_unicorn(
        &mut self,
        program: &Program,
        entry: u32,
        init: &InitState,
        ram: &RamInit,
    ) -> ExecSnapshot {
        assert_eq!(program.text.base, CODE_BASE, "expected CODE_BASE");
        assert!(
            program.text.bytes.len() <= CODE_MAP_SIZE,
            "program exceeds CODE_MAP_SIZE"
        );
        self.uc.ctl_flush_tb().expect("ctl_flush_tb");
        self.uc
            .ctl_remove_cache(CODE_BASE as u64, (CODE_BASE as usize + CODE_MAP_SIZE) as u64)
            .expect("ctl_remove_cache");

        self.uc.mem_write(CODE_BASE as u64, &self.zero_code).expect("zero code");
        self.uc.mem_write(CODE_BASE as u64, &program.text.bytes).expect("write code");
        self.uc.mem_write(RAM_BASE as u64, &ram.ram).expect("write ram");
        self.uc.mem_write(STACK_BASE as u64, &ram.stack).expect("write stack");

        self.uc.reg_write(RegisterPPC::MSR, MSR_FP).expect("write MSR");
        for i in 0..32 {
            self.uc.reg_write(PPC_GPR_REGS[i], init.r[i] as u64).expect("write GPR");
            self.uc
                .reg_write(PPC_FPR_REGS[i], init.fpr[i][0].to_bits())
                .expect("write FPR");
        }
        self.uc.reg_write(RegisterPPC::LR, init.lr as u64).expect("write LR");
        self.uc.reg_write(RegisterPPC::CTR, init.ctr as u64).expect("write CTR");
        self.uc.reg_write(RegisterPPC::XER, init.xer as u64).expect("write XER");
        self.uc.reg_write(RegisterPPC::CR, init.cr as u64).expect("write CR");
        self.uc.reg_write(RegisterPPC::FPSCR, init.fpscr as u64).expect("write FPSCR");

        // Sync XER via architectural `mtxer r0` so QEMU splits SO/OV/CA fields accurately.
        self.uc.reg_write(RegisterPPC::R0, init.xer as u64).expect("write tmp R0");
        self.uc
            .emu_start(UC_AUX_BASE as u64, (UC_AUX_BASE + 4) as u64, 0, 2)
            .expect("aux mtxer");
        self.uc.reg_write(RegisterPPC::R0, init.r[0] as u64).expect("restore R0");

        let res = self.uc.emu_start(
            entry as u64,
            RET_SENTINEL as u64,
            0,
            init.max_insns,
        );
        let pc = self.uc.reg_read(RegisterPPC::PC).expect("read PC") as u32;
        let exit = match res {
            Ok(()) if pc == RET_SENTINEL => ExitKind::Return,
            Ok(()) => ExitKind::Budget,
            Err(e) => panic!(
                "Unicorn execution failed ({e:?}) at pc={pc:#010x}\n{}",
                dump_program(program)
            ),
        };

        let mut r = [0u32; 32];
        let mut fpr = [[0u64; 2]; 32];
        for i in 0..32 {
            r[i] = self.uc.reg_read(PPC_GPR_REGS[i]).expect("read GPR") as u32;
            fpr[i][0] = self.uc.reg_read(PPC_FPR_REGS[i]).expect("read FPR");
        }
        let lr = self.uc.reg_read(RegisterPPC::LR).expect("read LR") as u32;
        let ctr = self.uc.reg_read(RegisterPPC::CTR).expect("read CTR") as u32;
        let cr = self.uc.reg_read(RegisterPPC::CR).expect("read CR") as u32;
        let fpscr = self.uc.reg_read(RegisterPPC::FPSCR).expect("read FPSCR") as u32;

        // Read XER via architectural `mfxer r0` so QEMU merges split SO/OV/CA fields accurately.
        self.uc
            .emu_start((UC_AUX_BASE + 8) as u64, (UC_AUX_BASE + 12) as u64, 0, 2)
            .expect("aux mfxer");
        let xer = self.uc.reg_read(RegisterPPC::R0).expect("read mfxer R0") as u32;
        self.uc.reg_write(RegisterPPC::R0, r[0] as u64).expect("restore R0");
        self.uc.reg_write(RegisterPPC::PC, pc as u64).expect("restore PC");

        let mut out_ram = vec![0u8; RAM_SIZE];
        let mut out_stack = vec![0u8; STACK_SIZE];
        self.uc.mem_read(RAM_BASE as u64, &mut out_ram).expect("read ram");
        self.uc.mem_read(STACK_BASE as u64, &mut out_stack).expect("read stack");

        ExecSnapshot {
            exit,
            r,
            pc,
            lr,
            ctr,
            xer,
            cr,
            fpscr,
            fpr,
            ram: out_ram,
            stack: out_stack,
            slow_hits: 0,
            interpreted: Vec::new(),
        }
    }

    pub fn compile_loaded(program: &Program, opts: CompileOptions) -> (CompiledImage, LoadedModule) {
        let image = compile_ppc32_program(1, program.text.hash(), program, &[], opts, |_, _| {});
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
            fault_entries: image.fault_entries.clone(),
            fastmem_mask: image.fastmem_mask,
        };
        let loaded = cloned.into_loaded_exec().expect("into_loaded_exec failed");
        (image, loaded)
    }

    pub fn compile_lazy(program: &Program, opts: CompileOptions) -> LoadedModule {
        let code_arc: Arc<[u8]> = Arc::from(program.text.bytes.as_slice());
        LoadedModule::empty_lazy_for(
            GuestArch::Ppc32,
            opts,
            LazyConfig::default().with_reader(CodeReader::StaticSlice {
                base: program.text.base,
                bytes: code_arc,
            }),
        )
        .expect("empty_lazy_for(Ppc32) failed")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_quench(
        &mut self,
        module: &LoadedModule,
        program: &Program,
        entry: u32,
        init: &InitState,
        ram: &RamInit,
        mode: MemoryMode,
        lazy: bool,
    ) -> ExecSnapshot {
        self.mem.reset(ram, program.text.base, &program.text.bytes);
        let mut ctx = Ppc32Context {
            r: init.r,
            pc: entry,
            lr: init.lr,
            ctr: init.ctr,
            xer: init.xer,
            gqr: init.gqr,
            hid2: init.hid2,
            fpscr: init.fpscr,
            budget: init.budget,
            exit: EXIT_NONE,
            read_pages: self.mem.read_pages.as_ptr(),
            write_pages: self.mem.write_pages.as_ptr(),
            host: &QUENCH_PPC_HOST,
            user: (self.mem.as_mut() as *mut PpcSharedMem).cast(),
            fpr: init.fpr,
            ..Default::default()
        };
        ctx.set_cr_packed(init.cr);

        match mode {
            MemoryMode::PageTable => {
                if lazy {
                    assert!(
                        unsafe { module.enter_pc_ppc32(&mut ctx, entry) },
                        "lazy enter_pc_ppc32 failed for {entry:#010x}"
                    );
                } else {
                    let rx = module
                        .lookup_with_ppc32_ctx(entry, &ctx)
                        .unwrap_or_else(|| panic!("entry {entry:#010x} missing from module"));
                    unsafe { module.enter_ppc32(&mut ctx, rx) };
                }
            }
            MemoryMode::Fastmem { mask: None } | MemoryMode::FaultFastmem => {
                #[cfg(target_pointer_width = "64")]
                {
                    self.arena.write_slice(RAM_BASE, &ram.ram).expect("write ram arena");
                    self.arena.write_slice(STACK_BASE, &ram.stack).expect("write stack arena");
                    ctx.read_pages = self.arena.base_ptr() as *const *mut u8;
                    ctx.write_pages = self.arena.base_ptr() as *const *mut u8;
                    let rx = module
                        .lookup_with_ppc32_ctx(entry, &ctx)
                        .unwrap_or_else(|| panic!("entry {entry:#010x} missing from turbo module"));
                    unsafe { module.enter_ppc32(&mut ctx, rx) };
                    self.arena.read_slice(RAM_BASE, &mut self.mem.ram).expect("read ram arena");
                    self.arena.read_slice(STACK_BASE, &mut self.mem.stack).expect("read stack arena");
                }
                #[cfg(not(target_pointer_width = "64"))]
                {
                    unreachable!("64-bit host required for FastmemArena");
                }
            }
            MemoryMode::Fastmem { mask: Some(_) } => {
                panic!("use PageTable or unmasked Fastmem on PpcDiffHarness");
            }
        }

        let exit = match ctx.exit {
            EXIT_NONE => ExitKind::Return,
            EXIT_SVC => ExitKind::Svc,
            EXIT_BUDGET => ExitKind::Budget,
            other => ExitKind::Other(other),
        };
        let mut fpr = [[0u64; 2]; 32];
        for (i, slot) in fpr.iter_mut().enumerate() {
            slot[0] = ctx.fpr[i][0].to_bits();
            slot[1] = ctx.fpr[i][1].to_bits();
        }
        ExecSnapshot {
            exit,
            r: ctx.r,
            pc: ctx.pc,
            lr: ctx.lr,
            ctr: ctx.ctr,
            xer: ctx.xer,
            cr: ctx.cr_packed(),
            fpscr: ctx.fpscr,
            fpr,
            ram: self.mem.ram.clone(),
            stack: self.mem.stack.clone(),
            slow_hits: self.mem.slow_hits,
            interpreted: self.mem.interpreted.clone(),
        }
    }

    pub fn check_all(
        &mut self,
        label: &str,
        program: &Program,
        entry: u32,
        init: &InitState,
        ram: &RamInit,
        cfg: CheckConfig,
    ) -> (ExecSnapshot, ExecSnapshot) {
        let uc_snap = self.run_unicorn(program, entry, init, ram);

        let (_, def_mod) = Self::compile_loaded(program, CompileOptions::default());
        let def_snap = self.run_quench(
            &def_mod,
            program,
            entry,
            init,
            ram,
            MemoryMode::PageTable,
            false,
        );
        assert_match(label, "Quench(Default)", program, &uc_snap, &def_snap, cfg);

        if cfg.check_lazy {
            let lazy_mod = Self::compile_lazy(program, CompileOptions::default());
            let lazy_snap = self.run_quench(
                &lazy_mod,
                program,
                entry,
                init,
                ram,
                MemoryMode::PageTable,
                true,
            );
            assert!(
                lazy_mod.lazy_stats().compiled_functions >= 1,
                "[{label}] expected Quench(Lazy) to compile at least 1 function"
            );
            assert_match(label, "Quench(Lazy Default)", program, &uc_snap, &lazy_snap, cfg);
        }

        if cfg.check_turbo {
            let turbo_cfg = CheckConfig {
                turbo_abi: true,
                check_pc: false,
                ..cfg
            };
            let (_, turbo_mod) = Self::compile_loaded(program, CompileOptions::turbo_fastmem(None));
            let turbo_snap = self.run_quench(
                &turbo_mod,
                program,
                entry,
                init,
                ram,
                MemoryMode::Fastmem { mask: None },
                false,
            );
            assert_match(label, "Quench(Turbo)", program, &uc_snap, &turbo_snap, turbo_cfg);
        }

        (uc_snap, def_snap)
    }
}

fn first_diff_mem(a: &[u8], b: &[u8], base: u32, allow_nan_qword: bool) -> Option<String> {
    if !allow_nan_qword {
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if x != y {
                return Some(format!(
                    "offset {i:#x} (addr {:#010x}): oracle={x:#04x} quench={y:#04x}",
                    base + i as u32
                ));
            }
        }
        return None;
    }
    let mut i = 0usize;
    while i < a.len() {
        if a[i] != b[i] {
            let aligned4 = i & !3;
            if aligned4 + 4 <= a.len() {
                let ua = f32::from_bits(u32::from_be_bytes(a[aligned4..aligned4 + 4].try_into().unwrap()));
                let qb = f32::from_bits(u32::from_be_bytes(b[aligned4..aligned4 + 4].try_into().unwrap()));
                if ua.is_nan() && qb.is_nan() {
                    i = aligned4 + 4;
                    continue;
                }
            }
            let aligned = i & !7;
            if aligned + 8 <= a.len() {
                let ua = f64::from_bits(u64::from_be_bytes(a[aligned..aligned + 8].try_into().unwrap()));
                let qb = f64::from_bits(u64::from_be_bytes(b[aligned..aligned + 8].try_into().unwrap()));
                if ua.is_nan() && qb.is_nan() {
                    i = aligned + 8;
                    continue;
                }
            }
            return Some(format!(
                "offset {i:#x} (addr {:#010x}): oracle={:#04x} quench={:#04x}",
                base + i as u32,
                a[i],
                b[i]
            ));
        }
        i += 1;
    }
    None
}

pub fn assert_match(
    label: &str,
    backend: &str,
    program: &Program,
    oracle: &ExecSnapshot,
    quench: &ExecSnapshot,
    cfg: CheckConfig,
) {
    let fail = |msg: String| -> ! {
        panic!(
            "[{label}] {backend} != Unicorn: {msg}\n  uc : exit={:?} pc={:#010x} lr={:#010x} ctr={:#010x} xer={:#010x} cr={:#010x} fpscr={:#010x}\n  qch: exit={:?} pc={:#010x} lr={:#010x} ctr={:#010x} xer={:#010x} cr={:#010x} fpscr={:#010x}\n  uc.r ={:08x?}\n  qch.r={:08x?}\n{}",
            oracle.exit, oracle.pc, oracle.lr, oracle.ctr, oracle.xer, oracle.cr, oracle.fpscr,
            quench.exit, quench.pc, quench.lr, quench.ctr, quench.xer, quench.cr, quench.fpscr,
            oracle.r, quench.r, dump_program(program)
        );
    };

    if oracle.exit != quench.exit {
        fail(format!("exit mismatch: uc={:?} qch={:?}", oracle.exit, quench.exit));
    }
    if !quench.interpreted.is_empty() {
        fail(format!("unexpected interpret fallback: {:?}", quench.interpreted));
    }
    for i in 0..32 {
        if oracle.r[i] != quench.r[i] {
            fail(format!("r[{i}] mismatch: uc={:#010x} qch={:#010x}", oracle.r[i], quench.r[i]));
        }
    }
    if cfg.check_pc && !cfg.turbo_abi && oracle.pc != quench.pc {
        fail(format!("pc mismatch: uc={:#010x} qch={:#010x}", oracle.pc, quench.pc));
    }
    if oracle.lr != quench.lr {
        fail(format!("lr mismatch: uc={:#010x} qch={:#010x}", oracle.lr, quench.lr));
    }
    if oracle.ctr != quench.ctr {
        fail(format!("ctr mismatch: uc={:#010x} qch={:#010x}", oracle.ctr, quench.ctr));
    }
    if oracle.cr != quench.cr {
        fail(format!("cr mismatch: uc={:#010x} qch={:#010x}", oracle.cr, quench.cr));
    }
    if (oracle.xer & cfg.xer_mask) != (quench.xer & cfg.xer_mask) {
        fail(format!(
            "xer mismatch (mask {:#010x}): uc={:#010x} qch={:#010x}",
            cfg.xer_mask, oracle.xer, quench.xer
        ));
    }
    if cfg.fpscr_mask != 0 && (oracle.fpscr & cfg.fpscr_mask) != (quench.fpscr & cfg.fpscr_mask) {
        fail(format!(
            "fpscr mismatch (mask {:#010x}): uc={:#010x} qch={:#010x}",
            cfg.fpscr_mask, oracle.fpscr, quench.fpscr
        ));
    }
    for i in 0..32 {
        if (cfg.compare_fpr_mask & (1u32 << i)) == 0 {
            continue;
        }
        let a = oracle.fpr[i][0];
        let b = quench.fpr[i][0];
        if a != b {
            let fa = f64::from_bits(a);
            let fb = f64::from_bits(b);
            let nan_ok = cfg.allow_nan_payload_diff && fa.is_nan() && fb.is_nan();
            let fctiw_ok = cfg.ignore_fctiw_upper && (a as u32) == (b as u32);
            // Allow at most 1 ULP on `f64` fused multiply-add outputs when comparing baseline
            // non-FMA SSE2 (`mulsd` + `addsd`/`subsd`) against QEMU SoftFloat's `float64_muladd`.
            let fma_ok = cfg.allow_fma_1ulp
                && (cfg.fma_1ulp_fpr_mask & (1u32 << i)) != 0
                && fa.is_finite()
                && fb.is_finite()
                && (a >> 63) == (b >> 63)
                && a.abs_diff(b) <= 1;
            if !(nan_ok || fctiw_ok || fma_ok) {
                fail(format!(
                    "fpr[{i}].ps0 mismatch: uc={a:#018x} ({fa}) qch={b:#018x} ({fb})"
                ));
            }
        }
    }
    if let Some(d) = first_diff_mem(&oracle.ram, &quench.ram, RAM_BASE, cfg.allow_nan_payload_diff) {
        fail(format!("RAM mismatch at {d}"));
    }
    if let Some(d) = first_diff_mem(&oracle.stack, &quench.stack, STACK_BASE, cfg.allow_nan_payload_diff) {
        fail(format!("STACK mismatch at {d}"));
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Gekko Paired-Singles + `psq_*` Reference Checker
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PsRefState {
    pub r: [u32; 32],
    pub fpr: [[u64; 2]; 32],
    pub cr: [u32; 8],
    pub gqr: [u32; 8],
    pub hid2: u32,
    pub fpscr: u32,
    pub ram: Vec<u8>,
    pub stack: Vec<u8>,
}

impl PsRefState {
    pub fn from_init(init: &InitState, ram: &RamInit) -> Self {
        let mut cr = [0u32; 8];
        for (i, slot) in cr.iter_mut().enumerate() {
            *slot = (init.cr >> ((7 - i) * 4)) & 0xF;
        }
        let mut fpr = [[0u64; 2]; 32];
        for (i, slot) in fpr.iter_mut().enumerate() {
            slot[0] = init.fpr[i][0].to_bits();
            slot[1] = init.fpr[i][1].to_bits();
        }
        Self {
            r: init.r,
            fpr,
            cr,
            gqr: init.gqr,
            hid2: init.hid2,
            fpscr: init.fpscr,
            ram: ram.ram.clone(),
            stack: ram.stack.clone(),
        }
    }

    pub fn cr_packed(&self) -> u32 {
        let mut v = 0u32;
        for i in 0..8 {
            v |= (self.cr[i] & 0xF) << ((7 - i) * 4);
        }
        v
    }

    fn read8(&self, addr: u32) -> u8 {
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            self.ram[(addr - RAM_BASE) as usize]
        } else if addr >= STACK_BASE && addr < STACK_BASE + STACK_SIZE as u32 {
            self.stack[(addr - STACK_BASE) as usize]
        } else {
            panic!("PsRefState read8 out of bounds: {addr:#010x}")
        }
    }

    fn read16_be(&self, addr: u32) -> u16 {
        u16::from_be_bytes([self.read8(addr), self.read8(addr.wrapping_add(1))])
    }

    fn read32_be(&self, addr: u32) -> u32 {
        u32::from_be_bytes([
            self.read8(addr),
            self.read8(addr.wrapping_add(1)),
            self.read8(addr.wrapping_add(2)),
            self.read8(addr.wrapping_add(3)),
        ])
    }

    fn write8(&mut self, addr: u32, val: u8) {
        if addr >= RAM_BASE && addr < RAM_BASE + RAM_SIZE as u32 {
            self.ram[(addr - RAM_BASE) as usize] = val;
        } else if addr >= STACK_BASE && addr < STACK_BASE + STACK_SIZE as u32 {
            self.stack[(addr - STACK_BASE) as usize] = val;
        } else {
            panic!("PsRefState write8 out of bounds: {addr:#010x}")
        }
    }

    fn write16_be(&mut self, addr: u32, val: u16) {
        for (i, b) in val.to_be_bytes().into_iter().enumerate() {
            self.write8(addr.wrapping_add(i as u32), b);
        }
    }

    fn write32_be(&mut self, addr: u32, val: u32) {
        for (i, b) in val.to_be_bytes().into_iter().enumerate() {
            self.write8(addr.wrapping_add(i as u32), b);
        }
    }
}

#[cfg(all(unix, target_arch = "aarch64"))]
unsafe extern "C" {
    fn fegetround() -> i32;
    fn fesetround(round: i32) -> i32;
}

#[cfg(target_arch = "x86_64")]
const fn ppc_rn_to_mxcsr_rc(rn: u32) -> u32 {
    match rn & 3 {
        0 => 0x0000,
        1 => 0x6000,
        2 => 0x4000,
        _ => 0x2000,
    }
}

#[cfg(all(unix, target_arch = "aarch64"))]
const fn ppc_rn_to_fe(rn: u32) -> i32 {
    match rn & 3 {
        0 => 0x0000_0000,
        1 => 0x00C0_0000,
        2 => 0x0040_0000,
        _ => 0x0080_0000,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn get_mxcsr() -> u32 {
    let mut val = 0u32;
    unsafe {
        core::arch::asm!("stmxcsr [{}]", in(reg) &mut val, options(nostack, preserves_flags));
    }
    val
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn set_mxcsr(val: u32) {
    unsafe {
        core::arch::asm!("ldmxcsr [{}]", in(reg) &val, options(nostack, preserves_flags, readonly));
    }
}

struct RoundGuard(u32);

impl RoundGuard {
    fn new(ppc_rn: u32) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let old = get_mxcsr();
            set_mxcsr((old & !0x6000) | ppc_rn_to_mxcsr_rc(ppc_rn));
            Self(old)
        }
        #[cfg(all(unix, target_arch = "aarch64"))]
        unsafe {
            let old = fegetround();
            let _ = fesetround(ppc_rn_to_fe(ppc_rn));
            Self(old as u32)
        }
        #[cfg(not(any(target_arch = "x86_64", all(unix, target_arch = "aarch64"))))]
        {
            let _ = ppc_rn;
            Self(0)
        }
    }
}

impl Drop for RoundGuard {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            set_mxcsr(self.0);
        }
        #[cfg(all(unix, target_arch = "aarch64"))]
        unsafe {
            let _ = fesetround(self.0 as i32);
        }
    }
}

#[inline(never)]
fn fp_div_rn(a: f64, b: f64, rn: u32) -> f64 {
    let _g = RoundGuard::new(rn);
    std::hint::black_box(std::hint::black_box(a) / std::hint::black_box(b))
}

#[inline]
fn ref_neg_b(b: f64) -> f64 {
    if b.is_nan() { b } else { f64::from_bits(b.to_bits() ^ (1u64 << 63)) }
}

#[inline]
fn ref_quantize_i32(val: f64, scale: f64, min: i32, max: i32) -> i32 {
    let s = val * scale;
    if s.is_nan() {
        0
    } else {
        (s as i32).clamp(min, max)
    }
}

#[inline]
fn ref_fp_cmp(a: f64, b: f64) -> u32 {
    if a.is_nan() || b.is_nan() {
        1
    } else if a < b {
        8
    } else if a > b {
        4
    } else {
        2
    }
}

#[inline]
fn ref_ps_sel(a: f64, c: f64, b: f64) -> f64 {
    if a >= 0.0 { c } else { b }
}

/// Executes a straight-line sequence of Gekko Paired-Singles, `psq_l*`/`psq_st*`,
/// `mtgqr`/`mfgqr`, `li`/`lis`/`ori`, and terminating `blr` against `st`.
pub fn ref_exec_paired_singles(words: &[u32], st: &mut PsRefState) {
    for &insn in words {
        if insn == blr() {
            break;
        }
        let op = insn >> 26;
        let frd = ((insn >> 21) & 31) as usize;
        let fra = ((insn >> 16) & 31) as usize;
        let frb = ((insn >> 11) & 31) as usize;
        let frc = ((insn >> 6) & 31) as usize;
        let xo_5 = (insn >> 1) & 0x1F;
        let xo_6 = (insn >> 1) & 0x3F;
        let xo_10 = (insn >> 1) & 0x3FF;

        match op {
            14 => {
                // addi / li
                let base = if fra == 0 { 0 } else { st.r[fra] };
                let simm = (insn as i16) as i32 as u32;
                st.r[frd] = base.wrapping_add(simm);
            }
            15 => {
                // addis / lis
                let base = if fra == 0 { 0 } else { st.r[fra] };
                let hi = ((insn as i16) as i32 as u32) << 16;
                st.r[frd] = base.wrapping_add(hi);
            }
            24 => {
                // ori
                st.r[fra] = st.r[frd] | (insn & 0xFFFF);
            }
            31 if xo_10 == 467 => {
                let spr = ((insn >> 16) & 31) | (((insn >> 11) & 31) << 5);
                if (912..=919).contains(&spr) {
                    st.gqr[(spr - 912) as usize] = st.r[frd];
                } else if spr == 920 {
                    st.hid2 = st.r[frd];
                } else {
                    panic!("unsupported mtspr {spr} in ref_exec_paired_singles");
                }
            }
            31 if xo_10 == 339 => {
                let spr = ((insn >> 16) & 31) | (((insn >> 11) & 31) << 5);
                if (912..=919).contains(&spr) {
                    st.r[frd] = st.gqr[(spr - 912) as usize];
                } else if spr == 920 {
                    st.r[frd] = st.hid2;
                } else {
                    panic!("unsupported mfspr {spr} in ref_exec_paired_singles");
                }
            }
            56 | 57 | 60 | 61 => {
                let w = ((insn >> 15) & 1) != 0;
                let gqr = st.gqr[((insn >> 12) & 7) as usize];
                let d = (((insn & 0xFFF) as i32) << 20 >> 20) as u32;
                let base = if fra == 0 { 0 } else { st.r[fra] };
                let ea = base.wrapping_add(d);
                let is_store = op >= 60;
                let update = op == 57 || op == 61;
                ref_psq(st, frd, ea, gqr, w, is_store);
                if update && fra != 0 {
                    st.r[fra] = ea;
                }
            }
            4 => {
                if (insn & 1) == 0 && matches!(xo_6, 6 | 38 | 7 | 39) {
                    let w = ((insn >> 10) & 1) != 0;
                    let gqr = st.gqr[((insn >> 7) & 7) as usize];
                    let base = if fra == 0 { 0 } else { st.r[fra] };
                    let ea = base.wrapping_add(st.r[frb]);
                    let is_store = xo_6 == 7 || xo_6 == 39;
                    let update = xo_6 == 38 || xo_6 == 39;
                    ref_psq(st, frd, ea, gqr, w, is_store);
                    if update && fra != 0 {
                        st.r[fra] = ea;
                    }
                    continue;
                }

                let a0 = f64::from_bits(st.fpr[fra][0]);
                let a1 = f64::from_bits(st.fpr[fra][1]);
                let b0 = f64::from_bits(st.fpr[frb][0]);
                let b1 = f64::from_bits(st.fpr[frb][1]);
                let c0 = f64::from_bits(st.fpr[frc][0]);
                let c1 = f64::from_bits(st.fpr[frc][1]);
                let rn = st.fpscr & 3;
                let ftz = (st.fpscr & 4) != 0;
                let mul_zero = |x: f64, y: f64| {
                    f64::from_bits((x.to_bits() ^ y.to_bits()) & (1u64 << 63))
                };

                let handled = match xo_5 {
                    21 => {
                        st.fpr[frd][0] = round_f64_to_f32_rn(soft_fma_f64(a0, 1.0, b0, rn), rn, ftz).to_bits();
                        st.fpr[frd][1] = round_f64_to_f32_rn(soft_fma_f64(a1, 1.0, b1, rn), rn, ftz).to_bits();
                        true
                    }
                    20 => {
                        st.fpr[frd][0] = round_f64_to_f32_rn(soft_fma_f64(a0, 1.0, ref_neg_b(b0), rn), rn, ftz).to_bits();
                        st.fpr[frd][1] = round_f64_to_f32_rn(soft_fma_f64(a1, 1.0, ref_neg_b(b1), rn), rn, ftz).to_bits();
                        true
                    }
                    18 => {
                        st.fpr[frd][0] = round_f64_to_f32_rn(fp_div_rn(a0, b0, rn), rn, ftz).to_bits();
                        st.fpr[frd][1] = round_f64_to_f32_rn(fp_div_rn(a1, b1, rn), rn, ftz).to_bits();
                        true
                    }
                    25 => {
                        let c0r = force_25_bit(c0);
                        let c1r = force_25_bit(c1);
                        st.fpr[frd][0] = round_f64_to_f32_rn(soft_fma_f64(a0, c0r, mul_zero(a0, c0r), rn), rn, ftz).to_bits();
                        st.fpr[frd][1] = round_f64_to_f32_rn(soft_fma_f64(a1, c1r, mul_zero(a1, c1r), rn), rn, ftz).to_bits();
                        true
                    }
                    12 => {
                        let c0r = force_25_bit(c0);
                        st.fpr[frd][0] = round_f64_to_f32_rn(soft_fma_f64(a0, c0r, mul_zero(a0, c0r), rn), rn, ftz).to_bits();
                        st.fpr[frd][1] = round_f64_to_f32_rn(soft_fma_f64(a1, c0r, mul_zero(a1, c0r), rn), rn, ftz).to_bits();
                        true
                    }
                    13 => {
                        let c1r = force_25_bit(c1);
                        st.fpr[frd][0] = round_f64_to_f32_rn(soft_fma_f64(a0, c1r, mul_zero(a0, c1r), rn), rn, ftz).to_bits();
                        st.fpr[frd][1] = round_f64_to_f32_rn(soft_fma_f64(a1, c1r, mul_zero(a1, c1r), rn), rn, ftz).to_bits();
                        true
                    }
                    29 => {
                        let c0r = force_25_bit(c0);
                        let c1r = force_25_bit(c1);
                        st.fpr[frd][0] = soft_fma_f32_single(a0, c0r, b0, rn, ftz).to_bits();
                        st.fpr[frd][1] = soft_fma_f32_single(a1, c1r, b1, rn, ftz).to_bits();
                        true
                    }
                    28 => {
                        let c0r = force_25_bit(c0);
                        let c1r = force_25_bit(c1);
                        st.fpr[frd][0] = soft_fma_f32_single(a0, c0r, ref_neg_b(b0), rn, ftz).to_bits();
                        st.fpr[frd][1] = soft_fma_f32_single(a1, c1r, ref_neg_b(b1), rn, ftz).to_bits();
                        true
                    }
                    31 => {
                        let c0r = force_25_bit(c0);
                        let c1r = force_25_bit(c1);
                        st.fpr[frd][0] = ppc_neg_f64(soft_fma_f32_single(a0, c0r, b0, rn, ftz)).to_bits();
                        st.fpr[frd][1] = ppc_neg_f64(soft_fma_f32_single(a1, c1r, b1, rn, ftz)).to_bits();
                        true
                    }
                    30 => {
                        let c0r = force_25_bit(c0);
                        let c1r = force_25_bit(c1);
                        st.fpr[frd][0] = ppc_neg_f64(soft_fma_f32_single(a0, c0r, ref_neg_b(b0), rn, ftz)).to_bits();
                        st.fpr[frd][1] = ppc_neg_f64(soft_fma_f32_single(a1, c1r, ref_neg_b(b1), rn, ftz)).to_bits();
                        true
                    }
                    14 => {
                        let c0r = force_25_bit(c0);
                        st.fpr[frd][0] = soft_fma_f32_single(a0, c0r, b0, rn, ftz).to_bits();
                        st.fpr[frd][1] = soft_fma_f32_single(a1, c0r, b1, rn, ftz).to_bits();
                        true
                    }
                    15 => {
                        let c1r = force_25_bit(c1);
                        st.fpr[frd][0] = soft_fma_f32_single(a0, c1r, b0, rn, ftz).to_bits();
                        st.fpr[frd][1] = soft_fma_f32_single(a1, c1r, b1, rn, ftz).to_bits();
                        true
                    }
                    10 => {
                        // ps_sum0: ps0 rounded, ps1 rounded from frC.ps1
                        st.fpr[frd][0] = round_f64_to_f32_rn(soft_fma_f64(a0, 1.0, b1, rn), rn, ftz).to_bits();
                        st.fpr[frd][1] = round_f64_to_f32_rn(c1, rn, ftz).to_bits();
                        true
                    }
                    11 => {
                        // ps_sum1: ps0 rounded from frC.ps0, ps1 rounded
                        st.fpr[frd][0] = round_f64_to_f32_rn(c0, rn, ftz).to_bits();
                        st.fpr[frd][1] = round_f64_to_f32_rn(soft_fma_f64(a0, 1.0, b1, rn), rn, ftz).to_bits();
                        true
                    }
                    23 => {
                        st.fpr[frd][0] = ref_ps_sel(a0, c0, b0).to_bits();
                        st.fpr[frd][1] = ref_ps_sel(a1, c1, b1).to_bits();
                        true
                    }
                    _ => false,
                };
                if handled {
                    continue;
                }

                match xo_10 {
                    0 | 32 => {
                        let bf = ((insn >> 23) & 7) as usize;
                        let c = ref_fp_cmp(a0, b0);
                        st.cr[bf] = c;
                        st.fpscr = (st.fpscr & !0xF000) | (c << 12);
                    }
                    64 | 96 => {
                        let bf = ((insn >> 23) & 7) as usize;
                        let c = ref_fp_cmp(a1, b1);
                        st.cr[bf] = c;
                        st.fpscr = (st.fpscr & !0xF000) | (c << 12);
                    }
                    72 => {
                        st.fpr[frd] = st.fpr[frb];
                    }
                    264 => {
                        st.fpr[frd][0] = st.fpr[frb][0] & 0x7FFF_FFFF_FFFF_FFFF;
                        st.fpr[frd][1] = st.fpr[frb][1] & 0x7FFF_FFFF_FFFF_FFFF;
                    }
                    136 => {
                        st.fpr[frd][0] = st.fpr[frb][0] | 0x8000_0000_0000_0000;
                        st.fpr[frd][1] = st.fpr[frb][1] | 0x8000_0000_0000_0000;
                    }
                    40 => {
                        st.fpr[frd][0] = st.fpr[frb][0] ^ 0x8000_0000_0000_0000;
                        st.fpr[frd][1] = st.fpr[frb][1] ^ 0x8000_0000_0000_0000;
                    }
                    528 => {
                        let (v0, v1) = (st.fpr[fra][0], st.fpr[frb][0]);
                        st.fpr[frd] = [v0, v1];
                    }
                    560 => {
                        let (v0, v1) = (st.fpr[fra][0], st.fpr[frb][1]);
                        st.fpr[frd] = [v0, v1];
                    }
                    592 => {
                        let (v0, v1) = (st.fpr[fra][1], st.fpr[frb][0]);
                        st.fpr[frd] = [v0, v1];
                    }
                    624 => {
                        let (v0, v1) = (st.fpr[fra][1], st.fpr[frb][1]);
                        st.fpr[frd] = [v0, v1];
                    }
                    _ => panic!("unsupported op4 insn {insn:#010x} (xo10={xo_10}) in ref"),
                }
            }
            _ => panic!("unsupported insn {insn:#010x} in ref_exec_paired_singles"),
        }
    }
}

fn ref_psq(st: &mut PsRefState, fr: usize, ea: u32, gqr: u32, w: bool, is_store: bool) {
    if is_store {
        let st_scale = (((((gqr >> 8) & 0x3F) as i8) << 2) >> 2) as i32;
        let st_type = gqr & 7;
        let scale = f64::from_bits(((1023 + st_scale) as u64) << 52);
        let ps0 = f64::from_bits(st.fpr[fr][0]);
        let ps1 = f64::from_bits(st.fpr[fr][1]);
        match st_type {
            0 => {
                let rn = st.fpscr & 3;
                let ftz = (st.fpscr & 4) != 0;
                st.write32_be(ea, (round_f64_to_f32_rn(ps0, rn, ftz) as f32).to_bits());
                if !w {
                    st.write32_be(ea.wrapping_add(4), (round_f64_to_f32_rn(ps1, rn, ftz) as f32).to_bits());
                }
            }
            4 => {
                st.write8(ea, ref_quantize_i32(ps0, scale, 0, 255) as u8);
                if !w {
                    st.write8(ea.wrapping_add(1), ref_quantize_i32(ps1, scale, 0, 255) as u8);
                }
            }
            5 => {
                st.write16_be(ea, ref_quantize_i32(ps0, scale, 0, 65535) as u16);
                if !w {
                    st.write16_be(ea.wrapping_add(2), ref_quantize_i32(ps1, scale, 0, 65535) as u16);
                }
            }
            6 => {
                st.write8(ea, ref_quantize_i32(ps0, scale, -128, 127) as i8 as u8);
                if !w {
                    st.write8(ea.wrapping_add(1), ref_quantize_i32(ps1, scale, -128, 127) as i8 as u8);
                }
            }
            7 => {
                st.write16_be(ea, ref_quantize_i32(ps0, scale, -32768, 32767) as i16 as u16);
                if !w {
                    st.write16_be(ea.wrapping_add(2), ref_quantize_i32(ps1, scale, -32768, 32767) as i16 as u16);
                }
            }
            _ => {}
        }
    } else {
        let ld_scale = (((((gqr >> 24) & 0x3F) as i8) << 2) >> 2) as i32;
        let ld_type = (gqr >> 16) & 7;
        let dequant = f64::from_bits(((1023 - ld_scale) as u64) << 52);
        let (ps0, ps1) = match ld_type {
            0 => {
                let v0 = f32::from_bits(st.read32_be(ea)) as f64;
                let v1 = if w { 1.0 } else { f32::from_bits(st.read32_be(ea.wrapping_add(4))) as f64 };
                (v0, v1)
            }
            4 => {
                let v0 = ((st.read8(ea) as f64 * dequant) as f32) as f64;
                let v1 = if w { 1.0 } else { ((st.read8(ea.wrapping_add(1)) as f64 * dequant) as f32) as f64 };
                (v0, v1)
            }
            5 => {
                let v0 = ((st.read16_be(ea) as f64 * dequant) as f32) as f64;
                let v1 = if w { 1.0 } else { ((st.read16_be(ea.wrapping_add(2)) as f64 * dequant) as f32) as f64 };
                (v0, v1)
            }
            6 => {
                let v0 = (((st.read8(ea) as i8) as f64 * dequant) as f32) as f64;
                let v1 = if w { 1.0 } else { (((st.read8(ea.wrapping_add(1)) as i8) as f64 * dequant) as f32) as f64 };
                (v0, v1)
            }
            7 => {
                let v0 = (((st.read16_be(ea) as i16) as f64 * dequant) as f32) as f64;
                let v1 = if w { 1.0 } else { (((st.read16_be(ea.wrapping_add(2)) as i16) as f64 * dequant) as f32) as f64 };
                (v0, v1)
            }
            _ => (0.0, if w { 1.0 } else { 0.0 }),
        };
        st.fpr[fr][0] = ps0.to_bits();
        st.fpr[fr][1] = ps1.to_bits();
    }
}

pub fn assert_ps_match(
    label: &str,
    backend: &str,
    program: &Program,
    ref_s: &PsRefState,
    qch: &ExecSnapshot,
    allow_nan_payload_diff: bool,
) {
    let fail = |msg: String| -> ! {
        panic!(
            "[{label}] {backend} != PsRef: {msg}\n  ref.cr={:#010x} qch.cr={:#010x}\n  ref.fpscr={:#010x} qch.fpscr={:#010x}\n{}",
            ref_s.cr_packed(),
            qch.cr,
            ref_s.fpscr,
            qch.fpscr,
            dump_program(program)
        );
    };
    if qch.exit != ExitKind::Return {
        fail(format!("exit mismatch: {:?}", qch.exit));
    }
    if !qch.interpreted.is_empty() {
        fail(format!("unexpected interpret fallback: {:?}", qch.interpreted));
    }
    for i in 0..32 {
        if ref_s.r[i] != qch.r[i] {
            fail(format!("r[{i}] mismatch: ref={:#010x} qch={:#010x}", ref_s.r[i], qch.r[i]));
        }
    }
    if ref_s.cr_packed() != qch.cr {
        fail(format!("cr mismatch: ref={:#010x} qch={:#010x}", ref_s.cr_packed(), qch.cr));
    }
    if (ref_s.fpscr & 0xF000) != (qch.fpscr & 0xF000) {
        fail(format!(
            "fpscr.FPCC mismatch: ref={:#010x} qch={:#010x}",
            ref_s.fpscr, qch.fpscr
        ));
    }
    for i in 0..32 {
        for lane in 0..2 {
            let a = ref_s.fpr[i][lane];
            let b = qch.fpr[i][lane];
            if a != b {
                let fa = f64::from_bits(a);
                let fb = f64::from_bits(b);
                if !(allow_nan_payload_diff && fa.is_nan() && fb.is_nan()) {
                    fail(format!(
                        "fpr[{i}].ps{lane} mismatch: ref={a:#018x} ({fa}) qch={b:#018x} ({fb})"
                    ));
                }
            }
        }
    }
    if let Some(d) = first_diff_mem(&ref_s.ram, &qch.ram, RAM_BASE, allow_nan_payload_diff) {
        fail(format!("RAM mismatch at {d}"));
    }
    if let Some(d) = first_diff_mem(&ref_s.stack, &qch.stack, STACK_BASE, allow_nan_payload_diff) {
        fail(format!("STACK mismatch at {d}"));
    }
}
