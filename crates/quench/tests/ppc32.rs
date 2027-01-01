//! PowerPC 32-bit (GameCube Gekko / Wii Broadway) integration test suite.
//!
//! Includes a completely independent pure-Rust reference interpreter (`PpcRefInterp`),
//! differential verification across `PageTable`, `Fastmem { mask: None }`,
//! `Fastmem { mask: Some(0x3_FFFF) }`, `Turbo`, and pure-lazy (`empty_lazy_for`),
//! plus `QUENCH01` cache roundtrip, `.rel` overlay invalidation, `Ppc32OverrideFn`
//! + `call_original_ppc32`, `EXIT_SVC`, `EXIT_BUDGET`, and `EXIT_UNWIND` tests.

#![cfg(all(not(target_os = "horizon"), any(target_arch = "x86_64", target_arch = "aarch64")))]

use std::ffi::c_void;
use std::io::Cursor;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use quench::arch::ppc32::abi::{
    HID2_LSQE, HID2_PSE, MSR_DR, MSR_EE, MSR_FP, MSR_IR, MSR_ME, MSR_POW, MSR_PR, MSR_RI, XER_CA,
    XER_OV, XER_SO,
};
use quench::arch::ppc32::fp::{
    force_25_bit, ppc_neg_f64, round_f64_to_f32_rn, soft_fma_f32_single, soft_fma_f64,
};
use quench::binary::{Program, SeedSource, Segment};
use quench::{
    call_original_ppc32, compile_ppc32_program, compile_program, CodeReader, CompileOptions,
    CompiledImage, GuestArch, HostArch, LazyConfig, LoadedModule, MemoryMode, Ppc32Code,
    Ppc32Context, Ppc32ExecContext, Ppc32Host, CACHE_FLAG_PPC_MSR_FP, CACHE_FLAG_X64_FMA3,
    EXIT_BUDGET, EXIT_NONE, EXIT_SVC, EXIT_UNWIND,
};
#[cfg(target_pointer_width = "64")]
use quench::FastmemArena;

const PAGE_SIZE: usize = 0x1000;
const BASE: u32 = 0x8000_0000;
const HEAP: u32 = 0x8001_0000;
const HEAP_SIZE: usize = 0x4000;
const SLOW_BASE: u32 = 0x8002_0000;
const SLOW_SIZE: usize = 0x2000;
const STACK_BASE: u32 = 0x8003_0000;
const STACK_SIZE: usize = 0x4000;
const STACK_TOP: u32 = STACK_BASE + STACK_SIZE as u32;
const OVERLAY_BASE: u32 = 0x8040_0000;
const RETURN: u32 = 0xFFFF_FFF0;

const MASKED_SIZE: usize = 0x4_0000;
const MASKED_MASK: u32 = (MASKED_SIZE - 1) as u32; // 0x3_FFFF

// SPR numbers (PowerPC / Gekko)
const SPR_XER: u32 = 1;
const SPR_LR: u32 = 8;
const SPR_CTR: u32 = 9;
const SPR_HID2: u32 = 920;

// ---------------------------------------------------------------------------
// PowerPC 32-bit / Gekko / Broadway Big-Endian Encoding Helpers
// ---------------------------------------------------------------------------

const fn d_form(op: u32, rd: u32, ra: u32, imm: i16) -> u32 {
    (op << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((imm as u16) as u32)
}
const fn d_uform(op: u32, rs: u32, ra: u32, uimm: u16) -> u32 {
    (op << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | (uimm as u32)
}
const fn x_form(op: u32, rd: u32, ra: u32, rb: u32, xo: u32, rc: bool) -> u32 {
    (op << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((rb & 31) << 11) | (xo << 1) | (rc as u32)
}
const fn xo_form(rd: u32, ra: u32, rb: u32, oe: bool, xo: u32, rc: bool) -> u32 {
    (31 << 26)
        | ((rd & 31) << 21)
        | ((ra & 31) << 16)
        | ((rb & 31) << 11)
        | ((oe as u32) << 10)
        | (xo << 1)
        | (rc as u32)
}
const fn m_imm(op: u32, rs: u32, ra: u32, sh: u32, mb: u32, me: u32, rc: bool) -> u32 {
    (op << 26)
        | ((rs & 31) << 21)
        | ((ra & 31) << 16)
        | ((sh & 31) << 11)
        | ((mb & 31) << 6)
        | ((me & 31) << 1)
        | (rc as u32)
}
const fn m_reg(rs: u32, ra: u32, rb: u32, mb: u32, me: u32, rc: bool) -> u32 {
    (23 << 26)
        | ((rs & 31) << 21)
        | ((ra & 31) << 16)
        | ((rb & 31) << 11)
        | ((mb & 31) << 6)
        | ((me & 31) << 1)
        | (rc as u32)
}
const fn i_form(cur: u32, target: u32, aa: bool, lk: bool) -> u32 {
    let li = if aa { target } else { target.wrapping_sub(cur) };
    (18 << 26) | (li & 0x03FF_FFFC) | ((aa as u32) << 1) | (lk as u32)
}
const fn b_form(bo: u32, bi: u32, cur: u32, target: u32, aa: bool, lk: bool) -> u32 {
    let bd = if aa { target } else { target.wrapping_sub(cur) };
    (16 << 26) | ((bo & 31) << 21) | ((bi & 31) << 16) | (bd & 0xFFFC) | ((aa as u32) << 1) | (lk as u32)
}
const fn xl_form(bo: u32, bi: u32, bb: u32, xo: u32, lk: bool) -> u32 {
    (19 << 26) | ((bo & 31) << 21) | ((bi & 31) << 16) | ((bb & 31) << 11) | (xo << 1) | (lk as u32)
}
const fn a_form(op: u32, frd: u32, fra: u32, frb: u32, frc: u32, xo: u32, rc: bool) -> u32 {
    (op << 26)
        | ((frd & 31) << 21)
        | ((fra & 31) << 16)
        | ((frb & 31) << 11)
        | ((frc & 31) << 6)
        | ((xo & 31) << 1)
        | (rc as u32)
}
const fn mfspr(rd: u32, spr: u32) -> u32 {
    x_form(31, rd, spr & 31, (spr >> 5) & 31, 339, false)
}
const fn mtspr(spr: u32, rs: u32) -> u32 {
    x_form(31, rs, spr & 31, (spr >> 5) & 31, 467, false)
}
const fn mtcrf(fxm: u32, rs: u32) -> u32 {
    (31 << 26) | ((rs & 31) << 21) | ((fxm & 0xFF) << 12) | (144 << 1)
}
const fn mfcr(rd: u32) -> u32 {
    x_form(31, rd, 0, 0, 19, false)
}
const fn cmp_imm(bf: u32, ra: u32, simm: i16) -> u32 {
    d_form(11, bf << 2, ra, simm)
}
const fn cmpl_imm(bf: u32, ra: u32, uimm: u16) -> u32 {
    d_uform(10, bf << 2, ra, uimm)
}
const fn cmp_reg(bf: u32, ra: u32, rb: u32) -> u32 {
    x_form(31, bf << 2, ra, rb, 0, false)
}
const fn cmpl_reg(bf: u32, ra: u32, rb: u32) -> u32 {
    x_form(31, bf << 2, ra, rb, 32, false)
}
const fn fcmp(op: u32, bf: u32, fra: u32, frb: u32, xo: u32) -> u32 {
    (op << 26) | ((bf & 7) << 23) | ((fra & 31) << 16) | ((frb & 31) << 11) | (xo << 1)
}
const fn mtfsf(fm: u32, frb: u32, rc: bool) -> u32 {
    (63 << 26) | ((fm & 0xFF) << 17) | ((frb & 31) << 11) | (711 << 1) | (rc as u32)
}
const fn mtfsfi(bf: u32, imm4: u32, rc: bool) -> u32 {
    (63 << 26) | ((bf & 7) << 23) | ((imm4 & 0xF) << 12) | (134 << 1) | (rc as u32)
}
const fn mtfsb(crbd: u32, set: bool, rc: bool) -> u32 {
    (63 << 26) | ((crbd & 31) << 21) | ((if set { 38 } else { 70 }) << 1) | (rc as u32)
}
const fn mcrfs(bf: u32, bfa: u32) -> u32 {
    (63 << 26) | ((bf & 7) << 23) | ((bfa & 7) << 18) | (64 << 1)
}
const fn mffs(frd: u32, rc: bool) -> u32 {
    x_form(63, frd, 0, 0, 583, rc)
}
const fn psq_d(op: u32, fr: u32, ra: u32, w: u32, gqr: u32, disp: i16) -> u32 {
    (op << 26)
        | ((fr & 31) << 21)
        | ((ra & 31) << 16)
        | ((w & 1) << 15)
        | ((gqr & 7) << 12)
        | (((disp as u16) as u32) & 0xFFF)
}
const fn psq_x(fr: u32, ra: u32, rb: u32, w: u32, gqr: u32, xo: u32) -> u32 {
    (4 << 26)
        | ((fr & 31) << 21)
        | ((ra & 31) << 16)
        | ((rb & 31) << 11)
        | ((w & 1) << 10)
        | ((gqr & 7) << 7)
        | ((xo & 63) << 1)
}
const fn sc() -> u32 {
    (17 << 26) | 2
}
const fn blr() -> u32 {
    xl_form(20, 0, 0, 16, false)
}
const fn bctr() -> u32 {
    xl_form(20, 0, 0, 528, false)
}
const fn bctrl() -> u32 {
    xl_form(20, 0, 0, 528, true)
}
const fn nop() -> u32 {
    d_uform(24, 0, 0, 0)
}
const fn gqr_val(ld_scale: i8, ld_type: u32, st_scale: i8, st_type: u32) -> u32 {
    (((ld_scale as u8 & 0x3F) as u32) << 24)
        | ((ld_type & 7) << 16)
        | (((st_scale as u8 & 0x3F) as u32) << 8)
        | (st_type & 7)
}

struct PpcBuilder {
    base: u32,
    bytes: Vec<u8>,
}

impl PpcBuilder {
    fn new(base: u32) -> Self {
        Self { base, bytes: Vec::new() }
    }
    fn addr(&self) -> u32 {
        self.base + self.bytes.len() as u32
    }
    fn emit(&mut self, insn: u32) -> u32 {
        let a = self.addr();
        self.bytes.extend_from_slice(&insn.to_be_bytes());
        a
    }
    fn patch(&mut self, addr: u32, insn: u32) {
        let off = (addr - self.base) as usize;
        self.bytes[off..off + 4].copy_from_slice(&insn.to_be_bytes());
    }
}

// ---------------------------------------------------------------------------
// Portable Host FP Rounding Mode Guard (for exact IEEE FPSCR.RN in oracle)
// ---------------------------------------------------------------------------

#[cfg(all(unix, target_arch = "aarch64"))]
unsafe extern "C" {
    fn fegetround() -> i32;
    fn fesetround(round: i32) -> i32;
}

#[cfg(target_arch = "x86_64")]
const fn ppc_rn_to_mxcsr_rc(rn: u32) -> u32 {
    match rn & 3 {
        0 => 0x0000, // RN
        1 => 0x6000, // RZ
        2 => 0x4000, // +Inf
        _ => 0x2000, // -Inf
    }
}

#[cfg(all(unix, target_arch = "aarch64"))]
const fn ppc_rn_to_fe(rn: u32) -> i32 {
    match rn & 3 {
        0 => 0x0000_0000, // FE_TONEAREST
        1 => 0x00C0_0000, // FE_TOWARDZERO
        2 => 0x0040_0000, // FE_UPWARD
        _ => 0x0080_0000, // FE_DOWNWARD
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
fn fp_bin_rn(rn: u32, op: impl FnOnce() -> f64) -> f64 {
    let _g = RoundGuard::new(rn);
    std::hint::black_box(op())
}

// ---------------------------------------------------------------------------
// Aligned Buffer & Host Memory / Machine Harness
// ---------------------------------------------------------------------------

struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    fn new_zeroed(size: usize, align: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(size, align).expect("invalid layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "alloc_zeroed failed");
        Self { ptr, layout }
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

#[derive(Clone)]
struct RamInit {
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    unmap_heap_page2: bool,
}

impl Default for RamInit {
    fn default() -> Self {
        Self {
            heap: vec![0u8; HEAP_SIZE],
            slow: vec![0u8; SLOW_SIZE],
            stack: vec![0u8; STACK_SIZE],
            unmap_heap_page2: false,
        }
    }
}

impl RamInit {
    fn write_heap_u32_be(&mut self, addr: u32, val: u32) {
        let off = (addr - HEAP) as usize;
        self.heap[off..off + 4].copy_from_slice(&val.to_be_bytes());
    }
    fn write_heap_f32_be(&mut self, addr: u32, val: f32) {
        self.write_heap_u32_be(addr, val.to_bits());
    }
    fn write_heap_f64_be(&mut self, addr: u32, val: f64) {
        let off = (addr - HEAP) as usize;
        self.heap[off..off + 8].copy_from_slice(&val.to_be_bytes());
    }
}

struct HostState {
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    read_pages: Vec<*mut u8>,
    write_pages: Vec<*mut u8>,
    slow_reads: u64,
    slow_writes: u64,
    interpreted: Vec<(u32, u32)>,
}

impl HostState {
    fn from_ram(ram: &RamInit) -> Box<Self> {
        let mut s = Box::new(Self {
            heap: ram.heap.clone(),
            slow: ram.slow.clone(),
            stack: ram.stack.clone(),
            read_pages: vec![null_mut(); 1 << 20],
            write_pages: vec![null_mut(); 1 << 20],
            slow_reads: 0,
            slow_writes: 0,
            interpreted: Vec::new(),
        });
        for (i, page) in s.heap.chunks_mut(PAGE_SIZE).enumerate() {
            if ram.unmap_heap_page2 && i == 2 {
                continue;
            }
            let idx = (HEAP as usize >> 12) + i;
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

    fn read_byte(&self, addr: u32) -> u8 {
        if let Some(off) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            return self.heap[off as usize];
        }
        if let Some(off) = addr.checked_sub(STACK_BASE).filter(|&o| (o as usize) < self.stack.len()) {
            return self.stack[off as usize];
        }
        if let Some(off) = addr.checked_sub(SLOW_BASE).filter(|&o| (o as usize) < self.slow.len()) {
            return self.slow[off as usize];
        }
        0
    }

    fn write_byte(&mut self, addr: u32, val: u8) {
        if let Some(off) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            self.heap[off as usize] = val;
        } else if let Some(off) = addr.checked_sub(STACK_BASE).filter(|&o| (o as usize) < self.stack.len()) {
            self.stack[off as usize] = val;
        } else if let Some(off) = addr.checked_sub(SLOW_BASE).filter(|&o| (o as usize) < self.slow.len()) {
            self.slow[off as usize] = val;
        }
    }
}

unsafe fn host_of<'a>(ctx: *mut Ppc32Context) -> &'a mut HostState {
    unsafe { &mut *((*ctx).user as *mut HostState) }
}

unsafe extern "C" fn cb_read8(ctx: *mut Ppc32Context, addr: u32) -> u8 {
    let h = unsafe { host_of(ctx) };
    h.slow_reads += 1;
    h.read_byte(addr)
}
unsafe extern "C" fn cb_read16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
    let h = unsafe { host_of(ctx) };
    h.slow_reads += 1;
    u16::from_be_bytes([h.read_byte(addr), h.read_byte(addr.wrapping_add(1))])
}
unsafe extern "C" fn cb_read32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
    let h = unsafe { host_of(ctx) };
    h.slow_reads += 1;
    u32::from_be_bytes([
        h.read_byte(addr),
        h.read_byte(addr.wrapping_add(1)),
        h.read_byte(addr.wrapping_add(2)),
        h.read_byte(addr.wrapping_add(3)),
    ])
}
unsafe extern "C" fn cb_write8(ctx: *mut Ppc32Context, addr: u32, val: u8) {
    let h = unsafe { host_of(ctx) };
    h.slow_writes += 1;
    h.write_byte(addr, val);
}
unsafe extern "C" fn cb_write16(ctx: *mut Ppc32Context, addr: u32, val: u16) {
    let h = unsafe { host_of(ctx) };
    h.slow_writes += 1;
    for (i, b) in val.to_be_bytes().into_iter().enumerate() {
        h.write_byte(addr.wrapping_add(i as u32), b);
    }
}
unsafe extern "C" fn cb_write32(ctx: *mut Ppc32Context, addr: u32, val: u32) {
    let h = unsafe { host_of(ctx) };
    h.slow_writes += 1;
    for (i, b) in val.to_be_bytes().into_iter().enumerate() {
        h.write_byte(addr.wrapping_add(i as u32), b);
    }
}
unsafe extern "C" fn cb_interpret(ctx: *mut Ppc32Context, addr: u32, opcode: u32) {
    let h = unsafe { host_of(ctx) };
    h.interpreted.push((addr, opcode));
    unsafe { (*ctx).exit = EXIT_UNWIND };
}
unsafe extern "C" fn cb_lookup(_ctx: *mut Ppc32Context, _key: u32) -> Option<Ppc32Code> {
    None
}

static HOST: Ppc32Host = Ppc32Host {
    read8: cb_read8,
    read16: cb_read16,
    read32: cb_read32,
    write8: cb_write8,
    write16: cb_write16,
    write32: cb_write32,
    interpret: cb_interpret,
    lookup: cb_lookup,
};

#[derive(Clone, Debug)]
struct InitState {
    r: [u32; 32],
    lr: u32,
    ctr: u32,
    xer: u32,
    cr: [u32; 8],
    gqr: [u32; 8],
    hid2: u32,
    fpscr: u32,
    fpr: [[u64; 2]; 32],
    exclusive: u8,
    exclusive_address: u32,
    budget: i32,
}

impl Default for InitState {
    fn default() -> Self {
        let mut r = [0u32; 32];
        r[1] = STACK_TOP - 0x40;
        Self {
            r,
            lr: RETURN,
            ctr: 0,
            xer: 0,
            cr: [0; 8],
            gqr: [0; 8],
            hid2: HID2_PSE | HID2_LSQE,
            fpscr: 0,
            fpr: [[0u64; 2]; 32],
            exclusive: 0,
            exclusive_address: 0,
            budget: 100_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Snapshot {
    r: [u32; 32],
    lr: u32,
    ctr: u32,
    xer: u32,
    cr: [u32; 8],
    gqr: [u32; 8],
    hid2: u32,
    fpscr: u32,
    fpr: [[u64; 2]; 32],
    exclusive: u8,
    exclusive_address: u32,
    exit: u32,
    svc: u32,
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    interpreted: Vec<(u32, u32)>,
}

fn f64_eq_or_nan(a: u64, b: u64) -> bool {
    if a == b {
        return true;
    }
    let fa = f64::from_bits(a);
    let fb = f64::from_bits(b);
    fa.is_nan() && fb.is_nan()
}

fn assert_snap_eq(label: &str, mode: &str, got: &Snapshot, want: &Snapshot, strict_fpscr_hi: bool) {
    assert_eq!(got.r, want.r, "[{label}/{mode}] GPR mismatch");
    assert_eq!(got.lr, want.lr, "[{label}/{mode}] LR mismatch");
    assert_eq!(got.ctr, want.ctr, "[{label}/{mode}] CTR mismatch");
    assert_eq!(got.xer, want.xer, "[{label}/{mode}] XER mismatch (got=0x{:08X}, want=0x{:08X})", got.xer, want.xer);
    assert_eq!(got.cr, want.cr, "[{label}/{mode}] CR mismatch");
    assert_eq!(got.gqr, want.gqr, "[{label}/{mode}] GQR mismatch");
    assert_eq!(got.hid2, want.hid2, "[{label}/{mode}] HID2 mismatch");
    if strict_fpscr_hi {
        assert_eq!(
            got.fpscr, want.fpscr,
            "[{label}/{mode}] FPSCR mismatch (got=0x{:08X}, want=0x{:08X})",
            got.fpscr, want.fpscr
        );
    } else {
        assert_eq!(
            got.fpscr & 0xF000_F00F,
            want.fpscr & 0xF000_F00F,
            "[{label}/{mode}] FPSCR mismatch (got=0x{:08X}, want=0x{:08X})",
            got.fpscr,
            want.fpscr
        );
    }
    for i in 0..32 {
        for p in 0..2 {
            assert!(
                f64_eq_or_nan(got.fpr[i][p], want.fpr[i][p]),
                "[{label}/{mode}] fpr[{i}][{p}] mismatch: got=0x{:016X} ({}), want=0x{:016X} ({})",
                got.fpr[i][p],
                f64::from_bits(got.fpr[i][p]),
                want.fpr[i][p],
                f64::from_bits(want.fpr[i][p]),
            );
        }
    }
    assert_eq!(got.exclusive, want.exclusive, "[{label}/{mode}] exclusive mismatch");
    if want.exclusive != 0 {
        assert_eq!(
            got.exclusive_address, want.exclusive_address,
            "[{label}/{mode}] exclusive_address mismatch"
        );
    }
    assert_eq!(got.exit, want.exit, "[{label}/{mode}] exit mismatch");
    assert_eq!(got.svc, want.svc, "[{label}/{mode}] svc mismatch");
    assert_eq!(got.interpreted, want.interpreted, "[{label}/{mode}] interpreted mismatch");
    assert_eq!(got.heap, want.heap, "[{label}/{mode}] heap mismatch");
    assert_eq!(got.slow, want.slow, "[{label}/{mode}] slow mismatch");
    assert_eq!(got.stack, want.stack, "[{label}/{mode}] stack mismatch");
}

// ---------------------------------------------------------------------------
// Independent Pure-Rust PowerPC 32-bit / Gekko Reference Interpreter
// ---------------------------------------------------------------------------

struct PpcRefInterp {
    r: [u32; 32],
    pc: u32,
    lr: u32,
    ctr: u32,
    xer: u32,
    cr: [u32; 8],
    gqr: [u32; 8],
    hid2: u32,
    fpscr: u32,
    fpr: [[u64; 2]; 32],
    exclusive: u8,
    exclusive_address: u32,
    exit: u32,
    svc: u32,
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    interpreted: Vec<(u32, u32)>,
}

impl PpcRefInterp {
    fn new(init: &InitState, ram: &RamInit, entry: u32) -> Self {
        Self {
            r: init.r,
            pc: entry,
            lr: init.lr,
            ctr: init.ctr,
            xer: init.xer,
            cr: init.cr,
            gqr: init.gqr,
            hid2: init.hid2,
            fpscr: init.fpscr,
            fpr: init.fpr,
            exclusive: init.exclusive,
            exclusive_address: init.exclusive_address,
            exit: EXIT_NONE,
            svc: 0,
            heap: ram.heap.clone(),
            slow: ram.slow.clone(),
            stack: ram.stack.clone(),
            interpreted: Vec::new(),
        }
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            r: self.r,
            lr: self.lr,
            ctr: self.ctr,
            xer: self.xer,
            cr: self.cr,
            gqr: self.gqr,
            hid2: self.hid2,
            fpscr: self.fpscr,
            fpr: self.fpr,
            exclusive: self.exclusive,
            exclusive_address: self.exclusive_address,
            exit: self.exit,
            svc: self.svc,
            heap: self.heap.clone(),
            slow: self.slow.clone(),
            stack: self.stack.clone(),
            interpreted: self.interpreted.clone(),
        }
    }

    fn rb(&self, addr: u32) -> u8 {
        if let Some(o) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            return self.heap[o as usize];
        }
        if let Some(o) = addr.checked_sub(STACK_BASE).filter(|&o| (o as usize) < self.stack.len()) {
            return self.stack[o as usize];
        }
        if let Some(o) = addr.checked_sub(SLOW_BASE).filter(|&o| (o as usize) < self.slow.len()) {
            return self.slow[o as usize];
        }
        0
    }
    fn wb(&mut self, addr: u32, v: u8) {
        if let Some(o) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            self.heap[o as usize] = v;
        } else if let Some(o) = addr.checked_sub(STACK_BASE).filter(|&o| (o as usize) < self.stack.len()) {
            self.stack[o as usize] = v;
        } else if let Some(o) = addr.checked_sub(SLOW_BASE).filter(|&o| (o as usize) < self.slow.len()) {
            self.slow[o as usize] = v;
        }
    }
    fn rh(&self, addr: u32) -> u16 {
        u16::from_be_bytes([self.rb(addr), self.rb(addr.wrapping_add(1))])
    }
    fn rw(&self, addr: u32) -> u32 {
        u32::from_be_bytes([
            self.rb(addr),
            self.rb(addr.wrapping_add(1)),
            self.rb(addr.wrapping_add(2)),
            self.rb(addr.wrapping_add(3)),
        ])
    }
    fn rd(&self, addr: u32) -> u64 {
        u64::from_be_bytes([
            self.rb(addr),
            self.rb(addr.wrapping_add(1)),
            self.rb(addr.wrapping_add(2)),
            self.rb(addr.wrapping_add(3)),
            self.rb(addr.wrapping_add(4)),
            self.rb(addr.wrapping_add(5)),
            self.rb(addr.wrapping_add(6)),
            self.rb(addr.wrapping_add(7)),
        ])
    }
    fn wh(&mut self, addr: u32, v: u16) {
        for (i, b) in v.to_be_bytes().into_iter().enumerate() {
            self.wb(addr.wrapping_add(i as u32), b);
        }
    }
    fn ww(&mut self, addr: u32, v: u32) {
        for (i, b) in v.to_be_bytes().into_iter().enumerate() {
            self.wb(addr.wrapping_add(i as u32), b);
        }
    }
    fn wd(&mut self, addr: u32, v: u64) {
        for (i, b) in v.to_be_bytes().into_iter().enumerate() {
            self.wb(addr.wrapping_add(i as u32), b);
        }
    }

    fn base(&self, ra: usize) -> u32 {
        if ra == 0 { 0 } else { self.r[ra] }
    }
    fn so(&self) -> u32 {
        (self.xer >> 31) & 1
    }
    fn ca(&self) -> u32 {
        (self.xer >> 29) & 1
    }
    fn set_ca(&mut self, c: bool) {
        if c {
            self.xer |= XER_CA;
        } else {
            self.xer &= !XER_CA;
        }
    }
    fn set_ov(&mut self, ov: bool) {
        if ov {
            self.xer |= XER_OV | XER_SO;
        } else {
            self.xer &= !XER_OV;
        }
    }
    fn set_cr0(&mut self, v: u32) {
        let s = v as i32;
        self.cr[0] = if s < 0 { 8 } else if s > 0 { 4 } else { 2 } | self.so();
    }
    fn cmp_s(&mut self, bf: usize, a: i32, b: i32) {
        self.cr[bf] = if a < b { 8 } else if a > b { 4 } else { 2 } | self.so();
    }
    fn cmp_u(&mut self, bf: usize, a: u32, b: u32) {
        self.cr[bf] = if a < b { 8 } else if a > b { 4 } else { 2 } | self.so();
    }
    fn cr_bit(&self, bi: usize) -> bool {
        ((self.cr[bi >> 2] >> (3 - (bi & 3))) & 1) != 0
    }
    fn set_cr_bit(&mut self, bi: usize, val: bool) {
        let f = bi >> 2;
        let bit = 1u32 << (3 - (bi & 3));
        if val {
            self.cr[f] |= bit;
        } else {
            self.cr[f] &= !bit;
        }
    }
    fn cr_packed(&self) -> u32 {
        (0..8).fold(0u32, |acc, i| acc | ((self.cr[i] & 0xF) << ((7 - i) * 4)))
    }
    fn update_cr1_from_fpscr(&mut self) {
        self.cr[1] = (self.fpscr >> 28) & 0xF;
    }
    fn fcmp_set(&mut self, bf: usize, a: f64, b: f64) {
        let fpcc = if a.is_nan() || b.is_nan() {
            1
        } else if a < b {
            8
        } else if a > b {
            4
        } else {
            2
        };
        self.fpscr = (self.fpscr & !0xF000) | (fpcc << 12);
        self.cr[bf] = fpcc;
    }
    fn ppc_mask(mb: u32, me: u32) -> u32 {
        let start = 0xFFFF_FFFFu32 >> mb;
        let end = 0xFFFF_FFFFu32 << (31 - me);
        if mb <= me { start & end } else { start | end }
    }
    fn f0(&self, fr: usize) -> f64 {
        f64::from_bits(self.fpr[fr][0])
    }
    fn f1(&self, fr: usize) -> f64 {
        f64::from_bits(self.fpr[fr][1])
    }
    fn set_f0(&mut self, fr: usize, v: f64) {
        self.fpr[fr][0] = v.to_bits();
    }
    fn set_f1(&mut self, fr: usize, v: f64) {
        self.fpr[fr][1] = v.to_bits();
    }
    fn fctiw_val(&self, x: f64, toward_zero: bool) -> u64 {
        let i = if x.is_nan() {
            i32::MIN
        } else if x >= i32::MAX as f64 {
            i32::MAX
        } else if x <= i32::MIN as f64 {
            i32::MIN
        } else if toward_zero {
            x.trunc() as i32
        } else {
            match self.fpscr & 3 {
                0 => x.round_ties_even() as i32,
                1 => x.trunc() as i32,
                2 => {
                    let c = x.ceil();
                    if c >= i32::MAX as f64 { i32::MAX } else { c as i32 }
                }
                _ => {
                    let f = x.floor();
                    if f <= i32::MIN as f64 { i32::MIN } else { f as i32 }
                }
            }
        };
        let upper = if i == 0 && x.is_sign_negative() {
            0xFFF8_0001_0000_0000
        } else {
            0xFFF8_0000_0000_0000
        };
        upper | (i as u32 as u64)
    }
    fn eval_bc(&mut self, bo: u32, bi: u32) -> bool {
        let ctr_ok = if (bo & 4) == 0 {
            self.ctr = self.ctr.wrapping_sub(1);
            if (bo & 2) != 0 { self.ctr == 0 } else { self.ctr != 0 }
        } else {
            true
        };
        let cond_ok = if (bo & 16) == 0 {
            self.cr_bit(bi as usize) == ((bo & 8) != 0)
        } else {
            true
        };
        ctr_ok && cond_ok
    }
    fn check_trap(&mut self, pc: u32, insn: u32, to: u32, a: u32, b: u32) -> bool {
        let sa = a as i32;
        let sb = b as i32;
        let hit = ((to & 16) != 0 && sa < sb)
            || ((to & 8) != 0 && sa > sb)
            || ((to & 4) != 0 && a == b)
            || ((to & 2) != 0 && a < b)
            || ((to & 1) != 0 && a > b);
        if hit {
            self.interpreted.push((pc, insn));
            self.exit = EXIT_UNWIND;
        }
        hit
    }
    fn psq_load(&mut self, fr: usize, ea: u32, w: bool, gqr: u32) {
        let ld_scale = (((((gqr >> 24) & 0x3F) as i8) << 2) >> 2) as i32;
        let ld_type = (gqr >> 16) & 7;
        let dequant = f64::from_bits(((1023 - ld_scale) as u64) << 52);
        let (v0, v1) = match ld_type {
            0 => (
                f32::from_bits(self.rw(ea)) as f64,
                if w { 1.0 } else { f32::from_bits(self.rw(ea.wrapping_add(4))) as f64 },
            ),
            4 => (
                ((self.rb(ea) as f64 * dequant) as f32) as f64,
                if w { 1.0 } else { ((self.rb(ea.wrapping_add(1)) as f64 * dequant) as f32) as f64 },
            ),
            5 => (
                ((self.rh(ea) as f64 * dequant) as f32) as f64,
                if w { 1.0 } else { ((self.rh(ea.wrapping_add(2)) as f64 * dequant) as f32) as f64 },
            ),
            6 => (
                (((self.rb(ea) as i8) as f64 * dequant) as f32) as f64,
                if w { 1.0 } else { (((self.rb(ea.wrapping_add(1)) as i8) as f64 * dequant) as f32) as f64 },
            ),
            7 => (
                (((self.rh(ea) as i16) as f64 * dequant) as f32) as f64,
                if w { 1.0 } else { (((self.rh(ea.wrapping_add(2)) as i16) as f64 * dequant) as f32) as f64 },
            ),
            _ => (0.0, if w { 1.0 } else { 0.0 }),
        };
        self.set_f0(fr, v0);
        self.set_f1(fr, v1);
    }
    fn psq_store(&mut self, fr: usize, ea: u32, w: bool, gqr: u32) {
        let st_scale = (((((gqr >> 8) & 0x3F) as i8) << 2) >> 2) as i32;
        let st_type = gqr & 7;
        let scale = f64::from_bits(((1023 + st_scale) as u64) << 52);
        let q = |x: f64, lo: i32, hi: i32| -> i32 {
            let s = x * scale;
            if s.is_nan() { 0 } else { (s as i32).clamp(lo, hi) }
        };
        let p0 = self.f0(fr);
        let p1 = self.f1(fr);
        match st_type {
            0 => {
                self.ww(ea, (p0 as f32).to_bits());
                if !w { self.ww(ea.wrapping_add(4), (p1 as f32).to_bits()); }
            }
            4 => {
                self.wb(ea, q(p0, 0, 255) as u8);
                if !w { self.wb(ea.wrapping_add(1), q(p1, 0, 255) as u8); }
            }
            5 => {
                self.wh(ea, q(p0, 0, 65535) as u16);
                if !w { self.wh(ea.wrapping_add(2), q(p1, 0, 65535) as u16); }
            }
            6 => {
                self.wb(ea, q(p0, -128, 127) as i8 as u8);
                if !w { self.wb(ea.wrapping_add(1), q(p1, -128, 127) as i8 as u8); }
            }
            7 => {
                self.wh(ea, q(p0, -32768, 32767) as i16 as u16);
                if !w { self.wh(ea.wrapping_add(2), q(p1, -32768, 32767) as i16 as u16); }
            }
            _ => {}
        }
    }

    fn step(&mut self, pc: u32, insn: u32) {
        let op = insn >> 26;
        let rd = ((insn >> 21) & 31) as usize;
        let ra = ((insn >> 16) & 31) as usize;
        let rb = ((insn >> 11) & 31) as usize;
        let frc = ((insn >> 6) & 31) as usize;
        let sh = (insn >> 11) & 31;
        let mb = (insn >> 6) & 31;
        let me = (insn >> 1) & 31;
        let rc = (insn & 1) != 0;
        let oe = ((insn >> 10) & 1) != 0;
        let xo10 = (insn >> 1) & 0x3FF;
        let xo5 = (insn >> 1) & 0x1F;
        let simm = (insn as i16) as i32;
        let uimm = insn & 0xFFFF;
        let rn = self.fpscr & 3;

        match op {
            3 => {
                self.check_trap(pc, insn, rd as u32, self.r[ra], simm as u32);
            }
            4 => self.step_op4(insn, rd, ra, rb, frc, xo5, xo10, rc),
            7 => self.r[rd] = self.r[ra].wrapping_mul(simm as u32),
            8 => {
                let a = self.r[ra];
                let s = simm as u32;
                let (res, borrow) = s.overflowing_sub(a);
                self.r[rd] = res;
                self.set_ca(!borrow);
            }
            10 => self.cmp_u((rd >> 2) & 7, self.r[ra], uimm),
            11 => self.cmp_s((rd >> 2) & 7, self.r[ra] as i32, simm),
            12 | 13 => {
                let (res, carry) = self.r[ra].overflowing_add(simm as u32);
                self.r[rd] = res;
                self.set_ca(carry);
                if op == 13 { self.set_cr0(res); }
            }
            14 => self.r[rd] = self.base(ra).wrapping_add(simm as u32),
            15 => self.r[rd] = self.base(ra).wrapping_add((uimm) << 16),
            16 => {
                let bd = ((insn as i16) as i32 as u32) & !3;
                let aa = (insn & 2) != 0;
                let target = if aa { bd } else { pc.wrapping_add(bd) };
                if rc { self.lr = pc.wrapping_add(4); }
                if self.eval_bc(rd as u32, ra as u32) { self.pc = target; }
            }
            17 => {
                self.exit = EXIT_SVC;
                self.svc = 0;
            }
            18 => {
                let li = (((insn & 0x03FF_FFFC) as i32) << 6) >> 6;
                let aa = (insn & 2) != 0;
                if rc { self.lr = pc.wrapping_add(4); }
                self.pc = if aa { li as u32 } else { pc.wrapping_add(li as u32) };
            }
            19 => self.step_op19(rd, ra, rb, xo10, rc),
            20 => {
                let rot = self.r[rd].rotate_left(sh);
                let mask = Self::ppc_mask(mb, me);
                let res = (rot & mask) | (self.r[ra] & !mask);
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            21 => {
                let rot = self.r[rd].rotate_left(sh);
                let res = rot & Self::ppc_mask(mb, me);
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            23 => {
                let rot = self.r[rd].rotate_left(self.r[rb] & 31);
                let res = rot & Self::ppc_mask(mb, me);
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            24 => self.r[ra] = self.r[rd] | uimm,
            25 => self.r[ra] = self.r[rd] | (uimm << 16),
            26 => self.r[ra] = self.r[rd] ^ uimm,
            27 => self.r[ra] = self.r[rd] ^ (uimm << 16),
            28 => {
                let res = self.r[rd] & uimm;
                self.r[ra] = res;
                self.set_cr0(res);
            }
            29 => {
                let res = self.r[rd] & (uimm << 16);
                self.r[ra] = res;
                self.set_cr0(res);
            }
            31 => self.step_op31(pc, insn, rd, ra, rb, oe, xo10, rc),
            32 | 33 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                let v = self.rw(ea);
                self.r[rd] = v;
                if op == 33 { self.r[ra] = ea; }
            }
            34 | 35 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                let v = self.rb(ea) as u32;
                self.r[rd] = v;
                if op == 35 { self.r[ra] = ea; }
            }
            36 | 37 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                self.ww(ea, self.r[rd]);
                if op == 37 { self.r[ra] = ea; }
            }
            38 | 39 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                self.wb(ea, self.r[rd] as u8);
                if op == 39 { self.r[ra] = ea; }
            }
            40 | 41 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                let v = self.rh(ea) as u32;
                self.r[rd] = v;
                if op == 41 { self.r[ra] = ea; }
            }
            42 | 43 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                let v = self.rh(ea) as i16 as i32 as u32;
                self.r[rd] = v;
                if op == 43 { self.r[ra] = ea; }
            }
            44 | 45 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                self.wh(ea, self.r[rd] as u16);
                if op == 45 { self.r[ra] = ea; }
            }
            46 => {
                let mut ea = self.base(ra).wrapping_add(simm as u32);
                for reg in rd..32 {
                    self.r[reg] = self.rw(ea);
                    ea = ea.wrapping_add(4);
                }
            }
            47 => {
                let mut ea = self.base(ra).wrapping_add(simm as u32);
                for reg in rd..32 {
                    self.ww(ea, self.r[reg]);
                    ea = ea.wrapping_add(4);
                }
            }
            48 | 49 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                let v = f32::from_bits(self.rw(ea)) as f64;
                self.set_f0(rd, v);
                if (self.hid2 & HID2_PSE) != 0 { self.set_f1(rd, v); }
                if op == 49 { self.r[ra] = ea; }
            }
            50 | 51 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                self.fpr[rd][0] = self.rd(ea);
                if op == 51 { self.r[ra] = ea; }
            }
            52 | 53 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                self.ww(ea, (self.f0(rd) as f32).to_bits());
                if op == 53 { self.r[ra] = ea; }
            }
            54 | 55 => {
                let ea = self.base(ra).wrapping_add(simm as u32);
                self.wd(ea, self.fpr[rd][0]);
                if op == 55 { self.r[ra] = ea; }
            }
            56 | 57 => {
                let disp = (((insn & 0xFFF) as i32) << 20) >> 20;
                let w = ((insn >> 15) & 1) != 0;
                let gqr = self.gqr[((insn >> 12) & 7) as usize];
                let ea = self.base(ra).wrapping_add(disp as u32);
                self.psq_load(rd, ea, w, gqr);
                if op == 57 { self.r[ra] = ea; }
            }
            60 | 61 => {
                let disp = (((insn & 0xFFF) as i32) << 20) >> 20;
                let w = ((insn >> 15) & 1) != 0;
                let gqr = self.gqr[((insn >> 12) & 7) as usize];
                let ea = self.base(ra).wrapping_add(disp as u32);
                self.psq_store(rd, ea, w, gqr);
                if op == 61 { self.r[ra] = ea; }
            }
            59 => self.step_fp(false, rd, ra, rb, frc, xo5, rc, rn),
            63 => self.step_fp(true, rd, ra, rb, frc, xo5, rc, rn),
            _ => panic!("PpcRefInterp: unhandled op {op} (insn=0x{insn:08X}) at pc=0x{pc:08X}"),
        }
    }

    fn step_op19(&mut self, bo: usize, bi: usize, bb: usize, xo10: u32, lk: bool) {
        match xo10 {
            0 => self.cr[bo >> 2] = self.cr[bi >> 2],
            16 => {
                let target = self.lr & !3;
                if lk { self.lr = self.pc; }
                if self.eval_bc(bo as u32, bi as u32) { self.pc = target; }
            }
            33 => self.set_cr_bit(bo, !(self.cr_bit(bi) || self.cr_bit(bb))),
            129 => self.set_cr_bit(bo, self.cr_bit(bi) && !self.cr_bit(bb)),
            193 => self.set_cr_bit(bo, self.cr_bit(bi) ^ self.cr_bit(bb)),
            225 => self.set_cr_bit(bo, !(self.cr_bit(bi) && self.cr_bit(bb))),
            257 => self.set_cr_bit(bo, self.cr_bit(bi) && self.cr_bit(bb)),
            289 => self.set_cr_bit(bo, self.cr_bit(bi) == self.cr_bit(bb)),
            417 => self.set_cr_bit(bo, self.cr_bit(bi) || !self.cr_bit(bb)),
            449 => self.set_cr_bit(bo, self.cr_bit(bi) || self.cr_bit(bb)),
            528 => {
                let target = self.ctr & !3;
                if lk { self.lr = self.pc; }
                // Note: bcctr does not decrement CTR.
                let cond_ok = if (bo & 16) == 0 {
                    self.cr_bit(bi) == ((bo & 8) != 0)
                } else {
                    true
                };
                if cond_ok { self.pc = target; }
            }
            _ => panic!("PpcRefInterp: unhandled op19 xo={xo10}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_op31(
        &mut self,
        pc: u32,
        insn: u32,
        rd: usize,
        ra: usize,
        rb: usize,
        oe: bool,
        xo10: u32,
        rc: bool,
    ) {
        let xo9 = xo10 & 0x1FF;
        let ea_x = self.base(ra).wrapping_add(self.r[rb]);
        match xo10 {
            0 => self.cmp_s((rd >> 2) & 7, self.r[ra] as i32, self.r[rb] as i32),
            32 => self.cmp_u((rd >> 2) & 7, self.r[ra], self.r[rb]),
            4 => {
                self.check_trap(pc, insn, rd as u32, self.r[ra], self.r[rb]);
            }
            19 => self.r[rd] = self.cr_packed(),
            144 => {
                let fxm = (insn >> 12) & 0xFF;
                let s = self.r[rd];
                for i in 0..8 {
                    if ((fxm >> (7 - i)) & 1) != 0 {
                        self.cr[i] = (s >> ((7 - i) * 4)) & 0xF;
                    }
                }
            }
            20 => {
                self.r[rd] = self.rw(ea_x);
                self.exclusive = 1;
                self.exclusive_address = ea_x;
            }
            150 => {
                let ok = self.exclusive != 0 && self.exclusive_address == ea_x;
                self.exclusive = 0;
                if ok { self.ww(ea_x, self.r[rd]); }
                self.cr[0] = (if ok { 2 } else { 0 }) | self.so();
            }
            23 | 55 => {
                self.r[rd] = self.rw(ea_x);
                if xo10 == 55 { self.r[ra] = ea_x; }
            }
            87 | 119 => {
                self.r[rd] = self.rb(ea_x) as u32;
                if xo10 == 119 { self.r[ra] = ea_x; }
            }
            279 | 311 => {
                self.r[rd] = self.rh(ea_x) as u32;
                if xo10 == 311 { self.r[ra] = ea_x; }
            }
            343 | 375 => {
                self.r[rd] = self.rh(ea_x) as i16 as i32 as u32;
                if xo10 == 375 { self.r[ra] = ea_x; }
            }
            151 | 183 => {
                self.ww(ea_x, self.r[rd]);
                if xo10 == 183 { self.r[ra] = ea_x; }
            }
            215 | 247 => {
                self.wb(ea_x, self.r[rd] as u8);
                if xo10 == 247 { self.r[ra] = ea_x; }
            }
            407 | 439 => {
                self.wh(ea_x, self.r[rd] as u16);
                if xo10 == 439 { self.r[ra] = ea_x; }
            }
            534 => self.r[rd] = self.rw(ea_x).swap_bytes(),
            662 => self.ww(ea_x, self.r[rd].swap_bytes()),
            790 => self.r[rd] = self.rh(ea_x).swap_bytes() as u32,
            918 => self.wh(ea_x, (self.r[rd] as u16).swap_bytes()),
            535 | 567 => {
                let v = f32::from_bits(self.rw(ea_x)) as f64;
                self.set_f0(rd, v);
                if (self.hid2 & HID2_PSE) != 0 { self.set_f1(rd, v); }
                if xo10 == 567 { self.r[ra] = ea_x; }
            }
            599 | 631 => {
                self.fpr[rd][0] = self.rd(ea_x);
                if xo10 == 631 { self.r[ra] = ea_x; }
            }
            663 | 695 => {
                self.ww(ea_x, (self.f0(rd) as f32).to_bits());
                if xo10 == 695 { self.r[ra] = ea_x; }
            }
            727 | 759 => {
                self.wd(ea_x, self.fpr[rd][0]);
                if xo10 == 759 { self.r[ra] = ea_x; }
            }
            983 => self.ww(ea_x, self.fpr[rd][0] as u32),
            1014 => {
                let aligned = ea_x & !31;
                for i in (0..32u32).step_by(4) {
                    self.ww(aligned.wrapping_add(i), 0);
                }
            }
            339 => {
                let spr = ((insn >> 16) & 31) | (((insn >> 11) & 31) << 5);
                self.r[rd] = match spr {
                    SPR_XER => self.xer,
                    SPR_LR => self.lr,
                    SPR_CTR => self.ctr,
                    912..=919 => self.gqr[(spr - 912) as usize],
                    SPR_HID2 => self.hid2,
                    _ => panic!("unhandled mfspr {spr}"),
                };
            }
            467 => {
                let spr = ((insn >> 16) & 31) | (((insn >> 11) & 31) << 5);
                let v = self.r[rd];
                match spr {
                    SPR_XER => self.xer = v,
                    SPR_LR => self.lr = v,
                    SPR_CTR => self.ctr = v,
                    912..=919 => self.gqr[(spr - 912) as usize] = v,
                    SPR_HID2 => self.hid2 = v,
                    _ => panic!("unhandled mtspr {spr}"),
                }
            }
            28 | 444 | 316 | 476 | 124 | 284 | 60 | 412 => {
                let s = self.r[rd];
                let b = self.r[rb];
                let res = match xo10 {
                    28 => s & b,
                    444 => s | b,
                    316 => s ^ b,
                    476 => !(s & b),
                    124 => !(s | b),
                    284 => !(s ^ b),
                    60 => s & !b,
                    _ => s | !b,
                };
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            954 => {
                let res = self.r[rd] as i8 as i32 as u32;
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            922 => {
                let res = self.r[rd] as i16 as i32 as u32;
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            26 => {
                let res = self.r[rd].leading_zeros();
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            24 => {
                let n = self.r[rb] & 63;
                let res = if n >= 32 { 0 } else { self.r[rd] << n };
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            536 => {
                let n = self.r[rb] & 63;
                let res = if n >= 32 { 0 } else { self.r[rd] >> n };
                self.r[ra] = res;
                if rc { self.set_cr0(res); }
            }
            792 => {
                let s = self.r[rd] as i32;
                let n = self.r[rb] & 63;
                let (res, ca) = if n == 0 {
                    (s as u32, false)
                } else if n >= 32 {
                    ((s >> 31) as u32, s < 0)
                } else {
                    let lost = (s as u32) & ((1u32 << n) - 1);
                    ((s >> n) as u32, s < 0 && lost != 0)
                };
                self.r[ra] = res;
                self.set_ca(ca);
                if rc { self.set_cr0(res); }
            }
            824 => {
                let s = self.r[rd] as i32;
                let n = (insn >> 11) & 31;
                let (res, ca) = if n == 0 {
                    (s as u32, false)
                } else {
                    let lost = (s as u32) & ((1u32 << n) - 1);
                    ((s >> n) as u32, s < 0 && lost != 0)
                };
                self.r[ra] = res;
                self.set_ca(ca);
                if rc { self.set_cr0(res); }
            }
            11 => {
                let res = (((self.r[ra] as u64) * (self.r[rb] as u64)) >> 32) as u32;
                self.r[rd] = res;
                if rc { self.set_cr0(res); }
            }
            75 => {
                let res = ((((self.r[ra] as i32) as i64) * ((self.r[rb] as i32) as i64)) >> 32) as u32;
                self.r[rd] = res;
                if rc { self.set_cr0(res); }
            }
            _ => match xo9 {
                266 => {
                    let (res, ov) = (self.r[ra] as i32).overflowing_add(self.r[rb] as i32);
                    self.r[rd] = res as u32;
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res as u32); }
                }
                10 => {
                    let (res, ca) = self.r[ra].overflowing_add(self.r[rb]);
                    let (_, ov) = (self.r[ra] as i32).overflowing_add(self.r[rb] as i32);
                    self.r[rd] = res;
                    self.set_ca(ca);
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                138 => {
                    let a = self.r[ra] as u64;
                    let b = self.r[rb] as u64;
                    let c = self.ca() as u64;
                    let sum = a + b + c;
                    let res = sum as u32;
                    let sa = self.r[ra] as i32;
                    let sb = self.r[rb] as i32;
                    let ov = ((sa ^ res as i32) & (sb ^ res as i32)) < 0;
                    self.r[rd] = res;
                    self.set_ca((sum >> 32) != 0);
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                202 => {
                    let a = self.r[ra] as u64;
                    let c = self.ca() as u64;
                    let sum = a + c;
                    let res = sum as u32;
                    let (_, ov) = (self.r[ra] as i32).overflowing_add(c as i32);
                    self.r[rd] = res;
                    self.set_ca((sum >> 32) != 0);
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                234 => {
                    let a = self.r[ra] as u64;
                    let c = self.ca() as u64;
                    let sum = a + 0xFFFF_FFFFu64 + c;
                    let res = sum as u32;
                    let sa = self.r[ra] as i32;
                    let ov = ((sa ^ res as i32) & (-1i32 ^ res as i32)) < 0;
                    self.r[rd] = res;
                    self.set_ca((sum >> 32) != 0);
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                40 => {
                    let (res, ov) = (self.r[rb] as i32).overflowing_sub(self.r[ra] as i32);
                    self.r[rd] = res as u32;
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res as u32); }
                }
                8 => {
                    let (res, borrow) = self.r[rb].overflowing_sub(self.r[ra]);
                    let (_, ov) = (self.r[rb] as i32).overflowing_sub(self.r[ra] as i32);
                    self.r[rd] = res;
                    self.set_ca(!borrow);
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                136 => {
                    let a = (!self.r[ra]) as u64;
                    let b = self.r[rb] as u64;
                    let c = self.ca() as u64;
                    let sum = a + b + c;
                    let res = sum as u32;
                    let ov = (((!self.r[ra] as i32) ^ res as i32) & ((self.r[rb] as i32) ^ res as i32)) < 0;
                    self.r[rd] = res;
                    self.set_ca((sum >> 32) != 0);
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                200 => {
                    let a = (!self.r[ra]) as u64;
                    let c = self.ca() as u64;
                    let sum = a + c;
                    let res = sum as u32;
                    let ov = (((!self.r[ra] as i32) ^ res as i32) & (res as i32)) < 0;
                    self.r[rd] = res;
                    self.set_ca((sum >> 32) != 0);
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                232 => {
                    let a = (!self.r[ra]) as u64;
                    let c = self.ca() as u64;
                    let sum = a + 0xFFFF_FFFFu64 + c;
                    let res = sum as u32;
                    let ov = (((!self.r[ra] as i32) ^ res as i32) & (-1i32 ^ res as i32)) < 0;
                    self.r[rd] = res;
                    self.set_ca((sum >> 32) != 0);
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                104 => {
                    let (res, ov) = (self.r[ra] as i32).overflowing_neg();
                    self.r[rd] = res as u32;
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res as u32); }
                }
                235 => {
                    let prod = ((self.r[ra] as i32) as i64) * ((self.r[rb] as i32) as i64);
                    let res = prod as i32 as u32;
                    let ov = prod != (res as i32) as i64;
                    self.r[rd] = res;
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                459 => {
                    let a = self.r[ra];
                    let b = self.r[rb];
                    let (res, ov) = match a.checked_div(b) {
                        Some(q) => (q, false),
                        None => (0u32, true),
                    };
                    self.r[rd] = res;
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                491 => {
                    let a = self.r[ra] as i32;
                    let b = self.r[rb] as i32;
                    let (res, ov) = if b == 0 {
                        (if a < 0 { !0u32 } else { 0u32 }, true)
                    } else if a == i32::MIN && b == -1 {
                        (0x8000_0000u32, true)
                    } else {
                        ((a / b) as u32, false)
                    };
                    self.r[rd] = res;
                    if oe { self.set_ov(ov); }
                    if rc { self.set_cr0(res); }
                }
                _ => panic!("PpcRefInterp: unhandled op31 xo10={xo10}"),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_fp(&mut self, dbl: bool, frd: usize, fra: usize, frb: usize, frc: usize, xo5: u32, rc: bool, rn: u32) {
        let ftz = (self.fpscr & 4) != 0;
        let round = |v: f64| if dbl { v } else { round_f64_to_f32_rn(v, rn, ftz) };
        match xo5 {
            18 => {
                let r = round(fp_bin_rn(rn, || self.f0(fra) / self.f0(frb)));
                self.set_f0(frd, r);
                if !dbl && (self.hid2 & HID2_PSE) != 0 { self.set_f1(frd, r); }
                if rc { self.update_cr1_from_fpscr(); }
            }
            20 => {
                let r = round(fp_bin_rn(rn, || self.f0(fra) - self.f0(frb)));
                self.set_f0(frd, r);
                if !dbl && (self.hid2 & HID2_PSE) != 0 { self.set_f1(frd, r); }
                if rc { self.update_cr1_from_fpscr(); }
            }
            21 => {
                let r = round(fp_bin_rn(rn, || self.f0(fra) + self.f0(frb)));
                self.set_f0(frd, r);
                if !dbl && (self.hid2 & HID2_PSE) != 0 { self.set_f1(frd, r); }
                if rc { self.update_cr1_from_fpscr(); }
            }
            25 => {
                let c = if dbl { self.f0(frc) } else { force_25_bit(self.f0(frc)) };
                let r = round(fp_bin_rn(rn, || self.f0(fra) * c));
                self.set_f0(frd, r);
                if !dbl && (self.hid2 & HID2_PSE) != 0 { self.set_f1(frd, r); }
                if rc { self.update_cr1_from_fpscr(); }
            }
            28..=31 => {
                let a = self.f0(fra);
                let b = self.f0(frb);
                let c = if dbl { self.f0(frc) } else { force_25_bit(self.f0(frc)) };
                let sub = xo5 == 28 || xo5 == 30;
                let neg = xo5 == 30 || xo5 == 31;
                let b_s = if sub && !b.is_nan() {
                    f64::from_bits(b.to_bits() ^ (1u64 << 63))
                } else {
                    b
                };
                let mut r = if dbl {
                    soft_fma_f64(a, c, b_s, rn)
                } else {
                    soft_fma_f32_single(a, c, b_s, rn, ftz)
                };
                if neg {
                    r = ppc_neg_f64(r);
                }
                self.set_f0(frd, r);
                if !dbl && (self.hid2 & HID2_PSE) != 0 { self.set_f1(frd, r); }
                if rc { self.update_cr1_from_fpscr(); }
            }
            23 if dbl => {
                let a = self.f0(fra);
                let r = if a >= 0.0 { self.f0(frc) } else { self.f0(frb) };
                self.set_f0(frd, r);
                if rc { self.update_cr1_from_fpscr(); }
            }
            _ if dbl => {
                let xo10 = xo5 | ((frc as u32) << 5);
                match xo10 {
                    0 | 32 => self.fcmp_set((frd >> 2) & 7, self.f0(fra), self.f0(frb)),
                    12 => {
                        let r = round_f64_to_f32_rn(self.f0(frb), rn, ftz);
                        self.set_f0(frd, r);
                        if (self.hid2 & HID2_PSE) != 0 { self.set_f1(frd, r); }
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    14 => {
                        self.fpr[frd][0] = self.fctiw_val(self.f0(frb), false);
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    15 => {
                        self.fpr[frd][0] = self.fctiw_val(self.f0(frb), true);
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    38 => {
                        if frd != 1 && frd != 2 {
                            self.fpscr |= 1u32 << (31 - frd);
                        }
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    40 => {
                        self.fpr[frd][0] = self.fpr[frb][0] ^ (1u64 << 63);
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    64 => {
                        let bf = (frd >> 2) & 7;
                        let bfa = (fra >> 2) & 7;
                        let shift = (7 - bfa) * 4;
                        self.cr[bf] = (self.fpscr >> shift) & 0xF;
                        let clr = (0x9FF8_0700u32 >> shift) & 0xF;
                        self.fpscr &= !(clr << shift);
                    }
                    70 => {
                        if frd != 1 && frd != 2 {
                            self.fpscr &= !(1u32 << (31 - frd));
                        }
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    72 => {
                        self.fpr[frd][0] = self.fpr[frb][0];
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    134 => {
                        let bf = (frd >> 2) & 7;
                        let imm = (frb as u32) >> 1;
                        let shift = (7 - bf) * 4;
                        let mask = (0xFu32 << shift) & !0x6000_0000;
                        self.fpscr = (self.fpscr & !mask) | ((imm << shift) & mask);
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    136 => {
                        self.fpr[frd][0] = self.fpr[frb][0] | (1u64 << 63);
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    264 => {
                        self.fpr[frd][0] = self.fpr[frb][0] & !(1u64 << 63);
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    583 => {
                        // PowerPC PEM leaves upper 32 bits of `mffs` undefined; Quench writes 0x0000_0000.
                        self.fpr[frd][0] = self.fpscr as u64;
                        if rc { self.update_cr1_from_fpscr(); }
                    }
                    711 => {
                        panic!("mtfsf handled in ref_run()");
                    }
                    _ => panic!("PpcRefInterp: unhandled op63 xo10={xo10}"),
                }
            }
            _ => panic!("PpcRefInterp: unhandled op59 xo5={xo5}"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_op4(
        &mut self,
        insn: u32,
        frd: usize,
        fra: usize,
        frb: usize,
        frc: usize,
        xo5: u32,
        xo10: u32,
        rc: bool,
    ) {
        let xo6 = (insn >> 1) & 0x3F;
        match xo6 {
            6 | 38 => {
                let w = ((insn >> 10) & 1) != 0;
                let gqr = self.gqr[((insn >> 7) & 7) as usize];
                let ea = self.base(fra).wrapping_add(self.r[frb]);
                self.psq_load(frd, ea, w, gqr);
                if xo6 == 38 { self.r[fra] = ea; }
                return;
            }
            7 | 39 => {
                let w = ((insn >> 10) & 1) != 0;
                let gqr = self.gqr[((insn >> 7) & 7) as usize];
                let ea = self.base(fra).wrapping_add(self.r[frb]);
                self.psq_store(frd, ea, w, gqr);
                if xo6 == 39 { self.r[fra] = ea; }
                return;
            }
            _ => {}
        }
        let rn = self.fpscr & 3;
        let ftz = (self.fpscr & 4) != 0;
        let a0 = self.f0(fra);
        let a1 = self.f1(fra);
        let b0 = self.f0(frb);
        let b1 = self.f1(frb);
        let c0 = self.f0(frc);
        let c1 = self.f1(frc);
        let neg_b = |b: f64| {
            if b.is_nan() { b } else { f64::from_bits(b.to_bits() ^ (1u64 << 63)) }
        };
        match xo5 {
            10 => {
                self.set_f0(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a0 + b1), rn, ftz));
                self.set_f1(frd, round_f64_to_f32_rn(c1, rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            11 => {
                self.set_f0(frd, round_f64_to_f32_rn(c0, rn, ftz));
                self.set_f1(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a0 + b1), rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            12 => {
                let c0r = force_25_bit(c0);
                self.set_f0(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a0 * c0r), rn, ftz));
                self.set_f1(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a1 * c0r), rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            13 => {
                let c1r = force_25_bit(c1);
                self.set_f0(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a0 * c1r), rn, ftz));
                self.set_f1(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a1 * c1r), rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            14 => {
                let c0r = force_25_bit(c0);
                self.set_f0(frd, soft_fma_f32_single(a0, c0r, b0, rn, ftz));
                self.set_f1(frd, soft_fma_f32_single(a1, c0r, b1, rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            15 => {
                let c1r = force_25_bit(c1);
                self.set_f0(frd, soft_fma_f32_single(a0, c1r, b0, rn, ftz));
                self.set_f1(frd, soft_fma_f32_single(a1, c1r, b1, rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            18 => {
                self.set_f0(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a0 / b0), rn, ftz));
                self.set_f1(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a1 / b1), rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            20 => {
                self.set_f0(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a0 - b0), rn, ftz));
                self.set_f1(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a1 - b1), rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            21 => {
                self.set_f0(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a0 + b0), rn, ftz));
                self.set_f1(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a1 + b1), rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            23 => {
                let r0 = if a0 >= 0.0 { c0 } else { b0 };
                let r1 = if a1 >= 0.0 { c1 } else { b1 };
                self.set_f0(frd, r0);
                self.set_f1(frd, r1);
                if rc { self.update_cr1_from_fpscr(); }
            }
            25 => {
                let c0r = force_25_bit(c0);
                let c1r = force_25_bit(c1);
                self.set_f0(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a0 * c0r), rn, ftz));
                self.set_f1(frd, round_f64_to_f32_rn(fp_bin_rn(rn, || a1 * c1r), rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            28 => {
                let c0r = force_25_bit(c0);
                let c1r = force_25_bit(c1);
                self.set_f0(frd, soft_fma_f32_single(a0, c0r, neg_b(b0), rn, ftz));
                self.set_f1(frd, soft_fma_f32_single(a1, c1r, neg_b(b1), rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            29 => {
                let c0r = force_25_bit(c0);
                let c1r = force_25_bit(c1);
                self.set_f0(frd, soft_fma_f32_single(a0, c0r, b0, rn, ftz));
                self.set_f1(frd, soft_fma_f32_single(a1, c1r, b1, rn, ftz));
                if rc { self.update_cr1_from_fpscr(); }
            }
            30 => {
                let c0r = force_25_bit(c0);
                let c1r = force_25_bit(c1);
                self.set_f0(frd, ppc_neg_f64(soft_fma_f32_single(a0, c0r, neg_b(b0), rn, ftz)));
                self.set_f1(frd, ppc_neg_f64(soft_fma_f32_single(a1, c1r, neg_b(b1), rn, ftz)));
                if rc { self.update_cr1_from_fpscr(); }
            }
            31 => {
                let c0r = force_25_bit(c0);
                let c1r = force_25_bit(c1);
                self.set_f0(frd, ppc_neg_f64(soft_fma_f32_single(a0, c0r, b0, rn, ftz)));
                self.set_f1(frd, ppc_neg_f64(soft_fma_f32_single(a1, c1r, b1, rn, ftz)));
                if rc { self.update_cr1_from_fpscr(); }
            }
            _ => match xo10 {
                0 | 32 => self.fcmp_set((frd >> 2) & 7, a0, b0),
                64 | 96 => self.fcmp_set((frd >> 2) & 7, a1, b1),
                40 => {
                    self.fpr[frd][0] = self.fpr[frb][0] ^ (1u64 << 63);
                    self.fpr[frd][1] = self.fpr[frb][1] ^ (1u64 << 63);
                    if rc { self.update_cr1_from_fpscr(); }
                }
                72 => {
                    self.fpr[frd][0] = self.fpr[frb][0];
                    self.fpr[frd][1] = self.fpr[frb][1];
                    if rc { self.update_cr1_from_fpscr(); }
                }
                136 => {
                    self.fpr[frd][0] = self.fpr[frb][0] | (1u64 << 63);
                    self.fpr[frd][1] = self.fpr[frb][1] | (1u64 << 63);
                    if rc { self.update_cr1_from_fpscr(); }
                }
                264 => {
                    self.fpr[frd][0] = self.fpr[frb][0] & !(1u64 << 63);
                    self.fpr[frd][1] = self.fpr[frb][1] & !(1u64 << 63);
                    if rc { self.update_cr1_from_fpscr(); }
                }
                528 => {
                    let v0 = self.fpr[fra][0];
                    let v1 = self.fpr[frb][0];
                    self.fpr[frd] = [v0, v1];
                    if rc { self.update_cr1_from_fpscr(); }
                }
                560 => {
                    let v0 = self.fpr[fra][0];
                    let v1 = self.fpr[frb][1];
                    self.fpr[frd] = [v0, v1];
                    if rc { self.update_cr1_from_fpscr(); }
                }
                592 => {
                    let v0 = self.fpr[fra][1];
                    let v1 = self.fpr[frb][0];
                    self.fpr[frd] = [v0, v1];
                    if rc { self.update_cr1_from_fpscr(); }
                }
                624 => {
                    let v0 = self.fpr[fra][1];
                    let v1 = self.fpr[frb][1];
                    self.fpr[frd] = [v0, v1];
                    if rc { self.update_cr1_from_fpscr(); }
                }
                _ => panic!("PpcRefInterp: unhandled op4 xo10={xo10}"),
            },
        }
    }
}

fn ref_run(text: &Segment, entry: u32, init: &InitState, ram: &RamInit) -> Snapshot {
    let mut interp = PpcRefInterp::new(init, ram, entry);
    // Patch mtfsf decoding cleanly via direct check before running.
    let _ = text;
    let max_steps = 200_000;
    for _ in 0..max_steps {
        if interp.pc == RETURN || interp.exit != EXIT_NONE {
            return interp.snapshot();
        }
        let pc = interp.pc;
        let Some(insn) = text.read32_be(pc) else {
            interp.exit = EXIT_UNWIND;
            return interp.snapshot();
        };
        if (insn >> 26) == 63 && ((insn >> 1) & 0x3FF) == 711 {
            // mtfsf FM, frB[.]
            interp.pc = pc.wrapping_add(4);
            let fm = (insn >> 17) & 0xFF;
            let frb = ((insn >> 11) & 31) as usize;
            let rc = (insn & 1) != 0;
            let val = interp.fpr[frb][0] as u32;
            let mut mask = 0u32;
            for i in 0..8 {
                if ((fm >> (7 - i)) & 1) != 0 {
                    mask |= 0xFu32 << ((7 - i) * 4);
                }
            }
            mask &= !0x6000_0000;
            interp.fpscr = (interp.fpscr & !mask) | (val & mask);
            if rc {
                interp.update_cr1_from_fpscr();
            }
            continue;
        }
        interp.pc = pc.wrapping_add(4);
        interp.step(pc, insn);
    }
    panic!("PpcRefInterp exceeded {max_steps} steps");
}

// ---------------------------------------------------------------------------
// Quench Execution Harness across All Modes
// ---------------------------------------------------------------------------

fn run_quench(
    module: &LoadedModule,
    entry: u32,
    init: &InitState,
    ram: &RamInit,
    mode: MemoryMode,
    use_lazy_lookup: bool,
) -> Snapshot {
    let mut host = HostState::from_ram(ram);
    let mut ctx = Ppc32Context {
        r: init.r,
        pc: entry,
        lr: init.lr,
        ctr: init.ctr,
        xer: init.xer,
        cr: init.cr,
        gqr: init.gqr,
        hid2: init.hid2,
        fpscr: init.fpscr,
        budget: init.budget,
        exit: EXIT_NONE,
        svc: 0,
        depth: 0,
        exclusive: init.exclusive,
        exclusive_address: init.exclusive_address,
        read_pages: host.read_pages.as_ptr(),
        write_pages: host.write_pages.as_ptr(),
        host: &HOST,
        user: host.as_mut() as *mut HostState as *mut c_void,
        ..Ppc32Context::default()
    };
    for i in 0..32 {
        ctx.fpr[i] = [f64::from_bits(init.fpr[i][0]), f64::from_bits(init.fpr[i][1])];
    }

    let extract = |ctx: &Ppc32Context, heap: Vec<u8>, slow: Vec<u8>, stack: Vec<u8>, interpreted: Vec<(u32, u32)>| -> Snapshot {
        let mut fpr = [[0u64; 2]; 32];
        for (i, slot) in fpr.iter_mut().enumerate() {
            *slot = [ctx.fpr[i][0].to_bits(), ctx.fpr[i][1].to_bits()];
        }
        Snapshot {
            r: ctx.r,
            lr: ctx.lr,
            ctr: ctx.ctr,
            xer: ctx.xer,
            cr: ctx.cr,
            gqr: ctx.gqr,
            hid2: ctx.hid2,
            fpscr: ctx.fpscr,
            fpr,
            exclusive: ctx.exclusive,
            exclusive_address: ctx.exclusive_address,
            exit: ctx.exit,
            svc: ctx.svc,
            heap,
            slow,
            stack,
            interpreted,
        }
    };

    let enter_fn = |ctx: &mut Ppc32Context| {
        if use_lazy_lookup {
            assert!(
                unsafe { module.enter_pc_ppc32(ctx, entry) },
                "enter_pc_ppc32 failed for 0x{entry:08X}"
            );
        } else {
            let rx = module
                .lookup_with_ppc32_ctx(entry, ctx)
                .unwrap_or_else(|| panic!("missing entry 0x{entry:08X}"));
            unsafe { module.enter_ppc32(ctx, rx) };
        }
    };

    match mode {
        MemoryMode::PageTable => {
            enter_fn(&mut ctx);
            extract(&ctx, host.heap, host.slow, host.stack, host.interpreted)
        }
        MemoryMode::Fastmem { mask: None } | MemoryMode::FaultFastmem => {
            #[cfg(target_pointer_width = "64")]
            {
                let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
                arena.map_ram(HEAP, HEAP_SIZE).expect("map heap");
                arena.map_ram(STACK_BASE, STACK_SIZE).expect("map stack");
                arena.write_slice(HEAP, &ram.heap).expect("write heap");
                arena.write_slice(STACK_BASE, &ram.stack).expect("write stack");
                ctx.read_pages = arena.base_ptr() as *const *mut u8;
                ctx.write_pages = arena.base_ptr() as *const *mut u8;
                enter_fn(&mut ctx);
                let mut heap = vec![0u8; HEAP_SIZE];
                let mut stack = vec![0u8; STACK_SIZE];
                arena.read_slice(HEAP, &mut heap).expect("read heap");
                arena.read_slice(STACK_BASE, &mut stack).expect("read stack");
                extract(&ctx, heap, host.slow, stack, host.interpreted)
            }
            #[cfg(not(target_pointer_width = "64"))]
            {
                enter_fn(&mut ctx);
                extract(&ctx, host.heap, host.slow, host.stack, host.interpreted)
            }
        }
        MemoryMode::Fastmem { mask: Some(mask) } => {
            assert_eq!(mask, MASKED_MASK);
            let mut buf = AlignedBuf::new_zeroed(MASKED_SIZE + PAGE_SIZE, PAGE_SIZE);
            let heap_off = (HEAP & mask) as usize;
            let stack_off = (STACK_BASE & mask) as usize;
            buf.as_mut_slice()[heap_off..heap_off + HEAP_SIZE].copy_from_slice(&ram.heap);
            buf.as_mut_slice()[stack_off..stack_off + STACK_SIZE].copy_from_slice(&ram.stack);
            ctx.read_pages = buf.as_mut_ptr() as *const *mut u8;
            ctx.write_pages = buf.as_mut_ptr() as *const *mut u8;
            enter_fn(&mut ctx);
            let heap = buf.as_slice()[heap_off..heap_off + HEAP_SIZE].to_vec();
            let stack = buf.as_slice()[stack_off..stack_off + STACK_SIZE].to_vec();
            extract(&ctx, heap, host.slow, stack, host.interpreted)
        }
    }
}

fn check_all_modes(
    label: &str,
    text: Segment,
    entry: u32,
    init: &InitState,
    ram: &RamInit,
    include_slow_region: bool,
    strict_fpscr_hi: bool,
) {
    check_all_modes_with_seeds(label, text, entry, &[], init, ram, include_slow_region, strict_fpscr_hi);
}

#[allow(clippy::too_many_arguments)]
fn check_all_modes_with_seeds(
    label: &str,
    text: Segment,
    entry: u32,
    extra_seeds: &[(u32, SeedSource)],
    init: &InitState,
    ram: &RamInit,
    include_slow_region: bool,
    strict_fpscr_hi: bool,
) {
    let want = ref_run(&text, entry, init, ram);
    let mut seeds = vec![(entry, SeedSource::Entry)];
    seeds.extend_from_slice(extra_seeds);
    let program = Program::new(text.clone(), seeds);
    let native = HostArch::native().expect("native arch");

    let modes: Vec<(&str, CompileOptions, bool)> = if include_slow_region {
        vec![
            ("pagetable", CompileOptions { target: native, threads: Some(1), ..CompileOptions::default() }, false),
            ("lazy_pagetable", CompileOptions { target: native, threads: Some(1), ..CompileOptions::default() }, true),
        ]
    } else {
        vec![
            ("pagetable", CompileOptions { target: native, threads: Some(1), ..CompileOptions::default() }, false),
            (
                "fastmem",
                CompileOptions { target: native, threads: Some(1), memory_mode: MemoryMode::Fastmem { mask: None }, ..CompileOptions::default() },
                false,
            ),
            (
                "fastmem_masked",
                CompileOptions { target: native, threads: Some(1), memory_mode: MemoryMode::Fastmem { mask: Some(MASKED_MASK) }, ..CompileOptions::default() },
                false,
            ),
            (
                "turbo",
                CompileOptions { target: native, threads: Some(1), ..CompileOptions::turbo_fastmem(None) },
                false,
            ),
            ("lazy_static", CompileOptions { target: native, threads: Some(1), ..CompileOptions::default() }, true),
        ]
    };

    let code_arc: Arc<[u8]> = Arc::from(text.bytes.as_slice());
    for (mode_name, opts, is_lazy) in modes {
        let loaded = if is_lazy {
            LoadedModule::empty_lazy_for(
                GuestArch::Ppc32,
                opts,
                LazyConfig::default().with_reader(CodeReader::StaticSlice {
                    base: text.base,
                    bytes: Arc::clone(&code_arc),
                }),
            )
            .expect("empty_lazy_for Ppc32")
        } else {
            compile_ppc32_program(1, text.hash(), &program, &[], opts, |_, _| {})
                .into_loaded_exec()
                .expect("into_loaded_exec")
        };
        let got = run_quench(&loaded, entry, init, ram, opts.memory_mode, is_lazy);
        assert_snap_eq(label, mode_name, &got, &want, strict_fpscr_hi);
    }
}

// ---------------------------------------------------------------------------
// 1. Differential Tests: Integer ALU, Carry/OV/SO, Div, Shifts, Rotates, CR
// ---------------------------------------------------------------------------

#[test]
fn diff_alu_carry_overflow_div_shifts_rotates_cr() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();

    // rA == 0 semantics for addi/addis
    b.emit(d_form(14, 5, 0, -123)); // li r5, -123
    b.emit(d_form(15, 6, 0, 0x1234)); // lis r6, 0x1234
    b.emit(d_form(14, 7, 6, 0x5678)); // addi r7, r6, 0x5678
    b.emit(d_form(7, 8, 5, -7)); // mulli r8, r5, -7
    b.emit(d_form(8, 9, 5, 10)); // subfic r9, r5, 10
    b.emit(d_form(13, 10, 1, -1)); // addic. r10, r1, -1 (sets CA)

    // Carry & overflow chains (addc, adde, addze, addme, subfc, subfe, subfze, subfme, neg, mullw)
    b.emit(xo_form(11, 2, 3, true, 10, true)); // addco. r11, r2, r3
    b.emit(xo_form(12, 2, 3, true, 138, true)); // addeo. r12, r2, r3
    b.emit(xo_form(13, 2, 0, true, 202, true)); // addzeo. r13, r2
    b.emit(xo_form(14, 2, 0, true, 234, true)); // addmeo. r14, r2
    b.emit(xo_form(15, 2, 3, true, 8, true)); // subfco. r15, r2, r3
    b.emit(xo_form(16, 2, 3, true, 136, true)); // subfeo. r16, r2, r3
    b.emit(xo_form(17, 2, 0, true, 200, true)); // subfzeo. r17, r2
    b.emit(xo_form(18, 2, 0, true, 232, true)); // subfmeo. r18, r2
    b.emit(xo_form(19, 4, 0, true, 104, true)); // nego. r19, r4 (INT_MIN)
    b.emit(xo_form(20, 2, 3, true, 235, true)); // mullwo. r20, r2, r3
    b.emit(xo_form(21, 2, 3, false, 75, true)); // mulhw. r21, r2, r3
    b.emit(xo_form(22, 2, 3, false, 11, true)); // mulhwu. r22, r2, r3

    // Logical, sign-extend, cntlzw
    b.emit(x_form(31, 2, 23, 3, 28, true)); // and. r23, r2, r3
    b.emit(x_form(31, 2, 24, 3, 444, true)); // or. r24, r2, r3
    b.emit(x_form(31, 2, 25, 3, 316, true)); // xor. r25, r2, r3
    b.emit(x_form(31, 2, 26, 3, 476, false)); // nand r26, r2, r3
    b.emit(x_form(31, 2, 27, 3, 124, false)); // nor r27, r2, r3
    b.emit(x_form(31, 2, 28, 3, 284, false)); // eqv r28, r2, r3
    b.emit(x_form(31, 2, 29, 3, 60, false)); // andc r29, r2, r3
    b.emit(x_form(31, 2, 30, 3, 412, false)); // orc r30, r2, r3
    b.emit(x_form(31, 9, 9, 0, 954, true)); // extsb. r9, r9
    b.emit(x_form(31, 10, 10, 0, 922, true)); // extsh. r10, r10
    b.emit(x_form(31, 11, 11, 0, 26, true)); // cntlzw. r11, r11

    // Rotates including MB > ME wraparound
    b.emit(m_imm(21, 2, 23, 13, 28, 5, true)); // rlwinm. r23, r2, 13, 28, 5 (wrap!)
    b.emit(m_reg(3, 24, 5, 24, 7, true)); // rlwnm. r24, r3, r5, 24, 7 (wrap!)
    b.emit(m_imm(20, 2, 25, 7, 20, 11, true)); // rlwimi. r25, r2, 7, 20, 11 (wrap!)

    // CR0..CR7, mfcr, mtcrf, cr* logic
    b.emit(cmp_reg(2, 2, 3));
    b.emit(cmpl_reg(3, 2, 3));
    b.emit(cmp_imm(4, 2, -1));
    b.emit(cmpl_imm(5, 3, 0xFFFF));
    b.emit(xl_form(6 << 2, 2 << 2, 0, 0, false)); // mcrf cr6, cr2
    b.emit(xl_form(28, 8, 12, 33, false)); // crnor
    b.emit(xl_form(29, 9, 13, 129, false)); // crandc
    b.emit(xl_form(30, 10, 14, 193, false)); // crxor
    b.emit(xl_form(31, 11, 15, 225, false)); // crnand
    b.emit(xl_form(24, 8, 12, 257, false)); // crand
    b.emit(xl_form(25, 9, 13, 289, false)); // creqv
    b.emit(xl_form(26, 10, 14, 417, false)); // crorc
    b.emit(xl_form(27, 11, 15, 449, false)); // cror
    b.emit(mfcr(31));
    b.emit(mtcrf(0x5A, 31));
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    for (r2, r3, r4, r5, xer) in [
        (0x7FFF_FFFFu32, 0x0000_0001u32, 0x8000_0000u32, 17u32, 0u32),
        (0xFFFF_FFFFu32, 0x8000_0000u32, 0x8000_0000u32, 31u32, XER_CA),
        (0x1234_5678u32, 0xFEDC_BA98u32, 0x0000_0001u32, 0u32, 0u32),
        (0x0000_0000u32, 0x0000_0000u32, 0x8000_0000u32, 37u32, XER_SO | XER_CA),
    ] {
        let mut init = InitState::default();
        init.r[2] = r2;
        init.r[3] = r3;
        init.r[4] = r4;
        init.r[5] = r5;
        init.xer = xer;
        check_all_modes("alu_all", seg.clone(), entry, &init, &RamInit::default(), false, true);
    }

    // Shifts 0..63 (slw, srw, sraw, srawi) + carry verification.
    let mut sb = PpcBuilder::new(BASE);
    let s_entry = sb.addr();
    sb.emit(x_form(31, 2, 10, 3, 24, true)); // slw. r10, r2, r3
    sb.emit(x_form(31, 2, 11, 3, 536, true)); // srw. r11, r2, r3
    sb.emit(x_form(31, 2, 12, 3, 792, true)); // sraw. r12, r2, r3
    sb.emit(mfspr(13, SPR_XER));
    sb.emit(x_form(31, 2, 14, 0, 824, true)); // srawi. r14, r2, 0
    sb.emit(mfspr(15, SPR_XER));
    sb.emit(x_form(31, 2, 16, 1, 824, true)); // srawi. r16, r2, 1
    sb.emit(mfspr(17, SPR_XER));
    sb.emit(x_form(31, 2, 18, 31, 824, true)); // srawi. r18, r2, 31
    sb.emit(mfspr(19, SPR_XER));
    sb.emit(blr());
    let s_seg = Segment::new(BASE, sb.bytes);
    for sh in [0u32, 1, 4, 31, 32, 33, 63, 64, 95] {
        for val in [0x8000_0001u32, 0xFFFF_0000u32, 0x7FFF_FFFFu32, 0x0000_0000u32] {
            let mut init = InitState::default();
            init.r[2] = val;
            init.r[3] = sh;
            init.xer = XER_CA; // ensure sraw/srawi properly clear CA when no bit shifted out
            check_all_modes(
                &format!("shifts_sh{sh}_v{val:#x}"),
                s_seg.clone(),
                s_entry,
                &init,
                &RamInit::default(),
                false,
                true,
            );
        }
    }

    // Division edge cases (0, INT_MIN / -1, normal signed/unsigned).
    // Note: Gekko/750CL hardware returns -1 (0xFFFF_FFFF) for negative / 0, whereas
    // `lift.rs:2971` intentionally uses IR Div (q=0 on /0); isolate that in its own test.
    let mut db = PpcBuilder::new(BASE);
    let d_entry = db.addr();
    db.emit(xo_form(10, 2, 3, true, 491, true)); // divwo. r10, r2, r3
    db.emit(mfspr(11, SPR_XER));
    db.emit(xo_form(12, 2, 3, true, 459, true)); // divwuo. r12, r2, r3
    db.emit(mfspr(13, SPR_XER));
    db.emit(blr());
    let d_seg = Segment::new(BASE, db.bytes);
    for (a, bval) in [
        (42u32, 7u32),
        ((-42i32) as u32, 5u32),
        (0x8000_0000u32, 0xFFFF_FFFFu32), // INT_MIN / -1
        (123u32, 0u32), // + / 0
        (0u32, 0u32),
    ] {
        let mut init = InitState::default();
        init.r[2] = a;
        init.r[3] = bval;
        check_all_modes(
            &format!("div_{a:#x}_{bval:#x}"),
            d_seg.clone(),
            d_entry,
            &init,
            &RamInit::default(),
            false,
            true,
        );
    }
}

#[test]
fn diff_divw_negative_by_zero_gekko_spec() {
    // PowerPC 750CL / Gekko returns -1 (0xFFFF_FFFF) for negative dividend / 0 with OV=SO=1.
    // `arch/ppc32/lift.rs:2971` documents using IR `Div`, which returns 0 on /0.
    let mut db = PpcBuilder::new(BASE);
    let d_entry = db.addr();
    db.emit(xo_form(10, 2, 3, true, 491, true)); // divwo. r10, r2, r3
    db.emit(mfspr(11, SPR_XER));
    db.emit(blr());
    let d_seg = Segment::new(BASE, db.bytes);
    let mut init = InitState::default();
    init.r[2] = (-123i32) as u32;
    init.r[3] = 0;
    check_all_modes("divw_neg_by_zero", d_seg, d_entry, &init, &RamInit::default(), false, true);
}

// ---------------------------------------------------------------------------
// 2. Differential Tests: Big-Endian Memory, *brx, lmw/stmw, lwarx/stwcx., dcbz
// ---------------------------------------------------------------------------

#[test]
fn diff_be_memory_update_brx_lmw_stmw_exclusive_dcbz_and_page_cross() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();

    // Standard BE load/store + update + indexed + byte-reversed.
    b.emit(d_form(32, 5, 2, 0)); // lwz r5, 0(r2)
    b.emit(d_form(33, 6, 2, 4)); // lwzu r6, 4(r2)
    b.emit(d_form(40, 7, 2, 2)); // lhz r7, 2(r2)
    b.emit(d_form(42, 8, 2, 2)); // lha r8, 2(r2)
    b.emit(d_form(34, 9, 2, 1)); // lbz r9, 1(r2)
    b.emit(d_form(36, 5, 3, 0)); // stw r5, 0(r3)
    b.emit(d_form(37, 6, 3, 4)); // stwu r6, 4(r3)
    b.emit(d_form(44, 7, 3, 4)); // sth r7, 4(r3)
    b.emit(d_form(38, 9, 3, 7)); // stb r9, 7(r3)

    // Byte-reversed indexed
    b.emit(d_form(14, 10, 0, 8)); // li r10, 8
    b.emit(x_form(31, 11, 2, 10, 534, false)); // lwbrx r11, r2, r10
    b.emit(x_form(31, 12, 2, 10, 790, false)); // lhbrx r12, r2, r10
    b.emit(x_form(31, 11, 3, 10, 662, false)); // stwbrx r11, r3, r10
    b.emit(x_form(31, 12, 3, 10, 918, false)); // sthbrx r12, r3, r10

    // lmw / stmw (r26..r31)
    b.emit(d_form(46, 26, 2, 0x10)); // lmw r26, 0x10(r2)
    b.emit(d_form(47, 26, 3, 0x20)); // stmw r26, 0x20(r3)

    // dcbz (unaligned pointer inside 32-byte line at r3 + 0x55 -> zeroes r3 + 0x40..0x60)
    b.emit(d_form(14, 13, 0, 0x55));
    b.emit(x_form(31, 0, 3, 13, 1014, false)); // dcbz r3, r13

    // Unaligned page-crossing read & write are isolated in `diff_be_page_crossing_pagetable`
    // (exposes `ir_x64`/`ir_a64` double-bswap on `Ppc32Host` slow-path callbacks).
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let mut ram = RamInit::default();
    for i in 0..0x80u32 {
        ram.heap[i as usize] = i.wrapping_mul(37).wrapping_add(0xA1) as u8;
    }
    // Fill dcbz target region with 0xFF so zeroing is unmistakable.
    for byte in &mut ram.heap[0x130..0x180] {
        *byte = 0xFF;
    }
    let mut init = InitState::default();
    init.r[2] = HEAP;
    init.r[3] = HEAP + 0x100;
    init.r[4] = HEAP + 0x1000;
    check_all_modes("be_mem", seg, entry, &init, &ram, false, true);

    // Same page-crossing test across Fastmem, FastmemMasked, and Turbo (bypasses SlowRead* callbacks).
    let mut cb = PpcBuilder::new(BASE);
    let c_entry = cb.addr();
    cb.emit(d_form(32, 14, 4, -3)); // lwz r14, -3(r4)
    cb.emit(d_form(40, 15, 4, -1)); // lhz r15, -1(r4)
    cb.emit(d_form(36, 14, 4, 0x0FFD)); // stw r14, 0x0FFD(r4)
    cb.emit(d_form(44, 15, 4, 0x0FFF)); // sth r15, 0x0FFF(r4)
    cb.emit(blr());
    let c_seg = Segment::new(BASE, cb.bytes);
    let mut c_ram = RamInit::default();
    c_ram.write_heap_u32_be(HEAP + 0x0FFC, 0x1122_3344);
    c_ram.write_heap_u32_be(HEAP + 0x1000, 0x5566_7788);
    let c_want = ref_run(&c_seg, c_entry, &init, &c_ram);
    let c_prog = Program::new(c_seg.clone(), vec![(c_entry, SeedSource::Entry)]);
    let native = HostArch::native().unwrap();
    for (mode_name, opts) in [
        ("fastmem", CompileOptions { target: native, threads: Some(1), memory_mode: MemoryMode::Fastmem { mask: None }, ..CompileOptions::default() }),
        ("fastmem_masked", CompileOptions { target: native, threads: Some(1), memory_mode: MemoryMode::Fastmem { mask: Some(MASKED_MASK) }, ..CompileOptions::default() }),
        ("turbo", CompileOptions { target: native, threads: Some(1), ..CompileOptions::turbo_fastmem(None) }),
    ] {
        let loaded = compile_ppc32_program(1, c_seg.hash(), &c_prog, &[], opts, |_, _| {})
            .into_loaded_exec()
            .expect("into_loaded_exec");
        let got = run_quench(&loaded, c_entry, &init, &c_ram, opts.memory_mode, false);
        assert_snap_eq("be_page_cross_fastmem", mode_name, &got, &c_want, true);
    }

    // lwarx / stwcx. (match, mismatch, aliasing rS == rA == rB, and XER.SO propagation).
    let mut xb = PpcBuilder::new(BASE);
    let x_entry = xb.addr();
    xb.emit(x_form(31, 10, 2, 3, 20, false)); // lwarx r10, r2, r3
    xb.emit(x_form(31, 11, 2, 4, 150, true)); // stwcx. r11, r2, r4
    xb.emit(mfcr(12));
    xb.emit(x_form(31, 13, 2, 3, 20, false)); // lwarx r13, r2, r3
    xb.emit(x_form(31, 2, 2, 3, 150, true)); // stwcx. r2, r2, r3 (aliased rS == rA)
    xb.emit(mfcr(14));
    xb.emit(x_form(31, 15, 2, 3, 150, true)); // stwcx. without prior lwarx -> must fail!
    xb.emit(mfcr(16));
    xb.emit(blr());
    let x_seg = Segment::new(BASE, xb.bytes);
    let mut x_ram = RamInit::default();
    x_ram.write_heap_u32_be(HEAP + 0x20, 0xDEAD_BEEF);
    x_ram.write_heap_u32_be(HEAP + 0x40, 0xCAFE_BABE);
    for (off_first, xer) in [(0x20u32, 0u32), (0x40u32, XER_SO)] {
        let mut x_init = InitState::default();
        x_init.r[2] = HEAP;
        x_init.r[3] = 0x20;
        x_init.r[4] = off_first;
        x_init.r[11] = 0x1234_5678;
        x_init.r[15] = 0x9999_9999;
        x_init.xer = xer;
        check_all_modes(
            &format!("lwarx_stwcx_off{off_first:#x}"),
            x_seg.clone(),
            x_entry,
            &x_init,
            &x_ram,
            false,
            true,
        );
    }
}

#[test]
fn diff_be_page_crossing_pagetable() {
    // Exposes compiler bug: `ir_x64`/`ir_a64` cold slow-path byte-swaps `Ppc32Host::read16/32`
    // and `write16/32`, contradicting `arch/ppc32/abi.rs::mem_read*_be`/`mem_write*_be`.
    let mut cb = PpcBuilder::new(BASE);
    let c_entry = cb.addr();
    cb.emit(d_form(32, 14, 4, -3)); // lwz r14, -3(r4)
    cb.emit(d_form(40, 15, 4, -1)); // lhz r15, -1(r4)
    cb.emit(d_form(36, 14, 4, 0x0FFD)); // stw r14, 0x0FFD(r4)
    cb.emit(d_form(44, 15, 4, 0x0FFF)); // sth r15, 0x0FFF(r4)
    cb.emit(blr());
    let c_seg = Segment::new(BASE, cb.bytes);
    let mut c_ram = RamInit::default();
    c_ram.write_heap_u32_be(HEAP + 0x0FFC, 0x1122_3344);
    c_ram.write_heap_u32_be(HEAP + 0x1000, 0x5566_7788);
    let mut init = InitState::default();
    init.r[4] = HEAP + 0x1000;
    check_all_modes("be_page_cross_pt", c_seg, c_entry, &init, &c_ram, true, true);
}

#[test]
fn diff_slow_page_io_pagetable() {
    // Slow-path unmapped page (PageTable mode) exercising cb_read*/cb_write*.
    // Same `Ppc32Host` double-bswap bug as `diff_be_page_crossing_pagetable`.
    let mut mb = PpcBuilder::new(BASE);
    let m_entry = mb.addr();
    mb.emit(d_form(32, 5, 2, 0));
    mb.emit(d_form(40, 6, 2, 4));
    mb.emit(d_form(34, 7, 2, 6));
    mb.emit(d_form(36, 5, 2, 8));
    mb.emit(d_form(44, 6, 2, 12));
    mb.emit(d_form(38, 7, 2, 14));
    mb.emit(blr());
    let m_seg = Segment::new(BASE, mb.bytes);
    let mut m_ram = RamInit::default();
    m_ram.slow[0..8].copy_from_slice(&0x0102_0304_0506_0708u64.to_be_bytes());
    let mut m_init = InitState::default();
    m_init.r[2] = SLOW_BASE;
    check_all_modes("slow_page_io", m_seg, m_entry, &m_init, &m_ram, true, true);
}

// ---------------------------------------------------------------------------
// 3. Differential Tests: Branches (b/bl/bc/bcl/bclr/bcctr ordering), SPRs, tw/twi
// ---------------------------------------------------------------------------

#[test]
fn diff_branches_lk_ctr_ordering_and_traps() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();

    // Test 1: untaken `bcl` still sets LR = pc + 4 AND decrements CTR even when CR fails;
    // taken `bcl` calls target_bcl subroutine which returns via `blr`.
    let target_bcl = BASE + 0x240;
    b.emit(cmp_imm(0, 2, 0)); // r2 == 1 -> EQ=0, r2 == 0 -> EQ=1
    b.emit(d_form(14, 6, 0, 3)); // li r6, 3
    b.emit(mtspr(SPR_CTR, 6)); // CTR = 3
    b.emit(d_form(14, 12, 0, 0x11));
    let j_bcl = b.emit(0);
    let _after_bcl = b.addr();
    b.emit(mfspr(10, SPR_LR)); // must equal after_bcl whether taken or untaken!
    b.emit(mfspr(11, SPR_CTR)); // must equal 2 (CTR decremented even when CR failed!)
    b.patch(j_bcl, b_form(0b01000, 2, j_bcl, target_bcl, false, true));

    // Test 2: conditional `bclrl` (untaken updates LR; taken calls seeded helper2_pc);
    // plus `bcctrl` jumps to helper_pc.
    let helper_pc = BASE + 0x200;
    let helper2_pc = BASE + 0x220;
    b.emit(d_form(15, 17, 0, (helper2_pc >> 16) as i16));
    b.emit(d_uform(24, 17, 17, helper2_pc as u16));
    b.emit(mtspr(SPR_LR, 17));
    b.emit(d_form(14, 13, 0, 0));
    b.emit(xl_form(0b01100, 2, 0, 16, true)); // bclrl if CR0.EQ (taken when r2==0, untaken sets LR when r2==1!)
    b.emit(mfspr(14, SPR_LR));
    let j_helper_ref = b.emit(0);
    b.patch(j_helper_ref, d_form(15, 15, 0, (helper_pc >> 16) as i16)); // lis r15, hi
    b.emit(d_uform(24, 15, 15, helper_pc as u16)); // ori r15, r15, lo
    b.emit(mtspr(SPR_CTR, 15));
    b.emit(bctrl()); // jump to helper_pc, link back
    b.emit(d_form(14, 16, 16, 1));
    b.emit(mtspr(SPR_LR, 4)); // restore caller LR from r4
    b.emit(blr());

    // Pad to helper_pc (BASE + 0x200)
    while b.addr() < helper_pc {
        b.emit(nop());
    }
    b.emit(d_form(14, 16, 16, 0x42));
    b.emit(blr());

    // Pad to helper2_pc (BASE + 0x220)
    while b.addr() < helper2_pc {
        b.emit(nop());
    }
    b.emit(d_form(14, 13, 13, 0x55));
    b.emit(blr());

    // Pad to target_bcl (BASE + 0x240)
    while b.addr() < target_bcl {
        b.emit(nop());
    }
    b.emit(d_form(14, 12, 0, 0x22));
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    for r2 in [1u32, 0u32] {
        let mut init = InitState::default();
        init.r[2] = r2;
        init.r[4] = RETURN;
        check_all_modes_with_seeds(
            &format!("branch_lk_ctr_r2_{r2}"),
            seg.clone(),
            entry,
            &[
                (helper_pc, SeedSource::Pointer),
                (helper2_pc, SeedSource::Pointer),
                (target_bcl, SeedSource::Call),
            ],
            &init,
            &RamInit::default(),
            false,
            true,
        );
    }

    // Test 3: `twi` and `tw` (untaken vs taken calling interpret -> EXIT_UNWIND).
    let mut tb = PpcBuilder::new(BASE);
    let t_entry = tb.addr();
    tb.emit(d_form(3, 8, 2, 10)); // twi GT_s, r2, 10
    tb.emit(x_form(31, 4, 2, 3, 4, false)); // tw EQ, r2, r3
    tb.emit(d_form(14, 10, 0, 77));
    tb.emit(blr());
    let t_seg = Segment::new(BASE, tb.bytes);
    for (r2, r3) in [(5u32, 9u32), (15u32, 9u32), (5u32, 5u32)] {
        let mut init = InitState::default();
        init.r[2] = r2;
        init.r[3] = r3;
        check_all_modes(
            &format!("trap_{r2}_{r3}"),
            t_seg.clone(),
            t_entry,
            &init,
            &RamInit::default(),
            false,
            true,
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Differential Tests: IEEE-754 Scalar FP + FPSCR Rounding Modes + fres/frsqrte
// ---------------------------------------------------------------------------

#[test]
fn diff_scalar_fp_fma_fsel_fctiw_fcmp_hid2_and_rounding_modes() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();

    // lfs with HID2.PSE=1 (dup ps0->ps1) vs lfd (preserve ps1), then toggle HID2.PSE=0.
    b.emit(d_form(48, 10, 2, 0)); // lfs f10, 0(r2)
    b.emit(d_form(50, 11, 2, 8)); // lfd f11, 8(r2) (must preserve f11.ps1!)
    b.emit(mfspr(12, SPR_HID2));
    b.emit(d_uform(26, 12, 13, (HID2_PSE >> 16) as u16)); // xoris r13, r12, HID2_PSE>>16
    b.emit(mtspr(SPR_HID2, 13));
    b.emit(d_form(48, 12, 2, 4)); // lfs f12, 4(r2) with PSE=0 (must preserve f12.ps1!)
    b.emit(mtspr(SPR_HID2, 12)); // restore HID2

    // Scalar FP arithmetic & fused multiply-add with -0.0 / signs.
    b.emit(a_form(63, 13, 1, 2, 0, 21, false)); // fadd f13, f1, f2
    b.emit(a_form(63, 14, 1, 2, 0, 20, false)); // fsub f14, f1, f2
    b.emit(a_form(63, 15, 1, 0, 3, 25, false)); // fmul f15, f1, f3
    b.emit(a_form(63, 16, 1, 2, 0, 18, false)); // fdiv f16, f1, f2
    b.emit(a_form(63, 17, 1, 2, 3, 29, false)); // fmadd f17, f1, f3, f2
    b.emit(a_form(63, 18, 1, 2, 3, 28, false)); // fmsub f18, f1, f3, f2
    b.emit(a_form(63, 19, 1, 2, 3, 31, false)); // fnmadd f19, f1, f3, f2
    b.emit(a_form(63, 20, 1, 2, 3, 30, false)); // fnmsub f20, f1, f3, f2
    b.emit(a_form(59, 21, 1, 2, 3, 29, false)); // fmadds f21, f1, f3, f2
    b.emit(a_form(59, 22, 1, 2, 3, 30, false)); // fnmsubs f22, f1, f3, f2
    b.emit(x_form(63, 23, 0, 1, 40, false)); // fneg f23, f1
    b.emit(x_form(63, 24, 0, 1, 264, false)); // fabs f24, f1
    b.emit(x_form(63, 25, 0, 1, 136, false)); // fnabs f25, f1
    b.emit(x_form(63, 26, 0, 1, 72, false)); // fmr f26, f1
    b.emit(x_form(63, 27, 0, 1, 12, false)); // frsp f27, f1

    // fsel on f4 (tests +0.0, -0.0, -1.0, NaN)
    b.emit(a_form(63, 28, 4, 2, 3, 23, false)); // fsel f28, f4, f3, f2

    // fctiw / fctiwz + stfiwx
    b.emit(x_form(63, 29, 0, 5, 14, false)); // fctiw f29, f5
    b.emit(x_form(63, 30, 0, 5, 15, false)); // fctiwz f30, f5
    b.emit(x_form(31, 30, 2, 3, 983, false)); // stfiwx f30, r2, r3

    // fcmpu / fcmpo preserving FPSCR[31:28]
    b.emit(fcmp(63, 3, 4, 2, 0)); // fcmpu cr3, f4, f2
    b.emit(fcmp(63, 4, 1, 4, 32)); // fcmpo cr4, f1, f4
    b.emit(mffs(31, false));

    // FPSCR field ops: mtfsfi, mtfsb1, mtfsb0, mcrfs, mtfsf
    b.emit(mtfsfi(0, 0xA, true)); // sets FPSCR[31:28] = 0xA and CR1 = 0xA
    b.emit(mtfsb(29, true, false)); // set bit 29 (NI)
    b.emit(mtfsb(29, false, false)); // clear bit 29
    b.emit(mcrfs(5, 0)); // copy FPSCR[31:28] to CR5 & clear sticky
    b.emit(mtfsf(0x01, 6, false)); // set RN from f6 low bits
    b.emit(a_form(63, 7, 1, 2, 0, 21, false)); // fadd f7, f1, f2 under new RN
    b.emit(x_form(63, 8, 0, 5, 14, false)); // fctiw f8, f5 under new RN
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let mut ram = RamInit::default();
    ram.write_heap_f32_be(HEAP, 3.5);
    ram.write_heap_f32_be(HEAP + 4, -2.25);
    ram.write_heap_f64_be(HEAP + 8, 1.875);

    for (rn, f4, f5) in [
        (0u32, -0.0f64, 2.5f64),
        (1u32, 0.0f64, -3.7f64),
        (2u32, f64::NAN, 1.0e12f64), // overflow +inf
        (3u32, -1.5f64, f64::NAN),  // NaN fctiw
        (0u32, 2.0f64, -1.0e12f64),  // overflow -inf
    ] {
        let mut init = InitState::default();
        init.r[2] = HEAP;
        init.r[3] = 0x20;
        init.fpscr = 0x9000_0000 | rn; // non-zero FPSCR[31:28] must survive fcmpu/fcmpo!
        init.fpr[1] = [1.5f64.to_bits(), 99.0f64.to_bits()];
        init.fpr[2] = [(-0.0f64).to_bits(), 88.0f64.to_bits()];
        init.fpr[3] = [0.0f64.to_bits(), 77.0f64.to_bits()];
        init.fpr[4] = [f4.to_bits(), 0];
        init.fpr[5] = [f5.to_bits(), 0];
        init.fpr[6] = [rn as u64, 0];
        init.fpr[11] = [0x4000_0000_0000_0000, 0x3FF4_0000_0000_0000]; // ps1 = 1.25 must survive lfd
        init.fpr[12] = [0x4000_0000_0000_0000, 0x4012_0000_0000_0000]; // ps1 = 4.5 must survive lfs (PSE=0)
        check_all_modes(
            &format!("scalar_fp_rn{rn}"),
            seg.clone(),
            entry,
            &init,
            &ram,
            false,
            false,
        );
    }

    // Also test fres / frsqrte / ps_res / ps_rsqrte relative error < 1/4096 and exact specials.
    let mut rb = PpcBuilder::new(BASE);
    let r_entry = rb.addr();
    rb.emit(a_form(59, 10, 0, 1, 0, 24, false)); // fres f10, f1
    rb.emit(a_form(63, 11, 0, 1, 0, 26, false)); // frsqrte f11, f1
    rb.emit(a_form(4, 12, 0, 1, 0, 24, false)); // ps_res f12, f1
    rb.emit(a_form(4, 13, 0, 1, 0, 26, false)); // ps_rsqrte f13, f1
    rb.emit(blr());
    let r_seg = Segment::new(BASE, rb.bytes);
    let r_prog = Program::new(r_seg, vec![(r_entry, SeedSource::Entry)]);
    let loaded = compile_ppc32_program(1, 0, &r_prog, &[], CompileOptions::default(), |_, _| {})
        .into_loaded_exec()
        .expect("load fres/frsqrte");

    let specials_and_normals: &[(f64, f64)] = &[
        (1.0, 2.0),
        (3.141_592_5, 0.00125),
        (1234.5, 0.5),
        (0.0, -0.0),
        (f64::INFINITY, f64::NEG_INFINITY),
        (-4.0, f64::NAN),
    ];
    for &(x0, x1) in specials_and_normals {
        let mut init = InitState::default();
        init.fpr[1] = [x0.to_bits(), x1.to_bits()];
        let snap = run_quench(&loaded, r_entry, &init, &RamInit::default(), MemoryMode::PageTable, false);
        let check_res = |label: &str, got: f64, x: f64| {
            if x.is_nan() {
                assert!(got.is_nan(), "{label}({x}): expected NaN, got {got}");
            } else if x == 0.0 {
                assert!(got.is_infinite() && got.is_sign_positive() == x.is_sign_positive(), "{label}({x}): got {got}");
            } else if x.is_infinite() {
                assert!(got == 0.0 && got.is_sign_positive() == x.is_sign_positive(), "{label}({x}): got {got}");
            } else {
                let exact = 1.0 / x;
                let rel = ((got - exact) / exact).abs();
                assert!(rel < 1.0 / 4096.0, "{label}({x}): got={got}, exact={exact}, rel={rel}");
            }
        };
        let check_rsqrt = |label: &str, got: f64, x: f64| {
            if x.is_nan() || x < 0.0 {
                if x == 0.0 {
                    assert!(got.is_infinite());
                } else if x == -0.0 {
                    assert!(got.is_infinite() && got.is_sign_negative());
                } else {
                    assert!(got.is_nan(), "{label}({x}): expected NaN, got {got}");
                }
            } else if x == 0.0 {
                assert!(got.is_infinite() && got.is_sign_positive() == x.is_sign_positive(), "{label}({x}): got {got}");
            } else if x.is_infinite() {
                assert_eq!(got, 0.0, "{label}({x}): got {got}");
            } else {
                let exact = 1.0 / x.sqrt();
                let rel = ((got - exact) / exact).abs();
                assert!(rel < 1.0 / 4096.0, "{label}({x}): got={got}, exact={exact}, rel={rel}");
            }
        };
        check_res("fres", f64::from_bits(snap.fpr[10][0]), x0);
        check_rsqrt("frsqrte", f64::from_bits(snap.fpr[11][0]), x0);
        check_res("ps_res.0", f64::from_bits(snap.fpr[12][0]), x0);
        check_res("ps_res.1", f64::from_bits(snap.fpr[12][1]), x1);
        check_rsqrt("ps_rsqrte.0", f64::from_bits(snap.fpr[13][0]), x0);
        check_rsqrt("ps_rsqrte.1", f64::from_bits(snap.fpr[13][1]), x1);
    }
}

// ---------------------------------------------------------------------------
// 5. Differential Tests: Gekko Paired Singles + Self-Aliasing + psq_* All GQRs
// ---------------------------------------------------------------------------

#[test]
fn diff_paired_singles_and_psq_all_gqr_types() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();

    b.emit(a_form(4, 10, 1, 2, 0, 21, false)); // ps_add
    b.emit(a_form(4, 11, 1, 2, 0, 20, false)); // ps_sub
    b.emit(a_form(4, 12, 1, 0, 3, 25, false)); // ps_mul
    b.emit(a_form(4, 13, 1, 2, 0, 18, false)); // ps_div
    b.emit(a_form(4, 14, 1, 2, 3, 29, false)); // ps_madd
    b.emit(a_form(4, 15, 1, 2, 3, 28, false)); // ps_msub
    b.emit(a_form(4, 16, 1, 2, 3, 31, false)); // ps_nmadd
    b.emit(a_form(4, 17, 1, 2, 3, 30, false)); // ps_nmsub
    b.emit(a_form(4, 18, 1, 2, 3, 10, false)); // ps_sum0
    b.emit(a_form(4, 19, 1, 2, 3, 11, false)); // ps_sum1
    b.emit(a_form(4, 20, 1, 0, 3, 12, false)); // ps_muls0
    b.emit(a_form(4, 21, 1, 0, 3, 13, false)); // ps_muls1
    b.emit(a_form(4, 22, 1, 2, 3, 14, false)); // ps_madds0
    b.emit(a_form(4, 23, 1, 2, 3, 15, false)); // ps_madds1
    b.emit(a_form(4, 24, 1, 2, 3, 23, false)); // ps_sel
    b.emit(x_form(4, 25, 1, 2, 528, false)); // ps_merge00
    b.emit(x_form(4, 26, 1, 2, 560, false)); // ps_merge01
    b.emit(x_form(4, 27, 1, 2, 592, false)); // ps_merge10
    b.emit(x_form(4, 28, 1, 2, 624, false)); // ps_merge11
    b.emit(x_form(4, 29, 0, 1, 40, false)); // ps_neg
    b.emit(x_form(4, 30, 0, 1, 264, false)); // ps_abs
    b.emit(x_form(4, 31, 0, 1, 136, false)); // ps_nabs
    b.emit(x_form(4, 9, 0, 1, 72, false)); // ps_mr

    // ps_cmpu0 / ps_cmpo0 / ps_cmpu1 / ps_cmpo1
    b.emit(fcmp(4, 2, 1, 2, 0));
    b.emit(fcmp(4, 3, 1, 2, 32));
    b.emit(fcmp(4, 4, 1, 2, 64));
    b.emit(fcmp(4, 5, 1, 2, 96));

    // Self-aliased `f0, f0, f0` ops!
    b.emit(x_form(4, 0, 0, 0, 560, false)); // ps_merge01 f0, f0, f0
    b.emit(a_form(4, 0, 0, 0, 0, 10, false)); // ps_sum0 f0, f0, f0, f0
    b.emit(a_form(4, 0, 0, 0, 0, 14, false)); // ps_madds0 f0, f0, f0, f0
    b.emit(a_form(4, 0, 0, 0, 0, 23, false)); // ps_sel f0, f0, f0, f0
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let mut init = InitState::default();
    init.fpr[0] = [(-0.0f64).to_bits(), 3.25f64.to_bits()];
    init.fpr[1] = [1.5f64.to_bits(), (-2.25f64).to_bits()];
    init.fpr[2] = [(-0.5f64).to_bits(), 4.0f64.to_bits()];
    init.fpr[3] = [2.0f64.to_bits(), (-3.0f64).to_bits()];
    check_all_modes("paired_singles", seg, entry, &init, &RamInit::default(), false, false);

    // psq_l / psq_lu / psq_lx / psq_lux / psq_st / psq_stu / psq_stx / psq_stux
    // covering GQR0=0 fast path + all 5 GQR types (0,4,5,6,7), W=0/1, positive/negative scales, clamping/NaN!
    let mut pb = PpcBuilder::new(BASE);
    let p_entry = pb.addr();
    // GQR0 = 0 (fast path f32)
    pb.emit(psq_d(56, 10, 2, 0, 0, 0)); // psq_l f10, 0(r2), 0, 0
    pb.emit(psq_d(56, 11, 2, 1, 0, 0)); // psq_l f11, 0(r2), 1, 0 (W=1 -> ps1 = 1.0)
    pb.emit(psq_d(60, 10, 3, 0, 0, 0)); // psq_st f10, 0(r3), 0, 0
    pb.emit(psq_d(60, 11, 3, 1, 0, 16)); // psq_st f11, 16(r3), 1, 0

    // Slow path across GQR1..GQR5 (u8=4, u16=5, s8=6, s16=7, plus non-zero f32? test W=0/1 and update/indexed)
    pb.emit(psq_d(56, 12, 2, 0, 1, 32)); // GQR1: u8, scale=-4
    pb.emit(psq_d(57, 13, 2, 1, 2, 36)); // psq_lu GQR2: u16, scale=4, W=1 (updates r2 += 36)
    pb.emit(psq_x(14, 2, 4, 0, 3, 6)); // psq_lx GQR3: s8, scale=0
    pb.emit(psq_x(15, 2, 4, 1, 4, 38)); // psq_lux GQR4: s16, scale=15, W=1 (updates r2 += r4)
    pb.emit(psq_d(56, 16, 5, 0, 5, 0)); // GQR5: s16, scale=-16

    // Stores including clamping, saturation, NaN
    pb.emit(psq_d(60, 20, 3, 0, 1, 32)); // u8 store (clamps neg & >255)
    pb.emit(psq_d(61, 21, 3, 1, 2, 40)); // psq_stu u16 store W=1
    pb.emit(psq_x(22, 3, 4, 0, 3, 7)); // psq_stx s8 store (NaN -> 0, overflow -> 127)
    pb.emit(psq_x(23, 3, 4, 0, 4, 39)); // psq_stux s16 store (scale=15)
    pb.emit(psq_d(60, 24, 3, 0, 6, 64)); // s16 store (scale=31, extreme clamp)
    pb.emit(blr());

    let p_seg = Segment::new(BASE, pb.bytes);
    let mut ram = RamInit::default();
    ram.write_heap_f32_be(HEAP, 1.25);
    ram.write_heap_f32_be(HEAP + 4, -2.5);
    ram.heap[32] = 200;
    ram.heap[33] = 55;
    ram.heap[36..38].copy_from_slice(&0x1234u16.to_be_bytes());
    ram.heap[36 + 16] = (-100i8) as u8;
    ram.heap[36 + 17] = 127;
    ram.heap[36 + 32..36 + 34].copy_from_slice(&(-12345i16).to_be_bytes());
    ram.heap[0x80..0x84].copy_from_slice(&[0x40, 0x00, 0xC0, 0x00]); // s16 at HEAP+0x80

    let mut init = InitState::default();
    init.r[2] = HEAP;
    init.r[3] = HEAP + 0x100;
    init.r[4] = 16;
    init.r[5] = HEAP + 0x80;
    init.gqr[0] = 0;
    init.gqr[1] = gqr_val(-4, 4, -4, 4); // u8, scale=-4
    init.gqr[2] = gqr_val(4, 5, 4, 5);   // u16, scale=4
    init.gqr[3] = gqr_val(0, 6, 0, 6);   // s8, scale=0
    init.gqr[4] = gqr_val(15, 7, 15, 7); // s16, scale=15
    init.gqr[5] = gqr_val(-16, 7, -16, 7); // s16, scale=-16
    init.gqr[6] = gqr_val(31, 7, 31, 7); // s16, scale=31
    init.fpr[20] = [(-5000.0f64).to_bits(), 50000.0f64.to_bits()]; // clamps u8 -> [0, 255]
    init.fpr[21] = [10000.0f64.to_bits(), 0]; // u16 W=1
    init.fpr[22] = [f64::NAN.to_bits(), 999.0f64.to_bits()]; // s8 NaN->0, 999->127
    init.fpr[23] = [0.5f64.to_bits(), (-2.0f64).to_bits()]; // s16 scale=15
    init.fpr[24] = [1.0f64.to_bits(), (-1.0f64).to_bits()]; // s16 scale=31 clamp

    check_all_modes("psq_all_gqrs", p_seg, p_entry, &init, &ram, false, true);
}

// ---------------------------------------------------------------------------
// 6. Runtime Features: QUENCH01 Cache, .rel Overlay, Overrides, SVC/Budget/Unwind
// ---------------------------------------------------------------------------

#[test]
fn runtime_cache_roundtrip_quench01_ppc32() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    b.emit(d_form(14, 4, 3, 19)); // addi r4, r3, 19
    b.emit(xo_form(3, 4, 3, false, 235, false)); // mullw r3, r4, r3
    b.emit(blr());
    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(entry, SeedSource::Entry)]);
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let image = compile_ppc32_program(0xCAFE_1234, seg.hash(), &prog, &[], opts, |_, _| {});
    let mut buf = Vec::new();
    image.write_to(&mut buf).expect("write QUENCH01");

    let hdr = CompiledImage::read_header(Cursor::new(&buf)).expect("read_header");
    assert_eq!(hdr.guest_arch, GuestArch::Ppc32);
    assert_eq!(hdr.host_arch, opts.target);
    assert_eq!(hdr.program_id, 0xCAFE_1234);
    assert_eq!(hdr.text_hash, seg.hash());
    assert_eq!(hdr.flags, image.flags);
    assert_eq!(hdr.flags & !CACHE_FLAG_X64_FMA3, opts.cache_flags());

    let loaded = LoadedModule::read_exec(Cursor::new(&buf)).expect("read_exec");
    assert_eq!(loaded.guest_arch(), GuestArch::Ppc32);
    let mut init = InitState::default();
    init.r[3] = 7;
    let got = run_quench(&loaded, entry, &init, &RamInit::default(), MemoryMode::PageTable, false);
    assert_eq!(got.r[3], 7 * 26);
    assert_eq!(got.exit, EXIT_NONE);
}

#[test]
fn runtime_rel_overlay_invalidation_and_lazy_recompile() {
    let mut v1 = PpcBuilder::new(OVERLAY_BASE);
    v1.emit(d_form(14, 3, 0, 111)); // li r3, 111
    v1.emit(blr());
    let mut v2 = PpcBuilder::new(OVERLAY_BASE);
    v2.emit(d_form(14, 3, 0, 222)); // li r3, 222
    v2.emit(blr());

    let mut overlay_buf = vec![0u8; PAGE_SIZE];
    overlay_buf[..v1.bytes.len()].copy_from_slice(&v1.bytes);

    let mut host = HostState::from_ram(&RamInit::default());
    host.read_pages[OVERLAY_BASE as usize >> 12] = overlay_buf.as_mut_ptr();
    host.write_pages[OVERLAY_BASE as usize >> 12] = overlay_buf.as_mut_ptr();

    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let mut module = LoadedModule::empty_lazy_for(
        GuestArch::Ppc32,
        opts,
        LazyConfig::default().with_reader(CodeReader::PageTable),
    )
    .expect("empty_lazy_for PageTable");

    let mut ctx = Ppc32Context {
        r: InitState::default().r,
        pc: OVERLAY_BASE,
        lr: RETURN,
        budget: 1000,
        read_pages: host.read_pages.as_ptr(),
        write_pages: host.write_pages.as_ptr(),
        host: &HOST,
        user: host.as_mut() as *mut HostState as *mut c_void,
        ..Ppc32Context::gekko_default()
    };
    assert!(unsafe { module.enter_pc_ppc32(&mut ctx, OVERLAY_BASE) });
    assert_eq!(ctx.r[3], 111);

    // Swap `.rel` overlay in guest memory, invalidate, and re-run.
    overlay_buf[..v2.bytes.len()].copy_from_slice(&v2.bytes);
    let dropped = module.invalidate_code_range(OVERLAY_BASE, OVERLAY_BASE + 0x100);
    assert!(dropped >= 1, "expected lazy overlay invalidation");
    ctx.pc = OVERLAY_BASE;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    assert!(unsafe { module.enter_pc_ppc32(&mut ctx, OVERLAY_BASE) });
    assert_eq!(ctx.r[3], 222);
}

static OVR_CALL_COUNT: AtomicU32 = AtomicU32::new(0);

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn hook_wrap_orig(ec: *mut Ppc32ExecContext, orig: *const u8) {
    OVR_CALL_COUNT.fetch_add(1, Ordering::Relaxed);
    let entry_pc = unsafe { (*ec).ctx.pc };
    unsafe { (*ec).ctx.r[3] = (*ec).ctx.r[3].wrapping_add(10) };
    let ok = unsafe { call_original_ppc32(ec, orig, entry_pc) };
    assert!(ok, "call_original_ppc32 should return cleanly");
    unsafe { (*ec).ctx.r[3] = (*ec).ctx.r[3].wrapping_mul(3) };
}
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn hook_wrap_orig(ec: *mut Ppc32ExecContext, orig: *const u8) {
    OVR_CALL_COUNT.fetch_add(1, Ordering::Relaxed);
    let entry_pc = unsafe { (*ec).ctx.pc };
    unsafe { (*ec).ctx.r[3] = (*ec).ctx.r[3].wrapping_add(10) };
    let ok = unsafe { call_original_ppc32(ec, orig, entry_pc) };
    assert!(ok, "call_original_ppc32 should return cleanly");
    unsafe { (*ec).ctx.r[3] = (*ec).ctx.r[3].wrapping_mul(3) };
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn hook_replace(_ec: *mut Ppc32ExecContext, _orig: *const u8) {
    unsafe { (*_ec).ctx.r[3] = 0xBEEF_1234 };
}
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn hook_replace(_ec: *mut Ppc32ExecContext, _orig: *const u8) {
    unsafe { (*_ec).ctx.r[3] = 0xBEEF_1234 };
}

#[test]
fn runtime_ppc32_override_and_call_original() {
    OVR_CALL_COUNT.store(0, Ordering::Relaxed);
    let mut b = PpcBuilder::new(BASE);
    let callee_wrap = b.addr();
    b.emit(d_form(14, 3, 3, 5)); // addi r3, r3, 5
    b.emit(blr());

    let callee_repl = b.addr();
    b.emit(d_form(14, 3, 0, 1)); // li r3, 1
    b.emit(blr());

    let caller = b.addr();
    b.emit(mfspr(10, SPR_LR));
    b.emit(d_form(14, 3, 0, 2)); // li r3, 2
    let j_bl = b.emit(0);
    b.patch(j_bl, i_form(j_bl, callee_wrap, false, true)); // bl callee_wrap -> ((2+10)+5)*3 = 51
    b.emit(d_form(14, 4, 3, 0)); // mr r4, r3
    // Indirect call to callee_repl via bctrl
    b.emit(d_form(15, 5, 0, (callee_repl >> 16) as i16));
    b.emit(d_uform(24, 5, 5, callee_repl as u16));
    b.emit(mtspr(SPR_CTR, 5));
    b.emit(bctrl()); // sets r3 = 0xBEEF_1234 without calling original
    b.emit(mtspr(SPR_LR, 10));
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![
            (caller, SeedSource::Entry),
            (callee_wrap, SeedSource::Override),
            (callee_repl, SeedSource::Override),
        ],
    );
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(
        1,
        seg.hash(),
        &prog,
        &[callee_wrap, callee_repl],
        opts,
        |_, _| {},
    )
    .into_loaded_exec()
    .expect("load override module")
    .with_ppc32_overrides(&[(callee_wrap, hook_wrap_orig), (callee_repl, hook_replace)]);

    let snap = run_quench(&loaded, caller, &InitState::default(), &RamInit::default(), MemoryMode::PageTable, false);
    assert_eq!(snap.exit, EXIT_NONE);
    assert_eq!(OVR_CALL_COUNT.load(Ordering::Relaxed), 1);
    assert_eq!(snap.r[4], 51);
    assert_eq!(snap.r[3], 0xBEEF_1234);
}

#[test]
fn runtime_exit_svc_budget_and_unwind() {
    let mut b = PpcBuilder::new(BASE);
    let svc_fn = b.addr();
    b.emit(sc());
    b.emit(blr());

    let spin_fn = b.addr();
    b.emit(d_form(14, 3, 3, 1)); // addi r3, r3, 1
    let j_back = b.emit(0);
    b.patch(j_back, i_form(j_back, spin_fn, false, false));

    let unwind_fn = b.addr();
    b.emit(d_form(15, 5, 0, 0x7FF0u16 as i16));
    b.emit(mtspr(SPR_CTR, 5));
    b.emit(bctr()); // unmapped indirect target -> EXIT_UNWIND

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![
            (svc_fn, SeedSource::Entry),
            (spin_fn, SeedSource::Entry),
            (unwind_fn, SeedSource::Entry),
        ],
    );
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .expect("load exits module");

    // EXIT_SVC
    let svc_snap = run_quench(&loaded, svc_fn, &InitState::default(), &RamInit::default(), MemoryMode::PageTable, false);
    assert_eq!(svc_snap.exit, EXIT_SVC);

    // EXIT_BUDGET
    let budget_init = InitState {
        budget: 20,
        ..InitState::default()
    };
    let budget_snap = run_quench(&loaded, spin_fn, &budget_init, &RamInit::default(), MemoryMode::PageTable, false);
    assert_eq!(budget_snap.exit, EXIT_BUDGET);
    assert!(budget_snap.r[3] > 0 && budget_snap.r[3] < 25);

    // EXIT_UNWIND
    let unw_snap = run_quench(&loaded, unwind_fn, &InitState::default(), &RamInit::default(), MemoryMode::PageTable, false);
    assert_eq!(unw_snap.exit, EXIT_UNWIND);
}

#[test]
fn reg_brx_and_fp_page_crossing_and_slow_page_pagetable() {
    // Regression: on `GuestArch::Ppc32`, `Ppc32Host::{read16,read32,write16,write32}` transfer
    // decoded big-endian numeric values, so cold slow paths must NOT swap normal BE accesses
    // and MUST swap `*brx` (`big_endian: false`) accesses.
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    // Page-crossing at r4 = HEAP + 0x1000 (`r5 = -3`, `r6 = -1`, `r7 = -5`, `r8 = 0x0FFD`, `r9 = 0x0FFF`, `r10 = 0x0FF9`).
    b.emit(x_form(31, 14, 4, 5, 534, false)); // lwbrx r14, r4, r5  (-3)
    b.emit(x_form(31, 15, 4, 6, 790, false)); // lhbrx r15, r4, r6  (-1)
    b.emit(x_form(31, 14, 4, 8, 662, false)); // stwbrx r14, r4, r8 (0x0FFD)
    b.emit(x_form(31, 15, 4, 9, 918, false)); // sthbrx r15, r4, r9 (0x0FFF)
    b.emit(d_form(50, 1, 4, -5)); // lfd f1, -5(r4)
    b.emit(d_form(48, 2, 4, -2)); // lfs f2, -2(r4)
    b.emit(d_form(54, 1, 4, 0x0FF5)); // stfd f1, 0x0FF5(r4)
    b.emit(d_form(52, 2, 4, 0x0FFE)); // stfs f2, 0x0FFE(r4)
    // Unmapped SLOW_BASE (`r2 = SLOW_BASE`, `r11 = 0`, `r12 = 4`, `r13 = 8`, `r16 = 12`).
    b.emit(x_form(31, 20, 2, 11, 534, false)); // lwbrx r20, r2, r11
    b.emit(x_form(31, 21, 2, 12, 790, false)); // lhbrx r21, r2, r12
    b.emit(x_form(31, 20, 2, 13, 662, false)); // stwbrx r20, r2, r13
    b.emit(x_form(31, 21, 2, 16, 918, false)); // sthbrx r21, r2, r16
    b.emit(d_form(50, 3, 2, 0)); // lfd f3, 0(r2)
    b.emit(d_form(48, 4, 2, 8)); // lfs f4, 8(r2)
    b.emit(d_form(54, 3, 2, 16)); // stfd f3, 16(r2)
    b.emit(d_form(52, 4, 2, 24)); // stfs f4, 24(r2)
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let mut ram = RamInit::default();
    ram.write_heap_u32_be(HEAP + 0x0FF8, 0x4009_21FB);
    ram.write_heap_u32_be(HEAP + 0x0FFC, 0x5444_2D18);
    ram.write_heap_u32_be(HEAP + 0x1000, 0x3FC0_0000);
    ram.slow[0..8].copy_from_slice(&(-123.625f64).to_be_bytes());
    ram.slow[8..12].copy_from_slice(&(6.75f32).to_be_bytes());

    let mut init = InitState {
        hid2: HID2_PSE | HID2_LSQE,
        ..InitState::default()
    };
    init.r[2] = SLOW_BASE;
    init.r[4] = HEAP + 0x1000;
    init.r[5] = (-3i32) as u32;
    init.r[6] = (-1i32) as u32;
    init.r[8] = 0x0FFD;
    init.r[9] = 0x0FFF;
    init.r[11] = 0;
    init.r[12] = 4;
    init.r[13] = 8;
    init.r[16] = 12;
    check_all_modes("reg_brx_fp_page_cross_slow", seg, entry, &init, &ram, true, true);
}

#[test]
fn reg_mtfs_ignores_readonly_fex_vx() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    b.emit(mtfsb(1, true, true)); // FEX (1<<30): ignored
    b.emit(mtfsb(2, true, true)); // VX (1<<29): ignored
    b.emit(mtfsfi(0, 0xF, true)); // FX|OX set, FEX|VX ignored
    b.emit(mtfsb(1, false, true)); // FEX clear ignored (if preset)
    b.emit(mtfsb(2, false, true)); // VX clear ignored (if preset)
    b.emit(mtfsf(0x80, 1, true)); // f1 low nibble = 0x0: clears FX|OX, preserves FEX|VX
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let ram = RamInit::default();
    let mut init = InitState {
        fpscr: 0x6000_0000, // FEX|VX initially set
        ..InitState::default()
    };
    init.fpr[1][0] = 0; // low nibble = 0
    check_all_modes("reg_mtfs_ro_fex_vx", seg, entry, &init, &ram, true, true);
}

#[test]
fn reg_rlwinm_mb_eq_sh_not_srwi() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    // Exact case943 pattern: `mb == sh && mb != 32 - sh` must NOT use the `srwi` fast path.
    b.emit(m_imm(21, 3, 6, 23, 23, 31, true)); // rlwinm. r6, r3, 23, 23, 31
    for sh in 1..=31u32 {
        b.emit(m_imm(21, 3, 7, sh, sh, 31, false)); // rlwinm r7, r3, sh, sh, 31
        b.emit(x_form(31, 10, 10, 7, 316, false)); // xor r10, r10, r7
    }
    b.emit(m_imm(21, 3, 11, 32 - 9, 9, 31, false)); // srwi r11, r3, 9
    b.emit(m_imm(21, 3, 12, 7, 0, 24, false)); // slwi r12, r3, 7
    b.emit(m_imm(21, 3, 13, 13, 24, 7, true)); // rlwinm. r13, r3, 13, 24, 7 (mb > me wrap)
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let ram = RamInit::default();
    for &src in &[0x8000_0001u32, 0xA55A_C38F, 0x1234_5678, 0xFFFF_FFFF] {
        let mut init = InitState::default();
        init.r[3] = src;
        check_all_modes(
            &format!("reg_rlwinm_mb_eq_sh_{src:#x}"),
            seg.clone(),
            entry,
            &init,
            &ram,
            true,
            true,
        );
    }
}

#[test]
fn gekko_fma_single_rounding_mario_strikers_and_soft_fma() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    b.emit(a_form(59, 4, 1, 2, 3, 29, false)); // fmadds f4, f1, f3, f2
    b.emit(a_form(59, 5, 1, 2, 3, 28, false)); // fmsubs f5, f1, f3, f2
    b.emit(a_form(59, 6, 1, 2, 3, 31, false)); // fnmadds f6, f1, f3, f2
    b.emit(a_form(59, 7, 1, 2, 3, 30, false)); // fnmsubs f7, f1, f3, f2
    b.emit(a_form(4, 8, 1, 2, 3, 29, false)); // ps_madd f8, f1, f3, f2
    b.emit(a_form(4, 9, 1, 2, 3, 28, false)); // ps_msub f9, f1, f3, f2
    b.emit(a_form(4, 10, 1, 2, 3, 31, false)); // ps_nmadd f10, f1, f3, f2
    b.emit(a_form(4, 11, 1, 2, 3, 30, false)); // ps_nmsub f11, f1, f3, f2
    b.emit(a_form(4, 12, 1, 2, 3, 14, false)); // ps_madds0 f12, f1, f3, f2
    b.emit(a_form(4, 13, 1, 2, 3, 15, false)); // ps_madds1 f13, f1, f3, f2
    b.emit(a_form(63, 14, 1, 2, 3, 29, false)); // fmadd f14, f1, f3, f2
    b.emit(a_form(63, 15, 1, 2, 3, 28, false)); // fmsub f15, f1, f3, f2
    b.emit(a_form(63, 16, 1, 2, 3, 31, false)); // fnmadd f16, f1, f3, f2
    b.emit(a_form(63, 17, 1, 2, 3, 30, false)); // fnmsub f17, f1, f3, f2
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(entry, SeedSource::Entry)]);
    let ram = RamInit::default();
    let host = HostArch::native().unwrap();

    let hw_opts = CompileOptions { target: host, threads: Some(1), ..CompileOptions::default() };
    let sw_opts = CompileOptions {
        target: host,
        threads: Some(1),
        use_x64_fma3: false,
        ..CompileOptions::default()
    };
    let hw_mod = compile_ppc32_program(1, seg.hash(), &prog, &[], hw_opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();
    let sw_mod = compile_ppc32_program(1, seg.hash(), &prog, &[], sw_opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let ms_a = f32::from_bits(0x4248_0000) as f64;
    let ms_c = f32::from_bits(0xbc88_cc38) as f64;
    let ms_b = f32::from_bits(0x1b1c_72a0) as f64;
    let half_ulp = f64::from_bits(0x3E70_0000_0000_0000);
    let tiny = f64::from_bits(0x3C00_0000_0000_0000);
    let odd = (1.0f32 + f32::EPSILON) as f64;

    let cases: &[(f64, f64, f64, u32)] = &[
        (ms_a, ms_c, ms_b, 0),
        (1.0, half_ulp + tiny, 1.0, 0),
        (odd, 1.0, half_ulp - tiny, 0),
        (-odd, 1.0, -(half_ulp - tiny), 0),
        (-1.0, 1.0, -(half_ulp + tiny), 0),
        (-123.456789, -1.5, -123.456789, 2),
        (-123.456789, -1.5, -123.456789, 3),
        (f64::NAN, 2.0, 3.0, 0),
    ];

    for (idx, &(a, c, bv, rn)) in cases.iter().enumerate() {
        let mut init = InitState {
            hid2: HID2_PSE | HID2_LSQE,
            fpscr: rn,
            ..InitState::default()
        };
        init.fpr[1] = [a.to_bits(), (-a).to_bits()];
        init.fpr[3] = [c.to_bits(), c.to_bits()];
        init.fpr[2] = [bv.to_bits(), (-bv).to_bits()];
        let hw = run_quench(&hw_mod, entry, &init, &ram, MemoryMode::PageTable, false);
        let sw = run_quench(&sw_mod, entry, &init, &ram, MemoryMode::PageTable, false);
        let rf = ref_run(&seg, entry, &init, &ram);
        if idx == 0 {
            assert_eq!((f64::from_bits(hw.fpr[4][0]) as f32).to_bits(), 0xbf55_bf17);
            assert_eq!((f64::from_bits(sw.fpr[4][0]) as f32).to_bits(), 0xbf55_bf17);
        }
        for r in 4..=17 {
            for lane in 0..2 {
                let (h, s, rv) = (hw.fpr[r][lane], sw.fpr[r][lane], rf.fpr[r][lane]);
                if f64::from_bits(rv).is_nan() {
                    assert!(f64::from_bits(h).is_nan() && f64::from_bits(s).is_nan(), "case {idx} f{r}.{lane} expected NaN");
                } else {
                    assert_eq!(h, rv, "case {idx} hw f{r}.{lane}: got {h:#018x} ref {rv:#018x}");
                    assert_eq!(s, rv, "case {idx} sw f{r}.{lane}: got {s:#018x} ref {rv:#018x}");
                }
            }
        }
    }
}

#[test]
fn gekko_single_precision_quirks_force25bit_frsp_ps_sum_ni_and_estimates() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    // Force25Bit on full-f64 frC (f2 = 1.0/3.0, f3 = 1.0/7.0)
    b.emit(a_form(59, 4, 1, 0, 2, 25, false)); // fmuls f4, f1, f2
    b.emit(a_form(59, 5, 1, 3, 2, 29, false)); // fmadds f5, f1, f2, f3
    b.emit(a_form(4, 6, 1, 0, 2, 25, false)); // ps_mul f6, f1, f2
    b.emit(a_form(4, 7, 1, 3, 2, 29, false)); // ps_madd f7, f1, f2, f3
    // frsp duplicates ps0 -> ps1 when HID2.PSE=1
    b.emit(x_form(63, 8, 0, 2, 12, false)); // frsp f8, f2
    // ps_sum0 / ps_sum1 round pass-through frC
    b.emit(a_form(4, 9, 1, 3, 2, 10, false)); // ps_sum0 f9, f1, f3, f2
    b.emit(a_form(4, 10, 1, 3, 2, 11, false)); // ps_sum1 f10, f1, f3, f2
    // NaN non-negation on fnmadds / ps_nmadd
    b.emit(a_form(59, 11, 20, 1, 2, 31, false)); // fnmadds f11, f20(NaN), f2, f1
    b.emit(a_form(4, 12, 20, 1, 2, 31, false)); // ps_nmadd f12, f20(NaN), f2, f1
    b.emit(blr());

    let mut b_est = PpcBuilder::new(BASE);
    let est_entry = b_est.addr();
    // fres small input clamp & ps_rsqrte single precision
    b_est.emit(a_form(59, 13, 0, 21, 0, 24, false)); // fres f13, f21(tiny)
    b_est.emit(a_form(4, 14, 0, 22, 0, 26, false)); // ps_rsqrte f14, f22
    b_est.emit(a_form(63, 15, 0, 22, 0, 26, false)); // frsqrte f15, f22
    // fctiw(-0.0) / fctiw(-0.25) -> upper word 0xFFF8_0001
    b_est.emit(x_form(63, 16, 0, 23, 14, false)); // fctiw f16, f23(-0.0)
    b_est.emit(x_form(63, 17, 0, 24, 14, false)); // fctiw f17, f24(-0.25)
    // FPSCR.NI = 1 FTZ on single-precision subnormal output
    b_est.emit(mtfsb(29, true, false)); // set NI (bit 2 -> 31-2 = 29)
    b_est.emit(a_form(59, 18, 25, 0, 26, 25, false)); // fmuls f18, f25, f26 -> subnormal f32 -> +-0.0
    b_est.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let est_seg = Segment::new(BASE, b_est.bytes);
    let ram = RamInit::default();
    let mut init = InitState {
        hid2: HID2_PSE | HID2_LSQE,
        ..InitState::default()
    };
    init.fpr[1] = [1.5f64.to_bits(), (-2.25f64).to_bits()];
    init.fpr[2] = [(1.0f64 / 3.0).to_bits(), (1.0f64 / 7.0).to_bits()];
    init.fpr[3] = [(1.0f64 / 7.0).to_bits(), (1.0f64 / 3.0).to_bits()];
    init.fpr[20] = [0x7FF8_0000_0000_1234, 0x7FF8_0000_0000_5678];
    init.fpr[21] = [0x37E0_0000_0000_0000, 0]; // exp < 895
    init.fpr[22] = [1e-100f64.to_bits(), 5.0f64.to_bits()];
    init.fpr[23] = [(-0.0f64).to_bits(), 0];
    init.fpr[24] = [(-0.25f64).to_bits(), 0];
    init.fpr[25] = [(-f32::MIN_POSITIVE as f64).to_bits(), 0];
    init.fpr[26] = [0.5f64.to_bits(), 0];

    let prog = Program::new(seg.clone(), vec![(entry, SeedSource::Entry)]);
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();
    let q = run_quench(&loaded, entry, &init, &ram, MemoryMode::PageTable, false);
    let rf = ref_run(&seg, entry, &init, &ram);

    let est_prog = Program::new(est_seg.clone(), vec![(est_entry, SeedSource::Entry)]);
    let est_loaded = compile_ppc32_program(1, est_seg.hash(), &est_prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();
    let q_est = run_quench(&est_loaded, est_entry, &init, &ram, MemoryMode::PageTable, false);

    for r in [4usize, 5, 6, 7, 8, 9, 10] {
        assert_eq!(q.fpr[r], rf.fpr[r], "f{r} mismatch: got={:x?} ref={:x?}", q.fpr[r], rf.fpr[r]);
    }
    // frsp duplicated ps0 -> ps1
    assert_eq!(q.fpr[8][0], q.fpr[8][1]);
    // NaN sign bit stayed 0 (not negated) on fnmadds & ps_nmadd
    assert_eq!(q.fpr[11][0] >> 63, 0);
    assert_eq!(q.fpr[12][0] >> 63, 0);
    assert_eq!(q.fpr[12][1] >> 63, 0);
    // fres small input clamps to +f32::MAX (not +Inf)
    assert_eq!(q_est.fpr[13][0], (f32::MAX as f64).to_bits());
    // ps_rsqrte is f32-rounded (overflows to +Inf for 1e-100); scalar frsqrte keeps f64 range.
    assert_eq!(q_est.fpr[14][0], f64::INFINITY.to_bits());
    assert!(f64::from_bits(q_est.fpr[15][0]).is_finite());
    // fctiw negative zeros set upper word 0xFFF8_0001
    assert_eq!(q_est.fpr[16][0], 0xFFF8_0001_0000_0000);
    assert_eq!(q_est.fpr[17][0], 0xFFF8_0001_0000_0000);
    // FPSCR.NI = 1 flushed subnormal single output to -0.0
    assert_eq!(q_est.fpr[18][0], (-0.0f64).to_bits());
}

#[test]
fn quench01_x64_fma3_flag_roundtrip() {
    let host = HostArch::native().unwrap();
    let arm_seg = Segment::new(0x0010_0000, [0xE12F_FF1Eu32.to_le_bytes()].concat());
    let arm_prog = Program::new(arm_seg.clone(), vec![(0x0010_0000, SeedSource::Entry)]);
    let opts_fma = CompileOptions { target: host, threads: Some(1), use_x64_fma3: true, ..CompileOptions::default() };
    let arm_img = compile_program(1, arm_seg.hash(), &arm_prog, &[], opts_fma, |_, _| {});
    assert_eq!(arm_img.flags & CACHE_FLAG_X64_FMA3, 0, "ARM32 must never set CACHE_FLAG_X64_FMA3");

    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    b.emit(a_form(63, 3, 1, 2, 3, 29, false));
    b.emit(blr());
    let ppc_seg = Segment::new(BASE, b.bytes);
    let ppc_prog = Program::new(ppc_seg.clone(), vec![(entry, SeedSource::Entry)]);
    let ppc_img = compile_ppc32_program(1, ppc_seg.hash(), &ppc_prog, &[], opts_fma, |_, _| {});
    #[cfg(target_arch = "x86_64")]
    assert_ne!(ppc_img.flags & CACHE_FLAG_X64_FMA3, 0);
    let mut buf = Vec::new();
    ppc_img.write_to(&mut buf).unwrap();
    let hdr = CompiledImage::read_header(Cursor::new(&buf)).unwrap();
    assert_eq!(hdr.flags, ppc_img.flags);
    let _loaded = LoadedModule::read_exec(Cursor::new(&buf)).unwrap();
}

// ---------------------------------------------------------------------------
// Supervisor MSR/Timebase, Lazy-FPU Guard, GX Gather Pipe & Switch Regression
// ---------------------------------------------------------------------------

struct SysTestState {
    interpret_calls: Vec<(u32, u32, u32)>, // (pc, opcode, msr_at_trap)
    slow_writes: Vec<(u32, u32, u8)>,      // (addr, val, width)
    gp_buf: Vec<u8>,
    gp_base: *mut u8,
    gp_cursor: *mut u8,
    gp_flushes: Vec<usize>, // buffered bytes at each flush
}

unsafe extern "C" fn sys_read8(_ctx: *mut Ppc32Context, _addr: u32) -> u8 {
    0
}
unsafe extern "C" fn sys_read16(_ctx: *mut Ppc32Context, _addr: u32) -> u16 {
    0
}
unsafe extern "C" fn sys_read32(_ctx: *mut Ppc32Context, _addr: u32) -> u32 {
    0
}
unsafe extern "C" fn sys_write8(ctx: *mut Ppc32Context, addr: u32, val: u8) {
    let st = unsafe { &mut *((*ctx).user as *mut SysTestState) };
    st.slow_writes.push((addr, val as u32, 1));
}
unsafe extern "C" fn sys_write16(ctx: *mut Ppc32Context, addr: u32, val: u16) {
    let st = unsafe { &mut *((*ctx).user as *mut SysTestState) };
    st.slow_writes.push((addr, val as u32, 2));
}
unsafe extern "C" fn sys_write32(ctx: *mut Ppc32Context, addr: u32, val: u32) {
    let st = unsafe { &mut *((*ctx).user as *mut SysTestState) };
    st.slow_writes.push((addr, val, 4));
}
unsafe extern "C" fn sys_interpret_unwind(ctx: *mut Ppc32Context, addr: u32, opcode: u32) {
    let st = unsafe { &mut *((*ctx).user as *mut SysTestState) };
    st.interpret_calls.push((addr, opcode, unsafe { (*ctx).msr }));
    unsafe {
        (*ctx).pc = addr;
        (*ctx).exit = EXIT_UNWIND;
    }
}
unsafe extern "C" fn sys_gp_flush(user: *mut c_void) {
    let st = unsafe { &mut *(user as *mut SysTestState) };
    let used = (st.gp_cursor as usize).wrapping_sub(st.gp_base as usize);
    st.gp_flushes.push(used);
    // Mimic GPFifo::FlushGatherPipe resetting cursor back to base.
    st.gp_cursor = st.gp_base;
}

static SYS_HOST: Ppc32Host = Ppc32Host {
    read8: sys_read8,
    read16: sys_read16,
    read32: sys_read32,
    write8: sys_write8,
    write16: sys_write16,
    write32: sys_write32,
    interpret: sys_interpret_unwind,
    lookup: quench::default_ppc32_lookup,
};

const fn mfmsr(rd: u32) -> u32 {
    x_form(31, rd, 0, 0, 83, false)
}
const fn mtmsr(rs: u32) -> u32 {
    x_form(31, rs, 0, 0, 146, false)
}
const fn mftb(rd: u32, tbr: u32) -> u32 {
    x_form(31, rd, tbr & 31, (tbr >> 5) & 31, 371, false)
}

#[test]
fn mfmsr_mftb_and_mtmsr_fast_path_and_trap() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    b.emit(mfmsr(4)); // r4 = initial msr
    b.emit(mftb(5, 268)); // r5 = tb_lo
    b.emit(mftb(6, 269)); // r6 = tb_hi
    b.emit(mtmsr(3)); // update MSR from r3 (inline iff only MSR.EE differs)
    b.emit(mfmsr(7)); // r7 = updated msr
    b.emit(blr());

    let bad_tbr_entry = b.addr();
    b.emit(mftb(3, 270)); // invalid TBR -> must trap via interpret
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![(entry, SeedSource::Entry), (bad_tbr_entry, SeedSource::Entry)],
    );
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let pages = vec![null_mut::<u8>(); 1 << 20];
    let run = |pc: u32, init_msr: u32, r3: u32| -> (Ppc32Context, Vec<(u32, u32, u32)>) {
        let mut st = SysTestState {
            interpret_calls: Vec::new(),
            slow_writes: Vec::new(),
            gp_buf: Vec::new(),
            gp_base: null_mut(),
            gp_cursor: null_mut(),
            gp_flushes: Vec::new(),
        };
        let mut ctx = Ppc32Context::gekko_default();
        ctx.msr = init_msr;
        ctx.tb_lo = 0xDEAD_BEEF;
        ctx.tb_hi = 0x0123_4567;
        ctx.r[3] = r3;
        ctx.lr = RETURN;
        ctx.budget = 1000;
        ctx.read_pages = pages.as_ptr();
        ctx.write_pages = pages.as_ptr();
        ctx.host = &SYS_HOST;
        ctx.user = (&mut st as *mut SysTestState).cast();
        assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, pc) });
        (ctx, st.interpret_calls)
    };

    // 1. Toggle MSR.EE|FP|ME|RI (matches Dolphin 0x2032 -> OSInitContext 0x9032) -> inline, zero traps.
    let base_msr = MSR_FP | MSR_IR | MSR_DR | MSR_RI; // 0x2032
    let safe_new = MSR_IR | MSR_DR | MSR_EE | MSR_ME | MSR_RI; // 0x9032: clears FP, sets EE & ME
    let (ctx, traps) = run(entry, base_msr, safe_new);
    assert!(traps.is_empty(), "EE/FP/ME/RI mtmsr must not trap: {traps:?}");
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[4], base_msr);
    assert_eq!(ctx.r[5], 0xDEAD_BEEF);
    assert_eq!(ctx.r[6], 0x0123_4567);
    assert_eq!(ctx.r[7], safe_new);
    assert_eq!(ctx.msr, safe_new);

    // 2. Toggle MSR.DR -> must trap with ctx.msr untouched before callback.
    let (ctx_dr, traps_dr) = run(entry, base_msr, base_msr & !MSR_DR);
    assert_eq!(ctx_dr.exit, EXIT_UNWIND);
    assert_eq!(traps_dr, vec![(entry + 12, mtmsr(3), base_msr)]);
    assert_eq!(ctx_dr.msr, base_msr);

    // 3. mtmsr with MSR.PR == 1 -> must trap even if only MSR.EE differs.
    let pr_msr = base_msr | MSR_PR;
    let (ctx_pr, traps_pr) = run(entry, pr_msr, pr_msr | MSR_EE);
    assert_eq!(ctx_pr.exit, EXIT_UNWIND);
    assert_eq!(traps_pr, vec![(entry + 12, mtmsr(3), pr_msr)]);
    assert_eq!(ctx_pr.msr, pr_msr);

    // 4. Unknown TBR -> must trap via interpret.
    let (ctx_tb, traps_tb) = run(bad_tbr_entry, base_msr, 0);
    assert_eq!(ctx_tb.exit, EXIT_UNWIND);
    assert_eq!(traps_tb, vec![(bad_tbr_entry, mftb(3, 270), base_msr)]);
}

#[test]
fn srr0_srr1_rfi_and_mtmsr_clears_fp_guard() {
    const SPR_SRR0: u32 = 26;
    const SPR_SRR1: u32 = 27;
    const fn rfi() -> u32 {
        xl_form(0, 0, 0, 50, false)
    }

    let mut b = PpcBuilder::new(BASE);
    let rfi_entry = b.addr();
    b.emit(mtspr(SPR_SRR0, 3));
    b.emit(mtspr(SPR_SRR1, 4));
    b.emit(mfspr(5, SPR_SRR0));
    b.emit(mfspr(6, SPR_SRR1));
    let rfi_pc = b.addr();
    b.emit(rfi());

    let target_fn = b.addr();
    b.emit(d_form(14, 7, 0, 42)); // addi r7, r0, 42
    b.emit(blr());

    // Function that clears MSR.FP inline then executes an FP op (must trap under check_ppc_msr_fp).
    let mtmsr_fp_entry = b.addr();
    b.emit(mtmsr(3));
    let fp_after_pc = b.addr();
    let fp_after_insn = a_form(63, 3, 1, 2, 0, 21, false); // fadd f3, f1, f2
    b.emit(fp_after_insn);
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![
            (rfi_entry, SeedSource::Entry),
            (target_fn, SeedSource::Entry),
            (mtmsr_fp_entry, SeedSource::Entry),
        ],
    );
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        check_ppc_msr_fp: true,
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let pages = vec![null_mut::<u8>(); 1 << 20];
    let run = |pc: u32, init_msr: u32, r3: u32, r4: u32| -> (Ppc32Context, Vec<(u32, u32, u32)>) {
        let mut st = SysTestState {
            interpret_calls: Vec::new(),
            slow_writes: Vec::new(),
            gp_buf: Vec::new(),
            gp_base: null_mut(),
            gp_cursor: null_mut(),
            gp_flushes: Vec::new(),
        };
        let mut ctx = Ppc32Context::gekko_default();
        ctx.msr = init_msr;
        ctx.r[3] = r3;
        ctx.r[4] = r4;
        ctx.lr = RETURN;
        ctx.budget = 1000;
        ctx.read_pages = pages.as_ptr();
        ctx.write_pages = pages.as_ptr();
        ctx.host = &SYS_HOST;
        ctx.user = (&mut st as *mut SysTestState).cast();
        assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, pc) });
        (ctx, st.interpret_calls)
    };

    // 1. Safe inline rfi: toggles EE|FP|ME|RI (0x2032 -> 0x9032), preserves upper bits outside MSR_RFI_MASK, jumps to srr0 & !3.
    let upper_kept = 0x1000_0000u32; // bit 3 outside 0x87C0_FFFF
    let start_msr = upper_kept | MSR_FP | MSR_IR | MSR_DR | MSR_RI;
    let next_srr1 = MSR_IR | MSR_DR | MSR_EE | MSR_ME | MSR_RI; // clears FP, sets EE & ME
    let (ctx, traps) = run(rfi_entry, start_msr, target_fn | 3, next_srr1);
    assert!(traps.is_empty(), "safe rfi must not trap: {traps:?}");
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[5], target_fn | 3);
    assert_eq!(ctx.r[6], next_srr1);
    assert_eq!(ctx.r[7], 42, "rfi must jump to srr0 & !3");
    assert_eq!(ctx.msr, upper_kept | next_srr1);

    // 2. rfi changing MSR.DR traps cleanly with ctx.msr untouched.
    let (ctx_dr, traps_dr) = run(rfi_entry, start_msr, target_fn, MSR_IR);
    assert_eq!(ctx_dr.exit, EXIT_UNWIND);
    assert_eq!(traps_dr, vec![(rfi_pc, rfi(), start_msr)]);
    assert_eq!(ctx_dr.msr, start_msr);

    // 3. rfi with MSR.PR == 1 traps cleanly.
    let pr_msr = start_msr | MSR_PR;
    let (ctx_pr, traps_pr) = run(rfi_entry, pr_msr, target_fn, pr_msr);
    assert_eq!(ctx_pr.exit, EXIT_UNWIND);
    assert_eq!(traps_pr, vec![(rfi_pc, rfi(), pr_msr)]);
    assert_eq!(ctx_pr.msr, pr_msr);

    // 4. rfi when MSR.POW == 1 traps cleanly (POW clear is outside MSR_SAFE_INLINE_MASK).
    let pow_msr = start_msr | MSR_POW;
    let (ctx_pow, traps_pow) = run(rfi_entry, pow_msr, target_fn, start_msr);
    assert_eq!(ctx_pow.exit, EXIT_UNWIND);
    assert_eq!(traps_pow, vec![(rfi_pc, rfi(), pow_msr)]);
    assert_eq!(ctx_pow.msr, pow_msr);

    // 5. Clearing MSR.FP inline via mtmsr resets fp_checked so following FP op traps.
    let (ctx_fp, traps_fp) = run(mtmsr_fp_entry, MSR_FP | MSR_IR | MSR_DR, MSR_IR | MSR_DR, 0);
    assert_eq!(ctx_fp.exit, EXIT_UNWIND);
    assert_eq!(ctx_fp.msr, MSR_IR | MSR_DR);
    assert_eq!(traps_fp, vec![(fp_after_pc, fp_after_insn, MSR_IR | MSR_DR)]);
}

#[test]
fn check_ppc_msr_fp_aot_cache_and_lazy() {
    let mut b = PpcBuilder::new(BASE);
    let int_fn = b.addr();
    b.emit(d_form(14, 3, 3, 7)); // addi r3, r3, 7
    b.emit(blr());

    let fp_fn = b.addr();
    let fp_insn_1 = a_form(63, 3, 1, 2, 0, 21, false); // fadd f3, f1, f2
    b.emit(d_form(14, 3, 3, 1)); // addi r3, r3, 1 (runs before FP guard)
    let fp_pc = b.addr();
    b.emit(fp_insn_1);
    b.emit(a_form(63, 4, 3, 2, 0, 21, false)); // fadd f4, f3, f2 (same block, 2nd FP op)
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![(int_fn, SeedSource::Entry), (fp_fn, SeedSource::Entry)],
    );
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        check_ppc_msr_fp: true,
        ..CompileOptions::default()
    };
    let img = compile_ppc32_program(0xCAFE_BEEF, seg.hash(), &prog, &[], opts, |_, _| {});
    assert_ne!(img.flags & CACHE_FLAG_PPC_MSR_FP, 0);

    // QUENCH01 roundtrip preserves CACHE_FLAG_PPC_MSR_FP.
    let mut raw_cache = Vec::new();
    img.write_to(&mut raw_cache).unwrap();
    let hdr = CompiledImage::read_header(Cursor::new(&raw_cache)).unwrap();
    assert_ne!(hdr.flags & CACHE_FLAG_PPC_MSR_FP, 0);
    let aot_loaded = LoadedModule::read_exec(Cursor::new(&raw_cache)).unwrap();
    assert_ne!(aot_loaded.flags() & CACHE_FLAG_PPC_MSR_FP, 0);

    // Pure-lazy module initialized with CACHE_FLAG_PPC_MSR_FP enforces MSR.FP too.
    let lazy_loaded = LoadedModule::empty_lazy_for(
        GuestArch::Ppc32,
        opts,
        LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: BASE,
            bytes: Arc::from(seg.bytes.clone()),
        }),
    )
    .unwrap();

    let pages = vec![null_mut::<u8>(); 1 << 20];
    for (name, module) in [("aot", &aot_loaded), ("lazy", &lazy_loaded)] {
        let exec = |pc: u32, msr: u32| -> (Ppc32Context, Vec<(u32, u32, u32)>) {
            let mut st = SysTestState {
                interpret_calls: Vec::new(),
                slow_writes: Vec::new(),
                gp_buf: Vec::new(),
                gp_base: null_mut(),
                gp_cursor: null_mut(),
                gp_flushes: Vec::new(),
            };
            let mut ctx = Ppc32Context::gekko_default();
            ctx.msr = msr;
            ctx.r[3] = 10;
            ctx.fpr[1] = [1.5f64, 0.0];
            ctx.fpr[2] = [2.25f64, 0.0];
            ctx.lr = RETURN;
            ctx.budget = 1000;
            ctx.read_pages = pages.as_ptr();
            ctx.write_pages = pages.as_ptr();
            ctx.host = &SYS_HOST;
            ctx.user = (&mut st as *mut SysTestState).cast();
            assert!(unsafe { module.enter_pc_ppc32(&mut ctx, pc) }, "{name}: enter failed");
            (ctx, st.interpret_calls)
        };

        // Integer-only runs natively even with MSR.FP == 0.
        let (ci, ti) = exec(int_fn, MSR_IR | MSR_DR);
        assert!(ti.is_empty(), "{name}: int_fn unexpectedly trapped: {ti:?}");
        assert_eq!(ci.exit, EXIT_NONE);
        assert_eq!(ci.r[3], 17);

        // FP function traps at the exact FP instruction PC/opcode when MSR.FP == 0.
        let (cf0, tf0) = exec(fp_fn, MSR_IR | MSR_DR);
        assert_eq!(cf0.exit, EXIT_UNWIND, "{name}: fp_fn should trap");
        assert_eq!(tf0, vec![(fp_pc, fp_insn_1, MSR_IR | MSR_DR)], "{name}");
        assert_eq!(cf0.r[3], 11, "{name}: integer op before FP guard must run");

        // FP function executes natively when MSR.FP == 1.
        let (cf1, tf1) = exec(fp_fn, MSR_FP | MSR_IR | MSR_DR);
        assert!(tf1.is_empty(), "{name}: fp_fn with MSR.FP=1 trapped: {tf1:?}");
        assert_eq!(cf1.exit, EXIT_NONE);
        assert_eq!(cf1.r[3], 11);
        assert_eq!(cf1.fpr[3][0], 3.75);
        assert_eq!(cf1.fpr[4][0], 6.0);
    }
}

#[test]
fn gx_gather_pipe_fast_path_and_fallbacks() {
    let mut b = PpcBuilder::new(BASE);
    let gp_entry = b.addr();
    // Write 1 + 2 + 4 + 4 + 8 + 8 + 8 = 35 bytes into 0xCC00_8000 (triggers 1 flush at byte 35).
    b.emit(d_form(38, 4, 3, 0)); // stb r4, 0(r3)      -> 1 byte  (0xAB)
    b.emit(d_form(44, 5, 3, 0)); // sth r5, 0(r3)      -> 2 bytes (0x1234)
    b.emit(d_form(36, 6, 3, 0)); // stw r6, 0(r3)      -> 4 bytes (0xDEADBEEF)
    b.emit(d_form(52, 1, 3, 0)); // stfs f1, 0(r3)     -> 4 bytes (1.5f32)
    b.emit(d_form(54, 2, 3, 0)); // stfd f2, 0(r3)     -> 8 bytes (2.25f64)
    // Quantized psq_st via GQR1 (non-zero type triggers PpcHelper -> mem_write* fast path).
    b.emit(psq_d(60, 3, 3, 0, 1, 0)); // psq_st f3, 0(r3), 0, 1 -> 8 bytes (2x f32)
    b.emit(d_form(36, 7, 3, 4)); // stw r7, 4(r3)      -> 4 bytes (0xCAFEBABE), total 31 bytes (no flush yet)
    b.emit(d_form(36, 8, 3, 0)); // stw r8, 0(r3)      -> 4 bytes (0x01020304), total 35 bytes -> flush!
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(gp_entry, SeedSource::Entry)]);
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let pages = vec![null_mut::<u8>(); 1 << 20];

    // 1. Active gather pipe: zero slow_writes, exact BE byte stream, 1 flush at 35 bytes.
    let mut gp_buf = vec![0u8; 64];
    let gp_base = gp_buf.as_mut_ptr();
    let mut st = SysTestState {
        interpret_calls: Vec::new(),
        slow_writes: Vec::new(),
        gp_buf,
        gp_base,
        gp_cursor: gp_base,
        gp_flushes: Vec::new(),
    };
    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = 0xCC00_8000;
    ctx.r[4] = 0x0000_00AB;
    ctx.r[5] = 0xFFFF_1234;
    ctx.r[6] = 0xDEAD_BEEF;
    ctx.r[7] = 0xCAFE_BABE;
    ctx.r[8] = 0x0102_0304;
    ctx.fpr[1] = [1.5f64, 0.0];
    ctx.fpr[2] = [2.25f64, 0.0];
    ctx.fpr[3] = [3.5f64, -4.0f64];
    // GQR1: store type = 4 (u8? no, type 6 = s16, type 0 = float). Use scale=1 with type=0 so GQR != 0 -> helper path!
    ctx.gqr[1] = 1 << 8;
    ctx.lr = RETURN;
    ctx.budget = 1000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &SYS_HOST;
    ctx.user = (&mut st as *mut SysTestState).cast();
    ctx.gather_pipe_ptr = &mut st.gp_cursor;
    ctx.gather_pipe_base = &st.gp_base;
    ctx.gather_pipe_flush = Some(sys_gp_flush);
    ctx.gather_pipe_user = (&mut st as *mut SysTestState).cast();

    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, gp_entry) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert!(st.slow_writes.is_empty(), "GP writes must bypass host.write*: {:?}", st.slow_writes);
    assert_eq!(st.gp_flushes, vec![35], "expected single flush at 35 bytes");
    assert_eq!(st.gp_cursor, st.gp_base, "flush reset cursor to base");

    let mut expected = Vec::new();
    expected.push(0xABu8);
    expected.extend_from_slice(&0x1234u16.to_be_bytes());
    expected.extend_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
    expected.extend_from_slice(&1.5f32.to_be_bytes());
    expected.extend_from_slice(&2.25f64.to_be_bytes());
    expected.extend_from_slice(&3.5f32.to_be_bytes());
    expected.extend_from_slice(&(-4.0f32).to_be_bytes());
    expected.extend_from_slice(&0xCAFE_BABEu32.to_be_bytes());
    expected.extend_from_slice(&0x0102_0304u32.to_be_bytes());
    assert_eq!(expected.len(), 35);
    assert_eq!(&st.gp_buf[..35], expected.as_slice());

    // 2. Non-gather-pipe unmapped address falls through to host.write*.
    st.gp_flushes.clear();
    ctx.r[3] = 0xCC00_0000;
    ctx.lr = RETURN;
    ctx.budget = 1000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, gp_entry) });
    assert!(st.gp_flushes.is_empty());
    assert!(!st.slow_writes.is_empty());

    // 3. Null gather_pipe_ptr falls through to host.write*.
    st.slow_writes.clear();
    ctx.r[3] = 0xCC00_8000;
    ctx.gather_pipe_ptr = null_mut();
    ctx.lr = RETURN;
    ctx.budget = 1000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, gp_entry) });
    assert!(!st.slow_writes.is_empty());

    // 4. Null *gather_pipe_base falls through to host.write*.
    st.slow_writes.clear();
    let null_base: *mut u8 = null_mut();
    ctx.gather_pipe_ptr = &mut st.gp_cursor;
    ctx.gather_pipe_base = &null_base;
    ctx.lr = RETURN;
    ctx.budget = 1000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, gp_entry) });
    assert!(!st.slow_writes.is_empty());
}

#[test]
fn discover_switch_table_stops_at_clobbered_index_reg() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    // Unrelated cmplwi r4, 0 BEFORE r4 is overwritten with r3 must NOT cap the jump table to 1 entry.
    b.emit(cmpl_imm(0, 4, 0));
    b.emit(d_form(14, 4, 3, 0)); // addi r4, r3, 0 (clobbers r4)
    b.emit(m_imm(21, 4, 5, 2, 0, 29, false)); // rlwinm r5, r4, 2, 0, 29
    let lis_idx = b.bytes.len();
    b.emit(0); // lis r6, hi(table)
    let ori_idx = b.bytes.len();
    b.emit(0); // ori r6, r6, lo(table)
    b.emit(x_form(31, 7, 6, 5, 23, false)); // lwzx r7, r6, r5
    b.emit(mtspr(SPR_CTR, 7));
    b.emit(bctr());

    let table_addr = b.addr();
    let tbl_pos = b.bytes.len();
    b.emit(0);
    b.emit(0);
    b.emit(0);

    let case0 = b.addr();
    b.emit(d_form(14, 3, 0, 10));
    b.emit(blr());
    let case1 = b.addr();
    b.emit(d_form(14, 3, 0, 20));
    b.emit(blr());
    let case2 = b.addr();
    b.emit(d_form(14, 3, 0, 30));
    b.emit(blr());

    // Patch lis/ori for table_addr (unsigned ori).
    let hi = ((table_addr >> 16) & 0xFFFF) as u16;
    let lo = (table_addr & 0xFFFF) as u16;
    b.bytes[lis_idx..lis_idx + 4].copy_from_slice(&d_form(15, 6, 0, hi as i16).to_be_bytes());
    b.bytes[ori_idx..ori_idx + 4].copy_from_slice(&d_uform(24, 6, 6, lo).to_be_bytes());
    for (i, tgt) in [case0, case1, case2].into_iter().enumerate() {
        b.bytes[tbl_pos + i * 4..tbl_pos + i * 4 + 4].copy_from_slice(&tgt.to_be_bytes());
    }

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg, vec![(entry, SeedSource::Entry)]);
    let funcs = quench::arch::ppc32::discover::analyze(&prog);
    let f = funcs.iter().find(|f| f.entry == entry).expect("entry func");
    assert!(f.labels.contains(&case0), "missing case0");
    assert!(f.labels.contains(&case1), "missing case1 (clobbered cmplwi capped switch table!)");
    assert!(f.labels.contains(&case2), "missing case2 (clobbered cmplwi capped switch table!)");
}

#[test]
fn icbi_traps_to_host_while_dcbf_and_sync_nop() {
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();
    let dcbf_insn = x_form(31, 0, 3, 4, 86, false);
    let sync_insn = x_form(31, 0, 0, 0, 598, false);
    let icbi_insn = x_form(31, 0, 3, 4, 982, false);
    b.emit(dcbf_insn);
    b.emit(sync_insn);
    b.emit(d_form(14, 3, 0, 42)); // addi r3, 0, 42 (runs only if dcbf and sync did not trap)
    let icbi_pc = b.addr();
    b.emit(icbi_insn);
    b.emit(d_form(14, 3, 0, 99)); // not reached when sys_interpret_unwind unwinds
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(entry, SeedSource::Entry)]);
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let pages = vec![null_mut::<u8>(); 1 << 20];
    let mut st = SysTestState {
        interpret_calls: Vec::new(),
        slow_writes: Vec::new(),
        gp_buf: Vec::new(),
        gp_base: null_mut(),
        gp_cursor: null_mut(),
        gp_flushes: Vec::new(),
    };
    let mut ctx = Ppc32Context::gekko_default();
    let expected_msr = ctx.msr;
    ctx.r[3] = 0x805B_0000;
    ctx.r[4] = 0x20;
    ctx.lr = RETURN;
    ctx.budget = 1000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &SYS_HOST;
    ctx.user = (&mut st as *mut SysTestState).cast();

    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, entry) });
    assert_eq!(ctx.exit, EXIT_UNWIND);
    assert_eq!(ctx.pc, icbi_pc);
    assert_eq!(
        st.interpret_calls,
        vec![(icbi_pc, icbi_insn, expected_msr)],
        "expected only icbi to trap to host.interpret (dcbf and sync stay no-ops)"
    );
    assert_eq!(ctx.r[3], 42);
}

struct StraddleState {
    slow_reads: Vec<(u32, u8)>,
    slow_writes: Vec<(u32, u32, u8)>,
}
unsafe extern "C" fn straddle_r8(ctx: *mut Ppc32Context, addr: u32) -> u8 {
    let st = unsafe { &mut *((*ctx).user as *mut StraddleState) };
    st.slow_reads.push((addr, 1));
    0x5A
}
unsafe extern "C" fn straddle_r16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
    let st = unsafe { &mut *((*ctx).user as *mut StraddleState) };
    st.slow_reads.push((addr, 2));
    0x1234
}
unsafe extern "C" fn straddle_r32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
    let st = unsafe { &mut *((*ctx).user as *mut StraddleState) };
    st.slow_reads.push((addr, 4));
    0x89AB_CDEF
}
unsafe extern "C" fn straddle_w8(ctx: *mut Ppc32Context, addr: u32, val: u8) {
    let st = unsafe { &mut *((*ctx).user as *mut StraddleState) };
    st.slow_writes.push((addr, val as u32, 1));
}
unsafe extern "C" fn straddle_w16(ctx: *mut Ppc32Context, addr: u32, val: u16) {
    let st = unsafe { &mut *((*ctx).user as *mut StraddleState) };
    st.slow_writes.push((addr, val as u32, 2));
}
unsafe extern "C" fn straddle_w32(ctx: *mut Ppc32Context, addr: u32, val: u32) {
    let st = unsafe { &mut *((*ctx).user as *mut StraddleState) };
    st.slow_writes.push((addr, val, 4));
}
static STRADDLE_HOST: Ppc32Host = Ppc32Host {
    read8: straddle_r8,
    read16: straddle_r16,
    read32: straddle_r32,
    write8: straddle_w8,
    write16: straddle_w16,
    write32: straddle_w32,
    interpret: sys_interpret_unwind,
    lookup: quench::default_ppc32_lookup,
};

#[test]
fn pagetable_slow_stubs_inline_straddling_page_group() {
    let mut b = PpcBuilder::new(BASE);
    let grp_fn = b.addr();
    // Straddles 4 KiB boundary when r3 = HEAP + 0x0FF8: each individual member fits in its page.
    b.emit(d_form(32, 4, 3, 0)); // lwz r4, 0(r3)   @ 0x0FF8 (page 0)
    b.emit(d_form(40, 5, 3, 4)); // lhz r5, 4(r3)   @ 0x0FFC (page 0)
    b.emit(d_form(34, 6, 3, 7)); // lbz r6, 7(r3)   @ 0x0FFF (page 0)
    b.emit(d_form(32, 7, 3, 8)); // lwz r7, 8(r3)   @ 0x1000 (page 1)
    b.emit(d_form(40, 8, 3, 12)); // lhz r8, 12(r3) @ 0x1004 (page 1)
    b.emit(d_form(34, 9, 3, 15)); // lbz r9, 15(r3) @ 0x1007 (page 1)
    b.emit(d_form(36, 4, 3, 16)); // stw r4, 16(r3) @ 0x1008 (page 1)
    b.emit(d_form(44, 5, 3, 2)); // sth r5, 2(r3)   @ 0x0FFA (page 0) -> overwrites half
    b.emit(d_form(38, 6, 3, 14)); // stb r6, 14(r3) @ 0x1006 (page 1)
    b.emit(d_form(36, 7, 3, 20)); // stw r7, 20(r3) @ 0x100C (page 1)
    b.emit(d_form(44, 8, 3, 24)); // sth r8, 24(r3) @ 0x1010 (page 1)
    b.emit(d_form(38, 9, 3, 6)); // stb r9, 6(r3)   @ 0x0FFE (page 0)
    b.emit(blr());

    // Single-word cross-page access & unmapped access must still invoke host callbacks.
    let miss_fn = b.addr();
    b.emit(d_form(32, 4, 3, 0)); // lwz r4, 0(r3)
    b.emit(d_form(36, 4, 3, 0)); // stw r4, 0(r3)
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![(grp_fn, SeedSource::Entry), (miss_fn, SeedSource::Entry)],
    );
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        memory_mode: MemoryMode::PageTable,
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let mut ram = vec![0u8; 0x2000];
    ram[0x0FF8..0x0FFC].copy_from_slice(&0x1122_3344u32.to_be_bytes());
    ram[0x0FFC..0x0FFE].copy_from_slice(&0x5566u16.to_be_bytes());
    ram[0x0FFF] = 0x77;
    ram[0x1000..0x1004].copy_from_slice(&0x8899_AABBu32.to_be_bytes());
    ram[0x1004..0x1006].copy_from_slice(&0xCCDDu16.to_be_bytes());
    ram[0x1007] = 0xEE;
    let mut pages = vec![null_mut::<u8>(); 1 << 20];
    pages[(HEAP >> 12) as usize] = ram.as_mut_ptr();
    pages[((HEAP + 0x1000) >> 12) as usize] = unsafe { ram.as_mut_ptr().add(0x1000) };

    let mut st = StraddleState {
        slow_reads: Vec::new(),
        slow_writes: Vec::new(),
    };
    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = HEAP + 0x0FF8;
    ctx.lr = RETURN;
    ctx.budget = 1000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &STRADDLE_HOST;
    ctx.user = (&mut st as *mut StraddleState).cast();

    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, grp_fn) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert!(st.slow_reads.is_empty(), "unexpected slow reads: {:?}", st.slow_reads);
    assert!(st.slow_writes.is_empty(), "unexpected slow writes: {:?}", st.slow_writes);
    assert_eq!(ctx.r[4], 0x1122_3344);
    assert_eq!(ctx.r[5], 0x5566);
    assert_eq!(ctx.r[6], 0x77);
    assert_eq!(ctx.r[7], 0x8899_AABB);
    assert_eq!(ctx.r[8], 0xCCDD);
    assert_eq!(ctx.r[9], 0xEE);
    assert_eq!(&ram[0x1008..0x100C], &0x1122_3344u32.to_be_bytes());
    assert_eq!(&ram[0x0FFA..0x0FFC], &0x5566u16.to_be_bytes());
    assert_eq!(ram[0x1006], 0x77);
    assert_eq!(&ram[0x100C..0x1010], &0x8899_AABBu32.to_be_bytes());
    assert_eq!(&ram[0x1010..0x1012], &0xCCDDu16.to_be_bytes());
    assert_eq!(ram[0x0FFE], 0xEE);

    // Verify single-word cross-page access still invokes host callbacks.
    ctx.r[3] = HEAP + 0x0FFE;
    ctx.lr = RETURN;
    ctx.budget = 1000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, miss_fn) });
    assert_eq!(st.slow_reads, vec![(HEAP + 0x0FFE, 4)]);
    assert_eq!(st.slow_writes, vec![(HEAP + 0x0FFE, 0x89AB_CDEF, 4)]);

    // Verify unmapped page still invokes host callbacks.
    st.slow_reads.clear();
    st.slow_writes.clear();
    ctx.r[3] = SLOW_BASE;
    ctx.lr = RETURN;
    ctx.budget = 1000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, miss_fn) });
    assert_eq!(st.slow_reads, vec![(SLOW_BASE, 4)]);
    assert_eq!(st.slow_writes, vec![(SLOW_BASE, 0x89AB_CDEF, 4)]);
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn hook_call_orig_rfi(ec: *mut Ppc32ExecContext, orig: *const u8) {
    let entry_pc = unsafe { (*ec).ctx.pc };
    let ok = unsafe { call_original_ppc32(ec, orig, entry_pc) };
    assert!(ok, "nested call_original_ppc32 with rfi should return cleanly");
    unsafe { (*ec).ctx.r[10] = (*ec).ctx.r[10].wrapping_add(1) };
}
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn hook_call_orig_rfi(ec: *mut Ppc32ExecContext, orig: *const u8) {
    let entry_pc = unsafe { (*ec).ctx.pc };
    let ok = unsafe { call_original_ppc32(ec, orig, entry_pc) };
    assert!(ok, "nested call_original_ppc32 with rfi should return cleanly");
    unsafe { (*ec).ctx.r[10] = (*ec).ctx.r[10].wrapping_add(1) };
}

#[test]
fn rfi_resets_host_stack_and_preserves_outer_enter_rsp() {
    const SPR_SRR0: u32 = 26;
    const SPR_SRR1: u32 = 27;
    const fn rfi() -> u32 {
        xl_form(0, 0, 0, 50, false)
    }

    let mut b = PpcBuilder::new(BASE);
    let inner_done = b.addr();
    b.emit(d_form(14, 9, 9, 1)); // addi r9, r9, 1
    b.emit(blr());

    // Override-wrapped helper that switches via rfi to inner_done (using nested enter_rsp).
    let inner_rfi_fn = b.addr();
    b.emit(mtspr(SPR_SRR0, 7));
    b.emit(mtspr(SPR_SRR1, 8));
    b.emit(rfi());

    // Coroutine A / B ping-pong via `bl switch_helper -> rfi` 200 times (> RECOMP_DEPTH_LIMIT = 64).
    let switch_helper = b.addr();
    b.emit(mtspr(SPR_SRR0, 5));
    b.emit(mtspr(SPR_SRR1, 8));
    b.emit(rfi());

    let coro_a = b.addr();
    b.emit(d_form(11, 0, 3, 0)); // cmpwi cr0, r3, 0
    let j_done = b.emit(0);
    b.emit(d_form(14, 3, 3, -1)); // addi r3, r3, -1
    b.emit(d_form(14, 5, 4, 0)); // mr r5, r4 (target = coro_b)
    let j_bl_a = b.emit(0);
    let coro_a_after_done = b.addr();
    // After coroutine finishes, call override-wrapped inner_rfi_fn and then do an outer rfi!
    b.emit(d_form(15, 7, 0, (inner_done >> 16) as i16));
    b.emit(d_uform(24, 7, 7, inner_done as u16));
    let j_bl_inner = b.emit(0);
    b.emit(mtspr(SPR_SRR0, 6)); // outer rfi target (outer_end)
    b.emit(mtspr(SPR_SRR1, 8));
    b.emit(rfi());

    let coro_b = b.addr();
    b.emit(d_form(14, 5, 11, 0)); // mr r5, r11 (target = coro_a)
    let j_bl_b = b.emit(0);

    let outer_end = b.addr();
    b.emit(d_form(14, 12, 0, 77)); // li r12, 77
    b.emit(blr());

    b.patch(j_done, b_form(12, 2, j_done, coro_a_after_done, false, false)); // beq coro_a_after_done
    b.patch(j_bl_a, i_form(j_bl_a, switch_helper, false, true));
    b.patch(j_bl_b, i_form(j_bl_b, switch_helper, false, true));
    b.patch(j_bl_inner, i_form(j_bl_inner, inner_rfi_fn, false, true));

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![
            (coro_a, SeedSource::Entry),
            (coro_b, SeedSource::Entry),
            (outer_end, SeedSource::Entry),
            (inner_done, SeedSource::Entry),
            (inner_rfi_fn, SeedSource::Override),
            (switch_helper, SeedSource::Entry),
        ],
    );
    let pages = vec![null_mut::<u8>(); 1 << 20];

    // Bounded-depth rfi reset with verify_return_pc = true (6,000 rfi switches > RECOMP_DEPTH_LIMIT = 2048).
    let opts_verified = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        verify_return_pc: true,
        ..CompileOptions::default()
    };
    let loaded_verified =
        compile_ppc32_program(1, seg.hash(), &prog, &[inner_rfi_fn], opts_verified, |_, _| {})
            .into_loaded_exec()
            .unwrap()
            .with_ppc32_overrides(&[(inner_rfi_fn, hook_call_orig_rfi)]);

    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = 3000; // 3,000 round-trips (6,000 rfi switches)
    ctx.r[4] = coro_b;
    ctx.r[6] = outer_end;
    ctx.r[8] = MSR_FP | MSR_IR | MSR_DR | MSR_RI;
    ctx.r[11] = coro_a;
    ctx.lr = RETURN;
    ctx.budget = 250_000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &SYS_HOST;

    assert!(unsafe { loaded_verified.enter_pc_ppc32(&mut ctx, coro_a) });
    assert!(
        matches!(ctx.exit, EXIT_NONE | EXIT_UNWIND),
        "unexpected exit {} with verify_return_pc = true",
        ctx.exit
    );
    // `bl inner_rfi_fn` overwrites LR to `j_bl_inner + 4`, so `outer_end`'s `blr` targets that PC.
    assert_eq!(ctx.pc, j_bl_inner + 4);
    assert!(ctx.depth < 256, "expected bounded depth < 256, got {}", ctx.depth);
    assert_eq!(ctx.r[3], 0);
    assert_eq!(ctx.r[9], 1);
    assert_eq!(ctx.r[10], 1);
    assert_eq!(ctx.r[12], 77);

    // Unconditional rfi reset with verify_return_pc = false.
    let opts_unverified = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        verify_return_pc: false,
        ..CompileOptions::default()
    };
    let loaded_unverified =
        compile_ppc32_program(1, seg.hash(), &prog, &[inner_rfi_fn], opts_unverified, |_, _| {})
            .into_loaded_exec()
            .unwrap()
            .with_ppc32_overrides(&[(inner_rfi_fn, hook_call_orig_rfi)]);

    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = 200; // 200 round-trips (400 rfi switches)
    ctx.r[4] = coro_b;
    ctx.r[6] = outer_end;
    ctx.r[8] = MSR_FP | MSR_IR | MSR_DR | MSR_RI;
    ctx.r[11] = coro_a;
    ctx.lr = RETURN;
    ctx.budget = 20_000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &SYS_HOST;

    assert!(unsafe { loaded_unverified.enter_pc_ppc32(&mut ctx, coro_a) });
    assert_eq!(ctx.exit, EXIT_NONE, "expected clean exit without depth overflow");
    assert_eq!(ctx.depth, 0);
    assert_eq!(ctx.r[3], 0);
    assert_eq!(ctx.r[9], 1);
    assert_eq!(ctx.r[10], 1);
    assert_eq!(ctx.r[12], 77);
}

#[test]
fn init_and_enter_exec_ppc32_reuse() {
    let mut b = PpcBuilder::new(BASE);
    let add_fn = b.addr();
    b.emit(d_form(14, 3, 3, 5)); // addi r3, r3, 5
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(add_fn, SeedSource::Entry)]);
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let pages = vec![null_mut::<u8>(); 1 << 20];
    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = 10;
    ctx.lr = RETURN;
    ctx.budget = 1000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &SYS_HOST;

    let mut ec = loaded.init_ppc32_exec(ctx);
    for expected in [15, 20, 25] {
        ec.ctx.exit = EXIT_NONE;
        ec.ctx.lr = RETURN;
        ec.ctx.budget = 1000;
        assert!(unsafe { loaded.enter_exec_ppc32(&mut ec, add_fn) });
        assert_eq!(ec.ctx.exit, EXIT_NONE);
        assert_eq!(ec.ctx.r[3], expected);
    }
    assert!(!unsafe { loaded.enter_exec_ppc32(&mut ec, BASE + 0x100) });
}

#[test]
fn yield_pcs_conditional_and_unconditional_loops() {
    let mut b = PpcBuilder::new(BASE);
    let cond_loop = b.addr();
    b.emit(d_form(14, 4, 4, 1)); // addi r4, r4, 1
    b.emit(d_form(11, 0, 3, 0)); // cmpwi cr0, r3, 0
    let j_beq = b.emit(0);
    b.emit(blr());
    b.patch(j_beq, b_form(12, 2, j_beq, cond_loop, false, false)); // beq cond_loop

    let uncond_loop = b.addr();
    b.emit(d_form(14, 5, 5, 1)); // addi r5, r5, 1
    let j_b = b.emit(0);
    b.patch(j_b, i_form(j_b, uncond_loop, false, false)); // b uncond_loop

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![(cond_loop, SeedSource::Entry), (uncond_loop, SeedSource::Entry)],
    )
    .with_yield_pcs([cond_loop, uncond_loop]);
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let pages = vec![null_mut::<u8>(); 1 << 20];
    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = 0; // keep conditional loop yielding
    ctx.lr = RETURN;
    ctx.budget = 10_000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &SYS_HOST;

    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, cond_loop) });
    assert_eq!(ctx.exit, EXIT_BUDGET);
    assert_eq!(ctx.pc, cond_loop);
    assert_eq!(ctx.r[4], 1, "conditional yield loop must run 1 iteration before yielding");

    // Once condition clears, loop exits cleanly without yielding.
    ctx.r[3] = 1;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, cond_loop) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[4], 2);

    // Unconditional idle loop yields after 1 iteration with EXIT_BUDGET.
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, uncond_loop) });
    assert_eq!(ctx.exit, EXIT_BUDGET);
    assert_eq!(ctx.pc, uncond_loop);
    assert_eq!(ctx.r[5], 1, "unconditional yield loop must run 1 iteration before yielding");
}

#[test]
fn diff_pagetable_unpinned_loads_and_self_loops() {
    // Regression test for `ir_x64::emit_load_into` (`probe_busy` must protect `direct_addr`
    // host register `h` when vacating `R10` for PageTable non-W64 loads) and
    // `ir_x64::analyze_self_loop` (`LoadFusedAlu` PageTable scratch clobbers).
    let mut b = PpcBuilder::new(BASE);
    let entry = b.addr();

    // Straight-line sequence keeping unpinned base registers r28..r31 live across
    // disp == 0 and disp != 0 PageTable loads and intermediate ALU values.
    b.emit(d_form(32, 20, 29, 0)); // lwz r20, 0(r29)
    b.emit(d_form(32, 21, 28, 0)); // lwz r21, 0(r28)
    b.emit(d_form(14, 22, 20, 17)); // addi r22, r20, 17
    b.emit(d_form(32, 23, 29, 0)); // lwz r23, 0(r29) (disp == 0 with live GuestAlias)
    b.emit(d_form(40, 24, 30, 0)); // lhz r24, 0(r30)
    b.emit(d_form(34, 25, 31, 0)); // lbz r25, 0(r31)
    b.emit(d_form(32, 26, 29, 4)); // lwz r26, 4(r29) (disp != 0)
    b.emit(d_form(32, 27, 30, 8)); // lwz r27, 8(r30) (disp != 0)
    b.emit(d_form(36, 22, 28, 12)); // stw r22, 12(r28)
    b.emit(d_form(36, 23, 28, 16)); // stw r23, 16(r28)
    b.emit(d_form(36, 26, 28, 20)); // stw r26, 20(r28)
    b.emit(d_form(36, 27, 28, 24)); // stw r27, 24(r28)

    // Self-loop mixing disp == 0 / disp != 0 loads on unpinned bases r28..r31,
    // accumulator r19, and counter r18 (exercises loop-locking + PageTable loads).
    let loop_hdr = b.addr();
    b.emit(d_form(32, 14, 29, 0)); // lwz r14, 0(r29)
    b.emit(d_form(32, 15, 30, 0)); // lwz r15, 0(r30)
    b.emit(d_form(32, 16, 31, 4)); // lwz r16, 4(r31)
    b.emit(d_form(14, 14, 14, 11)); // addi r14, r14, 11 (fusable with load)
    b.emit(d_form(14, 19, 19, 0)); // keep r19 active
    b.emit(d_form(14, 19, 19, 3)); // addi r19, r19, 3
    b.emit(d_form(14, 29, 29, 4)); // addi r29, r29, 4
    b.emit(d_form(14, 30, 30, 4)); // addi r30, r30, 4
    b.emit(d_form(14, 31, 31, 4)); // addi r31, r31, 4
    b.emit(d_form(36, 14, 28, 0)); // stw r14, 0(r28)
    b.emit(d_form(36, 15, 28, 4)); // stw r15, 4(r28)
    b.emit(d_form(36, 16, 28, 8)); // stw r16, 8(r28)
    b.emit(d_form(14, 28, 28, 12)); // addi r28, r28, 12
    b.emit(d_form(14, 18, 18, -1)); // addi r18, r18, -1
    b.emit(d_form(11, 0, 18, 0)); // cmpwi cr0, r18, 0
    let j_loop = b.emit(0);
    b.emit(blr());
    b.patch(j_loop, b_form(4, 2, j_loop, loop_hdr, false, false)); // bne loop_hdr

    let seg = Segment::new(BASE, b.bytes);
    let mut ram = RamInit::default();
    for i in 0..32u32 {
        ram.write_heap_u32_be(HEAP + i * 4, 0x1000_0000u32.wrapping_add(i.wrapping_mul(0x0101_0003)));
    }
    let mut init = InitState::default();
    init.r[18] = 6;
    init.r[19] = 5;
    init.r[28] = HEAP + 0x40;
    init.r[29] = HEAP;
    init.r[30] = HEAP + 0x10;
    init.r[31] = HEAP + 0x20;
    check_all_modes("pt_unpinned_loads_loops", seg, entry, &init, &ram, true, true);
}

unsafe extern "C" fn noop_interpret_counter(ctx: *mut Ppc32Context, addr: u32, _opcode: u32) {
    let counter = unsafe { (*ctx).user as *const AtomicU32 };
    if !counter.is_null() {
        unsafe { (*counter).fetch_add(1, Ordering::Relaxed) };
    }
    unsafe { (*ctx).pc = addr.wrapping_add(4) };
}

static NOOP_COUNT_HOST: Ppc32Host = Ppc32Host {
    read8: sys_read8,
    read16: sys_read16,
    read32: sys_read32,
    write8: sys_write8,
    write16: sys_write16,
    write32: sys_write32,
    interpret: noop_interpret_counter,
    lookup: quench::default_ppc32_lookup,
};

fn write_be_words(page: &mut [u8], off: usize, words: &[u32]) {
    for (i, &w) in words.iter().enumerate() {
        let pos = off + i * 4;
        page[pos..pos + 4].copy_from_slice(&w.to_be_bytes());
    }
}

#[test]
fn ppc32_lazy_overlay_icbi_recompiles_updated_code() {
    let mut b = PpcBuilder::new(BASE);
    let call_r12 = b.addr();
    b.emit(mfspr(20, SPR_LR));
    b.emit(mtspr(SPR_CTR, 12));
    b.emit(bctrl());
    b.emit(mtspr(SPR_LR, 20));
    b.emit(blr());

    let icbi_fn = b.addr();
    b.emit(x_form(31, 0, 0, 3, 982, false)); // icbi 0, r3 (must ignore r0!)
    b.emit(xl_form(0, 0, 0, 150, false)); // isync
    b.emit(blr());

    let icbi_base_off = b.addr();
    b.emit(x_form(31, 0, 4, 3, 982, false)); // icbi r4, r3 (tests rA != 0 and & !31)
    b.emit(xl_form(0, 0, 0, 150, false)); // isync
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![
            (call_r12, SeedSource::Entry),
            (icbi_fn, SeedSource::Entry),
            (icbi_base_off, SeedSource::Entry),
        ],
    );
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    const OVL: u32 = 0x8050_0000;
    const OVL_OTHER: u32 = 0x8052_0000;
    let mut ovl_page = vec![0u8; PAGE_SIZE];
    let mut other_page = vec![0u8; PAGE_SIZE];
    write_be_words(&mut ovl_page, 0, &[d_form(14, 3, 3, 10), blr()]);
    write_be_words(&mut other_page, 0, &[d_form(14, 3, 3, 5), blr()]);

    let mut pages = vec![null_mut::<u8>(); 1 << 20];
    pages[(OVL >> 12) as usize] = ovl_page.as_mut_ptr();
    pages[(OVL_OTHER >> 12) as usize] = other_page.as_mut_ptr();

    let interp_calls = AtomicU32::new(0);
    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = 0;
    ctx.r[12] = OVL;
    ctx.lr = RETURN;
    ctx.budget = 10_000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &NOOP_COUNT_HOST;
    ctx.user = (&interp_calls as *const AtomicU32).cast_mut().cast::<c_void>();

    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, call_r12) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 10);
    ctx.r[3] = 0;
    ctx.r[12] = OVL_OTHER;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, call_r12) });
    assert_eq!(ctx.r[3], 5);
    assert_eq!(loaded.lazy_stats().compiled_functions, 2);

    // Overwrite overlay in guest RAM and invalidate via guest `icbi 0, r3` with bogus r0.
    write_be_words(&mut ovl_page, 0, &[d_form(14, 3, 3, 99), blr()]);
    ctx.r[0] = 0x1234_0000;
    ctx.r[3] = OVL;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, icbi_fn) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(interp_calls.load(Ordering::Relaxed), 1, "host.interpret must still observe icbi");
    assert!(loaded.lazy_stats().invalidations >= 1);

    // Calling OVL through AOT must automatically compile and run v2; OVL_OTHER stays cached.
    ctx.r[3] = 0;
    ctx.r[12] = OVL;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, call_r12) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 99);
    assert_eq!(loaded.lazy_stats().compiled_functions, 3);

    // Overwrite v3 and invalidate via `icbi r4, r3` with unaligned offset inside the 32-byte line.
    write_be_words(&mut ovl_page, 0, &[d_form(14, 3, 3, 42), blr()]);
    ctx.r[4] = OVL;
    ctx.r[3] = 0x1F;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, icbi_base_off) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(interp_calls.load(Ordering::Relaxed), 2);

    ctx.r[3] = 0;
    ctx.r[12] = OVL;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, call_r12) });
    assert_eq!(ctx.r[3], 42);
    assert_eq!(loaded.lazy_stats().compiled_functions, 4);

    // Unrelated overlay must still be cached without recompiling.
    ctx.r[3] = 0;
    ctx.r[12] = OVL_OTHER;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, call_r12) });
    assert_eq!(ctx.r[3], 5);
    assert_eq!(loaded.lazy_stats().compiled_functions, 4);
}

#[test]
fn ppc32_lazy_overlay_hid0_icfi_invalidates_all() {
    const SPR_HID0: u32 = 1008;
    const OVL_A: u32 = 0x8050_0000;
    const OVL_B: u32 = 0x8060_0000;

    let mut b = PpcBuilder::new(BASE);
    let inv_all = b.addr();
    b.emit(mtspr(SPR_HID0, 3));
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(inv_all, SeedSource::Entry)]);
    let opts = CompileOptions {
        target: HostArch::native().unwrap(),
        threads: Some(1),
        ..CompileOptions::default()
    };
    let loaded = compile_ppc32_program(1, seg.hash(), &prog, &[], opts, |_, _| {})
        .into_loaded_exec()
        .unwrap();

    let mut page_a = vec![0u8; PAGE_SIZE];
    let mut page_b = vec![0u8; PAGE_SIZE];
    write_be_words(&mut page_a, 0, &[d_form(14, 3, 3, 11), blr()]);
    write_be_words(&mut page_b, 0, &[d_form(14, 3, 3, 22), blr()]);

    let mut pages = vec![null_mut::<u8>(); 1 << 20];
    pages[(OVL_A >> 12) as usize] = page_a.as_mut_ptr();
    pages[(OVL_B >> 12) as usize] = page_b.as_mut_ptr();

    let interp_calls = AtomicU32::new(0);
    let mut ctx = Ppc32Context::gekko_default();
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &NOOP_COUNT_HOST;
    ctx.user = (&interp_calls as *const AtomicU32).cast_mut().cast::<c_void>();

    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL_A) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 11);

    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL_B) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 22);
    assert_eq!(loaded.lazy_stats().compiled_functions, 2);

    // mtspr HID0 without ICFI (0x0800) must NOT invalidate lazy entries.
    ctx.r[3] = 0x8000;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, inv_all) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(loaded.lazy_stats().invalidations, 0);
    assert_eq!(interp_calls.load(Ordering::Relaxed), 1);

    // Overwrite both overlays and trigger mtspr HID0, r3 with ICFI (0x0800).
    write_be_words(&mut page_a, 0, &[d_form(14, 3, 3, 77), blr()]);
    write_be_words(&mut page_b, 0, &[d_form(14, 3, 3, 88), blr()]);
    ctx.r[3] = 0x0800;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, inv_all) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(interp_calls.load(Ordering::Relaxed), 2, "host.interpret must observe mtspr HID0");
    assert!(loaded.lazy_stats().invalidations >= 1);

    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL_A) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 77);

    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL_B) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 88);
    assert_eq!(loaded.lazy_stats().compiled_functions, 4);
}

#[test]
fn ppc32_lazy_invalidation_clears_negative_icache_and_targeted_slots() {
    const OVL: u32 = 0x8051_0000;
    const OTHER: u32 = 0x8070_0000;

    let loaded =
        LoadedModule::empty_lazy_for(GuestArch::Ppc32, CompileOptions::default(), LazyConfig::default())
            .unwrap();

    let mut ovl_page = vec![0u8; PAGE_SIZE];
    let mut other_page = vec![0u8; PAGE_SIZE];
    let mut pages = vec![null_mut::<u8>(); 1 << 20];
    pages[(OVL >> 12) as usize] = ovl_page.as_mut_ptr();
    pages[(OTHER >> 12) as usize] = other_page.as_mut_ptr();

    let mut ctx = Ppc32Context::gekko_default();
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &SYS_HOST;

    // First lookup sees zeroed word (0x0000_0000) and caches a negative icache entry.
    assert!(loaded.lookup_with_ppc32_ctx(OVL, &ctx).is_none());
    assert_eq!(loaded.lazy_stats().rejected_misses, 1);
    assert!(loaded.lookup_with_ppc32_ctx(OVL, &ctx).is_none());
    assert_eq!(loaded.lazy_stats().rejected_misses, 1, "second lookup must hit negative icache");

    // Populate valid code and invalidate that range; negative icache entry must be cleared.
    write_be_words(&mut ovl_page, 0, &[d_form(14, 3, 3, 7), blr()]);
    write_be_words(&mut other_page, 0, &[d_form(14, 3, 3, 3), blr()]);
    loaded.invalidate_code_range_live(OVL, OVL + 0x20);

    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 7);
    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OTHER) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 3);
    assert_eq!(loaded.lazy_stats().compiled_functions, 2);

    // Targeted eviction while has_negative_icache == false: overwrite OVL only, verify OTHER untouched.
    write_be_words(&mut ovl_page, 0, &[d_form(14, 3, 3, 21), blr()]);
    loaded.invalidate_code_range_live(OVL, OVL + 0x20);
    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 21);
    assert_eq!(loaded.lazy_stats().compiled_functions, 3);

    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OTHER) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 3);
    assert_eq!(loaded.lazy_stats().compiled_functions, 3, "OTHER must stay cached");
}

#[test]
fn ppc32_lazy_yield_pcs() {
    const OVL: u32 = 0x8050_0000;
    const OVL_COND: u32 = 0x8050_1000;
    let mut ovl_page = vec![0u8; PAGE_SIZE];
    let mut cond_page = vec![0u8; PAGE_SIZE];
    write_be_words(
        &mut ovl_page,
        0,
        &[
            d_form(14, 3, 3, 1),                      // 0x00: addi r3, r3, 1
            i_form(OVL + 4, OVL, false, false),       // 0x04: b OVL
        ],
    );
    write_be_words(
        &mut cond_page,
        0,
        &[
            d_form(14, 3, 3, 1),                            // 0x00: addi r3, r3, 1
            d_form(11, 0, 4, 0),                            // 0x04: cmpwi cr0, r4, 0
            b_form(12, 2, OVL_COND + 8, OVL_COND, false, false), // 0x08: beq OVL_COND
            blr(),                                          // 0x0C: blr
        ],
    );

    // Deliberately pass unsorted, duplicate, and unaligned yield PCs to test normalization.
    let cfg = LazyConfig::default().with_yield_pcs(vec![OVL_COND + 2, OVL + 1, OVL]);
    let loaded =
        LoadedModule::empty_lazy_for(GuestArch::Ppc32, CompileOptions::default(), cfg).unwrap();

    let mut pages = vec![null_mut::<u8>(); 1 << 20];
    pages[(OVL >> 12) as usize] = ovl_page.as_mut_ptr();
    pages[(OVL_COND >> 12) as usize] = cond_page.as_mut_ptr();

    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = 0;
    ctx.lr = RETURN;
    ctx.budget = 10_000;
    ctx.read_pages = pages.as_ptr();
    ctx.write_pages = pages.as_ptr();
    ctx.host = &SYS_HOST;

    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL) });
    assert_eq!(ctx.exit, EXIT_BUDGET);
    assert_eq!(ctx.pc, OVL);
    assert_eq!(ctx.r[3], 1);

    ctx.r[3] = 0;
    ctx.r[4] = 0;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL_COND) });
    assert_eq!(ctx.exit, EXIT_BUDGET);
    assert_eq!(ctx.pc, OVL_COND);
    assert_eq!(ctx.r[3], 1);

    ctx.r[4] = 1;
    ctx.lr = RETURN;
    ctx.exit = EXIT_NONE;
    ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL_COND) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 2);
}

#[cfg(target_pointer_width = "64")]
static FAULT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_pointer_width = "64")]
#[test]
fn ppc32_fault_fastmem_aliased_ram_mmio_gather_pipe_and_cache() {
    use quench::{CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM_FAULT};
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const CACHED: u32 = 0x8000_0000;
    const UNCACHED: u32 = 0xC000_0000;
    const MMIO: u32 = 0xCC00_4000;
    const GP: u32 = 0xCC00_8000;

    let mut code = Vec::new();
    let emit = |buf: &mut Vec<u8>, insn: u32| buf.extend_from_slice(&insn.to_be_bytes());
    // r3 = CACHED, r4 = UNCACHED, r5 = MMIO, r6 = GP, r7 = straddle_addr (cached_end - 2)
    // 1. Write via cached alias, read back via uncached alias (zero faults).
    emit(&mut code, d_form(36, 8, 3, 0x100)); // stw r8, 0x100(r3)
    emit(&mut code, d_form(32, 9, 4, 0x100)); // lwz r9, 0x100(r4)
    // 2. BE scalar MMIO loads/stores + signed halfword + byte-reversed LE loads/stores.
    emit(&mut code, d_form(34, 10, 5, 0));    // lbz r10, 0(r5)
    emit(&mut code, d_form(40, 11, 5, 2));    // lhz r11, 2(r5)
    emit(&mut code, d_form(42, 12, 5, 4));    // lha r12, 4(r5)
    emit(&mut code, d_form(32, 13, 5, 8));    // lwz r13, 8(r5)
    emit(&mut code, d_form(38, 10, 5, 0x20)); // stb r10, 0x20(r5)
    emit(&mut code, d_form(44, 11, 5, 0x22)); // sth r11, 0x22(r5)
    emit(&mut code, d_form(36, 13, 5, 0x24)); // stw r13, 0x24(r5)
    emit(&mut code, d_form(14, 14, 0, 0x08)); // li r14, 8
    emit(&mut code, d_form(14, 15, 0, 0x02)); // li r15, 2
    emit(&mut code, x_form(31, 16, 5, 14, 534, false)); // lwbrx r16, r5, r14
    emit(&mut code, x_form(31, 17, 5, 15, 790, false)); // lhbrx r17, r5, r15
    emit(&mut code, d_form(14, 18, 0, 0x28)); // li r18, 0x28
    emit(&mut code, d_form(14, 19, 0, 0x2C)); // li r19, 0x2C
    emit(&mut code, x_form(31, 16, 5, 18, 662, false)); // stwbrx r16, r5, r18
    emit(&mut code, x_form(31, 17, 5, 19, 918, false)); // sthbrx r17, r5, r19
    // 3. FP f32/f64 MMIO loads & stores.
    emit(&mut code, d_form(48, 1, 5, 0x10));  // lfs f1, 0x10(r5)
    emit(&mut code, d_form(52, 1, 5, 0x30));  // stfs f1, 0x30(r5)
    emit(&mut code, d_form(50, 2, 5, 0x18));  // lfd f2, 0x18(r5)
    emit(&mut code, d_form(54, 2, 5, 0x38));  // stfd f2, 0x38(r5)
    // 4. Page-straddling BE lwz starting at CACHED + len - 2.
    emit(&mut code, d_form(32, 20, 7, 0));    // lwz r20, 0(r7)
    // 5. GX gather-pipe writes (9 * 4B = 36B -> 1 automatic flush at 32B + 4B buffered).
    for i in 0..9u32 {
        emit(&mut code, d_form(14, 21, 0, (0x1100 + i) as i16));
        emit(&mut code, d_form(36, 21, 6, 0)); // stw r21, 0(r6)
    }
    emit(&mut code, blr());

    let seg = Segment::new(BASE, code);
    let prog = Program::new(seg.clone(), vec![(BASE, SeedSource::Entry)]);
    let opts = CompileOptions::fault_fastmem();
    let image = compile_ppc32_program(0x55AA_1234, seg.hash(), &prog, &[], opts, |_, _| {});
    assert_eq!(
        image.flags & !CACHE_FLAG_X64_FMA3,
        CACHE_FLAG_FASTMEM | CACHE_FLAG_FASTMEM_FAULT
    );
    assert!(!image.fault_entries.is_empty());

    let mut qnc = Vec::new();
    image.write_to(&mut qnc).unwrap();
    let loaded = LoadedModule::read_exec(Cursor::new(&qnc)).unwrap();

    struct GpHost {
        mmio: [u8; 0x80],
        gp_buf: [u8; 64],
        gp_ptr: *mut u8,
        gp_base: *mut u8,
        flushed: Vec<u8>,
        straddle_addr: Option<u32>,
        reads: u32,
        writes: u32,
    }
    unsafe extern "C" fn g_r8(ctx: *mut Ppc32Context, addr: u32) -> u8 {
        let h = unsafe { &mut *((*ctx).user as *mut GpHost) };
        h.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) < h.mmio.len())
            .map_or(0, |o| h.mmio[o as usize])
    }
    unsafe extern "C" fn g_r16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
        let h = unsafe { &mut *((*ctx).user as *mut GpHost) };
        h.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 2 <= h.mmio.len())
            .map_or(0, |o| u16::from_be_bytes([h.mmio[o as usize], h.mmio[o as usize + 1]]))
    }
    unsafe extern "C" fn g_r32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
        let h = unsafe { &mut *((*ctx).user as *mut GpHost) };
        h.reads += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 4 <= h.mmio.len()) {
            let s = o as usize;
            return u32::from_be_bytes([h.mmio[s], h.mmio[s + 1], h.mmio[s + 2], h.mmio[s + 3]]);
        }
        if let Some(straddle) = h.straddle_addr {
            if addr == straddle {
                return u32::from_be_bytes([0xAB, 0xCD, 0x00, 0x00]);
            }
        }
        0
    }
    unsafe extern "C" fn g_w8(ctx: *mut Ppc32Context, addr: u32, v: u8) {
        let h = unsafe { &mut *((*ctx).user as *mut GpHost) };
        h.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) < h.mmio.len()) {
            h.mmio[o as usize] = v;
        }
    }
    unsafe extern "C" fn g_w16(ctx: *mut Ppc32Context, addr: u32, v: u16) {
        let h = unsafe { &mut *((*ctx).user as *mut GpHost) };
        h.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 2 <= h.mmio.len()) {
            h.mmio[o as usize..o as usize + 2].copy_from_slice(&v.to_be_bytes());
        }
    }
    unsafe extern "C" fn g_w32(ctx: *mut Ppc32Context, addr: u32, v: u32) {
        let h = unsafe { &mut *((*ctx).user as *mut GpHost) };
        h.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 4 <= h.mmio.len()) {
            h.mmio[o as usize..o as usize + 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    unsafe extern "C" fn g_flush(user: *mut c_void) {
        let h = unsafe { &mut *(user as *mut GpHost) };
        let used = unsafe { h.gp_ptr.offset_from(h.gp_base) as usize };
        h.flushed.extend_from_slice(&h.gp_buf[..used]);
        h.gp_ptr = h.gp_base;
    }
    static GP_HOST: Ppc32Host = Ppc32Host {
        read8: g_r8,
        read16: g_r16,
        read32: g_r32,
        write8: g_w8,
        write16: g_w16,
        write32: g_w32,
        interpret: cb_interpret,
        lookup: cb_lookup,
    };

    let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
    let mem_len = arena.alias_granularity();
    arena
        .map_ram_aliased(&[CACHED, UNCACHED], mem_len)
        .expect("map aliased MEM1");
    arena
        .write_slice(CACHED + mem_len as u32 - 2, &[0xAB, 0xCD])
        .unwrap();

    let mut host = Box::new(GpHost {
        mmio: [0u8; 0x80],
        gp_buf: [0u8; 64],
        gp_ptr: null_mut(),
        gp_base: null_mut(),
        flushed: Vec::new(),
        straddle_addr: Some(CACHED + mem_len as u32 - 2),
        reads: 0,
        writes: 0,
    });
    host.gp_base = host.gp_buf.as_mut_ptr();
    host.gp_ptr = host.gp_base;
    host.mmio[0] = 0xFE;
    host.mmio[2..4].copy_from_slice(&0x1234u16.to_be_bytes());
    host.mmio[4..6].copy_from_slice(&(-42i16).to_be_bytes());
    host.mmio[8..12].copy_from_slice(&0x89AB_CDEFu32.to_be_bytes());
    host.mmio[0x10..0x14].copy_from_slice(&2.5f32.to_bits().to_be_bytes());
    host.mmio[0x18..0x20].copy_from_slice(&(-9.75f64).to_bits().to_be_bytes());

    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[3] = CACHED;
    ctx.r[4] = UNCACHED;
    ctx.r[5] = MMIO;
    ctx.r[6] = GP;
    ctx.r[7] = CACHED + mem_len as u32 - 2;
    ctx.r[8] = 0xDEAD_BEEF;
    ctx.lr = RETURN;
    ctx.budget = 100_000;
    ctx.read_pages = arena.base_ptr() as *const *mut u8;
    ctx.write_pages = arena.base_ptr() as *const *mut u8;
    ctx.gather_pipe_ptr = &mut host.gp_ptr;
    ctx.gather_pipe_base = &mut host.gp_base;
    ctx.gather_pipe_flush = Some(g_flush);
    ctx.gather_pipe_user = (&mut *host as *mut GpHost).cast::<c_void>();
    ctx.host = &GP_HOST;
    ctx.user = (&mut *host as *mut GpHost).cast::<c_void>();

    let rx = loaded.lookup_with_ppc32_ctx(BASE, &ctx).unwrap();
    unsafe { loaded.enter_ppc32(&mut ctx, rx) };

    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[9], 0xDEAD_BEEF, "alias write-through failed");
    assert_eq!(ctx.r[10], 0xFE);
    assert_eq!(ctx.r[11], 0x1234);
    assert_eq!(ctx.r[12], (-42i32) as u32);
    assert_eq!(ctx.r[13], 0x89AB_CDEF);
    assert_eq!(ctx.r[16], 0xEFCD_AB89, "lwbrx endian mismatch");
    assert_eq!(ctx.r[17], 0x3412, "lhbrx endian mismatch");
    assert_eq!(ctx.r[20], 0xABCD_0000, "straddling BE lwz mismatch");
    assert_eq!(ctx.fpr[1][0].to_bits(), (2.5f32 as f64).to_bits());
    assert_eq!(ctx.fpr[2][0].to_bits(), (-9.75f64).to_bits());
    assert_eq!(host.mmio[0x20], 0xFE);
    assert_eq!(&host.mmio[0x22..0x24], &0x1234u16.to_be_bytes());
    assert_eq!(&host.mmio[0x24..0x28], &0x89AB_CDEFu32.to_be_bytes());
    assert_eq!(&host.mmio[0x28..0x2C], &0x89AB_CDEFu32.to_be_bytes(), "stwbrx mismatch");
    assert_eq!(&host.mmio[0x2C..0x2E], &0x1234u16.to_be_bytes(), "sthbrx mismatch");
    assert_eq!(&host.mmio[0x30..0x34], &2.5f32.to_bits().to_be_bytes());
    assert_eq!(&host.mmio[0x38..0x40], &(-9.75f64).to_bits().to_be_bytes());
    // Gather pipe: 8 words flushed automatically at 32B, 9th word still buffered.
    assert_eq!(host.flushed.len(), 32, "expected 32-byte gather-pipe flush");
    for i in 0..8u32 {
        let w = u32::from_be_bytes(host.flushed[i as usize * 4..(i as usize + 1) * 4].try_into().unwrap());
        assert_eq!(w, 0x1100 + i);
    }
    let buffered = unsafe { host.gp_ptr.offset_from(host.gp_base) as usize };
    assert_eq!(buffered, 4);
    assert_eq!(
        u32::from_be_bytes(host.gp_buf[0..4].try_into().unwrap()),
        0x1108
    );
    assert!(host.reads >= 9);
    assert!(host.writes >= 7);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn ppc32_lazy_fault_fastmem() {
    use std::sync::Mutex;
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const OVL: u32 = 0x8050_0000;
    const MMIO: u32 = 0xCC00_4000;
    let mut ovl = vec![0u8; PAGE_SIZE];
    write_be_words(
        &mut ovl,
        0,
        &[
            d_form(32, 3, 4, 0),  // lwz r3, 0(r4)
            d_form(14, 3, 3, 5),  // addi r3, r3, 5
            d_form(36, 3, 4, 4),  // stw r3, 4(r4)
            blr(),
        ],
    );
    let mut arena = FastmemArena::new_4gb().unwrap();
    arena.map_ram(OVL, PAGE_SIZE).unwrap();
    arena.write_slice(OVL, &ovl).unwrap();
    let shared = Arc::new(Mutex::new(arena));
    let reader_a = Arc::clone(&shared);
    let cfg = LazyConfig::default().with_reader(CodeReader::Custom(Box::new(move |addr, out| {
        reader_a.lock().unwrap().read_mapped_prefix(addr, out)
    })));
    let loaded = LoadedModule::empty_lazy_for(GuestArch::Ppc32, CompileOptions::fault_fastmem(), cfg)
        .expect("empty_lazy_for ppc32 fault_fastmem");

    struct Mmio([u8; 16]);
    unsafe extern "C" fn r32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
        let m = unsafe { &*((*ctx).user as *const Mmio) };
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 4 <= m.0.len())
            .map_or(0, |o| u32::from_be_bytes(m.0[o as usize..o as usize + 4].try_into().unwrap()))
    }
    unsafe extern "C" fn w32(ctx: *mut Ppc32Context, addr: u32, v: u32) {
        let m = unsafe { &mut *((*ctx).user as *mut Mmio) };
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 4 <= m.0.len()) {
            m.0[o as usize..o as usize + 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    static H: Ppc32Host = Ppc32Host {
        read8: cb_read8,
        read16: cb_read16,
        read32: r32,
        write8: cb_write8,
        write16: cb_write16,
        write32: w32,
        interpret: cb_interpret,
        lookup: cb_lookup,
    };

    let mut mmio = Mmio([0u8; 16]);
    mmio.0[0..4].copy_from_slice(&0x1000u32.to_be_bytes());
    let mut ctx = Ppc32Context::gekko_default();
    {
        let a = shared.lock().unwrap();
        ctx.read_pages = a.base_ptr() as *const *mut u8;
        ctx.write_pages = a.base_ptr() as *const *mut u8;
    }
    ctx.r[4] = MMIO;
    ctx.lr = RETURN;
    ctx.budget = 10_000;
    ctx.host = &H;
    ctx.user = (&mut mmio as *mut Mmio).cast::<c_void>();
    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, OVL) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.r[3], 0x1005);
    assert_eq!(u32::from_be_bytes(mmio.0[4..8].try_into().unwrap()), 0x1005);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn ppc32_fault_fastmem_helpers_psq_and_dcbz() {
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Regression test: PPC32 runtime helpers (`psq_l`, `psq_st`, `dcbz`) must never
    // dereference the flat FastmemArena base directly under FaultFastmem; they must
    // route through `(*ctx.host).read*/write*` so unmapped MMIO addresses cannot SIGSEGV.
    const MMIO: u32 = 0xCC00_5000;
    let mut b = PpcBuilder::new(BASE);
    // psq_l f1, 0(r4), 0, 0   (reads 2x f32 from MMIO+0..8)
    b.emit(psq_d(56, 1, 4, 0, 0, 0));
    // psq_st f1, 8(r4), 0, 0  (writes 2x f32 to MMIO+8..16)
    b.emit(psq_d(60, 1, 4, 0, 0, 8));
    // psq_l f2, 16(r4), 0, 1  (GQR1: u8 load)
    b.emit(psq_d(56, 2, 4, 0, 1, 16));
    // psq_st f2, 20(r4), 0, 1 (GQR1: u8 store)
    b.emit(psq_d(60, 2, 4, 0, 1, 20));
    // dcbz r4, r5 (r5 = 32 -> zeroes MMIO+32..64)
    b.emit(x_form(31, 0, 4, 5, 1014, false));
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(BASE, SeedSource::Entry)]);
    let mut image = compile_ppc32_program(0x55AA_5678, seg.hash(), &prog, &[], CompileOptions::fault_fastmem(), |_, _| {});
    // Verify CompiledImage::write_to rejects self-looping fault entries.
    let saved_faults = std::mem::replace(&mut image.fault_entries, vec![(0, 0)]);
    assert!(image.write_to(Vec::new()).is_err());
    image.fault_entries = saved_faults;

    let loaded = image.into_loaded_exec().expect("into_loaded_exec");

    struct Mmio {
        mem: [u8; 64],
        reads: usize,
        writes: usize,
    }
    unsafe extern "C" fn r8(ctx: *mut Ppc32Context, addr: u32) -> u8 {
        let m = unsafe { &mut *((*ctx).user as *mut Mmio) };
        m.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) < m.mem.len())
            .map_or(0, |o| m.mem[o as usize])
    }
    unsafe extern "C" fn r16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
        let m = unsafe { &mut *((*ctx).user as *mut Mmio) };
        m.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 2 <= m.mem.len())
            .map_or(0, |o| u16::from_be_bytes(m.mem[o as usize..o as usize + 2].try_into().unwrap()))
    }
    unsafe extern "C" fn r32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
        let m = unsafe { &mut *((*ctx).user as *mut Mmio) };
        m.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 4 <= m.mem.len())
            .map_or(0, |o| u32::from_be_bytes(m.mem[o as usize..o as usize + 4].try_into().unwrap()))
    }
    unsafe extern "C" fn w8(ctx: *mut Ppc32Context, addr: u32, v: u8) {
        let m = unsafe { &mut *((*ctx).user as *mut Mmio) };
        m.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) < m.mem.len()) {
            m.mem[o as usize] = v;
        }
    }
    unsafe extern "C" fn w16(ctx: *mut Ppc32Context, addr: u32, v: u16) {
        let m = unsafe { &mut *((*ctx).user as *mut Mmio) };
        m.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 2 <= m.mem.len()) {
            m.mem[o as usize..o as usize + 2].copy_from_slice(&v.to_be_bytes());
        }
    }
    unsafe extern "C" fn w32(ctx: *mut Ppc32Context, addr: u32, v: u32) {
        let m = unsafe { &mut *((*ctx).user as *mut Mmio) };
        m.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 4 <= m.mem.len()) {
            m.mem[o as usize..o as usize + 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    static H: Ppc32Host = Ppc32Host {
        read8: r8,
        read16: r16,
        read32: r32,
        write8: w8,
        write16: w16,
        write32: w32,
        interpret: cb_interpret,
        lookup: cb_lookup,
    };

    let arena = FastmemArena::new_4gb().unwrap();
    let mut mmio = Mmio {
        mem: [0xFFu8; 64],
        reads: 0,
        writes: 0,
    };
    mmio.mem[0..4].copy_from_slice(&1.5f32.to_bits().to_be_bytes());
    mmio.mem[4..8].copy_from_slice(&(-3.25f32).to_bits().to_be_bytes());
    mmio.mem[16] = 17;
    mmio.mem[17] = 42;

    let mut ctx = Ppc32Context::gekko_default();
    ctx.gqr[0] = 0; // f32, scale 0
    ctx.gqr[1] = 4 << 16 | 4; // u8 load & store, scale 0
    ctx.r[4] = MMIO;
    ctx.r[5] = 32;
    ctx.lr = RETURN;
    ctx.budget = 10_000;
    ctx.read_pages = arena.base_ptr() as *const *mut u8;
    ctx.write_pages = arena.base_ptr() as *const *mut u8;
    ctx.host = &H;
    ctx.user = (&mut mmio as *mut Mmio).cast::<c_void>();

    assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, BASE) });
    assert_eq!(ctx.exit, EXIT_NONE);
    assert_eq!(ctx.fpr[1][0].to_bits(), (1.5f64).to_bits());
    assert_eq!(ctx.fpr[1][1].to_bits(), (-3.25f64).to_bits());
    assert_eq!(&mmio.mem[8..12], &1.5f32.to_bits().to_be_bytes());
    assert_eq!(&mmio.mem[12..16], &(-3.25f32).to_bits().to_be_bytes());
    assert_eq!(ctx.fpr[2][0], 17.0);
    assert_eq!(ctx.fpr[2][1], 42.0);
    assert_eq!(mmio.mem[20], 17);
    assert_eq!(mmio.mem[21], 42);
    assert_eq!(&mmio.mem[32..64], &[0u8; 32], "dcbz must zero MMIO line via host callbacks");
    assert!(mmio.reads >= 4);
    assert!(mmio.writes >= 12);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn ppc32_fault_fastmem_backpatch_mmio_and_gather_pipe() {
    use quench::fault_stats;
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const MMIO: u32 = 0xCC00_1000;
    const GP: u32 = 0xCC00_8000;
    let mut b = PpcBuilder::new(BASE);
    // r3 = iters, r4 = MMIO, r5 = GP, r6 = acc
    b.emit(d_form(14, 6, 0, 0)); // li r6, 0
    b.emit(mtspr(SPR_CTR, 3)); // mtctr r3
    let top = b.addr();
    b.emit(d_form(40, 7, 4, 0x0E)); // lhz r7, 0x0E(r4)
    b.emit(x_form(31, 6, 6, 7, 266, false)); // add r6, r6, r7
    b.emit(d_form(36, 6, 4, 0x10)); // stw r6, 0x10(r4)
    b.emit(d_form(48, 1, 4, 0x14)); // lfs f1, 0x14(r4)
    b.emit(d_form(52, 1, 4, 0x18)); // stfs f1, 0x18(r4)
    b.emit(d_form(36, 7, 5, 0)); // stw r7, 0(r5) -> gather pipe
    let j_bdnz = b.emit(0);
    b.patch(j_bdnz, b_form(16, 0, j_bdnz, top, false, false)); // bdnz top
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(BASE, SeedSource::Entry)]);
    let image = compile_ppc32_program(
        0x55AA_9999,
        seg.hash(),
        &prog,
        &[],
        CompileOptions::fault_fastmem(),
        |_, _| {},
    );
    let loaded = image.into_loaded_exec().expect("into_loaded_exec");

    struct State {
        mmio: [u8; 0x40],
        gp_buf: [u8; 64],
        gp_ptr: *mut u8,
        gp_base: *mut u8,
        gp_words: u32,
        reads: usize,
        writes: usize,
    }
    unsafe extern "C" fn r16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 2 <= s.mmio.len())
            .map_or(0, |o| u16::from_be_bytes([s.mmio[o as usize], s.mmio[o as usize + 1]]))
    }
    unsafe extern "C" fn r32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 4 <= s.mmio.len())
            .map_or(0, |o| u32::from_be_bytes(s.mmio[o as usize..o as usize + 4].try_into().unwrap()))
    }
    unsafe extern "C" fn w32(ctx: *mut Ppc32Context, addr: u32, v: u32) {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 4 <= s.mmio.len()) {
            s.mmio[o as usize..o as usize + 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    unsafe extern "C" fn flush_gp(user: *mut c_void) {
        let s = unsafe { &mut *(user as *mut State) };
        let used = unsafe { s.gp_ptr.offset_from(s.gp_base) as usize };
        s.gp_words += (used / 4) as u32;
        s.gp_ptr = s.gp_base;
    }
    static H: Ppc32Host = Ppc32Host {
        read8: cb_read8,
        read16: r16,
        read32: r32,
        write8: cb_write8,
        write16: cb_write16,
        write32: w32,
        interpret: cb_interpret,
        lookup: cb_lookup,
    };

    let run = |module: &LoadedModule, iters: u32| {
        let arena = FastmemArena::new_4gb().unwrap();
        let mut st = Box::new(State {
            mmio: [0u8; 0x40],
            gp_buf: [0u8; 64],
            gp_ptr: null_mut(),
            gp_base: null_mut(),
            gp_words: 0,
            reads: 0,
            writes: 0,
        });
        st.gp_base = st.gp_buf.as_mut_ptr();
        st.gp_ptr = st.gp_base;
        st.mmio[0x0E..0x10].copy_from_slice(&5u16.to_be_bytes());
        st.mmio[0x14..0x18].copy_from_slice(&2.25f32.to_bits().to_be_bytes());

        let mut ctx = Ppc32Context::gekko_default();
        ctx.r[3] = iters;
        ctx.r[4] = MMIO;
        ctx.r[5] = GP;
        ctx.lr = RETURN;
        ctx.budget = 1_000_000;
        ctx.read_pages = arena.base_ptr() as *const *mut u8;
        ctx.write_pages = arena.base_ptr() as *const *mut u8;
        ctx.gather_pipe_ptr = &mut st.gp_ptr;
        ctx.gather_pipe_base = &mut st.gp_base;
        ctx.gather_pipe_flush = Some(flush_gp);
        ctx.gather_pipe_user = (&mut *st as *mut State).cast::<c_void>();
        ctx.host = &H;
        ctx.user = (&mut *st as *mut State).cast::<c_void>();
        assert!(unsafe { module.enter_pc_ppc32(&mut ctx, BASE) });
        assert_eq!(ctx.exit, EXIT_NONE);
        assert_eq!(ctx.r[6], iters * 5);
        assert_eq!(u32::from_be_bytes(st.mmio[0x10..0x14].try_into().unwrap()), iters * 5);
        assert_eq!(
            u32::from_be_bytes(st.mmio[0x18..0x1C].try_into().unwrap()),
            2.25f32.to_bits()
        );
        let tail_words = unsafe { st.gp_ptr.offset_from(st.gp_base) as usize } / 4;
        assert_eq!(st.gp_words + tail_words as u32, iters);
        assert_eq!(st.reads, iters as usize * 2);
        assert_eq!(st.writes, iters as usize * 2);
    };

    let before = fault_stats();
    run(&loaded, 100);
    let mid = fault_stats();
    assert!(mid.handled_faults > before.handled_faults);
    assert!(mid.backpatched_sites > before.backpatched_sites);

    run(&loaded, 1_000);
    let after = fault_stats();
    let delta = after.handled_faults - mid.handled_faults;
    assert_eq!(
        delta, 0,
        "expected 0 additional signals across 5,000 backpatched PPC32 MMIO/GP accesses, got {delta}"
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn ppc32_fault_fastmem_mixed_ram_and_mmio_ranges() {
    use quench::fault_stats;
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const RAM_BASE: u32 = 0x8001_0000;
    const RAM_SIZE: usize = 0x1_0000;
    const MMIO: u32 = 0xCC00_1000;

    // Function: reads byte/half/word from [r3] and writes them to [r4].
    // r5 = iterations; loops over the exact same load/store sites.
    let mut b = PpcBuilder::new(BASE);
    b.emit(mtspr(SPR_CTR, 5)); // mtctr r5
    let top = b.addr();
    b.emit(d_form(34, 6, 3, 0)); // lbz r6, 0(r3)
    b.emit(d_form(40, 7, 3, 0)); // lhz r7, 0(r3)
    b.emit(d_form(32, 8, 3, 0)); // lwz r8, 0(r3)
    b.emit(d_form(38, 6, 4, 0)); // stb r6, 0(r4)
    b.emit(d_form(44, 7, 4, 0)); // sth r7, 0(r4)
    b.emit(d_form(36, 8, 4, 0)); // stw r8, 0(r4)
    let j_bdnz = b.emit(0);
    b.patch(j_bdnz, b_form(16, 0, j_bdnz, top, false, false));
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(seg.clone(), vec![(BASE, SeedSource::Entry)]);
    let image = compile_ppc32_program(
        0x55AA_A101,
        seg.hash(),
        &prog,
        &[],
        CompileOptions::fault_fastmem(),
        |_, _| {},
    );
    let mut loaded = image.into_loaded_exec().expect("into_loaded_exec");
    let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
    arena.map_ram(RAM_BASE, RAM_SIZE).expect("map_ram");
    loaded.set_fastmem_ram_ranges(&arena.ram_ranges());

    struct State {
        mmio: [u8; 16],
        reads: usize,
        writes: usize,
    }
    unsafe extern "C" fn r8(ctx: *mut Ppc32Context, addr: u32) -> u8 {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) < s.mmio.len())
            .map_or(0xAB, |o| s.mmio[o as usize])
    }
    unsafe extern "C" fn r16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 2 <= s.mmio.len())
            .map_or(0xBEEF, |o| u16::from_be_bytes([s.mmio[o as usize], s.mmio[o as usize + 1]]))
    }
    unsafe extern "C" fn r32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.reads += 1;
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 4 <= s.mmio.len())
            .map_or(0xDEAD_BEEF, |o| {
                u32::from_be_bytes(s.mmio[o as usize..o as usize + 4].try_into().unwrap())
            })
    }
    unsafe extern "C" fn w8(ctx: *mut Ppc32Context, addr: u32, v: u8) {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) < s.mmio.len()) {
            s.mmio[o as usize] = v;
        }
    }
    unsafe extern "C" fn w16(ctx: *mut Ppc32Context, addr: u32, v: u16) {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 2 <= s.mmio.len()) {
            s.mmio[o as usize..o as usize + 2].copy_from_slice(&v.to_be_bytes());
        }
    }
    unsafe extern "C" fn w32(ctx: *mut Ppc32Context, addr: u32, v: u32) {
        let s = unsafe { &mut *((*ctx).user as *mut State) };
        s.writes += 1;
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 4 <= s.mmio.len()) {
            s.mmio[o as usize..o as usize + 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    static H: Ppc32Host = Ppc32Host {
        read8: r8,
        read16: r16,
        read32: r32,
        write8: w8,
        write16: w16,
        write32: w32,
        interpret: cb_interpret,
        lookup: cb_lookup,
    };

    let run = |arena: &FastmemArena, st: &mut State, src: u32, dst: u32, iters: u32| -> (u32, u32, u32) {
        let mut ctx = Ppc32Context::gekko_default();
        ctx.r[3] = src;
        ctx.r[4] = dst;
        ctx.r[5] = iters;
        ctx.lr = RETURN;
        ctx.budget = 1_000_000;
        ctx.read_pages = arena.base_ptr() as *const *mut u8;
        ctx.write_pages = arena.base_ptr() as *const *mut u8;
        ctx.host = &H;
        ctx.user = (st as *mut State).cast::<c_void>();
        assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, BASE) });
        assert_eq!(ctx.exit, EXIT_NONE);
        (ctx.r[6], ctx.r[7], ctx.r[8])
    };

    let mut st = State { mmio: [0u8; 16], reads: 0, writes: 0 };
    st.mmio[0..4].copy_from_slice(&0x1234_5678u32.to_be_bytes());
    arena.write_slice(RAM_BASE, &0xA1B2_C3D4u32.to_be_bytes()).unwrap();

    // 1. Force backpatch on all 6 sites via MMIO.
    let before = fault_stats();
    let res = run(&arena, &mut st, MMIO, MMIO + 4, 16);
    assert_eq!(res, (0x12, 0x1234, 0x1234_5678));
    assert_eq!(st.reads, 48);
    assert_eq!(st.writes, 48);
    let mid = fault_stats();
    assert!(mid.handled_faults > before.handled_faults);
    assert!(mid.backpatched_sites > before.backpatched_sites);

    // 2. Run 500 RAM iterations through the backpatched sites: 0 signals AND 0 host FFI calls.
    st.reads = 0;
    st.writes = 0;
    let res_ram = run(&arena, &mut st, RAM_BASE, RAM_BASE + 16, 500);
    let after = fault_stats();
    assert_eq!(res_ram, (0xA1, 0xA1B2, 0xA1B2_C3D4));
    assert_eq!(after.handled_faults - mid.handled_faults, 0);
    assert_eq!(st.reads, 0, "RAM reads on backpatched site must hit inline fastmem_ram_ranges");
    assert_eq!(st.writes, 0, "RAM writes on backpatched site must hit inline fastmem_ram_ranges");
    let mut out_word = [0u8; 4];
    arena.read_slice(RAM_BASE + 16, &mut out_word).unwrap();
    assert_eq!(u32::from_be_bytes(out_word), 0xA1B2_C3D4);

    // 3. MMIO still routes through host callbacks with exact values.
    st.reads = 0;
    st.writes = 0;
    let res_mmio = run(&arena, &mut st, MMIO, MMIO + 8, 4);
    assert_eq!(res_mmio, (0x12, 0x1234, 0x1234_5678));
    assert_eq!(st.reads, 12);
    assert_eq!(st.writes, 12);

    // 4. Range boundary check: end-4 hits RAM cleanly (0 host calls), end-3 hits host FFI for W32.
    st.reads = 0;
    st.writes = 0;
    let end_m4 = RAM_BASE + (RAM_SIZE as u32) - 4;
    arena.write_slice(end_m4, &0x5566_7788u32.to_be_bytes()).unwrap();
    let res_end_ok = run(&arena, &mut st, end_m4, RAM_BASE + 32, 1);
    assert_eq!(res_end_ok, (0x55, 0x5566, 0x5566_7788));
    assert_eq!(st.reads, 0);
    assert_eq!(st.writes, 0);

    st.reads = 0;
    st.writes = 0;
    let end_m3 = RAM_BASE + (RAM_SIZE as u32) - 3;
    let res_end_cross = run(&arena, &mut st, end_m3, RAM_BASE + 32, 1);
    assert_eq!(res_end_cross, (0x66, 0x6677, 0xDEAD_BEEF));
    assert_eq!(st.reads, 1, "only W32 straddling end of RAM range should fall back to host FFI");
    assert_eq!(st.writes, 0);
}

#[test]
fn ppc32_psq_inline_all_modes_and_quant_types() {
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const RAM_BASE: u32 = 0x8002_0000;
    const RAM_SIZE: usize = 0x1_0000;
    const MMIO: u32 = 0xCC00_2000;
    const PAGE_SIZE: usize = 0x1000;

    let psq_d = |op: u32, fr: u32, ra: u32, w: u32, gqr: u32, disp: i16| -> u32 {
        (op << 26)
            | (fr << 21)
            | (ra << 16)
            | (w << 15)
            | (gqr << 12)
            | (((disp as u16) as u32) & 0xFFF)
    };
    let psq_x = |fr: u32, ra: u32, rb: u32, w: u32, gqr: u32, xo6: u32| -> u32 {
        (4 << 26) | (fr << 21) | (ra << 16) | (rb << 11) | (w << 10) | (gqr << 7) | (xo6 << 1)
    };

    // Exercises D/U/X forms of psq_l / psq_st using GQR[r5] selected via separate entries.
    // Entry 0 (D-form, w=0): psq_l f1, 8(r3), 0, gqr=0; psq_st f1, 16(r4), 0, gqr=0
    // Entry 1 (U-form, w=1): psq_lu f2, -8(r3), 1, gqr=1; psq_stu f2, 12(r4), 1, gqr=1
    // Entry 2 (X-form, w=0): psq_lx f3, r3, r5, 0, gqr=2; psq_stx f3, r4, r5, 0, gqr=2
    // Entry 3 (quantized sweep): tests GQR 0..7 w=0 & w=1 load+store.
    let mut b = PpcBuilder::new(BASE);
    let e_d = b.addr();
    b.emit(psq_d(56, 1, 3, 0, 0, 8)); // psq_l f1, 8(r3), 0, 0
    b.emit(psq_d(60, 1, 4, 0, 0, 16)); // psq_st f1, 16(r4), 0, 0
    b.emit(blr());

    let e_u = b.addr();
    b.emit(psq_d(57, 2, 3, 1, 1, -8)); // psq_lu f2, -8(r3), 1, 1
    b.emit(psq_d(61, 2, 4, 1, 1, 12)); // psq_stu f2, 12(r4), 1, 1
    b.emit(blr());

    let e_x = b.addr();
    b.emit(psq_x(3, 3, 5, 0, 2, 6)); // psq_lx f3, r3, r5, 0, 2
    b.emit(psq_x(3, 4, 5, 0, 2, 7)); // psq_stx f3, r4, r5, 0, 2
    b.emit(blr());

    let e_quant_ld = b.addr();
    b.emit(psq_d(56, 4, 3, 0, 3, 0)); // psq_l f4, 0(r3), 0, 3
    b.emit(psq_d(56, 5, 3, 1, 4, 0)); // psq_l f5, 0(r3), 1, 4
    b.emit(psq_d(56, 6, 3, 0, 5, 0)); // psq_l f6, 0(r3), 0, 5
    b.emit(psq_d(56, 7, 3, 0, 6, 0)); // psq_l f7, 0(r3), 0, 6
    b.emit(psq_d(56, 8, 3, 0, 7, 0)); // psq_l f8, 0(r3), 0, 7
    b.emit(blr());

    let e_quant_st = b.addr();
    b.emit(psq_d(60, 4, 4, 0, 3, 0)); // psq_st f4, 0(r4), 0, 3
    b.emit(psq_d(60, 5, 4, 1, 4, 8)); // psq_st f5, 8(r4), 1, 4
    b.emit(psq_d(60, 6, 4, 0, 5, 16)); // psq_st f6, 16(r4), 0, 5
    b.emit(psq_d(60, 7, 4, 0, 6, 24)); // psq_st f7, 24(r4), 0, 6
    b.emit(psq_d(60, 8, 4, 0, 7, 32)); // psq_st f8, 32(r4), 0, 7
    b.emit(blr());

    let seg = Segment::new(BASE, b.bytes);
    let prog = Program::new(
        seg.clone(),
        vec![
            (e_d, SeedSource::Entry),
            (e_u, SeedSource::Entry),
            (e_x, SeedSource::Entry),
            (e_quant_ld, SeedSource::Entry),
            (e_quant_st, SeedSource::Entry),
        ],
    );

    let gqr_val = |ld_s: i32, ld_t: u32, st_s: i32, st_t: u32| -> u32 {
        (((ld_s as u32) & 0x3F) << 24)
            | ((ld_t & 7) << 16)
            | (((st_s as u32) & 0x3F) << 8)
            | (st_t & 7)
    };

    struct PsqState {
        mmio: [u8; 64],
    }
    unsafe extern "C" fn pr8(ctx: *mut Ppc32Context, addr: u32) -> u8 {
        let s = unsafe { &mut *((*ctx).user as *mut PsqState) };
        addr.checked_sub(MMIO).filter(|&o| (o as usize) < s.mmio.len()).map_or(0, |o| s.mmio[o as usize])
    }
    unsafe extern "C" fn pr16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
        let s = unsafe { &mut *((*ctx).user as *mut PsqState) };
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 2 <= s.mmio.len())
            .map_or(0, |o| u16::from_be_bytes([s.mmio[o as usize], s.mmio[o as usize + 1]]))
    }
    unsafe extern "C" fn pr32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
        let s = unsafe { &mut *((*ctx).user as *mut PsqState) };
        addr.checked_sub(MMIO)
            .filter(|&o| (o as usize) + 4 <= s.mmio.len())
            .map_or(0, |o| u32::from_be_bytes(s.mmio[o as usize..o as usize + 4].try_into().unwrap()))
    }
    unsafe extern "C" fn pw8(ctx: *mut Ppc32Context, addr: u32, v: u8) {
        let s = unsafe { &mut *((*ctx).user as *mut PsqState) };
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) < s.mmio.len()) {
            s.mmio[o as usize] = v;
        }
    }
    unsafe extern "C" fn pw16(ctx: *mut Ppc32Context, addr: u32, v: u16) {
        let s = unsafe { &mut *((*ctx).user as *mut PsqState) };
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 2 <= s.mmio.len()) {
            s.mmio[o as usize..o as usize + 2].copy_from_slice(&v.to_be_bytes());
        }
    }
    unsafe extern "C" fn pw32(ctx: *mut Ppc32Context, addr: u32, v: u32) {
        let s = unsafe { &mut *((*ctx).user as *mut PsqState) };
        if let Some(o) = addr.checked_sub(MMIO).filter(|&o| (o as usize) + 4 <= s.mmio.len()) {
            s.mmio[o as usize..o as usize + 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    static H: Ppc32Host = Ppc32Host {
        read8: pr8,
        read16: pr16,
        read32: pr32,
        write8: pw8,
        write16: pw16,
        write32: pw32,
        interpret: cb_interpret,
        lookup: cb_lookup,
    };

    let modes = [
        ("pagetable", CompileOptions { memory_mode: MemoryMode::PageTable, ..CompileOptions::default() }),
        ("fastmem_unmasked", CompileOptions { memory_mode: MemoryMode::Fastmem { mask: None }, ..CompileOptions::default() }),
        ("fastmem_masked", CompileOptions { memory_mode: MemoryMode::Fastmem { mask: Some(0xFFFF) }, ..CompileOptions::default() }),
        ("fault_fastmem", CompileOptions::fault_fastmem()),
    ];

    for (label, opts) in modes {
        let image = compile_ppc32_program(0x55AA_B202, seg.hash(), &prog, &[], opts, |_, _| {});
        let mut loaded = image.into_loaded_exec().unwrap_or_else(|e| panic!("{label}: {e}"));

        // Backing RAM shared by PageTable and Fastmem.
        let mut ram = vec![0u8; RAM_SIZE];
        let mut rd_pages = vec![null_mut::<u8>(); 1 << 20];
        let mut wr_pages = vec![null_mut::<u8>(); 1 << 20];
        let mut arena_opt: Option<FastmemArena> = None;

        let ram_addr = match opts.memory_mode {
            MemoryMode::Fastmem { mask: Some(_) } => {
                let mut a = FastmemArena::new_4gb().unwrap();
                a.map_ram(0, RAM_SIZE).unwrap();
                arena_opt = Some(a);
                RAM_BASE // masked with 0xFFFF -> offset 0
            }
            MemoryMode::Fastmem { mask: None } | MemoryMode::FaultFastmem => {
                let mut a = FastmemArena::new_4gb().unwrap();
                a.map_ram(RAM_BASE, RAM_SIZE).unwrap();
                if opts.memory_mode == MemoryMode::FaultFastmem {
                    loaded.set_fastmem_ram_ranges(&a.ram_ranges());
                }
                arena_opt = Some(a);
                RAM_BASE
            }
            MemoryMode::PageTable => {
                let base_pg = (RAM_BASE as usize) >> 12;
                for p in 0..(RAM_SIZE / PAGE_SIZE) {
                    let ptr = unsafe { ram.as_mut_ptr().add(p * PAGE_SIZE) };
                    rd_pages[base_pg + p] = ptr;
                    wr_pages[base_pg + p] = ptr;
                }
                RAM_BASE
            }
        };

        let write_ram = |ram: &mut [u8], arena: &mut Option<FastmemArena>, addr: u32, data: &[u8]| {
            let off = (addr - RAM_BASE) as usize;
            if let Some(a) = arena.as_mut() {
                let dst = if matches!(opts.memory_mode, MemoryMode::Fastmem { mask: Some(_) }) {
                    off as u32
                } else {
                    addr
                };
                a.write_slice(dst, data).unwrap();
            } else {
                ram[off..off + data.len()].copy_from_slice(data);
            }
        };
        let read_ram = |ram: &[u8], arena: &Option<FastmemArena>, addr: u32, out: &mut [u8]| {
            let off = (addr - RAM_BASE) as usize;
            if let Some(a) = arena.as_ref() {
                let src = if matches!(opts.memory_mode, MemoryMode::Fastmem { mask: Some(_) }) {
                    off as u32
                } else {
                    addr
                };
                a.read_slice(src, out).unwrap();
            } else {
                out.copy_from_slice(&ram[off..off + out.len()]);
            }
        };

        let mk_ctx = |ram_pages: (&[*mut u8], &[*mut u8]), arena: &Option<FastmemArena>, st: &mut PsqState| -> Ppc32Context {
            let mut ctx = Ppc32Context::gekko_default();
            ctx.lr = RETURN;
            ctx.budget = 100_000;
            ctx.host = &H;
            ctx.user = (st as *mut PsqState).cast::<c_void>();
            if let Some(a) = arena.as_ref() {
                ctx.read_pages = a.base_ptr() as *const *mut u8;
                ctx.write_pages = a.base_ptr() as *const *mut u8;
            } else {
                ctx.read_pages = ram_pages.0.as_ptr();
                ctx.write_pages = ram_pages.1.as_ptr();
            }
            ctx
        };

        let mut st = PsqState { mmio: [0u8; 64] };

        // 1. D-form f32 pair (GQR0 = 0), W=0.
        let mut pair = [0u8; 8];
        pair[0..4].copy_from_slice(&1.5f32.to_bits().to_be_bytes());
        pair[4..8].copy_from_slice(&(-3.25f32).to_bits().to_be_bytes());
        write_ram(&mut ram, &mut arena_opt, ram_addr + 0x108, &pair);
        {
            let mut ctx = mk_ctx((&rd_pages, &wr_pages), &arena_opt, &mut st);
            ctx.r[3] = ram_addr + 0x100;
            ctx.r[4] = ram_addr + 0x200;
            assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, e_d) }, "{label} e_d");
            assert_eq!(ctx.fpr[1], [1.5f64, -3.25f64], "{label} e_d fpr");
        }
        let mut out8 = [0u8; 8];
        read_ram(&ram, &arena_opt, ram_addr + 0x210, &mut out8);
        assert_eq!(out8, pair, "{label} e_d mem");

        // 2. U-form with negative disp, update ra != 0, W=1, GQR1 = u8 scale=-1 (dequant=2.0).
        write_ram(&mut ram, &mut arena_opt, ram_addr + 0x118, &[3, 0xFF]);
        {
            let mut ctx = mk_ctx((&rd_pages, &wr_pages), &arena_opt, &mut st);
            ctx.gqr[1] = gqr_val(-1, 4, 1, 4);
            ctx.r[3] = ram_addr + 0x120;
            ctx.r[4] = ram_addr + 0x220;
            assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, e_u) }, "{label} e_u");
            assert_eq!(ctx.r[3], ram_addr + 0x118, "{label} e_u r3 update");
            assert_eq!(ctx.r[4], ram_addr + 0x22C, "{label} e_u r4 update");
            assert_eq!(ctx.fpr[2], [6.0f64, 1.0f64], "{label} e_u fpr (w=1)");
        }
        let mut out1 = [0u8; 1];
        read_ram(&ram, &arena_opt, ram_addr + 0x22C, &mut out1);
        assert_eq!(out1[0], 12, "{label} e_u u8 store (6.0 * 2^1)");

        // 3. X-form with GQR2 = reserved type 2 (load -> (0,0), store -> no-op).
        write_ram(&mut ram, &mut arena_opt, ram_addr + 0x240, &[0x77, 0x88, 0x99, 0xAA]);
        {
            let mut ctx = mk_ctx((&rd_pages, &wr_pages), &arena_opt, &mut st);
            ctx.gqr[2] = gqr_val(0, 2, 0, 2);
            ctx.fpr[3] = [9.0, -9.0];
            ctx.r[3] = ram_addr + 0x130;
            ctx.r[4] = ram_addr + 0x230;
            ctx.r[5] = 0x10;
            assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, e_x) }, "{label} e_x");
            assert_eq!(ctx.fpr[3], [0.0, 0.0], "{label} e_x reserved load");
        }
        let mut out4 = [0u8; 4];
        read_ram(&ram, &arena_opt, ram_addr + 0x240, &mut out4);
        assert_eq!(out4, [0x77, 0x88, 0x99, 0xAA], "{label} e_x reserved store noop");

        // 4. Quantized loads across types 1/3 (reserved), 4 (u8), 5 (u16), 6 (s8), 7 (s16) and extreme scales.
        write_ram(&mut ram, &mut arena_opt, ram_addr + 0x300, &[0xFE, 0x80, 0x00, 0x01]);
        {
            let mut ctx = mk_ctx((&rd_pages, &wr_pages), &arena_opt, &mut st);
            ctx.gqr[3] = gqr_val(0, 1, 0, 4); // reserved ld type 1 (w=0)
            ctx.gqr[4] = gqr_val(0, 3, 0, 4); // reserved ld type 3 (w=1)
            ctx.gqr[5] = gqr_val(7, 5, 0, 5); // u16, ld_scale=+7 (dequant=1/128)
            ctx.gqr[6] = gqr_val(0, 6, 0, 6); // s8, scale=0
            ctx.gqr[7] = gqr_val(-32, 7, 31, 7); // s16, ld_scale=-32, st_scale=31
            ctx.r[3] = ram_addr + 0x300;
            assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, e_quant_ld) }, "{label} quant_ld");
            assert_eq!(ctx.fpr[4], [0.0, 0.0], "{label} gqr3 type 1 w=0");
            assert_eq!(ctx.fpr[5], [0.0, 1.0], "{label} gqr4 type 3 w=1");
            assert_eq!(ctx.fpr[6], [((0xFE80u16 as f64) / 128.0) as f32 as f64, ((1.0f64) / 128.0) as f32 as f64], "{label} gqr5 u16");
            assert_eq!(ctx.fpr[7], [-2.0, -128.0], "{label} gqr6 s8");
            assert_eq!(ctx.fpr[8], [(-384_f64 * 4294967296.0) as f32 as f64, (1.0f64 * 4294967296.0) as f32 as f64], "{label} gqr7 s16 scale=-32");
        }

        // 5. Quantized stores: NaN -> 0, -Inf/+Inf/overflow clamp to type bounds.
        {
            let mut ctx = mk_ctx((&rd_pages, &wr_pages), &arena_opt, &mut st);
            ctx.gqr[3] = gqr_val(0, 0, 0, 4); // u8 [0, 255]
            ctx.gqr[4] = gqr_val(0, 0, 0, 4); // u8 w=1
            ctx.gqr[5] = gqr_val(0, 0, 0, 5); // u16 [0, 65535]
            ctx.gqr[6] = gqr_val(0, 0, 0, 6); // s8 [-128, 127]
            ctx.gqr[7] = gqr_val(0, 0, 0, 7); // s16 [-32768, 32767]
            ctx.fpr[4] = [f64::NAN, 999.0];
            ctx.fpr[5] = [f64::NEG_INFINITY, 123.0];
            ctx.fpr[6] = [f64::INFINITY, -50.0];
            ctx.fpr[7] = [-1000.0, 1000.0];
            ctx.fpr[8] = [f64::NAN, -99999.9];
            ctx.r[4] = ram_addr + 0x400;
            assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, e_quant_st) }, "{label} quant_st");
        }
        let mut qout = [0u8; 36];
        read_ram(&ram, &arena_opt, ram_addr + 0x400, &mut qout);
        assert_eq!(&qout[0..2], &[0, 255], "{label} u8 NaN/clamp");
        assert_eq!(qout[8], 0, "{label} u8 -Inf clamp");
        assert_eq!(&qout[16..20], &[0xFF, 0xFF, 0x00, 0x00], "{label} u16 +Inf/neg clamp");
        assert_eq!(&qout[24..26], &[(-128i8) as u8, 127u8], "{label} s8 clamp");
        assert_eq!(&qout[32..36], &[0x00, 0x00, 0x80, 0x00], "{label} s16 NaN/-clamp");

        // 6. MMIO + 4 KiB page-crossing tests for PageTable and FaultFastmem.
        if matches!(opts.memory_mode, MemoryMode::PageTable | MemoryMode::FaultFastmem) {
            st.mmio[8..12].copy_from_slice(&4.5f32.to_bits().to_be_bytes());
            st.mmio[12..16].copy_from_slice(&(-7.0f32).to_bits().to_be_bytes());
            {
                let mut ctx = mk_ctx((&rd_pages, &wr_pages), &arena_opt, &mut st);
                ctx.r[3] = MMIO;
                ctx.r[4] = MMIO + 16;
                assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, e_d) }, "{label} MMIO e_d");
                assert_eq!(ctx.fpr[1], [4.5, -7.0], "{label} MMIO fpr");
            }
            assert_eq!(&st.mmio[32..40], &st.mmio[8..16], "{label} MMIO mem");

            // 4 KiB page-crossing f32 pair at RAM_BASE + 0xFFC.
            let cross = ram_addr + 0xFFC;
            write_ram(&mut ram, &mut arena_opt, cross, &pair);
            {
                let mut ctx = mk_ctx((&rd_pages, &wr_pages), &arena_opt, &mut st);
                ctx.r[3] = cross - 8;
                ctx.r[4] = cross - 16;
                assert!(unsafe { loaded.enter_pc_ppc32(&mut ctx, e_d) }, "{label} cross e_d");
                assert_eq!(ctx.fpr[1], [1.5, -3.25], "{label} cross fpr");
            }
            read_ram(&ram, &arena_opt, cross, &mut out8);
            assert_eq!(out8, pair, "{label} cross mem");
        }
    }
}
