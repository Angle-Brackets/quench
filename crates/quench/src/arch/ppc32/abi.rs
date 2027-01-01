//! PowerPC 32-bit (Gekko / Broadway) guest execution context, host callback
//! table, field offsets, and inline big-endian page-table memory helpers.

use std::ffi::c_void;
use std::mem::offset_of;

pub use crate::arch::arm32::abi::{
    EXIT_BUDGET, EXIT_NONE, EXIT_SVC, EXIT_UNDEF, EXIT_UNWIND, RECOMP_DEPTH_LIMIT,
};
use crate::runtime::{ICacheSlot, LoadedModule, PluginState, MAX_OVERRIDES};

/// `HID2.PSE` — Paired-Single enable bit (Gekko / Broadway).
pub const HID2_PSE: u32 = 1 << 29;
/// `HID2.LSQE` — Load/Store Quantized enable bit (Gekko / Broadway).
pub const HID2_LSQE: u32 = 1 << 28;

/// `XER.SO` — Summary Overflow flag (IBM bit 0).
pub const XER_SO: u32 = 1 << 31;
/// `XER.OV` — Overflow flag (IBM bit 1).
pub const XER_OV: u32 = 1 << 30;
/// `XER.CA` — Carry flag (IBM bit 2).
pub const XER_CA: u32 = 1 << 29;

/// `MSR.POW` — Power Management Enable bit (IBM bit 13).
pub const MSR_POW: u32 = 1 << 18;
/// `MSR.EE` — External Interrupt Enable bit (IBM bit 16).
pub const MSR_EE: u32 = 1 << 15;
/// `MSR.PR` — Problem State (user mode) bit (IBM bit 17).
pub const MSR_PR: u32 = 1 << 14;
/// `MSR.FP` — Floating-Point Available bit (IBM bit 18).
pub const MSR_FP: u32 = 1 << 13;
/// `MSR.ME` — Machine Check Enable bit (IBM bit 19).
pub const MSR_ME: u32 = 1 << 12;
/// `MSR.IR` — Instruction Address Translation bit (IBM bit 26).
pub const MSR_IR: u32 = 1 << 5;
/// `MSR.DR` — Data Address Translation bit (IBM bit 27).
pub const MSR_DR: u32 = 1 << 4;
/// `MSR.RI` — Recoverable Interrupt bit (IBM bit 30).
pub const MSR_RI: u32 = 1 << 1;

/// `MSR` bits safe to toggle inline in `mtmsr` / `rfi` without trapping to the host.
pub(crate) const MSR_SAFE_INLINE_MASK: u32 = MSR_EE | MSR_FP | MSR_ME | MSR_RI;
/// `MSR` bits copied from `SRR1` on Gekko / Broadway `rfi`.
pub(crate) const MSR_RFI_MASK: u32 = 0x87C0_FFFF;

/// Generic guest function entry signature for PPC32 ABI compatibility.
pub type Ppc32Code = unsafe extern "C" fn(*mut Ppc32Context);

/// Native Rust function override signature for PPC32 compiled modules.
#[cfg(target_arch = "x86_64")]
pub type Ppc32OverrideFn = unsafe extern "sysv64" fn(*mut Ppc32ExecContext, *const u8);
/// Native Rust function override signature for PPC32 compiled modules.
#[cfg(not(target_arch = "x86_64"))]
pub type Ppc32OverrideFn = unsafe extern "C" fn(*mut Ppc32ExecContext, *const u8);

/// Slow-path memory, interpreter fallback, and target lookup callbacks supplied by the host.
#[repr(C)]
pub struct Ppc32Host {
    pub read8: unsafe extern "C" fn(*mut Ppc32Context, u32) -> u8,
    pub read16: unsafe extern "C" fn(*mut Ppc32Context, u32) -> u16,
    pub read32: unsafe extern "C" fn(*mut Ppc32Context, u32) -> u32,
    pub write8: unsafe extern "C" fn(*mut Ppc32Context, u32, u8),
    pub write16: unsafe extern "C" fn(*mut Ppc32Context, u32, u16),
    pub write32: unsafe extern "C" fn(*mut Ppc32Context, u32, u32),
    pub interpret: unsafe extern "C" fn(*mut Ppc32Context, u32, u32),
    pub lookup: unsafe extern "C" fn(*mut Ppc32Context, u32) -> Option<Ppc32Code>,
}

/// Default interpreter fallback that records `addr` in `pc`, `opcode` in `svc`,
/// and sets `exit` to [`EXIT_UNDEF`].
///
/// # Safety
/// `ctx` must be a valid, writable pointer to a [`Ppc32Context`].
pub unsafe extern "C" fn default_ppc32_interpret(
    ctx: *mut Ppc32Context,
    addr: u32,
    opcode: u32,
) {
    unsafe {
        (*ctx).pc = addr;
        (*ctx).svc = opcode;
        (*ctx).exit = EXIT_UNDEF;
    }
}

/// Default indirect-target lookup callback returning `None`.
///
/// # Safety
/// Marked `unsafe` to match the [`Ppc32Host::lookup`] callback signature;
/// neither argument is dereferenced.
pub unsafe extern "C" fn default_ppc32_lookup(
    _ctx: *mut Ppc32Context,
    _key: u32,
) -> Option<Ppc32Code> {
    None
}

unsafe extern "C" fn trap_read8(ctx: *mut Ppc32Context, addr: u32) -> u8 {
    unsafe {
        (*ctx).pc = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
    0
}

unsafe extern "C" fn trap_read16(ctx: *mut Ppc32Context, addr: u32) -> u16 {
    unsafe {
        (*ctx).pc = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
    0
}

unsafe extern "C" fn trap_read32(ctx: *mut Ppc32Context, addr: u32) -> u32 {
    unsafe {
        (*ctx).pc = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
    0
}

unsafe extern "C" fn trap_write8(ctx: *mut Ppc32Context, addr: u32, _val: u8) {
    unsafe {
        (*ctx).pc = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
}

unsafe extern "C" fn trap_write16(ctx: *mut Ppc32Context, addr: u32, _val: u16) {
    unsafe {
        (*ctx).pc = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
}

unsafe extern "C" fn trap_write32(ctx: *mut Ppc32Context, addr: u32, _val: u32) {
    unsafe {
        (*ctx).pc = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
}

impl Ppc32Host {
    /// Builds a host table with caller-supplied slow-path memory callbacks and
    /// [`default_ppc32_interpret`] / [`default_ppc32_lookup`].
    pub const fn minimal(
        read8: unsafe extern "C" fn(*mut Ppc32Context, u32) -> u8,
        read16: unsafe extern "C" fn(*mut Ppc32Context, u32) -> u16,
        read32: unsafe extern "C" fn(*mut Ppc32Context, u32) -> u32,
        write8: unsafe extern "C" fn(*mut Ppc32Context, u32, u8),
        write16: unsafe extern "C" fn(*mut Ppc32Context, u32, u16),
        write32: unsafe extern "C" fn(*mut Ppc32Context, u32, u32),
    ) -> Self {
        Self {
            read8,
            read16,
            read32,
            write8,
            write16,
            write32,
            interpret: default_ppc32_interpret,
            lookup: default_ppc32_lookup,
        }
    }

    /// Builds a host table for pure `Fastmem` execution where slow-path memory
    /// callbacks are unreachable.
    ///
    /// Slow-path traps record `pc = addr`, set `exit = EXIT_UNDEF`, and return `0`,
    /// deferred until the next unwind check.
    pub const fn fastmem_only() -> Self {
        Self {
            read8: trap_read8,
            read16: trap_read16,
            read32: trap_read32,
            write8: trap_write8,
            write16: trap_write16,
            write32: trap_write32,
            interpret: default_ppc32_interpret,
            lookup: default_ppc32_lookup,
        }
    }
}

/// Guest PowerPC 32-bit (Gekko / Broadway) CPU register & runtime state block
/// stored at offset `0` of [`Ppc32ExecContext`].
#[repr(C, align(16))]
pub struct Ppc32Context {
    pub r: [u32; 32],                // 0..128
    pub pc: u32,                     // 128..132
    pub lr: u32,                     // 132..136
    pub ctr: u32,                    // 136..140
    pub xer: u32,                    // 140..144
    pub cr: [u32; 8],                // 144..176
    pub gqr: [u32; 8],               // 176..208
    pub hid2: u32,                   // 208..212
    pub fpscr: u32,                                                   // 212..216
    pub msr: u32,                                                     // 216..220
    pub tb_lo: u32,                                                   // 220..224
    pub tb_hi: u32,                                                   // 224..228
    pub srr0: u32,                                                    // 228..232
    pub srr1: u32,                                                    // 232..236
    pub n: u8,                                                        // 236
    pub z: u8,                                                        // 237
    pub c: u8,                                                        // 238
    pub v: u8,                                                        // 239
    pub thumb: u8,                                                    // 240
    pub exclusive: u8,                                                // 241
    pub _pad0: [u8; 2],                                               // 242..244
    pub budget: i32,                                                  // 244..248
    pub exit: u32,                                                    // 248..252
    pub svc: u32,                                                     // 252..256
    pub depth: u32,                                                   // 256..260
    pub exclusive_address: u32,                                       // 260..264
    pub read_pages: *const *mut u8,                                   // 264..272
    pub write_pages: *const *mut u8,                                  // 272..280
    pub fpr_ptr: *mut f64,                                            // 280..288
    pub fpscr_ptr: *mut u32,                                          // 288..296
    pub host: *const Ppc32Host,                                       // 296..304
    pub user: *mut c_void,                                            // 304..312
    pub gather_pipe_ptr: *mut *mut u8,                                // 312..320
    pub gather_pipe_base: *const *mut u8,                             // 320..328
    pub gather_pipe_flush: Option<unsafe extern "C" fn(*mut c_void)>, // 328..336
    pub gather_pipe_user: *mut c_void,                                // 336..344
    pub _pad_fpr: u64,                                                // 344..352
    pub fpr: [[f64; 2]; 32],                                          // 352..864
}

impl Default for Ppc32Context {
    fn default() -> Self {
        Self {
            r: [0; 32],
            pc: 0,
            lr: 0,
            ctr: 0,
            xer: 0,
            cr: [0; 8],
            gqr: [0; 8],
            hid2: 0,
            fpscr: 0,
            msr: 0,
            tb_lo: 0,
            tb_hi: 0,
            srr0: 0,
            srr1: 0,
            n: 0,
            z: 0,
            c: 0,
            v: 0,
            thumb: 0,
            exclusive: 0,
            _pad0: [0; 2],
            budget: 0,
            exit: EXIT_NONE,
            svc: 0,
            depth: 0,
            exclusive_address: 0,
            read_pages: std::ptr::null(),
            write_pages: std::ptr::null(),
            fpr_ptr: std::ptr::null_mut(),
            fpscr_ptr: std::ptr::null_mut(),
            host: std::ptr::null(),
            user: std::ptr::null_mut(),
            gather_pipe_ptr: std::ptr::null_mut(),
            gather_pipe_base: std::ptr::null(),
            gather_pipe_flush: None,
            gather_pipe_user: std::ptr::null_mut(),
            _pad_fpr: 0,
            fpr: [[0.0; 2]; 32],
        }
    }
}

impl Ppc32Context {
    /// Returns a zeroed context configured for GameCube Gekko / Wii Broadway
    /// with paired-single (`HID2_PSE`), quantized load/store (`HID2_LSQE`),
    /// floating-point (`MSR_FP`), and address translation (`MSR_IR | MSR_DR`) enabled.
    pub fn gekko_default() -> Self {
        Self {
            hid2: HID2_PSE | HID2_LSQE,
            msr: MSR_FP | MSR_IR | MSR_DR,
            ..Self::default()
        }
    }

    /// Packs `cr[0..8]` into the 32-bit PowerPC `CR` format (`CR0` in bits `31..28`,
    /// `CR7` in bits `3..0`).
    #[inline]
    pub fn cr_packed(&self) -> u32 {
        let mut v = 0u32;
        for i in 0..8 {
            v |= (self.cr[i] & 0xF) << ((7 - i) * 4);
        }
        v
    }

    /// Unpacks a 32-bit PowerPC `CR` value into `cr[0..8]` (`CR0` from bits `31..28`,
    /// `CR7` from bits `3..0`).
    #[inline]
    pub fn set_cr_packed(&mut self, v: u32) {
        for i in 0..8 {
            self.cr[i] = (v >> ((7 - i) * 4)) & 0xF;
        }
    }
}

/// Full runtime execution context pointed to by `rbx` (`x86_64`) or `x19` (`aarch64`)
/// when executing compiled PPC32 code. Field 0 (`offset 0`) is [`Ppc32Context`].
#[repr(C, align(16))]
pub struct Ppc32ExecContext {
    pub ctx: Ppc32Context,                 // 0..864
    pub scratch_fp: [u32; 4],              // 864..880
    pub icache_ptr: *mut ICacheSlot,       // 880..888
    pub aot_enter_ptr: usize,              // 888..896
    pub rx_base: *const u8,                // 896..904
    pub loaded_ptr: *const LoadedModule,   // 904..912
    pub fn_slow_read8: usize,              // 912..920
    pub fn_slow_read16: usize,             // 920..928
    pub fn_slow_read32: usize,             // 928..936
    pub fn_slow_write8: usize,             // 936..944
    pub fn_slow_write16: usize,            // 944..952
    pub fn_slow_write32: usize,            // 952..960
    pub fn_lookup_body: usize,             // 960..968
    pub fn_interpret: usize,               // 968..976
    pub fn_ppc_helper: usize,              // 976..984
    pub fn_gather_pipe_flush: usize,       // 984..992
    pub overrides: [usize; MAX_OVERRIDES], // 992..1504
    pub plugin_state: PluginState,         // 1504..1536
    pub stale_ptr: *const u8,              // 1536..1544
    pub ir_spill: [u64; 8],                // 1544..1608
    pub soft_fma_args: [u64; 6],           // 1608..1656
    pub enter_rsp: usize,                  // 1656..1664 (align(16))
    pub fn_fault_backpatch: usize,         // 1664..1672
    pub _pad_fault: usize,                 // 1672..1680 (align(16))
    pub fastmem_ram_ranges: [(u32, u32); 4], // 1680..1712
}

/// Fixed byte offsets inside [`Ppc32ExecContext`] and [`Ppc32Context`] used
/// directly by the `x86_64` and `aarch64` code emitters.
pub mod offsets {
    pub const CTX_R0: u16 = 0;
    pub const CTX_PC: u16 = 128;
    pub const CTX_LR: u16 = 132;
    pub const CTX_CTR: u16 = 136;
    pub const CTX_XER: u16 = 140;
    pub const CTX_CR0: u16 = 144;
    pub const CTX_GQR0: u16 = 176;
    pub const CTX_HID2: u16 = 208;
    pub const CTX_FPSCR: u16 = 212;
    pub const CTX_MSR: u16 = 216;
    pub const CTX_TB_LO: u16 = 220;
    pub const CTX_TB_HI: u16 = 224;
    pub const CTX_SRR0: u16 = 228;
    pub const CTX_SRR1: u16 = 232;
    pub const CTX_N: u16 = 236;
    pub const CTX_Z: u16 = 237;
    pub const CTX_C: u16 = 238;
    pub const CTX_V: u16 = 239;
    pub const CTX_THUMB: u16 = 240;
    pub const CTX_EXCLUSIVE: u16 = 241;
    pub const CTX_BUDGET: u16 = 244;
    pub const CTX_EXIT: u16 = 248;
    pub const CTX_SVC: u16 = 252;
    pub const CTX_DEPTH: u16 = 256;
    pub const CTX_EXCL_ADDR: u16 = 260;
    pub const CTX_READ_PAGES: u16 = 264;
    pub const CTX_WRITE_PAGES: u16 = 272;
    pub const CTX_FPR_PTR: u16 = 280;
    pub const CTX_FPSCR_PTR: u16 = 288;
    pub const CTX_HOST: u16 = 296;
    pub const CTX_USER: u16 = 304;
    pub const CTX_GATHER_PIPE_PTR: u16 = 312;
    pub const CTX_GATHER_PIPE_BASE: u16 = 320;
    pub const CTX_GATHER_PIPE_FLUSH: u16 = 328;
    pub const CTX_GATHER_PIPE_USER: u16 = 336;
    pub const CTX_FPR_INLINE: u16 = 352;
    pub const SCRATCH_FP: i16 = 864;
    pub const HOST_MXCSR: i16 = 868;
    pub const HOST_FPCR: u16 = 872;
    pub const ICACHE_PTR: u16 = 880;
    pub const AOT_ENTER_PTR: u16 = 888;
    pub const RX_BASE: u16 = 896;
    pub const LOADED_PTR: u16 = 904;
    pub const FN_SLOW_READ8: u16 = 912;
    pub const FN_SLOW_READ16: u16 = 920;
    pub const FN_SLOW_READ32: u16 = 928;
    pub const FN_SLOW_WRITE8: u16 = 936;
    pub const FN_SLOW_WRITE16: u16 = 944;
    pub const FN_SLOW_WRITE32: u16 = 952;
    pub const FN_LOOKUP_BODY: u16 = 960;
    pub const FN_INTERPRET: u16 = 968;
    pub const FN_PPC_HELPER: u16 = 976;
    pub const FN_GATHER_PIPE_FLUSH: u16 = 984;
    pub const OVERRIDES_BASE: u16 = 992;
    pub const PLUGIN_STATE: u16 = 1504;
    pub const STALE_PTR: u16 = 1536;
    pub const IR_SPILL: u16 = 1544;
    pub const SOFT_FMA_ARGS: u16 = 1608;
    pub const ENTER_RSP: u16 = 1656;
    pub const FN_FAULT_BACKPATCH: u16 = 1664;
    pub const FASTMEM_RAM_RANGES: u16 = 1680;
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(offset_of!(Ppc32Context, r) == offsets::CTX_R0 as usize);
    assert!(offset_of!(Ppc32Context, pc) == offsets::CTX_PC as usize);
    assert!(offset_of!(Ppc32Context, lr) == offsets::CTX_LR as usize);
    assert!(offset_of!(Ppc32Context, ctr) == offsets::CTX_CTR as usize);
    assert!(offset_of!(Ppc32Context, xer) == offsets::CTX_XER as usize);
    assert!(offset_of!(Ppc32Context, cr) == offsets::CTX_CR0 as usize);
    assert!(offset_of!(Ppc32Context, gqr) == offsets::CTX_GQR0 as usize);
    assert!(offset_of!(Ppc32Context, hid2) == offsets::CTX_HID2 as usize);
    assert!(offset_of!(Ppc32Context, fpscr) == offsets::CTX_FPSCR as usize);
    assert!(offset_of!(Ppc32Context, msr) == offsets::CTX_MSR as usize);
    assert!(offset_of!(Ppc32Context, tb_lo) == offsets::CTX_TB_LO as usize);
    assert!(offset_of!(Ppc32Context, tb_hi) == offsets::CTX_TB_HI as usize);
    assert!(offset_of!(Ppc32Context, srr0) == offsets::CTX_SRR0 as usize);
    assert!(offset_of!(Ppc32Context, srr1) == offsets::CTX_SRR1 as usize);
    assert!(offset_of!(Ppc32Context, n) == offsets::CTX_N as usize);
    assert!(offset_of!(Ppc32Context, z) == offsets::CTX_Z as usize);
    assert!(offset_of!(Ppc32Context, c) == offsets::CTX_C as usize);
    assert!(offset_of!(Ppc32Context, v) == offsets::CTX_V as usize);
    assert!(offset_of!(Ppc32Context, thumb) == offsets::CTX_THUMB as usize);
    assert!(offset_of!(Ppc32Context, exclusive) == offsets::CTX_EXCLUSIVE as usize);
    assert!(offset_of!(Ppc32Context, _pad0) == 242);
    assert!(offset_of!(Ppc32Context, budget) == offsets::CTX_BUDGET as usize);
    assert!(offset_of!(Ppc32Context, exit) == offsets::CTX_EXIT as usize);
    assert!(offset_of!(Ppc32Context, svc) == offsets::CTX_SVC as usize);
    assert!(offset_of!(Ppc32Context, depth) == offsets::CTX_DEPTH as usize);
    assert!(offset_of!(Ppc32Context, exclusive_address) == offsets::CTX_EXCL_ADDR as usize);
    assert!(offset_of!(Ppc32Context, read_pages) == offsets::CTX_READ_PAGES as usize);
    assert!(offset_of!(Ppc32Context, write_pages) == offsets::CTX_WRITE_PAGES as usize);
    assert!(offset_of!(Ppc32Context, fpr_ptr) == offsets::CTX_FPR_PTR as usize);
    assert!(offset_of!(Ppc32Context, fpscr_ptr) == offsets::CTX_FPSCR_PTR as usize);
    assert!(offset_of!(Ppc32Context, host) == offsets::CTX_HOST as usize);
    assert!(offset_of!(Ppc32Context, user) == offsets::CTX_USER as usize);
    assert!(offset_of!(Ppc32Context, gather_pipe_ptr) == offsets::CTX_GATHER_PIPE_PTR as usize);
    assert!(offset_of!(Ppc32Context, gather_pipe_base) == offsets::CTX_GATHER_PIPE_BASE as usize);
    assert!(offset_of!(Ppc32Context, gather_pipe_flush) == offsets::CTX_GATHER_PIPE_FLUSH as usize);
    assert!(offset_of!(Ppc32Context, gather_pipe_user) == offsets::CTX_GATHER_PIPE_USER as usize);
    assert!(offset_of!(Ppc32Context, _pad_fpr) == 344);
    assert!(offset_of!(Ppc32Context, fpr) == offsets::CTX_FPR_INLINE as usize);
    assert!(std::mem::size_of::<Ppc32Context>() == 864);

    assert!(offset_of!(Ppc32ExecContext, ctx) == 0);
    assert!(offset_of!(Ppc32ExecContext, scratch_fp) == offsets::SCRATCH_FP as usize);
    assert!(offset_of!(Ppc32ExecContext, scratch_fp) + 4 == offsets::HOST_MXCSR as usize);
    assert!(offset_of!(Ppc32ExecContext, scratch_fp) + 8 == offsets::HOST_FPCR as usize);
    assert!(offset_of!(Ppc32ExecContext, icache_ptr) == offsets::ICACHE_PTR as usize);
    assert!(offset_of!(Ppc32ExecContext, aot_enter_ptr) == offsets::AOT_ENTER_PTR as usize);
    assert!(offset_of!(Ppc32ExecContext, rx_base) == offsets::RX_BASE as usize);
    assert!(offset_of!(Ppc32ExecContext, loaded_ptr) == offsets::LOADED_PTR as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_slow_read8) == offsets::FN_SLOW_READ8 as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_slow_read16) == offsets::FN_SLOW_READ16 as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_slow_read32) == offsets::FN_SLOW_READ32 as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_slow_write8) == offsets::FN_SLOW_WRITE8 as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_slow_write16) == offsets::FN_SLOW_WRITE16 as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_slow_write32) == offsets::FN_SLOW_WRITE32 as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_lookup_body) == offsets::FN_LOOKUP_BODY as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_interpret) == offsets::FN_INTERPRET as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_ppc_helper) == offsets::FN_PPC_HELPER as usize);
    assert!(
        offset_of!(Ppc32ExecContext, fn_gather_pipe_flush)
            == offsets::FN_GATHER_PIPE_FLUSH as usize
    );
    assert!(offset_of!(Ppc32ExecContext, overrides) == offsets::OVERRIDES_BASE as usize);
    assert!(offset_of!(Ppc32ExecContext, plugin_state) == offsets::PLUGIN_STATE as usize);
    assert!(offset_of!(Ppc32ExecContext, stale_ptr) == offsets::STALE_PTR as usize);
    assert!(offset_of!(Ppc32ExecContext, ir_spill) == offsets::IR_SPILL as usize);
    assert!(offset_of!(Ppc32ExecContext, soft_fma_args) == offsets::SOFT_FMA_ARGS as usize);
    assert!(offset_of!(Ppc32ExecContext, enter_rsp) == offsets::ENTER_RSP as usize);
    assert!(offset_of!(Ppc32ExecContext, fn_fault_backpatch) == offsets::FN_FAULT_BACKPATCH as usize);
    assert!(offset_of!(Ppc32ExecContext, fastmem_ram_ranges) == offsets::FASTMEM_RAM_RANGES as usize);
    assert!(std::mem::size_of::<Ppc32ExecContext>() == 1712);
};

// ---------------------------------------------------------------------------
// Fast inline big-endian memory helpers (for overrides & runtime helpers)
// ---------------------------------------------------------------------------

/// Reads a guest `u8` through the page table, falling back to `Ppc32Host::read8`.
///
/// # Safety
/// `ctx.read_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_read8(ctx: &mut Ppc32Context, addr: u32) -> u8 {
    let page = unsafe { *ctx.read_pages.add((addr >> 12) as usize) };
    if !page.is_null() {
        return unsafe { *page.add((addr & 0xFFF) as usize) };
    }
    unsafe { ((*ctx.host).read8)(ctx, addr) }
}

/// Reads a big-endian guest `u16` through the page table, falling back to `Ppc32Host::read16`.
///
/// # Safety
/// `ctx.read_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_read16_be(ctx: &mut Ppc32Context, addr: u32) -> u16 {
    let page = unsafe { *ctx.read_pages.add((addr >> 12) as usize) };
    let off = (addr & 0xFFF) as usize;
    if !page.is_null() && off <= 0xFFE {
        return u16::from_be(unsafe { (page.add(off) as *const u16).read_unaligned() });
    }
    unsafe { ((*ctx.host).read16)(ctx, addr) }
}

/// Reads a big-endian guest `u32` through the page table, falling back to `Ppc32Host::read32`.
///
/// # Safety
/// `ctx.read_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_read32_be(ctx: &mut Ppc32Context, addr: u32) -> u32 {
    let page = unsafe { *ctx.read_pages.add((addr >> 12) as usize) };
    let off = (addr & 0xFFF) as usize;
    if !page.is_null() && off <= 0xFFC {
        return u32::from_be(unsafe { (page.add(off) as *const u32).read_unaligned() });
    }
    unsafe { ((*ctx.host).read32)(ctx, addr) }
}

/// GX write-gather pipe virtual page (`0xCC00_8000..0xCC00_9000`).
pub(crate) const GATHER_PIPE_PAGE: u32 = 0xCC00_8000;
/// Number of buffered bytes triggering a gather-pipe flush callback.
pub(crate) const GATHER_PIPE_FILL: usize = 32;

/// Attempts to service a big-endian write to the optional GX write-gather pipe
/// (`0xCC00_8000` page). Returns `true` if handled.
#[inline(always)]
unsafe fn try_gather_pipe_write(
    ctx: &mut Ppc32Context,
    addr: u32,
    size: usize,
    write_val: impl FnOnce(*mut u8),
) -> bool {
    if (addr & 0xFFFF_F000) != GATHER_PIPE_PAGE
        || ctx.gather_pipe_ptr.is_null()
        || ctx.gather_pipe_base.is_null()
    {
        return false;
    }
    let base = unsafe { *ctx.gather_pipe_base };
    let p = unsafe { *ctx.gather_pipe_ptr };
    if base.is_null() || p.is_null() {
        return false;
    }
    write_val(p);
    let next = unsafe { p.add(size) };
    unsafe { *ctx.gather_pipe_ptr = next };
    if (next as usize).wrapping_sub(base as usize) >= GATHER_PIPE_FILL {
        if let Some(flush) = ctx.gather_pipe_flush {
            unsafe { flush(ctx.gather_pipe_user) };
        }
    }
    true
}

/// Writes a guest `u8` through the page table, falling back to the optional
/// gather-pipe fast path and then `Ppc32Host::write8`.
///
/// # Safety
/// `ctx.write_pages` (when dereferenced for `addr >> 12`), optional gather-pipe
/// pointers (when non-null), and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_write8(ctx: &mut Ppc32Context, addr: u32, val: u8) {
    let page = unsafe { *ctx.write_pages.add((addr >> 12) as usize) };
    if !page.is_null() {
        unsafe { *page.add((addr & 0xFFF) as usize) = val };
    } else if !unsafe { try_gather_pipe_write(ctx, addr, 1, |p| *p = val) } {
        unsafe { ((*ctx.host).write8)(ctx, addr, val) };
    }
}

/// Writes a big-endian guest `u16` through the page table, falling back to the
/// optional gather-pipe fast path and then `Ppc32Host::write16`.
///
/// # Safety
/// `ctx.write_pages` (when dereferenced for `addr >> 12`), optional gather-pipe
/// pointers (when non-null), and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_write16_be(ctx: &mut Ppc32Context, addr: u32, val: u16) {
    let page = unsafe { *ctx.write_pages.add((addr >> 12) as usize) };
    let off = (addr & 0xFFF) as usize;
    if !page.is_null() && off <= 0xFFE {
        unsafe { (page.add(off) as *mut u16).write_unaligned(val.to_be()) };
    } else if !unsafe {
        try_gather_pipe_write(ctx, addr, 2, |p| (p as *mut u16).write_unaligned(val.to_be()))
    } {
        unsafe { ((*ctx.host).write16)(ctx, addr, val) };
    }
}

/// Writes a big-endian guest `u32` through the page table, falling back to the
/// optional gather-pipe fast path and then `Ppc32Host::write32`.
///
/// # Safety
/// `ctx.write_pages` (when dereferenced for `addr >> 12`), optional gather-pipe
/// pointers (when non-null), and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_write32_be(ctx: &mut Ppc32Context, addr: u32, val: u32) {
    let page = unsafe { *ctx.write_pages.add((addr >> 12) as usize) };
    let off = (addr & 0xFFF) as usize;
    if !page.is_null() && off <= 0xFFC {
        unsafe { (page.add(off) as *mut u32).write_unaligned(val.to_be()) };
    } else if !unsafe {
        try_gather_pipe_write(ctx, addr, 4, |p| (p as *mut u32).write_unaligned(val.to_be()))
    } {
        unsafe { ((*ctx.host).write32)(ctx, addr, val) };
    }
}
