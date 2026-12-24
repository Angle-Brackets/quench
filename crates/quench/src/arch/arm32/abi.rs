//! ARM32 guest execution context, host callback table, exit codes, field
//! offsets, and inline fast-path page-table memory helpers.
//!
//! [`Arm32Context`] and [`Arm32Host`] are console-neutral `#[repr(C)]` types
//! whose exact layout matches the 3DS static-recompilation context layout
//! (144-byte `Context` / 8-pointer `Host`), allowing downstream 3DS hosts to
//! bridge their execution context at zero cost inside a thin adapter crate with
//! compile-time `offset_of!` checks.

use std::ffi::c_void;
use std::mem::offset_of;

/// Guest continued normally / no pending exit.
pub const EXIT_NONE: u32 = 0;
/// Guest executed an `SVC` (supervisor call) instruction.
pub const EXIT_SVC: u32 = 1;
/// Guest execution budget expired.
pub const EXIT_BUDGET: u32 = 2;
/// Guest call stack exceeded [`RECOMP_DEPTH_LIMIT`] or requested unwind.
pub const EXIT_UNWIND: u32 = 3;

/// Maximum nested compiled-call depth before unwinding back to the host loop.
pub const RECOMP_DEPTH_LIMIT: u32 = 2048;

/// Generic guest function entry signature for ARM32 ABI compatibility.
pub type Arm32Code = unsafe extern "C" fn(*mut Arm32Context);

/// Slow-path memory, interpreter fallback, and target lookup callbacks supplied by the host.
#[repr(C)]
pub struct Arm32Host {
    pub read8: unsafe extern "C" fn(*mut Arm32Context, u32) -> u8,
    pub read16: unsafe extern "C" fn(*mut Arm32Context, u32) -> u16,
    pub read32: unsafe extern "C" fn(*mut Arm32Context, u32) -> u32,
    pub write8: unsafe extern "C" fn(*mut Arm32Context, u32, u8),
    pub write16: unsafe extern "C" fn(*mut Arm32Context, u32, u16),
    pub write32: unsafe extern "C" fn(*mut Arm32Context, u32, u32),
    pub interpret: unsafe extern "C" fn(*mut Arm32Context, u32, u32),
    pub lookup: unsafe extern "C" fn(*mut Arm32Context, u32) -> Option<Arm32Code>,
}

/// Guest ARM32 CPU register & runtime state block stored at offset `0` of
/// [`crate::runtime::ExecContext`].
#[repr(C)]
pub struct Arm32Context {
    pub r: [u32; 16],
    pub n: u8,
    pub z: u8,
    pub c: u8,
    pub v: u8,
    pub q: u8,
    pub thumb: u8,
    pub ge: u8,
    pub exclusive: u8,
    pub budget: i32,
    pub exit: u32,
    pub svc: u32,
    pub depth: u32,
    pub exclusive_address: u32,
    pub tls: u32,
    pub read_pages: *const *mut u8,
    pub write_pages: *const *mut u8,
    pub vfp: *mut u32,
    pub fpscr: *mut u32,
    pub host: *const Arm32Host,
    pub user: *mut c_void,
}

/// Fixed byte offsets inside [`crate::runtime::ExecContext`] and [`Arm32Context`]
/// used directly by the `x86_64` and `aarch64` code emitters.
pub mod offsets {
    pub const CTX_R0: u16 = 0;
    pub const CTX_N: u16 = 64;
    pub const CTX_Z: u16 = 65;
    pub const CTX_C: u16 = 66;
    pub const CTX_V: u16 = 67;
    pub const CTX_Q: u16 = 68;
    pub const CTX_THUMB: u16 = 69;
    pub const CTX_GE: u16 = 70;
    pub const CTX_EXCLUSIVE: u16 = 71;
    pub const CTX_BUDGET: u16 = 72;
    pub const CTX_EXIT: u16 = 76;
    pub const CTX_SVC: u16 = 80;
    pub const CTX_DEPTH: u16 = 84;
    pub const CTX_EXCL_ADDR: u16 = 88;
    pub const CTX_TLS: u16 = 92;
    pub const CTX_READ_PAGES: u16 = 96;
    pub const CTX_WRITE_PAGES: u16 = 104;
    pub const CTX_VFP: u16 = 112;
    pub const CTX_FPSCR: u16 = 120;
    pub const SCRATCH_FP: i16 = 144;
    pub const HOST_MXCSR: i16 = 148;
    pub const HOST_FPCR: u16 = 152;
    pub const ICACHE_PTR: u16 = 160;
    pub const AOT_ENTER_PTR: u16 = 168;
    pub const RX_BASE: u16 = 176;
    pub const LOADED_PTR: u16 = 184;
    pub const FN_SLOW_READ8: u16 = 192;
    pub const FN_SLOW_READ16: u16 = 200;
    pub const FN_SLOW_READ32: u16 = 208;
    pub const FN_SLOW_WRITE8: u16 = 216;
    pub const FN_SLOW_WRITE16: u16 = 224;
    pub const FN_SLOW_WRITE32: u16 = 232;
    pub const FN_LOOKUP_BODY: u16 = 240;
    pub const FN_INTERPRET: u16 = 248;
    pub const FN_MEDIA_PARALLEL: u16 = 256;
    pub const FN_VFP_VECTOR: u16 = 264;
    pub const FN_VFP_TO_INT: u16 = 272;
    pub const OVERRIDES_BASE: u16 = 280;
    pub const STALE_PTR: u16 = 824;
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(offset_of!(Arm32Context, r) == offsets::CTX_R0 as usize);
    assert!(offset_of!(Arm32Context, n) == offsets::CTX_N as usize);
    assert!(offset_of!(Arm32Context, z) == offsets::CTX_Z as usize);
    assert!(offset_of!(Arm32Context, c) == offsets::CTX_C as usize);
    assert!(offset_of!(Arm32Context, v) == offsets::CTX_V as usize);
    assert!(offset_of!(Arm32Context, q) == offsets::CTX_Q as usize);
    assert!(offset_of!(Arm32Context, thumb) == offsets::CTX_THUMB as usize);
    assert!(offset_of!(Arm32Context, ge) == offsets::CTX_GE as usize);
    assert!(offset_of!(Arm32Context, exclusive) == offsets::CTX_EXCLUSIVE as usize);
    assert!(offset_of!(Arm32Context, budget) == offsets::CTX_BUDGET as usize);
    assert!(offset_of!(Arm32Context, exit) == offsets::CTX_EXIT as usize);
    assert!(offset_of!(Arm32Context, svc) == offsets::CTX_SVC as usize);
    assert!(offset_of!(Arm32Context, depth) == offsets::CTX_DEPTH as usize);
    assert!(offset_of!(Arm32Context, exclusive_address) == offsets::CTX_EXCL_ADDR as usize);
    assert!(offset_of!(Arm32Context, tls) == offsets::CTX_TLS as usize);
    assert!(offset_of!(Arm32Context, read_pages) == offsets::CTX_READ_PAGES as usize);
    assert!(offset_of!(Arm32Context, write_pages) == offsets::CTX_WRITE_PAGES as usize);
    assert!(offset_of!(Arm32Context, vfp) == offsets::CTX_VFP as usize);
    assert!(offset_of!(Arm32Context, fpscr) == offsets::CTX_FPSCR as usize);
    assert!(std::mem::size_of::<Arm32Context>() == 144);
};

// ---------------------------------------------------------------------------
// Fast inline memory helpers (for native Rust overrides & runtime helpers)
// ---------------------------------------------------------------------------

/// Reads a guest `u8` through the page table, falling back to `Arm32Host::read8`.
///
/// # Safety
/// `ctx.read_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_read8(ctx: &mut Arm32Context, addr: u32) -> u8 {
    let page = unsafe { *ctx.read_pages.add((addr >> 12) as usize) };
    if !page.is_null() {
        return unsafe { *page.add((addr & 0xFFF) as usize) };
    }
    unsafe { ((*ctx.host).read8)(ctx, addr) }
}

/// Reads a little-endian guest `u16` through the page table, falling back to `Arm32Host::read16`.
///
/// # Safety
/// `ctx.read_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_read16(ctx: &mut Arm32Context, addr: u32) -> u16 {
    let page = unsafe { *ctx.read_pages.add((addr >> 12) as usize) };
    let off = (addr & 0xFFF) as usize;
    if !page.is_null() && off <= 0xFFE {
        return unsafe { (page.add(off) as *const u16).read_unaligned() }.to_le();
    }
    unsafe { ((*ctx.host).read16)(ctx, addr) }
}

/// Reads a little-endian guest `u32` through the page table, falling back to `Arm32Host::read32`.
///
/// # Safety
/// `ctx.read_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_read32(ctx: &mut Arm32Context, addr: u32) -> u32 {
    let page = unsafe { *ctx.read_pages.add((addr >> 12) as usize) };
    let off = (addr & 0xFFF) as usize;
    if !page.is_null() && off <= 0xFFC {
        return unsafe { (page.add(off) as *const u32).read_unaligned() }.to_le();
    }
    unsafe { ((*ctx.host).read32)(ctx, addr) }
}

/// Writes a guest `u8` through the page table, falling back to `Arm32Host::write8`.
///
/// # Safety
/// `ctx.write_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_write8(ctx: &mut Arm32Context, addr: u32, val: u8) {
    let page = unsafe { *ctx.write_pages.add((addr >> 12) as usize) };
    if !page.is_null() {
        unsafe { *page.add((addr & 0xFFF) as usize) = val };
    } else {
        unsafe { ((*ctx.host).write8)(ctx, addr, val) };
    }
}

/// Writes a little-endian guest `u16` through the page table, falling back to `Arm32Host::write16`.
///
/// # Safety
/// `ctx.write_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_write16(ctx: &mut Arm32Context, addr: u32, val: u16) {
    let page = unsafe { *ctx.write_pages.add((addr >> 12) as usize) };
    let off = (addr & 0xFFF) as usize;
    if !page.is_null() && off <= 0xFFE {
        unsafe { (page.add(off) as *mut u16).write_unaligned(val.to_le()) };
    } else {
        unsafe { ((*ctx.host).write16)(ctx, addr, val) };
    }
}

/// Writes a little-endian guest `u32` through the page table, falling back to `Arm32Host::write32`.
///
/// # Safety
/// `ctx.write_pages` (when dereferenced for `addr >> 12`) and `ctx.host` must be valid.
#[inline(always)]
pub unsafe fn mem_write32(ctx: &mut Arm32Context, addr: u32, val: u32) {
    let page = unsafe { *ctx.write_pages.add((addr >> 12) as usize) };
    let off = (addr & 0xFFF) as usize;
    if !page.is_null() && off <= 0xFFC {
        unsafe { (page.add(off) as *mut u32).write_unaligned(val.to_le()) };
    } else {
        unsafe { ((*ctx.host).write32)(ctx, addr, val) };
    }
}
