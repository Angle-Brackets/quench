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
/// Guest hit an undefined instruction, unimplemented fallback, or trapped slow-path access.
pub const EXIT_UNDEF: u32 = 4;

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

/// Default interpreter fallback that records `addr` in `r[15]`, `opcode` in
/// `svc`, and sets `exit` to [`EXIT_UNDEF`].
///
/// # Safety
/// `ctx` must be a valid, writable pointer to an [`Arm32Context`].
pub unsafe extern "C" fn default_interpret(ctx: *mut Arm32Context, addr: u32, opcode: u32) {
    unsafe {
        (*ctx).r[15] = addr;
        (*ctx).svc = opcode;
        (*ctx).exit = EXIT_UNDEF;
    }
}

/// Default indirect-target lookup callback returning `None`.
///
/// # Safety
/// Marked `unsafe` to match the [`Arm32Host::lookup`] callback signature;
/// neither argument is dereferenced.
pub unsafe extern "C" fn default_lookup(_ctx: *mut Arm32Context, _key: u32) -> Option<Arm32Code> {
    None
}

unsafe extern "C" fn trap_read8(ctx: *mut Arm32Context, addr: u32) -> u8 {
    unsafe {
        (*ctx).r[15] = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
    0
}

unsafe extern "C" fn trap_read16(ctx: *mut Arm32Context, addr: u32) -> u16 {
    unsafe {
        (*ctx).r[15] = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
    0
}

unsafe extern "C" fn trap_read32(ctx: *mut Arm32Context, addr: u32) -> u32 {
    unsafe {
        (*ctx).r[15] = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
    0
}

unsafe extern "C" fn trap_write8(ctx: *mut Arm32Context, addr: u32, _val: u8) {
    unsafe {
        (*ctx).r[15] = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
}

unsafe extern "C" fn trap_write16(ctx: *mut Arm32Context, addr: u32, _val: u16) {
    unsafe {
        (*ctx).r[15] = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
}

unsafe extern "C" fn trap_write32(ctx: *mut Arm32Context, addr: u32, _val: u32) {
    unsafe {
        (*ctx).r[15] = addr;
        (*ctx).exit = EXIT_UNDEF;
    }
}

impl Arm32Host {
    /// Builds a host table with caller-supplied slow-path memory callbacks and
    /// [`default_interpret`] / [`default_lookup`].
    pub const fn minimal(
        read8: unsafe extern "C" fn(*mut Arm32Context, u32) -> u8,
        read16: unsafe extern "C" fn(*mut Arm32Context, u32) -> u16,
        read32: unsafe extern "C" fn(*mut Arm32Context, u32) -> u32,
        write8: unsafe extern "C" fn(*mut Arm32Context, u32, u8),
        write16: unsafe extern "C" fn(*mut Arm32Context, u32, u16),
        write32: unsafe extern "C" fn(*mut Arm32Context, u32, u32),
    ) -> Self {
        Self {
            read8,
            read16,
            read32,
            write8,
            write16,
            write32,
            interpret: default_interpret,
            lookup: default_lookup,
        }
    }

    /// Builds a host table for pure `Fastmem` execution where slow-path memory
    /// callbacks are unreachable.
    ///
    /// Slow-path traps record `r[15] = addr`, set `exit = EXIT_UNDEF`, and
    /// return `0`, deferred until the next unwind check (not a synchronous
    /// `PageTable` fault abort).
    pub const fn fastmem_only() -> Self {
        Self {
            read8: trap_read8,
            read16: trap_read16,
            read32: trap_read32,
            write8: trap_write8,
            write16: trap_write16,
            write32: trap_write32,
            interpret: default_interpret,
            lookup: default_lookup,
        }
    }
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
    pub const IR_SPILL: u16 = 832;
    pub const FN_FAULT_BACKPATCH: u16 = 896;
    pub const FASTMEM_RAM_RANGES: u16 = 904;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn zeroed_ctx(host: &Arm32Host) -> Arm32Context {
        Arm32Context {
            r: [0; 16],
            n: 0,
            z: 0,
            c: 0,
            v: 0,
            q: 0,
            thumb: 0,
            ge: 0,
            exclusive: 0,
            budget: 0,
            exit: EXIT_NONE,
            svc: 0,
            depth: 0,
            exclusive_address: 0,
            tls: 0,
            read_pages: core::ptr::null(),
            write_pages: core::ptr::null(),
            vfp: core::ptr::null_mut(),
            fpscr: core::ptr::null_mut(),
            host,
            user: core::ptr::null_mut(),
        }
    }

    unsafe extern "C" fn dummy_r8(_ctx: *mut Arm32Context, _addr: u32) -> u8 {
        0x11
    }
    unsafe extern "C" fn dummy_r16(_ctx: *mut Arm32Context, _addr: u32) -> u16 {
        0x2222
    }
    unsafe extern "C" fn dummy_r32(_ctx: *mut Arm32Context, _addr: u32) -> u32 {
        0x3333_3333
    }
    unsafe extern "C" fn dummy_w8(ctx: *mut Arm32Context, addr: u32, val: u8) {
        unsafe {
            (*ctx).r[0] = addr;
            (*ctx).r[1] = val as u32;
        }
    }
    unsafe extern "C" fn dummy_w16(ctx: *mut Arm32Context, addr: u32, val: u16) {
        unsafe {
            (*ctx).r[2] = addr;
            (*ctx).r[3] = val as u32;
        }
    }
    unsafe extern "C" fn dummy_w32(ctx: *mut Arm32Context, addr: u32, val: u32) {
        unsafe {
            (*ctx).r[4] = addr;
            (*ctx).r[5] = val;
        }
    }

    #[test]
    fn context_layout_and_exit_undef() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<Arm32Context>(), 144);
        assert_eq!(EXIT_NONE, 0);
        assert_eq!(EXIT_SVC, 1);
        assert_eq!(EXIT_BUDGET, 2);
        assert_eq!(EXIT_UNWIND, 3);
        assert_eq!(EXIT_UNDEF, 4);
    }

    #[test]
    fn default_callbacks_and_minimal_host() {
        let host = Arm32Host::minimal(
            dummy_r8, dummy_r16, dummy_r32, dummy_w8, dummy_w16, dummy_w32,
        );
        let mut ctx = zeroed_ctx(&host);
        unsafe {
            assert_eq!((host.read8)(&mut ctx, 1), 0x11);
            assert_eq!((host.read16)(&mut ctx, 2), 0x2222);
            assert_eq!((host.read32)(&mut ctx, 3), 0x3333_3333);
            (host.write8)(&mut ctx, 0x10, 0xAA);
            (host.write16)(&mut ctx, 0x20, 0xBBBB);
            (host.write32)(&mut ctx, 0x30, 0xCCCC_DDDD);
            assert_eq!(ctx.r[0..6], [0x10, 0xAA, 0x20, 0xBBBB, 0x30, 0xCCCC_DDDD]);

            assert!((host.lookup)(&mut ctx, 0x1000).is_none());
            (host.interpret)(&mut ctx, 0x0010_0044, 0xE7F0_00F0);
        }
        assert_eq!(ctx.r[15], 0x0010_0044);
        assert_eq!(ctx.svc, 0xE7F0_00F0);
        assert_eq!(ctx.exit, EXIT_UNDEF);
    }

    #[test]
    fn fastmem_only_traps_slow_path_callbacks() {
        let host = Arm32Host::fastmem_only();
        let mut ctx = zeroed_ctx(&host);
        unsafe {
            assert_eq!((host.read8)(&mut ctx, 0x1001), 0);
            assert_eq!((ctx.r[15], ctx.exit), (0x1001, EXIT_UNDEF));
            ctx.exit = EXIT_NONE;

            assert_eq!((host.read16)(&mut ctx, 0x1002), 0);
            assert_eq!((ctx.r[15], ctx.exit), (0x1002, EXIT_UNDEF));
            ctx.exit = EXIT_NONE;

            assert_eq!((host.read32)(&mut ctx, 0x1004), 0);
            assert_eq!((ctx.r[15], ctx.exit), (0x1004, EXIT_UNDEF));
            ctx.exit = EXIT_NONE;

            (host.write8)(&mut ctx, 0x2001, 0x12);
            assert_eq!((ctx.r[15], ctx.exit), (0x2001, EXIT_UNDEF));
            ctx.exit = EXIT_NONE;

            (host.write16)(&mut ctx, 0x2002, 0x1234);
            assert_eq!((ctx.r[15], ctx.exit), (0x2002, EXIT_UNDEF));
            ctx.exit = EXIT_NONE;

            (host.write32)(&mut ctx, 0x2004, 0x1234_5678);
            assert_eq!((ctx.r[15], ctx.exit), (0x2004, EXIT_UNDEF));

            assert!((host.lookup)(&mut ctx, 0x4000).is_none());
            (host.interpret)(&mut ctx, 0x3000, 0xDEADBEEF);
            assert_eq!((ctx.r[15], ctx.svc, ctx.exit), (0x3000, 0xDEADBEEF, EXIT_UNDEF));
        }
    }
}
