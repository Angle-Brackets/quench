//! Runtime execution context, loaded executable module, inline indirect-branch
//! cache, native Rust override hook table, and staleness checking.

use std::cell::{Cell, UnsafeCell};
use std::io::Read;
use std::mem::offset_of;

use crate::arch::arm32::abi::{offsets, Arm32Context, EXIT_UNWIND, RECOMP_DEPTH_LIMIT};
use crate::arch::arm32::helpers::{
    do_interpret, lookup_body, media_parallel_helper, slow_read16, slow_read32, slow_read8,
    slow_write16, slow_write32, slow_write8, vfp_to_int_helper, vfp_vector_helper,
};
use crate::arch::ppc32::abi::{Ppc32Context, Ppc32ExecContext, Ppc32OverrideFn};
use crate::arch::ppc32::helpers::{
    ppc_do_interpret, ppc_gather_pipe_flush, ppc_helper, ppc_lookup_body, ppc_slow_read16,
    ppc_slow_read32, ppc_slow_read8, ppc_slow_write16, ppc_slow_write32, ppc_slow_write8,
};
#[cfg(not(target_os = "horizon"))]
use crate::backend::abi::ContextOffsets;
#[cfg(not(target_os = "horizon"))]
use crate::backend::{rt_a64, rt_x64};
use crate::arch::GuestArch;
use crate::backend::HostArch;
use crate::binary::{CodeHash, OriginData, NO_ORIGIN};
use cache::MAX_ORIGIN_SPAN_BYTES;

pub mod cache;
pub mod exec_buf;
pub mod fastmem;
pub mod fault;
pub mod jit_slab;
pub mod lazy;

pub use cache::{
    CacheHeader, CompiledImage, CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM_FAULT,
    CACHE_FLAG_FASTMEM_MASKED, CACHE_FLAG_KNOWN_MASK, CACHE_FLAG_NO_BUDGET, CACHE_FLAG_NO_STALE,
    CACHE_FLAG_NO_VERIFY_RET, CACHE_FLAG_PPC_MSR_FP, CACHE_FLAG_X64_FMA3, CACHE_MAGIC,
    FORMAT_VERSION,
};
pub use exec_buf::ExecBuffer;
#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
pub use fastmem::FastmemArena;
use fault::fault_backpatch_helper;
pub use fault::{fault_stats, FaultEntry, FaultStats};
pub use jit_slab::{JitSlab, DEFAULT_SLAB_BYTES, MAX_SLAB_BYTES};
pub use lazy::{
    CodeReader, LazyConfig, LazyStats, DEFAULT_MAX_INSNS_PER_FN, DEFAULT_MAX_SLABS,
    DEFAULT_MAX_SPAN_BYTES, MAX_LAZY_SPAN_BYTES, MAX_TOTAL_SLAB_BYTES,
};
use lazy::{LazyLookup, LazyRuntime};

/// Native Rust function override signature invoked from compiled machine code.
#[cfg(target_arch = "x86_64")]
pub type OverrideFn = unsafe extern "sysv64" fn(*mut ExecContext, *const u8);
/// Native Rust function override signature invoked from compiled machine code.
#[cfg(not(target_arch = "x86_64"))]
pub type OverrideFn = unsafe extern "C" fn(*mut ExecContext, *const u8);

/// Opaque game/host-specific state block carried inside [`ExecContext`] and [`LoadedModule`].
#[repr(C, align(8))]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct PluginState(pub [u64; 4]);

/// Maximum number of simultaneous native override hook slots per loaded module.
pub const MAX_OVERRIDES: usize = 64;

/// Number of direct-mapped entries in the per-module indirect-branch cache.
pub const ICACHE_SLOTS: usize = 8192;

/// Guest memory access strategy emitted by the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MemoryMode {
    /// Two-level software page table with slow-path fallback helpers.
    #[default]
    PageTable,
    /// Direct 4 GiB virtual fastmem arena (optionally masking guest addresses).
    ///
    /// With `mask: Some(m)`, unaligned multi-byte scalar accesses mask only the
    /// start address and require at least 4 trailing mapped or guard bytes past
    /// `m + 1` (while `LDM`/`STM`/`VLDM`/`VSTM` wrap per-word).
    Fastmem { mask: Option<u32> },
    /// Unmasked 4 GiB virtual fastmem arena with OS fault-handled slow-path stubs
    /// for unmapped MMIO, page-straddling accesses, and PPC32 GX gather pipe writes.
    FaultFastmem,
}

/// Compilation knobs controlling target backend, optimizations, and threading.
#[derive(Debug, Clone, Copy)]
pub struct CompileOptions {
    /// Target host backend (`HostArch::native()` by default).
    pub target: HostArch,
    /// Fold PC-relative loads from immutable `.text` literal pools into immediate moves.
    pub fold_text_literals: bool,
    /// Emit `FPSCR.LEN != 0` short-vector checks on ARM VFPv2 arithmetic.
    pub emit_vfp_vectors: bool,
    /// Optional worker thread count (`None` uses the platform default).
    pub threads: Option<usize>,
    /// Guest memory access lowering mode (`MemoryMode::PageTable` by default).
    pub memory_mode: MemoryMode,
    /// Emit cooperative cycle-budget checks on back-edges and call sites.
    pub emit_budget_checks: bool,
    /// Verify guest return PC matches the caller return site on indirect returns.
    pub verify_return_pc: bool,
    /// Emit per-function entry stale checks for direct AOT-to-AOT calls.
    pub emit_stale_checks: bool,
    /// Emit hardware VEX FMA3 instructions for PPC32 fused multiply-add on `x86_64`
    /// (falls back to the pure-Rust exact software FMA helper when `false`).
    pub use_x64_fma3: bool,
    /// Emit per-block `MSR.FP` (`0x2000`) availability checks on PPC32 FP/PS/FPSCR ops
    /// (traps to `Ppc32Host::interpret` when `MSR.FP == 0`).
    pub check_ppc_msr_fp: bool,
}

fn default_use_x64_fma3(target: HostArch) -> bool {
    if target != HostArch::X86_64 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl Default for CompileOptions {
    fn default() -> Self {
        let target = HostArch::native().unwrap_or(HostArch::X86_64);
        Self {
            target,
            fold_text_literals: true,
            emit_vfp_vectors: true,
            threads: None,
            memory_mode: MemoryMode::PageTable,
            emit_budget_checks: true,
            verify_return_pc: true,
            emit_stale_checks: true,
            use_x64_fma3: default_use_x64_fma3(target),
            check_ppc_msr_fp: false,
        }
    }
}

impl CompileOptions {
    /// Computes the `QUENCH01` header flags corresponding to these options.
    pub fn cache_flags(&self) -> u16 {
        let mut flags = 0u16;
        match self.memory_mode {
            MemoryMode::PageTable => {}
            MemoryMode::Fastmem { mask } => {
                flags |= CACHE_FLAG_FASTMEM;
                if mask.is_some() {
                    flags |= CACHE_FLAG_FASTMEM_MASKED;
                }
            }
            MemoryMode::FaultFastmem => {
                flags |= CACHE_FLAG_FASTMEM | CACHE_FLAG_FASTMEM_FAULT;
            }
        }
        if !self.emit_budget_checks {
            flags |= CACHE_FLAG_NO_BUDGET;
        }
        if !self.verify_return_pc {
            flags |= CACHE_FLAG_NO_VERIFY_RET;
        }
        if !self.emit_stale_checks {
            flags |= CACHE_FLAG_NO_STALE;
        }
        flags
    }

    /// Computes guest-specific `QUENCH01` header flags (adds [`CACHE_FLAG_X64_FMA3`]
    /// only for PPC32 targeting `x86_64` with `use_x64_fma3 == true`, and
    /// [`CACHE_FLAG_PPC_MSR_FP`] when `check_ppc_msr_fp == true` on PPC32).
    pub(crate) fn cache_flags_for(&self, guest: GuestArch) -> u16 {
        let mut flags = self.cache_flags();
        if guest == GuestArch::Ppc32 {
            if self.target == HostArch::X86_64 && self.use_x64_fma3 {
                flags |= CACHE_FLAG_X64_FMA3;
            }
            if self.check_ppc_msr_fp {
                flags |= CACHE_FLAG_PPC_MSR_FP;
            }
        }
        flags
    }

    /// Aggressive native-host configuration using a 4 GiB fastmem arena with
    /// budget checks, return-PC verification, entry stale checks, and VFP
    /// short-vector checks disabled.
    ///
    /// Assumes AAPCS caller behavior: return CPSR flags are unspecified and
    /// `r[15]`/`thumb` are not updated on normal return when `verify_return_pc == false`.
    /// Direct AOT-to-AOT calls omit entry stale checks when `emit_stale_checks == false`
    /// (indirect lookups still honor staleness).
    pub fn turbo_fastmem(mask: Option<u32>) -> Self {
        let target = HostArch::native().unwrap_or(HostArch::X86_64);
        Self {
            target,
            fold_text_literals: true,
            emit_vfp_vectors: false,
            threads: None,
            memory_mode: MemoryMode::Fastmem { mask },
            emit_budget_checks: false,
            verify_return_pc: false,
            emit_stale_checks: false,
            use_x64_fma3: default_use_x64_fma3(target),
            check_ppc_msr_fp: false,
        }
    }

    /// Default configuration using [`MemoryMode::FaultFastmem`] (zero hot-path bounds checks,
    /// OS signal/VEH fallback for MMIO, page-straddling accesses, and GX gather pipe).
    pub fn fault_fastmem() -> Self {
        Self {
            memory_mode: MemoryMode::FaultFastmem,
            ..Self::default()
        }
    }

    /// Aggressive native-host configuration combining [`MemoryMode::FaultFastmem`] with
    /// budget checks, return-PC verification, entry stale checks, and VFP short-vector checks
    /// disabled.
    pub fn turbo_fault_fastmem() -> Self {
        Self {
            memory_mode: MemoryMode::FaultFastmem,
            ..Self::turbo_fastmem(None)
        }
    }
}

/// Direct-mapped indirect-branch cache entry (`guest_pc | thumb` -> native RX address).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ICacheSlot {
    pub key: u64,
    pub rx_body: u64,
}

impl Default for ICacheSlot {
    fn default() -> Self {
        Self {
            key: u64::MAX,
            rx_body: 0,
        }
    }
}

#[inline(always)]
pub fn icache_slot(address: u32) -> usize {
    (address.wrapping_mul(0x9E37_79B1) >> (32 - ICACHE_SLOTS.trailing_zeros())) as usize
}

/// Full runtime execution context pointed to by `rbx` (`x86_64`) or `x19` (`aarch64`).
/// Field 0 (`offset 0`) is [`Arm32Context`] so the pointer is also a valid `*mut Arm32Context`.
#[repr(C)]
pub struct ExecContext {
    pub ctx: Arm32Context,                 // 0..144
    pub scratch_fp: [u32; 4],              // 144..160
    pub icache_ptr: *mut ICacheSlot,       // 160
    pub aot_enter_ptr: usize,              // 168
    pub rx_base: *const u8,                // 176
    pub loaded_ptr: *const LoadedModule,   // 184
    pub fn_slow_read8: usize,              // 192
    pub fn_slow_read16: usize,             // 200
    pub fn_slow_read32: usize,             // 208
    pub fn_slow_write8: usize,             // 216
    pub fn_slow_write16: usize,            // 224
    pub fn_slow_write32: usize,            // 232
    pub fn_lookup_body: usize,             // 240
    pub fn_interpret: usize,               // 248
    pub fn_media_parallel: usize,          // 256
    pub fn_vfp_vector: usize,              // 264
    pub fn_vfp_to_int: usize,              // 272
    pub overrides: [usize; MAX_OVERRIDES], // 280..792
    pub plugin_state: PluginState,         // 792..824
    pub stale_ptr: *const u8,              // 824..832
    pub ir_spill: [u64; 8],                // 832..896
    pub fn_fault_backpatch: usize,         // 896..904
    pub fastmem_ram_ranges: [(u32, u32); 4], // 904..936
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(offset_of!(ExecContext, ctx) == 0);
    assert!(offset_of!(ExecContext, scratch_fp) == offsets::SCRATCH_FP as usize);
    assert!(offset_of!(ExecContext, scratch_fp) + 4 == offsets::HOST_MXCSR as usize);
    assert!(offset_of!(ExecContext, scratch_fp) + 8 == offsets::HOST_FPCR as usize);
    assert!(offset_of!(ExecContext, icache_ptr) == offsets::ICACHE_PTR as usize);
    assert!(offset_of!(ExecContext, aot_enter_ptr) == offsets::AOT_ENTER_PTR as usize);
    assert!(offset_of!(ExecContext, rx_base) == offsets::RX_BASE as usize);
    assert!(offset_of!(ExecContext, loaded_ptr) == offsets::LOADED_PTR as usize);
    assert!(offset_of!(ExecContext, fn_slow_read8) == offsets::FN_SLOW_READ8 as usize);
    assert!(offset_of!(ExecContext, fn_slow_read16) == offsets::FN_SLOW_READ16 as usize);
    assert!(offset_of!(ExecContext, fn_slow_read32) == offsets::FN_SLOW_READ32 as usize);
    assert!(offset_of!(ExecContext, fn_slow_write8) == offsets::FN_SLOW_WRITE8 as usize);
    assert!(offset_of!(ExecContext, fn_slow_write16) == offsets::FN_SLOW_WRITE16 as usize);
    assert!(offset_of!(ExecContext, fn_slow_write32) == offsets::FN_SLOW_WRITE32 as usize);
    assert!(offset_of!(ExecContext, fn_lookup_body) == offsets::FN_LOOKUP_BODY as usize);
    assert!(offset_of!(ExecContext, fn_interpret) == offsets::FN_INTERPRET as usize);
    assert!(offset_of!(ExecContext, fn_media_parallel) == offsets::FN_MEDIA_PARALLEL as usize);
    assert!(offset_of!(ExecContext, fn_vfp_vector) == offsets::FN_VFP_VECTOR as usize);
    assert!(offset_of!(ExecContext, fn_vfp_to_int) == offsets::FN_VFP_TO_INT as usize);
    assert!(offset_of!(ExecContext, overrides) == offsets::OVERRIDES_BASE as usize);
    assert!(offset_of!(ExecContext, stale_ptr) == offsets::STALE_PTR as usize);
    assert!(offset_of!(ExecContext, ir_spill) == offsets::IR_SPILL as usize);
    assert!(offset_of!(ExecContext, fn_fault_backpatch) == offsets::FN_FAULT_BACKPATCH as usize);
    assert!(offset_of!(ExecContext, fastmem_ram_ranges) == offsets::FASTMEM_RAM_RANGES as usize);
};

/// Invokes the original compiled guest function body from inside a native Rust
/// [`OverrideFn`], enforcing [`RECOMP_DEPTH_LIMIT`].
///
/// Returns `true` if the original function returned normally (`ctx.exit == 0`),
/// or `false` if it exited early (SVC, budget, or unwind).
///
/// # Safety
/// `ec` must be the live [`ExecContext`] passed to the override hook, and
/// `orig_body` must be the non-null original body pointer passed alongside it.
#[inline]
pub unsafe fn call_original(
    ec: *mut ExecContext,
    orig_body: *const u8,
    guest_pc: u32,
    thumb: bool,
) -> bool {
    let ctx_ref = unsafe { &mut *ec };
    ctx_ref.ctx.r[15] = guest_pc;
    ctx_ref.ctx.thumb = thumb as u8;
    ctx_ref.ctx.depth = ctx_ref.ctx.depth.saturating_add(1);
    if ctx_ref.ctx.depth > RECOMP_DEPTH_LIMIT {
        ctx_ref.ctx.depth -= 1;
        ctx_ref.ctx.exit = EXIT_UNWIND;
        return false;
    }
    let enter: OverrideFn = unsafe { std::mem::transmute(ctx_ref.aot_enter_ptr) };
    unsafe { enter(ec, orig_body) };
    let ctx_ref = unsafe { &mut *ec };
    ctx_ref.ctx.depth = ctx_ref.ctx.depth.saturating_sub(1);
    ctx_ref.ctx.exit == 0
}

/// Invokes the original compiled PPC32 guest function body from inside a native
/// Rust [`Ppc32OverrideFn`], enforcing [`RECOMP_DEPTH_LIMIT`].
///
/// Returns `true` if the original function returned normally (`ctx.exit == 0`),
/// or `false` if it exited early (SC, budget, or unwind).
///
/// # Safety
/// `ec` must be the live [`Ppc32ExecContext`] passed to the override hook, and
/// `orig_body` must be the non-null original body pointer passed alongside it.
#[inline]
pub unsafe fn call_original_ppc32(
    ec: *mut Ppc32ExecContext,
    orig_body: *const u8,
    guest_pc: u32,
) -> bool {
    let ctx_ref = unsafe { &mut *ec };
    ctx_ref.ctx.pc = guest_pc;
    ctx_ref.ctx.depth = ctx_ref.ctx.depth.saturating_add(1);
    if ctx_ref.ctx.depth > RECOMP_DEPTH_LIMIT {
        ctx_ref.ctx.depth -= 1;
        ctx_ref.ctx.exit = EXIT_UNWIND;
        return false;
    }
    let enter: Ppc32OverrideFn = unsafe { std::mem::transmute(ctx_ref.aot_enter_ptr) };
    unsafe { enter(ec, orig_body) };
    let ctx_ref = unsafe { &mut *ec };
    ctx_ref.ctx.depth = ctx_ref.ctx.depth.saturating_sub(1);
    ctx_ref.ctx.exit == 0
}

/// An executable compiled module loaded into host memory with its lookup table,
/// inline icache, override hook table, and origin staleness flags.
pub struct LoadedModule {
    guest_arch: GuestArch,
    host_arch: HostArch,
    flags: u16,
    fastmem_mask: Option<u32>,
    fastmem_ram_ranges: [(u32, u32); 4],
    pub program_id: u64,
    pub text_hash: u64,
    enter_offset: u32,
    // Declared BEFORE `exec` so Rust drops and unregisters the fault region
    // before `exec` unmaps the executable memory.
    #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
    fault_region: Option<fault::FaultRegionGuard>,
    exec: ExecBuffer,
    pub entries: Vec<(u32, u32)>,
    pub origins: OriginData,
    stale: Vec<u8>,
    any_stale: bool,
    // Raw pointer to a heap-allocated `[ICacheSlot; ICACHE_SLOTS]` so we never
    // form `&mut Box<...>` or `&mut [ICacheSlot]` aliasing `ExecContext::icache_ptr`.
    icache: *mut ICacheSlot,
    has_negative_icache: Cell<bool>,
    override_keys: Vec<u32>,
    overrides: [usize; MAX_OVERRIDES],
    plugin_state: UnsafeCell<PluginState>,
    enter_depth: Cell<u32>,
    lazy: LazyRuntime,
}

// SAFETY: `LoadedModule` is accessed exclusively on the emulated CPU thread during `enter()`.
unsafe impl Send for LoadedModule {}

impl Drop for LoadedModule {
    fn drop(&mut self) {
        if !self.icache.is_null() {
            unsafe {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                    self.icache,
                    ICACHE_SLOTS,
                )));
            }
        }
    }
}

impl LoadedModule {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        guest_arch: GuestArch,
        host_arch: HostArch,
        program_id: u64,
        text_hash: u64,
        enter_offset: u32,
        exec: ExecBuffer,
        entries: Vec<(u32, u32)>,
        origins: OriginData,
    ) -> Self {
        let stale = vec![0u8; origins.functions.len().max(1)];
        let icache_box: Box<[ICacheSlot]> =
            (0..ICACHE_SLOTS).map(|_| ICacheSlot::default()).collect();
        let icache = Box::into_raw(icache_box) as *mut ICacheSlot;
        Self {
            guest_arch,
            host_arch,
            flags: 0,
            fastmem_mask: None,
            fastmem_ram_ranges: [(0, 0); 4],
            program_id,
            text_hash,
            enter_offset,
            #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
            fault_region: None,
            exec,
            entries,
            origins,
            stale,
            any_stale: false,
            icache,
            has_negative_icache: Cell::new(false),
            override_keys: Vec::new(),
            overrides: [0usize; MAX_OVERRIDES],
            plugin_state: UnsafeCell::new(PluginState::default()),
            enter_depth: Cell::new(0),
            lazy: LazyRuntime::default_opt_out(),
        }
    }

    /// Attaches the `QUENCH01` header flags describing compilation options used.
    pub fn with_flags(mut self, flags: u16) -> Self {
        self.flags = flags;
        self
    }

    #[inline]
    pub fn flags(&self) -> u16 {
        self.flags
    }

    /// Attaches the optional fastmem address mask used when compiling this module.
    pub fn with_fastmem_mask(mut self, mask: Option<u32>) -> Self {
        self.fastmem_mask = mask;
        self
    }

    #[inline]
    pub fn fastmem_mask(&self) -> Option<u32> {
        self.fastmem_mask
    }

    /// Registers up to 4 guest `(base, len)` RAM intervals mapped inside the host's
    /// `FastmemArena` so backpatched `FaultFastmem` cold stubs and runtime helpers
    /// can serve RAM accesses inline without calling host MMIO callbacks.
    ///
    /// Zero-length entries are skipped, and lengths are clamped so
    /// `u64::from(base) + u64::from(len) <= 0x1_0000_0000`.
    pub fn set_fastmem_ram_ranges(&mut self, ranges: &[(u32, u32)]) {
        let mut table = [(0u32, 0u32); 4];
        let mut idx = 0usize;
        for &(base, len) in ranges {
            if idx >= table.len() {
                break;
            }
            if len == 0 {
                continue;
            }
            let max_len = (0x1_0000_0000u64.saturating_sub(u64::from(base))).min(u32::MAX as u64) as u32;
            let clamped = len.min(max_len);
            if clamped > 0 {
                table[idx] = (base, clamped);
                idx += 1;
            }
        }
        self.fastmem_ram_ranges = table;
    }

    /// Registers a sorted `(fault_byte_off, cold_byte_off)` table for this module's
    /// executable code buffer (used by [`MemoryMode::FaultFastmem`]).
    #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
    pub fn with_fault_entries(mut self, entries: &[(u32, u32)]) -> Result<Self, String> {
        if entries.is_empty() {
            self.fault_region = None;
            return Ok(self);
        }
        let table: Vec<FaultEntry> = entries
            .iter()
            .map(|&(fault_off, cold_off)| FaultEntry {
                fault_off,
                cold_off,
            })
            .collect();
        let guard = fault::register_region(
            self.exec.rx_ptr() as usize,
            self.exec.rw_ptr() as usize,
            self.exec.len(),
            &table,
        )?;
        self.fault_region = Some(guard);
        Ok(self)
    }

    /// Registers a fault table on platforms without `FaultFastmem` support.
    #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
    pub fn with_fault_entries(self, entries: &[(u32, u32)]) -> Result<Self, String> {
        if entries.is_empty() {
            Ok(self)
        } else {
            Err("FaultFastmem is not supported on this platform".to_owned())
        }
    }

    /// Disables built-in lazy on-demand compilation fallback (BYOI opt-out).
    pub fn without_lazy_fallback(self) -> Self {
        self.lazy.set_enabled(false);
        self
    }

    /// Dynamically enables or disables built-in lazy on-demand compilation fallback.
    ///
    /// Passing `false` blocks new compilations while leaving previously compiled
    /// lazy entries reachable until invalidated.
    pub fn set_lazy_enabled(&mut self, enabled: bool) {
        self.lazy.set_enabled(enabled);
        self.clear_icache();
    }

    /// Returns whether built-in lazy on-demand compilation fallback is enabled.
    #[inline]
    pub fn is_lazy_enabled(&self) -> bool {
        self.lazy.is_enabled()
    }

    /// Replaces the default lazy configuration, validating it against this module's ABI flags.
    pub fn with_lazy_config(mut self, config: LazyConfig) -> Result<Self, String> {
        let lazy = LazyRuntime::from_config(self.flags, self.fastmem_mask, config)?;
        self.lazy = lazy;
        self.clear_icache();
        Ok(self)
    }

    /// Creates a pure-lazy module for `guest_arch` containing only the ~2–4 KiB
    /// runtime `enter` stub (zero upfront static AOT compilation).
    #[cfg(not(target_os = "horizon"))]
    pub fn empty_lazy_for(
        guest_arch: GuestArch,
        options: CompileOptions,
        config: LazyConfig,
    ) -> Result<Self, String> {
        let native = HostArch::native()
            .ok_or_else(|| "unsupported host architecture for native execution".to_owned())?;
        if options.target != native {
            return Err(format!(
                "cannot create {} lazy module on {} host",
                options.target, native
            ));
        }
        let abi = match guest_arch {
            GuestArch::Arm32 => ContextOffsets::ARM32,
            GuestArch::Ppc32 => ContextOffsets::PPC32,
        };
        let (code, enter_offset) = match options.target {
            HostArch::X86_64 => {
                let hdr = rt_x64::emit_stub_header_for(options, abi);
                (hdr.bytes, hdr.enter_offset)
            }
            HostArch::AArch64 => {
                let hdr = rt_a64::emit_stub_header_for(options, abi);
                (hdr.bytes, hdr.enter_offset)
            }
        };
        let exec = ExecBuffer::exec_copy(&code)?;
        let fastmem_mask = match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable | MemoryMode::FaultFastmem => None,
        };
        Self::new(
            guest_arch,
            options.target,
            0,
            0,
            enter_offset,
            exec,
            Vec::new(),
            OriginData::default(),
        )
        .with_flags(options.cache_flags_for(guest_arch))
        .with_fastmem_mask(fastmem_mask)
        .with_lazy_config(config)
    }

    /// Creates a pure-lazy ARM32 module containing only the ~2–4 KiB runtime `enter` stub
    /// (zero upfront static AOT compilation).
    #[cfg(not(target_os = "horizon"))]
    pub fn empty_lazy(options: CompileOptions, config: LazyConfig) -> Result<Self, String> {
        Self::empty_lazy_for(GuestArch::Arm32, options, config)
    }

    /// Returns deduplicated `guest_pc | thumb` keys discovered lazily (for `.hints` export).
    pub fn lazy_discovered_entries(&self) -> Vec<u32> {
        self.lazy.discovered_entries()
    }

    /// Returns a snapshot of lazy compilation counters and slab usage.
    pub fn lazy_stats(&self) -> LazyStats {
        self.lazy.stats()
    }

    /// Attaches normalized override slot keys (`guest_pc | thumb`) for each slot index.
    pub fn with_override_keys(mut self, keys: Vec<u32>) -> Self {
        self.override_keys = keys;
        self
    }

    #[inline]
    pub fn override_keys(&self) -> &[u32] {
        &self.override_keys
    }

    #[inline]
    pub fn guest_arch(&self) -> GuestArch {
        self.guest_arch
    }

    #[inline]
    pub fn host_arch(&self) -> HostArch {
        self.host_arch
    }

    #[inline]
    pub fn enter_offset(&self) -> u32 {
        self.enter_offset
    }

    pub fn set_overrides(&mut self, overrides: &[(u32, OverrideFn)]) {
        self.overrides = [0usize; MAX_OVERRIDES];
        for &(addr, func) in overrides {
            let slot = self
                .override_keys
                .iter()
                .position(|&k| k == addr)
                .or_else(|| {
                    let base = addr & !1;
                    self.override_keys.iter().position(|&k| (k & !1) == base)
                });
            match slot.and_then(|i| self.overrides.get_mut(i)) {
                Some(dst) => *dst = func as usize,
                None => {
                    log::warn!(
                        "override address 0x{addr:08X} does not match any compiled override slot"
                    );
                }
            }
        }
    }

    pub fn has_active_overrides(&self) -> bool {
        self.overrides.iter().any(|&fn_ptr| fn_ptr != 0)
    }

    pub fn with_overrides(mut self, overrides: &[(u32, OverrideFn)]) -> Self {
        self.set_overrides(overrides);
        self
    }

    pub fn set_ppc32_overrides(&mut self, overrides: &[(u32, Ppc32OverrideFn)]) {
        self.overrides = [0usize; MAX_OVERRIDES];
        for &(addr, func) in overrides {
            let slot = self
                .override_keys
                .iter()
                .position(|&k| k == addr)
                .or_else(|| {
                    let base = addr & !3;
                    self.override_keys.iter().position(|&k| (k & !3) == base)
                });
            match slot.and_then(|i| self.overrides.get_mut(i)) {
                Some(dst) => *dst = func as usize,
                None => {
                    log::warn!(
                        "PPC32 override address 0x{addr:08X} does not match any compiled override slot"
                    );
                }
            }
        }
    }

    pub fn with_ppc32_overrides(mut self, overrides: &[(u32, Ppc32OverrideFn)]) -> Self {
        self.set_ppc32_overrides(overrides);
        self
    }

    pub fn with_plugin_state(mut self, state: PluginState) -> Self {
        *self.plugin_state.get_mut() = state;
        self
    }

    /// Streams a cached `QUENCH01` file directly into a caller-provided executable allocator
    /// without allocating a duplicate `Vec<u8>` for the machine code.
    pub fn read_streaming<R: Read>(
        r: R,
        alloc_exec: impl FnOnce(
            usize,
            &mut dyn FnMut(&mut [u8]) -> Result<(), String>,
        ) -> Result<ExecBuffer, String>,
    ) -> Result<Self, String> {
        cache::read_streaming_module(r, alloc_exec)
    }

    #[cfg(not(target_os = "horizon"))]
    pub fn read_exec<R: Read>(r: R) -> Result<Self, String> {
        cache::read_exec_module(r)
    }

    #[cfg(all(unix, not(target_os = "horizon")))]
    pub fn read_mmap<R: Read>(r: R) -> Result<Self, String> {
        Self::read_exec(r)
    }

    pub fn describe(&self) -> String {
        format!(
            "{} entry points, {:.2} MiB native {} ({}) AOT",
            self.entries.len(),
            self.exec.len() as f64 / (1024.0 * 1024.0),
            self.host_arch,
            self.guest_arch,
        )
    }

    #[inline]
    pub fn code_size_bytes(&self) -> usize {
        self.exec.len()
    }

    #[inline]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn clear_icache(&self) {
        self.has_negative_icache.set(false);
        for i in 0..ICACHE_SLOTS {
            unsafe {
                *self.icache.add(i) = ICacheSlot::default();
            }
        }
    }

    #[inline]
    fn lookup_uncached_aot(&self, key: u32) -> Option<*const u8> {
        let idx = self.entries.binary_search_by_key(&key, |&(a, _)| a).ok()?;
        let owner = *self.origins.owners.get(idx)?;
        if owner != NO_ORIGIN && self.stale.get(owner as usize).copied().unwrap_or(0) != 0 {
            return None;
        }
        let byte_off = self.entries[idx].1 as usize;
        if byte_off >= self.exec.len() {
            return None;
        }
        Some(unsafe { self.exec.rx_ptr().add(byte_off) })
    }

    #[inline]
    pub(crate) fn lookup_or_compile(
        &self,
        key: u32,
        ctx: Option<&Arm32Context>,
    ) -> LazyLookup {
        if let Some(rx) = self.lookup_uncached_aot(key) {
            return LazyLookup::Hit {
                rx,
                reclaimed: false,
            };
        }
        if let Some(rx) = self.lazy.lookup_existing(key) {
            return LazyLookup::Hit {
                rx,
                reclaimed: false,
            };
        }
        if self.guest_arch == GuestArch::Ppc32 {
            return self.lazy.compile_on_miss_ppc32(
                self.host_arch,
                self.flags,
                self.fastmem_mask,
                self.enter_depth.get() > 0,
                key & !3,
                None,
            );
        }
        self.lazy.compile_on_miss(
            self.host_arch,
            self.flags,
            self.fastmem_mask,
            self.enter_depth.get() > 0,
            key,
            ctx,
        )
    }

    #[inline]
    pub(crate) fn lookup_or_compile_ppc32(
        &self,
        key: u32,
        ctx: Option<&Ppc32Context>,
    ) -> LazyLookup {
        debug_assert_eq!(self.guest_arch, GuestArch::Ppc32);
        let key = key & !3;
        if let Some(rx) = self.lookup_uncached_aot(key) {
            return LazyLookup::Hit {
                rx,
                reclaimed: false,
            };
        }
        if let Some(rx) = self.lazy.lookup_existing(key) {
            return LazyLookup::Hit {
                rx,
                reclaimed: false,
            };
        }
        self.lazy.compile_on_miss_ppc32(
            self.host_arch,
            self.flags,
            self.fastmem_mask,
            self.enter_depth.get() > 0,
            key,
            ctx,
        )
    }

    /// Looks up `key` without reading or populating `icache`.
    ///
    /// `PageTable` modules require [`LoadedModule::lookup_with_ctx`] to compile
    /// previously uncompiled targets.
    #[inline]
    pub fn lookup_uncached(&self, key: u32) -> Option<*const u8> {
        let key = if self.guest_arch == GuestArch::Ppc32 {
            key & !3
        } else {
            key
        };
        match self.lookup_or_compile(key, None) {
            LazyLookup::Hit { rx, reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                Some(rx)
            }
            LazyLookup::MissCacheable { reclaimed } | LazyLookup::MissTransient { reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                None
            }
        }
    }

    #[inline]
    pub fn lookup(&self, key: u32) -> Option<*const u8> {
        let key = if self.guest_arch == GuestArch::Ppc32 {
            key & !3
        } else {
            key
        };
        let slot = icache_slot(key);
        let entry = unsafe { *self.icache.add(slot) };
        if entry.key == key as u64 {
            return (entry.rx_body != 0).then_some(entry.rx_body as *const u8);
        }
        match self.lookup_or_compile(key, None) {
            LazyLookup::Hit { rx, reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                unsafe {
                    *self.icache.add(slot) = ICacheSlot {
                        key: key as u64,
                        rx_body: rx as u64,
                    };
                }
                Some(rx)
            }
            LazyLookup::MissCacheable { reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                if !self.lazy.needs_ctx_to_compile(self.flags) {
                    self.has_negative_icache.set(true);
                    unsafe {
                        *self.icache.add(slot) = ICacheSlot {
                            key: key as u64,
                            rx_body: 0,
                        };
                    }
                }
                None
            }
            LazyLookup::MissTransient { reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                None
            }
        }
    }

    /// Looks up `key` (AOT -> `LazyTable` -> lazy compile if enabled), supplying `ctx`
    /// so [`CodeReader::PageTable`] can read guest code pages before `enter()`.
    #[inline]
    pub fn lookup_with_ctx(&self, key: u32, ctx: &Arm32Context) -> Option<*const u8> {
        debug_assert_eq!(self.guest_arch, GuestArch::Arm32);
        let slot = icache_slot(key);
        let entry = unsafe { *self.icache.add(slot) };
        if entry.key == key as u64 {
            return (entry.rx_body != 0).then_some(entry.rx_body as *const u8);
        }
        match self.lookup_or_compile(key, Some(ctx)) {
            LazyLookup::Hit { rx, reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                unsafe {
                    *self.icache.add(slot) = ICacheSlot {
                        key: key as u64,
                        rx_body: rx as u64,
                    };
                }
                Some(rx)
            }
            LazyLookup::MissCacheable { reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                self.has_negative_icache.set(true);
                unsafe {
                    *self.icache.add(slot) = ICacheSlot {
                        key: key as u64,
                        rx_body: 0,
                    };
                }
                None
            }
            LazyLookup::MissTransient { reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                None
            }
        }
    }

    /// Looks up `key` (AOT -> `LazyTable` -> lazy compile if enabled), supplying `ctx`
    /// so [`CodeReader::PageTable`] can read PPC32 guest code pages before `enter_ppc32()`.
    #[inline]
    pub fn lookup_with_ppc32_ctx(&self, key: u32, ctx: &Ppc32Context) -> Option<*const u8> {
        let key = key & !3;
        let slot = icache_slot(key);
        let entry = unsafe { *self.icache.add(slot) };
        if entry.key == key as u64 {
            return (entry.rx_body != 0).then_some(entry.rx_body as *const u8);
        }
        match self.lookup_or_compile_ppc32(key, Some(ctx)) {
            LazyLookup::Hit { rx, reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                unsafe {
                    *self.icache.add(slot) = ICacheSlot {
                        key: key as u64,
                        rx_body: rx as u64,
                    };
                }
                Some(rx)
            }
            LazyLookup::MissCacheable { reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                self.has_negative_icache.set(true);
                unsafe {
                    *self.icache.add(slot) = ICacheSlot {
                        key: key as u64,
                        rx_body: 0,
                    };
                }
                None
            }
            LazyLookup::MissTransient { reclaimed } => {
                if reclaimed {
                    self.clear_icache();
                }
                None
            }
        }
    }

    /// Looks up or lazily compiles `key` and enters compiled execution in one call.
    /// Returns `false` (leaving `ctx` untouched) if `key` is unmapped or uncompilable.
    ///
    /// # Safety
    /// Same requirements as [`LoadedModule::enter`].
    pub unsafe fn enter_pc(&self, ctx: &mut Arm32Context, key: u32) -> bool {
        let Some(rx) = self.lookup_with_ctx(key, ctx) else {
            return false;
        };
        ctx.r[15] = key & !1;
        ctx.thumb = (key & 1) as u8;
        unsafe { self.enter(ctx, rx) };
        true
    }

    /// Looks up or lazily compiles `key` and enters compiled PPC32 execution in one call.
    /// Returns `false` (leaving `ctx` untouched) if `key` is unmapped or uncompilable.
    ///
    /// # Safety
    /// Same requirements as [`LoadedModule::enter_ppc32`].
    pub unsafe fn enter_pc_ppc32(&self, ctx: &mut Ppc32Context, key: u32) -> bool {
        let key = key & !3;
        let Some(rx) = self.lookup_with_ppc32_ctx(key, ctx) else {
            return false;
        };
        ctx.pc = key;
        unsafe { self.enter_ppc32(ctx, rx) };
        true
    }

    /// Invalidates all lazy entries AND marks overlapping AOT functions stale for `[start, end)`,
    /// clears `icache`, and reclaims any retired slabs (safe because `&mut self` proves `enter_depth == 0`).
    ///
    /// `[start, end)` is half-open over `u32`, so byte `0xFFFF_FFFF` cannot be included.
    ///
    /// Returns `Err` without mutating any state if this module was compiled with
    /// [`CACHE_FLAG_NO_STALE`] and `[start, end)` overlaps one or more AOT functions
    /// (direct AOT-to-AOT calls omit entry stale checks). Disjoint lazy overlay ranges
    /// remain valid and succeed even on `CACHE_FLAG_NO_STALE` modules.
    pub fn try_invalidate_code_range(&mut self, start: u32, end: u32) -> Result<usize, String> {
        if start >= end {
            return Ok(0);
        }
        let pieces = &self.origins.pieces;
        let mut aot_hits = Vec::new();
        if !pieces.is_empty() && !self.origins.functions.is_empty() {
            // Prefix-sum scan for piece overlap using half-open [start, end).
            let mut changed_before = Vec::with_capacity(pieces.len() + 1);
            changed_before.push(0u32);
            for p in pieces {
                let prev = changed_before.last().copied().unwrap_or(0);
                let hit = (p.start < end && start < p.end) as u32;
                changed_before.push(prev.saturating_add(hit));
            }
            let runs = &self.origins.runs;
            for (i, func) in self.origins.functions.iter().enumerate() {
                let f_runs = func
                    .first
                    .checked_add(func.count)
                    .and_then(|r_end| runs.get(func.first as usize..r_end as usize));
                let hit = match f_runs {
                    Some(slice) => slice.iter().any(|r| {
                        match (
                            changed_before.get(r.first as usize),
                            changed_before.get(r.end as usize),
                        ) {
                            (Some(&lo), Some(&hi)) => hi > lo,
                            _ => false,
                        }
                    }),
                    None => false,
                };
                if hit {
                    aot_hits.push(i);
                }
            }
        }
        if !aot_hits.is_empty() && (self.flags & CACHE_FLAG_NO_STALE) != 0 {
            return Err(format!(
                "cannot invalidate {} AOT function(s) in [0x{start:08X}, 0x{end:08X}) on a CACHE_FLAG_NO_STALE module: direct AOT-to-AOT calls omit entry stale checks; recompile with CompileOptions::emit_stale_checks = true",
                aot_hits.len()
            ));
        }

        let mut invalidated = self.lazy.invalidate_range(start, end, true);
        if !aot_hits.is_empty() {
            if self.stale.len() < self.origins.functions.len() {
                self.stale.resize(self.origins.functions.len(), 0);
            }
            for i in aot_hits {
                if self.stale[i] == 0 {
                    self.stale[i] = 1;
                    invalidated += 1;
                }
            }
            self.any_stale = true;
        }
        self.clear_icache();
        Ok(invalidated)
    }

    /// Invalidates all lazy entries AND marks overlapping AOT functions stale for `[start, end)`,
    /// clears `icache`, and reclaims any retired slabs (safe because `&mut self` proves `enter_depth == 0`).
    ///
    /// `[start, end)` is half-open over `u32`, so byte `0xFFFF_FFFF` cannot be included.
    ///
    /// # Panics
    /// Panics if this module was compiled with [`CACHE_FLAG_NO_STALE`] and `[start, end)`
    /// overlaps any AOT function. Use [`LoadedModule::try_invalidate_code_range`] to handle
    /// this fallibly.
    pub fn invalidate_code_range(&mut self, start: u32, end: u32) -> usize {
        self.try_invalidate_code_range(start, end)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Live-safe invalidation callable from inside an [`OverrideFn`] during `enter()`.
    /// Drops overlapping lazy entries and clears `icache`, deferring slab unmapping until
    /// `enter()` returns.
    ///
    /// `[start, end)` is half-open over `u32` (excluding byte `0xFFFF_FFFF`).
    /// This only invalidates lazy entries and clears `icache`; AOT `stale`
    /// invalidation requires [`LoadedModule::invalidate_code_range`] outside `enter()`.
    pub fn invalidate_code_range_live(&self, start: u32, end: u32) -> usize {
        if start >= end {
            return 0;
        }
        let invalidated = self.lazy.invalidate_range_with_keys(start, end, false, |k| {
            let slot = icache_slot(k);
            unsafe {
                let ptr = self.icache.add(slot);
                if (*ptr).key == k as u64 {
                    *ptr = ICacheSlot::default();
                }
            }
        });
        if self.has_negative_icache.get() {
            self.clear_icache();
        }
        invalidated
    }

    pub fn has_code(&self, key: u32) -> bool {
        self.lookup(key).is_some()
    }

    /// Checks guest memory against [`OriginData::pieces`] and marks modified functions stale.
    ///
    /// Returns `Err` without mutating any staleness state if this module was compiled with
    /// [`CACHE_FLAG_NO_STALE`] and one or more AOT functions were modified (direct AOT-to-AOT
    /// calls omit entry stale checks).
    pub fn try_check(&mut self, mut read: impl FnMut(u32, &mut [u8])) -> Result<usize, String> {
        let pieces = &self.origins.pieces;
        let Some((first, last)) = pieces.first().zip(pieces.last()) else {
            self.stale.fill(0);
            self.any_stale = false;
            self.clear_icache();
            return Ok(0);
        };
        let Some(span) = last.end.checked_sub(first.start) else {
            self.stale.fill(0);
            self.any_stale = false;
            self.clear_icache();
            return Ok(0);
        };
        if span == 0 {
            self.stale.fill(0);
            self.any_stale = false;
            self.clear_icache();
            return Ok(0);
        }
        if span > MAX_ORIGIN_SPAN_BYTES {
            if (self.flags & CACHE_FLAG_NO_STALE) != 0 && !self.origins.functions.is_empty() {
                return Err(format!(
                    "check() origin span {span} exceeds MAX_ORIGIN_SPAN_BYTES ({MAX_ORIGIN_SPAN_BYTES}) on a CACHE_FLAG_NO_STALE module: direct AOT-to-AOT calls omit entry stale checks; recompile with CompileOptions::emit_stale_checks = true"
                ));
            }
            log::warn!(
                "origin span {span} exceeds MAX_ORIGIN_SPAN_BYTES ({MAX_ORIGIN_SPAN_BYTES}); marking all functions stale"
            );
            if self.stale.len() < self.origins.functions.len() {
                self.stale.resize(self.origins.functions.len(), 0);
            }
            self.stale.fill(1);
            self.any_stale = !self.origins.functions.is_empty();
            self.clear_icache();
            return Ok(self.origins.functions.len());
        }
        let mut code = vec![0u8; span as usize];
        read(first.start, &mut code);
        let mut changed_before = Vec::with_capacity(pieces.len() + 1);
        changed_before.push(0u32);
        for piece in pieces {
            let prev = changed_before.last().copied().unwrap_or(0);
            let changed = match (
                piece.start.checked_sub(first.start).map(|v| v as usize),
                piece.end.checked_sub(first.start).map(|v| v as usize),
            ) {
                (Some(s), Some(e)) => match code.get(s..e) {
                    Some(slice) => (CodeHash::hash_bytes(slice) != piece.hash) as u32,
                    None => 1,
                },
                _ => 1,
            };
            changed_before.push(prev.saturating_add(changed));
        }
        let runs = &self.origins.runs;
        let mut new_stale = vec![0u8; self.origins.functions.len().max(1)];
        let mut stale_count = 0;
        for (i, func) in self.origins.functions.iter().enumerate() {
            let f_runs = func
                .first
                .checked_add(func.count)
                .and_then(|end| runs.get(func.first as usize..end as usize));
            let changed = match f_runs {
                Some(slice) => slice.iter().any(|r| {
                    match (
                        changed_before.get(r.first as usize),
                        changed_before.get(r.end as usize),
                    ) {
                        (Some(&start), Some(&end)) => end > start,
                        _ => true,
                    }
                }),
                None => true,
            };
            new_stale[i] = changed as u8;
            stale_count += changed as usize;
        }
        if stale_count > 0 && (self.flags & CACHE_FLAG_NO_STALE) != 0 {
            return Err(format!(
                "check() detected {stale_count} modified AOT function(s) on a CACHE_FLAG_NO_STALE module: direct AOT-to-AOT calls omit entry stale checks; recompile with CompileOptions::emit_stale_checks = true"
            ));
        }
        self.stale = new_stale;
        self.any_stale = stale_count > 0;
        self.clear_icache();
        Ok(stale_count)
    }

    /// Checks guest memory against [`OriginData::pieces`] and marks modified functions stale.
    ///
    /// # Panics
    /// Panics if this module was compiled with [`CACHE_FLAG_NO_STALE`] and any AOT function
    /// was modified. Use [`LoadedModule::try_check`] to handle this fallibly.
    pub fn check(&mut self, read: impl FnMut(u32, &mut [u8])) -> usize {
        self.try_check(read).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Enters compiled AOT code starting at `target_body_rx`, mutating `ctx` in place.
    ///
    /// This method is **not re-entrant**: calling `LoadedModule::enter()` recursively
    /// on the same module (e.g. from inside an override hook or host callback) is
    /// forbidden and trips a debug assertion. Inside overrides, invoke the original
    /// compiled body via [`call_original`], which goes through `ec.aot_enter_ptr`.
    ///
    /// # Safety
    /// Must only be called on `aarch64` or `x86_64` with a valid [`Arm32Context`] and
    /// `target_body_rx` returned by `self.lookup(...)` from this same module.
    pub unsafe fn enter(&self, ctx: &mut Arm32Context, target_body_rx: *const u8) {
        let prev_depth = self.enter_depth.get();
        debug_assert_eq!(prev_depth, 0, "re-entrant LoadedModule::enter");
        struct EnterGuard<'a>(&'a LoadedModule);
        impl Drop for EnterGuard<'_> {
            fn drop(&mut self) {
                let depth = self.0.enter_depth.get().saturating_sub(1);
                self.0.enter_depth.set(depth);
                if depth == 0 && self.0.lazy.gc_if_pending() {
                    self.0.clear_icache();
                }
            }
        }
        let next_depth = prev_depth
            .checked_add(1)
            .expect("LoadedModule::enter depth overflow");
        self.enter_depth.set(next_depth);
        let _enter_guard = EnterGuard(self);

        let enter_ptr = unsafe { self.exec.rx_ptr().add(self.enter_offset as usize) };
        let icache_ptr = self.icache;
        let plugin_state = unsafe { *self.plugin_state.get() };

        let mut ec = ExecContext {
            ctx: Arm32Context {
                r: ctx.r,
                n: ctx.n,
                z: ctx.z,
                c: ctx.c,
                v: ctx.v,
                q: ctx.q,
                thumb: ctx.thumb,
                ge: ctx.ge,
                exclusive: ctx.exclusive,
                budget: ctx.budget,
                exit: ctx.exit,
                svc: ctx.svc,
                depth: ctx.depth,
                exclusive_address: ctx.exclusive_address,
                tls: ctx.tls,
                read_pages: ctx.read_pages,
                write_pages: ctx.write_pages,
                vfp: ctx.vfp,
                fpscr: ctx.fpscr,
                host: ctx.host,
                user: ctx.user,
            },
            scratch_fp: [0; 4],
            icache_ptr,
            aot_enter_ptr: enter_ptr as usize,
            rx_base: self.exec.rx_ptr(),
            loaded_ptr: self as *const LoadedModule,
            fn_slow_read8: slow_read8 as *const () as usize,
            fn_slow_read16: slow_read16 as *const () as usize,
            fn_slow_read32: slow_read32 as *const () as usize,
            fn_slow_write8: slow_write8 as *const () as usize,
            fn_slow_write16: slow_write16 as *const () as usize,
            fn_slow_write32: slow_write32 as *const () as usize,
            fn_lookup_body: lookup_body as *const () as usize,
            fn_interpret: do_interpret as *const () as usize,
            fn_media_parallel: media_parallel_helper as *const () as usize,
            fn_vfp_vector: vfp_vector_helper as *const () as usize,
            fn_vfp_to_int: vfp_to_int_helper as *const () as usize,
            overrides: self.overrides,
            plugin_state,
            stale_ptr: if self.any_stale {
                self.stale.as_ptr()
            } else {
                std::ptr::null()
            },
            ir_spill: [0; 8],
            fn_fault_backpatch: fault_backpatch_helper as *const () as usize,
            fastmem_ram_ranges: self.fastmem_ram_ranges,
        };

        let enter_fn: OverrideFn = unsafe { std::mem::transmute(enter_ptr) };
        unsafe { enter_fn(&mut ec, target_body_rx) };

        unsafe { *self.plugin_state.get() = ec.plugin_state };
        *ctx = ec.ctx;
    }

    /// Initializes a reusable [`ExecContext`] bound to this ARM32 module for zero-copy
    /// dispatch via [`LoadedModule::enter_exec`].
    ///
    /// Re-call this method if [`Self::set_overrides`] is called later.
    pub fn init_arm32_exec(&self, ctx: Arm32Context) -> ExecContext {
        debug_assert_eq!(self.guest_arch, GuestArch::Arm32);
        let enter_ptr = unsafe { self.exec.rx_ptr().add(self.enter_offset as usize) };
        let plugin_state = unsafe { *self.plugin_state.get() };
        ExecContext {
            ctx,
            scratch_fp: [0; 4],
            icache_ptr: self.icache,
            aot_enter_ptr: enter_ptr as usize,
            rx_base: self.exec.rx_ptr(),
            loaded_ptr: self as *const LoadedModule,
            fn_slow_read8: slow_read8 as *const () as usize,
            fn_slow_read16: slow_read16 as *const () as usize,
            fn_slow_read32: slow_read32 as *const () as usize,
            fn_slow_write8: slow_write8 as *const () as usize,
            fn_slow_write16: slow_write16 as *const () as usize,
            fn_slow_write32: slow_write32 as *const () as usize,
            fn_lookup_body: lookup_body as *const () as usize,
            fn_interpret: do_interpret as *const () as usize,
            fn_media_parallel: media_parallel_helper as *const () as usize,
            fn_vfp_vector: vfp_vector_helper as *const () as usize,
            fn_vfp_to_int: vfp_to_int_helper as *const () as usize,
            overrides: self.overrides,
            plugin_state,
            stale_ptr: if self.any_stale {
                self.stale.as_ptr()
            } else {
                std::ptr::null()
            },
            ir_spill: [0; 8],
            fn_fault_backpatch: fault_backpatch_helper as *const () as usize,
            fastmem_ram_ranges: self.fastmem_ram_ranges,
        }
    }

    /// Looks up `key` (`guest_pc | thumb`) and executes directly against `ec` in place
    /// without copying [`Arm32Context`]. Returns `false` if `key` is not mapped.
    ///
    /// Re-call [`Self::init_arm32_exec`] if [`Self::set_overrides`] is called after
    /// initializing `ec`.
    ///
    /// # Safety
    /// `ec` must have been initialized by [`Self::init_arm32_exec`] on this same module,
    /// and this method must not be called re-entrantly on the same module.
    pub unsafe fn enter_exec(&self, ec: &mut ExecContext, key: u32) -> bool {
        debug_assert_eq!(self.guest_arch, GuestArch::Arm32);
        let Some(rx) = self.lookup_with_ctx(key, &ec.ctx) else {
            return false;
        };
        ec.ctx.r[15] = key & !1;
        ec.ctx.thumb = (key & 1) as u8;
        let prev_depth = self.enter_depth.get();
        debug_assert_eq!(prev_depth, 0, "re-entrant LoadedModule::enter_exec");
        struct EnterGuard<'a>(&'a LoadedModule);
        impl Drop for EnterGuard<'_> {
            fn drop(&mut self) {
                let depth = self.0.enter_depth.get().saturating_sub(1);
                self.0.enter_depth.set(depth);
                if depth == 0 && self.0.lazy.gc_if_pending() {
                    self.0.clear_icache();
                }
            }
        }
        let next_depth = prev_depth
            .checked_add(1)
            .expect("LoadedModule::enter_exec depth overflow");
        self.enter_depth.set(next_depth);
        let _enter_guard = EnterGuard(self);

        let enter_ptr = unsafe { self.exec.rx_ptr().add(self.enter_offset as usize) };
        debug_assert_eq!(
            ec.overrides, self.overrides,
            "re-call init_arm32_exec after set_overrides"
        );
        ec.loaded_ptr = self as *const LoadedModule;
        ec.plugin_state = unsafe { *self.plugin_state.get() };
        ec.fastmem_ram_ranges = self.fastmem_ram_ranges;
        ec.stale_ptr = if self.any_stale {
            self.stale.as_ptr()
        } else {
            std::ptr::null()
        };

        let enter_fn: OverrideFn = unsafe { std::mem::transmute(enter_ptr) };
        unsafe { enter_fn(ec, rx) };

        unsafe { *self.plugin_state.get() = ec.plugin_state };
        true
    }

    /// Initializes a reusable [`Ppc32ExecContext`] bound to this module for zero-copy
    /// dispatch via [`LoadedModule::enter_exec_ppc32`].
    ///
    /// Re-call this method if [`Self::set_ppc32_overrides`] is called later.
    pub fn init_ppc32_exec(&self, ctx: Ppc32Context) -> Ppc32ExecContext {
        debug_assert_eq!(self.guest_arch, GuestArch::Ppc32);
        let enter_ptr = unsafe { self.exec.rx_ptr().add(self.enter_offset as usize) };
        let plugin_state = unsafe { *self.plugin_state.get() };
        let mut ec = Ppc32ExecContext {
            ctx,
            scratch_fp: [0; 4],
            icache_ptr: self.icache,
            aot_enter_ptr: enter_ptr as usize,
            rx_base: self.exec.rx_ptr(),
            loaded_ptr: self as *const LoadedModule,
            fn_slow_read8: ppc_slow_read8 as *const () as usize,
            fn_slow_read16: ppc_slow_read16 as *const () as usize,
            fn_slow_read32: ppc_slow_read32 as *const () as usize,
            fn_slow_write8: ppc_slow_write8 as *const () as usize,
            fn_slow_write16: ppc_slow_write16 as *const () as usize,
            fn_slow_write32: ppc_slow_write32 as *const () as usize,
            fn_lookup_body: ppc_lookup_body as *const () as usize,
            fn_interpret: ppc_do_interpret as *const () as usize,
            fn_ppc_helper: ppc_helper as *const () as usize,
            fn_gather_pipe_flush: ppc_gather_pipe_flush as *const () as usize,
            overrides: self.overrides,
            plugin_state,
            stale_ptr: if self.any_stale {
                self.stale.as_ptr()
            } else {
                std::ptr::null()
            },
            ir_spill: [0; 8],
            soft_fma_args: [0; 6],
            enter_rsp: 0,
            fn_fault_backpatch: fault_backpatch_helper as *const () as usize,
            _pad_fault: 0,
            fastmem_ram_ranges: self.fastmem_ram_ranges,
        };
        ec.ctx.fpr_ptr = ec.ctx.fpr.as_mut_ptr() as *mut f64;
        ec.ctx.fpscr_ptr = &mut ec.ctx.fpscr;
        ec
    }

    /// Looks up `key` (word-aligned) and executes directly against `ec` in place without
    /// copying the 864-byte [`Ppc32Context`]. Returns `false` if `key` is not mapped.
    ///
    /// Re-call [`Self::init_ppc32_exec`] if [`Self::set_ppc32_overrides`] is called after
    /// initializing `ec`.
    ///
    /// # Safety
    /// `ec` must have been initialized by [`Self::init_ppc32_exec`] on this same module,
    /// and this method must not be called re-entrantly on the same module.
    pub unsafe fn enter_exec_ppc32(&self, ec: &mut Ppc32ExecContext, key: u32) -> bool {
        debug_assert_eq!(self.guest_arch, GuestArch::Ppc32);
        let key = key & !3;
        let Some(rx) = self.lookup_with_ppc32_ctx(key, &ec.ctx) else {
            return false;
        };
        ec.ctx.pc = key;
        let prev_depth = self.enter_depth.get();
        debug_assert_eq!(prev_depth, 0, "re-entrant LoadedModule::enter_exec_ppc32");
        struct EnterGuard<'a>(&'a LoadedModule);
        impl Drop for EnterGuard<'_> {
            fn drop(&mut self) {
                let depth = self.0.enter_depth.get().saturating_sub(1);
                self.0.enter_depth.set(depth);
                if depth == 0 && self.0.lazy.gc_if_pending() {
                    self.0.clear_icache();
                }
            }
        }
        let next_depth = prev_depth
            .checked_add(1)
            .expect("LoadedModule::enter_exec_ppc32 depth overflow");
        self.enter_depth.set(next_depth);
        let _enter_guard = EnterGuard(self);

        let enter_ptr = unsafe { self.exec.rx_ptr().add(self.enter_offset as usize) };
        debug_assert_eq!(
            ec.overrides, self.overrides,
            "re-call init_ppc32_exec after set_ppc32_overrides"
        );
        ec.loaded_ptr = self as *const LoadedModule;
        ec.plugin_state = unsafe { *self.plugin_state.get() };
        ec.fastmem_ram_ranges = self.fastmem_ram_ranges;
        ec.stale_ptr = if self.any_stale {
            self.stale.as_ptr()
        } else {
            std::ptr::null()
        };
        ec.ctx.fpr_ptr = ec.ctx.fpr.as_mut_ptr() as *mut f64;
        ec.ctx.fpscr_ptr = &mut ec.ctx.fpscr;

        let enter_fn: Ppc32OverrideFn = unsafe { std::mem::transmute(enter_ptr) };
        unsafe { enter_fn(ec, rx) };

        unsafe { *self.plugin_state.get() = ec.plugin_state };
        true
    }

    /// Enters compiled PPC32 AOT code starting at `target_body_rx`, mutating `ctx` in place.
    ///
    /// This method is **not re-entrant**: calling `LoadedModule::enter_ppc32()` recursively
    /// on the same module (e.g. from inside an override hook or host callback) is
    /// forbidden and trips a debug assertion. Inside overrides, invoke the original
    /// compiled body via [`call_original_ppc32`], which goes through `ec.aot_enter_ptr`.
    ///
    /// # Safety
    /// Must only be called on `aarch64` or `x86_64` with a valid [`Ppc32Context`] and
    /// `target_body_rx` returned by `self.lookup_with_ppc32_ctx(...)` from this same module.
    pub unsafe fn enter_ppc32(&self, ctx: &mut Ppc32Context, target_body_rx: *const u8) {
        debug_assert_eq!(self.guest_arch, GuestArch::Ppc32);
        let prev_depth = self.enter_depth.get();
        debug_assert_eq!(prev_depth, 0, "re-entrant LoadedModule::enter_ppc32");
        struct EnterGuard<'a>(&'a LoadedModule);
        impl Drop for EnterGuard<'_> {
            fn drop(&mut self) {
                let depth = self.0.enter_depth.get().saturating_sub(1);
                self.0.enter_depth.set(depth);
                if depth == 0 && self.0.lazy.gc_if_pending() {
                    self.0.clear_icache();
                }
            }
        }
        let next_depth = prev_depth
            .checked_add(1)
            .expect("LoadedModule::enter_ppc32 depth overflow");
        self.enter_depth.set(next_depth);
        let _enter_guard = EnterGuard(self);

        let enter_ptr = unsafe { self.exec.rx_ptr().add(self.enter_offset as usize) };
        let icache_ptr = self.icache;
        let plugin_state = unsafe { *self.plugin_state.get() };

        let mut ec = Ppc32ExecContext {
            ctx: unsafe { std::ptr::read(ctx) },
            scratch_fp: [0; 4],
            icache_ptr,
            aot_enter_ptr: enter_ptr as usize,
            rx_base: self.exec.rx_ptr(),
            loaded_ptr: self as *const LoadedModule,
            fn_slow_read8: ppc_slow_read8 as *const () as usize,
            fn_slow_read16: ppc_slow_read16 as *const () as usize,
            fn_slow_read32: ppc_slow_read32 as *const () as usize,
            fn_slow_write8: ppc_slow_write8 as *const () as usize,
            fn_slow_write16: ppc_slow_write16 as *const () as usize,
            fn_slow_write32: ppc_slow_write32 as *const () as usize,
            fn_lookup_body: ppc_lookup_body as *const () as usize,
            fn_interpret: ppc_do_interpret as *const () as usize,
            fn_ppc_helper: ppc_helper as *const () as usize,
            fn_gather_pipe_flush: ppc_gather_pipe_flush as *const () as usize,
            overrides: self.overrides,
            plugin_state,
            stale_ptr: if self.any_stale {
                self.stale.as_ptr()
            } else {
                std::ptr::null()
            },
            ir_spill: [0; 8],
            soft_fma_args: [0; 6],
            enter_rsp: 0,
            fn_fault_backpatch: fault_backpatch_helper as *const () as usize,
            _pad_fault: 0,
            fastmem_ram_ranges: self.fastmem_ram_ranges,
        };
        ec.ctx.fpr_ptr = ec.ctx.fpr.as_mut_ptr() as *mut f64;
        ec.ctx.fpscr_ptr = &mut ec.ctx.fpscr;

        let enter_fn: Ppc32OverrideFn = unsafe { std::mem::transmute(enter_ptr) };
        unsafe { enter_fn(&mut ec, target_body_rx) };

        unsafe { *self.plugin_state.get() = ec.plugin_state };
        *ctx = ec.ctx;
        ctx.fpr_ptr = std::ptr::null_mut();
        ctx.fpscr_ptr = std::ptr::null_mut();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{FuncOrigin, Piece, Run};
    use std::io::Cursor;

    #[test]
    fn read_streaming_roundtrips_bulk_metadata() {
        let host = HostArch::native().unwrap_or(HostArch::X86_64);
        let image = CompiledImage {
            guest_arch: GuestArch::Arm32,
            host_arch: host,
            flags: CACHE_FLAG_FASTMEM,
            fastmem_mask: None,
            program_id: 0x0004_0000_0003_0100,
            text_hash: 0xD6E0_28C6_175A_2B07,
            enter_offset: 0x40,
            entries: vec![(0x0010_0000, 0x100), (0x0010_0010, 0x180)],
            origins: OriginData {
                pieces: vec![Piece {
                    start: 0x0010_0000,
                    end: 0x0010_0020,
                    hash: 0x1234_5678_9ABC_DEF0,
                }],
                functions: vec![FuncOrigin {
                    first: 0,
                    count: 1,
                    start: 0x0010_0000,
                }],
                runs: vec![Run { first: 0, end: 1 }],
                owners: vec![0, 0],
            },
            override_keys: vec![0x0010_0011, 0x0010_0000],
            fault_entries: Vec::new(),
            code: {
                let mut code = vec![0x90u8; 0x190];
                let head: Vec<u8> = [0xD503_201Fu32, 0xD65F_03C0u32]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                code[..head.len()].copy_from_slice(&head);
                code
            },
        };
        let mut buf = Vec::new();
        image.write_to(&mut buf).unwrap();

        let mut captured = Vec::new();
        let loaded = LoadedModule::read_streaming(Cursor::new(&buf), |len, fill| {
            let mut mem = vec![0u8; len].into_boxed_slice();
            fill(&mut mem)?;
            captured.extend_from_slice(&mem);
            let ptr = mem.as_ptr();
            Ok(unsafe {
                ExecBuffer::from_external(
                    ptr,
                    len,
                    Some(Box::new(move || {
                        drop(mem);
                    })),
                )
            })
        })
        .unwrap();

        assert_eq!(loaded.guest_arch(), GuestArch::Arm32);
        assert_eq!(loaded.host_arch(), host);
        assert_eq!(loaded.flags(), CACHE_FLAG_FASTMEM);
        assert_eq!(loaded.program_id, image.program_id);
        assert_eq!(loaded.text_hash, image.text_hash);
        assert_eq!(loaded.enter_offset, image.enter_offset);
        assert_eq!(loaded.entries, image.entries);
        assert_eq!(loaded.origins.owners, image.origins.owners);
        assert_eq!(loaded.origins.pieces.len(), 1);
        assert_eq!(loaded.origins.pieces[0].hash, 0x1234_5678_9ABC_DEF0);
        assert_eq!(loaded.override_keys(), &[0x0010_0011, 0x0010_0000]);
        assert_eq!(captured, image.code_bytes());
    }

    #[cfg(target_arch = "x86_64")]
    unsafe extern "sysv64" fn dummy_override_a(_ec: *mut ExecContext, _orig: *const u8) {}
    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "C" fn dummy_override_a(_ec: *mut ExecContext, _orig: *const u8) {}
    #[cfg(target_arch = "x86_64")]
    unsafe extern "sysv64" fn dummy_override_b(_ec: *mut ExecContext, _orig: *const u8) {}
    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "C" fn dummy_override_b(_ec: *mut ExecContext, _orig: *const u8) {}

    #[test]
    fn set_overrides_matches_by_address_and_clears_old_slots() {
        let host = HostArch::native().unwrap_or(HostArch::X86_64);
        let mem = vec![0x90u8; 16].into_boxed_slice();
        let ptr = mem.as_ptr();
        let exec = unsafe { ExecBuffer::from_external(ptr, 16, Some(Box::new(move || drop(mem)))) };
        let mut loaded = LoadedModule::new(
            GuestArch::Arm32,
            host,
            1,
            2,
            0,
            exec,
            vec![(0x1000, 0), (0x2001, 4)],
            OriginData {
                pieces: Vec::new(),
                functions: Vec::new(),
                runs: Vec::new(),
                owners: vec![NO_ORIGIN, NO_ORIGIN],
            },
        )
        .with_override_keys(vec![0x2001, 0x1000]);

        // Out-of-order + Thumb bit omitted on 0x2000 -> matches slot 0 (0x2001),
        // exact match on 0x1000 -> slot 1, unknown 0x3000 ignored with warning.
        loaded.set_overrides(&[
            (0x1000, dummy_override_a),
            (0x2000, dummy_override_b),
            (0x3000, dummy_override_a),
        ]);
        assert_eq!(loaded.overrides[0], dummy_override_b as *const () as usize);
        assert_eq!(loaded.overrides[1], dummy_override_a as *const () as usize);
        assert!(loaded.overrides[2..].iter().all(|&p| p == 0));

        // Repopulating clears previously installed slots first.
        loaded.set_overrides(&[(0x2001, dummy_override_a)]);
        assert_eq!(loaded.overrides[0], dummy_override_a as *const () as usize);
        assert!(loaded.overrides[1..].iter().all(|&p| p == 0));
    }

    #[test]
    fn read_streaming_rejects_bad_flags_short_exec_and_trailing_bytes() {
        let host = HostArch::native().unwrap_or(HostArch::X86_64);
        let image = CompiledImage {
            guest_arch: GuestArch::Arm32,
            host_arch: host,
            flags: 0,
            fastmem_mask: None,
            program_id: 1,
            text_hash: 2,
            enter_offset: 0,
            entries: vec![(0x1000, 0)],
            origins: OriginData {
                pieces: Vec::new(),
                functions: Vec::new(),
                runs: Vec::new(),
                owners: vec![NO_ORIGIN],
            },
            override_keys: Vec::new(),
            fault_entries: Vec::new(),
            code: vec![0x90u8; 8],
        };
        let mut buf = Vec::new();
        image.write_to(&mut buf).unwrap();

        let make_exec = |len: usize, fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>| {
            let mut mem = vec![0u8; len].into_boxed_slice();
            fill(&mut mem)?;
            let ptr = mem.as_ptr();
            Ok(unsafe { ExecBuffer::from_external(ptr, len, Some(Box::new(move || drop(mem)))) })
        };

        // Unknown flag bit (offset 8 magic + 4 version + 2 arch = 14..16).
        let mut bad_flags = buf.clone();
        bad_flags[14..16].copy_from_slice(&0x8000u16.to_le_bytes());
        assert!(LoadedModule::read_streaming(Cursor::new(&bad_flags), make_exec).is_err());

        // CACHE_FLAG_FASTMEM_MASKED without CACHE_FLAG_FASTMEM is rejected.
        let mut bad_combo = buf.clone();
        bad_combo[14..16].copy_from_slice(&CACHE_FLAG_FASTMEM_MASKED.to_le_bytes());
        assert!(LoadedModule::read_streaming(Cursor::new(&bad_combo), make_exec).is_err());

        // Known CACHE_FLAG_FASTMEM flag is accepted and preserved.
        let mut fastmem_flags = buf.clone();
        fastmem_flags[14..16].copy_from_slice(&CACHE_FLAG_FASTMEM.to_le_bytes());
        let loaded = LoadedModule::read_streaming(Cursor::new(&fastmem_flags), make_exec).unwrap();
        assert_eq!(loaded.flags(), CACHE_FLAG_FASTMEM);

        // Short ExecBuffer returned by allocator.
        let err = LoadedModule::read_streaming(Cursor::new(&buf), |len, fill| {
            let mut mem = vec![0u8; len].into_boxed_slice();
            fill(&mut mem)?;
            let ptr = mem.as_ptr();
            Ok(unsafe { ExecBuffer::from_external(ptr, len - 1, Some(Box::new(move || drop(mem)))) })
        });
        assert!(err.is_err());

        // Trailing byte after code payload.
        let mut trailing = buf.clone();
        trailing.push(0xAA);
        assert!(LoadedModule::read_streaming(Cursor::new(&trailing), make_exec).is_err());
    }
}
