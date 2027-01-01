//! Opt-out on-demand lazy compilation fallback for missed indirect targets,
//! dynamic overlays, patched AOT functions, and pure-lazy (`empty_lazy`) execution.

use std::cell::{Cell, UnsafeCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crate::arch::arm32::abi::Arm32Context;
use crate::arch::arm32::discover::{explore_single, Mode};
use crate::arch::ppc32::abi::Ppc32Context;
use crate::arch::ppc32::discover::explore_single_fast as explore_ppc32_single_fast;
use crate::arch::ppc32::lift as ppc32_lift;
use crate::arch::GuestArch;
#[cfg(not(target_os = "horizon"))]
use crate::backend::abi::ContextOffsets;
use crate::backend::{ir_a64, ir_x64, rt_a64, rt_x64, HostArch};
use crate::ir::IrArena;
use crate::runtime::cache::{
    CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM_FAULT, CACHE_FLAG_FASTMEM_MASKED,
    CACHE_FLAG_NO_BUDGET, CACHE_FLAG_NO_VERIFY_RET, CACHE_FLAG_PPC_MSR_FP, CACHE_FLAG_X64_FMA3,
};
#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
use crate::runtime::fault::{self, FaultEntry, FaultRegionGuard};
use crate::runtime::jit_slab::{DEFAULT_SLAB_BYTES, MAX_SLAB_BYTES};
#[cfg(not(target_os = "horizon"))]
use crate::runtime::jit_slab::JitSlab;
use crate::runtime::{CompileOptions, MemoryMode};

/// Default maximum guest instructions explored per lazily compiled function.
pub const DEFAULT_MAX_INSNS_PER_FN: usize = 4096;

/// Default maximum guest byte span covered by a single lazily compiled function (256 KiB).
pub const DEFAULT_MAX_SPAN_BYTES: u32 = 256 * 1024;

/// Maximum guest byte span allowed for a single lazily compiled function (16 MiB).
pub const MAX_LAZY_SPAN_BYTES: u32 = 16 * 1024 * 1024;

/// Default maximum number of live dynamic `JitSlab`s per module (4 × 8 MiB = 32 MiB cap).
pub const DEFAULT_MAX_SLABS: usize = 4;

/// Maximum combined dynamic slab reservation across all live slabs in a module (1 GiB).
pub const MAX_TOTAL_SLAB_BYTES: usize = 1024 * 1024 * 1024;

/// Maximum number of deduplicated lazy entry hints retained per module.
const MAX_DISCOVERED_HINTS: usize = 65_536;

/// Fault-free reader closure type for [`CodeReader::Custom`].
pub type CustomCodeReaderFn = Box<dyn Fn(u32, &mut [u8]) -> usize + Send>;

/// Fault-free guest instruction byte source used by the lazy compiler.
///
/// Readers MUST never invoke guest I/O fault handlers or dereference unmapped pages.
#[derive(Default)]
pub enum CodeReader {
    /// Default zero-config reader: reads directly from `ctx.read_pages[addr >> 12]`
    /// whenever non-null and the module uses `MemoryMode::PageTable`.
    ///
    /// On `Fastmem` modules this variant is a safe no-op returning `0` bytes so
    /// `ctx.read_pages` (which holds a flat arena pointer) is never dereferenced
    /// as a page table.
    #[default]
    PageTable,
    /// Reads from an immutable owned byte buffer mapped at `base`.
    StaticSlice { base: u32, bytes: Arc<[u8]> },
    /// Custom fault-free reader: writes contiguous readable bytes starting at `addr`
    /// into `out` and returns the number of bytes written (`0` if unmapped).
    Custom(CustomCodeReaderFn),
}

impl CodeReader {
    #[inline]
    fn read_bytes_from_pages(
        &self,
        addr: u32,
        out: &mut [u8],
        flags: u16,
        read_pages: Option<*const *mut u8>,
    ) -> usize {
        if out.is_empty() {
            return 0;
        }
        match self {
            CodeReader::PageTable => {
                if (flags & CACHE_FLAG_FASTMEM) != 0 {
                    return 0;
                }
                let Some(read_pages) = read_pages else {
                    return 0;
                };
                if read_pages.is_null() {
                    return 0;
                }
                let page_idx = (addr >> 12) as usize;
                let page = unsafe { *read_pages.add(page_idx) };
                if page.is_null() {
                    return 0;
                }
                let off = (addr & 0xFFF) as usize;
                let avail = (0x1000 - off).min(out.len());
                unsafe {
                    std::ptr::copy_nonoverlapping(page.add(off), out.as_mut_ptr(), avail);
                }
                avail
            }
            CodeReader::StaticSlice { base, bytes } => {
                let Some(off) = addr.checked_sub(*base) else {
                    return 0;
                };
                let off = off as usize;
                if off >= bytes.len() {
                    return 0;
                }
                let avail = (bytes.len() - off).min(out.len());
                out[..avail].copy_from_slice(&bytes[off..off + avail]);
                avail
            }
            CodeReader::Custom(reader) => reader(addr, out).min(out.len()),
        }
    }

    #[inline]
    fn read_bytes(
        &self,
        addr: u32,
        out: &mut [u8],
        flags: u16,
        ctx: Option<&Arm32Context>,
    ) -> usize {
        self.read_bytes_from_pages(addr, out, flags, ctx.map(|c| c.read_pages))
    }

    #[inline]
    fn read_bytes_ppc32(
        &self,
        addr: u32,
        out: &mut [u8],
        flags: u16,
        ctx: Option<&Ppc32Context>,
    ) -> usize {
        self.read_bytes_from_pages(addr, out, flags, ctx.map(|c| c.read_pages))
    }
}

/// Configuration for Quench's built-in lazy on-demand compilation fallback.
pub struct LazyConfig {
    /// Virtual reservation size of each dynamic W^X `JitSlab` in bytes (default: 8 MiB, max: 64 MiB).
    pub slab_bytes: usize,
    /// Maximum number of live slabs before retiring/recycling (default: 4).
    pub max_slabs: usize,
    /// Maximum guest instructions discovered per lazily compiled function (default: 4096).
    pub max_insns_per_fn: usize,
    /// Maximum guest byte span covered by a single lazy function (default: 256 KiB).
    pub max_span_bytes: u32,
    /// Optional executable guest address allowlist `[start, end)`. Empty allows any mapped page.
    pub code_ranges: Vec<(u32, u32)>,
    /// Fold PC-relative literal loads inside lazy functions (default: `false` for overlay safety).
    pub fold_literals: bool,
    /// Emit `FPSCR.LEN != 0` short-vector checks in lazy functions (default: `true`).
    pub emit_vfp_vectors: bool,
    /// Record lazily discovered entry keys (`guest_pc | thumb`) for `.hints` export (default: `true`).
    pub record_hints: bool,
    /// Fastmem address mask when loading a masked-fastmem v1 cache from disk without an in-memory mask.
    pub fastmem_mask: Option<u32>,
    /// Guest PCs (e.g. OS idle/spin-wait loops) where explicit branches emit `IrOp::Yield` (`EXIT_BUDGET`).
    ///
    /// Currently applies to PPC32 modules only (ignored on ARM32).
    pub yield_pcs: Vec<u32>,
    /// Fault-free guest instruction source (default: [`CodeReader::PageTable`]).
    pub reader: CodeReader,
}

impl Default for LazyConfig {
    fn default() -> Self {
        Self {
            slab_bytes: DEFAULT_SLAB_BYTES,
            max_slabs: DEFAULT_MAX_SLABS,
            max_insns_per_fn: DEFAULT_MAX_INSNS_PER_FN,
            max_span_bytes: DEFAULT_MAX_SPAN_BYTES,
            code_ranges: Vec::new(),
            fold_literals: false,
            emit_vfp_vectors: true,
            record_hints: true,
            fastmem_mask: None,
            yield_pcs: Vec::new(),
            reader: CodeReader::PageTable,
        }
    }
}

impl LazyConfig {
    pub fn with_slab_bytes(mut self, slab_bytes: usize) -> Self {
        self.slab_bytes = slab_bytes;
        self
    }

    pub fn with_max_slabs(mut self, max_slabs: usize) -> Self {
        self.max_slabs = max_slabs;
        self
    }

    pub fn with_max_insns(mut self, max_insns_per_fn: usize) -> Self {
        self.max_insns_per_fn = max_insns_per_fn;
        self
    }

    pub fn with_max_span_bytes(mut self, max_span_bytes: u32) -> Self {
        self.max_span_bytes = max_span_bytes;
        self
    }

    pub fn with_code_ranges(mut self, code_ranges: Vec<(u32, u32)>) -> Self {
        self.code_ranges = code_ranges;
        self
    }

    pub fn with_fold_literals(mut self, fold_literals: bool) -> Self {
        self.fold_literals = fold_literals;
        self
    }

    pub fn with_emit_vfp_vectors(mut self, emit_vfp_vectors: bool) -> Self {
        self.emit_vfp_vectors = emit_vfp_vectors;
        self
    }

    pub fn with_record_hints(mut self, record_hints: bool) -> Self {
        self.record_hints = record_hints;
        self
    }

    pub fn with_fastmem_mask(mut self, fastmem_mask: Option<u32>) -> Self {
        self.fastmem_mask = fastmem_mask;
        self
    }

    pub fn with_yield_pcs(mut self, yield_pcs: Vec<u32>) -> Self {
        self.yield_pcs = yield_pcs;
        self
    }

    pub fn with_reader(mut self, reader: CodeReader) -> Self {
        self.reader = reader;
        self
    }
}

/// Snapshot of lazy compilation counters and dynamic slab usage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LazyStats {
    pub compiled_functions: u64,
    pub compiled_bytes: u64,
    pub slab_count: usize,
    pub retired_slabs: usize,
    pub invalidations: u64,
    pub rejected_misses: u64,
    pub total_compile_ns: u64,
}

#[derive(Clone, Copy)]
struct LazyConfigParams {
    slab_bytes: usize,
    max_slabs: usize,
    max_insns_per_fn: usize,
    max_span_bytes: u32,
    fold_literals: bool,
    emit_vfp_vectors: bool,
    record_hints: bool,
    fastmem_mask: Option<u32>,
}

impl Default for LazyConfigParams {
    fn default() -> Self {
        Self {
            slab_bytes: DEFAULT_SLAB_BYTES,
            max_slabs: DEFAULT_MAX_SLABS,
            max_insns_per_fn: DEFAULT_MAX_INSNS_PER_FN,
            max_span_bytes: DEFAULT_MAX_SPAN_BYTES,
            fold_literals: false,
            emit_vfp_vectors: true,
            record_hints: true,
            fastmem_mask: None,
        }
    }
}

#[cfg(not(target_os = "horizon"))]
enum SlabStubs {
    X64(rt_x64::RuntimeStubs),
    A64(rt_a64::RuntimeStubs),
}

#[cfg(not(target_os = "horizon"))]
struct ActiveSlab {
    // Declared BEFORE `slab` so Rust drops and unregisters the fault region
    // before `slab` unmaps executable memory.
    #[cfg(target_pointer_width = "64")]
    fault_region: Option<FaultRegionGuard>,
    #[cfg(target_pointer_width = "64")]
    fault_entries: Vec<FaultEntry>,
    slab: JitSlab,
    stubs: SlabStubs,
}

#[cfg(not(target_os = "horizon"))]
impl ActiveSlab {
    fn new(
        capacity: usize,
        guest_arch: GuestArch,
        host_arch: HostArch,
        options: CompileOptions,
    ) -> Result<Self, String> {
        let mut slab = if options.memory_mode == MemoryMode::FaultFastmem {
            JitSlab::new_patchable(capacity)?
        } else {
            JitSlab::new(capacity)?
        };
        let stubs = Self::emit_header_into(&mut slab, guest_arch, host_arch, options)?;
        Ok(Self {
            #[cfg(target_pointer_width = "64")]
            fault_region: None,
            #[cfg(target_pointer_width = "64")]
            fault_entries: Vec::new(),
            slab,
            stubs,
        })
    }

    fn emit_header_into(
        slab: &mut JitSlab,
        guest_arch: GuestArch,
        host_arch: HostArch,
        options: CompileOptions,
    ) -> Result<SlabStubs, String> {
        let abi = match guest_arch {
            GuestArch::Arm32 => ContextOffsets::ARM32,
            GuestArch::Ppc32 => ContextOffsets::PPC32,
        };
        match host_arch {
            HostArch::X86_64 => {
                let hdr = rt_x64::emit_stub_header_for(options, abi);
                let (off, _) = slab.append_aligned(16, &hdr.bytes)?;
                debug_assert_eq!(off, 0);
                Ok(SlabStubs::X64(hdr.stubs))
            }
            HostArch::AArch64 => {
                let hdr = rt_a64::emit_stub_header_for(options, abi);
                let (off, _) = slab.append_aligned(4, &hdr.bytes)?;
                debug_assert_eq!(off, 0);
                Ok(SlabStubs::A64(hdr.stubs))
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LazyEntry {
    rx_body: *const u8,
    fn_id: usize,
    is_entry: bool,
}

struct LazyFnRecord {
    spans: Vec<(u32, u32)>,
    keys: Vec<u32>,
}

enum UnpatchedLazyFn {
    X64(rt_x64::UnpatchedX64Fn),
    A64(rt_a64::UnpatchedA64Fn),
}

impl UnpatchedLazyFn {
    fn align(&self) -> usize {
        match self {
            Self::X64(f) => f.align,
            Self::A64(f) => f.align,
        }
    }

    fn code_len(&self) -> usize {
        match self {
            Self::X64(f) => f.code.len(),
            Self::A64(f) => f.code.len(),
        }
    }

    fn entry_key(&self) -> u32 {
        match self {
            Self::X64(f) => f.entry_key,
            Self::A64(f) => f.entry_key,
        }
    }

    fn entry_local(&self) -> u32 {
        match self {
            Self::X64(f) => f.entry_local,
            Self::A64(f) => f.entry_local,
        }
    }

    fn labels(&self) -> &[(u32, u32)] {
        match self {
            Self::X64(f) => &f.labels,
            Self::A64(f) => &f.labels,
        }
    }

    #[cfg(not(target_os = "horizon"))]
    fn patch_for_slab(&mut self, base_offset: usize, stubs: &SlabStubs) -> Result<(), String> {
        match (self, stubs) {
            (Self::X64(f), SlabStubs::X64(s)) => f.patch_for_slab(base_offset, s),
            (Self::A64(f), SlabStubs::A64(s)) => f.patch_for_slab(base_offset, s),
            _ => Err("lazy function target architecture does not match slab stub header".to_owned()),
        }
    }
}

#[derive(Default)]
struct LazyState {
    #[cfg(not(target_os = "horizon"))]
    slabs: Vec<ActiveSlab>,
    #[cfg(not(target_os = "horizon"))]
    stub_header_len: Option<usize>,
    entries: HashMap<u32, LazyEntry>,
    functions: Vec<Option<LazyFnRecord>>,
    page_fns: HashMap<u32, Vec<usize>>,
    free_fn_ids: Vec<usize>,
    discovered_hints: Vec<u32>,
    discovered_set: HashSet<u32>,
    invalidate_gen: u64,
    pending_gc: bool,
    ir_x64_scratch: Option<Box<ir_x64::LazyIrScratch>>,
    ir_a64_scratch: Option<Box<ir_a64::LazyIrScratch>>,
    ppc32_arena: Option<Box<IrArena>>,
    ppc32_lift_scratch: Option<Box<ppc32_lift::LiftScratch>>,
    stats: LazyStats,
}

impl LazyState {
    #[cfg(not(target_os = "horizon"))]
    fn reclaim_slabs(&mut self) {
        self.entries.clear();
        self.functions.clear();
        self.page_fns.clear();
        self.free_fn_ids.clear();
        let retired = self.slabs.len();
        self.slabs.clear();
        self.stats.slab_count = 0;
        self.stats.retired_slabs = self.stats.retired_slabs.saturating_add(retired);
        self.pending_gc = false;
    }

    #[cfg(target_os = "horizon")]
    fn reclaim_slabs(&mut self) {
        self.entries.clear();
        self.functions.clear();
        self.page_fns.clear();
        self.free_fn_ids.clear();
        self.pending_gc = false;
    }
}

/// Result of a lazy lookup/compile attempt, distinguishing definitively uncompilable
/// targets (safe to negative-cache in `icache`) from transiently skipped ones.
///
/// `reclaimed` is `true` whenever existing dynamic slabs were reclaimed during
/// the call (even if a subsequent slab allocation failed); callers must clear
/// their inline `icache` before installing any new slot.
pub(crate) enum LazyLookup {
    Hit { rx: *const u8, reclaimed: bool },
    MissCacheable { reclaimed: bool },
    MissTransient { reclaimed: bool },
}

/// Single-threaded interior-mutable lazy compiler state owned by [`crate::runtime::LoadedModule`].
///
/// Safety invariant: `reader` lives OUTSIDE `UnsafeCell<LazyState>` and `compiling` prevents
/// re-entrant mutation, so a user-supplied `CodeReader::Custom` closure can never observe or
/// create aliased `&mut LazyState` references.
pub(crate) struct LazyRuntime {
    enabled: Cell<bool>,
    compiling: Cell<bool>,
    params: LazyConfigParams,
    code_ranges: Vec<(u32, u32)>,
    ppc32_yield_pcs: Vec<u32>,
    reader: CodeReader,
    state: UnsafeCell<LazyState>,
}

impl LazyRuntime {
    pub(crate) fn default_opt_out() -> Self {
        Self {
            enabled: Cell::new(true),
            compiling: Cell::new(false),
            params: LazyConfigParams::default(),
            code_ranges: Vec::new(),
            ppc32_yield_pcs: Vec::new(),
            reader: CodeReader::PageTable,
            state: UnsafeCell::new(LazyState::default()),
        }
    }

    pub(crate) fn from_config(
        flags: u16,
        module_fastmem_mask: Option<u32>,
        config: LazyConfig,
    ) -> Result<Self, String> {
        let min_page = host_page_size();
        if config.slab_bytes < min_page || config.slab_bytes > MAX_SLAB_BYTES {
            return Err(format!(
                "invalid LazyConfig::slab_bytes {} (must be in {}..={MAX_SLAB_BYTES})",
                config.slab_bytes, min_page
            ));
        }
        if config.max_slabs == 0 {
            return Err("invalid LazyConfig::max_slabs 0 (must be >= 1)".to_owned());
        }
        if config
            .slab_bytes
            .checked_mul(config.max_slabs)
            .is_none_or(|t| t > MAX_TOTAL_SLAB_BYTES)
        {
            return Err(format!(
                "invalid LazyConfig slab budget {} * {} (must be <= {MAX_TOTAL_SLAB_BYTES})",
                config.slab_bytes, config.max_slabs
            ));
        }
        if config.max_insns_per_fn == 0 {
            return Err("invalid LazyConfig::max_insns_per_fn 0 (must be >= 1)".to_owned());
        }
        if config.max_span_bytes == 0 || config.max_span_bytes > MAX_LAZY_SPAN_BYTES {
            return Err(format!(
                "invalid LazyConfig::max_span_bytes {} (must be in 1..={MAX_LAZY_SPAN_BYTES})",
                config.max_span_bytes
            ));
        }
        if let Some(&(s, e)) = config.code_ranges.iter().find(|&&(s, e)| s >= e) {
            return Err(format!(
                "invalid LazyConfig::code_ranges entry [0x{s:08X}, 0x{e:08X}) (start must be < end)"
            ));
        }
        if (flags & CACHE_FLAG_FASTMEM) != 0 {
            if matches!(config.reader, CodeReader::PageTable) {
                return Err(
                    "cannot use CodeReader::PageTable with a Fastmem module; supply CodeReader::StaticSlice or CodeReader::Custom (e.g. FastmemArena::read_mapped_prefix)".to_owned(),
                );
            }
            if (flags & CACHE_FLAG_FASTMEM_MASKED) == 0 && config.fastmem_mask.is_some() {
                return Err(
                    "LazyConfig::fastmem_mask is only valid for masked Fastmem modules".to_owned(),
                );
            }
            if (flags & CACHE_FLAG_FASTMEM_MASKED) != 0 {
                match (module_fastmem_mask, config.fastmem_mask) {
                    (Some(a), Some(b)) if a != b => {
                        return Err(format!(
                            "LazyConfig::fastmem_mask (0x{b:08X}) conflicts with module fastmem mask (0x{a:08X})"
                        ));
                    }
                    (None, None) => {
                        return Err(
                            "masked Fastmem module requires LazyConfig::fastmem_mask when loaded from a v1 disk cache".to_owned(),
                        );
                    }
                    _ => {}
                }
            }
        } else if config.fastmem_mask.is_some() {
            return Err(
                "LazyConfig::fastmem_mask is only valid for masked Fastmem modules".to_owned(),
            );
        }
        let mut ppc32_yield_pcs: Vec<u32> =
            config.yield_pcs.into_iter().map(|pc| pc & !3).collect();
        ppc32_yield_pcs.sort_unstable();
        ppc32_yield_pcs.dedup();
        Ok(Self {
            enabled: Cell::new(true),
            compiling: Cell::new(false),
            params: LazyConfigParams {
                slab_bytes: config.slab_bytes,
                max_slabs: config.max_slabs,
                max_insns_per_fn: config.max_insns_per_fn,
                max_span_bytes: config.max_span_bytes,
                fold_literals: config.fold_literals,
                emit_vfp_vectors: config.emit_vfp_vectors,
                record_hints: config.record_hints,
                fastmem_mask: config.fastmem_mask,
            },
            code_ranges: config.code_ranges,
            ppc32_yield_pcs,
            reader: config.reader,
            state: UnsafeCell::new(LazyState::default()),
        })
    }

    #[inline]
    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled.get()
    }

    #[inline]
    pub(crate) fn set_enabled(&self, enabled: bool) {
        self.enabled.set(enabled);
    }

    #[inline]
    pub(crate) fn needs_ctx_to_compile(&self, flags: u16) -> bool {
        self.enabled.get()
            && (flags & CACHE_FLAG_FASTMEM) == 0
            && matches!(self.reader, CodeReader::PageTable)
    }

    #[inline]
    pub(crate) fn lookup_existing(&self, key: u32) -> Option<*const u8> {
        let state = unsafe { &*self.state.get() };
        state.entries.get(&key).map(|e| e.rx_body)
    }

    #[inline]
    fn compile_options_for_module(
        &self,
        host_arch: HostArch,
        flags: u16,
        module_fastmem_mask: Option<u32>,
    ) -> Option<CompileOptions> {
        let memory_mode = if (flags & CACHE_FLAG_FASTMEM) != 0 {
            if (flags & CACHE_FLAG_FASTMEM_FAULT) != 0 {
                MemoryMode::FaultFastmem
            } else if (flags & CACHE_FLAG_FASTMEM_MASKED) != 0 {
                let mask = module_fastmem_mask.or(self.params.fastmem_mask)?;
                MemoryMode::Fastmem { mask: Some(mask) }
            } else {
                MemoryMode::Fastmem { mask: None }
            }
        } else {
            MemoryMode::PageTable
        };
        Some(CompileOptions {
            target: host_arch,
            fold_text_literals: self.params.fold_literals,
            emit_vfp_vectors: self.params.emit_vfp_vectors,
            threads: Some(1),
            memory_mode,
            emit_budget_checks: (flags & CACHE_FLAG_NO_BUDGET) == 0,
            verify_return_pc: (flags & CACHE_FLAG_NO_VERIFY_RET) == 0,
            emit_stale_checks: false,
            use_x64_fma3: (flags & CACHE_FLAG_X64_FMA3) != 0,
            check_ppc_msr_fp: (flags & CACHE_FLAG_PPC_MSR_FP) != 0,
        })
    }

    pub(crate) fn compile_on_miss(
        &self,
        host_arch: HostArch,
        flags: u16,
        module_fastmem_mask: Option<u32>,
        in_enter: bool,
        key: u32,
        ctx: Option<&Arm32Context>,
    ) -> LazyLookup {
        if !self.enabled.get() || self.compiling.get() {
            return LazyLookup::MissTransient { reclaimed: false };
        }
        if in_enter && unsafe { (*self.state.get()).pending_gc } {
            return LazyLookup::MissTransient { reclaimed: false };
        }
        if Some(host_arch) != HostArch::native() {
            return LazyLookup::MissCacheable { reclaimed: false };
        }
        if (flags & CACHE_FLAG_FASTMEM) != 0 && matches!(self.reader, CodeReader::PageTable) {
            return LazyLookup::MissCacheable { reclaimed: false };
        }
        if matches!(self.reader, CodeReader::PageTable) && ctx.is_none() {
            return LazyLookup::MissTransient { reclaimed: false };
        }
        let Some(mut options) =
            self.compile_options_for_module(host_arch, flags, module_fastmem_mask)
        else {
            return LazyLookup::MissCacheable { reclaimed: false };
        };

        let mode = if (key & 1) != 0 {
            Mode::Thumb
        } else {
            Mode::Arm
        };
        let addr = key & !1;
        if mode == Mode::Arm && (addr & 3) != 0 {
            unsafe {
                let state = &mut *self.state.get();
                state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
            }
            return LazyLookup::MissCacheable { reclaimed: false };
        }
        if !self.code_ranges.is_empty()
            && !self
                .code_ranges
                .iter()
                .any(|&(s, e)| s < e && addr >= s && addr < e)
        {
            unsafe {
                let state = &mut *self.state.get();
                state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
            }
            return LazyLookup::MissCacheable { reclaimed: false };
        }

        struct CompileGuard<'a>(&'a Cell<bool>);
        impl Drop for CompileGuard<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        self.compiling.set(true);
        let _guard = CompileGuard(&self.compiling);

        let gen_before = unsafe { (*self.state.get()).invalidate_gen };
        let start = Instant::now();
        let reader = &self.reader;
        let mut read_fn = |guest_addr: u32, dst: &mut [u8]| -> usize {
            reader.read_bytes(guest_addr, dst, flags, ctx)
        };
        let Some(explored) = explore_single(
            addr,
            mode,
            self.params.max_insns_per_fn,
            self.params.max_span_bytes,
            &self.code_ranges,
            &mut read_fn,
        ) else {
            unsafe {
                let state = &mut *self.state.get();
                state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
            }
            return LazyLookup::MissCacheable { reclaimed: false };
        };

        if explored.has_unmapped_gaps {
            options.fold_text_literals = false;
        }

        let mut unpatched = match host_arch {
            HostArch::X86_64 => {
                // Safety: `explore_single` (which calls user `self.reader`) already returned,
                // and this mutable borrow ends before `commit_compiled`.
                let state = unsafe { &mut *self.state.get() };
                let scratch = state
                    .ir_x64_scratch
                    .get_or_insert_with(|| Box::new(ir_x64::LazyIrScratch::new()));
                UnpatchedLazyFn::X64(ir_x64::compile_single_unpatched_with_scratch(
                    addr,
                    &explored.func,
                    &explored.segment,
                    options,
                    scratch,
                ))
            }
            HostArch::AArch64 => {
                let state = unsafe { &mut *self.state.get() };
                let scratch = state
                    .ir_a64_scratch
                    .get_or_insert_with(|| Box::new(ir_a64::LazyIrScratch::new()));
                UnpatchedLazyFn::A64(ir_a64::compile_single_unpatched_with_scratch(
                    addr,
                    &explored.func,
                    &explored.segment,
                    options,
                    scratch,
                ))
            }
        };

        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.commit_compiled(
            GuestArch::Arm32,
            &mut unpatched,
            host_arch,
            options,
            in_enter,
            gen_before,
            elapsed_ns,
        )
    }

    pub(crate) fn compile_on_miss_ppc32(
        &self,
        host_arch: HostArch,
        flags: u16,
        module_fastmem_mask: Option<u32>,
        in_enter: bool,
        key: u32,
        ctx: Option<&Ppc32Context>,
    ) -> LazyLookup {
        if !self.enabled.get() || self.compiling.get() {
            return LazyLookup::MissTransient { reclaimed: false };
        }
        if in_enter && unsafe { (*self.state.get()).pending_gc } {
            return LazyLookup::MissTransient { reclaimed: false };
        }
        if Some(host_arch) != HostArch::native() {
            return LazyLookup::MissCacheable { reclaimed: false };
        }
        if (flags & CACHE_FLAG_FASTMEM) != 0 && matches!(self.reader, CodeReader::PageTable) {
            return LazyLookup::MissCacheable { reclaimed: false };
        }
        if matches!(self.reader, CodeReader::PageTable) && ctx.is_none() {
            return LazyLookup::MissTransient { reclaimed: false };
        }
        let Some(mut options) =
            self.compile_options_for_module(host_arch, flags, module_fastmem_mask)
        else {
            return LazyLookup::MissCacheable { reclaimed: false };
        };

        let addr = key & !3;
        if !self.code_ranges.is_empty()
            && !self
                .code_ranges
                .iter()
                .any(|&(s, e)| s < e && addr >= s && addr < e)
        {
            unsafe {
                let state = &mut *self.state.get();
                state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
            }
            return LazyLookup::MissCacheable { reclaimed: false };
        }

        struct CompileGuard<'a>(&'a Cell<bool>);
        impl Drop for CompileGuard<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        self.compiling.set(true);
        let _guard = CompileGuard(&self.compiling);

        let gen_before = unsafe { (*self.state.get()).invalidate_gen };
        let start = Instant::now();
        let reader = &self.reader;
        let mut read_word = |guest_addr: u32| -> Option<u32> {
            let mut b = [0u8; 4];
            let n = reader.read_bytes_ppc32(guest_addr, &mut b, flags, ctx);
            if n == 4 {
                Some(u32::from_be_bytes(b))
            } else if n > 0 {
                let mut got = n;
                while got < 4 {
                    let next = guest_addr.checked_add(got as u32)?;
                    let k = reader.read_bytes_ppc32(next, &mut b[got..], flags, ctx);
                    if k == 0 {
                        return None;
                    }
                    got += k;
                }
                Some(u32::from_be_bytes(b))
            } else {
                None
            }
        };
        let Some(explored) = explore_ppc32_single_fast(
            addr,
            &mut read_word,
            self.params.max_insns_per_fn,
            self.params.max_span_bytes,
            &self.code_ranges,
        ) else {
            unsafe {
                let state = &mut *self.state.get();
                state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
            }
            return LazyLookup::MissCacheable { reclaimed: false };
        };

        if explored.hit_unmapped {
            options.fold_text_literals = false;
        }

        let mut spans: Vec<(u32, u32)> = Vec::new();
        for &(insn_pc, _) in &explored.func.instructions {
            let start = insn_pc & !3;
            let end = start.saturating_add(4);
            if let Some(last) = spans.last_mut() {
                if start <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            spans.push((start, end));
        }

        let mut unpatched = {
            let state = unsafe { &mut *self.state.get() };
            let arena = state
                .ppc32_arena
                .get_or_insert_with(|| Box::new(IrArena::new()));
            let lift_scratch = state
                .ppc32_lift_scratch
                .get_or_insert_with(|| Box::new(ppc32_lift::LiftScratch::new()));
            let known_fn = |k: u32| (k & !3) == addr;
            ppc32_lift::lift_function_with_scratch(
                addr,
                &explored.func,
                u32::MAX,
                &explored.segment,
                &known_fn,
                &self.ppc32_yield_pcs,
                options,
                arena,
                lift_scratch,
            );
            match host_arch {
                HostArch::X86_64 => {
                    let scratch = state
                        .ir_x64_scratch
                        .get_or_insert_with(|| Box::new(ir_x64::LazyIrScratch::new()));
                    let mut u =
                        ir_x64::compile_ppc32_single_ir_unpatched_with_scratch(arena, options, scratch);
                    u.spans = spans;
                    UnpatchedLazyFn::X64(u)
                }
                HostArch::AArch64 => {
                    let scratch = state
                        .ir_a64_scratch
                        .get_or_insert_with(|| Box::new(ir_a64::LazyIrScratch::new()));
                    let mut u =
                        ir_a64::compile_ppc32_single_ir_unpatched_with_scratch(arena, options, scratch);
                    u.spans = spans;
                    UnpatchedLazyFn::A64(u)
                }
            }
        };

        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        self.commit_compiled(
            GuestArch::Ppc32,
            &mut unpatched,
            host_arch,
            options,
            in_enter,
            gen_before,
            elapsed_ns,
        )
    }

    #[cfg(target_os = "horizon")]
    #[allow(clippy::too_many_arguments)]
    fn commit_compiled(
        &self,
        _guest_arch: GuestArch,
        _unpatched: &mut UnpatchedLazyFn,
        _host_arch: HostArch,
        _options: CompileOptions,
        _in_enter: bool,
        _gen_before: u64,
        _elapsed_ns: u64,
    ) -> LazyLookup {
        unsafe {
            let state = &mut *self.state.get();
            state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
        }
        LazyLookup::MissCacheable { reclaimed: false }
    }

    #[cfg(not(target_os = "horizon"))]
    #[allow(clippy::too_many_arguments)]
    fn commit_compiled(
        &self,
        guest_arch: GuestArch,
        unpatched: &mut UnpatchedLazyFn,
        host_arch: HostArch,
        options: CompileOptions,
        in_enter: bool,
        gen_before: u64,
        elapsed_ns: u64,
    ) -> LazyLookup {
        let align = unpatched.align();
        let code_len = unpatched.code_len();
        let entry_key = unpatched.entry_key();
        let entry_local = unpatched.entry_local();
        let (result, warn_msg) = {
            let state = unsafe { &mut *self.state.get() };
            if state.invalidate_gen != gen_before {
                (LazyLookup::MissTransient { reclaimed: false }, None)
            } else {
                let header_len = state.stub_header_len.unwrap_or(0);
                let slab_cap = state
                    .slabs
                    .first()
                    .map(|s| s.slab.capacity())
                    .unwrap_or(self.params.slab_bytes);
                let need_overflow = !align.max(1).is_power_of_two()
                    || header_len
                        .checked_next_multiple_of(align.max(1))
                        .and_then(|s| s.checked_add(code_len))
                        .is_none_or(|end| end > slab_cap);
                if need_overflow {
                    state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
                    (LazyLookup::MissCacheable { reclaimed: false }, None)
                } else {
                    self.commit_into_slabs(
                        state,
                        guest_arch,
                        unpatched,
                        host_arch,
                        options,
                        in_enter,
                        align,
                        code_len,
                        entry_key,
                        entry_local,
                        elapsed_ns,
                    )
                }
            }
        };
        if let Some(msg) = warn_msg {
            log::warn!("{msg}");
        }
        result
    }

    #[cfg(not(target_os = "horizon"))]
    #[allow(clippy::too_many_arguments)]
    fn commit_into_slabs(
        &self,
        state: &mut LazyState,
        guest_arch: GuestArch,
        unpatched: &mut UnpatchedLazyFn,
        host_arch: HostArch,
        options: CompileOptions,
        in_enter: bool,
        align: usize,
        code_len: usize,
        entry_key: u32,
        entry_local: u32,
        elapsed_ns: u64,
    ) -> (LazyLookup, Option<String>) {
        let mut reclaimed = false;
        let fits_last = state
            .slabs
            .last()
            .and_then(|s| s.slab.can_fit(align, code_len))
            .is_some();
        if !fits_last {
            if state.slabs.len() < self.params.max_slabs {
                let new_slab =
                    match ActiveSlab::new(self.params.slab_bytes, guest_arch, host_arch, options) {
                        Ok(s) => s,
                        Err(err) => {
                            state.stats.rejected_misses =
                                state.stats.rejected_misses.saturating_add(1);
                            return (
                                LazyLookup::MissTransient { reclaimed },
                                Some(format!("failed to allocate lazy JitSlab: {err}")),
                            );
                        }
                    };
                state.stub_header_len = Some(new_slab.slab.len());
                state.slabs.push(new_slab);
                state.stats.slab_count = state.slabs.len();
            } else if !in_enter {
                state.reclaim_slabs();
                reclaimed = true;
                let new_slab =
                    match ActiveSlab::new(self.params.slab_bytes, guest_arch, host_arch, options) {
                        Ok(s) => s,
                        Err(err) => {
                            state.stats.rejected_misses =
                                state.stats.rejected_misses.saturating_add(1);
                            return (
                                LazyLookup::MissTransient { reclaimed },
                                Some(format!("failed to reallocate lazy JitSlab after GC: {err}")),
                            );
                        }
                    };
                state.stub_header_len = Some(new_slab.slab.len());
                state.slabs.push(new_slab);
                state.stats.slab_count = state.slabs.len();
            } else {
                // Never unmap or reset slabs while host stack frames may return into them.
                state.pending_gc = true;
                return (LazyLookup::MissTransient { reclaimed }, None);
            }
        }

        let Some(active) = state.slabs.last_mut() else {
            return (LazyLookup::MissTransient { reclaimed }, None);
        };
        let Some(base_offset) = active.slab.can_fit(align, code_len) else {
            // Function exceeds even an empty slab's usable capacity after stub header.
            state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
            return (LazyLookup::MissCacheable { reclaimed }, None);
        };

        let labels_copy: Vec<(u32, u32)> = unpatched.labels().to_vec();
        if (entry_local as usize) > code_len
            || labels_copy
                .iter()
                .any(|&(_, local_byte_off)| (local_byte_off as usize) > code_len)
        {
            state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
            return (
                LazyLookup::MissCacheable { reclaimed },
                Some(format!(
                    "lazy function 0x{entry_key:08X} label offset exceeds emitted code length ({code_len})"
                )),
            );
        }

        if let Err(err) = unpatched.patch_for_slab(base_offset, &active.stubs) {
            state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
            return (
                LazyLookup::MissCacheable { reclaimed },
                Some(format!("failed to patch lazy function 0x{entry_key:08X}: {err}")),
            );
        }

        let (code, spans, fault_entries) = match unpatched {
            UnpatchedLazyFn::X64(f) => (
                std::mem::take(&mut f.code),
                std::mem::take(&mut f.spans),
                std::mem::take(&mut f.fault_entries),
            ),
            UnpatchedLazyFn::A64(f) => (
                std::mem::take(&mut f.code),
                std::mem::take(&mut f.spans),
                std::mem::take(&mut f.fault_entries),
            ),
        };

        #[cfg(target_pointer_width = "64")]
        let candidate_faults: Option<Vec<FaultEntry>> = if !fault_entries.is_empty() {
            let base_u32 = match u32::try_from(base_offset) {
                Ok(v) => v,
                Err(_) => {
                    state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
                    return (
                        LazyLookup::MissTransient { reclaimed },
                        Some(format!(
                            "lazy slab offset overflow for function 0x{entry_key:08X}"
                        )),
                    );
                }
            };
            let mut candidate =
                Vec::with_capacity(active.fault_entries.len() + fault_entries.len());
            candidate.extend_from_slice(&active.fault_entries);
            for (f_off, c_off) in fault_entries {
                if (f_off as usize) >= code_len || (c_off as usize) >= code_len || f_off == c_off {
                    state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
                    return (
                        LazyLookup::MissCacheable { reclaimed },
                        Some(format!(
                            "invalid fault entry (0x{f_off:X}, 0x{c_off:X}) for lazy function 0x{entry_key:08X}"
                        )),
                    );
                }
                let (Some(fault_off), Some(cold_off)) =
                    (base_u32.checked_add(f_off), base_u32.checked_add(c_off))
                else {
                    state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
                    return (
                        LazyLookup::MissTransient { reclaimed },
                        Some(format!(
                            "fault table offset overflow for lazy function 0x{entry_key:08X}"
                        )),
                    );
                };
                candidate.push(FaultEntry {
                    fault_off,
                    cold_off,
                });
            }
            if candidate
                .windows(2)
                .any(|w| w[0].fault_off >= w[1].fault_off)
            {
                candidate.sort_unstable_by_key(|e| e.fault_off);
                if candidate
                    .windows(2)
                    .any(|w| w[0].fault_off == w[1].fault_off)
                {
                    state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
                    return (
                        LazyLookup::MissCacheable { reclaimed },
                        Some(format!(
                            "duplicate fault_off for lazy function 0x{entry_key:08X}"
                        )),
                    );
                }
            }
            let created_new_guard = active.fault_region.is_none();
            let reg_res = match active.fault_region.as_mut() {
                Some(guard) => guard.update_region(active.slab.capacity(), &candidate),
                None => fault::register_region(
                    active.slab.rx_ptr() as usize,
                    active.slab.patch_rw_ptr() as usize,
                    active.slab.capacity(),
                    &candidate,
                )
                .map(|g| {
                    active.fault_region = Some(g);
                }),
            };
            if let Err(err) = reg_res {
                if created_new_guard {
                    active.fault_region = None;
                }
                state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
                return (
                    LazyLookup::MissTransient { reclaimed },
                    Some(format!(
                        "failed to register fault table for lazy function 0x{entry_key:08X}: {err}"
                    )),
                );
            }
            Some(candidate)
        } else {
            None
        };
        #[cfg(not(target_pointer_width = "64"))]
        let _ = fault_entries;

        let (actual_off, rx_fn_base) = match active.slab.append_aligned(align, &code) {
            Ok(res) => res,
            Err(err) => {
                #[cfg(target_pointer_width = "64")]
                if candidate_faults.is_some() {
                    if active.fault_entries.is_empty() {
                        active.fault_region = None;
                    } else if let Some(guard) = active.fault_region.as_mut() {
                        let _ = guard.update_region(active.slab.capacity(), &active.fault_entries);
                    }
                }
                state.stats.rejected_misses = state.stats.rejected_misses.saturating_add(1);
                return (
                    LazyLookup::MissTransient { reclaimed },
                    Some(format!(
                        "failed to append lazy function 0x{entry_key:08X} to JitSlab: {err}"
                    )),
                );
            }
        };
        debug_assert_eq!(actual_off, base_offset);
        #[cfg(target_pointer_width = "64")]
        if let Some(candidate) = candidate_faults {
            active.fault_entries = candidate;
        }

        let fn_id = if let Some(reused) = state.free_fn_ids.pop() {
            reused
        } else {
            let id = state.functions.len();
            state.functions.push(None);
            id
        };
        let mut owned_keys = Vec::with_capacity(labels_copy.len().max(1));
        for (l_key, local_byte_off) in labels_copy {
            let is_entry = l_key == entry_key;
            let rx_body = unsafe { rx_fn_base.add(local_byte_off as usize) };
            let preserve_existing = state
                .entries
                .get(&l_key)
                .is_some_and(|e| e.is_entry && !is_entry);
            if !preserve_existing {
                state.entries.insert(
                    l_key,
                    LazyEntry {
                        rx_body,
                        fn_id,
                        is_entry,
                    },
                );
                owned_keys.push(l_key);
            }
        }
        let rx_entry = unsafe { rx_fn_base.add(entry_local as usize) };
        if let std::collections::hash_map::Entry::Vacant(e) = state.entries.entry(entry_key) {
            e.insert(LazyEntry {
                rx_body: rx_entry,
                fn_id,
                is_entry: true,
            });
            owned_keys.push(entry_key);
        }

        for &(s, e) in &spans {
            if s >= e {
                continue;
            }
            let ps = s >> 12;
            let pe = (e - 1) >> 12;
            for p in ps..=pe {
                let list = state.page_fns.entry(p).or_default();
                if list.last() != Some(&fn_id) && !list.contains(&fn_id) {
                    list.push(fn_id);
                }
            }
        }
        state.functions[fn_id] = Some(LazyFnRecord {
            spans,
            keys: owned_keys,
        });
        if self.params.record_hints
            && state.discovered_hints.len() < MAX_DISCOVERED_HINTS
            && state.discovered_set.insert(entry_key)
        {
            state.discovered_hints.push(entry_key);
        }
        state.stats.compiled_functions = state.stats.compiled_functions.saturating_add(1);
        state.stats.compiled_bytes = state.stats.compiled_bytes.saturating_add(code_len as u64);
        state.stats.total_compile_ns = state.stats.total_compile_ns.saturating_add(elapsed_ns);
        state.stats.slab_count = state.slabs.len();

        (
            LazyLookup::Hit {
                rx: rx_entry,
                reclaimed,
            },
            None,
        )
    }

    pub(crate) fn invalidate_range(&self, start: u32, end: u32, can_reclaim_slabs: bool) -> usize {
        self.invalidate_range_with_keys(start, end, can_reclaim_slabs, |_| {})
    }

    pub(crate) fn invalidate_range_with_keys(
        &self,
        start: u32,
        end: u32,
        can_reclaim_slabs: bool,
        mut on_key: impl FnMut(u32),
    ) -> usize {
        if start >= end {
            return 0;
        }
        let state = unsafe { &mut *self.state.get() };
        state.invalidate_gen = state.invalidate_gen.wrapping_add(1);
        state.stats.invalidations = state.stats.invalidations.saturating_add(1);
        if state.entries.is_empty() && state.page_fns.is_empty() {
            #[cfg(not(target_os = "horizon"))]
            if !state.slabs.is_empty() {
                if can_reclaim_slabs {
                    state.reclaim_slabs();
                } else if state.slabs.len() >= self.params.max_slabs {
                    state.pending_gc = true;
                }
            }
            #[cfg(target_os = "horizon")]
            if can_reclaim_slabs {
                state.reclaim_slabs();
            }
            return 0;
        }
        let p_start = start >> 12;
        let p_end = (end - 1) >> 12;
        let mut candidates: Vec<usize> = Vec::new();
        if (p_end - p_start) <= 256 {
            for p in p_start..=p_end {
                if let Some(ids) = state.page_fns.get(&p) {
                    candidates.extend_from_slice(ids);
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
        } else {
            candidates.extend(0..state.functions.len());
        }
        let mut removed = 0usize;
        for fn_id in candidates {
            let overlaps = state
                .functions
                .get(fn_id)
                .and_then(|s| s.as_ref())
                .is_some_and(|rec| rec.spans.iter().any(|&(s, e)| s < end && start < e));
            if !overlaps {
                continue;
            }
            let Some(rec) = state.functions[fn_id].take() else {
                continue;
            };
            for &(s, e) in &rec.spans {
                if s >= e {
                    continue;
                }
                let ps = s >> 12;
                let pe = (e - 1) >> 12;
                for p in ps..=pe {
                    if let std::collections::hash_map::Entry::Occupied(mut occ) =
                        state.page_fns.entry(p)
                    {
                        occ.get_mut().retain(|&id| id != fn_id);
                        if occ.get().is_empty() {
                            occ.remove();
                        }
                    }
                }
            }
            for &k in &rec.keys {
                on_key(k);
                if state.entries.get(&k).is_some_and(|e| e.fn_id == fn_id) {
                    state.entries.remove(&k);
                }
            }
            state.free_fn_ids.push(fn_id);
            removed += 1;
        }
        if state.entries.is_empty() {
            #[cfg(not(target_os = "horizon"))]
            if !state.slabs.is_empty() {
                if can_reclaim_slabs {
                    state.reclaim_slabs();
                } else if state.slabs.len() >= self.params.max_slabs {
                    state.pending_gc = true;
                }
            }
            #[cfg(target_os = "horizon")]
            if can_reclaim_slabs {
                state.reclaim_slabs();
            }
        }
        removed
    }

    /// Reclaims slabs if `pending_gc` was set while inside `enter()`.
    ///
    /// MUST only be called when `LoadedModule::enter_depth == 0`.
    pub(crate) fn gc_if_pending(&self) -> bool {
        let state = unsafe { &mut *self.state.get() };
        if !state.pending_gc {
            return false;
        }
        state.reclaim_slabs();
        true
    }

    pub(crate) fn discovered_entries(&self) -> Vec<u32> {
        let state = unsafe { &*self.state.get() };
        state.discovered_hints.clone()
    }

    pub(crate) fn stats(&self) -> LazyStats {
        let state = unsafe { &*self.state.get() };
        state.stats
    }
}

fn host_page_size() -> usize {
    #[cfg(all(unix, not(target_os = "horizon")))]
    {
        let ps = crate::runtime::exec_buf::unix_page_size();
        if ps > 0 && ps.is_power_of_two() {
            ps
        } else {
            4096
        }
    }
    #[cfg(not(all(unix, not(target_os = "horizon"))))]
    {
        4096
    }
}
