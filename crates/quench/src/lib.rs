//! **Quench** — fast, zero-C-compiler in-process Ahead-of-Time (AOT)
//! binary-to-binary micro-compiler for console static recompilation.
//!
//! Stage 2 flat basic-block micro-IR is the default pipeline (`CompilePipeline::Ir`),
//! with optimizer, hot-register cache, and shared `x86_64` / `aarch64` backends.
//! Stage 1 legacy direct ARMv6K + Thumb-1 + VFPv2 -> `x86_64` / `aarch64` emitters
//! remain selectable via `CompilePipeline::LegacyDirect`. Both share recursive-descent
//! CFG discovery, position-independent `QUENCH01` caching, cross-platform W->RX
//! executable memory management, lazy fallback, and native Rust override hooks.

pub mod arch;
pub mod backend;
pub mod binary;
pub mod ir;
pub mod runtime;

pub use arch::arm32::abi::{
    default_interpret, default_lookup, Arm32Code, Arm32Context, Arm32Host, EXIT_BUDGET,
    EXIT_NONE, EXIT_SVC, EXIT_UNDEF, EXIT_UNWIND, RECOMP_DEPTH_LIMIT,
};
pub use arch::arm32::{compile_layout, compile_program};
pub use arch::GuestArch;
pub use backend::HostArch;
pub use binary::{
    BinaryImage, BinaryLayout, CodeHash, FuncOrigin, OriginData, Piece, Program, Run, SeedSource,
    Segment, SegmentDesc, NO_ORIGIN,
};
#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
pub use runtime::FastmemArena;
pub use runtime::{
    call_original, CacheHeader, CodeReader, CompileOptions, CompilePipeline, CompiledImage,
    ExecBuffer, ExecContext, ICacheSlot, JitSlab, LazyConfig, LazyStats, LoadedModule, MemoryMode, OverrideFn, PluginState,
    CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM_MASKED, CACHE_FLAG_KNOWN_MASK, CACHE_FLAG_NO_BUDGET,
    CACHE_FLAG_NO_STALE, CACHE_FLAG_NO_VERIFY_RET, CACHE_MAGIC, DEFAULT_MAX_INSNS_PER_FN,
    DEFAULT_MAX_SLABS, DEFAULT_MAX_SPAN_BYTES, DEFAULT_SLAB_BYTES, FORMAT_VERSION, ICACHE_SLOTS,
    MAX_OVERRIDES, MAX_SLAB_BYTES,
};
