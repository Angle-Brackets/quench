# Quench

**Fast, zero-C-compiler Ahead-of-Time (AOT) binary-to-binary micro-compiler for console static recompilation.**

*By Soupa*

Quench compiles guest console binaries directly to native `x86_64` and `aarch64` machine code in-process — no external GCC, Clang, or LLVM toolchain, no multi-minute C codegen step, and clean Rust runtime hooks for overlays and native function overrides.

## Goals & Trade-offs

| Property | Quench | Static Recomp-to-C (`3dsrecomp` style) |
|----------|--------|----------------------------------------|
| First-launch compile | **< 1 s** (in-process direct emit) | Minutes via GCC/Clang/LLVM |
| External toolchain | **None** (zero C compiler required) | Requires GCC/Clang/MSVC |
| Executable caching | Position-independent `QUENCH01` image + streaming W→RX load | Standard OS binary/library |
| Dynamic overlays & mods | Piece-hashed origin tables (`LoadedModule::check`) | Static build-time linkage |
| Native Rust overrides | Per-module hook table + `call_original` | Manual C/Rust symbol hooks |
| Peak steady-state speed | Fast direct lowering + inline page-table & VFP caches *(Stage 2 adds IR & hot-reg cache)* | Highest (full compiler optimizer) |

## Workspace Crates

- **`crates/quench`** — Core compiler library: console-agnostic binary layout and origin hashing (`binary`), guest frontends (`arch::arm32` for ARMv6K + Thumb-1 + VFPv2), zero-dependency machine-code encoders (`backend::x64`, `backend::a64`), cross-platform W→RX executable buffer, `QUENCH01` cache serializer/deserializer, inline indirect-branch cache, and override runtime (`runtime`).
- Zero external C/LLVM/GCC toolchain and **zero git dependencies** in the workspace: `crates/quench` depends only on `log`, `rayon`, and `libc` (on non-Horizon Unix), with `iced-x86` as an `x86_64`-only dev-dependency.
- **`crates/quench-cli`** — Standalone `quench` binary (uses `libc` on Unix) for compiling raw guest blobs (`compile`), inspecting `QUENCH01` headers (`inspect`), and running synthetic throughput + native GCC/Clang comparison benchmarks (`bench`).

## Rust Quickstart

```rust
use std::fs::File;
use quench::{
    call_original, compile_layout, Arm32Context, BinaryLayout, CompileOptions,
    ExecContext, LoadedModule, SegmentDesc,
};

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn my_override(ec: *mut ExecContext, orig_body: *const u8) {
    // Optionally inspect/modify (*ec).ctx, then delegate to the original guest function.
    let _ok = unsafe { call_original(ec, orig_body, 0x0010_0000, false) };
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn my_override(ec: *mut ExecContext, orig_body: *const u8) {
    let _ok = unsafe { call_original(ec, orig_body, 0x0010_0000, false) };
}

fn compile_cache_and_run(raw: &[u8], ctx: &mut Arm32Context) -> Result<(), String> {
    let layout = BinaryLayout {
        entry: 0x0010_0000,
        text: SegmentDesc { base: 0x0010_0000, file_offset: 0, size: raw.len() },
        rodata: None,
        data: None,
    };
    let override_addrs = [0x0010_0000];

    let image = compile_layout(
        0x0001_0000_0000_0001,
        &layout,
        raw,
        &override_addrs,
        &[],
        CompileOptions::default(),
        |_done, _total| {},
    );

    // Cache position-independent machine code to disk (QUENCH01 format).
    let mut out = File::create("game.qnc").map_err(|e| e.to_string())?;
    image.write_to(&mut out).map_err(|e| e.to_string())?;

    // Map into executable W->RX memory and attach native Rust overrides.
    let module = image
        .into_loaded_exec()?
        .with_overrides(&[(0x0010_0000, my_override)]);
    // Later launches can skip compilation:
    // let module = LoadedModule::read_exec(File::open("game.qnc").map_err(|e| e.to_string())?)?;

    if let Some(entry_rx) = module.lookup(0x0010_0000) {
        unsafe { module.enter(ctx, entry_rx) };
    }
    Ok(())
}
```

## CLI Usage

```bash
# Synthetic ARM32 + Thumb-1 + VFPv2 discovery & compile throughput benchmark
cargo run --release -p quench-cli -- bench --size-mb 4 --target both

# Compare compile speed and kernel execution speed against GCC/Clang
cargo run --release -p quench-cli -- bench --size-mb 4 --target both --compare-cc --cc-funcs 500

# Benchmark lazy on-demand per-function compile latency & warm steady-state execution
cargo run --release -p quench-cli -- bench --lazy

# Compile a raw guest binary to a QUENCH01 cache file
cargo run --release -p quench-cli -- compile code.bin -o code.qnc --base 0x00100000 --entry 0x00100000 --target native

# Opt-in Turbo / Fastmem compilation (4 GiB arena or masked window)
cargo run --release -p quench-cli -- compile code.bin -o code_turbo.qnc --base 0x00100000 --fastmem --no-budget --no-verify-ret

# Inspect cache header metadata and flags
cargo run --release -p quench-cli -- inspect code.qnc
```

### Memory Modes & Turbo Options

- **`CompileOptions::default()`** — 100% bit-exact ARMv6K + Thumb-1 + VFPv2 semantics with `MemoryMode::PageTable`, `emit_vfp_vectors: true`, `emit_budget_checks: true`, and `verify_return_pc: true`.
- **`MemoryMode::Fastmem { mask: None }`** — Maps guest addresses directly onto a contiguous 4 GiB (+ 64 KiB guard tail) `FastmemArena` reservation, collapsing every software page-table lookup into a single native indexed load/store.
- **`MemoryMode::Fastmem { mask: Some(m) }`** — Wraps addresses into a power-of-two arena window (`addr & m`). Unaligned multi-byte scalar accesses require at least 4 trailing mapped/guard bytes past `m + 1`.
- **`CompileOptions::turbo_fastmem(mask)`** — Convenience preset enabling `Fastmem`, disabling `emit_vfp_vectors`, `emit_budget_checks`, and `verify_return_pc` (assumes AAPCS callers: return CPSR flags are unspecified and `r[15]`/`thumb` are not updated on normal return; cross-mode `BLX` still restores `ctx.thumb`).

### Lazy On-Demand Compilation Fallback

- **Enabled by default (zero upfront cost)** — Every `LoadedModule` enables lazy on-demand compilation automatically, reserving `0` bytes of dynamic `JitSlab` memory until the first compilable miss. Missed indirect targets, overlays, and unseeded entries compile directly into native code — removing any requirement for a host-supplied interpreter.
- **BYOI opt-out** — Hosts that supply their own interpreter ("bring your own interpreter") can disable lazy compilation with `.without_lazy_fallback()` or toggle it dynamically with `.set_lazy_enabled(false)`.
- **Minimal host wiring** — Built-in `EXIT_UNDEF = 4`, `default_interpret`, `default_lookup`, `Arm32Host::minimal(...)` (caller slow-path memory callbacks only), and `Arm32Host::fastmem_only()` (traps slow-path accesses with `EXIT_UNDEF`) eliminate boilerplate callback stubs.
- **Pure-lazy zero-AOT mode** — `LoadedModule::empty_lazy(options, config)` boots with only the ~2–4 KiB runtime `enter` stub and compiles functions strictly on demand via `lookup_with_ctx` / `enter_pc`.
- **Dynamic overlays & live AOT patching** — `invalidate_code_range(start, end)` drops overlapping lazy entries, marks overlapping AOT functions stale, clears `icache`, and reclaims retired slabs (`&mut self`); `invalidate_code_range_live(start, end)` is safe inside an `OverrideFn` during `enter()` and defers slab unmapping until `enter()` returns.
- **Fault-free code readers** — `CodeReader::{PageTable, StaticSlice, Custom}` supply guest instruction bytes without invoking I/O fault handlers. `PageTable` reads `ctx.read_pages` directly (no-op on `Fastmem` modules); for `Fastmem` arenas, pass `StaticSlice` or `Custom` backed by `FastmemArena::read_mapped_prefix`.
- **`.hints` discovery** — Call `loaded.lazy_discovered_entries()` to export deduplicated `guest_pc | thumb` keys compiled lazily at runtime for seeding future AOT builds.
- **`QUENCH01` v1 compatibility** — `FORMAT_VERSION = 1` is unchanged; `fastmem_mask` is propagated in-memory. When configuring lazy fallback on a masked-fastmem v1 cache loaded from disk, pass `LazyConfig::fastmem_mask`.

## Benchmarks

Measured on **AMD Ryzen 5 5600X** (6-core / 12-thread `x86_64` Linux), `rustc 1.95.0`, `gcc 13.3.0`:

### Synthetic ARMv6K + Thumb-1 + VFPv2 Corpus Throughput

| Input Size | Functions | Entries | Target | Discovery (ms) | Total Compile (ms) | Guest (MB/s) | Host (MB/s) | Output (MiB) | Ratio |
|-----------:|----------:|--------:|--------|---------------:|-------------------:|-------------:|------------:|-------------:|------:|
| 4.00 MiB | 95,346 | 190,669 | `x86_64` | 39.86 | 186.71 | 22.46 | 272.87 | 48.59 | 12.15x |
| 4.00 MiB | 95,346 | 190,669 | `aarch64` | 39.86 | 150.79 | 27.82 | 290.12 | 41.72 | 10.43x |
| 8.00 MiB | 190,672 | 381,321 | `x86_64` | 81.25 | 411.11 | 20.40 | 247.85 | 97.17 | 12.15x |
| 8.00 MiB | 190,672 | 381,321 | `aarch64` | 81.25 | 378.21 | 22.18 | 232.11 | 83.72 | 10.47x |

### Compile Time (500 ARM32 / Recomp-to-C Functions)

| Compiler | Time (ms) | Funcs/sec | Output (KiB) | vs `gcc -O0` | vs `gcc -O2` |
|----------|----------:|----------:|-------------:|-------------:|-------------:|
| `quench` (`x86_64`) | 1.47 | 339,983 | 349.2 | 224.9x | 1,167.7x |
| `quench` (`aarch64`) | 0.86 | 579,009 | 265.4 | 383.0x | 1,988.7x |
| `gcc -O0` | 330.74 | 1,512 | 183.3 | 1.0x | 5.19x |
| `gcc -O2` | 1,717.31 | 291 | 191.1 | 0.19x | 1.0x |

*Note: Quench compiles in-memory directly to machine code; `gcc` timings include driver, assembler, linker, and `-shared` disk I/O.*

### Execution Speed (Native `x86_64`, Median of 7 Runs After 1 Warmup)

| Kernel | Native `gcc -O2` | Native `gcc -O3` | Recomp-to-C `-O2` | Quench (Default) | Quench (Turbo) | Checksum |
|--------|-----------------:|-----------------:|------------------:|-----------------:|---------------:|----------|
| ALU mix (100k) | 0.172 ms (100%) | 0.216 ms (80%) | 0.172 ms (100%) | **0.172 ms (100%)** | **0.172 ms (100%)** | `0x928596D1` |
| Recursive `fib(28)` | 0.671 ms (100%) | 0.671 ms (100%) | 6.357 ms (11%) | **2.916 ms (23%)** | **1.535 ms (44%)** | `0x0004D973` |
| Mem stride sum (64K x200) | 0.708 ms (100%) | 0.177 ms (399%) | 1.592 ms (44%) | **1.454 ms (49%)** | **0.758 ms (93%)** | `0x61090000` |
| VFPv2 4x4 matvec (25k) | 0.076 ms (100%) | 0.076 ms (100%) | 0.114 ms (67%) | **0.070 ms (109%)** | **0.071 ms (107%)** | `0x81000536` |

*Note: Percentages report throughput relative to Native `gcc -O2` (100% = parity; higher is faster). `Quench (Default)` runs with `PageTable`, `emit_vfp_vectors=true`, `emit_budget_checks=true`, and `verify_return_pc=true`. `Quench (Turbo)` enables `CompileOptions::turbo_fastmem(None)`. `gcc -O2` tail-recursion-eliminates half the calls in `fib(28)` (514K calls vs Quench's 1.03M guest calls — Quench Turbo is ~1.14x `gcc -O2` per call and 4.1x faster than Recomp-to-C `-O2`). Recomp-to-C omits per-block budget checks. All matvec loops use a 1x iteration body.*

### Lazy On-Demand Compile Latency (`quench bench --lazy`, Native `x86_64`)

200 distinct ARM32 + Thumb-1 + VFPv2 functions (8,808 guest bytes), `LoadedModule::empty_lazy` + `CodeReader::StaticSlice` + `Arm32Host::minimal` (zero interpreter), 0 rejected misses, 0 retired slabs:

| Min (µs) | p50 (µs) | p95 (µs) | p99 (µs) | Max (µs) | Compiled | Emitted (KiB) | Slabs |
|---------:|---------:|---------:|---------:|---------:|---------:|--------------:|------:|
| 7.38 | 8.38 | 11.85 | 18.02 | 46.41 | 200 | 102.8 | 1 |

### Warm Steady-State Execution: AOT vs Pure-Lazy (Median of 7 Runs After 1 Warmup)

| Kernel | AOT (Default) | Lazy (Default) | AOT (Turbo) | Lazy (Turbo) | Checksum |
|--------|--------------:|---------------:|------------:|-------------:|----------|
| ALU mix (100k) | 0.172 ms | 0.172 ms (100%) | 0.172 ms | 0.172 ms (100%) | `0x928596D1` |
| Recursive `fib(28)` | 2.915 ms | 2.694 ms (108%) | 1.538 ms | 1.453 ms (106%) | `0x0004D973` |
| Mem stride sum (64K x200) | 1.449 ms | 1.449 ms (100%) | 0.714 ms | 0.838 ms (85%) | `0x61090000` |
| VFPv2 4x4 matvec (25k) | 0.070 ms | 0.070 ms (100%) | 0.071 ms | 0.071 ms (100%) | `0x81000536` |

*Note: Percentages show Lazy throughput relative to matching AOT mode (100% = parity). Pure-lazy modules compile with `LazyConfig::default()` (`fold_literals=false`, `StaticSlice` reader); Turbo uses `CompileOptions::turbo_fastmem(None)` with `emit_vfp_vectors=false`.*

## Verification & CI

- **Unit & differential tests** — Direct ARMv6K / Thumb-1 / VFPv2 instruction semantics and edge cases (flags, carry/overflow, NaN propagation, rounding modes, page-table boundaries, cache corruption rejection).
- **`iced-x86` disassembly auditing** — Dev-only validation on `x86_64` decoding emitted machine code to verify instruction boundaries, encodings, and ABI invariants.
- **Two-tier fuzzing** — Targeted instruction/CFG fuzzing plus hardened `QUENCH01` cache deserialization fuzzing.
- **Cross-platform GitHub Actions CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):
  - `ubuntu-latest` (`x86_64`): workspace tests, `clippy -D warnings`, release `bench --target both --compare-cc`
  - `macos-latest` (`aarch64` Apple Silicon): `MAP_JIT`, `pthread_jit_write_protect_np`, `sys_icache_invalidate`
  - `ubuntu-24.04-arm` (`aarch64` Linux): `dc cvau` / `ic ivau` cache maintenance + `mprotect(RX)`
  - `windows-latest` (`x86_64`): `VirtualAlloc` / `VirtualProtect`, `FlushInstructionCache`, `extern "sysv64"` ABI
  - Scheduled / manual `nightly-bench-fuzz`: extended release tests and 8 MiB `--compare-cc` sweep

## Staged Roadmap

- **Stage 1 (Done):** Direct ARMv6K + Thumb-1 + VFPv2 → `x86_64` / `aarch64` compilation, recursive-descent CFG discovery, `QUENCH01` caching, cross-platform W→RX runtime, native override hooks, `quench-cli`.
- **Stage 2:** Flat micro-IR + hot-register caching for tighter codegen and faster steady-state loops while preserving sub-second compile times.
- **Stage 3:** MIPS I/III frontend (PS1 / N64 class targets).
- **Stage 4:** PowerPC 32-bit Gekko frontend (GameCube class targets).

## Credits & License

Extracted from `zakuro-aot` in `UprisingRecompiled` and generalized into a standalone console-agnostic recompilation compiler.

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Soupa.
