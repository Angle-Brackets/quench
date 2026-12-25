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
| Peak steady-state speed | Fast direct lowering + optional flat micro-IR (`HotRegCache`, `page_group` coalescing, `LoadFusedAlu`) | Highest (full compiler optimizer) |

## Workspace Crates

- **`crates/quench`** — Core compiler library: console-agnostic binary layout and origin hashing (`binary`), guest-ISA-agnostic flat basic-block micro-IR supporting up to 64 guest GPRs (`ir::{mod, opt, regalloc}`), guest frontends (`arch::arm32` for ARMv6K + Thumb-1 + VFPv2 discovery, direct emitters, and `arch::arm32::lift` → Micro-IR lifter), zero-dependency machine-code encoders (`backend::x64`, `backend::a64`), shared IR backends (`backend::ir_x64`, `backend::ir_a64`), cross-platform W→RX executable buffer, `QUENCH01` cache serializer/deserializer, inline indirect-branch cache, and override runtime (`runtime`).
- Zero external C/LLVM/GCC toolchain and **zero git dependencies** in the workspace: `crates/quench` depends only on `log`, `rayon`, and `libc` (on non-Horizon Unix), with `iced-x86` as an `x86_64`-only dev-dependency.
- **`crates/quench-cli`** — Standalone `quench` binary (uses `libc` on Unix) for compiling raw guest blobs (`compile`), inspecting `QUENCH01` headers (`inspect`), and running synthetic throughput + native GCC/Clang Direct vs IR comparison benchmarks (`bench`).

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

# Compare compile speed and kernel execution speed against GCC/Clang (Direct vs IR)
cargo run --release -p quench-cli -- bench --size-mb 4 --target both --compare-cc --cc-funcs 500 --pipeline both

# Benchmark lazy on-demand per-function compile latency & warm steady-state execution
cargo run --release -p quench-cli -- bench --lazy --pipeline both

# Compile a raw guest binary to a QUENCH01 cache file (add --ir or --pipeline ir for Stage 2 IR)
cargo run --release -p quench-cli -- compile code.bin -o code.qnc --base 0x00100000 --entry 0x00100000 --target native
cargo run --release -p quench-cli -- compile code.bin -o code_ir.qnc --base 0x00100000 --entry 0x00100000 --target native --ir

# Opt-in Turbo / Fastmem compilation (4 GiB arena or masked window)
cargo run --release -p quench-cli -- compile code.bin -o code_turbo.qnc --base 0x00100000 --fastmem --no-budget --no-verify-ret

# Inspect cache header metadata and flags
cargo run --release -p quench-cli -- inspect code.qnc
```

### Memory Modes & Turbo Options

- **`CompilePipeline::{Direct, Ir}`** — Selectable compilation pipeline on `CompileOptions::with_pipeline(...)` and `LazyConfig::with_pipeline(...)` (defaults to `Direct` for backwards compatibility). Use `CompileOptions::ir_default()` or `CompileOptions::ir_turbo_fastmem(mask)` to run ARM32 → Micro-IR (`arch::arm32::lift`) → linear optimizer (`ir::opt`: copy/const folding, `ReadGuestGpr` CSE + forwarding, `LoadFusedAlu` on unmasked `Fastmem`, dead-flag & dead-write elimination, `PageTable` single-direction `page_group` coalescing) → `HotRegCache` + loop-locked promotion (`ir::regalloc`) → shared `backend::{ir_x64, ir_a64}` backends. Both pipelines share the exact `ExecContext` ABI (`ir_spill: [u64; 8]` appended at offset `832`, offsets `0..832` unchanged), `RuntimeStubs`, `ICacheSlot`, `OverrideFn`/`call_original`, `JitSlab` lazy fallback, and `QUENCH01` `FORMAT_VERSION = 1` cache format.
- **`CompileOptions::default()`** — 100% bit-exact ARMv6K + Thumb-1 + VFPv2 semantics with `MemoryMode::PageTable`, `emit_vfp_vectors: true`, `emit_budget_checks: true`, `verify_return_pc: true`, and `emit_stale_checks: true`.
- **`MemoryMode::Fastmem { mask: None }`** — Maps guest addresses directly onto a contiguous 4 GiB (+ 64 KiB guard tail) `FastmemArena` reservation, collapsing every software page-table lookup into a single native indexed load/store.
- **`MemoryMode::Fastmem { mask: Some(m) }`** — Wraps addresses into a power-of-two arena window (`addr & m`). Unaligned multi-byte scalar accesses require at least 4 trailing mapped/guard bytes past `m + 1`.
- **`CompileOptions::turbo_fastmem(mask)`** — Convenience preset enabling `Fastmem` and disabling `emit_vfp_vectors`, `emit_budget_checks`, `verify_return_pc`, and `emit_stale_checks` (`CACHE_FLAG_NO_STALE`; CLI flag `--no-stale`). Assumes AAPCS callers: return CPSR flags are unspecified, `r[15]`/`thumb` are not updated on normal return (cross-mode `BLX` still restores `ctx.thumb`), and direct AOT-to-AOT calls omit entry stale checks. Calling `check()` or `invalidate_code_range()` on a `CACHE_FLAG_NO_STALE` module **fails loudly** (`try_check` / `try_invalidate_code_range` return `Err`, and `check` / `invalidate_code_range` panic) if any AOT function is modified or overlaps the invalidated range; disjoint lazy overlay invalidation remains supported.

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
| ALU mix (100k) | 0.172 ms (100%) | 0.172 ms (100%) | 0.172 ms (100%) | **0.174 ms (99%)** | **0.172 ms (100%)** | `0x928596D1` |
| Recursive `fib(28)` | 0.671 ms (100%) | 0.672 ms (100%) | 6.294 ms (11%) | **2.915 ms (23%)** | **1.465 ms (46%)** | `0x0004D973` |
| Mem stride sum (64K x200) | 0.708 ms (100%) | 0.177 ms (399%) | 1.582 ms (45%) | **1.450 ms (49%)** | **0.817 ms (87%)** | `0x61090000` |
| VFPv2 4x4 matvec (25k) | 0.076 ms (100%) | 0.076 ms (100%) | 0.114 ms (67%) | **0.071 ms (107%)** | **0.071 ms (108%)** | `0x81000536` |

*Note: Percentages report throughput relative to Native `gcc -O2` (100% = parity; higher is faster). `Quench (Default)` runs with `PageTable`, `emit_vfp_vectors=true`, `emit_budget_checks=true`, `verify_return_pc=true`, and `emit_stale_checks=true`. `Quench (Turbo)` enables `CompileOptions::turbo_fastmem(None)`. Recomp-to-C omits per-block budget checks. All matvec loops use a 1x iteration body.*

- **Vs Recomp-to-C `-O2`:** ALU is a tie (0.172 ms). On the other three kernels, `Quench (Turbo)` is **1.6×–4.3× faster** (`fib`: 4.3×, `mem_stride`: 1.9×, `matvec`: 1.6×); `Quench (Default)` is 2.2× (`fib`), 1.09× (`mem_stride`), and 1.6× (`matvec`).
- **Vs `gcc -O2` vs `-O3`:** Parity on `mem_stride` is against scalar `gcc -O2` (`0.708 ms`). Across 7 independent `bench --lazy` process runs, `AOT (Turbo)` `mem_stride` had median **0.829 ms** (range **0.715–0.852 ms**, **83%–99% of `gcc -O2`**) and `Lazy (Turbo)` had median **0.840 ms** (range **0.783–0.855 ms**, **83%–90% of `gcc -O2`**). `gcc -O3` auto-vectorizes integer summation to **0.177 ms** (4× faster than `-O2`).
- **`fib(28)`:** `Quench (Turbo)` takes **2.2× as long as `gcc -O2`** (1.465 ms vs 0.671 ms). `gcc -O2` tail-recursion-eliminates half the calls (514K vs Quench's 1.03M guest calls), so Quench Turbo is ~9% slower per call than `gcc -O2`.
- **Why `matvec` beats `gcc -O2`/`-O3`:** Both emit strict IEEE-754 scalar SSE2 (`mulss`/`addss`, no packed SIMD, no `-ffast-math`). Quench's loop-persistent `VfpCache` keeps all 4 outputs (`xmm3..xmm6`), vector inputs (`xmm7..xmm10`), and accumulators (`xmm11..xmm14`) in separate XMM registers while streaming matrix loads (hitting Zen 3's 12-cycle scalar dependency bound: `mulss` + 3× `addss`), whereas `gcc -O2`/`-O3` spills 12 matrix floats to `[rsp - 48..rsp - 4]` and reuses `xmm0..xmm7` across rows.
- **Platform note:** The tables immediately above are native `x86_64` only. Locally, the `aarch64` backend is cross-checked (`cargo check --target aarch64-unknown-linux-gnu`) and statically audited via `aarch64-linux-gnu-objdump` (`crates/quench/tests/audit_a64.rs`: alignment, branch bounds, zero invalid encodings, zero `x18`/`w18` usage). Native AArch64 runtime execution and benchmarks are verified on GitHub Actions CI (`macos-26-arm64` and `ubuntu-24.04-arm`) — see [Native AArch64 Benchmarks](#native-aarch64-benchmarks-github-actions-ci) below.

### Lazy On-Demand Compile Latency (`quench bench --lazy`, Native `x86_64`)

200 distinct ARM32 + Thumb-1 + VFPv2 functions (8,808 guest bytes), `LoadedModule::empty_lazy` + `CodeReader::StaticSlice` + `Arm32Host::minimal` (zero interpreter), 0 rejected misses, 0 retired slabs:

| Min (µs) | p50 (µs) | p95 (µs) | p99 (µs) | Max (µs) | Compiled | Emitted (KiB) | Slabs |
|---------:|---------:|---------:|---------:|---------:|---------:|--------------:|------:|
| 7.54 | 8.30 | 11.54 | 15.81 | 43.01 | 200 | 102.8 | 1 |

### Warm Steady-State Execution: AOT vs Pure-Lazy (Median of 7 Runs After 1 Warmup)

| Kernel | AOT (Default) | Lazy (Default) | AOT (Turbo) | Lazy (Turbo) | Checksum |
|--------|--------------:|---------------:|------------:|-------------:|----------|
| ALU mix (100k) | 0.172 ms | 0.172 ms (100%) | 0.172 ms | 0.172 ms (100%) | `0x928596D1` |
| Recursive `fib(28)` | 2.915 ms | 2.694 ms (108%) | 1.471 ms | 1.460 ms (101%) | `0x0004D973` |
| Mem stride sum (64K x200) | 1.450 ms | 1.449 ms (100%) | 0.714 ms | 0.827 ms (86%) | `0x61090000` |
| VFPv2 4x4 matvec (25k) | 0.070 ms | 0.071 ms (99%) | 0.071 ms | 0.071 ms (100%) | `0x81000536` |

*Note: Percentages show Lazy throughput relative to matching AOT mode (100% = parity). With `emit_stale_checks=false` in `CompileOptions::turbo_fastmem`, `AOT (Turbo)` dropped from `1.538 ms` to `1.471 ms` on `fib(28)` (~5% speedup, matching `Lazy (Turbo)` at `1.460 ms`); `Default` keeps entry `stale_check` enabled for safe AOT patching (~7.6% cost on `fib(28)`, `2.915 ms` vs `2.694 ms`). On `mem_stride`, `AOT (Turbo)` and `Lazy (Turbo)` emit the same 32-byte-aligned 5-instruction loop; across 7 independent runs `AOT (Turbo)` ranged `0.715–0.852 ms` (median `0.829 ms`) and `Lazy (Turbo)` ranged `0.783–0.855 ms` (median `0.840 ms`).*

### Stage 2 Direct vs IR Benchmarks (Native `x86_64`)

Measured on **AMD Ryzen 5 5600X** (`x86_64` Linux), `cargo run --release -p quench-cli -- bench --size-mb 4 --target both --compare-cc --pipeline both` and `bench --lazy --pipeline both`. All 6 checksums matched identically across Direct, IR, and C baselines (`0x928596D1`, `0x0004D973`, `0x61090000`, `0x81000536`, `0xA2E40CD5`, `0x41300000`).

#### 4.00 MiB Corpus Throughput (95,346 Functions, 190,669 Entries)

| Target | Pipeline | Discovery (ms) | Total Compile (ms) | Guest (MB/s) | Host (MB/s) | Output (MiB) | Ratio |
|--------|----------|---------------:|-------------------:|-------------:|------------:|-------------:|------:|
| `x86_64` | `direct` | 39.91 | 191.73 | 21.88 | 265.74 | 48.59 | 12.15x |
| `x86_64` | `ir` | 39.91 | 224.42 | 18.69 | 274.15 | 58.68 | 14.67x |
| `aarch64` | `direct` | 39.91 | 154.71 | 27.11 | 277.84 | 40.99 | 10.25x |
| `aarch64` | `ir` | 39.91 | 209.38 | 20.03 | 246.57 | 49.23 | 12.31x |

#### Compile Time (500 ARM32 / Recomp-to-C Functions)

| Compiler | Time (ms) | Funcs/sec | Output (KiB) | vs `gcc -O0` | vs `gcc -O2` |
|----------|----------:|----------:|-------------:|-------------:|-------------:|
| `quench` (`x86_64`, `direct`) | 1.56 | 320,261 | 349.2 | 213.3x | 1,108.1x |
| `quench` (`x86_64`, `ir`) | 3.79 | 132,004 | 411.6 | 87.9x | 456.7x |
| `quench` (`aarch64`, `direct`) | 0.87 | 575,583 | 249.8 | 383.3x | 1,991.5x |
| `quench` (`aarch64`, `ir`) | 3.17 | 157,786 | 314.3 | 105.1x | 545.9x |
| `gcc -O0` | 332.95 | 1,502 | 183.3 | 1.0x | 5.20x |
| `gcc -O2` | 1,729.98 | 289 | 191.1 | 0.19x | 1.0x |

#### Execution Speed (Native `x86_64`, Median of 7 Runs After 1 Warmup)

| Kernel | Native `gcc -O2` | Native `gcc -O3` | Recomp-to-C `-O2` | Direct (Default) | Direct (Turbo) | IR (Default) | IR (Turbo) | Checksum |
|--------|-----------------:|-----------------:|------------------:|-----------------:|---------------:|-------------:|-----------:|----------|
| ALU mix (100k) | 0.172 ms (100%) | 0.172 ms (100%) | 0.172 ms (100%) | 0.173 ms (100%) | 0.172 ms (100%) | 0.172 ms (100%) | 0.172 ms (100%) | `0x928596D1` |
| Recursive `fib(28)` | 0.671 ms (100%) | 0.672 ms (100%) | 7.013 ms (10%) | 2.885 ms (23%) | 1.465 ms (46%) | 3.128 ms (21%) | 1.548 ms (43%) | `0x0004D973` |
| Mem stride sum (64K x200) | 0.708 ms (100%) | 0.177 ms (399%) | 1.586 ms (45%) | 1.455 ms (49%) | 0.853 ms (83%) | 1.450 ms (49%) | 0.808 ms (88%) | `0x61090000` |
| VFPv2 4x4 matvec (25k) | 0.077 ms (100%) | 0.077 ms (100%) | 0.115 ms (67%) | 0.070 ms (110%) | 0.071 ms (108%) | 0.070 ms (110%) | 0.071 ms (108%) | `0x81000536` |

#### Stage 2 IR Targeted Kernels (Native `x86_64`, Median of 7 Runs After 1 Warmup)

| Kernel | Direct (Default) | Direct (Turbo) | IR (Default) | IR (Turbo) | IR vs Direct (Def) | IR vs Direct (Turbo) | Checksum |
|--------|-----------------:|---------------:|-------------:|-----------:|-------------------:|---------------------:|----------|
| `upper_reg_loop` (100k, `r5..r11`) | 0.280 ms (2.8 ns) | 0.280 ms (2.8 ns) | 0.280 ms (2.8 ns) | 0.280 ms (2.8 ns) | 1.00x | 1.00x | `0xA2E40CD5` |
| `struct_pagetable_burst` (64K x 8r/8w) | 0.649 ms (9.9 ns) | 0.401 ms (6.1 ns) | 0.617 ms (9.4 ns) | 0.420 ms (6.4 ns) | 1.05x | 0.95x | `0x41300000` |

#### Lazy First-Miss Compile Latency (200 Functions, 8,808 Guest Bytes, Native `x86_64`)

| Pipeline | Min (µs) | p50 (µs) | p95 (µs) | p99 (µs) | Max (µs) | Emitted (KiB) | Slabs |
|----------|---------:|---------:|---------:|---------:|---------:|--------------:|------:|
| `direct` | 7.47 | 8.49 | 12.25 | 17.81 | 57.67 | 102.8 | 1 |
| `ir` | 12.02 | 15.26 | 21.10 | 27.21 | 47.58 | 122.0 | 1 |

- **Honest Stage 2 takeaways (local `x86_64` only):**
  - 4 MiB IR compile stays well under 1 s on both targets (`224.42 ms` `x86_64`, `209.38 ms` `aarch64`), ~1.17× (`x86_64`) / ~1.35× (`aarch64`) the cost of `direct`, and **456.7×–545.9× faster** than `gcc -O2` on the 500-function compile benchmark.
  - On `struct_pagetable_burst` (`Default` `PageTable` mode), `page_group` coalescing makes IR **1.05× faster** than Direct (`0.617 ms` vs `0.649 ms`).
  - `ALU mix` (`0.172 ms`), `upper_reg_loop` (`0.280 ms`), `mem_stride` Default (`1.450` vs `1.455 ms`), `matvec` Default (**`0.070 ms`, 110% of `gcc -O2`** — matching Direct via hoisted `ArmVfpVectorGuard`, `vfp_ptr_reg`, 12-slot locking, and in-place FP lowering), and `matvec` Turbo (`0.071 ms`, 108% of `gcc -O2`) match Direct.
  - On `fib(28)`, interprocedural `callee_kills_flags`, delayed `STM` writeback, direct `WriteGuestGpr` stores, and 64-bit `LDM`/`STM` pair coalescing brought IR within **8.4% of Direct in Default** (`3.128` vs `2.885 ms`) and **5.7% in Turbo** (`1.548` vs `1.465 ms`, **4.5× faster** than recomp-to-C `-O2`).
  - On `mem_stride` Turbo, IR measured `0.808 ms` (88% of `gcc -O2`, vs Direct `0.853 ms` in the same run; both bounce within ~`0.71–0.85 ms` across runs).
  - On GitHub Actions CI `ubuntu-latest` (`x86_64`, run `51817323190`, `4405994`), IR matched or slightly edged Direct on `ALU mix` (`0.195 ms`), `matvec` (`0.077 ms`), `mem_stride` (`1.475`/`0.811 ms` vs `1.684`/`0.817 ms`), `upper_reg_loop` (`1.01×`/`1.01×`), and `struct_pagetable_burst` Turbo (`0.255` vs `0.265 ms`, `1.04×`), while trailing slightly on `fib(28)` (`2.274`/`1.461 ms` vs `2.182`/`1.395 ms`) and `struct_pagetable_burst` Default (`0.551` vs `0.459 ms`).

### Native AArch64 Benchmarks (GitHub Actions CI — Stage 2 Direct vs IR)

Verified in CI run `51817323190` (`4405994`; **4/4 jobs passing**: `macos-latest`, `ubuntu-24.04-arm`, `ubuntu-latest`, `windows-latest`). All 6 checksums matched identically across Direct, IR, and C baselines (`0x928596D1`, `0x0004D973`, `0x61090000`, `0x81000536`, `0xA2E40CD5`, `0x41300000`).

#### macOS Apple Silicon (`macos-latest`, `MAP_JIT`)

- **Compile throughput:** 2 MiB — `direct` **47.18 ms** (`44.45 MB/s` guest, `454.02 MB/s` host, `20.43 MiB`, `10.21x`), `ir` **78.63 ms** (`26.67 MB/s` guest, `328.16 MB/s` host, `24.61 MiB`, `12.30x`). 4 MiB — `direct` **106.27 ms** (`39.47 MB/s` guest, `404.49 MB/s` host, `40.99 MiB`, `10.25x`), `ir` **164.16 ms** (`25.55 MB/s` guest, `315.27 MB/s` host, `49.36 MiB`, `12.34x`).
- **200-fn `--compare-cc`:** `direct` **0.58 ms** (`346,320` funcs/s, `100.7 KiB`, `299.1x` `-O0`, `587.9x` `-O2`), `ir` **1.20 ms** (`166,027` funcs/s, `132.1 KiB`, `143.4x` `-O0`, `281.8x` `-O2`) vs `gcc -O0` `172.74 ms`, `gcc -O2` `339.50 ms`, `clang -O2` `299.11 ms`.

| Kernel | Native `gcc -O2` | Native `gcc -O3` | Recomp-to-C `-O2` | Direct (Default) | Direct (Turbo) | IR (Default) | IR (Turbo) |
|--------|-----------------:|-----------------:|------------------:|-----------------:|---------------:|-------------:|-----------:|
| ALU mix (100k) | 0.257 ms (100%) | 0.257 ms (100%) | 0.257 ms (100%) | **0.228 ms (112%)** | **0.228 ms (112%)** | 0.479 ms (54%) | 0.472 ms (54%) |
| Recursive `fib(28)` | 0.860 ms (100%) | 0.836 ms (103%) | 3.088 ms (28%) | **2.437 ms (35%)** | **0.957 ms (90%)** | 2.731 ms (31%) | 2.166 ms (40%) |
| Mem stride sum (64K x200) | 0.118 ms (100%)† | 0.118 ms (100%) | 1.895 ms (6%) | **2.686 ms (4%)** | **0.937 ms (13%)** | 4.292 ms (3%) | 4.495 ms (3%) |
| VFPv2 4x4 matvec (25k) | 0.128 ms (100%) | 0.126 ms (101%) | 0.126 ms (101%) | **0.119 ms (107%)** | **0.119 ms (107%)** | **0.124 ms (103%)** | **0.129 ms (99%)** |

| Targeted Kernel | Direct (Default) | Direct (Turbo) | IR (Default) | IR (Turbo) | IR vs Direct (Def) | IR vs Direct (Turbo) |
|-----------------|-----------------:|---------------:|-------------:|-----------:|-------------------:|---------------------:|
| `upper_reg_loop` (100k, `r5..r11`) | 0.371 ms | 0.371 ms | 0.952 ms | 0.907 ms | 0.39x | 0.41x |
| `struct_pagetable_burst` (64K x 8r/8w) | 0.384 ms | 0.115 ms | 0.649 ms | 0.515 ms | 0.59x | 0.22x |

- **Lazy 200-fn latency (`bench --lazy --pipeline both`):**
  - `direct`: **2.33 µs** min / **3.33 µs** p50 / **7.04 µs** p95 / **9.67 µs** p99 / `219.50 µs` max (`82.9 KiB`, 1 slab, 0 rejected). Warm Lazy vs AOT: `100%`/`100%` ALU, `108%`/`99%` `fib(28)`, `100%`/`101%` `mem_stride`, `100%`/`100%` `matvec`.
  - `ir`: **4.71 µs** min / **6.67 µs** p50 / **11.29 µs** p95 / **22.62 µs** p99 / `132.58 µs` max (`102.0 KiB`, 1 slab, 0 rejected). Warm Lazy vs AOT: `100%`/`100%` ALU, `114%`/`100%` `fib(28)`, `100%`/`100%` `mem_stride`, `100%`/`100%` `matvec`.

*†`gcc -O2` auto-vectorized integer summation on `macos-latest` (`0.118 ms` vs `-O3` `0.118 ms`).*

#### Linux aarch64 (`ubuntu-24.04-arm`, `mprotect(RX)` + `dc cvau`/`ic ivau`)

- **Compile throughput:** 2 MiB — `direct` **113.86 ms** (`18.42 MB/s` guest, `188.11 MB/s` host, `20.43 MiB`, `10.21x`), `ir` **191.61 ms** (`10.95 MB/s` guest, `134.66 MB/s` host, `24.61 MiB`, `12.30x`). 4 MiB — `direct` **242.88 ms** (`17.27 MB/s` guest, `176.98 MB/s` host, `40.99 MiB`, `10.25x`), `ir` **396.06 ms** (`10.59 MB/s` guest, `130.67 MB/s` host, `49.36 MiB`, `12.34x`).
- **200-fn `--compare-cc`:** `direct` **0.48 ms** (`413,212` funcs/s, `100.7 KiB`, `3,107.1x` `-O0`, `2,640.3x` `-O2`), `ir` **1.49 ms** (`134,166` funcs/s, `132.1 KiB`, `1,008.9x` `-O0`, `857.3x` `-O2`) vs `gcc -O0` `1,503.90 ms`, `gcc -O2` `1,277.94 ms`, `clang -O2` `2,570.79 ms`.

| Kernel | Native `gcc -O2` | Native `gcc -O3` | Recomp-to-C `-O2` | Direct (Default) | Direct (Turbo) | IR (Default) | IR (Turbo) |
|--------|-----------------:|-----------------:|------------------:|-----------------:|---------------:|-------------:|-----------:|
| ALU mix (100k) | 0.147 ms (100%) | 0.149 ms (98%) | 0.172 ms (86%) | **0.147 ms (100%)** | **0.147 ms (100%)** | 0.599 ms (25%) | 0.597 ms (25%) |
| Recursive `fib(28)` | 0.699 ms (100%) | 0.795 ms (88%) | 6.951 ms (10%) | **2.752 ms (25%)** | **1.341 ms (52%)** | 3.541 ms (20%) | 2.949 ms (24%) |
| Mem stride sum (64K x200) | 1.175 ms (100%)‡ | 0.482 ms (244%) | 2.761 ms (43%) | **2.900 ms (41%)** | **1.207 ms (97%)** | 5.900 ms (20%) | 5.843 ms (20%) |
| VFPv2 4x4 matvec (25k) | 0.125 ms (100%) | 0.125 ms (100%) | 0.177 ms (71%) | **0.152 ms (82%)** | **0.156 ms (80%)** | **0.152 ms (82%)** | **0.147 ms (85%)** |

| Targeted Kernel | Direct (Default) | Direct (Turbo) | IR (Default) | IR (Turbo) | IR vs Direct (Def) | IR vs Direct (Turbo) |
|-----------------|-----------------:|---------------:|-------------:|-----------:|-------------------:|---------------------:|
| `upper_reg_loop` (100k, `r5..r11`) | 0.235 ms | 0.235 ms | 1.124 ms | 1.124 ms | 0.21x | 0.21x |
| `struct_pagetable_burst` (64K x 8r/8w) | 0.581 ms | 0.193 ms | 1.145 ms | 0.571 ms | 0.51x | 0.34x |

- **Lazy 200-fn latency (`bench --lazy --pipeline both`):**
  - `direct`: **7.96 µs** min / **10.50 µs** p50 / **13.58 µs** p95 / **21.03 µs** p99 / `48.11 µs` max (`82.9 KiB`, 1 slab, 0 rejected). Warm Lazy vs AOT: `100%`/`100%` ALU, `105%`/`100%` `fib(28)`, `100%`/`100%` `mem_stride`, `100%`/`100%` `matvec`.
  - `ir`: **11.61 µs** min / **15.38 µs** p50 / **21.82 µs** p95 / **31.26 µs** p99 / `67.24 µs` max (`102.0 KiB`, 1 slab, 0 rejected). Warm Lazy vs AOT: `101%`/`100%` ALU, `102%`/`100%` `fib(28)`, `100%`/`100%` `mem_stride`, `100%`/`98%` `matvec`.

*‡On `ubuntu-24.04-arm`, `gcc -O2` remained scalar (`1.175 ms`), while `gcc -O3` auto-vectorized to `0.482 ms`.*

- **Honest Stage 2 `ir_a64` status:** All native AArch64 correctness tests, lazy fallback tests, and checksums pass across both Apple Silicon and Linux ARM64, and `matvec` already matches or slightly beats `direct`. However, `ir_a64` has **not** yet received the backend peephole/fusion pass that brought `ir_x64` to parity — it currently trails `direct` by **2×–4.8×** on integer loops (`ALU mix`, `upper_reg_loop`, `mem_stride`, `struct_pagetable_burst`) and **1.6×–2.2×** on `fib(28)` Turbo. The Stage 1 `direct` emitters (`emit_x64` / `emit_a64`) remain intact until `ir_a64` reaches parity.

*Note: All CI timings reflect shared GitHub-hosted VMs and can vary run-to-run.*

## Verification & CI

- **Unit & differential tests** — Direct ARMv6K / Thumb-1 / VFPv2 instruction semantics and edge cases (flags, carry/overflow, NaN propagation, rounding modes, page-table boundaries, cache corruption rejection), plus Stage 2 `Direct == Ir` differential tests (`crates/quench/tests/ir_stage2.rs`: 220-program seeded fuzzer in Default + Turbo, pure-lazy IR, synthetic 32-GPR IR execution).
- **`iced-x86` & `aarch64-linux-gnu-objdump` auditing** — Dev-only validation decoding emitted `direct` and `ir` machine code (`tests/audit_x64.rs`, `tests/audit_a64.rs`) to verify instruction boundaries, encodings, zero `x18`/`w18`, and ABI invariants.
- **Two-tier fuzzing** — Targeted instruction/CFG fuzzing plus hardened `QUENCH01` cache deserialization fuzzing.
- **Cross-platform GitHub Actions CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):
  - `ubuntu-latest` (`x86_64`): workspace tests, `clippy -D warnings`, release `bench --target both --compare-cc`
  - `macos-latest` (`aarch64` Apple Silicon): `MAP_JIT`, `pthread_jit_write_protect_np`, `sys_icache_invalidate`
  - `ubuntu-24.04-arm` (`aarch64` Linux): `dc cvau` / `ic ivau` cache maintenance + `mprotect(RX)`
  - `windows-latest` (`x86_64`): `VirtualAlloc` / `VirtualProtect`, `FlushInstructionCache`, `extern "sysv64"` ABI
  - Scheduled / manual `nightly-bench-fuzz`: extended release tests and 8 MiB `--compare-cc` sweep

## Staged Roadmap

- **Stage 1 (Done):** Direct ARMv6K + Thumb-1 + VFPv2 → `x86_64` / `aarch64` compilation, recursive-descent CFG discovery, `QUENCH01` caching, cross-platform W→RX runtime, native override hooks, `quench-cli`.
- **Stage 2 (Done):** Guest-ISA-agnostic 64-GPR flat basic-block micro-IR (`ir::{mod, opt, regalloc}`), ARMv6K + Thumb-1 + VFPv2 lifter (`arch::arm32::lift`), dual shared IR backends (`backend::{ir_x64, ir_a64}`), `HotRegCache` + loop-locked promotion, `page_group` coalescing, `LoadFusedAlu`, `CompilePipeline::{Direct, Ir}` (lazy + CLI `--pipeline`/`--ir`), differential oracle + 220-program fuzzer.
- **Stage 3:** MIPS I/III frontend (PS1 / N64 class targets).
- **Stage 4:** PowerPC 32-bit Gekko frontend (GameCube class targets).

## Credits & License

Extracted from `zakuro-aot` in `UprisingRecompiled` and generalized into a standalone console-agnostic recompilation compiler.

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Soupa.
