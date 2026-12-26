# Quench

**A fast, embeddable Rust binary recompiler — compile console binaries straight to native `x86_64` and `aarch64` machine code in-process, in seconds, with zero C compiler, LLVM, or GCC dependency.**

Static recompilation projects typically ship a generated C codebase that users wait minutes to compile with GCC/Clang, or rely on a full-system emulator's JIT. Quench takes a different approach: link it into your Rust recomp runtime, point it at a user-supplied binary at first launch, cache the native output to disk, and run it immediately with built-in Rust override hooks and automatic on-demand compilation for missed targets and overlays.

## Why Quench?

- **Compile user-supplied binaries in seconds — zero C toolchain:** Pure Rust crate (`log`, `rayon`, zero C/C++/LLVM/GCC or git deps). Users drop in their own binary and first launch compiles in-process, then caches a position-independent `.qnc` image so later launches start in milliseconds.
- **No fallback interpreter required:** Built-in lazy on-demand compilation catches missed indirect jumps, jump tables, and dynamic overlays on first hit (~10–16 µs p50 on small synthetic functions; ~81 µs average on larger real-world game functions), while still letting you opt out (`.without_lazy_fallback()`) if you have your own interpreter.
- **Native Rust hooks & live overlays out of the box:** Intercept any guest function in Rust (`OverrideFn`), call back into the original guest code (`call_original`), and patch or hot-swap overlays at runtime (`invalidate_code_range`) without recompiling the whole binary.
- **Fast codegen without LLVM's weight:** Compiles ~450×–550× faster than `gcc -O2`; in **Turbo (`Fastmem`) mode**, it runs **1.6×–4.5× faster than Recomp-to-C `-O2`** on call- and memory-heavy kernels and approaches scalar `gcc -O2` on hot loops. In **Default (`PageTable`) mode**, software page-table checks reduce the `mem_stride` advantage to `1.09×` Recomp-to-C `-O2` while ALU and FP stay near `gcc -O2`.
- **Cross-platform W→RX runtime ready to embed:** Emits `x86_64` and `aarch64` with built-in executable memory management for Linux, macOS (`MAP_JIT`), Windows (`VirtualAlloc`), Android, and Horizon/Nintendo Switch (untested on hardware), backed by a shared micro-IR designed for future MIPS and PowerPC frontends.

## Where Quench Fits in the Ecosystem

| Approach | First-Launch Compile | External Toolchain | Dynamic Code & Overlays | Native Function Hooks | Peak Throughput |
|----------|---------------------|--------------------|------------------------|----------------------|-----------------|
| **Recomp-to-C** (e.g., N64Recomp, XenonRecomp) | Minutes (offline C codegen + C compile) | GCC / Clang / MSVC required | Hard (static link-time) | C/Rust symbol replacement | Highest (full compiler optimizer & auto-vectorization) |
| **Dynamic JIT / Emulator** (e.g., Dynarmic, QEMU TCG) | Instant startup (block-by-block at runtime) | Usually C/C++ build deps | Built-in | Usually indirect/intercept | High (runtime block caching, some compile hitches) |
| **General Compiler Backend** (LLVM, Cranelift) | Seconds to minutes | Heavy dep (LLVM) or DIY frontend | DIY | DIY | Very high |
| **Quench** (in-process AOT binary recompiler + lazy JIT fallback) | **Seconds** (in-memory native emit) | **None** (pure Rust: `log`, `rayon`) | Built-in (lazy fallback + live invalidation) | Built-in (`OverrideFn` + `call_original`) | Near `gcc -O2` scalar in Turbo/`Fastmem` mode; slower on memory-heavy loops in Default `PageTable` mode (see [Benchmarks](#benchmarks)) |

Unlike Recomp-to-C (which needs an external compiler and long offline builds), dynamic JITs (which bring C/C++ dependencies and runtime compilation hitches), or general compiler backends like LLVM/Cranelift (which leave guest discovery, memory lowering, and runtime hooks to you), Quench packs the full recompilation compiler and runtime into a **tiny pure-Rust library** — just `log` and `rayon` (`libc` on Unix), zero C/C++/LLVM/GCC, and zero git dependencies. It compiles guest binaries **in seconds** (~450×–550× faster than `gcc -O2`), handles missed indirect targets and overlays lazily in microseconds (with no fallback interpreter needed), caches position-independent native code to disk, and still hits near scalar `gcc -O2` hot-loop speed in Turbo/`Fastmem` mode while exposing clean native Rust override hooks.

## How a Static Recomp Uses Quench

A typical integration takes four steps:

1. **Describe the binary:** Fill in a console-agnostic `BinaryLayout` (entry point + `.text` / `.rodata` / `.data` segments).
2. **Compile or load cache:** Call `compile_layout(...)` on first launch (in seconds) and save the position-independent `QUENCH01` image (`.qnc`), or call `LoadedModule::read_exec(...)` on later launches to map it straight into W→RX executable memory.
3. **Attach memory & Rust hooks:** Choose `PageTable` (exact MMIO callbacks) or `FastmemArena` (direct flat addressing), and attach native Rust overrides (`OverrideFn`) for OS calls, library HLE, or game mods.
4. **Run:** Call `module.enter_pc(&mut ctx, entry)`. Missed indirect branches, dynamic overlays, and unseeded entries compile lazily on first execution with zero host interpreter required.

## Quickstart

```rust
use quench::{compile_layout, Arm32Context, BinaryLayout, CompileOptions, SegmentDesc};

fn run_binary(raw: &[u8], ctx: &mut Arm32Context) -> Result<(), String> {
    let layout = BinaryLayout {
        entry: 0x0010_0000,
        text: SegmentDesc { base: 0x0010_0000, file_offset: 0, size: raw.len() },
        rodata: None,
        data: None,
    };

    // Compile straight to native machine code (IR pipeline + safe PageTable mode).
    let image = compile_layout(1, &layout, raw, &[], &[], CompileOptions::default(), |_, _| {});
    // Optional disk cache: image.write_to(&mut file)?; / quench::LoadedModule::read_exec(file)?;

    // Map into W->RX memory and jump straight into the entry point.
    let module = image.into_loaded_exec()?;
    unsafe { module.enter_pc(ctx, layout.entry) };
    Ok(())
}
```

<details>
<summary>Optional: overriding a guest function in Rust</summary>

Pass the guest addresses you want to intercept to `compile_layout`, define a hook matching your host ABI, and attach it with `.with_overrides(...)`:

```rust
use quench::{call_original, ExecContext};

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn my_override(ec: *mut ExecContext, orig_body: *const u8) {
    // Inspect or modify (*ec).ctx, then optionally call the original guest function.
    let _ok = unsafe { call_original(ec, orig_body, 0x0010_0000, false) };
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn my_override(ec: *mut ExecContext, orig_body: *const u8) {
    let _ok = unsafe { call_original(ec, orig_body, 0x0010_0000, false) };
}

// compile_layout(1, &layout, raw, &[0x0010_0000], &[], CompileOptions::default(), |_, _| {})
//     .into_loaded_exec()?
//     .with_overrides(&[(0x0010_0000, my_override)]);
```

</details>

## Architecture

```mermaid
flowchart TD
    BIN["Guest Binary (BinaryLayout)"] --> DISC["CFG Discovery (recursive descent)"]
    DISC -->|"Default: Ir"| LIFT["Guest Lifter (arm32; planned mips / ppc)"]
    LIFT --> IR["Flat Basic-Block Micro-IR (up to 64 GPRs)"]
    IR --> OPT["Linear Optimizer (ir::opt)"]
    OPT --> REG["HotRegCache & Loop Promotion (ir::regalloc)"]
    REG --> BE["Shared Native Backends (ir_x64 / ir_a64)"]
    BE --> IMG["CompiledImage (position-independent)"]

    DISC -.->|"Optional: LegacyDirect"| LEG["Direct ARM32 Emitters (emit_x64 / emit_a64)"]
    LEG -.-> IMG

    IMG <--> CACHE["QUENCH01 .qnc Disk Cache"]
    IMG --> MOD["LoadedModule (W->RX ExecBuffer + ICache + RuntimeStubs)"]
    CACHE --> MOD

    MOD <--> OVR["Native Rust Overrides (OverrideFn + call_original)"]
    MOD -->|"Indirect miss / overlay"| LAZY["Lazy Fallback (CodeReader -> IR -> W^X JitSlab)"]
    LAZY -->|"Patch ICache & resume"| MOD
```

- **Guest Frontends & Micro-IR (`arch::arm32::lift`, `ir`):** Decodes ARMv6K, Thumb-1, and VFPv2 into a flat, guest-agnostic basic-block micro-IR (supporting up to 64 guest GPRs) so future ISAs like MIPS and PowerPC reuse the same optimizer and native backends.
- **Optimizer & Shared Backends (`ir::opt`, `ir::regalloc`, `backend::{ir_x64, ir_a64}`):** Runs fast linear passes (constant/copy folding, dead-flag and dead-write elimination, `page_group` memory coalescing, `LoadFusedAlu` on unmasked `Fastmem`), assigns hot registers and loop-locked slots, and emits `x86_64` or `aarch64` directly through zero-dependency encoders (`backend::{x64, a64}`). The optional `LegacyDirect` path (`emit_x64` / `emit_a64`) targets the exact same ABI and cache format.
- **Position-Independent Cache & Runtime (`runtime::{cache, exec_buf, fastmem}`):** Serializes native code, entry tables, override keys, and piece-hashed origin records into `QUENCH01` (`.qnc`), loads them into W→RX executable memory (`mprotect` + icache maintenance, `MAP_JIT`, or `VirtualAlloc`), and dispatches guest code with inline indirect-branch caching (`ICacheSlot`) and native Rust overrides (`OverrideFn` + `call_original`).
- **On-Demand Lazy Fallback & Overlays (`runtime::{lazy, jit_slab}`):** On any missed indirect branch or invalidated overlay, reads guest bytes through a fault-free `CodeReader`, compiles the function on demand into a dynamic W^X `JitSlab`, updates `ICache`, and resumes execution — no host interpreter required.

## Choosing Options & Modes

### Execution & Memory Presets

- **`CompileOptions::default()`** (safe, exact semantics)
  - Uses `MemoryMode::PageTable` (two-level software page table with MMIO callbacks).
  - Keeps cycle-budget checks, VFP short-vector checks, return-PC verification, and AOT entry stale checks enabled so live code patching and overlay invalidation stay safe.
- **`CompileOptions::turbo_fastmem(mask)`** (maximum speed for AAPCS-friendly guests)
  - Uses `MemoryMode::Fastmem { mask }` backed by `FastmemArena` (`None` = 4 GiB flat reservation + guard tail; `Some(m)` = power-of-two masked window, requiring at least 4 trailing mapped/guard bytes past `m + 1`).
  - Disables budget checks, VFP short-vector checks, return-PC verification, and AOT entry stale checks (`CACHE_FLAG_NO_STALE`). Return CPSR flags and normal-return `r[15]`/`thumb` are unspecified (cross-mode `BLX` still restores `ctx.thumb`).
  - Calling `check()` or `invalidate_code_range()` on a `CACHE_FLAG_NO_STALE` module **fails loudly** (`try_*` returns `Err`; panicking variants panic) if any AOT function is modified or overlaps the range; disjoint lazy overlays can still be invalidated.

### Compilation Pipelines

- **`CompilePipeline::Ir` (default)** — Lifts guest code to a flat basic-block micro-IR (supports up to 64 guest GPRs), runs a fast linear optimizer and hot-register cache, and emits native code through shared `x86_64` and `aarch64` backends. `CompileOptions::default()`, `CompileOptions::turbo_fastmem(...)`, `LazyConfig::default()`, and `quench-cli` all default to `Ir`.
- **`CompilePipeline::LegacyDirect`** — Selectable Stage 1 direct ARM32-to-host emitters (`CompileOptions::legacy_direct_default()`, `CompileOptions::legacy_direct_turbo_fastmem(mask)`, or CLI `--legacy-direct` / `--pipeline legacy-direct`, alias: `direct`). Both pipelines share the exact same `ExecContext` ABI, `QUENCH01` cache format, override table, and lazy fallback runtime.

### Lazy Fallback & Dynamic Overlays

- **Enabled by default (zero upfront cost):** Every `LoadedModule` compiles missed indirect targets and overlays lazily on first execution, reserving `0` bytes of dynamic `JitSlab` memory until the first miss.
- **Bring your own interpreter (opt-out):** Disable lazy compilation with `.without_lazy_fallback()` or toggle it dynamically with `.set_lazy_enabled(false)`.
- **Pure-lazy mode:** `LoadedModule::empty_lazy(options, config)` skips upfront AOT compilation completely, booting with only the ~2–4 KiB runtime `enter` stub.
- **Minimal host wiring:** `EXIT_UNDEF`, `default_interpret`, `default_lookup`, `Arm32Host::minimal(...)`, and `Arm32Host::fastmem_only()` eliminate boilerplate callbacks.
- **Code readers & `.hints`:** `CodeReader::{PageTable, StaticSlice, Custom}` supply instruction bytes without triggering I/O fault handlers (`PageTable` is a safe no-op on `Fastmem` modules; pass `StaticSlice` or `Custom` backed by `FastmemArena::read_mapped_prefix`). Export `loaded.lazy_discovered_entries()` to seed future AOT builds.
- **Live invalidation:** `invalidate_code_range(start, end)` drops overlapping lazy code, marks overlapping AOT functions stale, clears the inline indirect-branch cache, and reclaims retired slabs (`invalidate_code_range_live` defers slab unmapping safely when called from inside an `OverrideFn`).
- **Disk cache note:** `QUENCH01` `FORMAT_VERSION = 1` propagates `fastmem_mask` automatically in memory; when loading a masked-fastmem cache from disk with lazy fallback enabled, pass `LazyConfig::fastmem_mask`.

## Workspace Crates & CLI

- **`crates/quench`** — Core compiler library (`binary`, `ir`, `arch::arm32`, `backend`, `runtime`). Pure Rust with **zero C/C++/LLVM/GCC and zero git dependencies** (runtime deps: `log`, `rayon`, and `libc` on non-Horizon Unix; `iced-x86` is an `x86_64`-only dev-dependency).
- **`crates/quench-cli`** — Standalone `quench` CLI for compiling raw ARM32 blobs, inspecting `QUENCH01` headers, and running compile/execution benchmarks.
- **`crates/quench-dynarmic-fuzz`** — Separate differential fuzzer crate *excluded* from the root workspace so `crates/quench` remains pure Rust.

```bash
# Synthetic ARM32 + Thumb-1 + VFPv2 discovery & compile throughput benchmark
cargo run --release -p quench-cli -- bench --size-mb 4 --target both

# Compare compile speed and kernel speed against GCC/Clang (IR vs LegacyDirect)
cargo run --release -p quench-cli -- bench --size-mb 4 --target both --compare-cc --cc-funcs 500 --pipeline both

# Benchmark lazy per-function compile latency & warm steady-state execution
cargo run --release -p quench-cli -- bench --lazy --pipeline both

# Compile a raw guest binary to a QUENCH01 cache (defaults to IR; add --legacy-direct for Stage 1 emitters)
cargo run --release -p quench-cli -- compile code.bin -o code.qnc --base 0x00100000 --entry 0x00100000 --target native
cargo run --release -p quench-cli -- compile code.bin -o code_legacy.qnc --base 0x00100000 --entry 0x00100000 --target native --legacy-direct

# Turbo / Fastmem compilation
cargo run --release -p quench-cli -- compile code.bin -o code_turbo.qnc --base 0x00100000 --fastmem --no-budget --no-verify-ret

# Inspect cache header metadata and flags
cargo run --release -p quench-cli -- inspect code.qnc
```

## Benchmarks

Benchmarks compare the default **IR** pipeline against native `gcc -O2`/`-O3` and a generated Recomp-to-C `-O2` baseline (median of 7 runs after 1 warmup). All checksums match identically across Quench IR, LegacyDirect, and C baselines.

### Compile Throughput & Speed vs GCC (Native `x86_64`, Ryzen 5 5600X)

**4.00 MiB synthetic ARMv6K + Thumb-1 + VFPv2 corpus** (95,346 functions, 190,669 entries, `rustc 1.95.0`):

| Target | Pipeline | Discovery (ms) | Total Compile (ms) | Guest (MB/s) | Output (MiB) |
|--------|----------|---------------:|-------------------:|-------------:|-------------:|
| `x86_64` | `ir` (default) | 39.91 | 224.42 | 18.69 | 58.68 |
| `aarch64` | `ir` (default) | 39.91 | 209.38 | 20.03 | 49.23 |
| `x86_64` | `legacy-direct` | 39.91 | 191.73 | 21.88 | 48.59 |
| `aarch64` | `legacy-direct` | 39.91 | 154.71 | 27.11 | 40.99 |

**500 ARM32 / Recomp-to-C functions** (`gcc 13.3.0`; `gcc` timings include driver, assembler, linker, and `-shared` disk I/O):

| Compiler | Time (ms) | Funcs/sec | Output (KiB) | vs `gcc -O0` | vs `gcc -O2` |
|----------|----------:|----------:|-------------:|-------------:|-------------:|
| `quench` (`x86_64`, `ir`) | 3.79 | 132,004 | 411.6 | 87.9× | 456.7× |
| `quench` (`aarch64`, `ir`) | 3.17 | 157,786 | 314.3 | 105.1× | 545.9× |
| `quench` (`x86_64`, `legacy-direct`) | 1.56 | 320,261 | 349.2 | 213.3× | 1,108.1× |
| `quench` (`aarch64`, `legacy-direct`) | 0.87 | 575,583 | 249.8 | 383.3× | 1,991.5× |
| `gcc -O0` | 332.95 | 1,502 | 183.3 | 1.0× | 5.2× |
| `gcc -O2` | 1,729.98 | 289 | 191.1 | 0.19× | 1.0× |

### Execution Speed — Native `x86_64` (Ryzen 5 5600X)

Percentages show throughput relative to native `gcc -O2` (100% = parity; higher is faster).

| Kernel | Native `gcc -O2` | Native `gcc -O3` | Recomp-to-C `-O2` | Quench IR (Default) | Quench IR (Turbo) |
|--------|-----------------:|-----------------:|------------------:|--------------------:|------------------:|
| ALU mix (100k) | 0.172 ms (100%) | 0.172 ms (100%) | 0.172 ms (100%) | **0.172 ms (100%)** | **0.172 ms (100%)** |
| Recursive `fib(28)` | 0.671 ms (100%) | 0.672 ms (100%) | 7.013 ms (10%) | 3.128 ms (21%) | **1.548 ms (43%)** |
| Mem stride sum (64K × 200) | 0.708 ms (100%) | 0.177 ms (399%) | 1.586 ms (45%) | 1.450 ms (49%) | **0.808 ms (88%)** |
| VFPv2 4×4 matvec (25k) | 0.077 ms (100%) | 0.077 ms (100%) | 0.115 ms (67%) | **0.070 ms (110%)** | **0.071 ms (108%)** |

- **Vs Recomp-to-C `-O2`:** ALU is a tie (`0.172 ms`). On the other three kernels, **`IR (Turbo)`** is **1.6×–4.5× faster** (`fib`: 4.5×, `mem_stride`: 2.0×, `matvec`: 1.6×), while **`IR (Default)`** is 2.2× (`fib`), 1.6× (`matvec`), and **1.09×** (`mem_stride`, due to `PageTable` lookups).
- **`mem_stride` caveat:** Parity is against scalar `gcc -O2` and only in Turbo/`Fastmem` mode; `gcc -O3` auto-vectorizes integer summation to `0.177 ms`. Across runs, `Turbo` `mem_stride` ranges roughly `0.71–0.85 ms` (`83%–99%` of `gcc -O2`).
- **`fib(28)` caveat:** `IR (Turbo)` takes **2.3× as long** as `gcc -O2` because `gcc` tail-call-eliminates half the recursive calls (514K vs 1.03M guest calls).
- **Why `matvec` beats `gcc -O2`/`-O3` (verified on IR `x86_64` disassembly):** Both Quench IR (Default and Turbo) and `gcc -O2`/`-O3` emit strict scalar IEEE-754 SSE2 (`movss`/`mulss`/`addss`, zero packed SIMD, zero FMA/`-ffast-math`). Quench IR keeps all 12 hot loop values in dedicated registers (`xmm3..xmm6` outputs, `xmm7..xmm10` vector inputs, `xmm11..xmm14` accumulators) and streams the 16 matrix floats from `ctx.vfp` via `[r11 + disp]`. `gcc -O2`/`-O3` keeps only 4 matrix floats in `xmm12..xmm15`, spills the remaining 12 to `[rsp - 0x30..rsp - 0x4]`, and reuses `xmm0..xmm7` across rows.

### Execution Speed — Native `aarch64` (GitHub Actions CI)

Shared GitHub-hosted ARM64 VMs (`macos-latest` Apple Silicon and `ubuntu-24.04-arm` Linux); percentages are relative to native `gcc -O2` on the same runner.

| Kernel | Platform | Native `gcc -O2` | Recomp-to-C `-O2` | Quench IR (Default) | Quench IR (Turbo) |
|--------|----------|-----------------:|------------------:|--------------------:|------------------:|
| ALU mix (100k) | macOS Apple Silicon | 0.276 ms (100%) | 0.284 ms (97%) | **0.242 ms (114%)** | 0.245 ms (112%) |
| Recursive `fib(28)` | macOS Apple Silicon | 0.972 ms (100%) | 3.358 ms (29%) | 2.260 ms (43%) | **0.999 ms (97%)** |
| Mem stride sum (64K × 200) | macOS Apple Silicon | 0.123 ms (100%)† | 1.974 ms (6%) | 2.008 ms (6%) | **0.984 ms (13%)** |
| VFPv2 4×4 matvec (25k) | macOS Apple Silicon | 0.132 ms (100%) | 0.135 ms (97%) | **0.124 ms (106%)** | **0.124 ms (106%)** |
| ALU mix (100k) | Linux ARM64 | 0.147 ms (100%) | 0.147 ms (100%) | **0.147 ms (100%)** | **0.147 ms (100%)** |
| Recursive `fib(28)` | Linux ARM64 | 0.709 ms (100%) | 6.915 ms (10%) | 2.707 ms (26%) | **1.335 ms (53%)** |
| Mem stride sum (64K × 200) | Linux ARM64 | 1.174 ms (100%)‡ | 2.762 ms (42%) | 2.602 ms (45%) | **1.208 ms (97%)** |
| VFPv2 4×4 matvec (25k) | Linux ARM64 | 0.125 ms (100%) | 0.177 ms (71%) | 0.152 ms (82%) | **0.149 ms (84%)** |

*†`gcc -O2` auto-vectorized integer summation on `macos-latest` (`0.123 ms`). ‡On `ubuntu-24.04-arm`, `gcc -O2` stayed scalar (`1.174 ms`) while `gcc -O3` auto-vectorized to `0.484 ms`.*

### Lazy On-Demand Compile Latency (`quench bench --lazy`, IR Pipeline — Synthetic)

200 small synthetic ARM32 + Thumb-1 + VFPv2 functions (8,808 guest bytes, ~44 bytes/function), `LoadedModule::empty_lazy` with zero interpreter, 1 slab, 0 rejected misses. Warm steady-state execution matches AOT speed (~97%–109% across all four kernels). On larger real-world ARM32 game functions, average lazy compile time is higher (~81 µs).

| Platform | Min (µs) | p50 (µs) | p95 (µs) | p99 (µs) | Emitted (KiB) |
|----------|---------:|---------:|---------:|---------:|--------------:|
| `x86_64` (Ryzen 5 5600X) | 12.02 | **15.26** | 21.10 | 27.21 | 122.0 |
| macOS Apple Silicon (CI) | 6.12 | **9.83** | 21.12 | 48.92 | 76.9 |
| Linux ARM64 (CI) | 12.18 | **16.04** | 23.39 | 32.63 | 76.9 |

## Verification & CI

- **Workspace tests (`cargo test --workspace`):** ARMv6K / Thumb-1 / VFPv2 semantics and edge cases (flags, carry/overflow, NaN propagation, rounding modes, page crossings, exclusives, lazy slabs, cache corruption fuzzing), plus `LegacyDirect == Ir` differential tests and synthetic 32-GPR IR execution.
- **Machine-code audits:** `iced-x86` (`tests/audit_x64.rs`) and `aarch64-linux-gnu-objdump` (`tests/audit_a64.rs`) validate instruction boundaries, encodings, ABI invariants, and zero `x18`/`w18` usage on both pipelines.
- **3-way Dynarmic differential fuzzing (`crates/quench-dynarmic-fuzz`):** Standalone crate comparing **Dynarmic (`A32`/`v6K`) == Quench `LegacyDirect` == Quench `Ir`** (including pure-lazy IR and Turbo fastmem) across GPRs, `NZCV`, `Q`, `GE`, `Thumb`, `FPSCR`, `VFP`, RAM, MMIO traces, page groups, cold paths, partial flags, and exclusive-monitor ops (`CLREX`, `LDREX*`, `STREX*`):
  ```bash
  QUENCH_DYNARMIC_CASES=2000 cargo test --release --manifest-path crates/quench-dynarmic-fuzz/Cargo.toml -- --nocapture
  ```
  Verified across **100,000** random-seed cases on `x86_64` and **250,000** random-seed cases on native Linux `aarch64` with 0 mismatches.
- **GitHub Actions CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/aarch64-fuzz.yml`](.github/workflows/aarch64-fuzz.yml)): runs tests, `clippy -D warnings`, benchmarks, and Dynarmic 3-way fuzzing across Linux `x86_64`, Linux `aarch64`, macOS Apple Silicon (`MAP_JIT`), and Windows `x86_64` (`VirtualAlloc`).

## Supported Targets & Roadmap

- **Supported today:**
  - **Guest ISA:** ARMv6K + Thumb-1 + VFPv2
  - **Host backends:** `x86_64` and `aarch64`
  - **Runtime platforms:** Linux, macOS (`MAP_JIT`), Windows (`VirtualAlloc`), Android, and Horizon/Nintendo Switch (untested on hardware)
  - **Pipelines:** Micro-IR (`CompilePipeline::Ir`, default) and legacy direct ARM32 emitters (`CompilePipeline::LegacyDirect`)
- **Planned (reusing the shared micro-IR & backends):**
  - MIPS I/III frontend (PS1 / N64 class targets)
  - PowerPC 32-bit frontend (GameCube class targets)

## Related Projects

- **UprisingRecompiled** uses recompilation technology derived from an earlier stage of Quench (Quench has since advanced further with its shared micro-IR pipeline, optimizer, hot-register cache, and lazy on-demand fallback).

## License

Licensed under the [MIT License](LICENSE).
