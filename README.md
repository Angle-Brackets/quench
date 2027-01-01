# Quench

**A fast, embeddable Rust binary recompiler — compile console binaries straight to native `x86_64` and `aarch64` machine code in-process, in seconds, with zero C compiler, LLVM, or GCC dependency.**

Static recompilation projects typically ship a generated C codebase that users wait minutes to compile with GCC/Clang, or rely on a full-system emulator's JIT. Quench takes a different approach: link it into your Rust recomp runtime, point it at a user-supplied binary at first launch, cache the native output to disk, and run it immediately with built-in Rust override hooks and automatic on-demand compilation for missed targets and overlays.

## Why Quench?

- **Compile user-supplied binaries in seconds — zero C toolchain:** Pure Rust crate (`log`, `rayon`, zero C/C++/LLVM/GCC or git deps). Users drop in their own binary and first launch compiles in-process, then caches a position-independent `.qnc` image so later launches start in milliseconds.
- **No fallback interpreter required:** Built-in lazy on-demand compilation catches missed indirect jumps, jump tables, and dynamic overlays on first hit (~10–16 µs p50 on small synthetic functions; ~81 µs average on larger real-world game functions), while still letting you opt out (`.without_lazy_fallback()`) if you have your own interpreter.
- **Native Rust hooks & live overlays out of the box:** Intercept any guest function in Rust (`OverrideFn`), call back into the original guest code (`call_original`), and patch or hot-swap overlays at runtime (`invalidate_code_range`) without recompiling the whole binary.
- **Fast codegen without LLVM's weight:** Compiles ~450×–550× faster than `gcc -O2`; in **Turbo (`Fastmem`) mode**, it runs **1.6×–4.5× faster than Recomp-to-C `-O2`** on call- and memory-heavy kernels and approaches scalar `gcc -O2` on hot loops. In **Default (`PageTable`) mode**, software page-table checks reduce the `mem_stride` advantage to `1.09×` Recomp-to-C `-O2` while ALU and FP stay near `gcc -O2`.
- **Cross-platform W→RX runtime ready to embed:** Emits `x86_64` and `aarch64` with built-in executable memory management for Linux, macOS (`MAP_JIT`), Windows (`VirtualAlloc`), Android, and Horizon/Nintendo Switch (untested on hardware), backed by a shared micro-IR supporting ARM32 and PowerPC 32-bit (with MIPS planned).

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

<details>
<summary>How Quench works under the hood</summary>

```mermaid
flowchart TD
    BIN["Guest Binary"]:::input
    COMP["Discover + Lift to Micro-IR"]:::compile
    EMIT["Optimize + Emit Native Code (x86_64 / aarch64)"]:::compile
    CACHE["Disk Cache (.qnc)"]:::cache
    RUN["Executable Runtime + Rust Hooks"]:::runtime
    LAZY["Lazy JIT Fallback (Missed Targets & Overlays)"]:::lazy

    BIN --> COMP --> EMIT
    EMIT <--> CACHE
    EMIT --> RUN
    CACHE --> RUN
    RUN -->|"Miss / Overlay"| LAZY
    LAZY -->|"Compile & Resume"| RUN

    classDef input fill:#1d4ed8,stroke:#93c5fd,color:#ffffff
    classDef compile fill:#6d28d9,stroke:#c4b5fd,color:#ffffff
    classDef cache fill:#0f766e,stroke:#5eead4,color:#ffffff
    classDef runtime fill:#15803d,stroke:#86efac,color:#ffffff
    classDef lazy fill:#b45309,stroke:#fcd34d,color:#ffffff
```

- **Frontend & Micro-IR:** Scans functions from the guest binary and lifts them into a small shared IR (ARMv6K/Thumb-1/VFPv2 and PowerPC 32-bit Gekko/Broadway today; MIPS planned).
- **Optimizer & Codegen:** Runs fast linear passes and register caching, then emits `x86_64` or `aarch64` directly with no external compiler.
- **Cache & Runtime:** Saves position-independent native code to `.qnc` for instant repeat launches, maps it into W→RX memory, and supports native Rust function hooks (`OverrideFn` + `call_original`).
- **Lazy Fallback:** Compiles missed indirect jumps and dynamic overlays on demand into dynamic executable slabs — no fallback interpreter needed.

</details>

## Choosing Options & Modes

### Execution & Memory Presets

- **`CompileOptions::default()`** (safe, exact semantics)
  - Uses `MemoryMode::PageTable` (two-level software page table with MMIO callbacks).
  - Keeps cycle-budget checks, VFP short-vector checks, return-PC verification, and AOT entry stale checks enabled so live code patching and overlay invalidation stay safe.
- **`CompileOptions::turbo_fastmem(mask)`** (maximum speed for AAPCS-friendly guests)
  - Uses `MemoryMode::Fastmem { mask }` backed by `FastmemArena` (`None` = 4 GiB flat reservation + guard tail; `Some(m)` = power-of-two masked window, requiring at least 4 trailing mapped/guard bytes past `m + 1`).
  - Disables budget checks, VFP short-vector checks, return-PC verification, and AOT entry stale checks (`CACHE_FLAG_NO_STALE`). Return CPSR flags and normal-return `r[15]`/`thumb` are unspecified (cross-mode `BLX` still restores `ctx.thumb`).
  - Calling `check()` or `invalidate_code_range()` on a `CACHE_FLAG_NO_STALE` module **fails loudly** (`try_*` returns `Err`; panicking variants panic) if any AOT function is modified or overlaps the range; disjoint lazy overlays can still be invalidated.
- **`CompileOptions::fault_fastmem()` & `CompileOptions::turbo_fault_fastmem()`** (zero hot-path checks with automatic MMIO/straddle fallback)
  - Uses `MemoryMode::FaultFastmem` (`CACHE_FLAG_FASTMEM_FAULT`) with unmasked 4 GiB fastmem loads/stores and zero hot-path bounds checks.
  - On accesses to unmapped pages (MMIO, page-straddling loads/stores, or the PPC32 GX write-gather pipe), an async-signal-safe, lock-free fault registry redirects Linux/Android `SIGSEGV`, macOS `SIGSEGV`/`SIGBUS`, or Windows VEH `EXCEPTION_ACCESS_VIOLATION` to register- and flag-preserving cold slow-path stubs.
  - Once a site faults 4 times, Quench automatically backpatches that instruction into a direct branch to its cold slow stub (dual RW+RX shared mapping on Linux/Android, `MAP_JIT` on macOS, transient `PAGE_EXECUTE_READWRITE` under lock on Windows) so hot MMIO loops avoid repeated OS signal round-trips. Expose counts via `fault_stats()`.
  - On `x86_64`, cold stubs live in a separate tail after all hot code at 20 bytes per site (`call FaultBackpatch; push desc; call FaultSlowMem; jmp resume`), sharing one descriptor-driven slow-path trampoline instead of duplicating it per load/store.
  - Call `loaded.set_fastmem_ram_ranges(&arena.ram_ranges())` (up to 4 `(base, len)` RAM windows) so a backpatched site that sees both RAM and MMIO (e.g. a `memcpy` used on both) serves RAM accesses inline from the arena instead of round-tripping through the host callbacks.
  - Works across both ARM32 and PPC32 on `x86_64` and `aarch64`, in both AOT code and lazy `JitSlab`s, and roundtrips cleanly in `QUENCH01` v1 caches.
- **Aliased RAM & zero-copy execution**
  - `FastmemArena::map_ram_aliased(&[u32], usize)` (aligned to `FastmemArena::alias_granularity()`) mirrors one backing store across multiple guest virtual bases (e.g., GameCube/Wii cached/uncached `0x8000_0000` and `0xC000_0000` RAM) via `memfd_create`/`shm_open` on Unix (`memfd_create` on Android) and `VirtualAlloc2`/`MapViewOfFile3` placeholders on Windows.
  - `LoadedModule::init_arm32_exec` / `enter_exec` and `init_ppc32_exec` / `enter_exec_ppc32` reuse a persistent execution context across calls with zero per-call setup copies.
- **PPC32 runtime features**
  - Supports page-indexed live `.rel` overlays, automatic lazy invalidation on `icbi` and `HID0.ICFI` (`mtspr HID0`), an inline GX write-gather pipe (`0xCC00_8000`) fast path in runtime stubs, and AArch64 hot-GPR pinning (`r0..r13 -> w0..w13`, `LR -> w14`, `CTR -> w15`) with `TempGpr(25..27)`.

### Lazy Fallback & Dynamic Overlays

- **Enabled by default (zero upfront cost):** Every `LoadedModule` compiles missed indirect targets and overlays lazily on first execution, reserving `0` bytes of dynamic `JitSlab` memory until the first miss.
- **Bring your own interpreter (opt-out):** Disable lazy compilation with `.without_lazy_fallback()` or toggle it dynamically with `.set_lazy_enabled(false)`.
- **Pure-lazy mode:** `LoadedModule::empty_lazy(options, config)` skips upfront AOT compilation completely, booting with only the ~2–4 KiB runtime `enter` stub.
- **Minimal host wiring:** `EXIT_UNDEF`, `default_interpret`, `default_lookup`, `Arm32Host::minimal(...)`, and `Arm32Host::fastmem_only()` eliminate boilerplate callbacks.
- **Code readers & `.hints`:** `CodeReader::{PageTable, StaticSlice, Custom}` supply instruction bytes without triggering I/O fault handlers (`PageTable` is a safe no-op on `Fastmem` modules; pass `StaticSlice` or `Custom` backed by `FastmemArena::read_mapped_prefix`). Export `loaded.lazy_discovered_entries()` to seed future AOT builds.
- **Live invalidation:** `invalidate_code_range(start, end)` drops overlapping lazy code, marks overlapping AOT functions stale, clears the inline indirect-branch cache, and reclaims retired slabs (`invalidate_code_range_live` defers slab unmapping safely when called from inside an `OverrideFn`).
- **Disk cache note:** `QUENCH01` `FORMAT_VERSION = 1` propagates `fastmem_mask` automatically in memory; when loading a masked-fastmem cache from disk with lazy fallback enabled, pass `LazyConfig::fastmem_mask`.

## Workspace Crates & CLI

- **`crates/quench`** — Core compiler library (`binary`, `ir`, `arch::arm32`, `arch::ppc32`, `backend`, `runtime`). Pure Rust with **zero C/C++/LLVM/GCC and zero git dependencies** (runtime deps: `log`, `rayon`, and `libc` on non-Horizon Unix; `iced-x86` is an `x86_64`-only dev-dependency).
- **`crates/quench-cli`** — Standalone `quench` CLI for compiling raw ARM32 and PPC32 binaries (`--arch <arm32|ppc32>`, `--fault-fastmem`, `--check-msr-fp`, `--no-fma3`), inspecting `QUENCH01` headers and flags, and running ARM32/PPC32 compile and execution benchmarks.
- **`crates/quench-dynarmic-fuzz`** — Separate ARM32 differential fuzzer crate *excluded* from the root workspace so `crates/quench` remains pure Rust.
- **`crates/quench-ppc-fuzz`** — Separate PPC32 differential fuzzer crate (Unicorn + pure-Rust Gekko Paired Singles/`psq_*` reference checker), also *excluded* from the root workspace.

```bash
# Synthetic ARM32 + Thumb-1 + VFPv2 discovery & compile throughput benchmark
cargo run --release -p quench-cli -- bench --size-mb 4 --target both

# Synthetic PPC32 (Gekko/Broadway + Paired Singles) compile, lazy, and kernel benchmark
cargo run --release -p quench-cli -- bench --arch ppc32 --size-mb 1 --target both --lazy

# Compare compile speed and kernel speed against GCC/Clang
cargo run --release -p quench-cli -- bench --size-mb 4 --target both --compare-cc --cc-funcs 500

# Benchmark lazy per-function compile latency & warm steady-state execution
cargo run --release -p quench-cli -- bench --lazy

# Compile a raw guest binary (ARM32 or PPC32) to a QUENCH01 cache
cargo run --release -p quench-cli -- compile code.bin -o code.qnc --arch arm32 --base 0x00100000 --entry 0x00100000 --target native
cargo run --release -p quench-cli -- compile dol.bin -o dol.qnc --arch ppc32 --base 0x80000000 --fault-fastmem

# Turbo / Fastmem compilation (optional --check-msr-fp and --no-fma3 for PPC32)
cargo run --release -p quench-cli -- compile code.bin -o code_turbo.qnc --base 0x00100000 --fastmem --no-budget --no-verify-ret

# Inspect cache header metadata and flags
cargo run --release -p quench-cli -- inspect code.qnc
```

## Benchmarks

Benchmarks compare Quench against native `gcc -O2`/`-O3` and a generated Recomp-to-C `-O2` baseline (median of 7 runs after 1 warmup). All checksums match identically across Quench and C baselines.

### Compile Throughput & Speed vs GCC (Native `x86_64`, Ryzen 5 5600X)

**4.00 MiB synthetic ARMv6K + Thumb-1 + VFPv2 corpus** (95,346 functions, 190,669 entries, `rustc 1.95.0`):

| Target | Discovery (ms) | Total Compile (ms) | Guest (MB/s) | Output (MiB) |
|--------|---------------:|-------------------:|-------------:|-------------:|
| `x86_64` | 39.91 | 224.42 | 18.69 | 58.68 |
| `aarch64` | 39.91 | 209.38 | 20.03 | 49.23 |

**500 ARM32 / Recomp-to-C functions** (`gcc 13.3.0`; `gcc` timings include driver, assembler, linker, and `-shared` disk I/O):

| Compiler | Time (ms) | Funcs/sec | Output (KiB) | vs `gcc -O0` | vs `gcc -O2` |
|----------|----------:|----------:|-------------:|-------------:|-------------:|
| `quench` (`x86_64`) | 3.79 | 132,004 | 411.6 | 87.9× | 456.7× |
| `quench` (`aarch64`) | 3.17 | 157,786 | 314.3 | 105.1× | 545.9× |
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

### PPC32 (Gekko/Broadway + Paired Singles) Benchmarks

**1.00 MiB synthetic PPC32 + Paired Singles corpus** (20,694 functions, 44,837 entries) and 200 distinct functions for lazy latency; all checksums match identically across Default and Turbo (and AOT vs Lazy):

| Platform | Target | Discovery (ms) | Total Compile (ms) | Guest (MB/s) | Output (MiB) | Lazy p50 (µs) |
|----------|--------|---------------:|-------------------:|-------------:|-------------:|--------------:|
| Ryzen 5 5600X | `x86_64` | 6.78 | 75.43 | 13.90 | 19.79 | **14.90** (min 10.97, p95 21.76, p99 29.75) |
| Ryzen 5 5600X | `aarch64` (cross) | 6.78 | 63.70 | 16.46 | 20.22 | — |
| macOS Apple Silicon (CI) | `aarch64` | 7.61 | 84.88 | 12.35 | 15.92 | **7.46** (min 5.46, p95 12.58, p99 24.54) |
| Linux ARM64 (CI) | `aarch64` | 7.33 | 97.38 | 10.77 | 15.92 | **15.19** (min 12.08, p95 21.23, p99 39.40) |

**Warm steady-state PPC32 kernels** (AOT Default / AOT Turbo; median of 7 runs after 1 warmup):

| Kernel | Ryzen 5 5600X (`x86_64`) | macOS Apple Silicon (CI) | Linux ARM64 (CI) | Checksum |
|--------|-------------------------:|-------------------------:|-----------------:|----------|
| ALU mix (100k) | 0.410 / 0.409 ms | 0.471 / 0.707 ms | 0.353 / 0.355 ms | `0xA2E40CD5` |
| Recursive `fib(28)` | 6.143 / 4.071 ms | 5.189 / 3.105 ms | 6.014 / 3.826 ms | `0x0004D973` |
| BE mem stride sum (64K × 200) | 2.830 / 2.181 ms | 3.108 / 1.926 ms | 3.087 / 1.854 ms | `0x61090000` |
| Paired-Singles 4×4 matvec (25k) | 0.735 / 0.726 ms | 2.930 / 2.941 ms | 5.002 / 5.024 ms | `0x81000548` |

*Note: exact Gekko single-precision semantics (`Force25Bit` on `frC` and single-rounding `FmaS`/`FmsS` 2Sum tie-break checks) are enabled by default; on `x86_64` hosts without FMA3, Quench falls back automatically to a clean-room pure-Rust 256-bit exact FMA helper (`CACHE_FLAG_X64_FMA3` tracks hardware FMA3 caches).*

## Verification & CI

- **Workspace tests (`cargo test --workspace`):** ARMv6K / Thumb-1 / VFPv2 and PPC32 Gekko/Broadway semantics and edge cases (flags, carry/overflow, NaN propagation, rounding modes, page crossings, exclusives, lazy slabs, cache corruption fuzzing), including Gekko single-precision quirks (exact single-rounding FMA including the Mario Strikers Charged tie-break case, `Force25Bit`, `frsp` `ps0 → ps1` duplication under `HID2.PSE`, `ps_sum0`/`ps_sum1` pass-through rounding, `FPSCR.NI` FTZ, `fnmadd`/`fnmsub` NaN non-negation, `fres`/`ps_rsqrte`/`fctiw` edge cases, and `CACHE_FLAG_X64_FMA3` cache roundtripping), plus AOT-vs-Lazy differential tests and synthetic 32-GPR IR execution.
- **Machine-code audits:** `iced-x86` (`tests/audit_x64.rs`) and `aarch64-linux-gnu-objdump` (`tests/audit_a64.rs`) validate instruction boundaries, encodings, ABI invariants, and zero `x18`/`w18` usage.
- **Dynarmic differential fuzzing (`crates/quench-dynarmic-fuzz`):** Standalone crate comparing **Dynarmic (`A32`/`v6K`) == Quench** (`Default`, `Lazy Default`, and `Turbo` fastmem) across GPRs, `NZCV`, `Q`, `GE`, `Thumb`, `FPSCR`, `VFP`, RAM, MMIO traces, page groups, cold paths, partial flags, and exclusive-monitor ops (`CLREX`, `LDREX*`, `STREX*`):
  ```bash
  QUENCH_DYNARMIC_CASES=2000 cargo test --release --manifest-path crates/quench-dynarmic-fuzz/Cargo.toml -- --nocapture
  ```
  Verified across **100,000** random-seed cases on `x86_64`, **250,000** random-seed cases on native Linux `aarch64`, and **25,000** random-seed cases after the Stage 3 PPC32/FMA changes with 0 mismatches.
- **PPC32 differential fuzzing (`crates/quench-ppc-fuzz`):** Standalone crate comparing **Unicorn (`PPC32 | BIG_ENDIAN`) == Quench** (`Default`, `Lazy Default`, and `Turbo` fastmem) at **strict 0-ULP** including scalar FMAs (`fmadd[s]`, `fmsub[s]`, `fnmadd[s]`, `fnmsub[s]`), plus a pure-Rust Gekko Paired Singles + `psq_*` reference checker across all 4 rounding modes and `GQR` formats:
  ```bash
  QUENCH_PPC_FUZZ_CASES=5000 cargo test --release --manifest-path crates/quench-ppc-fuzz/Cargo.toml -- --nocapture
  ```
  Verified across **5,000** Unicorn + **5,000** Gekko Paired Singles/`psq_*` cases locally (`x86_64`), **1,000** cases each across Linux `x86_64`, Linux `aarch64`, and macOS Apple Silicon in CI, and **2,000** cases in the extended CI job with 0 mismatches.
- **GitHub Actions CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/aarch64-fuzz.yml`](.github/workflows/aarch64-fuzz.yml)): runs tests, `clippy -D warnings`, ARM32/PPC32 benchmarks, Dynarmic differential fuzzing, and PPC32 Unicorn differential fuzzing across Linux `x86_64`, Linux `aarch64`, macOS Apple Silicon (`MAP_JIT`), and Windows `x86_64` (`VirtualAlloc`).

## Supported Targets & Roadmap

- **Supported today:**
  - **Guest ISAs:**
    - ARMv6K + Thumb-1 + VFPv2
    - PowerPC 32-bit (GameCube / Wii Gekko & Broadway, big-endian, Paired Singles, `GQR0`–`GQR7` quantized loads/stores with an inline unquantized-float fast path and shared quantize/dequantize stubs, single-rounding FMA via `x86_64` FMA3 + software fallback / `aarch64` `fmadd`/`fnmsub`)
  - **Host backends:** `x86_64` and `aarch64` (via the unified micro-IR pipeline)
  - **Runtime platforms:** Linux, macOS (`MAP_JIT`), Windows (`VirtualAlloc`), Android, and Horizon/Nintendo Switch (untested on hardware)
- **Planned (reusing the shared micro-IR & backends):**
  - MIPS I/III frontend (PS1 / N64 class targets)

## Related Projects

- **UprisingRecompiled** uses recompilation technology derived from an earlier stage of Quench (Quench has since advanced further with its shared micro-IR pipeline, optimizer, hot-register cache, and lazy on-demand fallback).

## License

Licensed under the [MIT License](LICENSE).
