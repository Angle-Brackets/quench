//! `quench` — CLI tool for compiling, inspecting, and benchmarking Quench
//! Ahead-of-Time (AOT) binary-to-binary images.

use std::fs::{self, File};
#[cfg(not(target_os = "horizon"))]
use std::hint::black_box;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_os = "horizon"))]
use std::sync::Arc;
use std::time::Instant;

use quench::arch::arm32::discover;
use quench::arch::ppc32::discover as ppc32_discover;
use quench::{
    compile_layout, compile_ppc32_layout, compile_ppc32_program, compile_program, BinaryLayout,
    CompileOptions, CompiledImage, GuestArch, HostArch, MemoryMode, Program, SeedSource, Segment,
    SegmentDesc, CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM_FAULT, CACHE_FLAG_FASTMEM_MASKED,
    CACHE_FLAG_KNOWN_MASK, CACHE_FLAG_NO_BUDGET, CACHE_FLAG_NO_STALE, CACHE_FLAG_NO_VERIFY_RET,
    CACHE_FLAG_PPC_MSR_FP, CACHE_FLAG_X64_FMA3,
};
#[cfg(not(target_os = "horizon"))]
use quench::{
    Arm32Context, Arm32Host, CodeReader, LazyConfig, LoadedModule, Ppc32Context, Ppc32Host,
    EXIT_NONE,
};
#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
use quench::FastmemArena;

const DEFAULT_BASE: u32 = 0x0010_0000;
#[cfg(not(target_os = "horizon"))]
const RAM_BASE: u32 = 0x0020_0000;
#[cfg(not(target_os = "horizon"))]
const RAM_SIZE: usize = 256 * 1024;
#[cfg(not(target_os = "horizon"))]
const MAT_ADDR: u32 = RAM_BASE + 0x1_0000;
#[cfg(not(target_os = "horizon"))]
const VEC_ADDR: u32 = RAM_BASE + 0x1_0040;
#[cfg(not(target_os = "horizon"))]
const ZERO_VEC_ADDR: u32 = VEC_ADDR + 16;
#[cfg(not(target_os = "horizon"))]
const STACK_TOP: u32 = RAM_BASE + 0x3_FFF0;

#[cfg(not(target_os = "horizon"))]
const MEM_WORDS: usize = 16_384; // 64 KiB array
#[cfg(not(target_os = "horizon"))]
const MEM_REPS: u32 = 200;
#[cfg(not(target_os = "horizon"))]
const ALU_ITERS: u32 = 100_000;
#[cfg(not(target_os = "horizon"))]
const ALU_SEED: u32 = 0x811C_9DC5;
#[cfg(not(target_os = "horizon"))]
const FIB_N: u32 = 28;
#[cfg(not(target_os = "horizon"))]
const MATVEC_REPS: u32 = 25_000;
#[cfg(unix)]
const STRUCT_ADDR: u32 = RAM_BASE + 0x1_1000;
#[cfg(unix)]
const STRUCT_COUNT: u32 = 1024; // 64 KiB (1024 x 64 B: 8 in u32 + 8 out u32)
#[cfg(unix)]
const STRUCT_REPS: u32 = 64; // 64K struct bursts (1024 * 64)
#[cfg(unix)]
const EXPECTED_EXEC_CHECKSUMS: [u32; 4] = [0x9285_96D1, 0x0004_D973, 0x6109_0000, 0x8100_0536];

#[cfg(not(target_os = "horizon"))]
const BENCH_WARMUP: usize = 1;
#[cfg(not(target_os = "horizon"))]
const BENCH_RUNS: usize = 7;
#[cfg(not(target_os = "horizon"))]
const LAZY_BENCH_FUNCS: usize = 200;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Entry point & CLI argument parsing
// ---------------------------------------------------------------------------

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "bench" => cmd_bench(&args[1..]),
        "compile" => cmd_compile(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        other => Err(format!("unknown subcommand '{other}' (run with --help)")),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_help() {
    println!(
        "\
quench {} — fast zero-C-compiler AOT micro-compiler CLI

USAGE:
    quench <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
    bench [OPTIONS]
        Generate a realistic synthetic corpus and benchmark discovery and
        compilation throughput.
          --arch <arm32|ppc32>   Guest architecture (default: arm32)
          --size-mb <N>          Synthetic guest code size in MiB (default: 4)
          --target <T>           native | x64 | a64 | both (default: native)
          --threads <N>          Worker thread count (default: platform auto)
          --compare-cc           Compare compile time & kernel exec speed vs GCC/Clang
          --cc <gcc|clang>       Primary C compiler (default: auto-detect gcc then clang)
          --cc-funcs <N>         Function count for --compare-cc (default: 500)
          --lazy                 Benchmark lazy on-demand compile latency & warm exec speed

    compile <input.bin> -o <out.qnc> [OPTIONS]
        Compile a raw ARM32 or PPC32 guest binary into a QUENCH01 cache file.
          -o, --output <path>    Output .qnc cache path (required)
          --arch <arm32|ppc32>   Guest architecture (default: arm32)
          --base <addr>          Guest .text base address (default: 0x00100000)
          --entry <addr>         Guest entry address (default: same as --base)
          --target <T>           native | x64 | a64 (default: native)
          --program-id <id>      64-bit program ID tag (default: 0x0)
          --threads <N>          Worker thread count (default: platform auto)
          --no-fold-literals     Disable PC-relative literal-pool constant folding
          --no-vfp-vectors       Disable FPSCR.LEN short-vector VFPv2 checks
          --fastmem              Use 4 GiB fastmem flat-arena addressing
          --fastmem-mask <mask>  Use masked fastmem addressing (u32 hex or dec)
          --fault-fastmem        Use unmasked fastmem with OS fault-handled slow paths
          --check-msr-fp         Emit PPC32 MSR.FP availability checks
          --no-fma3              Disable x86_64 hardware FMA3 for PPC32
          --no-budget            Omit per-block cycle-budget checks
          --no-verify-ret        Omit indirect return-PC verification checks
          --no-stale             Omit per-function AOT entry stale checks

    inspect <cache.qnc>
        Print header metadata for a QUENCH01 cache file.

    -h, --help
        Show this help text.",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_u32(s: &str, name: &str) -> Result<u32, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).map_err(|_| format!("invalid hex {name}: '{s}'"))
    } else {
        s.parse::<u32>()
            .map_err(|_| format!("invalid integer {name}: '{s}'"))
    }
}

fn parse_u64(s: &str, name: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex {name}: '{s}'"))
    } else {
        s.parse::<u64>()
            .map_err(|_| format!("invalid integer {name}: '{s}'"))
    }
}

fn parse_usize(s: &str, name: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .map_err(|_| format!("invalid integer {name}: '{s}'"))
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

#[derive(Clone, Copy, Debug)]
enum TargetSpec {
    Native,
    X64,
    A64,
    Both,
}

impl TargetSpec {
    fn parse(s: &str, allow_both: bool) -> Result<Self, String> {
        match s {
            "native" => Ok(Self::Native),
            "x64" | "x86_64" => Ok(Self::X64),
            "a64" | "aarch64" => Ok(Self::A64),
            "both" if allow_both => Ok(Self::Both),
            _ if allow_both => Err(format!(
                "invalid --target '{s}' (expected native, x64, a64, or both)"
            )),
            _ => Err(format!(
                "invalid --target '{s}' (expected native, x64, or a64)"
            )),
        }
    }

    fn resolve(self) -> Result<Vec<HostArch>, String> {
        match self {
            Self::Native => Ok(vec![HostArch::native().ok_or_else(|| {
                "unsupported native host architecture; pass --target x64|a64|both".to_owned()
            })?]),
            Self::X64 => Ok(vec![HostArch::X86_64]),
            Self::A64 => Ok(vec![HostArch::AArch64]),
            Self::Both => Ok(vec![HostArch::X86_64, HostArch::AArch64]),
        }
    }
}

// ---------------------------------------------------------------------------
// `quench compile`
// ---------------------------------------------------------------------------

fn cmd_compile(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut guest_arch = GuestArch::Arm32;
    let mut base = DEFAULT_BASE;
    let mut entry: Option<u32> = None;
    let mut target = TargetSpec::Native;
    let mut program_id: u64 = 0;
    let mut threads: Option<usize> = None;
    let mut fold_literals = true;
    let mut vfp_vectors = true;
    let mut memory_mode = MemoryMode::PageTable;
    let mut emit_budget_checks = true;
    let mut verify_return_pc = true;
    let mut emit_stale_checks = true;
    let mut check_ppc_msr_fp = false;
    let mut use_x64_fma3_override: Option<bool> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_arg(args, &mut i, a)?));
            }
            "--arch" => {
                guest_arch = match next_arg(args, &mut i, a)?.to_ascii_lowercase().as_str() {
                    "arm32" | "arm" => GuestArch::Arm32,
                    "ppc32" | "ppc" | "gekko" => GuestArch::Ppc32,
                    other => {
                        return Err(format!(
                            "unknown --arch '{other}' (expected arm32 or ppc32)"
                        ))
                    }
                };
            }
            "--base" => {
                base = parse_u32(next_arg(args, &mut i, a)?, "--base")?;
            }
            "--entry" => {
                entry = Some(parse_u32(next_arg(args, &mut i, a)?, "--entry")?);
            }
            "--target" => {
                target = TargetSpec::parse(next_arg(args, &mut i, a)?, false)?;
            }
            "--program-id" => {
                program_id = parse_u64(next_arg(args, &mut i, a)?, "--program-id")?;
            }
            "--threads" => {
                let n = parse_usize(next_arg(args, &mut i, a)?, "--threads")?;
                if n == 0 {
                    return Err("--threads must be >= 1".to_owned());
                }
                threads = Some(n);
            }
            "--no-fold-literals" => fold_literals = false,
            "--no-vfp-vectors" => vfp_vectors = false,
            "--fastmem" => {
                if matches!(memory_mode, MemoryMode::FaultFastmem) {
                    return Err("cannot combine --fastmem with --fault-fastmem".to_owned());
                }
                if matches!(memory_mode, MemoryMode::PageTable) {
                    memory_mode = MemoryMode::Fastmem { mask: None };
                }
            }
            "--fastmem-mask" => {
                if matches!(memory_mode, MemoryMode::FaultFastmem) {
                    return Err("cannot combine --fastmem-mask with --fault-fastmem".to_owned());
                }
                let mask = parse_u32(next_arg(args, &mut i, a)?, "--fastmem-mask")?;
                memory_mode = MemoryMode::Fastmem { mask: Some(mask) };
            }
            "--fault-fastmem" => {
                if matches!(memory_mode, MemoryMode::Fastmem { mask: Some(_) }) {
                    return Err("cannot combine --fault-fastmem with --fastmem-mask".to_owned());
                }
                memory_mode = MemoryMode::FaultFastmem;
            }
            "--check-msr-fp" => check_ppc_msr_fp = true,
            "--no-fma3" => use_x64_fma3_override = Some(false),
            "--no-budget" => emit_budget_checks = false,
            "--no-verify-ret" => verify_return_pc = false,
            "--no-stale" => emit_stale_checks = false,
            _ if a.starts_with('-') => return Err(format!("unknown flag '{a}'")),
            _ if input.is_none() => input = Some(PathBuf::from(a)),
            _ => return Err(format!("unexpected positional argument '{a}'")),
        }
        i += 1;
    }

    let input = input.ok_or_else(|| "missing <input.bin> argument".to_owned())?;
    let output = output.ok_or_else(|| "missing -o <out.qnc> argument".to_owned())?;
    let host_arch = target.resolve()?[0];
    let entry_addr = entry.unwrap_or(base);

    let raw = fs::read(&input)
        .map_err(|e| format!("failed to read '{}': {e}", input.display()))?;
    if raw.is_empty() {
        return Err("input binary is empty".to_owned());
    }
    let end = (base as u64)
        .checked_add(raw.len() as u64)
        .ok_or_else(|| "input size overflows 64-bit address calculation".to_owned())?;
    if end > (u32::MAX as u64) + 1 {
        return Err(format!(
            "input binary ({} bytes) at base 0x{base:08X} exceeds 32-bit address space",
            raw.len()
        ));
    }

    let layout = BinaryLayout {
        entry: entry_addr,
        text: SegmentDesc {
            base,
            file_offset: 0,
            size: raw.len(),
        },
        rodata: None,
        data: None,
    };

    let default_opts = CompileOptions::default();
    let options = CompileOptions {
        target: host_arch,
        fold_text_literals: fold_literals,
        emit_vfp_vectors: vfp_vectors,
        memory_mode,
        emit_budget_checks,
        verify_return_pc,
        emit_stale_checks,
        threads,
        use_x64_fma3: use_x64_fma3_override.unwrap_or(default_opts.use_x64_fma3),
        check_ppc_msr_fp,
    };

    let t0 = Instant::now();
    let image = match guest_arch {
        GuestArch::Arm32 => {
            compile_layout(program_id, &layout, &raw, &[], &[], options, |_, _| {})
        }
        GuestArch::Ppc32 => {
            compile_ppc32_layout(program_id, &layout, &raw, &[], options, |_, _| {})?
        }
        other => return Err(format!("unsupported guest arch {other}")),
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let file = File::create(&output)
        .map_err(|e| format!("failed to create '{}': {e}", output.display()))?;
    let mut writer = BufWriter::new(file);
    image
        .write_to(&mut writer)
        .map_err(|e| format!("failed to write '{}': {e}", output.display()))?;

    let in_kib = raw.len() as f64 / 1024.0;
    let out_kib = image.code.len() as f64 / 1024.0;
    let ratio = image.code.len() as f64 / raw.len() as f64;
    let mbps = (raw.len() as f64 / (1024.0 * 1024.0)) / (elapsed_ms / 1000.0).max(1e-9);

    println!("Compiled {} -> {}", input.display(), output.display());
    println!("  target        : {} ({})", host_arch, image.guest_arch);
    println!("  program_id    : 0x{:016X}", image.program_id);
    println!("  text_hash     : 0x{:016X}", image.text_hash);
    println!("  base / entry  : 0x{base:08X} / 0x{entry_addr:08X}");
    println!("  input size    : {in_kib:.1} KiB ({} bytes)", raw.len());
    println!("  output code   : {out_kib:.1} KiB ({} bytes, {ratio:.2}x)", image.code.len());
    println!("  entries       : {}", image.entries.len());
    println!("  compile time  : {elapsed_ms:.2} ms ({mbps:.2} MiB/s guest)");
    Ok(())
}

// ---------------------------------------------------------------------------
// `quench inspect`
// ---------------------------------------------------------------------------

fn format_cache_flags(flags: u16) -> String {
    let mut parts: Vec<&'static str> = Vec::new();
    if flags & CACHE_FLAG_FASTMEM != 0 {
        parts.push("Fastmem");
        if flags & CACHE_FLAG_FASTMEM_FAULT != 0 {
            parts.push("fault-handled");
        }
        if flags & CACHE_FLAG_FASTMEM_MASKED != 0 {
            parts.push("masked");
        }
    } else if flags & CACHE_FLAG_FASTMEM_MASKED != 0 {
        parts.push("INVALID:fastmem-masked-without-fastmem");
    } else if flags & CACHE_FLAG_FASTMEM_FAULT != 0 {
        parts.push("INVALID:fastmem-fault-without-fastmem");
    } else {
        parts.push("PageTable");
    }
    if flags & CACHE_FLAG_X64_FMA3 != 0 {
        parts.push("fma3");
    }
    if flags & CACHE_FLAG_PPC_MSR_FP != 0 {
        parts.push("msr-fp");
    }
    if flags & CACHE_FLAG_NO_BUDGET != 0 {
        parts.push("no-budget");
    }
    if flags & CACHE_FLAG_NO_VERIFY_RET != 0 {
        parts.push("no-verify-ret");
    }
    if flags & CACHE_FLAG_NO_STALE != 0 {
        parts.push("no-stale");
    }
    if flags & (CACHE_FLAG_NO_BUDGET | CACHE_FLAG_NO_VERIFY_RET | CACHE_FLAG_NO_STALE) == 0 {
        parts.push("full checks");
    }
    let unknown = flags & !CACHE_FLAG_KNOWN_MASK;
    if unknown != 0 {
        format!(
            "0x{flags:04X} ({}, unknown=0x{unknown:04X})",
            parts.join(", ")
        )
    } else {
        format!("0x{flags:04X} ({})", parts.join(", "))
    }
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("missing <cache.qnc> argument".to_owned());
    }
    if matches!(args[0].as_str(), "-h" | "--help") {
        print_help();
        return Ok(());
    }
    if args.len() > 1 {
        return Err(format!("unexpected argument '{}'", args[1]));
    }
    let path = Path::new(&args[0]);
    let file =
        File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let hdr = CompiledImage::read_header(BufReader::new(file))?;

    println!("Quench cache: {} ({file_len} bytes)", path.display());
    println!("  format_version : {}", hdr.format_version);
    println!("  guest_arch     : {}", hdr.guest_arch);
    println!("  host_arch      : {}", hdr.host_arch);
    println!("  flags          : {}", format_cache_flags(hdr.flags));
    println!("  program_id     : 0x{:016X}", hdr.program_id);
    println!("  text_hash      : 0x{:016X}", hdr.text_hash);
    println!("  enter_offset   : 0x{:08X} ({})", hdr.enter_offset, hdr.enter_offset);
    println!(
        "  code_bytes_len : {} ({:.2} KiB)",
        hdr.code_bytes_len,
        hdr.code_bytes_len as f64 / 1024.0
    );
    println!("  entry_count    : {}", hdr.entry_count);
    println!("  piece_count    : {}", hdr.piece_count);
    println!("  func_count     : {}", hdr.func_count);
    println!("  run_count      : {}", hdr.run_count);
    Ok(())
}

// ---------------------------------------------------------------------------
// `quench bench`
// ---------------------------------------------------------------------------

const MAX_BENCH_SIZE_MB: usize = 256;

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut guest_arch = GuestArch::Arm32;
    let mut size_mb: usize = 4;
    let mut target = TargetSpec::Native;
    let mut threads: Option<usize> = None;
    let mut compare_cc = false;
    let mut cc_override: Option<String> = None;
    let mut cc_funcs: usize = 500;
    let mut lazy_bench = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--arch" => {
                guest_arch = match next_arg(args, &mut i, a)? {
                    "arm32" => GuestArch::Arm32,
                    "ppc32" => GuestArch::Ppc32,
                    other => {
                        return Err(format!(
                            "invalid --arch '{other}' (expected arm32 or ppc32)"
                        ));
                    }
                };
            }
            "--size-mb" => {
                size_mb = parse_usize(next_arg(args, &mut i, a)?, "--size-mb")?;
                if size_mb == 0 || size_mb > MAX_BENCH_SIZE_MB {
                    return Err(format!("--size-mb must be in 1..={MAX_BENCH_SIZE_MB}"));
                }
            }
            "--target" => {
                target = TargetSpec::parse(next_arg(args, &mut i, a)?, true)?;
            }
            "--threads" => {
                let n = parse_usize(next_arg(args, &mut i, a)?, "--threads")?;
                if n == 0 {
                    return Err("--threads must be >= 1".to_owned());
                }
                threads = Some(n);
            }
            "--compare-cc" => compare_cc = true,
            "--lazy" => lazy_bench = true,
            "--cc" => {
                let c = next_arg(args, &mut i, a)?;
                if c != "gcc" && c != "clang" {
                    return Err(format!("invalid --cc '{c}' (expected gcc or clang)"));
                }
                cc_override = Some(c.to_owned());
            }
            "--cc-funcs" => {
                cc_funcs = parse_usize(next_arg(args, &mut i, a)?, "--cc-funcs")?;
                if cc_funcs == 0 {
                    return Err("--cc-funcs must be >= 1".to_owned());
                }
            }
            _ => return Err(format!("unknown flag '{a}'")),
        }
        i += 1;
    }

    let targets = target.resolve()?;

    if guest_arch == GuestArch::Ppc32 {
        return run_bench_ppc32(size_mb, &targets, threads, compare_cc, lazy_bench);
    }

    println!("Quench Synthetic Benchmark (ARMv6K + Thumb-1 + VFPv2 corpus)");
    println!("============================================================");
    let target_bytes = size_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| format!("--size-mb {size_mb} overflows byte count"))?;
    let program = generate_synthetic_corpus(DEFAULT_BASE, target_bytes);
    let text_bytes = program.text.bytes.len();
    let text_hash = program.text.hash();
    let guest_mib = text_bytes as f64 / (1024.0 * 1024.0);

    let t_disc = Instant::now();
    let analysis = discover::analyze(&program);
    let disc_ms = t_disc.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Input guest size  : {guest_mib:.2} MiB ({text_bytes} bytes, {} seeds)",
        program.seeds.len()
    );
    println!(
        "Discovered funcs  : {} (analysis: {disc_ms:.2} ms, {:.2} MB/s)",
        analysis.functions.len(),
        (text_bytes as f64 / 1_000_000.0) / (disc_ms / 1000.0).max(1e-9)
    );
    println!();
    println!(
        "| Target | Entries | Discovery (ms) | Total Compile (ms) | Guest (MB/s) | Host (MB/s) | Output (MiB) | Ratio |"
    );
    println!(
        "|--------|--------:|---------------:|-------------------:|-------------:|------------:|-------------:|------:|"
    );

    for &host_arch in &targets {
        let options = CompileOptions {
            target: host_arch,
            fold_text_literals: true,
            emit_vfp_vectors: true,
            threads,
            ..CompileOptions::default()
        };
        let t_comp = Instant::now();
        let image = compile_program(0, text_hash, &program, &[], options, |_, _| {});
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        let secs = (comp_ms / 1000.0).max(1e-9);
        let out_bytes = image.code.len();
        let out_mib = out_bytes as f64 / (1024.0 * 1024.0);
        let guest_mbps = (text_bytes as f64 / 1_000_000.0) / secs;
        let host_mbps = (out_bytes as f64 / 1_000_000.0) / secs;
        let ratio = out_bytes as f64 / text_bytes as f64;
        println!(
            "| {host_arch:<6} | {:>7} | {disc_ms:>14.2} | {comp_ms:>18.2} | {guest_mbps:>12.2} | {host_mbps:>11.2} | {out_mib:>12.2} | {ratio:>4.2}x |",
            image.entries.len(),
        );
    }

    if compare_cc {
        println!();
        run_compare_cc(&targets, threads, cc_override.as_deref(), cc_funcs)?;
    }

    if lazy_bench {
        println!();
        run_lazy_bench(threads)?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal ARMv6K + Thumb-1 + VFPv2 encoder helpers
// ---------------------------------------------------------------------------

const COND_EQ: u32 = 0x0;
const COND_NE: u32 = 0x1;
const COND_GT: u32 = 0xC;
const COND_LE: u32 = 0xD;
const COND_AL: u32 = 0xE;

const OP_EOR: u32 = 0x1;
const OP_SUB: u32 = 0x2;
const OP_ADD: u32 = 0x4;
const OP_CMP: u32 = 0xA;
const OP_ORR: u32 = 0xC;
const OP_MOV: u32 = 0xD;

const SP: u32 = 13;
const LR: u32 = 14;
const PC: u32 = 15;

#[inline]
fn arm_dp_imm(cond: u32, op: u32, s: bool, rd: u32, rn: u32, imm8: u32, rot4: u32) -> u32 {
    (cond << 28)
        | (1 << 25)
        | (op << 21)
        | ((s as u32) << 20)
        | ((rn & 0xF) << 16)
        | ((rd & 0xF) << 12)
        | ((rot4 & 0xF) << 8)
        | (imm8 & 0xFF)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn arm_dp_reg(
    cond: u32,
    op: u32,
    s: bool,
    rd: u32,
    rn: u32,
    rm: u32,
    shift_type: u32,
    shift_imm: u32,
) -> u32 {
    (cond << 28)
        | (op << 21)
        | ((s as u32) << 20)
        | ((rn & 0xF) << 16)
        | ((rd & 0xF) << 12)
        | ((shift_imm & 0x1F) << 7)
        | ((shift_type & 3) << 5)
        | (rm & 0xF)
}

#[inline]
fn arm_mov_reg(cond: u32, rd: u32, rm: u32) -> u32 {
    arm_dp_reg(cond, OP_MOV, false, rd, 0, rm, 0, 0)
}

#[inline]
fn arm_mov_imm(cond: u32, rd: u32, imm8: u32) -> u32 {
    arm_dp_imm(cond, OP_MOV, false, rd, 0, imm8, 0)
}

#[inline]
fn arm_add_imm(cond: u32, s: bool, rd: u32, rn: u32, imm8: u32) -> u32 {
    arm_dp_imm(cond, OP_ADD, s, rd, rn, imm8, 0)
}

#[inline]
fn arm_sub_imm(cond: u32, s: bool, rd: u32, rn: u32, imm8: u32) -> u32 {
    arm_dp_imm(cond, OP_SUB, s, rd, rn, imm8, 0)
}

#[inline]
fn arm_cmp_imm(cond: u32, rn: u32, imm8: u32) -> u32 {
    arm_dp_imm(cond, OP_CMP, true, 0, rn, imm8, 0)
}

#[inline]
fn arm_add_reg(cond: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    arm_dp_reg(cond, OP_ADD, false, rd, rn, rm, 0, 0)
}

#[inline]
fn arm_eor_reg(cond: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    arm_dp_reg(cond, OP_EOR, false, rd, rn, rm, 0, 0)
}

#[inline]
fn arm_orr_reg(cond: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    arm_dp_reg(cond, OP_ORR, false, rd, rn, rm, 0, 0)
}

#[inline]
fn arm_mul(cond: u32, rd: u32, rm: u32, rs: u32) -> u32 {
    (cond << 28) | ((rd & 0xF) << 16) | ((rs & 0xF) << 8) | 0x90 | (rm & 0xF)
}

#[inline]
fn arm_ldr_imm(cond: u32, rd: u32, rn: u32, off: i32) -> u32 {
    let u = u32::from(off >= 0);
    let abs = off.unsigned_abs();
    debug_assert!(abs < 4096);
    (cond << 28) | 0x0510_0000 | (u << 23) | ((rn & 0xF) << 16) | ((rd & 0xF) << 12) | abs
}

#[inline]
fn arm_str_imm(cond: u32, rd: u32, rn: u32, off: i32) -> u32 {
    let u = u32::from(off >= 0);
    let abs = off.unsigned_abs();
    debug_assert!(abs < 4096);
    (cond << 28) | 0x0500_0000 | (u << 23) | ((rn & 0xF) << 16) | ((rd & 0xF) << 12) | abs
}

#[cfg(not(target_os = "horizon"))]
#[inline]
fn arm_ldr_post_inc(cond: u32, rd: u32, rn: u32, inc: u32) -> u32 {
    debug_assert!(inc < 4096);
    (cond << 28) | 0x0490_0000 | ((rn & 0xF) << 16) | ((rd & 0xF) << 12) | inc
}

#[inline]
fn arm_push(cond: u32, reglist: u32) -> u32 {
    (cond << 28) | 0x092D_0000 | (reglist & 0xFFFF)
}

#[inline]
fn arm_pop(cond: u32, reglist: u32) -> u32 {
    (cond << 28) | 0x08BD_0000 | (reglist & 0xFFFF)
}

#[inline]
fn arm_branch(cond: u32, link: bool, from_addr: u32, target_addr: u32) -> u32 {
    let diff = target_addr.wrapping_sub(from_addr.wrapping_add(8)) as i32;
    debug_assert_eq!(diff & 3, 0);
    let imm24 = ((diff >> 2) as u32) & 0x00FF_FFFF;
    (cond << 28) | (0b101 << 25) | ((link as u32) << 24) | imm24
}

#[inline]
fn arm_bx(cond: u32, rm: u32) -> u32 {
    (cond << 28) | 0x012F_FF10 | (rm & 0xF)
}

#[inline]
fn arm_ldr_pc_lit(rd: u32, from_addr: u32, lit_addr: u32) -> u32 {
    let off = lit_addr.wrapping_sub(from_addr.wrapping_add(8)) as i32;
    arm_ldr_imm(COND_AL, rd, PC, off)
}

#[inline]
fn vfp_dp_s(base: u32, sd: u32, sn: u32, sm: u32) -> u32 {
    let vd = sd >> 1;
    let d = sd & 1;
    let vn = sn >> 1;
    let n = sn & 1;
    let vm = sm >> 1;
    let m = sm & 1;
    (COND_AL << 28)
        | base
        | (d << 22)
        | (vn << 16)
        | (vd << 12)
        | (0xA << 8)
        | (n << 7)
        | (m << 5)
        | vm
}

#[inline]
fn vfp_vmla_s(sd: u32, sn: u32, sm: u32) -> u32 {
    vfp_dp_s(0x0E00_0000, sd, sn, sm)
}

#[inline]
fn vfp_vmul_s(sd: u32, sn: u32, sm: u32) -> u32 {
    vfp_dp_s(0x0E20_0000, sd, sn, sm)
}

#[inline]
fn vfp_vadd_s(sd: u32, sn: u32, sm: u32) -> u32 {
    vfp_dp_s(0x0E30_0000, sd, sn, sm)
}

#[inline]
fn vfp_vsub_s(sd: u32, sn: u32, sm: u32) -> u32 {
    vfp_dp_s(0x0E30_0040, sd, sn, sm)
}

#[cfg(not(target_os = "horizon"))]
#[inline]
fn vfp_vmov_s(sd: u32, sm: u32) -> u32 {
    let vd = sd >> 1;
    let d = sd & 1;
    let vm = sm >> 1;
    let m = sm & 1;
    (COND_AL << 28) | 0x0EB0_0A40 | (d << 22) | (vd << 12) | (m << 5) | vm
}

#[cfg(not(target_os = "horizon"))]
#[inline]
fn vfp_vldmia_s(rn: u32, first_s: u32, count: u32) -> u32 {
    let vd = first_s >> 1;
    let d = first_s & 1;
    (COND_AL << 28)
        | 0x0C90_0A00
        | (d << 22)
        | ((rn & 0xF) << 16)
        | (vd << 12)
        | (count & 0xFF)
}

#[inline]
fn vfp_vldr_s(sd: u32, rn: u32, off_bytes: i32) -> u32 {
    let vd = sd >> 1;
    let d = sd & 1;
    let u = u32::from(off_bytes >= 0);
    let imm8 = (off_bytes.unsigned_abs()) / 4;
    debug_assert!(off_bytes & 3 == 0 && imm8 < 256);
    (COND_AL << 28) | 0x0D10_0A00 | (u << 23) | (d << 22) | ((rn & 0xF) << 16) | (vd << 12) | imm8
}

#[inline]
fn vfp_vstr_s(sd: u32, rn: u32, off_bytes: i32) -> u32 {
    let vd = sd >> 1;
    let d = sd & 1;
    let u = u32::from(off_bytes >= 0);
    let imm8 = (off_bytes.unsigned_abs()) / 4;
    debug_assert!(off_bytes & 3 == 0 && imm8 < 256);
    (COND_AL << 28) | 0x0D00_0A00 | (u << 23) | (d << 22) | ((rn & 0xF) << 16) | (vd << 12) | imm8
}

#[inline]
fn vfp_vmov_r_s(rt: u32, sn: u32) -> u32 {
    let vn = sn >> 1;
    let n = sn & 1;
    (COND_AL << 28) | 0x0E10_0A10 | (vn << 16) | ((rt & 0xF) << 12) | (n << 7)
}

// Thumb-1 helpers (16-bit)
#[inline]
fn t_push_r4_lr() -> u16 {
    0xB510
}
#[inline]
fn t_pop_r4_pc() -> u16 {
    0xBD10
}
#[inline]
fn t_movs_imm(rd: u16, imm8: u16) -> u16 {
    0x2000 | (rd << 8) | (imm8 & 0xFF)
}
#[inline]
fn t_adds_imm(rd: u16, imm8: u16) -> u16 {
    0x3000 | (rd << 8) | (imm8 & 0xFF)
}
#[inline]
fn t_subs_imm(rd: u16, imm8: u16) -> u16 {
    0x3800 | (rd << 8) | (imm8 & 0xFF)
}
#[inline]
fn t_cmp_imm(rn: u16, imm8: u16) -> u16 {
    0x2800 | (rn << 8) | (imm8 & 0xFF)
}
#[inline]
fn t_lsls_imm(rd: u16, rm: u16, imm5: u16) -> u16 {
    ((imm5 & 31) << 6) | (rm << 3) | rd
}
#[inline]
fn t_lsrs_imm(rd: u16, rm: u16, imm5: u16) -> u16 {
    0x0800 | ((imm5 & 31) << 6) | (rm << 3) | rd
}
#[inline]
fn t_adds_reg(rd: u16, rn: u16, rm: u16) -> u16 {
    0x1800 | (rm << 6) | (rn << 3) | rd
}
#[inline]
fn t_eors(rd: u16, rm: u16) -> u16 {
    0x4040 | (rm << 3) | rd
}
#[inline]
fn t_bne(from_addr: u32, target_addr: u32) -> u16 {
    let off = target_addr.wrapping_sub(from_addr.wrapping_add(4)) as i32;
    0xD100 | (((off >> 1) as u16) & 0xFF)
}
#[inline]
fn t_nop() -> u16 {
    0x46C0
}

struct CodeBuilder {
    base: u32,
    bytes: Vec<u8>,
}

impl CodeBuilder {
    fn new(base: u32, cap: usize) -> Self {
        Self {
            base,
            bytes: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn here(&self) -> u32 {
        self.base.wrapping_add(self.bytes.len() as u32)
    }

    #[inline]
    fn emit32(&mut self, word: u32) {
        self.bytes.extend_from_slice(&word.to_le_bytes());
    }

    #[inline]
    fn emit16(&mut self, half: u16) {
        self.bytes.extend_from_slice(&half.to_le_bytes());
    }

    #[inline]
    fn align4(&mut self) {
        if self.bytes.len() & 2 != 0 {
            self.emit16(t_nop());
        }
    }
}

// ---------------------------------------------------------------------------
// Synthetic multi-function ARM32 + Thumb-1 + VFPv2 corpus generator
// ---------------------------------------------------------------------------

fn emit_synthetic_function(
    b: &mut CodeBuilder,
    seeds: &mut Vec<(u32, SeedSource)>,
    arm_fn_addrs: &mut Vec<u32>,
    idx: u32,
) {
    b.align4();
    let fn_addr = b.here();
    let src = if idx == 0 {
        SeedSource::Entry
    } else {
        SeedSource::Hint
    };
    match idx % 6 {
        0 => {
            // ARM32 ALU loop + literal pool
            seeds.push((fn_addr, src));
            arm_fn_addrs.push(fn_addr);
            let lit_off_pos = b.bytes.len();
            let lit_pc = b.here();
            b.emit32(0); // patched below
            b.emit32(arm_mov_imm(COND_AL, 2, (idx & 0xFF) | 1));
            b.emit32(arm_mov_reg(COND_AL, 3, 0));
            let loop_addr = b.here();
            b.emit32(arm_dp_reg(COND_AL, OP_EOR, false, 3, 3, 3, 1, 7 + (idx % 9)));
            b.emit32(arm_mul(COND_AL, 12, 3, 1));
            b.emit32(arm_add_reg(COND_AL, 3, 12, 2));
            b.emit32(arm_sub_imm(COND_AL, true, 2, 2, 1));
            b.emit32(arm_branch(COND_NE, false, b.here(), loop_addr));
            b.emit32(arm_mov_reg(COND_AL, 0, 3));
            b.emit32(arm_bx(COND_AL, LR));
            let lit_addr = b.here();
            b.emit32(0x0100_0193u32.wrapping_add(idx.wrapping_mul(0x101)));
            let ldr = arm_ldr_pc_lit(1, lit_pc, lit_addr);
            b.bytes[lit_off_pos..lit_off_pos + 4].copy_from_slice(&ldr.to_le_bytes());
        }
        1 => {
            // ARM32 conditional diamond + memory loads/stores + push/pop
            seeds.push((fn_addr, src));
            arm_fn_addrs.push(fn_addr);
            b.emit32(arm_push(COND_AL, (1 << 4) | (1 << 5) | (1 << LR)));
            b.emit32(arm_ldr_imm(COND_AL, 4, 0, 0));
            b.emit32(arm_cmp_imm(COND_AL, 4, idx & 0x7F));
            let beq_pos = b.bytes.len();
            let beq_addr = b.here();
            b.emit32(0); // patched
            b.emit32(arm_ldr_imm(COND_AL, 5, 0, 4));
            b.emit32(arm_add_reg(COND_AL, 4, 4, 5));
            b.emit32(arm_str_imm(COND_AL, 4, 0, 8));
            let b_end_pos = b.bytes.len();
            let b_end_addr = b.here();
            b.emit32(0);
            let else_addr = b.here();
            b.emit32(arm_sub_imm(COND_AL, false, 4, 4, (idx & 0x3F) + 1));
            b.emit32(arm_eor_reg(COND_AL, 4, 4, 1));
            b.emit32(arm_str_imm(COND_AL, 4, 0, 12));
            let end_addr = b.here();
            b.emit32(arm_mov_reg(COND_AL, 0, 4));
            b.emit32(arm_pop(COND_AL, (1 << 4) | (1 << 5) | (1 << PC)));
            let beq = arm_branch(COND_EQ, false, beq_addr, else_addr);
            let b_end = arm_branch(COND_AL, false, b_end_addr, end_addr);
            b.bytes[beq_pos..beq_pos + 4].copy_from_slice(&beq.to_le_bytes());
            b.bytes[b_end_pos..b_end_pos + 4].copy_from_slice(&b_end.to_le_bytes());
        }
        2 => {
            // ARM32 direct BL caller (calls two recent ARM functions)
            seeds.push((fn_addr, src));
            arm_fn_addrs.push(fn_addr);
            b.emit32(arm_push(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << LR)));
            b.emit32(arm_mov_reg(COND_AL, 4, 0));
            if arm_fn_addrs.len() >= 3 {
                let t1 = arm_fn_addrs[arm_fn_addrs.len() - 2];
                let t2 = arm_fn_addrs[arm_fn_addrs.len() - 3];
                b.emit32(arm_branch(COND_AL, true, b.here(), t1));
                b.emit32(arm_mov_reg(COND_AL, 5, 0));
                b.emit32(arm_mov_reg(COND_AL, 0, 4));
                b.emit32(arm_branch(COND_AL, true, b.here(), t2));
                b.emit32(arm_eor_reg(COND_AL, 0, 0, 5));
            } else {
                b.emit32(arm_add_imm(COND_AL, false, 0, 4, 17));
            }
            b.emit32(arm_add_imm(COND_AL, false, 0, 0, idx & 0xFF));
            b.emit32(arm_pop(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << PC)));
        }
        3 => {
            // ARM32 VFPv2 scalar ops
            seeds.push((fn_addr, src));
            arm_fn_addrs.push(fn_addr);
            b.emit32(vfp_vldr_s(0, 0, 0));
            b.emit32(vfp_vldr_s(1, 0, 4));
            b.emit32(vfp_vldr_s(2, 0, 8));
            b.emit32(vfp_vldr_s(3, 0, 12));
            b.emit32(vfp_vmul_s(4, 0, 1));
            b.emit32(vfp_vmla_s(4, 2, 3));
            b.emit32(vfp_vadd_s(5, 4, 0));
            b.emit32(vfp_vsub_s(6, 5, 1));
            b.emit32(vfp_vstr_s(6, 0, 16));
            b.emit32(vfp_vmov_r_s(0, 6));
            b.emit32(arm_bx(COND_AL, LR));
        }
        4 => {
            // Thumb-1 helper function (seed flagged with bit 0 = 1)
            seeds.push((fn_addr | 1, src));
            b.emit16(t_push_r4_lr());
            b.emit16(t_movs_imm(4, ((idx & 0x1F) + 4) as u16));
            b.emit16(t_movs_imm(1, (idx & 0x7F) as u16));
            let loop_addr = b.here();
            b.emit16(t_lsls_imm(2, 0, 3));
            b.emit16(t_lsrs_imm(3, 0, 5));
            b.emit16(t_eors(2, 3));
            b.emit16(t_adds_reg(0, 0, 2));
            b.emit16(t_eors(0, 1));
            b.emit16(t_adds_imm(1, 7));
            b.emit16(t_subs_imm(4, 1));
            b.emit16(t_cmp_imm(4, 0));
            b.emit16(t_bne(b.here(), loop_addr));
            b.emit16(t_pop_r4_pc());
            b.align4();
        }
        _ => {
            // ARM32 stack-frame + conditional ALU + field updates
            seeds.push((fn_addr, src));
            arm_fn_addrs.push(fn_addr);
            b.emit32(arm_push(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << LR)));
            b.emit32(arm_sub_imm(COND_AL, false, SP, SP, 16));
            b.emit32(arm_str_imm(COND_AL, 0, SP, 0));
            b.emit32(arm_str_imm(COND_AL, 1, SP, 4));
            b.emit32(arm_ldr_imm(COND_AL, 4, SP, 0));
            b.emit32(arm_ldr_imm(COND_AL, 5, SP, 4));
            b.emit32(arm_dp_reg(COND_AL, OP_ADD, false, 6, 4, 5, 0, 2));
            b.emit32(arm_cmp_imm(COND_AL, 6, idx & 0xFF));
            b.emit32(arm_add_imm(COND_GT, false, 6, 6, 13));
            b.emit32(arm_sub_imm(COND_LE, false, 6, 6, 7));
            b.emit32(arm_orr_reg(COND_AL, 7, 6, 4));
            b.emit32(arm_str_imm(COND_AL, 7, SP, 8));
            b.emit32(arm_ldr_imm(COND_AL, 0, SP, 8));
            b.emit32(arm_add_imm(COND_AL, false, SP, SP, 16));
            b.emit32(arm_pop(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << PC)));
        }
    }
}

fn generate_synthetic_corpus(base: u32, target_bytes: usize) -> Program {
    let target_bytes = (target_bytes + 3) & !3;
    let mut b = CodeBuilder::new(base, target_bytes + 256);
    let mut seeds = Vec::with_capacity(target_bytes / 64);
    let mut arm_fn_addrs = Vec::with_capacity(target_bytes / 64);
    let mut idx: u32 = 0;

    while b.bytes.len() + 128 <= target_bytes {
        emit_synthetic_function(&mut b, &mut seeds, &mut arm_fn_addrs, idx);
        idx += 1;
    }

    while b.bytes.len() < target_bytes {
        b.emit32(arm_bx(COND_AL, LR));
    }

    Program::new(Segment::new(base, b.bytes), seeds)
}

#[cfg(not(target_os = "horizon"))]
fn generate_lazy_corpus(base: u32, func_count: usize) -> Program {
    let mut b = CodeBuilder::new(base, func_count * 64);
    let mut seeds = Vec::with_capacity(func_count);
    let mut arm_fn_addrs = Vec::with_capacity(func_count);
    for idx in 0..func_count as u32 {
        emit_synthetic_function(&mut b, &mut seeds, &mut arm_fn_addrs, idx);
    }
    Program::new(Segment::new(base, b.bytes), seeds)
}

// ---------------------------------------------------------------------------
// `--compare-cc`: compiler detection, temp dir guard, compile-time & exec benchmarks
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn create(prefix: &str) -> Result<Self, String> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..1024 {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("{prefix}_{pid}_{id}"));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(format!(
                        "failed to create temp dir '{}': {e}",
                        dir.display()
                    ));
                }
            }
        }
        Err(format!(
            "failed to create unique temp dir with prefix '{prefix}' after 1024 attempts"
        ))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn compiler_available(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
}

fn detect_compilers(preferred: Option<&str>) -> Result<(String, Option<String>), String> {
    if let Some(p) = preferred {
        if !compiler_available(p) {
            return Err(format!("requested C compiler '{p}' was not found on PATH"));
        }
        let other_name = if p == "gcc" { "clang" } else { "gcc" };
        let other = compiler_available(other_name).then(|| other_name.to_owned());
        return Ok((p.to_owned(), other));
    }
    let has_gcc = compiler_available("gcc");
    let has_clang = compiler_available("clang");
    match (has_gcc, has_clang) {
        (true, true) => Ok(("gcc".to_owned(), Some("clang".to_owned()))),
        (true, false) => Ok(("gcc".to_owned(), None)),
        (false, true) => Ok(("clang".to_owned(), None)),
        (false, false) => Err("neither 'gcc' nor 'clang' was found on PATH".to_owned()),
    }
}

fn shared_lib_ext() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "dylib"
    }
    #[cfg(target_os = "windows")]
    {
        "dll"
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        "so"
    }
}

fn invoke_cc_shared(cc: &str, opt: &str, src: &Path, out: &Path, extra: &[&str]) -> Result<f64, String> {
    let mut cmd = Command::new(cc);
    cmd.arg(opt);
    cmd.arg("-shared");
    #[cfg(unix)]
    cmd.arg("-fPIC");
    for arg in extra {
        cmd.arg(arg);
    }
    cmd.arg(src).arg("-o").arg(out);

    let t0 = Instant::now();
    let status = cmd
        .status()
        .map_err(|e| format!("failed to execute '{cc}': {e}"))?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !status.success() {
        return Err(format!("'{cc} {opt}' failed with status {status}"));
    }
    Ok(ms)
}

fn run_compare_cc(
    targets: &[HostArch],
    threads: Option<usize>,
    cc_override: Option<&str>,
    cc_funcs: usize,
) -> Result<(), String> {
    let (primary_cc, secondary_cc) = detect_compilers(cc_override)?;
    let tmp = TempDir::create("quench_cmp")?;

    println!("Compiler Comparison ({cc_funcs} functions, primary C compiler: {primary_cc})");
    println!("--------------------------------------------------------------------");

    // 1. Compile-time comparison (identical workload shape: N ARM32 functions vs N recomp-to-C functions)
    let (arm_prog, c_source) = generate_compare_cc_workload(DEFAULT_BASE, cc_funcs);
    let text_hash = arm_prog.text.hash();
    let c_path = tmp.path().join("compile_bench.c");
    fs::write(&c_path, c_source)
        .map_err(|e| format!("failed to write '{}': {e}", c_path.display()))?;

    let mut quench_rows: Vec<(String, f64, usize)> = Vec::new();
    for &host_arch in targets {
        let options = CompileOptions {
            target: host_arch,
            fold_text_literals: true,
            emit_vfp_vectors: true,
            threads,
            ..CompileOptions::default()
        };
        let t0 = Instant::now();
        let img = compile_program(0, text_hash, &arm_prog, &[], options, |_, _| {});
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        quench_rows.push((format!("quench ({host_arch})"), ms, img.code.len()));
    }

    let ext = shared_lib_ext();
    let so_o0 = tmp.path().join(format!("{primary_cc}_O0.{ext}"));
    let so_o2 = tmp.path().join(format!("{primary_cc}_O2.{ext}"));
    let cc_o0_ms = invoke_cc_shared(&primary_cc, "-O0", &c_path, &so_o0, &[])?;
    let cc_o0_size = fs::metadata(&so_o0).map(|m| m.len() as usize).unwrap_or(0);
    let cc_o2_ms = invoke_cc_shared(&primary_cc, "-O2", &c_path, &so_o2, &[])?;
    let cc_o2_size = fs::metadata(&so_o2).map(|m| m.len() as usize).unwrap_or(0);

    let mut other_row = None;
    if let Some(ref other) = secondary_cc {
        let so_other = tmp.path().join(format!("{other}_O2.{ext}"));
        let ms = invoke_cc_shared(other, "-O2", &c_path, &so_other, &[])?;
        let size = fs::metadata(&so_other).map(|m| m.len() as usize).unwrap_or(0);
        other_row = Some((format!("{other} -O2"), ms, size));
    }

    println!();
    println!("### Compile Time ({cc_funcs} ARM32 / recomp-to-C functions)");
    println!();
    println!(
        "| Compiler | Time (ms) | Funcs/sec | Output (KiB) | vs {primary_cc} -O0 | vs {primary_cc} -O2 |"
    );
    println!(
        "|----------|----------:|----------:|-------------:|-----------:|-----------:|"
    );
    for (label, ms, bytes) in &quench_rows {
        let fps = cc_funcs as f64 / (ms / 1000.0).max(1e-9);
        let sp0 = cc_o0_ms / ms.max(1e-9);
        let sp2 = cc_o2_ms / ms.max(1e-9);
        println!(
            "| {label:<24} | {ms:>9.2} | {fps:>9.0} | {:>12.1} | {sp0:>9.1}x | {sp2:>9.1}x |",
            *bytes as f64 / 1024.0
        );
    }
    let fps0 = cc_funcs as f64 / (cc_o0_ms / 1000.0).max(1e-9);
    println!(
        "| {:<24} | {cc_o0_ms:>9.2} | {fps0:>9.0} | {:>12.1} | {:>10} | {:>10} |",
        format!("{primary_cc} -O0"),
        cc_o0_size as f64 / 1024.0,
        "1.0x",
        format!("{:.2}x", cc_o2_ms / cc_o0_ms.max(1e-9)),
    );
    let fps2 = cc_funcs as f64 / (cc_o2_ms / 1000.0).max(1e-9);
    println!(
        "| {:<24} | {cc_o2_ms:>9.2} | {fps2:>9.0} | {:>12.1} | {:>10} | {:>10} |",
        format!("{primary_cc} -O2"),
        cc_o2_size as f64 / 1024.0,
        format!("{:.2}x", cc_o0_ms / cc_o2_ms.max(1e-9)),
        "1.0x",
    );
    if let Some((label, ms, bytes)) = other_row {
        let fps = cc_funcs as f64 / (ms / 1000.0).max(1e-9);
        println!(
            "| {label:<24} | {ms:>9.2} | {fps:>9.0} | {:>12.1} | {:>9.2}x | {:>9.2}x |",
            bytes as f64 / 1024.0,
            cc_o0_ms / ms.max(1e-9),
            cc_o2_ms / ms.max(1e-9),
        );
    }
    println!();
    println!(
        "Note: Quench compiles in-memory directly to machine code; {primary_cc} timings include driver, assembler, linker, and `-shared` disk I/O."
    );

    // 2. Execution-speed comparison (native host only, Unix dlopen)
    println!();
    run_exec_compare(tmp.path(), &primary_cc, threads)
}

fn generate_compare_cc_workload(base: u32, count: usize) -> (Program, String) {
    let mut b = CodeBuilder::new(base, count * 96);
    let mut seeds = Vec::with_capacity(count);
    let mut addrs = Vec::with_capacity(count);

    let mut c = String::with_capacity(count * 512 + 2048);
    c.push_str(
        r#"#include <stdint.h>
#include <stddef.h>

typedef struct Arm32Context Arm32Context;
typedef struct Arm32Host {
    uint8_t  (*read8)(Arm32Context*, uint32_t);
    uint16_t (*read16)(Arm32Context*, uint32_t);
    uint32_t (*read32)(Arm32Context*, uint32_t);
    void     (*write8)(Arm32Context*, uint32_t, uint8_t);
    void     (*write16)(Arm32Context*, uint32_t, uint16_t);
    void     (*write32)(Arm32Context*, uint32_t, uint32_t);
    void     (*interpret)(Arm32Context*, uint32_t, uint32_t);
    void*    (*lookup)(Arm32Context*, uint32_t);
} Arm32Host;

struct Arm32Context {
    uint32_t r[16];
    uint8_t n, z, c, v, q, thumb, ge, exclusive;
    int32_t budget;
    uint32_t exit, svc, depth, exclusive_address, tls;
    uint8_t * const *read_pages;
    uint8_t * const *write_pages;
    uint32_t *vfp;
    uint32_t *fpscr;
    const Arm32Host *host;
    void *user;
};

static inline uint32_t mem_read32(Arm32Context *ctx, uint32_t addr) {
    uint8_t *p = ctx->read_pages[addr >> 12];
    uint32_t off = addr & 0xFFFu;
    if (p && off <= 0xFFCu) {
        uint32_t v;
        __builtin_memcpy(&v, p + off, 4);
        return v;
    }
    return ctx->host->read32(ctx, addr);
}

static inline void mem_write32(Arm32Context *ctx, uint32_t addr, uint32_t val) {
    uint8_t *p = ctx->write_pages[addr >> 12];
    uint32_t off = addr & 0xFFFu;
    if (p && off <= 0xFFCu) {
        __builtin_memcpy(p + off, &val, 4);
    } else {
        ctx->host->write32(ctx, addr, val);
    }
}

"#,
    );

    for i in 0..count {
        let idx = i as u32;
        let k = 0x0100_0193u32.wrapping_add(idx.wrapping_mul(0x0010_0001));
        let shift = (idx % 13) + 1;
        let threshold = (idx & 0x3F) + 3;
        let iters = (idx & 7) + 4;
        let has_callee = i >= 1 && i % 4 == 3;
        let callee_idx = i.saturating_sub(1);

        // ARM32 function
        let fn_addr = b.here();
        seeds.push((fn_addr, if i == 0 { SeedSource::Entry } else { SeedSource::Hint }));
        addrs.push(fn_addr);

        let lit_off_pos = b.bytes.len();
        let lit_pc = b.here();
        b.emit32(0); // patched: LDR r2, [pc, #lit]
        b.emit32(arm_push(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << LR)));
        b.emit32(arm_mov_reg(COND_AL, 4, 0));
        b.emit32(arm_mov_reg(COND_AL, 5, 1));
        b.emit32(arm_mov_imm(COND_AL, 6, iters));
        let loop_addr = b.here();
        b.emit32(arm_dp_reg(COND_AL, OP_EOR, false, 4, 4, 4, 1, shift));
        b.emit32(arm_mul(COND_AL, 12, 4, 2));
        b.emit32(arm_add_reg(COND_AL, 4, 12, 5));
        b.emit32(arm_cmp_imm(COND_AL, 6, threshold));
        b.emit32(arm_add_imm(COND_GT, false, 4, 4, 11));
        b.emit32(arm_sub_imm(COND_LE, false, 4, 4, 5));
        b.emit32(arm_str_imm(COND_AL, 4, SP, -4));
        b.emit32(arm_ldr_imm(COND_AL, 5, SP, -4));
        b.emit32(arm_sub_imm(COND_AL, true, 6, 6, 1));
        b.emit32(arm_branch(COND_NE, false, b.here(), loop_addr));
        if has_callee {
            b.emit32(arm_mov_reg(COND_AL, 0, 4));
            b.emit32(arm_mov_reg(COND_AL, 1, 5));
            b.emit32(arm_branch(COND_AL, true, b.here(), addrs[callee_idx]));
            b.emit32(arm_eor_reg(COND_AL, 4, 4, 0));
        }
        b.emit32(arm_mov_reg(COND_AL, 0, 4));
        b.emit32(arm_pop(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << PC)));
        let lit_addr = b.here();
        b.emit32(k);
        let ldr = arm_ldr_pc_lit(2, lit_pc, lit_addr);
        b.bytes[lit_off_pos..lit_off_pos + 4].copy_from_slice(&ldr.to_le_bytes());

        // Matching recomp-to-C function
        let callee_block = if has_callee {
            format!(
                "    ctx->r[0] = r4; ctx->r[1] = r5; ctx->depth++;\n    if (ctx->depth <= 2048u) {{ fn_{callee_idx}(ctx); r4 ^= ctx->r[0]; }}\n    ctx->depth--;\n"
            )
        } else {
            String::new()
        };
        c.push_str(&format!(
            "__attribute__((noinline)) void fn_{i}(Arm32Context *ctx) {{\n\
             \x20   uint32_t r2 = 0x{k:08X}u;\n\
             \x20   uint32_t r4 = ctx->r[0], r5 = ctx->r[1], r6 = {iters}u;\n\
             \x20   uint32_t sp = ctx->r[13];\n\
             \x20   do {{\n\
             \x20       r4 ^= (r4 >> {shift}u);\n\
             \x20       r4 = (r4 * r2) + r5;\n\
             \x20       if ((int32_t)r6 > (int32_t){threshold}u) r4 += 11u; else r4 -= 5u;\n\
             \x20       mem_write32(ctx, sp - 4u, r4);\n\
             \x20       r5 = mem_read32(ctx, sp - 4u);\n\
             \x20       r6--;\n\
             \x20   }} while (r6 != 0u);\n\
             {callee_block}\
             \x20   ctx->r[0] = r4;\n\
             }}\n\n"
        ));
    }

    c.push_str("typedef void (*bench_fn_t)(Arm32Context*);\n");
    c.push_str(&format!(
        "const bench_fn_t quench_bench_table[{count}] = {{\n"
    ));
    for i in 0..count {
        c.push_str(&format!("    fn_{i},\n"));
    }
    c.push_str("};\n");

    (Program::new(Segment::new(base, b.bytes), seeds), c)
}

// ---------------------------------------------------------------------------
// Kernel execution benchmark (Native C -O2/-O3 vs Recomp-to-C -O2 vs Quench)
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn exec_bench_c_source() -> &'static str {
    r#"#include <stdint.h>
#include <stddef.h>

typedef struct Arm32Context Arm32Context;
typedef struct Arm32Host {
    uint8_t  (*read8)(Arm32Context*, uint32_t);
    uint16_t (*read16)(Arm32Context*, uint32_t);
    uint32_t (*read32)(Arm32Context*, uint32_t);
    void     (*write8)(Arm32Context*, uint32_t, uint8_t);
    void     (*write16)(Arm32Context*, uint32_t, uint16_t);
    void     (*write32)(Arm32Context*, uint32_t, uint32_t);
    void     (*interpret)(Arm32Context*, uint32_t, uint32_t);
    void*    (*lookup)(Arm32Context*, uint32_t);
} Arm32Host;

struct Arm32Context {
    uint32_t r[16];
    uint8_t n, z, c, v, q, thumb, ge, exclusive;
    int32_t budget;
    uint32_t exit, svc, depth, exclusive_address, tls;
    uint8_t * const *read_pages;
    uint8_t * const *write_pages;
    uint32_t *vfp;
    uint32_t *fpscr;
    const Arm32Host *host;
    void *user;
};

static inline uint32_t mem_read32(Arm32Context *ctx, uint32_t addr) {
    uint8_t *p = ctx->read_pages[addr >> 12];
    uint32_t off = addr & 0xFFFu;
    if (p && off <= 0xFFCu) {
        uint32_t v;
        __builtin_memcpy(&v, p + off, 4);
        return v;
    }
    return ctx->host->read32(ctx, addr);
}

static inline void mem_write32(Arm32Context *ctx, uint32_t addr, uint32_t val) {
    uint8_t *p = ctx->write_pages[addr >> 12];
    uint32_t off = addr & 0xFFFu;
    if (p && off <= 0xFFCu) {
        __builtin_memcpy(p + off, &val, 4);
    } else {
        ctx->host->write32(ctx, addr, val);
    }
}

static inline float bits_to_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t f32_to_bits(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}

/* ---- Native C kernels ---- */

__attribute__((noinline))
uint32_t native_alu_mix(uint32_t iters, uint32_t seed) {
    uint32_t h = seed;
    const uint32_t prime = 0x01000193u;
    for (uint32_t i = iters; i != 0u; i--) {
        h ^= h >> 13;
        h *= prime;
        h += (h << 5) ^ i;
    }
    return h;
}

__attribute__((noinline))
uint32_t native_fib(uint32_t n) {
    if (n <= 1u) return n;
    return native_fib(n - 1u) + native_fib(n - 2u);
}

__attribute__((noinline))
uint32_t native_mem_sum(const uint32_t *ptr, uint32_t words, uint32_t reps) {
    uint32_t sum = 0u;
    for (uint32_t r = 0u; r < reps; r++) {
        for (uint32_t i = 0u; i < words; i++) {
            sum += ptr[i];
        }
    }
    return sum;
}

__attribute__((noinline))
uint32_t native_matvec(const float *m, const float *v_in, uint32_t reps) {
    float v0 = v_in[0], v1 = v_in[1], v2 = v_in[2], v3 = v_in[3];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t r = 0u; r < reps; r++) {
        float o0 = ((m[0] * v0) + (m[1] * v1)) + (m[2] * v2) + (m[3] * v3);
        float o1 = ((m[4] * v0) + (m[5] * v1)) + (m[6] * v2) + (m[7] * v3);
        float o2 = ((m[8] * v0) + (m[9] * v1)) + (m[10] * v2) + (m[11] * v3);
        float o3 = ((m[12] * v0) + (m[13] * v1)) + (m[14] * v2) + (m[15] * v3);
        v0 = o0; v1 = o1; v2 = o2; v3 = o3;
        a0 += o0; a1 += o1; a2 += o2; a3 += o3;
    }
    return f32_to_bits(a0) ^ f32_to_bits(a1) ^ f32_to_bits(a2) ^ f32_to_bits(a3);
}

/* ---- 3dsrecomp-style Recomp-to-C kernels ---- */

__attribute__((noinline))
void recomp_alu_mix(Arm32Context *ctx) {
    uint32_t r0 = ctx->r[0];
    uint32_t r3 = ctx->r[1];
    uint32_t r2 = 0x01000193u;
    while (r0 != 0u) {
        r3 ^= r3 >> 13;
        uint32_t r1 = r3 * r2;
        r3 = r1 + (r0 ^ (r1 << 5));
        r0--;
    }
    ctx->r[0] = r3;
}

__attribute__((noinline))
void recomp_fib(Arm32Context *ctx) {
    if (ctx->r[0] <= 1u) return;
    uint32_t sp = ctx->r[13] - 16u;
    mem_write32(ctx, sp + 0u, ctx->r[4]);
    mem_write32(ctx, sp + 4u, ctx->r[5]);
    mem_write32(ctx, sp + 8u, ctx->r[6]);
    mem_write32(ctx, sp + 12u, ctx->r[14]);
    ctx->r[13] = sp;
    ctx->r[4] = ctx->r[0];
    ctx->r[0] = ctx->r[4] - 1u;
    ctx->depth++;
    if (ctx->depth <= 2048u) recomp_fib(ctx);
    ctx->depth--;
    ctx->r[5] = ctx->r[0];
    ctx->r[0] = ctx->r[4] - 2u;
    ctx->depth++;
    if (ctx->depth <= 2048u) recomp_fib(ctx);
    ctx->depth--;
    ctx->r[0] = ctx->r[5] + ctx->r[0];
    sp = ctx->r[13];
    ctx->r[4] = mem_read32(ctx, sp + 0u);
    ctx->r[5] = mem_read32(ctx, sp + 4u);
    ctx->r[6] = mem_read32(ctx, sp + 8u);
    ctx->r[14] = mem_read32(ctx, sp + 12u);
    ctx->r[13] = sp + 16u;
}

__attribute__((noinline))
void recomp_mem_sum(Arm32Context *ctx) {
    uint32_t base = ctx->r[0];
    uint32_t words = ctx->r[1];
    uint32_t reps = ctx->r[2];
    uint32_t sum = 0u;
    for (uint32_t r = 0u; r < reps; r++) {
        uint32_t addr = base;
        for (uint32_t i = 0u; i < words; i++) {
            sum += mem_read32(ctx, addr);
            addr += 4u;
        }
    }
    ctx->r[0] = sum;
}

__attribute__((noinline))
void recomp_matvec(Arm32Context *ctx) {
    uint32_t mat_addr = ctx->r[0];
    uint32_t vec_addr = ctx->r[1];
    uint32_t reps = ctx->r[2];
    for (uint32_t i = 0u; i < 16u; i++) {
        ctx->vfp[i] = mem_read32(ctx, mat_addr + i * 4u);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        ctx->vfp[16u + i] = mem_read32(ctx, vec_addr + i * 4u);
        ctx->vfp[20u + i] = mem_read32(ctx, vec_addr + 16u + i * 4u);
    }
    for (uint32_t r = 0u; r < reps; r++) {
        float v0 = bits_to_f32(ctx->vfp[16]);
        float v1 = bits_to_f32(ctx->vfp[17]);
        float v2 = bits_to_f32(ctx->vfp[18]);
        float v3 = bits_to_f32(ctx->vfp[19]);
        float o0 = ((bits_to_f32(ctx->vfp[0]) * v0) + (bits_to_f32(ctx->vfp[1]) * v1))
                 + (bits_to_f32(ctx->vfp[2]) * v2) + (bits_to_f32(ctx->vfp[3]) * v3);
        float o1 = ((bits_to_f32(ctx->vfp[4]) * v0) + (bits_to_f32(ctx->vfp[5]) * v1))
                 + (bits_to_f32(ctx->vfp[6]) * v2) + (bits_to_f32(ctx->vfp[7]) * v3);
        float o2 = ((bits_to_f32(ctx->vfp[8]) * v0) + (bits_to_f32(ctx->vfp[9]) * v1))
                 + (bits_to_f32(ctx->vfp[10]) * v2) + (bits_to_f32(ctx->vfp[11]) * v3);
        float o3 = ((bits_to_f32(ctx->vfp[12]) * v0) + (bits_to_f32(ctx->vfp[13]) * v1))
                 + (bits_to_f32(ctx->vfp[14]) * v2) + (bits_to_f32(ctx->vfp[15]) * v3);
        ctx->vfp[16] = f32_to_bits(o0);
        ctx->vfp[17] = f32_to_bits(o1);
        ctx->vfp[18] = f32_to_bits(o2);
        ctx->vfp[19] = f32_to_bits(o3);
        ctx->vfp[20] = f32_to_bits(bits_to_f32(ctx->vfp[20]) + o0);
        ctx->vfp[21] = f32_to_bits(bits_to_f32(ctx->vfp[21]) + o1);
        ctx->vfp[22] = f32_to_bits(bits_to_f32(ctx->vfp[22]) + o2);
        ctx->vfp[23] = f32_to_bits(bits_to_f32(ctx->vfp[23]) + o3);
    }
    ctx->r[0] = ctx->vfp[20] ^ ctx->vfp[21] ^ ctx->vfp[22] ^ ctx->vfp[23];
}
"#
}

#[cfg(not(target_os = "horizon"))]
/// Builds the 4 real hand-assembled ARMv6K + VFPv2 benchmark kernels.
/// Returns `(program, [alu_addr, fib_addr, mem_addr, matvec_addr])`.
fn build_exec_bench_arm32(base: u32) -> (Program, [u32; 4]) {
    let mut b = CodeBuilder::new(base, 512);
    let mut seeds = Vec::with_capacity(4);

    // 1. ALU / FNV-style mix loop: r0 = iters, r1 = seed -> r0
    let alu_addr = b.here();
    seeds.push((alu_addr, SeedSource::Entry));
    let lit_pos = b.bytes.len();
    let lit_pc = b.here();
    b.emit32(0); // LDR r2, [pc, #lit_prime]
    b.emit32(arm_mov_reg(COND_AL, 3, 1)); // h = seed
    b.emit32(arm_cmp_imm(COND_AL, 0, 0));
    let alu_beq_pos = b.bytes.len();
    let alu_beq_addr = b.here();
    b.emit32(0); // BEQ done
    let alu_loop = b.here();
    b.emit32(arm_dp_reg(COND_AL, OP_EOR, false, 3, 3, 3, 1, 13)); // h ^= h >> 13
    b.emit32(arm_mul(COND_AL, 1, 3, 2)); // r1 = h * prime
    b.emit32(arm_dp_reg(COND_AL, OP_EOR, false, 3, 0, 1, 0, 5)); // r3 = i ^ (r1 << 5)
    b.emit32(arm_add_reg(COND_AL, 3, 1, 3)); // h = r1 + r3
    b.emit32(arm_sub_imm(COND_AL, true, 0, 0, 1)); // subs r0, r0, #1
    b.emit32(arm_branch(COND_NE, false, b.here(), alu_loop));
    let alu_done = b.here();
    b.emit32(arm_mov_reg(COND_AL, 0, 3));
    b.emit32(arm_bx(COND_AL, LR));
    let alu_lit = b.here();
    b.emit32(0x0100_0193);
    let ldr_lit = arm_ldr_pc_lit(2, lit_pc, alu_lit);
    let alu_beq = arm_branch(COND_EQ, false, alu_beq_addr, alu_done);
    b.bytes[lit_pos..lit_pos + 4].copy_from_slice(&ldr_lit.to_le_bytes());
    b.bytes[alu_beq_pos..alu_beq_pos + 4].copy_from_slice(&alu_beq.to_le_bytes());

    // 2. Recursive Fibonacci: r0 = n -> r0
    let fib_addr = b.here();
    seeds.push((fib_addr, SeedSource::Hint));
    b.emit32(arm_cmp_imm(COND_AL, 0, 1));
    b.emit32(arm_bx(COND_LE, LR));
    b.emit32(arm_push(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << LR)));
    b.emit32(arm_mov_reg(COND_AL, 4, 0));
    b.emit32(arm_sub_imm(COND_AL, false, 0, 4, 1));
    b.emit32(arm_branch(COND_AL, true, b.here(), fib_addr));
    b.emit32(arm_mov_reg(COND_AL, 5, 0));
    b.emit32(arm_sub_imm(COND_AL, false, 0, 4, 2));
    b.emit32(arm_branch(COND_AL, true, b.here(), fib_addr));
    b.emit32(arm_add_reg(COND_AL, 0, 5, 0));
    b.emit32(arm_pop(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << PC)));

    // 3. Page-table memory stride sum: r0 = base, r1 = words, r2 = reps -> r0
    let mem_addr = b.here();
    seeds.push((mem_addr, SeedSource::Hint));
    b.emit32(arm_push(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << LR)));
    b.emit32(arm_mov_imm(COND_AL, 3, 0)); // sum = 0
    b.emit32(arm_cmp_imm(COND_AL, 1, 0));
    let mem_w0_pos = b.bytes.len();
    let mem_w0_addr = b.here();
    b.emit32(0); // BEQ done
    let mem_outer = b.here();
    b.emit32(arm_cmp_imm(COND_AL, 2, 0));
    let mem_r0_pos = b.bytes.len();
    let mem_r0_addr = b.here();
    b.emit32(0); // BEQ done
    b.emit32(arm_mov_reg(COND_AL, 4, 0)); // ptr = base
    b.emit32(arm_mov_reg(COND_AL, 5, 1)); // i = words
    let mem_inner = b.here();
    b.emit32(arm_ldr_post_inc(COND_AL, 6, 4, 4)); // ldr r6, [r4], #4
    b.emit32(arm_add_reg(COND_AL, 3, 3, 6)); // sum += r6
    b.emit32(arm_sub_imm(COND_AL, true, 5, 5, 1)); // subs r5, r5, #1
    b.emit32(arm_branch(COND_NE, false, b.here(), mem_inner));
    b.emit32(arm_sub_imm(COND_AL, false, 2, 2, 1)); // sub r2, r2, #1
    b.emit32(arm_branch(COND_AL, false, b.here(), mem_outer));
    let mem_done = b.here();
    b.emit32(arm_mov_reg(COND_AL, 0, 3));
    b.emit32(arm_pop(COND_AL, (1 << 4) | (1 << 5) | (1 << 6) | (1 << PC)));
    let mem_w0 = arm_branch(COND_EQ, false, mem_w0_addr, mem_done);
    let mem_r0 = arm_branch(COND_EQ, false, mem_r0_addr, mem_done);
    b.bytes[mem_w0_pos..mem_w0_pos + 4].copy_from_slice(&mem_w0.to_le_bytes());
    b.bytes[mem_r0_pos..mem_r0_pos + 4].copy_from_slice(&mem_r0.to_le_bytes());

    // 4. VFPv2 4x4 matrix-vector multiply loop (1x body, matching Native C & Recomp-to-C):
    // r0 = mat_addr, r1 = vec_addr, r2 = reps -> r0
    // Layout at vec_addr: v[0..4] followed by 4 zero floats at vec_addr + 16.
    // s0..s15 = M, s16..s19 = v, s20..s23 = acc, s24..s27 = next v.
    let matvec_addr = b.here();
    seeds.push((matvec_addr, SeedSource::Hint));
    b.emit32(vfp_vldmia_s(0, 0, 16));
    b.emit32(vfp_vldmia_s(1, 16, 4));
    b.emit32(vfp_vldr_s(20, 1, 16));
    b.emit32(vfp_vldr_s(21, 1, 20));
    b.emit32(vfp_vldr_s(22, 1, 24));
    b.emit32(vfp_vldr_s(23, 1, 28));
    b.emit32(arm_cmp_imm(COND_AL, 2, 0));
    let mv_z0_pos = b.bytes.len();
    let mv_z0_addr = b.here();
    b.emit32(0); // BEQ done

    let mv_loop = b.here();
    for row in 0u32..4 {
        let dst = 24 + row;
        let m = row * 4;
        b.emit32(vfp_vmul_s(dst, m, 16));
        b.emit32(vfp_vmla_s(dst, m + 1, 17));
        b.emit32(vfp_vmla_s(dst, m + 2, 18));
        b.emit32(vfp_vmla_s(dst, m + 3, 19));
    }
    for row in 0u32..4 {
        b.emit32(vfp_vadd_s(20 + row, 20 + row, 24 + row));
    }
    for row in 0u32..4 {
        b.emit32(vfp_vmov_s(16 + row, 24 + row));
    }
    b.emit32(arm_sub_imm(COND_AL, true, 2, 2, 1));
    b.emit32(arm_branch(COND_NE, false, b.here(), mv_loop));

    let mv_done = b.here();
    b.emit32(vfp_vmov_r_s(0, 20));
    b.emit32(vfp_vmov_r_s(1, 21));
    b.emit32(arm_eor_reg(COND_AL, 0, 0, 1));
    b.emit32(vfp_vmov_r_s(1, 22));
    b.emit32(arm_eor_reg(COND_AL, 0, 0, 1));
    b.emit32(vfp_vmov_r_s(1, 23));
    b.emit32(arm_eor_reg(COND_AL, 0, 0, 1));
    b.emit32(arm_bx(COND_AL, LR));

    let mv_z0 = arm_branch(COND_EQ, false, mv_z0_addr, mv_done);
    b.bytes[mv_z0_pos..mv_z0_pos + 4].copy_from_slice(&mv_z0.to_le_bytes());

    (
        Program::new(Segment::new(base, b.bytes), seeds),
        [alu_addr, fib_addr, mem_addr, matvec_addr],
    )
}

#[cfg(unix)]
/// Builds the 2 Stage 2 IR targeted ARMv6K kernels:
/// 1. `upper_reg_loop`: FNV/shift-mix ALU loop using only unpinned upper GPRs `r5..r11`.
/// 2. `struct_pagetable_burst`: loads 8 contiguous `u32` fields and stores 8 contiguous
///    `u32` result fields off a single base pointer `r4` within one basic block.
///
/// Returns `(program, [upper_reg_addr, struct_burst_addr])`.
fn build_stage2_kernels_arm32(base: u32) -> (Program, [u32; 2]) {
    let mut b = CodeBuilder::new(base, 512);
    let mut seeds = Vec::with_capacity(2);

    // 1. upper_reg_loop: r0 = iters, r1 = seed -> r0
    // Inside the loop body, every value lives in unpinned upper GPRs r5..r11.
    let upper_addr = b.here();
    seeds.push((upper_addr, SeedSource::Entry));
    let upper_save = (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11);
    b.emit32(arm_push(COND_AL, upper_save | (1 << LR)));
    let lit_prime_pos = b.bytes.len();
    let lit_prime_pc = b.here();
    b.emit32(0); // LDR r7, [pc, #lit_prime]
    let lit_mix_pos = b.bytes.len();
    let lit_mix_pc = b.here();
    b.emit32(0); // LDR r10, [pc, #lit_mix]
    b.emit32(arm_mov_reg(COND_AL, 5, 0)); // r5 = i = iters
    b.emit32(arm_mov_reg(COND_AL, 6, 1)); // r6 = h = seed
    b.emit32(arm_mov_reg(COND_AL, 8, 1)); // r8 = s = seed
    b.emit32(arm_cmp_imm(COND_AL, 5, 0));
    let u_beq_pos = b.bytes.len();
    let u_beq_addr = b.here();
    b.emit32(0); // BEQ done
    let u_loop = b.here();
    b.emit32(arm_dp_reg(COND_AL, OP_EOR, false, 6, 6, 6, 1, 13)); // r6 ^= r6 >> 13
    b.emit32(arm_mul(COND_AL, 9, 6, 7)); // r9 = r6 * prime
    b.emit32(arm_dp_reg(COND_AL, OP_EOR, false, 11, 5, 9, 0, 5)); // r11 = r5 ^ (r9 << 5)
    b.emit32(arm_add_reg(COND_AL, 6, 9, 11)); // r6 = r9 + r11
    b.emit32(arm_dp_reg(COND_AL, OP_EOR, false, 8, 8, 6, 0, 7)); // r8 ^= r6 << 7
    b.emit32(arm_add_reg(COND_AL, 8, 8, 10)); // r8 += mix
    b.emit32(arm_dp_reg(COND_AL, OP_EOR, false, 6, 6, 8, 1, 11)); // r6 ^= r8 >> 11
    b.emit32(arm_sub_imm(COND_AL, true, 5, 5, 1)); // subs r5, r5, #1
    b.emit32(arm_branch(COND_NE, false, b.here(), u_loop));
    let u_done = b.here();
    b.emit32(arm_eor_reg(COND_AL, 0, 6, 8)); // r0 = r6 ^ r8
    b.emit32(arm_pop(COND_AL, upper_save | (1 << PC)));
    let lit_prime_addr = b.here();
    b.emit32(0x0100_0193);
    let lit_mix_addr = b.here();
    b.emit32(0x9E37_79B9);
    let ldr_prime = arm_ldr_pc_lit(7, lit_prime_pc, lit_prime_addr);
    let ldr_mix = arm_ldr_pc_lit(10, lit_mix_pc, lit_mix_addr);
    let u_beq = arm_branch(COND_EQ, false, u_beq_addr, u_done);
    b.bytes[lit_prime_pos..lit_prime_pos + 4].copy_from_slice(&ldr_prime.to_le_bytes());
    b.bytes[lit_mix_pos..lit_mix_pos + 4].copy_from_slice(&ldr_mix.to_le_bytes());
    b.bytes[u_beq_pos..u_beq_pos + 4].copy_from_slice(&u_beq.to_le_bytes());

    // 2. struct_pagetable_burst: r0 = base_addr, r1 = struct_count, r2 = reps -> r0
    // Reads [r4, #0..28] and writes [r4, #32..60] in one basic block off single base r4.
    let struct_addr = b.here();
    seeds.push((struct_addr, SeedSource::Hint));
    let struct_save =
        (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11)
            | (1 << 12);
    b.emit32(arm_push(COND_AL, struct_save | (1 << LR)));
    b.emit32(arm_mov_imm(COND_AL, 11, 0)); // checksum = 0
    b.emit32(arm_cmp_imm(COND_AL, 1, 0));
    let s_c0_pos = b.bytes.len();
    let s_c0_addr = b.here();
    b.emit32(0); // BEQ done
    b.emit32(arm_cmp_imm(COND_AL, 2, 0));
    let s_r0_pos = b.bytes.len();
    let s_r0_addr = b.here();
    b.emit32(0); // BEQ done

    let s_outer = b.here();
    b.emit32(arm_mov_reg(COND_AL, 4, 0)); // ptr = base_addr
    b.emit32(arm_mov_reg(COND_AL, 10, 1)); // rem = struct_count

    let s_inner = b.here();
    b.emit32(arm_ldr_imm(COND_AL, 5, 4, 0));
    b.emit32(arm_ldr_imm(COND_AL, 6, 4, 4));
    b.emit32(arm_ldr_imm(COND_AL, 7, 4, 8));
    b.emit32(arm_ldr_imm(COND_AL, 8, 4, 12));
    b.emit32(arm_ldr_imm(COND_AL, 9, 4, 16));
    b.emit32(arm_ldr_imm(COND_AL, 12, 4, 20));
    b.emit32(arm_ldr_imm(COND_AL, 3, 4, 24));
    b.emit32(arm_add_reg(COND_AL, 5, 5, 6));
    b.emit32(arm_eor_reg(COND_AL, 6, 6, 7));
    b.emit32(arm_add_reg(COND_AL, 7, 7, 8));
    b.emit32(arm_eor_reg(COND_AL, 8, 8, 9));
    b.emit32(arm_add_reg(COND_AL, 9, 9, 12));
    b.emit32(arm_eor_reg(COND_AL, 12, 12, 3));
    b.emit32(arm_add_reg(COND_AL, 3, 3, 5));
    b.emit32(arm_add_reg(COND_AL, 11, 11, 3));
    b.emit32(arm_ldr_imm(COND_AL, 3, 4, 28));
    b.emit32(arm_eor_reg(COND_AL, 5, 5, 2));
    b.emit32(arm_add_reg(COND_AL, 6, 6, 3));
    b.emit32(arm_add_reg(COND_AL, 7, 7, 2));
    b.emit32(arm_eor_reg(COND_AL, 8, 8, 3));
    b.emit32(arm_str_imm(COND_AL, 5, 4, 32));
    b.emit32(arm_str_imm(COND_AL, 6, 4, 36));
    b.emit32(arm_str_imm(COND_AL, 7, 4, 40));
    b.emit32(arm_str_imm(COND_AL, 8, 4, 44));
    b.emit32(arm_str_imm(COND_AL, 9, 4, 48));
    b.emit32(arm_str_imm(COND_AL, 12, 4, 52));
    b.emit32(arm_eor_reg(COND_AL, 5, 3, 2));
    b.emit32(arm_add_reg(COND_AL, 12, 12, 3));
    b.emit32(arm_str_imm(COND_AL, 5, 4, 56));
    b.emit32(arm_str_imm(COND_AL, 12, 4, 60));
    b.emit32(arm_eor_reg(COND_AL, 11, 11, 12));
    b.emit32(arm_add_imm(COND_AL, false, 4, 4, 64));
    b.emit32(arm_sub_imm(COND_AL, true, 10, 10, 1));
    b.emit32(arm_branch(COND_NE, false, b.here(), s_inner));

    b.emit32(arm_sub_imm(COND_AL, true, 2, 2, 1));
    b.emit32(arm_branch(COND_NE, false, b.here(), s_outer));

    let s_done = b.here();
    b.emit32(arm_mov_reg(COND_AL, 0, 11));
    b.emit32(arm_pop(COND_AL, struct_save | (1 << PC)));
    let s_c0 = arm_branch(COND_EQ, false, s_c0_addr, s_done);
    let s_r0 = arm_branch(COND_EQ, false, s_r0_addr, s_done);
    b.bytes[s_c0_pos..s_c0_pos + 4].copy_from_slice(&s_c0.to_le_bytes());
    b.bytes[s_r0_pos..s_r0_pos + 4].copy_from_slice(&s_r0.to_le_bytes());

    (
        Program::new(Segment::new(base, b.bytes), seeds),
        [upper_addr, struct_addr],
    )
}

#[cfg(unix)]
fn ref_upper_reg_loop(iters: u32, seed: u32) -> u32 {
    let prime: u32 = 0x0100_0193;
    let mix: u32 = 0x9E37_79B9;
    let mut i = iters;
    let mut h = seed;
    let mut s = seed;
    while i != 0 {
        h ^= h >> 13;
        let t = h.wrapping_mul(prime);
        let u = i ^ (t << 5);
        h = t.wrapping_add(u);
        s ^= h << 7;
        s = s.wrapping_add(mix);
        h ^= s >> 11;
        i -= 1;
    }
    h ^ s
}

#[cfg(unix)]
fn ref_struct_pagetable_burst(ram_words: &mut [u32], count: u32, reps: u32) -> u32 {
    let base_word = ((STRUCT_ADDR - RAM_BASE) / 4) as usize;
    let mut r11: u32 = 0;
    let mut r2 = reps;
    while r2 != 0 {
        for i in 0..count as usize {
            let w = base_word + i * 16;
            let mut r5 = ram_words[w];
            let mut r6 = ram_words[w + 1];
            let mut r7 = ram_words[w + 2];
            let mut r8 = ram_words[w + 3];
            let mut r9 = ram_words[w + 4];
            let mut r12 = ram_words[w + 5];
            let mut r3 = ram_words[w + 6];
            r5 = r5.wrapping_add(r6);
            r6 ^= r7;
            r7 = r7.wrapping_add(r8);
            r8 ^= r9;
            r9 = r9.wrapping_add(r12);
            r12 ^= r3;
            r3 = r3.wrapping_add(r5);
            r11 = r11.wrapping_add(r3);
            r3 = ram_words[w + 7];
            r5 ^= r2;
            r6 = r6.wrapping_add(r3);
            r7 = r7.wrapping_add(r2);
            r8 ^= r3;
            ram_words[w + 8] = r5;
            ram_words[w + 9] = r6;
            ram_words[w + 10] = r7;
            ram_words[w + 11] = r8;
            ram_words[w + 12] = r9;
            ram_words[w + 13] = r12;
            r5 = r3 ^ r2;
            r12 = r12.wrapping_add(r3);
            ram_words[w + 14] = r5;
            ram_words[w + 15] = r12;
            r11 ^= r12;
        }
        r2 -= 1;
    }
    r11
}

#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn stub_read8(_: *mut Arm32Context, addr: u32) -> u8 {
    panic!("unexpected slow read8 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn stub_read16(_: *mut Arm32Context, addr: u32) -> u16 {
    panic!("unexpected slow read16 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn stub_read32(_: *mut Arm32Context, addr: u32) -> u32 {
    panic!("unexpected slow read32 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn stub_write8(_: *mut Arm32Context, addr: u32, _: u8) {
    panic!("unexpected slow write8 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn stub_write16(_: *mut Arm32Context, addr: u32, _: u16) {
    panic!("unexpected slow write16 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn stub_write32(_: *mut Arm32Context, addr: u32, _: u32) {
    panic!("unexpected slow write32 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
static LAZY_HOST: Arm32Host = Arm32Host::minimal(
    stub_read8,
    stub_read16,
    stub_read32,
    stub_write8,
    stub_write16,
    stub_write32,
);
#[cfg(unix)]
unsafe extern "C" fn stub_interpret(_: *mut Arm32Context, addr: u32, op: u32) {
    panic!("unexpected interpret fallback at 0x{addr:08X} opcode 0x{op:08X}");
}
#[cfg(unix)]
unsafe extern "C" fn stub_lookup(_: *mut Arm32Context, _addr: u32) -> Option<quench::Arm32Code> {
    None
}

#[cfg(unix)]
static BENCH_HOST: Arm32Host = Arm32Host {
    read8: stub_read8,
    read16: stub_read16,
    read32: stub_read32,
    write8: stub_write8,
    write16: stub_write16,
    write32: stub_write32,
    interpret: stub_interpret,
    lookup: stub_lookup,
};

#[cfg(not(target_os = "horizon"))]
fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

#[cfg(not(target_os = "horizon"))]
fn bench_fn<F: FnMut() -> u32>(mut f: F) -> (u32, f64) {
    let mut last = 0u32;
    for _ in 0..BENCH_WARMUP {
        last = black_box(f());
    }
    let mut samples = Vec::with_capacity(BENCH_RUNS);
    for _ in 0..BENCH_RUNS {
        let t0 = Instant::now();
        last = black_box(f());
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    (last, median_ms(samples))
}

#[cfg(unix)]
struct DynLib(*mut std::ffi::c_void);

#[cfg(unix)]
impl DynLib {
    fn open(path: &Path) -> Result<Self, String> {
        use std::ffi::{CStr, CString};
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| format!("invalid NUL byte in path '{}'", path.display()))?;
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err_ptr = unsafe { libc::dlerror() };
            let msg = if err_ptr.is_null() {
                "unknown dlopen error".to_owned()
            } else {
                unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(format!("dlopen('{}') failed: {msg}", path.display()));
        }
        Ok(Self(handle))
    }

    unsafe fn sym<T: Copy>(&self, name: &str) -> Result<T, String> {
        use std::ffi::{CStr, CString};
        assert_eq!(
            std::mem::size_of::<T>(),
            std::mem::size_of::<*mut std::ffi::c_void>()
        );
        let c_name = CString::new(name)
            .map_err(|_| format!("invalid NUL byte in symbol '{name}'"))?;
        // Clear stale error before dlsym.
        unsafe { libc::dlerror() };
        let ptr = unsafe { libc::dlsym(self.0, c_name.as_ptr()) };
        if ptr.is_null() {
            let err_ptr = unsafe { libc::dlerror() };
            let msg = if err_ptr.is_null() {
                "symbol not found".to_owned()
            } else {
                unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(format!("dlsym('{name}') failed: {msg}"));
        }
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

#[cfg(unix)]
impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { libc::dlclose(self.0) };
        }
    }
}

#[cfg(not(unix))]
fn run_exec_compare(
    _tmp_dir: &Path,
    _cc: &str,
    _threads: Option<usize>,
) -> Result<(), String> {
    println!("### Execution Speed Comparison");
    println!();
    println!("(skipped on non-Unix host; runtime .so loading uses dlopen)");
    Ok(())
}

#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
fn setup_turbo_fastmem<const N: usize>(
    arm_prog: &Program,
    native_arch: HostArch,
    threads: Option<usize>,
    addrs: [u32; N],
    ram_init: &[u8],
) -> Result<(FastmemArena, LoadedModule, [*const u8; N]), String> {
    let mut arena = FastmemArena::new_4gb()?;
    arena.map_ram(RAM_BASE, RAM_SIZE)?;
    arena.write_slice(RAM_BASE, ram_init)?;
    let mut turbo_opts = CompileOptions::turbo_fastmem(None);
    turbo_opts.target = native_arch;
    turbo_opts.threads = threads;
    let turbo_image =
        compile_program(0, arm_prog.text.hash(), arm_prog, &[], turbo_opts, |_, _| {});
    let turbo_module = turbo_image.into_loaded_exec()?;
    let mut entries = [std::ptr::null::<u8>(); N];
    for (i, &addr) in addrs.iter().enumerate() {
        entries[i] = turbo_module
            .lookup(addr)
            .ok_or_else(|| format!("missing turbo entry for kernel {i} at 0x{addr:08X}"))?;
    }
    Ok((arena, turbo_module, entries))
}

#[cfg(unix)]
struct CompiledBenchSet<const N: usize> {
    default_module: LoadedModule,
    default_entries: [*const u8; N],
    #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
    turbo: Option<(FastmemArena, LoadedModule, [*const u8; N])>,
    #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
    turbo: Option<((), (), [*const u8; N])>,
    turbo_skip_reason: Option<String>,
}

#[cfg(unix)]
fn compile_bench_set<const N: usize>(
    arm_prog: &Program,
    native_arch: HostArch,
    threads: Option<usize>,
    addrs: [u32; N],
    ram_init: &[u8],
) -> Result<CompiledBenchSet<N>, String> {
    let options = CompileOptions {
        target: native_arch,
        threads,
        ..CompileOptions::default()
    };
    let image = compile_program(0, arm_prog.text.hash(), arm_prog, &[], options, |_, _| {});
    let default_module = image.into_loaded_exec()?;
    let mut default_entries = [std::ptr::null::<u8>(); N];
    for (i, &addr) in addrs.iter().enumerate() {
        default_entries[i] = default_module
            .lookup(addr)
            .ok_or_else(|| format!("missing default entry for kernel {i} at 0x{addr:08X}"))?;
    }

    #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
    let turbo_res = setup_turbo_fastmem(arm_prog, native_arch, threads, addrs, ram_init);
    #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
    let turbo_res: Result<((), (), [*const u8; N]), String> =
        Err("4 GiB fastmem requires a 64-bit non-Horizon host".to_owned());
    let _ = ram_init;

    let (turbo, turbo_skip_reason) = match turbo_res {
        Ok(t) => (Some(t), None),
        Err(reason) => (None, Some(reason)),
    };
    Ok(CompiledBenchSet {
        default_module,
        default_entries,
        turbo,
        turbo_skip_reason,
    })
}

#[cfg(unix)]
fn run_exec_compare(
    tmp_dir: &Path,
    cc: &str,
    threads: Option<usize>,
) -> Result<(), String> {
    let Some(native_arch) = HostArch::native() else {
        println!("### Execution Speed Comparison");
        println!();
        println!("(skipped: unsupported native host architecture)");
        return Ok(());
    };

    let c_path = tmp_dir.join("exec_bench.c");
    fs::write(&c_path, exec_bench_c_source())
        .map_err(|e| format!("failed to write '{}': {e}", c_path.display()))?;

    let ext = shared_lib_ext();
    let so_o2_path = tmp_dir.join(format!("exec_O2.{ext}"));
    let so_o3_path = tmp_dir.join(format!("exec_O3.{ext}"));
    // Disable FMA contraction so C matches ARM VFPv2 round-then-add bit-exactly on AArch64 too.
    invoke_cc_shared(cc, "-O2", &c_path, &so_o2_path, &["-ffp-contract=off"])?;
    invoke_cc_shared(cc, "-O3", &c_path, &so_o3_path, &["-ffp-contract=off"])?;

    let lib_o2 = DynLib::open(&so_o2_path)?;
    let lib_o3 = DynLib::open(&so_o3_path)?;

    type AluFn = unsafe extern "C" fn(u32, u32) -> u32;
    type FibFn = unsafe extern "C" fn(u32) -> u32;
    type MemFn = unsafe extern "C" fn(*const u32, u32, u32) -> u32;
    type MatFn = unsafe extern "C" fn(*const f32, *const f32, u32) -> u32;
    type RecompFn = unsafe extern "C" fn(*mut Arm32Context);

    let (o2_alu, o2_fib, o2_mem, o2_mat): (AluFn, FibFn, MemFn, MatFn) = unsafe {
        (
            lib_o2.sym("native_alu_mix")?,
            lib_o2.sym("native_fib")?,
            lib_o2.sym("native_mem_sum")?,
            lib_o2.sym("native_matvec")?,
        )
    };
    let (o3_alu, o3_fib, o3_mem, o3_mat): (AluFn, FibFn, MemFn, MatFn) = unsafe {
        (
            lib_o3.sym("native_alu_mix")?,
            lib_o3.sym("native_fib")?,
            lib_o3.sym("native_mem_sum")?,
            lib_o3.sym("native_matvec")?,
        )
    };
    let (rc_alu, rc_fib, rc_mem, rc_mat): (RecompFn, RecompFn, RecompFn, RecompFn) = unsafe {
        (
            lib_o2.sym("recomp_alu_mix")?,
            lib_o2.sym("recomp_fib")?,
            lib_o2.sym("recomp_mem_sum")?,
            lib_o2.sym("recomp_matvec")?,
        )
    };

    // Compile the 4 original ARMv6K + VFPv2 kernels for every requested pipeline.
    let (arm_prog, addrs) = build_exec_bench_arm32(DEFAULT_BASE);

    // Prepare 4-byte-aligned guest RAM and populate data before deriving raw page pointers.
    let mut ram_words = vec![0u32; RAM_SIZE / 4];
    for (i, word) in ram_words.iter_mut().take(MEM_WORDS).enumerate() {
        *word = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(17);
    }

    // Exact orthogonal 4x4 matrix (rows unit-norm, all entries nonzero) + non-dyadic input vector.
    let matrix: [f32; 16] = [
        0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
    ];
    let vec_in: [f32; 4] = [1.1, -0.3, 0.7, -0.9];
    let mat_word_off = ((MAT_ADDR - RAM_BASE) / 4) as usize;
    for (i, &f) in matrix.iter().enumerate() {
        ram_words[mat_word_off + i] = f.to_bits();
    }
    let vec_word_off = ((VEC_ADDR - RAM_BASE) / 4) as usize;
    for (i, &f) in vec_in.iter().enumerate() {
        ram_words[vec_word_off + i] = f.to_bits();
    }
    let zero_word_off = ((ZERO_VEC_ADDR - RAM_BASE) / 4) as usize;
    ram_words[zero_word_off..zero_word_off + 4].fill(0);

    let struct_word_off = ((STRUCT_ADDR - RAM_BASE) / 4) as usize;
    for i in 0..(STRUCT_COUNT as usize * 16) {
        ram_words[struct_word_off + i] = if (i & 15) < 8 {
            (i as u32).wrapping_mul(0x9E37_79B1).wrapping_add(0x1357_9BDF)
        } else {
            0
        };
    }

    let ram_init: Vec<u8> = ram_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let set = compile_bench_set(&arm_prog, native_arch, threads, addrs, &ram_init)?;
    let has_turbo = set.turbo.is_some();
    let turbo_skip_reason = set.turbo_skip_reason.as_deref();

    // Derive raw pointers once, keeping them valid for the entire benchmark scope.
    let ram_bytes = ram_words.as_mut_ptr() as *mut u8;
    let mut pages = vec![std::ptr::null_mut::<u8>(); 1 << 20];
    let ram_page_base = (RAM_BASE >> 12) as usize;
    for p in 0..(RAM_SIZE / 4096) {
        pages[ram_page_base + p] = unsafe { ram_bytes.add(p * 4096) };
    }

    let mut vfp = [0u32; 32];
    let mut fpscr = 0u32;
    let make_ctx = |r0: u32,
                    r1: u32,
                    r2: u32,
                    pages_ptr: *const *mut u8,
                    vfp_ptr: *mut u32,
                    fpscr_ptr: *mut u32|
     -> Arm32Context {
        let mut r = [0u32; 16];
        r[0] = r0;
        r[1] = r1;
        r[2] = r2;
        r[13] = STACK_TOP;
        r[14] = 0;
        Arm32Context {
            r,
            n: 0,
            z: 0,
            c: 0,
            v: 0,
            q: 0,
            thumb: 0,
            ge: 0,
            exclusive: 0,
            budget: i32::MAX,
            exit: EXIT_NONE,
            svc: 0,
            depth: 0,
            exclusive_address: 0,
            tls: 0,
            read_pages: pages_ptr,
            write_pages: pages_ptr,
            vfp: vfp_ptr,
            fpscr: fpscr_ptr,
            host: &BENCH_HOST,
            user: std::ptr::null_mut(),
        }
    };

    let mem_ptr = ram_bytes as *const u32;
    let mat_ptr = unsafe { (ram_bytes as *const u32).add(mat_word_off) } as *const f32;
    let vec_ptr = unsafe { (ram_bytes as *const u32).add(vec_word_off) } as *const f32;

    println!(
        "### Execution Speed Comparison (native {native_arch}, median of {BENCH_RUNS} runs after {BENCH_WARMUP} warmup)"
    );
    println!();
    if has_turbo {
        println!(
            "| Kernel | Native {cc} -O2 | Native {cc} -O3 | Recomp-to-C -O2 | Quench (Default) | Quench (Turbo) | Checksum |"
        );
        println!(
            "|--------|----------------:|----------------:|----------------:|-----------------:|---------------:|----------|"
        );
    } else {
        println!(
            "| Kernel | Native {cc} -O2 | Native {cc} -O3 | Recomp-to-C -O2 | Quench (Default) | Checksum |"
        );
        println!(
            "|--------|----------------:|----------------:|----------------:|-----------------:|----------|"
        );
    }

    struct KernelSpec {
        name: &'static str,
        idx: usize,
        iters: u64,
        r0: u32,
        r1: u32,
        r2: u32,
        reset_fpscr: bool,
        o2: (u32, f64),
        o3: (u32, f64),
        rc: (u32, f64),
    }

    let specs = vec![
        KernelSpec {
            name: "ALU mix (100k)",
            idx: 0,
            iters: ALU_ITERS as u64,
            r0: ALU_ITERS,
            r1: ALU_SEED,
            r2: 0,
            reset_fpscr: false,
            o2: bench_fn(|| unsafe { o2_alu(black_box(ALU_ITERS), black_box(ALU_SEED)) }),
            o3: bench_fn(|| unsafe { o3_alu(black_box(ALU_ITERS), black_box(ALU_SEED)) }),
            rc: bench_fn(|| {
                let mut ctx = make_ctx(
                    black_box(ALU_ITERS),
                    black_box(ALU_SEED),
                    0,
                    pages.as_ptr(),
                    vfp.as_mut_ptr(),
                    &mut fpscr,
                );
                unsafe { rc_alu(&mut ctx) };
                ctx.r[0]
            }),
        },
        KernelSpec {
            name: "Recursive fib(28)",
            idx: 1,
            iters: 1,
            r0: FIB_N,
            r1: 0,
            r2: 0,
            reset_fpscr: false,
            o2: bench_fn(|| unsafe { o2_fib(black_box(FIB_N)) }),
            o3: bench_fn(|| unsafe { o3_fib(black_box(FIB_N)) }),
            rc: bench_fn(|| {
                let mut ctx = make_ctx(
                    black_box(FIB_N),
                    0,
                    0,
                    pages.as_ptr(),
                    vfp.as_mut_ptr(),
                    &mut fpscr,
                );
                unsafe { rc_fib(&mut ctx) };
                ctx.r[0]
            }),
        },
        KernelSpec {
            name: "Mem stride sum (64K x200)",
            idx: 2,
            iters: (MEM_WORDS as u64) * (MEM_REPS as u64),
            r0: RAM_BASE,
            r1: MEM_WORDS as u32,
            r2: MEM_REPS,
            reset_fpscr: false,
            o2: bench_fn(|| unsafe {
                o2_mem(black_box(mem_ptr), black_box(MEM_WORDS as u32), black_box(MEM_REPS))
            }),
            o3: bench_fn(|| unsafe {
                o3_mem(black_box(mem_ptr), black_box(MEM_WORDS as u32), black_box(MEM_REPS))
            }),
            rc: bench_fn(|| {
                let mut ctx = make_ctx(
                    black_box(RAM_BASE),
                    black_box(MEM_WORDS as u32),
                    black_box(MEM_REPS),
                    pages.as_ptr(),
                    vfp.as_mut_ptr(),
                    &mut fpscr,
                );
                unsafe { rc_mem(&mut ctx) };
                ctx.r[0]
            }),
        },
        KernelSpec {
            name: "VFPv2 4x4 matvec (25k)",
            idx: 3,
            iters: MATVEC_REPS as u64,
            r0: MAT_ADDR,
            r1: VEC_ADDR,
            r2: MATVEC_REPS,
            reset_fpscr: true,
            o2: bench_fn(|| unsafe {
                o2_mat(black_box(mat_ptr), black_box(vec_ptr), black_box(MATVEC_REPS))
            }),
            o3: bench_fn(|| unsafe {
                o3_mat(black_box(mat_ptr), black_box(vec_ptr), black_box(MATVEC_REPS))
            }),
            rc: bench_fn(|| {
                fpscr = 0;
                let mut ctx = make_ctx(
                    black_box(MAT_ADDR),
                    black_box(VEC_ADDR),
                    black_box(MATVEC_REPS),
                    pages.as_ptr(),
                    vfp.as_mut_ptr(),
                    &mut fpscr,
                );
                unsafe { rc_mat(&mut ctx) };
                ctx.r[0]
            }),
        },
    ];

    let run_set_default = |set: &CompiledBenchSet<4>,
                           s: &KernelSpec,
                           vfp_arr: &mut [u32; 32],
                           fpscr_val: &mut u32|
     -> (u32, f64) {
        let entry = set.default_entries[s.idx];
        bench_fn(|| {
            if s.reset_fpscr {
                *fpscr_val = 0;
            }
            let mut ctx = make_ctx(
                black_box(s.r0),
                black_box(s.r1),
                black_box(s.r2),
                pages.as_ptr(),
                vfp_arr.as_mut_ptr(),
                fpscr_val,
            );
            unsafe { set.default_module.enter(&mut ctx, entry) };
            assert_eq!(ctx.exit, EXIT_NONE, "kernel {} exited early: {}", s.name, ctx.exit);
            ctx.r[0]
        })
    };

    let run_set_turbo = |set: &CompiledBenchSet<4>,
                         s: &KernelSpec,
                         vfp_arr: &mut [u32; 32],
                         fpscr_val: &mut u32|
     -> Option<(u32, f64)> {
        #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
        {
            let (arena, turbo_module, turbo_entries) = set.turbo.as_ref()?;
            let entry = turbo_entries[s.idx];
            let arena_ptr = arena.base_ptr() as *const *mut u8;
            Some(bench_fn(|| {
                if s.reset_fpscr {
                    *fpscr_val = 0;
                }
                let mut ctx = make_ctx(
                    black_box(s.r0),
                    black_box(s.r1),
                    black_box(s.r2),
                    arena_ptr,
                    vfp_arr.as_mut_ptr(),
                    fpscr_val,
                );
                unsafe { turbo_module.enter(&mut ctx, entry) };
                assert_eq!(
                    ctx.exit, EXIT_NONE,
                    "turbo kernel {} exited early: {}",
                    s.name, ctx.exit
                );
                ctx.r[0]
            }))
        }
        #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
        {
            let _ = (set, s, vfp_arr, fpscr_val);
            None
        }
    };

    for s in &specs {
        let expected = EXPECTED_EXEC_CHECKSUMS[s.idx];
        if s.o2.0 != expected || s.o3.0 != expected || s.rc.0 != expected {
            return Err(format!(
                "checksum mismatch in '{}': expected=0x{expected:08X}, -O2=0x{:08X}, -O3=0x{:08X}, recomp-C=0x{:08X}",
                s.name, s.o2.0, s.o3.0, s.rc.0
            ));
        }

        let fmt_cell = |ms: f64, base_ms: f64, show_pct: bool| -> String {
            let ns_iter = (ms * 1_000_000.0) / (s.iters as f64);
            if show_pct {
                let pct = (base_ms / ms.max(1e-9)) * 100.0;
                format!("{ms:.3} ms ({ns_iter:.1} ns, {pct:.0}%)")
            } else {
                format!("{ms:.3} ms ({ns_iter:.1} ns, 100%)")
            }
        };

        let mut row = format!(
            "| {} | {} | {} | {}",
            s.name,
            fmt_cell(s.o2.1, s.o2.1, false),
            fmt_cell(s.o3.1, s.o2.1, true),
            fmt_cell(s.rc.1, s.o2.1, true),
        );
        let qd = run_set_default(&set, s, &mut vfp, &mut fpscr);
        if qd.0 != expected {
            return Err(format!(
                "checksum mismatch in '{}' (default): expected=0x{expected:08X}, got=0x{:08X}",
                s.name, qd.0
            ));
        }
        row.push_str(&format!(" | {}", fmt_cell(qd.1, s.o2.1, true)));
        if has_turbo {
            let qt = run_set_turbo(&set, s, &mut vfp, &mut fpscr)
                .expect("has_turbo verified");
            if qt.0 != expected {
                return Err(format!(
                    "checksum mismatch in '{}' (turbo): expected=0x{expected:08X}, got=0x{:08X}",
                    s.name, qt.0
                ));
            }
            row.push_str(&format!(" | {}", fmt_cell(qt.1, s.o2.1, true)));
        }
        row.push_str(&format!(" | `0x{expected:08X}` |"));
        println!("{row}");
    }
    println!();
    println!(
        "Note: percentages report throughput relative to Native {cc} -O2 (100% = parity; higher is faster). `Default` runs with `PageTable`, `emit_vfp_vectors=true`, `emit_budget_checks=true`, `verify_return_pc=true`, and `emit_stale_checks=true`. `Turbo` enables `Fastmem` + `emit_vfp_vectors=false` + `emit_budget_checks=false` + `verify_return_pc=false` + `emit_stale_checks=false`. Recomp-to-C omits per-block budget checks. All matvec loops use a 1x iteration body."
    );
    if let Some(reason) = turbo_skip_reason {
        println!("Note: `Turbo` columns skipped ({reason}).");
    }

    // 3. Targeted register-cache & page-group kernels (verify against Rust reference).
    println!();
    println!(
        "### Targeted IR Kernels (native {native_arch}, median of {BENCH_RUNS} runs after {BENCH_WARMUP} warmup)"
    );
    println!();

    let (s2_prog, s2_addrs) = build_stage2_kernels_arm32(DEFAULT_BASE);
    let s2_set = compile_bench_set(&s2_prog, native_arch, threads, s2_addrs, &ram_init)?;
    let s2_has_turbo = s2_set.turbo.is_some();

    let ref_upper = ref_upper_reg_loop(ALU_ITERS, ALU_SEED);
    let mut ref_ram_words = ram_words.clone();
    let ref_struct = ref_struct_pagetable_burst(&mut ref_ram_words, STRUCT_COUNT, STRUCT_REPS);

    if s2_has_turbo {
        println!("| Kernel | Quench (Default) | Quench (Turbo) | Checksum |");
        println!("|--------|-----------------:|---------------:|----------|");
    } else {
        println!("| Kernel | Quench (Default) | Checksum |");
        println!("|--------|-----------------:|----------|");
    }

    struct S2Spec {
        name: &'static str,
        idx: usize,
        iters: u64,
        r0: u32,
        r1: u32,
        r2: u32,
        expected: u32,
    }
    let s2_specs = [
        S2Spec {
            name: "upper_reg_loop (100k, r5..r11)",
            idx: 0,
            iters: ALU_ITERS as u64,
            r0: ALU_ITERS,
            r1: ALU_SEED,
            r2: 0,
            expected: ref_upper,
        },
        S2Spec {
            name: "struct_pagetable_burst (64K x 8r/8w)",
            idx: 1,
            iters: (STRUCT_COUNT as u64) * (STRUCT_REPS as u64),
            r0: STRUCT_ADDR,
            r1: STRUCT_COUNT,
            r2: STRUCT_REPS,
            expected: ref_struct,
        },
    ];

    let run_s2_default = |set: &CompiledBenchSet<2>,
                          s: &S2Spec,
                          vfp_arr: &mut [u32; 32],
                          fpscr_val: &mut u32|
     -> (u32, f64) {
        let entry = set.default_entries[s.idx];
        bench_fn(|| {
            let mut ctx = make_ctx(
                black_box(s.r0),
                black_box(s.r1),
                black_box(s.r2),
                pages.as_ptr(),
                vfp_arr.as_mut_ptr(),
                fpscr_val,
            );
            unsafe { set.default_module.enter(&mut ctx, entry) };
            assert_eq!(ctx.exit, EXIT_NONE, "stage2 kernel {} exited early: {}", s.name, ctx.exit);
            ctx.r[0]
        })
    };

    let run_s2_turbo = |set: &CompiledBenchSet<2>,
                        s: &S2Spec,
                        vfp_arr: &mut [u32; 32],
                        fpscr_val: &mut u32|
     -> Option<(u32, f64)> {
        #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
        {
            let (arena, turbo_module, turbo_entries) = set.turbo.as_ref()?;
            let entry = turbo_entries[s.idx];
            let arena_ptr = arena.base_ptr() as *const *mut u8;
            Some(bench_fn(|| {
                let mut ctx = make_ctx(
                    black_box(s.r0),
                    black_box(s.r1),
                    black_box(s.r2),
                    arena_ptr,
                    vfp_arr.as_mut_ptr(),
                    fpscr_val,
                );
                unsafe { turbo_module.enter(&mut ctx, entry) };
                assert_eq!(
                    ctx.exit, EXIT_NONE,
                    "stage2 turbo kernel {} exited early: {}",
                    s.name, ctx.exit
                );
                ctx.r[0]
            }))
        }
        #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
        {
            let _ = (set, s, vfp_arr, fpscr_val);
            None
        }
    };

    for s in &s2_specs {
        let qd = run_s2_default(&s2_set, s, &mut vfp, &mut fpscr);
        let qt = s2_has_turbo
            .then(|| run_s2_turbo(&s2_set, s, &mut vfp, &mut fpscr).expect("s2 turbo"));
        let qt_bad = qt.is_some_and(|v| v.0 != s.expected);
        if qd.0 != s.expected || qt_bad {
            return Err(format!(
                "targeted kernel checksum mismatch in '{}': ref=0x{:08X}, default=0x{:08X}, turbo={}",
                s.name,
                s.expected,
                qd.0,
                qt.map_or_else(|| "skipped".to_owned(), |v| format!("0x{:08X}", v.0)),
            ));
        }
        let fmt_s2 = |ms: f64| -> String {
            let ns_iter = (ms * 1_000_000.0) / (s.iters as f64);
            format!("{ms:.3} ms ({ns_iter:.1} ns)")
        };
        if let Some(qt) = qt {
            println!(
                "| {} | {} | {} | `0x{:08X}` |",
                s.name,
                fmt_s2(qd.1),
                fmt_s2(qt.1),
                s.expected,
            );
        } else {
            println!("| {} | {} | `0x{:08X}` |", s.name, fmt_s2(qd.1), s.expected);
        }
    }
    println!();
    println!(
        "Note: `upper_reg_loop` keeps all loop state in unpinned upper GPRs `r5..r11` (exercises `HotRegCache` + loop-locked promotion). `struct_pagetable_burst` performs 8 contiguous `u32` reads (`+0..+28`) and 8 contiguous `u32` writes (`+32..+60`) off a single base pointer `r4` per basic block (exercises `page_group` coalescing in `Default` `PageTable` mode)."
    );

    Ok(())
}

// ---------------------------------------------------------------------------
// `--lazy`: per-function first-miss compile latency & warm steady-state bench
// ---------------------------------------------------------------------------

#[cfg(target_os = "horizon")]
fn run_lazy_bench(_threads: Option<usize>) -> Result<(), String> {
    println!("Lazy On-Demand Compilation Benchmark");
    println!("------------------------------------");
    println!("(skipped on Horizon target)");
    Ok(())
}

#[cfg(not(target_os = "horizon"))]
fn init_exec_ram() -> (Vec<u32>, Vec<u8>) {
    let mut ram_words = vec![0u32; RAM_SIZE / 4];
    for (i, word) in ram_words.iter_mut().take(MEM_WORDS).enumerate() {
        *word = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(17);
    }
    let matrix: [f32; 16] = [
        0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
    ];
    let vec_in: [f32; 4] = [1.1, -0.3, 0.7, -0.9];
    let mat_word_off = ((MAT_ADDR - RAM_BASE) / 4) as usize;
    for (i, &f) in matrix.iter().enumerate() {
        ram_words[mat_word_off + i] = f.to_bits();
    }
    let vec_word_off = ((VEC_ADDR - RAM_BASE) / 4) as usize;
    for (i, &f) in vec_in.iter().enumerate() {
        ram_words[vec_word_off + i] = f.to_bits();
    }
    let zero_word_off = ((ZERO_VEC_ADDR - RAM_BASE) / 4) as usize;
    ram_words[zero_word_off..zero_word_off + 4].fill(0);
    let ram_init: Vec<u8> = ram_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    (ram_words, ram_init)
}

#[cfg(not(target_os = "horizon"))]
fn make_lazy_ctx(
    r0: u32,
    r1: u32,
    r2: u32,
    pages_ptr: *const *mut u8,
    vfp_ptr: *mut u32,
    fpscr_ptr: *mut u32,
) -> Arm32Context {
    let mut r = [0u32; 16];
    r[0] = r0;
    r[1] = r1;
    r[2] = r2;
    r[13] = STACK_TOP;
    r[14] = 0;
    Arm32Context {
        r,
        n: 0,
        z: 0,
        c: 0,
        v: 0,
        q: 0,
        thumb: 0,
        ge: 0,
        exclusive: 0,
        budget: i32::MAX,
        exit: EXIT_NONE,
        svc: 0,
        depth: 0,
        exclusive_address: 0,
        tls: 0,
        read_pages: pages_ptr,
        write_pages: pages_ptr,
        vfp: vfp_ptr,
        fpscr: fpscr_ptr,
        host: &LAZY_HOST,
        user: std::ptr::null_mut(),
    }
}

#[cfg(not(target_os = "horizon"))]
fn percentile_us(sorted_ns: &[u64], pct: usize) -> f64 {
    if sorted_ns.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ns.len() - 1) * pct) / 100;
    sorted_ns[idx] as f64 / 1000.0
}

#[cfg(not(target_os = "horizon"))]
fn run_lazy_bench(threads: Option<usize>) -> Result<(), String> {
    let Some(native_arch) = HostArch::native() else {
        println!("Lazy On-Demand Compilation Benchmark");
        println!("------------------------------------");
        println!("(skipped: unsupported native host architecture)");
        return Ok(());
    };

    println!(
        "Lazy On-Demand Compilation Benchmark (native {native_arch}, Arm32Host::minimal, zero interpreter)"
    );
    println!("--------------------------------------------------------------------------------");

    // 1. Per-function first-miss latency across 200 distinct ARM32 + Thumb-1 + VFPv2 functions.
    let corpus = generate_lazy_corpus(DEFAULT_BASE, LAZY_BENCH_FUNCS);
    let keys: Vec<u32> = corpus.seeds.iter().map(|&(addr, _)| addr).collect();
    let code_arc: Arc<[u8]> = Arc::from(corpus.text.bytes.as_slice());
    let default_opts = CompileOptions {
        target: native_arch,
        threads,
        ..CompileOptions::default()
    };
    let lazy_cfg = LazyConfig::default().with_reader(CodeReader::StaticSlice {
        base: DEFAULT_BASE,
        bytes: code_arc,
    });
    let loaded = LoadedModule::empty_lazy(default_opts, lazy_cfg)?;

    let mut vfp = [0u32; 32];
    let mut fpscr = 0u32;
    let ctx = make_lazy_ctx(
        0,
        0,
        0,
        std::ptr::null(),
        vfp.as_mut_ptr(),
        &mut fpscr,
    );

    let mut latencies_ns = Vec::with_capacity(keys.len());
    for &key in &keys {
        let t0 = Instant::now();
        let rx = black_box(loaded.lookup_with_ctx(key, &ctx));
        let ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        if rx.is_none() {
            return Err(format!("lazy compilation failed for seed key 0x{key:08X}"));
        }
        latencies_ns.push(ns);
    }
    latencies_ns.sort_unstable();
    let stats = loaded.lazy_stats();
    let min_us = percentile_us(&latencies_ns, 0);
    let p50_us = percentile_us(&latencies_ns, 50);
    let p95_us = percentile_us(&latencies_ns, 95);
    let p99_us = percentile_us(&latencies_ns, 99);
    let max_us = percentile_us(&latencies_ns, 100);

    println!();
    println!(
        "### First-Miss Compile Latency ({} distinct ARM32 + Thumb-1 + VFPv2 functions)",
        keys.len()
    );
    println!();
    println!(
        "| Min (µs) | p50 (µs) | p95 (µs) | p99 (µs) | Max (µs) | Compiled | Emitted (KiB) | Slabs |"
    );
    println!(
        "|---------:|---------:|---------:|---------:|---------:|---------:|--------------:|------:|"
    );
    println!(
        "| {min_us:>8.2} | {p50_us:>8.2} | {p95_us:>8.2} | {p99_us:>8.2} | {max_us:>8.2} | {:>8} | {:>13.1} | {:>5} |",
        stats.compiled_functions,
        stats.compiled_bytes as f64 / 1024.0,
        stats.slab_count,
    );
    println!();
    println!(
        "Note: guest corpus is {} bytes across {} functions (ARM32 ALU/literal, conditional diamond, BL caller, VFPv2 scalar, Thumb-1, stack frame); rejected misses: {}, retired slabs: {}.",
        corpus.text.bytes.len(),
        keys.len(),
        stats.rejected_misses,
        stats.retired_slabs,
    );

    // 2. Warm steady-state execution comparison: AOT vs Pure-Lazy (Default & Turbo Fastmem).
    let (arm_prog, addrs) = build_exec_bench_arm32(DEFAULT_BASE);
    let kernel_bytes: Arc<[u8]> = Arc::from(arm_prog.text.bytes.as_slice());

    let aot_default = compile_program(
        0,
        arm_prog.text.hash(),
        &arm_prog,
        &[],
        default_opts,
        |_, _| {},
    )
    .into_loaded_exec()?;
    let lazy_default = LoadedModule::empty_lazy(
        default_opts,
        LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: DEFAULT_BASE,
            bytes: Arc::clone(&kernel_bytes),
        }),
    )?;

    let (mut ram_words, ram_init) = init_exec_ram();
    let ram_bytes = ram_words.as_mut_ptr() as *mut u8;
    let text_page_len = (arm_prog.text.bytes.len() + 4095) & !4095;
    let mut text_pages_buf = vec![0u8; text_page_len];
    text_pages_buf[..arm_prog.text.bytes.len()].copy_from_slice(&arm_prog.text.bytes);
    let mut pages = vec![std::ptr::null_mut::<u8>(); 1 << 20];
    let text_page_base = (DEFAULT_BASE >> 12) as usize;
    for p in 0..(text_page_len / 4096) {
        pages[text_page_base + p] = unsafe { text_pages_buf.as_mut_ptr().add(p * 4096) };
    }
    let ram_page_base = (RAM_BASE >> 12) as usize;
    for p in 0..(RAM_SIZE / 4096) {
        pages[ram_page_base + p] = unsafe { ram_bytes.add(p * 4096) };
    }

    #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
    let turbo_pair: Result<(FastmemArena, LoadedModule, [*const u8; 4], LoadedModule), String> = (|| {
        let (mut arena, aot_turbo, aot_turbo_entries) = setup_turbo_fastmem(
            &arm_prog,
            native_arch,
            threads,
            addrs,
            &ram_init,
        )?;
        // Map guest .text so unfolded PC-relative literal loads under LazyConfig::default() succeed.
        arena.map_ram(DEFAULT_BASE, text_page_len)?;
        arena.write_slice(DEFAULT_BASE, &arm_prog.text.bytes)?;
        let mut turbo_opts = CompileOptions::turbo_fastmem(None);
        turbo_opts.target = native_arch;
        turbo_opts.threads = threads;
        let lazy_turbo = LoadedModule::empty_lazy(
            turbo_opts,
            LazyConfig::default()
                .with_emit_vfp_vectors(false)
                .with_reader(CodeReader::StaticSlice {
                    base: DEFAULT_BASE,
                    bytes: Arc::clone(&kernel_bytes),
                }),
        )?;
        Ok((arena, aot_turbo, aot_turbo_entries, lazy_turbo))
    })();
    #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
    let turbo_pair: Result<((), (), [*const u8; 4], ()), String> =
        Err("4 GiB fastmem requires a 64-bit non-Horizon host".to_owned());
    let _ = &ram_init;

    let (turbo, turbo_skip_reason) = match turbo_pair {
        Ok(t) => (Some(t), None),
        Err(reason) => (None, Some(reason)),
    };

    let aot_default_entries = [
        aot_default
            .lookup(addrs[0])
            .ok_or_else(|| "missing AOT default entry for alu kernel".to_owned())?,
        aot_default
            .lookup(addrs[1])
            .ok_or_else(|| "missing AOT default entry for fib kernel".to_owned())?,
        aot_default
            .lookup(addrs[2])
            .ok_or_else(|| "missing AOT default entry for mem kernel".to_owned())?,
        aot_default
            .lookup(addrs[3])
            .ok_or_else(|| "missing AOT default entry for matvec kernel".to_owned())?,
    ];

    // Compile all 4 kernels lazily during warmup before measuring steady-state execution.
    let warm_ctx = make_lazy_ctx(
        0,
        0,
        0,
        pages.as_ptr(),
        vfp.as_mut_ptr(),
        &mut fpscr,
    );
    let mut lazy_default_entries = [std::ptr::null::<u8>(); 4];
    for (i, &addr) in addrs.iter().enumerate() {
        lazy_default_entries[i] = lazy_default
            .lookup_with_ctx(addr, &warm_ctx)
            .ok_or_else(|| format!("missing lazy default entry for kernel {i} at 0x{addr:08X}"))?;
    }

    #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
    let lazy_turbo_entries = if let Some((arena, _, _, lazy_turbo)) = &turbo {
        let arena_ctx = make_lazy_ctx(
            0,
            0,
            0,
            arena.base_ptr() as *const *mut u8,
            vfp.as_mut_ptr(),
            &mut fpscr,
        );
        let mut entries = [std::ptr::null::<u8>(); 4];
        for (i, &addr) in addrs.iter().enumerate() {
            entries[i] = lazy_turbo
                .lookup_with_ctx(addr, &arena_ctx)
                .ok_or_else(|| format!("missing lazy turbo entry for kernel {i} at 0x{addr:08X}"))?;
        }
        Some(entries)
    } else {
        None
    };

    struct KernelSpec {
        name: &'static str,
        idx: usize,
        r0: u32,
        r1: u32,
        r2: u32,
        reset_fpscr: bool,
    }
    let specs = [
        KernelSpec {
            name: "ALU mix (100k)",
            idx: 0,
            r0: ALU_ITERS,
            r1: ALU_SEED,
            r2: 0,
            reset_fpscr: false,
        },
        KernelSpec {
            name: "Recursive fib(28)",
            idx: 1,
            r0: FIB_N,
            r1: 0,
            r2: 0,
            reset_fpscr: false,
        },
        KernelSpec {
            name: "Mem stride sum (64K x200)",
            idx: 2,
            r0: RAM_BASE,
            r1: MEM_WORDS as u32,
            r2: MEM_REPS,
            reset_fpscr: false,
        },
        KernelSpec {
            name: "VFPv2 4x4 matvec (25k)",
            idx: 3,
            r0: MAT_ADDR,
            r1: VEC_ADDR,
            r2: MATVEC_REPS,
            reset_fpscr: true,
        },
    ];

    println!();
    println!(
        "### Warm Steady-State Execution: AOT vs Pure-Lazy (median of {BENCH_RUNS} runs after {BENCH_WARMUP} warmup)"
    );
    println!();
    if turbo.is_some() {
        println!(
            "| Kernel | AOT (Default) | Lazy (Default) | AOT (Turbo) | Lazy (Turbo) | Checksum |"
        );
        println!(
            "|--------|--------------:|---------------:|------------:|-------------:|----------|"
        );
    } else {
        println!("| Kernel | AOT (Default) | Lazy (Default) | Checksum |");
        println!("|--------|--------------:|---------------:|----------|");
    }

    for s in &specs {
        let run_mod = |module: &LoadedModule,
                       entry: *const u8,
                       pages_ptr: *const *mut u8,
                       label: &str,
                       vfp_arr: &mut [u32; 32],
                       fpscr_val: &mut u32|
         -> (u32, f64) {
            bench_fn(|| {
                if s.reset_fpscr {
                    *fpscr_val = 0;
                }
                let mut ctx = make_lazy_ctx(
                    black_box(s.r0),
                    black_box(s.r1),
                    black_box(s.r2),
                    pages_ptr,
                    vfp_arr.as_mut_ptr(),
                    fpscr_val,
                );
                unsafe { module.enter(&mut ctx, entry) };
                assert_eq!(ctx.exit, EXIT_NONE, "{label} kernel {} exited early: {}", s.idx, ctx.exit);
                ctx.r[0]
            })
        };

        let aot_d = run_mod(
            &aot_default,
            aot_default_entries[s.idx],
            pages.as_ptr(),
            "AOT default",
            &mut vfp,
            &mut fpscr,
        );
        let lazy_d = run_mod(
            &lazy_default,
            lazy_default_entries[s.idx],
            pages.as_ptr(),
            "Lazy default",
            &mut vfp,
            &mut fpscr,
        );
        if aot_d.0 != lazy_d.0 {
            return Err(format!(
                "lazy default checksum mismatch in '{}': AOT=0x{:08X}, Lazy=0x{:08X}",
                s.name, aot_d.0, lazy_d.0
            ));
        }

        #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
        let turbo_res = if let (Some((arena, aot_t, aot_t_entries, lazy_t)), Some(lazy_t_entries)) =
            (&turbo, &lazy_turbo_entries)
        {
            let arena_ptr = arena.base_ptr() as *const *mut u8;
            let at = run_mod(
                aot_t,
                aot_t_entries[s.idx],
                arena_ptr,
                "AOT turbo",
                &mut vfp,
                &mut fpscr,
            );
            let lt = run_mod(
                lazy_t,
                lazy_t_entries[s.idx],
                arena_ptr,
                "Lazy turbo",
                &mut vfp,
                &mut fpscr,
            );
            if at.0 != aot_d.0 || lt.0 != aot_d.0 {
                return Err(format!(
                    "lazy turbo checksum mismatch in '{}': AOT-D=0x{:08X}, AOT-T=0x{:08X}, Lazy-T=0x{:08X}",
                    s.name, aot_d.0, at.0, lt.0
                ));
            }
            Some((at, lt))
        } else {
            None
        };
        #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
        let turbo_res: Option<((u32, f64), (u32, f64))> = None;

        if let Some((at, lt)) = turbo_res {
            let d_pct = (aot_d.1 / lazy_d.1.max(1e-9)) * 100.0;
            let t_pct = (at.1 / lt.1.max(1e-9)) * 100.0;
            println!(
                "| {} | {:.3} ms | {:.3} ms ({d_pct:.0}%) | {:.3} ms | {:.3} ms ({t_pct:.0}%) | `0x{:08X}` |",
                s.name, aot_d.1, lazy_d.1, at.1, lt.1, aot_d.0
            );
        } else {
            let d_pct = (aot_d.1 / lazy_d.1.max(1e-9)) * 100.0;
            println!(
                "| {} | {:.3} ms | {:.3} ms ({d_pct:.0}%) | `0x{:08X}` |",
                s.name, aot_d.1, lazy_d.1, aot_d.0
            );
        }
    }
    println!();
    println!(
        "Note: percentages show Lazy throughput relative to matching AOT mode (100% = parity). Pure-lazy modules compile with `LazyConfig::default()` (`fold_literals=false`, `StaticSlice` reader); Turbo uses `CompileOptions::turbo_fastmem(None)` with `emit_vfp_vectors=false`."
    );
    if let Some(reason) = turbo_skip_reason {
        println!("Note: `Turbo` columns skipped ({reason}).");
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// `--arch ppc32`: synthetic big-endian Gekko/Broadway corpus & benchmarks
// ---------------------------------------------------------------------------

const PPC_DEFAULT_BASE: u32 = 0x8000_0000;
#[cfg(not(target_os = "horizon"))]
const PPC_RAM_BASE: u32 = 0x8020_0000;
#[cfg(not(target_os = "horizon"))]
const PPC_RAM_SIZE: usize = 256 * 1024;
#[cfg(not(target_os = "horizon"))]
const PPC_MAT_ADDR: u32 = PPC_RAM_BASE + 0x1_0000;
#[cfg(not(target_os = "horizon"))]
const PPC_VEC_ADDR: u32 = PPC_RAM_BASE + 0x1_0040;
#[cfg(not(target_os = "horizon"))]
const PPC_ZERO_VEC_ADDR: u32 = PPC_VEC_ADDR + 16;
#[cfg(not(target_os = "horizon"))]
const PPC_OUT_VEC_ADDR: u32 = PPC_ZERO_VEC_ADDR + 16;
#[cfg(not(target_os = "horizon"))]
const PPC_STACK_TOP: u32 = PPC_RAM_BASE + 0x3_FFF0;

#[inline]
fn ppc_d(op: u32, rd: u32, ra: u32, imm: i16) -> u32 {
    (op << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((imm as u16) as u32)
}
#[inline]
fn ppc_du(op: u32, rs: u32, ra: u32, uimm: u16) -> u32 {
    (op << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | (uimm as u32)
}
#[inline]
fn ppc_x(op: u32, rd: u32, ra: u32, rb: u32, xo: u32, rc: bool) -> u32 {
    (op << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((rb & 31) << 11) | (xo << 1) | (rc as u32)
}
#[inline]
fn ppc_xo(rd: u32, ra: u32, rb: u32, xo: u32, rc: bool) -> u32 {
    (31 << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((rb & 31) << 11) | (xo << 1) | (rc as u32)
}
#[inline]
fn ppc_rlwinm(rs: u32, ra: u32, sh: u32, mb: u32, me: u32, rc: bool) -> u32 {
    (21 << 26)
        | ((rs & 31) << 21)
        | ((ra & 31) << 16)
        | ((sh & 31) << 11)
        | ((mb & 31) << 6)
        | ((me & 31) << 1)
        | (rc as u32)
}
#[inline]
fn ppc_i(cur: u32, target: u32, lk: bool) -> u32 {
    let li = target.wrapping_sub(cur);
    (18 << 26) | (li & 0x03FF_FFFC) | (lk as u32)
}
#[inline]
fn ppc_bc(bo: u32, bi: u32, cur: u32, target: u32) -> u32 {
    let bd = target.wrapping_sub(cur);
    (16 << 26) | ((bo & 31) << 21) | ((bi & 31) << 16) | (bd & 0xFFFC)
}
#[inline]
fn ppc_a(op: u32, frd: u32, fra: u32, frb: u32, frc: u32, xo: u32) -> u32 {
    (op << 26) | ((frd & 31) << 21) | ((fra & 31) << 16) | ((frb & 31) << 11) | ((frc & 31) << 6) | (xo << 1)
}
#[inline]
fn ppc_psq(op: u32, fr: u32, ra: u32, w: u32, gqr: u32, disp: i16) -> u32 {
    (op << 26) | ((fr & 31) << 21) | ((ra & 31) << 16) | ((w & 1) << 15) | ((gqr & 7) << 12) | (((disp as u16) as u32) & 0xFFF)
}
#[inline]
fn ppc_mfspr(rd: u32, spr: u32) -> u32 {
    ppc_x(31, rd, spr & 31, (spr >> 5) & 31, 339, false)
}
#[inline]
fn ppc_mtspr(spr: u32, rs: u32) -> u32 {
    ppc_x(31, rs, spr & 31, (spr >> 5) & 31, 467, false)
}
#[inline]
fn ppc_blr() -> u32 {
    0x4E80_0020
}
#[inline]
fn ppc_mr(rd: u32, rs: u32) -> u32 {
    ppc_x(31, rs, rd, rs, 444, false)
}
#[inline]
fn ppc_li32(b: &mut PpcCodeBuilder, rd: u32, val: u32) {
    b.emit(ppc_d(15, rd, 0, (val >> 16) as i16));
    if (val & 0xFFFF) != 0 {
        b.emit(ppc_du(24, rd, rd, val as u16));
    }
}

struct PpcCodeBuilder {
    base: u32,
    bytes: Vec<u8>,
}

impl PpcCodeBuilder {
    fn new(base: u32, cap: usize) -> Self {
        Self { base, bytes: Vec::with_capacity(cap) }
    }
    fn here(&self) -> u32 {
        self.base + self.bytes.len() as u32
    }
    fn emit(&mut self, insn: u32) -> u32 {
        let a = self.here();
        self.bytes.extend_from_slice(&insn.to_be_bytes());
        a
    }
    fn patch(&mut self, addr: u32, insn: u32) {
        let off = (addr - self.base) as usize;
        self.bytes[off..off + 4].copy_from_slice(&insn.to_be_bytes());
    }
}

fn emit_synthetic_ppc32_fn(
    b: &mut PpcCodeBuilder,
    seeds: &mut Vec<(u32, SeedSource)>,
    fn_addrs: &mut Vec<u32>,
    idx: u32,
) {
    let fn_addr = b.here();
    let src = if idx == 0 { SeedSource::Entry } else { SeedSource::Hint };
    seeds.push((fn_addr, src));
    fn_addrs.push(fn_addr);

    match idx % 6 {
        0 => {
            // ALU + rotate/shift loop
            b.emit(ppc_d(14, 5, 0, ((idx & 0x1F) + 4) as i16)); // li r5, count
            b.emit(ppc_d(15, 6, 0, 0x0100)); // lis r6, 0x0100
            b.emit(ppc_du(24, 6, 6, 0x0193)); // ori r6, r6, 0x0193
            let hdr = b.here();
            b.emit(ppc_rlwinm(3, 7, 19, 13, 31, false)); // srwi r7, r3, 13
            b.emit(ppc_x(31, 3, 3, 7, 316, false)); // xor r3, r3, r7
            b.emit(ppc_xo(3, 3, 6, 235, false)); // mullw r3, r3, r6
            b.emit(ppc_xo(3, 3, 5, 266, false)); // add r3, r3, r5
            b.emit(ppc_d(13, 5, 5, -1)); // addic. r5, r5, -1
            let back = b.here();
            b.emit(ppc_bc(4, 2, back, hdr)); // bne hdr
            b.emit(ppc_blr());
        }
        1 => {
            // Conditional diamond + big-endian memory + stack frame
            b.emit(ppc_d(37, 1, 1, -16)); // stwu r1, -16(r1)
            b.emit(ppc_d(32, 5, 3, 0)); // lwz r5, 0(r3)
            b.emit(ppc_d(11, 0, 5, (idx & 0x7F) as i16)); // cmpwi r5, imm
            let j_else = b.emit(0);
            b.emit(ppc_d(32, 6, 3, 4)); // lwz r6, 4(r3)
            b.emit(ppc_xo(5, 5, 6, 266, false)); // add r5, r5, r6
            b.emit(ppc_d(36, 5, 3, 8)); // stw r5, 8(r3)
            let j_end = b.emit(0);
            let else_pc = b.here();
            b.emit(ppc_d(14, 5, 5, -((idx & 0x3F) as i16 + 1)));
            b.emit(ppc_x(31, 5, 5, 4, 316, false)); // xor r5, r5, r4
            b.emit(ppc_d(36, 5, 3, 12)); // stw r5, 12(r3)
            let end_pc = b.here();
            b.emit(ppc_mr(3, 5));
            b.emit(ppc_d(14, 1, 1, 16)); // addi r1, r1, 16
            b.emit(ppc_blr());
            b.patch(j_else, ppc_bc(12, 2, j_else, else_pc));
            b.patch(j_end, ppc_i(j_end, end_pc, false));
        }
        2 => {
            // Direct `bl` caller
            b.emit(ppc_d(37, 1, 1, -16));
            b.emit(ppc_mfspr(0, 8));
            b.emit(ppc_d(36, 0, 1, 20));
            b.emit(ppc_d(36, 29, 1, 8));
            b.emit(ppc_mr(29, 3));
            if fn_addrs.len() >= 3 {
                let t1 = fn_addrs[fn_addrs.len() - 2];
                let t2 = fn_addrs[fn_addrs.len() - 3];
                let c1 = b.here();
                b.emit(ppc_i(c1, t1, true));
                b.emit(ppc_d(36, 30, 1, 12));
                b.emit(ppc_mr(30, 3));
                b.emit(ppc_mr(3, 29));
                let c2 = b.here();
                b.emit(ppc_i(c2, t2, true));
                b.emit(ppc_x(31, 3, 3, 30, 316, false));
                b.emit(ppc_d(32, 30, 1, 12));
            } else {
                b.emit(ppc_d(14, 3, 29, 17));
            }
            b.emit(ppc_d(14, 3, 3, (idx & 0x7F) as i16));
            b.emit(ppc_d(32, 29, 1, 8));
            b.emit(ppc_d(32, 0, 1, 20));
            b.emit(ppc_mtspr(8, 0));
            b.emit(ppc_d(14, 1, 1, 16));
            b.emit(ppc_blr());
        }
        3 => {
            // Gekko Paired Singles + psq_l/psq_st kernel
            b.emit(ppc_psq(56, 0, 3, 0, 0, 0)); // psq_l f0, 0(r3), 0, 0
            b.emit(ppc_psq(56, 1, 3, 0, 0, 8)); // psq_l f1, 8(r3), 0, 0
            b.emit(ppc_a(4, 2, 0, 0, 1, 25)); // ps_mul f2, f0, f1
            b.emit(ppc_a(4, 3, 0, 2, 1, 29)); // ps_madd f3, f0, f1, f2
            b.emit(ppc_a(4, 4, 3, 2, 0, 10)); // ps_sum0 f4, f3, f2, f0
            b.emit(ppc_x(4, 5, 4, 3, 560, false)); // ps_merge01 f5, f4, f3
            b.emit(ppc_psq(60, 5, 3, 0, 0, 16)); // psq_st f5, 16(r3), 0, 0
            b.emit(ppc_d(32, 3, 3, 16));
            b.emit(ppc_blr());
        }
        4 => {
            // Scalar FP fmadd/fsel kernel
            b.emit(ppc_d(48, 1, 3, 0)); // lfs f1, 0(r3)
            b.emit(ppc_d(48, 2, 3, 4)); // lfs f2, 4(r3)
            b.emit(ppc_d(50, 3, 3, 8)); // lfd f3, 8(r3)
            b.emit(ppc_a(63, 4, 1, 3, 2, 29)); // fmadd f4, f1, f2, f3
            b.emit(ppc_a(63, 5, 4, 1, 2, 23)); // fsel f5, f4, f2, f1
            b.emit(ppc_a(63, 6, 5, 3, 0, 21)); // fadd f6, f5, f3
            b.emit(ppc_d(52, 6, 3, 16)); // stfs f6, 16(r3)
            b.emit(ppc_d(32, 3, 3, 16));
            b.emit(ppc_blr());
        }
        _ => {
            // Stack-frame ALU with rlwinm/srawi/cr update
            b.emit(ppc_d(37, 1, 1, -32));
            b.emit(ppc_d(36, 3, 1, 8));
            b.emit(ppc_d(36, 4, 1, 12));
            b.emit(ppc_d(32, 5, 1, 8));
            b.emit(ppc_d(32, 6, 1, 12));
            b.emit(ppc_rlwinm(5, 7, 5, 0, 26, false));
            b.emit(ppc_xo(7, 7, 6, 266, false));
            b.emit(ppc_x(31, 7, 8, 2, 824, true)); // srawi. r8, r7, 2
            b.emit(ppc_d(11, 0, 8, (idx & 0xFF) as i16));
            let j_le = b.emit(0);
            b.emit(ppc_d(14, 8, 8, 13));
            let j_done = b.emit(0);
            let le_pc = b.here();
            b.emit(ppc_d(14, 8, 8, -7));
            let done_pc = b.here();
            b.emit(ppc_x(31, 8, 3, 5, 444, false));
            b.emit(ppc_d(14, 1, 1, 32));
            b.emit(ppc_blr());
            b.patch(j_le, ppc_bc(4, 1, j_le, le_pc));
            b.patch(j_done, ppc_i(j_done, done_pc, false));
        }
    }
}

fn generate_synthetic_ppc32_corpus(base: u32, target_bytes: usize) -> Program {
    let target_bytes = (target_bytes + 3) & !3;
    let mut b = PpcCodeBuilder::new(base, target_bytes + 256);
    let mut seeds = Vec::with_capacity(target_bytes / 48);
    let mut fn_addrs = Vec::with_capacity(target_bytes / 48);
    let mut idx = 0u32;
    while b.bytes.len() + 128 <= target_bytes {
        emit_synthetic_ppc32_fn(&mut b, &mut seeds, &mut fn_addrs, idx);
        idx += 1;
    }
    while b.bytes.len() < target_bytes {
        b.emit(ppc_blr());
    }
    Program::new(Segment::new(base, b.bytes), seeds)
}

#[cfg(not(target_os = "horizon"))]
fn generate_lazy_ppc32_corpus(base: u32, func_count: usize) -> Program {
    let mut b = PpcCodeBuilder::new(base, func_count * 64);
    let mut seeds = Vec::with_capacity(func_count);
    let mut fn_addrs = Vec::with_capacity(func_count);
    for idx in 0..func_count as u32 {
        emit_synthetic_ppc32_fn(&mut b, &mut seeds, &mut fn_addrs, idx);
    }
    Program::new(Segment::new(base, b.bytes), seeds)
}

#[cfg(not(target_os = "horizon"))]
fn build_exec_bench_ppc32(base: u32) -> (Program, [u32; 4]) {
    let mut b = PpcCodeBuilder::new(base, 512);
    let mut seeds = Vec::with_capacity(4);

    // 1. ALU mix (r3 = iters, r4 = seed -> r3)
    let alu_addr = b.here();
    seeds.push((alu_addr, SeedSource::Entry));
    b.emit(ppc_mr(5, 4)); // h = seed
    b.emit(ppc_mr(6, 4)); // s = seed
    ppc_li32(&mut b, 7, 0x0100_0193); // prime
    ppc_li32(&mut b, 8, 0x9E37_79B9); // mix
    b.emit(ppc_d(11, 0, 3, 0)); // cmpwi r3, 0
    let alu_beq = b.emit(0);
    let alu_hdr = b.here();
    b.emit(ppc_rlwinm(5, 9, 19, 13, 31, false)); // t = h >> 13
    b.emit(ppc_x(31, 5, 5, 9, 316, false)); // h ^= t
    b.emit(ppc_xo(5, 5, 7, 235, false)); // h *= prime
    b.emit(ppc_rlwinm(5, 9, 5, 0, 26, false)); // t = h << 5
    b.emit(ppc_x(31, 9, 9, 3, 316, false)); // t ^= i
    b.emit(ppc_xo(5, 5, 9, 266, false)); // h += t
    b.emit(ppc_rlwinm(5, 9, 7, 0, 24, false)); // t = h << 7
    b.emit(ppc_x(31, 6, 6, 9, 316, false)); // s ^= t
    b.emit(ppc_xo(6, 6, 8, 266, false)); // s += mix
    b.emit(ppc_rlwinm(6, 9, 21, 11, 31, false)); // t = s >> 11
    b.emit(ppc_x(31, 5, 5, 9, 316, false)); // h ^= t
    b.emit(ppc_d(13, 3, 3, -1)); // addic. r3, r3, -1
    let alu_back = b.here();
    b.emit(ppc_bc(4, 2, alu_back, alu_hdr)); // bne alu_hdr
    let alu_done = b.here();
    b.emit(ppc_x(31, 5, 3, 6, 316, false)); // xor r3, r5, r6
    b.emit(ppc_blr());
    b.patch(alu_beq, ppc_bc(12, 2, alu_beq, alu_done));

    // 2. Recursive fib(28) (r3 = n -> r3)
    let fib_addr = b.here();
    seeds.push((fib_addr, SeedSource::Hint));
    b.emit(ppc_d(11, 0, 3, 1)); // cmpwi r3, 1
    b.emit(0x4C81_0020); // blelr (BO=4, BI=1)
    b.emit(ppc_d(37, 1, 1, -16)); // stwu r1, -16(r1)
    b.emit(ppc_mfspr(0, 8));
    b.emit(ppc_d(36, 0, 1, 20));
    b.emit(ppc_d(36, 29, 1, 8));
    b.emit(ppc_d(36, 30, 1, 12));
    b.emit(ppc_mr(29, 3));
    b.emit(ppc_d(14, 3, 29, -1));
    let fib_c1 = b.here();
    b.emit(ppc_i(fib_c1, fib_addr, true));
    b.emit(ppc_mr(30, 3));
    b.emit(ppc_d(14, 3, 29, -2));
    let fib_c2 = b.here();
    b.emit(ppc_i(fib_c2, fib_addr, true));
    b.emit(ppc_xo(3, 3, 30, 266, false));
    b.emit(ppc_d(32, 30, 1, 12));
    b.emit(ppc_d(32, 29, 1, 8));
    b.emit(ppc_d(32, 0, 1, 20));
    b.emit(ppc_mtspr(8, 0));
    b.emit(ppc_d(14, 1, 1, 16));
    b.emit(ppc_blr());

    // 3. Big-endian memory stride sum (r3 = base, r4 = words, r5 = reps -> r3)
    let mem_addr = b.here();
    seeds.push((mem_addr, SeedSource::Hint));
    b.emit(ppc_d(14, 6, 0, 0)); // sum = 0
    b.emit(ppc_d(11, 0, 4, 0));
    let mem_z1 = b.emit(0);
    b.emit(ppc_d(11, 0, 5, 0));
    let mem_z2 = b.emit(0);
    let mem_outer = b.here();
    b.emit(ppc_d(14, 7, 3, -4));
    b.emit(ppc_mtspr(9, 4)); // mtctr r4
    let mem_inner = b.here();
    b.emit(ppc_d(33, 8, 7, 4)); // lwzu r8, 4(r7)
    b.emit(ppc_xo(6, 6, 8, 266, false)); // add r6, r6, r8
    let mem_bdnz = b.here();
    b.emit(ppc_bc(16, 0, mem_bdnz, mem_inner)); // bdnz mem_inner
    b.emit(ppc_d(13, 5, 5, -1)); // addic. r5, r5, -1
    let mem_back = b.here();
    b.emit(ppc_bc(4, 2, mem_back, mem_outer));
    let mem_done = b.here();
    b.emit(ppc_mr(3, 6));
    b.emit(ppc_blr());
    b.patch(mem_z1, ppc_bc(12, 2, mem_z1, mem_done));
    b.patch(mem_z2, ppc_bc(12, 2, mem_z2, mem_done));

    // 4. Paired-Singles 4x4 matvec (r3 = mat_addr, r4 = vec_addr, r5 = reps -> r3)
    // Layout at vec_addr: v[0..4], zero[0..4] (+16), out[0..4] (+32).
    let mv_addr = b.here();
    seeds.push((mv_addr, SeedSource::Hint));
    for r in 0..4u32 {
        b.emit(ppc_psq(56, r * 2, 3, 0, 0, (r * 16) as i16));
        b.emit(ppc_psq(56, r * 2 + 1, 3, 0, 0, (r * 16 + 8) as i16));
    }
    b.emit(ppc_psq(56, 8, 4, 0, 0, 0));   // v01
    b.emit(ppc_psq(56, 9, 4, 0, 0, 8));   // v23
    b.emit(ppc_psq(56, 10, 4, 0, 0, 16)); // acc01 = 0
    b.emit(ppc_psq(56, 11, 4, 0, 0, 24)); // acc23 = 0
    b.emit(ppc_d(11, 0, 5, 0));
    let mv_z = b.emit(0);
    b.emit(ppc_mtspr(9, 5)); // mtctr r5
    let mv_loop = b.here();
    for r in 0..4u32 {
        let t = 12 + r;
        b.emit(ppc_a(4, t, r * 2, 0, 8, 25));     // ps_mul t, row_lo, v01
        b.emit(ppc_a(4, t, r * 2 + 1, t, 9, 29)); // ps_madd t, row_hi, v23, t
        b.emit(ppc_a(4, t, t, t, 10, 10));        // ps_sum0 t, t, t, acc01 (ps0 = dot)
    }
    b.emit(ppc_x(4, 16, 12, 13, 528, false)); // ps_merge00 next01, s0, s1
    b.emit(ppc_x(4, 17, 14, 15, 528, false)); // ps_merge00 next23, s2, s3
    b.emit(ppc_a(4, 10, 10, 16, 0, 21)); // ps_add acc01, acc01, next01
    b.emit(ppc_a(4, 11, 11, 17, 0, 21)); // ps_add acc23, acc23, next23
    b.emit(ppc_x(4, 8, 0, 16, 72, false)); // ps_mr v01, next01
    b.emit(ppc_x(4, 9, 0, 17, 72, false)); // ps_mr v23, next23
    let mv_bdnz = b.here();
    b.emit(ppc_bc(16, 0, mv_bdnz, mv_loop));
    let mv_done = b.here();
    b.emit(ppc_psq(60, 10, 4, 0, 0, 32));
    b.emit(ppc_psq(60, 11, 4, 0, 0, 40));
    b.emit(ppc_d(32, 3, 4, 32));
    b.emit(ppc_d(32, 6, 4, 36));
    b.emit(ppc_x(31, 3, 3, 6, 316, false));
    b.emit(ppc_d(32, 6, 4, 40));
    b.emit(ppc_x(31, 3, 3, 6, 316, false));
    b.emit(ppc_d(32, 6, 4, 44));
    b.emit(ppc_x(31, 3, 3, 6, 316, false));
    b.emit(ppc_blr());
    b.patch(mv_z, ppc_bc(12, 2, mv_z, mv_done));

    (
        Program::new(Segment::new(base, b.bytes), seeds),
        [alu_addr, fib_addr, mem_addr, mv_addr],
    )
}

#[cfg(not(target_os = "horizon"))]
fn ref_ppc_alu_mix(mut i: u32, seed: u32) -> u32 {
    let mut h = seed;
    let mut s = seed;
    while i != 0 {
        h ^= h >> 13;
        h = h.wrapping_mul(0x0100_0193);
        h = h.wrapping_add((h << 5) ^ i);
        s ^= h << 7;
        s = s.wrapping_add(0x9E37_79B9);
        h ^= s >> 11;
        i -= 1;
    }
    h ^ s
}

#[cfg(not(target_os = "horizon"))]
fn ref_ppc_fib(n: u32) -> u32 {
    let (mut a, mut b) = (0u32, 1u32);
    for _ in 0..n {
        let c = a.wrapping_add(b);
        a = b;
        b = c;
    }
    a
}

#[cfg(not(target_os = "horizon"))]
fn ref_ppc_mem_sum(words: &[u32], reps: u32) -> u32 {
    let mut sum = 0u32;
    for _ in 0..reps {
        for &w in words {
            sum = sum.wrapping_add(w);
        }
    }
    sum
}

#[cfg(not(target_os = "horizon"))]
fn ref_ppc_ps_matvec(mat: &[f32; 16], vec_in: &[f32; 4], reps: u32) -> u32 {
    let f = |x: f32| x as f64;
    let r = |x: f64| (x as f32) as f64;
    let mut v = [f(vec_in[0]), f(vec_in[1]), f(vec_in[2]), f(vec_in[3])];
    let mut acc = [0.0f64; 4];
    for _ in 0..reps {
        let mut next = [0.0f64; 4];
        for row in 0..4 {
            let m0 = f(mat[row * 4]);
            let m1 = f(mat[row * 4 + 1]);
            let m2 = f(mat[row * 4 + 2]);
            let m3 = f(mat[row * 4 + 3]);
            let t0 = r(m0 * v[0]);
            let t1 = r(m1 * v[1]);
            let u0 = r(m2 * v[2] + t0);
            let u1 = r(m3 * v[3] + t1);
            next[row] = r(u0 + u1);
        }
        for k in 0..4 {
            acc[k] = r(acc[k] + next[k]);
            v[k] = next[k];
        }
    }
    let mut out = 0u32;
    for &x in &acc {
        out ^= (x as f32).to_bits();
    }
    out
}

#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn ppc_stub_read8(_: *mut Ppc32Context, addr: u32) -> u8 {
    panic!("unexpected PPC32 slow read8 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn ppc_stub_read16(_: *mut Ppc32Context, addr: u32) -> u16 {
    panic!("unexpected PPC32 slow read16 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn ppc_stub_read32(_: *mut Ppc32Context, addr: u32) -> u32 {
    panic!("unexpected PPC32 slow read32 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn ppc_stub_write8(_: *mut Ppc32Context, addr: u32, _: u8) {
    panic!("unexpected PPC32 slow write8 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn ppc_stub_write16(_: *mut Ppc32Context, addr: u32, _: u16) {
    panic!("unexpected PPC32 slow write16 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
unsafe extern "C" fn ppc_stub_write32(_: *mut Ppc32Context, addr: u32, _: u32) {
    panic!("unexpected PPC32 slow write32 at 0x{addr:08X}");
}
#[cfg(not(target_os = "horizon"))]
static PPC_BENCH_HOST: Ppc32Host = Ppc32Host::minimal(
    ppc_stub_read8,
    ppc_stub_read16,
    ppc_stub_read32,
    ppc_stub_write8,
    ppc_stub_write16,
    ppc_stub_write32,
);

#[cfg(not(target_os = "horizon"))]
fn make_ppc_ctx(r3: u32, r4: u32, r5: u32, pages_ptr: *const *mut u8) -> Ppc32Context {
    let mut ctx = Ppc32Context::gekko_default();
    ctx.r[1] = PPC_STACK_TOP;
    ctx.r[3] = r3;
    ctx.r[4] = r4;
    ctx.r[5] = r5;
    ctx.budget = i32::MAX;
    ctx.read_pages = pages_ptr;
    ctx.write_pages = pages_ptr;
    ctx.host = &PPC_BENCH_HOST;
    ctx
}

fn run_bench_ppc32(
    size_mb: usize,
    targets: &[HostArch],
    threads: Option<usize>,
    compare_cc: bool,
    lazy_bench: bool,
) -> Result<(), String> {
    println!("Quench Synthetic Benchmark (PPC32 Gekko/Broadway + Paired Singles corpus)");
    println!("=========================================================================");
    let target_bytes = size_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| format!("--size-mb {size_mb} overflows byte count"))?;
    let program = generate_synthetic_ppc32_corpus(PPC_DEFAULT_BASE, target_bytes);
    let text_bytes = program.text.bytes.len();
    let text_hash = program.text.hash();
    let guest_mib = text_bytes as f64 / (1024.0 * 1024.0);

    let t_disc = Instant::now();
    let funcs = ppc32_discover::analyze(&program);
    let disc_ms = t_disc.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Input guest size  : {guest_mib:.2} MiB ({text_bytes} bytes, {} seeds)",
        program.seeds.len()
    );
    println!(
        "Discovered funcs  : {} (analysis: {disc_ms:.2} ms, {:.2} MB/s)",
        funcs.len(),
        (text_bytes as f64 / 1_000_000.0) / (disc_ms / 1000.0).max(1e-9)
    );
    println!();
    println!(
        "| Target | Entries | Discovery (ms) | Total Compile (ms) | Guest (MB/s) | Host (MB/s) | Output (MiB) | Ratio |"
    );
    println!(
        "|--------|--------:|---------------:|-------------------:|-------------:|------------:|-------------:|------:|"
    );

    for &host_arch in targets {
        let options = CompileOptions {
            target: host_arch,
            fold_text_literals: true,
            emit_vfp_vectors: true,
            threads,
            ..CompileOptions::default()
        };
        let t_comp = Instant::now();
        let image = compile_ppc32_program(0, text_hash, &program, &[], options, |_, _| {});
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1000.0;
        let secs = (comp_ms / 1000.0).max(1e-9);
        let out_bytes = image.code.len();
        let out_mib = out_bytes as f64 / (1024.0 * 1024.0);
        let guest_mbps = (text_bytes as f64 / 1_000_000.0) / secs;
        let host_mbps = (out_bytes as f64 / 1_000_000.0) / secs;
        let ratio = out_bytes as f64 / text_bytes as f64;
        println!(
            "| {host_arch:<6} | {:>7} | {disc_ms:>14.2} | {comp_ms:>18.2} | {guest_mbps:>12.2} | {host_mbps:>11.2} | {out_mib:>12.2} | {ratio:>4.2}x |",
            image.entries.len(),
        );
    }

    if compare_cc {
        println!();
        println!("Note: --compare-cc is currently implemented for --arch arm32 only.");
    }

    if lazy_bench {
        println!();
        run_lazy_bench_ppc32(threads)?;
    }

    Ok(())
}

#[cfg(target_os = "horizon")]
fn run_lazy_bench_ppc32(_threads: Option<usize>) -> Result<(), String> {
    println!("Lazy On-Demand Compilation Benchmark (PPC32)");
    println!("--------------------------------------------");
    println!("(skipped on Horizon target)");
    Ok(())
}

#[cfg(not(target_os = "horizon"))]
fn run_lazy_bench_ppc32(threads: Option<usize>) -> Result<(), String> {
    let Some(native_arch) = HostArch::native() else {
        println!("Lazy On-Demand Compilation Benchmark (PPC32)");
        println!("--------------------------------------------");
        println!("(skipped: unsupported native host architecture)");
        return Ok(());
    };

    println!(
        "Lazy On-Demand Compilation Benchmark (PPC32, native {native_arch}, Ppc32Host::minimal, zero interpreter)"
    );
    println!("-----------------------------------------------------------------------------------------");

    // 1. Per-function first-miss latency across 200 distinct PPC32 + Paired Singles functions.
    let corpus = generate_lazy_ppc32_corpus(PPC_DEFAULT_BASE, LAZY_BENCH_FUNCS);
    let keys: Vec<u32> = corpus.seeds.iter().map(|&(addr, _)| addr).collect();
    let code_arc: Arc<[u8]> = Arc::from(corpus.text.bytes.as_slice());
    let default_opts = CompileOptions {
        target: native_arch,
        threads,
        ..CompileOptions::default()
    };
    let loaded = LoadedModule::empty_lazy_for(
        GuestArch::Ppc32,
        default_opts,
        LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: PPC_DEFAULT_BASE,
            bytes: code_arc,
        }),
    )?;

    let ctx = make_ppc_ctx(0, 0, 0, std::ptr::null());
    let mut latencies_ns = Vec::with_capacity(keys.len());
    for &key in &keys {
        let t0 = Instant::now();
        let rx = black_box(loaded.lookup_with_ppc32_ctx(key, &ctx));
        let ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        if rx.is_none() {
            return Err(format!("PPC32 lazy compilation failed for seed key 0x{key:08X}"));
        }
        latencies_ns.push(ns);
    }
    latencies_ns.sort_unstable();
    let stats = loaded.lazy_stats();
    println!();
    println!(
        "### First-Miss Compile Latency ({} distinct PPC32 + Paired Singles functions)",
        keys.len()
    );
    println!();
    println!(
        "| Min (µs) | p50 (µs) | p95 (µs) | p99 (µs) | Max (µs) | Compiled | Emitted (KiB) | Slabs |"
    );
    println!(
        "|---------:|---------:|---------:|---------:|---------:|---------:|--------------:|------:|"
    );
    println!(
        "| {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8} | {:>13.1} | {:>5} |",
        percentile_us(&latencies_ns, 0),
        percentile_us(&latencies_ns, 50),
        percentile_us(&latencies_ns, 95),
        percentile_us(&latencies_ns, 99),
        percentile_us(&latencies_ns, 100),
        stats.compiled_functions,
        stats.compiled_bytes as f64 / 1024.0,
        stats.slab_count,
    );

    // 2. Warm steady-state execution: AOT vs Pure-Lazy (Default & Turbo Fastmem).
    let (ppc_prog, addrs) = build_exec_bench_ppc32(PPC_DEFAULT_BASE);
    let kernel_bytes: Arc<[u8]> = Arc::from(ppc_prog.text.bytes.as_slice());

    let aot_default = compile_ppc32_program(
        0,
        ppc_prog.text.hash(),
        &ppc_prog,
        &[],
        default_opts,
        |_, _| {},
    )
    .into_loaded_exec()?;
    let lazy_default = LoadedModule::empty_lazy_for(
        GuestArch::Ppc32,
        default_opts,
        LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: PPC_DEFAULT_BASE,
            bytes: Arc::clone(&kernel_bytes),
        }),
    )?;

    let mut ram_words_u32 = vec![0u32; MEM_WORDS];
    let mut ram_buf = vec![0u8; PPC_RAM_SIZE];
    for (i, w) in ram_words_u32.iter_mut().enumerate() {
        *w = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(17);
        ram_buf[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    let matrix: [f32; 16] = [
        0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
    ];
    let vec_in: [f32; 4] = [1.1, -0.3, 0.7, -0.9];
    let mat_off = (PPC_MAT_ADDR - PPC_RAM_BASE) as usize;
    for (i, &f) in matrix.iter().enumerate() {
        ram_buf[mat_off + i * 4..mat_off + i * 4 + 4].copy_from_slice(&f.to_bits().to_be_bytes());
    }
    let vec_off = (PPC_VEC_ADDR - PPC_RAM_BASE) as usize;
    for (i, &f) in vec_in.iter().enumerate() {
        ram_buf[vec_off + i * 4..vec_off + i * 4 + 4].copy_from_slice(&f.to_bits().to_be_bytes());
    }
    let zero_off = (PPC_ZERO_VEC_ADDR - PPC_RAM_BASE) as usize;
    ram_buf[zero_off..zero_off + 32].fill(0);
    let _ = PPC_OUT_VEC_ADDR;

    let mut pages = vec![std::ptr::null_mut::<u8>(); 1 << 20];
    let ram_page_base = (PPC_RAM_BASE >> 12) as usize;
    for p in 0..(PPC_RAM_SIZE / 4096) {
        pages[ram_page_base + p] = unsafe { ram_buf.as_mut_ptr().add(p * 4096) };
    }

    #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
    let turbo_pair: Result<(FastmemArena, LoadedModule, [*const u8; 4], LoadedModule), String> = (|| {
        let mut arena = FastmemArena::new_4gb()?;
        arena.map_ram(PPC_RAM_BASE, PPC_RAM_SIZE)?;
        arena.write_slice(PPC_RAM_BASE, &ram_buf)?;
        let mut turbo_opts = CompileOptions::turbo_fastmem(None);
        turbo_opts.target = native_arch;
        turbo_opts.threads = threads;
        let aot_turbo = compile_ppc32_program(
            0,
            ppc_prog.text.hash(),
            &ppc_prog,
            &[],
            turbo_opts,
            |_, _| {},
        )
        .into_loaded_exec()?;
        let mut aot_turbo_entries = [std::ptr::null::<u8>(); 4];
        for (i, &addr) in addrs.iter().enumerate() {
            aot_turbo_entries[i] = aot_turbo
                .lookup(addr)
                .ok_or_else(|| format!("missing PPC32 AOT turbo entry 0x{addr:08X}"))?;
        }
        let lazy_turbo = LoadedModule::empty_lazy_for(
            GuestArch::Ppc32,
            turbo_opts,
            LazyConfig::default()
                .with_emit_vfp_vectors(false)
                .with_reader(CodeReader::StaticSlice {
                    base: PPC_DEFAULT_BASE,
                    bytes: Arc::clone(&kernel_bytes),
                }),
        )?;
        Ok((arena, aot_turbo, aot_turbo_entries, lazy_turbo))
    })();
    #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
    let turbo_pair: Result<((), (), [*const u8; 4], ()), String> =
        Err("4 GiB fastmem requires a 64-bit non-Horizon host".to_owned());

    let (turbo, turbo_skip_reason) = match turbo_pair {
        Ok(t) => (Some(t), None),
        Err(reason) => (None, Some(reason)),
    };

    let warm_ctx = make_ppc_ctx(0, 0, 0, pages.as_ptr());
    let mut aot_default_entries = [std::ptr::null::<u8>(); 4];
    let mut lazy_default_entries = [std::ptr::null::<u8>(); 4];
    for (i, &addr) in addrs.iter().enumerate() {
        aot_default_entries[i] = aot_default
            .lookup_with_ppc32_ctx(addr, &warm_ctx)
            .ok_or_else(|| format!("missing PPC32 AOT default entry 0x{addr:08X}"))?;
        lazy_default_entries[i] = lazy_default
            .lookup_with_ppc32_ctx(addr, &warm_ctx)
            .ok_or_else(|| format!("missing PPC32 lazy default entry 0x{addr:08X}"))?;
    }

    #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
    let lazy_turbo_entries = if let Some((arena, _, _, lazy_turbo)) = &turbo {
        let arena_ctx = make_ppc_ctx(0, 0, 0, arena.base_ptr() as *const *mut u8);
        let mut entries = [std::ptr::null::<u8>(); 4];
        for (i, &addr) in addrs.iter().enumerate() {
            entries[i] = lazy_turbo
                .lookup_with_ppc32_ctx(addr, &arena_ctx)
                .ok_or_else(|| format!("missing PPC32 lazy turbo entry 0x{addr:08X}"))?;
        }
        Some(entries)
    } else {
        None
    };

    struct PpcKernelSpec {
        name: &'static str,
        idx: usize,
        r3: u32,
        r4: u32,
        r5: u32,
        expected: u32,
    }
    let specs = [
        PpcKernelSpec {
            name: "ALU mix (100k)",
            idx: 0,
            r3: ALU_ITERS,
            r4: ALU_SEED,
            r5: 0,
            expected: ref_ppc_alu_mix(ALU_ITERS, ALU_SEED),
        },
        PpcKernelSpec {
            name: "Recursive fib(28)",
            idx: 1,
            r3: FIB_N,
            r4: 0,
            r5: 0,
            expected: ref_ppc_fib(FIB_N),
        },
        PpcKernelSpec {
            name: "BE mem stride sum (64K x200)",
            idx: 2,
            r3: PPC_RAM_BASE,
            r4: MEM_WORDS as u32,
            r5: MEM_REPS,
            expected: ref_ppc_mem_sum(&ram_words_u32, MEM_REPS),
        },
        PpcKernelSpec {
            name: "Paired-Singles 4x4 matvec (25k)",
            idx: 3,
            r3: PPC_MAT_ADDR,
            r4: PPC_VEC_ADDR,
            r5: MATVEC_REPS,
            expected: ref_ppc_ps_matvec(&matrix, &vec_in, MATVEC_REPS),
        },
    ];

    println!();
    println!(
        "### Warm Steady-State Execution: PPC32 AOT vs Pure-Lazy (median of {BENCH_RUNS} runs after {BENCH_WARMUP} warmup)"
    );
    println!();
    if turbo.is_some() {
        println!(
            "| Kernel | AOT (Default) | Lazy (Default) | AOT (Turbo) | Lazy (Turbo) | Checksum |"
        );
        println!(
            "|--------|--------------:|---------------:|------------:|-------------:|----------|"
        );
    } else {
        println!("| Kernel | AOT (Default) | Lazy (Default) | Checksum |");
        println!("|--------|--------------:|---------------:|----------|");
    }

    for s in &specs {
        let run_mod = |module: &LoadedModule,
                       entry: *const u8,
                       pages_ptr: *const *mut u8,
                       label: &str|
         -> (u32, f64) {
            bench_fn(|| {
                let mut ctx = make_ppc_ctx(
                    black_box(s.r3),
                    black_box(s.r4),
                    black_box(s.r5),
                    pages_ptr,
                );
                unsafe { module.enter_ppc32(&mut ctx, entry) };
                assert_eq!(ctx.exit, EXIT_NONE, "{label} PPC32 kernel {} exited early: {}", s.idx, ctx.exit);
                ctx.r[3]
            })
        };

        let aot_d = run_mod(&aot_default, aot_default_entries[s.idx], pages.as_ptr(), "AOT default");
        let lazy_d = run_mod(&lazy_default, lazy_default_entries[s.idx], pages.as_ptr(), "Lazy default");
        if aot_d.0 != s.expected || lazy_d.0 != s.expected {
            return Err(format!(
                "PPC32 checksum mismatch in '{}': expected=0x{:08X}, AOT=0x{:08X}, Lazy=0x{:08X}",
                s.name, s.expected, aot_d.0, lazy_d.0
            ));
        }

        #[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
        let turbo_res = if let (Some((arena, aot_t, aot_t_entries, lazy_t)), Some(lazy_t_entries)) =
            (&turbo, &lazy_turbo_entries)
        {
            let arena_ptr = arena.base_ptr() as *const *mut u8;
            let at = run_mod(aot_t, aot_t_entries[s.idx], arena_ptr, "AOT turbo");
            let lt = run_mod(lazy_t, lazy_t_entries[s.idx], arena_ptr, "Lazy turbo");
            if at.0 != s.expected || lt.0 != s.expected {
                return Err(format!(
                    "PPC32 turbo checksum mismatch in '{}': expected=0x{:08X}, AOT-T=0x{:08X}, Lazy-T=0x{:08X}",
                    s.name, s.expected, at.0, lt.0
                ));
            }
            Some((at, lt))
        } else {
            None
        };
        #[cfg(not(all(target_pointer_width = "64", not(target_os = "horizon"))))]
        let turbo_res: Option<((u32, f64), (u32, f64))> = None;

        if let Some((at, lt)) = turbo_res {
            let d_pct = (aot_d.1 / lazy_d.1.max(1e-9)) * 100.0;
            let t_pct = (at.1 / lt.1.max(1e-9)) * 100.0;
            println!(
                "| {} | {:.3} ms | {:.3} ms ({d_pct:.0}%) | {:.3} ms | {:.3} ms ({t_pct:.0}%) | `0x{:08X}` |",
                s.name, aot_d.1, lazy_d.1, at.1, lt.1, s.expected
            );
        } else {
            let d_pct = (aot_d.1 / lazy_d.1.max(1e-9)) * 100.0;
            println!(
                "| {} | {:.3} ms | {:.3} ms ({d_pct:.0}%) | `0x{:08X}` |",
                s.name, aot_d.1, lazy_d.1, s.expected
            );
        }
    }
    if let Some(reason) = turbo_skip_reason {
        println!();
        println!("Note: `Turbo` columns skipped ({reason}).");
    }

    Ok(())
}
