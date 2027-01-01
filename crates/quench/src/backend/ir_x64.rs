//! Stage 2 flat micro-IR -> `x86_64` native code backend for Quench.
//!
//! Targets the Quench runtime ABI and reuses
//! [`crate::backend::rt_x64::emit_runtime_stubs_with_pins`],
//! [`crate::backend::rt_x64::emit_override_wrapper`],
//! [`crate::backend::rt_x64::patch_relocs`], and
//! [`crate::backend::rt_x64::finalize_entries_and_origins`]:
//! - `rbx`: `*mut ExecContext` (`offset 0` is [`Arm32Context`])
//! - `r12`: `ctx.read_pages` (`PageTable`) or flat arena base (`Fastmem`)
//! - `r14d`: `ctx.budget` (`i32`) when `emit_budget_checks`, else `ctx.depth`
//! - `r15d`: packed guest `NZCV` in bits `[31:28]` (`N=31, Z=30, C=29, V=28`), bits `[27:0] == 0`
//! - ARM32 pinned GPRs (`RegCacheConfig::x86_64_arm32()`):
//!   `r0=edi`, `r1=esi`, `r2=ebp`, `r3=r13d`, `r4=r9d`, `r13=r8d`
//! - Dynamic GPR cache pool (`HotRegCache`): `[R10, R11, RDX, RCX]` on ARM32,
//!   or `[RDI, RSI, RBP, R13, R9, R8, R10, R11, RDX, RCX]` on `x86_64_generic32()`
//! - `xmm0..xmm2`: scalar SSE2 scratch (strictly `movss`/`movsd` on guest memory; never `movaps`)
//! - `xmm3..xmm15`: 13-slot VFP register cache with loop-persistent locking
//! - Stack frame: `sub rsp, 8` prologue and `add rsp, 8; ret` epilogue whenever
//!   `frame_bytes == 0` (all typical ARM32 functions, matching `audit_x64.rs`).
//!   Only when a function spills `VReg`s or references synthetic `GuestReg(g)` with
//!   `g >= 16` (e.g. 32-GPR MIPS tests via [`compile_ir_function_x64`]) does it
//!   reserve a 16-byte-aligned frame `frame_bytes` inside `body` (after any
//!   `StaleCheck`) and restore it on `Return`, `TailJumpDirect`, and `JumpIndirect`.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::arch::arm32::abi::{
    offsets as arm32_offsets, EXIT_BUDGET, EXIT_SVC, EXIT_UNWIND, RECOMP_DEPTH_LIMIT,
};
use crate::arch::arm32::discover::{
    self, analyze, decode_thumb, key, recompiles, Mode, Program, Segment,
};
use crate::backend::abi::ContextOffsets;
use crate::backend::rt_x64::{
    and_eax_imm32, cmp_eax_imm32, emit_override_wrapper, emit_override_wrapper_for,
    emit_runtime_stubs_for, emit_runtime_stubs_with_pins, emit_sync_mxcsr_from_eax_for,
    finalize_entries_and_origins, patch_relocs, AddrBitSet, FxU32Map, Reloc, RelocKind,
    RuntimeStubs, StubId, UnpatchedX64Fn, VFP_BASE_XMM, VFP_SLOTS,
};
use crate::arch::arm32::lift::{
    fn_kills_flags_on_entry, lift_function_with_scratch, LiftScratch,
};
use crate::arch::GuestArch;
use crate::backend::x64::{
    cc, AluOp as X64Alu, ShiftOp, X64Buf, R10, R11, R12, R14, R15, R8, R9, RAX, RBX, RCX, RDI,
    RDX, RSI, RSP, XMM0, XMM1, XMM2, XMM3,
};
use crate::backend::HostArch;
use crate::binary::{BinaryLayout, OriginData, NO_ORIGIN};
use crate::ir::opt::{optimize_function, IrOptScratch};
use crate::ir::regalloc::{
    analyze_loop_hot_regs, CacheAction, HotRegCache, RegAllocScratch, RegCacheConfig,
    MAX_CACHE_SLOTS,
};
use crate::ir::{
    AluOp, FlagMask, FpBinOp, FpCvtKind, FpMlaOp, FpUnaryOp, FusedAluOp, GuestReg, IrArena,
    IrCond, IrFunction, IrOp, IrWidth, PageGroupInfo, SatOp, ShiftKind, VReg, MAX_GUEST_REGS,
    NO_PAGE_GROUP,
};
use crate::runtime::{CompileOptions, CompiledImage, MemoryMode, MAX_OVERRIDES};

// ---------------------------------------------------------------------------
// Public Entry Points
// ---------------------------------------------------------------------------

/// Compiles a guest binary image described by `layout` and `raw` through the Stage 2
/// IR pipeline into a position-independent x86_64 [`CompiledImage`].
pub fn compile_layout(
    program_id: u64,
    layout: &BinaryLayout,
    raw: &[u8],
    override_addrs: &[u32],
    hints: &[u32],
    options: CompileOptions,
    progress: impl Fn(usize, usize) + Sync,
) -> CompiledImage {
    let image = layout.slice_image(raw);
    let text_hash = image.text.hash();
    let program = image.into_program(override_addrs, hints);
    compile_program(program_id, text_hash, &program, override_addrs, options, progress)
}

/// Compiles a discovered ARM32 [`Program`] through the Stage 2 IR pipeline into a
/// position-independent x86_64 [`CompiledImage`].
pub fn compile_program(
    program_id: u64,
    text_hash: u64,
    program: &Program,
    override_addrs: &[u32],
    options: CompileOptions,
    progress: impl Fn(usize, usize) + Sync,
) -> CompiledImage {
    progress(0, 100);
    let analysis = analyze(program);
    progress(8, 100);

    // Normalize & deduplicate override addresses against discovered function modes.
    let mut override_keys: Vec<u32> = Vec::with_capacity(override_addrs.len().min(MAX_OVERRIDES));
    let mut override_map =
        FxU32Map::with_capacity((override_addrs.len().min(MAX_OVERRIDES) * 2).max(8));
    for (i, &ovr_raw) in override_addrs.iter().enumerate() {
        let ovr_addr = ovr_raw & !1;
        let f_key = match analysis.functions.get(&ovr_addr) {
            Some(f) => key(ovr_addr, f.mode),
            None => ovr_raw,
        };
        if override_map.contains(f_key) {
            log::warn!("skipping duplicate override 0x{ovr_raw:08X} (normalized 0x{f_key:08X})");
            continue;
        }
        if override_keys.len() >= MAX_OVERRIDES {
            log::warn!(
                "override limit ({MAX_OVERRIDES}) reached; ignoring {} remaining override(s)",
                override_addrs.len() - i
            );
            break;
        }
        let slot = override_keys.len() as u32;
        override_keys.push(f_key);
        override_map.insert(f_key, slot);
    }

    let raw_funcs: Vec<(u32, discover::Function)> = analysis
        .functions
        .into_iter()
        .filter(|(entry, f)| recompiles(*entry, f))
        .collect();
    let mut raw_idx_by_addr = FxU32Map::with_capacity(raw_funcs.len());
    let mut total_insns = 0usize;
    for (idx, (entry, f)) in raw_funcs.iter().enumerate() {
        raw_idx_by_addr.insert(*entry, idx as u32);
        total_insns += f.instructions.len();
    }

    // Global 1.0x instruction deduplication matching `emit_x64::compile_program`.
    let mut owner_of = FxU32Map::with_capacity(total_insns.max(raw_funcs.len()));
    let mut global_labels = AddrBitSet::for_segment(&program.text);
    for (entry, f) in &raw_funcs {
        let f_key = key(*entry, f.mode);
        owner_of.insert(f_key, f_key);
        for &lbl in &f.labels {
            global_labels.insert(key(lbl, f.mode));
        }
    }
    // Overridden functions claim their full instruction set first so raw body stays intact.
    for &f_key in &override_keys {
        let ovr_addr = f_key & !1;
        if let Some(idx) = raw_idx_by_addr.get(ovr_addr) {
            let f = &raw_funcs[idx as usize].1;
            let owner_key = key(ovr_addr, f.mode);
            for &addr in &f.instructions {
                owner_of.insert_if_vacant(key(addr, f.mode), owner_key);
            }
        }
    }
    for (entry, f) in &raw_funcs {
        let f_key = key(*entry, f.mode);
        for &addr in &f.instructions {
            owner_of.insert_if_vacant(key(addr, f.mode), f_key);
        }
    }
    drop(raw_idx_by_addr);

    for (_, f) in &raw_funcs {
        for &addr in &f.instructions {
            let a_key = key(addr, f.mode);
            let sz = insn_size(f.mode, &program.text, addr);
            let next = addr.wrapping_add(sz);
            let n_key = key(next, f.mode);
            if let (Some(o1), Some(o2)) = (owner_of.get(a_key), owner_of.get(n_key)) {
                if o1 != o2 {
                    global_labels.insert(n_key);
                }
            }
        }
    }

    let mut dedup_funcs: Vec<(u32, discover::Function)> = Vec::with_capacity(raw_funcs.len());
    let mut known_targets = AddrBitSet::for_segment(&program.text);
    for (entry, f) in raw_funcs {
        let f_key = key(entry, f.mode);
        let all_owned = f
            .instructions
            .iter()
            .all(|&a| owner_of.get(key(a, f.mode)) == Some(f_key));
        let instructions = if all_owned {
            f.instructions
        } else {
            f.instructions
                .into_iter()
                .filter(|&a| owner_of.get(key(a, f.mode)) == Some(f_key))
                .collect()
        };
        if instructions.is_empty() {
            continue;
        }
        let mut labels = BTreeSet::new();
        for &a in &instructions {
            if global_labels.contains(key(a, f.mode)) {
                labels.insert(a);
            }
        }
        if labels.contains(&entry) {
            known_targets.insert(f_key);
        }
        dedup_funcs.push((
            entry,
            discover::Function { source: f.source, mode: f.mode, instructions, labels },
        ));
    }
    drop(owner_of);
    drop(global_labels);

    let mut kills_flags_on_entry = AddrBitSet::for_segment(&program.text);
    for (entry, f) in &dedup_funcs {
        let f_key = key(*entry, f.mode);
        if known_targets.contains(f_key)
            && !override_map.contains(f_key)
            && fn_kills_flags_on_entry(&program.text, *entry, f.mode, &f.instructions)
        {
            kills_flags_on_entry.insert(f_key);
        }
    }

    let total_funcs = dedup_funcs.len().max(1);
    let done_funcs = AtomicUsize::new(0);
    const CHUNK: usize = 256;
    let reg_cfg = RegCacheConfig::x86_64_arm32();
    let known_fn = |k: u32| known_targets.contains(k);
    let kills_fn = |k: u32| kills_flags_on_entry.contains(k);

    let compile_chunk = |scratch: &mut WorkerScratch,
                         chunk_idx: usize,
                         slice: &[(u32, discover::Function)]|
     -> CompiledChunk {
        let base_idx = chunk_idx * CHUNK;
        let mut chunk = CompiledChunk {
            code: Vec::with_capacity(slice.iter().map(|(_, f)| f.instructions.len() * 16 + 32).sum()),
            funcs: Vec::with_capacity(slice.len()),
            labels: Vec::with_capacity(slice.len() * 2),
            relocs: Vec::with_capacity(slice.len() * 3),
            spans: Vec::with_capacity(slice.len() * 2),
            cold_fault_descs: Vec::new(),
        };
        for (i, (entry, func)) in slice.iter().enumerate() {
            let f_idx = (base_idx + i) as u32;
            scratch.arena.clear();
            lift_function_with_scratch(
                *entry,
                func,
                f_idx,
                &program.text,
                &known_fn,
                &kills_fn,
                options,
                &mut scratch.arena,
                &mut scratch.lift,
            );
            optimize_function(&mut scratch.arena, options, &mut scratch.opt);
            scratch.arena.compute_preds_and_loops();
            compile_ir_into_chunk(
                &scratch.arena,
                *entry,
                func,
                &program.text,
                &known_targets,
                options,
                options.emit_stale_checks,
                reg_cfg,
                false,
                true,
                ContextOffsets::ARM32,
                Some(scratch.opt.live_in_flags()),
                &mut scratch.reg_alloc,
                &mut scratch.cg,
                &mut chunk,
            );
        }
        let prev = done_funcs.fetch_add(slice.len(), Ordering::Relaxed) + slice.len();
        let pct = 10 + (prev * 82) / total_funcs;
        progress(pct.min(92), 100);
        chunk
    };

    let compiled_chunks: Vec<CompiledChunk> =
        if cfg!(target_os = "horizon") || options.threads.is_some() {
            let num_threads = options.threads.unwrap_or(3).max(1);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .stack_size(2 * 1024 * 1024)
                .thread_name(|i| format!("ir-x64-{i}"))
                .build();
            match pool {
                Ok(pool) => pool.install(|| {
                    dedup_funcs
                        .par_chunks(CHUNK)
                        .enumerate()
                        .map_init(WorkerScratch::new, |sc, (ci, sl)| compile_chunk(sc, ci, sl))
                        .collect()
                }),
                Err(_) => {
                    let mut sc = WorkerScratch::new();
                    dedup_funcs
                        .chunks(CHUNK)
                        .enumerate()
                        .map(|(ci, sl)| compile_chunk(&mut sc, ci, sl))
                        .collect()
                }
            }
        } else if dedup_funcs.len() < CHUNK * 2 {
            let mut sc = WorkerScratch::new();
            dedup_funcs
                .chunks(CHUNK)
                .enumerate()
                .map(|(ci, sl)| compile_chunk(&mut sc, ci, sl))
                .collect()
        } else {
            dedup_funcs
                .par_chunks(CHUNK)
                .enumerate()
                .map_init(WorkerScratch::new, |sc, (ci, sl)| compile_chunk(sc, ci, sl))
                .collect()
        };

    let total_code: usize = compiled_chunks.iter().map(|c| c.code.len()).sum();
    let total_labels: usize = compiled_chunks.iter().map(|c| c.labels.len()).sum();
    let total_relocs: usize = compiled_chunks.iter().map(|c| c.relocs.len()).sum();
    let total_faults: usize = compiled_chunks.iter().map(|c| c.cold_fault_descs.len()).sum();
    let mut final_buf =
        X64Buf::with_capacity(4096 + total_code + override_keys.len() * 96 + total_faults * 20);
    let stubs = emit_runtime_stubs_with_pins(
        &mut final_buf,
        options.emit_budget_checks,
        true,
        options.memory_mode,
    );

    let mut prologue_bytes = FxU32Map::with_capacity(total_funcs);
    let mut body_bytes = FxU32Map::with_capacity(total_funcs);
    let mut entries_raw: Vec<(u32, u8, u32, u32)> =
        Vec::with_capacity(total_labels + override_keys.len());
    let mut all_relocs: Vec<(usize, RelocKind)> =
        Vec::with_capacity(total_relocs + override_keys.len() * 2);
    let mut all_cold_faults: Vec<ColdFaultDesc> = Vec::with_capacity(total_faults);
    let mut all_faults: Vec<(u32, u32)> = Vec::with_capacity(total_faults);
    let mut functions_spans: Vec<(u32, Vec<(u32, u32)>)> = Vec::with_capacity(total_funcs);

    let mut func_idx: u32 = 0;
    for chunk in compiled_chunks {
        let pad = (32 - (final_buf.pos() & 31)) & 31;
        if pad != 0 {
            final_buf.nop_n(pad);
        }
        let chunk_base = final_buf.pos();
        final_buf.bytes.extend_from_slice(&chunk.code);
        for &(disp_pos, kind) in &chunk.relocs {
            all_relocs.push((chunk_base + disp_pos as usize, kind));
        }
        for d in &chunk.cold_fault_descs {
            all_cold_faults.push(ColdFaultDesc {
                fault_pos: chunk_base as u32 + d.fault_pos,
                resume_pos: chunk_base as u32 + d.resume_pos,
                packed: d.packed,
            });
        }
        for fm in chunk.funcs {
            let f_key = key(fm.entry, fm.mode);
            let func_base = chunk_base + fm.base_off as usize;
            let ls = fm.label_start as usize;
            let le = ls + fm.label_len as usize;
            for &(l_key, byte_in_chunk) in &chunk.labels[ls..le] {
                let byte_off = (chunk_base + byte_in_chunk as usize) as u32;
                let prio = if l_key == f_key { 1 } else { 0 };
                entries_raw.push((l_key, prio, byte_off, func_idx));
            }
            if fm.entry_local != u32::MAX {
                let raw_prologue = func_base as u32;
                let raw_body = (func_base + fm.entry_local as usize) as u32;
                if let Some(ovr_idx) = override_map.get(f_key) {
                    let (ovr_prologue, ovr_body, ovr_relocs) =
                        emit_override_wrapper(&mut final_buf, ovr_idx as usize, raw_body, f_key);
                    prologue_bytes.insert(f_key, ovr_prologue as u32);
                    body_bytes.insert(f_key, ovr_body as u32);
                    entries_raw.push((f_key, 2, ovr_body as u32, NO_ORIGIN));
                    for rel in ovr_relocs {
                        all_relocs.push((rel.local_disp_pos as usize, rel.kind));
                    }
                } else {
                    prologue_bytes.insert(f_key, raw_prologue);
                    body_bytes.insert(f_key, raw_body);
                }
            }
            let ss = fm.span_start as usize;
            let se = ss + fm.span_len as usize;
            functions_spans.push((fm.entry, chunk.spans[ss..se].to_vec()));
            func_idx += 1;
        }
    }

    emit_cold_fault_tail(&mut final_buf, &stubs, &all_cold_faults, &mut all_faults);
    patch_relocs(&mut final_buf, &stubs, &prologue_bytes, &body_bytes, all_relocs);
    progress(96, 100);
    let (entries, origins) =
        finalize_entries_and_origins(&program.text, entries_raw, &functions_spans);
    progress(100, 100);

    all_faults.sort_unstable_by_key(|&(f, _)| f);
    CompiledImage {
        guest_arch: GuestArch::Arm32,
        host_arch: HostArch::X86_64,
        flags: options.cache_flags(),
        fastmem_mask: match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable | MemoryMode::FaultFastmem => None,
        },
        program_id,
        text_hash,
        enter_offset: stubs.enter as u32,
        code: final_buf.into_bytes(),
        entries,
        origins,
        override_keys,
        fault_entries: all_faults,
    }
}

/// Persistent reusable scratch buffers for lazy IR-to-x86_64 single-function compilation.
pub(crate) struct LazyIrScratch(WorkerScratch);

impl LazyIrScratch {
    pub(crate) fn new() -> Self {
        Self(WorkerScratch::new())
    }
}

/// Compiles a single discovered ARM32 function into an unpatched, relocatable
/// [`UnpatchedX64Fn`] for Quench's lazy on-demand JIT slab runtime.
#[allow(dead_code)]
pub(crate) fn compile_single_unpatched(
    entry: u32,
    func: &discover::Function,
    text: &Segment,
    options: CompileOptions,
) -> UnpatchedX64Fn {
    let mut scratch = LazyIrScratch::new();
    compile_single_unpatched_with_scratch(entry, func, text, options, &mut scratch)
}

/// Like [`compile_single_unpatched`], reusing persistent [`LazyIrScratch`] buffers and
/// avoiding the intermediate `CompiledChunk` copy and full-segment `AddrBitSet` allocation.
pub(crate) fn compile_single_unpatched_with_scratch(
    entry: u32,
    func: &discover::Function,
    text: &Segment,
    options: CompileOptions,
    scratch: &mut LazyIrScratch,
) -> UnpatchedX64Fn {
    let entry_aligned = entry & !1;
    let self_key = key(entry_aligned, func.mode);
    let known_targets = AddrBitSet::single(self_key);

    let ws = &mut scratch.0;
    let known_fn = |k: u32| k == self_key;
    let self_kills = fn_kills_flags_on_entry(text, entry_aligned, func.mode, &func.instructions);
    let kills_fn = |k: u32| k == self_key && self_kills;
    lift_function_with_scratch(
        entry_aligned,
        func,
        u32::MAX,
        text,
        &known_fn,
        &kills_fn,
        options,
        &mut ws.arena,
        &mut ws.lift,
    );
    optimize_function(&mut ws.arena, options, &mut ws.opt);
    ws.arena.compute_preds_and_loops();

    let (entry_local_raw, _has_loop) = emit_ir_function(
        &ws.arena,
        &known_targets,
        options,
        false,
        RegCacheConfig::x86_64_arm32(),
        false,
        true,
        ContextOffsets::ARM32,
        Some(ws.opt.live_in_flags()),
        &mut ws.reg_alloc,
        &mut ws.cg,
    );

    let mut labels = Vec::with_capacity(ws.cg.labels.len());
    for &(g_addr, local_off) in &ws.cg.labels {
        labels.push((key(g_addr, func.mode), local_off));
    }
    let mut relocs = Vec::with_capacity(ws.cg.relocs.len() + ws.cg.cold_fault_descs.len() * 2);
    for rel in &ws.cg.relocs {
        relocs.push((rel.local_disp_pos, rel.kind));
    }
    let mut spans = Vec::with_capacity(func.instructions.len().min(4) + 1);
    collect_func_spans(func, text, options.fold_text_literals, &mut spans);

    let fault_entries = emit_cold_fault_tail_reloc(&mut ws.cg.buf, &ws.cg.cold_fault_descs, &mut relocs);
    let code = ws.cg.buf.bytes().to_vec();
    let entry_local = if entry_local_raw == u32::MAX { 0 } else { entry_local_raw };
    UnpatchedX64Fn {
        code,
        align: 32,
        entry_key: self_key,
        entry_local,
        labels,
        spans,
        fault_entries,
        relocs,
    }
}

/// Standalone helper compiling a synthetic [`IrFunction`] (including 32+-GPR
/// MIPS-style functions via `RegCacheConfig::x86_64_generic32()`) into a runnable
/// [`CompiledImage`] with full `emit_runtime_stubs` header and patched relocs.
///
/// Guest GPRs `0..16` map directly to `[rbx + CTX_R0 + g*4]` (`Arm32Context::r`).
/// Extended guest GPRs `16..64` live in a zero-initialized frame-local stack array.
pub fn compile_ir_function_x64(
    func: &IrFunction,
    options: CompileOptions,
    reg_cfg: RegCacheConfig,
) -> CompiledImage {
    let mut cloned = IrFunction {
        ops: func.ops.clone(),
        blocks: func.blocks.clone(),
        page_groups: func.page_groups.clone(),
        guest_to_block: func.guest_to_block.clone(),
        next_vreg: func.next_vreg,
        entry_guest_pc: func.entry_guest_pc,
        entry_thumb: func.entry_thumb,
        func_idx: func.func_idx,
        is_entry: func.is_entry,
    };
    let mut opt_scratch = IrOptScratch::new();
    let mut reg_scratch = RegAllocScratch::new();
    let mut cg_scratch = CodegenScratch::new();
    optimize_function(&mut cloned, options, &mut opt_scratch);
    cloned.compute_preds_and_loops();

    let sync_arm32_pins = reg_cfg.pinned == RegCacheConfig::x86_64_arm32().pinned;
    let mut final_buf = X64Buf::with_capacity(4096 + cloned.ops.len() * 16 + 64);
    let stubs: RuntimeStubs = emit_runtime_stubs_with_pins(
        &mut final_buf,
        options.emit_budget_checks,
        sync_arm32_pins,
        options.memory_mode,
    );
    let pad = (32 - (final_buf.pos() & 31)) & 31;
    if pad != 0 {
        final_buf.nop_n(pad);
    }

    let empty_seg = Segment::empty(0);
    let entry_key = cloned.entry_guest_pc | (cloned.entry_thumb as u32);
    let mut known_targets = AddrBitSet::for_segment(&empty_seg);
    known_targets.insert(entry_key);

    let func_base = final_buf.pos();
    let (entry_local, _has_loop) = emit_ir_function(
        &cloned,
        &known_targets,
        options,
        false,
        reg_cfg,
        true,
        sync_arm32_pins,
        ContextOffsets::ARM32,
        Some(opt_scratch.live_in_flags()),
        &mut reg_scratch,
        &mut cg_scratch,
    );
    final_buf.bytes.extend_from_slice(cg_scratch.buf.bytes());

    let mut prologue_bytes = FxU32Map::with_capacity(4);
    let mut body_bytes = FxU32Map::with_capacity(4);
    let body_off = (func_base + entry_local as usize) as u32;
    prologue_bytes.insert(entry_key, func_base as u32);
    body_bytes.insert(entry_key, body_off);

    let relocs = cg_scratch
        .relocs
        .iter()
        .map(|r| (func_base + r.local_disp_pos as usize, r.kind));
    patch_relocs(&mut final_buf, &stubs, &prologue_bytes, &body_bytes, relocs);

    let mut entries = Vec::with_capacity(cg_scratch.labels.len() + 1);
    entries.push((entry_key, body_off));
    for &(g_addr, local_off) in &cg_scratch.labels {
        let l_key = g_addr | (cloned.entry_thumb as u32);
        if l_key != entry_key {
            entries.push((l_key, (func_base + local_off as usize) as u32));
        }
    }
    entries.sort_unstable_by_key(|&(k, _)| k);
    entries.dedup_by_key(|e| e.0);

    let mut fault_entries = Vec::with_capacity(cg_scratch.cold_fault_descs.len());
    let cold_descs: Vec<ColdFaultDesc> = cg_scratch
        .cold_fault_descs
        .iter()
        .map(|d| ColdFaultDesc {
            fault_pos: func_base as u32 + d.fault_pos,
            resume_pos: func_base as u32 + d.resume_pos,
            packed: d.packed,
        })
        .collect();
    emit_cold_fault_tail(&mut final_buf, &stubs, &cold_descs, &mut fault_entries);
    fault_entries.sort_unstable_by_key(|&(f, _)| f);
    let owners = vec![NO_ORIGIN; entries.len()];
    CompiledImage {
        guest_arch: GuestArch::Arm32,
        host_arch: HostArch::X86_64,
        flags: options.cache_flags(),
        fastmem_mask: match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable | MemoryMode::FaultFastmem => None,
        },
        program_id: 0,
        text_hash: 0,
        enter_offset: stubs.enter as u32,
        code: final_buf.into_bytes(),
        entries,
        origins: OriginData { owners, ..OriginData::default() },
        override_keys: Vec::new(),
        fault_entries,
    }
}

/// Compiles a slice of already-lifted PPC32 [`IrFunction`]s into a position-independent
/// x86_64 [`CompiledImage`] targeting [`ContextOffsets::PPC32`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_ppc32_ir_x64(
    program_id: u64,
    text_hash: u64,
    ir_funcs: &mut [IrFunction],
    origins: OriginData,
    override_keys: Vec<u32>,
    options: CompileOptions,
    on_progress: impl Fn(usize, usize) + Sync,
) -> CompiledImage {
    let abi = ContextOffsets::PPC32;
    let reg_cfg = RegCacheConfig::x86_64_ppc32();
    let total_funcs = ir_funcs.len().max(1);

    let mut override_map = FxU32Map::with_capacity((override_keys.len() * 2).max(8));
    for (slot, &ovr_key) in override_keys.iter().enumerate() {
        override_map.insert(ovr_key & !3, slot as u32);
    }

    let mut known_targets = if let Some(first) = ir_funcs.first() {
        let mut min_pc = first.entry_guest_pc & !3;
        let mut max_pc = min_pc;
        for f in ir_funcs.iter().skip(1) {
            let k = f.entry_guest_pc & !3;
            min_pc = min_pc.min(k);
            max_pc = max_pc.max(k);
        }
        AddrBitSet::for_range(min_pc, (max_pc - min_pc) as usize)
    } else {
        AddrBitSet::single(0)
    };
    for f in ir_funcs.iter() {
        known_targets.insert(f.entry_guest_pc & !3);
    }
    known_targets.finalize();

    struct Ppc32Scratch {
        opt: IrOptScratch,
        reg_alloc: RegAllocScratch,
        cg: CodegenScratch,
    }
    impl Ppc32Scratch {
        fn new() -> Self {
            Self {
                opt: IrOptScratch::new(),
                reg_alloc: RegAllocScratch::new(),
                cg: CodegenScratch::new(),
            }
        }
    }
    struct Ppc32ChunkOut {
        code: Vec<u8>,
        entries: Vec<(u32, u8, u32, u32)>,
        relocs: Vec<(u32, RelocKind)>,
        funcs: Vec<(u32, u32, u32)>,
        cold_fault_descs: Vec<ColdFaultDesc>,
    }

    const CHUNK: usize = 256;
    let done_funcs = AtomicUsize::new(0);
    let compile_chunk =
        |sc: &mut Ppc32Scratch, chunk_idx: usize, slice: &mut [IrFunction]| -> Ppc32ChunkOut {
            let base_idx = chunk_idx * CHUNK;
            let mut out = Ppc32ChunkOut {
                code: Vec::with_capacity(slice.len() * 128),
                entries: Vec::with_capacity(slice.len() * 2),
                relocs: Vec::with_capacity(slice.len() * 3),
                funcs: Vec::with_capacity(slice.len()),
                cold_fault_descs: Vec::new(),
            };
            for (i, ir) in slice.iter_mut().enumerate() {
                let func_idx = (base_idx + i) as u32;
                let f_key = ir.entry_guest_pc & !3;
                optimize_function(ir, options, &mut sc.opt);
                ir.compute_preds_and_loops();
                let (entry_local, _has_loop) = emit_ir_function(
                    ir,
                    &known_targets,
                    options,
                    options.emit_stale_checks,
                    reg_cfg,
                    false,
                    false,
                    abi,
                    Some(sc.opt.live_in_flags()),
                    &mut sc.reg_alloc,
                    &mut sc.cg,
                );
                let pad = (32 - (out.code.len() & 31)) & 31;
                if pad != 0 {
                    out.code.resize(out.code.len() + pad, 0x90);
                }
                let func_base = out.code.len();
                out.code.extend_from_slice(sc.cg.buf.bytes());
                for rel in &sc.cg.relocs {
                    out.relocs.push((func_base as u32 + rel.local_disp_pos, rel.kind));
                }
                for d in &sc.cg.cold_fault_descs {
                    out.cold_fault_descs.push(ColdFaultDesc {
                        fault_pos: func_base as u32 + d.fault_pos,
                        resume_pos: func_base as u32 + d.resume_pos,
                        packed: d.packed,
                    });
                }
                for &(g_addr, local_off) in &sc.cg.labels {
                    let l_key = g_addr & !3;
                    let prio = if l_key == f_key { 1 } else { 0 };
                    out.entries
                        .push((l_key, prio, (func_base + local_off as usize) as u32, func_idx));
                }
                if entry_local != u32::MAX {
                    out.funcs
                        .push((f_key, func_base as u32, func_base as u32 + entry_local));
                }
            }
            let prev = done_funcs.fetch_add(slice.len(), Ordering::Relaxed) + slice.len();
            on_progress(prev, total_funcs);
            out
        };

    let compiled_chunks: Vec<Ppc32ChunkOut> = if cfg!(not(target_os = "horizon"))
        && options.threads.is_none()
        && ir_funcs.len() < CHUNK * 2
    {
        let mut sc = Ppc32Scratch::new();
        ir_funcs
            .chunks_mut(CHUNK)
            .enumerate()
            .map(|(ci, sl)| compile_chunk(&mut sc, ci, sl))
            .collect()
    } else {
        let num_threads = options
            .threads
            .unwrap_or_else(|| {
                if cfg!(target_os = "horizon") {
                    3
                } else {
                    std::thread::available_parallelism().map_or(3, |n| n.get().clamp(1, 16))
                }
            })
            .max(1);
        if num_threads == 1 {
            let mut sc = Ppc32Scratch::new();
            ir_funcs
                .chunks_mut(CHUNK)
                .enumerate()
                .map(|(ci, sl)| compile_chunk(&mut sc, ci, sl))
                .collect()
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .stack_size(2 * 1024 * 1024)
                .thread_name(|i| format!("ir-ppc-x64-{i}"))
                .build();
            match pool {
                Ok(pool) => pool.install(|| {
                    ir_funcs
                        .par_chunks_mut(CHUNK)
                        .enumerate()
                        .map_init(Ppc32Scratch::new, |sc, (ci, sl)| compile_chunk(sc, ci, sl))
                        .collect()
                }),
                Err(_) => {
                    let mut sc = Ppc32Scratch::new();
                    ir_funcs
                        .chunks_mut(CHUNK)
                        .enumerate()
                        .map(|(ci, sl)| compile_chunk(&mut sc, ci, sl))
                        .collect()
                }
            }
        }
    };

    let total_code: usize = compiled_chunks.iter().map(|c| c.code.len()).sum();
    let total_entries: usize = compiled_chunks.iter().map(|c| c.entries.len()).sum();
    let total_relocs: usize = compiled_chunks.iter().map(|c| c.relocs.len()).sum();
    let total_faults: usize = compiled_chunks.iter().map(|c| c.cold_fault_descs.len()).sum();
    let mut final_buf =
        X64Buf::with_capacity(4096 + total_code + override_keys.len() * 96 + total_faults * 20);
    let stubs = emit_runtime_stubs_for(
        &mut final_buf,
        options.emit_budget_checks,
        false,
        abi,
        options.memory_mode,
    );

    let mut prologue_bytes = FxU32Map::with_capacity(total_funcs);
    let mut body_bytes = FxU32Map::with_capacity(total_funcs);
    let mut entries_raw: Vec<(u32, u8, u32, u32)> =
        Vec::with_capacity(total_entries + override_keys.len());
    let mut all_relocs: Vec<(usize, RelocKind)> =
        Vec::with_capacity(total_relocs + override_keys.len() * 2);
    let mut all_cold_faults: Vec<ColdFaultDesc> = Vec::with_capacity(total_faults);
    let mut all_faults: Vec<(u32, u32)> = Vec::with_capacity(total_faults);

    for chunk in compiled_chunks {
        let pad = (32 - (final_buf.pos() & 31)) & 31;
        if pad != 0 {
            final_buf.nop_n(pad);
        }
        let chunk_base = final_buf.pos();
        final_buf.bytes.extend_from_slice(&chunk.code);
        for (local_disp_pos, kind) in chunk.relocs {
            all_relocs.push((chunk_base + local_disp_pos as usize, kind));
        }
        for d in chunk.cold_fault_descs {
            all_cold_faults.push(ColdFaultDesc {
                fault_pos: chunk_base as u32 + d.fault_pos,
                resume_pos: chunk_base as u32 + d.resume_pos,
                packed: d.packed,
            });
        }
        for (k, prio, local_byte_off, owner) in chunk.entries {
            entries_raw.push((k, prio, chunk_base as u32 + local_byte_off, owner));
        }
        for (f_key, raw_prologue_local, raw_body_local) in chunk.funcs {
            let raw_prologue = chunk_base as u32 + raw_prologue_local;
            let raw_body = chunk_base as u32 + raw_body_local;
            if let Some(ovr_idx) = override_map.get(f_key) {
                let (ovr_prologue, ovr_body, ovr_relocs) =
                    emit_override_wrapper_for(&mut final_buf, ovr_idx as usize, raw_body, f_key, abi);
                prologue_bytes.insert(f_key, ovr_prologue as u32);
                body_bytes.insert(f_key, ovr_body as u32);
                entries_raw.push((f_key, 2, ovr_body as u32, NO_ORIGIN));
                for rel in ovr_relocs {
                    all_relocs.push((rel.local_disp_pos as usize, rel.kind));
                }
            } else {
                prologue_bytes.insert(f_key, raw_prologue);
                body_bytes.insert(f_key, raw_body);
            }
        }
    }

    emit_cold_fault_tail(&mut final_buf, &stubs, &all_cold_faults, &mut all_faults);
    patch_relocs(&mut final_buf, &stubs, &prologue_bytes, &body_bytes, all_relocs);
    entries_raw.sort_unstable_by_key(|&(k, prio, _, owner)| (k, prio, owner));
    let mut entries = Vec::with_capacity(entries_raw.len());
    let mut owners = Vec::with_capacity(entries_raw.len());
    for (k, _prio, byte_off, owner) in entries_raw {
        if let Some((prev_k, prev_off)) = entries.last_mut() {
            if *prev_k == k {
                *prev_off = byte_off;
                *owners.last_mut().unwrap() = owner;
                continue;
            }
        }
        entries.push((k, byte_off));
        owners.push(owner);
    }
    let mut origins = origins;
    origins.owners = owners;

    all_faults.sort_unstable_by_key(|&(f, _)| f);
    CompiledImage {
        guest_arch: GuestArch::Ppc32,
        host_arch: HostArch::X86_64,
        flags: options.cache_flags_for(GuestArch::Ppc32),
        fastmem_mask: match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable | MemoryMode::FaultFastmem => None,
        },
        program_id,
        text_hash,
        enter_offset: stubs.enter as u32,
        code: final_buf.into_bytes(),
        entries,
        origins,
        override_keys,
        fault_entries: all_faults,
    }
}

/// Compiles a single already-lifted PPC32 [`IrFunction`] into an unpatched, relocatable
/// [`UnpatchedX64Fn`] for Quench's lazy on-demand JIT slab runtime.
pub(crate) fn compile_ppc32_single_ir_unpatched_with_scratch(
    ir: &mut IrFunction,
    options: CompileOptions,
    scratch: &mut LazyIrScratch,
) -> UnpatchedX64Fn {
    let self_key = ir.entry_guest_pc & !3;
    let known_targets = AddrBitSet::single(self_key);
    let ws = &mut scratch.0;
    optimize_function(ir, options, &mut ws.opt);
    ir.compute_preds_and_loops();
    let (entry_local_raw, _has_loop) = emit_ir_function(
        ir,
        &known_targets,
        options,
        false,
        RegCacheConfig::x86_64_ppc32(),
        false,
        false,
        ContextOffsets::PPC32,
        Some(ws.opt.live_in_flags()),
        &mut ws.reg_alloc,
        &mut ws.cg,
    );
    let labels = ws.cg.labels.iter().map(|&(g, off)| (g & !3, off)).collect();
    let mut relocs: Vec<(u32, RelocKind)> =
        ws.cg.relocs.iter().map(|r| (r.local_disp_pos, r.kind)).collect();
    let fault_entries =
        emit_cold_fault_tail_reloc(&mut ws.cg.buf, &ws.cg.cold_fault_descs, &mut relocs);
    let code = ws.cg.buf.bytes().to_vec();
    let entry_local = if entry_local_raw == u32::MAX { 0 } else { entry_local_raw };
    UnpatchedX64Fn {
        code,
        align: 32,
        entry_key: self_key,
        entry_local,
        labels,
        spans: Vec::new(),
        fault_entries,
        relocs,
    }
}

// ---------------------------------------------------------------------------
// Compilation Containers & Worker Scratch
// ---------------------------------------------------------------------------

struct ChunkFuncMeta {
    entry: u32,
    mode: Mode,
    base_off: u32,
    entry_local: u32,
    label_start: u32,
    label_len: u32,
    span_start: u32,
    span_len: u32,
}

struct CompiledChunk {
    code: Vec<u8>,
    funcs: Vec<ChunkFuncMeta>,
    labels: Vec<(u32, u32)>,
    relocs: Vec<(u32, RelocKind)>,
    spans: Vec<(u32, u32)>,
    cold_fault_descs: Vec<ColdFaultDesc>,
}

struct WorkerScratch {
    lift: LiftScratch,
    arena: IrArena,
    opt: IrOptScratch,
    reg_alloc: RegAllocScratch,
    cg: CodegenScratch,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            lift: LiftScratch::new(),
            arena: IrArena::new(),
            opt: IrOptScratch::new(),
            reg_alloc: RegAllocScratch::new(),
            cg: CodegenScratch::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VLoc {
    Unassigned,
    /// Value sits in a temporary host GPR not owned by `HotRegCache`.
    Temp(u8),
    /// Constant materialized lazily on demand.
    Const { val: u64, width: IrWidth },
    /// Lazy alias of a guest GPR; snapshotted before that guest GPR is overwritten.
    GuestAlias { reg: GuestReg },
    /// Integer value spilled to `[rsp + spill_base + slot * 8]`.
    Spill { slot: u16, width: IrWidth },
    /// Lazy alias of a guest FP register stored in `VfpCache` / `ctx.vfp`.
    FpAlias { reg: u8, double: bool },
    /// FP value stored in scratch `XMM0..XMM2` (or `XMM3..XMM15` temp) not owned by `VfpCache`.
    FpTemp { xmm: u8, double: bool },
    /// FP value spilled to `[rsp + spill_base + slot * 8]`.
    FpSpill { slot: u16, double: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VfpReg {
    S(u8),
    D(u8),
}

impl VfpReg {
    #[inline(always)]
    fn from_parts(reg: u8, double: bool) -> Self {
        if double { VfpReg::D(reg & 63) } else { VfpReg::S(reg & 31) }
    }

    #[inline(always)]
    fn is_double(self) -> bool {
        matches!(self, VfpReg::D(_))
    }

    #[inline(always)]
    fn byte_offset(self) -> i32 {
        match self {
            VfpReg::S(s) => (s as i32) * 4,
            VfpReg::D(d) => (d as i32) * 8,
        }
    }

    #[inline(always)]
    fn alias_mask(self) -> u128 {
        match self {
            VfpReg::S(s) => 1u128 << (s & 31),
            VfpReg::D(d) => 3u128 << ((d & 63) * 2),
        }
    }

    #[inline(always)]
    fn aliases(self, other: VfpReg) -> bool {
        (self.alias_mask() & other.alias_mask()) != 0
    }
}

#[derive(Clone, Copy)]
struct VfpSlot {
    reg: VfpReg,
    dirty: bool,
    last_use: u32,
}

#[derive(Default)]
struct VfpCache {
    slots: [Option<VfpSlot>; VFP_SLOTS],
    occupied_mask: u16,
    clock: u32,
}

impl VfpCache {
    #[inline(always)]
    fn clear(&mut self) {
        self.clock = 0;
        if self.occupied_mask == 0 {
            return;
        }
        self.slots = [None; VFP_SLOTS];
        self.occupied_mask = 0;
    }

    #[inline(always)]
    fn next_tick(&mut self) -> u32 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }
}

struct BlockPatch {
    disp_pos: usize,
    target_block: u32,
    preload: bool,
}

struct BudgetExit {
    disp_pos: usize,
    guest_pc: u32,
    count: u32,
    gpr_start: u32,
    gpr_len: u16,
    vfp_start: u32,
    vfp_len: u16,
}

struct CodegenScratch {
    buf: X64Buf,
    relocs: Vec<Reloc>,
    labels: Vec<(u32, u32)>,
    block_patches: Vec<BlockPatch>,
    epilogue_patches: Vec<usize>,
    depth_overflow_patches: Vec<(usize, Option<u32>)>,
    budget_exits: Vec<BudgetExit>,
    cold_mem: Vec<ColdSlowMem>,
    cold_fp: Vec<ColdSlowFp>,
    cold_fault: Vec<ColdFaultMem>,
    cold_fault_descs: Vec<ColdFaultDesc>,
    cold_fma: Vec<ColdFmaTieFix>,
    cold_psq: Vec<ColdPsq>,
    cold_groups: Vec<ColdPageGroup>,
    cold_group_ops_pool: Vec<ColdGroupOp>,
    cold_vfp_vec: Vec<ColdVfpVec>,
    cold_loop_exits: Vec<ColdLoopExit>,
    cold_vfp_loops: Vec<ColdVfpLoop>,
    flush_gpr_pool: Vec<(GuestReg, u8)>,
    flush_vfp_pool: Vec<(u8, VfpReg)>,
    block_offsets: Vec<u32>,
    block_preload_offsets: Vec<u32>,
    block_live_in_flags: Vec<FlagMask>,
    block_live_in_flags_tmp: Vec<FlagMask>,
    vloc: Vec<VLoc>,
    vloc_gen: Vec<u32>,
    last_use: Vec<u32>,
    last_use_gen: Vec<u32>,
    next_call: Vec<u32>,
    cur_gen: u32,
    temp_vreg: [u32; 16],
    reclaimed_up_to: u32,
    free_spill_slots: Vec<u16>,
    release_head: Vec<u32>,
    release_nodes: Vec<(u32, u32)>,
    guest_alias_mask: u64,
    guest_alias_head: [u32; MAX_GUEST_REGS],
    fp_alias_mask: u128,
    fp_s_alias_head: [u32; 32],
    fp_d_alias_head: [u32; 64],
    alias_nodes: Vec<(u32, u32)>,
    loop_hot_gprs: Vec<GuestReg>,
    loop_vfp_regs: Vec<VfpReg>,
    loop_seen_fp: Vec<(VfpReg, u32)>,
    tramp_done_gen: Vec<u32>,
    tramp_offsets: Vec<u32>,
    tramp_gen: u32,
    emitted_groups_gen: Vec<u32>,
    group_gen: u32,
    pg_fused_write: Vec<bool>,
    pg_fp_xmm: Vec<Option<u8>>,
    pg_store_fp_regs: Vec<(u8, bool)>,
}

impl CodegenScratch {
    fn new() -> Self {
        Self {
            buf: X64Buf::with_capacity(1024),
            relocs: Vec::new(),
            labels: Vec::new(),
            block_patches: Vec::new(),
            epilogue_patches: Vec::new(),
            depth_overflow_patches: Vec::new(),
            budget_exits: Vec::new(),
            cold_mem: Vec::new(),
            cold_fp: Vec::new(),
            cold_fault: Vec::new(),
            cold_fault_descs: Vec::new(),
            cold_fma: Vec::new(),
            cold_psq: Vec::new(),
            cold_groups: Vec::new(),
            cold_group_ops_pool: Vec::new(),
            cold_vfp_vec: Vec::new(),
            cold_loop_exits: Vec::new(),
            cold_vfp_loops: Vec::new(),
            flush_gpr_pool: Vec::new(),
            flush_vfp_pool: Vec::new(),
            block_offsets: Vec::new(),
            block_preload_offsets: Vec::new(),
            block_live_in_flags: Vec::new(),
            block_live_in_flags_tmp: Vec::new(),
            vloc: Vec::new(),
            vloc_gen: Vec::new(),
            last_use: Vec::new(),
            last_use_gen: Vec::new(),
            next_call: Vec::new(),
            cur_gen: 1,
            temp_vreg: [u32::MAX; 16],
            reclaimed_up_to: 0,
            free_spill_slots: Vec::new(),
            release_head: Vec::new(),
            release_nodes: Vec::new(),
            guest_alias_mask: 0,
            guest_alias_head: [u32::MAX; MAX_GUEST_REGS],
            fp_alias_mask: 0,
            fp_s_alias_head: [u32::MAX; 32],
            fp_d_alias_head: [u32::MAX; 64],
            alias_nodes: Vec::new(),
            loop_hot_gprs: Vec::new(),
            loop_vfp_regs: Vec::new(),
            loop_seen_fp: Vec::new(),
            tramp_done_gen: Vec::new(),
            tramp_offsets: Vec::new(),
            tramp_gen: 1,
            emitted_groups_gen: Vec::new(),
            group_gen: 1,
            pg_fused_write: Vec::new(),
            pg_fp_xmm: Vec::new(),
            pg_store_fp_regs: Vec::new(),
        }
    }

    fn prepare_func(&mut self, vreg_count: usize, block_count: usize, group_count: usize) {
        self.buf.bytes.clear();
        self.relocs.clear();
        self.labels.clear();
        self.block_patches.clear();
        self.epilogue_patches.clear();
        self.depth_overflow_patches.clear();
        self.budget_exits.clear();
        self.cold_mem.clear();
        self.cold_fp.clear();
        self.cold_fault.clear();
        self.cold_fault_descs.clear();
        self.cold_fma.clear();
        self.cold_psq.clear();
        self.cold_groups.clear();
        self.cold_group_ops_pool.clear();
        self.cold_vfp_vec.clear();
        self.cold_loop_exits.clear();
        self.cold_vfp_loops.clear();
        self.flush_gpr_pool.clear();
        self.flush_vfp_pool.clear();
        self.block_offsets.clear();
        self.block_offsets.resize(block_count, u32::MAX);
        self.block_preload_offsets.clear();
        self.block_preload_offsets.resize(block_count, u32::MAX);
        if self.vloc_gen.len() < vreg_count {
            self.vloc.resize(vreg_count, VLoc::Unassigned);
            self.vloc_gen.resize(vreg_count, 0);
            self.last_use.resize(vreg_count, 0);
            self.last_use_gen.resize(vreg_count, 0);
        }
        if self.emitted_groups_gen.len() < group_count {
            self.emitted_groups_gen.resize(group_count, 0);
        }
        self.group_gen = self.group_gen.wrapping_add(1);
        if self.group_gen == 0 {
            self.emitted_groups_gen.fill(0);
            self.group_gen = 1;
        }
        if self.tramp_done_gen.len() < block_count {
            self.tramp_done_gen.resize(block_count, 0);
            self.tramp_offsets.resize(block_count, u32::MAX);
        }
        self.tramp_gen = self.tramp_gen.wrapping_add(1);
        if self.tramp_gen == 0 {
            self.tramp_done_gen.fill(0);
            self.tramp_gen = 1;
        }
    }

    fn reset_block_tracking(&mut self, block_len: usize) {
        self.temp_vreg = [u32::MAX; 16];
        self.reclaimed_up_to = 0;
        self.free_spill_slots.clear();
        self.release_head.clear();
        self.release_head.resize(block_len + 2, u32::MAX);
        self.release_nodes.clear();
        let mut gm = self.guest_alias_mask;
        while gm != 0 {
            let g = gm.trailing_zeros() as usize;
            gm &= gm - 1;
            self.guest_alias_head[g] = u32::MAX;
        }
        self.guest_alias_mask = 0;
        let mut fm = self.fp_alias_mask;
        while fm != 0 {
            let s = fm.trailing_zeros() as usize;
            fm &= fm - 1;
            if s < 32 {
                self.fp_s_alias_head[s] = u32::MAX;
            }
            self.fp_d_alias_head[s >> 1] = u32::MAX;
        }
        self.fp_alias_mask = 0;
        self.alias_nodes.clear();
    }

    #[inline(always)]
    fn schedule_release(&mut self, v: VReg, g: u32) {
        if v.is_none() {
            return;
        }
        let lu = self.get_last_use(v, g);
        let release_at = lu.saturating_add(1) as usize;
        if release_at < self.release_head.len() {
            let node = self.release_nodes.len() as u32;
            self.release_nodes.push((v.0, self.release_head[release_at]));
            self.release_head[release_at] = node;
        }
    }

    #[inline(always)]
    fn record_guest_alias(&mut self, v: VReg, reg: GuestReg) {
        if v.is_none() || !reg.is_valid() {
            return;
        }
        let gi = reg.index();
        let node = self.alias_nodes.len() as u32;
        self.alias_nodes.push((v.0, self.guest_alias_head[gi]));
        self.guest_alias_head[gi] = node;
        self.guest_alias_mask |= reg.bit();
    }

    #[inline(always)]
    fn record_fp_alias(&mut self, v: VReg, reg: u8, double: bool) {
        if v.is_none() {
            return;
        }
        let vr = VfpReg::from_parts(reg, double);
        let node = self.alias_nodes.len() as u32;
        if double {
            let di = (reg & 63) as usize;
            self.alias_nodes.push((v.0, self.fp_d_alias_head[di]));
            self.fp_d_alias_head[di] = node;
        } else {
            let si = (reg & 31) as usize;
            self.alias_nodes.push((v.0, self.fp_s_alias_head[si]));
            self.fp_s_alias_head[si] = node;
        }
        self.fp_alias_mask |= vr.alias_mask();
    }

    fn next_block_gen(&mut self) -> u32 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.vloc_gen.fill(0);
            self.last_use_gen.fill(0);
            self.cur_gen = 1;
        }
        self.cur_gen
    }

    #[inline(always)]
    fn get_vloc(&self, v: VReg, g: u32) -> VLoc {
        if v.is_some() && self.vloc_gen[v.index()] == g {
            self.vloc[v.index()]
        } else {
            VLoc::Unassigned
        }
    }

    #[inline(always)]
    fn set_vloc(&mut self, v: VReg, loc: VLoc, g: u32) {
        if v.is_some() {
            let idx = v.index();
            self.vloc[idx] = loc;
            self.vloc_gen[idx] = g;
        }
    }

    #[inline(always)]
    fn get_last_use(&self, v: VReg, g: u32) -> u32 {
        if v.is_some() && self.last_use_gen[v.index()] == g {
            self.last_use[v.index()]
        } else {
            0
        }
    }

    #[inline(always)]
    fn set_last_use(&mut self, v: VReg, pos: u32, g: u32) {
        if v.is_some() {
            let idx = v.index();
            self.last_use[idx] = pos;
            self.last_use_gen[idx] = g;
        }
    }

    #[inline(always)]
    fn is_group_done(&self, gid: u16) -> bool {
        let i = gid as usize;
        i < self.emitted_groups_gen.len() && self.emitted_groups_gen[i] == self.group_gen
    }

    #[inline(always)]
    fn mark_group_done(&mut self, gid: u16) {
        let i = gid as usize;
        if i < self.emitted_groups_gen.len() {
            self.emitted_groups_gen[i] = self.group_gen;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_ir_into_chunk(
    ir: &IrFunction,
    entry: u32,
    func: &discover::Function,
    text: &Segment,
    known_targets: &AddrBitSet,
    options: CompileOptions,
    emit_stale: bool,
    reg_cfg: RegCacheConfig,
    allow_ext_gprs: bool,
    sync_arm32_pins: bool,
    abi: ContextOffsets,
    precomputed_live_in: Option<&[FlagMask]>,
    reg_alloc: &mut RegAllocScratch,
    cg: &mut CodegenScratch,
    chunk: &mut CompiledChunk,
) {
    let (entry_local, has_loop) = emit_ir_function(
        ir,
        known_targets,
        options,
        emit_stale,
        reg_cfg,
        allow_ext_gprs,
        sync_arm32_pins,
        abi,
        precomputed_live_in,
        reg_alloc,
        cg,
    );
    let align = if has_loop {
        32
    } else if !cg.cold_fault_descs.is_empty() {
        8
    } else {
        0
    };
    if align != 0 {
        let pad = (align - (chunk.code.len() & (align - 1))) & (align - 1);
        if pad != 0 {
            chunk.code.resize(chunk.code.len() + pad, 0x90);
        }
    }
    let base_off = chunk.code.len() as u32;
    chunk.code.extend_from_slice(cg.buf.bytes());

    let label_start = chunk.labels.len() as u32;
    for &(g_addr, local_off) in &cg.labels {
        chunk.labels.push((key(g_addr, func.mode), base_off + local_off));
    }
    let label_len = (chunk.labels.len() as u32) - label_start;

    for rel in &cg.relocs {
        chunk.relocs.push((base_off + rel.local_disp_pos, rel.kind));
    }
    for d in &cg.cold_fault_descs {
        chunk.cold_fault_descs.push(ColdFaultDesc {
            fault_pos: base_off + d.fault_pos,
            resume_pos: base_off + d.resume_pos,
            packed: d.packed,
        });
    }

    let span_start = chunk.spans.len() as u32;
    collect_func_spans(func, text, options.fold_text_literals, &mut chunk.spans);
    let span_len = (chunk.spans.len() as u32) - span_start;

    chunk.funcs.push(ChunkFuncMeta {
        entry,
        mode: func.mode,
        base_off,
        entry_local,
        label_start,
        label_len,
        span_start,
        span_len,
    });
}

#[inline]
fn insn_size(mode: Mode, text: &Segment, addr: u32) -> u32 {
    if mode == Mode::Thumb {
        let op = text.read16(addr).unwrap_or(0);
        let second = addr.checked_add(2).and_then(|n| text.read16(n));
        decode_thumb(op, second, addr).1
    } else {
        4
    }
}

fn collect_func_spans(
    func: &discover::Function,
    text: &Segment,
    fold_literals: bool,
    out: &mut Vec<(u32, u32)>,
) {
    let base_len = out.len();
    for &addr in &func.instructions {
        let sz = insn_size(func.mode, text, addr);
        let end = addr.saturating_add(sz);
        if out.len() > base_len {
            if let Some(last) = out.last_mut() {
                if last.1 == addr {
                    last.1 = end;
                } else {
                    out.push((addr, end));
                }
            }
        } else {
            out.push((addr, end));
        }
        if fold_literals {
            if let Some((lit, lsz)) = literal_pool_ref(func.mode, text, addr) {
                if lit >= text.base && lit.saturating_add(lsz) <= text.end() {
                    out.push((lit, lit.saturating_add(lsz)));
                }
            }
        }
    }
}

fn literal_pool_ref(mode: Mode, text: &Segment, addr: u32) -> Option<(u32, u32)> {
    match mode {
        Mode::Thumb => {
            let op = text.read16(addr)? as u32;
            if (op >> 11) == 0b01001 {
                let lit = (addr.wrapping_add(4) & !3).wrapping_add((op & 0xFF) * 4);
                Some((lit, 4))
            } else {
                None
            }
        }
        Mode::Arm => {
            let op = text.read32(addr)?;
            if (op >> 28) != 0xE {
                return None;
            }
            let rn = (op >> 16) & 0xF;
            if rn != 15 {
                return None;
            }
            if ((op >> 25) & 7) == 0b010 && (op & (1 << 20)) != 0 && (op & (1 << 24)) != 0 && (op & (1 << 21)) == 0 {
                let imm = op & 0xFFF;
                let lit = if (op & (1 << 23)) != 0 {
                    addr.wrapping_add(8).wrapping_add(imm)
                } else {
                    addr.wrapping_add(8).wrapping_sub(imm)
                };
                let sz = if (op & (1 << 22)) != 0 { 1 } else { 4 };
                Some((lit, sz))
            } else if ((op >> 25) & 7) == 0b110 && matches!((op >> 8) & 0xF, 10 | 11) {
                let pre = (op & (1 << 24)) != 0;
                let wb = (op & (1 << 21)) != 0;
                let load = (op & (1 << 20)) != 0;
                if pre && !wb && load && ((op >> 21) & 0x7F) != 0b110_0010 {
                    let off = (op & 0xFF) * 4;
                    let lit = if (op & (1 << 23)) != 0 {
                        addr.wrapping_add(8).wrapping_add(off)
                    } else {
                        addr.wrapping_add(8).wrapping_sub(off)
                    };
                    let sz = if ((op >> 8) & 0xF) == 11 { 8 } else { 4 };
                    Some((lit, sz))
                } else {
                    None
                }
            } else {
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Core Function Emitter (with single-pass zero-frame & spill fallback)
// ---------------------------------------------------------------------------

#[inline]
fn max_ext_gpr_count(ir: &IrFunction, num_inline_gprs: u8) -> u32 {
    let mut max_g = 0i32;
    for op in &ir.ops {
        let g_opt = match *op {
            IrOp::ReadGuestGpr { reg, .. } | IrOp::WriteGuestGpr { reg, .. } => Some(reg.0),
            _ => None,
        };
        if let Some(g) = g_opt {
            if g >= num_inline_gprs {
                max_g = max_g.max((g - num_inline_gprs + 1) as i32);
            }
        }
    }
    max_g as u32
}

#[inline]
fn align16(n: u32) -> u32 {
    (n + 15) & !15
}

#[allow(clippy::too_many_arguments)]
fn emit_ir_function(
    ir: &IrFunction,
    known_targets: &AddrBitSet,
    options: CompileOptions,
    emit_stale: bool,
    reg_cfg: RegCacheConfig,
    allow_ext_gprs: bool,
    sync_arm32_pins: bool,
    abi: ContextOffsets,
    precomputed_live_in: Option<&[FlagMask]>,
    reg_alloc: &mut RegAllocScratch,
    cg: &mut CodegenScratch,
) -> (u32, bool) {
    if ir.blocks.is_empty() {
        cg.buf.bytes.clear();
        cg.relocs.clear();
        cg.labels.clear();
        cg.cold_fault_descs.clear();
        cg.cold_fault.clear();
        cg.buf.alu_r64_imm32(X64Alu::Sub, RSP, 8);
        let entry_local = cg.buf.pos() as u32;
        cg.buf.alu_r64_imm32(X64Alu::Add, RSP, 8);
        cg.buf.ret();
        cg.labels.push((ir.entry_guest_pc, entry_local));
        return (entry_local, false);
    }

    let ext_gprs = if allow_ext_gprs { max_ext_gpr_count(ir, abi.num_inline_gprs) } else { 0 };
    let ext_bytes = align16(ext_gprs * 4);
    let mut spill_slots_reserved: u32 = 0;
    let mut force_rsp_spill = false;

    if let Some(live_in) = precomputed_live_in.filter(|s| s.len() == ir.blocks.len()) {
        cg.block_live_in_flags.clear();
        cg.block_live_in_flags.extend_from_slice(live_in);
    } else {
        compute_block_live_in_flags(
            ir,
            options.verify_return_pc,
            &mut cg.block_live_in_flags,
            &mut cg.block_live_in_flags_tmp,
        );
    }

    // Emit with `spill_slots_reserved = 0` first so ARM32 functions with `<= 8` spills
    // use `ExecContext::ir_spill` (`frame_bytes == 0`, exact `sub rsp, 8` / `add rsp, 8; ret`
    // matching `audit_x64.rs`) unless a VReg spans a call inside a block.
    // If more spills are needed (or `allow_ext_gprs` / cross-call VReg), re-emit with
    // an exact 16-byte-aligned RSP frame and entry trampolines for non-entry labels.
    loop {
        let spill_bytes = spill_slots_reserved * 8;
        let frame_bytes = align16(ext_bytes + spill_bytes);
        let spill_base = ext_bytes;
        let (entry_local, needed_spills, has_loop, saw_cross_call_vreg) = emit_ir_function_attempt(
            ir,
            known_targets,
            options,
            emit_stale,
            reg_cfg,
            allow_ext_gprs,
            sync_arm32_pins,
            abi,
            ext_gprs,
            frame_bytes,
            spill_base,
            spill_slots_reserved,
            force_rsp_spill,
            reg_alloc,
            cg,
        );
        if saw_cross_call_vreg && !allow_ext_gprs && !force_rsp_spill {
            force_rsp_spill = true;
            if needed_spills > 0 {
                spill_slots_reserved = needed_spills.max(4);
                continue;
            }
        }
        let cap = if spill_slots_reserved == 0 && !allow_ext_gprs && !force_rsp_spill {
            8
        } else {
            spill_slots_reserved
        };
        if needed_spills <= cap {
            return (entry_local, has_loop);
        }
        spill_slots_reserved = needed_spills.max(if !allow_ext_gprs && !force_rsp_spill { 12 } else { 4 });
    }
}

fn compute_block_live_in_flags(
    ir: &IrFunction,
    verify_return_pc: bool,
    out: &mut Vec<FlagMask>,
    live_in: &mut Vec<FlagMask>,
) {
    let n = ir.blocks.len();
    out.clear();
    out.resize(n, FlagMask::NZCV);
    live_in.clear();
    live_in.resize(n, FlagMask::NONE);
    let mut converged = false;
    for _ in 0..16 {
        let mut changed = false;
        for b_idx in (0..n).rev() {
            let b = &ir.blocks[b_idx];
            let start = b.op_start as usize;
            let end = start + b.op_len as usize;
            let last = ir.ops[start..end].iter().rev().find(|op| !matches!(op, IrOp::Nop));
            let live_out = match last {
                Some(&IrOp::Branch { target_block }) => {
                    live_in.get(target_block as usize).copied().unwrap_or(FlagMask::NZCV)
                }
                Some(&IrOp::BranchCond { target_block, fallthrough_block, .. })
                | Some(&IrOp::BranchZero { target_block, fallthrough_block, .. }) => live_in
                    .get(target_block as usize)
                    .copied()
                    .unwrap_or(FlagMask::NZCV)
                    .union(
                        live_in
                            .get(fallthrough_block as usize)
                            .copied()
                            .unwrap_or(FlagMask::NZCV),
                    ),
                Some(&IrOp::Return { .. }) if !verify_return_pc => FlagMask::NONE,
                _ => FlagMask::NZCV,
            };
            let mut live = live_out;
            for op in ir.ops[start..end].iter().rev() {
                if matches!(op, IrOp::Nop) {
                    continue;
                }
                let reads = match *op {
                    IrOp::Return { .. } if !verify_return_pc => FlagMask::NONE,
                    _ => op.flags_read(),
                };
                live = live.remove(op.flags_written()).union(reads);
            }
            if live_in[b_idx] != live {
                live_in[b_idx] = live;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if converged {
        out.copy_from_slice(live_in);
    }
}

/// If block `b_idx` consists solely of an optional `ReadGuestGpr { dst, reg }` followed by
/// `Return { target: dst }` (ignoring `Nop`s), returns `Some(reg)`.
/// Computes live-in flags for a single-block self-loop whose `ArmVfpVectorGuard` has been
/// hoisted into the pre-header (`FPSCR.LEN == 0` guaranteed in the hot scalar loop body).
#[inline]
fn hoisted_vfp_back_live(ops: &[IrOp], verify_return_pc: bool) -> FlagMask {
    let mut back_live = FlagMask::NONE;
    for &op in ops.iter().rev() {
        if matches!(op, IrOp::Nop | IrOp::ArmVfpVectorGuard { .. }) {
            continue;
        }
        let reads = match op {
            IrOp::Return { .. } if !verify_return_pc => FlagMask::NONE,
            _ => op.flags_read(),
        };
        back_live = back_live.remove(op.flags_written()).union(reads);
    }
    back_live
}

fn pure_return_block_reg(ir: &IrFunction, b_idx: usize) -> Option<GuestReg> {
    let b = ir.blocks.get(b_idx)?;
    let start = b.op_start as usize;
    let end = start + b.op_len as usize;
    let mut read_def: Option<(VReg, GuestReg)> = None;
    let mut saw_ret = false;
    let mut ret_reg = None;
    for &op in &ir.ops[start..end] {
        match op {
            IrOp::Nop => {}
            IrOp::ReadGuestGpr { dst, reg } if read_def.is_none() && !saw_ret => {
                read_def = Some((dst, reg));
            }
            IrOp::Return { target } if !saw_ret => {
                let (dst, reg) = read_def?;
                if dst != target {
                    return None;
                }
                ret_reg = Some(reg);
                saw_ret = true;
            }
            _ => return None,
        }
    }
    ret_reg
}

struct LoopPlan {
    body_pos: usize,
}

struct LoopAnalysis {
    clobbered: u32,
    has_vfp_vec_guard: bool,
    vfp_ptr_reg: Option<u8>,
}

#[allow(clippy::too_many_arguments)]
fn analyze_self_loop(
    ir: &IrFunction,
    b_idx: usize,
    options: CompileOptions,
    reg_cfg: RegCacheConfig,
    sync_arm32_pins: bool,
    has_pinned_regs: bool,
    live_in_flags: &[FlagMask],
    reg_alloc: &mut RegAllocScratch,
    hot_gprs_out: &mut Vec<GuestReg>,
    vfp_regs_out: &mut Vec<VfpReg>,
    seen_fp_scratch: &mut Vec<(VfpReg, u32)>,
) -> Option<LoopAnalysis> {
    hot_gprs_out.clear();
    vfp_regs_out.clear();
    seen_fp_scratch.clear();
    let b = &ir.blocks[b_idx];
    if !b.is_loop_header {
        return None;
    }
    let start = b.op_start as usize;
    let end = start + b.op_len as usize;
    let ops = &ir.ops[start..end];
    let last_rel = ops.iter().rposition(|op| !matches!(op, IrOp::Nop))?;
    let last = ops[last_rel];
    let (is_self_loop, taken_is_back, fall_is_back) = match last {
        IrOp::Branch { target_block } => {
            let ok = target_block as usize == b_idx;
            (ok, ok, false)
        }
        IrOp::BranchCond { target_block, fallthrough_block, .. } => {
            let tb = target_block as usize == b_idx;
            let fb = fallthrough_block as usize == b_idx;
            ((tb && !fb) || (fb && !tb), tb, fb)
        }
        _ => (false, false, false),
    };
    if !is_self_loop {
        return None;
    }

    // Identify a flag-setting op that will fuse directly into `BranchCond` without packing flags
    // on the loop back-edge, so we do NOT over-mark `RCX|RDX|R10|R11` as clobbered.
    let mut fused_flag_op_rel: Option<usize> = None;
    if let IrOp::BranchCond { cond, target_block, fallthrough_block } = last {
        if cond != IrCond::Al {
            let mut scan = last_rel;
            while scan > 0 {
                scan -= 1;
                match ops[scan] {
                    IrOp::Nop | IrOp::WriteGuestGpr { .. } => continue,
                    _ => break,
                }
            }
            if let Some((fk, op_flags)) = fusable_flag_kind(ops[scan]) {
                if op_flags.contains(cond.reads_flags()) {
                    let can_hoist_vfp_guard = options.emit_vfp_vectors
                        && ops.len() <= 384
                        && ops.iter().any(|&op| {
                            matches!(
                                op,
                                IrOp::ArmVfpVectorGuard { opcode, .. }
                                    if matches!(decode_vfp_vec_packed(opcode), Some((_, true)))
                            )
                        })
                        && !ops.iter().any(|&op| matches!(op, IrOp::WriteGuestFpscr { .. }));
                    let hoisted_back_live = can_hoist_vfp_guard
                        .then(|| hoisted_vfp_back_live(ops, options.verify_return_pc));
                    let t_live = if taken_is_back { hoisted_back_live } else { None }
                        .unwrap_or_else(|| {
                            live_in_flags
                                .get(target_block as usize)
                                .copied()
                                .unwrap_or(FlagMask::NZCV)
                        });
                    let f_live = if fall_is_back { hoisted_back_live } else { None }
                        .unwrap_or_else(|| {
                            live_in_flags
                                .get(fallthrough_block as usize)
                                .copied()
                                .unwrap_or(FlagMask::NZCV)
                        });
                    let fuses = (taken_is_back
                        && t_live.is_empty()
                        && fused_x86_cc(cond, fk).is_some())
                        || (fall_is_back
                            && f_live.is_empty()
                            && fused_x86_cc(cond.invert(), fk).is_some()
                            && (t_live.is_empty()
                                || pure_return_block_reg(ir, target_block as usize).is_some()));
                    if fuses {
                        fused_flag_op_rel = Some(scan);
                    }
                }
            }
        }
    }

    // Check which host GPRs are clobbered as scratch inside this self-loop.
    let mut clobbered = (1u32 << RAX) | (1u32 << RBX) | (1u32 << RSP) | (1u32 << R12)
        | (1u32 << R14) | (1u32 << R15);
    let mut has_alias_conflict = false;
    let mut allow_vfp_lock = true;
    let mut has_write_fpscr = false;
    let mut has_vfp_vec_guard = false;
    let mut has_page_table_mem = false;
    let mut is_pure_alu = true;
    let mut extra_pool_needed = 0usize;
    let mut unpinned_gpr_mask = 0u64;
    let mut written_fp_regs: Vec<VfpReg> = Vec::new();

    for (rel, &op) in ops.iter().enumerate() {
        match op {
            IrOp::StaleCheck { .. }
            | IrOp::CallDirect { .. }
            | IrOp::CallIndirect { .. }
            | IrOp::TailJumpDirect { .. }
            | IrOp::JumpIndirect { .. }
            | IrOp::ResetJumpIndirect { .. }
            | IrOp::Yield { .. }
            | IrOp::Return { .. }
            | IrOp::Svc { .. }
            | IrOp::Interpret { .. }
            | IrOp::ArmMediaParallel { .. }
            | IrOp::ArmVfpToInt { .. }
            | IrOp::PpcHelper { .. } => return None,
            IrOp::ArmVfpVectorGuard { opcode, .. } => {
                if options.emit_vfp_vectors {
                    if let Some((_, true)) = decode_vfp_vec_packed(opcode) {
                        has_vfp_vec_guard = true;
                    }
                }
                is_pure_alu = false;
            }
            IrOp::Shift { .. } | IrOp::ShiftCarry { .. } => {
                clobbered |= (1u32 << RCX) | (1u32 << RDX) | (1u32 << R10) | (1u32 << R11);
                is_pure_alu = false;
            }
            IrOp::MulWide { set_flags, .. } => {
                clobbered |= (1u32 << RCX) | (1u32 << RDX);
                if !set_flags.is_empty() {
                    clobbered |= (1u32 << R10) | (1u32 << R11);
                }
                is_pure_alu = false;
            }
            IrOp::Rrx { set_flags, .. } => {
                clobbered |= (1u32 << RCX) | (1u32 << RDX);
                if set_flags.intersects(FlagMask::NZC) {
                    clobbered |= (1u32 << R10) | (1u32 << R11);
                }
                extra_pool_needed = extra_pool_needed.max(1);
                is_pure_alu = false;
            }
            IrOp::FpCvt { kind: FpCvtKind::RoundF32, .. } => {
                is_pure_alu = false;
            }
            IrOp::FpCvt { kind: FpCvtKind::Force25Bit, .. } => {
                clobbered |= 1u32 << RCX;
                is_pure_alu = false;
            }
            IrOp::Div { .. }
            | IrOp::Saturate { .. }
            | IrOp::Pkh { .. }
            | IrOp::Rev16 { .. }
            | IrOp::RevSh { .. }
            | IrOp::Clz { width: IrWidth::W64, .. }
            | IrOp::WriteGuestFpscr { .. }
            | IrOp::FpCmp { .. }
            | IrOp::FpCvt { .. } => {
                clobbered |= (1u32 << RCX) | (1u32 << RDX);
                if matches!(op, IrOp::Saturate { .. } | IrOp::WriteGuestFpscr { .. }) {
                    clobbered |= (1u32 << R10) | (1u32 << R11);
                }
                if matches!(op, IrOp::WriteGuestFpscr { .. }) {
                    allow_vfp_lock = false;
                    has_write_fpscr = true;
                }
                is_pure_alu = false;
            }
            IrOp::Clz { .. } => {
                extra_pool_needed = extra_pool_needed.max(1);
            }
            IrOp::BitExtract { .. }
            | IrOp::BitInsert { .. }
            | IrOp::GprFromFp { double: true, .. } => {
                clobbered |= 1u32 << RCX;
                is_pure_alu = false;
            }
            IrOp::FpBin { op: FpBinOp::NMul, .. }
            | IrOp::FpUnary { op: FpUnaryOp::Abs | FpUnaryOp::Neg | FpUnaryOp::PpcNeg, .. }
            | IrOp::FpMla { op: FpMlaOp::NMla, .. } => {
                clobbered |= 1u32 << RCX;
                is_pure_alu = false;
            }
            IrOp::FpMla { op: FpMlaOp::Fma | FpMlaOp::Fms, .. } => {
                if !options.use_x64_fma3 {
                    return None;
                }
                is_pure_alu = false;
            }
            IrOp::FpMla { op: FpMlaOp::FmaS | FpMlaOp::FmsS, .. } => {
                if !options.use_x64_fma3 {
                    return None;
                }
                clobbered |= (1u32 << RCX) | (1u32 << RDX);
                is_pure_alu = false;
            }
            IrOp::FpBin { .. }
            | IrOp::FpUnary { .. }
            | IrOp::FpMla { .. }
            | IrOp::FpFromGpr { double: false, .. }
            | IrOp::GprFromFp { double: false, .. } => {
                is_pure_alu = false;
            }
            IrOp::FpFromGpr { double: true, .. } => {
                clobbered |= 1u32 << RCX;
                is_pure_alu = false;
            }
            IrOp::Load { page_group, big_endian, width, .. } => {
                is_pure_alu = false;
                if options.memory_mode == MemoryMode::PageTable || page_group != NO_PAGE_GROUP {
                    has_page_table_mem = true;
                    clobbered |= (1u32 << RCX) | (1u32 << RDX);
                    if !has_pinned_regs || width == IrWidth::W64 || page_group != NO_PAGE_GROUP {
                        clobbered |= (1u32 << R10) | (1u32 << R11);
                    }
                }
                if big_endian || width == IrWidth::W64 {
                    clobbered |= (1u32 << RCX) | (1u32 << RDX);
                }
            }
            IrOp::Store { page_group, big_endian, width, .. } => {
                is_pure_alu = false;
                if options.memory_mode == MemoryMode::PageTable || page_group != NO_PAGE_GROUP {
                    has_page_table_mem = true;
                    clobbered |= (1u32 << RCX) | (1u32 << RDX) | (1u32 << R10) | (1u32 << R11);
                }
                if big_endian || width == IrWidth::W64 {
                    clobbered |= (1u32 << RCX) | (1u32 << RDX);
                }
            }
            IrOp::LoadFp { page_group, big_endian, .. }
            | IrOp::StoreFp { page_group, big_endian, .. } => {
                is_pure_alu = false;
                if options.memory_mode == MemoryMode::PageTable || page_group != NO_PAGE_GROUP {
                    has_page_table_mem = true;
                    clobbered |= (1u32 << RCX) | (1u32 << RDX) | (1u32 << R10) | (1u32 << R11);
                }
                if big_endian {
                    extra_pool_needed = extra_pool_needed.max(1);
                }
            }
            IrOp::PpcPsqLoad { .. } | IrOp::PpcPsqStore { .. } => {
                is_pure_alu = false;
                clobbered |=
                    (1u32 << RAX) | (1u32 << RCX) | (1u32 << RDX) | (1u32 << R10) | (1u32 << R11);
                extra_pool_needed = extra_pool_needed.max(1);
                if options.memory_mode == MemoryMode::PageTable {
                    has_page_table_mem = true;
                }
            }
            IrOp::Alu { op: aop, width, set_flags, .. } => {
                if matches!(aop, AluOp::Cmp) && matches!(width, IrWidth::W8 | IrWidth::W16) {
                    extra_pool_needed = extra_pool_needed.max(3);
                } else {
                    extra_pool_needed = extra_pool_needed.max(1);
                }
                if !set_flags.is_empty() && fused_flag_op_rel != Some(rel) {
                    clobbered |= flag_pack_clobber_mask(set_flags, false) & !(1 << RAX);
                    if !aop.is_compare() {
                        extra_pool_needed = extra_pool_needed.max(1);
                    }
                }
            }
            IrOp::AluImm { op: aop, width, set_flags, .. } => {
                if matches!(aop, AluOp::Mul | AluOp::Rsb | AluOp::Rsc)
                    || (matches!(aop, AluOp::Test) && width == IrWidth::W64)
                    || (matches!(aop, AluOp::Cmp) && matches!(width, IrWidth::W8 | IrWidth::W16))
                {
                    extra_pool_needed = extra_pool_needed.max(1);
                }
                if !set_flags.is_empty() && fused_flag_op_rel != Some(rel) {
                    clobbered |= flag_pack_clobber_mask(set_flags, false) & !(1 << RAX);
                    if !aop.is_compare() {
                        extra_pool_needed = extra_pool_needed.max(1);
                    }
                }
            }
            IrOp::LoadFusedAlu { width, set_flags, .. } => {
                is_pure_alu = false;
                extra_pool_needed = extra_pool_needed.max(2);
                if options.memory_mode == MemoryMode::PageTable {
                    has_page_table_mem = true;
                    clobbered |= (1u32 << RCX) | (1u32 << RDX);
                    if !has_pinned_regs || width == IrWidth::W64 {
                        clobbered |= (1u32 << R10) | (1u32 << R11);
                    }
                }
                if !set_flags.is_empty() && fused_flag_op_rel != Some(rel) {
                    clobbered |= flag_pack_clobber_mask(set_flags, false) & !(1 << RAX);
                }
            }
            IrOp::ShiftImm { set_flags, .. } => {
                let need_c = set_flags.contains(FlagMask::C);
                if need_c {
                    clobbered |= 1u32 << RDX;
                }
                if set_flags.intersects(FlagMask::NZC) {
                    clobbered |= flag_pack_clobber_mask(set_flags, need_c) & !(1 << RAX);
                }
                if need_c || set_flags.intersects(FlagMask::NZC) {
                    extra_pool_needed = extra_pool_needed.max(1);
                }
            }
            IrOp::Select { .. } => {
                extra_pool_needed = extra_pool_needed.max(2);
            }
            IrOp::ReadGuestGpr { reg, .. } | IrOp::WriteGuestGpr { reg, .. }
                if reg.is_valid() && reg_cfg.pinned[reg.index()].is_none() =>
            {
                unpinned_gpr_mask |= reg.bit();
            }
            IrOp::ReadGuestFp { reg, double, .. } | IrOp::WriteGuestFp { reg, double, .. } => {
                let r = VfpReg::from_parts(reg, double);
                if matches!(op, IrOp::WriteGuestFp { .. }) && !written_fp_regs.contains(&r) {
                    written_fp_regs.push(r);
                }
                if seen_fp_scratch.iter().any(|&(p, _)| p != r && p.aliases(r)) {
                    has_alias_conflict = true;
                } else if let Some(entry) = seen_fp_scratch.iter_mut().find(|(p, _)| *p == r) {
                    entry.1 = entry.1.saturating_add(1);
                } else {
                    seen_fp_scratch.push((r, 1));
                }
                is_pure_alu = false;
            }
            _ => {}
        }
    }

    if (!has_pinned_regs && has_page_table_mem) || (!sync_arm32_pins && has_write_fpscr) {
        return None;
    }
    if has_vfp_vec_guard && (has_write_fpscr || ops.len() > 384) {
        return None;
    }

    let mut seen_hosts = 0u32;
    let mut avail_pool = 0usize;
    for &h in reg_cfg.dynamic_pool {
        if h < 32 && (clobbered & (1u32 << h)) == 0 && (seen_hosts & (1u32 << h)) == 0 {
            seen_hosts |= 1u32 << h;
            avail_pool += 1;
        }
    }

    let unique_unpinned = unpinned_gpr_mask.count_ones() as usize;
    if unique_unpinned > avail_pool {
        extra_pool_needed = extra_pool_needed.max(1);
    }
    let min_spare = extra_pool_needed.max(1);
    let max_regs = if unique_unpinned > avail_pool && !is_pure_alu {
        avail_pool.saturating_sub(min_spare.max(2)).min(2)
    } else {
        avail_pool.saturating_sub(min_spare).min(3)
    };

    if has_vfp_vec_guard {
        // `regalloc::analyze_loop_hot_regs` bails on `ArmVfpVectorGuard`; rank locally here
        // since the pre-header hoists the `FPSCR.LEN == 0` guard for the entire loop.
        if max_regs > 0 && unique_unpinned > 0 {
            reg_alloc.clear();
            for &op in ops {
                match op {
                    IrOp::ReadGuestGpr { reg, .. } | IrOp::WriteGuestGpr { reg, .. }
                        if reg.is_valid() && reg_cfg.pinned[reg.index()].is_none() =>
                    {
                        reg_alloc.freq[reg.index()] =
                            reg_alloc.freq[reg.index()].saturating_add(1);
                    }
                    _ => {}
                }
            }
            let mut cands = [0u8; MAX_GUEST_REGS];
            let mut count = 0usize;
            for g in 0..MAX_GUEST_REGS {
                if reg_alloc.freq[g] > 0 {
                    cands[count] = g as u8;
                    count += 1;
                }
            }
            cands[..count].sort_unstable_by(|&a, &b| {
                reg_alloc.freq[b as usize]
                    .cmp(&reg_alloc.freq[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            for &g in cands[..count].iter().take(max_regs) {
                hot_gprs_out.push(GuestReg(g));
            }
        }
    } else if max_regs > 0 {
        // Never lock registers clobbered by ops in this loop (always keeps `RAX` free as well).
        analyze_loop_hot_regs(
            ir,
            b_idx as u32,
            &[b_idx as u32],
            &reg_cfg,
            clobbered,
            max_regs,
            reg_alloc,
            hot_gprs_out,
        );
    }

    if allow_vfp_lock && !has_alias_conflict && !seen_fp_scratch.is_empty() {
        // Frequency-rank VFP registers so hot accumulators (e.g. s20..s23) stay locked.
        seen_fp_scratch.sort_unstable_by(|&(ra, fa), &(rb, fb)| {
            fb.cmp(&fa)
                .then_with(|| ra.is_double().cmp(&rb.is_double()))
                .then_with(|| ra.byte_offset().cmp(&rb.byte_offset()))
        });
        let cap = if seen_fp_scratch.len() <= VFP_SLOTS {
            VFP_SLOTS
        } else if written_fp_regs
            .iter()
            .all(|w| seen_fp_scratch.iter().take(VFP_SLOTS - 1).any(|&(r, _)| r == *w))
        {
            VFP_SLOTS - 1
        } else {
            VFP_SLOTS - 3
        };
        vfp_regs_out.extend(seen_fp_scratch.iter().take(cap).map(|&(r, _)| r));
    }

    if hot_gprs_out.is_empty() && vfp_regs_out.is_empty() {
        return None;
    }

    // Dedicate a spare unlocked pool GPR to cache `ctx.vfp` across the loop when VFP regs are
    // used and doing so will not starve the loop's scratch register requirement.
    // The loop pre-header adds `vp` to `vp_avoid`, so `hot_gprs_out` takes the remaining regs.
    let vfp_ptr_reg = if !seen_fp_scratch.is_empty()
        && !has_write_fpscr
        && !has_page_table_mem
        && avail_pool > hot_gprs_out.len() + min_spare
    {
        [R11, R10, RDX, RCX]
            .into_iter()
            .find(|&cand| (clobbered & (1u32 << cand)) == 0 && (seen_hosts & (1u32 << cand)) != 0)
    } else {
        None
    };

    Some(LoopAnalysis { clobbered, has_vfp_vec_guard, vfp_ptr_reg })
}

struct ColdSlowMem {
    j_cross: Option<usize>,
    j_null: usize,
    resume_pos: usize,
    addr_r32: u8,
    dst_or_val_r32: u8,
    save_r10_guest: Option<GuestReg>,
    width: IrWidth,
    signed: bool,
    big_endian: bool,
    is_write: bool,
}

struct ColdSlowFp {
    j_cross: usize,
    j_null: usize,
    resume_pos: usize,
    xmm: u8,
    double: bool,
    big_endian: bool,
    is_write: bool,
}

struct ColdFmaTieFix {
    j_tie: usize,
    resume_pos: usize,
    x_l: u8,
    x_r: u8,
    x_a: u8,
    b_in_rdx: bool,
    sub: bool,
}

struct ColdPsq {
    j_quant: usize,
    resume_pos: usize,
    w: bool,
    is_store: bool,
}

struct ColdPageGroup {
    j_cross: usize,
    j_null: usize,
    resume_pos: usize,
    ops_start: u32,
    ops_len: u16,
}

#[derive(Clone, Copy)]
enum ColdGroupOp {
    LoadInt { rel_disp: u32, width: IrWidth, signed: bool, big_endian: bool, dst: GroupIntDst },
    StoreInt { rel_disp: u32, width: IrWidth, big_endian: bool, src: GroupIntSrc },
    LoadFp { rel_disp: u32, double: bool, big_endian: bool, xmm: u8 },
    StoreFp { rel_disp: u32, double: bool, big_endian: bool, xmm: u8 },
}

#[derive(Clone, Copy)]
enum GroupIntDst {
    HostReg(u8),
    GuestMem(GuestReg),
    Spill(u16),
}

#[derive(Clone, Copy)]
enum GroupIntSrc {
    HostReg(u8),
    GuestMem(GuestReg),
    Const(u32),
    Spill(u16),
}

struct ColdStaleCheck {
    j_stale: usize,
    resume_pos: usize,
    guest_pc: u32,
    func_idx: u32,
}

struct ColdVfpVec {
    j_vec: usize,
    resume_pos: usize,
    packed: u32,
    pre_slots: [Option<VfpSlot>; VFP_SLOTS],
    post_slots: [Option<VfpSlot>; VFP_SLOTS],
    gpr_start: u32,
    gpr_len: u16,
    copy_rd_to_spill: Option<(VfpReg, u16)>,
}

struct ColdVfpLoop {
    j_vec_loop: usize,
    b_idx: usize,
}

struct ColdLoopExit {
    j_exit: usize,
    target_block: u32,
    preload: bool,
    gpr_start: u32,
    gpr_len: u16,
    vfp_start: u32,
    vfp_len: u16,
}

struct ColdFaultMem {
    fault_pos: usize,
    resume_pos: usize,
    addr_r: u8,
    dst_or_val_r: u8,
    width: IrWidth,
    signed: bool,
    big_endian: bool,
    is_write: bool,
    is_fp: bool,
    addr_has_r12: bool,
}

#[derive(Clone, Copy)]
struct ColdFaultDesc {
    fault_pos: u32,
    resume_pos: u32,
    packed: u32,
}

fn pack_fault_desc(cf: &ColdFaultMem, is_ppc32: bool) -> u32 {
    let width_bits = match cf.width {
        IrWidth::W8 => 0u32,
        IrWidth::W16 => 1u32,
        IrWidth::W32 => 2u32,
        IrWidth::W64 => 3u32,
    };
    let need_swap = if is_ppc32 { !cf.big_endian } else { cf.big_endian };
    let store_already_swapped = cf.is_write && !cf.is_fp;
    debug_assert!(cf.addr_r < 16 && cf.dst_or_val_r < 16);
    debug_assert!(
        !matches!(cf.addr_r, RBX | RSP | R12 | R14 | R15),
        "unexpected addr_r {} in FaultSlowMem",
        cf.addr_r
    );
    debug_assert!(
        cf.is_fp || !matches!(cf.dst_or_val_r, RBX | RSP | R12 | R14 | R15),
        "unexpected dst_or_val_r {} in FaultSlowMem",
        cf.dst_or_val_r
    );
    (cf.addr_r as u32)
        | ((cf.dst_or_val_r as u32) << 4)
        | (width_bits << 8)
        | ((cf.is_write as u32) << 10)
        | ((cf.is_fp as u32) << 11)
        | ((cf.signed as u32) << 12)
        | ((need_swap as u32) << 13)
        | ((cf.addr_has_r12 as u32) << 14)
        | ((is_ppc32 as u32) << 15)
        | ((store_already_swapped as u32) << 16)
}

fn emit_cold_fault_tail(
    buf: &mut X64Buf,
    stubs: &RuntimeStubs,
    descs: &[ColdFaultDesc],
    all_faults: &mut Vec<(u32, u32)>,
) {
    for d in descs {
        let cold_pos = buf.pos();
        all_faults.push((d.fault_pos, cold_pos as u32));
        buf.call_to(stubs.fault_backpatch);
        buf.push_imm32(d.packed as i32);
        buf.call_to(stubs.fault_slow_mem);
        buf.jmp_to(d.resume_pos as usize);
    }
}

fn emit_cold_fault_tail_reloc(
    buf: &mut X64Buf,
    descs: &[ColdFaultDesc],
    relocs: &mut Vec<(u32, RelocKind)>,
) -> Vec<(u32, u32)> {
    let mut fault_entries = Vec::with_capacity(descs.len());
    for d in descs {
        let cold_pos = buf.pos();
        fault_entries.push((d.fault_pos, cold_pos as u32));
        let disp_bp = buf.call_rel32();
        relocs.push((disp_bp as u32, RelocKind::StubCall(StubId::FaultBackpatch)));
        buf.push_imm32(d.packed as i32);
        let disp_sm = buf.call_rel32();
        relocs.push((disp_sm as u32, RelocKind::StubCall(StubId::FaultSlowMem)));
        buf.jmp_to(d.resume_pos as usize);
    }
    fault_entries.sort_unstable_by_key(|&(f, _)| f);
    fault_entries
}

struct FnEmitter<'a> {
    ir: &'a IrFunction,
    known_targets: &'a AddrBitSet,
    options: CompileOptions,
    emit_stale: bool,
    reg_cfg: RegCacheConfig,
    allow_ext_gprs: bool,
    sync_arm32_pins: bool,
    abi: ContextOffsets,
    force_rsp_spill: bool,
    ext_gprs: u32,
    frame_bytes: u32,
    spill_base: u32,
    spill_slots_reserved: u32,
    next_spill_slot: u32,
    buf: X64Buf,
    relocs: Vec<Reloc>,
    block_patches: Vec<BlockPatch>,
    epilogue_patches: Vec<usize>,
    depth_overflow_patches: Vec<(usize, Option<u32>)>,
    budget_exits: Vec<BudgetExit>,
    cold_mem: Vec<ColdSlowMem>,
    cold_fp: Vec<ColdSlowFp>,
    cold_fault: Vec<ColdFaultMem>,
    cold_fault_descs: Vec<ColdFaultDesc>,
    cold_fma: Vec<ColdFmaTieFix>,
    cold_psq: Vec<ColdPsq>,
    cold_groups: Vec<ColdPageGroup>,
    cold_group_ops_pool: Vec<ColdGroupOp>,
    cold_stale: Option<ColdStaleCheck>,
    cold_vfp_vec: Vec<ColdVfpVec>,
    cold_loop_exits: Vec<ColdLoopExit>,
    cold_vfp_loops: Vec<ColdVfpLoop>,
    flush_gpr_pool: Vec<(GuestReg, u8)>,
    flush_vfp_pool: Vec<(u8, VfpReg)>,
    gpr_cache: HotRegCache,
    vfp_cache: VfpCache,
    locked_gpr_mask: u32,
    locked_vfp_mask: u16,
    live_temp_mask: u32,
    active_loop: Option<LoopPlan>,
    vfp_ptr_reg: Option<u8>,
    loop_vfp_vec_hoisted: bool,
    loop_back_override: Option<usize>,
    disable_page_groups: bool,
    last_r14_const: Option<u32>,
    thumb_known_arm: bool,
    block_gen: u32,
    block_ops_start: usize,
    block_ops_end: usize,
    cur_op_rel: u32,
    cur_block_thumb: bool,
}

#[allow(clippy::too_many_arguments)]
fn emit_ir_function_attempt(
    ir: &IrFunction,
    known_targets: &AddrBitSet,
    options: CompileOptions,
    emit_stale: bool,
    reg_cfg: RegCacheConfig,
    allow_ext_gprs: bool,
    sync_arm32_pins: bool,
    abi: ContextOffsets,
    ext_gprs: u32,
    frame_bytes: u32,
    spill_base: u32,
    spill_slots_reserved: u32,
    force_rsp_spill: bool,
    reg_alloc: &mut RegAllocScratch,
    cg: &mut CodegenScratch,
) -> (u32, u32, bool, bool) {
    cg.prepare_func(ir.next_vreg as usize, ir.blocks.len(), ir.page_groups.len());

    let mut em = FnEmitter {
        ir,
        known_targets,
        options,
        emit_stale,
        reg_cfg,
        allow_ext_gprs,
        sync_arm32_pins,
        abi,
        force_rsp_spill,
        ext_gprs,
        frame_bytes,
        spill_base,
        spill_slots_reserved,
        next_spill_slot: 0,
        buf: std::mem::take(&mut cg.buf),
        relocs: std::mem::take(&mut cg.relocs),
        block_patches: std::mem::take(&mut cg.block_patches),
        epilogue_patches: std::mem::take(&mut cg.epilogue_patches),
        depth_overflow_patches: std::mem::take(&mut cg.depth_overflow_patches),
        budget_exits: std::mem::take(&mut cg.budget_exits),
        cold_mem: std::mem::take(&mut cg.cold_mem),
        cold_fp: std::mem::take(&mut cg.cold_fp),
        cold_fault: std::mem::take(&mut cg.cold_fault),
        cold_fault_descs: std::mem::take(&mut cg.cold_fault_descs),
        cold_fma: std::mem::take(&mut cg.cold_fma),
        cold_psq: std::mem::take(&mut cg.cold_psq),
        cold_groups: std::mem::take(&mut cg.cold_groups),
        cold_group_ops_pool: std::mem::take(&mut cg.cold_group_ops_pool),
        cold_stale: None,
        cold_vfp_vec: std::mem::take(&mut cg.cold_vfp_vec),
        cold_loop_exits: std::mem::take(&mut cg.cold_loop_exits),
        cold_vfp_loops: std::mem::take(&mut cg.cold_vfp_loops),
        flush_gpr_pool: std::mem::take(&mut cg.flush_gpr_pool),
        flush_vfp_pool: std::mem::take(&mut cg.flush_vfp_pool),
        gpr_cache: HotRegCache::new(reg_cfg),
        vfp_cache: VfpCache::default(),
        locked_gpr_mask: 0,
        locked_vfp_mask: 0,
        live_temp_mask: 0,
        active_loop: None,
        vfp_ptr_reg: None,
        loop_vfp_vec_hoisted: false,
        loop_back_override: None,
        disable_page_groups: false,
        last_r14_const: None,
        thumb_known_arm: !ir.entry_thumb,
        block_gen: 1,
        block_ops_start: 0,
        block_ops_end: 0,
        cur_op_rel: 0,
        cur_block_thumb: ir.entry_thumb,
    };

    // Prologue: exact `sub rsp, 8` matches `audit_x64.rs` and `emit_x64::emit_override_wrapper`.
    em.buf.alu_r64_imm32(X64Alu::Sub, RSP, 8);
    let entry_local = em.buf.pos() as u32;

    // Emit StaleCheck BEFORE reserving `frame_bytes` so shared `StubId::StaleCheck`
    // (`add rsp, 16; ret`) always unwinds cleanly.
    let mut skip_leading_stale = false;
    if em.emit_stale && em.options.emit_stale_checks && ir.func_idx != u32::MAX && !ir.blocks.is_empty() {
        let b0 = &ir.blocks[0];
        let s0 = b0.op_start as usize;
        let e0 = s0 + b0.op_len as usize;
        if b0.guest_pc == ir.entry_guest_pc {
            if let Some(&IrOp::StaleCheck { guest_pc }) =
                ir.ops[s0..e0].iter().find(|op| !matches!(op, IrOp::Nop))
            {
                if guest_pc == ir.entry_guest_pc {
                    em.emit_stale_check(guest_pc, ir.func_idx);
                    skip_leading_stale = true;
                }
            }
        }
    }

    if em.frame_bytes > 0 {
        em.buf.alu_r64_imm32(X64Alu::Sub, RSP, em.frame_bytes as i32);
        // Zero-initialize synthetic extended guest GPRs `[16..16 + ext_gprs]`.
        for g_ext in 0..em.ext_gprs {
            em.buf.str_imm32_mem(RSP, (g_ext * 4) as i32, 0);
        }
    }

    let mut has_loop = false;
    let mut entry_block_idx = 0usize;
    for &(g_addr, b_id) in &ir.guest_to_block {
        if g_addr == ir.entry_guest_pc {
            entry_block_idx = b_id as usize;
            break;
        }
    }
    if entry_block_idx != 0 && entry_block_idx < ir.blocks.len() {
        let p = em.buf.jmp_rel32();
        em.block_patches.push(BlockPatch {
            disp_pos: p,
            target_block: entry_block_idx as u32,
            preload: true,
        });
    }

    for b_idx in 0..ir.blocks.len() {
        let b = ir.blocks[b_idx];
        em.cur_block_thumb = b.thumb;
        em.thumb_known_arm = !b.thumb;
        em.last_r14_const = None;
        em.block_ops_start = b.op_start as usize;
        em.block_ops_end = em.block_ops_start + b.op_len as usize;
        em.gpr_cache.reset();
        em.vfp_cache.clear();
        em.locked_gpr_mask = 0;
        em.locked_vfp_mask = 0;
        em.live_temp_mask = 0;
        em.active_loop = None;
        em.vfp_ptr_reg = None;
        em.loop_vfp_vec_hoisted = false;
        em.loop_back_override = None;
        em.disable_page_groups = false;

        em.block_gen = cg.next_block_gen();
        let ops_slice = &ir.ops[em.block_ops_start..em.block_ops_end];
        cg.reset_block_tracking(ops_slice.len());
        let mut last_call_rel: Option<u32> = None;
        for (rel, op) in ops_slice.iter().enumerate() {
            if matches!(op, IrOp::Nop) {
                continue;
            }
            if matches!(op, IrOp::CallDirect { .. } | IrOp::CallIndirect { .. }) {
                last_call_rel = Some(rel as u32);
            }
            for u in op.use_vregs() {
                if u.is_some() {
                    cg.set_last_use(u, rel as u32, em.block_gen);
                }
            }
        }
        if !allow_ext_gprs && !em.force_rsp_spill {
            if let Some(last_c) = last_call_rel {
                let len = ops_slice.len();
                cg.next_call.clear();
                cg.next_call.resize(len, u32::MAX);
                let mut cur_next = u32::MAX;
                for rel in (0..len).rev() {
                    cg.next_call[rel] = cur_next;
                    if matches!(
                        ops_slice[rel],
                        IrOp::CallDirect { .. } | IrOp::CallIndirect { .. }
                    ) {
                        cur_next = rel as u32;
                    }
                }
                for (rel, op) in ops_slice.iter().enumerate() {
                    if rel as u32 >= last_c {
                        break;
                    }
                    let nc = cg.next_call[rel];
                    if nc == u32::MAX {
                        break;
                    }
                    for d in op.def_vregs() {
                        if d.is_some() && cg.get_last_use(d, em.block_gen) > nc {
                            em.force_rsp_spill = true;
                            break;
                        }
                    }
                    if em.force_rsp_spill {
                        break;
                    }
                }
            }
        }

        let preload_pos = em.buf.pos();
        cg.block_preload_offsets[b_idx] = preload_pos as u32;

        // Detect & promote clean single-header self-loop registers.
        if let Some(plan) = analyze_self_loop(
            ir,
            b_idx,
            options,
            reg_cfg,
            sync_arm32_pins,
            sync_arm32_pins || abi.guest_arch == GuestArch::Ppc32,
            &cg.block_live_in_flags,
            reg_alloc,
            &mut cg.loop_hot_gprs,
            &mut cg.loop_vfp_regs,
            &mut cg.loop_seen_fp,
        ) {
            has_loop = true;
            if plan.has_vfp_vec_guard {
                // Single hoisted `FPSCR.LEN == 0` check in the pre-header; if `LEN != 0`,
                // branch to a non-cached cold copy of the loop block.
                em.buf.ldr_r64_mem(RCX, RBX, em.abi.ctx_fpscr as i32);
                emit_test_mem32_imm(&mut em.buf, RCX, 0x0007_0000);
                let j_vec_loop = em.buf.jcc_rel32(cc::NZ);
                em.cold_vfp_loops.push(ColdVfpLoop { j_vec_loop, b_idx });
                em.loop_vfp_vec_hoisted = true;
            }

            let mut locked_gpr_mask = 0u32;
            let mut hot_gprs = Vec::with_capacity(cg.loop_hot_gprs.len());
            let vp_avoid = plan.vfp_ptr_reg.map_or(0u32, |vp| 1u32 << vp);
            for &g in &cg.loop_hot_gprs {
                if em.gpr_cache.pinned_host(g).is_some() {
                    continue;
                }
                let avoid = plan.clobbered | locked_gpr_mask | vp_avoid;
                if !em.reg_cfg.dynamic_pool.iter().any(|&h| h < 32 && (avoid & (1u32 << h)) == 0) {
                    break;
                }
                if let CacheAction::Load { host, .. } = em.gpr_cache.access_read(g, avoid) {
                    debug_assert_eq!(plan.clobbered & (1u32 << host), 0);
                    em.load_guest_from_backing(host, g);
                    locked_gpr_mask |= 1u32 << host;
                    hot_gprs.push(g);
                }
            }
            em.gpr_cache.lock_hot_regs(&hot_gprs, !(locked_gpr_mask));
            if let Some(vp) = plan.vfp_ptr_reg {
                if (locked_gpr_mask & (1u32 << vp)) == 0 {
                    em.buf.ldr_r64_mem(vp, RBX, em.abi.ctx_vfp as i32);
                    locked_gpr_mask |= 1u32 << vp;
                    em.vfp_ptr_reg = Some(vp);
                }
            }
            em.locked_gpr_mask = locked_gpr_mask;

            let mut locked_vfp_mask = 0u16;
            for &vr in &cg.loop_vfp_regs {
                let xmm = em.vfp_read(vr, locked_vfp_mask);
                locked_vfp_mask |= 1u16 << xmm;
            }
            em.locked_vfp_mask = locked_vfp_mask;

            let pad = (32 - (em.buf.pos() & 31)) & 31;
            if pad != 0 {
                em.buf.nop_n(pad);
            }
            let body_pos = em.buf.pos();
            cg.block_offsets[b_idx] = body_pos as u32;
            em.active_loop = Some(LoopPlan { body_pos });
        } else {
            cg.block_offsets[b_idx] = preload_pos as u32;
        }

        em.emit_block(b_idx, b_idx == 0 && skip_leading_stale, cg);
        em.active_loop = None;
        em.vfp_ptr_reg = None;
        em.loop_vfp_vec_hoisted = false;
        em.locked_gpr_mask = 0;
        em.locked_vfp_mask = 0;
    }

    em.emit_cold_sections(cg);

    // Shared epilogue:
    let epilogue_pos = em.buf.pos();
    for p in &em.epilogue_patches {
        em.buf.patch_rel32(*p, epilogue_pos);
    }
    em.emit_epilogue_ret();

    // Build exported label map. Whenever `frame_bytes > 0`, emit entry trampolines for
    // every non-entry exported block so external callers always allocate `frame_bytes`
    // (and zero `ext_gprs`) before entering `block_preload_offsets[b_id]`.
    cg.labels.clear();
    for &(g_addr, b_id) in &ir.guest_to_block {
        let off = if g_addr == ir.entry_guest_pc {
            entry_local
        } else {
            let bi = b_id as usize;
            let preload = cg.block_preload_offsets[bi];
            if preload == u32::MAX {
                u32::MAX
            } else if em.frame_bytes > 0 {
                if cg.tramp_done_gen[bi] == cg.tramp_gen {
                    cg.tramp_offsets[bi]
                } else {
                    let tramp = em.buf.pos() as u32;
                    em.buf.alu_r64_imm32(X64Alu::Sub, RSP, em.frame_bytes as i32);
                    for g_ext in 0..em.ext_gprs {
                        em.buf.str_imm32_mem(RSP, (g_ext * 4) as i32, 0);
                    }
                    em.buf.jmp_to(preload as usize);
                    cg.tramp_done_gen[bi] = cg.tramp_gen;
                    cg.tramp_offsets[bi] = tramp;
                    tramp
                }
            } else {
                preload
            }
        };
        if off != u32::MAX {
            cg.labels.push((g_addr, off));
        }
    }

    // Patch inter-block jumps.
    for bp in &em.block_patches {
        let target_arr = if bp.preload {
            &cg.block_preload_offsets
        } else {
            &cg.block_offsets
        };
        let target = target_arr[bp.target_block as usize];
        debug_assert_ne!(target, u32::MAX, "missing target block {}", bp.target_block);
        em.buf.patch_rel32(bp.disp_pos, target as usize);
    }

    let needed = em.next_spill_slot;
    let saw_cross_call = em.force_rsp_spill;
    cg.buf = em.buf;
    cg.relocs = em.relocs;
    cg.block_patches = em.block_patches;
    cg.epilogue_patches = em.epilogue_patches;
    cg.depth_overflow_patches = em.depth_overflow_patches;
    cg.budget_exits = em.budget_exits;
    cg.cold_mem = em.cold_mem;
    cg.cold_fp = em.cold_fp;
    cg.cold_fault = em.cold_fault;
    cg.cold_fault_descs = em.cold_fault_descs;
    cg.cold_fma = em.cold_fma;
    cg.cold_psq = em.cold_psq;
    cg.cold_groups = em.cold_groups;
    cg.cold_group_ops_pool = em.cold_group_ops_pool;
    cg.cold_vfp_vec = em.cold_vfp_vec;
    cg.cold_loop_exits = em.cold_loop_exits;
    cg.cold_vfp_loops = em.cold_vfp_loops;
    cg.flush_gpr_pool = em.flush_gpr_pool;
    cg.flush_vfp_pool = em.flush_vfp_pool;

    (entry_local, needed, has_loop, saw_cross_call)
}

impl<'a> FnEmitter<'a> {
    #[inline(always)]
    fn emit_epilogue_ret(&mut self) {
        let total = 8u32 + self.frame_bytes;
        self.buf.alu_r64_imm32(X64Alu::Add, RSP, total as i32);
        self.buf.ret();
    }

    #[inline(always)]
    fn emit_stale_check(&mut self, guest_pc: u32, func_idx: u32) {
        self.buf.ldr_r64_mem(RAX, RBX, self.abi.stale_ptr as i32);
        self.buf.test_r64_r64(RAX, RAX);
        let j_stale = self.buf.jcc_rel32(cc::NZ);
        let resume_pos = self.buf.pos();
        self.cold_stale = Some(ColdStaleCheck { j_stale, resume_pos, guest_pc, func_idx });
    }

    #[inline(always)]
    fn guest_mem_base_disp(&self, guest: GuestReg) -> (u8, i32) {
        if guest.0 < self.abi.num_inline_gprs {
            (RBX, (self.abi.ctx_r0 as i32) + (guest.0 as i32) * 4)
        } else {
            debug_assert!(
                self.allow_ext_gprs,
                "backend received GuestReg({}) >= {}",
                guest.0, self.abi.num_inline_gprs
            );
            debug_assert!(((guest.0 - self.abi.num_inline_gprs) as u32) < self.ext_gprs);
            (RSP, ((guest.0 - self.abi.num_inline_gprs) as i32) * 4)
        }
    }

    #[inline(always)]
    fn spill_base_disp(&self, slot: u16) -> (u8, i32) {
        if !self.allow_ext_gprs && !self.force_rsp_spill && self.frame_bytes == 0 && (slot as u32) < 8 {
            (RBX, (self.abi.ir_spill as i32) + (slot as i32) * 8)
        } else {
            (RSP, (self.spill_base + (slot as u32) * 8) as i32)
        }
    }

    #[inline(always)]
    fn store_spill_r64(&mut self, slot: u16, reg: u8) {
        let (base, disp) = self.spill_base_disp(slot);
        self.buf.str_r64_mem(reg, base, disp);
    }

    #[inline(always)]
    fn load_spill_r64(&mut self, reg: u8, slot: u16) {
        let (base, disp) = self.spill_base_disp(slot);
        self.buf.ldr_r64_mem(reg, base, disp);
    }

    #[inline(always)]
    fn store_spill_r32(&mut self, slot: u16, reg: u8) {
        let (base, disp) = self.spill_base_disp(slot);
        self.buf.str_r32_mem(reg, base, disp);
    }

    #[inline(always)]
    fn load_spill_r32(&mut self, reg: u8, slot: u16) {
        let (base, disp) = self.spill_base_disp(slot);
        self.buf.ldr_r32_mem(reg, base, disp);
    }

    #[inline(always)]
    fn store_spill_fp(&mut self, slot: u16, xmm: u8, double: bool) {
        let (base, disp) = self.spill_base_disp(slot);
        if double {
            self.buf.movsd_store(base, disp, xmm);
        } else {
            self.buf.movss_store(base, disp, xmm);
        }
    }

    #[inline(always)]
    fn load_spill_fp(&mut self, xmm: u8, slot: u16, double: bool) {
        let (base, disp) = self.spill_base_disp(slot);
        if double {
            self.buf.movsd_load(xmm, base, disp);
        } else {
            self.buf.movss_load(xmm, base, disp);
        }
    }

    #[inline(always)]
    fn has_pinned_regs(&self) -> bool {
        self.sync_arm32_pins || self.abi.guest_arch == GuestArch::Ppc32
    }

    #[inline(always)]
    fn stub_clobber_mask(&self) -> u32 {
        if self.has_pinned_regs() {
            (1u32 << RAX) | (1u32 << RCX) | (1u32 << RDX) | (1u32 << R10) | (1u32 << R11)
        } else {
            (1u32 << RAX)
                | (1u32 << RCX)
                | (1u32 << RDX)
                | (1u32 << RDI)
                | (1u32 << RSI)
                | (1u32 << R8)
                | (1u32 << R9)
                | (1u32 << R10)
                | (1u32 << R11)
        }
    }

    #[inline]
    fn alloc_spill_slot(&mut self, cg: &mut CodegenScratch) -> u16 {
        let cap = if !self.allow_ext_gprs && !self.force_rsp_spill && self.frame_bytes == 0 {
            8
        } else {
            self.spill_slots_reserved
        };
        if let Some(reused) = cg.free_spill_slots.pop() {
            if (reused as u32) < cap {
                return reused;
            }
        }
        let slot = self.next_spill_slot;
        self.next_spill_slot += 1;
        // Clamp safely during dry-run re-emit sizing; frame will be resized before code is kept.
        if slot < cap { slot as u16 } else { 0 }
    }

    #[inline]
    fn direct_gpr_host(&self, reg: GuestReg) -> Option<u8> {
        if !reg.is_valid() {
            return None;
        }
        if let Some(p) = self.gpr_cache.pinned_host(reg) {
            return Some(p);
        }
        if let Some(h) = self.gpr_cache.lookup(reg) {
            if h < 32 && (self.locked_gpr_mask & (1u32 << h)) != 0 {
                return Some(h);
            }
        }
        None
    }

    #[inline]
    fn mark_direct_gpr_written(&mut self, reg: GuestReg) {
        let _ = self.gpr_cache.access_write(reg, 0);
        if reg.0 == 14 {
            self.last_r14_const = None;
        }
    }

    #[inline]
    fn vreg_in_host(&self, v: VReg, host: u8, cg: &CodegenScratch) -> bool {
        match cg.get_vloc(v, self.block_gen) {
            VLoc::Temp(h) => h == host,
            VLoc::GuestAlias { reg } => self.gpr_cache.lookup(reg) == Some(host),
            _ => false,
        }
    }

    fn locked_guest_in_host(&self, host: u8) -> Option<GuestReg> {
        if host >= 32 || (self.locked_gpr_mask & (1u32 << host)) == 0 {
            return None;
        }
        let mut mask = self.gpr_cache.resident_mask();
        while mask != 0 {
            let g = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            let gr = GuestReg(g);
            if self.gpr_cache.pinned_host(gr).is_none() && self.gpr_cache.lookup(gr) == Some(host) {
                return Some(gr);
            }
        }
        None
    }

    fn next_non_nop(&self, from: usize, end: usize) -> Option<usize> {
        let mut i = from;
        while i < end {
            if !matches!(self.ir.ops[i], IrOp::Nop) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    #[inline]
    fn load_guest_from_backing(&mut self, host_r32: u8, guest: GuestReg) {
        let (base, disp) = self.guest_mem_base_disp(guest);
        self.buf.ldr_r32_mem(host_r32, base, disp);
    }

    #[inline]
    fn store_guest_to_backing(&mut self, guest: GuestReg, host_r32: u8) {
        let (base, disp) = self.guest_mem_base_disp(guest);
        self.buf.str_r32_mem(host_r32, base, disp);
    }

    fn apply_spills(&mut self, list: &[(GuestReg, u8); MAX_CACHE_SLOTS], n: usize) {
        for &(g, h) in &list[..n] {
            self.store_guest_to_backing(g, h);
        }
    }

    fn flush_gpr_unlocked(&mut self) {
        let mut out = [(GuestReg(0), 0u8); MAX_CACHE_SLOTS];
        let n = self.gpr_cache.flush_dirty_unlocked(&mut out);
        self.apply_spills(&out, n);
    }

    fn flush_gpr_all(&mut self) {
        let mut out = [(GuestReg(0), 0u8); MAX_CACHE_SLOTS];
        let n = self.gpr_cache.flush_all(&mut out);
        self.apply_spills(&out, n);
    }

    fn snapshot_dirty_gprs(&mut self) -> (u32, u16) {
        let start = self.flush_gpr_pool.len();
        let mut mask = self.gpr_cache.dirty_mask();
        while mask != 0 {
            let g = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            let gr = GuestReg(g);
            if self.gpr_cache.pinned_host(gr).is_none() {
                if let Some(h) = self.gpr_cache.lookup(gr) {
                    self.flush_gpr_pool.push((gr, h));
                }
            }
        }
        (start as u32, (self.flush_gpr_pool.len() - start) as u16)
    }

    fn snapshot_dirty_vfp(&mut self) -> (u32, u16) {
        let start = self.flush_vfp_pool.len();
        let mut occ = self.vfp_cache.occupied_mask;
        while occ != 0 {
            let i = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            if let Some(s) = self.vfp_cache.slots[i] {
                if s.dirty {
                    self.flush_vfp_pool.push((i as u8, s.reg));
                }
            }
        }
        (start as u32, (self.flush_vfp_pool.len() - start) as u16)
    }

    fn invalidate_gpr_mask(&mut self, host_mask: u32) {
        let safe_mask = host_mask & !self.locked_gpr_mask;
        if safe_mask == 0 {
            return;
        }
        let mut out = [(GuestReg(0), 0u8); MAX_CACHE_SLOTS];
        let n = self.gpr_cache.invalidate_volatile(safe_mask, &mut out);
        self.apply_spills(&out, n);
    }

    fn evict_gpr_host(&mut self, host: u8) {
        if (self.locked_gpr_mask & (1u32 << host)) != 0 {
            return;
        }
        if let Some((g, h)) = self.gpr_cache.evict_host(host) {
            self.store_guest_to_backing(g, h);
        }
    }

    fn has_usable_pool_reg(&self, avoid_mask: u32) -> bool {
        let blocked = avoid_mask | self.locked_gpr_mask | self.live_temp_mask;
        self.reg_cfg
            .dynamic_pool
            .iter()
            .any(|&h| h < 32 && (blocked & (1u32 << h)) == 0)
    }

    /// Writes `src_r32` to `guest`, updating pinned/cached slot when available.
    /// NEVER clobbers `EFLAGS`.
    fn write_guest_gpr_from(&mut self, guest: GuestReg, src_r32: u8, avoid_mask: u32) {
        if let Some(h) = self.gpr_cache.lookup(guest) {
            let _ = self.gpr_cache.access_write(guest, 0);
            if src_r32 != h {
                self.buf.mov_r32_r32(h, src_r32);
            }
            return;
        }
        let blocked = avoid_mask | self.live_temp_mask | (1u32 << src_r32);
        if self.has_usable_pool_reg(blocked) {
            match self.gpr_cache.access_write(guest, blocked) {
                CacheAction::Hit { host } => {
                    if src_r32 != host {
                        self.buf.mov_r32_r32(host, src_r32);
                    }
                }
                CacheAction::Load { host, spill, .. } => {
                    if let Some((sg, sh)) = spill {
                        self.store_guest_to_backing(sg, sh);
                    }
                    if src_r32 != host {
                        self.buf.mov_r32_r32(host, src_r32);
                    }
                }
            }
        } else {
            self.store_guest_to_backing(guest, src_r32);
        }
    }

    fn flush_vfp_unlocked(&mut self) {
        let mut occ = self.vfp_cache.occupied_mask;
        if occ == 0 {
            return;
        }
        let (ptr_reg, mut ptr_loaded) = match self.vfp_ptr_reg {
            Some(vp) => (vp, true),
            None => (RAX, false),
        };
        while occ != 0 {
            let i = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            let xmm = VFP_BASE_XMM + i as u8;
            if (self.locked_vfp_mask & (1u16 << xmm)) != 0 {
                continue;
            }
            if let Some(slot) = self.vfp_cache.slots[i].take() {
                self.vfp_cache.occupied_mask &= !(1u16 << i);
                if slot.dirty {
                    if !ptr_loaded {
                        self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                        ptr_loaded = true;
                    }
                    if slot.reg.is_double() {
                        self.buf.movsd_store(ptr_reg, slot.reg.byte_offset(), xmm);
                    } else {
                        self.buf.movss_store(ptr_reg, slot.reg.byte_offset(), xmm);
                    }
                }
            }
        }
    }

    fn flush_vfp_all_using(&mut self, ptr_reg: u8, already_loaded: bool) {
        let mut occ = self.vfp_cache.occupied_mask;
        if occ == 0 {
            return;
        }
        let mut ptr_loaded = already_loaded;
        while occ != 0 {
            let i = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            if let Some(slot) = self.vfp_cache.slots[i].take() {
                if slot.dirty {
                    if !ptr_loaded {
                        self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                        ptr_loaded = true;
                    }
                    let xmm = VFP_BASE_XMM + i as u8;
                    if slot.reg.is_double() {
                        self.buf.movsd_store(ptr_reg, slot.reg.byte_offset(), xmm);
                    } else {
                        self.buf.movss_store(ptr_reg, slot.reg.byte_offset(), xmm);
                    }
                }
            }
        }
        self.vfp_cache.occupied_mask = 0;
    }

    fn flush_vfp_all(&mut self) {
        match self.vfp_ptr_reg {
            Some(vp) => self.flush_vfp_all_using(vp, true),
            None => self.flush_vfp_all_using(RAX, false),
        }
    }

    fn vfp_alloc_slot(
        &mut self,
        reg: VfpReg,
        load_if_miss: bool,
        mark_dirty: bool,
        pinned_xmm_mask: u16,
        ptr_reg: u8,
        already_loaded: bool,
    ) -> u8 {
        let mut ptr_loaded = already_loaded;
        // 1. Flush & evict strictly-different overlapping S/D alias.
        for i in 0..VFP_SLOTS {
            if let Some(slot) = self.vfp_cache.slots[i] {
                if slot.reg != reg && slot.reg.aliases(reg) {
                    if slot.dirty {
                        if !ptr_loaded {
                            self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                            ptr_loaded = true;
                        }
                        let xmm = VFP_BASE_XMM + i as u8;
                        if slot.reg.is_double() {
                            self.buf.movsd_store(ptr_reg, slot.reg.byte_offset(), xmm);
                        } else {
                            self.buf.movss_store(ptr_reg, slot.reg.byte_offset(), xmm);
                        }
                    }
                    self.vfp_cache.slots[i] = None;
                    self.vfp_cache.occupied_mask &= !(1u16 << i);
                }
            }
        }
        // 2. Hit existing slot?
        for i in 0..VFP_SLOTS {
            if let Some(slot) = &mut self.vfp_cache.slots[i] {
                if slot.reg == reg {
                    if mark_dirty {
                        slot.dirty = true;
                    }
                    let tick = self.vfp_cache.next_tick();
                    self.vfp_cache.slots[i].as_mut().unwrap().last_use = tick;
                    return VFP_BASE_XMM + i as u8;
                }
            }
        }
        // 3. Free or LRU unlocked slot.
        let blocked = pinned_xmm_mask | self.locked_vfp_mask;
        let mut victim: Option<usize> = None;
        for i in 0..VFP_SLOTS {
            let xmm = VFP_BASE_XMM + i as u8;
            if (blocked & (1u16 << xmm)) != 0 {
                continue;
            }
            if self.vfp_cache.slots[i].is_none() {
                victim = Some(i);
                break;
            }
            victim = match victim {
                None => Some(i),
                Some(best) => {
                    if self.vfp_cache.slots[i].unwrap().last_use
                        < self.vfp_cache.slots[best].unwrap().last_use
                    {
                        Some(i)
                    } else {
                        Some(best)
                    }
                }
            };
        }
        let idx = victim.expect("VfpCache victim slot exhausted");
        let xmm = VFP_BASE_XMM + idx as u8;
        if let Some(old) = self.vfp_cache.slots[idx] {
            if old.dirty {
                if !ptr_loaded {
                    self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                    ptr_loaded = true;
                }
                if old.reg.is_double() {
                    self.buf.movsd_store(ptr_reg, old.reg.byte_offset(), xmm);
                } else {
                    self.buf.movss_store(ptr_reg, old.reg.byte_offset(), xmm);
                }
            }
        }
        if load_if_miss {
            if !ptr_loaded {
                self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
            }
            if reg.is_double() {
                self.buf.movsd_load(xmm, ptr_reg, reg.byte_offset());
            } else {
                self.buf.movss_load(xmm, ptr_reg, reg.byte_offset());
            }
        }
        let tick = self.vfp_cache.next_tick();
        self.vfp_cache.slots[idx] = Some(VfpSlot { reg, dirty: mark_dirty, last_use: tick });
        self.vfp_cache.occupied_mask |= 1u16 << idx;
        xmm
    }

    #[inline]
    fn vfp_try_read_cached(&mut self, reg: VfpReg) -> Option<u8> {
        for i in 0..VFP_SLOTS {
            if let Some(slot) = self.vfp_cache.slots[i] {
                if slot.reg == reg {
                    let tick = self.vfp_cache.next_tick();
                    self.vfp_cache.slots[i].as_mut().unwrap().last_use = tick;
                    return Some(VFP_BASE_XMM + i as u8);
                }
            }
        }
        None
    }

    #[inline]
    fn vfp_has_dirty_alias(&self, reg: VfpReg) -> bool {
        for i in 0..VFP_SLOTS {
            if let Some(slot) = self.vfp_cache.slots[i] {
                if slot.dirty && slot.reg != reg && slot.reg.aliases(reg) {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn vfp_is_locked(&self, reg: VfpReg) -> bool {
        for i in 0..VFP_SLOTS {
            let xmm = VFP_BASE_XMM + i as u8;
            if (self.locked_vfp_mask & (1u16 << xmm)) != 0 {
                if let Some(slot) = self.vfp_cache.slots[i] {
                    if slot.reg == reg {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn vfp_read(&mut self, reg: VfpReg, pinned_xmm_mask: u16) -> u8 {
        match self.vfp_ptr_reg {
            Some(vp) => self.vfp_alloc_slot(reg, true, false, pinned_xmm_mask, vp, true),
            None => self.vfp_alloc_slot(reg, true, false, pinned_xmm_mask, RAX, false),
        }
    }

    #[inline]
    fn vfp_write(&mut self, reg: VfpReg, pinned_xmm_mask: u16) -> u8 {
        match self.vfp_ptr_reg {
            Some(vp) => self.vfp_alloc_slot(reg, false, true, pinned_xmm_mask, vp, true),
            None => self.vfp_alloc_slot(reg, false, true, pinned_xmm_mask, RAX, false),
        }
    }

    #[inline]
    fn vfp_read_write(&mut self, reg: VfpReg, pinned_xmm_mask: u16) -> u8 {
        match self.vfp_ptr_reg {
            Some(vp) => self.vfp_alloc_slot(reg, true, true, pinned_xmm_mask, vp, true),
            None => self.vfp_alloc_slot(reg, true, true, pinned_xmm_mask, RAX, false),
        }
    }

    /// Allocates a temporary host GPR not in `avoid_mask | live_temp_mask | locked_gpr_mask`,
    /// evicting an unlocked `HotRegCache` slot if needed. Never allocates `RBX/RSP/RBP/R12..R15`
    /// unless present in `reg_cfg.dynamic_pool` (i.e. `generic32`).
    fn alloc_temp_gpr(&mut self, avoid_mask: u32) -> Option<u8> {
        let blocked = avoid_mask | self.live_temp_mask | self.locked_gpr_mask;
        // Prefer RAX (never in dynamic_pool).
        if (blocked & (1u32 << RAX)) == 0 {
            self.live_temp_mask |= 1u32 << RAX;
            return Some(RAX);
        }
        // Prefer free dynamic_pool register.
        for &h in self.reg_cfg.dynamic_pool {
            if h >= 32 || (blocked & (1u32 << h)) != 0 {
                continue;
            }
            if self.gpr_cache.slot_count() == 0 || !self.is_host_in_gpr_cache(h) {
                self.live_temp_mask |= 1u32 << h;
                return Some(h);
            }
        }
        // Evict an unlocked slot from dynamic_pool.
        for &h in self.reg_cfg.dynamic_pool {
            if h >= 32 || (blocked & (1u32 << h)) != 0 {
                continue;
            }
            self.evict_gpr_host(h);
            self.live_temp_mask |= 1u32 << h;
            return Some(h);
        }
        // Fallback scratch pool if dynamic_pool excludes a free scratch reg.
        for h in [R10, R11, RDX, RCX] {
            if (blocked & (1u32 << h)) == 0 {
                self.evict_gpr_host(h);
                self.live_temp_mask |= 1u32 << h;
                return Some(h);
            }
        }
        None
    }

    /// Like [`Self::alloc_temp_gpr`], except when all unlocked registers are occupied by live
    /// `Temp` VRegs, spills one unlocked `Temp` not in `avoid_mask` to a dedicated spill slot
    /// and returns the freed host register. Never clobbers `locked_gpr_mask`, `avoid_mask`,
    /// or dirty `HotRegCache` slots.
    fn alloc_temp_or_spill(&mut self, avoid_mask: u32, cg: &mut CodegenScratch) -> u8 {
        if let Some(r) = self.alloc_temp_gpr(avoid_mask) {
            return r;
        }
        let hard_blocked = avoid_mask | self.locked_gpr_mask;
        let pick_from = |h: u8| (hard_blocked & (1u32 << h)) == 0 && (self.live_temp_mask & (1u32 << h)) != 0;
        let victim = [RAX, R10, R11, RDX, RCX]
            .into_iter()
            .find(|&h| pick_from(h))
            .or_else(|| self.reg_cfg.dynamic_pool.iter().copied().find(|&h| h < 32 && pick_from(h)))
            .expect("no unlocked scratch GPR available (avoid_mask | locked_gpr_mask exhausted pool)");
        let vi = cg.temp_vreg[victim as usize];
        if vi != u32::MAX {
            let slot = self.alloc_spill_slot(cg);
            self.store_spill_r64(slot, victim);
            cg.vloc[vi as usize] = VLoc::Spill { slot, width: IrWidth::W64 };
            cg.temp_vreg[victim as usize] = u32::MAX;
        }
        self.live_temp_mask |= 1u32 << victim;
        victim
    }

    #[inline]
    fn is_host_in_gpr_cache(&self, host: u8) -> bool {
        let mut mask = self.gpr_cache.resident_mask();
        while mask != 0 {
            let g = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            let gr = GuestReg(g);
            if self.gpr_cache.pinned_host(gr).is_none() && self.gpr_cache.lookup(gr) == Some(host) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn free_temp_gpr(&mut self, reg: u8) {
        self.live_temp_mask &= !(1u32 << reg);
    }

    /// Spills or relocates any live `Temp` `VReg`s sitting in `clobber_mask` in O(popcount(mask)).
    fn vacate_temps(&mut self, clobber_mask: u32, cg: &mut CodegenScratch) {
        let mut hits = self.live_temp_mask & clobber_mask;
        if hits == 0 {
            return;
        }
        while hits != 0 {
            let h = hits.trailing_zeros() as u8;
            hits &= hits - 1;
            let vi = cg.temp_vreg[h as usize];
            if vi == u32::MAX {
                self.live_temp_mask &= !(1u32 << h);
                continue;
            }
            let vi_usize = vi as usize;
            let dead = cg.vloc_gen[vi_usize] != self.block_gen
                || cg.last_use_gen[vi_usize] != self.block_gen
                || cg.last_use[vi_usize] < self.cur_op_rel
                || !matches!(cg.vloc[vi_usize], VLoc::Temp(r) if r == h);
            if dead {
                cg.temp_vreg[h as usize] = u32::MAX;
                self.free_temp_gpr(h);
                if cg.vloc_gen[vi_usize] == self.block_gen
                    && matches!(cg.vloc[vi_usize], VLoc::Temp(r) if r == h)
                {
                    cg.vloc[vi_usize] = VLoc::Unassigned;
                }
                continue;
            }
            if let Some(new_r) = self.alloc_temp_gpr(clobber_mask) {
                self.buf.mov_r64_r64(new_r, h);
                cg.temp_vreg[new_r as usize] = vi;
                cg.temp_vreg[h as usize] = u32::MAX;
                self.free_temp_gpr(h);
                cg.vloc[vi_usize] = VLoc::Temp(new_r);
            } else {
                let slot = self.alloc_spill_slot(cg);
                self.store_spill_r64(slot, h);
                cg.temp_vreg[h as usize] = u32::MAX;
                self.free_temp_gpr(h);
                cg.vloc[vi_usize] = VLoc::Spill { slot, width: IrWidth::W64 };
            }
        }
    }

    /// Releases any `Temp` / `Spill` / `FpSpill` `VReg`s whose last use was strictly before `cur_op_rel`
    /// using the intrusive per-op release list in O(dead VRegs).
    fn reclaim_dead_temps(&mut self, cg: &mut CodegenScratch) {
        let limit = (self.cur_op_rel as usize).min(cg.release_head.len().saturating_sub(1));
        while (cg.reclaimed_up_to as usize) <= limit {
            let slot_idx = cg.reclaimed_up_to as usize;
            cg.reclaimed_up_to += 1;
            let mut node = cg.release_head[slot_idx];
            cg.release_head[slot_idx] = u32::MAX;
            while node != u32::MAX {
                let (vi, next) = cg.release_nodes[node as usize];
                node = next;
                let vi_usize = vi as usize;
                if cg.vloc_gen[vi_usize] != self.block_gen {
                    continue;
                }
                match cg.vloc[vi_usize] {
                    VLoc::Temp(h) => {
                        if cg.temp_vreg[h as usize] == vi {
                            cg.temp_vreg[h as usize] = u32::MAX;
                            self.free_temp_gpr(h);
                        }
                        cg.vloc[vi_usize] = VLoc::Unassigned;
                    }
                    VLoc::Spill { slot, .. } | VLoc::FpSpill { slot, .. } => {
                        let cap = if !self.allow_ext_gprs && !self.force_rsp_spill && self.frame_bytes == 0 {
                            8
                        } else {
                            self.spill_slots_reserved
                        };
                        if (slot as u32) < cap {
                            cg.free_spill_slots.push(slot);
                        }
                        cg.vloc[vi_usize] = VLoc::Unassigned;
                    }
                    _ => {}
                }
            }
        }
    }

    /// Materializes `src` into a readable host GPR (preferring zero-copy if already in a reg),
    /// returning `(host_reg, is_owned_temp_to_free)`.
    fn read_vreg(
        &mut self,
        v: VReg,
        width: IrWidth,
        avoid_mask: u32,
        cg: &mut CodegenScratch,
    ) -> (u8, bool) {
        match cg.get_vloc(v, self.block_gen) {
            VLoc::Temp(h) => {
                if (avoid_mask & (1u32 << h)) == 0 {
                    (h, false)
                } else {
                    let dst = self.alloc_temp_or_spill(avoid_mask | (1u32 << h), cg);
                    if width == IrWidth::W64 {
                        self.buf.mov_r64_r64(dst, h);
                    } else {
                        self.buf.mov_r32_r32(dst, h);
                    }
                    (dst, true)
                }
            }
            VLoc::Const { val, .. } => {
                let dst = self.alloc_temp_or_spill(avoid_mask, cg);
                if width == IrWidth::W64 {
                    self.buf.mov_r64_imm64(dst, val);
                } else {
                    self.buf.mov_r32_imm32(dst, val as u32);
                }
                (dst, true)
            }
            VLoc::GuestAlias { reg } => {
                if let Some(h) = self.gpr_cache.lookup(reg) {
                    if (avoid_mask & (1u32 << h)) == 0 {
                        return (h, false);
                    }
                    let dst = self.alloc_temp_or_spill(avoid_mask | (1u32 << h), cg);
                    if width == IrWidth::W64 {
                        self.buf.mov_r64_r64(dst, h);
                    } else {
                        self.buf.mov_r32_r32(dst, h);
                    }
                    return (dst, true);
                }
                if self.has_usable_pool_reg(avoid_mask) {
                    let blocked = avoid_mask | self.live_temp_mask;
                    match self.gpr_cache.access_read(reg, blocked) {
                        CacheAction::Hit { host } => (host, false),
                        CacheAction::Load { host, guest: g, spill } => {
                            if let Some((sg, sh)) = spill {
                                self.store_guest_to_backing(sg, sh);
                            }
                            self.load_guest_from_backing(host, g);
                            (host, false)
                        }
                    }
                } else {
                    let dst = self.alloc_temp_or_spill(avoid_mask, cg);
                    self.load_guest_from_backing(dst, reg);
                    (dst, true)
                }
            }
            VLoc::Spill { slot, .. } => {
                let dst = self.alloc_temp_or_spill(avoid_mask, cg);
                if width == IrWidth::W64 {
                    self.load_spill_r64(dst, slot);
                } else {
                    self.load_spill_r32(dst, slot);
                }
                (dst, true)
            }
            other => panic!("read_vreg on non-integer VLoc {other:?} for {v:?}"),
        }
    }

    /// Loads `v` into a freshly allocated owned GPR register (safe to mutate in place).
    /// When `allow_reuse` is true and `v` is a dying `Temp` not in `avoid_mask`, takes ownership
    /// directly without emitting a `mov`.
    fn load_vreg_owned_opt(
        &mut self,
        v: VReg,
        width: IrWidth,
        avoid_mask: u32,
        allow_reuse: bool,
        cg: &mut CodegenScratch,
    ) -> (u8, bool) {
        let loc = cg.get_vloc(v, self.block_gen);
        if allow_reuse {
            if let VLoc::Temp(h) = loc {
                if (avoid_mask & (1u32 << h)) == 0
                    && (self.locked_gpr_mask & (1u32 << h)) == 0
                    && cg.get_last_use(v, self.block_gen) <= self.cur_op_rel
                {
                    if cg.temp_vreg[h as usize] == v.0 {
                        cg.temp_vreg[h as usize] = u32::MAX;
                    }
                    cg.set_vloc(v, VLoc::Unassigned, self.block_gen);
                    self.live_temp_mask |= 1u32 << h;
                    return (h, true);
                }
            }
        }
        let orig_host = match loc {
            VLoc::Temp(h) => Some(h),
            VLoc::GuestAlias { reg } => self.gpr_cache.lookup(reg),
            _ => None,
        };
        let extra_avoid = orig_host.map_or(0, |h| 1u32 << h);
        let dst = self
            .alloc_temp_gpr(avoid_mask | extra_avoid)
            .unwrap_or_else(|| self.alloc_temp_or_spill(avoid_mask, cg));
        if orig_host == Some(dst) {
            // Spilling Temp(dst) or evicting GuestAlias from dst stores to memory without
            // modifying `dst`, so `dst` already holds `v`'s exact value.
            return (dst, false);
        }
        match cg.get_vloc(v, self.block_gen) {
            VLoc::Temp(h) => {
                if dst != h {
                    if width == IrWidth::W64 {
                        self.buf.mov_r64_r64(dst, h);
                    } else {
                        self.buf.mov_r32_r32(dst, h);
                    }
                }
            }
            VLoc::Const { val, .. } => {
                if width == IrWidth::W64 {
                    self.buf.mov_r64_imm64(dst, val);
                } else {
                    self.buf.mov_r32_imm32(dst, val as u32);
                }
            }
            VLoc::GuestAlias { reg } => {
                if let Some(h) = self.gpr_cache.lookup(reg) {
                    if width == IrWidth::W64 {
                        self.buf.mov_r64_r64(dst, h);
                    } else {
                        self.buf.mov_r32_r32(dst, h);
                    }
                } else {
                    self.load_guest_from_backing(dst, reg);
                }
            }
            VLoc::Spill { slot, .. } => {
                if width == IrWidth::W64 {
                    self.load_spill_r64(dst, slot);
                } else {
                    self.load_spill_r32(dst, slot);
                }
            }
            other => panic!("load_vreg_owned on non-integer VLoc {other:?} for {v:?}"),
        }
        (dst, false)
    }

    #[inline]
    fn load_vreg_owned(
        &mut self,
        v: VReg,
        width: IrWidth,
        avoid_mask: u32,
        cg: &mut CodegenScratch,
    ) -> u8 {
        self.load_vreg_owned_opt(v, width, avoid_mask, true, cg).0
    }

    /// Loads `v` directly into fixed host register `dst`.
    fn load_vreg_into(&mut self, dst: u8, v: VReg, width: IrWidth, cg: &CodegenScratch) {
        match cg.get_vloc(v, self.block_gen) {
            VLoc::Temp(h) => {
                if dst != h {
                    if width == IrWidth::W64 {
                        self.buf.mov_r64_r64(dst, h);
                    } else {
                        self.buf.mov_r32_r32(dst, h);
                    }
                }
            }
            VLoc::Const { val, .. } => {
                if width == IrWidth::W64 {
                    self.buf.mov_r64_imm64(dst, val);
                } else {
                    self.buf.mov_r32_imm32(dst, val as u32);
                }
            }
            VLoc::GuestAlias { reg } => {
                if let Some(h) = self.gpr_cache.lookup(reg) {
                    if dst != h {
                        self.buf.mov_r32_r32(dst, h);
                    }
                } else {
                    self.load_guest_from_backing(dst, reg);
                }
            }
            VLoc::Spill { slot, .. } => {
                if width == IrWidth::W64 {
                    self.load_spill_r64(dst, slot);
                } else {
                    self.load_spill_r32(dst, slot);
                }
            }
            other => panic!("load_vreg_into on non-integer VLoc {other:?} for {v:?}"),
        }
    }

    /// Records the result of `dst` currently residing in `reg` (which must be in `live_temp_mask`).
    /// If `dst` is `VReg::NONE` or dead, releases `reg`.
    fn bind_def_temp(&mut self, dst: VReg, reg: u8, width: IrWidth, cg: &mut CodegenScratch) {
        if dst.is_none() || cg.get_last_use(dst, self.block_gen) < self.cur_op_rel {
            if cg.temp_vreg[reg as usize] == dst.0 {
                cg.temp_vreg[reg as usize] = u32::MAX;
            }
            self.free_temp_gpr(reg);
            cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
        } else {
            self.live_temp_mask |= 1u32 << reg;
            cg.temp_vreg[reg as usize] = dst.0;
            let _ = width;
            cg.set_vloc(dst, VLoc::Temp(reg), self.block_gen);
            cg.schedule_release(dst, self.block_gen);
        }
    }

    /// Snapshots any still-live `VLoc::GuestAlias { reg }` before `reg` is overwritten,
    /// using the `u64` guest-alias bitmask and intrusive list in O(aliases of `reg`).
    fn snapshot_guest_aliases(&mut self, reg: GuestReg, cg: &mut CodegenScratch) {
        if !reg.is_valid() || (cg.guest_alias_mask & reg.bit()) == 0 {
            return;
        }
        let gi = reg.index();
        let mut node = cg.guest_alias_head[gi];
        cg.guest_alias_head[gi] = u32::MAX;
        cg.guest_alias_mask &= !reg.bit();
        while node != u32::MAX {
            let (vi, next) = cg.alias_nodes[node as usize];
            node = next;
            let vi_usize = vi as usize;
            if cg.vloc_gen[vi_usize] != self.block_gen {
                continue;
            }
            if cg.last_use_gen[vi_usize] != self.block_gen || cg.last_use[vi_usize] <= self.cur_op_rel {
                continue;
            }
            if matches!(cg.vloc[vi_usize], VLoc::GuestAlias { reg: r } if r == reg) {
                if let Some(tmp) = self.alloc_temp_gpr(0) {
                    if let Some(h) = self.gpr_cache.lookup(reg) {
                        self.buf.mov_r32_r32(tmp, h);
                    } else {
                        self.load_guest_from_backing(tmp, reg);
                    }
                    cg.vloc[vi_usize] = VLoc::Temp(tmp);
                    cg.temp_vreg[tmp as usize] = vi;
                    cg.schedule_release(VReg(vi), self.block_gen);
                } else if let Some(h) = self.gpr_cache.lookup(reg) {
                    let slot = self.alloc_spill_slot(cg);
                    self.store_spill_r32(slot, h);
                    cg.vloc[vi_usize] = VLoc::Spill { slot, width: IrWidth::W32 };
                    cg.schedule_release(VReg(vi), self.block_gen);
                } else {
                    let tmp = self.alloc_temp_or_spill(0, cg);
                    self.load_guest_from_backing(tmp, reg);
                    cg.vloc[vi_usize] = VLoc::Temp(tmp);
                    cg.temp_vreg[tmp as usize] = vi;
                    cg.schedule_release(VReg(vi), self.block_gen);
                }
            }
        }
    }

    /// Snapshots any still-live `VLoc::FpAlias` overlapping `(reg, double)` before overwriting it,
    /// using the `u32` FP-alias bitmask and intrusive list in O(aliases overlapping `reg`).
    fn snapshot_fp_aliases(&mut self, reg: u8, double: bool, cg: &mut CodegenScratch) {
        let target = VfpReg::from_parts(reg, double);
        let t_mask = target.alias_mask();
        if (cg.fp_alias_mask & t_mask) == 0 {
            return;
        }
        if self.vfp_ptr_reg.is_none() {
            self.vacate_temps(1 << RAX, cg);
        }
        let mut heads = [u32::MAX; 3];
        let mut n_heads = 0usize;
        if double {
            let d = (reg & 63) as usize;
            heads[n_heads] = cg.fp_d_alias_head[d];
            cg.fp_d_alias_head[d] = u32::MAX;
            n_heads += 1;
            if d < 16 {
                heads[n_heads] = cg.fp_s_alias_head[d * 2];
                cg.fp_s_alias_head[d * 2] = u32::MAX;
                n_heads += 1;
                heads[n_heads] = cg.fp_s_alias_head[d * 2 + 1];
                cg.fp_s_alias_head[d * 2 + 1] = u32::MAX;
                n_heads += 1;
            }
            cg.fp_alias_mask &= !t_mask;
        } else {
            let s = (reg & 31) as usize;
            let d = s >> 1;
            let sib = s ^ 1;
            heads[n_heads] = cg.fp_s_alias_head[s];
            cg.fp_s_alias_head[s] = u32::MAX;
            n_heads += 1;
            heads[n_heads] = cg.fp_d_alias_head[d];
            cg.fp_d_alias_head[d] = u32::MAX;
            n_heads += 1;
            cg.fp_alias_mask &= !(1u128 << s);
            if cg.fp_s_alias_head[sib] == u32::MAX {
                cg.fp_alias_mask &= !(1u128 << sib);
            }
        }
        for &head in &heads[..n_heads] {
            let mut node = head;
            while node != u32::MAX {
                let (vi, next) = cg.alias_nodes[node as usize];
                node = next;
                let vi_usize = vi as usize;
                if cg.vloc_gen[vi_usize] != self.block_gen {
                    continue;
                }
                if cg.last_use_gen[vi_usize] != self.block_gen || cg.last_use[vi_usize] <= self.cur_op_rel {
                    continue;
                }
                if let VLoc::FpAlias { reg: r, double: d } = cg.vloc[vi_usize] {
                    let vr = VfpReg::from_parts(r, d);
                    if vr.aliases(target) {
                        let x_src = self.vfp_read(vr, 0);
                        let slot = self.alloc_spill_slot(cg);
                        self.store_spill_fp(slot, x_src, d);
                        cg.vloc[vi_usize] = VLoc::FpSpill { slot, double: d };
                        cg.schedule_release(VReg(vi), self.block_gen);
                    }
                }
            }
        }
    }

    #[inline]
    fn vfp_has_unlocked_slot(&self, avoid_mask: u16) -> bool {
        let blocked = avoid_mask | self.locked_vfp_mask;
        for i in 0..VFP_SLOTS {
            if (blocked & (1u16 << (VFP_BASE_XMM + i as u8))) == 0 {
                return true;
            }
        }
        false
    }

    fn read_fp_xmm(
        &mut self,
        v: VReg,
        double: bool,
        scratch_xmm: u8,
        avoid_mask: u16,
        cg: &mut CodegenScratch,
    ) -> u8 {
        match cg.get_vloc(v, self.block_gen) {
            VLoc::FpAlias { reg, double: d } => {
                if self.vfp_ptr_reg.is_none() {
                    self.vacate_temps(1 << RAX, cg);
                }
                let vr = VfpReg::from_parts(reg, d);
                if let Some(x) = self.vfp_try_read_cached(vr) {
                    return x;
                }
                if !self.vfp_has_unlocked_slot(avoid_mask) && !self.vfp_has_dirty_alias(vr) {
                    let ptr_reg = match self.vfp_ptr_reg {
                        Some(vp) => vp,
                        None => {
                            self.buf.ldr_r64_mem(RAX, RBX, self.abi.ctx_vfp as i32);
                            RAX
                        }
                    };
                    if d {
                        self.buf.movsd_load(scratch_xmm, ptr_reg, vr.byte_offset());
                    } else {
                        self.buf.movss_load(scratch_xmm, ptr_reg, vr.byte_offset());
                    }
                    return scratch_xmm;
                }
                self.vfp_read(vr, avoid_mask)
            }
            VLoc::FpTemp { xmm, .. } => {
                if (avoid_mask & (1u16 << xmm)) != 0 {
                    if double {
                        self.buf.movsd_xmm_xmm(scratch_xmm, xmm);
                    } else {
                        self.buf.movss_xmm_xmm(scratch_xmm, xmm);
                    }
                    scratch_xmm
                } else {
                    xmm
                }
            }
            VLoc::FpSpill { slot, double: d } => {
                self.load_spill_fp(scratch_xmm, slot, d);
                scratch_xmm
            }
            other => panic!("read_fp_xmm on non-FP VLoc {other:?} for {v:?}"),
        }
    }

    /// Folds `FpUnary::Mov` and `FpBin::{Add, Sub, Mul, Div}` directly into an immediately
    /// following `WriteGuestFp { reg, src: dst, double }` (optionally via `FpCvt(RoundF32)`)
    /// to eliminate `movaps` bounces through `XMM0` and stream uncached operands straight from `vfp_ptr`.
    fn try_emit_fp_op_in_place(
        &mut self,
        idx: usize,
        end: usize,
        cg: &mut CodegenScratch,
    ) -> Option<usize> {
        if idx + 1 >= end {
            return None;
        }
        let (write_off, round_f32, cvt_dst, cvt_src, wreg, wsrc, wd) = match self.ir.ops[idx + 1] {
            IrOp::WriteGuestFp { reg, src, double } => (1usize, false, VReg::NONE, VReg::NONE, reg, src, double),
            IrOp::FpCvt { dst: cdst, src: csrc, kind: FpCvtKind::RoundF32 }
                if idx + 2 < end =>
            {
                let IrOp::WriteGuestFp { reg, src, double: true } = self.ir.ops[idx + 2] else {
                    return None;
                };
                if src != cdst {
                    return None;
                }
                (2usize, true, cdst, csrc, reg, src, true)
            }
            _ => return None,
        };
        let cur_rel = (idx - self.block_ops_start) as u32;
        let w_vr = VfpReg::from_parts(wreg, wd);

        match self.ir.ops[idx] {
            IrOp::FpUnary { dst, op: FpUnaryOp::Mov, src, double }
                if !round_f32
                    && wsrc == dst
                    && wd == double
                    && cg.get_last_use(dst, self.block_gen) <= cur_rel + 1 =>
            {
                if self.vfp_ptr_reg.is_none() {
                    self.vacate_temps(1 << RAX, cg);
                }
                self.cur_op_rel = cur_rel + 1;
                self.snapshot_fp_aliases(wreg, wd, cg);
                self.cur_op_rel = cur_rel;
                let x_src = self.read_fp_xmm(src, double, XMM0, 0, cg);
                let x_dst = self.vfp_write(w_vr, 1u16 << x_src);
                if x_dst != x_src {
                    self.buf.movaps_xmm_xmm(x_dst, x_src);
                }
                cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                Some(idx + 2)
            }
            IrOp::FpBin {
                dst,
                op: fop @ (FpBinOp::Add | FpBinOp::Sub | FpBinOp::Mul | FpBinOp::Div),
                lhs,
                rhs,
                double,
            } if wd == double
                && if round_f32 {
                    double
                        && cvt_src == dst
                        && cg.get_last_use(dst, self.block_gen) <= cur_rel + 1
                        && cg.get_last_use(cvt_dst, self.block_gen) <= cur_rel + 2
                } else {
                    wsrc == dst && cg.get_last_use(dst, self.block_gen) <= cur_rel + 1
                } =>
            {
                let lhs_fp = match cg.get_vloc(lhs, self.block_gen) {
                    VLoc::FpAlias { reg, double: d } => Some(VfpReg::from_parts(reg, d)),
                    _ => None,
                };
                let rhs_fp = match cg.get_vloc(rhs, self.block_gen) {
                    VLoc::FpAlias { reg, double: d } => Some(VfpReg::from_parts(reg, d)),
                    _ => None,
                };
                let in_place_swap = if lhs_fp == Some(w_vr) {
                    Some((rhs, rhs_fp))
                } else if matches!(fop, FpBinOp::Add | FpBinOp::Mul) && rhs_fp == Some(w_vr) {
                    Some((lhs, lhs_fp))
                } else {
                    None
                };

                if let Some((other, other_fp)) = in_place_swap {
                    if self.vfp_ptr_reg.is_none() {
                        self.vacate_temps(1 << RAX, cg);
                    }
                    self.cur_op_rel = cur_rel + write_off as u32;
                    self.snapshot_fp_aliases(wreg, wd, cg);
                    self.cur_op_rel = cur_rel;
                    let (ptr_reg, ptr_loaded) = match self.vfp_ptr_reg {
                        Some(vp) => (vp, true),
                        None => (RAX, false),
                    };
                    let x_dst = self.vfp_read_write(w_vr, 0);
                    if let Some(ovr) = other_fp {
                        if let Some(x_o) = self.vfp_try_read_cached(ovr) {
                            match (fop, double) {
                                (FpBinOp::Add, false) => self.buf.addss(x_dst, x_o),
                                (FpBinOp::Add, true) => self.buf.addsd(x_dst, x_o),
                                (FpBinOp::Sub, false) => self.buf.subss(x_dst, x_o),
                                (FpBinOp::Sub, true) => self.buf.subsd(x_dst, x_o),
                                (FpBinOp::Mul, false) => self.buf.mulss(x_dst, x_o),
                                (FpBinOp::Mul, true) => self.buf.mulsd(x_dst, x_o),
                                (FpBinOp::Div, false) => self.buf.divss(x_dst, x_o),
                                (FpBinOp::Div, true) => self.buf.divsd(x_dst, x_o),
                                _ => unreachable!(),
                            }
                        } else if !self.vfp_has_dirty_alias(ovr) {
                            if !ptr_loaded {
                                self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                            }
                            match (fop, double) {
                                (FpBinOp::Add, false) => self.buf.addss_mem(x_dst, ptr_reg, ovr.byte_offset()),
                                (FpBinOp::Add, true) => self.buf.addsd_mem(x_dst, ptr_reg, ovr.byte_offset()),
                                (FpBinOp::Sub, false) => self.buf.subss_mem(x_dst, ptr_reg, ovr.byte_offset()),
                                (FpBinOp::Sub, true) => self.buf.subsd_mem(x_dst, ptr_reg, ovr.byte_offset()),
                                (FpBinOp::Mul, false) => self.buf.mulss_mem(x_dst, ptr_reg, ovr.byte_offset()),
                                (FpBinOp::Mul, true) => self.buf.mulsd_mem(x_dst, ptr_reg, ovr.byte_offset()),
                                (FpBinOp::Div, false) => self.buf.divss_mem(x_dst, ptr_reg, ovr.byte_offset()),
                                (FpBinOp::Div, true) => self.buf.divsd_mem(x_dst, ptr_reg, ovr.byte_offset()),
                                _ => unreachable!(),
                            }
                        } else {
                            let x_o = self.read_fp_xmm(other, double, XMM0, 1u16 << x_dst, cg);
                            match (fop, double) {
                                (FpBinOp::Add, false) => self.buf.addss(x_dst, x_o),
                                (FpBinOp::Add, true) => self.buf.addsd(x_dst, x_o),
                                (FpBinOp::Sub, false) => self.buf.subss(x_dst, x_o),
                                (FpBinOp::Sub, true) => self.buf.subsd(x_dst, x_o),
                                (FpBinOp::Mul, false) => self.buf.mulss(x_dst, x_o),
                                (FpBinOp::Mul, true) => self.buf.mulsd(x_dst, x_o),
                                (FpBinOp::Div, false) => self.buf.divss(x_dst, x_o),
                                (FpBinOp::Div, true) => self.buf.divsd(x_dst, x_o),
                                _ => unreachable!(),
                            }
                        }
                    } else {
                        let x_o = self.read_fp_xmm(other, double, XMM0, 1u16 << x_dst, cg);
                        match (fop, double) {
                            (FpBinOp::Add, false) => self.buf.addss(x_dst, x_o),
                            (FpBinOp::Add, true) => self.buf.addsd(x_dst, x_o),
                            (FpBinOp::Sub, false) => self.buf.subss(x_dst, x_o),
                            (FpBinOp::Sub, true) => self.buf.subsd(x_dst, x_o),
                            (FpBinOp::Mul, false) => self.buf.mulss(x_dst, x_o),
                            (FpBinOp::Mul, true) => self.buf.mulsd(x_dst, x_o),
                            (FpBinOp::Div, false) => self.buf.divss(x_dst, x_o),
                            (FpBinOp::Div, true) => self.buf.divsd(x_dst, x_o),
                            _ => unreachable!(),
                        }
                    }
                    if round_f32 {
                        self.buf.cvtsd2ss(x_dst, x_dst);
                        self.buf.cvtss2sd(x_dst, x_dst);
                        cg.set_vloc(cvt_dst, VLoc::Unassigned, self.block_gen);
                    }
                    cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                    return Some(idx + write_off + 1);
                }

                // Non-in-place: stream `lhs` straight into `x_dst` if neither operand aliases `w_vr`.
                if lhs_fp.is_some_and(|r| r.aliases(w_vr)) || rhs_fp.is_some_and(|r| r.aliases(w_vr))
                {
                    return None;
                }
                let lhs_pin = match cg.get_vloc(lhs, self.block_gen) {
                    VLoc::FpAlias { reg, double: d } => self
                        .vfp_try_read_cached(VfpReg::from_parts(reg, d))
                        .map_or(0, |x| 1u16 << x),
                    VLoc::FpTemp { xmm, .. } => 1u16 << xmm,
                    _ => 0,
                };
                let rhs_pin = match cg.get_vloc(rhs, self.block_gen) {
                    VLoc::FpAlias { reg, double: d } => self
                        .vfp_try_read_cached(VfpReg::from_parts(reg, d))
                        .map_or(0, |x| 1u16 << x),
                    VLoc::FpTemp { xmm, .. } => 1u16 << xmm,
                    _ => 0,
                };
                if self.vfp_try_read_cached(w_vr).is_none()
                    && !self.vfp_has_unlocked_slot(lhs_pin | rhs_pin)
                {
                    return None;
                }
                if self.vfp_ptr_reg.is_none() {
                    self.vacate_temps(1 << RAX, cg);
                }
                self.cur_op_rel = cur_rel + write_off as u32;
                self.snapshot_fp_aliases(wreg, wd, cg);
                self.cur_op_rel = cur_rel;
                let (ptr_reg, mut ptr_loaded) = match self.vfp_ptr_reg {
                    Some(vp) => (vp, true),
                    None => (RAX, false),
                };
                let x_dst = self.vfp_write(w_vr, lhs_pin | rhs_pin);
                match cg.get_vloc(lhs, self.block_gen) {
                    VLoc::FpAlias { reg, double: d } => {
                        let lvr = VfpReg::from_parts(reg, d);
                        if let Some(x_l) = self.vfp_try_read_cached(lvr) {
                            if x_dst != x_l {
                                self.buf.movaps_xmm_xmm(x_dst, x_l);
                            }
                        } else if !self.vfp_has_dirty_alias(lvr) {
                            if !ptr_loaded {
                                self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                                ptr_loaded = true;
                            }
                            if d {
                                self.buf.movsd_load(x_dst, ptr_reg, lvr.byte_offset());
                            } else {
                                self.buf.movss_load(x_dst, ptr_reg, lvr.byte_offset());
                            }
                        } else {
                            let x_l = self.read_fp_xmm(lhs, double, x_dst, rhs_pin | (1u16 << x_dst), cg);
                            if x_dst != x_l {
                                self.buf.movaps_xmm_xmm(x_dst, x_l);
                            }
                        }
                    }
                    _ => {
                        let x_l = self.read_fp_xmm(lhs, double, x_dst, rhs_pin | (1u16 << x_dst), cg);
                        if x_dst != x_l {
                            self.buf.movaps_xmm_xmm(x_dst, x_l);
                        }
                    }
                }
                let x_r_opt = match cg.get_vloc(rhs, self.block_gen) {
                    VLoc::FpAlias { reg, double: d } => {
                        let rvr = VfpReg::from_parts(reg, d);
                        if let Some(x_r) = self.vfp_try_read_cached(rvr) {
                            Some(x_r)
                        } else if !self.vfp_has_dirty_alias(rvr) {
                            if !ptr_loaded {
                                self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                            }
                            match (fop, double) {
                                (FpBinOp::Add, false) => self.buf.addss_mem(x_dst, ptr_reg, rvr.byte_offset()),
                                (FpBinOp::Add, true) => self.buf.addsd_mem(x_dst, ptr_reg, rvr.byte_offset()),
                                (FpBinOp::Sub, false) => self.buf.subss_mem(x_dst, ptr_reg, rvr.byte_offset()),
                                (FpBinOp::Sub, true) => self.buf.subsd_mem(x_dst, ptr_reg, rvr.byte_offset()),
                                (FpBinOp::Mul, false) => self.buf.mulss_mem(x_dst, ptr_reg, rvr.byte_offset()),
                                (FpBinOp::Mul, true) => self.buf.mulsd_mem(x_dst, ptr_reg, rvr.byte_offset()),
                                (FpBinOp::Div, false) => self.buf.divss_mem(x_dst, ptr_reg, rvr.byte_offset()),
                                (FpBinOp::Div, true) => self.buf.divsd_mem(x_dst, ptr_reg, rvr.byte_offset()),
                                _ => unreachable!(),
                            }
                            None
                        } else {
                            Some(self.read_fp_xmm(rhs, double, XMM0, 1u16 << x_dst, cg))
                        }
                    }
                    _ => Some(self.read_fp_xmm(rhs, double, XMM0, 1u16 << x_dst, cg)),
                };
                if let Some(x_r) = x_r_opt {
                    match (fop, double) {
                        (FpBinOp::Add, false) => self.buf.addss(x_dst, x_r),
                        (FpBinOp::Add, true) => self.buf.addsd(x_dst, x_r),
                        (FpBinOp::Sub, false) => self.buf.subss(x_dst, x_r),
                        (FpBinOp::Sub, true) => self.buf.subsd(x_dst, x_r),
                        (FpBinOp::Mul, false) => self.buf.mulss(x_dst, x_r),
                        (FpBinOp::Mul, true) => self.buf.mulsd(x_dst, x_r),
                        (FpBinOp::Div, false) => self.buf.divss(x_dst, x_r),
                        (FpBinOp::Div, true) => self.buf.divsd(x_dst, x_r),
                        _ => unreachable!(),
                    }
                }
                if round_f32 {
                    self.buf.cvtsd2ss(x_dst, x_dst);
                    self.buf.cvtss2sd(x_dst, x_dst);
                    cg.set_vloc(cvt_dst, VLoc::Unassigned, self.block_gen);
                }
                cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                Some(idx + write_off + 1)
            }
            _ => None,
        }
    }

    /// Tries to fold `FpMla { Mla | Mls }` directly into the immediately following
    /// `WriteGuestFp { reg, src: dst, double }` (optionally via `FpCvt(RoundF32)`) so the
    /// accumulator updates in place (preserving strict non-FMA round-then-add and `(acc, prod)` NaN order).
    fn try_emit_fp_mla_in_place(
        &mut self,
        idx: usize,
        end: usize,
        cg: &mut CodegenScratch,
    ) -> Option<usize> {
        let IrOp::FpMla { dst, op: fop, acc, lhs, rhs, double } = self.ir.ops[idx] else {
            return None;
        };
        if !matches!(fop, FpMlaOp::Mla | FpMlaOp::Mls | FpMlaOp::Fma | FpMlaOp::Fms)
            || (matches!(fop, FpMlaOp::Fma | FpMlaOp::Fms) && !self.options.use_x64_fma3)
            || idx + 1 >= end
        {
            return None;
        }
        let (write_off, round_f32, cvt_dst, wreg) = match self.ir.ops[idx + 1] {
            IrOp::WriteGuestFp { reg, src, double: wd } if src == dst && wd == double => {
                (1usize, false, VReg::NONE, reg)
            }
            IrOp::FpCvt { dst: cdst, src: csrc, kind: FpCvtKind::RoundF32 }
                if double && csrc == dst && idx + 2 < end =>
            {
                let IrOp::WriteGuestFp { reg, src, double: true } = self.ir.ops[idx + 2] else {
                    return None;
                };
                if src != cdst {
                    return None;
                }
                (2usize, true, cdst, reg)
            }
            _ => return None,
        };
        let VLoc::FpAlias { reg: areg, double: ad } = cg.get_vloc(acc, self.block_gen) else {
            return None;
        };
        if areg != wreg || ad != double {
            return None;
        }
        let cur_rel = (idx - self.block_ops_start) as u32;
        if cg.get_last_use(dst, self.block_gen) > cur_rel + 1
            || (round_f32 && cg.get_last_use(cvt_dst, self.block_gen) > cur_rel + 2)
            || cg.get_last_use(acc, self.block_gen) > cur_rel
        {
            return None;
        }
        if self.vfp_ptr_reg.is_none() {
            self.vacate_temps(1 << RAX, cg);
        }
        // Snapshot any other live FP aliases overlapping `(wreg, double)` before overwriting it.
        self.cur_op_rel = cur_rel + write_off as u32;
        self.snapshot_fp_aliases(wreg, double, cg);
        self.cur_op_rel = cur_rel;

        // For PPC32 hardware FMA3 `Fma`/`Fms`, fuse directly into `x_a` in one instruction.
        if matches!(fop, FpMlaOp::Fma | FpMlaOp::Fms) {
            let x_l = self.read_fp_xmm(lhs, true, XMM0, 0, cg);
            let x_r = self.read_fp_xmm(rhs, true, XMM1, 1u16 << x_l, cg);
            let x_a = self.vfp_read_write(VfpReg::from_parts(wreg, true), (1u16 << x_l) | (1u16 << x_r));
            if fop == FpMlaOp::Fma {
                self.buf.vfmadd231sd(x_a, x_l, x_r);
            } else {
                self.buf.vfmsub231sd(x_a, x_l, x_r);
            }
            if round_f32 {
                self.buf.cvtsd2ss(x_a, x_a);
                self.buf.cvtss2sd(x_a, x_a);
                cg.set_vloc(cvt_dst, VLoc::Unassigned, self.block_gen);
            }
            cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
            return Some(idx + write_off + 1);
        }

        // Compute rounded `lhs * rhs` into `XMM0` first (strict non-FMA VFPv2 semantics).
        // Stream uncached `FpAlias` operands directly from `vfp_ptr` when `VfpCache` is tight.
        let (ptr_reg, mut ptr_loaded) = match self.vfp_ptr_reg {
            Some(vp) => (vp, true),
            None => (RAX, false),
        };
        let x_l_opt = match cg.get_vloc(lhs, self.block_gen) {
            VLoc::FpAlias { reg, double: d } => {
                let vr = VfpReg::from_parts(reg, d);
                if let Some(x) = self.vfp_try_read_cached(vr) {
                    Some(x)
                } else if self.vfp_has_dirty_alias(vr) {
                    Some(self.vfp_read(vr, 0))
                } else {
                    if !ptr_loaded {
                        self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                        ptr_loaded = true;
                    }
                    if d {
                        self.buf.movsd_load(XMM0, ptr_reg, vr.byte_offset());
                    } else {
                        self.buf.movss_load(XMM0, ptr_reg, vr.byte_offset());
                    }
                    None
                }
            }
            _ => Some(self.read_fp_xmm(lhs, double, XMM0, 0, cg)),
        };
        if let Some(x_l) = x_l_opt {
            if x_l != XMM0 {
                self.buf.movaps_xmm_xmm(XMM0, x_l);
            }
        }
        let x_r_opt = match cg.get_vloc(rhs, self.block_gen) {
            VLoc::FpAlias { reg, double: d } => {
                let vr = VfpReg::from_parts(reg, d);
                if let Some(x) = self.vfp_try_read_cached(vr) {
                    Some(x)
                } else if self.vfp_has_dirty_alias(vr) {
                    Some(self.vfp_read(vr, 1u16 << XMM0))
                } else {
                    if !ptr_loaded {
                        self.buf.ldr_r64_mem(ptr_reg, RBX, self.abi.ctx_vfp as i32);
                    }
                    if d {
                        self.buf.mulsd_mem(XMM0, ptr_reg, vr.byte_offset());
                    } else {
                        self.buf.mulss_mem(XMM0, ptr_reg, vr.byte_offset());
                    }
                    None
                }
            }
            _ => Some(self.read_fp_xmm(rhs, double, XMM1, 1u16 << XMM0, cg)),
        };
        if let Some(x_r) = x_r_opt {
            if double {
                self.buf.mulsd(XMM0, x_r);
            } else {
                self.buf.mulss(XMM0, x_r);
            }
        }

        let x_a = self.vfp_read_write(VfpReg::from_parts(wreg, double), 1u16 << XMM0);
        match (fop, double) {
            (FpMlaOp::Mla, false) => self.buf.addss(x_a, XMM0),
            (FpMlaOp::Mla, true) => self.buf.addsd(x_a, XMM0),
            (FpMlaOp::Mls, false) => self.buf.subss(x_a, XMM0),
            (FpMlaOp::Mls, true) => self.buf.subsd(x_a, XMM0),
            _ => unreachable!(),
        }
        if round_f32 {
            self.buf.cvtsd2ss(x_a, x_a);
            self.buf.cvtss2sd(x_a, x_a);
            cg.set_vloc(cvt_dst, VLoc::Unassigned, self.block_gen);
        }
        cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
        Some(idx + write_off + 1)
    }

    // -----------------------------------------------------------------------
    // Block Emission & Fused Branch / Page-Group Lowering
    // -----------------------------------------------------------------------

    fn emit_block(&mut self, b_idx: usize, skip_leading_stale: bool, cg: &mut CodegenScratch) {
        let start = self.block_ops_start;
        let end = self.block_ops_end;
        let mut idx = start;
        let mut skipped_stale = false;

        while idx < end {
            let op = self.ir.ops[idx];
            self.cur_op_rel = (idx - start) as u32;
            self.reclaim_dead_temps(cg);

            if matches!(op, IrOp::Nop) {
                idx += 1;
                continue;
            }
            if skip_leading_stale && !skipped_stale && matches!(op, IrOp::StaleCheck { .. }) {
                skipped_stale = true;
                idx += 1;
                continue;
            }

            // Try coalesced PageTable `page_group` emission.
            if !self.disable_page_groups && self.options.memory_mode == MemoryMode::PageTable {
                let pg = op_page_group(op);
                if pg != NO_PAGE_GROUP && !cg.is_group_done(pg) {
                    if let Some(next_idx) = self.try_emit_page_group(idx, end, pg, cg) {
                        cg.mark_group_done(pg);
                        idx = next_idx;
                        continue;
                    }
                    cg.mark_group_done(pg);
                }
            }

            // Try coalesced unmasked Fastmem W32 burst emission (with 64-bit pair coalescing).
            if self.options.memory_mode == (MemoryMode::Fastmem { mask: None })
                && self.sync_arm32_pins
                && matches!(op, IrOp::Load { .. } | IrOp::Store { .. })
            {
                if let Some(next_idx) = self.try_emit_fastmem_burst(idx, end, cg) {
                    idx = next_idx;
                    continue;
                }
            }

            // Try `ArmVfpVectorGuard` paired with the immediately following scalar VFP sequence.
            if let IrOp::ArmVfpVectorGuard { guest_pc, opcode } = op {
                if let Some(next_idx) =
                    self.try_emit_vfp_vector_guard(b_idx, idx, end, guest_pc, opcode, cg)
                {
                    idx = next_idx;
                    continue;
                }
            }

            // Try in-place `FpUnary::Mov` / `FpBin` + `WriteGuestFp` folding.
            if matches!(op, IrOp::FpUnary { op: FpUnaryOp::Mov, .. } | IrOp::FpBin { .. }) {
                if let Some(next_idx) = self.try_emit_fp_op_in_place(idx, end, cg) {
                    idx = next_idx;
                    continue;
                }
            }

            // Try in-place `FpMla + WriteGuestFp` folding (non-FMA round-then-add).
            if matches!(op, IrOp::FpMla { .. }) {
                if let Some(next_idx) = self.try_emit_fp_mla_in_place(idx, end, cg) {
                    idx = next_idx;
                    continue;
                }
            }

            // Try `EFLAGS` `Jcc` fusion for flag-setting ALU / LoadFusedAlu feeding BranchCond.
            if matches!(
                op,
                IrOp::Alu { set_flags, .. }
                    | IrOp::AluImm { set_flags, .. }
                    | IrOp::LoadFusedAlu { set_flags, .. }
                    if !set_flags.is_empty()
            ) {
                if let Some(next_idx) = self.try_emit_fused_branch_cond(b_idx, idx, end, cg) {
                    idx = next_idx;
                    continue;
                }
            }

            // Try direct-to-pinned/locked-GPR lowering for ALU / Load / post-index Load writes.
            if matches!(
                op,
                IrOp::Alu { .. } | IrOp::AluImm { .. } | IrOp::Load { .. } | IrOp::LoadFusedAlu { .. }
            ) {
                if let Some(next_idx) = self.try_emit_direct_write_gpr(idx, end, cg) {
                    idx = next_idx;
                    continue;
                }
            }

            // Fast paths for WriteGuestGpr: direct immediate store & uncached write before flush.
            if let IrOp::WriteGuestGpr { reg, src } = op {
                self.snapshot_guest_aliases(reg, cg);
                if let VLoc::Const { val, .. } = cg.get_vloc(src, self.block_gen) {
                    let v32 = val as u32;
                    if reg.0 == 14 {
                        self.last_r14_const = Some(v32);
                    }
                    if let Some(p) = self.gpr_cache.pinned_host(reg) {
                        self.buf.mov_r32_imm32(p, v32);
                        idx += 1;
                        continue;
                    }
                    if let Some(h) = self.gpr_cache.lookup(reg) {
                        let _ = self.gpr_cache.access_write(reg, 0);
                        self.buf.mov_r32_imm32(h, v32);
                        idx += 1;
                        continue;
                    }
                    if reg.0 < self.abi.num_inline_gprs
                        && ((self.abi.has_thumb && reg.0 == 14) || self.next_op_flushes_gprs(idx, end))
                    {
                        self.buf.str_imm32_mem(
                            RBX,
                            (self.abi.ctx_r0 as i32) + (reg.0 as i32) * 4,
                            v32,
                        );
                        idx += 1;
                        continue;
                    }
                } else {
                    if reg.0 == 14 {
                        self.last_r14_const = None;
                    }
                    if self.gpr_cache.pinned_host(reg).is_none()
                        && self.gpr_cache.lookup(reg).is_none()
                        && self.next_op_flushes_gprs(idx, end)
                    {
                        let (s_reg, owned) = self.read_vreg(src, IrWidth::W32, 0, cg);
                        self.store_guest_to_backing(reg, s_reg);
                        if owned {
                            self.free_temp_gpr(s_reg);
                        }
                        idx += 1;
                        continue;
                    }
                }
                let (s_reg, owned) = self.read_vreg(src, IrWidth::W32, 0, cg);
                self.write_guest_gpr_from(reg, s_reg, 0);
                if owned {
                    self.free_temp_gpr(s_reg);
                }
                idx += 1;
                continue;
            }

            self.emit_op(b_idx, op, cg);
            idx += 1;
        }
    }

    fn try_emit_vfp_vector_guard(
        &mut self,
        b_idx: usize,
        idx: usize,
        end: usize,
        _guest_pc: u32,
        opcode: u32,
        cg: &mut CodegenScratch,
    ) -> Option<usize> {
        if !self.options.emit_vfp_vectors || self.loop_vfp_vec_hoisted {
            return Some(idx + 1);
        }
        let Some((packed, needs_check)) = decode_vfp_vec_packed(opcode) else {
            return Some(idx + 1);
        };
        if !needs_check {
            return Some(idx + 1);
        }

        // Pair with the immediately following `ReadGuestFp*`, single `FpBin`/`FpMla`/`FpUnary`,
        // and optional trailing `WriteGuestFp` (skipping `Nop`s), so `FPSCR.LEN != 0` never
        // double-executes lane 0.
        let mut scan = idx + 1;
        let mut fp_dst = VReg::NONE;
        let mut fp_double = false;
        let mut fp_op_end = None;
        while scan < end {
            match self.ir.ops[scan] {
                IrOp::Nop | IrOp::ReadGuestFp { .. } => scan += 1,
                IrOp::FpBin { dst, double, .. }
                | IrOp::FpMla { dst, double, .. }
                | IrOp::FpUnary { dst, double, .. }
                    if fp_op_end.is_none() =>
                {
                    fp_dst = dst;
                    fp_double = double;
                    fp_op_end = Some(scan + 1);
                    break;
                }
                _ => break,
            }
        }

        let mut seq_end = fp_op_end;
        let mut has_write_fp = false;
        if let Some(after_fp) = fp_op_end {
            let mut wscan = after_fp;
            while wscan < end && matches!(self.ir.ops[wscan], IrOp::Nop) {
                wscan += 1;
            }
            if wscan < end {
                if let IrOp::WriteGuestFp { src, .. } = self.ir.ops[wscan] {
                    if src == fp_dst {
                        seq_end = Some(wscan + 1);
                        has_write_fp = true;
                    }
                }
            }
        }

        let Some(seq_end) = seq_end else {
            // Truly standalone guard (no matching scalar FP op follows).
            let clobber = self.stub_clobber_mask();
            if !self.sync_arm32_pins {
                self.flush_gpr_all();
            }
            self.vacate_temps(clobber, cg);
            self.invalidate_gpr_mask((1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11));
            let pre_slots = self.vfp_cache.slots;
            let (gpr_start, gpr_len) = self.snapshot_dirty_gprs();
            self.buf.ldr_r64_mem(RCX, RBX, self.abi.ctx_fpscr as i32);
            emit_test_mem32_imm(&mut self.buf, RCX, 0x0007_0000);
            let j_vec = self.buf.jcc_rel32(cc::NZ);
            let resume_pos = self.buf.pos();
            self.cold_vfp_vec.push(ColdVfpVec {
                j_vec,
                resume_pos,
                packed,
                pre_slots,
                post_slots: pre_slots,
                gpr_start,
                gpr_len,
                copy_rd_to_spill: None,
            });
            return Some(idx + 1);
        };

        let clobber = self.stub_clobber_mask();
        if !self.sync_arm32_pins {
            self.flush_gpr_all();
        }
        self.vacate_temps(clobber, cg);
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11));
        let pre_slots = self.vfp_cache.slots;
        let (gpr_start, gpr_len) = self.snapshot_dirty_gprs();
        self.buf.ldr_r64_mem(RCX, RBX, self.abi.ctx_fpscr as i32);
        emit_test_mem32_imm(&mut self.buf, RCX, 0x0007_0000);
        let j_vec = self.buf.jcc_rel32(cc::NZ);

        let mut copy_rd_to_spill = None;
        let seq_end_rel = (seq_end - 1 - self.block_ops_start) as u32;
        let need_spill_rd = !has_write_fp
            && fp_dst.is_some()
            && cg.get_last_use(fp_dst, self.block_gen) > seq_end_rel;
        let mut k = idx + 1;
        while k < seq_end {
            self.cur_op_rel = (k - self.block_ops_start) as u32;
            if let Some(next_k) = self.try_emit_fp_mla_in_place(k, seq_end, cg) {
                k = next_k;
                continue;
            }
            if matches!(self.ir.ops[k], IrOp::Nop) {
                k += 1;
                continue;
            }
            self.emit_op(b_idx, self.ir.ops[k], cg);
            k += 1;
        }
        if need_spill_rd {
            let slot = self.alloc_spill_slot(cg);
            let x_res = self.read_fp_xmm(fp_dst, fp_double, XMM0, 0, cg);
            self.store_spill_fp(slot, x_res, fp_double);
            cg.set_vloc(fp_dst, VLoc::FpSpill { slot, double: fp_double }, self.block_gen);
            cg.schedule_release(fp_dst, self.block_gen);
            let rd = ((packed >> 10) & 31) as u8;
            copy_rd_to_spill = Some((VfpReg::from_parts(rd, fp_double), slot));
        }
        let post_slots = self.vfp_cache.slots;
        let resume_pos = self.buf.pos();
        self.cold_vfp_vec.push(ColdVfpVec {
            j_vec,
            resume_pos,
            packed,
            pre_slots,
            post_slots,
            gpr_start,
            gpr_len,
            copy_rd_to_spill,
        });
        Some(seq_end)
    }

    fn try_emit_page_group(
        &mut self,
        g_start: usize,
        block_end: usize,
        gid: u16,
        cg: &mut CodegenScratch,
    ) -> Option<usize> {
        let info: PageGroupInfo = *self.ir.page_groups.get(gid as usize)?;
        if info.count < 2 || info.span == 0 || info.span > 4096 {
            return None;
        }
        // Bail if R10 or R11 is loop-locked.
        if (self.locked_gpr_mask & ((1u32 << R10) | (1u32 << R11))) != 0 {
            return None;
        }

        // Find contiguous slice `[g_start..=g_last]` covering all ops with `page_group == gid`.
        let mut g_last = g_start;
        let mut member_count = 0u16;
        for k in g_start..block_end {
            let op = self.ir.ops[k];
            if op_page_group(op) == gid {
                g_last = k;
                member_count += 1;
            } else if matches!(
                op,
                IrOp::Nop
                    | IrOp::ReadGuestGpr { .. }
                    | IrOp::WriteGuestGpr { .. }
                    | IrOp::ReadGuestFp { .. }
                    | IrOp::WriteGuestFp { .. }
                    | IrOp::Const { .. }
            ) {
                continue;
            } else {
                break;
            }
        }
        if member_count < 2 {
            return None;
        }

        // Strict pre-scan:
        // - Only group ops, immediately fused `(Load, WriteGuestGpr)` / `(LoadFp, WriteGuestFp)`,
        //   `Nop`, and pure source ops (`ReadGuestGpr` / `ReadGuestFp` / `Const`).
        // - Never allow hot-only `WriteGuestGpr` / `WriteGuestFp` skipped by cold replay.
        // - Never allow a second `LoadFp` while an earlier unfused `LoadFp` is still live (XMM0 clobber).
        // - Reject W64 Load/Store, mismatched read/write kinds, and aliasing FP writes.
        let slice_len = g_last - g_start + 1;
        cg.pg_fused_write.clear();
        cg.pg_fused_write.resize(slice_len, false);
        cg.pg_fp_xmm.clear();
        cg.pg_fp_xmm.resize(slice_len, None);
        cg.pg_store_fp_regs.clear();

        let g_start_rel = (g_start - self.block_ops_start) as u32;
        let g_last_rel = (g_last - self.block_ops_start) as u32;
        let mut pending_unfused_load_fp_lu: Option<u32> = None;
        let mut written_gpr_mask = 0u64;
        let mut written_fp_mask = 0u128;
        let mut fp_slot_regs: [Option<VfpReg>; VFP_SLOTS] = [None; VFP_SLOTS];
        let mut fp_slot_count = 0usize;
        let mut fp_unlocked_used = 0usize;
        let avail_fp_unlocked = VFP_SLOTS.saturating_sub(self.locked_vfp_mask.count_ones() as usize);

        let mut k = g_start;
        while k <= g_last {
            let op = self.ir.ops[k];
            let k_rel = (k - self.block_ops_start) as u32;
            match op {
                IrOp::Nop | IrOp::Const { .. } => {}
                IrOp::ReadGuestGpr { reg, .. } => {
                    if reg.is_valid() && (written_gpr_mask & reg.bit()) != 0 {
                        return None;
                    }
                }
                IrOp::ReadGuestFp { reg, double, .. } => {
                    let vr = VfpReg::from_parts(reg, double);
                    if (written_fp_mask & vr.alias_mask()) != 0 {
                        return None;
                    }
                }
                IrOp::WriteGuestGpr { .. } | IrOp::WriteGuestFp { .. } => {
                    // Only allowed when immediately fused with preceding `Load` / `LoadFp`.
                    if !cg.pg_fused_write[k - g_start] {
                        return None;
                    }
                }
                IrOp::Load { dst, width, page_group, .. } if page_group == gid => {
                    if info.is_write || width == IrWidth::W64 {
                        return None;
                    }
                    if k < g_last {
                        if let IrOp::WriteGuestGpr { reg, src } = self.ir.ops[k + 1] {
                            let w_rel = (k + 1 - self.block_ops_start) as u32;
                            if src == dst && cg.get_last_use(dst, self.block_gen) <= w_rel {
                                cg.pg_fused_write[k + 1 - g_start] = true;
                                if reg.is_valid() {
                                    written_gpr_mask |= reg.bit();
                                }
                            }
                        }
                    }
                }
                IrOp::Store { width, page_group, .. } if page_group == gid => {
                    if !info.is_write || width == IrWidth::W64 {
                        return None;
                    }
                }
                IrOp::LoadFp { dst, double, page_group, .. } if page_group == gid => {
                    if info.is_write {
                        return None;
                    }
                    if let Some(prev_lu) = pending_unfused_load_fp_lu {
                        if prev_lu >= k_rel {
                            return None;
                        }
                    }
                    let mut fused = false;
                    if k < g_last {
                        if let IrOp::WriteGuestFp { reg, src, double: d } = self.ir.ops[k + 1] {
                            let w_rel = (k + 1 - self.block_ops_start) as u32;
                            if src == dst
                                && d == double
                                && cg.get_last_use(dst, self.block_gen) <= w_rel
                            {
                                let vr = VfpReg::from_parts(reg, d);
                                if fp_slot_regs[..fp_slot_count]
                                    .iter()
                                    .flatten()
                                    .any(|&p| p != vr && p.aliases(vr))
                                {
                                    return None;
                                }
                                if !fp_slot_regs[..fp_slot_count].contains(&Some(vr)) {
                                    let needs_unlocked = !self.vfp_is_locked(vr);
                                    if fp_slot_count >= VFP_SLOTS
                                        || (needs_unlocked && fp_unlocked_used >= avail_fp_unlocked)
                                    {
                                        return None;
                                    }
                                    fp_slot_regs[fp_slot_count] = Some(vr);
                                    fp_slot_count += 1;
                                    if needs_unlocked {
                                        fp_unlocked_used += 1;
                                    }
                                }
                                cg.pg_fused_write[k + 1 - g_start] = true;
                                written_fp_mask |= vr.alias_mask();
                                fused = true;
                            }
                        }
                    }
                    if !fused {
                        let lu = cg.get_last_use(dst, self.block_gen);
                        if lu > g_last_rel {
                            return None;
                        }
                        pending_unfused_load_fp_lu = Some(lu);
                    }
                }
                IrOp::StoreFp { src, double, page_group, .. } if page_group == gid => {
                    if !info.is_write {
                        return None;
                    }
                    let resolved = match cg.get_vloc(src, self.block_gen) {
                        VLoc::FpAlias { reg, double: d } if d == double => Some((reg, d)),
                        _ => {
                            // Allow `ReadGuestFp` earlier inside `[g_start..k]`.
                            let mut found = None;
                            for p in (g_start..k).rev() {
                                if let IrOp::ReadGuestFp { dst, reg, double: d } = self.ir.ops[p] {
                                    if dst == src && d == double {
                                        found = Some((reg, d));
                                        break;
                                    }
                                }
                            }
                            found
                        }
                    };
                    let (reg, d) = resolved?;
                    let vr = VfpReg::from_parts(reg, d);
                    if fp_slot_regs[..fp_slot_count]
                        .iter()
                        .flatten()
                        .any(|&p| p != vr && p.aliases(vr))
                    {
                        return None;
                    }
                    if !fp_slot_regs[..fp_slot_count].contains(&Some(vr)) {
                        let needs_unlocked = !self.vfp_is_locked(vr);
                        if fp_slot_count >= VFP_SLOTS
                            || (needs_unlocked && fp_unlocked_used >= avail_fp_unlocked)
                        {
                            return None;
                        }
                        fp_slot_regs[fp_slot_count] = Some(vr);
                        fp_slot_count += 1;
                        if needs_unlocked {
                            fp_unlocked_used += 1;
                        }
                    }
                    cg.pg_store_fp_regs.push((reg, d));
                }
                _ => return None,
            }
            k += 1;
        }

        // Pre-check that `Store` sources can be read cleanly after flushing/vacating.
        // Now perform ALL alias snapshots, temp vacates, cache invalidations, and FP pre-loads
        // BEFORE `j_cross`/`j_null` so hot and cold paths stay 100% consistent!
        self.cur_op_rel = g_start_rel;
        for off in 0..slice_len {
            if !cg.pg_fused_write[off] {
                continue;
            }
            match self.ir.ops[g_start + off] {
                IrOp::WriteGuestGpr { reg, .. } => {
                    self.snapshot_guest_aliases(reg, cg);
                    if reg.0 == 14 {
                        self.last_r14_const = None;
                    }
                }
                IrOp::WriteGuestFp { reg, double, .. } => {
                    self.snapshot_fp_aliases(reg, double, cg);
                }
                _ => {}
            }
        }

        // Vacate all stub-clobbered temps and flush/invalidate dynamic GPR pool so hot & cold match.
        let stub_clobber = self.stub_clobber_mask();
        self.vacate_temps(stub_clobber, cg);
        if !self.has_pinned_regs() {
            self.flush_gpr_all();
        } else {
            let mut pool_mask = (1u32 << RCX) | (1u32 << RDX) | (1u32 << R10) | (1u32 << R11);
            for &h in self.reg_cfg.dynamic_pool {
                if h < 32 {
                    pool_mask |= 1u32 << h;
                }
            }
            self.invalidate_gpr_mask(pool_mask);
        }

        // Pre-allocate fused `LoadFp -> WriteGuestFp` slots and pre-load `StoreFp` `FpAlias`
        // sources BEFORE `j_cross`/`j_null` using `pinned_fp_mask` so no slot evicts another.
        let mut pinned_fp_mask = 0u16;
        let mut store_fp_idx = 0usize;
        for off in 0..slice_len {
            match self.ir.ops[g_start + off] {
                IrOp::LoadFp { .. }
                    if off + 1 < slice_len && cg.pg_fused_write[off + 1] =>
                {
                    if let IrOp::WriteGuestFp { reg, double, .. } = self.ir.ops[g_start + off + 1] {
                        let xmm = self.vfp_write(VfpReg::from_parts(reg, double), pinned_fp_mask);
                        pinned_fp_mask |= 1u16 << xmm;
                        cg.pg_fp_xmm[off] = Some(xmm);
                    }
                }
                IrOp::StoreFp { .. } => {
                    let (reg, d) = cg.pg_store_fp_regs[store_fp_idx];
                    store_fp_idx += 1;
                    let xmm = self.vfp_read(VfpReg::from_parts(reg, d), pinned_fp_mask);
                    pinned_fp_mask |= 1u16 << xmm;
                    cg.pg_fp_xmm[off] = Some(xmm);
                }
                _ => {}
            }
        }

        // Compute `first_addr = base.wrapping_add(min_disp as u32)` in R10d (zero-extended)
        // without populating `gpr_cache` after `flush_gpr_all` / `invalidate_gpr_mask`.
        self.load_vreg_into(R10, info.base, IrWidth::W32, cg);
        if info.min_disp != 0 {
            self.buf.alu_r32_imm32(X64Alu::Add, R10, info.min_disp);
        }
        self.live_temp_mask |= 1u32 << R10;

        // Single page-crossing & null-page guard! `R10d` stays `first_addr` on guard failure.
        self.buf.mov_r32_r32(RAX, R10);
        and_eax_imm32(&mut self.buf, 0xFFF);
        cmp_eax_imm32(&mut self.buf, 4096 - info.span as u32);
        let j_cross = self.buf.jcc_rel32(cc::A);

        self.buf.mov_r32_r32(RCX, R10);
        self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
        if info.is_write {
            self.buf.ldr_r64_mem(RDX, RBX, self.abi.ctx_write_pages as i32);
            self.buf.ldr_r64_sib(RDX, RDX, RCX, 8, 0);
        } else {
            self.buf.ldr_r64_sib(RDX, R12, RCX, 8, 0);
        }
        self.buf.test_r64_r64(RDX, RDX);
        let j_null = self.buf.jcc_rel32(cc::Z);

        // `R10 = host_ptr` pointing directly to guest address `base + min_disp`.
        self.buf.lea_r64_sib(R10, RDX, RAX, 1, 0);

        let ops_start = self.cold_group_ops_pool.len();
        self.cold_group_ops_pool.reserve(member_count as usize);
        let mut k = g_start;
        while k <= g_last {
            let off = k - g_start;
            let op = self.ir.ops[k];
            self.cur_op_rel = (k - self.block_ops_start) as u32;
            match op {
                IrOp::Load { dst, disp, width, signed, big_endian, page_group, .. }
                    if page_group == gid =>
                {
                    let rel_disp = disp.wrapping_sub(info.min_disp);
                    if off + 1 < slice_len && cg.pg_fused_write[off + 1] {
                        if let IrOp::WriteGuestGpr { reg: gr, .. } = self.ir.ops[k + 1] {
                            // Coalesce adjacent unpinned W32 little-endian GPR load pairs to 64-bit.
                            if self.sync_arm32_pins
                                && width == IrWidth::W32
                                && !signed
                                && !big_endian
                                && gr.0 < 15
                                && self.gpr_cache.pinned_host(gr).is_none()
                                && k + 3 <= g_last
                                && off + 3 < slice_len
                                && cg.pg_fused_write[off + 3]
                            {
                                if let (
                                    IrOp::Load {
                                        dst: dst2,
                                        disp: disp2,
                                        width: IrWidth::W32,
                                        signed: false,
                                        big_endian: false,
                                        page_group: pg2,
                                        ..
                                    },
                                    IrOp::WriteGuestGpr { reg: gr2, .. },
                                ) = (self.ir.ops[k + 2], self.ir.ops[k + 3])
                                {
                                    let rel_disp2 = disp2.wrapping_sub(info.min_disp);
                                    if pg2 == gid
                                        && gr2.0 == gr.0 + 1
                                        && gr2.0 < 16
                                        && self.gpr_cache.pinned_host(gr2).is_none()
                                        && rel_disp2 == rel_disp.wrapping_add(4)
                                    {
                                        self.buf.ldr_r64_mem(RAX, R10, rel_disp);
                                        self.buf.str_r64_mem(
                                            RAX,
                                            RBX,
                                            (self.abi.ctx_r0 as i32) + (gr.0 as i32) * 4,
                                        );
                                        self.cold_group_ops_pool.push(ColdGroupOp::LoadInt {
                                            rel_disp: rel_disp as u32,
                                            width: IrWidth::W32,
                                            signed: false,
                                            big_endian: false,
                                            dst: GroupIntDst::GuestMem(gr),
                                        });
                                        self.cold_group_ops_pool.push(ColdGroupOp::LoadInt {
                                            rel_disp: rel_disp2 as u32,
                                            width: IrWidth::W32,
                                            signed: false,
                                            big_endian: false,
                                            dst: GroupIntDst::GuestMem(gr2),
                                        });
                                        cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                                        cg.set_vloc(dst2, VLoc::Unassigned, self.block_gen);
                                        k += 4;
                                        continue;
                                    }
                                }
                            }
                            if let Some(p) = self.gpr_cache.pinned_host(gr) {
                                emit_mem_load(&mut self.buf, p, R10, rel_disp, width, signed, big_endian);
                                self.cold_group_ops_pool.push(ColdGroupOp::LoadInt {
                                    rel_disp: rel_disp as u32,
                                    width,
                                    signed,
                                    big_endian,
                                    dst: GroupIntDst::HostReg(p),
                                });
                            } else {
                                emit_mem_load(&mut self.buf, RAX, R10, rel_disp, width, signed, big_endian);
                                self.store_guest_to_backing(gr, RAX);
                                self.cold_group_ops_pool.push(ColdGroupOp::LoadInt {
                                    rel_disp: rel_disp as u32,
                                    width,
                                    signed,
                                    big_endian,
                                    dst: GroupIntDst::GuestMem(gr),
                                });
                            }
                            cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                            k += 2;
                            continue;
                        }
                    }
                    if cg.get_last_use(dst, self.block_gen) > self.cur_op_rel {
                        let s = self.alloc_spill_slot(cg);
                        emit_mem_load(&mut self.buf, RAX, R10, rel_disp, width, signed, big_endian);
                        self.store_spill_r32(s, RAX);
                        cg.set_vloc(dst, VLoc::Spill { slot: s, width }, self.block_gen);
                        cg.schedule_release(dst, self.block_gen);
                        self.cold_group_ops_pool.push(ColdGroupOp::LoadInt {
                            rel_disp: rel_disp as u32,
                            width,
                            signed,
                            big_endian,
                            dst: GroupIntDst::Spill(s),
                        });
                    } else {
                        // Dead load (still executed for MMIO consistency).
                        emit_mem_load(&mut self.buf, RAX, R10, rel_disp, width, signed, big_endian);
                        self.cold_group_ops_pool.push(ColdGroupOp::LoadInt {
                            rel_disp: rel_disp as u32,
                            width,
                            signed,
                            big_endian,
                            dst: GroupIntDst::HostReg(RAX),
                        });
                    }
                }
                IrOp::Store { disp, src, width, big_endian, page_group, .. }
                    if page_group == gid =>
                {
                    let rel_disp = disp.wrapping_sub(info.min_disp);
                    // Coalesce adjacent unpinned W32 little-endian GPR store pairs to 64-bit.
                    if self.sync_arm32_pins
                        && width == IrWidth::W32
                        && !big_endian
                        && k < g_last
                    {
                        if let VLoc::GuestAlias { reg: gr } = cg.get_vloc(src, self.block_gen) {
                            if gr.0 < 15 && self.gpr_cache.pinned_host(gr).is_none() {
                                if let IrOp::Store {
                                    disp: disp2,
                                    src: src2,
                                    width: IrWidth::W32,
                                    big_endian: false,
                                    page_group: pg2,
                                    ..
                                } = self.ir.ops[k + 1]
                                {
                                    if let VLoc::GuestAlias { reg: gr2 } =
                                        cg.get_vloc(src2, self.block_gen)
                                    {
                                        let rel_disp2 = disp2.wrapping_sub(info.min_disp);
                                        if pg2 == gid
                                            && gr2.0 == gr.0 + 1
                                            && gr2.0 < 16
                                            && self.gpr_cache.pinned_host(gr2).is_none()
                                            && rel_disp2 == rel_disp.wrapping_add(4)
                                        {
                                            self.buf.ldr_r64_mem(
                                                RAX,
                                                RBX,
                                                (self.abi.ctx_r0 as i32) + (gr.0 as i32) * 4,
                                            );
                                            self.buf.str_r64_mem(RAX, R10, rel_disp);
                                            self.cold_group_ops_pool.push(ColdGroupOp::StoreInt {
                                                rel_disp: rel_disp as u32,
                                                width: IrWidth::W32,
                                                big_endian: false,
                                                src: GroupIntSrc::GuestMem(gr),
                                            });
                                            self.cold_group_ops_pool.push(ColdGroupOp::StoreInt {
                                                rel_disp: rel_disp2 as u32,
                                                width: IrWidth::W32,
                                                big_endian: false,
                                                src: GroupIntSrc::GuestMem(gr2),
                                            });
                                            k += 2;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let cold_src = match cg.get_vloc(src, self.block_gen) {
                        VLoc::Const { val, .. } => {
                            self.buf.mov_r32_imm32(RAX, val as u32);
                            emit_mem_store(&mut self.buf, R10, rel_disp, RAX, width, big_endian, RDX);
                            GroupIntSrc::Const(val as u32)
                        }
                        VLoc::GuestAlias { reg } => {
                            if let Some(p) = self.gpr_cache.pinned_host(reg) {
                                emit_mem_store(&mut self.buf, R10, rel_disp, p, width, big_endian, RDX);
                                GroupIntSrc::HostReg(p)
                            } else {
                                self.load_guest_from_backing(RAX, reg);
                                emit_mem_store(&mut self.buf, R10, rel_disp, RAX, width, big_endian, RDX);
                                GroupIntSrc::GuestMem(reg)
                            }
                        }
                        VLoc::Spill { slot, .. } => {
                            self.load_spill_r32(RAX, slot);
                            emit_mem_store(&mut self.buf, R10, rel_disp, RAX, width, big_endian, RDX);
                            GroupIntSrc::Spill(slot)
                        }
                        VLoc::Temp(h) => {
                            emit_mem_store(&mut self.buf, R10, rel_disp, h, width, big_endian, RDX);
                            GroupIntSrc::HostReg(h)
                        }
                        other => panic!("unexpected Store src in page_group: {other:?}"),
                    };
                    self.cold_group_ops_pool.push(ColdGroupOp::StoreInt {
                        rel_disp: rel_disp as u32,
                        width,
                        big_endian,
                        src: cold_src,
                    });
                }
                IrOp::LoadFp { dst, disp, double, big_endian, page_group, .. }
                    if page_group == gid =>
                {
                    let rel_disp = disp.wrapping_sub(info.min_disp);
                    let (xmm, used_fp_write) = match cg.pg_fp_xmm[off] {
                        Some(x) => (x, true),
                        None => (XMM0, false),
                    };
                    emit_fp_load_from_ptr(&mut self.buf, xmm, R10, rel_disp, double, big_endian, RAX);
                    self.cold_group_ops_pool.push(ColdGroupOp::LoadFp {
                        rel_disp: rel_disp as u32,
                        double,
                        big_endian,
                        xmm,
                    });
                    if used_fp_write {
                        cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                        k += 2;
                        continue;
                    }
                    cg.set_vloc(dst, VLoc::FpTemp { xmm, double }, self.block_gen);
                }
                IrOp::StoreFp { disp, double, big_endian, page_group, .. }
                    if page_group == gid =>
                {
                    let rel_disp = disp.wrapping_sub(info.min_disp);
                    let xmm = cg.pg_fp_xmm[off].expect("StoreFp XMM must be preloaded");
                    emit_fp_store_to_ptr(&mut self.buf, R10, rel_disp, xmm, double, big_endian, RAX);
                    self.cold_group_ops_pool.push(ColdGroupOp::StoreFp {
                        rel_disp: rel_disp as u32,
                        double,
                        big_endian,
                        xmm,
                    });
                }
                IrOp::Nop => {}
                IrOp::ReadGuestGpr { dst, reg } => {
                    cg.set_vloc(dst, VLoc::GuestAlias { reg }, self.block_gen);
                    cg.record_guest_alias(dst, reg);
                }
                IrOp::ReadGuestFp { dst, reg, double } => {
                    cg.set_vloc(dst, VLoc::FpAlias { reg, double }, self.block_gen);
                    cg.record_fp_alias(dst, reg, double);
                }
                IrOp::Const { dst, val, width } => {
                    cg.set_vloc(dst, VLoc::Const { val: val & width.mask(), width }, self.block_gen);
                }
                _ => unreachable!("unexpected op inside validated page_group"),
            }
            k += 1;
        }

        let ops_len = (self.cold_group_ops_pool.len() - ops_start) as u16;
        self.free_temp_gpr(R10);
        let resume_pos = self.buf.pos();
        self.cold_groups.push(ColdPageGroup {
            j_cross,
            j_null,
            resume_pos,
            ops_start: ops_start as u32,
            ops_len,
        });
        Some(g_last + 1)
    }

    /// Fuses `Alu`/`AluImm`/`LoadFusedAlu` (+ optional flag-preserving `WriteGuestGpr`s)
    /// directly into `BranchCond` on hardware `EFLAGS` when the taken edge doesn't need `r15d`,
    /// or when targeting a pure-`Return` block (zero flag pack on the non-return path!).
    fn try_emit_fused_branch_cond(
        &mut self,
        b_idx: usize,
        idx: usize,
        end: usize,
        cg: &mut CodegenScratch,
    ) -> Option<usize> {
        let op = self.ir.ops[idx];
        let (flag_kind, op_set_flags) = fusable_flag_kind(op)?;

        // Scan forward past Nops and flag-safe `WriteGuestGpr`s to find `BranchCond`.
        let mut scan = idx + 1;
        while scan < end {
            match self.ir.ops[scan] {
                IrOp::Nop | IrOp::WriteGuestGpr { .. } => scan += 1,
                _ => break,
            }
        }
        if scan >= end {
            return None;
        }
        let IrOp::BranchCond { cond, target_block, fallthrough_block } = self.ir.ops[scan] else {
            return None;
        };
        if cond == IrCond::Al || !op_set_flags.contains(cond.reads_flags()) {
            return None;
        }
        let t_live = if self.loop_vfp_vec_hoisted && target_block as usize == b_idx {
            Some(hoisted_vfp_back_live(
                &self.ir.ops[self.block_ops_start..self.block_ops_end],
                self.options.verify_return_pc,
            ))
        } else {
            None
        }
        .unwrap_or_else(|| {
            cg.block_live_in_flags
                .get(target_block as usize)
                .copied()
                .unwrap_or(FlagMask::NZCV)
        });
        let f_live = if self.loop_vfp_vec_hoisted && fallthrough_block as usize == b_idx {
            Some(hoisted_vfp_back_live(
                &self.ir.ops[self.block_ops_start..self.block_ops_end],
                self.options.verify_return_pc,
            ))
        } else {
            None
        }
        .unwrap_or_else(|| {
            cg.block_live_in_flags
                .get(fallthrough_block as usize)
                .copied()
                .unwrap_or(FlagMask::NZCV)
        });

        let t_pure_ret = pure_return_block_reg(self.ir, target_block as usize);
        let f_pure_ret = pure_return_block_reg(self.ir, fallthrough_block as usize);

        // Check special pure-Return fusion: jump past inline return on `!ret_cond`, keeping
        // `EFLAGS` live linearly across fallthrough (required by `audit_x64.rs`!) and packing
        // `r15d` ONLY on the taken return path when `options.verify_return_pc` is enabled.
        let pure_ret_plan = if let (Some(ret_g), Some(ret_cc)) =
            (t_pure_ret, fused_x86_cc(cond, flag_kind))
        {
            if f_live.is_empty() {
                Some((ret_g, ret_cc, fallthrough_block))
            } else {
                None
            }
        } else if let (Some(ret_g), Some(ret_cc)) =
            (f_pure_ret, fused_x86_cc(cond.invert(), flag_kind))
        {
            if t_live.is_empty() {
                Some((ret_g, ret_cc, target_block))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((ret_g, ret_cc, cont_blk)) = pure_ret_plan {
            let cont_is_loop_back = self.active_loop.is_some() && cont_blk as usize == b_idx;
            let cont_is_cold_loop_back = self.loop_back_override.is_some() && cont_blk as usize == b_idx;
            // Emit the flag-setting op WITHOUT updating `r15d` (in-place when writing a pinned/locked GPR)!
            let skip_write_idx = self.emit_fused_branch_op(idx, scan, op, cg)?;
            for k in (idx + 1)..scan {
                if skip_write_idx == Some(k) {
                    continue;
                }
                if let IrOp::WriteGuestGpr { reg, src } = self.ir.ops[k] {
                    self.cur_op_rel = (k - self.block_ops_start) as u32;
                    self.snapshot_guest_aliases(reg, cg);
                    if reg.0 == 14 {
                        self.last_r14_const = None;
                    }
                    let (s_reg, owned) = self.read_vreg(src, IrWidth::W32, 0, cg);
                    self.write_guest_gpr_from(reg, s_reg, 0);
                    if owned {
                        self.free_temp_gpr(s_reg);
                    }
                }
            }
            if cont_is_loop_back {
                self.flush_gpr_unlocked();
                self.flush_vfp_unlocked();
                let body_pos = self.active_loop.as_ref().unwrap().body_pos;
                let p = self.buf.jcc_rel32(cc::invert(ret_cc));
                self.buf.patch_rel32(p, body_pos);
                self.flush_gpr_all();
                self.flush_vfp_all();
            } else if cont_is_cold_loop_back {
                self.flush_gpr_all();
                self.flush_vfp_all();
                let p = self.buf.jcc_rel32(cc::invert(ret_cc));
                self.buf.patch_rel32(p, self.loop_back_override.unwrap());
            } else {
                self.flush_gpr_all();
                self.flush_vfp_all();
                let p = self.buf.jcc_rel32(cc::invert(ret_cc));
                self.block_patches.push(BlockPatch {
                    disp_pos: p,
                    target_block: cont_blk,
                    preload: true,
                });
            }
            if self.options.verify_return_pc {
                self.pack_flags_from_kind(flag_kind, op_set_flags);
                if let Some(p) = self.gpr_cache.pinned_host(ret_g) {
                    self.buf.mov_r32_r32(R10, p);
                } else {
                    self.load_guest_from_backing(R10, ret_g);
                }
                self.emit_return_write_pc(R10);
            }
            self.emit_epilogue_ret();
            return Some(scan + 1);
        }

        // Only fuse when `target_block` does not observe packed flags (avoid EFLAGS hazard on
        // cold stubs) or when `fallthrough_block` does not (invert condition & swap).
        let (take_cc, taken_blk, fall_blk, fall_live) =
            if t_live.is_empty() && fused_x86_cc(cond, flag_kind).is_some() {
                (fused_x86_cc(cond, flag_kind).unwrap(), target_block, fallthrough_block, f_live)
            } else if f_live.is_empty() && fused_x86_cc(cond.invert(), flag_kind).is_some() {
                (
                    fused_x86_cc(cond.invert(), flag_kind).unwrap(),
                    fallthrough_block,
                    target_block,
                    t_live,
                )
            } else {
                return None;
            };

        // Emit the flag-setting op WITHOUT updating `r15d` (in-place when writing a pinned/locked GPR)!
        let skip_write_idx = self.emit_fused_branch_op(idx, scan, op, cg)?;

        // Emit any intervening `WriteGuestGpr`s (pure `mov` / `str`, preserving `EFLAGS`!).
        for k in (idx + 1)..scan {
            if skip_write_idx == Some(k) {
                continue;
            }
            let cur = self.ir.ops[k];
            if let IrOp::WriteGuestGpr { reg, src } = cur {
                self.cur_op_rel = (k - self.block_ops_start) as u32;
                self.snapshot_guest_aliases(reg, cg);
                if reg.0 == 14 {
                    self.last_r14_const = None;
                }
                let (s_reg, owned) = self.read_vreg(src, IrWidth::W32, 0, cg);
                self.write_guest_gpr_from(reg, s_reg, 0);
                if owned {
                    self.free_temp_gpr(s_reg);
                }
            }
        }

        // Flush cache slots on outgoing edges without clobbering EFLAGS (`mov`/`movss`/`movsd`).
        let taken_is_loop_back =
            self.active_loop.is_some() && taken_blk as usize == b_idx;
        let fall_is_loop_back =
            self.active_loop.is_some() && fall_blk as usize == b_idx;
        let pack_mask = FlagMask(op_set_flags.0 & fall_live.0);

        if taken_is_loop_back {
            self.flush_gpr_unlocked();
            self.flush_vfp_unlocked();
            let body_pos = self.active_loop.as_ref().unwrap().body_pos;
            let p = self.buf.jcc_rel32(take_cc);
            self.buf.patch_rel32(p, body_pos);
            // Fallthrough exits the loop: write back locked slots, then pack live flags.
            self.flush_gpr_all();
            self.flush_vfp_all();
            if !pack_mask.is_empty() {
                self.pack_flags_from_kind(flag_kind, pack_mask);
            }
            self.emit_fallthrough_jump(b_idx, fall_blk, true);
        } else if fall_is_loop_back {
            // Taken exits the loop via cold tail (flags are dead on taken_blk!).
            self.flush_gpr_unlocked();
            self.flush_vfp_unlocked();
            let (gpr_start, gpr_len) = self.snapshot_dirty_gprs();
            let (vfp_start, vfp_len) = self.snapshot_dirty_vfp();
            let j_exit = self.buf.jcc_rel32(take_cc);
            self.cold_loop_exits.push(ColdLoopExit {
                j_exit,
                target_block: taken_blk,
                preload: true,
                gpr_start,
                gpr_len,
                vfp_start,
                vfp_len,
            });
            let body_pos = self.active_loop.as_ref().unwrap().body_pos;
            self.buf.jmp_to(body_pos);
        } else if self.loop_back_override.is_some() && taken_blk as usize == b_idx {
            self.flush_gpr_all();
            self.flush_vfp_all();
            let p = self.buf.jcc_rel32(take_cc);
            self.buf.patch_rel32(p, self.loop_back_override.unwrap());
            if !pack_mask.is_empty() {
                self.pack_flags_from_kind(flag_kind, pack_mask);
            }
            self.emit_fallthrough_jump(b_idx, fall_blk, true);
        } else if self.loop_back_override.is_some() && fall_blk as usize == b_idx {
            self.flush_gpr_all();
            self.flush_vfp_all();
            let p = self.buf.jcc_rel32(take_cc);
            self.block_patches.push(BlockPatch {
                disp_pos: p,
                target_block: taken_blk,
                preload: true,
            });
            self.buf.jmp_to(self.loop_back_override.unwrap());
        } else {
            self.flush_gpr_all();
            self.flush_vfp_all();
            let p = self.buf.jcc_rel32(take_cc);
            self.block_patches.push(BlockPatch {
                disp_pos: p,
                target_block: taken_blk,
                preload: true,
            });
            if !pack_mask.is_empty() {
                self.pack_flags_from_kind(flag_kind, pack_mask);
            }
            self.emit_fallthrough_jump(b_idx, fall_blk, true);
        }

        Some(scan + 1)
    }

    fn emit_fused_branch_op(
        &mut self,
        idx: usize,
        scan: usize,
        op: IrOp,
        cg: &mut CodegenScratch,
    ) -> Option<Option<usize>> {
        let cur_rel = (idx - self.block_ops_start) as u32;
        if let Some(w_idx) = self.next_non_nop(idx + 1, scan) {
            if let IrOp::WriteGuestGpr { reg, src } = self.ir.ops[w_idx] {
                let w_rel = (w_idx - self.block_ops_start) as u32;
                if let Some(dst_r) = self.direct_gpr_host(reg) {
                    match op {
                        IrOp::Alu { dst, op: aop, lhs, rhs, width: IrWidth::W32, .. }
                            if dst.is_some()
                                && src == dst
                                && cg.get_last_use(dst, self.block_gen) == w_rel =>
                        {
                            self.cur_op_rel = w_rel;
                            self.snapshot_guest_aliases(reg, cg);
                            self.cur_op_rel = cur_rel;
                            if self.emit_alu_to_host(dst_r, aop, lhs, rhs, true, cg).is_some() {
                                self.mark_direct_gpr_written(reg);
                                cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                                return Some(Some(w_idx));
                            }
                        }
                        IrOp::AluImm { dst, op: aop, lhs, imm, width: IrWidth::W32, .. }
                            if dst.is_some()
                                && src == dst
                                && cg.get_last_use(dst, self.block_gen) == w_rel =>
                        {
                            self.cur_op_rel = w_rel;
                            self.snapshot_guest_aliases(reg, cg);
                            self.cur_op_rel = cur_rel;
                            if self.emit_alu_imm_to_host(dst_r, aop, lhs, imm, true, cg).is_some() {
                                self.mark_direct_gpr_written(reg);
                                cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                                return Some(Some(w_idx));
                            }
                        }
                        IrOp::LoadFusedAlu {
                            dst,
                            op: fop,
                            acc,
                            base,
                            disp,
                            width: IrWidth::W32,
                            ..
                        } if dst.is_some()
                            && src == dst
                            && fop != FusedAluOp::Cmp
                            && self.options.memory_mode == (MemoryMode::Fastmem { mask: None })
                            && cg.get_last_use(dst, self.block_gen) == w_rel =>
                        {
                            self.cur_op_rel = w_rel;
                            self.snapshot_guest_aliases(reg, cg);
                            self.cur_op_rel = cur_rel;
                            if self.vreg_in_host(acc, dst_r, cg) {
                                let _ = self.emit_load_fused_alu_to_host(dst_r, fop, base, disp, cg);
                                self.mark_direct_gpr_written(reg);
                                cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
                                return Some(Some(w_idx));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        match op {
            IrOp::Alu { dst, op: aop, lhs, rhs, width, .. } => {
                self.emit_alu_raw(dst, aop, lhs, rhs, width, 0, true, cg);
            }
            IrOp::AluImm { dst, op: aop, lhs, imm, width, .. } => {
                self.emit_alu_imm_raw(dst, aop, lhs, imm, width, 0, true, cg);
            }
            IrOp::LoadFusedAlu { dst, op: fop, acc, base, disp, width, .. } => {
                self.emit_load_fused_alu_raw(dst, fop, acc, base, disp, width, 0, cg);
            }
            _ => return None,
        }
        Some(None)
    }

    fn bind_direct_gpr_result(
        &mut self,
        v: VReg,
        reg: GuestReg,
        w_rel: u32,
        cg: &mut CodegenScratch,
    ) {
        if cg.get_last_use(v, self.block_gen) > w_rel {
            cg.set_vloc(v, VLoc::GuestAlias { reg }, self.block_gen);
            cg.record_guest_alias(v, reg);
        } else {
            cg.set_vloc(v, VLoc::Unassigned, self.block_gen);
        }
    }

    fn try_emit_direct_write_gpr(
        &mut self,
        idx: usize,
        end: usize,
        cg: &mut CodegenScratch,
    ) -> Option<usize> {
        let start = self.block_ops_start;
        let cur_rel = (idx - start) as u32;
        let op = self.ir.ops[idx];

        // Post-index load pattern emitted by `lift.rs`:
        //   AluImm (Add|Sub, wb_base, wb_imm, no flags) -> wb_v
        //   Load   (ld_base == wb_base, disp, width != W64) -> ld_v
        //   WriteGuestGpr (wb_reg, wb_v)
        //   WriteGuestGpr (ld_reg, ld_v)
        // Emit the load straight into `ld_r`, then update `wb_r` in place.
        if let IrOp::AluImm {
            dst: wb_v,
            op: wb_op @ (AluOp::Add | AluOp::Sub),
            lhs: wb_base,
            imm: wb_imm,
            width: IrWidth::W32,
            set_flags,
        } = op
        {
            if set_flags.is_empty() && wb_v.is_some() {
                if let Some(i_ld) = self.next_non_nop(idx + 1, end) {
                    if let IrOp::Load {
                        dst: ld_v,
                        base: ld_base,
                        disp: ld_disp,
                        width,
                        signed,
                        big_endian,
                        ..
                    } = self.ir.ops[i_ld]
                    {
                        if width != IrWidth::W64 && ld_v.is_some() && ld_base == wb_base {
                            if let Some(i_wb) = self.next_non_nop(i_ld + 1, end) {
                                if let Some(i_dw) = self.next_non_nop(i_wb + 1, end) {
                                    if let (
                                        IrOp::WriteGuestGpr { reg: wb_reg, src: wb_src },
                                        IrOp::WriteGuestGpr { reg: ld_reg, src: ld_src },
                                    ) = (self.ir.ops[i_wb], self.ir.ops[i_dw])
                                    {
                                        if wb_src == wb_v && ld_src == ld_v && wb_reg != ld_reg {
                                            if let (Some(wb_r), Some(ld_r)) = (
                                                self.direct_gpr_host(wb_reg),
                                                self.direct_gpr_host(ld_reg),
                                            ) {
                                                let base_aliases_ld = matches!(
                                                    cg.get_vloc(wb_base, self.block_gen),
                                                    VLoc::GuestAlias { reg } if reg == ld_reg
                                                );
                                                if wb_r != ld_r
                                                    && !base_aliases_ld
                                                    && !self.vreg_in_host(wb_base, ld_r, cg)
                                                {
                                                    let wb_rel = (i_wb - start) as u32;
                                                    let ld_rel = (i_dw - start) as u32;
                                                    self.cur_op_rel = ld_rel;
                                                    self.snapshot_guest_aliases(ld_reg, cg);
                                                    self.cur_op_rel = cur_rel;
                                                    self.emit_load_into(
                                                        ld_r, ld_base, ld_disp, width, signed,
                                                        big_endian, cg,
                                                    );
                                                    self.mark_direct_gpr_written(ld_reg);
                                                    self.cur_op_rel = wb_rel;
                                                    self.snapshot_guest_aliases(wb_reg, cg);
                                                    self.cur_op_rel = cur_rel;
                                                    let _ = self.emit_alu_imm_to_host(
                                                        wb_r, wb_op, wb_base, wb_imm, false, cg,
                                                    );
                                                    self.mark_direct_gpr_written(wb_reg);
                                                    self.bind_direct_gpr_result(
                                                        wb_v, wb_reg, wb_rel, cg,
                                                    );
                                                    self.bind_direct_gpr_result(
                                                        ld_v, ld_reg, ld_rel, cg,
                                                    );
                                                    return Some(i_dw + 1);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let w_idx = self.next_non_nop(idx + 1, end)?;
        let IrOp::WriteGuestGpr { reg, src } = self.ir.ops[w_idx] else {
            return None;
        };
        let dst_r = self.direct_gpr_host(reg)?;
        let w_rel = (w_idx - start) as u32;

        match op {
            IrOp::Alu { dst, op: aop, lhs, rhs, width: IrWidth::W32, set_flags }
                if dst.is_some() && src == dst =>
            {
                if aop.is_compare() {
                    return None;
                }
                let flag_clobber = if set_flags.is_empty() {
                    0
                } else {
                    flag_pack_clobber_mask(set_flags, false)
                };
                if (flag_clobber & (1u32 << dst_r)) != 0 {
                    return None;
                }
                self.cur_op_rel = w_rel;
                self.snapshot_guest_aliases(reg, cg);
                self.cur_op_rel = cur_rel;
                if !set_flags.is_empty() {
                    self.vacate_temps(flag_clobber, cg);
                    self.invalidate_gpr_mask(flag_clobber & !(1 << RAX));
                }
                let kind = self.emit_alu_to_host(dst_r, aop, lhs, rhs, !set_flags.is_empty(), cg)?;
                if !set_flags.is_empty() {
                    self.pack_flags_from_kind(kind, set_flags);
                }
                self.mark_direct_gpr_written(reg);
                self.bind_direct_gpr_result(dst, reg, w_rel, cg);
                Some(w_idx + 1)
            }
            IrOp::AluImm { dst, op: aop, lhs, imm, width: IrWidth::W32, set_flags }
                if dst.is_some() && src == dst =>
            {
                if aop.is_compare() {
                    return None;
                }
                let flag_clobber = if set_flags.is_empty() {
                    0
                } else {
                    flag_pack_clobber_mask(set_flags, false)
                };
                if (flag_clobber & (1u32 << dst_r)) != 0 {
                    return None;
                }
                self.cur_op_rel = w_rel;
                self.snapshot_guest_aliases(reg, cg);
                self.cur_op_rel = cur_rel;
                if !set_flags.is_empty() {
                    self.vacate_temps(flag_clobber, cg);
                    self.invalidate_gpr_mask(flag_clobber & !(1 << RAX));
                }
                let kind =
                    self.emit_alu_imm_to_host(dst_r, aop, lhs, imm, !set_flags.is_empty(), cg)?;
                if !set_flags.is_empty() {
                    self.pack_flags_from_kind(kind, set_flags);
                }
                self.mark_direct_gpr_written(reg);
                self.bind_direct_gpr_result(dst, reg, w_rel, cg);
                Some(w_idx + 1)
            }
            IrOp::Load { dst, base, disp, width, signed, big_endian, .. }
                if dst.is_some() && src == dst && width != IrWidth::W64 =>
            {
                self.cur_op_rel = w_rel;
                self.snapshot_guest_aliases(reg, cg);
                self.cur_op_rel = cur_rel;
                self.emit_load_into(dst_r, base, disp, width, signed, big_endian, cg);
                self.mark_direct_gpr_written(reg);
                self.bind_direct_gpr_result(dst, reg, w_rel, cg);
                Some(w_idx + 1)
            }
            IrOp::LoadFusedAlu { dst, op: fop, acc, base, disp, width: IrWidth::W32, set_flags }
                if dst.is_some()
                    && src == dst
                    && fop != FusedAluOp::Cmp
                    && self.options.memory_mode == (MemoryMode::Fastmem { mask: None }) =>
            {
                let flag_clobber = if set_flags.is_empty() {
                    0
                } else {
                    flag_pack_clobber_mask(set_flags, false)
                };
                if (flag_clobber & (1u32 << dst_r)) != 0 || !self.vreg_in_host(acc, dst_r, cg) {
                    return None;
                }
                self.cur_op_rel = w_rel;
                self.snapshot_guest_aliases(reg, cg);
                self.cur_op_rel = cur_rel;
                if !self.vreg_in_host(acc, dst_r, cg) {
                    return None;
                }
                if !set_flags.is_empty() {
                    self.vacate_temps(flag_clobber, cg);
                    self.invalidate_gpr_mask(flag_clobber & !(1 << RAX));
                }
                let kind = self.emit_load_fused_alu_to_host(dst_r, fop, base, disp, cg);
                if !set_flags.is_empty() {
                    self.pack_flags_from_kind(kind, set_flags);
                }
                self.mark_direct_gpr_written(reg);
                self.bind_direct_gpr_result(dst, reg, w_rel, cg);
                Some(w_idx + 1)
            }
            _ => None,
        }
    }

    fn emit_fallthrough_jump(&mut self, b_idx: usize, target_blk: u32, preload: bool) {
        if target_blk as usize != b_idx + 1 {
            let p = self.buf.jmp_rel32();
            self.block_patches.push(BlockPatch {
                disp_pos: p,
                target_block: target_blk,
                preload,
            });
        }
    }

    fn next_op_flushes_gprs(&self, idx: usize, end: usize) -> bool {
        let Some(next_i) = self.next_non_nop(idx + 1, end) else {
            return true;
        };
        matches!(
            self.ir.ops[next_i],
            IrOp::CallDirect { .. }
                | IrOp::CallIndirect { .. }
                | IrOp::TailJumpDirect { .. }
                | IrOp::JumpIndirect { .. }
                | IrOp::ResetJumpIndirect { .. }
                | IrOp::Yield { .. }
                | IrOp::Return { .. }
                | IrOp::Branch { .. }
                | IrOp::BranchCond { .. }
                | IrOp::BranchZero { .. }
                | IrOp::Svc { .. }
                | IrOp::Interpret { .. }
        )
    }

    /// Emits a coalesced unmasked `Fastmem` `W32` load or store burst (≥ 2 contiguous ops off
    /// the same `base` with `0 <= disp <= 4092`), computing `lea rdx, [r12 + base]` once and
    /// coalescing adjacent unpinned GPR pairs to 64-bit `mov`s.
    fn try_emit_fastmem_burst(
        &mut self,
        idx: usize,
        end: usize,
        cg: &mut CodegenScratch,
    ) -> Option<usize> {
        if (self.locked_gpr_mask & ((1u32 << RAX) | (1u32 << RDX))) != 0 {
            return None;
        }
        match self.ir.ops[idx] {
            IrOp::Store { base, disp, width: IrWidth::W32, big_endian: false, .. }
                if (0..=4092).contains(&disp) =>
            {
                let mut ops: Vec<(i32, VReg)> = Vec::new();
                let mut k = idx;
                while k < end {
                    match self.ir.ops[k] {
                        IrOp::Store {
                            base: b2,
                            disp: d2,
                            src,
                            width: IrWidth::W32,
                            big_endian: false,
                            ..
                        } if b2 == base && (0..=4092).contains(&d2) => {
                            let loc = cg.get_vloc(src, self.block_gen);
                            if matches!(loc, VLoc::Temp(h) if h == RAX || h == RDX) {
                                break;
                            }
                            if !matches!(
                                loc,
                                VLoc::Const { .. }
                                    | VLoc::GuestAlias { .. }
                                    | VLoc::Spill { .. }
                                    | VLoc::Temp(_)
                            ) {
                                break;
                            }
                            ops.push((d2, src));
                            k += 1;
                        }
                        IrOp::Nop => k += 1,
                        IrOp::ReadGuestGpr { dst, reg } if !ops.is_empty() => {
                            cg.set_vloc(dst, VLoc::GuestAlias { reg }, self.block_gen);
                            cg.record_guest_alias(dst, reg);
                            k += 1;
                        }
                        _ => break,
                    }
                }
                if ops.len() < 2 {
                    return None;
                }
                self.vacate_temps((1 << RAX) | (1 << RDX), cg);
                let mut flush_mask = 0u32;
                for &(_, src) in &ops {
                    if let VLoc::GuestAlias { reg } = cg.get_vloc(src, self.block_gen) {
                        if let Some(h) = self.gpr_cache.lookup(reg) {
                            if self.gpr_cache.pinned_host(reg).is_none() {
                                flush_mask |= 1u32 << h;
                            }
                        }
                    }
                }
                self.invalidate_gpr_mask((1 << RDX) | flush_mask);
                self.load_vreg_into(RAX, base, IrWidth::W32, cg);
                self.buf.lea_r64_sib(RDX, R12, RAX, 1, 0);

                let mut i = 0usize;
                while i < ops.len() {
                    let (d1, s1) = ops[i];
                    if i + 1 < ops.len() {
                        let (d2, s2) = ops[i + 1];
                        if let (VLoc::GuestAlias { reg: g1 }, VLoc::GuestAlias { reg: g2 }) = (
                            cg.get_vloc(s1, self.block_gen),
                            cg.get_vloc(s2, self.block_gen),
                        ) {
                            if g1.0 < 15
                                && g2.0 == g1.0 + 1
                                && self.gpr_cache.pinned_host(g1).is_none()
                                && self.gpr_cache.pinned_host(g2).is_none()
                                && d2 == d1 + 4
                            {
                                self.buf.ldr_r64_mem(
                                    RAX,
                                    RBX,
                                    (self.abi.ctx_r0 as i32) + (g1.0 as i32) * 4,
                                );
                                self.buf.str_r64_mem(RAX, RDX, d1);
                                i += 2;
                                continue;
                            }
                        }
                    }
                    match cg.get_vloc(s1, self.block_gen) {
                        VLoc::Const { val, .. } => {
                            self.buf.mov_r32_imm32(RAX, val as u32);
                            self.buf.str_r32_mem(RAX, RDX, d1);
                        }
                        VLoc::GuestAlias { reg } => {
                            if let Some(h) = self.gpr_cache.lookup(reg) {
                                self.buf.str_r32_mem(h, RDX, d1);
                            } else {
                                self.load_guest_from_backing(RAX, reg);
                                self.buf.str_r32_mem(RAX, RDX, d1);
                            }
                        }
                        VLoc::Spill { slot, .. } => {
                            self.load_spill_r32(RAX, slot);
                            self.buf.str_r32_mem(RAX, RDX, d1);
                        }
                        VLoc::Temp(h) => {
                            self.buf.str_r32_mem(h, RDX, d1);
                        }
                        _ => unreachable!(),
                    }
                    i += 1;
                }
                Some(k)
            }
            IrOp::Load { base, disp, width: IrWidth::W32, signed: false, big_endian: false, .. }
                if (0..=4092).contains(&disp) =>
            {
                let mut ops: Vec<(i32, VReg, GuestReg, u32)> = Vec::new();
                let mut k = idx;
                while k < end {
                    let cur_k = k;
                    let IrOp::Load {
                        dst,
                        base: b2,
                        disp: d2,
                        width: IrWidth::W32,
                        signed: false,
                        big_endian: false,
                        ..
                    } = self.ir.ops[k]
                    else {
                        if matches!(self.ir.ops[k], IrOp::Nop) && !ops.is_empty() {
                            k += 1;
                            continue;
                        }
                        break;
                    };
                    if b2 != base || !(0..=4092).contains(&d2) {
                        break;
                    }
                    let Some(w_idx) = self.next_non_nop(cur_k + 1, end) else {
                        break;
                    };
                    let IrOp::WriteGuestGpr { reg, src } = self.ir.ops[w_idx] else {
                        break;
                    };
                    let w_rel = (w_idx - self.block_ops_start) as u32;
                    if src != dst || cg.get_last_use(dst, self.block_gen) > w_rel || reg.0 >= 16 {
                        break;
                    }
                    ops.push((d2, dst, reg, w_rel));
                    k = w_idx + 1;
                }
                if ops.len() < 2 {
                    return None;
                }
                for &(_, _, reg, w_rel) in &ops {
                    self.cur_op_rel = w_rel;
                    self.snapshot_guest_aliases(reg, cg);
                    if reg.0 == 14 {
                        self.last_r14_const = None;
                    }
                }
                self.cur_op_rel = (idx - self.block_ops_start) as u32;
                self.vacate_temps((1 << RAX) | (1 << RDX), cg);
                let mut inv_mask = 1u32 << RDX;
                for &(_, _, reg, _) in &ops {
                    if self.gpr_cache.pinned_host(reg).is_none() {
                        if let Some(h) = self.gpr_cache.lookup(reg) {
                            inv_mask |= 1u32 << h;
                        }
                    }
                }
                self.invalidate_gpr_mask(inv_mask);
                self.load_vreg_into(RAX, base, IrWidth::W32, cg);
                self.buf.lea_r64_sib(RDX, R12, RAX, 1, 0);

                let mut i = 0usize;
                while i < ops.len() {
                    let (d1, dst1, g1, _) = ops[i];
                    if i + 1 < ops.len() {
                        let (d2, dst2, g2, _) = ops[i + 1];
                        if g1.0 < 15
                            && g2.0 == g1.0 + 1
                            && self.gpr_cache.pinned_host(g1).is_none()
                            && self.gpr_cache.pinned_host(g2).is_none()
                            && d2 == d1 + 4
                        {
                            self.buf.ldr_r64_mem(RAX, RDX, d1);
                            self.buf.str_r64_mem(
                                RAX,
                                RBX,
                                (self.abi.ctx_r0 as i32) + (g1.0 as i32) * 4,
                            );
                            cg.set_vloc(dst1, VLoc::Unassigned, self.block_gen);
                            cg.set_vloc(dst2, VLoc::Unassigned, self.block_gen);
                            i += 2;
                            continue;
                        }
                    }
                    if let Some(p) = self.gpr_cache.pinned_host(g1) {
                        self.buf.ldr_r32_mem(p, RDX, d1);
                    } else {
                        self.buf.ldr_r32_mem(RAX, RDX, d1);
                        self.store_guest_to_backing(g1, RAX);
                    }
                    cg.set_vloc(dst1, VLoc::Unassigned, self.block_gen);
                    i += 1;
                }
                Some(k)
            }
            _ => None,
        }
    }

    fn emit_op(&mut self, b_idx: usize, op: IrOp, cg: &mut CodegenScratch) {
        match op {
            IrOp::Nop => {}
            IrOp::ReadGuestGpr { dst, reg } => {
                cg.set_vloc(dst, VLoc::GuestAlias { reg }, self.block_gen);
                cg.record_guest_alias(dst, reg);
            }
            IrOp::WriteGuestGpr { reg, src } => {
                self.snapshot_guest_aliases(reg, cg);
                if reg.0 == 14 {
                    self.last_r14_const = match cg.get_vloc(src, self.block_gen) {
                        VLoc::Const { val, .. } => Some(val as u32),
                        _ => None,
                    };
                }
                let (s_reg, owned) = self.read_vreg(src, IrWidth::W32, 0, cg);
                self.write_guest_gpr_from(reg, s_reg, 0);
                if owned {
                    self.free_temp_gpr(s_reg);
                }
            }
            IrOp::ReadGuestFp { dst, reg, double } => {
                cg.set_vloc(dst, VLoc::FpAlias { reg, double }, self.block_gen);
                cg.record_fp_alias(dst, reg, double);
            }
            IrOp::WriteGuestFp { reg, src, double } => {
                if self.vfp_ptr_reg.is_none() {
                    self.vacate_temps(1 << RAX, cg);
                }
                self.snapshot_fp_aliases(reg, double, cg);
                let x_src = self.read_fp_xmm(src, double, XMM0, 0, cg);
                let x_dst = self.vfp_write(VfpReg::from_parts(reg, double), 1u16 << x_src);
                if x_dst != x_src {
                    self.buf.movaps_xmm_xmm(x_dst, x_src);
                }
            }
            IrOp::ReadGuestFlags { dst } => {
                let r = self.alloc_temp_or_spill(0, cg);
                self.buf.mov_r32_r32(r, R15);
                self.bind_def_temp(dst, r, IrWidth::W32, cg);
            }
            IrOp::WriteGuestFlags { src, mask } => {
                if mask.is_empty() {
                    return;
                }
                let bit_mask = flag_mask_bits(mask);
                if mask == FlagMask::NZCV {
                    let (s, owned) = self.read_vreg(src, IrWidth::W32, 0, cg);
                    self.buf.mov_r32_r32(R15, s);
                    self.buf.alu_r32_imm32(X64Alu::And, R15, 0xF000_0000u32 as i32);
                    if owned {
                        self.free_temp_gpr(s);
                    }
                } else {
                    self.vacate_temps(1 << RAX, cg);
                    self.load_vreg_into(RAX, src, IrWidth::W32, cg);
                    self.buf.alu_r32_imm32(X64Alu::And, RAX, bit_mask as i32);
                    self.buf.alu_r32_imm32(X64Alu::And, R15, (!bit_mask & 0xF000_0000) as i32);
                    self.buf.alu_r32_r32(X64Alu::Or, R15, RAX);
                }
            }
            IrOp::ReadGuestQ { dst } => {
                let r = self.alloc_temp_or_spill(0, cg);
                self.buf.ldr_u8_mem(r, RBX, arm32_offsets::CTX_Q as i32);
                self.bind_def_temp(dst, r, IrWidth::W32, cg);
            }
            IrOp::WriteGuestQ { src } => {
                self.vacate_temps(1 << RAX, cg);
                self.load_vreg_into(RAX, src, IrWidth::W32, cg);
                self.buf.alu_r32_imm32(X64Alu::And, RAX, 1);
                self.buf.str_r8_mem(RAX, RBX, arm32_offsets::CTX_Q as i32);
            }
            IrOp::ReadGuestGe { dst } => {
                let r = self.alloc_temp_or_spill(0, cg);
                self.buf.ldr_u8_mem(r, RBX, arm32_offsets::CTX_GE as i32);
                self.bind_def_temp(dst, r, IrWidth::W32, cg);
            }
            IrOp::WriteGuestGe { src } => {
                self.vacate_temps(1 << RAX, cg);
                self.load_vreg_into(RAX, src, IrWidth::W32, cg);
                self.buf.alu_r32_imm32(X64Alu::And, RAX, 0xF);
                self.buf.str_r8_mem(RAX, RBX, arm32_offsets::CTX_GE as i32);
            }
            IrOp::ReadGuestTls { dst } => {
                let r = self.alloc_temp_or_spill(0, cg);
                self.buf.ldr_r32_mem(r, RBX, arm32_offsets::CTX_TLS as i32);
                self.bind_def_temp(dst, r, IrWidth::W32, cg);
            }
            IrOp::ReadGuestFpscr { dst } => {
                let r = self.alloc_temp_or_spill(0, cg);
                self.buf.ldr_r64_mem(r, RBX, self.abi.ctx_fpscr as i32);
                self.buf.ldr_r32_mem(r, r, 0);
                self.bind_def_temp(dst, r, IrWidth::W32, cg);
            }
            IrOp::WriteGuestFpscr { src } => {
                self.vacate_temps((1 << RAX) | (1 << RCX) | (1 << RDX) | (1 << R10), cg);
                self.invalidate_gpr_mask((1 << RCX) | (1 << RDX) | (1 << R10));
                self.load_vreg_into(RAX, src, IrWidth::W32, cg);
                self.buf.ldr_r64_mem(RCX, RBX, self.abi.ctx_fpscr as i32);
                self.buf.str_r32_mem(RAX, RCX, 0);
                emit_sync_mxcsr_from_eax_for(&mut self.buf, self.abi);
            }
            IrOp::WriteGuestThumb { thumb } => {
                if self.abi.has_thumb {
                    self.thumb_known_arm = !thumb;
                    self.buf.str_imm8_mem(RBX, self.abi.ctx_thumb as i32, thumb as u8);
                }
            }
            IrOp::Const { dst, val, width } => {
                cg.set_vloc(dst, VLoc::Const { val: val & width.mask(), width }, self.block_gen);
            }
            IrOp::Copy { dst, src, width } => {
                let sloc = cg.get_vloc(src, self.block_gen);
                match sloc {
                    VLoc::Const { val, .. } => {
                        cg.set_vloc(dst, VLoc::Const { val: val & width.mask(), width }, self.block_gen);
                    }
                    VLoc::FpAlias { reg, double } => {
                        cg.set_vloc(dst, VLoc::FpAlias { reg, double }, self.block_gen);
                        cg.record_fp_alias(dst, reg, double);
                    }
                    VLoc::FpTemp { xmm, double } => {
                        cg.set_vloc(dst, VLoc::FpTemp { xmm, double }, self.block_gen);
                    }
                    VLoc::Temp(h)
                        if cg.get_last_use(src, self.block_gen) <= self.cur_op_rel
                            && matches!(width, IrWidth::W32 | IrWidth::W64) =>
                    {
                        if width == IrWidth::W32 {
                            self.buf.mov_r32_r32(h, h);
                        }
                        if cg.temp_vreg[h as usize] == src.0 {
                            cg.temp_vreg[h as usize] = u32::MAX;
                        }
                        cg.set_vloc(src, VLoc::Unassigned, self.block_gen);
                        self.bind_def_temp(dst, h, width, cg);
                    }
                    _ => {
                        let (r, reused) = self.load_vreg_owned_opt(src, width, 0, true, cg);
                        if !reused && matches!(width, IrWidth::W32 | IrWidth::W64) {
                            // `load_vreg_owned_opt` already zero-extended W32 via `mov r32, ...`.
                        } else {
                            mask_to_width(&mut self.buf, r, width);
                        }
                        self.bind_def_temp(dst, r, width, cg);
                    }
                }
            }
            IrOp::Select { dst, cond, true_val, false_val, width } => {
                if cond == IrCond::Al || true_val == false_val {
                    let r = self.load_vreg_owned(true_val, width, 0, cg);
                    self.bind_def_temp(dst, r, width, cg);
                    return;
                }
                self.vacate_temps(1 << RAX, cg);
                let f_reg = self.load_vreg_owned(false_val, width, 1 << RAX, cg);
                let (t_reg, t_owned) = self.read_vreg(true_val, width, (1 << RAX) | (1 << f_reg), cg);
                let x86_cc = self.emit_cond_test(cond);
                if width == IrWidth::W64 {
                    self.buf.cmovcc_r64_r64(x86_cc, f_reg, t_reg);
                } else {
                    self.buf.cmovcc_r32_r32(x86_cc, f_reg, t_reg);
                }
                if t_owned {
                    self.free_temp_gpr(t_reg);
                }
                self.bind_def_temp(dst, f_reg, width, cg);
            }
            IrOp::Alu { dst, op: aop, lhs, rhs, width, set_flags } => {
                let flag_clobber = if set_flags.is_empty() {
                    0
                } else {
                    let m = flag_pack_clobber_mask(set_flags, false);
                    self.vacate_temps(m, cg);
                    self.invalidate_gpr_mask(m & !(1 << RAX));
                    m
                };
                let kind = self.emit_alu_raw(
                    dst,
                    aop,
                    lhs,
                    rhs,
                    width,
                    flag_clobber,
                    !set_flags.is_empty(),
                    cg,
                );
                if !set_flags.is_empty() {
                    self.pack_flags_from_kind(kind, set_flags);
                }
            }
            IrOp::AluImm { dst, op: aop, lhs, imm, width, set_flags } => {
                let flag_clobber = if set_flags.is_empty() {
                    0
                } else {
                    let m = flag_pack_clobber_mask(set_flags, false);
                    self.vacate_temps(m, cg);
                    self.invalidate_gpr_mask(m & !(1 << RAX));
                    m
                };
                let kind = self.emit_alu_imm_raw(
                    dst,
                    aop,
                    lhs,
                    imm,
                    width,
                    flag_clobber,
                    !set_flags.is_empty(),
                    cg,
                );
                if !set_flags.is_empty() {
                    self.pack_flags_from_kind(kind, set_flags);
                }
            }
            IrOp::MulWide { dst_lo, dst_hi, lhs, rhs, acc_lo, acc_hi, signed, set_flags } => {
                self.emit_mul_wide(dst_lo, dst_hi, lhs, rhs, acc_lo, acc_hi, signed, set_flags, cg);
            }
            IrOp::Div { dst_q, dst_r, lhs, rhs, signed, width } => {
                self.emit_div(dst_q, dst_r, lhs, rhs, signed, width, cg);
            }
            IrOp::Shift { dst, kind, src, amount, width, set_flags } => {
                self.emit_shift(dst, kind, src, amount, width, set_flags, cg);
            }
            IrOp::ShiftImm { dst, kind, src, amount, width, set_flags } => {
                self.emit_shift_imm(dst, kind, src, amount, width, set_flags, cg);
            }
            IrOp::ShiftCarry { dst, kind, src, amount, width, set_flags } => {
                self.emit_shift_carry(dst, kind, src, amount, width, set_flags, cg);
            }
            IrOp::Rrx { dst, src, width, set_flags } => {
                self.emit_rrx(dst, src, width, set_flags, cg);
            }
            IrOp::Clz { dst, src, width } => {
                self.emit_clz(dst, src, width, cg);
            }
            IrOp::Bswap { dst, src, width } => {
                let r = self.load_vreg_owned(src, width, 0, cg);
                match width {
                    IrWidth::W64 => self.buf.bswap_r64(r),
                    IrWidth::W32 => self.buf.bswap_r32(r),
                    IrWidth::W16 => {
                        self.buf.bswap_r32(r);
                        self.buf.shift_r32_imm(ShiftOp::Shr, r, 16);
                    }
                    IrWidth::W8 => self.buf.movzx_r32_r8(r, r),
                }
                self.bind_def_temp(dst, r, width, cg);
            }
            IrOp::Rev16 { dst, src } => {
                let r = self.load_vreg_owned(src, IrWidth::W32, 0, cg);
                self.buf.bswap_r32(r);
                self.buf.shift_r32_imm(ShiftOp::Ror, r, 16);
                self.bind_def_temp(dst, r, IrWidth::W32, cg);
            }
            IrOp::RevSh { dst, src } => {
                let r = self.load_vreg_owned(src, IrWidth::W32, 0, cg);
                self.buf.bswap_r32(r);
                self.buf.shift_r32_imm(ShiftOp::Sar, r, 16);
                self.bind_def_temp(dst, r, IrWidth::W32, cg);
            }
            IrOp::Extend { dst, src, from, to, signed } => {
                let r = self.load_vreg_owned(src, from, 0, cg);
                match (from, to, signed) {
                    (IrWidth::W8, _, true) => {
                        self.buf.movsx_r32_r8(r, r);
                        if to == IrWidth::W64 {
                            self.buf.movsxd_r64_r32(r, r);
                        }
                    }
                    (IrWidth::W8, _, false) => self.buf.movzx_r32_r8(r, r),
                    (IrWidth::W16, _, true) => {
                        self.buf.movsx_r32_r16(r, r);
                        if to == IrWidth::W64 {
                            self.buf.movsxd_r64_r32(r, r);
                        }
                    }
                    (IrWidth::W16, _, false) => self.buf.movzx_r32_r16(r, r),
                    (IrWidth::W32, IrWidth::W64, true) => self.buf.movsxd_r64_r32(r, r),
                    (IrWidth::W32, IrWidth::W64, false) => self.buf.mov_r32_r32(r, r),
                    (_, IrWidth::W8, _) => self.buf.movzx_r32_r8(r, r),
                    (_, IrWidth::W16, _) => self.buf.movzx_r32_r16(r, r),
                    (_, IrWidth::W32, _) => self.buf.mov_r32_r32(r, r),
                    (IrWidth::W64, IrWidth::W64, _) => {}
                }
                self.bind_def_temp(dst, r, to, cg);
            }
            IrOp::BitExtract { dst, src, lsb, width, signed } => {
                let r = self.load_vreg_owned(src, IrWidth::W64, 0, cg);
                if signed {
                    let shl = 64u8.saturating_sub(lsb + width);
                    let sar = 64u8.saturating_sub(width);
                    self.buf.shift_r64_imm(ShiftOp::Shl, r, shl);
                    self.buf.shift_r64_imm(ShiftOp::Sar, r, sar);
                } else {
                    if lsb > 0 {
                        self.buf.shift_r64_imm(ShiftOp::Shr, r, lsb);
                    }
                    if width < 64 {
                        let mask = (1u64 << width) - 1;
                        if mask <= i32::MAX as u64 {
                            self.buf.alu_r64_imm32(X64Alu::And, r, mask as i32);
                        } else if mask <= u32::MAX as u64 {
                            self.buf.mov_r32_r32(r, r);
                        } else {
                            let tmp = self.alloc_temp_or_spill(1 << r, cg);
                            self.buf.mov_r64_imm64(tmp, mask);
                            self.buf.alu_r64_r64(X64Alu::And, r, tmp);
                            self.free_temp_gpr(tmp);
                        }
                    }
                }
                self.bind_def_temp(dst, r, IrWidth::W64, cg);
            }
            IrOp::BitInsert { dst, dst_in, src, lsb, width } => {
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    ((1u64 << width) - 1) << lsb
                };
                let r_dst = self
                    .load_vreg_owned_opt(dst_in, IrWidth::W64, 0, dst_in != src, cg)
                    .0;
                let r_src = self.load_vreg_owned(src, IrWidth::W64, 1 << r_dst, cg);
                let r_m = self.alloc_temp_or_spill((1 << r_dst) | (1 << r_src), cg);
                if lsb > 0 {
                    self.buf.shift_r64_imm(ShiftOp::Shl, r_src, lsb);
                }
                self.buf.mov_r64_imm64(r_m, mask);
                self.buf.alu_r64_r64(X64Alu::And, r_src, r_m);
                self.buf.mov_r64_imm64(r_m, !mask);
                self.buf.alu_r64_r64(X64Alu::And, r_dst, r_m);
                self.buf.alu_r64_r64(X64Alu::Or, r_dst, r_src);
                self.free_temp_gpr(r_m);
                self.free_temp_gpr(r_src);
                self.bind_def_temp(dst, r_dst, IrWidth::W64, cg);
            }
            IrOp::Saturate { dst, op: sop, lhs, rhs, width_bits } => {
                self.emit_saturate_op(dst, sop, lhs, rhs, width_bits, cg);
            }
            IrOp::Pkh { dst, lhs, rhs, tb, shift } => {
                self.vacate_temps((1 << RAX) | (1 << RCX), cg);
                self.invalidate_gpr_mask(1 << RCX);
                self.load_vreg_into(RAX, lhs, IrWidth::W32, cg);
                self.load_vreg_into(RCX, rhs, IrWidth::W32, cg);
                if tb {
                    let s = if shift == 0 { 31 } else { shift };
                    self.buf.shift_r32_imm(ShiftOp::Sar, RCX, s);
                    self.buf.movzx_r32_r16(RCX, RCX);
                    self.buf.alu_r32_imm32(X64Alu::And, RAX, 0xFFFF_0000u32 as i32);
                    self.buf.alu_r32_r32(X64Alu::Or, RAX, RCX);
                } else {
                    self.buf.movzx_r32_r16(RAX, RAX);
                    if shift != 0 {
                        self.buf.shift_r32_imm(ShiftOp::Shl, RCX, shift);
                    }
                    self.buf.alu_r32_imm32(X64Alu::And, RCX, 0xFFFF_0000u32 as i32);
                    self.buf.alu_r32_r32(X64Alu::Or, RAX, RCX);
                }
                self.bind_def_temp(dst, RAX, IrWidth::W32, cg);
            }
            IrOp::SetCarry { val } => {
                if val {
                    self.buf.alu_r32_imm32(X64Alu::Or, R15, 0x2000_0000);
                } else {
                    self.buf.alu_r32_imm32(X64Alu::And, R15, !0x2000_0000u32 as i32);
                }
            }
            IrOp::Load { dst, base, disp, width, signed, big_endian, .. } => {
                self.emit_load(dst, base, disp, width, signed, big_endian, cg);
            }
            IrOp::Store { base, disp, src, width, big_endian, .. } => {
                self.emit_store(base, disp, src, width, big_endian, cg);
            }
            IrOp::LoadFusedAlu { dst, op: fop, acc, base, disp, width, set_flags } => {
                let flag_clobber = if set_flags.is_empty() {
                    0
                } else {
                    let m = flag_pack_clobber_mask(set_flags, false);
                    self.vacate_temps(m, cg);
                    self.invalidate_gpr_mask(m & !(1 << RAX));
                    m
                };
                let kind =
                    self.emit_load_fused_alu_raw(dst, fop, acc, base, disp, width, flag_clobber, cg);
                if !set_flags.is_empty() {
                    self.pack_flags_from_kind(kind, set_flags);
                }
            }
            IrOp::LoadFp { dst, base, disp, double, big_endian, .. } => {
                self.emit_load_fp(dst, base, disp, double, big_endian, cg);
            }
            IrOp::StoreFp { base, disp, src, double, big_endian, .. } => {
                self.emit_store_fp(base, disp, src, double, big_endian, cg);
            }
            IrOp::PpcPsqLoad { dst0, dst1, base, disp, w, gqr_idx } => {
                self.emit_ppc_psq_load(dst0, dst1, base, disp, w, gqr_idx, cg);
            }
            IrOp::PpcPsqStore { src0, src1, base, disp, w, gqr_idx } => {
                self.emit_ppc_psq_store(src0, src1, base, disp, w, gqr_idx, cg);
            }
            IrOp::FpBin { dst, op: fop, lhs, rhs, double } => {
                let x_l = self.read_fp_xmm(lhs, double, XMM0, 0, cg);
                let x_r = self.read_fp_xmm(rhs, double, XMM1, 1u16 << x_l, cg);
                // Always preserve exact operand order `(lhs, rhs)` for NaN payload propagation!
                if x_l != XMM0 {
                    self.buf.movaps_xmm_xmm(XMM0, x_l);
                }
                match (fop, double) {
                    (FpBinOp::Add, false) => self.buf.addss(XMM0, x_r),
                    (FpBinOp::Add, true) => self.buf.addsd(XMM0, x_r),
                    (FpBinOp::Sub, false) => self.buf.subss(XMM0, x_r),
                    (FpBinOp::Sub, true) => self.buf.subsd(XMM0, x_r),
                    (FpBinOp::Mul, false) => self.buf.mulss(XMM0, x_r),
                    (FpBinOp::Mul, true) => self.buf.mulsd(XMM0, x_r),
                    (FpBinOp::Div, false) => self.buf.divss(XMM0, x_r),
                    (FpBinOp::Div, true) => self.buf.divsd(XMM0, x_r),
                    (FpBinOp::NMul, false) => {
                        self.buf.mulss(XMM0, x_r);
                        self.vacate_temps(1 << RCX, cg);
                        self.invalidate_gpr_mask(1 << RCX);
                        self.emit_fp_negate(false, XMM0);
                    }
                    (FpBinOp::NMul, true) => {
                        self.buf.mulsd(XMM0, x_r);
                        self.vacate_temps(1 << RCX, cg);
                        self.invalidate_gpr_mask(1 << RCX);
                        self.emit_fp_negate(true, XMM0);
                    }
                }
                self.bind_fp_temp_or_store(dst, XMM0, double, cg);
            }
            IrOp::FpUnary { dst, op: fop, src, double } => {
                let x_s = self.read_fp_xmm(src, double, XMM0, 0, cg);
                match fop {
                    FpUnaryOp::Mov => {
                        if x_s != XMM0 {
                            self.buf.movaps_xmm_xmm(XMM0, x_s);
                        }
                    }
                    FpUnaryOp::Abs => {
                        if x_s != XMM0 {
                            self.buf.movaps_xmm_xmm(XMM0, x_s);
                        }
                        self.vacate_temps(1 << RCX, cg);
                        self.invalidate_gpr_mask(1 << RCX);
                        if double {
                            self.buf.mov_r64_imm64(RCX, 0x7FFF_FFFF_FFFF_FFFF);
                            self.buf.movq_xmm_r64(XMM2, RCX);
                            self.buf.andpd(XMM0, XMM2);
                        } else {
                            self.buf.mov_r32_imm32(RCX, 0x7FFF_FFFF);
                            self.buf.movd_xmm_r32(XMM2, RCX);
                            self.buf.andps(XMM0, XMM2);
                        }
                    }
                    FpUnaryOp::Neg => {
                        if x_s != XMM0 {
                            self.buf.movaps_xmm_xmm(XMM0, x_s);
                        }
                        self.vacate_temps(1 << RCX, cg);
                        self.invalidate_gpr_mask(1 << RCX);
                        self.emit_fp_negate(double, XMM0);
                    }
                    FpUnaryOp::PpcNeg => {
                        if x_s != XMM0 {
                            self.buf.movaps_xmm_xmm(XMM0, x_s);
                        }
                        self.vacate_temps(1 << RCX, cg);
                        self.invalidate_gpr_mask(1 << RCX);
                        if double {
                            self.buf.ucomisd(XMM0, XMM0);
                        } else {
                            self.buf.ucomiss(XMM0, XMM0);
                        }
                        let j_nan = self.buf.jcc_rel8(cc::P);
                        self.emit_fp_negate(double, XMM0);
                        self.buf.patch_rel8(j_nan, self.buf.pos());
                    }
                    FpUnaryOp::Sqrt => {
                        if double {
                            self.buf.sqrtsd(XMM0, x_s);
                        } else {
                            self.buf.sqrtss(XMM0, x_s);
                        }
                    }
                }
                self.bind_fp_temp_or_store(dst, XMM0, double, cg);
            }
            IrOp::FpMla { dst, op: fop, acc, lhs, rhs, double } => {
                if matches!(fop, FpMlaOp::Fma | FpMlaOp::Fms | FpMlaOp::FmaS | FpMlaOp::FmsS) {
                    let is_single = matches!(fop, FpMlaOp::FmaS | FpMlaOp::FmsS);
                    let sub = matches!(fop, FpMlaOp::Fms | FpMlaOp::FmsS);
                    if self.options.use_x64_fma3 {
                        if is_single {
                            self.vacate_temps((1 << RAX) | (1 << RCX) | (1 << RDX), cg);
                            self.invalidate_gpr_mask((1 << RCX) | (1 << RDX));
                        }
                        let x_l = self.read_fp_xmm(lhs, true, XMM0, 1u16 << XMM2, cg);
                        let x_r = self.read_fp_xmm(
                            rhs,
                            true,
                            XMM1,
                            (1u16 << XMM2) | (1u16 << x_l),
                            cg,
                        );
                        let x_a = self.read_fp_xmm(
                            acc,
                            true,
                            XMM2,
                            (1u16 << x_l) | (1u16 << x_r),
                            cg,
                        );
                        let b_in_rdx = is_single && x_a == XMM2;
                        if b_in_rdx {
                            self.buf.movq_r64_xmm(RDX, XMM2);
                        } else if x_a != XMM2 {
                            self.buf.movaps_xmm_xmm(XMM2, x_a);
                        }
                        if sub {
                            self.buf.vfmsub231sd(XMM2, x_l, x_r);
                        } else {
                            self.buf.vfmadd231sd(XMM2, x_l, x_r);
                        }
                        if is_single {
                            self.buf.movq_r64_xmm(RAX, XMM2);
                            and_eax_imm32(&mut self.buf, 0x1FFF_FFFF);
                            cmp_eax_imm32(&mut self.buf, 0x1000_0000);
                            let j_tie = self.buf.jcc_rel32(cc::E);
                            let resume_pos = self.buf.pos();
                            self.cold_fma.push(ColdFmaTieFix {
                                j_tie,
                                resume_pos,
                                x_l,
                                x_r,
                                x_a,
                                b_in_rdx,
                                sub,
                            });
                            self.buf.cvtsd2ss(XMM2, XMM2);
                            self.buf.cvtss2sd(XMM2, XMM2);
                        }
                        self.bind_fp_temp_or_store(dst, XMM2, true, cg);
                    } else {
                        // Software exact FMA fallback via `StubId::PpcHelper` (`HELPER_SOFT_FMA = 5`).
                        let off = self.abi.soft_fma_args as i32;
                        let x_l = self.read_fp_xmm(lhs, true, XMM0, 0, cg);
                        let x_r = self.read_fp_xmm(rhs, true, XMM1, 1u16 << x_l, cg);
                        let x_a = self.read_fp_xmm(acc, true, XMM2, (1u16 << x_l) | (1u16 << x_r), cg);
                        self.buf.movsd_store(RBX, off, x_l);
                        self.buf.movsd_store(RBX, off + 8, x_r);
                        self.buf.movsd_store(RBX, off + 16, x_a);
                        self.flush_gpr_all();
                        self.vacate_temps(self.stub_clobber_mask(), cg);
                        self.flush_vfp_all();
                        let packed = (5u32 << 29) | (sub as u32) | ((is_single as u32) << 1);
                        self.buf.mov_r32_imm32(R10, 0);
                        self.buf.mov_r32_imm32(R11, 0);
                        self.buf.mov_r32_imm32(RAX, packed);
                        self.stub_call(StubId::PpcHelper);
                        self.buf.movsd_load(XMM0, RBX, off);
                        self.bind_fp_temp_or_store(dst, XMM0, true, cg);
                    }
                    return;
                }
                // Non-FMA rounded product first, then add/sub (matches VFPv2 & `emit_x64`).
                let x_l = self.read_fp_xmm(lhs, double, XMM0, 0, cg);
                let x_r = self.read_fp_xmm(rhs, double, XMM1, 1u16 << x_l, cg);
                if x_l != XMM0 {
                    self.buf.movaps_xmm_xmm(XMM0, x_l);
                }
                if double {
                    self.buf.mulsd(XMM0, x_r);
                } else {
                    self.buf.mulss(XMM0, x_r);
                }
                if matches!(fop, FpMlaOp::NMla) {
                    self.vacate_temps(1 << RCX, cg);
                    self.invalidate_gpr_mask(1 << RCX);
                    self.emit_fp_negate(double, XMM0);
                }
                let x_a = self.read_fp_xmm(acc, double, XMM1, 1u16 << XMM0, cg);
                match fop {
                    FpMlaOp::Mla => {
                        self.buf.movaps_xmm_xmm(XMM2, x_a);
                        if double { self.buf.addsd(XMM2, XMM0); } else { self.buf.addss(XMM2, XMM0); }
                        self.bind_fp_temp_or_store(dst, XMM2, double, cg);
                    }
                    FpMlaOp::Mls => {
                        self.buf.movaps_xmm_xmm(XMM2, x_a);
                        if double { self.buf.subsd(XMM2, XMM0); } else { self.buf.subss(XMM2, XMM0); }
                        self.bind_fp_temp_or_store(dst, XMM2, double, cg);
                    }
                    FpMlaOp::NMla | FpMlaOp::NMls => {
                        if double { self.buf.subsd(XMM0, x_a); } else { self.buf.subss(XMM0, x_a); }
                        self.bind_fp_temp_or_store(dst, XMM0, double, cg);
                    }
                    FpMlaOp::Fma | FpMlaOp::Fms | FpMlaOp::FmaS | FpMlaOp::FmsS => unreachable!(),
                }
            }
            IrOp::FpCmp { lhs, rhs, double, quiet: _ } => {
                let x_l = self.read_fp_xmm(lhs, double, XMM0, 0, cg);
                let x_r = if rhs.is_none() {
                    self.buf.xorps(XMM1, XMM1);
                    XMM1
                } else {
                    self.read_fp_xmm(rhs, double, XMM1, 1u16 << x_l, cg)
                };
                self.vacate_temps((1 << RAX) | (1 << RCX) | (1 << RDX), cg);
                self.invalidate_gpr_mask((1 << RCX) | (1 << RDX));
                if double {
                    self.buf.ucomisd(x_l, x_r);
                } else {
                    self.buf.ucomiss(x_l, x_r);
                }
                // GT: 0x2, LT (CF=1): 0x8, EQ (ZF=1): 0x6, Unordered (PF=1): 0x3.
                self.buf.mov_r32_imm32(RAX, 0x2000_0000);
                self.buf.mov_r32_imm32(RCX, 0x8000_0000);
                self.buf.cmovcc_r32_r32(cc::B, RAX, RCX);
                self.buf.mov_r32_imm32(RCX, 0x6000_0000);
                self.buf.cmovcc_r32_r32(cc::E, RAX, RCX);
                self.buf.mov_r32_imm32(RCX, 0x3000_0000);
                self.buf.cmovcc_r32_r32(cc::P, RAX, RCX);
                self.buf.ldr_r64_mem(RCX, RBX, self.abi.ctx_fpscr as i32);
                self.buf.ldr_r32_mem(RDX, RCX, 0);
                self.buf.alu_r32_imm32(X64Alu::And, RDX, 0x0FFF_FFFF);
                self.buf.alu_r32_r32(X64Alu::Or, RDX, RAX);
                self.buf.str_r32_mem(RDX, RCX, 0);
            }
            IrOp::FpCvt { dst, src, kind } => {
                self.emit_fp_cvt(dst, src, kind, cg);
            }
            IrOp::FpFromGpr { dst, src_lo, src_hi, double } => {
                if double {
                    self.vacate_temps((1 << RAX) | (1 << RCX), cg);
                    self.invalidate_gpr_mask(1 << RCX);
                    self.load_vreg_into(RAX, src_lo, IrWidth::W32, cg);
                    self.load_vreg_into(RCX, src_hi, IrWidth::W32, cg);
                    self.buf.shift_r64_imm(ShiftOp::Shl, RCX, 32);
                    self.buf.alu_r64_r64(X64Alu::Or, RAX, RCX);
                    self.buf.movq_xmm_r64(XMM0, RAX);
                } else {
                    let (lo, owned) = self.read_vreg(src_lo, IrWidth::W32, 0, cg);
                    self.buf.movd_xmm_r32(XMM0, lo);
                    if owned {
                        self.free_temp_gpr(lo);
                    }
                }
                self.bind_fp_temp_or_store(dst, XMM0, double, cg);
            }
            IrOp::GprFromFp { dst_lo, dst_hi, src, double } => {
                let x_s = self.read_fp_xmm(src, double, XMM0, 0, cg);
                if double {
                    let r_lo = self.alloc_temp_or_spill(0, cg);
                    self.buf.movq_r64_xmm(r_lo, x_s);
                    let r_hi = if dst_hi.is_some() {
                        let rh = self.alloc_temp_or_spill(1 << r_lo, cg);
                        self.buf.mov_r64_r64(rh, r_lo);
                        self.buf.shift_r64_imm(ShiftOp::Shr, rh, 32);
                        Some(rh)
                    } else {
                        None
                    };
                    self.buf.mov_r32_r32(r_lo, r_lo);
                    self.bind_def_temp(dst_lo, r_lo, IrWidth::W32, cg);
                    if let Some(rh) = r_hi {
                        self.bind_def_temp(dst_hi, rh, IrWidth::W32, cg);
                    }
                } else {
                    let r_lo = self.alloc_temp_or_spill(0, cg);
                    self.buf.movd_r32_xmm(r_lo, x_s);
                    self.bind_def_temp(dst_lo, r_lo, IrWidth::W32, cg);
                }
            }
            IrOp::BudgetCheck { guest_pc, count } => {
                if self.options.emit_budget_checks {
                    let (gpr_start, _) = self.snapshot_dirty_gprs();
                    let gpr_start = gpr_start as usize;
                    if self.active_loop.is_some() {
                        let mut mask = self.gpr_cache.resident_mask();
                        while mask != 0 {
                            let g = mask.trailing_zeros() as u8;
                            mask &= mask - 1;
                            let gr = GuestReg(g);
                            if self.gpr_cache.pinned_host(gr).is_none()
                                && !self.flush_gpr_pool[gpr_start..].iter().any(|&(eg, _)| eg == gr)
                            {
                                if let Some(h) = self.gpr_cache.lookup(gr) {
                                    if (self.locked_gpr_mask & (1u32 << h)) != 0 {
                                        self.flush_gpr_pool.push((gr, h));
                                    }
                                }
                            }
                        }
                    }
                    let gpr_len = (self.flush_gpr_pool.len() - gpr_start) as u16;
                    let vfp_start = self.flush_vfp_pool.len();
                    if self.active_loop.is_some() {
                        let mut occ = self.vfp_cache.occupied_mask;
                        while occ != 0 {
                            let i = occ.trailing_zeros() as usize;
                            occ &= occ - 1;
                            if let Some(s) = self.vfp_cache.slots[i] {
                                let xmm = VFP_BASE_XMM + i as u8;
                                if s.dirty || (self.locked_vfp_mask & (1u16 << xmm)) != 0 {
                                    self.flush_vfp_pool.push((i as u8, s.reg));
                                }
                            }
                        }
                    } else {
                        let _ = self.snapshot_dirty_vfp();
                    }
                    let vfp_len = (self.flush_vfp_pool.len() - vfp_start) as u16;
                    self.buf.alu_r32_imm32(X64Alu::Sub, R14, count as i32);
                    let disp_pos = self.buf.jcc_rel32(cc::L);
                    self.budget_exits.push(BudgetExit {
                        disp_pos,
                        guest_pc,
                        count,
                        gpr_start: gpr_start as u32,
                        gpr_len,
                        vfp_start: vfp_start as u32,
                        vfp_len,
                    });
                }
            }
            IrOp::StaleCheck { guest_pc } => {
                if self.emit_stale && self.options.emit_stale_checks && self.ir.func_idx != u32::MAX {
                    if !self.has_pinned_regs() {
                        self.flush_gpr_all();
                    }
                    self.emit_stale_check(guest_pc, self.ir.func_idx);
                }
            }
            IrOp::ArmMediaParallel { guest_pc, opcode } => {
                let op1 = (opcode >> 20) & 0x1F;
                let op2 = (opcode >> 5) & 7;
                let rn = ((opcode >> 16) & 0xF) as u8;
                let rm = (opcode & 0xF) as u8;
                let rd = ((opcode >> 12) & 0xF) as u8;
                if rd == 14 {
                    self.last_r14_const = None;
                }
                self.flush_gpr_all();
                self.flush_vfp_all();
                for (dst, r) in [(R10, rn), (R11, rm)] {
                    if let Some(p) = self.gpr_cache.pinned_host(GuestReg(r)) {
                        self.buf.mov_r32_r32(dst, p);
                    } else if r == 15 {
                        self.buf.mov_r32_imm32(dst, guest_pc.wrapping_add(8));
                    } else {
                        self.load_guest_from_backing(dst, GuestReg(r));
                    }
                }
                self.buf.mov_r32_imm32(RAX, (op1 << 3) | op2);
                self.stub_call(StubId::MediaParallel);
                self.write_guest_gpr_from(GuestReg(rd), RAX, 0);
            }
            IrOp::ArmVfpVectorGuard { guest_pc: _, opcode } => {
                // Standalone fallback (paired case handled in `try_emit_vfp_vector_guard`).
                if self.options.emit_vfp_vectors && !self.loop_vfp_vec_hoisted {
                    if let Some((packed, true)) = decode_vfp_vec_packed(opcode) {
                        self.flush_gpr_all();
                        self.flush_vfp_all();
                        self.buf.mov_r32_imm32(R10, packed);
                        self.stub_call(StubId::VfpVector);
                    }
                }
            }
            IrOp::ArmVfpToInt { guest_pc: _, opcode } => {
                let double = ((opcode >> 8) & 0xF) == 11;
                let signed = ((opcode >> 16) & 1) != 0;
                let round_zero = (opcode & (1 << 7)) != 0;
                let sd = ((((opcode >> 12) & 0xF) << 1) | ((opcode >> 22) & 1)) & 31;
                let rm = if double {
                    ((((opcode >> 5) & 1) << 4) | (opcode & 0xF)) & 15
                } else {
                    (((opcode & 0xF) << 1) | ((opcode >> 5) & 1)) & 31
                };
                let packed = ((double as u32) << 12)
                    | ((signed as u32) << 11)
                    | ((round_zero as u32) << 10)
                    | (sd << 5)
                    | rm;
                self.flush_gpr_all();
                self.flush_vfp_all();
                self.buf.mov_r32_imm32(R10, packed);
                self.stub_call(StubId::VfpToInt);
            }
            IrOp::PpcHelper { kind, arg0, arg1, imm } => {
                let packed = ((kind as u32) << 29) | (imm & 0x1FFF_FFFF);
                self.flush_gpr_all();
                self.vacate_temps(self.stub_clobber_mask(), cg);
                self.flush_vfp_all();
                if arg0.is_some() {
                    self.load_vreg_into(R10, arg0, IrWidth::W32, cg);
                } else {
                    self.buf.mov_r32_imm32(R10, 0);
                }
                if arg1.is_some() {
                    self.load_vreg_into(R11, arg1, IrWidth::W32, cg);
                } else {
                    self.buf.mov_r32_imm32(R11, 0);
                }
                self.buf.mov_r32_imm32(RAX, packed);
                self.stub_call(StubId::PpcHelper);
                self.emit_check_unwind();
            }
            IrOp::Interpret { guest_pc, opcode } => {
                self.flush_gpr_all();
                self.flush_vfp_all();
                self.buf.mov_r32_imm32(R10, guest_pc);
                self.buf.mov_r32_imm32(R11, opcode);
                self.stub_call(StubId::Interpret);
                self.emit_check_unwind();
                if self.frame_bytes > 0 {
                    self.buf.alu_r64_imm32(X64Alu::Add, RSP, self.frame_bytes as i32);
                }
                self.stub_jump(StubId::IndirectJump);
            }
            IrOp::Svc { next_pc, imm } => {
                self.flush_gpr_all();
                self.flush_vfp_all();
                self.buf.str_imm32_mem(RBX, self.abi.pc_offset as i32, next_pc);
                self.buf.str_imm32_mem(RBX, self.abi.ctx_svc as i32, imm);
                self.buf.str_imm32_mem(RBX, self.abi.ctx_exit as i32, EXIT_SVC);
                let p = self.buf.jmp_rel32();
                self.epilogue_patches.push(p);
            }
            IrOp::Branch { target_block } => {
                if self.active_loop.is_some() && target_block as usize == b_idx {
                    self.flush_gpr_unlocked();
                    self.flush_vfp_unlocked();
                    let body_pos = self.active_loop.as_ref().unwrap().body_pos;
                    self.buf.jmp_to(body_pos);
                } else if self.loop_back_override.is_some() && target_block as usize == b_idx {
                    self.flush_gpr_all();
                    self.flush_vfp_all();
                    self.buf.jmp_to(self.loop_back_override.unwrap());
                } else {
                    self.flush_gpr_all();
                    self.flush_vfp_all();
                    self.emit_fallthrough_jump(b_idx, target_block, true);
                }
            }
            IrOp::BranchCond { cond, target_block, fallthrough_block } => {
                if cond == IrCond::Al {
                    self.emit_op(b_idx, IrOp::Branch { target_block }, cg);
                    return;
                }
                let taken_is_back = self.active_loop.is_some() && target_block as usize == b_idx;
                let fall_is_back = self.active_loop.is_some() && fallthrough_block as usize == b_idx;
                if taken_is_back {
                    self.flush_gpr_unlocked();
                    self.flush_vfp_unlocked();
                    let x86_cc = self.emit_cond_test(cond);
                    let body_pos = self.active_loop.as_ref().unwrap().body_pos;
                    let p = self.buf.jcc_rel32(x86_cc);
                    self.buf.patch_rel32(p, body_pos);
                    self.flush_gpr_all();
                    self.flush_vfp_all();
                    self.emit_fallthrough_jump(b_idx, fallthrough_block, true);
                } else if fall_is_back {
                    self.flush_gpr_unlocked();
                    self.flush_vfp_unlocked();
                    let (gpr_start, gpr_len) = self.snapshot_dirty_gprs();
                    let (vfp_start, vfp_len) = self.snapshot_dirty_vfp();
                    let x86_cc = self.emit_cond_test(cond);
                    let j_exit = self.buf.jcc_rel32(x86_cc);
                    self.cold_loop_exits.push(ColdLoopExit {
                        j_exit,
                        target_block,
                        preload: true,
                        gpr_start,
                        gpr_len,
                        vfp_start,
                        vfp_len,
                    });
                    let body_pos = self.active_loop.as_ref().unwrap().body_pos;
                    self.buf.jmp_to(body_pos);
                } else if self.loop_back_override.is_some() && target_block as usize == b_idx {
                    self.flush_gpr_all();
                    self.flush_vfp_all();
                    let x86_cc = self.emit_cond_test(cond);
                    let p = self.buf.jcc_rel32(x86_cc);
                    self.buf.patch_rel32(p, self.loop_back_override.unwrap());
                    self.emit_fallthrough_jump(b_idx, fallthrough_block, true);
                } else if self.loop_back_override.is_some() && fallthrough_block as usize == b_idx {
                    self.flush_gpr_all();
                    self.flush_vfp_all();
                    let x86_cc = self.emit_cond_test(cond);
                    let p = self.buf.jcc_rel32(x86_cc);
                    self.block_patches.push(BlockPatch {
                        disp_pos: p,
                        target_block,
                        preload: true,
                    });
                    self.buf.jmp_to(self.loop_back_override.unwrap());
                } else {
                    self.flush_gpr_all();
                    self.flush_vfp_all();
                    let x86_cc = self.emit_cond_test(cond);
                    let p = self.buf.jcc_rel32(x86_cc);
                    self.block_patches.push(BlockPatch {
                        disp_pos: p,
                        target_block,
                        preload: true,
                    });
                    self.emit_fallthrough_jump(b_idx, fallthrough_block, true);
                }
            }
            IrOp::ClearExclusive => {
                self.buf.str_imm8_mem(RBX, self.abi.ctx_exclusive as i32, 0);
            }
            IrOp::SetExclusive { addr } => {
                let (r_addr, owned) = self.read_vreg(addr, IrWidth::W32, 0, cg);
                self.buf.str_imm8_mem(RBX, self.abi.ctx_exclusive as i32, 1);
                self.buf.str_r32_mem(r_addr, RBX, self.abi.ctx_excl_addr as i32);
                if owned {
                    self.free_temp_gpr(r_addr);
                }
            }
            IrOp::CheckAndClearExclusive { dst, addr } => {
                self.vacate_temps(1 << RAX, cg);
                let (r_addr, addr_owned) = self.read_vreg(addr, IrWidth::W32, 1 << RAX, cg);
                let r_tmp = self.alloc_temp_or_spill((1 << RAX) | (1 << r_addr), cg);
                self.buf.ldr_u8_mem(RAX, RBX, self.abi.ctx_exclusive as i32);
                self.buf.str_imm8_mem(RBX, self.abi.ctx_exclusive as i32, 0);
                self.buf.test_r32_r32(RAX, RAX);
                self.buf.mov_r32_imm32(RAX, 0);
                let j_done = self.buf.jcc_rel32(cc::Z);
                self.buf.ldr_r32_mem(r_tmp, RBX, self.abi.ctx_excl_addr as i32);
                self.buf.alu_r32_r32(X64Alu::Cmp, r_tmp, r_addr);
                self.buf.mov_r32_imm32(r_tmp, 1);
                self.buf.cmovcc_r32_r32(cc::E, RAX, r_tmp);
                let done_pos = self.buf.pos();
                self.buf.patch_rel32(j_done, done_pos);
                self.free_temp_gpr(r_tmp);
                if addr_owned {
                    self.free_temp_gpr(r_addr);
                }
                self.bind_def_temp(dst, RAX, IrWidth::W32, cg);
            }
            IrOp::BranchZero { src, invert, width, target_block, fallthrough_block } => {
                self.flush_gpr_all();
                self.vacate_temps(1 << RAX, cg);
                self.flush_vfp_all();
                self.load_vreg_into(RAX, src, width, cg);
                if width == IrWidth::W64 {
                    self.buf.test_r64_r64(RAX, RAX);
                } else {
                    self.buf.test_r32_r32(RAX, RAX);
                }
                let x86_cc = if invert { cc::NZ } else { cc::Z };
                if self.loop_back_override.is_some() && target_block as usize == b_idx {
                    let p = self.buf.jcc_rel32(x86_cc);
                    self.buf.patch_rel32(p, self.loop_back_override.unwrap());
                    self.emit_fallthrough_jump(b_idx, fallthrough_block, true);
                } else if self.loop_back_override.is_some() && fallthrough_block as usize == b_idx {
                    let p = self.buf.jcc_rel32(x86_cc);
                    self.block_patches.push(BlockPatch {
                        disp_pos: p,
                        target_block,
                        preload: true,
                    });
                    self.buf.jmp_to(self.loop_back_override.unwrap());
                } else if target_block as usize == b_idx + 1 && fallthrough_block != target_block {
                    let inv_cc = if invert { cc::Z } else { cc::NZ };
                    let p = self.buf.jcc_rel32(inv_cc);
                    self.block_patches.push(BlockPatch {
                        disp_pos: p,
                        target_block: fallthrough_block,
                        preload: true,
                    });
                } else {
                    let p = self.buf.jcc_rel32(x86_cc);
                    self.block_patches.push(BlockPatch {
                        disp_pos: p,
                        target_block,
                        preload: true,
                    });
                    self.emit_fallthrough_jump(b_idx, fallthrough_block, true);
                }
            }
            IrOp::CallDirect { target_key, link_pc, caller_thumb, callee_thumb, .. } => {
                let pc_mask = if self.abi.has_thumb { !1u32 } else { !3u32 };
                let lr_already_written =
                    self.abi.guest_arch == GuestArch::Arm32 && self.last_r14_const == Some(link_pc);
                self.flush_gpr_all();
                self.flush_vfp_all();
                let is_direct = self.known_targets.contains(target_key);
                if self.abi.guest_arch == GuestArch::Arm32 && !lr_already_written {
                    self.buf.str_imm32_mem(RBX, (self.abi.ctx_r0 + 14 * 4) as i32, link_pc);
                }
                self.last_r14_const = None;
                if !is_direct {
                    self.buf.str_imm32_mem(RBX, self.abi.pc_offset as i32, target_key & pc_mask);
                }
                if self.abi.has_thumb && callee_thumb != caller_thumb {
                    self.buf.str_imm8_mem(RBX, self.abi.ctx_thumb as i32, callee_thumb as u8);
                }
                self.emit_depth_check(is_direct.then_some(target_key & pc_mask));
                if is_direct {
                    let disp = self.buf.call_rel32();
                    self.relocs.push(Reloc {
                        local_disp_pos: disp as u32,
                        kind: RelocKind::DirectCall(target_key),
                    });
                } else {
                    self.stub_call(StubId::IndirectCall);
                }
                self.emit_post_call_guard(link_pc & pc_mask, caller_thumb);
                if self.abi.has_thumb && !self.options.verify_return_pc && callee_thumb != caller_thumb {
                    self.buf.str_imm8_mem(RBX, self.abi.ctx_thumb as i32, caller_thumb as u8);
                }
                self.thumb_known_arm = !caller_thumb && (self.options.verify_return_pc || callee_thumb != caller_thumb);
            }
            IrOp::TailJumpDirect { target_key, target_thumb } => {
                let pc_mask = if self.abi.has_thumb { !1u32 } else { !3u32 };
                self.flush_gpr_all();
                self.flush_vfp_all();
                if self.abi.has_thumb
                    && (target_thumb != self.cur_block_thumb || (!target_thumb && !self.thumb_known_arm))
                {
                    self.buf.str_imm8_mem(RBX, self.abi.ctx_thumb as i32, target_thumb as u8);
                }
                if self.frame_bytes > 0 {
                    self.buf.alu_r64_imm32(X64Alu::Add, RSP, self.frame_bytes as i32);
                }
                if self.known_targets.contains(target_key) {
                    let disp = self.buf.jmp_rel32();
                    self.relocs.push(Reloc {
                        local_disp_pos: disp as u32,
                        kind: RelocKind::DirectTailJump(target_key),
                    });
                } else {
                    self.buf.str_imm32_mem(RBX, self.abi.pc_offset as i32, target_key & pc_mask);
                    self.stub_jump(StubId::IndirectJump);
                }
            }
            IrOp::CallIndirect { target, link_pc, caller_thumb } => {
                let pc_mask = if self.abi.has_thumb { !1u32 } else { !3u32 };
                // Flush caches & vacate RAX BEFORE loading `target` into `R10`, and write `link_pc`
                // to `ctx.r[14]` AFTER reading `target` so `BLX LR` reads the old `r14`.
                self.flush_gpr_all();
                self.vacate_temps(1 << RAX, cg);
                self.flush_vfp_all();
                self.load_vreg_into(R10, target, IrWidth::W32, cg);
                if self.abi.guest_arch == GuestArch::Arm32 {
                    self.buf.str_imm32_mem(RBX, (self.abi.ctx_r0 + 14 * 4) as i32, link_pc);
                }
                self.last_r14_const = None;
                self.write_interworking_pc(R10);
                self.emit_depth_check(None);
                self.stub_call(StubId::IndirectCall);
                self.emit_post_call_guard(link_pc & pc_mask, caller_thumb);
                if self.abi.has_thumb && !self.options.verify_return_pc {
                    self.buf.str_imm8_mem(RBX, self.abi.ctx_thumb as i32, caller_thumb as u8);
                }
                self.thumb_known_arm = !caller_thumb;
            }
            IrOp::JumpIndirect { target } => {
                self.flush_gpr_all();
                self.vacate_temps(1 << RAX, cg);
                self.flush_vfp_all();
                self.load_vreg_into(R10, target, IrWidth::W32, cg);
                self.write_interworking_pc(R10);
                if self.frame_bytes > 0 {
                    self.buf.alu_r64_imm32(X64Alu::Add, RSP, self.frame_bytes as i32);
                }
                self.stub_jump(StubId::IndirectJump);
            }
            IrOp::ResetJumpIndirect { target } => {
                const RFI_RESET_DEPTH: i32 = 256;
                self.flush_gpr_all();
                self.vacate_temps(1 << RAX, cg);
                self.flush_vfp_all();
                self.load_vreg_into(R10, target, IrWidth::W32, cg);
                self.write_interworking_pc(R10);
                if self.abi.enter_rsp != 0 && self.options.verify_return_pc {
                    if self.options.emit_budget_checks {
                        self.buf.ldr_r32_mem(RAX, RBX, self.abi.ctx_depth as i32);
                        self.buf.alu_r32_imm32(X64Alu::Cmp, RAX, RFI_RESET_DEPTH);
                    } else {
                        self.buf.alu_r32_imm32(X64Alu::Cmp, R14, RFI_RESET_DEPTH);
                    }
                    let j_reset = self.buf.jcc_rel8(cc::AE);
                    if self.frame_bytes > 0 {
                        self.buf.alu_r64_imm32(X64Alu::Add, RSP, self.frame_bytes as i32);
                    }
                    let j_go = self.buf.jmp_rel8();
                    let reset_pos = self.buf.pos();
                    self.buf.patch_rel8(j_reset, reset_pos);
                    self.buf.str_imm32_mem(RBX, self.abi.ctx_depth as i32, 0);
                    if !self.options.emit_budget_checks {
                        self.buf.alu_r32_r32(X64Alu::Xor, R14, R14);
                    }
                    self.buf.ldr_r64_mem(RSP, RBX, self.abi.enter_rsp as i32);
                    let go_pos = self.buf.pos();
                    self.buf.patch_rel8(j_go, go_pos);
                } else {
                    self.buf.str_imm32_mem(RBX, self.abi.ctx_depth as i32, 0);
                    if !self.options.emit_budget_checks {
                        self.buf.alu_r32_r32(X64Alu::Xor, R14, R14);
                    }
                    if self.abi.enter_rsp != 0 {
                        self.buf.ldr_r64_mem(RSP, RBX, self.abi.enter_rsp as i32);
                    } else if self.frame_bytes > 0 {
                        self.buf.alu_r64_imm32(X64Alu::Add, RSP, self.frame_bytes as i32);
                    }
                }
                self.stub_jump(StubId::IndirectJump);
            }
            IrOp::Yield { guest_pc } => {
                self.flush_gpr_all();
                self.flush_vfp_all();
                self.buf.str_imm32_mem(RBX, self.abi.pc_offset as i32, guest_pc);
                self.buf.str_imm32_mem(RBX, self.abi.ctx_exit as i32, EXIT_BUDGET);
                let p = self.buf.jmp_rel32();
                self.epilogue_patches.push(p);
            }
            IrOp::Return { target } => {
                self.flush_gpr_all();
                if self.options.verify_return_pc {
                    self.vacate_temps(1 << RAX, cg);
                }
                self.flush_vfp_all();
                if self.options.verify_return_pc {
                    self.load_vreg_into(R10, target, IrWidth::W32, cg);
                    self.emit_return_write_pc(R10);
                }
                self.emit_epilogue_ret();
            }
        }
    }

    // -----------------------------------------------------------------------
    // ALU / Multiply / Divide / Shifts / Bit Helpers
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emit_alu_raw(
        &mut self,
        dst: VReg,
        aop: AluOp,
        lhs: VReg,
        rhs: VReg,
        width: IrWidth,
        dst_avoid: u32,
        emit_test: bool,
        cg: &mut CodegenScratch,
    ) -> FlagKind {
        let w64 = width == IrWidth::W64;
        if aop == AluOp::Cmp {
            let (l, l_own) = self.read_vreg(lhs, width, 0, cg);
            let (r, r_own) = self.read_vreg(rhs, width, 1 << l, cg);
            if matches!(width, IrWidth::W8 | IrWidth::W16) {
                let sh = (32 - width.bits()) as u8;
                let tl = self.alloc_temp_or_spill((1 << l) | (1 << r), cg);
                let tr = self.alloc_temp_or_spill((1 << l) | (1 << r) | (1 << tl), cg);
                self.buf.mov_r32_r32(tl, l);
                self.buf.mov_r32_r32(tr, r);
                self.buf.shift_r32_imm(ShiftOp::Shl, tl, sh);
                self.buf.shift_r32_imm(ShiftOp::Shl, tr, sh);
                self.buf.alu_r32_r32(X64Alu::Cmp, tl, tr);
                self.free_temp_gpr(tr);
                self.free_temp_gpr(tl);
            } else if w64 {
                self.buf.alu_r64_r64(X64Alu::Cmp, l, r);
            } else {
                self.buf.alu_r32_r32(X64Alu::Cmp, l, r);
            }
            if r_own { self.free_temp_gpr(r); }
            if l_own { self.free_temp_gpr(l); }
            return FlagKind::Sub;
        }
        if aop == AluOp::Test {
            let (l, l_own) = self.read_vreg(lhs, width, 0, cg);
            let (r, r_own) = self.read_vreg(rhs, width, 1 << l, cg);
            if w64 {
                self.buf.test_r64_r64(l, r);
            } else {
                self.buf.test_r32_r32(l, r);
            }
            if r_own { self.free_temp_gpr(r); }
            if l_own { self.free_temp_gpr(l); }
            return FlagKind::Logical;
        }
        if matches!(aop, AluOp::Not | AluOp::Neg) {
            let d = self.load_vreg_owned(lhs, width, dst_avoid, cg);
            if aop == AluOp::Not {
                if w64 { emit_not_r64(&mut self.buf, d); } else { self.buf.not_r32(d); }
                mask_to_narrow_width(&mut self.buf, d, width);
                if emit_test {
                    if w64 { self.buf.test_r64_r64(d, d); } else { self.buf.test_r32_r32(d, d); }
                }
                self.bind_def_temp(dst, d, width, cg);
                return FlagKind::Logical;
            } else {
                if w64 { emit_neg_r64(&mut self.buf, d); } else { self.buf.neg_r32(d); }
                mask_to_narrow_width(&mut self.buf, d, width);
                self.bind_def_temp(dst, d, width, cg);
                return FlagKind::Sub;
            }
        }
        if matches!(aop, AluOp::Rsb | AluOp::Rsc) {
            let d = self.load_vreg_owned_opt(rhs, width, dst_avoid, lhs != rhs, cg).0;
            let (l, l_own) = self.read_vreg(lhs, width, 1 << d, cg);
            if aop == AluOp::Rsc {
                self.buf.bt_r32_imm8(R15, 29);
                self.buf.cmc();
                if w64 { self.buf.alu_r64_r64(X64Alu::Sbb, d, l); } else { self.buf.alu_r32_r32(X64Alu::Sbb, d, l); }
            } else if w64 {
                self.buf.alu_r64_r64(X64Alu::Sub, d, l);
            } else {
                self.buf.alu_r32_r32(X64Alu::Sub, d, l);
            }
            if l_own { self.free_temp_gpr(l); }
            self.bind_def_temp(dst, d, width, cg);
            return FlagKind::Sub;
        }
        if aop == AluOp::Bic {
            let d = self.load_vreg_owned_opt(lhs, width, dst_avoid, lhs != rhs, cg).0;
            let r = self.load_vreg_owned(rhs, width, 1 << d, cg);
            if w64 {
                emit_not_r64(&mut self.buf, r);
                self.buf.alu_r64_r64(X64Alu::And, d, r);
            } else {
                self.buf.not_r32(r);
                self.buf.alu_r32_r32(X64Alu::And, d, r);
            }
            self.free_temp_gpr(r);
            self.bind_def_temp(dst, d, width, cg);
            return FlagKind::Logical;
        }
        if aop == AluOp::Mul {
            let (d, reused_rhs) = if lhs != rhs
                && !matches!(cg.get_vloc(lhs, self.block_gen), VLoc::Temp(lh) if (dst_avoid & (1u32 << lh)) == 0 && (self.locked_gpr_mask & (1u32 << lh)) == 0 && cg.get_last_use(lhs, self.block_gen) <= self.cur_op_rel)
                && matches!(cg.get_vloc(rhs, self.block_gen), VLoc::Temp(rh) if (dst_avoid & (1u32 << rh)) == 0 && (self.locked_gpr_mask & (1u32 << rh)) == 0 && cg.get_last_use(rhs, self.block_gen) <= self.cur_op_rel)
            {
                (self.load_vreg_owned_opt(rhs, width, dst_avoid, true, cg).0, true)
            } else {
                (self.load_vreg_owned_opt(lhs, width, dst_avoid, lhs != rhs, cg).0, false)
            };
            let other = if reused_rhs { lhs } else { rhs };
            let (r, r_own) = self.read_vreg(other, width, 1 << d, cg);
            if w64 {
                self.buf.imul_r64_r64(d, r);
                if emit_test {
                    self.buf.test_r64_r64(d, d);
                }
            } else {
                self.buf.imul_r32_r32(d, r);
                if emit_test {
                    self.buf.test_r32_r32(d, d);
                }
            }
            if r_own { self.free_temp_gpr(r); }
            self.bind_def_temp(dst, d, width, cg);
            return FlagKind::Logical;
        }

        // Fast 3-operand `lea d, [l + r]` for non-flag-setting 32-bit Add when neither operand
        // is a dying Temp that we can mutate in place.
        let lhs_dying_temp = matches!(
            cg.get_vloc(lhs, self.block_gen),
            VLoc::Temp(lh) if (dst_avoid & (1u32 << lh)) == 0
                && (self.locked_gpr_mask & (1u32 << lh)) == 0
                && cg.get_last_use(lhs, self.block_gen) <= self.cur_op_rel
        );
        let rhs_dying_temp = aop.is_commutative()
            && !aop.is_compare()
            && lhs != rhs
            && matches!(
                cg.get_vloc(rhs, self.block_gen),
                VLoc::Temp(rh) if (dst_avoid & (1u32 << rh)) == 0
                    && (self.locked_gpr_mask & (1u32 << rh)) == 0
                    && cg.get_last_use(rhs, self.block_gen) <= self.cur_op_rel
            );

        if !emit_test
            && aop == AluOp::Add
            && width == IrWidth::W32
            && !lhs_dying_temp
            && !rhs_dying_temp
            && !matches!(cg.get_vloc(lhs, self.block_gen), VLoc::Const { .. } | VLoc::Spill { .. })
            && !matches!(cg.get_vloc(rhs, self.block_gen), VLoc::Const { .. } | VLoc::Spill { .. })
        {
            let (l, l_own) = self.read_vreg(lhs, width, dst_avoid, cg);
            let (r, r_own) = self.read_vreg(rhs, width, dst_avoid | (1 << l), cg);
            if r != RSP {
                if let Some(d) = self.alloc_temp_gpr(dst_avoid | (1 << l) | (1 << r)) {
                    self.buf.lea_r32_sib(d, l, r, 1, 0);
                    if r_own { self.free_temp_gpr(r); }
                    if l_own { self.free_temp_gpr(l); }
                    self.bind_def_temp(dst, d, width, cg);
                    return FlagKind::Add;
                }
            }
            if r_own { self.free_temp_gpr(r); }
            if l_own { self.free_temp_gpr(l); }
        }

        // Reuse a dying commutative `rhs` temp directly as `d` when safe (and `lhs` isn't already).
        let d_avoid = if aop.is_compare() { 0 } else { dst_avoid };
        let (d, other) = if !lhs_dying_temp && rhs_dying_temp {
            (self.load_vreg_owned_opt(rhs, width, d_avoid, true, cg).0, lhs)
        } else {
            (self.load_vreg_owned_opt(lhs, width, d_avoid, lhs != rhs && !aop.is_compare(), cg).0, rhs)
        };
        let (r, r_own) = self.read_vreg(other, width, 1 << d, cg);
        let (xop, kind) = match aop {
            AluOp::Add | AluOp::Cmn => (X64Alu::Add, FlagKind::Add),
            AluOp::Sub => (X64Alu::Sub, FlagKind::Sub),
            AluOp::Adc => {
                self.buf.bt_r32_imm8(R15, 29);
                (X64Alu::Adc, FlagKind::Add)
            }
            AluOp::Sbc => {
                self.buf.bt_r32_imm8(R15, 29);
                self.buf.cmc();
                (X64Alu::Sbb, FlagKind::Sub)
            }
            AluOp::And => (X64Alu::And, FlagKind::Logical),
            AluOp::Or => (X64Alu::Or, FlagKind::Logical),
            AluOp::Xor | AluOp::Teq => (X64Alu::Xor, FlagKind::Logical),
            _ => unreachable!(),
        };
        if w64 {
            self.buf.alu_r64_r64(xop, d, r);
        } else {
            self.buf.alu_r32_r32(xop, d, r);
        }
        if r_own { self.free_temp_gpr(r); }
        if aop.is_compare() {
            self.free_temp_gpr(d);
        } else {
            self.bind_def_temp(dst, d, width, cg);
        }
        kind
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_alu_imm_raw(
        &mut self,
        dst: VReg,
        aop: AluOp,
        lhs: VReg,
        imm: i32,
        width: IrWidth,
        dst_avoid: u32,
        emit_test: bool,
        cg: &mut CodegenScratch,
    ) -> FlagKind {
        let w64 = width == IrWidth::W64;
        if aop == AluOp::Cmp {
            let (l, l_own) = self.read_vreg(lhs, width, 0, cg);
            if matches!(width, IrWidth::W8 | IrWidth::W16) {
                let sh = (32 - width.bits()) as u8;
                let tl = self.alloc_temp_or_spill(1 << l, cg);
                let shifted_imm = ((imm as u32) << sh) as i32;
                self.buf.mov_r32_r32(tl, l);
                self.buf.shift_r32_imm(ShiftOp::Shl, tl, sh);
                self.buf.alu_r32_imm32(X64Alu::Cmp, tl, shifted_imm);
                self.free_temp_gpr(tl);
            } else if w64 {
                self.buf.alu_r64_imm32(X64Alu::Cmp, l, imm);
            } else {
                self.buf.alu_r32_imm32(X64Alu::Cmp, l, imm);
            }
            if l_own { self.free_temp_gpr(l); }
            return FlagKind::Sub;
        }
        if aop == AluOp::Test {
            let (l, l_own) = self.read_vreg(lhs, width, 0, cg);
            if w64 {
                let tmp = self.alloc_temp_or_spill(1 << l, cg);
                self.buf.mov_r64_imm64(tmp, imm as i64 as u64);
                self.buf.test_r64_r64(l, tmp);
                self.free_temp_gpr(tmp);
            } else {
                self.buf.test_r32_imm32(l, (imm as u32) & (width.mask() as u32));
            }
            if l_own { self.free_temp_gpr(l); }
            return FlagKind::Logical;
        }
        if matches!(aop, AluOp::Rsb | AluOp::Rsc) {
            let d = self.alloc_temp_or_spill(dst_avoid, cg);
            let (l, l_own) = self.read_vreg(lhs, width, 1 << d, cg);
            if w64 {
                self.buf.mov_r64_imm64(d, imm as i64 as u64);
            } else {
                self.buf.mov_r32_imm32(d, imm as u32);
            }
            if aop == AluOp::Rsc {
                self.buf.bt_r32_imm8(R15, 29);
                self.buf.cmc();
                if w64 { self.buf.alu_r64_r64(X64Alu::Sbb, d, l); } else { self.buf.alu_r32_r32(X64Alu::Sbb, d, l); }
            } else if w64 {
                self.buf.alu_r64_r64(X64Alu::Sub, d, l);
            } else {
                self.buf.alu_r32_r32(X64Alu::Sub, d, l);
            }
            if l_own { self.free_temp_gpr(l); }
            self.bind_def_temp(dst, d, width, cg);
            return FlagKind::Sub;
        }
        if aop == AluOp::Mul {
            let d = self.load_vreg_owned(lhs, width, dst_avoid, cg);
            let tmp = self.alloc_temp_or_spill(1 << d, cg);
            if w64 {
                self.buf.mov_r64_imm64(tmp, imm as i64 as u64);
                self.buf.imul_r64_r64(d, tmp);
                if emit_test {
                    self.buf.test_r64_r64(d, d);
                }
            } else {
                self.buf.mov_r32_imm32(tmp, imm as u32);
                self.buf.imul_r32_r32(d, tmp);
                if emit_test {
                    self.buf.test_r32_r32(d, d);
                }
            }
            self.free_temp_gpr(tmp);
            self.bind_def_temp(dst, d, width, cg);
            return FlagKind::Logical;
        }

        // Emit single-instruction `lea d, [l ± imm]` for non-flag-setting 32-bit Add/Sub
        // when `lhs` is already in a GPR and not a dying Temp we can mutate in place.
        let lhs_dying_temp = matches!(
            cg.get_vloc(lhs, self.block_gen),
            VLoc::Temp(lh) if (dst_avoid & (1u32 << lh)) == 0
                && (self.locked_gpr_mask & (1u32 << lh)) == 0
                && cg.get_last_use(lhs, self.block_gen) <= self.cur_op_rel
        );
        if !emit_test
            && width == IrWidth::W32
            && !lhs_dying_temp
            && (aop == AluOp::Add || (aop == AluOp::Sub && imm != i32::MIN))
            && !matches!(cg.get_vloc(lhs, self.block_gen), VLoc::Const { .. } | VLoc::Spill { .. })
        {
            let disp = if aop == AluOp::Add { imm } else { imm.wrapping_neg() };
            let (l, l_own) = self.read_vreg(lhs, width, dst_avoid, cg);
            if let Some(d) = self.alloc_temp_gpr(dst_avoid | (1 << l)) {
                self.buf.lea_r32_mem(d, l, disp);
                if l_own { self.free_temp_gpr(l); }
                self.bind_def_temp(dst, d, width, cg);
                return if aop == AluOp::Add { FlagKind::Add } else { FlagKind::Sub };
            }
            if l_own { self.free_temp_gpr(l); }
        }

        let (xop, eff_imm, kind) = match aop {
            AluOp::Add | AluOp::Cmn => (X64Alu::Add, imm, FlagKind::Add),
            AluOp::Sub => (X64Alu::Sub, imm, FlagKind::Sub),
            AluOp::Adc => {
                self.buf.bt_r32_imm8(R15, 29);
                (X64Alu::Adc, imm, FlagKind::Add)
            }
            AluOp::Sbc => {
                self.buf.bt_r32_imm8(R15, 29);
                self.buf.cmc();
                (X64Alu::Sbb, imm, FlagKind::Sub)
            }
            AluOp::And => (X64Alu::And, imm, FlagKind::Logical),
            AluOp::Bic => (X64Alu::And, !imm, FlagKind::Logical),
            AluOp::Or => (X64Alu::Or, imm, FlagKind::Logical),
            AluOp::Xor | AluOp::Teq => (X64Alu::Xor, imm, FlagKind::Logical),
            _ => unreachable!(),
        };
        let d_avoid = if aop.is_compare() { 0 } else { dst_avoid };
        let d = self.load_vreg_owned_opt(lhs, width, d_avoid, !aop.is_compare(), cg).0;
        if w64 {
            self.buf.alu_r64_imm32(xop, d, eff_imm);
        } else {
            self.buf.alu_r32_imm32(xop, d, eff_imm);
        }
        if aop.is_compare() {
            self.free_temp_gpr(d);
        } else {
            self.bind_def_temp(dst, d, width, cg);
        }
        kind
    }

    fn emit_alu_to_host(
        &mut self,
        dst_r: u8,
        aop: AluOp,
        lhs: VReg,
        rhs: VReg,
        emit_test: bool,
        cg: &mut CodegenScratch,
    ) -> Option<FlagKind> {
        if aop.is_compare() || matches!(aop, AluOp::Not | AluOp::Neg | AluOp::Rsb | AluOp::Rsc) {
            return None;
        }
        let lhs_in_dst = self.vreg_in_host(lhs, dst_r, cg);
        let rhs_in_dst = self.vreg_in_host(rhs, dst_r, cg);
        if !aop.is_commutative() && !lhs_in_dst && rhs_in_dst {
            return None;
        }
        if aop == AluOp::Mul {
            let other = if !lhs_in_dst && rhs_in_dst {
                lhs
            } else {
                self.load_vreg_into(dst_r, lhs, IrWidth::W32, cg);
                rhs
            };
            let (r, r_own) = self.read_vreg(other, IrWidth::W32, 0, cg);
            self.buf.imul_r32_r32(dst_r, r);
            if emit_test {
                self.buf.test_r32_r32(dst_r, dst_r);
            }
            if r_own {
                self.free_temp_gpr(r);
            }
            return Some(FlagKind::Logical);
        }
        if aop == AluOp::Bic {
            self.load_vreg_into(dst_r, lhs, IrWidth::W32, cg);
            let r = self.load_vreg_owned(rhs, IrWidth::W32, 1 << dst_r, cg);
            self.buf.not_r32(r);
            self.buf.alu_r32_r32(X64Alu::And, dst_r, r);
            self.free_temp_gpr(r);
            return Some(FlagKind::Logical);
        }
        if !emit_test
            && aop == AluOp::Add
            && !lhs_in_dst
            && !rhs_in_dst
            && !matches!(cg.get_vloc(lhs, self.block_gen), VLoc::Const { .. } | VLoc::Spill { .. })
            && !matches!(cg.get_vloc(rhs, self.block_gen), VLoc::Const { .. } | VLoc::Spill { .. })
        {
            let (l, l_own) = self.read_vreg(lhs, IrWidth::W32, 0, cg);
            let (r, r_own) = self.read_vreg(rhs, IrWidth::W32, 1 << l, cg);
            if r != RSP {
                self.buf.lea_r32_sib(dst_r, l, r, 1, 0);
            } else {
                if dst_r != l {
                    self.buf.mov_r32_r32(dst_r, l);
                }
                self.buf.alu_r32_r32(X64Alu::Add, dst_r, r);
            }
            if r_own {
                self.free_temp_gpr(r);
            }
            if l_own {
                self.free_temp_gpr(l);
            }
            return Some(FlagKind::Add);
        }
        let other = if !lhs_in_dst && rhs_in_dst && aop.is_commutative() {
            lhs
        } else {
            self.load_vreg_into(dst_r, lhs, IrWidth::W32, cg);
            rhs
        };
        let (r, r_own) = self.read_vreg(other, IrWidth::W32, 0, cg);
        let (xop, kind) = match aop {
            AluOp::Add => (X64Alu::Add, FlagKind::Add),
            AluOp::Sub => (X64Alu::Sub, FlagKind::Sub),
            AluOp::Adc => {
                self.buf.bt_r32_imm8(R15, 29);
                (X64Alu::Adc, FlagKind::Add)
            }
            AluOp::Sbc => {
                self.buf.bt_r32_imm8(R15, 29);
                self.buf.cmc();
                (X64Alu::Sbb, FlagKind::Sub)
            }
            AluOp::And => (X64Alu::And, FlagKind::Logical),
            AluOp::Or => (X64Alu::Or, FlagKind::Logical),
            AluOp::Xor => (X64Alu::Xor, FlagKind::Logical),
            _ => unreachable!(),
        };
        self.buf.alu_r32_r32(xop, dst_r, r);
        if r_own {
            self.free_temp_gpr(r);
        }
        Some(kind)
    }

    fn emit_alu_imm_to_host(
        &mut self,
        dst_r: u8,
        aop: AluOp,
        lhs: VReg,
        imm: i32,
        emit_test: bool,
        cg: &mut CodegenScratch,
    ) -> Option<FlagKind> {
        if aop.is_compare() || aop.is_unary() {
            return None;
        }
        if matches!(aop, AluOp::Rsb | AluOp::Rsc) {
            if self.vreg_in_host(lhs, dst_r, cg) {
                return None;
            }
            let (l, l_own) = self.read_vreg(lhs, IrWidth::W32, 0, cg);
            self.buf.mov_r32_imm32(dst_r, imm as u32);
            if aop == AluOp::Rsc {
                self.buf.bt_r32_imm8(R15, 29);
                self.buf.cmc();
                self.buf.alu_r32_r32(X64Alu::Sbb, dst_r, l);
            } else {
                self.buf.alu_r32_r32(X64Alu::Sub, dst_r, l);
            }
            if l_own {
                self.free_temp_gpr(l);
            }
            return Some(FlagKind::Sub);
        }
        if aop == AluOp::Mul {
            self.load_vreg_into(dst_r, lhs, IrWidth::W32, cg);
            let tmp = self.alloc_temp_or_spill(1 << dst_r, cg);
            self.buf.mov_r32_imm32(tmp, imm as u32);
            self.buf.imul_r32_r32(dst_r, tmp);
            if emit_test {
                self.buf.test_r32_r32(dst_r, dst_r);
            }
            self.free_temp_gpr(tmp);
            return Some(FlagKind::Logical);
        }
        if !emit_test
            && (aop == AluOp::Add || (aop == AluOp::Sub && imm != i32::MIN))
            && !self.vreg_in_host(lhs, dst_r, cg)
            && !matches!(cg.get_vloc(lhs, self.block_gen), VLoc::Const { .. } | VLoc::Spill { .. })
        {
            let disp = if aop == AluOp::Add { imm } else { imm.wrapping_neg() };
            let (l, l_own) = self.read_vreg(lhs, IrWidth::W32, 0, cg);
            self.buf.lea_r32_mem(dst_r, l, disp);
            if l_own {
                self.free_temp_gpr(l);
            }
            return Some(if aop == AluOp::Add { FlagKind::Add } else { FlagKind::Sub });
        }
        self.load_vreg_into(dst_r, lhs, IrWidth::W32, cg);
        let (xop, eff_imm, kind) = match aop {
            AluOp::Add => (X64Alu::Add, imm, FlagKind::Add),
            AluOp::Sub => (X64Alu::Sub, imm, FlagKind::Sub),
            AluOp::Adc => {
                self.buf.bt_r32_imm8(R15, 29);
                (X64Alu::Adc, imm, FlagKind::Add)
            }
            AluOp::Sbc => {
                self.buf.bt_r32_imm8(R15, 29);
                self.buf.cmc();
                (X64Alu::Sbb, imm, FlagKind::Sub)
            }
            AluOp::And => (X64Alu::And, imm, FlagKind::Logical),
            AluOp::Bic => (X64Alu::And, !imm, FlagKind::Logical),
            AluOp::Or => (X64Alu::Or, imm, FlagKind::Logical),
            AluOp::Xor => (X64Alu::Xor, imm, FlagKind::Logical),
            _ => unreachable!(),
        };
        self.buf.alu_r32_imm32(xop, dst_r, eff_imm);
        Some(kind)
    }

    fn emit_load_fused_alu_to_host(
        &mut self,
        dst_r: u8,
        fop: FusedAluOp,
        base: VReg,
        disp: i32,
        cg: &mut CodegenScratch,
    ) -> FlagKind {
        let (xop, kind) = match fop {
            FusedAluOp::Add => (X64Alu::Add, FlagKind::Add),
            FusedAluOp::Sub => (X64Alu::Sub, FlagKind::Sub),
            FusedAluOp::And => (X64Alu::And, FlagKind::Logical),
            FusedAluOp::Or => (X64Alu::Or, FlagKind::Logical),
            FusedAluOp::Xor => (X64Alu::Xor, FlagKind::Logical),
            FusedAluOp::Cmp => unreachable!(),
        };
        let (base_r, b_own) = self.read_vreg(base, IrWidth::W32, 0, cg);
        let ea = if disp != 0 || base_r == RSP {
            let t = if b_own && base_r != RSP {
                base_r
            } else {
                self.alloc_temp_or_spill(1 << base_r, cg)
            };
            if disp != 0 {
                self.buf.lea_r32_mem(t, base_r, disp);
            } else if t != base_r {
                self.buf.mov_r32_r32(t, base_r);
            }
            if b_own && base_r != t {
                self.free_temp_gpr(base_r);
            }
            (t, true)
        } else {
            (base_r, b_own)
        };
        self.buf.alu_r32_sib(xop, dst_r, R12, ea.0, 1, 0);
        if ea.1 {
            self.free_temp_gpr(ea.0);
        }
        kind
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_load_fused_alu_raw(
        &mut self,
        dst: VReg,
        fop: FusedAluOp,
        acc: VReg,
        base: VReg,
        disp: i32,
        width: IrWidth,
        dst_avoid: u32,
        cg: &mut CodegenScratch,
    ) -> FlagKind {
        let (xop, kind) = match fop {
            FusedAluOp::Add => (X64Alu::Add, FlagKind::Add),
            FusedAluOp::Sub => (X64Alu::Sub, FlagKind::Sub),
            FusedAluOp::Cmp => (X64Alu::Cmp, FlagKind::Sub),
            FusedAluOp::And => (X64Alu::And, FlagKind::Logical),
            FusedAluOp::Or => (X64Alu::Or, FlagKind::Logical),
            FusedAluOp::Xor => (X64Alu::Xor, FlagKind::Logical),
        };
        if self.options.memory_mode == (MemoryMode::Fastmem { mask: None }) && width == IrWidth::W32 {
            let d_avoid = if fop == FusedAluOp::Cmp { 0 } else { dst_avoid };
            let d = self
                .load_vreg_owned_opt(
                    acc,
                    IrWidth::W32,
                    d_avoid,
                    acc != base && fop != FusedAluOp::Cmp,
                    cg,
                )
                .0;
            let (base_r, b_own) = self.read_vreg(base, IrWidth::W32, 1 << d, cg);
            let ea = if disp != 0 || base_r == RSP {
                let t = if b_own && base_r != RSP {
                    base_r
                } else {
                    self.alloc_temp_or_spill((1 << d) | (1 << base_r), cg)
                };
                if disp != 0 {
                    self.buf.lea_r32_mem(t, base_r, disp);
                } else if t != base_r {
                    self.buf.mov_r32_r32(t, base_r);
                }
                if b_own && base_r != t {
                    self.free_temp_gpr(base_r);
                }
                (t, true)
            } else {
                (base_r, b_own)
            };
            self.buf.alu_r32_sib(xop, d, R12, ea.0, 1, 0);
            if ea.1 {
                self.free_temp_gpr(ea.0);
            }
            if fop == FusedAluOp::Cmp {
                self.free_temp_gpr(d);
            } else {
                self.bind_def_temp(dst, d, IrWidth::W32, cg);
            }
            return kind;
        }
        // Fallback when not unmasked fastmem.
        let tmp = if self.options.memory_mode == MemoryMode::PageTable {
            let keep_r10_r11 = self.has_pinned_regs() && width != IrWidth::W64;
            let pt_clobber = if keep_r10_r11 {
                (1 << RAX) | (1 << RCX) | (1 << RDX)
            } else {
                self.stub_clobber_mask()
            };
            if !self.has_pinned_regs() {
                self.flush_gpr_all();
            }
            self.vacate_temps(pt_clobber, cg);
            self.invalidate_gpr_mask(
                (1 << RCX)
                    | (1 << RDX)
                    | if keep_r10_r11 {
                        0
                    } else {
                        (1 << R10) | if width == IrWidth::W64 { 1 << R11 } else { 0 }
                    },
            );
            self.emit_load_into(RAX, base, disp, width, false, false, cg);
            self.live_temp_mask |= 1u32 << RAX;
            RAX
        } else {
            let t = self.alloc_temp_or_spill(0, cg);
            self.emit_load_into(t, base, disp, width, false, false, cg);
            t
        };
        let d = self.load_vreg_owned(acc, width, dst_avoid | (1 << tmp), cg);
        self.buf.alu_r32_r32(xop, d, tmp);
        self.free_temp_gpr(tmp);
        if fop == FusedAluOp::Cmp {
            self.free_temp_gpr(d);
        } else {
            self.bind_def_temp(dst, d, width, cg);
        }
        kind
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_mul_wide(
        &mut self,
        dst_lo: VReg,
        dst_hi: VReg,
        lhs: VReg,
        rhs: VReg,
        acc_lo: VReg,
        acc_hi: VReg,
        signed: bool,
        set_flags: FlagMask,
        cg: &mut CodegenScratch,
    ) {
        self.vacate_temps((1 << RAX) | (1 << RCX) | (1 << RDX), cg);
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX));
        self.load_vreg_into(RAX, lhs, IrWidth::W32, cg);
        self.load_vreg_into(RCX, rhs, IrWidth::W32, cg);
        if signed {
            self.buf.movsxd_r64_r32(RAX, RAX);
            self.buf.movsxd_r64_r32(RCX, RCX);
        }
        self.buf.imul_r64_r64(RAX, RCX);
        if acc_lo.is_some() {
            self.load_vreg_into(RCX, acc_lo, IrWidth::W32, cg);
            if acc_hi.is_some() {
                self.load_vreg_into(RDX, acc_hi, IrWidth::W32, cg);
                self.buf.shift_r64_imm(ShiftOp::Shl, RDX, 32);
                self.buf.alu_r64_r64(X64Alu::Or, RCX, RDX);
            }
            self.buf.alu_r64_r64(X64Alu::Add, RAX, RCX);
        }
        if !set_flags.is_empty() {
            self.vacate_temps(1 << R10, cg);
            self.invalidate_gpr_mask(1 << R10);
            self.buf.mov_r64_r64(R10, RAX);
            self.buf.test_r64_r64(R10, R10);
            self.update_logical_flags(None, set_flags);
            self.buf.mov_r64_r64(RAX, R10);
        }
        if dst_hi.is_some() {
            self.live_temp_mask |= 1u32 << RAX;
            let rh = self.alloc_temp_or_spill(1 << RAX, cg);
            self.buf.mov_r64_r64(rh, RAX);
            self.buf.shift_r64_imm(ShiftOp::Shr, rh, 32);
            self.free_temp_gpr(RAX);
            self.bind_def_temp(dst_hi, rh, IrWidth::W32, cg);
        }
        if dst_lo.is_some() {
            self.buf.mov_r32_r32(RAX, RAX);
            self.bind_def_temp(dst_lo, RAX, IrWidth::W32, cg);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_div(
        &mut self,
        dst_q: VReg,
        dst_r: VReg,
        lhs: VReg,
        rhs: VReg,
        signed: bool,
        width: IrWidth,
        cg: &mut CodegenScratch,
    ) {
        let w64 = width == IrWidth::W64;
        self.vacate_temps((1 << RAX) | (1 << RCX) | (1 << RDX), cg);
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX));
        self.load_vreg_into(RAX, lhs, width, cg);
        self.load_vreg_into(RCX, rhs, width, cg);

        // Guard divide-by-zero (`q = 0, r = lhs`) to avoid host `#DE`.
        if w64 {
            self.buf.test_r64_r64(RCX, RCX);
        } else {
            self.buf.test_r32_r32(RCX, RCX);
        }
        let j_zero = self.buf.jcc_rel8(cc::Z);

        // Guard signed `MIN / -1` overflow (`q = MIN, r = 0`).
        let j_ovf = if signed {
            if w64 {
                self.buf.alu_r64_imm32(X64Alu::Cmp, RCX, -1);
                let j_ok = self.buf.jcc_rel8(cc::NE);
                self.buf.mov_r64_imm64(RDX, i64::MIN as u64);
                self.buf.alu_r64_r64(X64Alu::Cmp, RAX, RDX);
                let j_m = self.buf.jcc_rel8(cc::E);
                self.buf.patch_rel8(j_ok, self.buf.pos());
                Some(j_m)
            } else {
                self.buf.alu_r32_imm32(X64Alu::Cmp, RCX, -1);
                let j_ok = self.buf.jcc_rel8(cc::NE);
                self.buf.alu_r32_imm32(X64Alu::Cmp, RAX, i32::MIN);
                let j_m = self.buf.jcc_rel8(cc::E);
                self.buf.patch_rel8(j_ok, self.buf.pos());
                Some(j_m)
            }
        } else {
            None
        };

        if w64 {
            if signed {
                emit_cqo(&mut self.buf);
                emit_idiv_r64(&mut self.buf, RCX);
            } else {
                self.buf.mov_r32_imm32(RDX, 0);
                emit_div_r64(&mut self.buf, RCX);
            }
        } else if signed {
            self.buf.cdq();
            self.buf.idiv_r32(RCX);
        } else {
            self.buf.mov_r32_imm32(RDX, 0);
            self.buf.div_r32(RCX);
        }
        let j_done = self.buf.jmp_rel8();

        self.buf.patch_rel8(j_zero, self.buf.pos());
        if w64 {
            self.buf.mov_r64_r64(RDX, RAX);
        } else {
            self.buf.mov_r32_r32(RDX, RAX);
        }
        self.buf.mov_r32_imm32(RAX, 0);
        let j_done2 = if let Some(jo) = j_ovf {
            let d = self.buf.jmp_rel8();
            self.buf.patch_rel8(jo, self.buf.pos());
            self.buf.mov_r32_imm32(RDX, 0);
            Some(d)
        } else {
            None
        };

        let end = self.buf.pos();
        self.buf.patch_rel8(j_done, end);
        if let Some(d2) = j_done2 {
            self.buf.patch_rel8(d2, end);
        }

        if dst_r.is_some() {
            self.bind_def_temp(dst_r, RDX, width, cg);
        }
        if dst_q.is_some() {
            self.bind_def_temp(dst_q, RAX, width, cg);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_shift(
        &mut self,
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: VReg,
        width: IrWidth,
        set_flags: FlagMask,
        cg: &mut CodegenScratch,
    ) {
        if set_flags.contains(FlagMask::C) {
            self.emit_shift_carry(dst, kind, src, amount, width, set_flags, cg);
            return;
        }
        let w64 = width == IrWidth::W64;
        let bits = width.bits();
        self.vacate_temps((1 << RCX) | (1 << RDX), cg);
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX));
        let flag_clobber = if set_flags.is_empty() {
            0
        } else {
            let m = flag_pack_clobber_mask(set_flags, false);
            self.vacate_temps(m, cg);
            self.invalidate_gpr_mask(m & !(1 << RAX));
            m
        };
        let d = self
            .load_vreg_owned_opt(
                src,
                width,
                (1 << RCX) | (1 << RDX) | flag_clobber,
                src != amount,
                cg,
            )
            .0;
        self.load_vreg_into(RCX, amount, IrWidth::W32, cg);
        self.buf.alu_r32_imm32(X64Alu::And, RCX, 0xFF);

        match kind {
            ShiftKind::Ror => {
                if w64 {
                    self.buf.shift_r64_cl(ShiftOp::Ror, d);
                } else {
                    self.buf.shift_r32_cl(ShiftOp::Ror, d);
                }
            }
            ShiftKind::Lsl | ShiftKind::Lsr | ShiftKind::Asr => {
                self.buf.alu_r32_imm32(X64Alu::Cmp, RCX, bits as i32);
                let j_ge = self.buf.jcc_rel8(cc::AE);
                let sop = match kind {
                    ShiftKind::Lsl => ShiftOp::Shl,
                    ShiftKind::Lsr => ShiftOp::Shr,
                    _ => ShiftOp::Sar,
                };
                if w64 {
                    self.buf.shift_r64_cl(sop, d);
                } else {
                    self.buf.shift_r32_cl(sop, d);
                }
                let j_done = self.buf.jmp_rel8();
                self.buf.patch_rel8(j_ge, self.buf.pos());
                if kind == ShiftKind::Asr {
                    if w64 {
                        self.buf.shift_r64_imm(ShiftOp::Sar, d, 63);
                    } else {
                        self.buf.shift_r32_imm(ShiftOp::Sar, d, 31);
                    }
                } else {
                    self.buf.mov_r32_imm32(d, 0);
                }
                self.buf.patch_rel8(j_done, self.buf.pos());
            }
        }
        mask_to_narrow_width(&mut self.buf, d, width);
        if !set_flags.is_empty() {
            if w64 { self.buf.test_r64_r64(d, d); } else { self.buf.test_r32_r32(d, d); }
            self.pack_flags_from_kind(FlagKind::Logical, set_flags);
        }
        self.bind_def_temp(dst, d, width, cg);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_shift_imm(
        &mut self,
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: u8,
        width: IrWidth,
        set_flags: FlagMask,
        cg: &mut CodegenScratch,
    ) {
        let w64 = width == IrWidth::W64;
        let bits = width.bits() as u8;
        let need_c = set_flags.contains(FlagMask::C);
        if need_c {
            self.vacate_temps(1 << RDX, cg);
            self.invalidate_gpr_mask(1 << RDX);
        }
        let flag_clobber = if set_flags.is_empty() {
            0
        } else {
            let m = flag_pack_clobber_mask(set_flags, need_c);
            self.vacate_temps(m, cg);
            self.invalidate_gpr_mask(m & !(1 << RAX));
            m
        };
        let (d, reused) = self.load_vreg_owned_opt(
            src,
            width,
            flag_clobber | if need_c { 1 << RDX } else { 0 },
            true,
            cg,
        );
        let mut carry_reg: Option<u8> = None;

        match (kind, amount) {
            (_, 0) => {} // amount == 0 preserves value and carry!
            (ShiftKind::Lsl, n) => {
                if n >= bits {
                    if need_c {
                        if n == bits {
                            self.buf.mov_r32_r32(RDX, d);
                            self.buf.alu_r32_imm32(X64Alu::And, RDX, 1);
                        } else {
                            self.buf.mov_r32_imm32(RDX, 0);
                        }
                        carry_reg = Some(RDX);
                    }
                    self.buf.mov_r32_imm32(d, 0);
                } else {
                    if need_c {
                        if w64 {
                            self.buf.mov_r64_r64(RDX, d);
                            self.buf.shift_r64_imm(ShiftOp::Shr, RDX, bits - n);
                        } else {
                            self.buf.mov_r32_r32(RDX, d);
                            self.buf.shift_r32_imm(ShiftOp::Shr, RDX, bits - n);
                        }
                        self.buf.alu_r32_imm32(X64Alu::And, RDX, 1);
                        carry_reg = Some(RDX);
                    }
                    if w64 { self.buf.shift_r64_imm(ShiftOp::Shl, d, n); } else { self.buf.shift_r32_imm(ShiftOp::Shl, d, n); }
                }
            }
            (ShiftKind::Lsr, n) => {
                if n >= bits {
                    if need_c {
                        if n == bits {
                            if w64 {
                                self.buf.mov_r64_r64(RDX, d);
                                self.buf.shift_r64_imm(ShiftOp::Shr, RDX, bits - 1);
                            } else {
                                self.buf.mov_r32_r32(RDX, d);
                                self.buf.shift_r32_imm(ShiftOp::Shr, RDX, bits - 1);
                            }
                        } else {
                            self.buf.mov_r32_imm32(RDX, 0);
                        }
                        carry_reg = Some(RDX);
                    }
                    self.buf.mov_r32_imm32(d, 0);
                } else {
                    if need_c {
                        if w64 {
                            self.buf.mov_r64_r64(RDX, d);
                            if n > 1 { self.buf.shift_r64_imm(ShiftOp::Shr, RDX, n - 1); }
                        } else {
                            self.buf.mov_r32_r32(RDX, d);
                            if n > 1 { self.buf.shift_r32_imm(ShiftOp::Shr, RDX, n - 1); }
                        }
                        self.buf.alu_r32_imm32(X64Alu::And, RDX, 1);
                        carry_reg = Some(RDX);
                    }
                    if w64 { self.buf.shift_r64_imm(ShiftOp::Shr, d, n); } else { self.buf.shift_r32_imm(ShiftOp::Shr, d, n); }
                }
            }
            (ShiftKind::Asr, n) => {
                let clamp = n.min(bits - 1);
                if need_c {
                    let c_bit = if n >= bits { bits - 1 } else { n - 1 };
                    if w64 {
                        self.buf.mov_r64_r64(RDX, d);
                        if c_bit > 0 { self.buf.shift_r64_imm(ShiftOp::Shr, RDX, c_bit); }
                    } else {
                        self.buf.mov_r32_r32(RDX, d);
                        if c_bit > 0 { self.buf.shift_r32_imm(ShiftOp::Shr, RDX, c_bit); }
                    }
                    self.buf.alu_r32_imm32(X64Alu::And, RDX, 1);
                    carry_reg = Some(RDX);
                }
                if w64 { self.buf.shift_r64_imm(ShiftOp::Sar, d, clamp); } else { self.buf.shift_r32_imm(ShiftOp::Sar, d, clamp); }
            }
            (ShiftKind::Ror, n) => {
                let eff = n % bits;
                if w64 { self.buf.shift_r64_imm(ShiftOp::Ror, d, eff); } else { self.buf.shift_r32_imm(ShiftOp::Ror, d, eff); }
                if need_c {
                    if w64 {
                        self.buf.mov_r64_r64(RDX, d);
                        self.buf.shift_r64_imm(ShiftOp::Shr, RDX, bits - 1);
                    } else {
                        self.buf.mov_r32_r32(RDX, d);
                        self.buf.shift_r32_imm(ShiftOp::Shr, RDX, bits - 1);
                    }
                    carry_reg = Some(RDX);
                }
            }
        }
        if amount > 0 || !reused {
            mask_to_narrow_width(&mut self.buf, d, width);
        } else {
            mask_to_width(&mut self.buf, d, width);
        }
        if set_flags.intersects(FlagMask::NZC) {
            if w64 { self.buf.test_r64_r64(d, d); } else { self.buf.test_r32_r32(d, d); }
            self.update_logical_flags(carry_reg, set_flags);
        }
        self.bind_def_temp(dst, d, width, cg);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_shift_carry(
        &mut self,
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: VReg,
        width: IrWidth,
        set_flags: FlagMask,
        cg: &mut CodegenScratch,
    ) {
        self.vacate_temps((1 << RAX) | (1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11), cg);
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11));
        if width == IrWidth::W32 {
            self.load_vreg_into(RAX, src, IrWidth::W32, cg);
            self.load_vreg_into(RCX, amount, IrWidth::W32, cg);
            let stub = match kind {
                ShiftKind::Lsl => StubId::ShiftLslC,
                ShiftKind::Lsr => StubId::ShiftLsrC,
                ShiftKind::Asr => StubId::ShiftAsrC,
                ShiftKind::Ror => StubId::ShiftRorC,
            };
            self.stub_call(stub);
            self.buf.mov_r32_r32(R10, RAX);
            if set_flags.intersects(FlagMask::NZC) {
                self.buf.test_r32_r32(R10, R10);
                self.update_logical_flags(Some(RDX), set_flags);
            }
            self.bind_def_temp(dst, R10, IrWidth::W32, cg);
            return;
        }
        // Generic W64 (or narrowed) inline shift-with-carry matching ARM semantics.
        self.load_vreg_into(RAX, src, width, cg);
        self.load_vreg_into(RCX, amount, IrWidth::W32, cg);
        self.buf.mov_r32_r32(RDX, R15);
        self.buf.shift_r32_imm(ShiftOp::Shr, RDX, 29);
        self.buf.alu_r32_imm32(X64Alu::And, RDX, 1);
        self.buf.alu_r32_imm32(X64Alu::And, RCX, 0xFF);
        let j_z = self.buf.jcc_rel8(cc::Z);
        match kind {
            ShiftKind::Ror => {
                self.buf.shift_r64_cl(ShiftOp::Ror, RAX);
                self.buf.mov_r64_r64(RDX, RAX);
                self.buf.shift_r64_imm(ShiftOp::Shr, RDX, 63);
            }
            ShiftKind::Lsl => {
                self.buf.alu_r32_imm32(X64Alu::Cmp, RCX, 64);
                let j_gt = self.buf.jcc_rel8(cc::A);
                let j_eq = self.buf.jcc_rel8(cc::E);
                self.buf.shift_r64_cl(ShiftOp::Shl, RAX);
                self.buf.mov_r32_imm32(RDX, 0);
                self.buf.setcc_r8(cc::C, RDX);
                let j_d1 = self.buf.jmp_rel8();
                self.buf.patch_rel8(j_eq, self.buf.pos());
                self.buf.mov_r32_r32(RDX, RAX);
                self.buf.alu_r32_imm32(X64Alu::And, RDX, 1);
                self.buf.mov_r32_imm32(RAX, 0);
                let j_d2 = self.buf.jmp_rel8();
                self.buf.patch_rel8(j_gt, self.buf.pos());
                self.buf.mov_r32_imm32(RAX, 0);
                self.buf.mov_r32_imm32(RDX, 0);
                let end = self.buf.pos();
                self.buf.patch_rel8(j_d1, end);
                self.buf.patch_rel8(j_d2, end);
            }
            ShiftKind::Lsr => {
                self.buf.alu_r32_imm32(X64Alu::Cmp, RCX, 64);
                let j_gt = self.buf.jcc_rel8(cc::A);
                let j_eq = self.buf.jcc_rel8(cc::E);
                self.buf.shift_r64_cl(ShiftOp::Shr, RAX);
                self.buf.mov_r32_imm32(RDX, 0);
                self.buf.setcc_r8(cc::C, RDX);
                let j_d1 = self.buf.jmp_rel8();
                self.buf.patch_rel8(j_eq, self.buf.pos());
                self.buf.mov_r64_r64(RDX, RAX);
                self.buf.shift_r64_imm(ShiftOp::Shr, RDX, 63);
                self.buf.mov_r32_imm32(RAX, 0);
                let j_d2 = self.buf.jmp_rel8();
                self.buf.patch_rel8(j_gt, self.buf.pos());
                self.buf.mov_r32_imm32(RAX, 0);
                self.buf.mov_r32_imm32(RDX, 0);
                let end = self.buf.pos();
                self.buf.patch_rel8(j_d1, end);
                self.buf.patch_rel8(j_d2, end);
            }
            ShiftKind::Asr => {
                self.buf.alu_r32_imm32(X64Alu::Cmp, RCX, 64);
                let j_ge = self.buf.jcc_rel8(cc::AE);
                self.buf.shift_r64_cl(ShiftOp::Sar, RAX);
                self.buf.mov_r32_imm32(RDX, 0);
                self.buf.setcc_r8(cc::C, RDX);
                let j_d1 = self.buf.jmp_rel8();
                self.buf.patch_rel8(j_ge, self.buf.pos());
                self.buf.shift_r64_imm(ShiftOp::Sar, RAX, 63);
                self.buf.mov_r32_r32(RDX, RAX);
                self.buf.alu_r32_imm32(X64Alu::And, RDX, 1);
                self.buf.patch_rel8(j_d1, self.buf.pos());
            }
        }
        self.buf.patch_rel8(j_z, self.buf.pos());
        self.buf.mov_r64_r64(R10, RAX);
        if set_flags.intersects(FlagMask::NZC) {
            self.buf.test_r64_r64(R10, R10);
            self.update_logical_flags(Some(RDX), set_flags);
        }
        self.bind_def_temp(dst, R10, width, cg);
    }

    fn emit_rrx(
        &mut self,
        dst: VReg,
        src: VReg,
        width: IrWidth,
        set_flags: FlagMask,
        cg: &mut CodegenScratch,
    ) {
        let w64 = width == IrWidth::W64;
        let bits = width.bits() as u8;
        let need_c = set_flags.contains(FlagMask::C);
        let flag_clobber = if set_flags.intersects(FlagMask::NZC) {
            flag_pack_clobber_mask(set_flags, need_c)
        } else {
            0
        };
        self.vacate_temps((1 << RAX) | flag_clobber | if need_c { 1 << RDX } else { 0 }, cg);
        if need_c || (flag_clobber & !(1 << RAX)) != 0 {
            self.invalidate_gpr_mask((flag_clobber & !(1 << RAX)) | if need_c { 1 << RDX } else { 0 });
        }
        let d = self.load_vreg_owned(
            src,
            width,
            (1 << RAX) | flag_clobber | if need_c { 1 << RDX } else { 0 },
            cg,
        );
        if need_c {
            self.buf.mov_r32_r32(RDX, d);
            self.buf.alu_r32_imm32(X64Alu::And, RDX, 1);
        }
        if w64 {
            self.buf.shift_r64_imm(ShiftOp::Shr, d, 1);
            self.buf.mov_r32_r32(RAX, R15);
            self.buf.shift_r32_imm(ShiftOp::Shr, RAX, 29);
            self.buf.alu_r32_imm32(X64Alu::And, RAX, 1);
            self.buf.shift_r64_imm(ShiftOp::Shl, RAX, 63);
            self.buf.alu_r64_r64(X64Alu::Or, d, RAX);
        } else {
            self.buf.shift_r32_imm(ShiftOp::Shr, d, 1);
            self.buf.mov_r32_r32(RAX, R15);
            self.buf.alu_r32_imm32(X64Alu::And, RAX, 0x2000_0000);
            let dst_bit = bits - 1;
            if dst_bit >= 29 {
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, dst_bit - 29);
            } else {
                self.buf.shift_r32_imm(ShiftOp::Shr, RAX, 29 - dst_bit);
            }
            self.buf.alu_r32_r32(X64Alu::Or, d, RAX);
        }
        if set_flags.intersects(FlagMask::NZC) {
            if w64 { self.buf.test_r64_r64(d, d); } else { self.buf.test_r32_r32(d, d); }
            self.update_logical_flags(need_c.then_some(RDX), set_flags);
        }
        self.bind_def_temp(dst, d, width, cg);
    }

    fn emit_clz(&mut self, dst: VReg, src: VReg, width: IrWidth, cg: &mut CodegenScratch) {
        let bits = width.bits();
        if width == IrWidth::W64 {
            let s = self.load_vreg_owned(src, IrWidth::W64, 0, cg);
            let tmp = self.alloc_temp_or_spill(1 << s, cg);
            self.buf.mov_r64_r64(tmp, s);
            self.buf.shift_r64_imm(ShiftOp::Shr, tmp, 32);
            self.buf.test_r32_r32(tmp, tmp);
            let j_hi = self.buf.jcc_rel8(cc::NZ);
            // High 32 bits are 0: check low 32 bits.
            self.buf.test_r32_r32(s, s);
            let j_all_zero = self.buf.jcc_rel8(cc::Z);
            self.buf.bsr_r32(s, s);
            self.buf.alu_r32_imm32(X64Alu::Xor, s, 31);
            self.buf.alu_r32_imm32(X64Alu::Add, s, 32);
            let j_d1 = self.buf.jmp_rel8();
            self.buf.patch_rel8(j_all_zero, self.buf.pos());
            self.buf.mov_r32_imm32(s, 64);
            let j_d2 = self.buf.jmp_rel8();
            self.buf.patch_rel8(j_hi, self.buf.pos());
            self.buf.bsr_r32(s, tmp);
            self.buf.alu_r32_imm32(X64Alu::Xor, s, 31);
            let end = self.buf.pos();
            self.buf.patch_rel8(j_d1, end);
            self.buf.patch_rel8(j_d2, end);
            self.free_temp_gpr(tmp);
            self.bind_def_temp(dst, s, IrWidth::W64, cg);
            return;
        }
        let s = self.load_vreg_owned(src, width, 0, cg);
        mask_to_width(&mut self.buf, s, width);
        self.buf.test_r32_r32(s, s);
        let j_z = self.buf.jcc_rel8(cc::Z);
        self.buf.bsr_r32(s, s);
        self.buf.alu_r32_imm32(X64Alu::Xor, s, 31);
        if bits < 32 {
            self.buf.alu_r32_imm32(X64Alu::Sub, s, (32 - bits) as i32);
        }
        let j_d = self.buf.jmp_rel8();
        self.buf.patch_rel8(j_z, self.buf.pos());
        self.buf.mov_r32_imm32(s, bits);
        self.buf.patch_rel8(j_d, self.buf.pos());
        self.bind_def_temp(dst, s, width, cg);
    }

    fn emit_saturate_op(
        &mut self,
        dst: VReg,
        sop: SatOp,
        lhs: VReg,
        rhs: VReg,
        width_bits: u8,
        cg: &mut CodegenScratch,
    ) {
        self.vacate_temps((1 << RAX) | (1 << R10) | (1 << R11), cg);
        self.invalidate_gpr_mask((1 << R10) | (1 << R11));
        match sop {
            SatOp::QAdd | SatOp::QSub | SatOp::QDAdd | SatOp::QDSub => {
                // Convention matching `emit_x64`: `lhs = Rm`, `rhs = Rn`;
                // `QDAdd = sat(Rm + sat(2*Rn))`, `QDSub = sat(Rm - sat(2*Rn))`.
                self.load_vreg_into(R11, lhs, IrWidth::W32, cg);
                self.buf.movsxd_r64_r32(R11, R11);
                self.load_vreg_into(RAX, rhs, IrWidth::W32, cg);
                self.buf.movsxd_r64_r32(RAX, RAX);
                if matches!(sop, SatOp::QDAdd | SatOp::QDSub) {
                    self.buf.shift_r64_imm(ShiftOp::Shl, RAX, 1);
                    self.emit_saturate_val(RAX, RAX, 32, false);
                    self.buf.movsxd_r64_r32(RAX, RAX);
                }
                if matches!(sop, SatOp::QAdd | SatOp::QDAdd) {
                    self.buf.alu_r64_r64(X64Alu::Add, R11, RAX);
                } else {
                    self.buf.alu_r64_r64(X64Alu::Sub, R11, RAX);
                }
                self.emit_saturate_val(R10, R11, 32, false);
                self.bind_def_temp(dst, R10, IrWidth::W32, cg);
            }
            SatOp::SSat | SatOp::USat => {
                self.load_vreg_into(R10, lhs, IrWidth::W32, cg);
                self.buf.movsxd_r64_r32(R10, R10);
                self.emit_saturate_val(RAX, R10, width_bits as u32, sop == SatOp::USat);
                self.bind_def_temp(dst, RAX, IrWidth::W32, cg);
            }
        }
    }

    fn emit_saturate_val(&mut self, rd: u8, x_val: u8, bits: u32, unsigned: bool) {
        let (min_v, max_v): (i64, i64) = if unsigned {
            let max = if bits >= 32 { 0xFFFF_FFFF } else { (1i64 << bits) - 1 };
            (0, max)
        } else {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        };
        let tmp = [R10, R11, RAX]
            .into_iter()
            .find(|&r| r != x_val && r != rd)
            .unwrap();
        self.buf.mov_r64_imm64(tmp, max_v as u64);
        self.buf.alu_r64_r64(X64Alu::Cmp, x_val, tmp);
        let j_le = self.buf.jcc_rel8(cc::LE);
        self.buf.str_imm8_mem(RBX, arm32_offsets::CTX_Q as i32, 1);
        self.buf.mov_r32_imm32(rd, max_v as u32);
        let j_d1 = self.buf.jmp_rel8();

        self.buf.patch_rel8(j_le, self.buf.pos());
        self.buf.mov_r64_imm64(tmp, min_v as u64);
        self.buf.alu_r64_r64(X64Alu::Cmp, x_val, tmp);
        let j_ge = self.buf.jcc_rel8(cc::GE);
        self.buf.str_imm8_mem(RBX, arm32_offsets::CTX_Q as i32, 1);
        self.buf.mov_r32_imm32(rd, min_v as u32);
        let j_d2 = self.buf.jmp_rel8();

        self.buf.patch_rel8(j_ge, self.buf.pos());
        if rd != x_val {
            self.buf.mov_r32_r32(rd, x_val);
        }
        let end = self.buf.pos();
        self.buf.patch_rel8(j_d1, end);
        self.buf.patch_rel8(j_d2, end);
    }

    // -----------------------------------------------------------------------
    // Scalar Memory Helpers (Fastmem & PageTable)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emit_load(
        &mut self,
        dst: VReg,
        base: VReg,
        disp: i32,
        width: IrWidth,
        signed: bool,
        big_endian: bool,
        cg: &mut CodegenScratch,
    ) {
        if self.options.memory_mode == MemoryMode::PageTable {
            let keep_r10_r11 = self.has_pinned_regs() && width != IrWidth::W64;
            let pt_clobber = if keep_r10_r11 {
                (1 << RAX) | (1 << RCX) | (1 << RDX)
            } else {
                self.stub_clobber_mask()
            };
            if !self.has_pinned_regs() {
                self.flush_gpr_all();
            }
            self.vacate_temps(pt_clobber, cg);
            self.invalidate_gpr_mask(
                (1 << RCX)
                    | (1 << RDX)
                    | if keep_r10_r11 {
                        0
                    } else {
                        (1 << R10) | if width == IrWidth::W64 { 1 << R11 } else { 0 }
                    },
            );
            self.emit_load_into(RAX, base, disp, width, signed, big_endian, cg);
            self.bind_def_temp(dst, RAX, width, cg);
            return;
        }
        let d = self.alloc_temp_or_spill(0, cg);
        self.emit_load_into(d, base, disp, width, signed, big_endian, cg);
        self.bind_def_temp(dst, d, width, cg);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_load_into(
        &mut self,
        dst_r: u8,
        base: VReg,
        disp: i32,
        width: IrWidth,
        signed: bool,
        big_endian: bool,
        cg: &mut CodegenScratch,
    ) {
        let fm_mask = match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => Some(mask),
            MemoryMode::FaultFastmem => Some(None),
            MemoryMode::PageTable => None,
        };
        let is_fault = self.options.memory_mode == MemoryMode::FaultFastmem;
        if let Some(mask) = fm_mask {
            let (base_r, b_own) = self.read_vreg(base, IrWidth::W32, 0, cg);
            let ea = if disp != 0 || mask.is_some() || base_r == RSP {
                let t = if b_own && base_r != RSP {
                    base_r
                } else {
                    self.alloc_temp_or_spill(1 << base_r, cg)
                };
                if disp != 0 {
                    self.buf.lea_r32_mem(t, base_r, disp);
                } else if t != base_r {
                    self.buf.mov_r32_r32(t, base_r);
                }
                if let Some(m) = mask {
                    self.buf.alu_r32_imm32(X64Alu::And, t, m as i32);
                }
                if b_own && base_r != t {
                    self.free_temp_gpr(base_r);
                }
                (t, true)
            } else {
                (base_r, b_own)
            };
            let fault_pos = self.buf.pos();
            if is_fault {
                match (width, signed) {
                    (IrWidth::W8, true) => self.buf.ldr_s8_sib_d8(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W8, false) => self.buf.ldr_u8_sib_d8(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W16, true) => self.buf.ldr_s16_sib_d8(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W16, false) => self.buf.ldr_u16_sib_d8(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W32, _) => self.buf.ldr_r32_sib_d8(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W64, _) => self.buf.ldr_r64_sib_d8(dst_r, R12, ea.0, 1, 0),
                }
            } else {
                match (width, signed) {
                    (IrWidth::W8, true) => self.buf.ldr_s8_sib(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W8, false) => self.buf.ldr_u8_sib(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W16, true) => self.buf.ldr_s16_sib(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W16, false) => self.buf.ldr_u16_sib(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W32, _) => self.buf.ldr_r32_sib(dst_r, R12, ea.0, 1, 0),
                    (IrWidth::W64, _) => self.buf.ldr_r64_sib(dst_r, R12, ea.0, 1, 0),
                }
            }
            let fault_pos = if is_fault {
                align_fault_insn_8b(&mut self.buf, fault_pos)
            } else {
                fault_pos
            };
            if ea.1 && ea.0 != dst_r {
                self.free_temp_gpr(ea.0);
            }
            if big_endian {
                apply_bswap_load(&mut self.buf, dst_r, width, signed);
            }
            if is_fault {
                self.cold_fault.push(ColdFaultMem {
                    fault_pos,
                    resume_pos: self.buf.pos(),
                    addr_r: ea.0,
                    dst_or_val_r: dst_r,
                    width,
                    signed,
                    big_endian,
                    is_write: false,
                    is_fp: false,
                    addr_has_r12: false,
                });
            }
            return;
        }

        // PageTable mode:
        // - On ARM32 (`sync_arm32_pins`) non-W64 loads, probe using only `RAX`/`RCX`/`RDX`
        //   so loop-locked `R10`/`R11` stay live across loads. On the cold slow path,
        //   save/restore any loop-locked guest in `R10` via its backing slot (`ctx.r[g]`)
        //   without modifying `RSP`.
        // - Otherwise preserve `R10` (and `R11` for W64 lo-word) as before.
        if !self.has_pinned_regs() {
            self.flush_gpr_all();
        }
        let (addr_r, save_r10_guest) = if self.has_pinned_regs() && width != IrWidth::W64 {
            let r10_locked = (self.locked_gpr_mask & (1u32 << R10)) != 0;
            self.vacate_temps((1 << RAX) | (1 << RCX) | (1 << RDX), cg);
            self.invalidate_gpr_mask((1 << RCX) | (1 << RDX));
            let direct_addr = if disp == 0 {
                match cg.get_vloc(base, self.block_gen) {
                    VLoc::Temp(h) if h != RAX && h != RCX && h != RDX => Some(h),
                    VLoc::GuestAlias { reg } => self
                        .gpr_cache
                        .lookup(reg)
                        .filter(|&h| h != RAX && h != RCX && h != RDX),
                    _ => None,
                }
            } else {
                None
            };
            let addr_r = if let Some(h) = direct_addr {
                if !r10_locked && h != R10 {
                    let probe_busy = (1u32 << RAX)
                        | (1u32 << RCX)
                        | (1u32 << RDX)
                        | (1u32 << dst_r)
                        | (1u32 << h);
                    let added = probe_busy & !self.live_temp_mask;
                    self.live_temp_mask |= added;
                    self.vacate_temps(1 << R10, cg);
                    self.live_temp_mask &= !added;
                    self.invalidate_gpr_mask(1 << R10);
                }
                h
            } else if !r10_locked {
                let probe_busy = (1u32 << RAX) | (1u32 << RCX) | (1u32 << RDX) | (1u32 << dst_r);
                let added = probe_busy & !self.live_temp_mask;
                self.live_temp_mask |= added;
                self.vacate_temps(1 << R10, cg);
                self.live_temp_mask &= !added;
                self.invalidate_gpr_mask(1 << R10);
                self.load_vreg_into(R10, base, IrWidth::W32, cg);
                if disp != 0 {
                    self.buf.alu_r32_imm32(X64Alu::Add, R10, disp);
                }
                R10
            } else {
                self.load_vreg_into(RAX, base, IrWidth::W32, cg);
                if disp != 0 {
                    self.buf.alu_r32_imm32(X64Alu::Add, RAX, disp);
                }
                RAX
            };
            let save_r10 = if r10_locked && addr_r != R10 && dst_r != R10 {
                let g = self.locked_guest_in_host(R10);
                debug_assert!(g.is_some(), "locked R10 must hold an unpinned guest GPR in PageTable mode");
                g
            } else {
                None
            };
            (addr_r, save_r10)
        } else {
            let pt_clobber = if self.has_pinned_regs() {
                (1 << RAX)
                    | (1 << RCX)
                    | (1 << RDX)
                    | (1 << R10)
                    | if width == IrWidth::W64 { 1 << R11 } else { 0 }
            } else {
                self.stub_clobber_mask()
            };
            self.vacate_temps(pt_clobber, cg);
            self.invalidate_gpr_mask(
                (1 << RCX)
                    | (1 << RDX)
                    | (1 << R10)
                    | if width == IrWidth::W64 { 1 << R11 } else { 0 },
            );
            self.load_vreg_into(R10, base, IrWidth::W32, cg);
            if disp != 0 {
                self.buf.alu_r32_imm32(X64Alu::Add, R10, disp);
            }
            (R10, None)
        };

        let size_bytes = width.bytes();
        let j_cross = if size_bytes > 1 {
            if addr_r == RAX {
                self.buf.mov_r32_r32(RCX, RAX);
                self.buf.alu_r32_imm32(X64Alu::And, RCX, 0xFFF);
                self.buf.alu_r32_imm32(X64Alu::Cmp, RCX, (0x1000 - size_bytes) as i32);
            } else {
                self.buf.mov_r32_r32(RAX, addr_r);
                and_eax_imm32(&mut self.buf, 0xFFF);
                cmp_eax_imm32(&mut self.buf, 0x1000 - size_bytes);
            }
            Some(self.buf.jcc_rel32(cc::A))
        } else {
            None
        };
        self.buf.mov_r32_r32(RCX, addr_r);
        self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
        self.buf.ldr_r64_sib(RDX, R12, RCX, 8, 0);
        self.buf.test_r64_r64(RDX, RDX);
        let j_null = self.buf.jcc_rel32(cc::Z);
        if addr_r == RAX {
            and_eax_imm32(&mut self.buf, 0xFFF);
        } else if size_bytes == 1 {
            self.buf.mov_r32_r32(RAX, addr_r);
            and_eax_imm32(&mut self.buf, 0xFFF);
        }
        match (width, signed) {
            (IrWidth::W8, true) => self.buf.ldr_s8_sib(dst_r, RDX, RAX, 1, 0),
            (IrWidth::W8, false) => self.buf.ldr_u8_sib(dst_r, RDX, RAX, 1, 0),
            (IrWidth::W16, true) => self.buf.ldr_s16_sib(dst_r, RDX, RAX, 1, 0),
            (IrWidth::W16, false) => self.buf.ldr_u16_sib(dst_r, RDX, RAX, 1, 0),
            (IrWidth::W32, _) => self.buf.ldr_r32_sib(dst_r, RDX, RAX, 1, 0),
            (IrWidth::W64, _) => self.buf.ldr_r64_sib(dst_r, RDX, RAX, 1, 0),
        }
        if big_endian {
            apply_bswap_load(&mut self.buf, dst_r, width, signed);
        }
        let resume_pos = self.buf.pos();
        self.cold_mem.push(ColdSlowMem {
            j_cross,
            j_null,
            resume_pos,
            addr_r32: addr_r,
            dst_or_val_r32: dst_r,
            save_r10_guest,
            width,
            signed,
            big_endian,
            is_write: false,
        });
    }

    fn emit_store(
        &mut self,
        base: VReg,
        disp: i32,
        src: VReg,
        width: IrWidth,
        big_endian: bool,
        cg: &mut CodegenScratch,
    ) {
        let fm_mask = match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => Some(mask),
            MemoryMode::FaultFastmem => Some(None),
            MemoryMode::PageTable => None,
        };
        let is_fault = self.options.memory_mode == MemoryMode::FaultFastmem;
        if let Some(mask) = fm_mask {
            let (base_r, b_own) = self.read_vreg(base, IrWidth::W32, 0, cg);
            let ea = if disp != 0 || mask.is_some() || base_r == RSP {
                let t = if b_own && base_r != RSP {
                    base_r
                } else {
                    self.alloc_temp_or_spill(1 << base_r, cg)
                };
                if disp != 0 {
                    self.buf.lea_r32_mem(t, base_r, disp);
                } else if t != base_r {
                    self.buf.mov_r32_r32(t, base_r);
                }
                if let Some(m) = mask {
                    self.buf.alu_r32_imm32(X64Alu::And, t, m as i32);
                }
                if b_own && base_r != t {
                    self.free_temp_gpr(base_r);
                }
                (t, true)
            } else {
                (base_r, b_own)
            };
            let (val_r, v_own) = if big_endian && width != IrWidth::W8 {
                let tv = self.load_vreg_owned(src, width, 1 << ea.0, cg);
                apply_bswap_store(&mut self.buf, tv, width);
                (tv, true)
            } else {
                self.read_vreg(src, width, 1 << ea.0, cg)
            };
            let fault_pos = self.buf.pos();
            if is_fault {
                match width {
                    IrWidth::W8 => self.buf.str_r8_sib_d8(val_r, R12, ea.0, 1, 0),
                    IrWidth::W16 => self.buf.str_r16_sib_d8(val_r, R12, ea.0, 1, 0),
                    IrWidth::W32 => self.buf.str_r32_sib_d8(val_r, R12, ea.0, 1, 0),
                    IrWidth::W64 => self.buf.str_r64_sib_d8(val_r, R12, ea.0, 1, 0),
                }
            } else {
                match width {
                    IrWidth::W8 => self.buf.str_r8_sib(val_r, R12, ea.0, 1, 0),
                    IrWidth::W16 => self.buf.str_r16_sib(val_r, R12, ea.0, 1, 0),
                    IrWidth::W32 => self.buf.str_r32_sib(val_r, R12, ea.0, 1, 0),
                    IrWidth::W64 => self.buf.str_r64_sib(val_r, R12, ea.0, 1, 0),
                }
            }
            let fault_pos = if is_fault {
                align_fault_insn_8b(&mut self.buf, fault_pos)
            } else {
                fault_pos
            };
            if is_fault {
                self.cold_fault.push(ColdFaultMem {
                    fault_pos,
                    resume_pos: self.buf.pos(),
                    addr_r: ea.0,
                    dst_or_val_r: val_r,
                    width,
                    signed: false,
                    big_endian,
                    is_write: true,
                    is_fp: false,
                    addr_has_r12: false,
                });
            }
            if v_own { self.free_temp_gpr(val_r); }
            if ea.1 { self.free_temp_gpr(ea.0); }
            return;
        }

        // PageTable store: stage addr -> R10, val -> R11 safely so RAX/RCX/RDX stay free.
        // Keep R11 unswapped until after the fast-path page checks so ColdSlowMem receives
        // the original guest-endian numeric value.
        if !self.has_pinned_regs() {
            self.flush_gpr_all();
        }
        self.vacate_temps(self.stub_clobber_mask(), cg);
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11));
        self.load_vreg_into(R10, base, IrWidth::W32, cg);
        if disp != 0 {
            self.buf.alu_r32_imm32(X64Alu::Add, R10, disp);
        }
        self.load_vreg_into(R11, src, width, cg);

        let size_bytes = width.bytes();
        let j_cross = if size_bytes > 1 {
            self.buf.mov_r32_r32(RAX, R10);
            and_eax_imm32(&mut self.buf, 0xFFF);
            cmp_eax_imm32(&mut self.buf, 0x1000 - size_bytes);
            Some(self.buf.jcc_rel32(cc::A))
        } else {
            None
        };
        self.buf.mov_r32_r32(RCX, R10);
        self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
        self.buf.ldr_r64_mem(RDX, RBX, self.abi.ctx_write_pages as i32);
        self.buf.ldr_r64_sib(RDX, RDX, RCX, 8, 0);
        self.buf.test_r64_r64(RDX, RDX);
        let j_null = self.buf.jcc_rel32(cc::Z);
        if big_endian && width != IrWidth::W8 {
            apply_bswap_store(&mut self.buf, R11, width);
        }
        if size_bytes == 1 {
            self.buf.mov_r32_r32(RAX, R10);
            and_eax_imm32(&mut self.buf, 0xFFF);
        }
        match width {
            IrWidth::W8 => self.buf.str_r8_sib(R11, RDX, RAX, 1, 0),
            IrWidth::W16 => self.buf.str_r16_sib(R11, RDX, RAX, 1, 0),
            IrWidth::W32 => self.buf.str_r32_sib(R11, RDX, RAX, 1, 0),
            IrWidth::W64 => self.buf.str_r64_sib(R11, RDX, RAX, 1, 0),
        }
        let resume_pos = self.buf.pos();
        self.cold_mem.push(ColdSlowMem {
            j_cross,
            j_null,
            resume_pos,
            addr_r32: R10,
            dst_or_val_r32: R11,
            save_r10_guest: None,
            width,
            signed: false,
            big_endian,
            is_write: true,
        });
    }

    fn emit_load_fp(
        &mut self,
        dst: VReg,
        base: VReg,
        disp: i32,
        double: bool,
        big_endian: bool,
        cg: &mut CodegenScratch,
    ) {
        let fm_mask = match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => Some(mask),
            MemoryMode::FaultFastmem => Some(None),
            MemoryMode::PageTable => None,
        };
        let is_fault = self.options.memory_mode == MemoryMode::FaultFastmem;
        if let Some(mask) = fm_mask {
            let (base_r, b_own) = self.read_vreg(base, IrWidth::W32, 0, cg);
            let t = self.alloc_temp_or_spill(1 << base_r, cg);
            if disp != 0 {
                self.buf.lea_r32_mem(t, base_r, disp);
            } else {
                self.buf.mov_r32_r32(t, base_r);
            }
            if let Some(m) = mask {
                self.buf.alu_r32_imm32(X64Alu::And, t, m as i32);
            }
            if b_own && base_r != t {
                self.free_temp_gpr(base_r);
            }
            self.buf.alu_r64_r64(X64Alu::Add, t, R12);
            let fault_pos = if is_fault {
                if big_endian {
                    if double {
                        let fp = self.buf.pos();
                        self.buf.ldr_r64_mem_d32(t, t, 0);
                        let fp = align_fault_insn_8b(&mut self.buf, fp);
                        self.buf.bswap_r64(t);
                        self.buf.movq_xmm_r64(XMM0, t);
                        fp
                    } else {
                        let fp = self.buf.pos();
                        self.buf.ldr_r32_mem_d32(t, t, 0);
                        let fp = align_fault_insn_8b(&mut self.buf, fp);
                        self.buf.bswap_r32(t);
                        self.buf.movd_xmm_r32(XMM0, t);
                        fp
                    }
                } else {
                    let fp = self.buf.pos();
                    if double {
                        self.buf.movsd_load_d8(XMM0, t, 0);
                    } else {
                        self.buf.movss_load_d8(XMM0, t, 0);
                    }
                    align_fault_insn_8b(&mut self.buf, fp)
                }
            } else {
                let fp = self.buf.pos();
                emit_fp_load_from_ptr(&mut self.buf, XMM0, t, 0, double, big_endian, t);
                fp
            };
            if is_fault {
                self.cold_fault.push(ColdFaultMem {
                    fault_pos,
                    resume_pos: self.buf.pos(),
                    addr_r: t,
                    dst_or_val_r: XMM0,
                    width: if double { IrWidth::W64 } else { IrWidth::W32 },
                    signed: false,
                    big_endian,
                    is_write: false,
                    is_fp: true,
                    addr_has_r12: true,
                });
            }
            self.free_temp_gpr(t);
            self.bind_fp_temp_or_store(dst, XMM0, double, cg);
            return;
        }

        // PageTable FP load (never `movaps` on guest memory!).
        let fp_clobber = if self.has_pinned_regs() {
            (1 << RAX) | (1 << RCX) | (1 << RDX) | (1 << R10) | if double { 1 << R11 } else { 0 }
        } else {
            self.stub_clobber_mask()
        };
        if !self.has_pinned_regs() {
            self.flush_gpr_all();
        }
        self.vacate_temps(fp_clobber, cg);
        self.invalidate_gpr_mask(
            (1 << RCX) | (1 << RDX) | (1 << R10) | if double { 1 << R11 } else { 0 },
        );
        self.load_vreg_into(R10, base, IrWidth::W32, cg);
        if disp != 0 {
            self.buf.alu_r32_imm32(X64Alu::Add, R10, disp);
        }
        let span = if double { 8u32 } else { 4u32 };
        self.buf.mov_r32_r32(RAX, R10);
        and_eax_imm32(&mut self.buf, 0xFFF);
        cmp_eax_imm32(&mut self.buf, 0x1000 - span);
        let j_cross = self.buf.jcc_rel32(cc::A);
        self.buf.mov_r32_r32(RCX, R10);
        self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
        self.buf.ldr_r64_sib(RDX, R12, RCX, 8, 0);
        self.buf.test_r64_r64(RDX, RDX);
        let j_null = self.buf.jcc_rel32(cc::Z);
        self.buf.lea_r64_sib(RDX, RDX, RAX, 1, 0);
        emit_fp_load_from_ptr(&mut self.buf, XMM0, RDX, 0, double, big_endian, RAX);
        let resume_pos = self.buf.pos();
        self.cold_fp.push(ColdSlowFp {
            j_cross,
            j_null,
            resume_pos,
            xmm: XMM0,
            double,
            big_endian,
            is_write: false,
        });
        self.bind_fp_temp_or_store(dst, XMM0, double, cg);
    }

    fn emit_store_fp(
        &mut self,
        base: VReg,
        disp: i32,
        src: VReg,
        double: bool,
        big_endian: bool,
        cg: &mut CodegenScratch,
    ) {
        let xmm = self.read_fp_xmm(src, double, XMM0, 0, cg);
        let fm_mask = match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => Some(mask),
            MemoryMode::FaultFastmem => Some(None),
            MemoryMode::PageTable => None,
        };
        let is_fault = self.options.memory_mode == MemoryMode::FaultFastmem;
        if let Some(mask) = fm_mask {
            let (base_r, b_own) = self.read_vreg(base, IrWidth::W32, 0, cg);
            let t = self.alloc_temp_or_spill(1 << base_r, cg);
            if disp != 0 {
                self.buf.lea_r32_mem(t, base_r, disp);
            } else {
                self.buf.mov_r32_r32(t, base_r);
            }
            if let Some(m) = mask {
                self.buf.alu_r32_imm32(X64Alu::And, t, m as i32);
            }
            if b_own && base_r != t {
                self.free_temp_gpr(base_r);
            }
            self.buf.alu_r64_r64(X64Alu::Add, t, R12);
            let fault_pos = if big_endian {
                let scratch = self.alloc_temp_or_spill(1 << t, cg);
                if double {
                    self.buf.movq_r64_xmm(scratch, xmm);
                    self.buf.bswap_r64(scratch);
                    let fp = self.buf.pos();
                    if is_fault {
                        self.buf.str_r64_mem_d32(scratch, t, 0);
                    } else {
                        self.buf.str_r64_mem(scratch, t, 0);
                    }
                    let fp = if is_fault {
                        align_fault_insn_8b(&mut self.buf, fp)
                    } else {
                        fp
                    };
                    self.free_temp_gpr(scratch);
                    fp
                } else {
                    self.buf.movd_r32_xmm(scratch, xmm);
                    self.buf.bswap_r32(scratch);
                    let fp = self.buf.pos();
                    if is_fault {
                        self.buf.str_r32_mem_d32(scratch, t, 0);
                    } else {
                        self.buf.str_r32_mem(scratch, t, 0);
                    }
                    let fp = if is_fault {
                        align_fault_insn_8b(&mut self.buf, fp)
                    } else {
                        fp
                    };
                    self.free_temp_gpr(scratch);
                    fp
                }
            } else {
                let fp = self.buf.pos();
                if is_fault {
                    if double {
                        self.buf.movsd_store_d8(t, 0, xmm);
                    } else {
                        self.buf.movss_store_d8(t, 0, xmm);
                    }
                    align_fault_insn_8b(&mut self.buf, fp)
                } else {
                    emit_fp_store_to_ptr(&mut self.buf, t, 0, xmm, double, false, t);
                    fp
                }
            };
            if is_fault {
                self.cold_fault.push(ColdFaultMem {
                    fault_pos,
                    resume_pos: self.buf.pos(),
                    addr_r: t,
                    dst_or_val_r: xmm,
                    width: if double { IrWidth::W64 } else { IrWidth::W32 },
                    signed: false,
                    big_endian,
                    is_write: true,
                    is_fp: true,
                    addr_has_r12: true,
                });
            }
            self.free_temp_gpr(t);
            return;
        }

        if !self.has_pinned_regs() {
            self.flush_gpr_all();
        }
        self.vacate_temps(self.stub_clobber_mask(), cg);
        // `ColdSlowFp` (is_write == true) stages the stored value into `R11` for `SlowWrite32`.
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11));
        self.load_vreg_into(R10, base, IrWidth::W32, cg);
        if disp != 0 {
            self.buf.alu_r32_imm32(X64Alu::Add, R10, disp);
        }
        let span = if double { 8u32 } else { 4u32 };
        self.buf.mov_r32_r32(RAX, R10);
        and_eax_imm32(&mut self.buf, 0xFFF);
        cmp_eax_imm32(&mut self.buf, 0x1000 - span);
        let j_cross = self.buf.jcc_rel32(cc::A);
        self.buf.mov_r32_r32(RCX, R10);
        self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
        self.buf.ldr_r64_mem(RDX, RBX, self.abi.ctx_write_pages as i32);
        self.buf.ldr_r64_sib(RDX, RDX, RCX, 8, 0);
        self.buf.test_r64_r64(RDX, RDX);
        let j_null = self.buf.jcc_rel32(cc::Z);
        self.buf.lea_r64_sib(RDX, RDX, RAX, 1, 0);
        emit_fp_store_to_ptr(&mut self.buf, RDX, 0, xmm, double, big_endian, RAX);
        let resume_pos = self.buf.pos();
        self.cold_fp.push(ColdSlowFp {
            j_cross,
            j_null,
            resume_pos,
            xmm,
            double,
            big_endian,
            is_write: true,
        });
    }

    // -----------------------------------------------------------------------
    // FP Helpers
    // -----------------------------------------------------------------------

    fn bind_fp_temp_or_store(&mut self, dst: VReg, xmm: u8, double: bool, cg: &mut CodegenScratch) {
        if dst.is_none() || cg.get_last_use(dst, self.block_gen) < self.cur_op_rel {
            cg.set_vloc(dst, VLoc::Unassigned, self.block_gen);
            return;
        }
        // If `dst` is consumed directly by `WriteGuestFp` or `FpCvt` next, keep in `XMM` scratch;
        // otherwise spill to a spill slot so subsequent FP ops never clobber `XMM0..XMM2`.
        let next_is_direct_consumer = {
            let abs_next = self.block_ops_start + self.cur_op_rel as usize + 1;
            abs_next < self.block_ops_end
                && cg.get_last_use(dst, self.block_gen) == self.cur_op_rel + 1
                && matches!(
                    self.ir.ops[abs_next],
                    IrOp::WriteGuestFp { src, .. } | IrOp::FpCvt { src, .. } if src == dst
                )
        };
        if next_is_direct_consumer {
            cg.set_vloc(dst, VLoc::FpTemp { xmm, double }, self.block_gen);
        } else {
            let slot = self.alloc_spill_slot(cg);
            self.store_spill_fp(slot, xmm, double);
            cg.set_vloc(dst, VLoc::FpSpill { slot, double }, self.block_gen);
            cg.schedule_release(dst, self.block_gen);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ppc_psq_load(
        &mut self,
        dst0: VReg,
        dst1: VReg,
        base: VReg,
        disp: i32,
        w: bool,
        gqr_idx: u8,
        cg: &mut CodegenScratch,
    ) {
        debug_assert_eq!(self.abi.guest_arch, GuestArch::Ppc32);
        if !self.has_pinned_regs() {
            self.flush_gpr_all();
        }
        self.vacate_temps(
            (1 << RAX) | (1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11),
            cg,
        );
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11));
        self.load_vreg_into(R10, base, IrWidth::W32, cg);
        if disp != 0 {
            self.buf.alu_r32_imm32(X64Alu::Add, R10, disp);
        }
        let gqr_off = (crate::arch::ppc32::abi::offsets::CTX_GQR0 + (gqr_idx as u16) * 4) as i32;
        self.buf.ldr_r32_mem(R11, RBX, gqr_off);
        self.buf.test_r32_imm32(R11, 0x0007_0000);
        let j_quant = self.buf.jcc_rel32(cc::NZ);

        // Fast path: GQR[gqr_idx].LD_TYPE == 0 (big-endian f32 pair or single with ps1 = 1.0).
        let width = if w { IrWidth::W32 } else { IrWidth::W64 };
        match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => {
                let idx_r = if let Some(m) = mask {
                    self.buf.mov_r32_r32(RCX, R10);
                    self.buf.alu_r32_imm32(X64Alu::And, RCX, m as i32);
                    RCX
                } else {
                    self.buf.mov_r32_r32(R10, R10);
                    R10
                };
                if w {
                    self.buf.ldr_r32_sib(RAX, R12, idx_r, 1, 0);
                    self.buf.bswap_r32(RAX);
                } else {
                    self.buf.ldr_r64_sib(RAX, R12, idx_r, 1, 0);
                    self.buf.bswap_r64(RAX);
                }
            }
            MemoryMode::FaultFastmem => {
                self.buf.mov_r32_r32(R10, R10);
                let fp = self.buf.pos();
                if w {
                    self.buf.ldr_r32_sib_d8(RAX, R12, R10, 1, 0);
                } else {
                    self.buf.ldr_r64_sib_d8(RAX, R12, R10, 1, 0);
                }
                let fault_pos = align_fault_insn_8b(&mut self.buf, fp);
                let fault_resume = self.buf.pos();
                self.cold_fault.push(ColdFaultMem {
                    fault_pos,
                    resume_pos: fault_resume,
                    addr_r: R10,
                    dst_or_val_r: RAX,
                    width,
                    signed: false,
                    big_endian: false,
                    is_write: false,
                    is_fp: false,
                    addr_has_r12: false,
                });
                if w {
                    self.buf.bswap_r32(RAX);
                } else {
                    self.buf.bswap_r64(RAX);
                }
            }
            MemoryMode::PageTable => {
                let span = width.bytes();
                self.buf.mov_r32_r32(RAX, R10);
                and_eax_imm32(&mut self.buf, 0xFFF);
                cmp_eax_imm32(&mut self.buf, 0x1000 - span);
                let j_cross = self.buf.jcc_rel32(cc::A);
                self.buf.mov_r32_r32(RCX, R10);
                self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
                self.buf.ldr_r64_sib(RDX, R12, RCX, 8, 0);
                self.buf.test_r64_r64(RDX, RDX);
                let j_null = self.buf.jcc_rel32(cc::Z);
                if w {
                    self.buf.ldr_r32_sib(RAX, RDX, RAX, 1, 0);
                    self.buf.bswap_r32(RAX);
                } else {
                    self.buf.ldr_r64_sib(RAX, RDX, RAX, 1, 0);
                    self.buf.bswap_r64(RAX);
                }
                let pt_resume = self.buf.pos();
                self.cold_mem.push(ColdSlowMem {
                    j_cross: Some(j_cross),
                    j_null,
                    resume_pos: pt_resume,
                    addr_r32: R10,
                    dst_or_val_r32: RAX,
                    save_r10_guest: None,
                    width,
                    signed: false,
                    big_endian: true,
                    is_write: false,
                });
            }
        }
        if w {
            self.buf.movd_xmm_r32(XMM0, RAX);
            self.buf.cvtss2sd(XMM0, XMM0);
            self.buf.mov_r64_imm64(RAX, 0x3FF0_0000_0000_0000);
            self.buf.movq_xmm_r64(XMM1, RAX);
        } else {
            self.buf.movd_xmm_r32(XMM1, RAX);
            self.buf.cvtss2sd(XMM1, XMM1);
            self.buf.shift_r64_imm(ShiftOp::Shr, RAX, 32);
            self.buf.movd_xmm_r32(XMM0, RAX);
            self.buf.cvtss2sd(XMM0, XMM0);
        }
        let resume_pos = self.buf.pos();
        self.cold_psq.push(ColdPsq { j_quant, resume_pos, w, is_store: false });

        // Bind dst0 -> XMM0 / dst1 -> XMM1 directly when immediately consumed by WriteGuestFp.
        let abs_next = self.block_ops_start + self.cur_op_rel as usize + 1;
        let abs_next2 = abs_next + 1;
        let next_is_w0 = dst0.is_some()
            && abs_next < self.block_ops_end
            && cg.get_last_use(dst0, self.block_gen) == self.cur_op_rel + 1
            && matches!(
                self.ir.ops[abs_next],
                IrOp::WriteGuestFp { src, double: true, .. } if src == dst0
            );
        let next2_is_w1 = next_is_w0
            && dst1.is_some()
            && abs_next2 < self.block_ops_end
            && cg.get_last_use(dst1, self.block_gen) == self.cur_op_rel + 2
            && matches!(
                self.ir.ops[abs_next2],
                IrOp::WriteGuestFp { src, double: true, .. } if src == dst1
            );

        if next_is_w0 {
            cg.set_vloc(dst0, VLoc::FpTemp { xmm: XMM0, double: true }, self.block_gen);
        } else if dst0.is_some() && cg.get_last_use(dst0, self.block_gen) >= self.cur_op_rel {
            let slot = self.alloc_spill_slot(cg);
            self.store_spill_fp(slot, XMM0, true);
            cg.set_vloc(dst0, VLoc::FpSpill { slot, double: true }, self.block_gen);
            cg.schedule_release(dst0, self.block_gen);
        } else {
            cg.set_vloc(dst0, VLoc::Unassigned, self.block_gen);
        }

        if next2_is_w1 {
            cg.set_vloc(dst1, VLoc::FpTemp { xmm: XMM1, double: true }, self.block_gen);
        } else if dst1.is_some() && cg.get_last_use(dst1, self.block_gen) >= self.cur_op_rel {
            let slot = self.alloc_spill_slot(cg);
            self.store_spill_fp(slot, XMM1, true);
            cg.set_vloc(dst1, VLoc::FpSpill { slot, double: true }, self.block_gen);
            cg.schedule_release(dst1, self.block_gen);
        } else {
            cg.set_vloc(dst1, VLoc::Unassigned, self.block_gen);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ppc_psq_store(
        &mut self,
        src0: VReg,
        src1: VReg,
        base: VReg,
        disp: i32,
        w: bool,
        gqr_idx: u8,
        cg: &mut CodegenScratch,
    ) {
        debug_assert_eq!(self.abi.guest_arch, GuestArch::Ppc32);
        if !self.has_pinned_regs() {
            self.flush_gpr_all();
        }
        self.vacate_temps(
            (1 << RAX) | (1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11),
            cg,
        );
        self.invalidate_gpr_mask((1 << RCX) | (1 << RDX) | (1 << R10) | (1 << R11));
        self.load_vreg_into(R10, base, IrWidth::W32, cg);
        if disp != 0 {
            self.buf.alu_r32_imm32(X64Alu::Add, R10, disp);
        }
        if w {
            let x0 = self.read_fp_xmm(src0, true, XMM0, 0, cg);
            if x0 != XMM0 {
                self.buf.movaps_xmm_xmm(XMM0, x0);
            }
        } else {
            let x0 = self.read_fp_xmm(src0, true, XMM0, 0, cg);
            let x1 = self.read_fp_xmm(src1, true, XMM1, 1u16 << x0, cg);
            if x0 == XMM1 && x1 == XMM0 {
                self.buf.movaps_xmm_xmm(XMM2, XMM0);
                self.buf.movaps_xmm_xmm(XMM0, XMM1);
                self.buf.movaps_xmm_xmm(XMM1, XMM2);
            } else if x0 == XMM1 {
                self.buf.movaps_xmm_xmm(XMM0, x0);
                if x1 != XMM1 {
                    self.buf.movaps_xmm_xmm(XMM1, x1);
                }
            } else {
                if x0 != XMM0 {
                    self.buf.movaps_xmm_xmm(XMM0, x0);
                }
                if x1 != XMM1 {
                    self.buf.movaps_xmm_xmm(XMM1, x1);
                }
            }
        }

        let gqr_off = (crate::arch::ppc32::abi::offsets::CTX_GQR0 + (gqr_idx as u16) * 4) as i32;
        self.buf.ldr_r32_mem(R11, RBX, gqr_off);
        self.buf.test_r32_imm32(R11, 0x0000_0007);
        let j_quant = self.buf.jcc_rel32(cc::NZ);

        // Fast path: GQR[gqr_idx].ST_TYPE == 0.
        let width = if w { IrWidth::W32 } else { IrWidth::W64 };
        self.buf.cvtsd2ss(XMM2, XMM0);
        if self.options.memory_mode == MemoryMode::PageTable {
            // Stage unswapped value in R11 for ColdSlowMem.
            self.buf.movd_r32_xmm(R11, XMM2);
            if !w {
                self.buf.cvtsd2ss(XMM2, XMM1);
                self.buf.movd_r32_xmm(RAX, XMM2);
                self.buf.shift_r64_imm(ShiftOp::Shl, R11, 32);
                self.buf.alu_r64_r64(X64Alu::Or, R11, RAX);
            }
            let span = width.bytes();
            self.buf.mov_r32_r32(RAX, R10);
            and_eax_imm32(&mut self.buf, 0xFFF);
            cmp_eax_imm32(&mut self.buf, 0x1000 - span);
            let j_cross = self.buf.jcc_rel32(cc::A);
            self.buf.mov_r32_r32(RCX, R10);
            self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
            self.buf.ldr_r64_mem(RDX, RBX, self.abi.ctx_write_pages as i32);
            self.buf.ldr_r64_sib(RDX, RDX, RCX, 8, 0);
            self.buf.test_r64_r64(RDX, RDX);
            let j_null = self.buf.jcc_rel32(cc::Z);
            if w {
                self.buf.bswap_r32(R11);
                self.buf.str_r32_sib(R11, RDX, RAX, 1, 0);
            } else {
                self.buf.bswap_r64(R11);
                self.buf.str_r64_sib(R11, RDX, RAX, 1, 0);
            }
            let pt_resume = self.buf.pos();
            self.cold_mem.push(ColdSlowMem {
                j_cross: Some(j_cross),
                j_null,
                resume_pos: pt_resume,
                addr_r32: R10,
                dst_or_val_r32: R11,
                save_r10_guest: None,
                width,
                signed: false,
                big_endian: true,
                is_write: true,
            });
        } else {
            self.buf.movd_r32_xmm(RAX, XMM2);
            if w {
                self.buf.bswap_r32(RAX);
            } else {
                self.buf.cvtsd2ss(XMM2, XMM1);
                self.buf.movd_r32_xmm(RCX, XMM2);
                self.buf.shift_r64_imm(ShiftOp::Shl, RAX, 32);
                self.buf.alu_r64_r64(X64Alu::Or, RAX, RCX);
                self.buf.bswap_r64(RAX);
            }
            match self.options.memory_mode {
                MemoryMode::Fastmem { mask } => {
                    let idx_r = if let Some(m) = mask {
                        self.buf.mov_r32_r32(RCX, R10);
                        self.buf.alu_r32_imm32(X64Alu::And, RCX, m as i32);
                        RCX
                    } else {
                        self.buf.mov_r32_r32(R10, R10);
                        R10
                    };
                    if w {
                        self.buf.str_r32_sib(RAX, R12, idx_r, 1, 0);
                    } else {
                        self.buf.str_r64_sib(RAX, R12, idx_r, 1, 0);
                    }
                }
                MemoryMode::FaultFastmem => {
                    self.buf.mov_r32_r32(R10, R10);
                    let fp = self.buf.pos();
                    if w {
                        self.buf.str_r32_sib_d8(RAX, R12, R10, 1, 0);
                    } else {
                        self.buf.str_r64_sib_d8(RAX, R12, R10, 1, 0);
                    }
                    let fault_pos = align_fault_insn_8b(&mut self.buf, fp);
                    let fault_resume = self.buf.pos();
                    self.cold_fault.push(ColdFaultMem {
                        fault_pos,
                        resume_pos: fault_resume,
                        addr_r: R10,
                        dst_or_val_r: RAX,
                        width,
                        signed: false,
                        big_endian: false,
                        is_write: true,
                        is_fp: false,
                        addr_has_r12: false,
                    });
                }
                MemoryMode::PageTable => unreachable!(),
            }
        }
        let resume_pos = self.buf.pos();
        self.cold_psq.push(ColdPsq { j_quant, resume_pos, w, is_store: true });
    }

    fn emit_fp_negate(&mut self, double: bool, xmm: u8) {
        if double {
            self.buf.mov_r64_imm64(RCX, 0x8000_0000_0000_0000);
            self.buf.movq_xmm_r64(XMM2, RCX);
            self.buf.xorpd(xmm, XMM2);
        } else {
            self.buf.mov_r32_imm32(RCX, 0x8000_0000);
            self.buf.movd_xmm_r32(XMM2, RCX);
            self.buf.xorps(xmm, XMM2);
        }
    }

    fn emit_fp_cvt(&mut self, dst: VReg, src: VReg, kind: FpCvtKind, cg: &mut CodegenScratch) {
        let out_double = matches!(
            kind,
            FpCvtKind::F32ToF64
                | FpCvtKind::S32ToF64
                | FpCvtKind::U32ToF64
                | FpCvtKind::RoundF32
                | FpCvtKind::Force25Bit
        );
        match kind {
            FpCvtKind::F32ToF64 => {
                let x = self.read_fp_xmm(src, false, XMM0, 0, cg);
                self.buf.cvtss2sd(XMM0, x);
            }
            FpCvtKind::F64ToF32 => {
                let x = self.read_fp_xmm(src, true, XMM0, 0, cg);
                self.buf.cvtsd2ss(XMM0, x);
            }
            FpCvtKind::RoundF32 => {
                let x = self.read_fp_xmm(src, true, XMM0, 0, cg);
                self.buf.cvtsd2ss(XMM0, x);
                self.buf.cvtss2sd(XMM0, XMM0);
            }
            FpCvtKind::Force25Bit => {
                let x = self.read_fp_xmm(src, true, XMM0, 0, cg);
                self.vacate_temps(1 << RCX, cg);
                self.invalidate_gpr_mask(1 << RCX);
                self.buf.movq_r64_xmm(RCX, x);
                self.buf.alu_r64_imm32(X64Alu::Add, RCX, 0x0800_0000);
                self.buf.alu_r64_imm32(X64Alu::And, RCX, !0x0FFF_FFFFu32 as i32);
                self.buf.movq_xmm_r64(XMM0, RCX);
            }
            FpCvtKind::S32ToF32 => {
                let x = self.read_fp_xmm(src, false, XMM0, 0, cg);
                self.vacate_temps(1 << RCX, cg);
                self.invalidate_gpr_mask(1 << RCX);
                self.buf.movd_r32_xmm(RCX, x);
                self.buf.cvtsi2ss_r32(XMM0, RCX);
            }
            FpCvtKind::U32ToF32 => {
                let x = self.read_fp_xmm(src, false, XMM0, 0, cg);
                self.vacate_temps(1 << RCX, cg);
                self.invalidate_gpr_mask(1 << RCX);
                self.buf.movd_r32_xmm(RCX, x); // zero-extends upper 32 bits
                self.buf.cvtsi2ss_r64(XMM0, RCX);
            }
            FpCvtKind::S32ToF64 => {
                let x = self.read_fp_xmm(src, false, XMM0, 0, cg);
                self.vacate_temps(1 << RCX, cg);
                self.invalidate_gpr_mask(1 << RCX);
                self.buf.movd_r32_xmm(RCX, x);
                self.buf.cvtsi2sd_r32(XMM0, RCX);
            }
            FpCvtKind::U32ToF64 => {
                let x = self.read_fp_xmm(src, false, XMM0, 0, cg);
                self.vacate_temps(1 << RCX, cg);
                self.invalidate_gpr_mask(1 << RCX);
                self.buf.movd_r32_xmm(RCX, x);
                self.buf.cvtsi2sd_r64(XMM0, RCX);
            }
            FpCvtKind::F32ToS32 | FpCvtKind::F64ToS32 => {
                let is_dbl = kind == FpCvtKind::F64ToS32;
                let x = self.read_fp_xmm(src, is_dbl, XMM0, 0, cg);
                self.vacate_temps((1 << RCX) | (1 << RDX), cg);
                self.invalidate_gpr_mask((1 << RCX) | (1 << RDX));
                if is_dbl {
                    self.buf.cvttsd2si_r32(RCX, x);
                } else {
                    self.buf.cvttss2si_r32(RCX, x);
                }
                self.buf.alu_r32_imm32(X64Alu::Cmp, RCX, i32::MIN);
                let j_ok = self.buf.jcc_rel8(cc::NE);
                // NaN -> 0; < 0.0 -> i32::MIN; >= 0.0 -> i32::MAX.
                self.buf.xorps(XMM1, XMM1);
                if is_dbl {
                    self.buf.ucomisd(x, XMM1);
                } else {
                    self.buf.ucomiss(x, XMM1);
                }
                self.buf.mov_r32_imm32(RCX, i32::MAX as u32);
                self.buf.mov_r32_imm32(RDX, i32::MIN as u32);
                self.buf.cmovcc_r32_r32(cc::B, RCX, RDX);
                self.buf.mov_r32_imm32(RDX, 0);
                self.buf.cmovcc_r32_r32(cc::P, RCX, RDX);
                self.buf.patch_rel8(j_ok, self.buf.pos());
                self.buf.movd_xmm_r32(XMM0, RCX);
            }
            FpCvtKind::F32ToU32 | FpCvtKind::F64ToU32 => {
                let is_dbl = kind == FpCvtKind::F64ToU32;
                let x = self.read_fp_xmm(src, is_dbl, XMM0, 0, cg);
                self.vacate_temps((1 << RCX) | (1 << RDX), cg);
                self.invalidate_gpr_mask((1 << RCX) | (1 << RDX));
                if is_dbl {
                    self.buf.cvttsd2si_r64(RCX, x);
                } else {
                    self.buf.cvttss2si_r64(RCX, x);
                }
                self.buf.mov_r64_r64(RDX, RCX);
                self.buf.shift_r64_imm(ShiftOp::Shr, RDX, 32);
                self.buf.test_r32_r32(RDX, RDX);
                let j_ok = self.buf.jcc_rel8(cc::Z);
                // NaN or < 0.0 -> 0; > u32::MAX -> u32::MAX.
                self.buf.xorps(XMM1, XMM1);
                if is_dbl {
                    self.buf.ucomisd(x, XMM1);
                } else {
                    self.buf.ucomiss(x, XMM1);
                }
                self.buf.mov_r32_imm32(RCX, u32::MAX);
                self.buf.mov_r32_imm32(RDX, 0);
                self.buf.cmovcc_r32_r32(cc::B, RCX, RDX);
                self.buf.cmovcc_r32_r32(cc::P, RCX, RDX);
                self.buf.patch_rel8(j_ok, self.buf.pos());
                self.buf.movd_xmm_r32(XMM0, RCX);
            }
        }
        self.bind_fp_temp_or_store(dst, XMM0, out_double, cg);
    }

    // -----------------------------------------------------------------------
    // Flags, Conditions, Calls & Returns
    // -----------------------------------------------------------------------

    fn pack_flags_from_kind(&mut self, kind: FlagKind, set_flags: FlagMask) {
        match kind {
            FlagKind::Add => self.set_nzcv(false, set_flags),
            FlagKind::Sub => self.set_nzcv(true, set_flags),
            FlagKind::Logical => self.update_logical_flags(None, set_flags),
        }
    }

    /// Captures live x86 `SF, ZF, CF, OF` into the requested `mask` bits of `r15d`
    /// while preserving any bits NOT in `mask` (and always keeping `r15d[27:0] == 0`).
    fn set_nzcv(&mut self, sub: bool, mask: FlagMask) {
        let bits = mask.0 & FlagMask::NZCV.0;
        if bits == 0 {
            return;
        }
        let bit_mask = flag_mask_bits(FlagMask(bits));
        let full = bits == FlagMask::NZCV.0;

        // Re-invalidate any clean/dirty `gpr_cache` entries in clobbered scratch regs that
        // `read_vreg` may have populated while emitting the preceding ALU op (dirty spills use
        // `mov`, which preserves x86 `EFLAGS`).
        let clobber = flag_pack_clobber_mask(FlagMask(bits), false) & !(1u32 << RAX);
        self.invalidate_gpr_mask(clobber);

        // Read hardware flags BEFORE any flag-clobbering instruction!
        match bits {
            m if m == FlagMask::N.0 => {
                self.buf.setcc_r8(cc::S, RAX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 31);
            }
            m if m == FlagMask::Z.0 => {
                self.buf.setcc_r8(cc::Z, RAX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 30);
            }
            m if m == FlagMask::C.0 => {
                self.buf.setcc_r8(if sub { cc::NC } else { cc::C }, RAX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 29);
            }
            m if m == FlagMask::V.0 => {
                self.buf.setcc_r8(cc::O, RAX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 28);
            }
            m if m == FlagMask::NZ.0 => {
                self.buf.setcc_r8(cc::S, RAX);
                self.buf.setcc_r8(cc::Z, RCX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.movzx_r32_r8(RCX, RCX);
                self.buf.lea_r32_sib(RAX, RCX, RAX, 2, 0);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 30);
            }
            _ => {
                self.buf.setcc_r8(cc::S, RAX);
                self.buf.setcc_r8(cc::Z, RCX);
                self.buf.setcc_r8(if sub { cc::NC } else { cc::C }, RDX);
                self.buf.setcc_r8(cc::O, R11);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.movzx_r32_r8(RCX, RCX);
                self.buf.movzx_r32_r8(RDX, RDX);
                self.buf.movzx_r32_r8(R11, R11);
                self.buf.lea_r32_sib(RAX, RCX, RAX, 2, 0);
                self.buf.lea_r32_sib(RDX, R11, RDX, 2, 0);
                self.buf.lea_r32_sib(RAX, RDX, RAX, 4, 0);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 28);
                if !full {
                    self.buf.alu_r32_imm32(X64Alu::And, RAX, bit_mask as i32);
                }
            }
        }
        if full {
            self.buf.mov_r32_r32(R15, RAX);
        } else {
            self.buf.alu_r32_imm32(X64Alu::And, R15, (!bit_mask & 0xF000_0000) as i32);
            self.buf.alu_r32_r32(X64Alu::Or, R15, RAX);
        }
    }

    /// Captures live `SF, ZF` (and optional `carry_r32` bit 0) into `mask` bits of `r15d`,
    /// preserving any flag bits not written by this op.
    fn update_logical_flags(&mut self, carry_r32: Option<u8>, mask: FlagMask) {
        let write_n = mask.contains(FlagMask::N);
        let write_z = mask.contains(FlagMask::Z);
        let write_c = mask.contains(FlagMask::C) && carry_r32.is_some();
        if !write_n && !write_z && !write_c {
            return;
        }
        let tmp_n = if carry_r32 == Some(RAX) { R11 } else { RAX };
        let tmp_z = if carry_r32 == Some(RCX) { RDX } else { RCX };

        let clobber = if !write_c && (write_n ^ write_z) {
            (1u32 << tmp_n) & !(1u32 << RAX)
        } else {
            ((1u32 << tmp_n) | (1u32 << tmp_z)) & !(1u32 << RAX)
        };
        self.invalidate_gpr_mask(clobber);

        if write_n && !write_z && !write_c {
            self.buf.setcc_r8(cc::S, tmp_n);
            self.buf.movzx_r32_r8(tmp_n, tmp_n);
            self.buf.shift_r32_imm(ShiftOp::Shl, tmp_n, 31);
            self.buf.alu_r32_imm32(X64Alu::And, R15, 0x7000_0000);
            self.buf.alu_r32_r32(X64Alu::Or, R15, tmp_n);
            return;
        }
        if write_z && !write_n && !write_c {
            self.buf.setcc_r8(cc::Z, tmp_n);
            self.buf.movzx_r32_r8(tmp_n, tmp_n);
            self.buf.shift_r32_imm(ShiftOp::Shl, tmp_n, 30);
            self.buf.alu_r32_imm32(X64Alu::And, R15, 0xB000_0000u32 as i32);
            self.buf.alu_r32_r32(X64Alu::Or, R15, tmp_n);
            return;
        }

        self.buf.setcc_r8(cc::S, tmp_n);
        self.buf.setcc_r8(cc::Z, tmp_z);
        self.buf.movzx_r32_r8(tmp_n, tmp_n);
        self.buf.movzx_r32_r8(tmp_z, tmp_z);
        self.buf.lea_r32_sib(tmp_n, tmp_z, tmp_n, 2, 0);
        if write_c {
            let c_reg = carry_r32.unwrap();
            self.buf.mov_r32_r32(tmp_z, c_reg);
            self.buf.alu_r32_imm32(X64Alu::And, tmp_z, 1);
            self.buf.lea_r32_sib(tmp_n, tmp_z, tmp_n, 2, 0);
            self.buf.shift_r32_imm(ShiftOp::Shl, tmp_n, 29);
            let mut keep = 0x1000_0000u32;
            if !write_n { keep |= 0x8000_0000; }
            if !write_z { keep |= 0x4000_0000; }
            self.buf.alu_r32_imm32(X64Alu::And, R15, keep as i32);
            self.buf.alu_r32_imm32(X64Alu::And, tmp_n, (!keep & 0xF000_0000) as i32);
            self.buf.alu_r32_r32(X64Alu::Or, R15, tmp_n);
        } else {
            self.buf.shift_r32_imm(ShiftOp::Shl, tmp_n, 30);
            self.buf.alu_r32_imm32(X64Alu::And, R15, 0x3000_0000);
            self.buf.alu_r32_r32(X64Alu::Or, R15, tmp_n);
        }
    }

    fn emit_cond_test(&mut self, cond: IrCond) -> u8 {
        match cond {
            IrCond::Eq | IrCond::Ne => {
                self.buf.bt_r32_imm8(R15, 30);
                if cond == IrCond::Eq { cc::C } else { cc::NC }
            }
            IrCond::Cs | IrCond::Cc => {
                self.buf.bt_r32_imm8(R15, 29);
                if cond == IrCond::Cs { cc::C } else { cc::NC }
            }
            IrCond::Mi | IrCond::Pl => {
                self.buf.test_r32_r32(R15, R15);
                if cond == IrCond::Mi { cc::S } else { cc::NS }
            }
            IrCond::Vs | IrCond::Vc => {
                self.buf.bt_r32_imm8(R15, 28);
                if cond == IrCond::Vs { cc::C } else { cc::NC }
            }
            IrCond::Hi | IrCond::Ls => {
                self.buf.mov_r32_r32(RAX, R15);
                self.buf.alu_r32_imm32(X64Alu::And, RAX, 0x6000_0000);
                self.buf.alu_r32_imm32(X64Alu::Cmp, RAX, 0x2000_0000);
                if cond == IrCond::Hi { cc::E } else { cc::NE }
            }
            IrCond::Ge | IrCond::Lt => {
                self.buf.mov_r32_r32(RAX, R15);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 3);
                self.buf.alu_r32_r32(X64Alu::Xor, RAX, R15);
                if cond == IrCond::Ge { cc::NS } else { cc::S }
            }
            IrCond::Gt | IrCond::Le => {
                self.buf.mov_r32_r32(RAX, R15);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 3);
                self.buf.alu_r32_r32(X64Alu::Xor, RAX, R15);
                self.buf.alu_r32_imm32(X64Alu::And, RAX, 0xC000_0000u32 as i32);
                if cond == IrCond::Gt { cc::E } else { cc::NE }
            }
            IrCond::Al => unreachable!("IrCond::Al does not emit condition test"),
        }
    }

    fn emit_depth_check(&mut self, unwind_pc: Option<u32>) {
        if !self.options.emit_budget_checks {
            self.buf.alu_r32_imm32(X64Alu::Add, R14, 1);
            self.buf.alu_r32_imm32(X64Alu::Cmp, R14, RECOMP_DEPTH_LIMIT as i32);
        } else {
            self.buf.ldr_r32_mem(RAX, RBX, self.abi.ctx_depth as i32);
            self.buf.alu_r32_imm32(X64Alu::Add, RAX, 1);
            self.buf.str_r32_mem(RAX, RBX, self.abi.ctx_depth as i32);
            self.buf.alu_r32_imm32(X64Alu::Cmp, RAX, RECOMP_DEPTH_LIMIT as i32);
        }
        let p_depth = self.buf.jcc_rel32(cc::A);
        self.depth_overflow_patches.push((p_depth, unwind_pc));
    }

    fn emit_check_unwind(&mut self) {
        let disp = self.abi.ctx_exit as i32;
        if let Ok(d8) = i8::try_from(disp) {
            self.buf.emit_u8(0x83);
            self.buf.emit_u8(0x7B);
            self.buf.emit_u8(d8 as u8);
            self.buf.emit_u8(0x00);
        } else {
            self.buf.emit_u8(0x83);
            self.buf.emit_u8(0xBB);
            self.buf.emit_u32(disp as u32);
            self.buf.emit_u8(0x00);
        }
        let p = self.buf.jcc_rel32(cc::NZ);
        self.epilogue_patches.push(p);
    }

    fn emit_post_call_guard(&mut self, expected_pc: u32, caller_thumb: bool) {
        if !self.options.emit_budget_checks {
            self.buf.alu_r32_imm32(X64Alu::Sub, R14, 1);
        } else {
            self.buf.ldr_r32_mem(RAX, RBX, self.abi.ctx_depth as i32);
            self.buf.alu_r32_imm32(X64Alu::Sub, RAX, 1);
            self.buf.str_r32_mem(RAX, RBX, self.abi.ctx_depth as i32);
        }
        self.emit_check_unwind();

        if !self.options.verify_return_pc {
            return;
        }
        self.buf.ldr_r32_mem(RAX, RBX, self.abi.pc_offset as i32);
        self.buf.alu_r32_imm32(X64Alu::Xor, RAX, expected_pc as i32);
        if self.abi.has_thumb {
            self.buf.ldr_u8_mem(RCX, RBX, self.abi.ctx_thumb as i32);
            if caller_thumb {
                self.buf.alu_r32_imm32(X64Alu::Xor, RCX, 1);
            }
            self.buf.alu_r32_r32(X64Alu::Or, RAX, RCX);
        }
        let j_ok = self.buf.jcc_rel8(cc::Z);
        if self.frame_bytes > 0 {
            self.buf.alu_r64_imm32(X64Alu::Add, RSP, self.frame_bytes as i32);
        }
        self.stub_jump(StubId::IndirectJump);
        self.buf.patch_rel8(j_ok, self.buf.pos());
    }

    fn write_interworking_pc(&mut self, val_r32: u8) {
        if !self.abi.has_thumb {
            let tmp = if val_r32 == RAX { RDX } else { RAX };
            self.buf.mov_r32_r32(tmp, val_r32);
            self.buf.alu_r32_imm32(X64Alu::And, tmp, !3u32 as i32);
            self.buf.str_r32_mem(tmp, RBX, self.abi.pc_offset as i32);
            return;
        }
        let tmp1 = if val_r32 == RAX { RDX } else { RAX };
        let tmp2 = if val_r32 == RCX { R11 } else { RCX };
        self.buf.mov_r32_r32(tmp1, val_r32);
        self.buf.mov_r32_r32(tmp2, val_r32);
        self.buf.alu_r32_imm32(X64Alu::And, tmp1, 1);
        self.buf.str_r8_mem(tmp1, RBX, self.abi.ctx_thumb as i32);
        self.buf.shift_r32_imm(ShiftOp::Shl, tmp1, 1);
        self.buf.alu_r32_imm32(X64Alu::Or, tmp1, !3u32 as i32);
        self.buf.alu_r32_r32(X64Alu::And, tmp2, tmp1);
        self.buf.str_r32_mem(tmp2, RBX, self.abi.pc_offset as i32);
    }

    fn emit_return_write_pc(&mut self, val_r32: u8) {
        if !self.abi.has_thumb {
            let tmp = if val_r32 == RAX { RCX } else { RAX };
            self.buf.mov_r32_r32(tmp, val_r32);
            self.buf.alu_r32_imm32(X64Alu::And, tmp, !3u32 as i32);
            self.buf.str_r32_mem(tmp, RBX, self.abi.pc_offset as i32);
            return;
        }
        let tmp = if val_r32 == RAX { RCX } else { RAX };
        self.buf.mov_r32_r32(tmp, val_r32);
        self.buf.test_r8_imm8(val_r32, 1);
        let j_thumb = self.buf.jcc_rel8(cc::NZ);
        if !self.thumb_known_arm {
            self.buf.str_imm8_mem(RBX, self.abi.ctx_thumb as i32, 0);
        }
        self.buf.alu_r32_imm32(X64Alu::And, tmp, !3u32 as i32);
        self.buf.str_r32_mem(tmp, RBX, self.abi.pc_offset as i32);
        let j_done = self.buf.jmp_rel8();

        self.buf.patch_rel8(j_thumb, self.buf.pos());
        self.buf.str_imm8_mem(RBX, self.abi.ctx_thumb as i32, 1);
        self.buf.alu_r32_imm32(X64Alu::And, tmp, !1u32 as i32);
        self.buf.str_r32_mem(tmp, RBX, self.abi.pc_offset as i32);
        self.buf.patch_rel8(j_done, self.buf.pos());
    }

    #[inline]
    fn stub_call(&mut self, id: StubId) {
        let disp = self.buf.call_rel32();
        self.relocs.push(Reloc { local_disp_pos: disp as u32, kind: RelocKind::StubCall(id) });
    }

    #[inline]
    fn stub_jump(&mut self, id: StubId) {
        let disp = self.buf.jmp_rel32();
        self.relocs.push(Reloc { local_disp_pos: disp as u32, kind: RelocKind::StubJmp(id) });
    }

    // -----------------------------------------------------------------------
    // Out-of-Line Cold Sections
    // -----------------------------------------------------------------------

    fn emit_cold_sections(&mut self, cg: &mut CodegenScratch) {
        // 0. Cold non-cached fallback copies for self-loops with hoisted `FPSCR.LEN` checks.
        // Emit BEFORE steps 1..8 so any cold stubs pushed by the fallback body get emitted & patched.
        let cold_vfp_loops = std::mem::take(&mut self.cold_vfp_loops);
        for cl in cold_vfp_loops {
            let cold_loop_pos = self.buf.pos();
            self.buf.patch_rel32(cl.j_vec_loop, cold_loop_pos);
            let b = self.ir.blocks[cl.b_idx];
            self.cur_block_thumb = b.thumb;
            self.thumb_known_arm = !b.thumb;
            self.last_r14_const = None;
            self.block_ops_start = b.op_start as usize;
            self.block_ops_end = self.block_ops_start + b.op_len as usize;
            self.gpr_cache.reset();
            self.vfp_cache.clear();
            self.locked_gpr_mask = 0;
            self.locked_vfp_mask = 0;
            self.live_temp_mask = 0;
            self.active_loop = None;
            self.vfp_ptr_reg = None;
            self.loop_vfp_vec_hoisted = false;
            self.loop_back_override = Some(cold_loop_pos);
            self.disable_page_groups = true;
            self.block_gen = cg.next_block_gen();
            let ops_slice = &self.ir.ops[self.block_ops_start..self.block_ops_end];
            cg.reset_block_tracking(ops_slice.len());
            for (rel, op) in ops_slice.iter().enumerate() {
                if matches!(op, IrOp::Nop) {
                    continue;
                }
                for u in op.use_vregs() {
                    if u.is_some() {
                        cg.set_last_use(u, rel as u32, self.block_gen);
                    }
                }
            }
            self.emit_block(cl.b_idx, false, cg);
            self.loop_back_override = None;
            self.disable_page_groups = false;
        }

        // 1. Slow scalar memory accesses.
        // `Ppc32Host::{read16, read32, write16, write32}` transfer decoded host-endian values
        // representing big-endian guest memory, whereas `Arm32Host` transfers little-endian values.
        let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
        let cold_mem = std::mem::take(&mut self.cold_mem);
        for cm in cold_mem {
            let need_swap = if is_ppc32 { !cm.big_endian } else { cm.big_endian };
            let slow_pos = self.buf.pos();
            if let Some(j) = cm.j_cross {
                self.buf.patch_rel32(j, slow_pos);
            }
            self.buf.patch_rel32(cm.j_null, slow_pos);
            if let Some(gr) = cm.save_r10_guest {
                self.store_guest_to_backing(gr, R10);
            }
            if cm.addr_r32 != R10 {
                self.buf.mov_r32_r32(R10, cm.addr_r32);
            }
            if !cm.is_write {
                match cm.width {
                    IrWidth::W8 => {
                        self.stub_call(StubId::SlowRead8);
                        if cm.signed {
                            self.buf.movsx_r32_r8(cm.dst_or_val_r32, RAX);
                        } else if cm.dst_or_val_r32 != RAX {
                            self.buf.mov_r32_r32(cm.dst_or_val_r32, RAX);
                        }
                    }
                    IrWidth::W16 => {
                        self.stub_call(StubId::SlowRead16);
                        if need_swap {
                            apply_bswap_load(&mut self.buf, RAX, IrWidth::W16, cm.signed);
                        } else if cm.signed {
                            self.buf.movsx_r32_r16(RAX, RAX);
                        }
                        if cm.dst_or_val_r32 != RAX {
                            self.buf.mov_r32_r32(cm.dst_or_val_r32, RAX);
                        }
                    }
                    IrWidth::W32 => {
                        self.stub_call(StubId::SlowRead32);
                        if need_swap {
                            self.buf.bswap_r32(RAX);
                        }
                        if cm.dst_or_val_r32 != RAX {
                            self.buf.mov_r32_r32(cm.dst_or_val_r32, RAX);
                        }
                    }
                    IrWidth::W64 => {
                        self.stub_call(StubId::SlowRead32);
                        self.buf.mov_r32_r32(R11, RAX);
                        self.buf.alu_r32_imm32(X64Alu::Add, R10, 4);
                        self.stub_call(StubId::SlowRead32);
                        if is_ppc32 {
                            self.buf.shift_r64_imm(ShiftOp::Shl, R11, 32);
                        } else {
                            self.buf.shift_r64_imm(ShiftOp::Shl, RAX, 32);
                        }
                        self.buf.alu_r64_r64(X64Alu::Or, RAX, R11);
                        if need_swap {
                            self.buf.bswap_r64(RAX);
                        }
                        if cm.dst_or_val_r32 != RAX {
                            self.buf.mov_r64_r64(cm.dst_or_val_r32, RAX);
                        }
                    }
                }
            } else {
                // `R11` holds the unswapped value from the hot path (`emit_store` swaps only after
                // the fast-path page check succeeds).
                match cm.width {
                    IrWidth::W8 => self.stub_call(StubId::SlowWrite8),
                    IrWidth::W16 => {
                        if need_swap {
                            apply_bswap_store(&mut self.buf, R11, IrWidth::W16);
                        }
                        self.stub_call(StubId::SlowWrite16);
                    }
                    IrWidth::W32 => {
                        if need_swap {
                            self.buf.bswap_r32(R11);
                        }
                        self.stub_call(StubId::SlowWrite32);
                    }
                    IrWidth::W64 => {
                        if need_swap {
                            self.buf.bswap_r64(R11);
                        }
                        if is_ppc32 {
                            self.buf.shift_r64_imm(ShiftOp::Ror, R11, 32);
                        }
                        self.stub_call(StubId::SlowWrite32);
                        self.buf.alu_r32_imm32(X64Alu::Add, R10, 4);
                        self.buf.shift_r64_imm(ShiftOp::Shr, R11, 32);
                        self.stub_call(StubId::SlowWrite32);
                    }
                }
            }
            if let Some(gr) = cm.save_r10_guest {
                self.load_guest_from_backing(R10, gr);
            }
            self.buf.jmp_to(cm.resume_pos);
        }

        // 2. Slow FP memory accesses.
        let cold_fp = std::mem::take(&mut self.cold_fp);
        for cf in cold_fp {
            let need_swap = if is_ppc32 { !cf.big_endian } else { cf.big_endian };
            let slow_pos = self.buf.pos();
            self.buf.patch_rel32(cf.j_cross, slow_pos);
            self.buf.patch_rel32(cf.j_null, slow_pos);
            if !cf.is_write {
                self.stub_call(StubId::SlowRead32);
                if cf.double {
                    self.buf.mov_r32_r32(R11, RAX);
                    self.buf.alu_r32_imm32(X64Alu::Add, R10, 4);
                    self.stub_call(StubId::SlowRead32);
                    if is_ppc32 {
                        self.buf.shift_r64_imm(ShiftOp::Shl, R11, 32);
                    } else {
                        self.buf.shift_r64_imm(ShiftOp::Shl, RAX, 32);
                    }
                    self.buf.alu_r64_r64(X64Alu::Or, RAX, R11);
                    if need_swap {
                        self.buf.bswap_r64(RAX);
                    }
                    self.buf.movq_xmm_r64(cf.xmm, RAX);
                } else {
                    if need_swap {
                        self.buf.bswap_r32(RAX);
                    }
                    self.buf.movd_xmm_r32(cf.xmm, RAX);
                }
            } else if cf.double {
                self.buf.movq_r64_xmm(R11, cf.xmm);
                if need_swap {
                    self.buf.bswap_r64(R11);
                }
                if is_ppc32 {
                    self.buf.shift_r64_imm(ShiftOp::Ror, R11, 32);
                }
                self.stub_call(StubId::SlowWrite32);
                self.buf.alu_r32_imm32(X64Alu::Add, R10, 4);
                self.buf.shift_r64_imm(ShiftOp::Shr, R11, 32);
                self.stub_call(StubId::SlowWrite32);
            } else {
                self.buf.movd_r32_xmm(R11, cf.xmm);
                if need_swap {
                    self.buf.bswap_r32(R11);
                }
                self.stub_call(StubId::SlowWrite32);
            }
            self.buf.jmp_to(cf.resume_pos);
        }

        // 2a. Record FaultFastmem descriptors for the separated 20-byte `.cold` tail.
        let cold_fault = std::mem::take(&mut self.cold_fault);
        for cf in cold_fault {
            self.cold_fault_descs.push(ColdFaultDesc {
                fault_pos: cf.fault_pos as u32,
                resume_pos: cf.resume_pos as u32,
                packed: pack_fault_desc(&cf, is_ppc32),
            });
        }

        // 2b. Cold PPC32 single-precision FMA double-rounding tie-break (2Sum EFT).
        let cold_fma = std::mem::take(&mut self.cold_fma);
        for cf in cold_fma {
            let slow_pos = self.buf.pos();
            self.buf.patch_rel32(cf.j_tie, slow_pos);
            let off = self.abi.soft_fma_args as i32;
            self.buf.ldr_r64_mem(RCX, RBX, self.abi.ctx_fpscr as i32);
            self.buf.ldr_r32_mem(RCX, RCX, 0);
            self.buf.test_r32_imm32(RCX, 3);
            let j_not_rn = self.buf.jcc_rel32(cc::NE);
            self.buf.patch_rel32(j_not_rn, cf.resume_pos);
            self.buf.movsd_store(RBX, off, cf.x_l);
            self.buf.movsd_store(RBX, off + 8, cf.x_r);
            if cf.b_in_rdx {
                self.buf.str_r64_mem(RDX, RBX, off + 16);
            } else {
                self.buf.movsd_store(RBX, off + 16, cf.x_a);
            }
            self.buf.movsd_store(RBX, off + 24, XMM0);
            self.buf.movsd_store(RBX, off + 32, XMM1);
            self.buf.movsd_store(RBX, off + 40, XMM3);
            self.buf.movsd_load(XMM0, RBX, off + 16);
            if cf.sub {
                self.buf.mov_r64_imm64(RCX, 0x8000_0000_0000_0000);
                self.buf.movq_xmm_r64(XMM1, RCX);
                self.buf.xorpd(XMM0, XMM1);
            }
            self.buf.movaps_xmm_xmm(XMM1, XMM0);
            self.buf.subsd(XMM1, XMM2); // a_prime = b_s - s
            self.buf.movaps_xmm_xmm(XMM3, XMM2);
            self.buf.addsd(XMM3, XMM1); // b_prime = s + a_prime
            self.buf.subsd(XMM0, XMM3); // delta_b = b_s - b_prime
            self.buf.movsd_load(XMM3, RBX, off); // a
            self.buf.vfmadd231sd_mem(XMM1, XMM3, RBX, off + 8); // delta_a = fma(a, c, a_prime)
            self.buf.addsd(XMM0, XMM1); // err = delta_a + delta_b
            self.buf.xorps(XMM1, XMM1);
            self.buf.ucomisd(XMM0, XMM1);
            let j_nan = self.buf.jcc_rel32(cc::P);
            let j_eq = self.buf.jcc_rel32(cc::E);
            self.buf.movq_r64_xmm(RAX, XMM2);
            self.buf.movq_r64_xmm(RCX, XMM0);
            self.buf.alu_r64_r64(X64Alu::Xor, RCX, RAX);
            self.buf.shift_r64_imm(ShiftOp::Shr, RCX, 63);
            self.buf.mov_r32_imm32(RDX, 1);
            self.buf.alu_r64_r64(X64Alu::Add, RAX, RDX);
            self.buf.shift_r64_imm(ShiftOp::Shl, RCX, 1);
            self.buf.alu_r64_r64(X64Alu::Sub, RAX, RCX);
            self.buf.movq_xmm_r64(XMM2, RAX);
            let skip_pos = self.buf.pos();
            self.buf.patch_rel32(j_nan, skip_pos);
            self.buf.patch_rel32(j_eq, skip_pos);
            self.buf.movsd_load(XMM0, RBX, off + 24);
            self.buf.movsd_load(XMM1, RBX, off + 32);
            self.buf.movsd_load(XMM3, RBX, off + 40);
            self.buf.jmp_to(cf.resume_pos);
        }

        // 2c. Cold PPC32 quantized paired-single stubs (`PsqLoadQuant` / `PsqStoreQuant`).
        let cold_psq = std::mem::take(&mut self.cold_psq);
        for cp in cold_psq {
            let slow_pos = self.buf.pos();
            self.buf.patch_rel32(cp.j_quant, slow_pos);
            self.buf.mov_r32_imm32(RAX, cp.w as u32);
            self.stub_call(if cp.is_store {
                StubId::PsqStoreQuant
            } else {
                StubId::PsqLoadQuant
            });
            self.buf.jmp_to(cp.resume_pos);
        }

        // 3. Coalesced PageTable `page_group` cold fallbacks (exact guest order).
        let cold_groups = std::mem::take(&mut self.cold_groups);
        let group_ops_pool = std::mem::take(&mut self.cold_group_ops_pool);
        for grp in &cold_groups {
            let slow_pos = self.buf.pos();
            self.buf.patch_rel32(grp.j_cross, slow_pos);
            self.buf.patch_rel32(grp.j_null, slow_pos);
            let mut cur_off = 0i64;
            let gs = grp.ops_start as usize;
            let ge = gs + grp.ops_len as usize;
            for &entry in &group_ops_pool[gs..ge] {
                match entry {
                    ColdGroupOp::LoadInt { rel_disp, width, signed, big_endian, dst } => {
                        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                        let delta = (rel_disp as i64) - cur_off;
                        if delta != 0 {
                            self.buf.alu_r32_imm32(X64Alu::Add, R10, delta as i32);
                            cur_off = rel_disp as i64;
                        }
                        match width {
                            IrWidth::W8 => {
                                self.stub_call(StubId::SlowRead8);
                                if signed { self.buf.movsx_r32_r8(RAX, RAX); }
                            }
                            IrWidth::W16 => {
                                self.stub_call(StubId::SlowRead16);
                                if need_swap {
                                    apply_bswap_load(&mut self.buf, RAX, IrWidth::W16, signed);
                                } else if signed {
                                    self.buf.movsx_r32_r16(RAX, RAX);
                                }
                            }
                            _ => {
                                self.stub_call(StubId::SlowRead32);
                                if need_swap { self.buf.bswap_r32(RAX); }
                            }
                        }
                        match dst {
                            GroupIntDst::HostReg(h) if h != RAX => self.buf.mov_r32_r32(h, RAX),
                            GroupIntDst::HostReg(_) => {}
                            GroupIntDst::GuestMem(gr) => self.store_guest_to_backing(gr, RAX),
                            GroupIntDst::Spill(slot) => self.store_spill_r32(slot, RAX),
                        }
                    }
                    ColdGroupOp::StoreInt { rel_disp, width, big_endian, src } => {
                        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                        let delta = (rel_disp as i64) - cur_off;
                        if delta != 0 {
                            self.buf.alu_r32_imm32(X64Alu::Add, R10, delta as i32);
                            cur_off = rel_disp as i64;
                        }
                        match src {
                            GroupIntSrc::HostReg(h) => self.buf.mov_r32_r32(R11, h),
                            GroupIntSrc::GuestMem(gr) => self.load_guest_from_backing(R11, gr),
                            GroupIntSrc::Const(v) => self.buf.mov_r32_imm32(R11, v),
                            GroupIntSrc::Spill(slot) => self.load_spill_r32(R11, slot),
                        }
                        if need_swap && width != IrWidth::W8 {
                            apply_bswap_store(&mut self.buf, R11, width);
                        }
                        match width {
                            IrWidth::W8 => self.stub_call(StubId::SlowWrite8),
                            IrWidth::W16 => self.stub_call(StubId::SlowWrite16),
                            _ => self.stub_call(StubId::SlowWrite32),
                        }
                    }
                    ColdGroupOp::LoadFp { rel_disp, double, big_endian, xmm } => {
                        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                        let delta = (rel_disp as i64) - cur_off;
                        if delta != 0 {
                            self.buf.alu_r32_imm32(X64Alu::Add, R10, delta as i32);
                            cur_off = rel_disp as i64;
                        }
                        self.stub_call(StubId::SlowRead32);
                        if double {
                            self.buf.mov_r32_r32(R11, RAX);
                            self.buf.alu_r32_imm32(X64Alu::Add, R10, 4);
                            cur_off += 4;
                            self.stub_call(StubId::SlowRead32);
                            if is_ppc32 {
                                self.buf.shift_r64_imm(ShiftOp::Shl, R11, 32);
                            } else {
                                self.buf.shift_r64_imm(ShiftOp::Shl, RAX, 32);
                            }
                            self.buf.alu_r64_r64(X64Alu::Or, RAX, R11);
                            if need_swap { self.buf.bswap_r64(RAX); }
                            self.buf.movq_xmm_r64(xmm, RAX);
                        } else {
                            if need_swap { self.buf.bswap_r32(RAX); }
                            self.buf.movd_xmm_r32(xmm, RAX);
                        }
                    }
                    ColdGroupOp::StoreFp { rel_disp, double, big_endian, xmm } => {
                        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                        let delta = (rel_disp as i64) - cur_off;
                        if delta != 0 {
                            self.buf.alu_r32_imm32(X64Alu::Add, R10, delta as i32);
                            cur_off = rel_disp as i64;
                        }
                        if double {
                            self.buf.movq_r64_xmm(R11, xmm);
                            if need_swap { self.buf.bswap_r64(R11); }
                            if is_ppc32 {
                                self.buf.shift_r64_imm(ShiftOp::Ror, R11, 32);
                            }
                            self.stub_call(StubId::SlowWrite32);
                            self.buf.alu_r32_imm32(X64Alu::Add, R10, 4);
                            cur_off += 4;
                            self.buf.shift_r64_imm(ShiftOp::Shr, R11, 32);
                            self.stub_call(StubId::SlowWrite32);
                        } else {
                            self.buf.movd_r32_xmm(R11, xmm);
                            if need_swap { self.buf.bswap_r32(R11); }
                            self.stub_call(StubId::SlowWrite32);
                        }
                    }
                }
            }
            self.buf.jmp_to(grp.resume_pos);
        }

        // 4. Cold VFP short-vector helper tails.
        let flush_gpr_pool = std::mem::take(&mut self.flush_gpr_pool);
        let flush_vfp_pool = std::mem::take(&mut self.flush_vfp_pool);
        let cold_vfp_vec = std::mem::take(&mut self.cold_vfp_vec);
        for cv in cold_vfp_vec {
            self.buf.patch_rel32(cv.j_vec, self.buf.pos());
            let gs = cv.gpr_start as usize;
            let ge = gs + cv.gpr_len as usize;
            for &(g, h) in &flush_gpr_pool[gs..ge] {
                self.store_guest_to_backing(g, h);
            }
            let mut ptr_loaded = false;
            for (i, slot_opt) in cv.pre_slots.iter().enumerate() {
                if let Some(slot) = *slot_opt {
                    if slot.dirty {
                        if !ptr_loaded {
                            self.buf.ldr_r64_mem(RAX, RBX, self.abi.ctx_vfp as i32);
                            ptr_loaded = true;
                        }
                        let xmm = VFP_BASE_XMM + i as u8;
                        if slot.reg.is_double() {
                            self.buf.movsd_store(RAX, slot.reg.byte_offset(), xmm);
                        } else {
                            self.buf.movss_store(RAX, slot.reg.byte_offset(), xmm);
                        }
                    }
                }
            }
            self.buf.mov_r32_imm32(R10, cv.packed);
            self.stub_call(StubId::VfpVector);
            let mut ptr_loaded2 = false;
            for (i, slot_opt) in cv.post_slots.iter().enumerate() {
                if let Some(slot) = *slot_opt {
                    if !ptr_loaded2 {
                        self.buf.ldr_r64_mem(RAX, RBX, self.abi.ctx_vfp as i32);
                        ptr_loaded2 = true;
                    }
                    let xmm = VFP_BASE_XMM + i as u8;
                    if slot.reg.is_double() {
                        self.buf.movsd_load(xmm, RAX, slot.reg.byte_offset());
                    } else {
                        self.buf.movss_load(xmm, RAX, slot.reg.byte_offset());
                    }
                }
            }
            if let Some((rd, slot)) = cv.copy_rd_to_spill {
                if !ptr_loaded2 {
                    self.buf.ldr_r64_mem(RAX, RBX, self.abi.ctx_vfp as i32);
                }
                if rd.is_double() {
                    self.buf.movsd_load(XMM0, RAX, rd.byte_offset());
                } else {
                    self.buf.movss_load(XMM0, RAX, rd.byte_offset());
                }
                self.store_spill_fp(slot, XMM0, rd.is_double());
            }
            self.buf.jmp_to(cv.resume_pos);
        }

        // 5. Cold loop exit tails (write back locked GPR/VFP slots before leaving loop).
        let cold_exits = std::mem::take(&mut self.cold_loop_exits);
        for ce in cold_exits {
            self.buf.patch_rel32(ce.j_exit, self.buf.pos());
            let gs = ce.gpr_start as usize;
            let ge = gs + ce.gpr_len as usize;
            for &(g, h) in &flush_gpr_pool[gs..ge] {
                self.store_guest_to_backing(g, h);
            }
            let vs = ce.vfp_start as usize;
            let ve = vs + ce.vfp_len as usize;
            if vs < ve {
                self.buf.ldr_r64_mem(RAX, RBX, self.abi.ctx_vfp as i32);
                for &(slot_idx, reg) in &flush_vfp_pool[vs..ve] {
                    let xmm = VFP_BASE_XMM + slot_idx;
                    if reg.is_double() {
                        self.buf.movsd_store(RAX, reg.byte_offset(), xmm);
                    } else {
                        self.buf.movss_store(RAX, reg.byte_offset(), xmm);
                    }
                }
            }
            let p = self.buf.jmp_rel32();
            self.block_patches.push(BlockPatch {
                disp_pos: p,
                target_block: ce.target_block,
                preload: ce.preload,
            });
        }

        // 6. Cold stale-function check stub (runs BEFORE `frame_bytes` is subtracted!).
        if let Some(cs) = self.cold_stale.take() {
            self.buf.patch_rel32(cs.j_stale, self.buf.pos());
            self.buf.mov_r32_imm32(RCX, cs.func_idx);
            let target_key = if self.abi.has_thumb {
                cs.guest_pc | (self.ir.entry_thumb as u32)
            } else {
                cs.guest_pc & !3
            };
            self.buf.mov_r32_imm32(RDX, target_key);
            self.stub_call(StubId::StaleCheck);
            self.buf.jmp_to(cs.resume_pos);
        }

        // 7. Cold depth-overflow stubs (grouped by target).
        if !self.depth_overflow_patches.is_empty() {
            self.depth_overflow_patches.sort_unstable_by_key(|&(site, target)| (target, site));
            let mut tail_jumps = Vec::new();
            let mut none_start = 0usize;
            while none_start < self.depth_overflow_patches.len()
                && self.depth_overflow_patches[none_start].1.is_none()
            {
                none_start += 1;
            }
            let some_patches = &self.depth_overflow_patches[none_start..];
            let mut p_idx = 0usize;
            while p_idx < some_patches.len() {
                let target = some_patches[p_idx].1.unwrap();
                let here = self.buf.pos();
                while p_idx < some_patches.len() && some_patches[p_idx].1 == Some(target) {
                    self.buf.patch_rel32(some_patches[p_idx].0, here);
                    p_idx += 1;
                }
                self.buf.str_imm32_mem(RBX, self.abi.pc_offset as i32, target);
                if p_idx < some_patches.len() {
                    tail_jumps.push(self.buf.jmp_rel32());
                }
            }
            let depth_tail = self.buf.pos();
            for &(site, _) in &self.depth_overflow_patches[..none_start] {
                self.buf.patch_rel32(site, depth_tail);
            }
            for j in tail_jumps {
                self.buf.patch_rel32(j, depth_tail);
            }
            if !self.options.emit_budget_checks {
                self.buf.alu_r32_imm32(X64Alu::Sub, R14, 1);
            } else {
                self.buf.ldr_r32_mem(RAX, RBX, self.abi.ctx_depth as i32);
                self.buf.alu_r32_imm32(X64Alu::Sub, RAX, 1);
                self.buf.str_r32_mem(RAX, RBX, self.abi.ctx_depth as i32);
            }
            self.buf.str_imm32_mem(RBX, self.abi.ctx_exit as i32, EXIT_UNWIND);
            let j_epi = self.buf.jmp_rel32();
            self.epilogue_patches.push(j_epi);
        }

        // 8. Cold budget-exhausted stubs.
        if !self.budget_exits.is_empty() {
            let mut exit_jumps = Vec::with_capacity(self.budget_exits.len());
            let exits = std::mem::take(&mut self.budget_exits);
            for be in exits {
                self.buf.patch_rel32(be.disp_pos, self.buf.pos());
                let gs = be.gpr_start as usize;
                let ge = gs + be.gpr_len as usize;
                for &(g, h) in &flush_gpr_pool[gs..ge] {
                    self.store_guest_to_backing(g, h);
                }
                let vs = be.vfp_start as usize;
                let ve = vs + be.vfp_len as usize;
                if vs < ve {
                    self.buf.ldr_r64_mem(RAX, RBX, self.abi.ctx_vfp as i32);
                    for &(slot_idx, reg) in &flush_vfp_pool[vs..ve] {
                        let xmm = VFP_BASE_XMM + slot_idx;
                        if reg.is_double() {
                            self.buf.movsd_store(RAX, reg.byte_offset(), xmm);
                        } else {
                            self.buf.movss_store(RAX, reg.byte_offset(), xmm);
                        }
                    }
                }
                self.buf.alu_r32_imm32(X64Alu::Add, R14, be.count as i32);
                self.buf.str_imm32_mem(RBX, self.abi.pc_offset as i32, be.guest_pc);
                exit_jumps.push(self.buf.jmp_rel32());
            }
            let out_pos = self.buf.pos();
            for j in exit_jumps {
                self.buf.patch_rel32(j, out_pos);
            }
            self.buf.str_imm32_mem(RBX, self.abi.ctx_exit as i32, EXIT_BUDGET);
        }
        self.cold_groups = cold_groups;
        self.cold_group_ops_pool = group_ops_pool;
        self.flush_gpr_pool = flush_gpr_pool;
        self.flush_vfp_pool = flush_vfp_pool;
        self.cold_groups.clear();
        self.cold_group_ops_pool.clear();
        self.flush_gpr_pool.clear();
        self.flush_vfp_pool.clear();
    }
}

// ---------------------------------------------------------------------------
// Low-Level Encoding & Classification Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlagKind {
    Sub,
    Add,
    Logical,
}

#[inline(always)]
fn fusable_flag_kind(op: IrOp) -> Option<(FlagKind, FlagMask)> {
    match op {
        IrOp::Alu { op: aop, set_flags, .. } | IrOp::AluImm { op: aop, set_flags, .. }
            if !set_flags.is_empty() =>
        {
            let kind = match aop {
                AluOp::Add | AluOp::Cmn => FlagKind::Add,
                AluOp::Sub | AluOp::Rsb | AluOp::Cmp | AluOp::Neg => FlagKind::Sub,
                AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Bic | AluOp::Mul | AluOp::Not
                | AluOp::Test | AluOp::Teq => FlagKind::Logical,
                _ => return None,
            };
            Some((kind, set_flags))
        }
        IrOp::LoadFusedAlu { op: fop, set_flags, .. } if !set_flags.is_empty() => {
            let kind = match fop {
                FusedAluOp::Add => FlagKind::Add,
                FusedAluOp::Sub | FusedAluOp::Cmp => FlagKind::Sub,
                FusedAluOp::And | FusedAluOp::Or | FusedAluOp::Xor => FlagKind::Logical,
            };
            Some((kind, set_flags))
        }
        _ => None,
    }
}

#[inline(always)]
fn fused_x86_cc(cond: IrCond, kind: FlagKind) -> Option<u8> {
    match (kind, cond) {
        (_, IrCond::Eq) => Some(cc::E),
        (_, IrCond::Ne) => Some(cc::NE),
        (_, IrCond::Mi) => Some(cc::S),
        (_, IrCond::Pl) => Some(cc::NS),
        (FlagKind::Sub, IrCond::Cs) => Some(cc::NC),
        (FlagKind::Sub, IrCond::Cc) => Some(cc::C),
        (FlagKind::Sub, IrCond::Vs) => Some(cc::O),
        (FlagKind::Sub, IrCond::Vc) => Some(cc::NO),
        (FlagKind::Sub, IrCond::Hi) => Some(cc::A),
        (FlagKind::Sub, IrCond::Ls) => Some(cc::BE),
        (FlagKind::Sub, IrCond::Ge) => Some(cc::GE),
        (FlagKind::Sub, IrCond::Lt) => Some(cc::L),
        (FlagKind::Sub, IrCond::Gt) => Some(cc::G),
        (FlagKind::Sub, IrCond::Le) => Some(cc::LE),
        (FlagKind::Add, IrCond::Cs) => Some(cc::C),
        (FlagKind::Add, IrCond::Cc) => Some(cc::NC),
        (FlagKind::Add, IrCond::Vs) => Some(cc::O),
        (FlagKind::Add, IrCond::Vc) => Some(cc::NO),
        (FlagKind::Add, IrCond::Ge) => Some(cc::GE),
        (FlagKind::Add, IrCond::Lt) => Some(cc::L),
        (FlagKind::Add, IrCond::Gt) => Some(cc::G),
        (FlagKind::Add, IrCond::Le) => Some(cc::LE),
        _ => None,
    }
}

#[inline(always)]
fn flag_pack_clobber_mask(mask: FlagMask, has_carry_reg: bool) -> u32 {
    let bits = mask.0 & FlagMask::NZCV.0;
    match bits {
        0 => 0,
        m if m == FlagMask::N.0
            || m == FlagMask::Z.0
            || m == FlagMask::C.0
            || m == FlagMask::V.0 =>
        {
            if has_carry_reg {
                (1 << RAX) | (1 << RCX) | (1 << RDX) | (1 << R11)
            } else {
                1 << RAX
            }
        }
        m if m == FlagMask::NZ.0 && !has_carry_reg => (1 << RAX) | (1 << RCX),
        _ => (1 << RAX) | (1 << RCX) | (1 << RDX) | (1 << R11),
    }
}

#[inline(always)]
fn flag_mask_bits(mask: FlagMask) -> u32 {
    let mut b = 0u32;
    if mask.contains(FlagMask::N) { b |= 1 << 31; }
    if mask.contains(FlagMask::Z) { b |= 1 << 30; }
    if mask.contains(FlagMask::C) { b |= 1 << 29; }
    if mask.contains(FlagMask::V) { b |= 1 << 28; }
    b
}

#[inline(always)]
fn op_page_group(op: IrOp) -> u16 {
    match op {
        IrOp::Load { page_group, .. }
        | IrOp::Store { page_group, .. }
        | IrOp::LoadFp { page_group, .. }
        | IrOp::StoreFp { page_group, .. } => page_group,
        _ => NO_PAGE_GROUP,
    }
}

#[inline(always)]
fn mask_to_width(buf: &mut X64Buf, r: u8, width: IrWidth) {
    match width {
        IrWidth::W8 => buf.movzx_r32_r8(r, r),
        IrWidth::W16 => buf.movzx_r32_r16(r, r),
        IrWidth::W32 => buf.mov_r32_r32(r, r),
        IrWidth::W64 => {}
    }
}

/// Masks `W8`/`W16` results without emitting a redundant `mov r32, r32` after 32-bit ops
/// that already zero-extend the upper 32 bits on x86_64.
#[inline(always)]
fn mask_to_narrow_width(buf: &mut X64Buf, r: u8, width: IrWidth) {
    match width {
        IrWidth::W8 => buf.movzx_r32_r8(r, r),
        IrWidth::W16 => buf.movzx_r32_r16(r, r),
        IrWidth::W32 | IrWidth::W64 => {}
    }
}

#[inline(always)]
fn apply_bswap_load(buf: &mut X64Buf, r: u8, width: IrWidth, signed: bool) {
    match width {
        IrWidth::W8 => {}
        IrWidth::W16 => {
            buf.bswap_r32(r);
            if signed {
                buf.shift_r32_imm(ShiftOp::Sar, r, 16);
            } else {
                buf.shift_r32_imm(ShiftOp::Shr, r, 16);
            }
        }
        IrWidth::W32 => buf.bswap_r32(r),
        IrWidth::W64 => buf.bswap_r64(r),
    }
}

#[inline(always)]
fn apply_bswap_store(buf: &mut X64Buf, r: u8, width: IrWidth) {
    match width {
        IrWidth::W8 => {}
        IrWidth::W16 => {
            buf.bswap_r32(r);
            buf.shift_r32_imm(ShiftOp::Shr, r, 16);
        }
        IrWidth::W32 => buf.bswap_r32(r),
        IrWidth::W64 => buf.bswap_r64(r),
    }
}

fn emit_mem_load(
    buf: &mut X64Buf,
    dst: u8,
    base: u8,
    disp: i32,
    width: IrWidth,
    signed: bool,
    big_endian: bool,
) {
    match (width, signed) {
        (IrWidth::W8, true) => buf.ldr_s8_mem(dst, base, disp),
        (IrWidth::W8, false) => buf.ldr_u8_mem(dst, base, disp),
        (IrWidth::W16, true) => buf.ldr_s16_mem(dst, base, disp),
        (IrWidth::W16, false) => buf.ldr_u16_mem(dst, base, disp),
        (IrWidth::W32, _) => buf.ldr_r32_mem(dst, base, disp),
        (IrWidth::W64, _) => buf.ldr_r64_mem(dst, base, disp),
    }
    if big_endian {
        apply_bswap_load(buf, dst, width, signed);
    }
}

fn emit_mem_store(
    buf: &mut X64Buf,
    base: u8,
    disp: i32,
    src: u8,
    width: IrWidth,
    big_endian: bool,
    scratch: u8,
) {
    let val = if big_endian && width != IrWidth::W8 {
        if width == IrWidth::W64 {
            buf.mov_r64_r64(scratch, src);
        } else {
            buf.mov_r32_r32(scratch, src);
        }
        apply_bswap_store(buf, scratch, width);
        scratch
    } else {
        src
    };
    match width {
        IrWidth::W8 => buf.str_r8_mem(val, base, disp),
        IrWidth::W16 => buf.str_r16_mem(val, base, disp),
        IrWidth::W32 => buf.str_r32_mem(val, base, disp),
        IrWidth::W64 => buf.str_r64_mem(val, base, disp),
    }
}

fn align_fault_insn_8b(buf: &mut X64Buf, fault_pos: usize) -> usize {
    let end = buf.pos();
    let len = end - fault_pos;
    debug_assert!(
        (5..=8).contains(&len),
        "FaultFastmem instruction length {len} outside 5..=8 bytes"
    );
    let in_q = fault_pos & 7;
    if in_q + len <= 8 {
        return fault_pos;
    }
    let pad = 8 - in_q;
    let new_pos = fault_pos + pad;
    buf.bytes.resize(new_pos + len, 0);
    buf.bytes.copy_within(fault_pos..end, new_pos);
    buf.bytes[fault_pos..new_pos].fill(0x90);
    new_pos
}

fn emit_fp_load_from_ptr(
    buf: &mut X64Buf,
    xmm: u8,
    base: u8,
    disp: i32,
    double: bool,
    big_endian: bool,
    scratch: u8,
) {
    if big_endian {
        if double {
            buf.ldr_r64_mem(scratch, base, disp);
            buf.bswap_r64(scratch);
            buf.movq_xmm_r64(xmm, scratch);
        } else {
            buf.ldr_r32_mem(scratch, base, disp);
            buf.bswap_r32(scratch);
            buf.movd_xmm_r32(xmm, scratch);
        }
    } else if double {
        buf.movsd_load(xmm, base, disp);
    } else {
        buf.movss_load(xmm, base, disp);
    }
}

fn emit_fp_store_to_ptr(
    buf: &mut X64Buf,
    base: u8,
    disp: i32,
    xmm: u8,
    double: bool,
    big_endian: bool,
    scratch: u8,
) {
    if big_endian {
        if double {
            buf.movq_r64_xmm(scratch, xmm);
            buf.bswap_r64(scratch);
            buf.str_r64_mem(scratch, base, disp);
        } else {
            buf.movd_r32_xmm(scratch, xmm);
            buf.bswap_r32(scratch);
            buf.str_r32_mem(scratch, base, disp);
        }
    } else if double {
        buf.movsd_store(base, disp, xmm);
    } else {
        buf.movss_store(base, disp, xmm);
    }
}

#[inline(always)]
fn emit_test_mem32_imm(buf: &mut X64Buf, base: u8, imm: u32) {
    debug_assert!(base == RCX);
    buf.emit_u8(0xF7);
    buf.emit_u8(0x01);
    buf.emit_u32(imm);
}

#[inline(always)]
fn emit_cqo(buf: &mut X64Buf) {
    buf.emit_u8(0x48);
    buf.emit_u8(0x99);
}

#[inline(always)]
fn emit_div_r64(buf: &mut X64Buf, rm: u8) {
    buf.emit_u8(0x48 | ((rm >> 3) & 1));
    buf.emit_u8(0xF7);
    buf.emit_u8(0xC0 | (6 << 3) | (rm & 7));
}

#[inline(always)]
fn emit_idiv_r64(buf: &mut X64Buf, rm: u8) {
    buf.emit_u8(0x48 | ((rm >> 3) & 1));
    buf.emit_u8(0xF7);
    buf.emit_u8(0xC0 | (7 << 3) | (rm & 7));
}

#[inline(always)]
fn emit_neg_r64(buf: &mut X64Buf, rm: u8) {
    buf.emit_u8(0x48 | ((rm >> 3) & 1));
    buf.emit_u8(0xF7);
    buf.emit_u8(0xC0 | (3 << 3) | (rm & 7));
}

#[inline(always)]
fn emit_not_r64(buf: &mut X64Buf, rm: u8) {
    buf.emit_u8(0x48 | ((rm >> 3) & 1));
    buf.emit_u8(0xF7);
    buf.emit_u8(0xC0 | (2 << 3) | (rm & 7));
}

/// Decodes an ARM VFPv2 data-processing or unary extension instruction eligible for
/// `FPSCR.LEN != 0` short-vector execution, ignoring the condition field in `[31:28]`
/// (except rejecting `0xF`) since conditional VFP ops are already guarded by `then_bb`.
fn decode_vfp_vec_packed(op: u32) -> Option<(u32, bool)> {
    if (op >> 28) == 0xF || ((op >> 25) & 7) != 0b111 || (op & 0x0100_0010) != 0 {
        return None;
    }
    let coproc = (op >> 8) & 0xF;
    if coproc != 10 && coproc != 11 {
        return None;
    }
    let double = coproc == 11;
    let (vd, vn, vm) = ((op >> 12) & 0xF, (op >> 16) & 0xF, op & 0xF);
    let (d_bit, n_bit, m_bit) = (
        (op & (1 << 22)) != 0,
        (op & (1 << 7)) != 0,
        (op & (1 << 5)) != 0,
    );
    let sreg = |v: u32, b: bool| (((v << 1) | (b as u32)) & 31) as u8;
    let dreg = |v: u32, b: bool| ((((b as u32) << 4) | v) & 15) as u8;
    let (rd, rn, rm) = if double {
        (dreg(vd, d_bit), dreg(vn, n_bit), dreg(vm, m_bit))
    } else {
        (sreg(vd, d_bit), sreg(vn, n_bit), sreg(vm, m_bit))
    };
    let negate = (op & (1 << 6)) != 0;
    let (vop, vec_rn) = match ((op >> 20) & 0b1011, negate) {
        (0b0000, false) => (0u32, rn),
        (0b0000, true) => (1, rn),
        (0b0001, false) => (2, rn),
        (0b0001, true) => (3, rn),
        (0b0010, false) => (4, rn),
        (0b0010, true) => (5, rn),
        (0b0011, false) => (6, rn),
        (0b0011, true) => (7, rn),
        (0b1000, false) => (8, rn),
        (0b1011, true) => match ((op >> 16) & 0xF, (op & (1 << 7)) != 0) {
            (0b0000, false) => (9, rd),
            (0b0000, true) => (10, rd),
            (0b0001, false) => (11, rd),
            (0b0001, true) => (12, rd),
            _ => return None,
        },
        _ => return None,
    };
    let bank = if double { 4 } else { 8 };
    let packed = ((double as u32) << 20)
        | ((vop & 0xF) << 16)
        | (((rd as u32) & 31) << 10)
        | (((vec_rn as u32) & 31) << 5)
        | ((rm as u32) & 31);
    Some((packed, rd >= bank))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_helpers_and_encodings() {
        assert_eq!(flag_mask_bits(FlagMask::NZCV), 0xF000_0000);
        assert_eq!(flag_mask_bits(FlagMask::Z), 0x4000_0000);
        assert_eq!(flag_mask_bits(FlagMask::C), 0x2000_0000);
        assert_eq!(fused_x86_cc(IrCond::Hi, FlagKind::Sub), Some(cc::A));
        assert_eq!(fused_x86_cc(IrCond::Cs, FlagKind::Add), Some(cc::C));
        assert_eq!(fused_x86_cc(IrCond::Cs, FlagKind::Sub), Some(cc::NC));
        assert_eq!(fused_x86_cc(IrCond::Hi, FlagKind::Add), None);

        let mut buf = X64Buf::default();
        emit_cqo(&mut buf);
        assert_eq!(buf.bytes(), &[0x48, 0x99]);
        buf.bytes.clear();
        emit_div_r64(&mut buf, RCX);
        assert_eq!(buf.bytes(), &[0x48, 0xF7, 0xF1]);
        buf.bytes.clear();
        emit_idiv_r64(&mut buf, R10);
        assert_eq!(buf.bytes(), &[0x49, 0xF7, 0xFA]);
    }

    #[test]
    fn compile_synthetic_32gpr_mips_function() {
        // Exercises `compile_ir_function_x64` with `RegCacheConfig::x86_64_generic32()`
        // and guest GPRs >= 16 backed by the frame-local extended register array.
        let mut func = IrFunction::new();
        func.entry_guest_pc = 0x8000_0000;
        let b0 = func.begin_block(0x8000_0000, false);
        let a0 = func.alloc_vreg();
        let a1 = func.alloc_vreg();
        let sum = func.alloc_vreg();
        let ext = func.alloc_vreg();
        let out = func.alloc_vreg();
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: a0, reg: GuestReg(0) });
        func.push_op(IrOp::ReadGuestGpr { dst: a1, reg: GuestReg(1) });
        func.push_op(IrOp::Alu {
            dst: sum,
            op: AluOp::Add,
            lhs: a0,
            rhs: a1,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(24), src: sum });
        func.push_op(IrOp::ReadGuestGpr { dst: ext, reg: GuestReg(24) });
        func.push_op(IrOp::AluImm {
            dst: out,
            op: AluOp::Add,
            lhs: ext,
            imm: 7,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: out });
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b0);

        let img = compile_ir_function_x64(
            &func,
            CompileOptions::default(),
            RegCacheConfig::x86_64_generic32(),
        );
        assert_eq!(img.host_arch, HostArch::X86_64);
        assert!(!img.code.is_empty());
        assert!(!img.entries.is_empty());
    }

    #[test]
    fn self_aliased_dying_temps_in_select_bitinsert_and_shift_do_not_panic() {
        // Regression test for Kid Icarus IR compile panic (`read_vreg on non-integer VLoc Unassigned`)
        // plus sibling self-aliasing sites in `BitInsert` and `emit_shift_reg`.
        let mut func = IrFunction::new();
        func.entry_guest_pc = 0x8000_0000;
        let b0 = func.begin_block(0x8000_0000, false);

        let a0 = func.alloc_vreg();
        let a1 = func.alloc_vreg();
        let t_sel = func.alloc_vreg();
        let r_sel = func.alloc_vreg();
        let t_bfi = func.alloc_vreg();
        let r_bfi = func.alloc_vreg();
        let t_sh = func.alloc_vreg();
        let r_sh = func.alloc_vreg();
        let lr = func.alloc_vreg();

        func.push_op(IrOp::ReadGuestGpr { dst: a0, reg: GuestReg(0) });
        func.push_op(IrOp::ReadGuestGpr { dst: a1, reg: GuestReg(1) });
        func.push_op(IrOp::Alu {
            dst: t_sel,
            op: AluOp::Add,
            lhs: a0,
            rhs: a1,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::Select {
            dst: r_sel,
            cond: IrCond::Eq,
            true_val: t_sel,
            false_val: t_sel,
            width: IrWidth::W32,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: r_sel });

        func.push_op(IrOp::AluImm {
            dst: t_bfi,
            op: AluOp::Add,
            lhs: a0,
            imm: 3,
            width: IrWidth::W64,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::BitInsert {
            dst: r_bfi,
            dst_in: t_bfi,
            src: t_bfi,
            lsb: 4,
            width: 8,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(3), src: r_bfi });

        func.push_op(IrOp::AluImm {
            dst: t_sh,
            op: AluOp::Add,
            lhs: a1,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::Shift {
            dst: r_sh,
            kind: ShiftKind::Lsl,
            src: t_sh,
            amount: t_sh,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(4), src: r_sh });

        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b0);

        let img = compile_ir_function_x64(
            &func,
            CompileOptions::default(),
            RegCacheConfig::x86_64_arm32(),
        );
        assert_eq!(img.host_arch, HostArch::X86_64);
        assert!(!img.code.is_empty());
    }

    #[test]
    fn ppc32_pure_alu_self_loop_reserves_scratch_gpr() {
        // Regression test for TTYD `main.dol` compile panic: a pure-ALU self-loop touching
        // 4 unpinned GPRs previously locked all 4 dynamic pool GPRs (R10/R11/RDX/RCX),
        // exhausting unlocked scratch regs on a depth-2 `Alu` expression.
        let mut func = IrFunction::new();
        func.entry_guest_pc = 0x8000_3100;
        let b0 = func.begin_block(0x8000_3100, false);
        let r7 = func.alloc_vreg();
        let r8 = func.alloc_vreg();
        let r9 = func.alloc_vreg();
        let r10 = func.alloc_vreg();
        let s0 = func.alloc_vreg();
        let s1 = func.alloc_vreg();
        let x = func.alloc_vreg();
        let dec = func.alloc_vreg();

        func.push_op(IrOp::ReadGuestGpr { dst: r7, reg: GuestReg(7) });
        func.push_op(IrOp::ReadGuestGpr { dst: r8, reg: GuestReg(8) });
        func.push_op(IrOp::ReadGuestGpr { dst: r9, reg: GuestReg(9) });
        func.push_op(IrOp::ReadGuestGpr { dst: r10, reg: GuestReg(10) });
        func.push_op(IrOp::Alu {
            dst: s0,
            op: AluOp::Add,
            lhs: r7,
            rhs: r8,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::Alu {
            dst: s1,
            op: AluOp::Add,
            lhs: r9,
            rhs: r10,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::Alu {
            dst: x,
            op: AluOp::Xor,
            lhs: s0,
            rhs: s1,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(7), src: x });
        func.push_op(IrOp::AluImm {
            dst: dec,
            op: AluOp::Sub,
            lhs: r10,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NZ,
        });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(10), src: dec });
        func.push_op(IrOp::BranchCond {
            cond: IrCond::Ne,
            target_block: b0,
            fallthrough_block: b0 + 1,
        });
        func.end_block(b0);

        let b1 = func.begin_block(0x8000_3120, false);
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(33) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b1);

        func.compute_preds_and_loops();
        let img = compile_ir_function_x64(
            &func,
            CompileOptions::default(),
            RegCacheConfig::x86_64_ppc32(),
        );
        assert_eq!(img.host_arch, HostArch::X86_64);
        assert!(!img.code.is_empty());
    }
}
