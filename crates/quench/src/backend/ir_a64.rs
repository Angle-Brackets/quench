//! Quench Stage 2 flat micro-IR -> AArch64 native backend.
//!
//! Shares the Quench runtime ABI, stub header, override wrapper, call veneer,
//! branch patcher, and `QUENCH01` image format via [`crate::backend::rt_a64`]:
//! - `w0..w14`: Guest `r[0]..r[14]` (`w13` = `sp`, `w14` = `lr`)
//! - `w15`: Guest `r[15]` (`pc` / branch target)
//! - `x16, x17`: Caller-saved scratch GPRs
//! - `x18`: Platform-reserved (Horizon/macOS/Windows) — **NEVER emitted**
//! - `x19`: `*mut ExecContext` (`offset 0` is `Arm32Context`)
//! - `x20`: `ctx.read_pages` (`PageTable`) or flat arena base (`Fastmem`)
//! - `x21`: `ctx.write_pages` (`PageTable`)
//! - `x22`: `ctx.budget` (`i32` sign-extended to 64 bits via `ldrsw`)
//! - `w23`: Scratch mirror of guest `NZCV` in bits `[31:28]` (hw `NZCV` is authoritative at
//!   block/call/exit boundaries)
//! - `w24`: `ctx.depth` (`u32`, `<= 2048`)
//! - `x25, x26`: Scratch GPRs (`w26` carries slow-path read return / write value)
//! - `x27`: Scratch GPR preserved across `slow_read*` / `slow_write*`
//! - `w28`: `ctx.exit` (`0` = running, `1` = SVC, `2` = BUDGET, `3` = UNWIND)
//! - `x29, x30`: Host FP & LR
//! - `s0..s31`: Guest VFP `s0..s31` (`s30/s31` spilled to `[x19, #SCRATCH_FP]` with strict restore
//!   boundaries before `SyncOut`, calls, branches, `VfpToInt`, `VfpVectorGuard`, and exits).
//!
//! Frame layout:
//! - Standard entry prologue (`DirectCall` target) always pushes a 16-byte `[x29, x30]` frame.
//! - If a function requires stack spill slots (`spill_slots > 0`) or the generic extended GPR
//!   array (`compile_ir_function_a64`, 48 `u32` slots for `r16..r63`), `body_entry` allocates
//!   `extra_frame = align16(spill_slots * 8 + ext_bytes)` **below** `x29` (`sp = x29 - extra_frame`).
//!   Spill slots sit at `[sp, #(k * 8)]` and `r16..r63` sit at `[sp, #(ext_off + (g - 16) * 4)]`.
//!   All `bl` calls push strictly below `sp`. Epilogue and tail-jump paths restore `mov sp, x29`
//!   before returning or branching to a callee body. When `extra_frame == 0`, zero extra frame
//!   instructions are emitted.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::arch::arm32::abi::{offsets as arm32_offsets, EXIT_BUDGET, EXIT_SVC, EXIT_UNWIND};
use crate::arch::arm32::discover::{
    self, analyze, decode_thumb, key, recompiles, Function, Mode, Program, Segment,
};
use crate::backend::abi::ContextOffsets;
use crate::backend::rt_a64::{
    emit_call_veneer, emit_override_wrapper, emit_override_wrapper_for,
    emit_runtime_stubs_for, entries_and_origins, patch_a64_branch, AddrBitSet, FxU32Map, RawEntry,
    Reloc, RelocKind, StubId, UnpatchedA64Fn,
};
use crate::arch::arm32::lift;
use crate::arch::GuestArch;
use crate::backend::a64::{self, cond, CodeBuf, Shift, SP, ZR};
use crate::backend::HostArch;
use crate::binary::{BinaryLayout, OriginData, NO_ORIGIN};
use crate::ir::opt::{optimize_function, IrOptScratch};
use crate::ir::regalloc::{
    CacheAction, HotRegCache, RegAllocScratch, RegCacheConfig, MAX_CACHE_SLOTS,
};
use crate::ir::{
    verify_ir, AluOp, FlagMask, FpBinOp, FpCvtKind, FpMlaOp, FpUnaryOp, FusedAluOp, GuestReg,
    IrArena, IrCond, IrFunction, IrOp, IrWidth, PageGroupInfo, SatOp, ShiftKind, VReg,
    NO_PAGE_GROUP,
};
use crate::runtime::{CompileOptions, CompiledImage, MemoryMode, MAX_OVERRIDES};

const RECOMP_DEPTH_LIMIT: u16 = 2048;
const _: () = assert!(RECOMP_DEPTH_LIMIT == (1 << 11));

const EXT_GPR_START: u8 = 16;
const EXT_GPR_COUNT: usize = 48; // guest regs 16..64
const EXT_GPR_BYTES: u32 = (EXT_GPR_COUNT * 4) as u32;
const EXT_POOL_MASK: u32 = (1u32 << 25) | (1u32 << 26) | (1u32 << 27);
const CHUNK_SIZE: usize = 256;
const MAX_PAGE_GROUP_COLD_EST: usize = 4_000;

// ---------------------------------------------------------------------------
// Extra AArch64 encodings not present in `backend::a64`
// ---------------------------------------------------------------------------

#[inline(always)]
const fn udiv32(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_0800 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn sdiv32(rd: u8, rn: u8, rm: u8) -> u32 {
    0x1AC0_0C00 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn udiv64(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9AC0_0800 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn sdiv64(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9AC0_0C00 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn msub32(rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
    0x1B00_8000
        | ((rm as u32 & 31) << 16)
        | ((ra as u32 & 31) << 10)
        | ((rn as u32 & 31) << 5)
        | (rd as u32 & 31)
}
#[inline(always)]
const fn adds64_imm(rd: u8, rn: u8, imm12: u16, shift12: bool) -> u32 {
    debug_assert!(imm12 <= 0xFFF);
    0xB100_0000
        | ((shift12 as u32) << 22)
        | ((imm12 as u32) << 10)
        | ((rn as u32 & 31) << 5)
        | (rd as u32 & 31)
}
#[inline(always)]
const fn adds64_reg(rd: u8, rn: u8, rm: u8, shift: Shift, amount: u8) -> u32 {
    debug_assert!(!matches!(shift, Shift::Ror) && amount < 64);
    0xAB00_0000
        | ((shift as u32) << 22)
        | ((rm as u32 & 31) << 16)
        | ((amount as u32) << 10)
        | ((rn as u32 & 31) << 5)
        | (rd as u32 & 31)
}
#[inline(always)]
const fn add64_sp_uxtx(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8B20_6000 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn sub64_sp_uxtx(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCB20_6000 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn adc64(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9A00_0000 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn adcs64(rd: u8, rn: u8, rm: u8) -> u32 {
    0xBA00_0000 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn sbc64(rd: u8, rn: u8, rm: u8) -> u32 {
    0xDA00_0000 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn sbcs64(rd: u8, rn: u8, rm: u8) -> u32 {
    0xFA00_0000 | ((rm as u32 & 31) << 16) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn orn64_reg(rd: u8, rn: u8, rm: u8, shift: Shift, amount: u8) -> u32 {
    debug_assert!(amount < 64);
    0xAA20_0000
        | ((shift as u32) << 22)
        | ((rm as u32 & 31) << 16)
        | ((amount as u32) << 10)
        | ((rn as u32 & 31) << 5)
        | (rd as u32 & 31)
}
#[inline(always)]
const fn bics64_reg(rd: u8, rn: u8, rm: u8, shift: Shift, amount: u8) -> u32 {
    debug_assert!(amount < 64);
    0xEA20_0000
        | ((shift as u32) << 22)
        | ((rm as u32 & 31) << 16)
        | ((amount as u32) << 10)
        | ((rn as u32 & 31) << 5)
        | (rd as u32 & 31)
}
#[inline(always)]
const fn mvn64(rd: u8, rm: u8) -> u32 {
    orn64_reg(rd, ZR, rm, Shift::Lsl, 0)
}
#[inline(always)]
const fn shift_var64(op2: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    0x9AC0_2000 | ((rm as u32 & 31) << 16) | (op2 << 10) | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn lslv64(rd: u8, rn: u8, rm: u8) -> u32 {
    shift_var64(0b00, rd, rn, rm)
}
#[inline(always)]
const fn lsrv64(rd: u8, rn: u8, rm: u8) -> u32 {
    shift_var64(0b01, rd, rn, rm)
}
#[inline(always)]
const fn asrv64(rd: u8, rn: u8, rm: u8) -> u32 {
    shift_var64(0b10, rd, rn, rm)
}
#[inline(always)]
const fn rorv64(rd: u8, rn: u8, rm: u8) -> u32 {
    shift_var64(0b11, rd, rn, rm)
}
#[inline(always)]
const fn ror64_imm(rd: u8, rn: u8, shift: u8) -> u32 {
    debug_assert!(shift < 64);
    0x93C0_0000
        | ((rn as u32 & 31) << 16)
        | ((shift as u32) << 10)
        | ((rn as u32 & 31) << 5)
        | (rd as u32 & 31)
}
#[inline(always)]
const fn sbfx32(rd: u8, rn: u8, lsb: u8, width: u8) -> u32 {
    a64::sbfm32(rd, rn, lsb, lsb + width - 1)
}
#[inline(always)]
const fn sbfx64(rd: u8, rn: u8, lsb: u8, width: u8) -> u32 {
    a64::sbfm64(rd, rn, lsb, lsb + width - 1)
}
#[inline(always)]
const fn ubfx64(rd: u8, rn: u8, lsb: u8, width: u8) -> u32 {
    a64::ubfm64(rd, rn, lsb, lsb + width - 1)
}
#[inline(always)]
const fn clz64(rd: u8, rn: u8) -> u32 {
    0xDAC0_1000 | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn rev64(rd: u8, rn: u8) -> u32 {
    0xDAC0_0C00 | ((rn as u32 & 31) << 5) | (rd as u32 & 31)
}
#[inline(always)]
const fn csel64(rd: u8, rn: u8, rm: u8, c: u8) -> u32 {
    0x9A80_0000
        | ((rm as u32 & 31) << 16)
        | ((c as u32 & 15) << 12)
        | ((rn as u32 & 31) << 5)
        | (rd as u32 & 31)
}
#[inline(always)]
const fn ldrsb32_uoff(wt: u8, xn: u8, byte_off: u16) -> u32 {
    debug_assert!(byte_off <= 0xFFF);
    0x39C0_0000 | ((byte_off as u32) << 10) | ((xn as u32 & 31) << 5) | (wt as u32 & 31)
}
#[inline(always)]
const fn ldrsh32_uoff(wt: u8, xn: u8, byte_off: u16) -> u32 {
    debug_assert!(byte_off.is_multiple_of(2) && (byte_off / 2) <= 0xFFF);
    0x79C0_0000 | (((byte_off / 2) as u32) << 10) | ((xn as u32 & 31) << 5) | (wt as u32 & 31)
}
#[inline(always)]
const fn ldr64_reg_uxtw(xt: u8, xn: u8, wm: u8) -> u32 {
    0xF860_4800 | ((wm as u32 & 31) << 16) | ((xn as u32 & 31) << 5) | (xt as u32 & 31)
}
#[inline(always)]
const fn str64_reg_uxtw(xt: u8, xn: u8, wm: u8) -> u32 {
    0xF820_4800 | ((wm as u32 & 31) << 16) | ((xn as u32 & 31) << 5) | (xt as u32 & 31)
}
#[inline(always)]
const fn ldr_d_reg_uxtw(dt: u8, xn: u8, wm: u8) -> u32 {
    0xFC60_4800 | ((wm as u32 & 31) << 16) | ((xn as u32 & 31) << 5) | (dt as u32 & 31)
}
#[inline(always)]
const fn str_d_reg_uxtw(dt: u8, xn: u8, wm: u8) -> u32 {
    0xFC20_4800 | ((wm as u32 & 31) << 16) | ((xn as u32 & 31) << 5) | (dt as u32 & 31)
}
#[inline(always)]
const fn encode_addsub_imm12(val: u32) -> Option<(u16, bool)> {
    if val <= 0xFFF {
        Some((val as u16, false))
    } else if (val & 0xFF00_0FFF) == 0 {
        Some(((val >> 12) as u16, true))
    } else {
        None
    }
}
#[inline(always)]
const fn align16(bytes: u32) -> u32 {
    (bytes + 15) & !15
}
#[inline(always)]
const fn sreg(vd: u32, extra: bool) -> u8 {
    (((vd << 1) | (extra as u32)) & 31) as u8
}
#[inline(always)]
const fn dreg(vd: u32, extra: bool) -> u8 {
    ((((extra as u32) << 4) | vd) & 15) as u8
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Compiles a guest binary image described by `layout` and `raw` through the Stage 2 IR pipeline
/// into a position-independent AArch64 [`CompiledImage`].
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
/// position-independent AArch64 [`CompiledImage`].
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

    // Normalize & deduplicate override_addrs against discovered function modes.
    let mut override_keys: Vec<u32> = Vec::with_capacity(override_addrs.len().min(MAX_OVERRIDES));
    let mut override_map: FxU32Map<usize> =
        FxU32Map::with_capacity(override_addrs.len().min(MAX_OVERRIDES));
    for &ovr_raw in override_addrs {
        let ovr_addr = ovr_raw & !1;
        let norm_key = match analysis.functions.get(&ovr_addr) {
            Some(f) if recompiles(ovr_addr, f) => key(ovr_addr, f.mode),
            _ => ovr_raw,
        };
        if override_map.contains_key(norm_key) {
            log::warn!("skipping duplicate override address {ovr_raw:#010x} (key {norm_key:#010x})");
            continue;
        }
        if override_keys.len() >= MAX_OVERRIDES {
            log::warn!(
                "override count exceeds MAX_OVERRIDES ({MAX_OVERRIDES}); truncating remaining entries starting at {ovr_raw:#010x}"
            );
            break;
        }
        let idx = override_keys.len();
        override_keys.push(norm_key);
        override_map.insert(norm_key, idx);
    }

    let raw_functions: Vec<(u32, Function)> = analysis
        .functions
        .into_iter()
        .filter(|&(entry, ref f)| recompiles(entry, f))
        .collect();

    // Global 1.0x instruction deduplication matching `emit_a64::compile_program`.
    let approx_insns: usize = raw_functions.iter().map(|(_, f)| f.instructions.len()).sum();
    let mut owner_of: FxU32Map<u32> = FxU32Map::with_capacity(approx_insns);
    let mut global_labels = AddrBitSet::new(program.text.base, program.text.bytes.len());
    for &(entry, ref f) in &raw_functions {
        let f_key = key(entry, f.mode);
        owner_of.insert(f_key, f_key);
        for &lbl in &f.labels {
            global_labels.insert(key(lbl, f.mode));
        }
    }
    // Overridden functions claim all of their instructions first so `call_original` runs the full body.
    for &ovr_key in &override_keys {
        let ovr_addr = ovr_key & !1;
        if let Ok(pos) = raw_functions.binary_search_by_key(&ovr_addr, |&(e, _)| e) {
            let f = &raw_functions[pos].1;
            let f_key = key(ovr_addr, f.mode);
            for &addr in &f.instructions {
                owner_of.insert_if_absent(key(addr, f.mode), f_key);
            }
        }
    }
    for &(entry, ref f) in &raw_functions {
        let f_key = key(entry, f.mode);
        for &addr in &f.instructions {
            owner_of.insert_if_absent(key(addr, f.mode), f_key);
        }
    }
    for (_, f) in &raw_functions {
        for &addr in &f.instructions {
            let a_key = key(addr, f.mode);
            let sz = if f.mode == Mode::Thumb {
                let op = program.text.read16(addr).unwrap_or(0);
                let second = addr.checked_add(2).and_then(|n| program.text.read16(n));
                decode_thumb(op, second, addr).1
            } else {
                4
            };
            let n_key = key(addr.wrapping_add(sz), f.mode);
            if let (Some(o1), Some(o2)) = (owner_of.get(a_key), owner_of.get(n_key)) {
                if o1 != o2 {
                    global_labels.insert(n_key);
                }
            }
        }
    }
    global_labels.finalize();

    let mut dedup_funcs: Vec<DedupIrFunc> = Vec::with_capacity(raw_functions.len());
    let mut known_targets = AddrBitSet::new(program.text.base, program.text.bytes.len());
    for (entry, f) in raw_functions {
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
        let labels: BTreeSet<u32> = instructions
            .iter()
            .copied()
            .filter(|&a| global_labels.contains(key(a, f.mode)))
            .collect();
        // Only function entries enter `known_targets` so cross-function direct calls/tail jumps
        // cannot bypass the target function's stale check.
        if labels.contains(&entry) {
            known_targets.insert(f_key);
        }
        dedup_funcs.push(DedupIrFunc {
            entry,
            func: Function {
                source: f.source,
                mode: f.mode,
                instructions,
                labels,
            },
        });
    }
    drop(owner_of);
    drop(global_labels);
    known_targets.finalize();

    let mut leaf_targets = AddrBitSet::new(program.text.base, program.text.bytes.len());
    let mut pure_return_targets = AddrBitSet::new(program.text.base, program.text.bytes.len());
    let mut kills_flags_on_entry = AddrBitSet::new(program.text.base, program.text.bytes.len());
    for df in &dedup_funcs {
        let f_key = key(df.entry, df.func.mode);
        if known_targets.contains(f_key) && !override_map.contains_key(f_key) {
            if is_pure_leaf_function(&program.text, df) {
                leaf_targets.insert(f_key);
                if is_pure_return_target(&program.text, df) {
                    pure_return_targets.insert(f_key);
                }
            }
            if lift::fn_kills_flags_on_entry(&program.text, df.entry, df.func.mode, &df.func.instructions) {
                kills_flags_on_entry.insert(f_key);
            }
        }
    }
    leaf_targets.finalize();
    pure_return_targets.finalize();
    kills_flags_on_entry.finalize();

    let total_funcs = dedup_funcs.len().max(1);
    let done_funcs = AtomicUsize::new(0);

    let compile_slice = |scratch: &mut ThreadScratch, (chunk_idx, slice): (usize, &[DedupIrFunc])| -> ChunkOut {
        let mut out = ChunkOut::with_capacity(slice.len());
        let base_idx = chunk_idx * CHUNK_SIZE;
        let known_fn = |k: u32| known_targets.contains(k);
        let kills_fn = |k: u32| kills_flags_on_entry.contains(k);
        for (i, df) in slice.iter().enumerate() {
            let f_idx = (base_idx + i) as u32;
            scratch.arena.clear();
            lift::lift_function_with_scratch(
                df.entry,
                &df.func,
                f_idx,
                &program.text,
                &known_fn,
                &kills_fn,
                options,
                &mut scratch.arena,
                &mut scratch.lift,
            );
            optimize_function(&mut scratch.arena, options, &mut scratch.opt);
            scratch.regalloc.clear();

            #[cfg(debug_assertions)]
            {
                let f_key = key(df.entry, df.func.mode);
                if leaf_targets.contains(f_key) {
                    for &op in &scratch.arena.ops {
                        debug_assert!(
                            !matches!(
                                op,
                                IrOp::CallDirect { .. }
                                    | IrOp::CallIndirect { .. }
                                    | IrOp::TailJumpDirect { .. }
                                    | IrOp::JumpIndirect { .. }
                                    | IrOp::ResetJumpIndirect { .. }
                                    | IrOp::Yield { .. }
                                    | IrOp::Svc { .. }
                                    | IrOp::Interpret { .. }
                            ),
                            "leaf_targets false positive for 0x{f_key:08X}: {op:?}"
                        );
                    }
                    if pure_return_targets.contains(f_key) {
                        for &op in &scratch.arena.ops {
                            debug_assert!(
                                !matches!(op, IrOp::WriteGuestGpr { reg: GuestReg(14), .. }),
                                "pure_return_targets false positive for 0x{f_key:08X}: {op:?}"
                            );
                        }
                    }
                }
            }

            let allow_stale = options.emit_stale_checks;
            emit_ir_function(
                &scratch.arena,
                options,
                &known_targets,
                &leaf_targets,
                &pure_return_targets,
                allow_stale,
                false,
                None,
                ContextOffsets::ARM32,
                &mut scratch.emit,
            );

            let word_start = out.words.len() as u32;
            out.words.extend_from_slice(&scratch.emit.buf.words);

            let label_start = out.label_words.len() as u32;
            let mut label_pairs = Vec::with_capacity(scratch.arena.guest_to_block.len());
            for &(guest_addr, block_id) in &scratch.arena.guest_to_block {
                if let Some(&b_word) = scratch.emit.block_entry_words.get(block_id as usize) {
                    let is_entry = guest_addr == df.entry;
                    let w = if is_entry {
                        scratch.emit.body_entry_word
                    } else if scratch.emit.extra_frame > 0 {
                        scratch
                            .emit
                            .external_label_words
                            .get(block_id as usize)
                            .copied()
                            .unwrap_or(b_word)
                    } else {
                        b_word
                    };
                    label_pairs.push((guest_addr, w));
                }
            }
            label_pairs.sort_unstable_by_key(|&(a, _)| a);
            label_pairs.dedup_by_key(|e| e.0);
            let label_len = label_pairs.len() as u32;
            out.label_words.extend_from_slice(&label_pairs);

            let reloc_start = out.relocs.len() as u32;
            let reloc_len = scratch.emit.relocs.len() as u32;
            out.relocs.extend_from_slice(&scratch.emit.relocs);

            let fault_start = out.fault_entries.len() as u32;
            let fault_len = scratch.emit.fault_entries.len() as u32;
            out.fault_entries
                .extend_from_slice(&scratch.emit.fault_entries);

            let spans = compute_function_spans(&program.text, &df.func, options.fold_text_literals);
            out.funcs.push(CompiledFuncMeta {
                entry: df.entry,
                mode: df.func.mode,
                word_start,
                label_start,
                label_len,
                reloc_start,
                reloc_len,
                fault_start,
                fault_len,
                spans,
            });
        }
        let prev = done_funcs.fetch_add(slice.len(), Ordering::Relaxed) + slice.len();
        let pct = 10 + (prev * 82) / total_funcs;
        progress(pct.min(92), 100);
        out
    };

    let compiled_chunks: Vec<ChunkOut> = if cfg!(not(target_os = "horizon"))
        && options.threads.is_none()
        && dedup_funcs.len() < CHUNK_SIZE * 2
    {
        let mut scratch = ThreadScratch::new();
        dedup_funcs
            .chunks(CHUNK_SIZE)
            .enumerate()
            .map(|item| compile_slice(&mut scratch, item))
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
            let mut scratch = ThreadScratch::new();
            dedup_funcs
                .chunks(CHUNK_SIZE)
                .enumerate()
                .map(|item| compile_slice(&mut scratch, item))
                .collect()
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .stack_size(2 * 1024 * 1024)
                .thread_name(|i| format!("ir-a64-{i}"))
                .build();
            match pool {
                Ok(pool) => pool.install(|| {
                    dedup_funcs
                        .par_chunks(CHUNK_SIZE)
                        .enumerate()
                        .map_init(ThreadScratch::new, compile_slice)
                        .collect()
                }),
                Err(_) => {
                    let mut scratch = ThreadScratch::new();
                    dedup_funcs
                        .chunks(CHUNK_SIZE)
                        .enumerate()
                        .map(|item| compile_slice(&mut scratch, item))
                        .collect()
                }
            }
        }
    };

    // Emit shared runtime stubs at word 0.
    let total_chunk_words: usize = compiled_chunks
        .iter()
        .map(|c| c.words.len() + c.funcs.len() * 16)
        .sum();
    let total_func_count: usize = compiled_chunks.iter().map(|c| c.funcs.len()).sum();
    let total_label_count: usize = compiled_chunks.iter().map(|c| c.label_words.len()).sum();
    let mut final_buf = CodeBuf::with_capacity(4096 + total_chunk_words);
    let stubs = emit_runtime_stubs_for(&mut final_buf, ContextOffsets::ARM32, options.memory_mode);

    let mut prologue_words: FxU32Map<usize> = FxU32Map::with_capacity(total_func_count);
    let mut body_words: FxU32Map<usize> = FxU32Map::with_capacity(total_func_count);
    let mut raw_entries: Vec<RawEntry> =
        Vec::with_capacity(total_label_count + override_keys.len());
    let mut override_relocs: Vec<Reloc> = Vec::new();
    let mut functions_spans: Vec<(u32, Vec<(u32, u32)>)> = Vec::with_capacity(total_func_count);
    let mut chunk_bases: Vec<usize> = Vec::with_capacity(compiled_chunks.len());
    let mut func_idx = 0u32;

    for chunk in &compiled_chunks {
        let chunk_base = final_buf.pos();
        chunk_bases.push(chunk_base);
        final_buf.words.extend_from_slice(&chunk.words);

        for meta in &chunk.funcs {
            let base_word = chunk_base + meta.word_start as usize;
            let f_key = key(meta.entry, meta.mode);
            let ls = meta.label_start as usize;
            let le = ls + meta.label_len as usize;

            let mut entry_local_word: Option<usize> = None;
            for &(label_addr, local_word) in &chunk.label_words[ls..le] {
                let l_key = key(label_addr, meta.mode);
                let byte_off = ((base_word + local_word as usize) * 4) as u32;
                let prio = if label_addr == meta.entry {
                    entry_local_word = Some(local_word as usize);
                    1
                } else {
                    0
                };
                raw_entries.push(RawEntry {
                    key: l_key,
                    byte_off,
                    owner: func_idx,
                    prio,
                });
            }

            if let Some(entry_local) = entry_local_word {
                let raw_prologue = base_word;
                let raw_body = base_word + entry_local;
                if let Some(ovr_idx) = override_map.get(f_key) {
                    let (ovr_prologue, ovr_body, ovr_relocs) = emit_override_wrapper(
                        &mut final_buf,
                        ovr_idx,
                        (raw_body * 4) as u32,
                        f_key,
                    );
                    prologue_words.insert(f_key, ovr_prologue);
                    body_words.insert(f_key, ovr_body);
                    raw_entries.push(RawEntry {
                        key: f_key,
                        byte_off: (ovr_body * 4) as u32,
                        owner: NO_ORIGIN,
                        prio: 2,
                    });
                    override_relocs.extend(ovr_relocs);
                } else {
                    prologue_words.insert(f_key, raw_prologue);
                    body_words.insert(f_key, raw_body);
                }
            }

            functions_spans.push((meta.entry, meta.spans.clone()));
            func_idx += 1;
        }
    }

    raw_entries.sort_unstable_by_key(|e| (e.key, std::cmp::Reverse(e.prio), e.owner));
    raw_entries.dedup_by_key(|e| e.key);

    let lookup_entry = |k: u32| -> Option<u32> {
        raw_entries
            .binary_search_by_key(&k, |e| e.key)
            .ok()
            .map(|i| raw_entries[i].byte_off)
    };

    let mut call_veneers: FxU32Map<usize> = FxU32Map::new();
    for chunk in &compiled_chunks {
        for rel in &chunk.relocs {
            if let RelocKind::DirectCall(target_key) = rel.kind {
                if !prologue_words.contains_key(target_key) && !call_veneers.contains_key(target_key)
                {
                    if let Some(body_bytes) = lookup_entry(target_key) {
                        let veneer_word =
                            emit_call_veneer(&mut final_buf, (body_bytes / 4) as usize);
                        call_veneers.insert(target_key, veneer_word);
                    }
                }
            }
        }
    }

    for rel in override_relocs {
        let at_word = rel.local_word as usize;
        let (target_word, is_call) = match rel.kind {
            RelocKind::StubBl(s) => (stubs.word_of(s), true),
            RelocKind::StubB(s) => (stubs.word_of(s), false),
            _ => unreachable!("override wrapper only emits stub relocs"),
        };
        patch_a64_branch(&mut final_buf, at_word, target_word, is_call);
    }

    let mut all_faults: Vec<(u32, u32)> = Vec::new();
    for (chunk_base, chunk) in chunk_bases.into_iter().zip(compiled_chunks) {
        let chunk_base_byte = (chunk_base * 4) as u32;
        for meta in chunk.funcs {
            let base_word = chunk_base + meta.word_start as usize;
            let func_base_byte = (base_word * 4) as u32;
            let fs = meta.fault_start as usize;
            let fe = fs + meta.fault_len as usize;
            let _ = chunk_base_byte;
            for &(f_off, c_off) in &chunk.fault_entries[fs..fe] {
                all_faults.push((func_base_byte + f_off, func_base_byte + c_off));
            }
            let rs = meta.reloc_start as usize;
            let re = rs + meta.reloc_len as usize;
            for rel in &chunk.relocs[rs..re] {
                let at_word = base_word + rel.local_word as usize;
                let (target_word, is_call) = match rel.kind {
                    RelocKind::StubBl(s) => (stubs.word_of(s), true),
                    RelocKind::StubB(s) => (stubs.word_of(s), false),
                    RelocKind::DirectCall(t_key) => (
                        prologue_words
                            .get(t_key)
                            .or_else(|| call_veneers.get(t_key))
                            .unwrap_or(stubs.indirect_call),
                        true,
                    ),
                    RelocKind::DirectTailJump(t_key) => (
                        body_words
                            .get(t_key)
                            .or_else(|| lookup_entry(t_key).map(|b| (b / 4) as usize))
                            .unwrap_or(stubs.indirect_jump),
                        false,
                    ),
                };
                patch_a64_branch(&mut final_buf, at_word, target_word, is_call);
            }
        }
    }

    progress(96, 100);
    let (entries, origins) = entries_and_origins(&program.text, raw_entries, &functions_spans);
    progress(100, 100);

    all_faults.sort_unstable_by_key(|&(f, _)| f);
    CompiledImage {
        guest_arch: GuestArch::Arm32,
        host_arch: HostArch::AArch64,
        program_id,
        text_hash,
        flags: options.cache_flags(),
        fastmem_mask: match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable | MemoryMode::FaultFastmem => None,
        },
        enter_offset: (stubs.enter * 4) as u32,
        code: final_buf.into_bytes(),
        entries,
        origins,
        override_keys,
        fault_entries: all_faults,
    }
}

/// Persistent reusable scratch buffers for lazy IR-to-AArch64 single-function compilation.
pub(crate) struct LazyIrScratch(ThreadScratch);

impl LazyIrScratch {
    pub(crate) fn new() -> Self {
        Self(ThreadScratch::new())
    }
}

/// Compiles a single discovered ARM32 function through the Stage 2 IR pipeline into an
/// [`UnpatchedA64Fn`] suitable for `runtime::lazy`.
#[allow(dead_code)]
pub(crate) fn compile_single_unpatched(
    entry: u32,
    func: &discover::Function,
    text: &Segment,
    options: CompileOptions,
) -> UnpatchedA64Fn {
    let mut scratch = LazyIrScratch::new();
    compile_single_unpatched_with_scratch(entry, func, text, options, &mut scratch)
}

/// Like [`compile_single_unpatched`], reusing persistent [`LazyIrScratch`] buffers and
/// a zero-allocation single-target `AddrBitSet`.
pub(crate) fn compile_single_unpatched_with_scratch(
    entry: u32,
    func: &discover::Function,
    text: &Segment,
    options: CompileOptions,
    scratch: &mut LazyIrScratch,
) -> UnpatchedA64Fn {
    let entry = entry & !1;
    let self_key = key(entry, func.mode);
    let known_targets = AddrBitSet::single(self_key);
    let empty_set = AddrBitSet::empty();

    let ts = &mut scratch.0;
    let known_fn = |k: u32| k == self_key;
    let self_kills = lift::fn_kills_flags_on_entry(text, entry, func.mode, &func.instructions);
    let kills_fn = |k: u32| k == self_key && self_kills;
    lift::lift_function_with_scratch(
        entry,
        func,
        0,
        text,
        &known_fn,
        &kills_fn,
        options,
        &mut ts.arena,
        &mut ts.lift,
    );
    optimize_function(&mut ts.arena, options, &mut ts.opt);

    emit_ir_function(
        &ts.arena,
        options,
        &known_targets,
        &empty_set,
        &empty_set,
        false,
        false,
        None,
        ContextOffsets::ARM32,
        &mut ts.emit,
    );

    let mut out_labels = Vec::with_capacity(ts.arena.guest_to_block.len());
    let mut entry_local = ts.emit.body_entry_word * 4;
    for &(guest_addr, block_id) in &ts.arena.guest_to_block {
        if let Some(&b_word) = ts.emit.block_entry_words.get(block_id as usize) {
            let w = if guest_addr == entry {
                entry_local = ts.emit.body_entry_word * 4;
                ts.emit.body_entry_word
            } else if ts.emit.extra_frame > 0 {
                ts.emit
                    .external_label_words
                    .get(block_id as usize)
                    .copied()
                    .unwrap_or(b_word)
            } else {
                b_word
            };
            out_labels.push((key(guest_addr, func.mode), w * 4));
        }
    }
    out_labels.sort_unstable_by_key(|&(k, _)| k);
    out_labels.dedup_by_key(|e| e.0);
    if out_labels.binary_search_by_key(&self_key, |&(k, _)| k).is_err() {
        let pos = out_labels.partition_point(|&(k, _)| k < self_key);
        out_labels.insert(pos, (self_key, entry_local));
    }

    let spans = compute_function_spans(text, func, options.fold_text_literals);
    let mut code = Vec::with_capacity(ts.emit.buf.words.len() * 4);
    for &w in &ts.emit.buf.words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let mut fault_entries = ts.emit.fault_entries.clone();
    fault_entries.sort_unstable_by_key(|&(f, _)| f);
    UnpatchedA64Fn {
        code,
        align: 4,
        entry_key: self_key,
        entry_local,
        labels: out_labels,
        spans,
        fault_entries,
        relocs: ts.emit.relocs.clone(),
    }
}

/// Compiles a standalone (possibly 32+-GPR) [`IrFunction`] with the shared AArch64 runtime
/// stub header and patched internal/stub branches.
///
/// Guest GPRs `0..15` map directly to `w0..w15` (backed by `Arm32Context::r[0..16]`).
/// Guest GPRs `16..63` are cached in `HotRegCache` using the safe scratch pool `[25, 26, 27]`
/// (never `x18`) backed by a zero-initialized, 16-byte-aligned frame array
/// `[sp, #ext_off + (g - 16) * 4]`.
pub fn compile_ir_function_a64(
    func: &IrFunction,
    options: CompileOptions,
    reg_cfg: RegCacheConfig,
) -> CompiledImage {
    debug_assert!(
        verify_ir(func).is_ok(),
        "invalid IR passed to compile_ir_function_a64: {:?}",
        verify_ir(func)
    );
    debug_assert!(
        !reg_cfg.dynamic_pool.contains(&18),
        "AArch64 dynamic pool must never contain platform-reserved x18"
    );
    // Keep guest 0..15 pinned to w0..w15 to match `emit_runtime_stubs` (`sync_in` / `sync_out`),
    // and ensure the dynamic pool for guest 16..63 uses only safe scratch GPRs in 25..=27.
    let effective_cfg = if (0..16).all(|g| reg_cfg.pinned[g] == Some(g as u8))
        && !reg_cfg.dynamic_pool.is_empty()
        && reg_cfg.dynamic_pool.iter().all(|&h| matches!(h, 25..=27))
    {
        reg_cfg
    } else {
        RegCacheConfig::aarch64_arm32()
    };

    let empty_set = AddrBitSet::empty();
    let mut emit = FnScratch::new();
    emit_ir_function(
        func,
        options,
        &empty_set,
        &empty_set,
        &empty_set,
        false,
        true,
        Some(effective_cfg),
        ContextOffsets::ARM32,
        &mut emit,
    );

    let mut final_buf = CodeBuf::with_capacity(1024 + emit.buf.words.len());
    let stubs = emit_runtime_stubs_for(&mut final_buf, ContextOffsets::ARM32, options.memory_mode);
    let func_base = final_buf.pos();
    final_buf.words.extend_from_slice(&emit.buf.words);

    for rel in &emit.relocs {
        let at_word = func_base + rel.local_word as usize;
        let (target_word, is_call) = match rel.kind {
            RelocKind::StubBl(s) => (stubs.word_of(s), true),
            RelocKind::StubB(s) => (stubs.word_of(s), false),
            RelocKind::DirectCall(_) => (stubs.indirect_call, true),
            RelocKind::DirectTailJump(_) => (stubs.indirect_jump, false),
        };
        patch_a64_branch(&mut final_buf, at_word, target_word, is_call);
    }

    let entry_key = func.entry_guest_pc | (func.entry_thumb as u32);
    let entry_byte = ((func_base + emit.body_entry_word as usize) * 4) as u32;
    let entries = vec![(entry_key, entry_byte)];
    let origins = OriginData {
        pieces: Vec::new(),
        functions: Vec::new(),
        runs: Vec::new(),
        owners: vec![NO_ORIGIN],
    };

    let func_base_byte = (func_base * 4) as u32;
    let mut fault_entries: Vec<(u32, u32)> = emit
        .fault_entries
        .iter()
        .map(|&(f, c)| (func_base_byte + f, func_base_byte + c))
        .collect();
    fault_entries.sort_unstable_by_key(|&(f, _)| f);
    CompiledImage {
        guest_arch: GuestArch::Arm32,
        host_arch: HostArch::AArch64,
        program_id: 0,
        text_hash: 0,
        flags: options.cache_flags(),
        fastmem_mask: match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable | MemoryMode::FaultFastmem => None,
        },
        enter_offset: (stubs.enter * 4) as u32,
        code: final_buf.into_bytes(),
        entries,
        origins,
        override_keys: Vec::new(),
        fault_entries,
    }
}

/// Compiles a slice of already-lifted PPC32 [`IrFunction`]s into a position-independent
/// AArch64 [`CompiledImage`] targeting [`ContextOffsets::PPC32`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_ppc32_ir_a64(
    program_id: u64,
    text_hash: u64,
    ir_funcs: &mut [IrFunction],
    origins: OriginData,
    override_keys: Vec<u32>,
    options: CompileOptions,
    on_progress: impl Fn(usize, usize) + Sync,
) -> CompiledImage {
    let abi = ContextOffsets::PPC32;
    let total_funcs = ir_funcs.len().max(1);

    let mut override_map: FxU32Map<usize> = FxU32Map::with_capacity(override_keys.len());
    for (slot, &ovr_key) in override_keys.iter().enumerate() {
        override_map.insert(ovr_key & !3, slot);
    }

    let mut known_targets = if let Some(first) = ir_funcs.first() {
        let mut min_pc = first.entry_guest_pc & !3;
        let mut max_pc = min_pc;
        for f in ir_funcs.iter().skip(1) {
            let k = f.entry_guest_pc & !3;
            min_pc = min_pc.min(k);
            max_pc = max_pc.max(k);
        }
        AddrBitSet::new(min_pc, (max_pc - min_pc) as usize)
    } else {
        AddrBitSet::single(0)
    };
    for f in ir_funcs.iter() {
        known_targets.insert(f.entry_guest_pc & !3);
    }
    known_targets.finalize();
    let empty_set = AddrBitSet::empty();

    struct Ppc32Scratch {
        opt: IrOptScratch,
        emit: FnScratch,
    }
    impl Ppc32Scratch {
        fn new() -> Self {
            Self {
                opt: IrOptScratch::new(),
                emit: FnScratch::new(),
            }
        }
    }
    struct Ppc32ChunkOut {
        words: Vec<u32>,
        entries: Vec<(u32, u8, u32, u32)>,
        relocs: Vec<(usize, RelocKind)>,
        fault_entries: Vec<(u32, u32)>,
        funcs: Vec<(u32, usize, usize)>,
    }

    let done_funcs = AtomicUsize::new(0);
    let compile_slice =
        |sc: &mut Ppc32Scratch, (chunk_idx, slice): (usize, &mut [IrFunction])| -> Ppc32ChunkOut {
            let base_idx = chunk_idx * CHUNK_SIZE;
            let mut out = Ppc32ChunkOut {
                words: Vec::with_capacity(slice.len() * 64),
                entries: Vec::with_capacity(slice.len() * 2),
                relocs: Vec::with_capacity(slice.len() * 3),
                fault_entries: Vec::new(),
                funcs: Vec::with_capacity(slice.len()),
            };
            for (i, ir) in slice.iter_mut().enumerate() {
                let func_idx = (base_idx + i) as u32;
                let f_key = ir.entry_guest_pc & !3;
                optimize_function(ir, options, &mut sc.opt);
                emit_ir_function(
                    ir,
                    options,
                    &known_targets,
                    &empty_set,
                    &empty_set,
                    options.emit_stale_checks,
                    true,
                    None,
                    abi,
                    &mut sc.emit,
                );
                let base_word = out.words.len();
                let base_byte = (base_word * 4) as u32;
                out.words.extend_from_slice(&sc.emit.buf.words);
                for rel in &sc.emit.relocs {
                    out.relocs.push((base_word + rel.local_word as usize, rel.kind));
                }
                for &(f_off, c_off) in &sc.emit.fault_entries {
                    out.fault_entries.push((base_byte + f_off, base_byte + c_off));
                }
                for &(guest_addr, block_id) in &ir.guest_to_block {
                    if let Some(&b_word) = sc.emit.block_entry_words.get(block_id as usize) {
                        let l_key = guest_addr & !3;
                        let w = if l_key == f_key {
                            sc.emit.body_entry_word
                        } else if sc.emit.extra_frame > 0 {
                            sc.emit
                                .external_label_words
                                .get(block_id as usize)
                                .copied()
                                .unwrap_or(b_word)
                        } else {
                            b_word
                        };
                        let prio = if l_key == f_key { 1 } else { 0 };
                        out.entries.push((
                            l_key,
                            prio,
                            ((base_word + w as usize) * 4) as u32,
                            func_idx,
                        ));
                    }
                }
                out.funcs.push((f_key, base_word, base_word + sc.emit.body_entry_word as usize));
            }
            let prev = done_funcs.fetch_add(slice.len(), Ordering::Relaxed) + slice.len();
            on_progress(prev, total_funcs);
            out
        };

    let compiled_chunks: Vec<Ppc32ChunkOut> = if cfg!(not(target_os = "horizon"))
        && options.threads.is_none()
        && ir_funcs.len() < CHUNK_SIZE * 2
    {
        let mut sc = Ppc32Scratch::new();
        ir_funcs
            .chunks_mut(CHUNK_SIZE)
            .enumerate()
            .map(|item| compile_slice(&mut sc, item))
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
                .chunks_mut(CHUNK_SIZE)
                .enumerate()
                .map(|item| compile_slice(&mut sc, item))
                .collect()
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .stack_size(2 * 1024 * 1024)
                .thread_name(|i| format!("ir-ppc-a64-{i}"))
                .build();
            match pool {
                Ok(pool) => pool.install(|| {
                    ir_funcs
                        .par_chunks_mut(CHUNK_SIZE)
                        .enumerate()
                        .map_init(Ppc32Scratch::new, compile_slice)
                        .collect()
                }),
                Err(_) => {
                    let mut sc = Ppc32Scratch::new();
                    ir_funcs
                        .chunks_mut(CHUNK_SIZE)
                        .enumerate()
                        .map(|item| compile_slice(&mut sc, item))
                        .collect()
                }
            }
        }
    };

    let total_words: usize = compiled_chunks.iter().map(|c| c.words.len()).sum();
    let total_entries: usize = compiled_chunks.iter().map(|c| c.entries.len()).sum();
    let total_relocs: usize = compiled_chunks.iter().map(|c| c.relocs.len()).sum();
    let mut final_buf = CodeBuf::with_capacity(4096 + total_words + override_keys.len() * 32);
    let stubs = emit_runtime_stubs_for(&mut final_buf, abi, options.memory_mode);

    let mut prologue_words: FxU32Map<usize> = FxU32Map::with_capacity(total_funcs);
    let mut body_words: FxU32Map<usize> = FxU32Map::with_capacity(total_funcs);
    let mut raw_entries: Vec<(u32, u8, u32, u32)> =
        Vec::with_capacity(total_entries + override_keys.len());
    let mut all_relocs: Vec<(usize, RelocKind)> =
        Vec::with_capacity(total_relocs + override_keys.len() * 2);
    let mut all_faults: Vec<(u32, u32)> = Vec::new();

    for chunk in compiled_chunks {
        let chunk_base_word = final_buf.pos();
        let chunk_base_byte = (chunk_base_word * 4) as u32;
        final_buf.words.extend_from_slice(&chunk.words);
        for (at_local, kind) in chunk.relocs {
            all_relocs.push((chunk_base_word + at_local, kind));
        }
        for (f_off, c_off) in chunk.fault_entries {
            all_faults.push((chunk_base_byte + f_off, chunk_base_byte + c_off));
        }
        for (k, prio, byte_off_local, owner) in chunk.entries {
            raw_entries.push((k, prio, chunk_base_byte + byte_off_local, owner));
        }
        for (f_key, base_local, raw_body_local) in chunk.funcs {
            let base_word = chunk_base_word + base_local;
            let raw_body_word = chunk_base_word + raw_body_local;
            if let Some(ovr_idx) = override_map.get(f_key) {
                let (ovr_prologue, ovr_body, ovr_relocs) = emit_override_wrapper_for(
                    &mut final_buf,
                    ovr_idx,
                    (raw_body_word * 4) as u32,
                    f_key,
                    abi,
                );
                prologue_words.insert(f_key, ovr_prologue);
                body_words.insert(f_key, ovr_body);
                raw_entries.push((f_key, 2, (ovr_body * 4) as u32, NO_ORIGIN));
                for rel in ovr_relocs {
                    all_relocs.push((rel.local_word as usize, rel.kind));
                }
            } else {
                prologue_words.insert(f_key, base_word);
                body_words.insert(f_key, raw_body_word);
            }
        }
    }

    for (at_word, kind) in all_relocs {
        let (target_word, is_call) = match kind {
            RelocKind::StubBl(s) => (stubs.word_of(s), true),
            RelocKind::StubB(s) => (stubs.word_of(s), false),
            RelocKind::DirectCall(t_key) => (
                prologue_words.get(t_key).unwrap_or(stubs.indirect_call),
                true,
            ),
            RelocKind::DirectTailJump(t_key) => (
                body_words.get(t_key).unwrap_or(stubs.indirect_jump),
                false,
            ),
        };
        patch_a64_branch(&mut final_buf, at_word, target_word, is_call);
    }

    raw_entries.sort_unstable_by_key(|&(k, prio, _, owner)| (k, prio, owner));
    let mut entries = Vec::with_capacity(raw_entries.len());
    let mut owners = Vec::with_capacity(raw_entries.len());
    for (k, _prio, byte_off, owner) in raw_entries {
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
        host_arch: HostArch::AArch64,
        program_id,
        text_hash,
        flags: options.cache_flags_for(GuestArch::Ppc32),
        fastmem_mask: match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable | MemoryMode::FaultFastmem => None,
        },
        enter_offset: (stubs.enter * 4) as u32,
        code: final_buf.into_bytes(),
        entries,
        origins,
        override_keys,
        fault_entries: all_faults,
    }
}

/// Compiles a single already-lifted PPC32 [`IrFunction`] into an unpatched, relocatable
/// [`UnpatchedA64Fn`] for Quench's lazy on-demand JIT slab runtime.
pub(crate) fn compile_ppc32_single_ir_unpatched_with_scratch(
    ir: &mut IrFunction,
    options: CompileOptions,
    scratch: &mut LazyIrScratch,
) -> UnpatchedA64Fn {
    let self_key = ir.entry_guest_pc & !3;
    let known_targets = AddrBitSet::single(self_key);
    let empty_set = AddrBitSet::empty();
    let ts = &mut scratch.0;
    optimize_function(ir, options, &mut ts.opt);
    emit_ir_function(
        ir,
        options,
        &known_targets,
        &empty_set,
        &empty_set,
        false,
        true,
        None,
        ContextOffsets::PPC32,
        &mut ts.emit,
    );
    let mut out_labels = Vec::with_capacity(ir.guest_to_block.len());
    let entry_local = ts.emit.body_entry_word * 4;
    for &(guest_addr, block_id) in &ir.guest_to_block {
        if let Some(&b_word) = ts.emit.block_entry_words.get(block_id as usize) {
            let l_key = guest_addr & !3;
            let w = if l_key == self_key {
                ts.emit.body_entry_word
            } else if ts.emit.extra_frame > 0 {
                ts.emit
                    .external_label_words
                    .get(block_id as usize)
                    .copied()
                    .unwrap_or(b_word)
            } else {
                b_word
            };
            out_labels.push((l_key, w * 4));
        }
    }
    out_labels.sort_unstable_by_key(|&(k, _)| k);
    out_labels.dedup_by_key(|e| e.0);
    if out_labels.binary_search_by_key(&self_key, |&(k, _)| k).is_err() {
        let pos = out_labels.partition_point(|&(k, _)| k < self_key);
        out_labels.insert(pos, (self_key, entry_local));
    }
    let mut code = Vec::with_capacity(ts.emit.buf.words.len() * 4);
    for &w in &ts.emit.buf.words {
        code.extend_from_slice(&w.to_le_bytes());
    }
    let mut fault_entries = ts.emit.fault_entries.clone();
    fault_entries.sort_unstable_by_key(|&(f, _)| f);
    UnpatchedA64Fn {
        code,
        align: 4,
        entry_key: self_key,
        entry_local,
        labels: out_labels,
        spans: Vec::new(),
        fault_entries,
        relocs: ts.emit.relocs.clone(),
    }
}

// ---------------------------------------------------------------------------
// Compilation metadata & reusable per-thread scratch
// ---------------------------------------------------------------------------

struct DedupIrFunc {
    entry: u32,
    func: Function,
}

struct CompiledFuncMeta {
    entry: u32,
    mode: Mode,
    word_start: u32,
    label_start: u32,
    label_len: u32,
    reloc_start: u32,
    reloc_len: u32,
    fault_start: u32,
    fault_len: u32,
    spans: Vec<(u32, u32)>,
}

struct ChunkOut {
    words: Vec<u32>,
    label_words: Vec<(u32, u32)>,
    relocs: Vec<Reloc>,
    fault_entries: Vec<(u32, u32)>,
    funcs: Vec<CompiledFuncMeta>,
}

impl ChunkOut {
    fn with_capacity(func_count: usize) -> Self {
        Self {
            words: Vec::with_capacity(func_count * 64),
            label_words: Vec::with_capacity(func_count * 4),
            relocs: Vec::with_capacity(func_count * 4),
            fault_entries: Vec::new(),
            funcs: Vec::with_capacity(func_count),
        }
    }
}

struct ThreadScratch {
    lift: lift::LiftScratch,
    arena: IrArena,
    opt: IrOptScratch,
    regalloc: RegAllocScratch,
    emit: FnScratch,
}

impl ThreadScratch {
    fn new() -> Self {
        Self {
            lift: lift::LiftScratch::new(),
            arena: IrArena::new(),
            opt: IrOptScratch::new(),
            regalloc: RegAllocScratch::new(),
            emit: FnScratch::new(),
        }
    }
}

fn push_coalesced_span(spans: &mut Vec<(u32, u32)>, start: u32, end: u32) {
    if start >= end {
        return;
    }
    match spans.last_mut() {
        Some(last) if last.1 == start => last.1 = end,
        _ => spans.push((start, end)),
    }
}

fn compute_function_spans(text: &Segment, func: &Function, fold_literals: bool) -> Vec<(u32, u32)> {
    let mut spans = Vec::with_capacity(4);
    let mut folded = Vec::new();
    let thumb = func.mode == Mode::Thumb;
    for &addr in &func.instructions {
        let sz = if thumb {
            let op = text.read16(addr).unwrap_or(0);
            let second = addr.checked_add(2).and_then(|n| text.read16(n));
            if fold_literals && (op & 0xF800) == 0x4800 {
                let lit = (addr.wrapping_add(4) & !3).wrapping_add(((op & 0xFF) as u32) * 4);
                if lit >= text.base && lit.checked_add(4).is_some_and(|e| e <= text.end()) {
                    folded.push((lit, lit.saturating_add(4)));
                }
            }
            decode_thumb(op, second, addr).1
        } else {
            if fold_literals {
                if let Some(op) = text.read32(addr) {
                    if (op >> 28) != 0xF && ((op >> 16) & 0xF) == 15 {
                        if ((op >> 25) & 7) == 0b010
                            && (op & (1 << 24)) != 0
                            && (op & (1 << 21)) == 0
                            && (op & (1 << 20)) != 0
                        {
                            let imm = op & 0xFFF;
                            let lit = if (op & (1 << 23)) != 0 {
                                addr.wrapping_add(8).wrapping_add(imm)
                            } else {
                                addr.wrapping_add(8).wrapping_sub(imm)
                            };
                            if lit >= text.base
                                && lit.checked_add(4).is_some_and(|e| e <= text.end())
                            {
                                folded.push((lit, lit.saturating_add(4)));
                            }
                        } else if ((op >> 25) & 7) == 0b110
                            && matches!((op >> 8) & 0xF, 10 | 11)
                            && (op & (1 << 24)) != 0
                            && (op & (1 << 21)) == 0
                            && (op & (1 << 20)) != 0
                        {
                            let bytes = if ((op >> 8) & 0xF) == 11 { 8u32 } else { 4u32 };
                            let imm = (op & 0xFF) * 4;
                            let lit = if (op & (1 << 23)) != 0 {
                                addr.wrapping_add(8).wrapping_add(imm)
                            } else {
                                addr.wrapping_add(8).wrapping_sub(imm)
                            };
                            if lit >= text.base
                                && lit.checked_add(bytes).is_some_and(|e| e <= text.end())
                            {
                                folded.push((lit, lit.saturating_add(bytes)));
                            }
                        }
                    }
                }
            }
            4
        };
        push_coalesced_span(&mut spans, addr, addr.saturating_add(sz));
    }
    spans.extend_from_slice(&folded);
    spans
}

/// Returns `true` iff `df` is a pure leaf function: contains no calls, no indirect/tail exits
/// outside `df.func.labels`, no `SVC`, no `Interpret` fallbacks (including `CLREX` and
/// `LDREX*`/`STREX*` which `lift.rs` interprets), and no fallthrough exiting `instructions`.
fn is_pure_leaf_function(text: &Segment, df: &DedupIrFunc) -> bool {
    let func = &df.func;
    let insns = &func.instructions;
    let has_label = |target: u32| func.labels.contains(&target);
    for (i, &addr) in insns.iter().enumerate() {
        let (may_fallthrough, size) = match func.mode {
            Mode::Thumb => {
                let Some(op16) = text.read16(addr) else {
                    return false;
                };
                let op = op16 as u32;
                let second = addr.checked_add(2).and_then(|n| text.read16(n));
                let sz = decode_thumb(op16, second, addr).1;
                let ft = match op >> 13 {
                    0b000 | 0b001 | 0b011 | 0b100 => true,
                    0b010 if (op & (1 << 12)) != 0 || (op & (1 << 11)) != 0 => true,
                    0b010 if (op & (1 << 10)) != 0 => {
                        let rd = (op & 7) | ((op >> 4) & 8);
                        let rs = (op >> 3) & 0xF;
                        match (op >> 8) & 3 {
                            0 if rd == 15 => return false,
                            0 | 1 => true,
                            2 if rd == 15 && rs == 14 => false,
                            2 if rd == 15 => return false,
                            2 => true,
                            _ if (op & (1 << 7)) != 0 => return false,
                            _ if rs == 14 => false,
                            _ => return false,
                        }
                    }
                    0b010 => true,
                    0b101 if (op & (1 << 12)) == 0 => true,
                    0b101 => match (op >> 8) & 0xF {
                        0b0000 | 0b0010 | 0b0110 | 0b1111 => true,
                        0b1010 if ((op >> 6) & 3) != 2 => true,
                        0b0100 | 0b0101 => {
                            if (op & 0x1FF) == 0 {
                                return false;
                            }
                            true
                        }
                        0b1100 | 0b1101 => {
                            let list = op & 0xFF;
                            let extra = (op & (1 << 8)) != 0;
                            if list == 0 && !extra {
                                return false;
                            }
                            !extra
                        }
                        _ => return false,
                    },
                    0b110 if (op & (1 << 12)) != 0 => match (op >> 8) & 0xF {
                        0xE | 0xF => return false,
                        _ => {
                            let s8 = (((op & 0xFF) << 24) as i32 >> 24) as u32;
                            let target = addr.wrapping_add(4).wrapping_add(s8 << 1);
                            if !has_label(target) {
                                return false;
                            }
                            true
                        }
                    },
                    0b110 => true,
                    _ => match op >> 11 {
                        0b11100 => {
                            let s11 = (((op & 0x7FF) << 21) as i32 >> 21) as u32;
                            let target = addr.wrapping_add(4).wrapping_add(s11 << 1);
                            if !has_label(target) {
                                return false;
                            }
                            false
                        }
                        _ => return false,
                    },
                };
                (ft, sz)
            }
            Mode::Arm => {
                let Some(op) = text.read32(addr) else {
                    return false;
                };
                let cond = op >> 28;
                if cond == 0xF {
                    // `lift.rs` interprets CLREX (`0xF570_0010`); only PLD/barriers are nops.
                    if (op & 0xFFF0_00F0) == 0xF570_0010 {
                        return false;
                    }
                    if matches!((op >> 25) & 7, 0b010 | 0b011) {
                        (true, 4)
                    } else {
                        return false;
                    }
                } else {
                    let body_ft = match (op >> 25) & 7 {
                        0b000 => {
                            if (op & 0x90) == 0x90 {
                                if ((op >> 5) & 3) != 0 {
                                    let rn = (op >> 16) & 0xF;
                                    let rd = (op >> 12) & 0xF;
                                    let pre = (op & (1 << 24)) != 0;
                                    let load = (op & (1 << 20)) != 0;
                                    let writeback = !pre || (op & (1 << 21)) != 0;
                                    let kind = (op >> 5) & 3;
                                    let pair = kind >= 2 && !load;
                                    if (writeback && rn == 15)
                                        || (load && rd == 15)
                                        || (pair && ((rd & 1) != 0 || rd == 14))
                                    {
                                        return false;
                                    }
                                    true
                                } else if (op & (1 << 24)) != 0 {
                                    // `lift.rs` interprets LDREX*/STREX* (bit 23 set).
                                    if (op & (1 << 23)) != 0 || ((op >> 12) & 0xF) == 15 {
                                        return false;
                                    }
                                    true
                                } else {
                                    match (op >> 21) & 7 {
                                        0b000 | 0b001 => {
                                            if ((op >> 16) & 0xF) == 15 {
                                                return false;
                                            }
                                            true
                                        }
                                        0b010 | 0b100..=0b111 => {
                                            if ((op >> 16) & 0xF) == 15 || ((op >> 12) & 0xF) == 15 {
                                                return false;
                                            }
                                            true
                                        }
                                        _ => return false,
                                    }
                                }
                            } else if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
                                let rd = (op >> 12) & 0xF;
                                match (op >> 4) & 0xF {
                                    0b0000 => {
                                        if (op & (1 << 22)) != 0 {
                                            return false;
                                        }
                                        if (op & (1 << 21)) == 0 {
                                            if rd == 15 {
                                                return false;
                                            }
                                        } else if (((op >> 16) & 0xF) & 0b0011) != 0 {
                                            return false;
                                        }
                                        true
                                    }
                                    0b0001 if ((op >> 21) & 3) == 0b11 => {
                                        if rd == 15 {
                                            return false;
                                        }
                                        true
                                    }
                                    0b0001 => {
                                        if (op & 0xF) != 14 {
                                            return false;
                                        }
                                        false
                                    }
                                    0b0011 => return false,
                                    0b0101 => {
                                        if rd == 15 {
                                            return false;
                                        }
                                        true
                                    }
                                    kind if (kind & 0b1001) == 0b1000 => {
                                        let rd_h = (op >> 16) & 0xF;
                                        let rn_h = (op >> 12) & 0xF;
                                        let hkind = (op >> 21) & 3;
                                        if rd_h == 15 || (hkind == 0b10 && rn_h == 15) {
                                            return false;
                                        }
                                        true
                                    }
                                    _ => return false,
                                }
                            } else {
                                let opcode = (op >> 21) & 0xF;
                                let set_flags = (op & (1 << 20)) != 0;
                                let rd = (op >> 12) & 0xF;
                                let compare = (8..=11).contains(&opcode);
                                if rd == 15 && !compare {
                                    if !set_flags && opcode == 13 && (op & 0x0200_0FFF) == 14 {
                                        false
                                    } else {
                                        return false;
                                    }
                                } else {
                                    true
                                }
                            }
                        }
                        0b001 if (op >> 23) & 3 == 0b10 && (op & (1 << 20)) == 0 => {
                            if (op & (1 << 21)) != 0 && ((op >> 16) & 0xF) == 0 {
                                true
                            } else if (op & (1 << 22)) != 0
                                || ((op & (1 << 21)) == 0 && ((op >> 12) & 0xF) == 15)
                                || ((op & (1 << 21)) != 0 && (((op >> 16) & 0xF) & 0b0011) != 0)
                            {
                                return false;
                            } else {
                                true
                            }
                        }
                        0b001 => {
                            let opcode = (op >> 21) & 0xF;
                            let rd = (op >> 12) & 0xF;
                            let compare = (8..=11).contains(&opcode);
                            if rd == 15 && !compare {
                                return false;
                            }
                            true
                        }
                        0b010 | 0b011 if (op >> 25) & 7 == 0b010 || (op & 0x10) == 0 => {
                            let rn = (op >> 16) & 0xF;
                            let rd = (op >> 12) & 0xF;
                            let pre = (op & (1 << 24)) != 0;
                            let up = (op & (1 << 23)) != 0;
                            let writeback = !pre || (op & (1 << 21)) != 0;
                            let load = (op & (1 << 20)) != 0;
                            if writeback && rn == 15 {
                                return false;
                            }
                            if load && rd == 15 {
                                let pop = rn == 13
                                    && !pre
                                    && up
                                    && (op & (1 << 25)) == 0
                                    && (op & 0xFFF) == 4;
                                if !pop {
                                    return false;
                                }
                                false
                            } else {
                                true
                            }
                        }
                        0b011 => {
                            let op1 = (op >> 20) & 0x1F;
                            let op2 = (op >> 5) & 7;
                            match op1 >> 3 {
                                0b00 => {
                                    let rd = (op >> 12) & 0xF;
                                    if rd == 15 || (op1 & 3) == 0 || matches!(op2, 5 | 6) {
                                        return false;
                                    }
                                    true
                                }
                                0b01 => {
                                    let rd = (op >> 12) & 0xF;
                                    if rd == 15 {
                                        return false;
                                    }
                                    match (op1 & 7, op2) {
                                        (0b000, 0 | 2 | 4 | 6) if op1 == 0b01000 => true,
                                        (0b000 | 0b010 | 0b011 | 0b100 | 0b110 | 0b111, 0b011) => {
                                            true
                                        }
                                        (0b000, 0b101) if op1 == 0b01000 => true,
                                        (0b011, 0b001 | 0b101) if op1 == 0b01011 => true,
                                        (0b111, 0b001 | 0b101) if op1 == 0b01111 => true,
                                        (0b010 | 0b110, 0b001) => true,
                                        (_, o)
                                            if (o & 1) == 0
                                                && matches!((op1 >> 2) & 0b111, 0b010 | 0b011) =>
                                        {
                                            true
                                        }
                                        _ => return false,
                                    }
                                }
                                0b10 => {
                                    let rd = (op >> 16) & 0xF;
                                    let ra = (op >> 12) & 0xF;
                                    if rd == 15 || (op1 == 0b10100 && ra == 15) {
                                        return false;
                                    }
                                    if !matches!(op1, 0b10000 | 0b10100 | 0b10101) {
                                        return false;
                                    }
                                    true
                                }
                                _ if op1 == 0b11000 && op2 == 0 => {
                                    if ((op >> 16) & 0xF) == 15 {
                                        return false;
                                    }
                                    true
                                }
                                _ => return false,
                            }
                        }
                        0b100 => {
                            let rn = (op >> 16) & 0xF;
                            let load = (op & (1 << 20)) != 0;
                            let list = op & 0xFFFF;
                            if (op & (1 << 22)) != 0 || list == 0 || rn == 15 {
                                return false;
                            }
                            if load && (list & (1 << 15)) != 0 {
                                if rn != 13 {
                                    return false;
                                }
                                false
                            } else {
                                true
                            }
                        }
                        0b101 => {
                            if (op & (1 << 24)) != 0 {
                                return false;
                            }
                            let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
                            let target = addr.wrapping_add(8).wrapping_add(s24 << 2);
                            if !has_label(target) {
                                return false;
                            }
                            false
                        }
                        0b110 => {
                            let coproc = (op >> 8) & 0xF;
                            if coproc != 10 && coproc != 11 {
                                return false;
                            }
                            let double = coproc == 11;
                            if ((op >> 21) & 0x7F) == 0b110_0010 {
                                let rt = (op >> 12) & 0xF;
                                let rt2 = (op >> 16) & 0xF;
                                if rt == 15 || rt2 == 15 {
                                    return false;
                                }
                            } else {
                                let pre = (op & (1 << 24)) != 0;
                                let writeback = (op & (1 << 21)) != 0;
                                let imm8 = op & 0xFF;
                                if writeback && ((op >> 16) & 0xF) == 15 {
                                    return false;
                                }
                                if (!pre || writeback) && (imm8 == 0 || (double && imm8 <= 1)) {
                                    return false;
                                }
                            }
                            true
                        }
                        0b111 if (op & (1 << 24)) != 0 => return false,
                        0b111 if (op & 0x10) != 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
                            let coproc = (op >> 8) & 0xF;
                            let rt = (op >> 12) & 0xF;
                            match (coproc, (op >> 21) & 7) {
                                (10 | 11, 7) if ((op >> 16) & 0xF) == 1 => true,
                                (10 | 11, 0) | (11, 1) if rt != 15 => true,
                                _ => return false,
                            }
                        }
                        0b111 if (op & 0x10) != 0 => {
                            let rd = (op >> 12) & 0xF;
                            let data_cache = (op & 0x0FFF_0F10) == 0x0E07_0F10
                                && !matches!(op & 0xF, 5 | 7 | 13);
                            if ((op & 0x0FFF_0FFF) == 0x0E1D_0F70 && rd != 15) || data_cache {
                                true
                            } else {
                                return false;
                            }
                        }
                        _ => {
                            let coproc = (op >> 8) & 0xF;
                            let negate = (op & (1 << 6)) != 0;
                            let opc = (op >> 20) & 0b1011;
                            if (coproc == 10 || coproc == 11)
                                && matches!((opc, negate), (0b0000..=0b0011, _) | (0b1000, false))
                            {
                                true
                            } else if (coproc == 10 || coproc == 11)
                                && (opc, negate) == (0b1011, true)
                            {
                                let top = (op & (1 << 7)) != 0;
                                match ((op >> 16) & 0xF, top) {
                                    (
                                        0b0000 | 0b0001 | 0b0100 | 0b0101 | 0b1000 | 0b1100
                                        | 0b1101,
                                        _,
                                    )
                                    | (0b0111, true) => true,
                                    _ => return false,
                                }
                            } else {
                                return false;
                            }
                        }
                    };
                    (cond < 0xE || body_ft, 4)
                }
            }
        };

        if may_fallthrough {
            let next = addr.wrapping_add(size);
            if insns.get(i + 1) != Some(&next) {
                return false;
            }
        }
    }
    true
}

/// Strict subset of [`is_pure_leaf_function`] that never writes `r14` (`lr`) and exits only
/// via `BX lr` / `MOV pc, lr`, allowing callers to elide the post-call return-PC verification.
fn is_pure_return_target(text: &Segment, df: &DedupIrFunc) -> bool {
    let func = &df.func;
    let insns = &func.instructions;
    let has_label = |target: u32| func.labels.contains(&target);
    for (i, &addr) in insns.iter().enumerate() {
        let (may_fallthrough, size) = match func.mode {
            Mode::Thumb => {
                let Some(op16) = text.read16(addr) else {
                    return false;
                };
                let op = op16 as u32;
                let second = addr.checked_add(2).and_then(|n| text.read16(n));
                let sz = decode_thumb(op16, second, addr).1;
                let ft = match op >> 13 {
                    0b000 | 0b001 | 0b011 | 0b100 => true,
                    0b010 if (op & (1 << 12)) != 0 || (op & (1 << 11)) != 0 => true,
                    0b010 if (op & (1 << 10)) != 0 => {
                        let rd = (op & 7) | ((op >> 4) & 8);
                        let rs = (op >> 3) & 0xF;
                        match (op >> 8) & 3 {
                            0 if rd >= 14 => return false,
                            0 | 1 => true,
                            2 if rd == 15 && rs == 14 => false,
                            2 if rd >= 14 => return false,
                            2 => true,
                            _ if (op & (1 << 7)) != 0 => return false,
                            _ if rs == 14 => false,
                            _ => return false,
                        }
                    }
                    0b010 => true,
                    0b101 if (op & (1 << 12)) == 0 => true,
                    0b101 => match (op >> 8) & 0xF {
                        0b0000 | 0b0010 | 0b0110 | 0b1111 => true,
                        0b1010 if ((op >> 6) & 3) != 2 => true,
                        0b0100 | 0b0101 => {
                            if (op & 0x1FF) == 0 {
                                return false;
                            }
                            true
                        }
                        0b1100 | 0b1101 => {
                            let list = op & 0xFF;
                            let extra = (op & (1 << 8)) != 0;
                            if extra || list == 0 {
                                return false;
                            }
                            true
                        }
                        _ => return false,
                    },
                    0b110 if (op & (1 << 12)) != 0 => match (op >> 8) & 0xF {
                        0xE | 0xF => return false,
                        _ => {
                            let s8 = (((op & 0xFF) << 24) as i32 >> 24) as u32;
                            let target = addr.wrapping_add(4).wrapping_add(s8 << 1);
                            if !has_label(target) {
                                return false;
                            }
                            true
                        }
                    },
                    0b110 => true,
                    _ => match op >> 11 {
                        0b11100 => {
                            let s11 = (((op & 0x7FF) << 21) as i32 >> 21) as u32;
                            let target = addr.wrapping_add(4).wrapping_add(s11 << 1);
                            if !has_label(target) {
                                return false;
                            }
                            false
                        }
                        _ => return false,
                    },
                };
                (ft, sz)
            }
            Mode::Arm => {
                let Some(op) = text.read32(addr) else {
                    return false;
                };
                let cond = op >> 28;
                if cond == 0xF {
                    if (op & 0xFFF0_00F0) == 0xF570_0010 {
                        return false;
                    }
                    if matches!((op >> 25) & 7, 0b010 | 0b011) {
                        (true, 4)
                    } else {
                        return false;
                    }
                } else {
                    let body_ft = match (op >> 25) & 7 {
                        0b000 => {
                            if (op & 0x90) == 0x90 {
                                if ((op >> 5) & 3) != 0 {
                                    let rn = (op >> 16) & 0xF;
                                    let rd = (op >> 12) & 0xF;
                                    let pre = (op & (1 << 24)) != 0;
                                    let load = (op & (1 << 20)) != 0;
                                    let writeback = !pre || (op & (1 << 21)) != 0;
                                    let kind = (op >> 5) & 3;
                                    let pair = kind >= 2 && !load;
                                    if (writeback && rn >= 14)
                                        || (load && rd >= 14)
                                        || (pair && ((rd & 1) != 0 || rd == 14))
                                    {
                                        return false;
                                    }
                                    true
                                } else if (op & (1 << 24)) != 0 {
                                    if (op & (1 << 23)) != 0 || ((op >> 12) & 0xF) >= 14 {
                                        return false;
                                    }
                                    true
                                } else {
                                    match (op >> 21) & 7 {
                                        0b000 | 0b001 => {
                                            if ((op >> 16) & 0xF) >= 14 {
                                                return false;
                                            }
                                            true
                                        }
                                        0b010 | 0b100..=0b111 => {
                                            if ((op >> 16) & 0xF) >= 14 || ((op >> 12) & 0xF) >= 14 {
                                                return false;
                                            }
                                            true
                                        }
                                        _ => return false,
                                    }
                                }
                            } else if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
                                let rd = (op >> 12) & 0xF;
                                match (op >> 4) & 0xF {
                                    0b0000 => {
                                        if (op & (1 << 22)) != 0 {
                                            return false;
                                        }
                                        if (op & (1 << 21)) == 0 {
                                            if rd >= 14 {
                                                return false;
                                            }
                                        } else if (((op >> 16) & 0xF) & 0b0011) != 0 {
                                            return false;
                                        }
                                        true
                                    }
                                    0b0001 if ((op >> 21) & 3) == 0b11 => {
                                        if rd >= 14 {
                                            return false;
                                        }
                                        true
                                    }
                                    0b0001 => {
                                        if (op & 0xF) != 14 {
                                            return false;
                                        }
                                        false
                                    }
                                    0b0011 => return false,
                                    0b0101 => {
                                        if rd >= 14 {
                                            return false;
                                        }
                                        true
                                    }
                                    kind if (kind & 0b1001) == 0b1000 => {
                                        let rd_h = (op >> 16) & 0xF;
                                        let rn_h = (op >> 12) & 0xF;
                                        let hkind = (op >> 21) & 3;
                                        if rd_h >= 14 || (hkind == 0b10 && rn_h >= 14) {
                                            return false;
                                        }
                                        true
                                    }
                                    _ => return false,
                                }
                            } else {
                                let opcode = (op >> 21) & 0xF;
                                let set_flags = (op & (1 << 20)) != 0;
                                let rd = (op >> 12) & 0xF;
                                let compare = (8..=11).contains(&opcode);
                                if !compare && rd == 14 {
                                    return false;
                                }
                                if rd == 15 && !compare {
                                    if !set_flags && opcode == 13 && (op & 0x0200_0FFF) == 14 {
                                        false
                                    } else {
                                        return false;
                                    }
                                } else {
                                    true
                                }
                            }
                        }
                        0b001 if (op >> 23) & 3 == 0b10 && (op & (1 << 20)) == 0 => {
                            if (op & (1 << 21)) != 0 && ((op >> 16) & 0xF) == 0 {
                                true
                            } else if (op & (1 << 22)) != 0
                                || ((op & (1 << 21)) == 0 && ((op >> 12) & 0xF) >= 14)
                                || ((op & (1 << 21)) != 0 && (((op >> 16) & 0xF) & 0b0011) != 0)
                            {
                                return false;
                            } else {
                                true
                            }
                        }
                        0b001 => {
                            let opcode = (op >> 21) & 0xF;
                            let rd = (op >> 12) & 0xF;
                            let compare = (8..=11).contains(&opcode);
                            if rd >= 14 && !compare {
                                return false;
                            }
                            true
                        }
                        0b010 | 0b011 if (op >> 25) & 7 == 0b010 || (op & 0x10) == 0 => {
                            let rn = (op >> 16) & 0xF;
                            let rd = (op >> 12) & 0xF;
                            let pre = (op & (1 << 24)) != 0;
                            let writeback = !pre || (op & (1 << 21)) != 0;
                            let load = (op & (1 << 20)) != 0;
                            if (writeback && rn >= 14) || (load && rd >= 14) {
                                return false;
                            }
                            true
                        }
                        0b011 => {
                            let op1 = (op >> 20) & 0x1F;
                            let op2 = (op >> 5) & 7;
                            match op1 >> 3 {
                                0b00 => {
                                    let rd = (op >> 12) & 0xF;
                                    if rd >= 14 || (op1 & 3) == 0 || matches!(op2, 5 | 6) {
                                        return false;
                                    }
                                    true
                                }
                                0b01 => {
                                    let rd = (op >> 12) & 0xF;
                                    if rd >= 14 {
                                        return false;
                                    }
                                    match (op1 & 7, op2) {
                                        (0b000, 0 | 2 | 4 | 6) if op1 == 0b01000 => true,
                                        (0b000 | 0b010 | 0b011 | 0b100 | 0b110 | 0b111, 0b011) => {
                                            true
                                        }
                                        (0b000, 0b101) if op1 == 0b01000 => true,
                                        (0b011, 0b001 | 0b101) if op1 == 0b01011 => true,
                                        (0b111, 0b001 | 0b101) if op1 == 0b01111 => true,
                                        (0b010 | 0b110, 0b001) => true,
                                        (_, o)
                                            if (o & 1) == 0
                                                && matches!((op1 >> 2) & 0b111, 0b010 | 0b011) =>
                                        {
                                            true
                                        }
                                        _ => return false,
                                    }
                                }
                                0b10 => {
                                    let rd = (op >> 16) & 0xF;
                                    let ra = (op >> 12) & 0xF;
                                    if rd >= 14 || (op1 == 0b10100 && ra >= 14) {
                                        return false;
                                    }
                                    if !matches!(op1, 0b10000 | 0b10100 | 0b10101) {
                                        return false;
                                    }
                                    true
                                }
                                _ if op1 == 0b11000 && op2 == 0 => {
                                    if ((op >> 16) & 0xF) >= 14 {
                                        return false;
                                    }
                                    true
                                }
                                _ => return false,
                            }
                        }
                        0b100 => {
                            let rn = (op >> 16) & 0xF;
                            let writeback = (op & (1 << 21)) != 0;
                            let load = (op & (1 << 20)) != 0;
                            let list = op & 0xFFFF;
                            if (op & (1 << 22)) != 0
                                || list == 0
                                || rn == 15
                                || (writeback && rn == 14)
                                || (load && (list & ((1 << 14) | (1 << 15))) != 0)
                            {
                                return false;
                            }
                            true
                        }
                        0b101 => {
                            if (op & (1 << 24)) != 0 {
                                return false;
                            }
                            let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
                            let target = addr.wrapping_add(8).wrapping_add(s24 << 2);
                            if !has_label(target) {
                                return false;
                            }
                            false
                        }
                        0b110 => {
                            let coproc = (op >> 8) & 0xF;
                            if coproc != 10 && coproc != 11 {
                                return false;
                            }
                            let double = coproc == 11;
                            if ((op >> 21) & 0x7F) == 0b110_0010 {
                                let load = (op & (1 << 20)) != 0;
                                let rt = (op >> 12) & 0xF;
                                let rt2 = (op >> 16) & 0xF;
                                if rt == 15 || rt2 == 15 || (load && (rt == 14 || rt2 == 14)) {
                                    return false;
                                }
                            } else {
                                let pre = (op & (1 << 24)) != 0;
                                let writeback = (op & (1 << 21)) != 0;
                                let imm8 = op & 0xFF;
                                if writeback && ((op >> 16) & 0xF) >= 14 {
                                    return false;
                                }
                                if (!pre || writeback) && (imm8 == 0 || (double && imm8 <= 1)) {
                                    return false;
                                }
                            }
                            true
                        }
                        0b111 if (op & (1 << 24)) != 0 => return false,
                        0b111 if (op & 0x10) != 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
                            let coproc = (op >> 8) & 0xF;
                            let load = (op & (1 << 20)) != 0;
                            let rt = (op >> 12) & 0xF;
                            match (coproc, (op >> 21) & 7) {
                                (10 | 11, 7) if ((op >> 16) & 0xF) == 1 => {
                                    if load && rt == 14 {
                                        return false;
                                    }
                                    true
                                }
                                (10 | 11, 0) | (11, 1) if rt != 15 => {
                                    if load && rt == 14 {
                                        return false;
                                    }
                                    true
                                }
                                _ => return false,
                            }
                        }
                        0b111 if (op & 0x10) != 0 => {
                            let rd = (op >> 12) & 0xF;
                            let data_cache = (op & 0x0FFF_0F10) == 0x0E07_0F10
                                && !matches!(op & 0xF, 5 | 7 | 13);
                            if ((op & 0x0FFF_0FFF) == 0x0E1D_0F70 && rd < 14) || data_cache {
                                true
                            } else {
                                return false;
                            }
                        }
                        _ => {
                            let coproc = (op >> 8) & 0xF;
                            let negate = (op & (1 << 6)) != 0;
                            let opc = (op >> 20) & 0b1011;
                            if (coproc == 10 || coproc == 11)
                                && matches!((opc, negate), (0b0000..=0b0011, _) | (0b1000, false))
                            {
                                true
                            } else if (coproc == 10 || coproc == 11)
                                && (opc, negate) == (0b1011, true)
                            {
                                let top = (op & (1 << 7)) != 0;
                                match ((op >> 16) & 0xF, top) {
                                    (
                                        0b0000 | 0b0001 | 0b0100 | 0b0101 | 0b1000 | 0b1100
                                        | 0b1101,
                                        _,
                                    )
                                    | (0b0111, true) => true,
                                    _ => return false,
                                }
                            } else {
                                return false;
                            }
                        }
                    };
                    (cond < 0xE || body_ft, 4)
                }
            }
        };

        if may_fallthrough {
            let next = addr.wrapping_add(size);
            if insns.get(i + 1) != Some(&next) {
                return false;
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
// VReg location assignment (zero-copy aliasing + coalescing + spill reuse)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VLoc {
    Unassigned,
    Const { val: u64, width: IrWidth },
    /// Pinned host GPR `w{h}` / `x{h}` (`0..15`).
    GuestGpr(u8),
    /// Guest VFP single `s{r}` (`0..32`).
    GuestFpS(u8),
    /// Guest VFP double `d{r}` (`0..16`, backed by `s{2r}`/`s{2r+1}`).
    GuestFpD(u8),
    /// Block-local temporary host GPR (`w25`, `w26`, or `w27`; ARM32 only when `!is_generic`).
    TempGpr(u8),
    /// Dedicated 8-byte stack spill slot at `[sp, #(slot * 8)]`.
    Spill(u32),
}

const TEMP_25: u8 = 1 << 0;
const TEMP_26: u8 = 1 << 1;
const TEMP_27: u8 = 1 << 2;
const TEMP_ALL: u8 = TEMP_25 | TEMP_26 | TEMP_27;

#[derive(Clone, Copy)]
struct FastmemBurst {
    start_idx: u32,
    end_idx: u32,
    base: VReg,
    min_disp: i32,
}

struct FnScratch {
    buf: CodeBuf,
    relocs: Vec<Reloc>,
    block_entry_words: Vec<u32>,
    external_label_words: Vec<u32>,
    body_entry_word: u32,
    extra_frame: u32,
    local_patches: Vec<LocalBlockPatch>,
    epilogue_patches: Vec<usize>,
    epilogue_cbnz_patches: Vec<(usize, bool)>,
    depth_overflow_patches: Vec<DepthPatch>,
    cold_stubs: Vec<ColdStub>,
    tbnz_stubs: Vec<ColdStub>,
    cbz_stubs: Vec<ColdStub>,
    fault_entries: Vec<(u32, u32)>,
    stale_check: Option<(usize, usize, u32, usize)>,
    // Pre-pass VReg analysis buffers:
    vloc: Vec<VLoc>,
    def_idx: Vec<u32>,
    def_block: Vec<u32>,
    last_use_idx: Vec<u32>,
    last_use_block: Vec<u32>,
    use_count: Vec<u32>,
    free_slots: Vec<u32>,
    live_release_head: Vec<u32>,
    live_release_next: Vec<u32>,
    fused_skip: Vec<bool>,
    fused_shift: Vec<Option<FusedShift>>,
    // Track per-block op end indices and worst-case cold words for `page_group` scanning:
    page_group_ends: Vec<u32>,
    page_group_ok: Vec<bool>,
    page_group_cold_est: Vec<usize>,
    op_page_group: Vec<u16>,
    op_in_burst: Vec<u16>,
    span_clobber_mask: Vec<u8>,
    dead_gpr_after: Vec<u16>,
    live_flags_after: Vec<FlagMask>,
    flag_live_in: Vec<FlagMask>,
    flag_live_out: Vec<FlagMask>,
    block_next_gpr_write: Vec<[u32; 16]>,
    gpr_intervals: [Vec<(u32, u32)>; 16],
    temp_intervals: [Vec<(u32, u32)>; 3],
    pending_temps: Vec<(u32, u32, VReg)>,
    fastmem_bursts: Vec<FastmemBurst>,
    fastmem_burst_at: Vec<u16>,
    // Guarded `ArmVfpVectorGuard` coalesced spans: `(skip_end_idx, vec_start, vec_len)`.
    vfp_guard_skip: Vec<Option<(usize, u32, u32)>>,
    cold_vfp_vecs: Vec<u32>,
}

impl FnScratch {
    fn new() -> Self {
        Self {
            buf: CodeBuf::with_capacity(256),
            relocs: Vec::new(),
            block_entry_words: Vec::new(),
            external_label_words: Vec::new(),
            body_entry_word: 0,
            extra_frame: 0,
            local_patches: Vec::new(),
            epilogue_patches: Vec::new(),
            epilogue_cbnz_patches: Vec::new(),
            depth_overflow_patches: Vec::new(),
            cold_stubs: Vec::new(),
            tbnz_stubs: Vec::new(),
            cbz_stubs: Vec::new(),
            fault_entries: Vec::new(),
            stale_check: None,
            vloc: Vec::new(),
            def_idx: Vec::new(),
            def_block: Vec::new(),
            last_use_idx: Vec::new(),
            last_use_block: Vec::new(),
            use_count: Vec::new(),
            free_slots: Vec::new(),
            live_release_head: Vec::new(),
            live_release_next: Vec::new(),
            fused_skip: Vec::new(),
            fused_shift: Vec::new(),
            page_group_ends: Vec::new(),
            page_group_ok: Vec::new(),
            page_group_cold_est: Vec::new(),
            op_page_group: Vec::new(),
            op_in_burst: Vec::new(),
            span_clobber_mask: Vec::new(),
            dead_gpr_after: Vec::new(),
            live_flags_after: Vec::new(),
            flag_live_in: Vec::new(),
            flag_live_out: Vec::new(),
            block_next_gpr_write: Vec::new(),
            gpr_intervals: std::array::from_fn(|_| Vec::new()),
            temp_intervals: std::array::from_fn(|_| Vec::new()),
            pending_temps: Vec::new(),
            fastmem_bursts: Vec::new(),
            fastmem_burst_at: Vec::new(),
            vfp_guard_skip: Vec::new(),
            cold_vfp_vecs: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.buf.words.clear();
        self.relocs.clear();
        self.block_entry_words.clear();
        self.external_label_words.clear();
        self.body_entry_word = 0;
        self.extra_frame = 0;
        self.local_patches.clear();
        self.epilogue_patches.clear();
        self.epilogue_cbnz_patches.clear();
        self.depth_overflow_patches.clear();
        self.cold_stubs.clear();
        self.tbnz_stubs.clear();
        self.cbz_stubs.clear();
        self.fault_entries.clear();
        self.stale_check = None;
        self.free_slots.clear();
        self.fastmem_bursts.clear();
        self.cold_vfp_vecs.clear();
    }
}

#[derive(Clone, Copy)]
struct FusedShift {
    kind: ShiftKind,
    src: VReg,
    amount: u8,
    on_rhs: bool,
}

#[derive(Clone, Copy)]
enum LocalPatchKind {
    Uncond,
    Cond(u8),
    Cbz { reg: u8, invert: bool, is64: bool },
}

impl LocalPatchKind {
    #[inline]
    fn is_conditional(self) -> Option<Self> {
        match self {
            Self::Uncond => None,
            other => Some(other),
        }
    }

    #[inline]
    fn encode(self, delta: i32) -> u32 {
        match self {
            Self::Uncond => a64::b_rel(delta),
            Self::Cond(c) => a64::b_cond(c, delta),
            Self::Cbz { reg, invert: false, is64: false } => a64::cbz32(reg, delta),
            Self::Cbz { reg, invert: true, is64: false } => a64::cbnz32(reg, delta),
            Self::Cbz { reg, invert: false, is64: true } => a64::cbz64(reg, delta),
            Self::Cbz { reg, invert: true, is64: true } => a64::cbnz64(reg, delta),
        }
    }
}

#[derive(Clone, Copy)]
struct LocalBlockPatch {
    at_word: usize,
    target_block: u32,
    kind: LocalPatchKind,
    trampolined: bool,
}

struct DepthPatch {
    site: usize,
    target: u32,
    trampolined: bool,
}

#[derive(Clone, Copy)]
enum ColdBranchKind {
    Cbz64(u8),
    Cbnz32(u8),
}

#[derive(Clone, Copy)]
enum ColdKind {
    Read { dst: VLoc, width: IrWidth, signed: bool, big_endian: bool },
    Write { src: VLoc, width: IrWidth, big_endian: bool },
    ReadFp { dst: VLoc, double: bool, big_endian: bool },
    WriteFp { src: VLoc, double: bool, big_endian: bool },
    PsqLoadQuant { w: bool, gqr_idx: u8 },
    PsqStoreQuant { w: bool, gqr_idx: u8 },
    PsqStoreFault { w: bool },
    PageGroupReplay { start_idx: u32, end_idx: u32, gid: u16, end_hw_valid: bool },
    VfpVector { packed: u32 },
    VfpVectorRun { start: u32, len: u32 },
    BudgetExit { guest_pc: u32, count: u32 },
}

#[derive(Clone, Copy)]
struct ColdStub {
    branch_patch: Option<(usize, ColdBranchKind)>,
    tbnz_patch: Option<(usize, u8, u8)>,
    fault_word: Option<usize>,
    preserve_temps: bool,
    resume_word: usize,
    addr_reg: Option<u8>,
    need_msr_nzcv: bool,
    entry_vmla: Option<(u8, Option<u8>)>,
    resume_vmla: Option<(u8, Option<u8>)>,
    kind: ColdKind,
}

#[inline]
fn is_pure_burst_alu(op: IrOp) -> bool {
    match op {
        IrOp::Alu { op: aop, width: IrWidth::W32, set_flags: FlagMask::NONE, .. }
        | IrOp::AluImm { op: aop, width: IrWidth::W32, set_flags: FlagMask::NONE, .. } => {
            !aop.is_compare() && !aop.reads_carry()
        }
        IrOp::ShiftImm { width: IrWidth::W32, set_flags: FlagMask::NONE, .. } => true,
        _ => false,
    }
}

#[inline]
fn op_observes_guest_state_for_coalesce(op: IrOp, memory_mode: MemoryMode) -> bool {
    match op {
        IrOp::CallDirect { .. }
        | IrOp::CallIndirect { .. }
        | IrOp::TailJumpDirect { .. }
        | IrOp::JumpIndirect { .. }
        | IrOp::ResetJumpIndirect { .. }
        | IrOp::Yield { .. }
        | IrOp::Return { .. }
        | IrOp::Svc { .. }
        | IrOp::Interpret { .. }
        | IrOp::BudgetCheck { .. }
        | IrOp::StaleCheck { .. }
        | IrOp::ArmMediaParallel { .. }
        | IrOp::ArmVfpVectorGuard { .. }
        | IrOp::ArmVfpToInt { .. }
        | IrOp::PpcHelper { .. } => true,
        IrOp::Load { .. }
        | IrOp::Store { .. }
        | IrOp::LoadFp { .. }
        | IrOp::StoreFp { .. }
        | IrOp::PpcPsqLoad { .. }
        | IrOp::PpcPsqStore { .. }
        | IrOp::LoadFusedAlu { .. }
            if matches!(
                memory_mode,
                MemoryMode::PageTable | MemoryMode::FaultFastmem
            ) =>
        {
            true
        }
        _ => false,
    }
}

#[inline]
fn op_clobbers_temp_mask(op: IrOp, options: CompileOptions) -> u8 {
    match op {
        IrOp::WriteGuestFpscr { .. } | IrOp::FpCmp { .. } | IrOp::Rrx { .. } => TEMP_25,
        IrOp::ShiftImm { set_flags, .. } if set_flags.contains(FlagMask::C) => TEMP_25,
        IrOp::FpMla { .. } | IrOp::Shift { .. } | IrOp::MulWide { .. } | IrOp::Div { .. } => {
            TEMP_25 | TEMP_26
        }
        IrOp::LoadFusedAlu { .. } => {
            if options.memory_mode == MemoryMode::PageTable {
                TEMP_25 | TEMP_26
            } else {
                TEMP_25
            }
        }
        IrOp::Load { width, .. } | IrOp::Store { width, .. } => match options.memory_mode {
            MemoryMode::Fastmem { mask: None } | MemoryMode::FaultFastmem => 0,
            MemoryMode::Fastmem { mask: Some(_) } => TEMP_25,
            MemoryMode::PageTable => {
                if width == IrWidth::W64 {
                    TEMP_ALL
                } else {
                    TEMP_25 | TEMP_26
                }
            }
        },
        IrOp::LoadFp { double, .. } => match options.memory_mode {
            MemoryMode::Fastmem { mask: None } | MemoryMode::FaultFastmem => 0,
            MemoryMode::Fastmem { mask: Some(_) } => TEMP_25,
            MemoryMode::PageTable => {
                if double {
                    TEMP_ALL
                } else {
                    TEMP_25 | TEMP_26
                }
            }
        },
        IrOp::StoreFp { double, big_endian, .. } => match options.memory_mode {
            MemoryMode::Fastmem { mask: None } => {
                if double {
                    if big_endian {
                        TEMP_26
                    } else {
                        TEMP_25
                    }
                } else {
                    0
                }
            }
            MemoryMode::FaultFastmem => {
                if double {
                    TEMP_26
                } else {
                    0
                }
            }
            MemoryMode::Fastmem { mask: Some(_) } => {
                if double && big_endian {
                    TEMP_25 | TEMP_26
                } else {
                    TEMP_25
                }
            }
            MemoryMode::PageTable => {
                if double {
                    TEMP_ALL
                } else {
                    TEMP_25 | TEMP_26
                }
            }
        },
        IrOp::ShiftCarry { .. }
        | IrOp::Saturate { .. }
        | IrOp::ArmMediaParallel { .. }
        | IrOp::ArmVfpVectorGuard { .. }
        | IrOp::ArmVfpToInt { .. }
        | IrOp::PpcHelper { .. }
        | IrOp::PpcPsqLoad { .. }
        | IrOp::PpcPsqStore { .. }
        | IrOp::CallDirect { .. }
        | IrOp::CallIndirect { .. }
        | IrOp::TailJumpDirect { .. }
        | IrOp::JumpIndirect { .. }
        | IrOp::ResetJumpIndirect { .. }
        | IrOp::Yield { .. }
        | IrOp::Return { .. }
        | IrOp::Svc { .. }
        | IrOp::Interpret { .. } => TEMP_ALL,
        _ => 0,
    }
}

const NO_IDX: u32 = u32::MAX;

#[inline]
fn op_clobbers_all_guest_gprs(op: IrOp) -> bool {
    matches!(
        op,
        IrOp::CallDirect { .. }
            | IrOp::CallIndirect { .. }
            | IrOp::TailJumpDirect { .. }
            | IrOp::JumpIndirect { .. }
            | IrOp::ResetJumpIndirect { .. }
            | IrOp::Yield { .. }
            | IrOp::Return { .. }
            | IrOp::Svc { .. }
            | IrOp::Interpret { .. }
            | IrOp::PpcHelper { .. }
    )
}

#[inline]
fn pinned_host_gpr(is_ppc32: bool, guest: u8) -> Option<u8> {
    if is_ppc32 {
        match guest {
            0..=13 => Some(guest),
            33 => Some(14), // LR
            34 => Some(15), // CTR
            _ => None,
        }
    } else if guest < 16 {
        Some(guest)
    } else {
        None
    }
}

#[inline]
fn op_clobbers_guest_gpr(op: IrOp, g: u8, is_ppc32: bool) -> bool {
    match op {
        IrOp::WriteGuestGpr { reg, .. } => pinned_host_gpr(is_ppc32, reg.0) == Some(g),
        IrOp::CallDirect { .. }
        | IrOp::CallIndirect { .. }
        | IrOp::TailJumpDirect { .. }
        | IrOp::JumpIndirect { .. }
        | IrOp::ResetJumpIndirect { .. }
        | IrOp::Yield { .. }
        | IrOp::Return { .. }
        | IrOp::Svc { .. }
        | IrOp::Interpret { .. }
        | IrOp::PpcHelper { .. } => true,
        IrOp::ArmMediaParallel { opcode, .. } => !is_ppc32 && ((opcode >> 12) & 0xF) == g as u32,
        IrOp::BudgetCheck { .. } | IrOp::StaleCheck { .. } => !is_ppc32 && g == 15,
        _ => false,
    }
}

#[inline]
fn fp_regs_overlap(r1: u8, d1: bool, r2: u8, d2: bool) -> bool {
    if d1 && d2 {
        return r1 == r2;
    }
    let (lo1, hi1) = if d1 {
        let base = (r1 as u32) * 2;
        (base, base + 1)
    } else {
        (r1 as u32, r1 as u32)
    };
    let (lo2, hi2) = if d2 {
        let base = (r2 as u32) * 2;
        (base, base + 1)
    } else {
        (r2 as u32, r2 as u32)
    };
    lo1 <= hi2 && lo2 <= hi1
}

#[inline]
fn op_clobbers_guest_fp(op: IrOp, reg: u8, double: bool) -> bool {
    match op {
        IrOp::WriteGuestFp { reg: r2, double: d2, .. } => fp_regs_overlap(reg, double, r2, d2),
        IrOp::CallDirect { .. }
        | IrOp::CallIndirect { .. }
        | IrOp::TailJumpDirect { .. }
        | IrOp::JumpIndirect { .. }
        | IrOp::ResetJumpIndirect { .. }
        | IrOp::Yield { .. }
        | IrOp::Return { .. }
        | IrOp::Svc { .. }
        | IrOp::Interpret { .. }
        | IrOp::PpcHelper { .. }
        | IrOp::ArmVfpVectorGuard { .. } => true,
        IrOp::ArmVfpToInt { opcode, .. } => {
            let sd = sreg((opcode >> 12) & 0xF, (opcode & (1 << 22)) != 0);
            fp_regs_overlap(reg, double, sd, false)
        }
        _ => false,
    }
}

/// Decodes a VFP DP / ext opcode into `vfp_vector_helper`'s packed representation,
/// ignoring the ARM condition field in bits `[31:28]`.
fn decode_vfp_vector_packed_any_cond(op: u32) -> Option<u32> {
    if ((op >> 25) & 7) != 0b111 || (op & 0x10) != 0 || (op & (1 << 24)) != 0 {
        return None;
    }
    let coproc = (op >> 8) & 0xF;
    if coproc != 10 && coproc != 11 {
        return None;
    }
    let double = coproc == 11;
    let bank = if double { 4 } else { 8 };
    let (vd, vn, vm) = ((op >> 12) & 0xF, (op >> 16) & 0xF, op & 0xF);
    let (d_bit, n_bit, m_bit) = (
        (op & (1 << 22)) != 0,
        (op & (1 << 7)) != 0,
        (op & (1 << 5)) != 0,
    );
    let (rd, rn, rm) = if double {
        (dreg(vd, d_bit), dreg(vn, n_bit), dreg(vm, m_bit))
    } else {
        (sreg(vd, d_bit), sreg(vn, n_bit), sreg(vm, m_bit))
    };
    if rd < bank {
        return None;
    }
    let negate = (op & (1 << 6)) != 0;
    let (vop, rn_p) = match ((op >> 20) & 0b1011, negate) {
        (0b0000, false) => (0u32, rn),
        (0b0000, true) => (1, rn),
        (0b0001, false) => (2, rn),
        (0b0001, true) => (3, rn),
        (0b0010, false) => (4, rn),
        (0b0010, true) => (5, rn),
        (0b0011, false) => (6, rn),
        (0b0011, true) => (7, rn),
        (0b1000, false) => (8, rn),
        (0b1011, true) => {
            let opc_ext = (op >> 16) & 0xF;
            if opc_ext == 0b0000 || opc_ext == 0b0001 {
                let second = (opc_ext & 1) != 0;
                let top = (op & (1 << 7)) != 0;
                (9 + (((second as u32) << 1) | (top as u32)), rd)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    Some(
        ((double as u32) << 20)
            | ((vop & 0xF) << 16)
            | (((rd as u32) & 31) << 10)
            | (((rn_p as u32) & 31) << 5)
            | ((rm as u32) & 31),
    )
}

fn scan_ir_used_vfp_mask(func: &IrFunction) -> u32 {
    let mut mask = 0u32;
    for &op in &func.ops {
        match op {
            IrOp::ReadGuestFp { reg, double, .. } | IrOp::WriteGuestFp { reg, double, .. } => {
                if double {
                    mask |= 0b11u32 << ((reg as u32 * 2) & 30);
                } else if (reg as usize) < 32 {
                    mask |= 1u32 << reg;
                }
            }
            IrOp::ArmMediaParallel { .. } => {
                mask |= (1u32 << 30) | (1u32 << 31);
            }
            IrOp::ArmVfpToInt { opcode, .. } => {
                let double = ((opcode >> 8) & 0xF) == 11;
                let dst = sreg((opcode >> 12) & 0xF, (opcode & (1 << 22)) != 0);
                mask |= 1u32 << dst;
                if double {
                    let dm = dreg(opcode & 0xF, (opcode & (1 << 5)) != 0);
                    mask |= 0b11u32 << ((dm as u32 * 2) & 30);
                } else {
                    let sm = sreg(opcode & 0xF, (opcode & (1 << 5)) != 0);
                    mask |= 1u32 << sm;
                }
            }
            IrOp::ArmVfpVectorGuard { opcode, .. } => {
                let double = ((opcode >> 8) & 0xF) == 11;
                let (vd, vn, vm) = ((opcode >> 12) & 0xF, (opcode >> 16) & 0xF, opcode & 0xF);
                let (d_b, n_b, m_b) = (
                    (opcode & (1 << 22)) != 0,
                    (opcode & (1 << 7)) != 0,
                    (opcode & (1 << 5)) != 0,
                );
                if double {
                    mask |= 0b11u32 << ((dreg(vd, d_b) as u32 * 2) & 30);
                    mask |= 0b11u32 << ((dreg(vn, n_b) as u32 * 2) & 30);
                    mask |= 0b11u32 << ((dreg(vm, m_b) as u32 * 2) & 30);
                } else {
                    mask |= (1u32 << sreg(vd, d_b))
                        | (1u32 << sreg(vn, n_b))
                        | (1u32 << sreg(vm, m_b));
                }
            }
            _ => {}
        }
        if mask == u32::MAX {
            break;
        }
    }
    mask
}

/// Returns `(spill_slots, vreg_count)` after assigning zero-copy aliases, destination-coalesced
/// pinned guest registers, immediate `Const`s, and reused stack spill slots.
fn analyze_and_allocate_vregs(
    func: &IrFunction,
    options: CompileOptions,
    is_generic: bool,
    is_ppc32: bool,
    sc: &mut FnScratch,
) -> u32 {
    let nv = func.next_vreg as usize;
    let nops = func.ops.len();

    sc.vloc.clear();
    sc.vloc.resize(nv, VLoc::Unassigned);
    sc.def_idx.clear();
    sc.def_idx.resize(nv, NO_IDX);
    sc.def_block.clear();
    sc.def_block.resize(nv, NO_IDX);
    sc.last_use_idx.clear();
    sc.last_use_idx.resize(nv, NO_IDX);
    sc.last_use_block.clear();
    sc.last_use_block.resize(nv, NO_IDX);
    sc.use_count.clear();
    sc.use_count.resize(nv, 0);
    sc.live_release_head.clear();
    sc.live_release_head.resize(nops, NO_IDX);
    sc.live_release_next.clear();
    sc.live_release_next.resize(nv, NO_IDX);
    sc.fused_skip.clear();
    sc.fused_skip.resize(nops, false);
    sc.fused_shift.clear();
    sc.fused_shift.resize(nops, None);
    sc.vfp_guard_skip.clear();
    sc.vfp_guard_skip.resize(nops, None);
    sc.cold_vfp_vecs.clear();
    sc.op_page_group.clear();
    sc.op_page_group.resize(nops, NO_PAGE_GROUP);
    sc.op_in_burst.clear();
    sc.op_in_burst.resize(nops, NO_PAGE_GROUP);
    sc.span_clobber_mask.clear();
    sc.span_clobber_mask.resize(nops, 0);
    sc.dead_gpr_after.clear();
    sc.dead_gpr_after.resize(nops, 0);
    compute_live_flags_after(func, options, sc);
    sc.fastmem_bursts.clear();
    sc.fastmem_burst_at.clear();
    sc.fastmem_burst_at.resize(nops, NO_PAGE_GROUP);

    // Compute per-page_group last op index and safety.
    let ng = func.page_groups.len();
    sc.page_group_ends.clear();
    sc.page_group_ends.resize(ng, 0);
    sc.page_group_ok.clear();
    sc.page_group_ok.resize(
        ng,
        options.memory_mode == MemoryMode::PageTable && !is_generic && !is_ppc32,
    );
    sc.page_group_cold_est.clear();
    sc.page_group_cold_est.resize(ng, 0);

    // Pass 1: defs, uses, last_use, Const aliasing, page_group spans.
    for b in &func.blocks {
        let start = b.op_start as usize;
        let end = start + b.op_len as usize;
        for idx in start..end {
            let op = func.ops[idx];
            if matches!(op, IrOp::Nop) {
                continue;
            }
            for d in op.def_vregs() {
                if d.is_some() {
                    let di = d.index();
                    sc.def_idx[di] = idx as u32;
                    sc.def_block[di] = b.id;
                }
            }
            for u in op.use_vregs() {
                if u.is_some() {
                    let ui = u.index();
                    sc.use_count[ui] = sc.use_count[ui].saturating_add(1);
                    sc.last_use_idx[ui] = idx as u32;
                    sc.last_use_block[ui] = b.id;
                }
            }
            match op {
                IrOp::Const { dst, val, width } if dst.is_some() => {
                    sc.vloc[dst.index()] = VLoc::Const {
                        val: val & width.mask(),
                        width,
                    };
                }
                IrOp::ReadGuestGpr { reg, .. } if !is_generic => {
                    assert!(
                        reg.0 < 16,
                        "ARM32 IR referenced guest GPR r{} >= 16",
                        reg.0
                    );
                }
                IrOp::WriteGuestGpr { reg, .. } if !is_generic => {
                    assert!(
                        reg.0 < 16,
                        "ARM32 IR referenced guest GPR r{} >= 16",
                        reg.0
                    );
                }
                IrOp::Load { page_group, .. }
                | IrOp::Store { page_group, .. }
                | IrOp::LoadFp { page_group, .. }
                | IrOp::StoreFp { page_group, .. }
                    if page_group != NO_PAGE_GROUP =>
                {
                    let gid = page_group as usize;
                    if gid < ng {
                        sc.page_group_ends[gid] = idx as u32;
                    }
                }
                _ => {}
            }
        }
    }

    // Validate each page_group has no intervening barriers / x25/x27-clobbering ops / ext GPRs.
    if options.memory_mode == MemoryMode::PageTable && ng > 0 && !is_generic && !is_ppc32 {
        for b in &func.blocks {
            let start = b.op_start as usize;
            let end = start + b.op_len as usize;
            let mut idx = start;
            while idx < end {
                let pg = match func.ops[idx] {
                    IrOp::Load { page_group, .. }
                    | IrOp::Store { page_group, .. }
                    | IrOp::LoadFp { page_group, .. }
                    | IrOp::StoreFp { page_group, .. } => page_group,
                    _ => NO_PAGE_GROUP,
                };
                if pg != NO_PAGE_GROUP && (pg as usize) < ng && sc.page_group_ok[pg as usize] {
                    let g_end = sc.page_group_ends[pg as usize] as usize;
                    let info = func.page_groups[pg as usize];
                    let mut ok = g_end >= idx && g_end < end && info.span >= 1 && info.span <= 4096;
                    let mut mem_ops = 0usize;
                    let mut cold_est = 8usize;
                    if ok {
                        for j in idx..=g_end {
                            let jop = func.ops[j];
                            match jop {
                                IrOp::Load { page_group, base, disp, width, .. } => {
                                    let rel = disp as i64 - info.min_disp as i64;
                                    if page_group != pg
                                        || base != info.base
                                        || rel < 0
                                        || rel + width.bytes() as i64 > info.span as i64
                                    {
                                        ok = false;
                                        break;
                                    }
                                    mem_ops += 1;
                                    cold_est += if width == IrWidth::W64 { 16 } else { 8 };
                                }
                                IrOp::Store { page_group, base, disp, width, .. } => {
                                    let rel = disp as i64 - info.min_disp as i64;
                                    if !info.is_write
                                        || page_group != pg
                                        || base != info.base
                                        || rel < 0
                                        || rel + width.bytes() as i64 > info.span as i64
                                    {
                                        ok = false;
                                        break;
                                    }
                                    mem_ops += 1;
                                    cold_est += if width == IrWidth::W64 { 16 } else { 8 };
                                }
                                IrOp::LoadFp { page_group, base, disp, double, .. } => {
                                    let bytes = if double { 8i64 } else { 4i64 };
                                    let rel = disp as i64 - info.min_disp as i64;
                                    if page_group != pg
                                        || base != info.base
                                        || rel < 0
                                        || rel + bytes > info.span as i64
                                    {
                                        ok = false;
                                        break;
                                    }
                                    mem_ops += 1;
                                    cold_est += if double { 16 } else { 8 };
                                }
                                IrOp::StoreFp { page_group, base, disp, double, .. } => {
                                    let bytes = if double { 8i64 } else { 4i64 };
                                    let rel = disp as i64 - info.min_disp as i64;
                                    if !info.is_write
                                        || page_group != pg
                                        || base != info.base
                                        || rel < 0
                                        || rel + bytes > info.span as i64
                                    {
                                        ok = false;
                                        break;
                                    }
                                    mem_ops += 1;
                                    cold_est += if double { 18 } else { 8 };
                                }
                                IrOp::ReadGuestGpr { reg, .. } | IrOp::WriteGuestGpr { reg, .. } => {
                                    if reg.0 >= EXT_GPR_START {
                                        ok = false;
                                        break;
                                    }
                                    cold_est += 4;
                                }
                                IrOp::Copy { .. }
                                | IrOp::ReadGuestFp { .. }
                                | IrOp::WriteGuestFp { .. } => {
                                    cold_est += 8;
                                }
                                jop if is_pure_burst_alu(jop) => {
                                    cold_est += 6;
                                }
                                IrOp::Const { .. } | IrOp::Nop => {}
                                _ => {
                                    // Non-trivial op between page_group accesses might touch x25/x27 or flags.
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if !ok || mem_ops < 2 || cold_est > MAX_PAGE_GROUP_COLD_EST {
                        sc.page_group_ok[pg as usize] = false;
                    } else {
                        sc.page_group_cold_est[pg as usize] = cold_est;
                        for j in idx..=g_end {
                            sc.op_page_group[j] = pg;
                            sc.op_in_burst[j] = pg;
                            sc.span_clobber_mask[j] |= TEMP_ALL;
                        }
                        idx = g_end + 1;
                        continue;
                    }
                }
                idx += 1;
            }
        }
    }

    // Discover `Fastmem { mask: None }` bursts (`>= 2` memory accesses sharing one base within 256 B).
    // PPC32 does not emit `emit_fastmem_burst` yet, so skip discovery to avoid unnecessary `TEMP_25`/`TEMP_26` clobbers.
    if !is_ppc32 && options.memory_mode == (MemoryMode::Fastmem { mask: None }) {
        let mut next_burst_tag = 0u16;
        let flush_fastmem = |sc: &mut FnScratch,
                             ops: &[IrOp],
                             run_start: usize,
                             last_mem: usize,
                             mem_count: usize,
                             base: VReg,
                             min_disp: i64,
                             tag_slot: &mut u16| {
            if mem_count >= 2 && (*tag_slot as usize) < (NO_PAGE_GROUP as usize) {
                let bid = *tag_slot;
                *tag_slot += 1;
                sc.fastmem_bursts.push(FastmemBurst {
                    start_idx: run_start as u32,
                    end_idx: last_mem as u32,
                    base,
                    min_disp: min_disp as i32,
                });
                sc.fastmem_burst_at[run_start] = bid;
                for (j, &op_j) in ops.iter().enumerate().take(last_mem + 1).skip(run_start) {
                    sc.op_in_burst[j] = bid;
                    let mut mask = TEMP_25;
                    if let IrOp::StoreFp { double: true, disp, .. } = op_j {
                        let rel = (disp as i64 - min_disp) as u16;
                        if !rel.is_multiple_of(4) {
                            mask |= TEMP_26;
                        }
                    }
                    sc.span_clobber_mask[j] |= mask;
                }
            }
        };
        for b in &func.blocks {
            let start = b.op_start as usize;
            let end = start + b.op_len as usize;
            let mut run_start = 0usize;
            let mut last_mem = 0usize;
            let mut mem_count = 0usize;
            let mut run_base = VReg::NONE;
            let mut run_min = 0i64;
            let mut run_max_end = 0i64;

            for idx in start..end {
                let op = func.ops[idx];
                let access = match op {
                    IrOp::Load { base, disp, width, .. } => {
                        Some((base, disp, width.bytes() as i64))
                    }
                    IrOp::Store { base, disp, width, .. } => {
                        Some((base, disp, width.bytes() as i64))
                    }
                    IrOp::LoadFp { base, disp, double, .. } => {
                        Some((base, disp, if double { 8 } else { 4 }))
                    }
                    IrOp::StoreFp { base, disp, double, .. } => {
                        Some((base, disp, if double { 8 } else { 4 }))
                    }
                    _ => None,
                };
                if let Some((base, disp, bytes)) = access {
                    let d_lo = disp as i64;
                    let d_hi = d_lo + bytes;
                    if mem_count > 0 && base == run_base && !op.def_vregs().contains(&run_base) {
                        let new_min = run_min.min(d_lo);
                        let new_max = run_max_end.max(d_hi);
                        if (new_min >= 0 || new_max <= 0) && (new_max - new_min) <= 256 {
                            run_min = new_min;
                            run_max_end = new_max;
                            last_mem = idx;
                            mem_count += 1;
                            continue;
                        }
                    }
                    flush_fastmem(
                        sc,
                        &func.ops,
                        run_start,
                        last_mem,
                        mem_count,
                        run_base,
                        run_min,
                        &mut next_burst_tag,
                    );
                    if base.is_some() && !op.def_vregs().contains(&base) && (d_lo >= 0 || d_hi <= 0)
                    {
                        run_start = idx;
                        last_mem = idx;
                        mem_count = 1;
                        run_base = base;
                        run_min = d_lo;
                        run_max_end = d_hi;
                    } else {
                        mem_count = 0;
                        run_base = VReg::NONE;
                    }
                } else if mem_count > 0 {
                    let allowed = match op {
                        IrOp::Nop
                        | IrOp::Const { .. }
                        | IrOp::Copy { .. }
                        | IrOp::ReadGuestFp { .. }
                        | IrOp::WriteGuestFp { .. } => true,
                        IrOp::ReadGuestGpr { reg, .. } | IrOp::WriteGuestGpr { reg, .. } => {
                            reg.0 < EXT_GPR_START
                        }
                        other => is_pure_burst_alu(other),
                    };
                    if !allowed || op.def_vregs().contains(&run_base) {
                        flush_fastmem(
                            sc,
                            &func.ops,
                            run_start,
                            last_mem,
                            mem_count,
                            run_base,
                            run_min,
                            &mut next_burst_tag,
                        );
                        mem_count = 0;
                        run_base = VReg::NONE;
                    }
                }
            }
            flush_fastmem(
                sc,
                &func.ops,
                run_start,
                last_mem,
                mem_count,
                run_base,
                run_min,
                &mut next_burst_tag,
            );
        }
    }

    // Pass 2: fuse `ShiftImm` + `Alu` into native shifted-register ops (`W32`, `set_flags == NONE`),
    // allowing intervening pure `ReadGuestGpr` / `Const` / `Nop` ops.
    for b in &func.blocks {
        let start = b.op_start as usize;
        let end = start + b.op_len as usize;
        for idx in start..end.saturating_sub(1) {
            let IrOp::ShiftImm {
                dst: t,
                kind,
                src: rm,
                amount,
                width: IrWidth::W32,
                set_flags: FlagMask::NONE,
            } = func.ops[idx]
            else {
                continue;
            };
            if t.is_none() || amount == 0 || amount >= 32 || sc.use_count[t.index()] != 1 {
                continue;
            }
            if matches!(sc.vloc[rm.index()], VLoc::Const { .. }) {
                continue;
            }
            let mut j = idx + 1;
            while j < end {
                match func.ops[j] {
                    IrOp::Nop | IrOp::Const { .. } | IrOp::ReadGuestGpr { .. } => {
                        j += 1;
                    }
                    _ => break,
                }
            }
            if j >= end || sc.last_use_idx[t.index()] != j as u32 || sc.op_in_burst[idx] != sc.op_in_burst[j] {
                continue;
            }
            if let IrOp::Alu { op: aop, lhs, rhs, width: IrWidth::W32, .. } = func.ops[j] {
                if lhs == rhs {
                    continue;
                }
                let arith_ok = matches!(aop, AluOp::Add | AluOp::Sub | AluOp::Cmp | AluOp::Cmn)
                    && kind != ShiftKind::Ror;
                let logic_ok = matches!(
                    aop,
                    AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Bic | AluOp::Test | AluOp::Teq
                );
                if !(arith_ok || logic_ok) {
                    continue;
                }
                let on_rhs = if rhs == t {
                    true
                } else if lhs == t && aop.is_commutative() {
                    false
                } else {
                    continue;
                };
                if rm.is_some() && sc.last_use_idx[rm.index()] == idx as u32 {
                    sc.last_use_idx[rm.index()] = j as u32;
                }
                sc.fused_skip[idx] = true;
                sc.fused_shift[j] = Some(FusedShift {
                    kind,
                    src: rm,
                    amount,
                    on_rhs,
                });
            }
        }
    }

    // Pass 3: identify and coalesce consecutive `ArmVfpVectorGuard` skip spans (guard followed by
    // optional `ReadGuestFp` + `FpBin/FpUnary/FpMla` + optional `WriteGuestFp`).
    const MAX_VEC_RUN: usize = 64;
    for b in &func.blocks {
        let start = b.op_start as usize;
        let end = start + b.op_len as usize;
        let mut idx = start;
        while idx < end {
            let IrOp::ArmVfpVectorGuard { opcode, .. } = func.ops[idx] else {
                idx += 1;
                continue;
            };
            if !options.emit_vfp_vectors {
                idx += 1;
                continue;
            }
            let Some(first_packed) = decode_vfp_vector_packed_any_cond(opcode) else {
                idx += 1;
                continue;
            };
            let scan_one = |pos: usize| -> Option<usize> {
                let mut j = pos + 1;
                let mut fp_dst = VReg::NONE;
                let mut span_end = pos;
                let mut reads_end = pos;
                while j < end {
                    match func.ops[j] {
                        IrOp::Nop => {
                            j += 1;
                        }
                        IrOp::ReadGuestFp { .. } => {
                            reads_end = j;
                            j += 1;
                        }
                        IrOp::FpBin { dst, .. }
                        | IrOp::FpUnary { dst, .. }
                        | IrOp::FpMla { dst, .. } => {
                            fp_dst = dst;
                            span_end = j;
                            j += 1;
                            break;
                        }
                        _ => break,
                    }
                }
                if span_end <= pos {
                    return None;
                }
                if fp_dst.is_some() && j < end {
                    if let IrOp::WriteGuestFp { src, .. } = func.ops[j] {
                        if src == fp_dst {
                            span_end = j;
                        }
                    }
                }
                if fp_dst.is_some()
                    && sc.last_use_idx[fp_dst.index()] != NO_IDX
                    && sc.last_use_idx[fp_dst.index()] > span_end as u32
                {
                    return None;
                }
                for k in (pos + 1)..=reads_end {
                    if let IrOp::ReadGuestFp { dst, .. } = func.ops[k] {
                        if dst.is_some()
                            && sc.last_use_idx[dst.index()] != NO_IDX
                            && sc.last_use_idx[dst.index()] > span_end as u32
                        {
                            return None;
                        }
                    }
                }
                Some(span_end)
            };
            let Some(mut run_end) = scan_one(idx) else {
                idx += 1;
                continue;
            };
            let vec_start = sc.cold_vfp_vecs.len() as u32;
            sc.cold_vfp_vecs.push(first_packed);
            let mut vec_len = 1u32;

            while (vec_len as usize) < MAX_VEC_RUN {
                let mut probe = run_end + 1;
                while probe < end && matches!(func.ops[probe], IrOp::Nop) {
                    probe += 1;
                }
                if probe >= end {
                    break;
                }
                let IrOp::ArmVfpVectorGuard { opcode: next_op, .. } = func.ops[probe] else {
                    break;
                };
                let Some(next_packed) = decode_vfp_vector_packed_any_cond(next_op) else {
                    break;
                };
                let Some(next_end) = scan_one(probe) else {
                    break;
                };
                sc.cold_vfp_vecs.push(next_packed);
                sc.fused_skip[probe] = true;
                vec_len += 1;
                run_end = next_end;
            }

            sc.vfp_guard_skip[idx] = Some((run_end, vec_start, vec_len));
            idx = run_end + 1;
        }
    }

    // Pass 2b: elide redundant `AluImm` computing `base + min_disp` across a validated `PageTable`
    // `page_group`, reusing `w27` (which `emit_page_group` computes and preserves on both fast and
    // cold paths).
    if options.memory_mode == MemoryMode::PageTable && !is_generic {
        for b in &func.blocks {
            let start = b.op_start as usize;
            let end = start + b.op_len as usize;
            for idx in start..end {
                if sc.fused_skip[idx] || sc.op_page_group[idx] != NO_PAGE_GROUP {
                    continue;
                }
                let IrOp::AluImm {
                    dst: d,
                    op: aop,
                    lhs,
                    imm,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                } = func.ops[idx]
                else {
                    continue;
                };
                if d.is_none() || lhs.is_none() || !matches!(sc.vloc[d.index()], VLoc::Unassigned) {
                    continue;
                }
                let delta = match aop {
                    AluOp::Add => imm,
                    AluOp::Sub => imm.wrapping_neg(),
                    _ => continue,
                };
                let di = d.index();
                if sc.use_count[di] != 1 || sc.def_block[di] != sc.last_use_block[di] {
                    continue;
                }
                let lu = sc.last_use_idx[di] as usize;
                if lu <= idx || lu >= end {
                    continue;
                }
                let mut last_pg = None;
                let mut j = idx + 1;
                while j < lu {
                    let pg = sc.op_page_group[j];
                    if pg != NO_PAGE_GROUP {
                        let g_end = sc.page_group_ends[pg as usize] as usize;
                        if g_end < lu {
                            last_pg = Some((pg, g_end));
                        }
                        j = g_end + 1;
                        continue;
                    }
                    j += 1;
                }
                let Some((pg, g_end)) = last_pg else {
                    continue;
                };
                let info = func.page_groups[pg as usize];
                if info.base != lhs || info.min_disp != delta {
                    continue;
                }
                let tail_ok = ((g_end + 1)..=lu).all(|k| {
                    ((op_clobbers_temp_mask(func.ops[k], options) | sc.span_clobber_mask[k])
                        & TEMP_27)
                        == 0
                });
                if !tail_ok {
                    continue;
                }
                sc.fused_skip[idx] = true;
                sc.vloc[di] = VLoc::TempGpr(27);
                for k in (g_end + 1)..=lu {
                    sc.span_clobber_mask[k] |= TEMP_27;
                }
            }
        }
    }

    // Pass 2c: skip duplicate `WriteGuestGpr(14, const(link))` immediately before `CallDirect`,
    // which unconditionally materializes `w14 = link` itself (ARM32 only).
    if !is_ppc32 {
    for b in &func.blocks {
        let start = b.op_start as usize;
        let end = start + b.op_len as usize;
        for idx in start..end {
            if sc.fused_skip[idx] || sc.op_in_burst[idx] != NO_PAGE_GROUP {
                continue;
            }
            let IrOp::WriteGuestGpr { reg: GuestReg(14), src } = func.ops[idx] else {
                continue;
            };
            if src.is_none() {
                continue;
            }
            let VLoc::Const { val, .. } = sc.vloc[src.index()] else {
                continue;
            };
            let mut j = idx + 1;
            while j < end && matches!(func.ops[j], IrOp::Nop | IrOp::Const { .. }) {
                j += 1;
            }
            if j < end {
                if let IrOp::CallDirect { link_pc, caller_thumb, .. } = func.ops[j] {
                    let expected = if caller_thumb { link_pc | 1 } else { link_pc };
                    if val as u32 == expected {
                        sc.fused_skip[idx] = true;
                    }
                }
            }
        }
    }
    }

    // Pass 4: zero-copy `ReadGuestGpr` / `ReadGuestFp` aliasing, multi-use `WriteGuestGpr` /
    // `WriteGuestFp` destination coalescing, `Return`/`JumpIndirect` -> `w15`, two-phase
    // descending-`lu` best-fit dead-guest-GPR borrowing + block-local `TempGpr(25|26|27)` temps,
    // and reusable stack spill slots.
    let mut gpr_live_until = [0u32; 16];
    let mut fp_live_until = [0u32; 32];
    let mut next_spill = 0u32;

    // Assign permanent spill slots to cross-block VRegs first so they never alias block-local slots.
    for v in 0..nv {
        if sc.def_idx[v] != NO_IDX
            && sc.use_count[v] > 0
            && !matches!(sc.vloc[v], VLoc::Const { .. })
            && sc.def_block[v] != sc.last_use_block[v]
        {
            sc.vloc[v] = VLoc::Spill(next_spill);
            next_spill += 1;
        }
    }

    for b in &func.blocks {
        let start = b.op_start as usize;
        let end = start + b.op_len as usize;
        gpr_live_until.fill(0);
        fp_live_until.fill(0);
        sc.free_slots.clear();
        sc.pending_temps.clear();
        for list in &mut sc.gpr_intervals {
            list.clear();
        }
        for list in &mut sc.temp_intervals {
            list.clear();
        }
        sc.block_next_gpr_write.clear();
        sc.block_next_gpr_write.resize(end - start, [0u32; 16]);

        let mut dead_mask = 0u16;
        let mut next_write = [0u32; 16];
        for idx in (start..end).rev() {
            sc.dead_gpr_after[idx] = dead_mask;
            sc.block_next_gpr_write[idx - start] = next_write;
            let op = func.ops[idx];
            if op_observes_guest_state_for_coalesce(op, options.memory_mode)
                || matches!(
                    op,
                    IrOp::Branch { .. } | IrOp::BranchCond { .. } | IrOp::BranchZero { .. }
                )
            {
                dead_mask = 0;
                continue;
            }
            if sc.fused_skip[idx] {
                continue;
            }
            match op {
                IrOp::ReadGuestGpr { reg, .. } => {
                    if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                        if is_ppc32 || h < 15 {
                            dead_mask &= !(1u16 << h);
                        }
                    }
                }
                IrOp::WriteGuestGpr { reg, .. } => {
                    if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                        if is_ppc32 || h < 15 {
                            dead_mask |= 1u16 << h;
                            next_write[h as usize] = idx as u32;
                        }
                    }
                }
                _ => {}
            }
        }

        let mut any_spills_needed = false;

        // Phase 1: zero-copy `ReadGuestGpr`/`ReadGuestFp` aliasing and `WriteGuest*`/`Return` coalescing.
        for idx in start..end {
            if sc.fused_skip[idx] {
                continue;
            }
            let op = func.ops[idx];
            if matches!(op, IrOp::Nop) {
                continue;
            }

            let defs = op.def_vregs();
            // Handle `ReadGuestGpr` zero-copy aliasing; fall through to `pending_temps` if aliasing fails.
            if let IrOp::ReadGuestGpr { dst, reg } = op {
                if let Some(g) = pinned_host_gpr(is_ppc32, reg.0) {
                    if dst.is_some()
                        && !matches!(sc.vloc[dst.index()], VLoc::Spill(_))
                        && sc.use_count[dst.index()] > 0
                    {
                        let lu = sc.last_use_idx[dst.index()] as usize;
                        if lu >= idx && lu < end {
                            let mut safe = true;
                            for j in (idx + 1)..lu {
                                if op_clobbers_guest_gpr(func.ops[j], g, is_ppc32) {
                                    safe = false;
                                    break;
                                }
                            }
                            if safe && lu > idx {
                                let last_op = func.ops[lu];
                                let last_is_return_target =
                                    matches!(last_op, IrOp::Return { target } if target == dst);
                                if !last_is_return_target
                                    && (op_clobbers_all_guest_gprs(last_op)
                                        || (!is_ppc32
                                            && matches!(last_op, IrOp::ArmMediaParallel { .. }))
                                        || (!is_ppc32
                                            && g == 15
                                            && matches!(
                                                last_op,
                                                IrOp::BudgetCheck { .. } | IrOp::StaleCheck { .. }
                                            )))
                                {
                                    safe = false;
                                }
                            }
                            if safe {
                                sc.vloc[dst.index()] = VLoc::GuestGpr(g);
                                gpr_live_until[g as usize] =
                                    gpr_live_until[g as usize].max(lu as u32);
                                if lu > idx {
                                    sc.gpr_intervals[g as usize].push((idx as u32, lu as u32));
                                }
                                continue;
                            }
                        }
                    }
                }
            }

            // Handle `ReadGuestFp` zero-copy aliasing.
            if let IrOp::ReadGuestFp { dst, reg, double } = op {
                if !is_ppc32
                    && dst.is_some()
                    && !matches!(sc.vloc[dst.index()], VLoc::Spill(_))
                    && sc.use_count[dst.index()] > 0
                    && ((double && reg < 16) || (!double && reg < 32))
                {
                    let lu = sc.last_use_idx[dst.index()] as usize;
                    if lu >= idx && lu < end {
                        let mut safe = true;
                        for j in (idx + 1)..lu {
                            if op_clobbers_guest_fp(func.ops[j], reg, double) {
                                safe = false;
                                break;
                            }
                        }
                        if safe
                            && lu > idx
                            && (op_clobbers_all_guest_gprs(func.ops[lu])
                                || matches!(func.ops[lu], IrOp::ArmVfpVectorGuard { .. }))
                        {
                            safe = false;
                        }
                        if safe {
                            if double {
                                sc.vloc[dst.index()] = VLoc::GuestFpD(reg);
                                let lo = (reg as usize * 2) & 30;
                                fp_live_until[lo] = fp_live_until[lo].max(lu as u32);
                                fp_live_until[lo + 1] = fp_live_until[lo + 1].max(lu as u32);
                            } else {
                                sc.vloc[dst.index()] = VLoc::GuestFpS(reg);
                                fp_live_until[reg as usize] =
                                    fp_live_until[reg as usize].max(lu as u32);
                            }
                            continue;
                        }
                    }
                }
            }

            // Assign coalesced destinations or enqueue remaining GPR temps for Phase 2.
            for d in defs {
                if d.is_none() {
                    continue;
                }
                let di = d.index();
                if matches!(
                    sc.vloc[di],
                    VLoc::Const { .. } | VLoc::Spill(_) | VLoc::TempGpr(_)
                ) {
                    continue;
                }
                if sc.use_count[di] == 0 {
                    sc.vloc[di] = VLoc::Unassigned;
                    continue;
                }

                let lu = sc.last_use_idx[di] as usize;
                let short_local = lu > idx && lu < end && (lu - idx) <= 256;

                // 1) Multi-use destination coalescing into a pinned guest GPR (ARM32 `w0..w14`, PPC32 `w0..w15`).
                if short_local && can_coalesce_gpr_dst(op) {
                    let mut coalesced = false;
                    let last_op = func.ops[lu];
                    let last_ok_base = !matches!(last_op, IrOp::ArmMediaParallel { .. })
                        && (!op_clobbers_all_guest_gprs(last_op)
                            || matches!(
                                last_op,
                                IrOp::Return { target }
                                    | IrOp::JumpIndirect { target }
                                    | IrOp::CallIndirect { target, .. }
                                    if target == d
                            ));
                    if last_ok_base {
                        for w_idx in (idx + 1)..=lu {
                            let IrOp::WriteGuestGpr { reg, src } = func.ops[w_idx] else {
                                continue;
                            };
                            if src != d {
                                continue;
                            }
                            let Some(g) = pinned_host_gpr(is_ppc32, reg.0) else {
                                continue;
                            };
                            if !is_ppc32 && g >= 15 {
                                continue;
                            }
                            if gpr_live_until[g as usize] > idx as u32 {
                                continue;
                            }
                            let mut ok = true;
                            for j in (idx + 1)..w_idx {
                                let jop = func.ops[j];
                                if op_clobbers_guest_gpr(jop, g, is_ppc32)
                                    || matches!(jop, IrOp::ReadGuestGpr { reg: r2, .. } if pinned_host_gpr(is_ppc32, r2.0) == Some(g))
                                    || op_observes_guest_state_for_coalesce(jop, options.memory_mode)
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                for j in w_idx..lu {
                                    let jop = func.ops[j];
                                    if op_clobbers_guest_gpr(jop, g, is_ppc32)
                                        && !matches!(jop, IrOp::WriteGuestGpr { reg: r2, src } if pinned_host_gpr(is_ppc32, r2.0) == Some(g) && src == d)
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                sc.vloc[di] = VLoc::GuestGpr(g);
                                gpr_live_until[g as usize] =
                                    gpr_live_until[g as usize].max(lu as u32);
                                sc.gpr_intervals[g as usize].push((idx as u32, lu as u32));
                                coalesced = true;
                                break;
                            }
                        }
                    }
                    if coalesced {
                        continue;
                    }
                }

                // 2) Multi-use destination coalescing into a pinned guest single FP reg (`s0..s31`).
                if !is_ppc32 && short_local && can_coalesce_fp_s_dst(op) {
                    let mut coalesced = false;
                    let last_op = func.ops[lu];
                    let last_ok = !op_clobbers_all_guest_gprs(last_op)
                        && !matches!(last_op, IrOp::ArmVfpVectorGuard { .. });
                    if last_ok {
                        for w_idx in (idx + 1)..=lu {
                            let IrOp::WriteGuestFp { reg, src, double: false } = func.ops[w_idx]
                            else {
                                continue;
                            };
                            if src != d || reg >= 32 || fp_live_until[reg as usize] > idx as u32 {
                                continue;
                            }
                            let mut ok = true;
                            for j in (idx + 1)..w_idx {
                                let jop = func.ops[j];
                                if op_clobbers_guest_fp(jop, reg, false)
                                    || matches!(jop, IrOp::ReadGuestFp { reg: r2, double: d2, .. } if fp_regs_overlap(reg, false, r2, d2))
                                    || op_observes_guest_state_for_coalesce(jop, options.memory_mode)
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                for j in w_idx..lu {
                                    let jop = func.ops[j];
                                    if op_clobbers_guest_fp(jop, reg, false)
                                        && !matches!(jop, IrOp::WriteGuestFp { reg: r2, src, double: false } if r2 == reg && src == d)
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                sc.vloc[di] = VLoc::GuestFpS(reg);
                                fp_live_until[reg as usize] =
                                    fp_live_until[reg as usize].max(lu as u32);
                                coalesced = true;
                                break;
                            }
                        }
                    }
                    if coalesced {
                        continue;
                    }
                }

                // 3) Single-use `Return`/`JumpIndirect` coalescing directly into `w15`.
                if !is_ppc32
                    && sc.use_count[di] == 1
                    && short_local
                    && can_coalesce_gpr_dst(op)
                    && gpr_live_until[15] <= idx as u32
                    && matches!(
                        func.ops[lu],
                        IrOp::Return { target } | IrOp::JumpIndirect { target } if target == d
                    )
                {
                    let mut ok = true;
                    for j in (idx + 1)..lu {
                        let jop = func.ops[j];
                        if op_clobbers_guest_gpr(jop, 15, false)
                            || matches!(jop, IrOp::ReadGuestGpr { reg: r2, .. } if r2.0 == 15)
                            || op_observes_guest_state_for_coalesce(jop, options.memory_mode)
                        {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        sc.vloc[di] = VLoc::GuestGpr(15);
                        gpr_live_until[15] = gpr_live_until[15].max(lu as u32);
                        sc.gpr_intervals[15].push((idx as u32, lu as u32));
                        continue;
                    }
                }

                if short_local
                    && (can_coalesce_gpr_dst(op)
                        || matches!(op, IrOp::ReadGuestGpr { reg, .. } if pinned_host_gpr(is_ppc32, reg.0).is_some() || reg.0 < 16))
                {
                    sc.pending_temps.push((idx as u32, lu as u32, d));
                } else {
                    any_spills_needed = true;
                }
            }
        }

        // Phase 2: descending-`lu` best-fit dead-guest-GPR borrowing and `TempGpr` allocation.
        sc.pending_temps
            .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for pi in 0..sc.pending_temps.len() {
            let (idx_u32, lu_u32, d) = sc.pending_temps[pi];
            let idx = idx_u32 as usize;
            let lu = lu_u32 as usize;
            let di = d.index();
            let op = func.ops[idx];

            // 3.5) Best-fit borrow of a pinned guest GPR (ARM32 `w0..w14`, PPC32 `w0..w15`)
            //      that is dead across `idx + 1 ..= lu`, picking the earliest-overwritten
            //      candidate with `nw >= lu`.
            if can_coalesce_gpr_dst(op) && sc.dead_gpr_after[idx] != 0 {
                let last_op = func.ops[lu];
                let last_ok_base = !matches!(last_op, IrOp::ArmMediaParallel { .. })
                    && (!op_clobbers_all_guest_gprs(last_op)
                        || matches!(
                            last_op,
                            IrOp::Return { target }
                                | IrOp::JumpIndirect { target }
                                | IrOp::CallIndirect { target, .. }
                                if target == d
                        ));
                if last_ok_base {
                    let dead = sc.dead_gpr_after[idx];
                    let next_writes = &sc.block_next_gpr_write[idx - start];
                    let g_lim = if is_ppc32 { 16u8 } else { 15u8 };
                    let mut best: Option<(u32, u8)> = None;
                    for g in 0u8..g_lim {
                        if (dead & (1u16 << g)) == 0 {
                            continue;
                        }
                        let nw = next_writes[g as usize];
                        if nw < lu_u32
                            || intervals_overlap(&sc.gpr_intervals[g as usize], idx_u32, lu_u32)
                        {
                            continue;
                        }
                        if best.is_none_or(|(best_nw, _)| nw < best_nw) {
                            best = Some((nw, g));
                        }
                    }
                    if let Some((_, g)) = best {
                        sc.vloc[di] = VLoc::GuestGpr(g);
                        sc.gpr_intervals[g as usize].push((idx_u32, lu_u32));
                        continue;
                    }
                }
            }

            // 4) Block-local scratch GPR allocation (`w25`, `w26`, `w27`) for ARM32 and PPC32.
            if !is_generic || is_ppc32 {
                let def_clob = op_clobbers_temp_mask(op, options) | sc.span_clobber_mask[idx];
                let mut picked = None;
                for (ti, &t_reg) in [25u8, 26, 27].iter().enumerate() {
                    let bit = 1u8 << ti;
                    if (def_clob & bit) != 0
                        || intervals_overlap(&sc.temp_intervals[ti], idx_u32, lu_u32)
                    {
                        continue;
                    }
                    let mut ok = true;
                    let mut j = idx + 1;
                    while j <= lu {
                        if t_reg == 27 {
                            let pg = sc.op_page_group[j];
                            if pg != NO_PAGE_GROUP {
                                let info = func.page_groups[pg as usize];
                                let g_end = sc.page_group_ends[pg as usize] as usize;
                                let min0_ok = info.min_disp == 0;
                                let bounded_ok = lu <= g_end
                                    && (j..=g_end).all(|k| {
                                        let kop = func.ops[k];
                                        match kop {
                                            IrOp::Load { .. } | IrOp::LoadFp { .. } => true,
                                            IrOp::Store { src, .. }
                                            | IrOp::StoreFp { src, .. } => src != d,
                                            _ => !kop.use_vregs().contains(&d),
                                        }
                                    });
                                if info.base == d && (min0_ok || bounded_ok) {
                                    j = g_end + 1;
                                    continue;
                                }
                                ok = false;
                                break;
                            }
                        }
                        if ((op_clobbers_temp_mask(func.ops[j], options)
                            | sc.span_clobber_mask[j])
                            & bit)
                            != 0
                        {
                            ok = false;
                            break;
                        }
                        j += 1;
                    }
                    if ok {
                        picked = Some((ti, t_reg));
                        break;
                    }
                }
                if let Some((ti, t_reg)) = picked {
                    sc.vloc[di] = VLoc::TempGpr(t_reg);
                    sc.temp_intervals[ti].push((idx_u32, lu_u32));
                    continue;
                }
            }

            any_spills_needed = true;
        }

        // Phase 3: reusable block-local stack spill slots (only if anything remained unassigned).
        if any_spills_needed {
            for idx in start..end {
                let mut rel = sc.live_release_head[idx];
                while rel != NO_IDX {
                    let next_rel = sc.live_release_next[rel as usize];
                    if let VLoc::Spill(slot) = sc.vloc[rel as usize] {
                        sc.free_slots.push(slot);
                    }
                    rel = next_rel;
                }
                sc.live_release_head[idx] = NO_IDX;

                if sc.fused_skip[idx] {
                    continue;
                }
                let op = func.ops[idx];
                if matches!(op, IrOp::Nop) {
                    continue;
                }
                for d in op.def_vregs() {
                    if d.is_none() {
                        continue;
                    }
                    let di = d.index();
                    if !matches!(sc.vloc[di], VLoc::Unassigned) || sc.use_count[di] == 0 {
                        continue;
                    }
                    let lu = sc.last_use_idx[di] as usize;
                    let slot = sc.free_slots.pop().unwrap_or_else(|| {
                        let s = next_spill;
                        next_spill += 1;
                        s
                    });
                    sc.vloc[di] = VLoc::Spill(slot);
                    let release_at = lu.saturating_add(1);
                    if release_at < end {
                        sc.live_release_next[di] = sc.live_release_head[release_at];
                        sc.live_release_head[release_at] = di as u32;
                    }
                }
            }
        }
    }

    next_spill
}

#[inline]
fn intervals_overlap(list: &[(u32, u32)], start: u32, end: u32) -> bool {
    list.iter().any(|&(a, b)| a < end && start < b)
}

#[inline]
fn can_skip_logical_merge(set_flags: FlagMask, live_after: FlagMask) -> bool {
    !set_flags.contains(FlagMask::C)
        && !set_flags.contains(FlagMask::V)
        && (set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z))
        && live_after.remove(set_flags).is_empty()
}

/// Computes per-op live-out `NZCV` masks (mirroring `ir::opt::compute_flag_liveness`) so AArch64
/// can omit `mrs`/`msr nzcv` merges whenever omitted flags are dead after the instruction.
fn compute_live_flags_after(func: &IrFunction, options: CompileOptions, sc: &mut FnScratch) {
    let n = func.blocks.len();
    let nops = func.ops.len();
    sc.flag_live_in.clear();
    sc.flag_live_in.resize(n, FlagMask::NONE);
    sc.flag_live_out.clear();
    sc.flag_live_out.resize(n, FlagMask::NONE);
    sc.live_flags_after.clear();
    sc.live_flags_after.resize(nops, FlagMask::NZCV);

    let flags_read = |op: IrOp| -> FlagMask {
        if matches!(op, IrOp::Return { .. }) && !options.verify_return_pc {
            FlagMask::NONE
        } else {
            op.flags_read()
        }
    };

    let mut converged = false;
    for iter in 0..16 {
        let mut changed = false;
        let mut is_dag = true;
        for b_idx in (0..n).rev() {
            let start = func.blocks[b_idx].op_start as usize;
            let end = start + func.blocks[b_idx].op_len as usize;
            let last = func.ops[start..end].iter().rev().find(|op| !matches!(op, IrOp::Nop));
            let live_out = match last {
                Some(&IrOp::Branch { target_block }) => {
                    if (target_block as usize) <= b_idx {
                        is_dag = false;
                    }
                    sc.flag_live_in
                        .get(target_block as usize)
                        .copied()
                        .unwrap_or(FlagMask::NZCV)
                }
                Some(&IrOp::BranchCond { target_block, fallthrough_block, .. })
                | Some(&IrOp::BranchZero { target_block, fallthrough_block, .. }) => {
                    if (target_block as usize) <= b_idx || (fallthrough_block as usize) <= b_idx {
                        is_dag = false;
                    }
                    let t = sc
                        .flag_live_in
                        .get(target_block as usize)
                        .copied()
                        .unwrap_or(FlagMask::NZCV);
                    let f = sc
                        .flag_live_in
                        .get(fallthrough_block as usize)
                        .copied()
                        .unwrap_or(FlagMask::NZCV);
                    t.union(f)
                }
                Some(&IrOp::Return { .. }) if !options.verify_return_pc => FlagMask::NONE,
                _ => FlagMask::NZCV,
            };

            let mut live = live_out;
            for idx in (start..end).rev() {
                let op = func.ops[idx];
                if matches!(op, IrOp::Nop) {
                    continue;
                }
                live = live.remove(op.flags_written()).union(flags_read(op));
            }

            if sc.flag_live_out[b_idx] != live_out {
                sc.flag_live_out[b_idx] = live_out;
                changed = true;
            }
            if sc.flag_live_in[b_idx] != live {
                sc.flag_live_in[b_idx] = live;
                changed = true;
            }
        }
        if (iter == 0 && is_dag) || !changed {
            converged = true;
            break;
        }
    }

    if !converged {
        sc.flag_live_in.fill(FlagMask::NZCV);
        sc.flag_live_out.fill(FlagMask::NZCV);
        sc.live_flags_after.fill(FlagMask::NZCV);
        return;
    }

    for b_idx in 0..n {
        let start = func.blocks[b_idx].op_start as usize;
        let end = start + func.blocks[b_idx].op_len as usize;
        let mut live = sc.flag_live_out[b_idx];
        for idx in (start..end).rev() {
            sc.live_flags_after[idx] = live;
            let op = func.ops[idx];
            if matches!(op, IrOp::Nop) {
                continue;
            }
            live = live.remove(op.flags_written()).union(flags_read(op));
        }
    }
}

#[inline]
fn can_coalesce_gpr_dst(op: IrOp) -> bool {
    match op {
        IrOp::Copy { width, .. }
        | IrOp::Select { width, .. }
        | IrOp::Alu { width, .. }
        | IrOp::AluImm { width, .. }
        | IrOp::Shift { width, .. }
        | IrOp::ShiftImm { width, .. }
        | IrOp::ShiftCarry { width, .. }
        | IrOp::Rrx { width, .. }
        | IrOp::Clz { width, .. }
        | IrOp::Bswap { width, .. }
        | IrOp::Load { width, .. } => width != IrWidth::W64,
        IrOp::Extend { to, .. } => to != IrWidth::W64,
        IrOp::BitExtract { lsb, width, .. } | IrOp::BitInsert { lsb, width, .. } => {
            (lsb as u16 + width as u16) <= 32
        }
        IrOp::Rev16 { .. }
        | IrOp::RevSh { .. }
        | IrOp::Saturate { .. }
        | IrOp::Pkh { .. }
        | IrOp::LoadFusedAlu { .. }
        | IrOp::GprFromFp { double: false, .. }
        | IrOp::ReadGuestFlags { .. }
        | IrOp::ReadGuestQ { .. }
        | IrOp::ReadGuestGe { .. }
        | IrOp::ReadGuestTls { .. }
        | IrOp::ReadGuestFpscr { .. } => true,
        _ => false,
    }
}

#[inline]
fn can_coalesce_fp_s_dst(op: IrOp) -> bool {
    matches!(
        op,
        IrOp::LoadFp { double: false, .. }
            | IrOp::FpBin { double: false, .. }
            | IrOp::FpUnary { double: false, .. }
            | IrOp::FpMla { double: false, .. }
            | IrOp::FpCvt {
                kind: FpCvtKind::F64ToF32
                    | FpCvtKind::F32ToS32
                    | FpCvtKind::F32ToU32
                    | FpCvtKind::F64ToS32
                    | FpCvtKind::F64ToU32
                    | FpCvtKind::S32ToF32
                    | FpCvtKind::U32ToF32,
                ..
            }
            | IrOp::FpFromGpr { double: false, .. }
    )
}

// ---------------------------------------------------------------------------
// Per-function AArch64 emitter
// ---------------------------------------------------------------------------

struct IrA64Emitter<'a> {
    func: &'a IrFunction,
    options: CompileOptions,
    known_targets: &'a AddrBitSet,
    leaf_targets: &'a AddrBitSet,
    pure_return_targets: &'a AddrBitSet,
    allow_stale: bool,
    is_generic: bool,
    abi: ContextOffsets,
    used_vfp_mask: u32,
    ext_off: u32,
    extra_frame: u32,
    ext_cache: Option<HotRegCache>,
    sc: &'a mut FnScratch,
    epilogue_cbnz_untrampolined: usize,
    depth_overflow_untrampolined: usize,
    local_cond_untrampolined: usize,
    oldest_far_cond: Option<usize>,
    oldest_cold_tbnz: Option<usize>,
    oldest_cold_cbz: Option<usize>,
    cold_words_est: usize,
    /// True iff hardware `NZCV` holds authoritative guest flags; false iff `w23` holds newer flags.
    hw_nzcv_valid: bool,
    /// True iff `ctx.thumb` may differ from `cur_block`'s `thumb` mode inside this block.
    thumb_dirty: bool,
    /// Alternating spilled FP scratch registers `(r0, r1, toggle)` saved in `[x19, #SCRATCH_FP]`.
    vmla_scratch: Option<(u8, Option<u8>, bool)>,
}

#[allow(clippy::too_many_arguments)]
fn emit_ir_function(
    func: &IrFunction,
    options: CompileOptions,
    known_targets: &AddrBitSet,
    leaf_targets: &AddrBitSet,
    pure_return_targets: &AddrBitSet,
    allow_stale: bool,
    is_generic: bool,
    ext_cfg: Option<RegCacheConfig>,
    abi: ContextOffsets,
    sc: &mut FnScratch,
) {
    sc.clear();
    let is_ppc32 = abi.guest_arch == GuestArch::Ppc32;
    let spill_slots = analyze_and_allocate_vregs(func, options, is_generic, is_ppc32, sc);
    let spill_bytes = spill_slots.saturating_mul(8);
    let ext_off = spill_bytes;
    let ext_bytes = if is_generic && !is_ppc32 { EXT_GPR_BYTES } else { 0 };
    let extra_frame = align16(spill_bytes.saturating_add(ext_bytes));
    sc.extra_frame = extra_frame;

    let n_blocks = func.blocks.len();
    sc.block_entry_words.resize(n_blocks, 0);
    sc.external_label_words.resize(n_blocks, 0);

    let used_vfp_mask = scan_ir_used_vfp_mask(func);
    let mut em = IrA64Emitter {
        func,
        options,
        known_targets,
        leaf_targets,
        pure_return_targets,
        allow_stale,
        is_generic,
        abi,
        used_vfp_mask,
        ext_off,
        extra_frame,
        ext_cache: ext_cfg.map(HotRegCache::new),
        sc,
        epilogue_cbnz_untrampolined: 0,
        depth_overflow_untrampolined: 0,
        local_cond_untrampolined: 0,
        oldest_far_cond: None,
        oldest_cold_tbnz: None,
        oldest_cold_cbz: None,
        cold_words_est: 0,
        hw_nzcv_valid: true,
        thumb_dirty: false,
        vmla_scratch: None,
    };

    // Standard 16-byte prologue (`DirectCall` target).
    em.sc.buf.emit(a64::stp64_pre(29, 30, SP, -16));
    em.sc.buf.emit(a64::mov_sp(29, SP));

    // Entry body (`enter` / `DirectTailJump` / `IndirectJump` / `override_wrapper` target).
    em.sc.body_entry_word = em.sc.buf.pos() as u32;
    if em.extra_frame > 0 {
        em.emit_sub_sp(em.extra_frame);
        if em.is_generic && em.abi.sync_arm32_pins {
            em.emit_zero_ext_gprs();
        }
    }

    let entry_block = func
        .guest_to_block
        .iter()
        .find(|&&(pc, _)| pc == func.entry_guest_pc)
        .map(|&(_, b)| b)
        .unwrap_or(0);
    // When `entry_is_label && insns[0] != entry`, `lift.rs` emits block 0 as a synthetic
    // trampoline `[StaleCheck { guest_pc: entry }, Branch { target_block: entry_block }]`
    // omitted from `guest_to_block`. Fall through into block 0 when stale checks are active
    // so the `StaleCheck` is never skipped.
    let block0_has_stale_trampoline = em.allow_stale
        && em.options.emit_stale_checks
        && !func.blocks.is_empty()
        && {
            let b0 = func.blocks[0];
            let s0 = b0.op_start as usize;
            let e0 = s0 + b0.op_len as usize;
            b0.guest_pc == func.entry_guest_pc
                && matches!(
                    func.ops[s0..e0].iter().find(|op| !matches!(op, IrOp::Nop)),
                    Some(IrOp::StaleCheck { guest_pc }) if *guest_pc == func.entry_guest_pc
                )
        };
    if !func.blocks.is_empty() && entry_block != 0 && !block0_has_stale_trampoline {
        let p = em.sc.buf.emit(a64::nop());
        em.sc.local_patches.push(LocalBlockPatch {
            at_word: p,
            target_block: entry_block,
            kind: LocalPatchKind::Uncond,
            trampolined: false,
        });
    }

    // Emit each basic block.
    for b_idx in 0..n_blocks {
        let b = em.func.blocks[b_idx];
        em.flush_ext_cache_invalidate();
        em.restore_vmla_scratch();
        em.ensure_hw_flags();
        em.thumb_dirty = false;
        em.sc.block_entry_words[b_idx] = em.sc.buf.pos() as u32;

        let start = b.op_start as usize;
        let end = start + b.op_len as usize;
        let mut idx = start;
        type VmlaScratchState = (u8, Option<u8>);
        type PendingVfpGuard = (usize, usize, u32, u32, Option<VmlaScratchState>);
        let mut pending_vfp_guard: Option<PendingVfpGuard> = None; // (skip_end_idx, cbnz_patch, vec_start, vec_len, entry_vmla)
        let mut block_terminated = false;

        while idx < end {
            if em.sc.fused_skip[idx] {
                idx += 1;
                continue;
            }
            let op = em.func.ops[idx];
            if matches!(op, IrOp::Nop) {
                idx += 1;
                continue;
            }

            // Proactive flush inside giant blocks (only when no VFP guard span is open).
            if pending_vfp_guard.is_none() {
                let need_cold = em.should_flush_cold();
                let need_far = em.should_flush_far_branches();
                if need_cold || need_far {
                    em.flush_islands(true, need_cold, need_far.then_some(80_000));
                }
            }

            // Coalesced `PageTable` page_group emission.
            if let Some(pg) = page_group_id_of(op) {
                if pg != NO_PAGE_GROUP
                    && (pg as usize) < em.sc.page_group_ok.len()
                    && em.sc.page_group_ok[pg as usize]
                {
                    let g_end = em.sc.page_group_ends[pg as usize] as usize;
                    if pending_vfp_guard.is_none() && em.abi.sync_arm32_pins {
                        let pg_est = em.sc.page_group_cold_est[pg as usize];
                        let pg_hot_est = (g_end - idx + 1) * 6 + 16;
                        if em.should_flush_cold_for(pg_est + pg_hot_est) {
                            em.flush_islands(true, true, None);
                        }
                        em.flush_ext_cache_invalidate();
                        em.restore_vmla_scratch();
                        em.emit_page_group(idx, g_end, pg);
                        idx = g_end + 1;
                        if em.should_flush_cold() {
                            em.flush_islands(true, true, None);
                        }
                        continue;
                    }
                }
            }

            // Coalesced `Fastmem { mask: None }` burst emission.
            if pending_vfp_guard.is_none() && em.abi.sync_arm32_pins {
                let bid = em.sc.fastmem_burst_at[idx];
                if bid != NO_PAGE_GROUP {
                    let burst = em.sc.fastmem_bursts[bid as usize];
                    em.flush_ext_cache_invalidate();
                    em.restore_vmla_scratch();
                    em.emit_fastmem_burst(burst);
                    idx = burst.end_idx as usize + 1;
                    continue;
                }
            }

            // Start of a guarded (possibly coalesced) `ArmVfpVectorGuard` skip span.
            if let IrOp::ArmVfpVectorGuard { guest_pc, opcode } = op {
                if let Some((skip_end, vec_start, vec_len)) = em.sc.vfp_guard_skip[idx] {
                    if em.should_flush_cold_for(vec_len as usize * 10 + 16) {
                        em.flush_islands(true, true, None);
                    }
                    let entry_vmla = em.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
                    em.sc.buf.emit(a64::ldr64_uoff(16, 19, em.abi.ctx_fpscr));
                    em.sc.buf.emit(a64::ldr32_uoff(16, 16, 0));
                    em.sc.buf.emit(a64::ubfx32(16, 16, 16, 3));
                    let cbnz_patch = em.sc.buf.emit(a64::nop());
                    pending_vfp_guard = Some((skip_end, cbnz_patch, vec_start, vec_len, entry_vmla));
                } else {
                    em.emit_vfp_vector_guard_standalone(guest_pc, opcode);
                }
                idx += 1;
                continue;
            }

            let fused = em.sc.fused_shift[idx];
            let continues = em.emit_op(b_idx as u32, b.thumb, idx, op, fused);
            if !continues {
                block_terminated = true;
            }

            // Close active `ArmVfpVectorGuard` skip span after its scalar op run.
            if let Some((skip_end, cbnz_patch, vec_start, vec_len, entry_vmla)) = pending_vfp_guard {
                if idx == skip_end {
                    let resume_vmla = em.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
                    let resume_word = em.sc.buf.pos();
                    let kind = if vec_len == 1 {
                        ColdKind::VfpVector {
                            packed: em.sc.cold_vfp_vecs[vec_start as usize],
                        }
                    } else {
                        ColdKind::VfpVectorRun {
                            start: vec_start,
                            len: vec_len,
                        }
                    };
                    em.push_cold_stub(ColdStub {
                        branch_patch: Some((cbnz_patch, ColdBranchKind::Cbnz32(16))),
                        tbnz_patch: None,
                        fault_word: None,
                        preserve_temps: false,
                        resume_word,
                        addr_reg: None,
                        need_msr_nzcv: !em.hw_nzcv_valid,
                        entry_vmla,
                        resume_vmla,
                        kind,
                    });
                    pending_vfp_guard = None;
                }
            }

            idx += 1;
        }

        debug_assert!(pending_vfp_guard.is_none());
        em.flush_ext_cache_invalidate();
        em.restore_vmla_scratch();
        em.ensure_hw_flags();

        let need_cold = em.should_flush_cold();
        let need_far = em.should_flush_far_branches();
        if need_cold || need_far {
            em.flush_islands(!block_terminated, need_cold, need_far.then_some(80_000));
        }
    }

    // Flush any remaining cold stubs and far conditional branches.
    em.restore_vmla_scratch();
    em.ensure_hw_flags();
    let est_tail = 32
        + em.cold_words_est
        + em.sc.depth_overflow_patches.len() * 4
        + em.sc.epilogue_cbnz_patches.len()
        + em.sc.local_patches.len();
    let force_far = em
        .oldest_far_cond
        .is_some_and(|o| em.sc.buf.pos().saturating_add(est_tail).saturating_sub(o) >= 240_000);
    em.flush_islands(false, !em.sc.cold_stubs.is_empty(), force_far.then_some(0));

    // Cold stale-function check stub.
    if let Some((j_stale, resume_entry, entry_addr, f_idx)) = em.sc.stale_check {
        let here = em.sc.buf.pos();
        em.sc.buf.patch(j_stale, a64::b_rel(here as i32 - j_stale as i32));
        if f_idx <= 4095 {
            em.sc.buf.emit(a64::ldrb_uoff(16, 16, f_idx as u16));
        } else {
            em.sc.buf.mov_imm32(17, f_idx as u32);
            em.sc.buf.emit(a64::add64_uxtw(16, 16, 17, 0));
            em.sc.buf.emit(a64::ldrb_uoff(16, 16, 0));
        }
        let j_ok = em.sc.buf.pos();
        let d_ok = resume_entry as i32 - j_ok as i32;
        if (-0x3F_FFF..=0x3F_FFF).contains(&d_ok) {
            em.sc.buf.emit(a64::cbz32(16, d_ok));
        } else {
            em.sc.buf.emit(a64::cbnz32(16, 2));
            let b_pos = em.sc.buf.pos();
            em.sc.buf.emit(a64::b_rel(resume_entry as i32 - b_pos as i32));
        }
        if em.abi.sync_arm32_pins {
            em.sc.buf.mov_imm32(15, entry_addr);
        } else {
            em.sc.buf.mov_imm32(16, entry_addr);
            em.sc.buf.emit(a64::str32_uoff(16, 19, em.abi.pc_offset));
        }
        if em.abi.has_thumb {
            if func.entry_thumb {
                em.sc.buf.mov_imm32(16, 1);
                em.sc.buf.emit(a64::strb_uoff(16, 19, em.abi.ctx_thumb));
            } else {
                em.sc.buf.emit(a64::strb_uoff(ZR, 19, em.abi.ctx_thumb));
            }
        }
        em.sc.buf.mov_imm32(28, EXIT_UNWIND);
        em.emit_epilogue_jump();
    }

    // Cold depth-overflow stub.
    if !em.sc.depth_overflow_patches.is_empty() {
        em.sc.depth_overflow_patches.sort_unstable_by_key(|p| p.target);
        let mut tail_jumps = Vec::new();
        let mut i = 0usize;
        let len = em.sc.depth_overflow_patches.len();
        while i < len {
            let target = em.sc.depth_overflow_patches[i].target;
            let here = em.sc.buf.pos();
            while i < len && em.sc.depth_overflow_patches[i].target == target {
                let p = &em.sc.depth_overflow_patches[i];
                let delta = here as i32 - p.site as i32;
                if p.trampolined {
                    em.sc.buf.patch(p.site, a64::b_rel(delta));
                } else {
                    assert!(
                        (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                        "depth overflow cbnz displacement {delta} words exceeds ±1 MiB"
                    );
                    em.sc.buf.patch(p.site, a64::cbnz32(16, delta));
                }
                i += 1;
            }
            if em.abi.sync_arm32_pins {
                em.sc.buf.mov_imm32(15, target);
            } else {
                em.sc.buf.mov_imm32(16, target);
                em.sc.buf.emit(a64::str32_uoff(16, 19, em.abi.pc_offset));
            }
            if i < len {
                tail_jumps.push(em.sc.buf.emit(a64::nop()));
            }
        }
        let depth_tail = em.sc.buf.pos();
        for j in tail_jumps {
            em.sc.buf.patch(j, a64::b_rel(depth_tail as i32 - j as i32));
        }
        em.sc.buf.mov_imm32(28, EXIT_UNWIND);
    }

    // Shared function epilogue.
    let epilogue = em.sc.buf.pos();
    for &p in &em.sc.epilogue_patches {
        let delta = epilogue as i32 - p as i32;
        em.sc.buf.patch(p, a64::b_rel(delta));
    }
    for &(site, trampolined) in &em.sc.epilogue_cbnz_patches {
        if !trampolined {
            let delta = epilogue as i32 - site as i32;
            assert!(
                (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                "unwind check cbnz displacement {delta} words exceeds ±1 MiB"
            );
            em.sc.buf.patch(site, a64::cbnz32(28, delta));
        }
    }
    if em.extra_frame > 0 {
        em.sc.buf.emit(a64::mov_sp(SP, 29));
    }
    em.sc.buf.emit(a64::ldp64_post(29, 30, SP, 16));
    em.sc.buf.emit(a64::ret());

    // Emit external entry trampolines for non-entry resumable labels when `extra_frame > 0`.
    if em.extra_frame > 0 {
        for &(guest_addr, block_id) in &em.func.guest_to_block {
            if guest_addr == em.func.entry_guest_pc {
                em.sc.external_label_words[block_id as usize] = em.sc.body_entry_word;
            } else if let Some(&target_word) = em.sc.block_entry_words.get(block_id as usize) {
                if em.sc.external_label_words[block_id as usize] == 0 {
                    let tramp = em.sc.buf.pos() as u32;
                    em.emit_sub_sp(em.extra_frame);
                    if em.is_generic && em.abi.sync_arm32_pins {
                        em.emit_zero_ext_gprs();
                    }
                    let b_pos = em.sc.buf.pos();
                    em.sc.buf.emit(a64::b_rel(target_word as i32 - b_pos as i32));
                    em.sc.external_label_words[block_id as usize] = tramp;
                }
            }
        }
    } else {
        em.sc
            .external_label_words
            .copy_from_slice(&em.sc.block_entry_words);
    }

    // Patch all intra-function block branches (with ±1 MiB veneer fallback).
    for lp_idx in 0..em.sc.local_patches.len() {
        let lp = em.sc.local_patches[lp_idx];
        let target_word = em.sc.block_entry_words[lp.target_block as usize] as usize;
        let delta = target_word as i32 - lp.at_word as i32;
        match lp.kind.is_conditional() {
            None => em.sc.buf.patch(lp.at_word, a64::b_rel(delta)),
            Some(k) if (-0x3F_FFF..=0x3F_FFF).contains(&delta) => {
                em.sc.buf.patch(lp.at_word, k.encode(delta));
            }
            Some(k) => {
                let veneer = em.sc.buf.pos();
                let d1 = veneer as i32 - lp.at_word as i32;
                assert!(
                    (-0x3F_FFF..=0x3F_FFF).contains(&d1),
                    "local conditional veneer displacement {d1} words exceeds ±1 MiB"
                );
                em.sc.buf.patch(lp.at_word, k.encode(d1));
                let d2 = target_word as i32 - veneer as i32;
                em.sc.buf.emit(a64::b_rel(d2));
            }
        }
    }
}

#[inline]
fn page_group_id_of(op: IrOp) -> Option<u16> {
    match op {
        IrOp::Load { page_group, .. }
        | IrOp::Store { page_group, .. }
        | IrOp::LoadFp { page_group, .. }
        | IrOp::StoreFp { page_group, .. } => Some(page_group),
        _ => None,
    }
}

impl IrA64Emitter<'_> {
    // -----------------------------------------------------------------------
    // Frame, flag, and VFP scratch helpers
    // -----------------------------------------------------------------------

    fn emit_sub_sp(&mut self, bytes: u32) {
        debug_assert!(bytes.is_multiple_of(16));
        if let Some((imm12, sh12)) = encode_addsub_imm12(bytes) {
            self.sc.buf.emit(a64::sub64_imm(SP, SP, imm12, sh12));
        } else {
            self.sc.buf.mov_imm32(16, bytes);
            self.sc.buf.emit(sub64_sp_uxtx(SP, SP, 16));
        }
    }

    fn emit_zero_ext_gprs(&mut self) {
        // Zero all 48 extended guest GPR slots (192 bytes = 12 x 16-byte `stp xzr, xzr`).
        let base_off = self.ext_off;
        if base_off + EXT_GPR_BYTES <= 504 {
            for i in 0..12u32 {
                self.sc
                    .buf
                    .emit(a64::stp64_off(ZR, ZR, SP, (base_off + i * 16) as i16));
            }
        } else {
            self.sc.buf.mov_imm32(16, base_off);
            self.sc.buf.emit(add64_sp_uxtx(16, SP, 16));
            for i in 0..12u32 {
                self.sc
                    .buf
                    .emit(a64::stp64_off(ZR, ZR, 16, (i * 16) as i16));
            }
        }
    }

    fn emit_ldr_ext_gpr(&mut self, dst: u8, guest: GuestReg) {
        let off = self.ext_off + ((guest.0 - EXT_GPR_START) as u32) * 4;
        if off <= 16380 {
            self.sc.buf.emit(a64::ldr32_uoff(dst, SP, off as u16));
        } else {
            self.sc.buf.mov_imm32(17, off);
            self.sc.buf.emit(add64_sp_uxtx(17, SP, 17));
            self.sc.buf.emit(a64::ldr32_uoff(dst, 17, 0));
        }
    }

    fn emit_str_ext_gpr(&mut self, src: u8, guest: GuestReg) {
        let off = self.ext_off + ((guest.0 - EXT_GPR_START) as u32) * 4;
        if off <= 16380 {
            self.sc.buf.emit(a64::str32_uoff(src, SP, off as u16));
        } else {
            self.sc.buf.mov_imm32(17, off);
            self.sc.buf.emit(add64_sp_uxtx(17, SP, 17));
            self.sc.buf.emit(a64::str32_uoff(src, 17, 0));
        }
    }

    fn flush_ext_cache_invalidate(&mut self) {
        let Some(mut cache) = self.ext_cache.take() else {
            return;
        };
        let mut spills = [(GuestReg(0), 0u8); MAX_CACHE_SLOTS];
        let n = cache.invalidate_volatile(EXT_POOL_MASK, &mut spills);
        for &(guest, host) in &spills[..n] {
            self.emit_str_ext_gpr(host, guest);
        }
        self.ext_cache = Some(cache);
    }

    #[inline]
    fn ensure_hw_flags(&mut self) {
        if !self.hw_nzcv_valid {
            self.sc.buf.emit(a64::msr_nzcv(23));
            self.hw_nzcv_valid = true;
        }
    }

    #[inline]
    fn save_hw_flags_to_w23(&mut self) {
        if self.hw_nzcv_valid {
            self.sc.buf.emit(a64::mrs_nzcv(23));
        }
    }

    fn emit_and32_mask(&mut self, dst: u8, src: u8, mask: u32, scratch: u8) {
        if mask == u32::MAX {
            if dst != src {
                self.sc.buf.emit(a64::mov32(dst, src));
            }
        } else if mask == 0 {
            self.sc.buf.emit(a64::mov32(dst, ZR));
        } else if let Some(insn) = a64::and32_imm(dst, src, mask) {
            self.sc.buf.emit(insn);
        } else {
            debug_assert_ne!(scratch, src);
            self.sc.buf.mov_imm32(scratch, mask);
            self.sc.buf.emit(a64::and32_reg(dst, src, scratch, Shift::Lsl, 0));
        }
    }

    /// Updates requested `N`/`Z` bits (from hw `NZCV` set by a preceding `ands`) and optionally `C`
    /// (from `carry_reg` = `0`/`1`) in `w23`, preserving all unrequested bits.
    /// Call `save_hw_flags_to_w23()` BEFORE the `ands`.
    /// Clobbers `w16` (and `w17` for non-bitmask `keep_mask`s such as `0x5000_0000` / `0x9000_0000`).
    fn update_logical_flags(&mut self, set_flags: FlagMask, carry_reg: Option<u8>) {
        let want_n = set_flags.contains(FlagMask::N);
        let want_z = set_flags.contains(FlagMask::Z);
        let c_reg = if set_flags.contains(FlagMask::C) {
            carry_reg
        } else {
            None
        };
        let mut nz_mask = 0u32;
        if want_n {
            nz_mask |= 0x8000_0000;
        }
        if want_z {
            nz_mask |= 0x4000_0000;
        }
        let write_mask = nz_mask | if c_reg.is_some() { 0x2000_0000 } else { 0 };
        if write_mask == 0 {
            self.hw_nzcv_valid = false;
            return;
        }
        let keep_mask = 0xF000_0000 & !write_mask;
        debug_assert_ne!(c_reg, Some(16));
        debug_assert_ne!(c_reg, Some(17));
        if nz_mask != 0 {
            self.sc.buf.emit(a64::mrs_nzcv(16));
        }
        self.emit_and32_mask(23, 23, keep_mask, 17);
        if nz_mask == 0xC000_0000 {
            self.sc.buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 0));
        } else if nz_mask != 0 {
            self.sc.buf.emit(a64::and32_imm(16, 16, nz_mask).unwrap());
            self.sc.buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 0));
        }
        if let Some(cr) = c_reg {
            self.sc
                .buf
                .emit(a64::orr32_reg(23, 23, cr, Shift::Lsl, 29));
        }
        self.hw_nzcv_valid = false;
    }

    fn merge_arith_flags(&mut self, set_flags: FlagMask) {
        let mut write_mask = 0u32;
        if set_flags.contains(FlagMask::N) {
            write_mask |= 0x8000_0000;
        }
        if set_flags.contains(FlagMask::Z) {
            write_mask |= 0x4000_0000;
        }
        if set_flags.contains(FlagMask::C) {
            write_mask |= 0x2000_0000;
        }
        if set_flags.contains(FlagMask::V) {
            write_mask |= 0x1000_0000;
        }
        if write_mask == 0xF000_0000 {
            self.hw_nzcv_valid = true;
            return;
        }
        if write_mask == 0 {
            self.hw_nzcv_valid = false;
            return;
        }
        let keep_mask = 0xF000_0000 & !write_mask;
        self.sc.buf.emit(a64::mrs_nzcv(16));
        self.emit_and32_mask(23, 23, keep_mask, 17);
        self.emit_and32_mask(16, 16, write_mask, 17);
        self.sc
            .buf
            .emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 0));
        self.hw_nzcv_valid = false;
    }

    #[inline]
    fn update_logical_flags_live(
        &mut self,
        set_flags: FlagMask,
        carry_reg: Option<u8>,
        live_after: FlagMask,
    ) {
        if carry_reg.is_none() && can_skip_logical_merge(set_flags, live_after) {
            self.hw_nzcv_valid = true;
        } else {
            self.update_logical_flags(set_flags, carry_reg);
        }
    }

    #[inline]
    fn finish_arith_flags(&mut self, set_flags: FlagMask, live_after: FlagMask) {
        if !set_flags.is_empty() && !live_after.remove(set_flags).is_empty() {
            self.merge_arith_flags(set_flags);
        } else {
            self.hw_nzcv_valid = true;
        }
    }

    #[inline]
    fn ensure_vmla_scratch(&mut self) -> Option<u8> {
        if !self.abi.sync_arm32_pins {
            return None;
        }
        let (r0, r1, toggle) = match self.vmla_scratch {
            Some(state) => state,
            None => {
                let free = !self.used_vfp_mask;
                if free == 0 {
                    return None;
                }
                let r0 = (31 - free.leading_zeros()) as u8;
                let rem = free & !(1u32 << r0);
                let r1 = (rem != 0).then(|| (31 - rem.leading_zeros()) as u8);
                if let Some(r1) = r1 {
                    self.sc
                        .buf
                        .emit(a64::stp_s_off(r0, r1, 19, arm32_offsets::SCRATCH_FP));
                } else {
                    self.sc
                        .buf
                        .emit(a64::str_s_uoff(r0, 19, arm32_offsets::SCRATCH_FP as u16));
                }
                (r0, r1, false)
            }
        };
        if let Some(r1) = r1 {
            self.vmla_scratch = Some((r0, Some(r1), !toggle));
            Some(if toggle { r1 } else { r0 })
        } else {
            self.vmla_scratch = Some((r0, None, false));
            Some(r0)
        }
    }

    #[inline]
    fn emit_restore_vmla_pair(&mut self, pair: Option<(u8, Option<u8>)>) {
        if let Some((r0, r1)) = pair {
            if let Some(r1) = r1 {
                self.sc
                    .buf
                    .emit(a64::ldp_s_off(r0, r1, 19, arm32_offsets::SCRATCH_FP));
            } else {
                self.sc
                    .buf
                    .emit(a64::ldr_s_uoff(r0, 19, arm32_offsets::SCRATCH_FP as u16));
            }
        }
    }

    #[inline]
    fn emit_save_vmla_pair(&mut self, pair: Option<(u8, Option<u8>)>) {
        if let Some((r0, r1)) = pair {
            if let Some(r1) = r1 {
                self.sc
                    .buf
                    .emit(a64::stp_s_off(r0, r1, 19, arm32_offsets::SCRATCH_FP));
            } else {
                self.sc
                    .buf
                    .emit(a64::str_s_uoff(r0, 19, arm32_offsets::SCRATCH_FP as u16));
            }
        }
    }

    #[inline]
    fn emit_save_s30_s31(&mut self) {
        if self.abi.sync_arm32_pins {
            self.sc
                .buf
                .emit(a64::stp_s_off(30, 31, 19, arm32_offsets::SCRATCH_FP));
        }
    }

    #[inline]
    fn emit_restore_s30_s31(&mut self) {
        if self.abi.sync_arm32_pins {
            self.sc
                .buf
                .emit(a64::ldp_s_off(30, 31, 19, arm32_offsets::SCRATCH_FP));
        }
    }

    #[inline]
    fn restore_vmla_scratch(&mut self) {
        if let Some((r0, r1, _)) = self.vmla_scratch.take() {
            self.emit_restore_vmla_pair(Some((r0, r1)));
        }
    }

    #[inline]
    fn restore_vmla_if_uses_s(&mut self, s: u8) {
        if let Some((r0, r1, _)) = self.vmla_scratch {
            if s == r0 || r1 == Some(s) {
                self.restore_vmla_scratch();
            }
        }
    }

    // -----------------------------------------------------------------------
    // VReg load / store helpers
    // -----------------------------------------------------------------------

    #[inline]
    fn vloc(&self, v: VReg) -> VLoc {
        if v.is_none() {
            VLoc::Unassigned
        } else {
            self.sc.vloc[v.index()]
        }
    }

    fn emit_ldr_spill32(&mut self, dst: u8, slot: u32) {
        let off = slot.saturating_mul(8);
        if off <= 16380 {
            self.sc.buf.emit(a64::ldr32_uoff(dst, SP, off as u16));
        } else {
            self.sc.buf.mov_imm32(17, off);
            self.sc.buf.emit(add64_sp_uxtx(17, SP, 17));
            self.sc.buf.emit(a64::ldr32_uoff(dst, 17, 0));
        }
    }

    fn emit_str_spill32(&mut self, src: u8, slot: u32) {
        let off = slot.saturating_mul(8);
        if off <= 16380 {
            self.sc.buf.emit(a64::str32_uoff(src, SP, off as u16));
        } else {
            self.sc.buf.mov_imm32(17, off);
            self.sc.buf.emit(add64_sp_uxtx(17, SP, 17));
            self.sc.buf.emit(a64::str32_uoff(src, 17, 0));
        }
    }

    fn emit_ldr_spill64(&mut self, dst: u8, slot: u32) {
        let off = slot.saturating_mul(8);
        if off <= 32760 {
            self.sc.buf.emit(a64::ldr64_uoff(dst, SP, off as u16));
        } else {
            self.sc.buf.mov_imm32(17, off);
            self.sc.buf.emit(add64_sp_uxtx(17, SP, 17));
            self.sc.buf.emit(a64::ldr64_uoff(dst, 17, 0));
        }
    }

    fn emit_str_spill64(&mut self, src: u8, slot: u32) {
        let off = slot.saturating_mul(8);
        if off <= 32760 {
            self.sc.buf.emit(a64::str64_uoff(src, SP, off as u16));
        } else {
            self.sc.buf.mov_imm32(17, off);
            self.sc.buf.emit(add64_sp_uxtx(17, SP, 17));
            self.sc.buf.emit(a64::str64_uoff(src, 17, 0));
        }
    }

    fn emit_ldr_spill_s(&mut self, sd: u8, slot: u32) {
        let off = slot.saturating_mul(8);
        if off <= 16380 {
            self.sc.buf.emit(a64::ldr_s_uoff(sd, SP, off as u16));
        } else {
            self.sc.buf.mov_imm32(17, off);
            self.sc.buf.emit(add64_sp_uxtx(17, SP, 17));
            self.sc.buf.emit(a64::ldr_s_uoff(sd, 17, 0));
        }
    }

    fn emit_str_spill_s(&mut self, ss: u8, slot: u32) {
        let off = slot.saturating_mul(8);
        if off <= 16380 {
            self.sc.buf.emit(a64::str_s_uoff(ss, SP, off as u16));
        } else {
            self.sc.buf.mov_imm32(17, off);
            self.sc.buf.emit(add64_sp_uxtx(17, SP, 17));
            self.sc.buf.emit(a64::str_s_uoff(ss, 17, 0));
        }
    }

    /// Reads an integer `VReg` into a host register (returning the existing pinned register
    /// when already resident, otherwise loading into `scratch`).
    fn read_gpr32(&mut self, v: VReg, scratch: u8) -> u8 {
        match self.vloc(v) {
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) => g,
            VLoc::Const { val, .. } => {
                self.sc.buf.mov_imm32(scratch, val as u32);
                scratch
            }
            VLoc::Spill(slot) => {
                self.emit_ldr_spill32(scratch, slot);
                scratch
            }
            VLoc::GuestFpS(s) => {
                self.restore_vmla_if_uses_s(s);
                self.sc.buf.emit(a64::fmov_w_from_s(scratch, s));
                scratch
            }
            VLoc::GuestFpD(_) | VLoc::Unassigned => {
                self.sc.buf.mov_imm32(scratch, 0);
                scratch
            }
        }
    }

    fn read_gpr64(&mut self, v: VReg, scratch: u8) -> u8 {
        match self.vloc(v) {
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) => {
                self.sc.buf.emit(a64::mov32(scratch, g));
                scratch
            }
            VLoc::Const { val, width } => {
                self.sc.buf.mov_imm64(scratch, val & width.mask());
                scratch
            }
            VLoc::Spill(slot) => {
                self.emit_ldr_spill64(scratch, slot);
                scratch
            }
            VLoc::GuestFpS(s) => {
                self.restore_vmla_if_uses_s(s);
                self.sc.buf.emit(a64::fmov_w_from_s(scratch, s));
                scratch
            }
            VLoc::GuestFpD(_) | VLoc::Unassigned => {
                self.sc.buf.mov_imm64(scratch, 0);
                scratch
            }
        }
    }

    /// Returns `(dst_reg, needs_spill)` for writing a 32-bit result to `dst`.
    fn dst_gpr32(&self, dst: VReg, scratch: u8) -> (u8, Option<u32>) {
        match self.vloc(dst) {
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) => (g, None),
            VLoc::Spill(slot) => (scratch, Some(slot)),
            _ => (scratch, None),
        }
    }

    fn commit_gpr32(&mut self, src_reg: u8, dst: VReg) {
        match self.vloc(dst) {
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) if src_reg != g => {
                self.sc.buf.emit(a64::mov32(g, src_reg));
            }
            VLoc::Spill(slot) => self.emit_str_spill32(src_reg, slot),
            _ => {}
        }
    }

    fn commit_gpr64(&mut self, src_reg: u8, dst: VReg) {
        match self.vloc(dst) {
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) if src_reg != g => {
                self.sc.buf.emit(a64::mov32(g, src_reg));
            }
            VLoc::Spill(slot) => self.emit_str_spill64(src_reg, slot),
            _ => {}
        }
    }

    fn commit_vloc32(&mut self, src_reg: u8, dst: VLoc) {
        match dst {
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) if src_reg != g => {
                self.sc.buf.emit(a64::mov32(g, src_reg));
            }
            VLoc::Spill(slot) => self.emit_str_spill32(src_reg, slot),
            VLoc::GuestFpS(s) => {
                self.restore_vmla_if_uses_s(s);
                self.sc.buf.emit(a64::fmov_s_from_w(s, src_reg));
            }
            _ => {}
        }
    }

    fn commit_vloc64(&mut self, src_reg: u8, dst: VLoc) {
        match dst {
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) if src_reg != g => {
                self.sc.buf.emit(a64::mov32(g, src_reg));
            }
            VLoc::Spill(slot) => self.emit_str_spill64(src_reg, slot),
            _ => {}
        }
    }

    /// Loads single-precision value bits into GPR `dst_w` without clobbering `s30`/`s31`.
    fn load_fp_s_bits(&mut self, v: VReg, dst_w: u8) {
        match self.vloc(v) {
            VLoc::GuestFpS(s) => {
                self.restore_vmla_if_uses_s(s);
                self.sc.buf.emit(a64::fmov_w_from_s(dst_w, s));
            }
            VLoc::Spill(slot) => self.emit_ldr_spill32(dst_w, slot),
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) => {
                if dst_w != g {
                    self.sc.buf.emit(a64::mov32(dst_w, g));
                }
            }
            VLoc::Const { val, .. } => self.sc.buf.mov_imm32(dst_w, val as u32),
            VLoc::GuestFpD(_) | VLoc::Unassigned => self.sc.buf.mov_imm32(dst_w, 0),
        }
    }

    /// Loads double-precision FP `VReg` into `d_dst` (`30` or `31`) while `s30, s31` are saved
    /// in `[x19, #SCRATCH_FP]`.
    fn load_fp_d_into(&mut self, d_dst: u8, v: VReg) {
        match self.vloc(v) {
            VLoc::GuestFpD(d_src) => {
                let lo_s = (d_src * 2) & 31;
                let hi_s = (d_src * 2 + 1) & 31;
                if lo_s == 30 {
                    self.sc
                        .buf
                        .emit(a64::ldp32_off(16, 17, 19, arm32_offsets::SCRATCH_FP));
                } else {
                    self.sc.buf.emit(a64::fmov_w_from_s(16, lo_s));
                    self.sc.buf.emit(a64::fmov_w_from_s(17, hi_s));
                }
                self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
                self.sc.buf.emit(a64::fmov_d_from_x(d_dst, 16));
            }
            VLoc::Spill(slot) => {
                self.emit_ldr_spill64(16, slot);
                self.sc.buf.emit(a64::fmov_d_from_x(d_dst, 16));
            }
            VLoc::Const { val, .. } => {
                self.sc.buf.mov_imm64(16, val);
                self.sc.buf.emit(a64::fmov_d_from_x(d_dst, 16));
            }
            _ => {
                self.sc.buf.emit(a64::fmov_d_from_x(d_dst, ZR));
            }
        }
    }

    fn store_fp_d_from(&mut self, dst: VReg, d_src: u8) {
        match self.vloc(dst) {
            VLoc::GuestFpD(d_dst) => {
                self.emit_store_guest_d(d_dst, d_src);
            }
            VLoc::Spill(slot) => {
                self.sc.buf.emit(a64::fmov_x_from_d(16, d_src));
                self.emit_str_spill64(16, slot);
            }
            _ => {}
        }
    }

    fn emit_load_guest_d(&mut self, d_dst: u8, d_src: u8) {
        let lo_s = (d_src * 2) & 31;
        let hi_s = (d_src * 2 + 1) & 31;
        if lo_s == 30 {
            self.sc
                .buf
                .emit(a64::ldp32_off(16, 17, 19, arm32_offsets::SCRATCH_FP));
        } else {
            self.sc.buf.emit(a64::fmov_w_from_s(16, lo_s));
            self.sc.buf.emit(a64::fmov_w_from_s(17, hi_s));
        }
        self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
        self.sc.buf.emit(a64::fmov_d_from_x(d_dst, 16));
    }

    fn emit_store_guest_d(&mut self, d_dst: u8, d_src: u8) {
        let lo_s = (d_dst * 2) & 31;
        let hi_s = (d_dst * 2 + 1) & 31;
        self.sc.buf.emit(a64::fmov_x_from_d(16, d_src));
        if lo_s == 30 {
            self.sc.buf.emit(a64::lsr64_imm(17, 16, 32));
            self.sc
                .buf
                .emit(a64::stp32_off(16, 17, 19, arm32_offsets::SCRATCH_FP));
        } else {
            self.sc.buf.emit(a64::fmov_s_from_w(lo_s, 16));
            self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
            self.sc.buf.emit(a64::fmov_s_from_w(hi_s, 16));
        }
    }

    // -----------------------------------------------------------------------
    // Stub calls, branches, cold islands, and range-safe trampolines
    // -----------------------------------------------------------------------

    #[inline]
    fn stub_call_raw(&mut self, id: StubId) {
        let at = self.sc.buf.emit(a64::nop());
        self.sc.relocs.push(Reloc {
            local_word: at as u32,
            kind: RelocKind::StubBl(id),
        });
    }

    #[inline]
    fn stub_call(&mut self, id: StubId) {
        self.ensure_hw_flags();
        self.stub_call_raw(id);
    }

    #[inline]
    fn stub_jump(&mut self, id: StubId) {
        self.ensure_hw_flags();
        let at = self.sc.buf.emit(a64::nop());
        self.sc.relocs.push(Reloc {
            local_word: at as u32,
            kind: RelocKind::StubB(id),
        });
    }

    #[inline]
    fn record_far_cond(&mut self, site: usize) {
        if self.oldest_far_cond.is_none_or(|o| site < o) {
            self.oldest_far_cond = Some(site);
        }
    }

    fn emit_epilogue_jump(&mut self) {
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        let p = self.sc.buf.emit(a64::nop());
        self.sc.epilogue_patches.push(p);
    }

    fn emit_check_unwind(&mut self) {
        self.ensure_hw_flags();
        let p = self.sc.buf.emit(a64::nop());
        self.record_far_cond(p);
        self.epilogue_cbnz_untrampolined += 1;
        self.sc.epilogue_cbnz_patches.push((p, false));
    }

    fn should_flush_cold_for(&self, extra_words: usize) -> bool {
        if self.sc.cold_stubs.is_empty() {
            return false;
        }
        let est = self.cold_words_est.saturating_add(extra_words);
        if est >= 5_000 {
            return true;
        }
        if let Some(first_tbnz) = self.oldest_cold_tbnz {
            if self.sc.buf.pos().saturating_sub(first_tbnz).saturating_add(est) >= 6_000 {
                return true;
            }
        }
        if let Some(first_cbz) = self.oldest_cold_cbz {
            if self.sc.buf.pos().saturating_sub(first_cbz).saturating_add(est) >= 200_000 {
                return true;
            }
        }
        false
    }

    fn should_flush_cold(&self) -> bool {
        self.should_flush_cold_for(0)
    }

    fn should_flush_far_branches(&self) -> bool {
        let Some(oldest) = self.oldest_far_cond else {
            return false;
        };
        let pending = self.depth_overflow_untrampolined
            + self.epilogue_cbnz_untrampolined
            + self.local_cond_untrampolined;
        self.sc.buf.pos().saturating_sub(oldest) + pending >= 180_000
    }

    fn push_cold_stub(&mut self, stub: ColdStub) {
        if let Some((br_w, _)) = stub.branch_patch {
            if self.oldest_cold_cbz.is_none() {
                self.oldest_cold_cbz = Some(br_w);
            }
        }
        if let Some((tbnz_w, _, _)) = stub.tbnz_patch {
            if self.oldest_cold_tbnz.is_none() {
                self.oldest_cold_tbnz = Some(tbnz_w);
            }
        }
        let vmla_ovh = (stub.entry_vmla.is_some() as usize)
            + (!matches!(stub.kind, ColdKind::BudgetExit { .. }) && stub.resume_vmla.is_some())
                as usize
            + (stub.addr_reg.is_some() as usize);
        let est = match stub.kind {
            ColdKind::PageGroupReplay { gid, .. } => {
                self.sc.page_group_cold_est[gid as usize] + vmla_ovh
            }
            ColdKind::BudgetExit { .. } => 8 + vmla_ovh,
            ColdKind::PsqLoadQuant { .. } | ColdKind::PsqStoreQuant { .. } => 4 + vmla_ovh,
            ColdKind::PsqStoreFault { .. } => 14 + vmla_ovh,
            ColdKind::VfpVector { .. } => 5 + vmla_ovh,
            ColdKind::VfpVectorRun { len, .. } => 2 + (len as usize) * 3 + vmla_ovh,
            ColdKind::Write { width: IrWidth::W64, .. } => 16 + vmla_ovh,
            ColdKind::WriteFp { double: true, .. } => 18 + vmla_ovh,
            ColdKind::Read { width: IrWidth::W64, .. }
            | ColdKind::ReadFp { double: true, .. } => 16 + vmla_ovh,
            _ => 8 + vmla_ovh,
        } + if stub.preserve_temps { 6 } else { 0 } + if stub.fault_word.is_some() { 2 } else { 0 };
        self.cold_words_est += est;
        self.sc.cold_stubs.push(stub);
    }

    fn flush_islands(&mut self, emit_skip: bool, flush_cold: bool, far_cutoff: Option<usize>) {
        let do_cold = flush_cold && !self.sc.cold_stubs.is_empty();
        let do_far = far_cutoff.is_some();
        if !do_cold && !do_far {
            return;
        }
        if do_cold {
            self.restore_vmla_scratch();
        }
        let skip_patch = if emit_skip {
            Some(self.sc.buf.emit(a64::nop()))
        } else {
            None
        };

        if do_cold {
            self.sc.tbnz_stubs.clear();
            self.sc.cbz_stubs.clear();
            for stub in self.sc.cold_stubs.drain(..) {
                if stub.tbnz_patch.is_some() {
                    self.sc.tbnz_stubs.push(stub);
                } else {
                    self.sc.cbz_stubs.push(stub);
                }
            }
            self.oldest_cold_tbnz = None;
            self.oldest_cold_cbz = None;
            self.cold_words_est = 0;

            let tbnz_len = self.sc.tbnz_stubs.len();
            let cbz_len = self.sc.cbz_stubs.len();
            for i in 0..(tbnz_len + cbz_len) {
                let stub = if i < tbnz_len {
                    self.sc.tbnz_stubs[i]
                } else {
                    self.sc.cbz_stubs[i - tbnz_len]
                };
            let here = self.sc.buf.pos();
            if let Some(fw) = stub.fault_word {
                self.sc
                    .fault_entries
                    .push(((fw * 4) as u32, (here * 4) as u32));
                // 8-byte cold-stub head: `FaultBackpatch` receives `cold_slow_pc = cold_fault_pc + 8`.
                self.sc.buf.emit(a64::mov64(17, 30));
                self.stub_call_raw(StubId::FaultBackpatch);
            }
            if let Some((br_patch, br_kind)) = stub.branch_patch {
                    let br_delta = here as i32 - br_patch as i32;
                    assert!(
                        (-0x3F_FFF..=0x3F_FFF).contains(&br_delta),
                        "cold branch displacement {br_delta} words exceeds ±1 MiB"
                    );
                    let insn = match br_kind {
                        ColdBranchKind::Cbz64(r) => a64::cbz64(r, br_delta),
                        ColdBranchKind::Cbnz32(r) => a64::cbnz32(r, br_delta),
                    };
                    self.sc.buf.patch(br_patch, insn);
                }
                if let Some((tbnz_patch, reg, bit)) = stub.tbnz_patch {
                    let tbnz_delta = here as i32 - tbnz_patch as i32;
                    assert!(
                        (-0x2000..0x2000).contains(&tbnz_delta),
                        "cold tbnz displacement {tbnz_delta} words exceeds ±32 KiB"
                    );
                    self.sc.buf.patch(tbnz_patch, a64::tbnz(reg, bit, tbnz_delta));
                }
                self.emit_restore_vmla_pair(stub.entry_vmla);
                if stub.need_msr_nzcv {
                    self.sc.buf.emit(a64::msr_nzcv(23));
                }
                if let Some(ar) = stub.addr_reg {
                    self.sc.buf.emit(a64::mov32(16, ar));
                }

                if stub.preserve_temps {
                    self.emit_fault_cold_stub(stub.kind);
                    self.emit_save_vmla_pair(stub.resume_vmla);
                    let j_back = self.sc.buf.pos();
                    self.sc
                        .buf
                        .emit(a64::b_rel(stub.resume_word as i32 - j_back as i32));
                    continue;
                }

                match stub.kind {
                    ColdKind::Read { dst, width, signed, big_endian } => {
                        self.emit_cold_read(dst, width, signed, big_endian);
                        self.emit_save_vmla_pair(stub.resume_vmla);
                    }
                    ColdKind::Write { src, width, big_endian } => {
                        self.emit_cold_write(src, width, big_endian);
                        self.emit_save_vmla_pair(stub.resume_vmla);
                    }
                    ColdKind::ReadFp { dst, double, big_endian } => {
                        self.emit_cold_read_fp(dst, double, big_endian);
                        self.emit_save_vmla_pair(stub.resume_vmla);
                    }
                    ColdKind::WriteFp { src, double, big_endian } => {
                        self.emit_cold_write_fp(src, double, big_endian);
                        self.emit_save_vmla_pair(stub.resume_vmla);
                    }
                    ColdKind::PsqLoadQuant { w, gqr_idx } => {
                        let gqr_off =
                            crate::arch::ppc32::abi::offsets::CTX_GQR0 + (gqr_idx as u16) * 4;
                        self.sc.buf.emit(a64::ldr32_uoff(17, 19, gqr_off));
                        self.sc.buf.mov_imm32(26, w as u32);
                        self.stub_call_raw(StubId::PsqLoadQuant);
                        self.emit_save_vmla_pair(stub.resume_vmla);
                    }
                    ColdKind::PsqStoreQuant { w, gqr_idx } => {
                        let gqr_off =
                            crate::arch::ppc32::abi::offsets::CTX_GQR0 + (gqr_idx as u16) * 4;
                        self.sc.buf.emit(a64::ldr32_uoff(17, 19, gqr_off));
                        self.sc.buf.mov_imm32(26, w as u32);
                        self.stub_call_raw(StubId::PsqStoreQuant);
                        self.emit_save_vmla_pair(stub.resume_vmla);
                    }
                    ColdKind::PsqStoreFault { .. } => {
                        unreachable!("PsqStoreFault is only emitted with preserve_temps=true");
                    }
                    ColdKind::PageGroupReplay { start_idx, end_idx, gid, end_hw_valid } => {
                        self.emit_page_group_cold_replay(
                            start_idx as usize,
                            end_idx as usize,
                            gid,
                            end_hw_valid,
                        );
                    }
                    ColdKind::VfpVector { packed } => {
                        self.sc.buf.mov_imm32(16, packed);
                        self.stub_call_raw(StubId::VfpVector);
                        self.emit_save_vmla_pair(stub.resume_vmla);
                    }
                    ColdKind::VfpVectorRun { start, len } => {
                        let s = start as usize;
                        let e = s + len as usize;
                        for vi in s..e {
                            let packed = self.sc.cold_vfp_vecs[vi];
                            self.sc.buf.mov_imm32(16, packed);
                            self.stub_call_raw(StubId::VfpVector);
                        }
                        self.emit_save_vmla_pair(stub.resume_vmla);
                    }
                    ColdKind::BudgetExit { guest_pc, count } => {
                        if count <= 0xFFF {
                            self.sc.buf.emit(a64::add64_imm(22, 22, count as u16, false));
                        } else {
                            self.sc.buf.mov_imm32(16, count);
                            self.sc.buf.emit(a64::add64_reg(22, 22, 16, Shift::Lsl, 0));
                        }
                        self.sc.buf.mov_imm32(16, guest_pc);
                        if self.abi.sync_arm32_pins {
                            self.sc.buf.mov_imm32(15, guest_pc);
                        } else {
                            self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                        }
                        self.sc.buf.mov_imm32(28, EXIT_BUDGET);
                        let p = self.sc.buf.emit(a64::nop());
                        self.sc.epilogue_patches.push(p);
                        continue;
                    }
                }
                let j_back = self.sc.buf.pos();
                self.sc
                    .buf
                    .emit(a64::b_rel(stub.resume_word as i32 - j_back as i32));
            }
            self.sc.tbnz_stubs.clear();
            self.sc.cbz_stubs.clear();
        }

        if let Some(cutoff) = far_cutoff {
            let mut next_oldest: Option<usize> = None;
            for p in self.sc.depth_overflow_patches.iter_mut() {
                if !p.trampolined {
                    if self.sc.buf.pos().saturating_sub(p.site) >= cutoff {
                        let tramp = self.sc.buf.emit(a64::nop());
                        let delta = tramp as i32 - p.site as i32;
                        assert!(
                            (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                            "depth overflow trampoline displacement {delta} words exceeds ±1 MiB"
                        );
                        self.sc.buf.patch(p.site, a64::cbnz32(16, delta));
                        p.site = tramp;
                        p.trampolined = true;
                        self.depth_overflow_untrampolined -= 1;
                    } else if next_oldest.is_none_or(|o| p.site < o) {
                        next_oldest = Some(p.site);
                    }
                }
            }
            for &mut (ref mut site, ref mut trampolined) in
                self.sc.epilogue_cbnz_patches.iter_mut()
            {
                if !*trampolined {
                    if self.sc.buf.pos().saturating_sub(*site) >= cutoff {
                        let tramp = self.sc.buf.emit(a64::nop());
                        let delta = tramp as i32 - *site as i32;
                        assert!(
                            (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                            "unwind check trampoline displacement {delta} words exceeds ±1 MiB"
                        );
                        self.sc.buf.patch(*site, a64::cbnz32(28, delta));
                        self.sc.epilogue_patches.push(tramp);
                        *site = tramp;
                        *trampolined = true;
                        self.epilogue_cbnz_untrampolined -= 1;
                    } else if next_oldest.is_none_or(|o| *site < o) {
                        next_oldest = Some(*site);
                    }
                }
            }
            for lp in self.sc.local_patches.iter_mut() {
                if let Some(k) = lp.kind.is_conditional() {
                    if !lp.trampolined {
                        if self.sc.buf.pos().saturating_sub(lp.at_word) >= cutoff {
                            let tramp = self.sc.buf.emit(a64::nop());
                            let delta = tramp as i32 - lp.at_word as i32;
                            assert!(
                                (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                                "local cond/cbz trampoline displacement {delta} words exceeds ±1 MiB"
                            );
                            self.sc.buf.patch(lp.at_word, k.encode(delta));
                            lp.at_word = tramp;
                            lp.kind = LocalPatchKind::Uncond;
                            lp.trampolined = true;
                            self.local_cond_untrampolined -= 1;
                        } else if next_oldest.is_none_or(|o| lp.at_word < o) {
                            next_oldest = Some(lp.at_word);
                        }
                    }
                }
            }
            self.oldest_far_cond = next_oldest;
        }

        if let Some(skip) = skip_patch {
            let after = self.sc.buf.pos();
            self.sc
                .buf
                .patch(skip, a64::b_rel(after as i32 - skip as i32));
        }
    }

    // -----------------------------------------------------------------------
    // Memory helpers (`Fastmem`, `PageTable`, `page_group`, cold replays)
    // -----------------------------------------------------------------------

    fn emit_mask_addr(&mut self, dst: u8, src: u8, mask: u32) {
        self.emit_and32_mask(dst, src, mask, 17);
    }

    fn emit_fault_cold_stub(&mut self, kind: ColdKind) {
        // Entry: w16 = exact original 32-bit guest addr; hw NZCV synced;
        // SP at exact function frame offset; x25, x26, x27 still live!
        let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
        match kind {
            ColdKind::Read { dst, width, signed, big_endian } => {
                let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                self.sc.buf.emit(a64::stp64_pre(25, 26, SP, -32));
                self.sc.buf.emit(a64::str64_uoff(27, SP, 16));
                match width {
                    IrWidth::W8 => {
                        self.stub_call_raw(StubId::SlowRead8);
                        if signed {
                            self.sc.buf.emit(a64::sxtb32(16, 26));
                        } else {
                            self.sc.buf.emit(a64::mov32(16, 26));
                        }
                    }
                    IrWidth::W16 => {
                        self.stub_call_raw(StubId::SlowRead16);
                        if need_swap {
                            self.sc.buf.emit(a64::rev16_32(16, 26));
                            self.sc.buf.emit(a64::uxth32(16, 16));
                        } else {
                            self.sc.buf.emit(a64::mov32(16, 26));
                        }
                        if signed {
                            self.sc.buf.emit(a64::sxth32(16, 16));
                        }
                    }
                    IrWidth::W32 => {
                        self.stub_call_raw(StubId::SlowRead32);
                        if need_swap {
                            self.sc.buf.emit(a64::rev32(16, 26));
                        } else {
                            self.sc.buf.emit(a64::mov32(16, 26));
                        }
                    }
                    IrWidth::W64 => {
                        self.sc.buf.emit(a64::mov32(27, 16));
                        self.stub_call_raw(StubId::SlowRead32);
                        self.sc.buf.emit(a64::mov32(25, 26));
                        self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
                        self.stub_call_raw(StubId::SlowRead32);
                        if is_ppc32 {
                            self.sc.buf.emit(a64::mov32(16, 26));
                            self.sc.buf.emit(a64::bfi64(16, 25, 32, 32));
                        } else {
                            self.sc.buf.emit(a64::mov32(16, 25));
                            self.sc.buf.emit(a64::bfi64(16, 26, 32, 32));
                        }
                        if need_swap {
                            self.sc.buf.emit(rev64(16, 16));
                        }
                    }
                }
                // Restore x25..x27 and original frame SP before committing `dst` (which may be a Spill or TempGpr).
                self.sc.buf.emit(a64::ldr64_uoff(27, SP, 16));
                self.sc.buf.emit(a64::ldp64_post(25, 26, SP, 32));
                if width == IrWidth::W64 {
                    self.commit_vloc64(16, dst);
                } else {
                    self.commit_vloc32(16, dst);
                }
            }
            ColdKind::ReadFp { dst, double, big_endian } => {
                let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                self.sc.buf.emit(a64::stp64_pre(25, 26, SP, -32));
                self.sc.buf.emit(a64::str64_uoff(27, SP, 16));
                if !double {
                    self.stub_call_raw(StubId::SlowRead32);
                    if need_swap {
                        self.sc.buf.emit(a64::rev32(16, 26));
                    } else {
                        self.sc.buf.emit(a64::mov32(16, 26));
                    }
                } else {
                    self.sc.buf.emit(a64::mov32(27, 16));
                    self.stub_call_raw(StubId::SlowRead32);
                    self.sc.buf.emit(a64::mov32(25, 26));
                    self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
                    self.stub_call_raw(StubId::SlowRead32);
                    if need_swap {
                        self.sc.buf.emit(a64::rev32(25, 25));
                        self.sc.buf.emit(a64::rev32(26, 26));
                    }
                    if is_ppc32 != need_swap {
                        self.sc.buf.emit(a64::mov32(16, 26));
                        self.sc.buf.emit(a64::bfi64(16, 25, 32, 32));
                    } else {
                        self.sc.buf.emit(a64::mov32(16, 25));
                        self.sc.buf.emit(a64::bfi64(16, 26, 32, 32));
                    }
                }
                self.sc.buf.emit(a64::ldr64_uoff(27, SP, 16));
                self.sc.buf.emit(a64::ldp64_post(25, 26, SP, 32));
                if !double {
                    match dst {
                        VLoc::GuestFpS(s) => {
                            self.sc.buf.emit(a64::fmov_s_from_w(s, 16));
                        }
                        VLoc::Spill(slot) => self.emit_str_spill32(16, slot),
                        _ => self.commit_vloc32(16, dst),
                    }
                } else {
                    match dst {
                        VLoc::GuestFpD(d) => {
                            self.sc.buf.emit(a64::fmov_s_from_w((d * 2) & 31, 16));
                            self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
                            self.sc.buf.emit(a64::fmov_s_from_w((d * 2 + 1) & 31, 16));
                        }
                        VLoc::Spill(slot) => self.emit_str_spill64(16, slot),
                        _ => {}
                    }
                }
            }
            ColdKind::Write { src, width, big_endian } => {
                let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                // Read `src` BEFORE touching SP or x25..x27 so Spill and TempGpr read cleanly.
                if width == IrWidth::W64 {
                    match src {
                        VLoc::Spill(slot) => self.emit_ldr_spill64(17, slot),
                        VLoc::Const { val, .. } => self.sc.buf.mov_imm64(17, val),
                        VLoc::GuestGpr(g) | VLoc::TempGpr(g) => {
                            self.sc.buf.emit(a64::mov64(17, g));
                        }
                        _ => self.sc.buf.mov_imm64(17, 0),
                    }
                } else {
                    match src {
                        VLoc::GuestGpr(g) | VLoc::TempGpr(g) => {
                            self.sc.buf.emit(a64::mov32(17, g));
                        }
                        VLoc::Const { val, .. } => self.sc.buf.mov_imm32(17, val as u32),
                        VLoc::Spill(slot) => self.emit_ldr_spill32(17, slot),
                        VLoc::GuestFpS(s) => {
                            self.sc.buf.emit(a64::fmov_w_from_s(17, s));
                        }
                        _ => self.sc.buf.mov_imm32(17, 0),
                    }
                }
                self.sc.buf.emit(a64::stp64_pre(25, 26, SP, -32));
                self.sc.buf.emit(a64::str64_uoff(27, SP, 16));
                match width {
                    IrWidth::W8 => {
                        self.sc.buf.emit(a64::mov32(26, 17));
                        self.stub_call_raw(StubId::SlowWrite8);
                    }
                    IrWidth::W16 => {
                        if need_swap {
                            self.sc.buf.emit(a64::rev16_32(26, 17));
                        } else {
                            self.sc.buf.emit(a64::mov32(26, 17));
                        }
                        self.stub_call_raw(StubId::SlowWrite16);
                    }
                    IrWidth::W32 => {
                        if need_swap {
                            self.sc.buf.emit(a64::rev32(26, 17));
                        } else {
                            self.sc.buf.emit(a64::mov32(26, 17));
                        }
                        self.stub_call_raw(StubId::SlowWrite32);
                    }
                    IrWidth::W64 => {
                        self.sc.buf.emit(a64::mov32(27, 16));
                        if need_swap {
                            self.sc.buf.emit(rev64(25, 17));
                        } else {
                            self.sc.buf.emit(a64::mov64(25, 17));
                        }
                        if is_ppc32 {
                            self.sc.buf.emit(a64::lsr64_imm(26, 25, 32));
                        } else {
                            self.sc.buf.emit(a64::mov32(26, 25));
                        }
                        self.stub_call_raw(StubId::SlowWrite32);
                        self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
                        if is_ppc32 {
                            self.sc.buf.emit(a64::mov32(26, 25));
                        } else {
                            self.sc.buf.emit(a64::lsr64_imm(26, 25, 32));
                        }
                        self.stub_call_raw(StubId::SlowWrite32);
                    }
                }
                self.sc.buf.emit(a64::ldr64_uoff(27, SP, 16));
                self.sc.buf.emit(a64::ldp64_post(25, 26, SP, 32));
            }
            ColdKind::WriteFp { src, double, big_endian } => {
                let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                let deferred_fp_d = if double {
                    match src {
                        VLoc::GuestFpD(d) => Some(d),
                        VLoc::Spill(slot) => {
                            self.emit_ldr_spill64(17, slot);
                            None
                        }
                        VLoc::Const { val, .. } => {
                            self.sc.buf.mov_imm64(17, val);
                            None
                        }
                        _ => {
                            self.sc.buf.mov_imm64(17, 0);
                            None
                        }
                    }
                } else {
                    match src {
                        VLoc::GuestFpS(s) => {
                            self.sc.buf.emit(a64::fmov_w_from_s(17, s));
                        }
                        VLoc::Spill(slot) => self.emit_ldr_spill32(17, slot),
                        VLoc::Const { val, .. } => self.sc.buf.mov_imm32(17, val as u32),
                        _ => self.sc.buf.mov_imm32(17, 0),
                    }
                    None
                };
                self.sc.buf.emit(a64::stp64_pre(25, 26, SP, -32));
                self.sc.buf.emit(a64::str64_uoff(27, SP, 16));
                if !double {
                    if need_swap {
                        self.sc.buf.emit(a64::rev32(26, 17));
                    } else {
                        self.sc.buf.emit(a64::mov32(26, 17));
                    }
                    self.stub_call_raw(StubId::SlowWrite32);
                } else {
                    self.sc.buf.emit(a64::mov32(27, 16));
                    if let Some(d) = deferred_fp_d {
                        self.sc.buf.emit(a64::fmov_w_from_s(26, (d * 2) & 31));
                        self.sc.buf.emit(a64::fmov_w_from_s(25, (d * 2 + 1) & 31));
                    } else {
                        self.sc.buf.emit(a64::mov32(26, 17));
                        self.sc.buf.emit(a64::lsr64_imm(25, 17, 32));
                    }
                    if need_swap {
                        self.sc.buf.emit(a64::rev32(26, 26));
                        self.sc.buf.emit(a64::rev32(25, 25));
                    }
                    if is_ppc32 != need_swap {
                        self.sc.buf.emit(a64::mov32(17, 26));
                        self.sc.buf.emit(a64::mov32(26, 25));
                        self.sc.buf.emit(a64::mov32(25, 17));
                    }
                    self.stub_call_raw(StubId::SlowWrite32);
                    self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
                    self.sc.buf.emit(a64::mov32(26, 25));
                    self.stub_call_raw(StubId::SlowWrite32);
                }
                self.sc.buf.emit(a64::ldr64_uoff(27, SP, 16));
                self.sc.buf.emit(a64::ldp64_post(25, 26, SP, 32));
            }
            ColdKind::PsqLoadQuant { w, gqr_idx } => {
                let gqr_off = crate::arch::ppc32::abi::offsets::CTX_GQR0 + (gqr_idx as u16) * 4;
                self.sc.buf.emit(a64::stp64_pre(25, 26, SP, -16));
                self.sc.buf.emit(a64::ldr32_uoff(17, 19, gqr_off));
                self.sc.buf.mov_imm32(26, w as u32);
                self.stub_call_raw(StubId::PsqLoadQuant);
                self.sc.buf.emit(a64::ldp64_post(25, 26, SP, 16));
            }
            ColdKind::PsqStoreFault { w } => {
                // x17 is NOT reliable here: the first-fault path enters via
                // `mov x17, x30; bl FaultBackpatch`, which clobbers it. s30/s31 hold the
                // host-endian f32 bits (FaultBackpatch preserves q0..q31).
                self.sc.buf.emit(a64::stp64_pre(25, 26, SP, -32));
                self.sc.buf.emit(a64::str64_uoff(27, SP, 16));
                if w {
                    self.sc.buf.emit(a64::fmov_w_from_s(26, 30));
                    self.stub_call_raw(StubId::SlowWrite32);
                } else {
                    self.sc.buf.emit(a64::mov32(27, 16));
                    self.sc.buf.emit(a64::fmov_w_from_s(25, 31));
                    self.sc.buf.emit(a64::fmov_w_from_s(26, 30));
                    self.stub_call_raw(StubId::SlowWrite32);
                    self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
                    self.sc.buf.emit(a64::mov32(26, 25));
                    self.stub_call_raw(StubId::SlowWrite32);
                }
                self.sc.buf.emit(a64::ldr64_uoff(27, SP, 16));
                self.sc.buf.emit(a64::ldp64_post(25, 26, SP, 32));
            }
            _ => unreachable!("preserve_temps is only set for FaultFastmem scalar/FP stubs"),
        }
    }

    fn emit_cold_read(&mut self, dst: VLoc, width: IrWidth, signed: bool, big_endian: bool) {
        // Input: w16 = guest address. `x27` preserved across `slow_read*`.
        // `Ppc32Host::{read16, read32}` transfer decoded host-endian values for BE guest memory.
        let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
        match width {
            IrWidth::W8 => {
                self.stub_call_raw(StubId::SlowRead8);
                if signed {
                    self.sc.buf.emit(a64::sxtb32(26, 26));
                }
                self.commit_vloc32(26, dst);
            }
            IrWidth::W16 => {
                self.stub_call_raw(StubId::SlowRead16);
                if need_swap {
                    self.sc.buf.emit(a64::rev16_32(26, 26));
                    self.sc.buf.emit(a64::uxth32(26, 26));
                }
                if signed {
                    self.sc.buf.emit(a64::sxth32(26, 26));
                }
                self.commit_vloc32(26, dst);
            }
            IrWidth::W32 => {
                self.stub_call_raw(StubId::SlowRead32);
                if need_swap {
                    self.sc.buf.emit(a64::rev32(26, 26));
                }
                self.commit_vloc32(26, dst);
            }
            IrWidth::W64 => {
                // Only single ungrouped accesses use this path (`w27` is free).
                // Push 16 bytes temporarily below `sp` (keeps `sp` 16-byte aligned and preserves spill slots).
                self.sc.buf.emit(a64::mov32(27, 16));
                self.stub_call_raw(StubId::SlowRead32);
                self.sc.buf.emit(a64::stp64_pre(26, ZR, SP, -16));
                self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
                self.stub_call_raw(StubId::SlowRead32);
                self.sc.buf.emit(a64::ldp64_post(16, ZR, SP, 16));
                if is_ppc32 {
                    self.sc.buf.emit(a64::mov32(25, 26));
                    self.sc.buf.emit(a64::bfi64(25, 16, 32, 32));
                } else {
                    self.sc.buf.emit(a64::mov32(25, 16));
                    self.sc.buf.emit(a64::bfi64(25, 26, 32, 32));
                }
                if need_swap {
                    self.sc.buf.emit(rev64(25, 25));
                }
                self.commit_vloc64(25, dst);
            }
        }
    }

    fn emit_cold_write(&mut self, src: VLoc, width: IrWidth, big_endian: bool) {
        let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
        let load_src32 = |em: &mut Self, dst: u8| match src {
            VLoc::GuestGpr(g) | VLoc::TempGpr(g) => {
                if dst != g {
                    em.sc.buf.emit(a64::mov32(dst, g));
                }
            }
            VLoc::Const { val, .. } => em.sc.buf.mov_imm32(dst, val as u32),
            VLoc::Spill(slot) => em.emit_ldr_spill32(dst, slot),
            VLoc::GuestFpS(s) => {
                em.sc.buf.emit(a64::fmov_w_from_s(dst, s));
            }
            _ => em.sc.buf.mov_imm32(dst, 0),
        };
        match width {
            IrWidth::W8 => {
                load_src32(self, 26);
                self.stub_call_raw(StubId::SlowWrite8);
            }
            IrWidth::W16 => {
                load_src32(self, 26);
                if need_swap {
                    self.sc.buf.emit(a64::rev16_32(26, 26));
                }
                self.stub_call_raw(StubId::SlowWrite16);
            }
            IrWidth::W32 => {
                load_src32(self, 26);
                if need_swap {
                    self.sc.buf.emit(a64::rev32(26, 26));
                }
                self.stub_call_raw(StubId::SlowWrite32);
            }
            IrWidth::W64 => {
                // Read `src` before saving `w16` into `w27` so `src == VLoc::TempGpr(27)` reads
                // the original value rather than the element address.
                match src {
                    VLoc::Spill(slot) => self.emit_ldr_spill64(25, slot),
                    VLoc::Const { val, .. } => self.sc.buf.mov_imm64(25, val),
                    VLoc::GuestGpr(g) | VLoc::TempGpr(g) => {
                        self.sc.buf.emit(a64::mov32(25, g));
                    }
                    _ => self.sc.buf.mov_imm64(25, 0),
                }
                self.sc.buf.emit(a64::mov32(27, 16));
                if need_swap {
                    self.sc.buf.emit(rev64(25, 25));
                }
                self.sc.buf.emit(a64::stp64_pre(25, ZR, SP, -16));
                if is_ppc32 {
                    self.sc.buf.emit(a64::lsr64_imm(26, 25, 32));
                } else {
                    self.sc.buf.emit(a64::mov32(26, 25));
                }
                self.stub_call_raw(StubId::SlowWrite32);
                self.sc.buf.emit(a64::ldp64_post(25, ZR, SP, 16));
                self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
                if is_ppc32 {
                    self.sc.buf.emit(a64::mov32(26, 25));
                } else {
                    self.sc.buf.emit(a64::lsr64_imm(26, 25, 32));
                }
                self.stub_call_raw(StubId::SlowWrite32);
            }
        }
    }

    fn emit_cold_read_fp(&mut self, dst: VLoc, double: bool, big_endian: bool) {
        let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
        if !double {
            self.stub_call_raw(StubId::SlowRead32);
            if need_swap {
                self.sc.buf.emit(a64::rev32(26, 26));
            }
            match dst {
                VLoc::GuestFpS(s) => {
                    self.sc.buf.emit(a64::fmov_s_from_w(s, 26));
                }
                VLoc::Spill(slot) => self.emit_str_spill32(26, slot),
                _ => {}
            }
        } else {
            // Preserve base address in `w27` (single ungrouped access).
            self.sc.buf.emit(a64::mov32(27, 16));
            self.stub_call_raw(StubId::SlowRead32);
            self.sc.buf.emit(a64::stp64_pre(26, ZR, SP, -16));
            self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
            self.stub_call_raw(StubId::SlowRead32);
            self.sc.buf.emit(a64::ldp64_post(16, ZR, SP, 16));
            if need_swap {
                self.sc.buf.emit(a64::rev32(16, 16));
                self.sc.buf.emit(a64::rev32(26, 26));
            }
            if is_ppc32 != need_swap {
                self.sc.buf.emit(a64::mov32(25, 26));
                self.sc.buf.emit(a64::mov32(26, 16));
            } else {
                self.sc.buf.emit(a64::mov32(25, 16));
            }
            match dst {
                VLoc::GuestFpD(d) => {
                    self.sc.buf.emit(a64::fmov_s_from_w((d * 2) & 31, 25));
                    self.sc.buf.emit(a64::fmov_s_from_w((d * 2 + 1) & 31, 26));
                }
                VLoc::Spill(slot) => {
                    self.sc.buf.emit(a64::bfi64(25, 26, 32, 32));
                    self.emit_str_spill64(25, slot);
                }
                _ => {}
            }
        }
    }

    fn emit_cold_write_fp(&mut self, src: VLoc, double: bool, big_endian: bool) {
        let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
        if !double {
            match src {
                VLoc::GuestFpS(s) => {
                    self.sc.buf.emit(a64::fmov_w_from_s(26, s));
                }
                VLoc::Spill(slot) => self.emit_ldr_spill32(26, slot),
                VLoc::Const { val, .. } => self.sc.buf.mov_imm32(26, val as u32),
                _ => self.sc.buf.mov_imm32(26, 0),
            };
            if need_swap {
                self.sc.buf.emit(a64::rev32(26, 26));
            }
            self.stub_call_raw(StubId::SlowWrite32);
        } else {
            self.sc.buf.emit(a64::mov32(27, 16));
            match src {
                VLoc::GuestFpD(d) => {
                    self.sc.buf.emit(a64::fmov_w_from_s(26, (d * 2) & 31));
                    self.sc.buf.emit(a64::fmov_w_from_s(25, (d * 2 + 1) & 31));
                }
                VLoc::Spill(slot) => {
                    self.emit_ldr_spill64(25, slot);
                    self.sc.buf.emit(a64::mov32(26, 25));
                    self.sc.buf.emit(a64::lsr64_imm(25, 25, 32));
                }
                VLoc::Const { val, .. } => {
                    self.sc.buf.mov_imm64(25, val);
                    self.sc.buf.emit(a64::mov32(26, 25));
                    self.sc.buf.emit(a64::lsr64_imm(25, 25, 32));
                }
                _ => {
                    self.sc.buf.mov_imm32(26, 0);
                    self.sc.buf.mov_imm32(25, 0);
                }
            }
            if need_swap {
                self.sc.buf.emit(a64::rev32(26, 26));
                self.sc.buf.emit(a64::rev32(25, 25));
            }
            if is_ppc32 != need_swap {
                self.sc.buf.emit(a64::stp64_pre(26, ZR, SP, -16));
                self.sc.buf.emit(a64::mov32(26, 25));
            } else {
                self.sc.buf.emit(a64::stp64_pre(25, ZR, SP, -16));
            }
            self.stub_call_raw(StubId::SlowWrite32);
            self.sc.buf.emit(a64::ldp64_post(26, ZR, SP, 16));
            self.sc.buf.emit(a64::add32_imm(16, 27, 4, false));
            self.stub_call_raw(StubId::SlowWrite32);
        }
    }

    fn emit_page_group_cold_replay(
        &mut self,
        start_idx: usize,
        end_idx: usize,
        gid: u16,
        end_hw_valid: bool,
    ) {
        let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
        let info = self.func.page_groups[gid as usize];
        let save_hw = self.hw_nzcv_valid;
        self.hw_nzcv_valid = true;

        // `w27` holds `first_addr = base.wrapping_add(info.min_disp as u32)` throughout,
        // preserved across every `slow_read*` / `slow_write*`.
        for idx in start_idx..=end_idx {
            if self.sc.fused_skip[idx] {
                continue;
            }
            let op = self.func.ops[idx];
            match op {
                IrOp::Load { dst, disp, width, signed, big_endian, .. } => {
                    let rel = (disp as i64 - info.min_disp as i64) as u16;
                    if rel == 0 {
                        self.sc.buf.emit(a64::mov32(16, 27));
                    } else {
                        self.sc.buf.emit(a64::add32_imm(16, 27, rel, false));
                    }
                    let dloc = self.vloc(dst);
                    if width == IrWidth::W64 {
                        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                        // Save element address `addr0` (w16) below `sp` while `x27` stays intact.
                        self.sc.buf.emit(a64::stp64_pre(16, ZR, SP, -16));
                        self.stub_call_raw(StubId::SlowRead32);
                        self.sc.buf.emit(a64::ldr32_uoff(16, SP, 0));
                        self.sc.buf.emit(a64::str64_uoff(26, SP, 0));
                        self.sc.buf.emit(a64::add32_imm(16, 16, 4, false));
                        self.stub_call_raw(StubId::SlowRead32);
                        self.sc.buf.emit(a64::ldp64_post(16, ZR, SP, 16));
                        if is_ppc32 {
                            self.sc.buf.emit(a64::mov32(25, 26));
                            self.sc.buf.emit(a64::bfi64(25, 16, 32, 32));
                        } else {
                            self.sc.buf.emit(a64::mov32(25, 16));
                            self.sc.buf.emit(a64::bfi64(25, 26, 32, 32));
                        }
                        if need_swap {
                            self.sc.buf.emit(rev64(25, 25));
                        }
                        self.commit_vloc64(25, dloc);
                    } else {
                        self.emit_cold_read(dloc, width, signed, big_endian);
                    }
                }
                IrOp::Store { src, disp, width, big_endian, .. } => {
                    let rel = (disp as i64 - info.min_disp as i64) as u16;
                    if rel == 0 {
                        self.sc.buf.emit(a64::mov32(16, 27));
                    } else {
                        self.sc.buf.emit(a64::add32_imm(16, 27, rel, false));
                    }
                    let sloc = self.vloc(src);
                    if width == IrWidth::W64 {
                        self.sc.buf.emit(a64::stp64_pre(27, ZR, SP, -16));
                        let sp_src = match sloc {
                            VLoc::Spill(s) => VLoc::Spill(s + 2), // adjusted by -16 push above
                            other => other,
                        };
                        self.emit_cold_write(sp_src, width, big_endian);
                        self.sc.buf.emit(a64::ldp64_post(27, ZR, SP, 16));
                    } else {
                        self.emit_cold_write(sloc, width, big_endian);
                    }
                }
                IrOp::LoadFp { dst, disp, double, big_endian, .. } => {
                    let rel = (disp as i64 - info.min_disp as i64) as u16;
                    if rel == 0 {
                        self.sc.buf.emit(a64::mov32(16, 27));
                    } else {
                        self.sc.buf.emit(a64::add32_imm(16, 27, rel, false));
                    }
                    let dloc = self.vloc(dst);
                    if double {
                        let need_swap = if is_ppc32 { !big_endian } else { big_endian };
                        // Save element address `addr0` (w16) below `sp` while `x27` stays intact.
                        self.sc.buf.emit(a64::stp64_pre(16, ZR, SP, -16));
                        self.stub_call_raw(StubId::SlowRead32);
                        self.sc.buf.emit(a64::ldr32_uoff(16, SP, 0));
                        self.sc.buf.emit(a64::str64_uoff(26, SP, 0));
                        self.sc.buf.emit(a64::add32_imm(16, 16, 4, false));
                        self.stub_call_raw(StubId::SlowRead32);
                        self.sc.buf.emit(a64::ldp64_post(16, ZR, SP, 16));
                        if need_swap {
                            self.sc.buf.emit(a64::rev32(16, 16));
                            self.sc.buf.emit(a64::rev32(26, 26));
                        }
                        if is_ppc32 != need_swap {
                            self.sc.buf.emit(a64::mov32(25, 26));
                            self.sc.buf.emit(a64::mov32(26, 16));
                        } else {
                            self.sc.buf.emit(a64::mov32(25, 16));
                        }
                        match dloc {
                            VLoc::GuestFpD(d) => {
                                self.sc.buf.emit(a64::fmov_s_from_w((d * 2) & 31, 25));
                                self.sc.buf.emit(a64::fmov_s_from_w((d * 2 + 1) & 31, 26));
                            }
                            VLoc::Spill(slot) => {
                                self.sc.buf.emit(a64::bfi64(25, 26, 32, 32));
                                self.emit_str_spill64(25, slot);
                            }
                            _ => {}
                        }
                    } else {
                        self.emit_cold_read_fp(dloc, false, big_endian);
                    }
                }
                IrOp::StoreFp { src, disp, double, big_endian, .. } => {
                    let rel = (disp as i64 - info.min_disp as i64) as u16;
                    if rel == 0 {
                        self.sc.buf.emit(a64::mov32(16, 27));
                    } else {
                        self.sc.buf.emit(a64::add32_imm(16, 27, rel, false));
                    }
                    let sloc = self.vloc(src);
                    if double {
                        self.sc.buf.emit(a64::stp64_pre(27, ZR, SP, -16));
                        let sp_src = match sloc {
                            VLoc::Spill(s) => VLoc::Spill(s + 2),
                            other => other,
                        };
                        self.emit_cold_write_fp(sp_src, true, big_endian);
                        self.sc.buf.emit(a64::ldp64_post(27, ZR, SP, 16));
                    } else {
                        self.emit_cold_write_fp(sloc, false, big_endian);
                    }
                }
                IrOp::ReadGuestGpr { dst, reg } => {
                    let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
                    if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                        self.commit_gpr32(h, dst);
                    } else {
                        self.sc
                            .buf
                            .emit(a64::ldr32_uoff(16, 19, self.abi.ctx_r0 + (reg.0 as u16) * 4));
                        self.commit_gpr32(16, dst);
                    }
                }
                IrOp::WriteGuestGpr { reg, src } => {
                    let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
                    if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                        if let VLoc::Const { val, .. } = self.vloc(src) {
                            self.sc.buf.mov_imm32(h, val as u32);
                        } else {
                            let r = self.read_gpr32(src, 16);
                            if r != h {
                                self.sc.buf.emit(a64::mov32(h, r));
                            }
                        }
                    } else {
                        let r = self.read_gpr32(src, 16);
                        self.sc
                            .buf
                            .emit(a64::str32_uoff(r, 19, self.abi.ctx_r0 + (reg.0 as u16) * 4));
                    }
                }
                IrOp::Copy { dst, src, width } => {
                    if width == IrWidth::W64 {
                        let r = self.read_gpr64(src, 16);
                        self.commit_gpr64(r, dst);
                    } else {
                        let r = self.read_gpr32(src, 16);
                        self.commit_gpr32(r, dst);
                    }
                }
                IrOp::ReadGuestFp { dst, reg, double } => {
                    if !double {
                        if let VLoc::Spill(slot) = self.vloc(dst) {
                            self.emit_str_spill_s(reg, slot);
                        }
                    } else if let VLoc::Spill(slot) = self.vloc(dst) {
                        self.sc.buf.emit(a64::fmov_w_from_s(16, (reg * 2) & 31));
                        self.sc.buf.emit(a64::fmov_w_from_s(17, (reg * 2 + 1) & 31));
                        self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
                        self.emit_str_spill64(16, slot);
                    }
                }
                IrOp::WriteGuestFp { reg, src, double } => {
                    if !double {
                        match self.vloc(src) {
                            VLoc::GuestFpS(s) => {
                                if s != reg {
                                    self.sc.buf.emit(a64::fmov_s(reg, s));
                                }
                            }
                            _ => {
                                self.load_fp_s_bits(src, 16);
                                self.sc.buf.emit(a64::fmov_s_from_w(reg, 16));
                            }
                        }
                    } else {
                        match self.vloc(src) {
                            VLoc::GuestFpD(d_src) if d_src != reg => {
                                let (dl, dh) = ((reg * 2) & 31, (reg * 2 + 1) & 31);
                                let (sl, sh) = ((d_src * 2) & 31, (d_src * 2 + 1) & 31);
                                self.sc.buf.emit(a64::fmov_w_from_s(16, sl));
                                self.sc.buf.emit(a64::fmov_w_from_s(17, sh));
                                self.sc.buf.emit(a64::fmov_s_from_w(dl, 16));
                                self.sc.buf.emit(a64::fmov_s_from_w(dh, 17));
                            }
                            VLoc::Spill(slot) => {
                                self.emit_ldr_spill64(16, slot);
                                self.sc.buf.emit(a64::fmov_s_from_w((reg * 2) & 31, 16));
                                self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
                                self.sc.buf.emit(a64::fmov_s_from_w((reg * 2 + 1) & 31, 16));
                            }
                            VLoc::Const { val, .. } => {
                                self.sc.buf.mov_imm64(16, val);
                                self.sc.buf.emit(a64::fmov_s_from_w((reg * 2) & 31, 16));
                                self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
                                self.sc.buf.emit(a64::fmov_s_from_w((reg * 2 + 1) & 31, 16));
                            }
                            _ => {}
                        }
                    }
                }
                IrOp::Alu { dst, op: aop, lhs, rhs, width, set_flags } => {
                    self.emit_alu(
                        dst,
                        aop,
                        lhs,
                        rhs,
                        width,
                        set_flags,
                        self.sc.fused_shift[idx],
                        self.sc.live_flags_after[idx],
                    );
                }
                IrOp::AluImm { dst, op: aop, lhs, imm, width, set_flags } => {
                    self.emit_alu_imm(
                        dst,
                        aop,
                        lhs,
                        imm,
                        width,
                        set_flags,
                        self.sc.live_flags_after[idx],
                    );
                }
                IrOp::ShiftImm { dst, kind, src, amount, width, set_flags } => {
                    self.emit_shift_imm(dst, kind, src, amount, width, set_flags);
                }
                IrOp::Const { .. } | IrOp::Nop => {}
                _ => unreachable!("validated page_group should not contain {:?}", op),
            }
        }

        if end_hw_valid {
            self.ensure_hw_flags();
        }
        self.hw_nzcv_valid = save_hw;
    }

    fn emit_page_group_load_single(
        &mut self,
        dst: VReg,
        rel_off: u16,
        width: IrWidth,
        signed: bool,
        big_endian: bool,
    ) {
        let (dreg_w, spill) = self.dst_gpr32(dst, 16);
        match width {
            IrWidth::W8 => {
                if signed {
                    self.sc.buf.emit(ldrsb32_uoff(dreg_w, 25, rel_off));
                } else {
                    self.sc.buf.emit(a64::ldrb_uoff(dreg_w, 25, rel_off));
                }
            }
            IrWidth::W16 => {
                if rel_off.is_multiple_of(2) && !big_endian {
                    if signed {
                        self.sc.buf.emit(ldrsh32_uoff(dreg_w, 25, rel_off));
                    } else {
                        self.sc.buf.emit(a64::ldrh_uoff(dreg_w, 25, rel_off));
                    }
                } else if rel_off.is_multiple_of(2) {
                    self.sc.buf.emit(a64::ldrh_uoff(dreg_w, 25, rel_off));
                    self.sc.buf.emit(a64::rev16_32(dreg_w, dreg_w));
                    if signed {
                        self.sc.buf.emit(a64::sxth32(dreg_w, dreg_w));
                    } else {
                        self.sc.buf.emit(a64::uxth32(dreg_w, dreg_w));
                    }
                } else {
                    self.sc.buf.mov_imm32(17, rel_off as u32);
                    if signed && !big_endian {
                        self.sc.buf.emit(a64::ldrsh32_reg_uxtw(dreg_w, 25, 17));
                    } else {
                        self.sc.buf.emit(a64::ldrh_reg_uxtw(dreg_w, 25, 17));
                        if big_endian {
                            self.sc.buf.emit(a64::rev16_32(dreg_w, dreg_w));
                            if signed {
                                self.sc.buf.emit(a64::sxth32(dreg_w, dreg_w));
                            } else {
                                self.sc.buf.emit(a64::uxth32(dreg_w, dreg_w));
                            }
                        }
                    }
                }
            }
            IrWidth::W32 => {
                if rel_off.is_multiple_of(4) {
                    self.sc.buf.emit(a64::ldr32_uoff(dreg_w, 25, rel_off));
                } else {
                    self.sc.buf.mov_imm32(17, rel_off as u32);
                    self.sc.buf.emit(a64::ldr32_reg_uxtw(dreg_w, 25, 17));
                }
                if big_endian {
                    self.sc.buf.emit(a64::rev32(dreg_w, dreg_w));
                }
            }
            IrWidth::W64 => {
                if rel_off.is_multiple_of(8) {
                    self.sc.buf.emit(a64::ldr64_uoff(16, 25, rel_off));
                } else {
                    self.sc.buf.mov_imm32(17, rel_off as u32);
                    self.sc.buf.emit(ldr64_reg_uxtw(16, 25, 17));
                }
                if big_endian {
                    self.sc.buf.emit(rev64(16, 16));
                }
                self.commit_gpr64(16, dst);
                return;
            }
        }
        if let Some(slot) = spill {
            self.emit_str_spill32(dreg_w, slot);
        }
    }

    fn emit_page_group_store_single(
        &mut self,
        src: VReg,
        rel_off: u16,
        width: IrWidth,
        big_endian: bool,
    ) {
        if width == IrWidth::W64 {
            let sr = self.read_gpr64(src, 16);
            if big_endian {
                self.sc.buf.emit(rev64(16, sr));
            }
            let val_r = if big_endian { 16 } else { sr };
            if rel_off.is_multiple_of(8) {
                self.sc.buf.emit(a64::str64_uoff(val_r, 25, rel_off));
            } else {
                self.sc.buf.mov_imm32(17, rel_off as u32);
                self.sc.buf.emit(str64_reg_uxtw(val_r, 25, 17));
            }
            return;
        }
        let mut sr = self.read_gpr32(src, 16);
        if big_endian && width == IrWidth::W16 {
            self.sc.buf.emit(a64::rev16_32(16, sr));
            sr = 16;
        } else if big_endian && width == IrWidth::W32 {
            self.sc.buf.emit(a64::rev32(16, sr));
            sr = 16;
        }
        match width {
            IrWidth::W8 => {
                self.sc.buf.emit(a64::strb_uoff(sr, 25, rel_off));
            }
            IrWidth::W16 => {
                if rel_off.is_multiple_of(2) {
                    self.sc.buf.emit(a64::strh_uoff(sr, 25, rel_off));
                } else {
                    self.sc.buf.mov_imm32(17, rel_off as u32);
                    self.sc.buf.emit(a64::strh_reg_uxtw(sr, 25, 17));
                }
            }
            IrWidth::W32 => {
                if rel_off.is_multiple_of(4) {
                    self.sc.buf.emit(a64::str32_uoff(sr, 25, rel_off));
                } else {
                    self.sc.buf.mov_imm32(17, rel_off as u32);
                    self.sc.buf.emit(a64::str32_reg_uxtw(sr, 25, 17));
                }
            }
            IrWidth::W64 => unreachable!(),
        }
    }

    fn emit_fastmem_burst(&mut self, burst: FastmemBurst) {
        let base_r = self.read_gpr32(burst.base, 16);
        if burst.min_disp == 0 {
            self.sc.buf.emit(a64::add64_uxtw(25, 20, base_r, 0));
        } else {
            self.sc
                .buf
                .add_const32(16, base_r, burst.min_disp as u32, 17);
            self.sc.buf.emit(a64::add64_uxtw(25, 20, 16, 0));
        }
        self.emit_burst_body(burst.start_idx as usize, burst.end_idx as usize, burst.min_disp);
    }

    fn emit_page_group(&mut self, start_idx: usize, end_idx: usize, gid: u16) {
        let info: PageGroupInfo = self.func.page_groups[gid as usize];
        let base_r = self.read_gpr32(info.base, 16);
        self.sc
            .buf
            .add_const32(27, base_r, info.min_disp as u32, 17);

        let pages_reg = if info.is_write { 21 } else { 20 };
        self.sc
            .buf
            .emit(a64::and32_imm(25, 27, 0xFFF).unwrap());
        self.sc
            .buf
            .emit(a64::add32_imm(17, 25, info.span - 1, false));
        let tbnz_patch = self.sc.buf.emit(a64::nop());
        self.sc.buf.emit(a64::lsr32_imm(17, 27, 12));
        self.sc.buf.emit(a64::ldr64_reg_lsl3(17, pages_reg, 17));
        let cbz_patch = self.sc.buf.emit(a64::nop());
        self.sc.buf.emit(a64::add64_uxtw(25, 17, 25, 0));

        self.emit_burst_body(start_idx, end_idx, info.min_disp);

        let resume_word = self.sc.buf.pos();
        self.push_cold_stub(ColdStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 17, 12)),
            fault_word: None,
            preserve_temps: false,
            resume_word,
            addr_reg: None,
            need_msr_nzcv: !self.hw_nzcv_valid,
            entry_vmla: None,
            resume_vmla: None,
            kind: ColdKind::PageGroupReplay {
                start_idx: start_idx as u32,
                end_idx: end_idx as u32,
                gid,
                end_hw_valid: self.hw_nzcv_valid,
            },
        });
    }

    fn emit_burst_body(&mut self, start_idx: usize, end_idx: usize, min_disp: i32) {
        // Fast path: emit directly from `[x25, #(disp - min_disp)]`, coalescing adjacent aligned
        // 32-bit loads/stores into `ldp`/`stp` when registers don't conflict.
        let mut idx = start_idx;
        while idx <= end_idx {
            if self.sc.fused_skip[idx] {
                idx += 1;
                continue;
            }
            let op = self.func.ops[idx];

            // Try `ldp` coalescing across two adjacent W32 loads (possibly separated by `Nop`,
            // `Const`, or a coalesced no-op `WriteGuestGpr` for the first load's destination).
            if let IrOp::Load {
                dst: d0,
                disp: disp0,
                width: IrWidth::W32,
                signed: false,
                big_endian: false,
                ..
            } = op
            {
                let rel0 = (disp0 as i64 - min_disp as i64) as u16;
                if rel0.is_multiple_of(4) && rel0 <= 252 {
                    let r0_opt = match self.vloc(d0) {
                        VLoc::GuestGpr(r) | VLoc::TempGpr(r) if r != 25 => Some(r),
                        _ => None,
                    };
                    if let Some(r0) = r0_opt {
                        let mut next_i = idx + 1;
                        while next_i <= end_idx {
                            match self.func.ops[next_i] {
                                IrOp::Nop | IrOp::Const { .. } => next_i += 1,
                                IrOp::WriteGuestGpr { reg, src }
                                    if src == d0
                                        && matches!(self.vloc(d0), VLoc::GuestGpr(g) if pinned_host_gpr(self.abi.guest_arch == GuestArch::Ppc32, reg.0) == Some(g)) =>
                                {
                                    next_i += 1;
                                }
                                _ => break,
                            }
                        }
                        if next_i <= end_idx {
                            if let IrOp::Load {
                                dst: d1,
                                disp: disp1,
                                width: IrWidth::W32,
                                signed: false,
                                big_endian: false,
                                ..
                            } = self.func.ops[next_i]
                            {
                                if disp0.checked_add(4) == Some(disp1) {
                                    let r1_opt = match self.vloc(d1) {
                                        VLoc::GuestGpr(r) | VLoc::TempGpr(r)
                                            if r != 25 && r != r0 =>
                                        {
                                            Some(r)
                                        }
                                        _ => None,
                                    };
                                    if let Some(r1) = r1_opt {
                                        self.sc
                                            .buf
                                            .emit(a64::ldp32_off(r0, r1, 25, rel0 as i16));
                                        idx = next_i + 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Try `stp` coalescing across two adjacent W32 stores (skipping intervening pure
            // `ReadGuestGpr` / `Const` / `Nop` ops, emitting any non-coalesced `ReadGuestGpr`s
            // before `stp` when they do not clobber `s0`).
            if let IrOp::Store {
                src: s0,
                disp: disp0,
                width: IrWidth::W32,
                big_endian: false,
                ..
            } = op
            {
                let rel0 = (disp0 as i64 - min_disp as i64) as u16;
                if rel0.is_multiple_of(4) && rel0 <= 252 {
                    let s0_loc = self.vloc(s0);
                    let mut next_i = idx + 1;
                    let mut clobbers_s0 = false;
                    while next_i <= end_idx {
                        match self.func.ops[next_i] {
                            IrOp::Nop | IrOp::Const { .. } => next_i += 1,
                            IrOp::ReadGuestGpr { dst, .. } => {
                                if self.vloc(dst) == s0_loc {
                                    clobbers_s0 = true;
                                    break;
                                }
                                next_i += 1;
                            }
                            _ => break,
                        }
                    }
                    if !clobbers_s0 && next_i <= end_idx {
                        if let IrOp::Store {
                            src: s1,
                            disp: disp1,
                            width: IrWidth::W32,
                            big_endian: false,
                            ..
                        } = self.func.ops[next_i]
                        {
                            if disp0.checked_add(4) == Some(disp1) {
                                for k in (idx + 1)..next_i {
                                    if let IrOp::ReadGuestGpr { dst, reg } = self.func.ops[k] {
                                        let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
                                        if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                                            self.commit_gpr32(h, dst);
                                        } else {
                                            self.sc.buf.emit(a64::ldr32_uoff(
                                                16,
                                                19,
                                                self.abi.ctx_r0 + (reg.0 as u16) * 4,
                                            ));
                                            self.commit_gpr32(16, dst);
                                        }
                                    }
                                }
                                let r0 = self.read_gpr32(s0, 16);
                                let r1 = self.read_gpr32(s1, 17);
                                self.sc
                                    .buf
                                    .emit(a64::stp32_off(r0, r1, 25, rel0 as i16));
                                idx = next_i + 1;
                                continue;
                            }
                        }
                    }
                }
            }

            // Try `ldp s` / `stp s` coalescing across two adjacent F32 FP loads/stores.
            if let IrOp::LoadFp {
                dst: d0,
                disp: disp0,
                double: false,
                big_endian: false,
                ..
            } = op
            {
                let rel0 = (disp0 as i64 - min_disp as i64) as u16;
                if rel0.is_multiple_of(4) && rel0 <= 252 {
                    if let VLoc::GuestFpS(s0) = self.vloc(d0) {
                        let mut next_i = idx + 1;
                        while next_i <= end_idx {
                            match self.func.ops[next_i] {
                                IrOp::Nop | IrOp::Const { .. } => next_i += 1,
                                IrOp::WriteGuestFp { reg, src, double: false }
                                    if src == d0 && reg == s0 =>
                                {
                                    next_i += 1;
                                }
                                _ => break,
                            }
                        }
                        if next_i <= end_idx {
                            if let IrOp::LoadFp {
                                dst: d1,
                                disp: disp1,
                                double: false,
                                big_endian: false,
                                ..
                            } = self.func.ops[next_i]
                            {
                                if disp0.checked_add(4) == Some(disp1) {
                                    if let VLoc::GuestFpS(s1) = self.vloc(d1) {
                                        if s0 != s1 {
                                            self.sc
                                                .buf
                                                .emit(a64::ldp_s_off(s0, s1, 25, rel0 as i16));
                                            idx = next_i + 1;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let IrOp::StoreFp {
                src: s0,
                disp: disp0,
                double: false,
                big_endian: false,
                ..
            } = op
            {
                let rel0 = (disp0 as i64 - min_disp as i64) as u16;
                if rel0.is_multiple_of(4) && rel0 <= 252 {
                    let s0_loc = self.vloc(s0);
                    let mut next_i = idx + 1;
                    let mut clobbers_s0 = false;
                    while next_i <= end_idx {
                        match self.func.ops[next_i] {
                            IrOp::Nop | IrOp::Const { .. } => next_i += 1,
                            IrOp::ReadGuestFp { dst, .. } => {
                                if self.vloc(dst) == s0_loc {
                                    clobbers_s0 = true;
                                    break;
                                }
                                next_i += 1;
                            }
                            _ => break,
                        }
                    }
                    if !clobbers_s0 && next_i <= end_idx {
                        if let IrOp::StoreFp {
                            src: s1,
                            disp: disp1,
                            double: false,
                            big_endian: false,
                            ..
                        } = self.func.ops[next_i]
                        {
                            if disp0.checked_add(4) == Some(disp1) {
                                let r0 = match s0_loc {
                                    VLoc::GuestFpS(s) => Some(s),
                                    _ => None,
                                };
                                let r1 = match self.vloc(s1) {
                                    VLoc::GuestFpS(s) => Some(s),
                                    _ => None,
                                };
                                if let (Some(fs0), Some(fs1)) = (r0, r1) {
                                    for k in (idx + 1)..next_i {
                                        if let IrOp::ReadGuestFp { dst, reg, double } =
                                            self.func.ops[k]
                                        {
                                            if !double {
                                                if let VLoc::Spill(slot) = self.vloc(dst) {
                                                    self.emit_str_spill_s(reg, slot);
                                                }
                                            } else if let VLoc::Spill(slot) = self.vloc(dst) {
                                                self.sc.buf.emit(a64::fmov_w_from_s(16, (reg * 2) & 31));
                                                self.sc
                                                    .buf
                                                    .emit(a64::fmov_w_from_s(17, (reg * 2 + 1) & 31));
                                                self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
                                                self.emit_str_spill64(16, slot);
                                            }
                                        }
                                    }
                                    self.sc
                                        .buf
                                        .emit(a64::stp_s_off(fs0, fs1, 25, rel0 as i16));
                                    idx = next_i + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Single element within the coalesced burst / page group.
            match op {
                IrOp::Load { dst, disp, width, signed, big_endian, .. } => {
                    let rel = (disp as i64 - min_disp as i64) as u16;
                    self.emit_page_group_load_single(dst, rel, width, signed, big_endian);
                }
                IrOp::Store { src, disp, width, big_endian, .. } => {
                    let rel = (disp as i64 - min_disp as i64) as u16;
                    self.emit_page_group_store_single(src, rel, width, big_endian);
                }
                IrOp::LoadFp { dst, disp, double, big_endian, .. } => {
                    let rel = (disp as i64 - min_disp as i64) as u16;
                    self.emit_page_group_load_fp(dst, rel, double, big_endian);
                }
                IrOp::StoreFp { src, disp, double, big_endian, .. } => {
                    let rel = (disp as i64 - min_disp as i64) as u16;
                    self.emit_page_group_store_fp(src, rel, double, big_endian);
                }
                IrOp::ReadGuestGpr { dst, reg } => {
                    let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
                    if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                        self.commit_gpr32(h, dst);
                    } else {
                        self.sc
                            .buf
                            .emit(a64::ldr32_uoff(16, 19, self.abi.ctx_r0 + (reg.0 as u16) * 4));
                        self.commit_gpr32(16, dst);
                    }
                }
                IrOp::WriteGuestGpr { reg, src } => {
                    let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
                    if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                        if let VLoc::Const { val, .. } = self.vloc(src) {
                            self.sc.buf.mov_imm32(h, val as u32);
                        } else {
                            let r = self.read_gpr32(src, 16);
                            if r != h {
                                self.sc.buf.emit(a64::mov32(h, r));
                            }
                        }
                    } else {
                        let r = self.read_gpr32(src, 16);
                        self.sc
                            .buf
                            .emit(a64::str32_uoff(r, 19, self.abi.ctx_r0 + (reg.0 as u16) * 4));
                    }
                }
                IrOp::Copy { dst, src, width } => {
                    if width == IrWidth::W64 {
                        let r = self.read_gpr64(src, 16);
                        self.commit_gpr64(r, dst);
                    } else {
                        let r = self.read_gpr32(src, 16);
                        self.commit_gpr32(r, dst);
                    }
                }
                IrOp::ReadGuestFp { dst, reg, double } => {
                    if !double {
                        if let VLoc::Spill(slot) = self.vloc(dst) {
                            self.emit_str_spill_s(reg, slot);
                        }
                    } else if let VLoc::Spill(slot) = self.vloc(dst) {
                        self.sc.buf.emit(a64::fmov_w_from_s(16, (reg * 2) & 31));
                        self.sc.buf.emit(a64::fmov_w_from_s(17, (reg * 2 + 1) & 31));
                        self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
                        self.emit_str_spill64(16, slot);
                    }
                }
                IrOp::WriteGuestFp { reg, src, double } => {
                    if !double {
                        match self.vloc(src) {
                            VLoc::GuestFpS(s) => {
                                if s != reg {
                                    self.sc.buf.emit(a64::fmov_s(reg, s));
                                }
                            }
                            _ => {
                                self.load_fp_s_bits(src, 16);
                                self.sc.buf.emit(a64::fmov_s_from_w(reg, 16));
                            }
                        }
                    } else {
                        match self.vloc(src) {
                            VLoc::GuestFpD(d_src) if d_src != reg => {
                                let (dl, dh) = ((reg * 2) & 31, (reg * 2 + 1) & 31);
                                let (sl, sh) = ((d_src * 2) & 31, (d_src * 2 + 1) & 31);
                                self.sc.buf.emit(a64::fmov_w_from_s(16, sl));
                                self.sc.buf.emit(a64::fmov_w_from_s(17, sh));
                                self.sc.buf.emit(a64::fmov_s_from_w(dl, 16));
                                self.sc.buf.emit(a64::fmov_s_from_w(dh, 17));
                            }
                            VLoc::Spill(slot) => {
                                self.emit_ldr_spill64(16, slot);
                                self.sc.buf.emit(a64::fmov_s_from_w((reg * 2) & 31, 16));
                                self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
                                self.sc.buf.emit(a64::fmov_s_from_w((reg * 2 + 1) & 31, 16));
                            }
                            VLoc::Const { val, .. } => {
                                self.sc.buf.mov_imm64(16, val);
                                self.sc.buf.emit(a64::fmov_s_from_w((reg * 2) & 31, 16));
                                self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
                                self.sc.buf.emit(a64::fmov_s_from_w((reg * 2 + 1) & 31, 16));
                            }
                            _ => {}
                        }
                    }
                }
                IrOp::Alu { dst, op: aop, lhs, rhs, width, set_flags } => {
                    self.emit_alu(
                        dst,
                        aop,
                        lhs,
                        rhs,
                        width,
                        set_flags,
                        self.sc.fused_shift[idx],
                        self.sc.live_flags_after[idx],
                    );
                }
                IrOp::AluImm { dst, op: aop, lhs, imm, width, set_flags } => {
                    self.emit_alu_imm(
                        dst,
                        aop,
                        lhs,
                        imm,
                        width,
                        set_flags,
                        self.sc.live_flags_after[idx],
                    );
                }
                IrOp::ShiftImm { dst, kind, src, amount, width, set_flags } => {
                    self.emit_shift_imm(dst, kind, src, amount, width, set_flags);
                }
                IrOp::Const { .. } | IrOp::Nop => {}
                _ => unreachable!("validated burst/page_group should not contain {:?}", op),
            }
            idx += 1;
        }
    }

    fn emit_page_group_load_fp(&mut self, dst: VReg, rel_off: u16, double: bool, big_endian: bool) {
        if !double {
            match self.vloc(dst) {
                VLoc::GuestFpS(sd) if !big_endian => {
                    if rel_off.is_multiple_of(4) {
                        self.sc.buf.emit(a64::ldr_s_uoff(sd, 25, rel_off));
                    } else {
                        self.sc.buf.mov_imm32(17, rel_off as u32);
                        self.sc.buf.emit(a64::ldr_s_reg_uxtw(sd, 25, 17));
                    }
                }
                dloc => {
                    if rel_off.is_multiple_of(4) {
                        self.sc.buf.emit(a64::ldr32_uoff(16, 25, rel_off));
                    } else {
                        self.sc.buf.mov_imm32(17, rel_off as u32);
                        self.sc.buf.emit(a64::ldr32_reg_uxtw(16, 25, 17));
                    }
                    if big_endian {
                        self.sc.buf.emit(a64::rev32(16, 16));
                    }
                    self.commit_vloc32(16, dloc);
                }
            }
        } else {
            if rel_off.is_multiple_of(4) {
                self.sc.buf.emit(a64::ldr32_uoff(16, 25, rel_off));
                self.sc.buf.emit(a64::ldr32_uoff(17, 25, rel_off + 4));
            } else {
                self.sc.buf.mov_imm32(17, rel_off as u32);
                self.sc.buf.emit(a64::ldr32_reg_uxtw(16, 25, 17));
                self.sc.buf.mov_imm32(17, (rel_off + 4) as u32);
                self.sc.buf.emit(a64::ldr32_reg_uxtw(17, 25, 17));
            }
            if big_endian {
                self.sc.buf.emit(a64::rev32(16, 16));
                self.sc.buf.emit(a64::rev32(17, 17));
                match self.vloc(dst) {
                    VLoc::GuestFpD(d) => {
                        self.sc.buf.emit(a64::fmov_s_from_w((d * 2) & 31, 17));
                        self.sc.buf.emit(a64::fmov_s_from_w((d * 2 + 1) & 31, 16));
                    }
                    VLoc::Spill(slot) => {
                        self.sc.buf.emit(a64::bfi64(17, 16, 32, 32));
                        self.emit_str_spill64(17, slot);
                    }
                    _ => {}
                }
            } else {
                match self.vloc(dst) {
                    VLoc::GuestFpD(d) => {
                        self.sc.buf.emit(a64::fmov_s_from_w((d * 2) & 31, 16));
                        self.sc.buf.emit(a64::fmov_s_from_w((d * 2 + 1) & 31, 17));
                    }
                    VLoc::Spill(slot) => {
                        self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
                        self.emit_str_spill64(16, slot);
                    }
                    _ => {}
                }
            }
        }
    }

    fn emit_page_group_store_fp(&mut self, src: VReg, rel_off: u16, double: bool, big_endian: bool) {
        if !double {
            match self.vloc(src) {
                VLoc::GuestFpS(sn) if !big_endian => {
                    if rel_off.is_multiple_of(4) {
                        self.sc.buf.emit(a64::str_s_uoff(sn, 25, rel_off));
                    } else {
                        self.sc.buf.mov_imm32(17, rel_off as u32);
                        self.sc.buf.emit(a64::str_s_reg_uxtw(sn, 25, 17));
                    }
                }
                _ => {
                    let sr = self.read_gpr32(src, 16);
                    if big_endian {
                        self.sc.buf.emit(a64::rev32(16, sr));
                    }
                    let vr = if big_endian { 16 } else { sr };
                    if rel_off.is_multiple_of(4) {
                        self.sc.buf.emit(a64::str32_uoff(vr, 25, rel_off));
                    } else {
                        self.sc.buf.mov_imm32(17, rel_off as u32);
                        self.sc.buf.emit(a64::str32_reg_uxtw(vr, 25, 17));
                    }
                }
            }
        } else {
            let (lo_r, hi_r) = match self.vloc(src) {
                VLoc::GuestFpD(d) => {
                    self.sc.buf.emit(a64::fmov_w_from_s(16, (d * 2) & 31));
                    self.sc.buf.emit(a64::fmov_w_from_s(17, (d * 2 + 1) & 31));
                    (16, 17)
                }
                VLoc::Spill(slot) => {
                    self.emit_ldr_spill64(16, slot);
                    self.sc.buf.emit(a64::lsr64_imm(17, 16, 32));
                    (16, 17)
                }
                VLoc::Const { val, .. } => {
                    self.sc.buf.mov_imm32(16, val as u32);
                    self.sc.buf.mov_imm32(17, (val >> 32) as u32);
                    (16, 17)
                }
                _ => {
                    self.sc.buf.mov_imm32(16, 0);
                    self.sc.buf.mov_imm32(17, 0);
                    (16, 17)
                }
            };
            let (w0, w1) = if big_endian {
                self.sc.buf.emit(a64::rev32(lo_r, lo_r));
                self.sc.buf.emit(a64::rev32(hi_r, hi_r));
                (hi_r, lo_r)
            } else {
                (lo_r, hi_r)
            };
            if rel_off.is_multiple_of(4) {
                self.sc.buf.emit(a64::str32_uoff(w0, 25, rel_off));
                self.sc.buf.emit(a64::str32_uoff(w1, 25, rel_off + 4));
            } else {
                self.sc.buf.emit(a64::add64_imm(26, 25, rel_off, false));
                self.sc.buf.emit(a64::str32_uoff(w0, 26, 0));
                self.sc.buf.emit(a64::str32_uoff(w1, 26, 4));
            }
        }
    }

    fn emit_load_single(
        &mut self,
        dst: VReg,
        base: VReg,
        disp: i32,
        width: IrWidth,
        signed: bool,
        big_endian: bool,
    ) {
        let base_r = self.read_gpr32(base, 16);
        let addr_r = if disp == 0 {
            base_r
        } else {
            self.sc.buf.add_const32(16, base_r, disp as u32, 17);
            16
        };

        let fm_mask = match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => Some(mask),
            MemoryMode::FaultFastmem => Some(None),
            MemoryMode::PageTable => None,
        };
        let is_fault = self.options.memory_mode == MemoryMode::FaultFastmem;
        if let Some(mask) = fm_mask {
            let idx_reg = match mask {
                None => addr_r,
                Some(m) => {
                    self.emit_mask_addr(25, addr_r, m);
                    25
                }
            };
            let dloc = self.vloc(dst);
            let fw = self.sc.buf.pos();
            match width {
                IrWidth::W8 => {
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    if signed {
                        self.sc.buf.emit(a64::ldrsb32_reg_uxtw(d, 20, idx_reg));
                    } else {
                        self.sc.buf.emit(a64::ldrb_reg_uxtw(d, 20, idx_reg));
                    }
                    if let Some(s) = spill {
                        self.emit_str_spill32(d, s);
                    }
                }
                IrWidth::W16 => {
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    if signed && !big_endian {
                        self.sc.buf.emit(a64::ldrsh32_reg_uxtw(d, 20, idx_reg));
                    } else {
                        self.sc.buf.emit(a64::ldrh_reg_uxtw(d, 20, idx_reg));
                        if big_endian {
                            self.sc.buf.emit(a64::rev16_32(d, d));
                            if signed {
                                self.sc.buf.emit(a64::sxth32(d, d));
                            } else {
                                self.sc.buf.emit(a64::uxth32(d, d));
                            }
                        }
                    }
                    if let Some(s) = spill {
                        self.emit_str_spill32(d, s);
                    }
                }
                IrWidth::W32 => {
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    self.sc.buf.emit(a64::ldr32_reg_uxtw(d, 20, idx_reg));
                    if big_endian {
                        self.sc.buf.emit(a64::rev32(d, d));
                    }
                    if let Some(s) = spill {
                        self.emit_str_spill32(d, s);
                    }
                }
                IrWidth::W64 => {
                    self.sc.buf.emit(ldr64_reg_uxtw(16, 20, idx_reg));
                    if big_endian {
                        self.sc.buf.emit(rev64(16, 16));
                    }
                    self.commit_gpr64(16, dst);
                }
            }
            if is_fault {
                let resume_word = self.sc.buf.pos();
                let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
                self.push_cold_stub(ColdStub {
                    branch_patch: None,
                    tbnz_patch: None,
                    fault_word: Some(fw),
                    preserve_temps: true,
                    resume_word,
                    addr_reg: (idx_reg != 16).then_some(idx_reg),
                    need_msr_nzcv: !self.hw_nzcv_valid,
                    entry_vmla: vmla,
                    resume_vmla: vmla,
                    kind: ColdKind::Read {
                        dst: dloc,
                        width,
                        signed,
                        big_endian,
                    },
                });
            }
            return;
        }

        // `PageTable` single access.
        let (pt_addr, cold_addr_reg) = if addr_r < 16 || addr_r == 27 {
            (addr_r, Some(addr_r))
        } else {
            if addr_r != 16 {
                self.sc.buf.emit(a64::mov32(16, addr_r));
            }
            (16, None)
        };
        let bytes = width.bytes() as u16;
        self.sc.buf.emit(a64::lsr32_imm(17, pt_addr, 12));
        self.sc
            .buf
            .emit(a64::and32_imm(25, pt_addr, 0xFFF).unwrap());
        self.sc.buf.emit(a64::ldr64_reg_lsl3(17, 20, 17));
        let tbnz_patch = if bytes > 1 {
            self.sc
                .buf
                .emit(a64::add32_imm(26, 25, bytes - 1, false));
            Some((self.sc.buf.emit(a64::nop()), 26, 12))
        } else {
            None
        };
        let cbz_patch = self.sc.buf.emit(a64::nop());

        let dloc = self.vloc(dst);
        match width {
            IrWidth::W8 => {
                let (d, spill) = self.dst_gpr32(dst, 26);
                if signed {
                    self.sc.buf.emit(a64::ldrsb32_reg_uxtw(d, 17, 25));
                } else {
                    self.sc.buf.emit(a64::ldrb_reg_uxtw(d, 17, 25));
                }
                if let Some(s) = spill {
                    self.emit_str_spill32(d, s);
                }
            }
            IrWidth::W16 => {
                let (d, spill) = self.dst_gpr32(dst, 26);
                if signed && !big_endian {
                    self.sc.buf.emit(a64::ldrsh32_reg_uxtw(d, 17, 25));
                } else {
                    self.sc.buf.emit(a64::ldrh_reg_uxtw(d, 17, 25));
                    if big_endian {
                        self.sc.buf.emit(a64::rev16_32(d, d));
                        if signed {
                            self.sc.buf.emit(a64::sxth32(d, d));
                        } else {
                            self.sc.buf.emit(a64::uxth32(d, d));
                        }
                    }
                }
                if let Some(s) = spill {
                    self.emit_str_spill32(d, s);
                }
            }
            IrWidth::W32 => {
                let (d, spill) = self.dst_gpr32(dst, 26);
                self.sc.buf.emit(a64::ldr32_reg_uxtw(d, 17, 25));
                if big_endian {
                    self.sc.buf.emit(a64::rev32(d, d));
                }
                if let Some(s) = spill {
                    self.emit_str_spill32(d, s);
                }
            }
            IrWidth::W64 => {
                self.sc.buf.emit(ldr64_reg_uxtw(25, 17, 25));
                if big_endian {
                    self.sc.buf.emit(rev64(25, 25));
                }
                self.commit_gpr64(25, dst);
            }
        }
        let resume_word = self.sc.buf.pos();
        let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
        self.push_cold_stub(ColdStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch,
            fault_word: None,
            preserve_temps: false,
            resume_word,
            addr_reg: cold_addr_reg,
            need_msr_nzcv: !self.hw_nzcv_valid,
            entry_vmla: vmla,
            resume_vmla: vmla,
            kind: ColdKind::Read {
                dst: dloc,
                width,
                signed,
                big_endian,
            },
        });
    }

    fn emit_store_single(
        &mut self,
        base: VReg,
        disp: i32,
        src: VReg,
        width: IrWidth,
        big_endian: bool,
    ) {
        let base_r = self.read_gpr32(base, 16);
        let addr_r = if disp == 0 {
            base_r
        } else {
            self.sc.buf.add_const32(16, base_r, disp as u32, 17);
            16
        };

        let fm_mask = match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => Some(mask),
            MemoryMode::FaultFastmem => Some(None),
            MemoryMode::PageTable => None,
        };
        let is_fault = self.options.memory_mode == MemoryMode::FaultFastmem;
        if let Some(mask) = fm_mask {
            let idx_reg = match mask {
                None => addr_r,
                Some(m) => {
                    self.emit_mask_addr(25, addr_r, m);
                    25
                }
            };
            let sloc = self.vloc(src);
            let fw = if width == IrWidth::W64 {
                let sr = self.read_gpr64(src, 17);
                if big_endian {
                    self.sc.buf.emit(rev64(17, sr));
                }
                let vr = if big_endian { 17 } else { sr };
                let f = self.sc.buf.pos();
                self.sc.buf.emit(str64_reg_uxtw(vr, 20, idx_reg));
                f
            } else {
                let mut vr = self.read_gpr32(src, 17);
                if big_endian && width == IrWidth::W16 {
                    self.sc.buf.emit(a64::rev16_32(17, vr));
                    vr = 17;
                } else if big_endian && width == IrWidth::W32 {
                    self.sc.buf.emit(a64::rev32(17, vr));
                    vr = 17;
                }
                let f = self.sc.buf.pos();
                match width {
                    IrWidth::W8 => self.sc.buf.emit(a64::strb_reg_uxtw(vr, 20, idx_reg)),
                    IrWidth::W16 => self.sc.buf.emit(a64::strh_reg_uxtw(vr, 20, idx_reg)),
                    IrWidth::W32 => self.sc.buf.emit(a64::str32_reg_uxtw(vr, 20, idx_reg)),
                    IrWidth::W64 => unreachable!(),
                };
                f
            };
            if is_fault {
                let resume_word = self.sc.buf.pos();
                let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
                self.push_cold_stub(ColdStub {
                    branch_patch: None,
                    tbnz_patch: None,
                    fault_word: Some(fw),
                    preserve_temps: true,
                    resume_word,
                    addr_reg: (idx_reg != 16).then_some(idx_reg),
                    need_msr_nzcv: !self.hw_nzcv_valid,
                    entry_vmla: vmla,
                    resume_vmla: vmla,
                    kind: ColdKind::Write { src: sloc, width, big_endian },
                });
            }
            return;
        }

        // `PageTable` single write.
        let (pt_addr, cold_addr_reg) = if addr_r < 16 || addr_r == 27 {
            (addr_r, Some(addr_r))
        } else {
            if addr_r != 16 {
                self.sc.buf.emit(a64::mov32(16, addr_r));
            }
            (16, None)
        };
        let bytes = width.bytes() as u16;
        self.sc
            .buf
            .emit(a64::and32_imm(25, pt_addr, 0xFFF).unwrap());
        let tbnz_patch = if bytes > 1 {
            self.sc
                .buf
                .emit(a64::add32_imm(17, 25, bytes - 1, false));
            Some((self.sc.buf.emit(a64::nop()), 17, 12))
        } else {
            None
        };
        self.sc.buf.emit(a64::lsr32_imm(17, pt_addr, 12));
        self.sc.buf.emit(a64::ldr64_reg_lsl3(17, 21, 17));
        let cbz_patch = self.sc.buf.emit(a64::nop());

        let sloc = self.vloc(src);
        if width == IrWidth::W64 {
            let vr = self.read_gpr64(src, 26);
            if big_endian {
                self.sc.buf.emit(rev64(26, vr));
            }
            let r = if big_endian { 26 } else { vr };
            self.sc.buf.emit(str64_reg_uxtw(r, 17, 25));
        } else {
            let mut vr = self.read_gpr32(src, 26);
            if big_endian && width == IrWidth::W16 {
                self.sc.buf.emit(a64::rev16_32(26, vr));
                vr = 26;
            } else if big_endian && width == IrWidth::W32 {
                self.sc.buf.emit(a64::rev32(26, vr));
                vr = 26;
            }
            match width {
                IrWidth::W8 => self.sc.buf.emit(a64::strb_reg_uxtw(vr, 17, 25)),
                IrWidth::W16 => self.sc.buf.emit(a64::strh_reg_uxtw(vr, 17, 25)),
                IrWidth::W32 => self.sc.buf.emit(a64::str32_reg_uxtw(vr, 17, 25)),
                IrWidth::W64 => unreachable!(),
            };
        }
        let resume_word = self.sc.buf.pos();
        let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
        self.push_cold_stub(ColdStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch,
            fault_word: None,
            preserve_temps: false,
            resume_word,
            addr_reg: cold_addr_reg,
            need_msr_nzcv: !self.hw_nzcv_valid,
            entry_vmla: vmla,
            resume_vmla: vmla,
            kind: ColdKind::Write { src: sloc, width, big_endian },
        });
    }

    fn emit_load_fp_single(&mut self, dst: VReg, base: VReg, disp: i32, double: bool, big_endian: bool) {
        let base_r = self.read_gpr32(base, 16);
        let addr_r = if disp == 0 {
            base_r
        } else {
            self.sc.buf.add_const32(16, base_r, disp as u32, 17);
            16
        };

        let fm_mask = match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => Some(mask),
            MemoryMode::FaultFastmem => Some(None),
            MemoryMode::PageTable => None,
        };
        let is_fault = self.options.memory_mode == MemoryMode::FaultFastmem;
        if let Some(mask) = fm_mask {
            let idx_reg = match mask {
                None => addr_r,
                Some(m) => {
                    self.emit_mask_addr(25, addr_r, m);
                    25
                }
            };
            let dloc = self.vloc(dst);
            let fw = if !double {
                match dloc {
                    VLoc::GuestFpS(sd) if !big_endian => {
                        self.restore_vmla_if_uses_s(sd);
                        let f = self.sc.buf.pos();
                        self.sc.buf.emit(a64::ldr_s_reg_uxtw(sd, 20, idx_reg));
                        f
                    }
                    _ => {
                        if let VLoc::GuestFpS(sd) = dloc {
                            self.restore_vmla_if_uses_s(sd);
                        }
                        let f = self.sc.buf.pos();
                        self.sc.buf.emit(a64::ldr32_reg_uxtw(16, 20, idx_reg));
                        if big_endian {
                            self.sc.buf.emit(a64::rev32(16, 16));
                        }
                        self.commit_vloc32(16, dloc);
                        f
                    }
                }
            } else {
                self.restore_vmla_scratch();
                if big_endian || is_fault {
                    let f = self.sc.buf.pos();
                    self.sc.buf.emit(ldr64_reg_uxtw(16, 20, idx_reg));
                    if big_endian {
                        self.sc.buf.emit(rev64(16, 16));
                    }
                    match dloc {
                        VLoc::GuestFpD(d) => {
                            self.sc.buf.emit(a64::fmov_s_from_w((d * 2) & 31, 16));
                            self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
                            self.sc.buf.emit(a64::fmov_s_from_w((d * 2 + 1) & 31, 16));
                        }
                        VLoc::Spill(slot) => self.emit_str_spill64(16, slot),
                        _ => {}
                    }
                    f
                } else {
                    self.emit_save_s30_s31();
                    let f = self.sc.buf.pos();
                    self.sc.buf.emit(ldr_d_reg_uxtw(30, 20, idx_reg));
                    self.store_fp_d_from(dst, 30);
                    self.emit_restore_s30_s31();
                    f
                }
            };
            if is_fault {
                let resume_word = self.sc.buf.pos();
                let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
                self.push_cold_stub(ColdStub {
                    branch_patch: None,
                    tbnz_patch: None,
                    fault_word: Some(fw),
                    preserve_temps: true,
                    resume_word,
                    addr_reg: (idx_reg != 16).then_some(idx_reg),
                    need_msr_nzcv: !self.hw_nzcv_valid,
                    entry_vmla: vmla,
                    resume_vmla: vmla,
                    kind: ColdKind::ReadFp { dst: dloc, double, big_endian },
                });
            }
            return;
        }

        // `PageTable` single FP load.
        if double {
            self.restore_vmla_scratch();
        } else if let VLoc::GuestFpS(sd) = self.vloc(dst) {
            self.restore_vmla_if_uses_s(sd);
        }
        let (pt_addr, cold_addr_reg) = if addr_r < 16 || addr_r == 27 {
            (addr_r, Some(addr_r))
        } else {
            if addr_r != 16 {
                self.sc.buf.emit(a64::mov32(16, addr_r));
            }
            (16, None)
        };
        let bytes = if double { 8u16 } else { 4u16 };
        self.sc.buf.emit(a64::lsr32_imm(17, pt_addr, 12));
        self.sc
            .buf
            .emit(a64::and32_imm(25, pt_addr, 0xFFF).unwrap());
        self.sc.buf.emit(a64::ldr64_reg_lsl3(17, 20, 17));
        self.sc
            .buf
            .emit(a64::add32_imm(26, 25, bytes - 1, false));
        let tbnz_patch = self.sc.buf.emit(a64::nop());
        let cbz_patch = self.sc.buf.emit(a64::nop());

        let dloc = self.vloc(dst);
        if !double {
            match dloc {
                VLoc::GuestFpS(sd) if !big_endian => {
                    self.sc.buf.emit(a64::ldr_s_reg_uxtw(sd, 17, 25));
                }
                _ => {
                    self.sc.buf.emit(a64::ldr32_reg_uxtw(26, 17, 25));
                    if big_endian {
                        self.sc.buf.emit(a64::rev32(26, 26));
                    }
                    self.commit_vloc32(26, dloc);
                }
            }
        } else {
            self.sc.buf.emit(ldr64_reg_uxtw(25, 17, 25));
            if big_endian {
                self.sc.buf.emit(rev64(25, 25));
            }
            match dloc {
                VLoc::GuestFpD(d) => {
                    self.sc.buf.emit(a64::fmov_s_from_w((d * 2) & 31, 25));
                    self.sc.buf.emit(a64::lsr64_imm(25, 25, 32));
                    self.sc.buf.emit(a64::fmov_s_from_w((d * 2 + 1) & 31, 25));
                }
                VLoc::Spill(slot) => self.emit_str_spill64(25, slot),
                _ => {}
            }
        }
        let resume_word = self.sc.buf.pos();
        let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
        self.push_cold_stub(ColdStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 26, 12)),
            fault_word: None,
            preserve_temps: false,
            resume_word,
            addr_reg: cold_addr_reg,
            need_msr_nzcv: !self.hw_nzcv_valid,
            entry_vmla: vmla,
            resume_vmla: vmla,
            kind: ColdKind::ReadFp { dst: dloc, double, big_endian },
        });
    }

    fn emit_ppc_psq_load(
        &mut self,
        dst0: VReg,
        dst1: VReg,
        base: VReg,
        disp: i32,
        w: bool,
        gqr_idx: u8,
    ) {
        debug_assert_eq!(self.abi.guest_arch, GuestArch::Ppc32);
        let base_r = self.read_gpr32(base, 16);
        if disp == 0 {
            if base_r != 16 {
                self.sc.buf.emit(a64::mov32(16, base_r));
            }
        } else {
            self.sc.buf.add_const32(16, base_r, disp as u32, 17);
        }
        let gqr_off = crate::arch::ppc32::abi::offsets::CTX_GQR0 + (gqr_idx as u16) * 4;
        self.sc.buf.emit(a64::ldr32_uoff(17, 19, gqr_off));
        self.sc.buf.emit(a64::ubfx32(17, 17, 16, 3));
        let j_quant = self.sc.buf.emit(a64::nop());

        let need_msr = !self.hw_nzcv_valid;
        let emit_decode = |this: &mut Self| {
            if w {
                this.sc.buf.emit(a64::rev32(17, 17));
                this.sc.buf.emit(a64::fmov_s_from_w(30, 17));
                this.sc.buf.emit(a64::fcvt_d_from_s(30, 30));
                this.sc.buf.mov_imm64(17, 0x3FF0_0000_0000_0000);
                this.sc.buf.emit(a64::fmov_d_from_x(31, 17));
            } else {
                this.sc.buf.emit(rev64(17, 17));
                this.sc.buf.emit(a64::fmov_s_from_w(31, 17));
                this.sc.buf.emit(a64::fcvt_d_from_s(31, 31));
                this.sc.buf.emit(a64::lsr64_imm(17, 17, 32));
                this.sc.buf.emit(a64::fmov_s_from_w(30, 17));
                this.sc.buf.emit(a64::fcvt_d_from_s(30, 30));
            }
        };

        let mut fault_word = None;
        let mut pt_patches = None;
        match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => {
                let idx = match mask {
                    Some(m) => {
                        self.emit_mask_addr(25, 16, m);
                        25
                    }
                    None => 16,
                };
                if w {
                    self.sc.buf.emit(a64::ldr32_reg_uxtw(17, 20, idx));
                } else {
                    self.sc.buf.emit(ldr64_reg_uxtw(17, 20, idx));
                }
                emit_decode(self);
            }
            MemoryMode::FaultFastmem => {
                let fw = self.sc.buf.pos();
                if w {
                    self.sc.buf.emit(a64::ldr32_reg_uxtw(17, 20, 16));
                } else {
                    self.sc.buf.emit(ldr64_reg_uxtw(17, 20, 16));
                }
                fault_word = Some(fw);
                emit_decode(self);
            }
            MemoryMode::PageTable => {
                let bytes = if w { 4u16 } else { 8u16 };
                self.sc.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
                self.sc.buf.emit(a64::add32_imm(26, 25, bytes - 1, false));
                let tbnz_patch = self.sc.buf.emit(a64::nop());
                self.sc.buf.emit(a64::lsr32_imm(26, 16, 12));
                self.sc.buf.emit(a64::ldr64_reg_lsl3(26, 20, 26));
                let cbz_patch = self.sc.buf.emit(a64::nop());
                if w {
                    self.sc.buf.emit(a64::ldr32_reg_uxtw(17, 26, 25));
                } else {
                    self.sc.buf.emit(ldr64_reg_uxtw(17, 26, 25));
                }
                emit_decode(self);
                pt_patches = Some((cbz_patch, tbnz_patch));
            }
        }
        let resume_word = self.sc.buf.pos();
        if let Some(fw) = fault_word {
            self.push_cold_stub(ColdStub {
                branch_patch: None,
                tbnz_patch: None,
                fault_word: Some(fw),
                preserve_temps: true,
                resume_word,
                addr_reg: None,
                need_msr_nzcv: need_msr,
                entry_vmla: None,
                resume_vmla: None,
                kind: ColdKind::PsqLoadQuant { w, gqr_idx },
            });
        }
        if let Some((cbz_patch, tbnz_patch)) = pt_patches {
            self.push_cold_stub(ColdStub {
                branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(26))),
                tbnz_patch: Some((tbnz_patch, 26, 12)),
                fault_word: None,
                preserve_temps: false,
                resume_word,
                addr_reg: None,
                need_msr_nzcv: need_msr,
                entry_vmla: None,
                resume_vmla: None,
                kind: ColdKind::PsqLoadQuant { w, gqr_idx },
            });
        }
        self.push_cold_stub(ColdStub {
            branch_patch: Some((j_quant, ColdBranchKind::Cbnz32(17))),
            tbnz_patch: None,
            fault_word: None,
            preserve_temps: false,
            resume_word,
            addr_reg: None,
            need_msr_nzcv: need_msr,
            entry_vmla: None,
            resume_vmla: None,
            kind: ColdKind::PsqLoadQuant { w, gqr_idx },
        });
        self.store_fp_d_from(dst0, 30);
        self.store_fp_d_from(dst1, 31);
    }

    fn emit_ppc_psq_store(
        &mut self,
        src0: VReg,
        src1: VReg,
        base: VReg,
        disp: i32,
        w: bool,
        gqr_idx: u8,
    ) {
        debug_assert_eq!(self.abi.guest_arch, GuestArch::Ppc32);
        // Load FP inputs into d30/d31 BEFORE computing ea into w16 (load_fp_d_into clobbers x16).
        self.load_fp_d_into(30, src0);
        if !w {
            self.load_fp_d_into(31, src1);
        }
        let base_r = self.read_gpr32(base, 16);
        if disp == 0 {
            if base_r != 16 {
                self.sc.buf.emit(a64::mov32(16, base_r));
            }
        } else {
            self.sc.buf.add_const32(16, base_r, disp as u32, 17);
        }
        let gqr_off = crate::arch::ppc32::abi::offsets::CTX_GQR0 + (gqr_idx as u16) * 4;
        self.sc.buf.emit(a64::ldr32_uoff(17, 19, gqr_off));
        self.sc.buf.emit(a64::and32_imm(17, 17, 7).unwrap());
        let j_quant = self.sc.buf.emit(a64::nop());

        let need_msr = !self.hw_nzcv_valid;
        // Converts d30 (and d31 when !w) to single precision IN PLACE (s30/s31 keep the
        // host-endian f32 bits for the FaultFastmem cold path) and leaves the big-endian
        // memory image in x17. Uses only x17 and x26 as scratch.
        let emit_encode = |this: &mut Self| {
            this.sc.buf.emit(a64::fcvt_s_from_d(30, 30));
            this.sc.buf.emit(a64::fmov_w_from_s(17, 30));
            if w {
                this.sc.buf.emit(a64::rev32(17, 17));
            } else {
                this.sc.buf.emit(a64::fcvt_s_from_d(31, 31));
                this.sc.buf.emit(a64::fmov_w_from_s(26, 31));
                this.sc.buf.emit(a64::bfi64(26, 17, 32, 32));
                this.sc.buf.emit(rev64(17, 26));
            }
        };

        let mut fault_word = None;
        let mut pt_patches = None;
        match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => {
                // Mask first: `emit_mask_addr` uses x17 as scratch.
                let idx = match mask {
                    Some(m) => {
                        self.emit_mask_addr(25, 16, m);
                        25
                    }
                    None => 16,
                };
                emit_encode(self);
                if w {
                    self.sc.buf.emit(a64::str32_reg_uxtw(17, 20, idx));
                } else {
                    self.sc.buf.emit(str64_reg_uxtw(17, 20, idx));
                }
            }
            MemoryMode::FaultFastmem => {
                emit_encode(self);
                let fw = self.sc.buf.pos();
                if w {
                    self.sc.buf.emit(a64::str32_reg_uxtw(17, 20, 16));
                } else {
                    self.sc.buf.emit(str64_reg_uxtw(17, 20, 16));
                }
                fault_word = Some(fw);
            }
            MemoryMode::PageTable => {
                let bytes = if w { 4u16 } else { 8u16 };
                self.sc.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
                self.sc.buf.emit(a64::add32_imm(26, 25, bytes - 1, false));
                let tbnz_patch = self.sc.buf.emit(a64::nop());
                self.sc.buf.emit(a64::lsr32_imm(26, 16, 12));
                self.sc.buf.emit(a64::ldr64_reg_lsl3(26, 21, 26));
                let cbz_patch = self.sc.buf.emit(a64::nop());
                // Convert d30/d31 only after page checks succeed so cold PsqStoreQuant sees raw f64 inputs.
                self.sc.buf.emit(a64::fcvt_s_from_d(30, 30));
                self.sc.buf.emit(a64::fmov_w_from_s(17, 30));
                if w {
                    self.sc.buf.emit(a64::rev32(17, 17));
                    self.sc.buf.emit(a64::str32_reg_uxtw(17, 26, 25));
                } else {
                    // Page checks passed, so w16 (ea) is dead on this path: use x16 as scratch.
                    self.sc.buf.emit(a64::fcvt_s_from_d(31, 31));
                    self.sc.buf.emit(a64::fmov_w_from_s(16, 31));
                    self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
                    self.sc.buf.emit(rev64(16, 16));
                    self.sc.buf.emit(str64_reg_uxtw(16, 26, 25));
                }
                pt_patches = Some((cbz_patch, tbnz_patch));
            }
        }
        let resume_word = self.sc.buf.pos();
        if let Some(fw) = fault_word {
            self.push_cold_stub(ColdStub {
                branch_patch: None,
                tbnz_patch: None,
                fault_word: Some(fw),
                preserve_temps: true,
                resume_word,
                addr_reg: None,
                need_msr_nzcv: need_msr,
                entry_vmla: None,
                resume_vmla: None,
                kind: ColdKind::PsqStoreFault { w },
            });
        }
        if let Some((cbz_patch, tbnz_patch)) = pt_patches {
            self.push_cold_stub(ColdStub {
                branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(26))),
                tbnz_patch: Some((tbnz_patch, 26, 12)),
                fault_word: None,
                preserve_temps: false,
                resume_word,
                addr_reg: None,
                need_msr_nzcv: need_msr,
                entry_vmla: None,
                resume_vmla: None,
                kind: ColdKind::PsqStoreQuant { w, gqr_idx },
            });
        }
        self.push_cold_stub(ColdStub {
            branch_patch: Some((j_quant, ColdBranchKind::Cbnz32(17))),
            tbnz_patch: None,
            fault_word: None,
            preserve_temps: false,
            resume_word,
            addr_reg: None,
            need_msr_nzcv: need_msr,
            entry_vmla: None,
            resume_vmla: None,
            kind: ColdKind::PsqStoreQuant { w, gqr_idx },
        });
    }

    fn emit_store_fp_single(&mut self, base: VReg, disp: i32, src: VReg, double: bool, big_endian: bool) {
        let base_r = self.read_gpr32(base, 16);
        let addr_r = if disp == 0 {
            base_r
        } else {
            self.sc.buf.add_const32(16, base_r, disp as u32, 17);
            16
        };

        let fm_mask = match self.options.memory_mode {
            MemoryMode::Fastmem { mask } => Some(mask),
            MemoryMode::FaultFastmem => Some(None),
            MemoryMode::PageTable => None,
        };
        let is_fault = self.options.memory_mode == MemoryMode::FaultFastmem;
        if let Some(mask) = fm_mask {
            let idx_reg = match mask {
                None => addr_r,
                Some(m) => {
                    self.emit_mask_addr(25, addr_r, m);
                    25
                }
            };
            let sloc = self.vloc(src);
            let mut fault_idx_reg = idx_reg;
            let fw = if !double {
                match sloc {
                    VLoc::GuestFpS(sn) if !big_endian => {
                        self.restore_vmla_if_uses_s(sn);
                        let f = self.sc.buf.pos();
                        self.sc.buf.emit(a64::str_s_reg_uxtw(sn, 20, idx_reg));
                        f
                    }
                    _ => {
                        let vr = self.read_gpr32(src, 17);
                        if big_endian {
                            self.sc.buf.emit(a64::rev32(17, vr));
                        }
                        let r = if big_endian { 17 } else { vr };
                        let f = self.sc.buf.pos();
                        self.sc.buf.emit(a64::str32_reg_uxtw(r, 20, idx_reg));
                        f
                    }
                }
            } else {
                self.restore_vmla_scratch();
                if big_endian || is_fault {
                    let store_idx = if idx_reg == 26 {
                        self.sc.buf.emit(a64::mov32(16, 26));
                        16
                    } else {
                        idx_reg
                    };
                    fault_idx_reg = store_idx;
                    match sloc {
                        VLoc::GuestFpD(d) => {
                            self.sc.buf.emit(a64::fmov_w_from_s(17, (d * 2) & 31));
                            self.sc.buf.emit(a64::fmov_w_from_s(26, (d * 2 + 1) & 31));
                            self.sc.buf.emit(a64::bfi64(17, 26, 32, 32));
                        }
                        VLoc::Spill(slot) => self.emit_ldr_spill64(17, slot),
                        VLoc::Const { val, .. } => self.sc.buf.mov_imm64(17, val),
                        _ => self.sc.buf.mov_imm64(17, 0),
                    }
                    if big_endian {
                        self.sc.buf.emit(rev64(17, 17));
                    }
                    let f = self.sc.buf.pos();
                    self.sc.buf.emit(str64_reg_uxtw(17, 20, store_idx));
                    f
                } else {
                    if idx_reg != 25 {
                        self.sc.buf.emit(a64::mov32(25, idx_reg));
                    }
                    self.emit_save_s30_s31();
                    self.load_fp_d_into(30, src);
                    let f = self.sc.buf.pos();
                    self.sc.buf.emit(str_d_reg_uxtw(30, 20, 25));
                    self.emit_restore_s30_s31();
                    f
                }
            };
            if is_fault {
                let resume_word = self.sc.buf.pos();
                let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
                self.push_cold_stub(ColdStub {
                    branch_patch: None,
                    tbnz_patch: None,
                    fault_word: Some(fw),
                    preserve_temps: true,
                    resume_word,
                    addr_reg: (fault_idx_reg != 16).then_some(fault_idx_reg),
                    need_msr_nzcv: !self.hw_nzcv_valid,
                    entry_vmla: vmla,
                    resume_vmla: vmla,
                    kind: ColdKind::WriteFp { src: sloc, double, big_endian },
                });
            }
            return;
        }

        // `PageTable` single FP write.
        if double {
            self.restore_vmla_scratch();
        } else if let VLoc::GuestFpS(sn) = self.vloc(src) {
            self.restore_vmla_if_uses_s(sn);
        }
        let (pt_addr, cold_addr_reg) = if addr_r < 16 || addr_r == 27 {
            (addr_r, Some(addr_r))
        } else {
            if addr_r != 16 {
                self.sc.buf.emit(a64::mov32(16, addr_r));
            }
            (16, None)
        };
        let bytes = if double { 8u16 } else { 4u16 };
        self.sc
            .buf
            .emit(a64::and32_imm(25, pt_addr, 0xFFF).unwrap());
        self.sc
            .buf
            .emit(a64::add32_imm(17, 25, bytes - 1, false));
        let tbnz_patch = self.sc.buf.emit(a64::nop());
        self.sc.buf.emit(a64::lsr32_imm(17, pt_addr, 12));
        self.sc.buf.emit(a64::ldr64_reg_lsl3(17, 21, 17));
        let cbz_patch = self.sc.buf.emit(a64::nop());

        let sloc = self.vloc(src);
        if !double {
            match sloc {
                VLoc::GuestFpS(sn) if !big_endian => {
                    self.sc.buf.emit(a64::str_s_reg_uxtw(sn, 17, 25));
                }
                _ => {
                    let vr = self.read_gpr32(src, 26);
                    if big_endian {
                        self.sc.buf.emit(a64::rev32(26, vr));
                    }
                    let r = if big_endian { 26 } else { vr };
                    self.sc.buf.emit(a64::str32_reg_uxtw(r, 17, 25));
                }
            }
        } else {
            match sloc {
                VLoc::GuestFpD(d) => {
                    self.sc.buf.emit(a64::fmov_w_from_s(26, (d * 2) & 31));
                    self.sc.buf.emit(a64::fmov_w_from_s(16, (d * 2 + 1) & 31));
                    self.sc.buf.emit(a64::bfi64(26, 16, 32, 32));
                }
                VLoc::Spill(slot) => self.emit_ldr_spill64(26, slot),
                VLoc::Const { val, .. } => self.sc.buf.mov_imm64(26, val),
                _ => self.sc.buf.mov_imm64(26, 0),
            }
            if big_endian {
                self.sc.buf.emit(rev64(26, 26));
            }
            self.sc.buf.emit(str64_reg_uxtw(26, 17, 25));
        }
        let resume_word = self.sc.buf.pos();
        let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
        self.push_cold_stub(ColdStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 17, 12)),
            fault_word: None,
            preserve_temps: false,
            resume_word,
            addr_reg: cold_addr_reg,
            need_msr_nzcv: !self.hw_nzcv_valid,
            entry_vmla: vmla,
            resume_vmla: vmla,
            kind: ColdKind::WriteFp { src: sloc, double, big_endian },
        });
    }

    // -----------------------------------------------------------------------
    // Saturation & Q flag helper
    // -----------------------------------------------------------------------

    fn emit_saturate(&mut self, rd: u8, x_val: u8, bits: u32, unsigned: bool) {
        self.save_hw_flags_to_w23();
        self.hw_nzcv_valid = false;
        let (min_v, max_v): (i64, i64) = if unsigned {
            let max = if bits >= 32 {
                0xFFFF_FFFF
            } else {
                (1i64 << bits) - 1
            };
            (0, max)
        } else {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        };
        self.sc.buf.mov_imm64(17, max_v as u64);
        self.sc
            .buf
            .emit(a64::subs64_reg(ZR, x_val, 17, Shift::Lsl, 0));
        let j_le = self.sc.buf.emit(a64::nop());
        self.sc.buf.mov_imm32(25, 1);
        self.sc.buf.emit(a64::strb_uoff(25, 19, arm32_offsets::CTX_Q));
        self.sc.buf.emit(a64::mov32(rd, 17));
        let j_done1 = self.sc.buf.emit(a64::nop());

        let check_min = self.sc.buf.pos();
        self.sc
            .buf
            .patch(j_le, a64::b_cond(cond::LE, check_min as i32 - j_le as i32));
        self.sc.buf.mov_imm64(17, min_v as u64);
        self.sc
            .buf
            .emit(a64::subs64_reg(ZR, x_val, 17, Shift::Lsl, 0));
        let j_ge = self.sc.buf.emit(a64::nop());
        self.sc.buf.mov_imm32(25, 1);
        self.sc.buf.emit(a64::strb_uoff(25, 19, arm32_offsets::CTX_Q));
        self.sc.buf.emit(a64::mov32(rd, 17));
        let j_done2 = self.sc.buf.emit(a64::nop());

        let in_range = self.sc.buf.pos();
        self.sc
            .buf
            .patch(j_ge, a64::b_cond(cond::GE, in_range as i32 - j_ge as i32));
        if rd != x_val {
            self.sc.buf.emit(a64::mov32(rd, x_val));
        }
        let done = self.sc.buf.pos();
        self.sc
            .buf
            .patch(j_done1, a64::b_rel(done as i32 - j_done1 as i32));
        self.sc
            .buf
            .patch(j_done2, a64::b_rel(done as i32 - j_done2 as i32));
    }

    // -----------------------------------------------------------------------
    // Control flow helpers
    // -----------------------------------------------------------------------

    fn emit_post_call_guard(&mut self, link: u32, caller_thumb: bool, pure_return: bool) {
        self.emit_check_unwind();
        if !self.options.verify_return_pc || pure_return {
            return;
        }
        let expected_pc = if self.abi.has_thumb { link & !1 } else { link & !3 };
        if self.abi.sync_arm32_pins {
            self.sc.buf.mov_imm32(16, expected_pc);
            self.sc
                .buf
                .emit(a64::sub32_reg(16, 15, 16, Shift::Lsl, 0));
        } else {
            self.sc.buf.emit(a64::ldr32_uoff(16, 19, self.abi.pc_offset));
            self.sc.buf.mov_imm32(17, expected_pc);
            self.sc
                .buf
                .emit(a64::sub32_reg(16, 16, 17, Shift::Lsl, 0));
        }
        if self.abi.has_thumb {
            self.sc
                .buf
                .emit(a64::ldrb_uoff(17, 19, self.abi.ctx_thumb));
            if caller_thumb {
                self.sc.buf.emit(a64::eor32_imm(17, 17, 1).unwrap());
            }
            self.sc
                .buf
                .emit(a64::orr32_reg(16, 16, 17, Shift::Lsl, 0));
        }
        if self.extra_frame > 0 {
            self.sc.buf.emit(a64::cbz32(16, 3));
            self.sc.buf.emit(a64::mov_sp(SP, 29));
        } else {
            self.sc.buf.emit(a64::cbz32(16, 2));
        }
        self.stub_jump(StubId::IndirectJump);
    }

    fn emit_vfp_vector_guard_standalone(&mut self, guest_pc: u32, opcode: u32) {
        if !self.options.emit_vfp_vectors {
            return;
        }
        let Some(packed) = decode_vfp_vector_packed_any_cond(opcode) else {
            self.emit_interpret(guest_pc, opcode);
            return;
        };
        let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
        self.sc
            .buf
            .emit(a64::ldr64_uoff(16, 19, self.abi.ctx_fpscr));
        self.sc.buf.emit(a64::ldr32_uoff(16, 16, 0));
        self.sc.buf.emit(a64::ubfx32(16, 16, 16, 3));
        let cbnz_patch = self.sc.buf.emit(a64::nop());
        let resume_word = self.sc.buf.pos();
        self.push_cold_stub(ColdStub {
            branch_patch: Some((cbnz_patch, ColdBranchKind::Cbnz32(16))),
            tbnz_patch: None,
            fault_word: None,
            preserve_temps: false,
            resume_word,
            addr_reg: None,
            need_msr_nzcv: !self.hw_nzcv_valid,
            entry_vmla: vmla,
            resume_vmla: vmla,
            kind: ColdKind::VfpVector { packed },
        });
    }

    fn emit_interpret(&mut self, guest_pc: u32, opcode: u32) {
        self.flush_ext_cache_invalidate();
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        self.sc.buf.mov_imm32(16, guest_pc);
        self.sc.buf.mov_imm32(26, opcode);
        self.stub_call_raw(StubId::Interpret);
        self.hw_nzcv_valid = true;
        self.thumb_dirty = true;
        self.emit_check_unwind();
    }

    // -----------------------------------------------------------------------
    // Main `IrOp` lowering dispatch
    // -----------------------------------------------------------------------

    fn emit_op(
        &mut self,
        cur_block: u32,
        cur_thumb: bool,
        idx: usize,
        op: IrOp,
        fused_shift: Option<FusedShift>,
    ) -> bool {
        match op {
            // --- Guest state ---
            IrOp::ReadGuestGpr { dst, reg } => {
                if !self.abi.sync_arm32_pins {
                    let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
                    if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                        if matches!(self.vloc(dst), VLoc::GuestGpr(g) if g == h) {
                            return true;
                        }
                        self.commit_gpr32(h, dst);
                        return true;
                    }
                    debug_assert!(
                        reg.0 < self.abi.num_inline_gprs,
                        "PPC32 backend received GuestReg({}) >= {}",
                        reg.0, self.abi.num_inline_gprs
                    );
                    self.sc
                        .buf
                        .emit(a64::ldr32_uoff(16, 19, self.abi.ctx_r0 + (reg.0 as u16) * 4));
                    self.commit_gpr32(16, dst);
                    return true;
                }
                if matches!(self.vloc(dst), VLoc::GuestGpr(g) if g == reg.0) {
                    return true;
                }
                if reg.0 < EXT_GPR_START {
                    self.commit_gpr32(reg.0, dst);
                } else {
                    self.emit_read_ext_gpr(dst, reg);
                }
                true
            }
            IrOp::WriteGuestGpr { reg, src } => {
                if !self.abi.sync_arm32_pins {
                    let is_ppc32 = self.abi.guest_arch == GuestArch::Ppc32;
                    if let Some(h) = pinned_host_gpr(is_ppc32, reg.0) {
                        if matches!(self.vloc(src), VLoc::GuestGpr(g) if g == h) {
                            return true;
                        }
                        if let VLoc::Const { val, .. } = self.vloc(src) {
                            self.sc.buf.mov_imm32(h, val as u32);
                        } else {
                            let r = self.read_gpr32(src, 16);
                            if r != h {
                                self.sc.buf.emit(a64::mov32(h, r));
                            }
                        }
                        return true;
                    }
                    debug_assert!(
                        reg.0 < self.abi.num_inline_gprs,
                        "PPC32 backend received GuestReg({}) >= {}",
                        reg.0, self.abi.num_inline_gprs
                    );
                    let r = self.read_gpr32(src, 16);
                    self.sc
                        .buf
                        .emit(a64::str32_uoff(r, 19, self.abi.ctx_r0 + (reg.0 as u16) * 4));
                    return true;
                }
                if matches!(self.vloc(src), VLoc::GuestGpr(g) if g == reg.0) {
                    return true;
                }
                if reg.0 < EXT_GPR_START {
                    if let VLoc::Const { val, .. } = self.vloc(src) {
                        self.sc.buf.mov_imm32(reg.0, val as u32);
                    } else {
                        let r = self.read_gpr32(src, 16);
                        if r != reg.0 {
                            self.sc.buf.emit(a64::mov32(reg.0, r));
                        }
                    }
                } else {
                    self.emit_write_ext_gpr(reg, src);
                }
                true
            }
            IrOp::ReadGuestFp { dst, reg, double } => {
                if !self.abi.sync_arm32_pins {
                    if let VLoc::Spill(slot) = self.vloc(dst) {
                        self.sc.buf.emit(a64::ldr64_uoff(17, 19, self.abi.ctx_vfp));
                        if double {
                            self.sc.buf.emit(a64::ldr64_uoff(16, 17, (reg as u16) * 8));
                            self.emit_str_spill64(16, slot);
                        } else {
                            self.sc.buf.emit(a64::ldr32_uoff(16, 17, (reg as u16) * 4));
                            self.emit_str_spill32(16, slot);
                        }
                    }
                    return true;
                }
                if !double {
                    self.restore_vmla_if_uses_s(reg);
                    if matches!(self.vloc(dst), VLoc::GuestFpS(s) if s == reg) {
                        return true;
                    }
                    if let VLoc::Spill(slot) = self.vloc(dst) {
                        self.emit_str_spill_s(reg, slot);
                    }
                } else {
                    self.restore_vmla_if_uses_s((reg * 2) & 31);
                    self.restore_vmla_if_uses_s((reg * 2 + 1) & 31);
                    if matches!(self.vloc(dst), VLoc::GuestFpD(d) if d == reg) {
                        return true;
                    }
                    if let VLoc::Spill(slot) = self.vloc(dst) {
                        self.sc.buf.emit(a64::fmov_w_from_s(16, (reg * 2) & 31));
                        self.sc.buf.emit(a64::fmov_w_from_s(17, (reg * 2 + 1) & 31));
                        self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
                        self.emit_str_spill64(16, slot);
                    }
                }
                true
            }
            IrOp::WriteGuestFp { reg, src, double } => {
                if !self.abi.sync_arm32_pins {
                    self.sc.buf.emit(a64::ldr64_uoff(17, 19, self.abi.ctx_vfp));
                    if double {
                        match self.vloc(src) {
                            VLoc::Spill(slot) => self.emit_ldr_spill64(16, slot),
                            VLoc::Const { val, .. } => self.sc.buf.mov_imm64(16, val),
                            _ => self.sc.buf.mov_imm64(16, 0),
                        }
                        self.sc.buf.emit(a64::str64_uoff(16, 17, (reg as u16) * 8));
                    } else {
                        self.load_fp_s_bits(src, 16);
                        self.sc.buf.emit(a64::str32_uoff(16, 17, (reg as u16) * 4));
                    }
                    return true;
                }
                if !double {
                    self.restore_vmla_if_uses_s(reg);
                    match self.vloc(src) {
                        VLoc::GuestFpS(s) => {
                            self.restore_vmla_if_uses_s(s);
                            if s != reg {
                                self.sc.buf.emit(a64::fmov_s(reg, s));
                            }
                        }
                        _ => {
                            self.load_fp_s_bits(src, 16);
                            self.sc.buf.emit(a64::fmov_s_from_w(reg, 16));
                        }
                    }
                } else {
                    self.restore_vmla_scratch();
                    if matches!(self.vloc(src), VLoc::GuestFpD(d) if d == reg) {
                        return true;
                    }
                    match self.vloc(src) {
                        VLoc::GuestFpD(d_src) => {
                            let (dl, dh) = ((reg * 2) & 31, (reg * 2 + 1) & 31);
                            let (sl, sh) = ((d_src * 2) & 31, (d_src * 2 + 1) & 31);
                            self.sc.buf.emit(a64::fmov_w_from_s(16, sl));
                            self.sc.buf.emit(a64::fmov_w_from_s(17, sh));
                            self.sc.buf.emit(a64::fmov_s_from_w(dl, 16));
                            self.sc.buf.emit(a64::fmov_s_from_w(dh, 17));
                        }
                        VLoc::Spill(slot) => {
                            self.emit_ldr_spill64(16, slot);
                            self.sc.buf.emit(a64::fmov_s_from_w((reg * 2) & 31, 16));
                            self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
                            self.sc.buf.emit(a64::fmov_s_from_w((reg * 2 + 1) & 31, 16));
                        }
                        VLoc::Const { val, .. } => {
                            self.sc.buf.mov_imm64(16, val);
                            self.sc.buf.emit(a64::fmov_s_from_w((reg * 2) & 31, 16));
                            self.sc.buf.emit(a64::lsr64_imm(16, 16, 32));
                            self.sc.buf.emit(a64::fmov_s_from_w((reg * 2 + 1) & 31, 16));
                        }
                        _ => {}
                    }
                }
                true
            }
            IrOp::ReadGuestFlags { dst } => {
                self.save_hw_flags_to_w23();
                self.commit_gpr32(23, dst);
                true
            }
            IrOp::WriteGuestFlags { src, mask } => {
                if mask.is_empty() {
                    return true;
                }
                let mut write_mask = 0u32;
                if mask.contains(FlagMask::N) {
                    write_mask |= 1u32 << 31;
                }
                if mask.contains(FlagMask::Z) {
                    write_mask |= 1u32 << 30;
                }
                if mask.contains(FlagMask::C) {
                    write_mask |= 1u32 << 29;
                }
                if mask.contains(FlagMask::V) {
                    write_mask |= 1u32 << 28;
                }
                let s = self.read_gpr32(src, 16);
                if write_mask == 0xF000_0000 {
                    self.sc
                        .buf
                        .emit(a64::and32_imm(23, s, 0xF000_0000).unwrap());
                } else {
                    self.save_hw_flags_to_w23();
                    let keep_mask = 0xF000_0000 & !write_mask;
                    self.emit_and32_mask(23, 23, keep_mask, 17);
                    self.emit_and32_mask(16, s, write_mask, 17);
                    self.sc
                        .buf
                        .emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 0));
                }
                self.hw_nzcv_valid = false;
                true
            }
            IrOp::ReadGuestQ { dst } => {
                let (d, spill) = self.dst_gpr32(dst, 16);
                self.sc.buf.emit(a64::ldrb_uoff(d, 19, arm32_offsets::CTX_Q));
                if let Some(s) = spill {
                    self.emit_str_spill32(d, s);
                }
                true
            }
            IrOp::WriteGuestQ { src } => {
                let s = self.read_gpr32(src, 16);
                self.sc.buf.emit(a64::and32_imm(16, s, 1).unwrap());
                self.sc.buf.emit(a64::strb_uoff(16, 19, arm32_offsets::CTX_Q));
                true
            }
            IrOp::ReadGuestGe { dst } => {
                let (d, spill) = self.dst_gpr32(dst, 16);
                self.sc.buf.emit(a64::ldrb_uoff(d, 19, arm32_offsets::CTX_GE));
                if let Some(s) = spill {
                    self.emit_str_spill32(d, s);
                }
                true
            }
            IrOp::WriteGuestGe { src } => {
                let s = self.read_gpr32(src, 16);
                self.sc.buf.emit(a64::and32_imm(16, s, 0xF).unwrap());
                self.sc.buf.emit(a64::strb_uoff(16, 19, arm32_offsets::CTX_GE));
                true
            }
            IrOp::ReadGuestTls { dst } => {
                let (d, spill) = self.dst_gpr32(dst, 16);
                self.sc.buf.emit(a64::ldr32_uoff(d, 19, arm32_offsets::CTX_TLS));
                if let Some(s) = spill {
                    self.emit_str_spill32(d, s);
                }
                true
            }
            IrOp::ReadGuestFpscr { dst } => {
                let (d, spill) = self.dst_gpr32(dst, 16);
                self.sc
                    .buf
                    .emit(a64::ldr64_uoff(17, 19, self.abi.ctx_fpscr));
                self.sc.buf.emit(a64::ldr32_uoff(d, 17, 0));
                if let Some(s) = spill {
                    self.emit_str_spill32(d, s);
                }
                true
            }
            IrOp::WriteGuestFpscr { src } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                let s = self.read_gpr32(src, 16);
                if s != 16 {
                    self.sc.buf.emit(a64::mov32(16, s));
                }
                self.sc
                    .buf
                    .emit(a64::ldr64_uoff(17, 19, self.abi.ctx_fpscr));
                self.sc.buf.emit(a64::str32_uoff(16, 17, 0));
                self.sc.buf.emit(a64::mrs_fpcr(17));
                self.sc.buf.mov_imm32(25, 0x03C0_0000);
                self.sc
                    .buf
                    .emit(a64::bic64_reg(17, 17, 25, Shift::Lsl, 0));
                if self.abi.ppc_fpscr_mode {
                    // Map PPC FPSCR.NI (bit 2) -> AArch64 FPCR.FZ (bit 24).
                    self.sc.buf.emit(a64::tbz(16, 2, 2));
                    self.sc.buf.emit(a64::orr64_bit(17, 17, 24));
                    // Translate PPC FPSCR.RN[1:0] (00=RN, 01=RZ, 10=+Inf, 11=-Inf)
                    // to AArch64 FPCR[23:22] (00=RN, 01=+Inf, 10=-Inf, 11=RZ):
                    // a1 = b0, a0 = b0 ^ b1.
                    self.sc.buf.emit(a64::and32_imm(25, 16, 1).unwrap());
                    self.sc
                        .buf
                        .emit(a64::eor32_reg(16, 25, 16, Shift::Lsr, 1));
                    self.sc.buf.emit(a64::and32_imm(16, 16, 1).unwrap());
                    self.sc
                        .buf
                        .emit(a64::orr32_reg(25, 16, 25, Shift::Lsl, 1));
                    self.sc
                        .buf
                        .emit(a64::orr64_reg(17, 17, 25, Shift::Lsl, 22));
                } else {
                    self.sc
                        .buf
                        .emit(a64::and32_reg(25, 16, 25, Shift::Lsl, 0));
                    self.sc
                        .buf
                        .emit(a64::orr64_reg(17, 17, 25, Shift::Lsl, 0));
                }
                self.sc.buf.emit(a64::msr_fpcr(17));
                true
            }
            IrOp::WriteGuestThumb { thumb } => {
                if self.abi.has_thumb {
                    if thumb {
                        self.sc.buf.mov_imm32(16, 1);
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(16, 19, self.abi.ctx_thumb));
                    } else {
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(ZR, 19, self.abi.ctx_thumb));
                    }
                    self.thumb_dirty = true;
                }
                true
            }

            // --- Constants & dataflow ---
            IrOp::Const { .. } => true, // Aliased as `VLoc::Const` in pre-pass.
            IrOp::Copy { dst, src, width } => {
                if dst.is_none() || matches!(self.vloc(dst), VLoc::Unassigned | VLoc::Const { .. }) {
                    return true;
                }
                if width == IrWidth::W64 {
                    let r = self.read_gpr64(src, 16);
                    self.commit_gpr64(r, dst);
                } else {
                    let r = self.read_gpr32(src, 16);
                    if width == IrWidth::W8 {
                        self.sc.buf.emit(a64::uxtb32(16, r));
                        self.commit_gpr32(16, dst);
                    } else if width == IrWidth::W16 {
                        self.sc.buf.emit(a64::uxth32(16, r));
                        self.commit_gpr32(16, dst);
                    } else {
                        self.commit_gpr32(r, dst);
                    }
                }
                true
            }
            IrOp::Select { dst, cond, true_val, false_val, width } => {
                if cond == IrCond::Al {
                    if width == IrWidth::W64 {
                        let r = self.read_gpr64(true_val, 16);
                        self.commit_gpr64(r, dst);
                    } else {
                        let r = self.read_gpr32(true_val, 16);
                        self.commit_gpr32(r, dst);
                    }
                    return true;
                }
                self.ensure_hw_flags();
                if width == IrWidth::W64 {
                    let t = self.read_gpr64(true_val, 16);
                    let f = self.read_gpr64(false_val, 17);
                    self.sc.buf.emit(csel64(16, t, f, cond.to_u8()));
                    self.commit_gpr64(16, dst);
                } else {
                    let t = self.read_gpr32(true_val, 16);
                    let f = self.read_gpr32(false_val, 17);
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    self.sc.buf.emit(a64::csel32(d, t, f, cond.to_u8()));
                    if let Some(s) = spill {
                        self.emit_str_spill32(d, s);
                    }
                }
                true
            }

            // --- Integer ALU / Mul / Div / Shifts / Bit ---
            IrOp::Alu { dst, op: aop, lhs, rhs, width, set_flags } => {
                self.emit_alu(
                    dst,
                    aop,
                    lhs,
                    rhs,
                    width,
                    set_flags,
                    fused_shift,
                    self.sc.live_flags_after[idx],
                );
                true
            }
            IrOp::AluImm { dst, op: aop, lhs, imm, width, set_flags } => {
                self.emit_alu_imm(
                    dst,
                    aop,
                    lhs,
                    imm,
                    width,
                    set_flags,
                    self.sc.live_flags_after[idx],
                );
                true
            }
            IrOp::MulWide { dst_lo, dst_hi, lhs, rhs, acc_lo, acc_hi, signed, set_flags } => {
                self.flush_ext_cache_invalidate();
                let l = self.read_gpr32(lhs, 16);
                let r = self.read_gpr32(rhs, 17);
                if acc_lo.is_none() && acc_hi.is_none() {
                    if signed {
                        self.sc.buf.emit(a64::smull(25, l, r));
                    } else {
                        self.sc.buf.emit(a64::umull(25, l, r));
                    }
                } else {
                    let al = if acc_lo.is_some() {
                        self.read_gpr32(acc_lo, 26)
                    } else {
                        ZR
                    };
                    if al != 26 {
                        self.sc.buf.emit(a64::mov32(26, al));
                    }
                    if acc_hi.is_some() {
                        let ah = self.read_gpr32(acc_hi, 25);
                        self.sc.buf.emit(a64::bfi64(26, ah, 32, 32));
                    }
                    if signed {
                        self.sc.buf.emit(a64::smaddl(25, l, r, 26));
                    } else {
                        self.sc.buf.emit(a64::umaddl(25, l, r, 26));
                    }
                }
                if dst_lo.is_some() {
                    self.commit_gpr32(25, dst_lo);
                }
                if dst_hi.is_some() {
                    self.sc.buf.emit(a64::lsr64_imm(26, 25, 32));
                    self.commit_gpr32(26, dst_hi);
                }
                let want_nz = set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
                if want_nz {
                    self.save_hw_flags_to_w23();
                    if dst_hi.is_none() {
                        self.sc
                            .buf
                            .emit(a64::ands32_reg(ZR, 25, 25, Shift::Lsl, 0));
                    } else {
                        self.sc
                            .buf
                            .emit(a64::ands64_reg(ZR, 25, 25, Shift::Lsl, 0));
                    }
                    self.update_logical_flags(set_flags, None);
                }
                true
            }
            IrOp::Div { dst_q, dst_r, lhs, rhs, signed, width } => {
                if width == IrWidth::W64 {
                    self.flush_ext_cache_invalidate();
                    let l = self.read_gpr64(lhs, 16);
                    let r = self.read_gpr64(rhs, 17);
                    let q_ins = if signed { sdiv64(25, l, r) } else { udiv64(25, l, r) };
                    self.sc.buf.emit(q_ins);
                    if dst_r.is_some() {
                        self.sc.buf.emit(a64::msub64(26, 25, r, l));
                    }
                    if dst_q.is_some() {
                        self.commit_gpr64(25, dst_q);
                    }
                    if dst_r.is_some() {
                        self.commit_gpr64(26, dst_r);
                    }
                } else {
                    self.flush_ext_cache_invalidate();
                    let l = self.read_gpr32(lhs, 16);
                    let r = self.read_gpr32(rhs, 17);
                    let q_ins = if signed { sdiv32(25, l, r) } else { udiv32(25, l, r) };
                    self.sc.buf.emit(q_ins);
                    if dst_r.is_some() {
                        self.sc.buf.emit(msub32(26, 25, r, l));
                    }
                    if dst_q.is_some() {
                        self.commit_gpr32(25, dst_q);
                    }
                    if dst_r.is_some() {
                        self.commit_gpr32(26, dst_r);
                    }
                }
                true
            }
            IrOp::Shift { dst, kind, src, amount, width, set_flags } => {
                self.emit_shift(dst, kind, src, amount, width, set_flags);
                true
            }
            IrOp::ShiftImm { dst, kind, src, amount, width, set_flags } => {
                self.emit_shift_imm(dst, kind, src, amount, width, set_flags);
                true
            }
            IrOp::ShiftCarry { dst, kind, src, amount, width, set_flags } => {
                self.flush_ext_cache_invalidate();
                if width == IrWidth::W64 {
                    self.emit_shift_carry64(dst, kind, src, amount, set_flags);
                    return true;
                }
                let s = self.read_gpr32(src, 16);
                if s != 16 {
                    self.sc.buf.emit(a64::mov32(16, s));
                }
                let a = self.read_gpr32(amount, 17);
                if a != 17 {
                    self.sc.buf.emit(a64::mov32(17, a));
                }
                let stub = match kind {
                    ShiftKind::Lsl => StubId::ShiftLslC,
                    ShiftKind::Lsr => StubId::ShiftLsrC,
                    ShiftKind::Asr => StubId::ShiftAsrC,
                    ShiftKind::Ror => StubId::ShiftRorC,
                };
                self.ensure_hw_flags();
                self.stub_call_raw(stub);
                self.commit_gpr32(16, dst);
                if !set_flags.is_empty() {
                    let want_nz =
                        set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
                    self.save_hw_flags_to_w23();
                    if want_nz {
                        self.sc
                            .buf
                            .emit(a64::ands32_reg(ZR, 16, 16, Shift::Lsl, 0));
                    }
                    let c = set_flags.contains(FlagMask::C).then_some(25);
                    self.update_logical_flags(set_flags, c);
                }
                true
            }
            IrOp::Rrx { dst, src, width: _, set_flags } => {
                self.flush_ext_cache_invalidate();
                self.save_hw_flags_to_w23();
                let s = self.read_gpr32(src, 16);
                let want_c = set_flags.contains(FlagMask::C);
                let want_nz = set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
                if want_c {
                    self.sc.buf.emit(a64::and32_imm(25, s, 1).unwrap());
                }
                self.sc.buf.emit(a64::lsr32_imm(16, s, 1));
                self.sc.buf.emit(a64::ubfx32(17, 23, 29, 1));
                let (d, spill) = self.dst_gpr32(dst, 16);
                self.sc
                    .buf
                    .emit(a64::orr32_reg(d, 16, 17, Shift::Lsl, 31));
                if want_nz {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                }
                if let Some(sp) = spill {
                    self.emit_str_spill32(d, sp);
                }
                if !set_flags.is_empty() {
                    let c = want_c.then_some(25);
                    self.update_logical_flags(set_flags, c);
                }
                true
            }
            IrOp::Clz { dst, src, width } => {
                if width == IrWidth::W64 {
                    let s = self.read_gpr64(src, 16);
                    self.sc.buf.emit(clz64(16, s));
                    self.commit_gpr64(16, dst);
                } else {
                    let s = self.read_gpr32(src, 16);
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    self.sc.buf.emit(a64::clz32(d, s));
                    if let Some(sp) = spill {
                        self.emit_str_spill32(d, sp);
                    }
                }
                true
            }
            IrOp::Bswap { dst, src, width } => {
                if width == IrWidth::W64 {
                    let s = self.read_gpr64(src, 16);
                    self.sc.buf.emit(rev64(16, s));
                    self.commit_gpr64(16, dst);
                } else {
                    let s = self.read_gpr32(src, 16);
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    match width {
                        IrWidth::W8 => {
                            self.sc.buf.emit(a64::uxtb32(d, s));
                        }
                        IrWidth::W16 => {
                            self.sc.buf.emit(a64::rev16_32(d, s));
                            self.sc.buf.emit(a64::uxth32(d, d));
                        }
                        _ => {
                            self.sc.buf.emit(a64::rev32(d, s));
                        }
                    }
                    if let Some(sp) = spill {
                        self.emit_str_spill32(d, sp);
                    }
                }
                true
            }
            IrOp::Rev16 { dst, src } => {
                let s = self.read_gpr32(src, 16);
                let (d, spill) = self.dst_gpr32(dst, 16);
                self.sc.buf.emit(a64::rev16_32(d, s));
                if let Some(sp) = spill {
                    self.emit_str_spill32(d, sp);
                }
                true
            }
            IrOp::RevSh { dst, src } => {
                let s = self.read_gpr32(src, 16);
                let (d, spill) = self.dst_gpr32(dst, 16);
                self.sc.buf.emit(a64::rev16_32(16, s));
                self.sc.buf.emit(a64::sxth32(d, 16));
                if let Some(sp) = spill {
                    self.emit_str_spill32(d, sp);
                }
                true
            }
            IrOp::Extend { dst, src, from, to, signed } => {
                if to == IrWidth::W64 {
                    let s = self.read_gpr64(src, 16);
                    match (from, signed) {
                        (IrWidth::W8, true) => self.sc.buf.emit(a64::sxtb64(16, s)),
                        (IrWidth::W8, false) => self.sc.buf.emit(a64::uxtb32(16, s)),
                        (IrWidth::W16, true) => self.sc.buf.emit(a64::sxth64(16, s)),
                        (IrWidth::W16, false) => self.sc.buf.emit(a64::uxth32(16, s)),
                        (IrWidth::W32, true) => self.sc.buf.emit(a64::sxtw64(16, s)),
                        (IrWidth::W32, false) => self.sc.buf.emit(a64::mov32(16, s)),
                        (IrWidth::W64, _) => self.sc.buf.emit(a64::mov64(16, s)),
                    };
                    self.commit_gpr64(16, dst);
                } else {
                    let s = self.read_gpr32(src, 16);
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    match (from, signed) {
                        (IrWidth::W8, true) => self.sc.buf.emit(a64::sxtb32(d, s)),
                        (IrWidth::W8, false) => self.sc.buf.emit(a64::uxtb32(d, s)),
                        (IrWidth::W16, true) => self.sc.buf.emit(a64::sxth32(d, s)),
                        (IrWidth::W16, false) => self.sc.buf.emit(a64::uxth32(d, s)),
                        _ => self.sc.buf.emit(a64::mov32(d, s)),
                    };
                    if let Some(sp) = spill {
                        self.emit_str_spill32(d, sp);
                    }
                }
                true
            }
            IrOp::BitExtract { dst, src, lsb, width, signed } => {
                if (lsb as u16 + width as u16) > 32 {
                    let s = self.read_gpr64(src, 16);
                    let ins = if signed {
                        sbfx64(16, s, lsb, width)
                    } else {
                        ubfx64(16, s, lsb, width)
                    };
                    self.sc.buf.emit(ins);
                    self.commit_gpr64(16, dst);
                } else {
                    let s = self.read_gpr32(src, 16);
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    let ins = if signed {
                        sbfx32(d, s, lsb, width)
                    } else {
                        a64::ubfx32(d, s, lsb, width)
                    };
                    self.sc.buf.emit(ins);
                    if let Some(sp) = spill {
                        self.emit_str_spill32(d, sp);
                    }
                }
                true
            }
            IrOp::BitInsert { dst, dst_in, src, lsb, width } => {
                if (lsb as u16 + width as u16) > 32 {
                    let di = self.read_gpr64(dst_in, 16);
                    if di != 16 {
                        self.sc.buf.emit(a64::mov64(16, di));
                    }
                    let s = self.read_gpr64(src, 17);
                    self.sc.buf.emit(a64::bfi64(16, s, lsb, width));
                    self.commit_gpr64(16, dst);
                } else {
                    let di = self.read_gpr32(dst_in, 16);
                    let mut s = self.read_gpr32(src, 17);
                    let (d, spill) = self.dst_gpr32(dst, 16);
                    if d == s && d != di {
                        self.sc.buf.emit(a64::mov32(17, s));
                        s = 17;
                    }
                    if d != di {
                        self.sc.buf.emit(a64::mov32(d, di));
                    }
                    self.sc.buf.emit(a64::bfi32(d, s, lsb, width));
                    if let Some(sp) = spill {
                        self.emit_str_spill32(d, sp);
                    }
                }
                true
            }
            IrOp::Saturate { dst, op: sop, lhs, rhs, width_bits } => {
                self.flush_ext_cache_invalidate();
                match sop {
                    SatOp::QAdd | SatOp::QSub | SatOp::QDAdd | SatOp::QDSub => {
                        let l = self.read_gpr32(lhs, 16);
                        let r = self.read_gpr32(rhs, 26);
                        self.sc.buf.emit(a64::sxtw64(27, l));
                        self.sc.buf.emit(a64::sxtw64(16, r));
                        if matches!(sop, SatOp::QDAdd | SatOp::QDSub) {
                            self.sc.buf.emit(a64::lsl64_imm(16, 16, 1));
                            self.emit_saturate(16, 16, 32, false);
                            self.sc.buf.emit(a64::sxtw64(16, 16));
                        }
                        if matches!(sop, SatOp::QAdd | SatOp::QDAdd) {
                            self.sc
                                .buf
                                .emit(a64::add64_reg(16, 27, 16, Shift::Lsl, 0));
                        } else {
                            self.sc
                                .buf
                                .emit(a64::sub64_reg(16, 27, 16, Shift::Lsl, 0));
                        }
                        let (d, spill) = self.dst_gpr32(dst, 16);
                        self.emit_saturate(d, 16, 32, false);
                        if let Some(sp) = spill {
                            self.emit_str_spill32(d, sp);
                        }
                    }
                    SatOp::SSat | SatOp::USat => {
                        let l = self.read_gpr32(lhs, 16);
                        self.sc.buf.emit(a64::sxtw64(16, l));
                        let (d, spill) = self.dst_gpr32(dst, 16);
                        self.emit_saturate(d, 16, width_bits as u32, sop == SatOp::USat);
                        if let Some(sp) = spill {
                            self.emit_str_spill32(d, sp);
                        }
                    }
                }
                true
            }
            IrOp::Pkh { dst, lhs, rhs, tb, shift } => {
                let n = self.read_gpr32(lhs, 16);
                let m = self.read_gpr32(rhs, 17);
                let (d, spill) = self.dst_gpr32(dst, 16);
                if tb {
                    let s = if shift == 0 { 31 } else { shift & 31 };
                    self.sc.buf.emit(a64::asr32_imm(17, m, s));
                    self.sc.buf.emit(a64::uxth32(17, 17));
                    self.sc
                        .buf
                        .emit(a64::and32_imm(16, n, 0xFFFF_0000).unwrap());
                    self.sc
                        .buf
                        .emit(a64::orr32_reg(d, 16, 17, Shift::Lsl, 0));
                } else {
                    let s = shift & 31;
                    self.sc.buf.emit(a64::uxth32(16, n));
                    self.sc.buf.emit(a64::lsl32_imm(17, m, s));
                    self.sc
                        .buf
                        .emit(a64::and32_imm(17, 17, 0xFFFF_0000).unwrap());
                    self.sc
                        .buf
                        .emit(a64::orr32_reg(d, 16, 17, Shift::Lsl, 0));
                }
                if let Some(sp) = spill {
                    self.emit_str_spill32(d, sp);
                }
                true
            }
            IrOp::SetCarry { val } => {
                self.save_hw_flags_to_w23();
                if val {
                    self.sc
                        .buf
                        .emit(a64::orr32_imm(23, 23, 1u32 << 29).unwrap());
                } else {
                    self.sc
                        .buf
                        .emit(a64::and32_imm(23, 23, !(1u32 << 29)).unwrap());
                }
                self.hw_nzcv_valid = false;
                true
            }

            // --- Memory ---
            IrOp::Load { dst, base, disp, width, signed, big_endian, .. } => {
                self.flush_ext_cache_invalidate();
                self.emit_load_single(dst, base, disp, width, signed, big_endian);
                true
            }
            IrOp::Store { base, disp, src, width, big_endian, .. } => {
                self.flush_ext_cache_invalidate();
                self.emit_store_single(base, disp, src, width, big_endian);
                true
            }
            IrOp::LoadFusedAlu { dst, op: fop, acc, base, disp, width: _, set_flags } => {
                self.flush_ext_cache_invalidate();
                self.emit_load_fused_alu(
                    dst,
                    fop,
                    acc,
                    base,
                    disp,
                    set_flags,
                    self.sc.live_flags_after[idx],
                );
                true
            }
            IrOp::LoadFp { dst, base, disp, double, big_endian, .. } => {
                self.flush_ext_cache_invalidate();
                self.emit_load_fp_single(dst, base, disp, double, big_endian);
                true
            }
            IrOp::StoreFp { base, disp, src, double, big_endian, .. } => {
                self.flush_ext_cache_invalidate();
                self.emit_store_fp_single(base, disp, src, double, big_endian);
                true
            }
            IrOp::PpcPsqLoad { dst0, dst1, base, disp, w, gqr_idx } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.emit_ppc_psq_load(dst0, dst1, base, disp, w, gqr_idx);
                true
            }
            IrOp::PpcPsqStore { src0, src1, base, disp, w, gqr_idx } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.emit_ppc_psq_store(src0, src1, base, disp, w, gqr_idx);
                true
            }

            // --- Floating-point ---
            IrOp::FpBin { dst, op: fop, lhs, rhs, double } => {
                if !double {
                    let l_is_s = matches!(self.vloc(lhs), VLoc::GuestFpS(_));
                    let r_is_s = matches!(self.vloc(rhs), VLoc::GuestFpS(_));
                    let d_is_s = matches!(self.vloc(dst), VLoc::GuestFpS(_));
                    let need_tmp = !l_is_s || !r_is_s || !d_is_s;
                    if need_tmp {
                        self.restore_vmla_scratch();
                        // Load both operands into GPRs first so `(Spill, GuestFpS(30))` never aliases.
                        self.load_fp_s_bits(lhs, 16);
                        self.load_fp_s_bits(rhs, 17);
                        self.emit_save_s30_s31();
                        self.sc.buf.emit(a64::fmov_s_from_w(30, 16));
                        self.sc.buf.emit(a64::fmov_s_from_w(31, 17));
                        let ins = match fop {
                            FpBinOp::Add => a64::fadd_s(30, 30, 31),
                            FpBinOp::Sub => a64::fsub_s(30, 30, 31),
                            FpBinOp::Mul => a64::fmul_s(30, 30, 31),
                            FpBinOp::Div => a64::fdiv_s(30, 30, 31),
                            FpBinOp::NMul => a64::fnmul_s(30, 30, 31),
                        };
                        self.sc.buf.emit(ins);
                        match self.vloc(dst) {
                            VLoc::GuestFpS(s) if s >= 30 => {
                                let off = arm32_offsets::SCRATCH_FP as u16 + ((s - 30) as u16) * 4;
                                self.sc.buf.emit(a64::str_s_uoff(30, 19, off));
                            }
                            VLoc::GuestFpS(s) => {
                                self.sc.buf.emit(a64::fmov_s(s, 30));
                            }
                            VLoc::Spill(slot) => {
                                self.sc.buf.emit(a64::fmov_w_from_s(16, 30));
                                self.emit_str_spill32(16, slot);
                            }
                            _ => {}
                        }
                        self.emit_restore_s30_s31();
                    } else {
                        let VLoc::GuestFpS(s1) = self.vloc(lhs) else { unreachable!() };
                        let VLoc::GuestFpS(s2) = self.vloc(rhs) else { unreachable!() };
                        let VLoc::GuestFpS(sd) = self.vloc(dst) else { unreachable!() };
                        self.restore_vmla_if_uses_s(s1);
                        self.restore_vmla_if_uses_s(s2);
                        self.restore_vmla_if_uses_s(sd);
                        let ins = match fop {
                            FpBinOp::Add => a64::fadd_s(sd, s1, s2),
                            FpBinOp::Sub => a64::fsub_s(sd, s1, s2),
                            FpBinOp::Mul => a64::fmul_s(sd, s1, s2),
                            FpBinOp::Div => a64::fdiv_s(sd, s1, s2),
                            FpBinOp::NMul => a64::fnmul_s(sd, s1, s2),
                        };
                        self.sc.buf.emit(ins);
                    }
                } else {
                    self.restore_vmla_scratch();
                    self.emit_save_s30_s31();
                    self.load_fp_d_into(30, lhs);
                    self.load_fp_d_into(31, rhs);
                    let ins = match fop {
                        FpBinOp::Add => a64::fadd_d(30, 30, 31),
                        FpBinOp::Sub => a64::fsub_d(30, 30, 31),
                        FpBinOp::Mul => a64::fmul_d(30, 30, 31),
                        FpBinOp::Div => a64::fdiv_d(30, 30, 31),
                        FpBinOp::NMul => a64::fnmul_d(30, 30, 31),
                    };
                    self.sc.buf.emit(ins);
                    self.store_fp_d_from(dst, 30);
                    self.emit_restore_s30_s31();
                }
                true
            }
            IrOp::FpUnary { dst, op: fop, src, double } => {
                if !double {
                    let s_is_s = matches!(self.vloc(src), VLoc::GuestFpS(_));
                    let d_is_s = matches!(self.vloc(dst), VLoc::GuestFpS(_));
                    let need_tmp = !s_is_s || !d_is_s;
                    if need_tmp {
                        self.restore_vmla_scratch();
                        self.emit_save_s30_s31();
                    }
                    let ss = match self.vloc(src) {
                        VLoc::GuestFpS(s) => {
                            if !need_tmp {
                                self.restore_vmla_if_uses_s(s);
                            }
                            s
                        }
                        _ => {
                            self.load_fp_s_bits(src, 16);
                            self.sc.buf.emit(a64::fmov_s_from_w(30, 16));
                            30
                        }
                    };
                    let (sd, spill) = match self.vloc(dst) {
                        VLoc::GuestFpS(s) => {
                            if !need_tmp {
                                self.restore_vmla_if_uses_s(s);
                            }
                            (s, None)
                        }
                        VLoc::Spill(slot) => (30, Some(slot)),
                        _ => (30, None),
                    };
                    match fop {
                        FpUnaryOp::Mov => {
                            if sd != ss {
                                self.sc.buf.emit(a64::fmov_s(sd, ss));
                            }
                        }
                        FpUnaryOp::Abs => {
                            self.sc.buf.emit(a64::fabs_s(sd, ss));
                        }
                        FpUnaryOp::Neg => {
                            self.sc.buf.emit(a64::fneg_s(sd, ss));
                        }
                        FpUnaryOp::PpcNeg => {
                            self.save_hw_flags_to_w23();
                            self.hw_nzcv_valid = false;
                            if sd != ss {
                                self.sc.buf.emit(a64::fmov_s(sd, ss));
                            }
                            self.sc.buf.emit(a64::fcmp_s(sd, sd));
                            self.sc.buf.emit(a64::b_cond(cond::VS, 2));
                            self.sc.buf.emit(a64::fneg_s(sd, sd));
                        }
                        FpUnaryOp::Sqrt => {
                            self.sc.buf.emit(a64::fsqrt_s(sd, ss));
                        }
                    }
                    if let Some(slot) = spill {
                        self.sc.buf.emit(a64::fmov_w_from_s(16, sd));
                        self.emit_str_spill32(16, slot);
                    } else if need_tmp && sd >= 30 {
                        let off = arm32_offsets::SCRATCH_FP as u16 + ((sd - 30) as u16) * 4;
                        self.sc.buf.emit(a64::str_s_uoff(sd, 19, off));
                    }
                    if need_tmp {
                        self.emit_restore_s30_s31();
                    }
                } else if fop == FpUnaryOp::Sqrt {
                    self.restore_vmla_scratch();
                    self.emit_save_s30_s31();
                    self.load_fp_d_into(30, src);
                    self.sc.buf.emit(a64::fsqrt_d(30, 30));
                    self.store_fp_d_from(dst, 30);
                    self.emit_restore_s30_s31();
                } else if fop == FpUnaryOp::PpcNeg {
                    self.restore_vmla_scratch();
                    self.save_hw_flags_to_w23();
                    self.hw_nzcv_valid = false;
                    self.emit_save_s30_s31();
                    self.load_fp_d_into(30, src);
                    self.sc.buf.emit(a64::fcmp_d(30, 30));
                    self.sc.buf.emit(a64::b_cond(cond::VS, 2));
                    self.sc.buf.emit(a64::fneg_d(30, 30));
                    self.store_fp_d_from(dst, 30);
                    self.emit_restore_s30_s31();
                } else {
                    // Bitwise double MOV / ABS / NEG preserving subnormals.
                    self.restore_vmla_scratch();
                    match self.vloc(src) {
                        VLoc::GuestFpD(d_src) => {
                            self.sc.buf.emit(a64::fmov_w_from_s(16, (d_src * 2) & 31));
                            self.sc
                                .buf
                                .emit(a64::fmov_w_from_s(17, (d_src * 2 + 1) & 31));
                        }
                        VLoc::Spill(slot) => {
                            self.emit_ldr_spill64(16, slot);
                            self.sc.buf.emit(a64::lsr64_imm(17, 16, 32));
                        }
                        VLoc::Const { val, .. } => {
                            self.sc.buf.mov_imm32(16, val as u32);
                            self.sc.buf.mov_imm32(17, (val >> 32) as u32);
                        }
                        _ => {
                            self.sc.buf.mov_imm32(16, 0);
                            self.sc.buf.mov_imm32(17, 0);
                        }
                    }
                    match fop {
                        FpUnaryOp::Abs => {
                            self.sc
                                .buf
                                .emit(a64::and32_imm(17, 17, 0x7FFF_FFFF).unwrap());
                        }
                        FpUnaryOp::Neg => {
                            self.sc
                                .buf
                                .emit(a64::eor32_imm(17, 17, 0x8000_0000).unwrap());
                        }
                        _ => {}
                    }
                    match self.vloc(dst) {
                        VLoc::GuestFpD(d_dst) => {
                            self.sc.buf.emit(a64::fmov_s_from_w((d_dst * 2) & 31, 16));
                            self.sc
                                .buf
                                .emit(a64::fmov_s_from_w((d_dst * 2 + 1) & 31, 17));
                        }
                        VLoc::Spill(slot) => {
                            self.sc.buf.emit(a64::bfi64(16, 17, 32, 32));
                            self.emit_str_spill64(16, slot);
                        }
                        _ => {}
                    }
                }
                true
            }
            IrOp::FpMla { dst, op: mop, acc, lhs, rhs, double } => {
                if matches!(mop, FpMlaOp::Fma | FpMlaOp::Fms | FpMlaOp::FmaS | FpMlaOp::FmsS) {
                    self.restore_vmla_scratch();
                    self.emit_save_s30_s31();
                    self.load_fp_d_into(30, lhs);
                    self.load_fp_d_into(31, rhs);
                    self.load_fp_d_into(29, acc);
                    let is_single = matches!(mop, FpMlaOp::FmaS | FpMlaOp::FmsS);
                    let is_sub = matches!(mop, FpMlaOp::Fms | FpMlaOp::FmsS);
                    if !is_single {
                        let ins = if is_sub {
                            a64::fnmsub_d(30, 30, 31, 29)
                        } else {
                            a64::fmadd_d(30, 30, 31, 29)
                        };
                        self.sc.buf.emit(ins);
                        self.store_fp_d_from(dst, 30);
                    } else {
                        self.save_hw_flags_to_w23();
                        self.hw_nzcv_valid = false;
                        let ins = if is_sub {
                            a64::fnmsub_d(28, 30, 31, 29)
                        } else {
                            a64::fmadd_d(28, 30, 31, 29)
                        };
                        self.sc.buf.emit(ins);
                        self.sc.buf.emit(a64::fmov_x_from_d(16, 28));
                        self.sc
                            .buf
                            .emit(a64::and32_imm(16, 16, 0x1FFF_FFFF).unwrap());
                        self.sc
                            .buf
                            .emit(a64::eor32_imm(16, 16, 0x1000_0000).unwrap());
                        let j_skip_tie = self.sc.buf.emit(a64::nop());
                        // Tie check only applies in RN=0 (round-to-nearest-even).
                        self.sc
                            .buf
                            .emit(a64::ldr64_uoff(16, 19, self.abi.ctx_fpscr));
                        self.sc.buf.emit(a64::ldr32_uoff(16, 16, 0));
                        self.sc.buf.emit(a64::and32_imm(16, 16, 3).unwrap());
                        let j_not_rn = self.sc.buf.emit(a64::nop());
                        // Exact Ole Møller 2Sum EFT on (a=d30, c=d31, b=d29, s=d28).
                        self.sc.buf.emit(if is_sub {
                            a64::fneg_d(26, 29)
                        } else {
                            a64::fmov_d(26, 29)
                        });
                        self.sc.buf.emit(a64::fsub_d(27, 26, 28)); // a_prime = b_s - s
                        self.sc.buf.emit(a64::fadd_d(25, 28, 27)); // b_prime = s + a_prime
                        self.sc.buf.emit(a64::fmadd_d(27, 30, 31, 27)); // delta_a = fma(a, c, a_prime)
                        self.sc.buf.emit(a64::fsub_d(26, 26, 25)); // delta_b = b_s - b_prime
                        self.sc.buf.emit(a64::fadd_d(26, 27, 26)); // err = delta_a + delta_b
                        self.sc.buf.emit(a64::fcmp_d_zero(26));
                        let j_nan = self.sc.buf.emit(a64::nop());
                        let j_eq = self.sc.buf.emit(a64::nop());
                        self.sc.buf.emit(a64::fmov_x_from_d(16, 28));
                        self.sc.buf.emit(a64::fmov_x_from_d(17, 26));
                        self.sc.buf.emit(a64::eor64_reg(17, 17, 16, Shift::Lsl, 0));
                        self.sc.buf.emit(a64::tbz(17, 63, 3));
                        self.sc.buf.emit(a64::sub64_imm(16, 16, 1, false));
                        self.sc.buf.emit(a64::b_rel(2));
                        self.sc.buf.emit(a64::add64_imm(16, 16, 1, false));
                        self.sc.buf.emit(a64::fmov_d_from_x(28, 16));
                        let p_skip = self.sc.buf.pos();
                        self.sc
                            .buf
                            .patch(j_skip_tie, a64::cbnz32(16, p_skip as i32 - j_skip_tie as i32));
                        self.sc
                            .buf
                            .patch(j_not_rn, a64::cbnz32(16, p_skip as i32 - j_not_rn as i32));
                        self.sc
                            .buf
                            .patch(j_nan, a64::b_cond(cond::VS, p_skip as i32 - j_nan as i32));
                        self.sc
                            .buf
                            .patch(j_eq, a64::b_cond(cond::EQ, p_skip as i32 - j_eq as i32));
                        self.sc.buf.emit(a64::fcvt_s_from_d(28, 28));
                        self.sc.buf.emit(a64::fcvt_d_from_s(28, 28));
                        self.store_fp_d_from(dst, 28);
                    }
                    self.emit_restore_s30_s31();
                    return true;
                }
                // ARM VFPv2 multiply-accumulate rounds the product FIRST (non-fused!).
                if !double {
                    if let (VLoc::GuestFpS(s_acc), VLoc::GuestFpS(s_lhs), VLoc::GuestFpS(s_rhs), VLoc::GuestFpS(sd)) =
                        (self.vloc(acc), self.vloc(lhs), self.vloc(rhs), self.vloc(dst))
                    {
                        if let Some(tmp) = self.ensure_vmla_scratch() {
                            if mop == FpMlaOp::NMla {
                                self.sc.buf.emit(a64::fnmul_s(tmp, s_lhs, s_rhs));
                                self.sc.buf.emit(a64::fsub_s(sd, tmp, s_acc));
                            } else {
                                self.sc.buf.emit(a64::fmul_s(tmp, s_lhs, s_rhs));
                                match mop {
                                    FpMlaOp::Mla => self.sc.buf.emit(a64::fadd_s(sd, s_acc, tmp)),
                                    FpMlaOp::Mls => self.sc.buf.emit(a64::fsub_s(sd, s_acc, tmp)),
                                    FpMlaOp::NMls => self.sc.buf.emit(a64::fsub_s(sd, tmp, s_acc)),
                                    _ => unreachable!(),
                                };
                            }
                        } else {
                            self.restore_vmla_scratch();
                            let used =
                                (1u32 << s_acc) | (1u32 << s_lhs) | (1u32 << s_rhs) | (1u32 << sd);
                            let free = !(self.used_vfp_mask | used);
                            let tmp = if free != 0 {
                                (31 - free.leading_zeros()) as u8
                            } else {
                                (0..32u8)
                                    .rev()
                                    .find(|&r| (used & (1u32 << r)) == 0)
                                    .unwrap_or(27)
                            };
                            self.sc.buf.emit(a64::fmov_w_from_s(16, tmp));
                            if mop == FpMlaOp::NMla {
                                self.sc.buf.emit(a64::fnmul_s(tmp, s_lhs, s_rhs));
                                self.sc.buf.emit(a64::fsub_s(sd, tmp, s_acc));
                            } else {
                                self.sc.buf.emit(a64::fmul_s(tmp, s_lhs, s_rhs));
                                match mop {
                                    FpMlaOp::Mla => self.sc.buf.emit(a64::fadd_s(sd, s_acc, tmp)),
                                    FpMlaOp::Mls => self.sc.buf.emit(a64::fsub_s(sd, s_acc, tmp)),
                                    FpMlaOp::NMls => self.sc.buf.emit(a64::fsub_s(sd, tmp, s_acc)),
                                    _ => unreachable!(),
                                };
                            }
                            self.sc.buf.emit(a64::fmov_s_from_w(tmp, 16));
                        }
                    } else {
                        // General spill-safe path: load bits into w16/w17/w25 before touching s29/s30/s31.
                        self.flush_ext_cache_invalidate();
                        self.restore_vmla_scratch();
                        self.load_fp_s_bits(lhs, 16);
                        self.load_fp_s_bits(rhs, 17);
                        self.load_fp_s_bits(acc, 25);
                        self.emit_save_s30_s31();
                        self.sc.buf.emit(a64::fmov_w_from_s(26, 29));
                        self.sc.buf.emit(a64::fmov_s_from_w(30, 16));
                        self.sc.buf.emit(a64::fmov_s_from_w(31, 17));
                        self.sc.buf.emit(a64::fmov_s_from_w(29, 25));
                        if mop == FpMlaOp::NMla {
                            self.sc.buf.emit(a64::fnmul_s(30, 30, 31));
                            self.sc.buf.emit(a64::fsub_s(30, 30, 29));
                        } else {
                            self.sc.buf.emit(a64::fmul_s(30, 30, 31));
                            match mop {
                                FpMlaOp::Mla => self.sc.buf.emit(a64::fadd_s(30, 29, 30)),
                                FpMlaOp::Mls => self.sc.buf.emit(a64::fsub_s(30, 29, 30)),
                                FpMlaOp::NMls => self.sc.buf.emit(a64::fsub_s(30, 30, 29)),
                                _ => unreachable!(),
                            };
                        }
                        self.sc.buf.emit(a64::fmov_w_from_s(16, 30));
                        self.sc.buf.emit(a64::fmov_s_from_w(29, 26));
                        self.emit_restore_s30_s31();
                        match self.vloc(dst) {
                            VLoc::GuestFpS(sd) => {
                                self.sc.buf.emit(a64::fmov_s_from_w(sd, 16));
                            }
                            VLoc::Spill(slot) => self.emit_str_spill32(16, slot),
                            _ => {}
                        }
                    }
                } else {
                    self.restore_vmla_scratch();
                    self.emit_save_s30_s31();
                    self.load_fp_d_into(30, lhs);
                    self.load_fp_d_into(31, rhs);
                    if mop == FpMlaOp::NMla {
                        self.sc.buf.emit(a64::fnmul_d(30, 30, 31));
                        self.load_fp_d_into(31, acc);
                        self.sc.buf.emit(a64::fsub_d(30, 30, 31));
                    } else {
                        self.sc.buf.emit(a64::fmul_d(30, 30, 31));
                        self.load_fp_d_into(31, acc);
                        match mop {
                            FpMlaOp::Mla => self.sc.buf.emit(a64::fadd_d(30, 31, 30)),
                            FpMlaOp::Mls => self.sc.buf.emit(a64::fsub_d(30, 31, 30)),
                            FpMlaOp::NMls => self.sc.buf.emit(a64::fsub_d(30, 30, 31)),
                            _ => unreachable!(),
                        };
                    }
                    self.store_fp_d_from(dst, 30);
                    self.emit_restore_s30_s31();
                }
                true
            }
            IrOp::FpCmp { lhs, rhs, double, quiet: _ } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                // `VCMP`/`VCMPE` updates only `FPSCR[31:28]`, never CPSR `NZCV`.
                // Preserve authoritative guest `NZCV` in `w23` before `fcmp` overwrites hw flags.
                self.save_hw_flags_to_w23();
                self.hw_nzcv_valid = false;
                if !double {
                    let l_is_s = matches!(self.vloc(lhs), VLoc::GuestFpS(_));
                    let r_is_s = rhs.is_none() || matches!(self.vloc(rhs), VLoc::GuestFpS(_));
                    let need_tmp = !l_is_s || !r_is_s;
                    if need_tmp {
                        self.load_fp_s_bits(lhs, 16);
                        if rhs.is_some() {
                            self.load_fp_s_bits(rhs, 17);
                        }
                        self.emit_save_s30_s31();
                        self.sc.buf.emit(a64::fmov_s_from_w(30, 16));
                        if rhs.is_none() {
                            self.sc.buf.emit(a64::fcmp_s_zero(30));
                        } else {
                            self.sc.buf.emit(a64::fmov_s_from_w(31, 17));
                            self.sc.buf.emit(a64::fcmp_s(30, 31));
                        }
                        self.emit_restore_s30_s31();
                    } else {
                        let VLoc::GuestFpS(s1) = self.vloc(lhs) else { unreachable!() };
                        if rhs.is_none() {
                            self.sc.buf.emit(a64::fcmp_s_zero(s1));
                        } else {
                            let VLoc::GuestFpS(s2) = self.vloc(rhs) else { unreachable!() };
                            self.sc.buf.emit(a64::fcmp_s(s1, s2));
                        }
                    }
                } else {
                    self.emit_save_s30_s31();
                    self.load_fp_d_into(30, lhs);
                    if rhs.is_none() {
                        self.sc.buf.emit(a64::fcmp_d_zero(30));
                    } else {
                        self.load_fp_d_into(31, rhs);
                        self.sc.buf.emit(a64::fcmp_d(30, 31));
                    }
                    self.emit_restore_s30_s31();
                }
                // Update `(*ctx.fpscr)[31:28]` only; keep `hw_nzcv_valid = false` so guest `NZCV`
                // stays preserved in `w23` until restored by `ensure_hw_flags()` (or overwritten by `VMRS`).
                self.sc.buf.emit(a64::mrs_nzcv(16));
                self.sc
                    .buf
                    .emit(a64::ldr64_uoff(17, 19, self.abi.ctx_fpscr));
                self.sc.buf.emit(a64::ldr32_uoff(25, 17, 0));
                self.sc
                    .buf
                    .emit(a64::and32_imm(25, 25, 0x0FFF_FFFF).unwrap());
                self.sc
                    .buf
                    .emit(a64::orr32_reg(25, 25, 16, Shift::Lsl, 0));
                self.sc.buf.emit(a64::str32_uoff(25, 17, 0));
                true
            }
            IrOp::FpCvt { dst, src, kind } => {
                self.restore_vmla_scratch();
                match kind {
                    FpCvtKind::F32ToF64 => {
                        self.emit_save_s30_s31();
                        match self.vloc(src) {
                            VLoc::GuestFpS(s) if s >= 30 => {
                                let slot = arm32_offsets::SCRATCH_FP as u16 + ((s - 30) as u16) * 4;
                                self.sc.buf.emit(a64::ldr_s_uoff(30, 19, slot));
                                self.sc.buf.emit(a64::fcvt_d_from_s(30, 30));
                            }
                            VLoc::GuestFpS(s) => {
                                self.sc.buf.emit(a64::fcvt_d_from_s(30, s));
                            }
                            VLoc::Spill(slot) => {
                                self.emit_ldr_spill_s(30, slot);
                                self.sc.buf.emit(a64::fcvt_d_from_s(30, 30));
                            }
                            _ => {
                                self.sc.buf.emit(a64::fmov_d_from_x(30, ZR));
                            }
                        }
                        self.store_fp_d_from(dst, 30);
                        self.emit_restore_s30_s31();
                    }
                    FpCvtKind::F64ToF32 => {
                        self.emit_save_s30_s31();
                        self.load_fp_d_into(30, src);
                        match self.vloc(dst) {
                            VLoc::GuestFpS(s) if s >= 30 => {
                                self.sc.buf.emit(a64::fcvt_s_from_d(30, 30));
                                let slot = arm32_offsets::SCRATCH_FP as u16 + ((s - 30) as u16) * 4;
                                self.sc.buf.emit(a64::str_s_uoff(30, 19, slot));
                            }
                            VLoc::GuestFpS(s) => {
                                self.sc.buf.emit(a64::fcvt_s_from_d(s, 30));
                            }
                            VLoc::Spill(slot) => {
                                self.sc.buf.emit(a64::fcvt_s_from_d(30, 30));
                                self.emit_str_spill_s(30, slot);
                            }
                            _ => {}
                        }
                        self.emit_restore_s30_s31();
                    }
                    FpCvtKind::RoundF32 => {
                        self.emit_save_s30_s31();
                        self.load_fp_d_into(30, src);
                        self.sc.buf.emit(a64::fcvt_s_from_d(30, 30));
                        self.sc.buf.emit(a64::fcvt_d_from_s(30, 30));
                        self.store_fp_d_from(dst, 30);
                        self.emit_restore_s30_s31();
                    }
                    FpCvtKind::Force25Bit => {
                        self.emit_save_s30_s31();
                        self.load_fp_d_into(30, src);
                        self.sc.buf.emit(a64::urshr_d_imm(30, 30, 28));
                        self.sc.buf.emit(a64::shl_d_imm(30, 30, 28));
                        self.store_fp_d_from(dst, 30);
                        self.emit_restore_s30_s31();
                    }
                    FpCvtKind::F32ToS32 | FpCvtKind::F32ToU32 | FpCvtKind::S32ToF32 | FpCvtKind::U32ToF32 => {
                        let need_tmp = !matches!(self.vloc(src), VLoc::GuestFpS(_))
                            || !matches!(self.vloc(dst), VLoc::GuestFpS(_));
                        if need_tmp {
                            self.emit_save_s30_s31();
                        }
                        let ss = match self.vloc(src) {
                            VLoc::GuestFpS(s) => s,
                            _ => {
                                self.load_fp_s_bits(src, 16);
                                self.sc.buf.emit(a64::fmov_s_from_w(30, 16));
                                30
                            }
                        };
                        let (sd, spill) = match self.vloc(dst) {
                            VLoc::GuestFpS(s) => (s, None),
                            VLoc::Spill(slot) => (30, Some(slot)),
                            _ => (30, None),
                        };
                        let ins = match kind {
                            FpCvtKind::F32ToS32 => a64::fcvtzs_s_asimd(sd, ss),
                            FpCvtKind::F32ToU32 => a64::fcvtzu_s_asimd(sd, ss),
                            FpCvtKind::S32ToF32 => a64::scvtf_s_asimd(sd, ss),
                            _ => a64::ucvtf_s_asimd(sd, ss),
                        };
                        self.sc.buf.emit(ins);
                        if let Some(slot) = spill {
                            self.sc.buf.emit(a64::fmov_w_from_s(16, sd));
                            self.emit_str_spill32(16, slot);
                        } else if need_tmp && sd >= 30 {
                            let off = arm32_offsets::SCRATCH_FP as u16 + ((sd - 30) as u16) * 4;
                            self.sc.buf.emit(a64::str_s_uoff(sd, 19, off));
                        }
                        if need_tmp {
                            self.emit_restore_s30_s31();
                        }
                    }
                    FpCvtKind::F64ToS32 | FpCvtKind::F64ToU32 => {
                        self.emit_save_s30_s31();
                        self.load_fp_d_into(30, src);
                        let ins = if kind == FpCvtKind::F64ToS32 {
                            a64::fcvtzs_w_from_d(16, 30)
                        } else {
                            a64::fcvtzu_w_from_d(16, 30)
                        };
                        self.sc.buf.emit(ins);
                        self.emit_restore_s30_s31();
                        match self.vloc(dst) {
                            VLoc::GuestFpS(sd) => {
                                self.sc.buf.emit(a64::fmov_s_from_w(sd, 16));
                            }
                            VLoc::Spill(slot) => self.emit_str_spill32(16, slot),
                            _ => {}
                        }
                    }
                    FpCvtKind::S32ToF64 | FpCvtKind::U32ToF64 => {
                        self.load_fp_s_bits(src, 16);
                        self.emit_save_s30_s31();
                        let ins = if kind == FpCvtKind::S32ToF64 {
                            a64::scvtf_d_from_w(30, 16)
                        } else {
                            a64::ucvtf_d_from_w(30, 16)
                        };
                        self.sc.buf.emit(ins);
                        self.store_fp_d_from(dst, 30);
                        self.emit_restore_s30_s31();
                    }
                }
                true
            }
            IrOp::FpFromGpr { dst, src_lo, src_hi, double } => {
                if !double {
                    let lo = self.read_gpr32(src_lo, 16);
                    match self.vloc(dst) {
                        VLoc::GuestFpS(sd) => {
                            self.restore_vmla_if_uses_s(sd);
                            self.sc.buf.emit(a64::fmov_s_from_w(sd, lo));
                        }
                        VLoc::Spill(slot) => self.emit_str_spill32(lo, slot),
                        _ => {}
                    }
                } else {
                    self.restore_vmla_scratch();
                    let lo = self.read_gpr32(src_lo, 16);
                    let hi = if src_hi.is_some() {
                        self.read_gpr32(src_hi, 17)
                    } else {
                        ZR
                    };
                    match self.vloc(dst) {
                        VLoc::GuestFpD(d) => {
                            self.sc.buf.emit(a64::fmov_s_from_w((d * 2) & 31, lo));
                            self.sc.buf.emit(a64::fmov_s_from_w((d * 2 + 1) & 31, hi));
                        }
                        VLoc::Spill(slot) => {
                            if lo != 16 {
                                self.sc.buf.emit(a64::mov32(16, lo));
                            }
                            self.sc.buf.emit(a64::bfi64(16, hi, 32, 32));
                            self.emit_str_spill64(16, slot);
                        }
                        _ => {}
                    }
                }
                true
            }
            IrOp::GprFromFp { dst_lo, dst_hi, src, double } => {
                if !double {
                    let (d, spill) = self.dst_gpr32(dst_lo, 16);
                    self.load_fp_s_bits(src, d);
                    if let Some(slot) = spill {
                        self.emit_str_spill32(d, slot);
                    }
                } else {
                    self.restore_vmla_scratch();
                    match self.vloc(src) {
                        VLoc::GuestFpD(d) => {
                            if dst_lo.is_some() {
                                let (dl, spill) = self.dst_gpr32(dst_lo, 16);
                                self.sc.buf.emit(a64::fmov_w_from_s(dl, (d * 2) & 31));
                                if let Some(slot) = spill {
                                    self.emit_str_spill32(dl, slot);
                                }
                            }
                            if dst_hi.is_some() {
                                let (dh, spill) = self.dst_gpr32(dst_hi, 17);
                                self.sc.buf.emit(a64::fmov_w_from_s(dh, (d * 2 + 1) & 31));
                                if let Some(slot) = spill {
                                    self.emit_str_spill32(dh, slot);
                                }
                            }
                        }
                        VLoc::Spill(slot) => {
                            self.emit_ldr_spill64(16, slot);
                            if dst_lo.is_some() {
                                self.commit_gpr32(16, dst_lo);
                            }
                            if dst_hi.is_some() {
                                self.sc.buf.emit(a64::lsr64_imm(17, 16, 32));
                                self.commit_gpr32(17, dst_hi);
                            }
                        }
                        _ => {}
                    }
                }
                true
            }

            // --- Runtime & control ---
            IrOp::BudgetCheck { guest_pc, count } => {
                if !self.options.emit_budget_checks {
                    return true;
                }
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                if count <= 0xFFF {
                    self.sc
                        .buf
                        .emit(a64::sub64_imm(22, 22, count as u16, false));
                } else {
                    self.sc.buf.mov_imm32(16, count);
                    self.sc
                        .buf
                        .emit(a64::sub64_reg(22, 22, 16, Shift::Lsl, 0));
                }
                let tbnz_patch = self.sc.buf.emit(a64::nop());
                let resume_word = self.sc.buf.pos();
                self.push_cold_stub(ColdStub {
                    branch_patch: None,
                    tbnz_patch: Some((tbnz_patch, 22, 63)),
                    fault_word: None,
                    preserve_temps: false,
                    resume_word,
                    addr_reg: None,
                    need_msr_nzcv: !self.hw_nzcv_valid,
                    entry_vmla: None,
                    resume_vmla: None,
                    kind: ColdKind::BudgetExit { guest_pc, count },
                });
                true
            }
            IrOp::StaleCheck { guest_pc } => {
                if !self.allow_stale || !self.options.emit_stale_checks {
                    return true;
                }
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                self.sc
                    .buf
                    .emit(a64::ldr64_uoff(16, 19, self.abi.stale_ptr));
                self.sc.buf.emit(a64::cbz64(16, 2));
                let j_stale = self.sc.buf.emit(a64::nop());
                let resume_entry = self.sc.buf.pos();
                self.sc.stale_check =
                    Some((j_stale, resume_entry, guest_pc, self.func.func_idx as usize));
                true
            }
            IrOp::ArmMediaParallel { guest_pc, opcode } => {
                self.emit_arm_media_parallel(guest_pc, opcode);
                true
            }
            IrOp::ArmVfpVectorGuard { guest_pc, opcode } => {
                self.emit_vfp_vector_guard_standalone(guest_pc, opcode);
                true
            }
            IrOp::ArmVfpToInt { guest_pc, opcode } => {
                self.emit_arm_vfp_to_int(guest_pc, opcode);
                true
            }
            IrOp::PpcHelper { kind, arg0, arg1, imm } => {
                let packed = ((kind as u32) << 29) | (imm & 0x1FFF_FFFF);
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                let a0 = if arg0.is_some() { self.read_gpr32(arg0, 16) } else { ZR };
                if a0 != 16 {
                    self.sc.buf.emit(a64::mov32(16, a0));
                }
                let a1 = if arg1.is_some() { self.read_gpr32(arg1, 17) } else { ZR };
                if a1 != 17 {
                    self.sc.buf.emit(a64::mov32(17, a1));
                }
                self.sc.buf.mov_imm32(26, packed);
                self.ensure_hw_flags();
                self.stub_call_raw(StubId::PpcHelper);
                self.hw_nzcv_valid = true;
                self.emit_check_unwind();
                true
            }
            IrOp::Interpret { guest_pc, opcode } => {
                self.emit_interpret(guest_pc, opcode);
                if !self.abi.sync_arm32_pins {
                    if self.extra_frame > 0 {
                        self.sc.buf.emit(a64::mov_sp(SP, 29));
                    }
                    self.stub_jump(StubId::IndirectJump);
                    return false;
                }
                true
            }
            IrOp::Svc { next_pc, imm } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                if self.abi.sync_arm32_pins {
                    self.sc.buf.mov_imm32(15, next_pc);
                } else {
                    self.sc.buf.mov_imm32(16, next_pc);
                    self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                }
                self.sc.buf.mov_imm32(16, imm);
                self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.ctx_svc));
                self.sc.buf.mov_imm32(28, EXIT_SVC);
                self.emit_epilogue_jump();
                false
            }
            IrOp::ClearExclusive => {
                self.sc.buf.emit(a64::strb_uoff(ZR, 19, self.abi.ctx_exclusive));
                true
            }
            IrOp::SetExclusive { addr } => {
                let r_addr = self.read_gpr32(addr, 16);
                self.sc.buf.mov_imm32(17, 1);
                self.sc.buf.emit(a64::strb_uoff(17, 19, self.abi.ctx_exclusive));
                self.sc.buf.emit(a64::str32_uoff(r_addr, 19, self.abi.ctx_excl_addr));
                true
            }
            IrOp::CheckAndClearExclusive { dst, addr } => {
                let r_addr = self.read_gpr32(addr, 16);
                self.sc.buf.emit(a64::ldrb_uoff(17, 19, self.abi.ctx_exclusive));
                self.sc.buf.emit(a64::strb_uoff(ZR, 19, self.abi.ctx_exclusive));
                let j_fail1 = self.sc.buf.emit(a64::nop());
                self.sc.buf.emit(a64::ldr32_uoff(17, 19, self.abi.ctx_excl_addr));
                // Non-flag-setting `sub` preserves live hardware NZCV.
                self.sc.buf.emit(a64::sub32_reg(17, 17, r_addr, Shift::Lsl, 0));
                let j_fail2 = self.sc.buf.emit(a64::nop());
                self.sc.buf.mov_imm32(17, 1);
                let j_done = self.sc.buf.emit(a64::nop());
                let fail_pos = self.sc.buf.pos();
                self.sc.buf.patch(j_fail1, a64::cbz32(17, fail_pos as i32 - j_fail1 as i32));
                self.sc.buf.patch(j_fail2, a64::cbnz32(17, fail_pos as i32 - j_fail2 as i32));
                self.sc.buf.mov_imm32(17, 0);
                let done_pos = self.sc.buf.pos();
                self.sc.buf.patch(j_done, a64::b_rel(done_pos as i32 - j_done as i32));
                self.commit_gpr32(17, dst);
                true
            }
            IrOp::BranchZero { src, invert, width, target_block, fallthrough_block } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                let is64 = width == IrWidth::W64;
                let reg = if is64 {
                    self.read_gpr64(src, 16)
                } else {
                    self.read_gpr32(src, 16)
                };
                if target_block == cur_block + 1 && fallthrough_block != cur_block + 1 {
                    let p = self.sc.buf.emit(a64::nop());
                    self.record_far_cond(p);
                    self.local_cond_untrampolined += 1;
                    self.sc.local_patches.push(LocalBlockPatch {
                        at_word: p,
                        target_block: fallthrough_block,
                        kind: LocalPatchKind::Cbz { reg, invert: !invert, is64 },
                        trampolined: false,
                    });
                    true
                } else {
                    let p = self.sc.buf.emit(a64::nop());
                    self.record_far_cond(p);
                    self.local_cond_untrampolined += 1;
                    self.sc.local_patches.push(LocalBlockPatch {
                        at_word: p,
                        target_block,
                        kind: LocalPatchKind::Cbz { reg, invert, is64 },
                        trampolined: false,
                    });
                    if fallthrough_block != cur_block + 1 {
                        let p2 = self.sc.buf.emit(a64::nop());
                        self.sc.local_patches.push(LocalBlockPatch {
                            at_word: p2,
                            target_block: fallthrough_block,
                            kind: LocalPatchKind::Uncond,
                            trampolined: false,
                        });
                        false
                    } else {
                        true
                    }
                }
            }
            IrOp::Branch { target_block } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                if target_block == cur_block + 1 {
                    return true;
                }
                let p = self.sc.buf.emit(a64::nop());
                self.sc.local_patches.push(LocalBlockPatch {
                    at_word: p,
                    target_block,
                    kind: LocalPatchKind::Uncond,
                    trampolined: false,
                });
                false
            }
            IrOp::BranchCond { cond, target_block, fallthrough_block } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                if cond == IrCond::Al {
                    if target_block == cur_block + 1 {
                        return true;
                    }
                    let p = self.sc.buf.emit(a64::nop());
                    self.sc.local_patches.push(LocalBlockPatch {
                        at_word: p,
                        target_block,
                        kind: LocalPatchKind::Uncond,
                        trampolined: false,
                    });
                    false
                } else if target_block == cur_block + 1 && fallthrough_block != cur_block + 1 {
                    let p = self.sc.buf.emit(a64::nop());
                    self.record_far_cond(p);
                    self.local_cond_untrampolined += 1;
                    self.sc.local_patches.push(LocalBlockPatch {
                        at_word: p,
                        target_block: fallthrough_block,
                        kind: LocalPatchKind::Cond(cond::invert(cond.to_u8())),
                        trampolined: false,
                    });
                    true
                } else {
                    let p = self.sc.buf.emit(a64::nop());
                    self.record_far_cond(p);
                    self.local_cond_untrampolined += 1;
                    self.sc.local_patches.push(LocalBlockPatch {
                        at_word: p,
                        target_block,
                        kind: LocalPatchKind::Cond(cond.to_u8()),
                        trampolined: false,
                    });
                    if fallthrough_block != cur_block + 1 {
                        let p2 = self.sc.buf.emit(a64::nop());
                        self.sc.local_patches.push(LocalBlockPatch {
                            at_word: p2,
                            target_block: fallthrough_block,
                            kind: LocalPatchKind::Uncond,
                            trampolined: false,
                        });
                        false
                    } else {
                        true
                    }
                }
            }
            IrOp::CallDirect { target_key, link_pc, caller_thumb, callee_thumb, .. } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                let pc_mask = if self.abi.has_thumb { !1u32 } else { !3u32 };
                let link = if self.abi.has_thumb && caller_thumb { link_pc | 1 } else { link_pc };
                let target = target_key & pc_mask;
                let is_direct = self.known_targets.contains(target_key);
                let is_leaf = is_direct && self.leaf_targets.contains(target_key);
                let pure_return = is_leaf
                    && caller_thumb == callee_thumb
                    && self.pure_return_targets.contains(target_key);

                if self.abi.guest_arch == GuestArch::Arm32 {
                    self.sc.buf.mov_imm32(14, link);
                }
                if !is_direct {
                    if self.abi.sync_arm32_pins {
                        self.sc.buf.mov_imm32(15, target);
                    } else {
                        self.sc.buf.mov_imm32(16, target);
                        self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                    }
                }
                if self.abi.has_thumb && callee_thumb != caller_thumb {
                    if callee_thumb {
                        self.sc.buf.mov_imm32(16, 1);
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(16, 19, self.abi.ctx_thumb));
                    } else {
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(ZR, 19, self.abi.ctx_thumb));
                    }
                }
                if !is_leaf {
                    self.sc.buf.emit(a64::lsr32_imm(16, 24, 11));
                    let p_depth = self.sc.buf.emit(a64::nop());
                    self.record_far_cond(p_depth);
                    self.depth_overflow_untrampolined += 1;
                    self.sc.depth_overflow_patches.push(DepthPatch {
                        site: p_depth,
                        target,
                        trampolined: false,
                    });
                    self.sc.buf.emit(a64::add32_imm(24, 24, 1, false));
                }
                if is_direct {
                    let at = self.sc.buf.emit(a64::nop());
                    self.sc.relocs.push(Reloc {
                        local_word: at as u32,
                        kind: RelocKind::DirectCall(target_key),
                    });
                } else {
                    self.stub_call(StubId::IndirectCall);
                }
                self.hw_nzcv_valid = true;
                if !is_leaf {
                    self.sc.buf.emit(a64::sub32_imm(24, 24, 1, false));
                }
                self.emit_post_call_guard(link, caller_thumb, pure_return);
                if self.abi.has_thumb && !self.options.verify_return_pc && callee_thumb != caller_thumb {
                    if caller_thumb {
                        self.sc.buf.mov_imm32(16, 1);
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(16, 19, self.abi.ctx_thumb));
                    } else {
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(ZR, 19, self.abi.ctx_thumb));
                    }
                }
                true
            }
            IrOp::TailJumpDirect { target_key, target_thumb } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                let pc_mask = if self.abi.has_thumb { !1u32 } else { !3u32 };
                if self.abi.has_thumb && target_thumb != cur_thumb {
                    if target_thumb {
                        self.sc.buf.mov_imm32(16, 1);
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(16, 19, self.abi.ctx_thumb));
                    } else {
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(ZR, 19, self.abi.ctx_thumb));
                    }
                }
                if self.extra_frame > 0 {
                    self.sc.buf.emit(a64::mov_sp(SP, 29));
                }
                if self.known_targets.contains(target_key) {
                    let at = self.sc.buf.emit(a64::nop());
                    self.sc.relocs.push(Reloc {
                        local_word: at as u32,
                        kind: RelocKind::DirectTailJump(target_key),
                    });
                } else {
                    if self.abi.sync_arm32_pins {
                        self.sc.buf.mov_imm32(15, target_key & pc_mask);
                    } else {
                        self.sc.buf.mov_imm32(16, target_key & pc_mask);
                        self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                    }
                    self.stub_jump(StubId::IndirectJump);
                }
                false
            }
            IrOp::CallIndirect { target, link_pc, caller_thumb } => {
                let t = self.read_gpr32(target, 16);
                if t != 16 {
                    self.sc.buf.emit(a64::mov32(16, t));
                }
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                let link = if self.abi.has_thumb && caller_thumb { link_pc | 1 } else { link_pc };
                if self.abi.guest_arch == GuestArch::Arm32 {
                    self.sc.buf.mov_imm32(14, link);
                }
                if self.abi.has_thumb {
                    self.sc.buf.emit(a64::and32_imm(17, 16, 1).unwrap());
                    self.sc
                        .buf
                        .emit(a64::strb_uoff(17, 19, self.abi.ctx_thumb));
                    self.sc
                        .buf
                        .emit(a64::and32_imm(15, 16, !3u32).unwrap());
                    self.sc.buf.emit(a64::cbz32(17, 2));
                    self.sc
                        .buf
                        .emit(a64::and32_imm(15, 16, !1u32).unwrap());
                } else {
                    self.sc.buf.emit(a64::and32_imm(16, 16, !3u32).unwrap());
                    self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                }

                self.sc.buf.emit(a64::lsr32_imm(17, 24, 11));
                self.sc.buf.emit(a64::cbz32(17, 3));
                self.sc.buf.mov_imm32(28, EXIT_UNWIND);
                let p_ep = self.sc.buf.emit(a64::nop());
                self.sc.epilogue_patches.push(p_ep);
                self.sc.buf.emit(a64::add32_imm(24, 24, 1, false));

                self.stub_call(StubId::IndirectCall);
                self.hw_nzcv_valid = true;
                self.sc.buf.emit(a64::sub32_imm(24, 24, 1, false));
                self.emit_post_call_guard(link, caller_thumb, false);
                if self.abi.has_thumb && !self.options.verify_return_pc {
                    if caller_thumb {
                        self.sc.buf.mov_imm32(16, 1);
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(16, 19, self.abi.ctx_thumb));
                    } else {
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(ZR, 19, self.abi.ctx_thumb));
                    }
                }
                true
            }
            IrOp::JumpIndirect { target } => {
                let t = self.read_gpr32(target, 16);
                if t != 16 {
                    self.sc.buf.emit(a64::mov32(16, t));
                }
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                if self.abi.has_thumb {
                    self.sc.buf.emit(a64::and32_imm(17, 16, 1).unwrap());
                    self.sc
                        .buf
                        .emit(a64::strb_uoff(17, 19, self.abi.ctx_thumb));
                    self.sc
                        .buf
                        .emit(a64::and32_imm(15, 16, !3u32).unwrap());
                    self.sc.buf.emit(a64::cbz32(17, 2));
                    self.sc
                        .buf
                        .emit(a64::and32_imm(15, 16, !1u32).unwrap());
                } else {
                    self.sc.buf.emit(a64::and32_imm(16, 16, !3u32).unwrap());
                    self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                }
                if self.extra_frame > 0 {
                    self.sc.buf.emit(a64::mov_sp(SP, 29));
                }
                self.stub_jump(StubId::IndirectJump);
                false
            }
            IrOp::ResetJumpIndirect { target } => {
                const RFI_RESET_DEPTH: u16 = 256;
                let t = self.read_gpr32(target, 16);
                if t != 16 {
                    self.sc.buf.emit(a64::mov32(16, t));
                }
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                self.sc.buf.emit(a64::and32_imm(16, 16, !3u32).unwrap());
                self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                if self.abi.enter_rsp != 0 && self.options.verify_return_pc {
                    self.sc.buf.emit(a64::mrs_nzcv(23));
                    self.sc.buf.emit(a64::cmp32_imm(24, RFI_RESET_DEPTH));
                    let j_reset = self.sc.buf.emit(a64::nop());
                    if self.extra_frame > 0 {
                        self.sc.buf.emit(a64::mov_sp(SP, 29));
                    }
                    let j_go = self.sc.buf.emit(a64::nop());
                    let reset_pos = self.sc.buf.pos();
                    self.sc.buf.patch(
                        j_reset,
                        a64::b_cond(cond::HS, reset_pos as i32 - j_reset as i32),
                    );
                    self.sc.buf.emit(a64::mov32(24, ZR));
                    self.sc.buf.emit(a64::str32_uoff(ZR, 19, self.abi.ctx_depth));
                    self.sc.buf.emit(a64::ldr64_uoff(29, 19, self.abi.enter_rsp));
                    self.sc.buf.emit(a64::mov_sp(SP, 29));
                    let go_pos = self.sc.buf.pos();
                    self.sc
                        .buf
                        .patch(j_go, a64::b_rel(go_pos as i32 - j_go as i32));
                    self.sc.buf.emit(a64::msr_nzcv(23));
                } else {
                    self.sc.buf.emit(a64::mov32(24, ZR));
                    self.sc.buf.emit(a64::str32_uoff(ZR, 19, self.abi.ctx_depth));
                    if self.abi.enter_rsp != 0 {
                        self.sc.buf.emit(a64::ldr64_uoff(29, 19, self.abi.enter_rsp));
                        self.sc.buf.emit(a64::mov_sp(SP, 29));
                    } else if self.extra_frame > 0 {
                        self.sc.buf.emit(a64::mov_sp(SP, 29));
                    }
                }
                self.stub_jump(StubId::IndirectJump);
                false
            }
            IrOp::Yield { guest_pc } => {
                self.flush_ext_cache_invalidate();
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                if self.abi.sync_arm32_pins {
                    self.sc.buf.mov_imm32(15, guest_pc);
                } else {
                    self.sc.buf.mov_imm32(16, guest_pc);
                    self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                }
                self.sc.buf.mov_imm32(28, EXIT_BUDGET);
                self.emit_epilogue_jump();
                false
            }
            IrOp::Return { target } => {
                if !self.options.verify_return_pc {
                    self.flush_ext_cache_invalidate();
                    self.restore_vmla_scratch();
                    self.ensure_hw_flags();
                    if self.extra_frame > 0 {
                        self.sc.buf.emit(a64::mov_sp(SP, 29));
                    }
                    self.sc.buf.emit(a64::ldp64_post(29, 30, SP, 16));
                    self.sc.buf.emit(a64::ret());
                } else if !self.abi.has_thumb {
                    let t = self.read_gpr32(target, 16);
                    if t != 16 {
                        self.sc.buf.emit(a64::mov32(16, t));
                    }
                    self.flush_ext_cache_invalidate();
                    self.restore_vmla_scratch();
                    self.ensure_hw_flags();
                    self.sc.buf.emit(a64::and32_imm(16, 16, !3u32).unwrap());
                    self.sc.buf.emit(a64::str32_uoff(16, 19, self.abi.pc_offset));
                    if self.extra_frame == 0 {
                        self.sc.buf.emit(a64::ldp64_post(29, 30, SP, 16));
                        self.sc.buf.emit(a64::ret());
                    } else {
                        self.emit_epilogue_jump();
                    }
                } else {
                    let t = self.read_gpr32(target, 16);
                    if t != 16 {
                        self.sc.buf.emit(a64::mov32(16, t));
                    }
                    self.flush_ext_cache_invalidate();
                    self.restore_vmla_scratch();
                    self.ensure_hw_flags();
                    if !self.thumb_dirty {
                        if !cur_thumb {
                            let tbz_pos = self.sc.buf.emit(a64::nop());
                            self.sc.buf.mov_imm32(17, 1);
                            self.sc
                                .buf
                                .emit(a64::strb_uoff(17, 19, self.abi.ctx_thumb));
                            self.sc
                                .buf
                                .emit(a64::and32_imm(15, 16, !1u32).unwrap());
                            self.emit_epilogue_jump();
                            let fast_pos = self.sc.buf.pos();
                            self.sc.buf.patch(
                                tbz_pos,
                                a64::tbz(16, 0, fast_pos as i32 - tbz_pos as i32),
                            );
                            self.sc
                                .buf
                                .emit(a64::and32_imm(15, 16, !3u32).unwrap());
                        } else {
                            let tbnz_pos = self.sc.buf.emit(a64::nop());
                            self.sc
                                .buf
                                .emit(a64::strb_uoff(ZR, 19, self.abi.ctx_thumb));
                            self.sc
                                .buf
                                .emit(a64::and32_imm(15, 16, !3u32).unwrap());
                            self.emit_epilogue_jump();
                            let fast_pos = self.sc.buf.pos();
                            self.sc.buf.patch(
                                tbnz_pos,
                                a64::tbnz(16, 0, fast_pos as i32 - tbnz_pos as i32),
                            );
                            self.sc
                                .buf
                                .emit(a64::and32_imm(15, 16, !1u32).unwrap());
                        }
                        if self.extra_frame == 0 {
                            self.sc.buf.emit(a64::ldp64_post(29, 30, SP, 16));
                            self.sc.buf.emit(a64::ret());
                        } else {
                            self.emit_epilogue_jump();
                        }
                    } else {
                        self.sc.buf.emit(a64::and32_imm(17, 16, 1).unwrap());
                        self.sc
                            .buf
                            .emit(a64::strb_uoff(17, 19, self.abi.ctx_thumb));
                        self.sc
                            .buf
                            .emit(a64::and32_imm(15, 16, !3u32).unwrap());
                        self.sc.buf.emit(a64::cbz32(17, 2));
                        self.sc
                            .buf
                            .emit(a64::and32_imm(15, 16, !1u32).unwrap());
                        self.emit_epilogue_jump();
                    }
                }
                false
            }
            IrOp::Nop => true,
        }
    }

    // -----------------------------------------------------------------------
    // Generic extended guest GPRs (16..64) via `HotRegCache`
    // -----------------------------------------------------------------------

    fn emit_read_ext_gpr(&mut self, dst: VReg, reg: GuestReg) {
        let mut cache = self
            .ext_cache
            .take()
            .expect("generic extended guest GPR requires HotRegCache");
        let host = match cache.access_read(reg, 0) {
            CacheAction::Hit { host } => host,
            CacheAction::Load { host, guest, spill } => {
                if let Some((ev_g, ev_h)) = spill {
                    self.emit_str_ext_gpr(ev_h, ev_g);
                }
                self.emit_ldr_ext_gpr(host, guest);
                host
            }
        };
        self.ext_cache = Some(cache);
        self.commit_gpr32(host, dst);
    }

    fn emit_write_ext_gpr(&mut self, reg: GuestReg, src: VReg) {
        let val_r = self.read_gpr32(src, 16);
        if val_r != 16 {
            self.sc.buf.emit(a64::mov32(16, val_r));
        }
        let mut cache = self
            .ext_cache
            .take()
            .expect("generic extended guest GPR requires HotRegCache");
        let host = match cache.access_write(reg, 0) {
            CacheAction::Hit { host } => host,
            CacheAction::Load { host, spill, .. } => {
                if let Some((ev_g, ev_h)) = spill {
                    self.emit_str_ext_gpr(ev_h, ev_g);
                }
                host
            }
        };
        self.ext_cache = Some(cache);
        if host != 16 {
            self.sc.buf.emit(a64::mov32(host, 16));
        }
    }

    // -----------------------------------------------------------------------
    // ALU & shift lowering with native `imm12` / bitmask / shifted-register fusion
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn emit_alu(
        &mut self,
        dst: VReg,
        aop: AluOp,
        lhs: VReg,
        rhs: VReg,
        width: IrWidth,
        set_flags: FlagMask,
        fused_shift: Option<FusedShift>,
        live_after: FlagMask,
    ) {
        let want_flags = !set_flags.is_empty();
        let want_nz = set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
        let is_arith_flags = matches!(
            aop,
            AluOp::Add
                | AluOp::Sub
                | AluOp::Rsb
                | AluOp::Adc
                | AluOp::Sbc
                | AluOp::Rsc
                | AluOp::Neg
                | AluOp::Cmp
                | AluOp::Cmn
        );
        let arith_fm = if matches!(aop, AluOp::Cmp | AluOp::Cmn) && set_flags.is_empty() {
            FlagMask::NZCV
        } else {
            set_flags
        };
        let arith_partial =
            is_arith_flags && !arith_fm.is_empty() && !live_after.remove(arith_fm).is_empty();
        let logical_fm = if matches!(aop, AluOp::Test | AluOp::Teq) && set_flags.is_empty() {
            FlagMask::NZ
        } else {
            set_flags
        };
        let logical_need_save = aop.is_logical()
            && (want_flags || aop.is_compare())
            && !can_skip_logical_merge(logical_fm, live_after);
        if aop.reads_carry() {
            self.ensure_hw_flags();
        }
        if width == IrWidth::W64 {
            let l = self.read_gpr64(lhs, 16);
            let r = if aop.is_unary() {
                ZR
            } else {
                self.read_gpr64(rhs, 17)
            };
            if logical_need_save || arith_partial {
                self.save_hw_flags_to_w23();
            }
            match aop {
                AluOp::Add => {
                    self.sc.buf.emit(if want_flags {
                        adds64_reg(16, l, r, Shift::Lsl, 0)
                    } else {
                        a64::add64_reg(16, l, r, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_flags {
                        self.finish_arith_flags(arith_fm, live_after);
                    }
                }
                AluOp::Sub => {
                    self.sc.buf.emit(if want_flags {
                        a64::subs64_reg(16, l, r, Shift::Lsl, 0)
                    } else {
                        a64::sub64_reg(16, l, r, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_flags {
                        self.finish_arith_flags(arith_fm, live_after);
                    }
                }
                AluOp::Rsb => {
                    self.sc.buf.emit(if want_flags {
                        a64::subs64_reg(16, r, l, Shift::Lsl, 0)
                    } else {
                        a64::sub64_reg(16, r, l, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_flags {
                        self.finish_arith_flags(arith_fm, live_after);
                    }
                }
                AluOp::Adc => {
                    self.sc
                        .buf
                        .emit(if want_flags { adcs64(16, l, r) } else { adc64(16, l, r) });
                    self.commit_gpr64(16, dst);
                    if want_flags {
                        self.finish_arith_flags(arith_fm, live_after);
                    }
                }
                AluOp::Sbc => {
                    self.sc
                        .buf
                        .emit(if want_flags { sbcs64(16, l, r) } else { sbc64(16, l, r) });
                    self.commit_gpr64(16, dst);
                    if want_flags {
                        self.finish_arith_flags(arith_fm, live_after);
                    }
                }
                AluOp::Rsc => {
                    self.sc
                        .buf
                        .emit(if want_flags { sbcs64(16, r, l) } else { sbc64(16, r, l) });
                    self.commit_gpr64(16, dst);
                    if want_flags {
                        self.finish_arith_flags(arith_fm, live_after);
                    }
                }
                AluOp::And => {
                    self.sc.buf.emit(if want_nz {
                        a64::ands64_reg(16, l, r, Shift::Lsl, 0)
                    } else {
                        a64::and64_reg(16, l, r, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Or => {
                    self.sc.buf.emit(a64::orr64_reg(16, l, r, Shift::Lsl, 0));
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        self.sc
                            .buf
                            .emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Xor => {
                    self.sc.buf.emit(a64::eor64_reg(16, l, r, Shift::Lsl, 0));
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        self.sc
                            .buf
                            .emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Bic => {
                    self.sc.buf.emit(if want_nz {
                        bics64_reg(16, l, r, Shift::Lsl, 0)
                    } else {
                        a64::bic64_reg(16, l, r, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Mul => {
                    self.sc.buf.emit(a64::madd64(16, l, r, ZR));
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        if !can_skip_logical_merge(set_flags, live_after) {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc
                            .buf
                            .emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Not => {
                    self.sc.buf.emit(mvn64(16, l));
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        self.sc
                            .buf
                            .emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Neg => {
                    self.sc.buf.emit(if want_flags {
                        a64::subs64_reg(16, ZR, l, Shift::Lsl, 0)
                    } else {
                        a64::sub64_reg(16, ZR, l, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_flags {
                        self.finish_arith_flags(arith_fm, live_after);
                    }
                }
                AluOp::Cmp => {
                    self.sc.buf.emit(a64::subs64_reg(ZR, l, r, Shift::Lsl, 0));
                    self.finish_arith_flags(arith_fm, live_after);
                }
                AluOp::Cmn => {
                    self.sc.buf.emit(adds64_reg(ZR, l, r, Shift::Lsl, 0));
                    self.finish_arith_flags(arith_fm, live_after);
                }
                AluOp::Test => {
                    let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                    self.sc
                        .buf
                        .emit(a64::ands64_reg(ZR, l, r, Shift::Lsl, 0));
                    self.update_logical_flags_live(fm, None, live_after);
                }
                AluOp::Teq => {
                    let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                    self.sc.buf.emit(a64::eor64_reg(16, l, r, Shift::Lsl, 0));
                    self.sc
                        .buf
                        .emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                    self.update_logical_flags_live(fm, None, live_after);
                }
            }
            return;
        }

        // 32-bit (and W8/W16 masked) path, including native fused shifted-register operand.
        let (l, r, shift, sh_amt) = if let Some(fs) = fused_shift {
            let other = if fs.on_rhs { lhs } else { rhs };
            let lr = self.read_gpr32(other, 16);
            let rr = self.read_gpr32(fs.src, 17);
            let sh = match fs.kind {
                ShiftKind::Lsl => Shift::Lsl,
                ShiftKind::Lsr => Shift::Lsr,
                ShiftKind::Asr => Shift::Asr,
                ShiftKind::Ror => Shift::Ror,
            };
            (lr, rr, sh, fs.amount)
        } else {
            let lr = self.read_gpr32(lhs, 16);
            let rr = if aop.is_unary() {
                ZR
            } else {
                self.read_gpr32(rhs, 17)
            };
            (lr, rr, Shift::Lsl, 0)
        };

        let (d, spill) = if aop.is_compare() {
            (ZR, None)
        } else {
            self.dst_gpr32(dst, 16)
        };

        let narrow = matches!(width, IrWidth::W8 | IrWidth::W16);
        if (logical_need_save && (!narrow || aop.is_compare()))
            || (arith_partial && (!narrow || aop.is_compare()))
        {
            self.save_hw_flags_to_w23();
        }
        let mut need_logical_upd = false;
        let mut need_arith_upd = false;
        match aop {
            AluOp::Add => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::adds32_reg(d, l, r, shift, sh_amt)
                } else {
                    a64::add32_reg(d, l, r, shift, sh_amt)
                });
                if want_flags && !narrow {
                    need_arith_upd = true;
                }
            }
            AluOp::Sub => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::subs32_reg(d, l, r, shift, sh_amt)
                } else {
                    a64::sub32_reg(d, l, r, shift, sh_amt)
                });
                if want_flags && !narrow {
                    need_arith_upd = true;
                }
            }
            AluOp::Rsb => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::subs32_reg(d, r, l, Shift::Lsl, 0)
                } else {
                    a64::sub32_reg(d, r, l, Shift::Lsl, 0)
                });
                if want_flags && !narrow {
                    need_arith_upd = true;
                }
            }
            AluOp::Adc => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::adcs32(d, l, r)
                } else {
                    a64::adc32(d, l, r)
                });
                if want_flags && !narrow {
                    need_arith_upd = true;
                }
            }
            AluOp::Sbc => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::sbcs32(d, l, r)
                } else {
                    a64::sbc32(d, l, r)
                });
                if want_flags && !narrow {
                    need_arith_upd = true;
                }
            }
            AluOp::Rsc => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::sbcs32(d, r, l)
                } else {
                    a64::sbc32(d, r, l)
                });
                if want_flags && !narrow {
                    need_arith_upd = true;
                }
            }
            AluOp::And => {
                self.sc.buf.emit(if want_nz && !narrow {
                    a64::ands32_reg(d, l, r, shift, sh_amt)
                } else {
                    a64::and32_reg(d, l, r, shift, sh_amt)
                });
                if want_nz && !narrow {
                    need_logical_upd = true;
                }
            }
            AluOp::Or => {
                self.sc.buf.emit(a64::orr32_reg(d, l, r, shift, sh_amt));
                if want_nz && !narrow {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            AluOp::Xor => {
                self.sc.buf.emit(a64::eor32_reg(d, l, r, shift, sh_amt));
                if want_nz && !narrow {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            AluOp::Bic => {
                self.sc.buf.emit(if want_nz && !narrow {
                    a64::bics32_reg(d, l, r, shift, sh_amt)
                } else {
                    a64::bic32_reg(d, l, r, shift, sh_amt)
                });
                if want_nz && !narrow {
                    need_logical_upd = true;
                }
            }
            AluOp::Mul => {
                self.sc.buf.emit(a64::mul32(d, l, r));
                if want_nz && !narrow {
                    if !can_skip_logical_merge(set_flags, live_after) {
                        self.save_hw_flags_to_w23();
                    }
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            AluOp::Not => {
                self.sc.buf.emit(a64::mvn32(d, l));
                if want_nz && !narrow {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            AluOp::Neg => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::subs32_reg(d, ZR, l, Shift::Lsl, 0)
                } else {
                    a64::sub32_reg(d, ZR, l, Shift::Lsl, 0)
                });
                if want_flags && !narrow {
                    need_arith_upd = true;
                }
            }
            AluOp::Cmp => {
                self.sc.buf.emit(a64::subs32_reg(ZR, l, r, shift, sh_amt));
                self.finish_arith_flags(arith_fm, live_after);
                return;
            }
            AluOp::Cmn => {
                self.sc.buf.emit(a64::adds32_reg(ZR, l, r, shift, sh_amt));
                self.finish_arith_flags(arith_fm, live_after);
                return;
            }
            AluOp::Test => {
                let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                self.sc.buf.emit(a64::ands32_reg(ZR, l, r, shift, sh_amt));
                self.update_logical_flags_live(fm, None, live_after);
                return;
            }
            AluOp::Teq => {
                let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                self.sc.buf.emit(a64::eor32_reg(16, l, r, shift, sh_amt));
                self.sc
                    .buf
                    .emit(a64::ands32_reg(ZR, 16, 16, Shift::Lsl, 0));
                self.update_logical_flags_live(fm, None, live_after);
                return;
            }
        }
        if narrow {
            match width {
                IrWidth::W8 => self.sc.buf.emit(a64::uxtb32(d, d)),
                IrWidth::W16 => self.sc.buf.emit(a64::uxth32(d, d)),
                _ => unreachable!(),
            };
            if want_nz {
                if !can_skip_logical_merge(set_flags, live_after) {
                    self.save_hw_flags_to_w23();
                }
                self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                need_logical_upd = true;
            }
        }
        if let Some(slot) = spill {
            self.emit_str_spill32(d, slot);
        }
        if need_logical_upd {
            self.update_logical_flags_live(set_flags, None, live_after);
        } else if need_arith_upd {
            self.finish_arith_flags(arith_fm, live_after);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_alu_imm(
        &mut self,
        dst: VReg,
        aop: AluOp,
        lhs: VReg,
        imm: i32,
        width: IrWidth,
        set_flags: FlagMask,
        live_after: FlagMask,
    ) {
        let want_flags = !set_flags.is_empty();
        let want_nz = set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
        let is_arith_flags = matches!(
            aop,
            AluOp::Add
                | AluOp::Sub
                | AluOp::Rsb
                | AluOp::Adc
                | AluOp::Sbc
                | AluOp::Rsc
                | AluOp::Neg
                | AluOp::Cmp
                | AluOp::Cmn
        );
        let arith_fm = if matches!(aop, AluOp::Cmp | AluOp::Cmn) && set_flags.is_empty() {
            FlagMask::NZCV
        } else {
            set_flags
        };
        let arith_partial =
            is_arith_flags && !arith_fm.is_empty() && !live_after.remove(arith_fm).is_empty();
        let logical_fm = if matches!(aop, AluOp::Test | AluOp::Teq) && set_flags.is_empty() {
            FlagMask::NZ
        } else {
            set_flags
        };
        let logical_need_save = aop.is_logical()
            && (want_flags || aop.is_compare())
            && !can_skip_logical_merge(logical_fm, live_after);
        if aop.reads_carry() {
            self.ensure_hw_flags();
        }
        if width == IrWidth::W64 {
            let imm64 = imm as i64 as u64;
            let l = self.read_gpr64(lhs, 16);
            if logical_need_save || arith_partial {
                self.save_hw_flags_to_w23();
            }
            if imm >= 0 && matches!(aop, AluOp::Add | AluOp::Sub | AluOp::Cmp | AluOp::Cmn) {
                if let Some((imm12, sh12)) = encode_addsub_imm12(imm as u32) {
                    match aop {
                        AluOp::Add => {
                            self.sc.buf.emit(if want_flags {
                                adds64_imm(16, l, imm12, sh12)
                            } else {
                                a64::add64_imm(16, l, imm12, sh12)
                            });
                            self.commit_gpr64(16, dst);
                            if want_flags {
                                self.finish_arith_flags(arith_fm, live_after);
                            }
                            return;
                        }
                        AluOp::Sub => {
                            self.sc.buf.emit(if want_flags {
                                a64::subs64_imm(16, l, imm12, sh12)
                            } else {
                                a64::sub64_imm(16, l, imm12, sh12)
                            });
                            self.commit_gpr64(16, dst);
                            if want_flags {
                                self.finish_arith_flags(arith_fm, live_after);
                            }
                            return;
                        }
                        AluOp::Cmp => {
                            self.sc.buf.emit(a64::subs64_imm(ZR, l, imm12, sh12));
                            self.finish_arith_flags(arith_fm, live_after);
                            return;
                        }
                        AluOp::Cmn => {
                            self.sc.buf.emit(adds64_imm(ZR, l, imm12, sh12));
                            self.finish_arith_flags(arith_fm, live_after);
                            return;
                        }
                        _ => {}
                    }
                }
            }
            self.sc.buf.mov_imm64(17, imm64);
            match aop {
                AluOp::Add => {
                    self.sc.buf.emit(if want_flags {
                        adds64_reg(16, l, 17, Shift::Lsl, 0)
                    } else {
                        a64::add64_reg(16, l, 17, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_flags { self.finish_arith_flags(arith_fm, live_after); }
                }
                AluOp::Sub => {
                    self.sc.buf.emit(if want_flags {
                        a64::subs64_reg(16, l, 17, Shift::Lsl, 0)
                    } else {
                        a64::sub64_reg(16, l, 17, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_flags { self.finish_arith_flags(arith_fm, live_after); }
                }
                AluOp::Rsb => {
                    self.sc.buf.emit(if want_flags {
                        a64::subs64_reg(16, 17, l, Shift::Lsl, 0)
                    } else {
                        a64::sub64_reg(16, 17, l, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_flags { self.finish_arith_flags(arith_fm, live_after); }
                }
                AluOp::Adc => {
                    self.sc.buf.emit(if want_flags { adcs64(16, l, 17) } else { adc64(16, l, 17) });
                    self.commit_gpr64(16, dst);
                    if want_flags { self.finish_arith_flags(arith_fm, live_after); }
                }
                AluOp::Sbc => {
                    self.sc.buf.emit(if want_flags { sbcs64(16, l, 17) } else { sbc64(16, l, 17) });
                    self.commit_gpr64(16, dst);
                    if want_flags { self.finish_arith_flags(arith_fm, live_after); }
                }
                AluOp::Rsc => {
                    self.sc.buf.emit(if want_flags { sbcs64(16, 17, l) } else { sbc64(16, 17, l) });
                    self.commit_gpr64(16, dst);
                    if want_flags { self.finish_arith_flags(arith_fm, live_after); }
                }
                AluOp::And => {
                    self.sc.buf.emit(if want_nz {
                        a64::ands64_reg(16, l, 17, Shift::Lsl, 0)
                    } else {
                        a64::and64_reg(16, l, 17, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_nz { self.update_logical_flags_live(set_flags, None, live_after); }
                }
                AluOp::Or => {
                    self.sc.buf.emit(a64::orr64_reg(16, l, 17, Shift::Lsl, 0));
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        self.sc.buf.emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Xor => {
                    self.sc.buf.emit(a64::eor64_reg(16, l, 17, Shift::Lsl, 0));
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        self.sc.buf.emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Bic => {
                    self.sc.buf.emit(if want_nz {
                        bics64_reg(16, l, 17, Shift::Lsl, 0)
                    } else {
                        a64::bic64_reg(16, l, 17, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_nz { self.update_logical_flags_live(set_flags, None, live_after); }
                }
                AluOp::Mul => {
                    self.sc.buf.emit(a64::madd64(16, l, 17, ZR));
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        if !can_skip_logical_merge(set_flags, live_after) {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc.buf.emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Cmp => {
                    self.sc.buf.emit(a64::subs64_reg(ZR, l, 17, Shift::Lsl, 0));
                    self.finish_arith_flags(arith_fm, live_after);
                }
                AluOp::Cmn => {
                    self.sc.buf.emit(adds64_reg(ZR, l, 17, Shift::Lsl, 0));
                    self.finish_arith_flags(arith_fm, live_after);
                }
                AluOp::Test => {
                    let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                    self.sc.buf.emit(a64::ands64_reg(ZR, l, 17, Shift::Lsl, 0));
                    self.update_logical_flags_live(fm, None, live_after);
                }
                AluOp::Teq => {
                    let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                    self.sc.buf.emit(a64::eor64_reg(16, l, 17, Shift::Lsl, 0));
                    self.sc.buf.emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                    self.update_logical_flags_live(fm, None, live_after);
                }
                AluOp::Not => {
                    self.sc.buf.emit(mvn64(16, l));
                    self.commit_gpr64(16, dst);
                    if want_nz {
                        self.sc.buf.emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
                        self.update_logical_flags_live(set_flags, None, live_after);
                    }
                }
                AluOp::Neg => {
                    self.sc.buf.emit(if want_flags {
                        a64::subs64_reg(16, ZR, l, Shift::Lsl, 0)
                    } else {
                        a64::sub64_reg(16, ZR, l, Shift::Lsl, 0)
                    });
                    self.commit_gpr64(16, dst);
                    if want_flags { self.finish_arith_flags(arith_fm, live_after); }
                }
            }
            return;
        }

        // 32-bit (and W8/W16) immediate fast paths: `imm12` (including shifted imm12 & signed flip
        // when `imm < 0 && imm != i32::MIN`, which is exact for N, Z, C, V!) and `bitmask32`.
        let val = imm as u32;
        let l = self.read_gpr32(lhs, 16);
        let (d, spill) = if aop.is_compare() {
            (ZR, None)
        } else {
            self.dst_gpr32(dst, 16)
        };
        let narrow = matches!(width, IrWidth::W8 | IrWidth::W16);

        if !narrow {
            match aop {
                AluOp::Add | AluOp::Cmn => {
                    let is_cmp = aop == AluOp::Cmn;
                    let rd = if is_cmp { ZR } else { d };
                    if let Some((imm12, sh12)) = encode_addsub_imm12(val) {
                        if arith_partial {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc.buf.emit(if want_flags || is_cmp {
                            a64::adds32_imm(rd, l, imm12, sh12)
                        } else {
                            a64::add32_imm(rd, l, imm12, sh12)
                        });
                        if let Some(slot) = spill {
                            self.emit_str_spill32(d, slot);
                        }
                        if want_flags || is_cmp {
                            self.finish_arith_flags(arith_fm, live_after);
                        }
                        return;
                    }
                    if imm < 0 && imm != i32::MIN {
                        if let Some((imm12, sh12)) = encode_addsub_imm12(val.wrapping_neg()) {
                            if arith_partial {
                                self.save_hw_flags_to_w23();
                            }
                            self.sc.buf.emit(if want_flags || is_cmp {
                                a64::subs32_imm(rd, l, imm12, sh12)
                            } else {
                                a64::sub32_imm(rd, l, imm12, sh12)
                            });
                            if let Some(slot) = spill {
                                self.emit_str_spill32(d, slot);
                            }
                            if want_flags || is_cmp {
                                self.finish_arith_flags(arith_fm, live_after);
                            }
                            return;
                        }
                    }
                }
                AluOp::Sub | AluOp::Cmp => {
                    let is_cmp = aop == AluOp::Cmp;
                    let rd = if is_cmp { ZR } else { d };
                    if let Some((imm12, sh12)) = encode_addsub_imm12(val) {
                        if arith_partial {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc.buf.emit(if want_flags || is_cmp {
                            a64::subs32_imm(rd, l, imm12, sh12)
                        } else {
                            a64::sub32_imm(rd, l, imm12, sh12)
                        });
                        if let Some(slot) = spill {
                            self.emit_str_spill32(d, slot);
                        }
                        if want_flags || is_cmp {
                            self.finish_arith_flags(arith_fm, live_after);
                        }
                        return;
                    }
                    if imm < 0 && imm != i32::MIN {
                        if let Some((imm12, sh12)) = encode_addsub_imm12(val.wrapping_neg()) {
                            if arith_partial {
                                self.save_hw_flags_to_w23();
                            }
                            self.sc.buf.emit(if want_flags || is_cmp {
                                a64::adds32_imm(rd, l, imm12, sh12)
                            } else {
                                a64::add32_imm(rd, l, imm12, sh12)
                            });
                            if let Some(slot) = spill {
                                self.emit_str_spill32(d, slot);
                            }
                            if want_flags || is_cmp {
                                self.finish_arith_flags(arith_fm, live_after);
                            }
                            return;
                        }
                    }
                }
                AluOp::And if !want_nz => {
                    if let Some(ins) = a64::and32_imm(d, l, val) {
                        self.sc.buf.emit(ins);
                        if let Some(slot) = spill {
                            self.emit_str_spill32(d, slot);
                        }
                        return;
                    }
                }
                AluOp::And => {
                    if let Some(ins) = a64::ands32_imm(d, l, val) {
                        if !can_skip_logical_merge(set_flags, live_after) {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc.buf.emit(ins);
                        if let Some(slot) = spill {
                            self.emit_str_spill32(d, slot);
                        }
                        self.update_logical_flags_live(set_flags, None, live_after);
                        return;
                    }
                }
                AluOp::Test => {
                    if let Some(ins) = a64::ands32_imm(ZR, l, val) {
                        let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                        if !can_skip_logical_merge(fm, live_after) {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc.buf.emit(ins);
                        self.update_logical_flags_live(fm, None, live_after);
                        return;
                    }
                }
                AluOp::Or => {
                    if let Some(ins) = a64::orr32_imm(d, l, val) {
                        if want_nz && !can_skip_logical_merge(set_flags, live_after) {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc.buf.emit(ins);
                        if want_nz {
                            self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                        }
                        if let Some(slot) = spill {
                            self.emit_str_spill32(d, slot);
                        }
                        if want_nz {
                            self.update_logical_flags_live(set_flags, None, live_after);
                        }
                        return;
                    }
                }
                AluOp::Xor => {
                    if let Some(ins) = a64::eor32_imm(d, l, val) {
                        if want_nz && !can_skip_logical_merge(set_flags, live_after) {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc.buf.emit(ins);
                        if want_nz {
                            self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                        }
                        if let Some(slot) = spill {
                            self.emit_str_spill32(d, slot);
                        }
                        if want_nz {
                            self.update_logical_flags_live(set_flags, None, live_after);
                        }
                        return;
                    }
                }
                AluOp::Bic => {
                    let ins = if want_nz {
                        a64::ands32_imm(d, l, !val)
                    } else {
                        a64::and32_imm(d, l, !val)
                    };
                    if let Some(ins) = ins {
                        if want_nz && !can_skip_logical_merge(set_flags, live_after) {
                            self.save_hw_flags_to_w23();
                        }
                        self.sc.buf.emit(ins);
                        if let Some(slot) = spill {
                            self.emit_str_spill32(d, slot);
                        }
                        if want_nz {
                            self.update_logical_flags_live(set_flags, None, live_after);
                        }
                        return;
                    }
                }
                _ => {}
            }
        }

        // General fallback: materialize `val` into `w17` and emit register op.
        self.sc.buf.mov_imm32(17, val);
        if (logical_need_save && (!narrow || aop.is_compare()))
            || (arith_partial && (!narrow || aop.is_compare()))
        {
            self.save_hw_flags_to_w23();
        }
        let mut need_logical_upd = false;
        let mut need_arith_upd = false;
        match aop {
            AluOp::Add => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::adds32_reg(d, l, 17, Shift::Lsl, 0)
                } else {
                    a64::add32_reg(d, l, 17, Shift::Lsl, 0)
                });
                if want_flags && !narrow { need_arith_upd = true; }
            }
            AluOp::Sub => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::subs32_reg(d, l, 17, Shift::Lsl, 0)
                } else {
                    a64::sub32_reg(d, l, 17, Shift::Lsl, 0)
                });
                if want_flags && !narrow { need_arith_upd = true; }
            }
            AluOp::Rsb => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::subs32_reg(d, 17, l, Shift::Lsl, 0)
                } else {
                    a64::sub32_reg(d, 17, l, Shift::Lsl, 0)
                });
                if want_flags && !narrow { need_arith_upd = true; }
            }
            AluOp::Adc => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::adcs32(d, l, 17)
                } else {
                    a64::adc32(d, l, 17)
                });
                if want_flags && !narrow { need_arith_upd = true; }
            }
            AluOp::Sbc => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::sbcs32(d, l, 17)
                } else {
                    a64::sbc32(d, l, 17)
                });
                if want_flags && !narrow { need_arith_upd = true; }
            }
            AluOp::Rsc => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::sbcs32(d, 17, l)
                } else {
                    a64::sbc32(d, 17, l)
                });
                if want_flags && !narrow { need_arith_upd = true; }
            }
            AluOp::And => {
                self.sc.buf.emit(if want_nz && !narrow {
                    a64::ands32_reg(d, l, 17, Shift::Lsl, 0)
                } else {
                    a64::and32_reg(d, l, 17, Shift::Lsl, 0)
                });
                if want_nz && !narrow { need_logical_upd = true; }
            }
            AluOp::Or => {
                self.sc.buf.emit(a64::orr32_reg(d, l, 17, Shift::Lsl, 0));
                if want_nz && !narrow {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            AluOp::Xor => {
                self.sc.buf.emit(a64::eor32_reg(d, l, 17, Shift::Lsl, 0));
                if want_nz && !narrow {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            AluOp::Bic => {
                self.sc.buf.emit(if want_nz && !narrow {
                    a64::bics32_reg(d, l, 17, Shift::Lsl, 0)
                } else {
                    a64::bic32_reg(d, l, 17, Shift::Lsl, 0)
                });
                if want_nz && !narrow { need_logical_upd = true; }
            }
            AluOp::Mul => {
                self.sc.buf.emit(a64::mul32(d, l, 17));
                if want_nz && !narrow {
                    if !can_skip_logical_merge(set_flags, live_after) {
                        self.save_hw_flags_to_w23();
                    }
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            AluOp::Not => {
                self.sc.buf.emit(a64::mvn32(d, l));
                if want_nz && !narrow {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            AluOp::Neg => {
                self.sc.buf.emit(if want_flags && !narrow {
                    a64::subs32_reg(d, ZR, l, Shift::Lsl, 0)
                } else {
                    a64::sub32_reg(d, ZR, l, Shift::Lsl, 0)
                });
                if want_flags && !narrow { need_arith_upd = true; }
            }
            AluOp::Cmp => {
                self.sc.buf.emit(a64::subs32_reg(ZR, l, 17, Shift::Lsl, 0));
                self.finish_arith_flags(arith_fm, live_after);
                return;
            }
            AluOp::Cmn => {
                self.sc.buf.emit(a64::adds32_reg(ZR, l, 17, Shift::Lsl, 0));
                self.finish_arith_flags(arith_fm, live_after);
                return;
            }
            AluOp::Test => {
                let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                self.sc.buf.emit(a64::ands32_reg(ZR, l, 17, Shift::Lsl, 0));
                self.update_logical_flags_live(fm, None, live_after);
                return;
            }
            AluOp::Teq => {
                let fm = if set_flags.is_empty() { FlagMask::NZ } else { set_flags };
                self.sc.buf.emit(a64::eor32_reg(16, l, 17, Shift::Lsl, 0));
                self.sc.buf.emit(a64::ands32_reg(ZR, 16, 16, Shift::Lsl, 0));
                self.update_logical_flags_live(fm, None, live_after);
                return;
            }
        }
        if narrow {
            match width {
                IrWidth::W8 => self.sc.buf.emit(a64::uxtb32(d, d)),
                IrWidth::W16 => self.sc.buf.emit(a64::uxth32(d, d)),
                _ => unreachable!(),
            };
            if want_nz {
                if !can_skip_logical_merge(set_flags, live_after) {
                    self.save_hw_flags_to_w23();
                }
                self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                need_logical_upd = true;
            }
        }
        if let Some(slot) = spill {
            self.emit_str_spill32(d, slot);
        }
        if need_logical_upd {
            self.update_logical_flags_live(set_flags, None, live_after);
        } else if need_arith_upd {
            self.finish_arith_flags(arith_fm, live_after);
        }
    }

    fn emit_shift_imm(
        &mut self,
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: u8,
        width: IrWidth,
        set_flags: FlagMask,
    ) {
        let want_flags = !set_flags.is_empty();
        let want_nz = set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
        let want_c = set_flags.contains(FlagMask::C);
        if width == IrWidth::W64 {
            if want_c {
                self.flush_ext_cache_invalidate();
            }
            let s = self.read_gpr64(src, 16);
            if want_flags {
                self.save_hw_flags_to_w23();
            }
            let carry = match (kind, amount) {
                (_, 0) => {
                    if s != 16 {
                        self.sc.buf.emit(a64::mov64(16, s));
                    }
                    false
                }
                (ShiftKind::Lsl, n @ 1..=63) => {
                    if want_c {
                        self.sc.buf.emit(ubfx64(25, s, 64 - n, 1));
                    }
                    self.sc.buf.emit(a64::lsl64_imm(16, s, n));
                    want_c
                }
                (ShiftKind::Lsl, 64) => {
                    if want_c {
                        self.sc.buf.emit(a64::ubfx32(25, s, 0, 1));
                    }
                    self.sc.buf.emit(a64::movz64(16, 0, 0));
                    want_c
                }
                (ShiftKind::Lsl, 65..) | (ShiftKind::Lsr, 65..) => {
                    if want_c {
                        self.sc.buf.emit(a64::mov32(25, ZR));
                    }
                    self.sc.buf.emit(a64::movz64(16, 0, 0));
                    want_c
                }
                (ShiftKind::Lsr, n @ 1..=63) => {
                    if want_c {
                        self.sc.buf.emit(ubfx64(25, s, n - 1, 1));
                    }
                    self.sc.buf.emit(a64::lsr64_imm(16, s, n));
                    want_c
                }
                (ShiftKind::Lsr, 64) => {
                    if want_c {
                        self.sc.buf.emit(a64::lsr64_imm(25, s, 63));
                    }
                    self.sc.buf.emit(a64::movz64(16, 0, 0));
                    want_c
                }
                (ShiftKind::Asr, n @ 1..=63) => {
                    if want_c {
                        self.sc.buf.emit(ubfx64(25, s, n - 1, 1));
                    }
                    self.sc.buf.emit(a64::asr64_imm(16, s, n));
                    want_c
                }
                (ShiftKind::Asr, 64..) => {
                    if want_c {
                        self.sc.buf.emit(a64::lsr64_imm(25, s, 63));
                    }
                    self.sc.buf.emit(a64::asr64_imm(16, s, 63));
                    want_c
                }
                (ShiftKind::Ror, n) => {
                    let r = n & 63;
                    if r == 0 {
                        if want_c {
                            self.sc.buf.emit(a64::lsr64_imm(25, s, 63));
                        }
                        if s != 16 {
                            self.sc.buf.emit(a64::mov64(16, s));
                        }
                    } else {
                        if want_c {
                            self.sc.buf.emit(ubfx64(25, s, r - 1, 1));
                        }
                        self.sc.buf.emit(ror64_imm(16, s, r));
                    }
                    want_c
                }
            };
            self.commit_gpr64(16, dst);
            if want_nz {
                self.sc
                    .buf
                    .emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
            }
            if want_nz || carry {
                self.update_logical_flags(set_flags, carry.then_some(25));
            }
            return;
        }

        if want_c {
            self.flush_ext_cache_invalidate();
        }
        let s = self.read_gpr32(src, 16);
        let (d, spill) = self.dst_gpr32(dst, 16);
        if want_flags {
            self.save_hw_flags_to_w23();
        }
        let carry = match (kind, amount) {
            (_, 0) => {
                if d != s {
                    self.sc.buf.emit(a64::mov32(d, s));
                }
                false
            }
            (ShiftKind::Lsl, n @ 1..=31) => {
                if want_c {
                    self.sc.buf.emit(a64::ubfx32(25, s, 32 - n, 1));
                }
                self.sc.buf.emit(a64::lsl32_imm(d, s, n));
                want_c
            }
            (ShiftKind::Lsl, 32) => {
                if want_c {
                    self.sc.buf.emit(a64::and32_imm(25, s, 1).unwrap());
                }
                self.sc.buf.emit(a64::mov32(d, ZR));
                want_c
            }
            (ShiftKind::Lsl, 33..) | (ShiftKind::Lsr, 33..) => {
                if want_c {
                    self.sc.buf.emit(a64::mov32(25, ZR));
                }
                self.sc.buf.emit(a64::mov32(d, ZR));
                want_c
            }
            (ShiftKind::Lsr, n @ 1..=31) => {
                if want_c {
                    self.sc.buf.emit(a64::ubfx32(25, s, n - 1, 1));
                }
                self.sc.buf.emit(a64::lsr32_imm(d, s, n));
                want_c
            }
            (ShiftKind::Lsr, 32) => {
                if want_c {
                    self.sc.buf.emit(a64::lsr32_imm(25, s, 31));
                }
                self.sc.buf.emit(a64::mov32(d, ZR));
                want_c
            }
            (ShiftKind::Asr, n @ 1..=31) => {
                if want_c {
                    self.sc.buf.emit(a64::ubfx32(25, s, n - 1, 1));
                }
                self.sc.buf.emit(a64::asr32_imm(d, s, n));
                want_c
            }
            (ShiftKind::Asr, 32..) => {
                if want_c {
                    self.sc.buf.emit(a64::lsr32_imm(25, s, 31));
                }
                self.sc.buf.emit(a64::asr32_imm(d, s, 31));
                want_c
            }
            (ShiftKind::Ror, n) => {
                let r = n & 31;
                if r == 0 {
                    if want_c {
                        self.sc.buf.emit(a64::lsr32_imm(25, s, 31));
                    }
                    if d != s {
                        self.sc.buf.emit(a64::mov32(d, s));
                    }
                } else {
                    if want_c {
                        self.sc.buf.emit(a64::ubfx32(25, s, r - 1, 1));
                    }
                    self.sc.buf.emit(a64::ror32_imm(d, s, r));
                }
                want_c
            }
        };
        if want_nz {
            self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
        }
        if let Some(slot) = spill {
            self.emit_str_spill32(d, slot);
        }
        if want_nz || carry {
            self.update_logical_flags(set_flags, carry.then_some(25));
        }
    }

    fn emit_shift_carry64(
        &mut self,
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: VReg,
        set_flags: FlagMask,
    ) {
        let want_nz = set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
        let want_c = set_flags.contains(FlagMask::C);
        let _ = self.read_gpr64(src, 16);
        let _ = self.read_gpr64(amount, 17);
        self.save_hw_flags_to_w23();
        if want_c {
            self.sc.buf.emit(a64::ubfx32(25, 23, 29, 1));
        }
        let j_zero = self.sc.buf.emit(a64::nop());
        match kind {
            ShiftKind::Lsl => {
                self.sc.buf.emit(a64::subs64_imm(ZR, 17, 64, false));
                let j_hi = self.sc.buf.emit(a64::nop());
                let j_eq = self.sc.buf.emit(a64::nop());
                if want_c {
                    self.sc.buf.mov_imm32(26, 64);
                    self.sc
                        .buf
                        .emit(a64::sub64_reg(26, 26, 17, Shift::Lsl, 0));
                    self.sc.buf.emit(lsrv64(25, 16, 26));
                    self.sc.buf.emit(a64::and32_imm(25, 25, 1).unwrap());
                }
                self.sc.buf.emit(lslv64(16, 16, 17));
                let j_done1 = self.sc.buf.emit(a64::nop());
                let p_eq = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_eq, a64::b_cond(cond::EQ, p_eq as i32 - j_eq as i32));
                if want_c {
                    self.sc.buf.emit(a64::and32_imm(25, 16, 1).unwrap());
                }
                self.sc.buf.emit(a64::movz64(16, 0, 0));
                let j_done2 = self.sc.buf.emit(a64::nop());
                let p_hi = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_hi, a64::b_cond(cond::HI, p_hi as i32 - j_hi as i32));
                if want_c {
                    self.sc.buf.emit(a64::mov32(25, ZR));
                }
                self.sc.buf.emit(a64::movz64(16, 0, 0));
                let p_done = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_zero, a64::cbz64(17, p_done as i32 - j_zero as i32));
                self.sc
                    .buf
                    .patch(j_done1, a64::b_rel(p_done as i32 - j_done1 as i32));
                self.sc
                    .buf
                    .patch(j_done2, a64::b_rel(p_done as i32 - j_done2 as i32));
            }
            ShiftKind::Lsr => {
                self.sc.buf.emit(a64::subs64_imm(ZR, 17, 64, false));
                let j_hi = self.sc.buf.emit(a64::nop());
                let j_eq = self.sc.buf.emit(a64::nop());
                if want_c {
                    self.sc.buf.emit(a64::sub32_imm(26, 17, 1, false));
                    self.sc.buf.emit(lsrv64(25, 16, 26));
                    self.sc.buf.emit(a64::and32_imm(25, 25, 1).unwrap());
                }
                self.sc.buf.emit(lsrv64(16, 16, 17));
                let j_done1 = self.sc.buf.emit(a64::nop());
                let p_eq = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_eq, a64::b_cond(cond::EQ, p_eq as i32 - j_eq as i32));
                if want_c {
                    self.sc.buf.emit(a64::lsr64_imm(25, 16, 63));
                }
                self.sc.buf.emit(a64::movz64(16, 0, 0));
                let j_done2 = self.sc.buf.emit(a64::nop());
                let p_hi = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_hi, a64::b_cond(cond::HI, p_hi as i32 - j_hi as i32));
                if want_c {
                    self.sc.buf.emit(a64::mov32(25, ZR));
                }
                self.sc.buf.emit(a64::movz64(16, 0, 0));
                let p_done = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_zero, a64::cbz64(17, p_done as i32 - j_zero as i32));
                self.sc
                    .buf
                    .patch(j_done1, a64::b_rel(p_done as i32 - j_done1 as i32));
                self.sc
                    .buf
                    .patch(j_done2, a64::b_rel(p_done as i32 - j_done2 as i32));
            }
            ShiftKind::Asr => {
                self.sc.buf.emit(a64::subs64_imm(ZR, 17, 64, false));
                let j_hs = self.sc.buf.emit(a64::nop());
                if want_c {
                    self.sc.buf.emit(a64::sub32_imm(26, 17, 1, false));
                    self.sc.buf.emit(lsrv64(25, 16, 26));
                    self.sc.buf.emit(a64::and32_imm(25, 25, 1).unwrap());
                }
                self.sc.buf.emit(asrv64(16, 16, 17));
                let j_done = self.sc.buf.emit(a64::nop());
                let p_hs = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_hs, a64::b_cond(cond::HS, p_hs as i32 - j_hs as i32));
                if want_c {
                    self.sc.buf.emit(a64::lsr64_imm(25, 16, 63));
                }
                self.sc.buf.emit(a64::asr64_imm(16, 16, 63));
                let p_done = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_zero, a64::cbz64(17, p_done as i32 - j_zero as i32));
                self.sc
                    .buf
                    .patch(j_done, a64::b_rel(p_done as i32 - j_done as i32));
            }
            ShiftKind::Ror => {
                self.sc.buf.emit(a64::and32_imm(26, 17, 63).unwrap());
                let j_mult64 = self.sc.buf.emit(a64::nop());
                if want_c {
                    self.sc.buf.emit(a64::sub32_imm(26, 26, 1, false));
                    self.sc.buf.emit(lsrv64(25, 16, 26));
                    self.sc.buf.emit(a64::and32_imm(25, 25, 1).unwrap());
                }
                self.sc.buf.emit(rorv64(16, 16, 17));
                let j_done = self.sc.buf.emit(a64::nop());
                let p_mult64 = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_mult64, a64::cbz32(26, p_mult64 as i32 - j_mult64 as i32));
                if want_c {
                    self.sc.buf.emit(a64::lsr64_imm(25, 16, 63));
                }
                let p_done = self.sc.buf.pos();
                self.sc
                    .buf
                    .patch(j_zero, a64::cbz64(17, p_done as i32 - j_zero as i32));
                self.sc
                    .buf
                    .patch(j_done, a64::b_rel(p_done as i32 - j_done as i32));
            }
        }
        self.commit_gpr64(16, dst);
        if want_nz {
            self.sc
                .buf
                .emit(a64::ands64_reg(ZR, 16, 16, Shift::Lsl, 0));
        }
        if !set_flags.is_empty() {
            self.update_logical_flags(set_flags, want_c.then_some(25));
        } else {
            self.hw_nzcv_valid = false;
        }
    }

    fn emit_shift(
        &mut self,
        dst: VReg,
        kind: ShiftKind,
        src: VReg,
        amount: VReg,
        width: IrWidth,
        set_flags: FlagMask,
    ) {
        let want_nz = set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
        self.flush_ext_cache_invalidate();
        if width == IrWidth::W64 {
            let s = self.read_gpr64(src, 16);
            let a = self.read_gpr64(amount, 17);
            self.save_hw_flags_to_w23();
            let ins = match kind {
                ShiftKind::Lsl => lslv64(25, s, a),
                ShiftKind::Lsr => lsrv64(25, s, a),
                ShiftKind::Asr => asrv64(25, s, a),
                ShiftKind::Ror => rorv64(25, s, a),
            };
            self.sc.buf.emit(ins);
            if matches!(kind, ShiftKind::Lsl | ShiftKind::Lsr) {
                self.sc.buf.emit(a64::subs64_imm(ZR, a, 64, false));
                self.sc.buf.emit(csel64(25, 25, ZR, cond::LO));
            } else if kind == ShiftKind::Asr {
                self.sc.buf.emit(a64::asr64_imm(26, s, 63));
                self.sc.buf.emit(a64::subs64_imm(ZR, a, 64, false));
                self.sc.buf.emit(csel64(25, 25, 26, cond::LO));
            }
            if want_nz {
                self.sc
                    .buf
                    .emit(a64::ands64_reg(ZR, 25, 25, Shift::Lsl, 0));
                self.update_logical_flags(set_flags, None);
            } else {
                self.hw_nzcv_valid = false;
            }
            self.commit_gpr64(25, dst);
            return;
        }

        let s = self.read_gpr32(src, 16);
        let a = self.read_gpr32(amount, 17);
        self.save_hw_flags_to_w23();
        let (d, spill) = self.dst_gpr32(dst, 25);
        let ins = match kind {
            ShiftKind::Lsl => a64::lslv32(25, s, a),
            ShiftKind::Lsr => a64::lsrv32(25, s, a),
            ShiftKind::Asr => a64::asrv32(25, s, a),
            ShiftKind::Ror => a64::rorv32(25, s, a),
        };
        self.sc.buf.emit(ins);
        if matches!(kind, ShiftKind::Lsl | ShiftKind::Lsr) {
            self.sc.buf.emit(a64::cmp32_imm(a, 32));
            self.sc.buf.emit(a64::csel32(d, 25, ZR, cond::LO));
        } else if kind == ShiftKind::Asr {
            self.sc.buf.emit(a64::asr32_imm(26, s, 31));
            self.sc.buf.emit(a64::cmp32_imm(a, 32));
            self.sc.buf.emit(a64::csel32(d, 25, 26, cond::LO));
        } else if d != 25 {
            self.sc.buf.emit(a64::mov32(d, 25));
        }
        if want_nz {
            self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
            self.update_logical_flags(set_flags, None);
        } else {
            self.hw_nzcv_valid = false;
        }
        if let Some(slot) = spill {
            self.emit_str_spill32(d, slot);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_load_fused_alu(
        &mut self,
        dst: VReg,
        fop: FusedAluOp,
        acc: VReg,
        base: VReg,
        disp: i32,
        set_flags: FlagMask,
        live_after: FlagMask,
    ) {
        let want_flags = !set_flags.is_empty();
        let want_nz = set_flags.contains(FlagMask::N) || set_flags.contains(FlagMask::Z);
        // Load guest W32 value at `[base + disp]` into `w25` without clobbering `acc` (`w16`/`w17`).
        let base_r = self.read_gpr32(base, 16);
        let addr_r = if disp == 0 {
            base_r
        } else {
            self.sc.buf.add_const32(16, base_r, disp as u32, 17);
            16
        };
        match self.options.memory_mode {
            MemoryMode::Fastmem { mask: None } => {
                self.sc.buf.emit(a64::ldr32_reg_uxtw(25, 20, addr_r));
            }
            MemoryMode::FaultFastmem => {
                let fw = self.sc.buf.pos();
                self.sc.buf.emit(a64::ldr32_reg_uxtw(25, 20, addr_r));
                let resume_word = self.sc.buf.pos();
                let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
                self.push_cold_stub(ColdStub {
                    branch_patch: None,
                    tbnz_patch: None,
                    fault_word: Some(fw),
                    preserve_temps: true,
                    resume_word,
                    addr_reg: (addr_r != 16).then_some(addr_r),
                    need_msr_nzcv: !self.hw_nzcv_valid,
                    entry_vmla: vmla,
                    resume_vmla: vmla,
                    kind: ColdKind::Read {
                        dst: VLoc::TempGpr(25),
                        width: IrWidth::W32,
                        signed: false,
                        big_endian: false,
                    },
                });
            }
            MemoryMode::Fastmem { mask: Some(m) } => {
                self.emit_mask_addr(25, addr_r, m);
                self.sc.buf.emit(a64::ldr32_reg_uxtw(25, 20, 25));
            }
            MemoryMode::PageTable => {
                let (pt_addr, cold_addr_reg) = if addr_r < 16 || addr_r == 27 {
                    (addr_r, Some(addr_r))
                } else {
                    if addr_r != 16 {
                        self.sc.buf.emit(a64::mov32(16, addr_r));
                    }
                    (16, None)
                };
                self.sc.buf.emit(a64::lsr32_imm(17, pt_addr, 12));
                self.sc
                    .buf
                    .emit(a64::and32_imm(25, pt_addr, 0xFFF).unwrap());
                self.sc.buf.emit(a64::ldr64_reg_lsl3(17, 20, 17));
                self.sc.buf.emit(a64::add32_imm(26, 25, 3, false));
                let tbnz_patch = self.sc.buf.emit(a64::nop());
                let cbz_patch = self.sc.buf.emit(a64::nop());
                self.sc.buf.emit(a64::ldr32_reg_uxtw(26, 17, 25));
                let resume_word = self.sc.buf.pos();
                let vmla = self.vmla_scratch.map(|(r0, r1, _)| (r0, r1));
                self.push_cold_stub(ColdStub {
                    branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
                    tbnz_patch: Some((tbnz_patch, 26, 12)),
                    fault_word: None,
                    preserve_temps: false,
                    resume_word,
                    addr_reg: cold_addr_reg,
                    need_msr_nzcv: !self.hw_nzcv_valid,
                    entry_vmla: vmla,
                    resume_vmla: vmla,
                    kind: ColdKind::Read {
                        dst: VLoc::Unassigned,
                        width: IrWidth::W32,
                        signed: false,
                        big_endian: false,
                    },
                });
                // Note: cold path leaves loaded word in w26; copy to w25 on rejoin.
                self.sc.buf.emit(a64::mov32(25, 26));
            }
        }
        let a = self.read_gpr32(acc, 16);
        let (d, spill) = if fop == FusedAluOp::Cmp {
            (ZR, None)
        } else {
            self.dst_gpr32(dst, 16)
        };
        let logical = matches!(fop, FusedAluOp::And | FusedAluOp::Or | FusedAluOp::Xor);
        let arith_fm = if fop == FusedAluOp::Cmp && set_flags.is_empty() {
            FlagMask::NZCV
        } else {
            set_flags
        };
        let arith_partial = matches!(fop, FusedAluOp::Add | FusedAluOp::Sub | FusedAluOp::Cmp)
            && !arith_fm.is_empty()
            && !live_after.remove(arith_fm).is_empty();
        if (logical && want_flags && !can_skip_logical_merge(set_flags, live_after))
            || arith_partial
        {
            self.save_hw_flags_to_w23();
        }
        let mut need_logical_upd = false;
        let mut need_arith_upd = false;
        match fop {
            FusedAluOp::Add => {
                self.sc.buf.emit(if want_flags {
                    a64::adds32_reg(d, a, 25, Shift::Lsl, 0)
                } else {
                    a64::add32_reg(d, a, 25, Shift::Lsl, 0)
                });
                if want_flags {
                    need_arith_upd = true;
                }
            }
            FusedAluOp::Sub => {
                self.sc.buf.emit(if want_flags {
                    a64::subs32_reg(d, a, 25, Shift::Lsl, 0)
                } else {
                    a64::sub32_reg(d, a, 25, Shift::Lsl, 0)
                });
                if want_flags {
                    need_arith_upd = true;
                }
            }
            FusedAluOp::And => {
                self.sc.buf.emit(if want_nz {
                    a64::ands32_reg(d, a, 25, Shift::Lsl, 0)
                } else {
                    a64::and32_reg(d, a, 25, Shift::Lsl, 0)
                });
                if want_nz {
                    need_logical_upd = true;
                }
            }
            FusedAluOp::Or => {
                self.sc.buf.emit(a64::orr32_reg(d, a, 25, Shift::Lsl, 0));
                if want_nz {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            FusedAluOp::Xor => {
                self.sc.buf.emit(a64::eor32_reg(d, a, 25, Shift::Lsl, 0));
                if want_nz {
                    self.sc.buf.emit(a64::ands32_reg(ZR, d, d, Shift::Lsl, 0));
                    need_logical_upd = true;
                }
            }
            FusedAluOp::Cmp => {
                self.sc.buf.emit(a64::subs32_reg(ZR, a, 25, Shift::Lsl, 0));
                self.finish_arith_flags(arith_fm, live_after);
                return;
            }
        }
        if let Some(slot) = spill {
            self.emit_str_spill32(d, slot);
        }
        if need_logical_upd {
            self.update_logical_flags_live(set_flags, None, live_after);
        } else if need_arith_upd {
            self.finish_arith_flags(arith_fm, live_after);
        }
    }

    // -----------------------------------------------------------------------
    // ARM-specific IR helper ops
    // -----------------------------------------------------------------------

    fn emit_arm_media_parallel(&mut self, guest_pc: u32, opcode: u32) {
        self.flush_ext_cache_invalidate();
        self.restore_vmla_scratch();
        let op1 = (opcode >> 20) & 0x1F;
        let op2 = (opcode >> 5) & 7;
        let rd = (opcode >> 12) & 0xF;
        if rd == 15 || (op1 & 3) == 0 || matches!(op2, 5 | 6) {
            self.emit_interpret(guest_pc, opcode);
            return;
        }
        let rn = (opcode >> 16) & 0xF;
        let rm = opcode & 0xF;
        let n = if rn == 15 {
            self.sc.buf.mov_imm32(17, guest_pc.wrapping_add(8));
            17
        } else {
            rn as u8
        };
        let m = if rm == 15 {
            self.sc.buf.mov_imm32(26, guest_pc.wrapping_add(8));
            26
        } else {
            rm as u8
        };

        let neon_insn = match (op1 & 7, op2) {
            (0b010, 0) => Some(a64::sqadd_4h(30, 30, 31)),
            (0b010, 3) => Some(a64::sqsub_4h(30, 30, 31)),
            (0b010, 4) => Some(a64::sqadd_8b(30, 30, 31)),
            (0b010, 7) => Some(a64::sqsub_8b(30, 30, 31)),
            (0b011, 0) => Some(a64::shadd_4h(30, 30, 31)),
            (0b011, 3) => Some(a64::shsub_4h(30, 30, 31)),
            (0b011, 4) => Some(a64::shadd_8b(30, 30, 31)),
            (0b011, 7) => Some(a64::shsub_8b(30, 30, 31)),
            (0b110, 0) => Some(a64::uqadd_4h(30, 30, 31)),
            (0b110, 3) => Some(a64::uqsub_4h(30, 30, 31)),
            (0b110, 4) => Some(a64::uqadd_8b(30, 30, 31)),
            (0b110, 7) => Some(a64::uqsub_8b(30, 30, 31)),
            (0b111, 0) => Some(a64::uhadd_4h(30, 30, 31)),
            (0b111, 3) => Some(a64::uhsub_4h(30, 30, 31)),
            (0b111, 4) => Some(a64::uhadd_8b(30, 30, 31)),
            (0b111, 7) => Some(a64::uhsub_8b(30, 30, 31)),
            _ => None,
        };
        if let Some(vec_op) = neon_insn {
            self.emit_save_s30_s31();
            self.sc.buf.emit(a64::fmov_s_from_w(30, n));
            self.sc.buf.emit(a64::fmov_s_from_w(31, m));
            self.sc.buf.emit(vec_op);
            self.sc.buf.emit(a64::fmov_w_from_s(rd as u8, 30));
            self.emit_restore_s30_s31();
            return;
        }

        let packed = (op1 << 3) | op2;
        if n != 17 {
            self.sc.buf.emit(a64::mov32(17, n));
        }
        if m != 26 {
            self.sc.buf.emit(a64::mov32(26, m));
        }
        self.sc.buf.mov_imm32(16, packed);
        self.ensure_hw_flags();
        self.stub_call_raw(StubId::MediaParallel);
        self.hw_nzcv_valid = true;
        if rd as u8 != 26 {
            self.sc.buf.emit(a64::mov32(rd as u8, 26));
        }
    }

    fn emit_arm_vfp_to_int(&mut self, guest_pc: u32, opcode: u32) {
        self.flush_ext_cache_invalidate();
        self.restore_vmla_scratch();
        let opc_ext = (opcode >> 16) & 0xF;
        if !matches!(opc_ext, 0b1100 | 0b1101) {
            self.emit_interpret(guest_pc, opcode);
            return;
        }
        let double = ((opcode >> 8) & 0xF) == 11;
        let round_zero = (opcode & (1 << 7)) != 0;
        let signed = (opc_ext & 1) != 0;
        let dst = sreg((opcode >> 12) & 0xF, (opcode & (1 << 22)) != 0);
        if !double {
            let rm = sreg(opcode & 0xF, (opcode & (1 << 5)) != 0);
            let src = if !round_zero {
                self.sc.buf.emit(a64::frinti_s(dst, rm));
                dst
            } else {
                rm
            };
            if signed {
                self.sc.buf.emit(a64::fcvtzs_s_asimd(dst, src));
            } else {
                self.sc.buf.emit(a64::fcvtzu_s_asimd(dst, src));
            }
        } else {
            let rm = dreg(opcode & 0xF, (opcode & (1 << 5)) != 0);
            self.emit_save_s30_s31();
            self.emit_load_guest_d(30, rm);
            if !round_zero {
                self.sc.buf.emit(a64::frinti_d(30, 30));
            }
            if signed {
                self.sc.buf.emit(a64::fcvtzs_w_from_d(16, 30));
            } else {
                self.sc.buf.emit(a64::fcvtzu_w_from_d(16, 30));
            }
            self.emit_restore_s30_s31();
            self.sc.buf.emit(a64::fmov_s_from_w(dst, 16));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::IrCond;

    #[test]
    fn extra_encodings_match_objdump() {
        let objdump = "/usr/bin/aarch64-linux-gnu-objdump";
        if !std::path::Path::new(objdump).exists() {
            return;
        }
        let cases: &[(u32, &str)] = &[
            (udiv32(0, 1, 2), "udiv\tw0, w1, w2"),
            (sdiv32(0, 1, 2), "sdiv\tw0, w1, w2"),
            (udiv64(0, 1, 2), "udiv\tx0, x1, x2"),
            (sdiv64(0, 1, 2), "sdiv\tx0, x1, x2"),
            (msub32(0, 1, 2, 3), "msub\tw0, w1, w2, w3"),
            (adds64_imm(0, 1, 5, false), "adds\tx0, x1, #0x5"),
            (adds64_reg(0, 1, 2, Shift::Lsl, 0), "adds\tx0, x1, x2"),
            (add64_sp_uxtx(17, SP, 17), "add\tx17, sp, x17"),
            (sub64_sp_uxtx(SP, SP, 16), "sub\tsp, sp, x16"),
            (adc64(0, 1, 2), "adc\tx0, x1, x2"),
            (adcs64(0, 1, 2), "adcs\tx0, x1, x2"),
            (sbc64(0, 1, 2), "sbc\tx0, x1, x2"),
            (sbcs64(0, 1, 2), "sbcs\tx0, x1, x2"),
            (mvn64(0, 1), "mvn\tx0, x1"),
            (bics64_reg(0, 1, 2, Shift::Lsl, 0), "bics\tx0, x1, x2"),
            (lslv64(0, 1, 2), "lsl\tx0, x1, x2"),
            (lsrv64(0, 1, 2), "lsr\tx0, x1, x2"),
            (asrv64(0, 1, 2), "asr\tx0, x1, x2"),
            (rorv64(0, 1, 2), "ror\tx0, x1, x2"),
            (ror64_imm(0, 1, 7), "ror\tx0, x1, #7"),
            (sbfx32(0, 1, 4, 8), "sbfx\tw0, w1, #4, #8"),
            (sbfx64(0, 1, 4, 40), "sbfx\tx0, x1, #4, #40"),
            (ubfx64(0, 1, 4, 40), "ubfx\tx0, x1, #4, #40"),
            (clz64(0, 1), "clz\tx0, x1"),
            (rev64(0, 1), "rev\tx0, x1"),
            (csel64(0, 1, 2, cond::LO), "csel\tx0, x1, x2, cc"),
            (ldrsb32_uoff(0, 25, 3), "ldrsb\tw0, [x25, #3]"),
            (ldrsh32_uoff(0, 25, 4), "ldrsh\tw0, [x25, #4]"),
            (ldr64_reg_uxtw(16, 20, 25), "ldr\tx16, [x20, w25, uxtw]"),
            (str64_reg_uxtw(16, 20, 25), "str\tx16, [x20, w25, uxtw]"),
            (ldr_d_reg_uxtw(30, 20, 16), "ldr\td30, [x20, w16, uxtw]"),
            (str_d_reg_uxtw(30, 20, 16), "str\td30, [x20, w16, uxtw]"),
        ];
        let bin = std::env::temp_dir().join(format!("quench-ir-a64-enc-{}.bin", std::process::id()));
        let bytes: Vec<u8> = cases.iter().flat_map(|&(w, _)| w.to_le_bytes()).collect();
        std::fs::write(&bin, bytes).unwrap();
        let out = std::process::Command::new(objdump)
            .args(["-D", "-b", "binary", "-m", "aarch64", bin.to_str().unwrap()])
            .output()
            .unwrap();
        std::fs::remove_file(&bin).ok();
        let text = String::from_utf8(out.stdout).unwrap();
        let disasm: Vec<&str> = text.lines().filter(|l| l.starts_with(' ')).collect();
        assert_eq!(disasm.len(), cases.len(), "disasm:\n{text}");
        for (i, (line, &(_, exp))) in disasm.iter().zip(cases.iter()).enumerate() {
            assert!(
                line.contains(exp),
                "insn #{i} mismatch:\n  got: {line}\n  exp: {exp}"
            );
        }
    }

    #[test]
    fn generic32_ir_function_emits_aligned_code_without_x18() {
        let mut f = IrFunction::new();
        f.entry_guest_pc = 0x0010_0000;
        let b0 = f.begin_block(0x0010_0000, false);
        let r0 = f.alloc_vreg();
        let r20 = f.alloc_vreg();
        let sum = f.alloc_vreg();
        let lr = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(20), src: r0 });
        f.push_op(IrOp::ReadGuestGpr { dst: r20, reg: GuestReg(20) });
        f.push_op(IrOp::Alu {
            dst: sum,
            op: AluOp::Add,
            lhs: r0,
            rhs: r20,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: sum });
        f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f.push_op(IrOp::BranchCond {
            cond: IrCond::Eq,
            target_block: b0,
            fallthrough_block: 1,
        });
        f.end_block(b0);
        let b1 = f.begin_block(0x0010_0010, false);
        let lr2 = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: lr2, reg: GuestReg(14) });
        f.push_op(IrOp::Return { target: lr2 });
        f.end_block(b1);

        let img = compile_ir_function_a64(
            &f,
            CompileOptions {
                target: HostArch::AArch64,
                memory_mode: MemoryMode::Fastmem { mask: None },
                ..CompileOptions::default()
            },
            RegCacheConfig::aarch64_generic32(),
        );
        assert!(img.code.len().is_multiple_of(4));
        assert!(img.enter_offset.is_multiple_of(4));
        assert_eq!(img.entries.len(), 1);
        assert!(img.entries[0].1.is_multiple_of(4));
    }

    fn code_words(img: &CompiledImage) -> Vec<u32> {
        img.code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn fastmem_store_fp_double_preserves_index_register() {
        let mut f = IrFunction::new();
        f.entry_guest_pc = 0x0010_0000;
        let b0 = f.begin_block(0x0010_0000, false);
        let base = f.alloc_vreg();
        let dval = f.alloc_vreg();
        let lr = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(0) });
        f.push_op(IrOp::ReadGuestFp { dst: dval, reg: 13, double: true });
        f.push_op(IrOp::StoreFp {
            base,
            disp: 8,
            src: dval,
            double: true,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
        f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f.push_op(IrOp::Return { target: lr });
        f.end_block(b0);

        let img = compile_ir_function_a64(
            &f,
            CompileOptions {
                target: HostArch::AArch64,
                memory_mode: MemoryMode::Fastmem { mask: None },
                ..CompileOptions::default()
            },
            RegCacheConfig::aarch64_arm32(),
        );
        let words = code_words(&img);
        assert!(
            words.contains(&str_d_reg_uxtw(30, 20, 25)),
            "expected str d30, [x20, w25, uxtw]"
        );
        assert!(
            !words.contains(&str_d_reg_uxtw(30, 20, 16)),
            "must not emit str d30, [x20, w16, uxtw] after load_fp_d_into clobbers x16"
        );
    }

    #[test]
    fn partial_flag_sub_merges_via_mrs_nzcv() {
        let mut f = IrFunction::new();
        f.entry_guest_pc = 0x0010_0000;
        let b0 = f.begin_block(0x0010_0000, false);
        let a = f.alloc_vreg();
        let b = f.alloc_vreg();
        let diff = f.alloc_vreg();
        let lr = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: a, reg: GuestReg(0) });
        f.push_op(IrOp::ReadGuestGpr { dst: b, reg: GuestReg(1) });
        f.push_op(IrOp::Alu {
            dst: diff,
            op: AluOp::Sub,
            lhs: a,
            rhs: b,
            width: IrWidth::W32,
            set_flags: FlagMask::Z,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: diff });
        f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f.push_op(IrOp::Return { target: lr });
        f.end_block(b0);

        let img = compile_ir_function_a64(
            &f,
            CompileOptions {
                target: HostArch::AArch64,
                ..CompileOptions::default()
            },
            RegCacheConfig::aarch64_arm32(),
        );
        let words = code_words(&img);
        let body_start = (img.entries[0].1 / 4) as usize;
        let body = &words[body_start..];
        let subs_pos = body
            .iter()
            .position(|&w| w == a64::subs32_reg(5, 0, 1, Shift::Lsl, 0))
            .expect("expected subs w5, w0, w1");
        let mrs_pos = body[subs_pos + 1..]
            .iter()
            .position(|&w| w == a64::mrs_nzcv(16))
            .expect("expected mrs x16, nzcv after partial-flag subs");
        assert!(mrs_pos <= 4, "mrs x16, nzcv should immediately follow partial-flag subs");
    }

    #[test]
    fn post_call_guard_restores_sp_when_extra_frame_nonzero() {
        let mut f = IrFunction::new();
        f.entry_guest_pc = 0x0010_0000;
        let b0 = f.begin_block(0x0010_0000, false);
        let r0 = f.alloc_vreg();
        let r20 = f.alloc_vreg();
        let sum = f.alloc_vreg();
        let lr = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(20), src: r0 });
        f.push_op(IrOp::CallDirect {
            target_key: 0x0010_0100,
            link_pc: 0x0010_0008,
            caller_thumb: false,
            callee_thumb: false,
            callee_kills_flags: false,
        });
        f.push_op(IrOp::ReadGuestGpr { dst: r20, reg: GuestReg(20) });
        f.push_op(IrOp::Alu {
            dst: sum,
            op: AluOp::Add,
            lhs: r0,
            rhs: r20,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: sum });
        f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f.push_op(IrOp::Return { target: lr });
        f.end_block(b0);

        let img = compile_ir_function_a64(
            &f,
            CompileOptions {
                target: HostArch::AArch64,
                verify_return_pc: true,
                ..CompileOptions::default()
            },
            RegCacheConfig::aarch64_arm32(),
        );
        let words = code_words(&img);
        let body_start = (img.entries[0].1 / 4) as usize;
        let body = &words[body_start..];
        let guard_cbz = a64::cbz32(16, 3);
        let mov_sp_x29 = a64::mov_sp(SP, 29);
        let found = body
            .windows(3)
            .any(|w| w[0] == guard_cbz && w[1] == mov_sp_x29 && (w[2] & 0xFC00_0000) == 0x1400_0000);
        assert!(found, "expected cbz w16, +3; mov sp, x29; b IndirectJump in post-call guard");
    }

    fn compile_arm32_kernel(words: &[u32], entry_off: u32, options: CompileOptions) -> (Vec<u32>, usize, u32) {
        let base = 0x0010_0000u32;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let entry = base + entry_off;
        let prog = Program::new(
            Segment::new(base, bytes),
            vec![(entry, crate::binary::SeedSource::Entry)],
        );
        let img = compile_program(0, prog.text.hash(), &prog, &[], options, |_, _| {});
        let all = code_words(&img);
        let body_word = (img
            .entries
            .iter()
            .find(|&&(k, _)| k == entry)
            .expect("entry missing")
            .1
            / 4) as usize;
        // Disallow any `sub sp, sp, #imm` (`(w & 0xFF80_03FF) == 0xD100_03FF`) or `mov sp, x29` (`add sp, x29, #0`) inside the body.
        let _ = all.len();
        // Return `(all_words, body_start, entry)`.
        (all, body_word, entry)
    }

    #[test]
    fn bench_kernels_ir_a64_zero_spill_and_burst_invariants() {
        let dp_imm = |cond: u32, op: u32, s: bool, rd: u32, rn: u32, imm8: u32| -> u32 {
            (cond << 28) | (1 << 25) | (op << 21) | ((s as u32) << 20) | (rn << 16) | (rd << 12) | imm8
        };
        let dp_reg = |cond: u32, op: u32, s: bool, rd: u32, rn: u32, rm: u32, st: u32, imm5: u32| -> u32 {
            (cond << 28)
                | (op << 21)
                | ((s as u32) << 20)
                | (rn << 16)
                | (rd << 12)
                | ((imm5 & 31) << 7)
                | ((st & 3) << 5)
                | rm
        };
        let br = |cond: u32, link: bool, from: usize, to: usize| -> u32 {
            let diff = ((to as i32) - (from as i32) - 2) & 0x00FF_FFFF;
            (cond << 28) | (0b101 << 25) | ((link as u32) << 24) | (diff as u32)
        };
        let ldr_imm = |rd: u32, rn: u32, off: u32| -> u32 { 0xE590_0000 | (rn << 16) | (rd << 12) | off };
        let str_imm = |rd: u32, rn: u32, off: u32| -> u32 { 0xE580_0000 | (rn << 16) | (rd << 12) | off };
        let vfp_dp = |base: u32, sd: u32, sn: u32, sm: u32| -> u32 {
            0xE000_0A00
                | base
                | ((sd & 1) << 22)
                | ((sn >> 1) << 16)
                | ((sd >> 1) << 12)
                | ((sn & 1) << 7)
                | ((sm & 1) << 5)
                | (sm >> 1)
        };
        let vldr_s = |sd: u32, rn: u32, off: u32| -> u32 {
            0xED90_0A00 | ((sd & 1) << 22) | (rn << 16) | ((sd >> 1) << 12) | (off / 4)
        };
        let vmov_r_s = |rt: u32, sn: u32| -> u32 {
            0xEE10_0A10 | ((sn >> 1) << 16) | (rt << 12) | ((sn & 1) << 7)
        };
        let is_sp_load_or_store = |w: u32| {
            // `ldr/str w*, [sp, #uimm]` or `ldr/str x*, [sp, #uimm]`
            let op = w & 0xFFC0_03E0;
            op == 0xB940_03E0 || op == 0xB900_03E0 || op == 0xF940_03E0 || op == 0xF900_03E0
        };
        let is_ldp_w = |w: u32| (w & 0xFFC0_0000) == 0x2940_0000;
        let is_stp_w = |w: u32| (w & 0xFFC0_0000) == 0x2900_0000;
        let is_extra_frame_sub = |w: u32| (w & 0xFF80_03FF) == 0xD100_03FF;
        let mov_sp_x29 = a64::mov_sp(SP, 29);

        // 1. ALU mix
        let mut alu = vec![
            ldr_imm(2, 15, 12 * 4 - 8), // ldr r2, [pc, #lit]
            dp_reg(0xE, 0xD, false, 3, 0, 1, 0, 0),
            dp_imm(0xE, 0xA, true, 0, 0, 0),
            0, // beq done (idx 3)
            dp_reg(0xE, 0x1, false, 3, 3, 3, 1, 13), // eor r3, r3, r3, lsr #13
            0xE001_0293, // mul r1, r3, r2
            dp_reg(0xE, 0x1, false, 3, 0, 1, 0, 5), // eor r3, r0, r1, lsl #5
            dp_reg(0xE, 0x4, false, 3, 1, 3, 0, 0), // add r3, r1, r3
            dp_imm(0xE, 0x2, true, 0, 0, 1), // subs r0, r0, #1
            br(0x1, false, 9, 4),
            dp_reg(0xE, 0xD, false, 0, 0, 3, 0, 0),
            0xE12F_FF1E,
            0x0100_0193,
        ];
        alu[3] = br(0x0, false, 3, 10);

        // 2. fib(28)
        let fib = vec![
            dp_imm(0xE, 0xA, true, 0, 0, 1),
            0xD12F_FF1E, // bxle lr
            0xE92D_4070, // push {r4-r6, lr}
            dp_reg(0xE, 0xD, false, 4, 0, 0, 0, 0),
            dp_imm(0xE, 0x2, false, 0, 4, 1),
            br(0xE, true, 5, 0),
            dp_reg(0xE, 0xD, false, 5, 0, 0, 0, 0),
            dp_imm(0xE, 0x2, false, 0, 4, 2),
            br(0xE, true, 8, 0),
            dp_reg(0xE, 0x4, false, 0, 5, 0, 0, 0),
            0xE8BD_8070, // pop {r4-r6, pc}
        ];

        // 3. mem_stride
        let mut mem_stride = vec![
            0xE92D_4070,
            dp_imm(0xE, 0xD, false, 3, 0, 0),
            dp_imm(0xE, 0xA, true, 0, 1, 0),
            0, // beq done (idx 3)
            dp_imm(0xE, 0xA, true, 0, 2, 0),
            0, // beq done (idx 5)
            dp_reg(0xE, 0xD, false, 4, 0, 0, 0, 0),
            dp_reg(0xE, 0xD, false, 5, 0, 1, 0, 0),
            0xE494_6004, // ldr r6, [r4], #4
            dp_reg(0xE, 0x4, false, 3, 3, 6, 0, 0),
            dp_imm(0xE, 0x2, true, 5, 5, 1),
            br(0x1, false, 11, 8),
            dp_imm(0xE, 0x2, false, 2, 2, 1),
            br(0xE, false, 13, 4),
            dp_reg(0xE, 0xD, false, 0, 0, 3, 0, 0),
            0xE8BD_8070,
        ];
        mem_stride[3] = br(0x0, false, 3, 14);
        mem_stride[5] = br(0x0, false, 5, 14);

        // 4. matvec
        let mut mv = vec![
            0xEC90_0A10, // vldmia r0, {s0-s15}
            0xEC91_8A04, // vldmia r1, {s16-s19}
            vldr_s(20, 1, 16),
            vldr_s(21, 1, 20),
            vldr_s(22, 1, 24),
            vldr_s(23, 1, 28),
            dp_imm(0xE, 0xA, true, 0, 2, 0),
            0, // beq done (idx 7)
        ];
        let mv_loop = mv.len();
        for row in 0u32..4 {
            let dst = 24 + row;
            let m = row * 4;
            mv.push(vfp_dp(0x0E20_0000, dst, m, 16));
            mv.push(vfp_dp(0x0E00_0000, dst, m + 1, 17));
            mv.push(vfp_dp(0x0E00_0000, dst, m + 2, 18));
            mv.push(vfp_dp(0x0E00_0000, dst, m + 3, 19));
        }
        for row in 0u32..4 {
            mv.push(vfp_dp(0x0E30_0000, 20 + row, 20 + row, 24 + row));
        }
        for row in 0u32..4 {
            let sd = 16 + row;
            let sm = 24 + row;
            mv.push(0xEEB0_0A40 | ((sd & 1) << 22) | ((sd >> 1) << 12) | ((sm & 1) << 5) | (sm >> 1));
        }
        mv.push(dp_imm(0xE, 0x2, true, 2, 2, 1));
        let bne_idx = mv.len();
        mv.push(br(0x1, false, bne_idx, mv_loop));
        let mv_done = mv.len();
        mv.push(vmov_r_s(0, 20));
        mv.push(vmov_r_s(1, 21));
        mv.push(dp_reg(0xE, 0x1, false, 0, 0, 1, 0, 0));
        mv.push(vmov_r_s(1, 22));
        mv.push(dp_reg(0xE, 0x1, false, 0, 0, 1, 0, 0));
        mv.push(vmov_r_s(1, 23));
        mv.push(dp_reg(0xE, 0x1, false, 0, 0, 1, 0, 0));
        mv.push(0xE12F_FF1E);
        mv[7] = br(0x0, false, 7, mv_done);

        // 5. upper_reg_loop
        let upper_save = (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11);
        let mut upper = vec![
            0xE92D_4000 | upper_save,
            0, // ldr r7, [pc, #lit_prime] (idx 1)
            0, // ldr r10, [pc, #lit_mix] (idx 2)
            dp_reg(0xE, 0xD, false, 5, 0, 0, 0, 0),
            dp_reg(0xE, 0xD, false, 6, 0, 1, 0, 0),
            dp_reg(0xE, 0xD, false, 8, 0, 1, 0, 0),
            dp_imm(0xE, 0xA, true, 0, 5, 0),
            0, // beq done (idx 7)
            dp_reg(0xE, 0x1, false, 6, 6, 6, 1, 13),
            0xE009_0796, // mul r9, r6, r7
            dp_reg(0xE, 0x1, false, 11, 5, 9, 0, 5),
            dp_reg(0xE, 0x4, false, 6, 9, 11, 0, 0),
            dp_reg(0xE, 0x1, false, 8, 8, 6, 0, 7),
            dp_reg(0xE, 0x4, false, 8, 8, 10, 0, 0),
            dp_reg(0xE, 0x1, false, 6, 6, 8, 1, 11),
            dp_imm(0xE, 0x2, true, 5, 5, 1),
            br(0x1, false, 16, 8),
            dp_reg(0xE, 0x1, false, 0, 6, 8, 0, 0),
            0xE8BD_8000 | upper_save,
            0x0100_0193,
            0x9E37_79B9,
        ];
        upper[1] = ldr_imm(7, 15, (19 - 1 - 2) * 4);
        upper[2] = ldr_imm(10, 15, (20 - 2 - 2) * 4);
        upper[7] = br(0x0, false, 7, 17);

        // 6. struct_pagetable_burst
        let ssave = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12);
        let mut sburst = vec![
            0xE92D_4000 | ssave,
            dp_imm(0xE, 0xD, false, 11, 0, 0),
            dp_imm(0xE, 0xA, true, 0, 1, 0),
            0, // idx 3
            dp_imm(0xE, 0xA, true, 0, 2, 0),
            0, // idx 5
            dp_reg(0xE, 0xD, false, 4, 0, 0, 0, 0), // outer (idx 6)
            dp_reg(0xE, 0xD, false, 10, 0, 1, 0, 0),
            ldr_imm(5, 4, 0), // inner (idx 8)
            ldr_imm(6, 4, 4),
            ldr_imm(7, 4, 8),
            ldr_imm(8, 4, 12),
            ldr_imm(9, 4, 16),
            ldr_imm(12, 4, 20),
            ldr_imm(3, 4, 24),
            dp_reg(0xE, 0x4, false, 5, 5, 6, 0, 0),
            dp_reg(0xE, 0x1, false, 6, 6, 7, 0, 0),
            dp_reg(0xE, 0x4, false, 7, 7, 8, 0, 0),
            dp_reg(0xE, 0x1, false, 8, 8, 9, 0, 0),
            dp_reg(0xE, 0x4, false, 9, 9, 12, 0, 0),
            dp_reg(0xE, 0x1, false, 12, 12, 3, 0, 0),
            dp_reg(0xE, 0x4, false, 3, 3, 5, 0, 0),
            dp_reg(0xE, 0x4, false, 11, 11, 3, 0, 0),
            ldr_imm(3, 4, 28),
            dp_reg(0xE, 0x1, false, 5, 5, 2, 0, 0),
            dp_reg(0xE, 0x4, false, 6, 6, 3, 0, 0),
            dp_reg(0xE, 0x4, false, 7, 7, 2, 0, 0),
            dp_reg(0xE, 0x1, false, 8, 8, 3, 0, 0),
            str_imm(5, 4, 32),
            str_imm(6, 4, 36),
            str_imm(7, 4, 40),
            str_imm(8, 4, 44),
            str_imm(9, 4, 48),
            str_imm(12, 4, 52),
            dp_reg(0xE, 0x1, false, 5, 3, 2, 0, 0),
            dp_reg(0xE, 0x4, false, 12, 12, 3, 0, 0),
            str_imm(5, 4, 56),
            str_imm(12, 4, 60),
            dp_reg(0xE, 0x1, false, 11, 11, 12, 0, 0),
            dp_imm(0xE, 0x4, false, 4, 4, 64),
            dp_imm(0xE, 0x2, true, 10, 10, 1),
            br(0x1, false, 41, 8),
            dp_imm(0xE, 0x2, true, 2, 2, 1),
            br(0x1, false, 43, 6),
            dp_reg(0xE, 0xD, false, 0, 0, 11, 0, 0),
            0xE8BD_8000 | ssave,
        ];
        sburst[3] = br(0x0, false, 3, 44);
        sburst[5] = br(0x0, false, 5, 44);

        let default_opts = CompileOptions {
            target: HostArch::AArch64,
            ..CompileOptions::default()
        };
        let mut turbo_opts = CompileOptions::turbo_fastmem(None);
        turbo_opts.target = HostArch::AArch64;

        let is_eor32_shifted = |w: u32, shift: u32, amount: u32| {
            (w & 0xFF20_0000) == 0x4A00_0000
                && ((w >> 22) & 3) == shift
                && ((w >> 10) & 0x3F) == amount
        };
        let is_ldr32_uxtw_base_idx = |w: u32, xn: u32, wm: u32| {
            (w & 0xFFE0_FC00) == 0xB860_4800
                && ((w >> 5) & 31) == xn
                && ((w >> 16) & 31) == wm
        };

        let is_mrs_nzcv = |w: u32| (w & 0xFFFF_FFE0) == 0xD53B_4200;
        let is_msr_nzcv = |w: u32| (w & 0xFFFF_FFE0) == 0xD51B_4200;

        for (mode_name, opts) in [("default", default_opts), ("turbo", turbo_opts)] {
            for (k_name, words) in [
                ("alu_mix", &alu[..]),
                ("fib", &fib[..]),
                ("mem_stride", &mem_stride[..]),
                ("matvec", &mv[..]),
                ("upper_reg_loop", &upper[..]),
                ("struct_pagetable_burst", &sburst[..]),
            ] {
                let (all, body_start, _) = compile_arm32_kernel(words, 0, opts);
                let body = &all[body_start..];
                let has_sub = body.iter().any(|&w| is_extra_frame_sub(w));
                let has_mov_sp = body.contains(&mov_sp_x29);
                let has_spill = body.iter().any(|&w| is_sp_load_or_store(w));
                let has_ldp = body.iter().any(|&w| is_ldp_w(w));
                let has_stp = body.iter().any(|&w| is_stp_w(w));

                assert!(
                    !has_sub && !has_mov_sp && !has_spill,
                    "{k_name} ({mode_name}) unexpectedly used extra frame/spills: sub={has_sub} mov_sp={has_mov_sp} spill={has_spill}"
                );
                match k_name {
                    "alu_mix" => {
                        assert!(
                            body.iter().any(|&w| is_eor32_shifted(w, 1, 13)),
                            "alu_mix ({mode_name}) missing shifted eor lsr #13"
                        );
                        assert!(
                            body.iter().any(|&w| is_eor32_shifted(w, 0, 5)),
                            "alu_mix ({mode_name}) missing shifted eor lsl #5"
                        );
                    }
                    "upper_reg_loop" => {
                        for (sh, amt, label) in [
                            (1, 13, "lsr #13"),
                            (0, 5, "lsl #5"),
                            (0, 7, "lsl #7"),
                            (1, 11, "lsr #11"),
                        ] {
                            assert!(
                                body.iter().any(|&w| is_eor32_shifted(w, sh, amt)),
                                "upper_reg_loop ({mode_name}) missing shifted eor {label}"
                            );
                        }
                    }
                    "mem_stride" => {
                        assert!(
                            !body.iter().any(|&w| is_mrs_nzcv(w) || is_msr_nzcv(w)),
                            "mem_stride ({mode_name}) unexpectedly emitted mrs/msr nzcv"
                        );
                        if mode_name == "turbo" {
                            assert!(
                                body.iter().any(|&w| is_ldr32_uxtw_base_idx(w, 20, 4)),
                                "mem_stride (turbo) missing ldr w*, [x20, w4, uxtw]"
                            );
                            assert!(
                                body.contains(&a64::add32_imm(4, 4, 4, false)),
                                "mem_stride (turbo) missing post-index sunk add w4, w4, #4"
                            );
                        }
                    }
                    "fib" => {
                        assert!(
                            has_ldp && has_stp,
                            "fib ({mode_name}) missing burst ldp/stp: ldp={has_ldp} stp={has_stp}"
                        );
                        assert!(
                            !body.iter().any(|&w| is_mrs_nzcv(w) || is_msr_nzcv(w)),
                            "fib ({mode_name}) unexpectedly emitted mrs/msr nzcv"
                        );
                        if mode_name == "turbo" {
                            assert!(
                                body.len() <= 40,
                                "fib (turbo) body too large: {} words (expected <= 40)",
                                body.len()
                            );
                            let mov_w14_18 = a64::movz32(14, 0x18, 0);
                            assert!(
                                body.iter().filter(|&&w| w == mov_w14_18).count() == 1,
                                "fib (turbo) should emit mov w14, #0x18 exactly once"
                            );
                        }
                    }
                    "struct_pagetable_burst" => {
                        assert!(
                            has_ldp && has_stp,
                            "{k_name} ({mode_name}) missing burst ldp/stp: ldp={has_ldp} stp={has_stp}"
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn multi_use_coalesce_blocked_across_pagetable_mmio_and_w64() {
        // 1) PageTable Store sits between Alu def and WriteGuestGpr(5, d):
        //    MMIO callback must observe old ctx.r[5], so d must NOT coalesce into w5.
        let mut f = IrFunction::new();
        f.entry_guest_pc = 0x0010_0000;
        let b0 = f.begin_block(0x0010_0000, false);
        let r0 = f.alloc_vreg();
        let r1 = f.alloc_vreg();
        let d = f.alloc_vreg();
        let sum = f.alloc_vreg();
        let lr = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        f.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
        f.push_op(IrOp::Alu {
            dst: d,
            op: AluOp::Add,
            lhs: r0,
            rhs: r1,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::Store {
            base: r0,
            disp: 0,
            src: r1,
            width: IrWidth::W32,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: d });
        f.push_op(IrOp::Alu {
            dst: sum,
            op: AluOp::Add,
            lhs: d,
            rhs: r0,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: sum });
        f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f.push_op(IrOp::Return { target: lr });
        f.end_block(b0);

        let mut sc = FnScratch::new();
        let spills = analyze_and_allocate_vregs(
            &f,
            CompileOptions {
                target: HostArch::AArch64,
                memory_mode: MemoryMode::PageTable,
                ..CompileOptions::default()
            },
            false,
            false,
            &mut sc,
        );
        assert_ne!(
            sc.vloc[d.index()],
            VLoc::GuestGpr(5),
            "must not coalesce into w5 across PageTable Store (MMIO sees old ctx.r[5])"
        );
        assert_eq!(
            sc.vloc[d.index()],
            VLoc::TempGpr(27),
            "expected d to stay live in w27 (preserved across PageTable Store), spills={spills}"
        );

        // 2) W64 def must never coalesce into 32-bit GuestGpr or TempGpr.
        let mut f64 = IrFunction::new();
        f64.entry_guest_pc = 0x0010_0000;
        let b0 = f64.begin_block(0x0010_0000, false);
        let a = f64.alloc_vreg();
        let b = f64.alloc_vreg();
        let wide = f64.alloc_vreg();
        let lo = f64.alloc_vreg();
        let lr = f64.alloc_vreg();
        f64.push_op(IrOp::ReadGuestGpr { dst: a, reg: GuestReg(0) });
        f64.push_op(IrOp::ReadGuestGpr { dst: b, reg: GuestReg(1) });
        f64.push_op(IrOp::Alu {
            dst: wide,
            op: AluOp::Add,
            lhs: a,
            rhs: b,
            width: IrWidth::W64,
            set_flags: FlagMask::NONE,
        });
        f64.push_op(IrOp::WriteGuestGpr { reg: GuestReg(4), src: wide });
        f64.push_op(IrOp::Extend {
            dst: lo,
            src: wide,
            from: IrWidth::W32,
            to: IrWidth::W32,
            signed: false,
        });
        f64.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: lo });
        f64.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f64.push_op(IrOp::Return { target: lr });
        f64.end_block(b0);

        let mut sc64 = FnScratch::new();
        let spills64 = analyze_and_allocate_vregs(
            &f64,
            CompileOptions {
                target: HostArch::AArch64,
                memory_mode: MemoryMode::Fastmem { mask: None },
                ..CompileOptions::default()
            },
            false,
            false,
            &mut sc64,
        );
        assert!(
            matches!(sc64.vloc[wide.index()], VLoc::Spill(_)),
            "W64 def must spill, got {:?}",
            sc64.vloc[wide.index()]
        );
        assert!(spills64 >= 1);
    }

    #[test]
    fn page_group_with_intervening_alu_emits_valid_cold_replay() {
        let mut f = IrFunction::new();
        f.entry_guest_pc = 0x0010_0000;
        let b0 = f.begin_block(0x0010_0000, false);
        let base = f.alloc_vreg();
        let v0 = f.alloc_vreg();
        let v1 = f.alloc_vreg();
        let sh = f.alloc_vreg();
        let mix = f.alloc_vreg();
        let lr = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(4) });
        f.push_op(IrOp::Load {
            dst: v0,
            base,
            disp: 0,
            width: IrWidth::W32,
            signed: false,
            big_endian: false,
            page_group: 0,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: v0 });
        f.push_op(IrOp::ShiftImm {
            dst: sh,
            kind: ShiftKind::Lsl,
            src: v0,
            amount: 3,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::Load {
            dst: v1,
            base,
            disp: 4,
            width: IrWidth::W32,
            signed: false,
            big_endian: false,
            page_group: 0,
        });
        f.push_op(IrOp::Alu {
            dst: mix,
            op: AluOp::Add,
            lhs: v1,
            rhs: sh,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: mix });
        f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f.push_op(IrOp::Return { target: lr });
        f.end_block(b0);
        f.page_groups.push(PageGroupInfo {
            base,
            min_disp: 0,
            span: 8,
            is_write: false,
            count: 2,
        });

        let img = compile_ir_function_a64(
            &f,
            CompileOptions {
                target: HostArch::AArch64,
                memory_mode: MemoryMode::PageTable,
                ..CompileOptions::default()
            },
            RegCacheConfig::aarch64_arm32(),
        );
        let objdump = "/usr/bin/aarch64-linux-gnu-objdump";
        if std::path::Path::new(objdump).exists() {
            let bin = std::env::temp_dir().join(format!("quench-pg-alu-{}.bin", std::process::id()));
            let body_bytes = &img.code[img.entries[0].1 as usize..];
            std::fs::write(&bin, body_bytes).unwrap();
            let out = std::process::Command::new(objdump)
                .args(["-D", "-b", "binary", "-m", "aarch64", bin.to_str().unwrap()])
                .output()
                .unwrap();
            std::fs::remove_file(&bin).ok();
            let text = String::from_utf8(out.stdout).unwrap();
            assert!(!text.contains(".inst"), "invalid instruction in page_group replay:\n{text}");
            assert!(
                text.matches("lsl").count() >= 2,
                "expected shift in both hot path and cold replay:\n{text}"
            );
            assert!(
                text.matches("bl\t").count() >= 2,
                "expected two SlowRead32 calls in cold replay:\n{text}"
            );
        }
    }

    #[test]
    fn temp_gpr_respects_clobber_masks_across_ops_and_page_group() {
        let opts_pt = CompileOptions {
            target: HostArch::AArch64,
            memory_mode: MemoryMode::PageTable,
            ..CompileOptions::default()
        };
        let opts_fm = CompileOptions {
            target: HostArch::AArch64,
            memory_mode: MemoryMode::Fastmem { mask: None },
            ..CompileOptions::default()
        };
        let check_no_temp_clobber = |op_mid: IrOp, opts: CompileOptions, forbidden_temps: &[u8]| {
            let mut f = IrFunction::new();
            f.entry_guest_pc = 0x0010_0000;
            let b0 = f.begin_block(0x0010_0000, false);
            let r0 = f.alloc_vreg();
            let r1 = f.alloc_vreg();
            let r2 = f.alloc_vreg();
            let t = f.alloc_vreg();
            let sum = f.alloc_vreg();
            let sum2 = f.alloc_vreg();
            let lr = f.alloc_vreg();
            f.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
            f.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
            f.push_op(IrOp::AluImm {
                dst: t,
                op: AluOp::Add,
                lhs: r0,
                imm: 7,
                width: IrWidth::W32,
                set_flags: FlagMask::NONE,
            });
            // Clobber r0 and read r2 before overwriting r2 so `t` cannot alias r0 or borrow w2,
            // forcing TempGpr or Spill.
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: r1 });
            f.push_op(op_mid);
            f.push_op(IrOp::ReadGuestGpr { dst: r2, reg: GuestReg(2) });
            f.push_op(IrOp::Alu {
                dst: sum,
                op: AluOp::Add,
                lhs: t,
                rhs: r1,
                width: IrWidth::W32,
                set_flags: FlagMask::NONE,
            });
            f.push_op(IrOp::Alu {
                dst: sum2,
                op: AluOp::Xor,
                lhs: sum,
                rhs: r2,
                width: IrWidth::W32,
                set_flags: FlagMask::NONE,
            });
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: sum2 });
            f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            f.push_op(IrOp::Return { target: lr });
            f.end_block(b0);

            let mut sc = FnScratch::new();
            let _ = analyze_and_allocate_vregs(&f, opts, false, false, &mut sc);
            if let VLoc::TempGpr(reg) = sc.vloc[t.index()] {
                assert!(
                    !forbidden_temps.contains(&reg),
                    "TempGpr({reg}) unlawfully lived across {op_mid:?}"
                );
            }
        };

        let dummy_v = VReg(0);
        let dummy_f = VReg(1);
        check_no_temp_clobber(
            IrOp::Shift { dst: VReg::NONE, kind: ShiftKind::Lsl, src: dummy_v, amount: dummy_f, width: IrWidth::W32, set_flags: FlagMask::NONE },
            opts_fm,
            &[25, 26],
        );
        check_no_temp_clobber(
            IrOp::MulWide { dst_lo: VReg::NONE, dst_hi: VReg::NONE, lhs: dummy_v, rhs: dummy_f, acc_lo: VReg::NONE, acc_hi: VReg::NONE, signed: false, set_flags: FlagMask::NONE },
            opts_fm,
            &[25, 26],
        );
        check_no_temp_clobber(
            IrOp::LoadFusedAlu { dst: VReg::NONE, op: FusedAluOp::Add, acc: dummy_v, base: dummy_f, disp: 0, width: IrWidth::W32, set_flags: FlagMask::NONE },
            opts_fm,
            &[25],
        );
        check_no_temp_clobber(
            IrOp::LoadFusedAlu { dst: VReg::NONE, op: FusedAluOp::Add, acc: dummy_v, base: dummy_f, disp: 0, width: IrWidth::W32, set_flags: FlagMask::NONE },
            opts_pt,
            &[25, 26],
        );
        check_no_temp_clobber(
            IrOp::FpCmp { lhs: dummy_v, rhs: VReg::NONE, double: false, quiet: true },
            opts_fm,
            &[25],
        );
        check_no_temp_clobber(
            IrOp::WriteGuestFpscr { src: dummy_v },
            opts_fm,
            &[25],
        );

        // Inside a validated PageTable page_group where `t` is NOT `info.base`: all three temps are forbidden.
        let mut fg = IrFunction::new();
        fg.entry_guest_pc = 0x0010_0000;
        let b0 = fg.begin_block(0x0010_0000, false);
        let r0 = fg.alloc_vreg();
        let r1 = fg.alloc_vreg();
        let t = fg.alloc_vreg();
        let l0 = fg.alloc_vreg();
        let l1 = fg.alloc_vreg();
        let sum = fg.alloc_vreg();
        let lr = fg.alloc_vreg();
        fg.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        fg.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
        fg.push_op(IrOp::AluImm {
            dst: t,
            op: AluOp::Add,
            lhs: r0,
            imm: 9,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        fg.push_op(IrOp::Load { dst: l0, base: r1, disp: 0, width: IrWidth::W32, signed: false, big_endian: false, page_group: 0 });
        fg.push_op(IrOp::Load { dst: l1, base: r1, disp: 4, width: IrWidth::W32, signed: false, big_endian: false, page_group: 0 });
        fg.push_op(IrOp::Alu { dst: sum, op: AluOp::Add, lhs: t, rhs: l1, width: IrWidth::W32, set_flags: FlagMask::NONE });
        fg.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: sum });
        fg.push_op(IrOp::WriteGuestGpr { reg: GuestReg(3), src: l0 });
        fg.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        fg.push_op(IrOp::Return { target: lr });
        fg.end_block(b0);
        fg.page_groups.push(PageGroupInfo { base: r1, min_disp: 0, span: 8, is_write: false, count: 2 });
        let mut scg = FnScratch::new();
        let _ = analyze_and_allocate_vregs(&fg, opts_pt, false, false, &mut scg);
        assert!(
            !matches!(scg.vloc[t.index()], VLoc::TempGpr(_)),
            "unrelated value must not live in TempGpr across PageTable page_group, got {:?}",
            scg.vloc[t.index()]
        );
    }

    #[test]
    fn page_group_elides_push_sp_update_via_w27() {
        let opts_pt = CompileOptions {
            target: HostArch::AArch64,
            memory_mode: MemoryMode::PageTable,
            ..CompileOptions::default()
        };
        let mut f = IrFunction::new();
        f.entry_guest_pc = 0x0010_0000;
        let b0 = f.begin_block(0x0010_0000, false);
        let old_sp = f.alloc_vreg();
        let new_sp = f.alloc_vreg();
        let r4 = f.alloc_vreg();
        let r5 = f.alloc_vreg();
        let lr = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: old_sp, reg: GuestReg(13) });
        f.push_op(IrOp::ReadGuestGpr { dst: r4, reg: GuestReg(4) });
        f.push_op(IrOp::ReadGuestGpr { dst: r5, reg: GuestReg(5) });
        let sub_idx = f.ops.len();
        f.push_op(IrOp::AluImm {
            dst: new_sp,
            op: AluOp::Sub,
            lhs: old_sp,
            imm: 16,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::Store {
            base: old_sp,
            disp: -16,
            src: r4,
            width: IrWidth::W32,
            big_endian: false,
            page_group: 0,
        });
        f.push_op(IrOp::Store {
            base: old_sp,
            disp: -12,
            src: r5,
            width: IrWidth::W32,
            big_endian: false,
            page_group: 0,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(13), src: new_sp });
        f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f.push_op(IrOp::Return { target: lr });
        f.end_block(b0);
        f.page_groups.push(PageGroupInfo {
            base: old_sp,
            min_disp: -16,
            span: 8,
            is_write: true,
            count: 2,
        });

        let mut sc = FnScratch::new();
        let spills = analyze_and_allocate_vregs(&f, opts_pt, false, false, &mut sc);
        assert_eq!(spills, 0, "expected zero spills across push page_group");
        assert!(sc.fused_skip[sub_idx], "expected AluImm(Sub, old_sp, 16) to be skipped");
        assert_eq!(
            sc.vloc[new_sp.index()],
            VLoc::TempGpr(27),
            "expected new_sp to reuse w27 from page_group"
        );
    }

    #[test]
    fn dead_gpr_borrow_never_clobbers_live_or_mmio_observed_gpr() {
        let opts_fm = CompileOptions {
            target: HostArch::AArch64,
            memory_mode: MemoryMode::Fastmem { mask: None },
            ..CompileOptions::default()
        };
        let opts_pt = CompileOptions {
            target: HostArch::AArch64,
            memory_mode: MemoryMode::PageTable,
            ..CompileOptions::default()
        };

        // Helper builds: r0 = r0; r1 = r1; t = r0 + 7; r0 = r1; [mid]; sum = t + r1; r2 = sum; ret lr.
        let run_case = |opts: CompileOptions, mid: Option<IrOp>, read_r2_before_write: bool| {
            let mut f = IrFunction::new();
            f.entry_guest_pc = 0x0010_0000;
            let b0 = f.begin_block(0x0010_0000, false);
            let r0 = f.alloc_vreg();
            let r1 = f.alloc_vreg();
            let t = f.alloc_vreg();
            let sum = f.alloc_vreg();
            let lr = f.alloc_vreg();
            f.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
            f.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
            f.push_op(IrOp::AluImm {
                dst: t,
                op: AluOp::Add,
                lhs: r0,
                imm: 7,
                width: IrWidth::W32,
                set_flags: FlagMask::NONE,
            });
            f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: r1 });
            if let Some(m) = mid {
                f.push_op(m);
            }
            if read_r2_before_write {
                let r2 = f.alloc_vreg();
                let sum2 = f.alloc_vreg();
                f.push_op(IrOp::ReadGuestGpr { dst: r2, reg: GuestReg(2) });
                f.push_op(IrOp::Alu {
                    dst: sum,
                    op: AluOp::Add,
                    lhs: t,
                    rhs: r1,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                f.push_op(IrOp::Alu {
                    dst: sum2,
                    op: AluOp::Xor,
                    lhs: sum,
                    rhs: r2,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: sum2 });
            } else {
                f.push_op(IrOp::Alu {
                    dst: sum,
                    op: AluOp::Add,
                    lhs: t,
                    rhs: r1,
                    width: IrWidth::W32,
                    set_flags: FlagMask::NONE,
                });
                f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: sum });
            }
            f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
            f.push_op(IrOp::Return { target: lr });
            f.end_block(b0);

            let mut sc = FnScratch::new();
            let _ = analyze_and_allocate_vregs(&f, opts, false, false, &mut sc);
            sc.vloc[t.index()]
        };

        // (a) In Fastmem, r2 is overwritten before any read, so `t` borrows w2.
        assert_eq!(run_case(opts_fm, None, false), VLoc::GuestGpr(2));

        // (b) In PageTable, a Load/Store between def and WriteGuestGpr(2) may observe ctx.r[2].
        let pt_load = IrOp::Load {
            dst: VReg::NONE,
            base: VReg(1),
            disp: 0,
            width: IrWidth::W32,
            signed: false,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        };
        let pt_store = IrOp::Store {
            base: VReg(1),
            disp: 0,
            src: VReg(1),
            width: IrWidth::W32,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        };
        assert_ne!(run_case(opts_pt, Some(pt_load), false), VLoc::GuestGpr(2));
        assert_ne!(run_case(opts_pt, Some(pt_store), false), VLoc::GuestGpr(2));

        // (c) Reading r2 before WriteGuestGpr(2) makes r2 live, so `t` must NOT borrow w2.
        assert_ne!(run_case(opts_fm, None, true), VLoc::GuestGpr(2));

        // (d) BranchCond before WriteGuestGpr(2) resets dead_mask, so `t` must NOT borrow w2;
        //     and an active ReadGuestGpr(2) interval overlapping `t` also blocks borrowing w2.
        let mut fb = IrFunction::new();
        fb.entry_guest_pc = 0x0010_0000;
        let b0 = fb.begin_block(0x0010_0000, false);
        let r0 = fb.alloc_vreg();
        let r1 = fb.alloc_vreg();
        let t = fb.alloc_vreg();
        let sum = fb.alloc_vreg();
        let lr = fb.alloc_vreg();
        fb.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        fb.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
        fb.push_op(IrOp::AluImm {
            dst: t,
            op: AluOp::Add,
            lhs: r0,
            imm: 7,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        fb.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: r1 });
        fb.push_op(IrOp::BranchCond { cond: IrCond::Eq, target_block: 1, fallthrough_block: 1 });
        fb.push_op(IrOp::Alu {
            dst: sum,
            op: AluOp::Add,
            lhs: t,
            rhs: r1,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        fb.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: sum });
        fb.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        fb.push_op(IrOp::Return { target: lr });
        fb.end_block(b0);
        let b1 = fb.begin_block(0x0010_0020, false);
        let lr1 = fb.alloc_vreg();
        fb.push_op(IrOp::ReadGuestGpr { dst: lr1, reg: GuestReg(14) });
        fb.push_op(IrOp::Return { target: lr1 });
        fb.end_block(b1);
        let mut scb = FnScratch::new();
        let _ = analyze_and_allocate_vregs(&fb, opts_fm, false, false, &mut scb);
        assert_ne!(scb.vloc[t.index()], VLoc::GuestGpr(2));

        // Active ReadGuestGpr(2) interval overlapping `t` while `r2` is written later in the block.
        let mut fo = IrFunction::new();
        fo.entry_guest_pc = 0x0010_0000;
        let ob0 = fo.begin_block(0x0010_0000, false);
        let r0 = fo.alloc_vreg();
        let r1 = fo.alloc_vreg();
        let r2 = fo.alloc_vreg();
        let t = fo.alloc_vreg();
        let sum = fo.alloc_vreg();
        let lr = fo.alloc_vreg();
        fo.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        fo.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
        fo.push_op(IrOp::ReadGuestGpr { dst: r2, reg: GuestReg(2) });
        fo.push_op(IrOp::AluImm {
            dst: t,
            op: AluOp::Add,
            lhs: r0,
            imm: 7,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        fo.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: r1 });
        fo.push_op(IrOp::Alu {
            dst: sum,
            op: AluOp::Add,
            lhs: t,
            rhs: r2,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        fo.push_op(IrOp::WriteGuestGpr { reg: GuestReg(2), src: sum });
        fo.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        fo.push_op(IrOp::Return { target: lr });
        fo.end_block(ob0);
        let mut sco = FnScratch::new();
        let _ = analyze_and_allocate_vregs(&fo, opts_fm, false, false, &mut sco);
        assert_ne!(sco.vloc[t.index()], VLoc::GuestGpr(2));
    }

    #[test]
    fn temp_gpr_27_page_group_store_src_eq_base_and_cold_w64() {
        let opts_pt = CompileOptions {
            target: HostArch::AArch64,
            memory_mode: MemoryMode::PageTable,
            ..CompileOptions::default()
        };

        // 1) `min_disp = -16` overwrites w27 with `d - 16` at page_group entry, so a Store with
        //    `src == d` inside the group must NOT allocate `d` to `TempGpr(27)`.
        let mut f = IrFunction::new();
        f.entry_guest_pc = 0x0010_0000;
        let b0 = f.begin_block(0x0010_0000, false);
        let r0 = f.alloc_vreg();
        let r1 = f.alloc_vreg();
        let r4 = f.alloc_vreg();
        let d = f.alloc_vreg();
        let lr = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        f.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
        f.push_op(IrOp::ReadGuestGpr { dst: r4, reg: GuestReg(4) });
        f.push_op(IrOp::AluImm {
            dst: d,
            op: AluOp::Add,
            lhs: r0,
            imm: 16,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: r1 });
        f.push_op(IrOp::Store {
            base: d,
            disp: -16,
            src: d,
            width: IrWidth::W32,
            big_endian: false,
            page_group: 0,
        });
        f.push_op(IrOp::Store {
            base: d,
            disp: -12,
            src: r4,
            width: IrWidth::W32,
            big_endian: false,
            page_group: 0,
        });
        f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f.push_op(IrOp::Return { target: lr });
        f.end_block(b0);
        f.page_groups.push(PageGroupInfo {
            base: d,
            min_disp: -16,
            span: 8,
            is_write: true,
            count: 2,
        });
        let mut sc = FnScratch::new();
        let _ = analyze_and_allocate_vregs(&f, opts_pt, false, false, &mut sc);
        assert_ne!(
            sc.vloc[d.index()],
            VLoc::TempGpr(27),
            "Store with src == info.base in min_disp != 0 page_group must not use TempGpr(27)"
        );

        // 2) `emit_cold_write` for `W64` inside a `min_disp = 0` page_group must read `TempGpr(27)`
        //    into `w25` BEFORE overwriting `w27` with the element address `w16`.
        let mut f64w = IrFunction::new();
        f64w.entry_guest_pc = 0x0010_0000;
        let wb0 = f64w.begin_block(0x0010_0000, false);
        let r0 = f64w.alloc_vreg();
        let r1 = f64w.alloc_vreg();
        let r4 = f64w.alloc_vreg();
        let d = f64w.alloc_vreg();
        let lr = f64w.alloc_vreg();
        f64w.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        f64w.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
        f64w.push_op(IrOp::ReadGuestGpr { dst: r4, reg: GuestReg(4) });
        f64w.push_op(IrOp::AluImm {
            dst: d,
            op: AluOp::Add,
            lhs: r0,
            imm: 16,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f64w.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: r1 });
        f64w.push_op(IrOp::Store {
            base: d,
            disp: 0,
            src: r4,
            width: IrWidth::W32,
            big_endian: false,
            page_group: 0,
        });
        f64w.push_op(IrOp::Store {
            base: d,
            disp: 8,
            src: d,
            width: IrWidth::W64,
            big_endian: false,
            page_group: 0,
        });
        f64w.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f64w.push_op(IrOp::Return { target: lr });
        f64w.end_block(wb0);
        f64w.page_groups.push(PageGroupInfo {
            base: d,
            min_disp: 0,
            span: 16,
            is_write: true,
            count: 2,
        });
        let empty = AddrBitSet::empty();
        let mut scw = FnScratch::new();
        emit_ir_function(&f64w, opts_pt, &empty, &empty, &empty, false, false, None, ContextOffsets::ARM32, &mut scw);
        assert_eq!(
            scw.vloc[d.index()],
            VLoc::TempGpr(27),
            "expected d to allocate to TempGpr(27) in min_disp=0 page_group"
        );
        let words = &scw.buf.words[scw.body_entry_word as usize..];
        let read_pos = words
            .iter()
            .position(|&w| w == a64::mov32(25, 27))
            .expect("expected mov w25, w27 in cold W64 replay");
        let clob_pos = words
            .iter()
            .position(|&w| w == a64::mov32(27, 16))
            .expect("expected mov w27, w16 in cold W64 replay");
        assert!(
            read_pos < clob_pos,
            "emit_cold_write(W64) clobbered w27 before reading TempGpr(27)"
        );
    }

    #[test]
    fn live_flags_after_skips_dead_merge_but_preserves_live_carry() {
        let is_mrs_nzcv = |w: u32| (w & 0xFFFF_FFE0) == 0xD53B_4200;
        let is_msr_nzcv = |w: u32| (w & 0xFFFF_FFE0) == 0xD51B_4200;
        let opts_no_verify = CompileOptions {
            target: HostArch::AArch64,
            verify_return_pc: false,
            ..CompileOptions::default()
        };

        // Case 1: Sub { set_flags: Z } -> BranchCond(Ne) -> Return (verify_return_pc = false):
        // omitted flags (N, C, V) are dead, so NO mrs/msr nzcv should be emitted.
        let mut f_dead = IrFunction::new();
        f_dead.entry_guest_pc = 0x0010_0000;
        let b0 = f_dead.begin_block(0x0010_0000, false);
        let r0 = f_dead.alloc_vreg();
        let d = f_dead.alloc_vreg();
        f_dead.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        f_dead.push_op(IrOp::AluImm {
            dst: d,
            op: AluOp::Sub,
            lhs: r0,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::Z,
        });
        f_dead.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: d });
        f_dead.push_op(IrOp::BranchCond { cond: IrCond::Ne, target_block: b0, fallthrough_block: 1 });
        f_dead.end_block(b0);
        let b1 = f_dead.begin_block(0x0010_0008, false);
        let lr = f_dead.alloc_vreg();
        f_dead.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        f_dead.push_op(IrOp::Return { target: lr });
        f_dead.end_block(b1);

        let img_dead = compile_ir_function_a64(&f_dead, opts_no_verify, RegCacheConfig::aarch64_arm32());
        let words_dead = code_words(&img_dead);
        let body_dead = &words_dead[(img_dead.entries[0].1 / 4) as usize..];
        assert!(
            !body_dead.iter().any(|&w| is_mrs_nzcv(w) || is_msr_nzcv(w)),
            "expected no mrs/msr nzcv when omitted flags are dead"
        );

        // Case 2: Sub { set_flags: Z } -> Alu(Adc) (reads C) -> BranchCond(Ne):
        // C is live across the Sub, so mrs x16, nzcv MUST still merge and preserve C.
        let mut f_live = IrFunction::new();
        f_live.entry_guest_pc = 0x0010_0000;
        let lb0 = f_live.begin_block(0x0010_0000, false);
        let r0 = f_live.alloc_vreg();
        let r1 = f_live.alloc_vreg();
        let d = f_live.alloc_vreg();
        let sum = f_live.alloc_vreg();
        f_live.push_op(IrOp::ReadGuestGpr { dst: r0, reg: GuestReg(0) });
        f_live.push_op(IrOp::ReadGuestGpr { dst: r1, reg: GuestReg(1) });
        f_live.push_op(IrOp::AluImm {
            dst: d,
            op: AluOp::Sub,
            lhs: r0,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::Z,
        });
        f_live.push_op(IrOp::Alu {
            dst: sum,
            op: AluOp::Adc,
            lhs: d,
            rhs: r1,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f_live.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: sum });
        f_live.push_op(IrOp::BranchCond { cond: IrCond::Ne, target_block: lb0, fallthrough_block: 1 });
        f_live.end_block(lb0);
        let lb1 = f_live.begin_block(0x0010_000C, false);
        let lr1 = f_live.alloc_vreg();
        f_live.push_op(IrOp::ReadGuestGpr { dst: lr1, reg: GuestReg(14) });
        f_live.push_op(IrOp::Return { target: lr1 });
        f_live.end_block(lb1);

        let img_live = compile_ir_function_a64(&f_live, opts_no_verify, RegCacheConfig::aarch64_arm32());
        let words_live = code_words(&img_live);
        let body_live = &words_live[(img_live.entries[0].1 / 4) as usize..];
        assert!(
            body_live.contains(&a64::mrs_nzcv(16)),
            "expected mrs x16, nzcv to preserve live C across partial-flag Sub"
        );

        // Case 3: narrow W8 Test { set_flags: NZ } with live C must save hw NZCV into w23 before
        // `ands` clobbers host C/V.
        let mut f_narrow = IrFunction::new();
        f_narrow.entry_guest_pc = 0x0010_0000;
        let nb0 = f_narrow.begin_block(0x0010_0000, false);
        let nr0 = f_narrow.alloc_vreg();
        let nr1 = f_narrow.alloc_vreg();
        let nd = f_narrow.alloc_vreg();
        f_narrow.push_op(IrOp::ReadGuestGpr { dst: nr0, reg: GuestReg(0) });
        f_narrow.push_op(IrOp::ReadGuestGpr { dst: nr1, reg: GuestReg(1) });
        f_narrow.push_op(IrOp::AluImm {
            dst: nd,
            op: AluOp::Add,
            lhs: nr0,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        f_narrow.push_op(IrOp::AluImm {
            dst: VReg::NONE,
            op: AluOp::Test,
            lhs: nr1,
            imm: 0x12,
            width: IrWidth::W8,
            set_flags: FlagMask::NZ,
        });
        f_narrow.push_op(IrOp::WriteGuestGpr { reg: GuestReg(0), src: nd });
        f_narrow.push_op(IrOp::BranchCond { cond: IrCond::Cs, target_block: nb0, fallthrough_block: 1 });
        f_narrow.end_block(nb0);
        let nb1 = f_narrow.begin_block(0x0010_0010, false);
        let nlr = f_narrow.alloc_vreg();
        f_narrow.push_op(IrOp::ReadGuestGpr { dst: nlr, reg: GuestReg(14) });
        f_narrow.push_op(IrOp::Return { target: nlr });
        f_narrow.end_block(nb1);

        let img_narrow = compile_ir_function_a64(&f_narrow, opts_no_verify, RegCacheConfig::aarch64_arm32());
        let words_narrow = code_words(&img_narrow);
        let body_narrow = &words_narrow[(img_narrow.entries[0].1 / 4) as usize..];
        let adds_pos = body_narrow
            .iter()
            .position(|&w| w == a64::adds32_imm(0, 0, 1, false))
            .expect("expected adds w0, w0, #1");
        let ands_pos = body_narrow[adds_pos + 1..]
            .iter()
            .position(|&w| w == a64::ands32_reg(ZR, 1, 17, Shift::Lsl, 0))
            .map(|p| adds_pos + 1 + p)
            .expect("expected narrow Test ands wzr, w1, w17");
        assert!(
            body_narrow[adds_pos + 1..ands_pos].contains(&a64::mrs_nzcv(23)),
            "narrow Test with live C must save hw NZCV to x23 before ands"
        );
    }
}
