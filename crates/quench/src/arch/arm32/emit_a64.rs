//! Direct ARMv6K + Thumb-1 + VFPv2 -> AArch64 Ahead-of-Time (AOT) compiler.
//!
//! Register allocation inside AOT execution:
//! - `w0..w14`:  Guest `r[0]..r[14]` (`w13` = `sp`, `w14` = `lr`)
//! - `w15`:      Guest `r[15]` (`pc` / branch target)
//! - `x16, x17`: Scratch GPRs (caller-saved)
//! - `x18`:      Reserved by Horizon OS / platform ABI — NEVER touched
//! - `x19`:      `*mut ExecContext` (offset 0 is `Arm32Context`)
//! - `x20`:      `ctx.read_pages` (`*const *mut u8`)
//! - `x21`:      `ctx.write_pages` (`*const *mut u8`)
//! - `x22`:      `ctx.budget` (`i32` sign-extended to 64 bits)
//! - `w23`:      Scratch mirror of guest `NZCV` in bits `[31:28]` (hw `NZCV` is authoritative at block/call/exit boundaries)
//! - `w24`:      `ctx.depth` (`u32`, `<= 2048`)
//! - `x25, x26`: Scratch GPRs (`w26` carries slow-path read return / write value)
//! - `x27`:      Scratch GPR preserved across `slow_read*` / `slow_write*`
//! - `w28`:      `ctx.exit` (`0` = running, `1` = SVC, `2` = BUDGET, `3` = UNWIND)
//! - `x29, x30`: Host frame pointer & link register
//! - `s0..s31`: Guest VFP `s0..s31` (`v0.s[0]..v31.s[0]`); `s30, s31` spilled to
//!   `[x19, #SCRATCH_FP]` when `d30/d31` (`f64`) or `v30/v31` (ASIMD) are needed.

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use crate::arch::arm32::abi::{offsets, EXIT_BUDGET, EXIT_SVC, EXIT_UNWIND};
use crate::arch::arm32::discover::{
    self, analyze, build_origins, decode_arm, decode_thumb, key, recompiles, Function, Mode,
    Program, Segment,
};
use crate::arch::GuestArch;
use crate::backend::a64::{self, cond, CodeBuf, Shift, SP, ZR};
use crate::backend::HostArch;
use crate::binary::{BinaryLayout, NO_ORIGIN};
use crate::runtime::{CompileOptions, CompiledImage, MemoryMode, MAX_OVERRIDES};

const RECOMP_DEPTH_LIMIT: u16 = 2048;
const _: () = assert!(RECOMP_DEPTH_LIMIT == (1 << 11));
const MAX_BITSET_SPAN: usize = 64 * 1024 * 1024; // 8 MiB bitset cap

pub(crate) struct AddrBitSet {
    base: u32,
    span: u32,
    bits: Vec<u64>,
    overflow: Vec<u32>,
    overflow_sorted: bool,
}

impl AddrBitSet {
    #[allow(dead_code)]
    pub(crate) fn empty() -> Self {
        Self {
            base: 0,
            span: 0,
            bits: Vec::new(),
            overflow: Vec::new(),
            overflow_sorted: true,
        }
    }

    /// Zero-allocation bitset containing exactly one address key.
    pub(crate) fn single(k: u32) -> Self {
        Self {
            base: k,
            span: 1,
            bits: Vec::new(),
            overflow: Vec::new(),
            overflow_sorted: true,
        }
    }

    pub(crate) fn new(base: u32, text_len: usize) -> Self {
        let span = text_len.saturating_add(4).min(MAX_BITSET_SPAN);
        let words = span.div_ceil(64);
        Self {
            base,
            span: span as u32,
            bits: vec![0u64; words],
            overflow: Vec::new(),
            overflow_sorted: true,
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, k: u32) {
        if self.bits.is_empty() && self.span == 1 {
            if k != self.base {
                self.overflow.push(k);
                self.overflow_sorted = false;
            }
            return;
        }
        let off = k.wrapping_sub(self.base);
        if off < self.span {
            let idx = off as usize;
            self.bits[idx >> 6] |= 1u64 << (idx & 63);
        } else {
            self.overflow.push(k);
            self.overflow_sorted = false;
        }
    }

    pub(crate) fn finalize(&mut self) {
        if !self.overflow.is_empty() && !self.overflow_sorted {
            self.overflow.sort_unstable();
            self.overflow.dedup();
            self.overflow_sorted = true;
        }
    }

    #[inline]
    pub(crate) fn contains(&self, k: u32) -> bool {
        if self.bits.is_empty() && self.span == 1 {
            if k == self.base {
                return true;
            }
            return if self.overflow.is_empty() {
                false
            } else if self.overflow_sorted {
                self.overflow.binary_search(&k).is_ok()
            } else {
                self.overflow.contains(&k)
            };
        }
        let off = k.wrapping_sub(self.base);
        if off < self.span {
            let idx = off as usize;
            (self.bits[idx >> 6] & (1u64 << (idx & 63))) != 0
        } else if !self.overflow.is_empty() {
            if self.overflow_sorted {
                self.overflow.binary_search(&k).is_ok()
            } else {
                self.overflow.contains(&k)
            }
        } else {
            false
        }
    }
}

pub(crate) struct FxU32Map<V: Copy + Default> {
    keys: Vec<u32>,
    vals: Vec<V>,
    used: Vec<bool>,
    len: usize,
    shift: u32,
}

impl<V: Copy + Default> FxU32Map<V> {
    pub(crate) fn new() -> Self {
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
            used: Vec::new(),
            len: 0,
            shift: 0,
        }
    }

    pub(crate) fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            return Self::new();
        }
        let buckets = (cap.saturating_mul(4) / 3 + 1).max(8).next_power_of_two();
        Self {
            keys: vec![0; buckets],
            vals: vec![V::default(); buckets],
            used: vec![false; buckets],
            len: 0,
            shift: 32 - buckets.trailing_zeros(),
        }
    }

    #[inline(always)]
    fn slot_for(&self, key: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B1) >> self.shift) as usize
    }

    fn grow(&mut self) {
        let new_buckets = if self.keys.is_empty() { 8 } else { self.keys.len() * 2 };
        let new_shift = 32 - new_buckets.trailing_zeros();
        let mask = new_buckets - 1;
        let mut new_keys = vec![0u32; new_buckets];
        let mut new_vals = vec![V::default(); new_buckets];
        let mut new_used = vec![false; new_buckets];
        for ((&used, &k), &v) in self.used.iter().zip(&self.keys).zip(&self.vals) {
            if used {
                let mut idx = (k.wrapping_mul(0x9E37_79B1) >> new_shift) as usize;
                while new_used[idx] {
                    idx = (idx + 1) & mask;
                }
                new_used[idx] = true;
                new_keys[idx] = k;
                new_vals[idx] = v;
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.used = new_used;
        self.shift = new_shift;
    }

    #[inline]
    pub(crate) fn get(&self, key: u32) -> Option<V> {
        if self.keys.is_empty() {
            return None;
        }
        let mask = self.keys.len() - 1;
        let mut idx = self.slot_for(key);
        while self.used[idx] {
            if self.keys[idx] == key {
                return Some(self.vals[idx]);
            }
            idx = (idx + 1) & mask;
        }
        None
    }

    #[inline]
    pub(crate) fn contains_key(&self, key: u32) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: u32, val: V) -> Option<V> {
        if self.keys.is_empty() || (self.len + 1) * 4 >= self.keys.len() * 3 {
            self.grow();
        }
        let mask = self.keys.len() - 1;
        let mut idx = self.slot_for(key);
        while self.used[idx] {
            if self.keys[idx] == key {
                let old = self.vals[idx];
                self.vals[idx] = val;
                return Some(old);
            }
            idx = (idx + 1) & mask;
        }
        self.used[idx] = true;
        self.keys[idx] = key;
        self.vals[idx] = val;
        self.len += 1;
        None
    }

    #[inline]
    pub(crate) fn insert_if_absent(&mut self, key: u32, val: V) {
        if self.keys.is_empty() || (self.len + 1) * 4 >= self.keys.len() * 3 {
            self.grow();
        }
        let mask = self.keys.len() - 1;
        let mut idx = self.slot_for(key);
        while self.used[idx] {
            if self.keys[idx] == key {
                return;
            }
            idx = (idx + 1) & mask;
        }
        self.used[idx] = true;
        self.keys[idx] = key;
        self.vals[idx] = val;
        self.len += 1;
    }
}

struct DedupFunc {
    entry: u32,
    mode: Mode,
    instructions: Vec<u32>,
    labels: Vec<u32>,
}

pub(crate) struct RawEntry {
    pub key: u32,
    pub byte_off: u32,
    pub owner: u32,
    pub prio: u8,
}

/// Compiles a guest binary image described by `layout` and `raw` into a position-independent AArch64 [`CompiledImage`].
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

    // H1: Normalize & deduplicate override_addrs against discovered function modes (preserving
    // order, capped at MAX_OVERRIDES).
    let mut override_keys: Vec<u32> = Vec::with_capacity(override_addrs.len().min(MAX_OVERRIDES));
    let mut override_map: FxU32Map<usize> = FxU32Map::with_capacity(override_addrs.len().min(MAX_OVERRIDES));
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

    // Consume `analysis.functions` by value (sorted by `entry` from `BTreeMap`).
    let raw_functions: Vec<(u32, Function)> = analysis
        .functions
        .into_iter()
        .filter(|&(entry, ref f)| recompiles(entry, f))
        .collect();

    // Global 1.0x instruction deduplication:
    // Because every compiled function shares the exact same 16-byte `[x29, x30]` host stack frame
    // and pinned hardware register map, shared tails / mid-function entries never need to be
    // duplicated across functions — non-owners jump directly (`b label_body`) into the single owner!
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
    // Overridden functions claim all of their instructions first so `raw(ctx)` inside an override
    // always owns and executes its complete original body.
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
    // Any fallthrough across an ownership boundary becomes an explicit label in the target owner:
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
            let next = addr.wrapping_add(sz);
            let n_key = key(next, f.mode);
            if let (Some(o1), Some(o2)) = (owner_of.get(a_key), owner_of.get(n_key)) {
                if o1 != o2 {
                    global_labels.insert(n_key);
                }
            }
        }
    }
    global_labels.finalize();

    let mut dedup_funcs: Vec<DedupFunc> = Vec::with_capacity(raw_functions.len());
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
        let labels: Vec<u32> = instructions
            .iter()
            .copied()
            .filter(|&a| global_labels.contains(key(a, f.mode)))
            .collect();
        // M4: Only function entries enter `known_targets` so cross-function direct calls/tail jumps
        // can never bypass the target function's `stale_check`.
        if labels.binary_search(&entry).is_ok() {
            known_targets.insert(f_key);
        }
        dedup_funcs.push(DedupFunc { entry, mode: f.mode, instructions, labels });
    }
    drop(owner_of);
    drop(global_labels);
    known_targets.finalize();

    // A6: Identify pure leaf functions (no calls, no tail exits, no SVC/interpret, no overrides)
    // and pure-return targets (strict subset that never clobbers lr and only exits via BX lr / MOV pc, lr).
    let mut leaf_targets = AddrBitSet::new(program.text.base, program.text.bytes.len());
    let mut pure_return_targets = AddrBitSet::new(program.text.base, program.text.bytes.len());
    for func in &dedup_funcs {
        let f_key = key(func.entry, func.mode);
        if known_targets.contains(f_key)
            && !override_map.contains_key(f_key)
            && is_pure_leaf_function(&program.text, func)
        {
            leaf_targets.insert(f_key);
            if is_pure_return_target(&program.text, func) {
                pure_return_targets.insert(f_key);
            }
        }
    }
    leaf_targets.finalize();
    pure_return_targets.finalize();

    let total_funcs = dedup_funcs.len().max(1);
    let done_funcs = AtomicUsize::new(0);

    // Compile functions in parallel chunks using a temporary scoped pool (explicit 2 MiB stacks
    // and 3 cores on Horizon Switch, freeing all worker stacks as soon as bootstrap finishes).
    const CHUNK: usize = 256;
    let compile_slice = |scratch: &mut ChunkScratch, (chunk_idx, slice): (usize, &[DedupFunc])| -> ChunkOut {
        let mut out = ChunkOut::with_capacity(slice.len());
        let base_idx = chunk_idx * CHUNK;
        for (i, func) in slice.iter().enumerate() {
            compile_one_function(
                &program.text,
                &known_targets,
                &leaf_targets,
                &pure_return_targets,
                func,
                options.emit_stale_checks.then_some(base_idx + i),
                options,
                scratch,
                &mut out,
            );
        }
        let prev = done_funcs.fetch_add(slice.len(), Ordering::Relaxed) + slice.len();
        let pct = 10 + (prev * 82) / total_funcs;
        progress(pct.min(92), 100);
        out
    };
    let compiled_chunks: Vec<ChunkOut> = if cfg!(not(target_os = "horizon"))
        && options.threads.is_none()
        && dedup_funcs.len() < CHUNK * 2
    {
        let mut scratch = ChunkScratch::default();
        dedup_funcs
            .chunks(CHUNK)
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
            let mut scratch = ChunkScratch::default();
            dedup_funcs
                .chunks(CHUNK)
                .enumerate()
                .map(|item| compile_slice(&mut scratch, item))
                .collect()
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .stack_size(2 * 1024 * 1024)
                .thread_name(|i| format!("aot-{i}"))
                .build();
            match pool {
                Ok(pool) => pool.install(|| {
                    dedup_funcs
                        .par_chunks(CHUNK)
                        .enumerate()
                        .map_init(ChunkScratch::default, compile_slice)
                        .collect()
                }),
                Err(_) => {
                    let mut scratch = ChunkScratch::default();
                    dedup_funcs
                        .chunks(CHUNK)
                        .enumerate()
                        .map(|item| compile_slice(&mut scratch, item))
                        .collect()
                }
            }
        }
    };

    #[cfg(debug_assertions)]
    for chunk in &compiled_chunks {
        for meta in &chunk.funcs {
            let f_key = key(meta.entry, meta.mode);
            if leaf_targets.contains(f_key) {
                let rs = meta.reloc_start as usize;
                let re = rs + meta.reloc_len as usize;
                for rel in &chunk.relocs[rs..re] {
                    assert!(
                        !matches!(
                            rel.kind,
                            RelocKind::DirectCall(_)
                                | RelocKind::DirectTailJump(_)
                                | RelocKind::StubBl(StubId::IndirectCall | StubId::Interpret)
                                | RelocKind::StubB(StubId::IndirectJump)
                        ),
                        "leaf_targets false positive for 0x{f_key:08X}: {:?}",
                        rel.kind
                    );
                }
            }
        }
    }

    // Emit shared runtime stubs at word 0 of the final code buffer.
    let total_chunk_words: usize = compiled_chunks.iter().map(|c| c.words.len() + c.funcs.len() * 16).sum();
    let total_func_count: usize = compiled_chunks.iter().map(|c| c.funcs.len()).sum();
    let total_label_count: usize = compiled_chunks.iter().map(|c| c.label_words.len()).sum();
    let mut final_buf = CodeBuf::with_capacity(4096 + total_chunk_words);
    let stubs = emit_runtime_stubs(&mut final_buf);

    // Place every function in `final_buf`, recording:
    // - `prologue_words`: key(entry, mode) -> prologue word index (for DirectCall)
    // - `body_words`:     key(entry, mode) -> entry body word index (for DirectTailJump)
    // - `raw_entries`:    (key(label, mode), body_byte_offset, owner_func_idx, prio)
    let mut prologue_words: FxU32Map<usize> = FxU32Map::with_capacity(total_func_count);
    let mut body_words: FxU32Map<usize> = FxU32Map::with_capacity(total_func_count);
    let mut raw_entries: Vec<RawEntry> = Vec::with_capacity(total_label_count + override_keys.len());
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

            // Register all resumable internal labels (preferring the function whose own entry == label).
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
                raw_entries.push(RawEntry { key: l_key, byte_off, owner: func_idx, prio });
            }

            // Only register `base_word` as `f_key`'s prologue when `meta` actually owns `meta.entry`!
            if let Some(entry_local) = entry_local_word {
                let raw_prologue = base_word;
                let raw_body = base_word + entry_local;
                if let Some(ovr_idx) = override_map.get(f_key) {
                    let (ovr_prologue, ovr_body, ovr_relocs) =
                        emit_override_wrapper(&mut final_buf, ovr_idx, (raw_body * 4) as u32, f_key);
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

    // Sort and deterministically deduplicate `raw_entries` (highest prio wins; ties keep smallest owner).
    raw_entries.sort_unstable_by_key(|e| (e.key, std::cmp::Reverse(e.prio), e.owner));
    raw_entries.dedup_by_key(|e| e.key);

    let lookup_entry = |k: u32| -> Option<u32> {
        raw_entries
            .binary_search_by_key(&k, |e| e.key)
            .ok()
            .map(|i| raw_entries[i].byte_off)
    };

    // Resolve calls targeting functions that were absorbed into a larger container via 3-word veneers.
    let mut call_veneers: FxU32Map<usize> = FxU32Map::new();
    for chunk in &compiled_chunks {
        for rel in &chunk.relocs {
            if let RelocKind::DirectCall(target_key) = rel.kind {
                if !prologue_words.contains_key(target_key) && !call_veneers.contains_key(target_key) {
                    if let Some(body_bytes) = lookup_entry(target_key) {
                        let target_body_word = (body_bytes / 4) as usize;
                        let veneer_word = emit_call_veneer(&mut final_buf, target_body_word);
                        call_veneers.insert(target_key, veneer_word);
                    }
                }
            }
        }
    }

    // Link all override wrapper relocations!
    for rel in override_relocs {
        let at_word = rel.local_word as usize;
        let (target_word, is_call) = match rel.kind {
            RelocKind::StubBl(s) => (stubs.word_of(s), true),
            RelocKind::StubB(s) => (stubs.word_of(s), false),
            _ => unreachable!("override wrapper only emits stub relocs"),
        };
        patch_a64_branch(&mut final_buf, at_word, target_word, is_call);
    }

    // Link all cross-function and runtime-stub `B` / `BL` relocations!
    for (chunk_base, chunk) in chunk_bases.into_iter().zip(compiled_chunks) {
        for meta in chunk.funcs {
            let base_word = chunk_base + meta.word_start as usize;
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

    CompiledImage {
        guest_arch: GuestArch::Arm32,
        host_arch: HostArch::AArch64,
        program_id,
        text_hash,
        flags: options.cache_flags(),
        fastmem_mask: match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable => None,
        },
        enter_offset: (stubs.enter * 4) as u32,
        code: final_buf.into_bytes(),
        entries,
        origins,
        override_keys,
    }
}

// ---------------------------------------------------------------------------
// Shared Runtime Stubs Emitter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub(crate) enum StubId {
    SyncOut,
    SyncIn,
    SlowRead8,
    SlowRead16,
    SlowRead32,
    SlowWrite8,
    SlowWrite16,
    SlowWrite32,
    IndirectCall,
    IndirectJump,
    Interpret,
    MediaParallel,
    VfpVector,
    ShiftLslC,
    ShiftLsrC,
    ShiftAsrC,
    ShiftRorC,
}

pub(crate) struct RuntimeStubs {
    pub(crate) enter: usize,
    pub(crate) sync_out: usize,
    pub(crate) sync_in: usize,
    pub(crate) slow_read8: usize,
    pub(crate) slow_read16: usize,
    pub(crate) slow_read32: usize,
    pub(crate) slow_write8: usize,
    pub(crate) slow_write16: usize,
    pub(crate) slow_write32: usize,
    pub(crate) indirect_call: usize,
    pub(crate) indirect_jump: usize,
    pub(crate) interpret: usize,
    pub(crate) media_parallel: usize,
    pub(crate) vfp_vector: usize,
    pub(crate) shift_lsl_c: usize,
    pub(crate) shift_lsr_c: usize,
    pub(crate) shift_asr_c: usize,
    pub(crate) shift_ror_c: usize,
}

impl RuntimeStubs {
    pub(crate) fn word_of(&self, id: StubId) -> usize {
        match id {
            StubId::SyncOut => self.sync_out,
            StubId::SyncIn => self.sync_in,
            StubId::SlowRead8 => self.slow_read8,
            StubId::SlowRead16 => self.slow_read16,
            StubId::SlowRead32 => self.slow_read32,
            StubId::SlowWrite8 => self.slow_write8,
            StubId::SlowWrite16 => self.slow_write16,
            StubId::SlowWrite32 => self.slow_write32,
            StubId::IndirectCall => self.indirect_call,
            StubId::IndirectJump => self.indirect_jump,
            StubId::Interpret => self.interpret,
            StubId::MediaParallel => self.media_parallel,
            StubId::VfpVector => self.vfp_vector,
            StubId::ShiftLslC => self.shift_lsl_c,
            StubId::ShiftLsrC => self.shift_lsr_c,
            StubId::ShiftAsrC => self.shift_asr_c,
            StubId::ShiftRorC => self.shift_ror_c,
        }
    }
}

#[allow(dead_code)]
pub(crate) struct A64StubHeader {
    pub bytes: Vec<u8>,
    pub enter_offset: u32,
    pub stubs: RuntimeStubs,
}

#[allow(dead_code)]
pub(crate) fn emit_stub_header() -> A64StubHeader {
    let mut buf = CodeBuf::with_capacity(1024);
    let stubs = emit_runtime_stubs(&mut buf);
    A64StubHeader {
        enter_offset: (stubs.enter * 4) as u32,
        bytes: buf.into_bytes(),
        stubs,
    }
}

pub(crate) fn emit_call_veneer(buf: &mut CodeBuf, target_body_word: usize) -> usize {
    let veneer_word = buf.pos();
    buf.emit(a64::stp64_pre(29, 30, SP, -16));
    buf.emit(a64::mov_sp(29, SP));
    let b_pos = buf.pos();
    let delta = target_body_word as i32 - b_pos as i32;
    buf.emit(a64::b_rel(delta));
    veneer_word
}

pub(crate) fn patch_a64_branch(
    buf: &mut CodeBuf,
    at_word: usize,
    target_word: usize,
    is_call: bool,
) {
    let delta = target_word as i32 - at_word as i32;
    assert!(
        (-0x0200_0000..0x0200_0000).contains(&delta),
        "AOT branch displacement {delta} words exceeds ±128 MiB"
    );
    let insn = if is_call { a64::bl_rel(delta) } else { a64::b_rel(delta) };
    buf.patch(at_word, insn);
}

pub(crate) fn entries_and_origins(
    text: &Segment,
    raw_entries: Vec<RawEntry>,
    functions_spans: &[(u32, Vec<(u32, u32)>)],
) -> (Vec<(u32, u32)>, crate::binary::OriginData) {
    let mut entries = Vec::with_capacity(raw_entries.len());
    let mut entry_owners = Vec::with_capacity(raw_entries.len());
    for e in raw_entries {
        entries.push((e.key, e.byte_off));
        entry_owners.push(e.owner);
    }
    let origins = build_origins(text, functions_spans, &entry_owners);
    (entries, origins)
}

pub(crate) fn emit_runtime_stubs(buf: &mut CodeBuf) -> RuntimeStubs {
    // 1. sync_out (uses ONLY x16, x17 so x25, x26, x27 are preserved!)
    let sync_out = buf.pos();
    for i in 0..8u8 {
        buf.emit(a64::stp32_off(i * 2, i * 2 + 1, 19, (i as i16) * 8));
    }
    buf.emit(a64::mrs_nzcv(23));
    buf.emit(a64::ubfx32(16, 23, 31, 1));
    buf.emit(a64::strb_uoff(16, 19, offsets::CTX_N));
    buf.emit(a64::ubfx32(16, 23, 30, 1));
    buf.emit(a64::strb_uoff(16, 19, offsets::CTX_Z));
    buf.emit(a64::ubfx32(16, 23, 29, 1));
    buf.emit(a64::strb_uoff(16, 19, offsets::CTX_C));
    buf.emit(a64::ubfx32(16, 23, 28, 1));
    buf.emit(a64::strb_uoff(16, 19, offsets::CTX_V));
    buf.emit(a64::str32_uoff(22, 19, offsets::CTX_BUDGET));
    buf.emit(a64::str32_uoff(28, 19, offsets::CTX_EXIT));
    buf.emit(a64::str32_uoff(24, 19, offsets::CTX_DEPTH));
    buf.emit(a64::ldr64_uoff(17, 19, offsets::CTX_VFP));
    for i in 0..16u8 {
        buf.emit(a64::stp_s_off(i * 2, i * 2 + 1, 17, (i as i16) * 8));
    }
    // Restore caller host FPCR before calling any Rust helper or returning from `enter`.
    buf.emit(a64::ldr64_uoff(16, 19, offsets::HOST_FPCR));
    buf.emit(a64::msr_fpcr(16));
    buf.emit(a64::ret());

    // 2. sync_in (uses ONLY x16, x17 so x25, x26, x27 are preserved, and sets hardware NZCV = w23!)
    let sync_in = buf.pos();
    for i in 0..8u8 {
        buf.emit(a64::ldp32_off(i * 2, i * 2 + 1, 19, (i as i16) * 8));
    }
    buf.emit(a64::ldrb_uoff(23, 19, offsets::CTX_N));
    buf.emit(a64::lsl32_imm(23, 23, 31));
    buf.emit(a64::ldrb_uoff(16, 19, offsets::CTX_Z));
    buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 30));
    buf.emit(a64::ldrb_uoff(16, 19, offsets::CTX_C));
    buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 29));
    buf.emit(a64::ldrb_uoff(16, 19, offsets::CTX_V));
    buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 28));
    buf.emit(a64::ldrsw_uoff(22, 19, offsets::CTX_BUDGET));
    buf.emit(a64::ldr32_uoff(28, 19, offsets::CTX_EXIT));
    buf.emit(a64::ldr32_uoff(24, 19, offsets::CTX_DEPTH));
    buf.emit(a64::ldr64_uoff(20, 19, offsets::CTX_READ_PAGES));
    buf.emit(a64::ldr64_uoff(21, 19, offsets::CTX_WRITE_PAGES));
    buf.emit(a64::ldr64_uoff(17, 19, offsets::CTX_VFP));
    for i in 0..16u8 {
        buf.emit(a64::ldp_s_off(i * 2, i * 2 + 1, 17, (i as i16) * 8));
    }
    // Sync hardware FPCR[25:22] (DN, FZ, RMode) from `*ctx.fpscr` using only x16/x17.
    buf.emit(a64::mrs_fpcr(17));
    buf.mov_imm32(16, 0x03C0_0000);
    buf.emit(a64::bic64_reg(17, 17, 16, Shift::Lsl, 0));
    buf.emit(a64::ldr64_uoff(16, 19, offsets::CTX_FPSCR));
    buf.emit(a64::ldr32_uoff(16, 16, 0));
    buf.emit(a64::and32_imm(16, 16, 0x03C0_0000).unwrap());
    buf.emit(a64::orr64_reg(17, 17, 16, Shift::Lsl, 0));
    buf.emit(a64::msr_fpcr(17));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());

    // Helper for `bl target_word` within stubs:
    let bl_to = |buf: &mut CodeBuf, target: usize| {
        let p = buf.pos();
        buf.emit(a64::bl_rel(target as i32 - p as i32));
    };

    // invoke_x27 helper (`stp x29, x30, [sp, #-16]!; mov x29, sp; br x27`)
    let invoke_x27 = buf.pos();
    buf.emit(a64::stp64_pre(29, 30, SP, -16));
    buf.emit(a64::mov_sp(29, SP));
    buf.emit(a64::br(27));

    // 3. enter(ec: *mut ExecContext, target_body_rx: *const u8)
    let enter = buf.pos();
    buf.emit(a64::stp64_pre(29, 30, SP, -176));
    buf.emit(a64::mov_sp(29, SP));
    buf.emit(a64::stp64_off(19, 20, SP, 16));
    buf.emit(a64::stp64_off(21, 22, SP, 32));
    buf.emit(a64::stp64_off(23, 24, SP, 48));
    buf.emit(a64::stp64_off(25, 26, SP, 64));
    buf.emit(a64::stp64_off(27, 28, SP, 80));
    buf.emit(a64::stp_d_off(8, 9, SP, 96));
    buf.emit(a64::stp_d_off(10, 11, SP, 112));
    buf.emit(a64::stp_d_off(12, 13, SP, 128));
    buf.emit(a64::stp_d_off(14, 15, SP, 144));
    buf.emit(a64::mov64(19, 0));
    buf.emit(a64::mov64(27, 1));
    // L1: Preserve outer `[x19, #HOST_FPCR]` across nested `enter` calls.
    buf.emit(a64::ldr64_uoff(16, 19, offsets::HOST_FPCR));
    buf.emit(a64::str64_uoff(16, SP, 160));
    buf.emit(a64::mrs_fpcr(16));
    buf.emit(a64::str64_uoff(16, 19, offsets::HOST_FPCR));
    bl_to(buf, sync_in);
    bl_to(buf, invoke_x27);
    bl_to(buf, sync_out);
    buf.emit(a64::ldr64_uoff(16, SP, 160));
    buf.emit(a64::str64_uoff(16, 19, offsets::HOST_FPCR));
    buf.emit(a64::ldp_d_off(14, 15, SP, 144));
    buf.emit(a64::ldp_d_off(12, 13, SP, 128));
    buf.emit(a64::ldp_d_off(10, 11, SP, 112));
    buf.emit(a64::ldp_d_off(8, 9, SP, 96));
    buf.emit(a64::ldp64_off(27, 28, SP, 80));
    buf.emit(a64::ldp64_off(25, 26, SP, 64));
    buf.emit(a64::ldp64_off(23, 24, SP, 48));
    buf.emit(a64::ldp64_off(21, 22, SP, 32));
    buf.emit(a64::ldp64_off(19, 20, SP, 16));
    buf.emit(a64::ldp64_post(29, 30, SP, 176));
    buf.emit(a64::ret());

    // 4. Slow memory read stubs (input: w16 = addr; output: w26 = val; preserves x27 & NZCV)
    let emit_slow_read = |buf: &mut CodeBuf, fn_off: u16| -> usize {
        let start = buf.pos();
        buf.emit(a64::stp64_pre(29, 30, SP, -32));
        buf.emit(a64::mov_sp(29, SP));
        buf.emit(a64::str32_uoff(16, SP, 16));
        bl_to(buf, sync_out);
        buf.emit(a64::mov64(0, 19));
        buf.emit(a64::ldr32_uoff(1, SP, 16));
        buf.emit(a64::ldr64_uoff(16, 19, fn_off));
        buf.emit(a64::blr(16));
        buf.emit(a64::str32_uoff(0, SP, 16));
        bl_to(buf, sync_in);
        buf.emit(a64::ldr32_uoff(26, SP, 16));
        buf.emit(a64::ldp64_post(29, 30, SP, 32));
        buf.emit(a64::ret());
        start
    };
    let slow_read8 = emit_slow_read(buf, offsets::FN_SLOW_READ8);
    let slow_read16 = emit_slow_read(buf, offsets::FN_SLOW_READ16);
    let slow_read32 = emit_slow_read(buf, offsets::FN_SLOW_READ32);

    // 5. Slow memory write stubs (input: w16 = addr, w26 = val; preserves x27 & NZCV)
    let emit_slow_write = |buf: &mut CodeBuf, fn_off: u16| -> usize {
        let start = buf.pos();
        buf.emit(a64::stp64_pre(29, 30, SP, -32));
        buf.emit(a64::mov_sp(29, SP));
        buf.emit(a64::stp32_off(16, 26, SP, 16));
        bl_to(buf, sync_out);
        buf.emit(a64::mov64(0, 19));
        buf.emit(a64::ldp32_off(1, 2, SP, 16));
        buf.emit(a64::ldr64_uoff(16, 19, fn_off));
        buf.emit(a64::blr(16));
        bl_to(buf, sync_in);
        buf.emit(a64::ldp64_post(29, 30, SP, 32));
        buf.emit(a64::ret());
        start
    };
    let slow_write8 = emit_slow_write(buf, offsets::FN_SLOW_WRITE8);
    let slow_write16 = emit_slow_write(buf, offsets::FN_SLOW_WRITE16);
    let slow_write32 = emit_slow_write(buf, offsets::FN_SLOW_WRITE32);

    // 6. Indirect call & indirect jump (uses 8192-slot direct-mapped icache!)
    let indirect_call = buf.pos();
    buf.emit(a64::stp64_pre(29, 30, SP, -16));
    buf.emit(a64::mov_sp(29, SP));
    let indirect_jump = buf.pos();
    buf.emit(a64::ldrb_uoff(16, 19, offsets::CTX_THUMB));
    buf.emit(a64::orr32_reg(16, 15, 16, Shift::Lsl, 0)); // w16 = key (zero-extended in x16)
    buf.mov_imm32(17, 0x9E37_79B1);
    buf.emit(a64::mul32(17, 16, 17));
    buf.emit(a64::lsr32_imm(17, 17, 19)); // 8192 slots -> top 13 bits
    buf.emit(a64::ldr64_uoff(25, 19, offsets::ICACHE_PTR));
    buf.emit(a64::add64_reg(25, 25, 17, Shift::Lsl, 4)); // 16 bytes/slot
    buf.emit(a64::ldp64_off(26, 27, 25, 0));
    buf.emit(a64::sub64_reg(26, 26, 16, Shift::Lsl, 0));
    let j_miss = buf.emit(a64::nop()); // cbnz64(26, miss)
    let j_unw1 = buf.emit(a64::nop()); // cbz64(27, unwind)
    buf.emit(a64::br(27));

    let miss_pos = buf.pos();
    buf.patch(j_miss, a64::cbnz64(26, miss_pos as i32 - j_miss as i32));
    buf.emit(a64::stp64_pre(16, ZR, SP, -16));
    bl_to(buf, sync_out);
    buf.emit(a64::mov64(0, 19));
    buf.emit(a64::ldp64_post(1, ZR, SP, 16));
    buf.emit(a64::ldr64_uoff(16, 19, offsets::FN_LOOKUP_BODY));
    buf.emit(a64::blr(16));
    buf.emit(a64::stp64_pre(0, ZR, SP, -16));
    bl_to(buf, sync_in);
    buf.emit(a64::ldp64_post(27, ZR, SP, 16));
    let j_unw2 = buf.emit(a64::nop()); // cbz64(27, unwind)
    buf.emit(a64::br(27));

    let unwind_pos = buf.pos();
    buf.patch(j_unw1, a64::cbz64(27, unwind_pos as i32 - j_unw1 as i32));
    buf.patch(j_unw2, a64::cbz64(27, unwind_pos as i32 - j_unw2 as i32));
    buf.mov_imm32(28, EXIT_UNWIND);
    buf.emit(a64::ldp64_post(29, 30, SP, 16));
    buf.emit(a64::ret());

    // 7. Interpret stub (input: w16 = addr, w26 = op)
    let interpret = emit_slow_write(buf, offsets::FN_INTERPRET);

    // 8. Media parallel helper stub (input: w16 = packed, w17 = a, w26 = b; output: w26 = res)
    let media_parallel = buf.pos();
    buf.emit(a64::stp64_pre(29, 30, SP, -32));
    buf.emit(a64::mov_sp(29, SP));
    buf.emit(a64::stp32_off(16, 17, SP, 16));
    buf.emit(a64::str32_uoff(26, SP, 24));
    bl_to(buf, sync_out);
    buf.emit(a64::mov64(0, 19));
    buf.emit(a64::ldp32_off(1, 2, SP, 16));
    buf.emit(a64::ldr32_uoff(3, SP, 24));
    buf.emit(a64::ldr64_uoff(16, 19, offsets::FN_MEDIA_PARALLEL));
    buf.emit(a64::blr(16));
    buf.emit(a64::str32_uoff(0, SP, 16));
    bl_to(buf, sync_in);
    buf.emit(a64::ldr32_uoff(26, SP, 16));
    buf.emit(a64::ldp64_post(29, 30, SP, 32));
    buf.emit(a64::ret());

    // 9. VFP short-vector helper stub (input: w16 = packed_vfp)
    let vfp_vector = emit_slow_write(buf, offsets::FN_VFP_VECTOR);

    // 10. Pure-scratch register-shift-with-carry subroutines
    // Input: w16 = val, w17 = raw Rs, hw NZCV = guest flags. Output: w16 = shifted, w25 = carry (0/1), hw NZCV preserved.
    let shift_lsl_c = buf.pos();
    buf.emit(a64::mrs_nzcv(23));
    buf.emit(a64::ubfx32(25, 23, 29, 1));
    buf.emit(a64::uxtb32(17, 17));
    let lsl_z = buf.emit(a64::nop());
    buf.emit(a64::cmp32_imm(17, 32));
    let lsl_hi = buf.emit(a64::nop());
    let lsl_eq = buf.emit(a64::nop());
    buf.mov_imm32(26, 32);
    buf.emit(a64::sub32_reg(26, 26, 17, Shift::Lsl, 0));
    buf.emit(a64::lsrv32(25, 16, 26));
    buf.emit(a64::and32_imm(25, 25, 1).unwrap());
    buf.emit(a64::lslv32(16, 16, 17));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());
    let p_eq = buf.pos();
    buf.patch(lsl_eq, a64::b_cond(cond::EQ, p_eq as i32 - lsl_eq as i32));
    buf.emit(a64::and32_imm(25, 16, 1).unwrap());
    buf.emit(a64::mov32(16, ZR));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());
    let p_hi = buf.pos();
    buf.patch(lsl_hi, a64::b_cond(cond::HI, p_hi as i32 - lsl_hi as i32));
    buf.emit(a64::mov32(25, ZR));
    buf.emit(a64::mov32(16, ZR));
    let p_ret = buf.pos();
    buf.patch(lsl_z, a64::cbz32(17, p_ret as i32 - lsl_z as i32));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());

    let shift_lsr_c = buf.pos();
    buf.emit(a64::mrs_nzcv(23));
    buf.emit(a64::ubfx32(25, 23, 29, 1));
    buf.emit(a64::uxtb32(17, 17));
    let lsr_z = buf.emit(a64::nop());
    buf.emit(a64::cmp32_imm(17, 32));
    let lsr_hi = buf.emit(a64::nop());
    let lsr_eq = buf.emit(a64::nop());
    buf.emit(a64::sub32_imm(26, 17, 1, false));
    buf.emit(a64::lsrv32(25, 16, 26));
    buf.emit(a64::and32_imm(25, 25, 1).unwrap());
    buf.emit(a64::lsrv32(16, 16, 17));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());
    let p_eq = buf.pos();
    buf.patch(lsr_eq, a64::b_cond(cond::EQ, p_eq as i32 - lsr_eq as i32));
    buf.emit(a64::lsr32_imm(25, 16, 31));
    buf.emit(a64::mov32(16, ZR));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());
    let p_hi = buf.pos();
    buf.patch(lsr_hi, a64::b_cond(cond::HI, p_hi as i32 - lsr_hi as i32));
    buf.emit(a64::mov32(25, ZR));
    buf.emit(a64::mov32(16, ZR));
    let p_ret = buf.pos();
    buf.patch(lsr_z, a64::cbz32(17, p_ret as i32 - lsr_z as i32));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());

    let shift_asr_c = buf.pos();
    buf.emit(a64::mrs_nzcv(23));
    buf.emit(a64::ubfx32(25, 23, 29, 1));
    buf.emit(a64::uxtb32(17, 17));
    let asr_z = buf.emit(a64::nop());
    buf.emit(a64::cmp32_imm(17, 32));
    let asr_hs = buf.emit(a64::nop());
    buf.emit(a64::sub32_imm(26, 17, 1, false));
    buf.emit(a64::lsrv32(25, 16, 26));
    buf.emit(a64::and32_imm(25, 25, 1).unwrap());
    buf.emit(a64::asrv32(16, 16, 17));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());
    let p_hs = buf.pos();
    buf.patch(asr_hs, a64::b_cond(cond::HS, p_hs as i32 - asr_hs as i32));
    buf.emit(a64::lsr32_imm(25, 16, 31));
    buf.emit(a64::asr32_imm(16, 16, 31));
    let p_ret = buf.pos();
    buf.patch(asr_z, a64::cbz32(17, p_ret as i32 - asr_z as i32));
    buf.emit(a64::msr_nzcv(23));
    buf.emit(a64::ret());

    let shift_ror_c = buf.pos();
    buf.emit(a64::mrs_nzcv(23));
    buf.emit(a64::ubfx32(25, 23, 29, 1));
    buf.emit(a64::uxtb32(17, 17));
    let ror_z = buf.emit(a64::nop());
    buf.emit(a64::rorv32(16, 16, 17));
    buf.emit(a64::lsr32_imm(25, 16, 31));
    let p_ret = buf.pos();
    buf.patch(ror_z, a64::cbz32(17, p_ret as i32 - ror_z as i32));
    buf.emit(a64::ret());

    RuntimeStubs {
        enter,
        sync_out,
        sync_in,
        slow_read8,
        slow_read16,
        slow_read32,
        slow_write8,
        slow_write16,
        slow_write32,
        indirect_call,
        indirect_jump,
        interpret,
        media_parallel,
        vfp_vector,
        shift_lsl_c,
        shift_lsr_c,
        shift_asr_c,
        shift_ror_c,
    }
}

pub(crate) fn emit_override_wrapper(
    buf: &mut CodeBuf,
    ovr_idx: usize,
    raw_body_byte_offset: u32,
    f_key: u32,
) -> (usize, usize, Vec<Reloc>) {
    let mut relocs = Vec::new();
    let prologue = buf.pos();
    buf.emit(a64::stp64_pre(29, 30, SP, -16));
    buf.emit(a64::mov_sp(29, SP));
    let body = buf.pos();

    buf.emit(a64::ldr64_uoff(16, 19, offsets::OVERRIDES_BASE + (ovr_idx as u16) * 8));
    let j_null = buf.emit(a64::nop());

    let s1 = buf.emit(a64::nop());
    relocs.push(Reloc { local_word: s1 as u32, kind: RelocKind::StubBl(StubId::SyncOut) });

    // Record the callee entry (pc, thumb) so hooks always observe the real entry PC and
    // we can reliably detect whether a hook returned without calling `call_original` or
    // manually redirecting control flow.
    let entry_pc = f_key & !1;
    let entry_thumb = f_key & 1;
    buf.mov_imm32(16, entry_pc);
    buf.emit(a64::str32_uoff(16, 19, offsets::CTX_R0 + 15 * 4));
    buf.mov_imm32(16, entry_thumb);
    buf.emit(a64::strb_uoff(16, 19, offsets::CTX_THUMB));

    buf.emit(a64::mov64(0, 19));
    buf.emit(a64::ldr64_uoff(1, 19, offsets::RX_BASE));
    buf.mov_imm32(16, raw_body_byte_offset);
    buf.emit(a64::add64_uxtw(1, 1, 16, 0));
    buf.emit(a64::ldr64_uoff(16, 19, offsets::OVERRIDES_BASE + (ovr_idx as u16) * 8));
    buf.emit(a64::blr(16));

    let s2 = buf.emit(a64::nop());
    relocs.push(Reloc { local_word: s2 as u32, kind: RelocKind::StubBl(StubId::SyncIn) });

    // If override left ctx.exit == 0 and did not update (pc, thumb) from entry key,
    // advance pc/thumb from lr (w14) with interworking.
    let j_skip_exit = buf.emit(a64::nop()); // cbnz32(28, done)
    buf.mov_imm32(16, entry_pc);
    buf.emit(a64::cmp32_reg(15, 16));
    let j_skip_pc = buf.emit(a64::nop()); // b_cond(cond::NE, done)
    buf.emit(a64::ldrb_uoff(16, 19, offsets::CTX_THUMB));
    buf.emit(a64::cmp32_imm(16, entry_thumb as u16));
    let j_skip_thumb = buf.emit(a64::nop()); // b_cond(cond::NE, done)

    buf.emit(a64::and32_imm(17, 14, 1).unwrap());
    buf.emit(a64::strb_uoff(17, 19, offsets::CTX_THUMB));
    buf.emit(a64::and32_imm(15, 14, !3u32).unwrap());
    buf.emit(a64::cbz32(17, 2));
    buf.emit(a64::and32_imm(15, 14, !1u32).unwrap());
    buf.emit(a64::str32_uoff(15, 19, offsets::CTX_R0 + 15 * 4));

    let done = buf.pos();
    buf.patch(j_skip_exit, a64::cbnz32(28, done as i32 - j_skip_exit as i32));
    buf.patch(j_skip_pc, a64::b_cond(cond::NE, done as i32 - j_skip_pc as i32));
    buf.patch(j_skip_thumb, a64::b_cond(cond::NE, done as i32 - j_skip_thumb as i32));
    // Restore hardware NZCV after the cmp instructions above.
    buf.emit(a64::msr_nzcv(23));

    buf.emit(a64::ldp64_post(29, 30, SP, 16));
    buf.emit(a64::ret());

    // Null override slot fallback (e.g. modded `.code` compiled with mismatched hashes):
    let fallback = buf.pos();
    buf.patch(j_null, a64::cbz64(16, fallback as i32 - j_null as i32));
    buf.emit(a64::ldr64_uoff(16, 19, offsets::RX_BASE));
    buf.mov_imm32(17, raw_body_byte_offset);
    buf.emit(a64::add64_uxtw(16, 16, 17, 0));
    buf.emit(a64::br(16));

    (prologue, body, relocs)
}

// ---------------------------------------------------------------------------
// Per-Function Compiler
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub(crate) enum RelocKind {
    StubB(StubId),
    StubBl(StubId),
    DirectCall(u32),
    DirectTailJump(u32),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Reloc {
    pub local_word: u32,
    pub kind: RelocKind,
}

struct CompiledFuncMeta {
    entry: u32,
    mode: Mode,
    word_start: u32,
    label_start: u32,
    label_len: u32,
    reloc_start: u32,
    reloc_len: u32,
    spans: Vec<(u32, u32)>,
}

struct ChunkOut {
    words: Vec<u32>,
    label_words: Vec<(u32, u32)>,
    relocs: Vec<Reloc>,
    funcs: Vec<CompiledFuncMeta>,
}

impl ChunkOut {
    fn with_capacity(func_count: usize) -> Self {
        Self {
            words: Vec::with_capacity(func_count * 64),
            label_words: Vec::with_capacity(func_count * 4),
            relocs: Vec::with_capacity(func_count * 4),
            funcs: Vec::with_capacity(func_count),
        }
    }
}

#[derive(Default)]
struct ChunkScratch {
    buf: CodeBuf,
    relocs: Vec<Reloc>,
    local_patches: Vec<LocalPatch>,
    epilogue_patches: Vec<usize>,
    epilogue_cbnz_patches: Vec<(usize, bool)>,
    depth_overflow_patches: Vec<DepthPatch>,
    cold_mem_stubs: Vec<ColdMemStub>,
    cold_span_words: Vec<SpanWord>,
    cold_vfp_vecs: Vec<u32>,
    tbnz_stubs: Vec<ColdMemStub>,
    cbz_stubs: Vec<ColdMemStub>,
    interpreted_addrs: Vec<u32>,
    folded_spans: Vec<(u32, u32)>,
    label_map: Vec<(u32, u32)>,
    spans: Vec<(u32, u32)>,
    resumable: Vec<u32>,
}

impl ChunkScratch {
    fn clear_for_pass(&mut self) {
        self.buf.words.clear();
        self.relocs.clear();
        self.local_patches.clear();
        self.epilogue_patches.clear();
        self.epilogue_cbnz_patches.clear();
        self.depth_overflow_patches.clear();
        self.cold_mem_stubs.clear();
        self.cold_span_words.clear();
        self.cold_vfp_vecs.clear();
        self.tbnz_stubs.clear();
        self.cbz_stubs.clear();
        self.interpreted_addrs.clear();
        self.folded_spans.clear();
        self.label_map.clear();
        self.spans.clear();
    }
}

struct LocalPatch {
    at_word: usize,
    target_label: u32,
    cond: Option<u8>,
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
enum ColdMemKind {
    Read8 { dst: u8, signed: bool },
    Read16 { dst: u8, signed: bool },
    Read32Gpr { dst: u8 },
    Read32Vfp { sd: u8 },
    Write8 { val_reg: u8 },
    Write16 { val_reg: u8 },
    Write32Gpr { val_reg: u8 },
    Write32Vfp { sn: u8 },
    WordsSpan { load: bool, start: u32, len: u32 },
    VfpVector { packed: u32 },
    VfpVectorRun { start: u32, len: u32 },
    BudgetExit { guest_addr: u32, count: u32 },
}

#[derive(Clone, Copy)]
struct ColdMemStub {
    branch_patch: Option<(usize, ColdBranchKind)>,
    tbnz_patch: Option<(usize, u8, u8)>,
    resume_word: usize,
    need_msr_nzcv: bool,
    kind: ColdMemKind,
}

struct FnEmitter<'a> {
    text: &'a Segment,
    known_targets: &'a AddrBitSet,
    leaf_targets: &'a AddrBitSet,
    pure_return_targets: &'a AddrBitSet,
    labels: &'a [u32],
    mode: Mode,
    options: CompileOptions,
    used_vfp_mask: u32,
    buf: &'a mut CodeBuf,
    relocs: &'a mut Vec<Reloc>,
    local_patches: &'a mut Vec<LocalPatch>,
    epilogue_patches: &'a mut Vec<usize>,
    epilogue_cbnz_patches: &'a mut Vec<(usize, bool)>,
    epilogue_cbnz_untrampolined: usize,
    depth_overflow_patches: &'a mut Vec<DepthPatch>,
    depth_overflow_untrampolined: usize,
    oldest_far_cond: Option<usize>,
    cold_mem_stubs: &'a mut Vec<ColdMemStub>,
    cold_span_words: &'a mut Vec<SpanWord>,
    cold_vfp_vecs: &'a mut Vec<u32>,
    tbnz_stubs: &'a mut Vec<ColdMemStub>,
    cbz_stubs: &'a mut Vec<ColdMemStub>,
    oldest_cold_tbnz: Option<usize>,
    oldest_cold_cbz: Option<usize>,
    cold_mem_words_est: usize,
    stale_check: Option<(usize, usize, u32, usize)>,
    interpreted_addrs: &'a mut Vec<u32>,
    folded_spans: &'a mut Vec<(u32, u32)>,
    suppress_vfp_vector_check: bool,
    /// True iff hardware `NZCV` holds authoritative guest `APSR.NZCV`; false iff `w23` holds newer flags.
    hw_nzcv_valid: bool,
    /// Block-scoped spilled FP scratch registers `(r0, r1, toggle)` saved in `[x19, #SCRATCH_FP]`.
    vmla_scratch: Option<(u8, Option<u8>, bool)>,
    /// True while lowering the body of a conditional ARM instruction (disables `vmla_scratch`).
    in_cond_arm: bool,
}

/// Returns a bitmask of guest VFP `s0..s31` registers referenced by `insns` (plus `s30/s31` if
/// inline ASIMD media ops appear). Returns `0` for Thumb functions.
fn scan_used_vfp_mask(text: &Segment, insns: &[u32], mode: Mode) -> u32 {
    if mode == Mode::Thumb {
        return 0;
    }
    let mut mask = 0u32;
    for &addr in insns {
        let Some(op) = text.read32(addr) else { continue };
        match (op >> 25) & 7 {
            0b011 if (op & 0x10) != 0 => {
                // Inline ASIMD media parallel ops temporarily save/use s30 & s31.
                mask |= (1u32 << 30) | (1u32 << 31);
            }
            0b110 => {
                let coproc = (op >> 8) & 0xF;
                if coproc != 10 && coproc != 11 {
                    continue;
                }
                let double = coproc == 11;
                if ((op >> 21) & 0x7F) == 0b110_0010 {
                    let (vm, m_bit) = (op & 0xF, (op & (1 << 5)) != 0);
                    let (low, high) = if double {
                        let dm = FnEmitter::dreg(vm, m_bit);
                        ((dm * 2) & 31, (dm * 2 + 1) & 31)
                    } else {
                        let sm = FnEmitter::sreg(vm, m_bit);
                        (sm, (sm + 1) & 31)
                    };
                    mask |= (1u32 << low) | (1u32 << high);
                } else {
                    let pre = (op & (1 << 24)) != 0;
                    let writeback = (op & (1 << 21)) != 0;
                    let imm8 = op & 0xFF;
                    let count = if pre && !writeback {
                        1
                    } else if double {
                        imm8 / 2
                    } else {
                        imm8
                    };
                    let (vd, d_bit) = ((op >> 12) & 0xF, (op & (1 << 22)) != 0);
                    let first = if double {
                        FnEmitter::dreg(vd, d_bit) as u32
                    } else {
                        FnEmitter::sreg(vd, d_bit) as u32
                    };
                    for i in 0..count {
                        if double {
                            mask |= 1u32 << (((first + i) * 2) & 31);
                            mask |= 1u32 << (((first + i) * 2 + 1) & 31);
                        } else {
                            mask |= 1u32 << ((first + i) & 31);
                        }
                    }
                }
            }
            0b111 if (op & 0x10) != 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
                let coproc = (op >> 8) & 0xF;
                if ((op >> 21) & 7) != 7 {
                    let sn = FnEmitter::sreg(
                        (op >> 16) & 0xF,
                        (coproc == 11 && ((op >> 21) & 7) == 1) || (op & (1 << 7)) != 0,
                    );
                    mask |= 1u32 << sn;
                }
            }
            0b111 if (op & 0x10) == 0 && (op & (1 << 24)) == 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
                let (vd, vn, vm) = ((op >> 12) & 0xF, (op >> 16) & 0xF, op & 0xF);
                let (d_bit, n_bit, m_bit) = ((op & (1 << 22)) != 0, (op & (1 << 7)) != 0, (op & (1 << 5)) != 0);
                // Mark both single and double decodings so VCVT cross-width forms are covered.
                let (sd, sn, sm) = (FnEmitter::sreg(vd, d_bit), FnEmitter::sreg(vn, n_bit), FnEmitter::sreg(vm, m_bit));
                let (dd, dn, dm) = (FnEmitter::dreg(vd, d_bit), FnEmitter::dreg(vn, n_bit), FnEmitter::dreg(vm, m_bit));
                mask |= (1u32 << sd) | (1u32 << sn) | (1u32 << sm);
                mask |= (0b11u32 << ((dd * 2) & 30)) | (0b11u32 << ((dn * 2) & 30)) | (0b11u32 << ((dm * 2) & 30));
            }
            _ => {}
        }
        if mask == u32::MAX {
            break;
        }
    }
    mask
}

/// Returns `true` iff `func` is a pure leaf function:
/// - Contains NO calls (`BL`, `BLX`), NO tail exits to other functions, NO `BX Rm != LR`,
/// - Contains NO `SVC` and NO `emit_interpret` fallbacks,
/// - Has NO fallthrough exiting `func.instructions`.
///
/// Calling a pure leaf adds at most 1 host stack frame that returns immediately, so callers can
/// elide the `ctx.depth` increment/limit-check/decrement around direct calls to it.
fn is_pure_leaf_function(text: &Segment, func: &DedupFunc) -> bool {
    let insns = &func.instructions;
    let has_label = |target: u32| func.labels.binary_search(&target).is_ok();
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
                            _ if (op & (1 << 7)) != 0 => return false, // BLX Rm
                            _ if rs == 14 => false,                    // BX LR
                            _ => return false,                         // BX Rm
                        }
                    }
                    0b010 => true, // thumb_alu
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
                    0b110 => true, // LDMIA / STMIA
                    _ => match op >> 11 {
                        0b11100 => {
                            let s11 = (((op & 0x7FF) << 21) as i32 >> 21) as u32;
                            let target = addr.wrapping_add(4).wrapping_add(s11 << 1);
                            if !has_label(target) {
                                return false;
                            }
                            false
                        }
                        _ => return false, // BL / BLX / undef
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
                    if op & 0xFFF0_00F0 == 0xF570_0010 || matches!((op >> 25) & 7, 0b010 | 0b011) {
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
                                    let rd = (op >> 12) & 0xF;
                                    if (op & (1 << 23)) != 0 {
                                        let rm = op & 0xF;
                                        let size = (op >> 21) & 3;
                                        let load = (op & (1 << 20)) != 0;
                                        if rd == 15 || (size == 0b01 && (if load { rd } else { rm }) >= 14) {
                                            return false;
                                        }
                                    } else if rd == 15 {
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
                                            return false; // BX Rm != LR
                                        }
                                        false
                                    }
                                    0b0011 => return false, // BLX Rm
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
                                        false // MOV PC, LR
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
                            // arm_media: conservatively allow only known non-interpret encodings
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
                                        (0b000 | 0b010 | 0b011 | 0b100 | 0b110 | 0b111, 0b011) => true,
                                        (0b000, 0b101) if op1 == 0b01000 => true,
                                        (0b011, 0b001 | 0b101) if op1 == 0b01011 => true,
                                        (0b111, 0b001 | 0b101) if op1 == 0b01111 => true,
                                        (0b010 | 0b110, 0b001) => true,
                                        (_, o) if (o & 1) == 0 && matches!((op1 >> 2) & 0b111, 0b010 | 0b011) => true,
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
                                return false; // BL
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
                                // L3: VLDM/VSTM with imm8 == 0 (or double && imm8 <= 1) interprets.
                                if (!pre || writeback) && (imm8 == 0 || (double && imm8 <= 1)) {
                                    return false;
                                }
                            }
                            true
                        }
                        0b111 if (op & (1 << 24)) != 0 => return false, // SVC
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
                            let data_cache = (op & 0x0FFF_0F10) == 0x0E07_0F10 && !matches!(op & 0xF, 5 | 7 | 13);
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
                            } else if (coproc == 10 || coproc == 11) && (opc, negate) == (0b1011, true) {
                                let top = (op & (1 << 7)) != 0;
                                match ((op >> 16) & 0xF, top) {
                                    (0b0000 | 0b0001 | 0b0100 | 0b0101 | 0b1000 | 0b1100 | 0b1101, _)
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

/// Returns `true` iff `func` is a strict subset of [`is_pure_leaf_function`] that never writes
/// `r14` (`lr`) and whose only exits are `BX lr` / `MOV pc, lr`.
///
/// Callers can safely elide the post-call `r[15] ^ link | thumb` verification when calling a
/// non-overridden pure-return target.
fn is_pure_return_target(text: &Segment, func: &DedupFunc) -> bool {
    let insns = &func.instructions;
    let has_label = |target: u32| func.labels.binary_search(&target).is_ok();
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
                            _ if (op & (1 << 7)) != 0 => return false, // BLX Rm
                            _ if rs == 14 => false,                    // BX LR
                            _ => return false,                         // BX Rm
                        }
                    }
                    0b010 => true, // thumb_alu (r0..r7 only)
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
                            // Reject POP {..., pc} and empty POP.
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
                    0b110 => true, // LDMIA / STMIA (r0..r7 only)
                    _ => match op >> 11 {
                        0b11100 => {
                            let s11 = (((op & 0x7FF) << 21) as i32 >> 21) as u32;
                            let target = addr.wrapping_add(4).wrapping_add(s11 << 1);
                            if !has_label(target) {
                                return false;
                            }
                            false
                        }
                        _ => return false, // BL / BLX / undef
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
                    if op & 0xFFF0_00F0 == 0xF570_0010 || matches!((op >> 25) & 7, 0b010 | 0b011) {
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
                                    let rd = (op >> 12) & 0xF;
                                    if (op & (1 << 23)) != 0 {
                                        let rm = op & 0xF;
                                        let size = (op >> 21) & 3;
                                        let load = (op & (1 << 20)) != 0;
                                        if rd >= 14
                                            || (load && size == 0b01 && rd >= 13)
                                            || (!load && size == 0b01 && rm >= 14)
                                        {
                                            return false;
                                        }
                                    } else if rd >= 14 {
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
                                            return false; // BX Rm != LR
                                        }
                                        false
                                    }
                                    0b0011 => return false, // BLX Rm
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
                                        false // MOV PC, LR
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
                                        (0b000 | 0b010 | 0b011 | 0b100 | 0b110 | 0b111, 0b011) => true,
                                        (0b000, 0b101) if op1 == 0b01000 => true,
                                        (0b011, 0b001 | 0b101) if op1 == 0b01011 => true,
                                        (0b111, 0b001 | 0b101) if op1 == 0b01111 => true,
                                        (0b010 | 0b110, 0b001) => true,
                                        (_, o) if (o & 1) == 0 && matches!((op1 >> 2) & 0b111, 0b010 | 0b011) => true,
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
                                return false; // BL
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
                        0b111 if (op & (1 << 24)) != 0 => return false, // SVC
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
                            let data_cache = (op & 0x0FFF_0F10) == 0x0E07_0F10 && !matches!(op & 0xF, 5 | 7 | 13);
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
                            } else if (coproc == 10 || coproc == 11) && (opc, negate) == (0b1011, true) {
                                let top = (op & (1 << 7)) != 0;
                                match ((op >> 16) & 0xF, top) {
                                    (0b0000 | 0b0001 | 0b0100 | 0b0101 | 0b1000 | 0b1100 | 0b1101, _)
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

#[allow(clippy::too_many_arguments)]
fn compile_one_function(
    text: &Segment,
    known_targets: &AddrBitSet,
    leaf_targets: &AddrBitSet,
    pure_return_targets: &AddrBitSet,
    func: &DedupFunc,
    func_idx: Option<usize>,
    options: CompileOptions,
    scratch: &mut ChunkScratch,
    out: &mut ChunkOut,
) {
    let used_vfp_mask = scan_used_vfp_mask(text, &func.instructions, func.mode);
    // Pass 1: find any instructions handed to `interpret()`, whose successor becomes a resumable label.
    emit_function_pass(
        text,
        known_targets,
        leaf_targets,
        pure_return_targets,
        func,
        func_idx,
        &func.labels,
        used_vfp_mask,
        options,
        scratch,
    );
    if !scratch.interpreted_addrs.is_empty() {
        scratch.resumable.clear();
        scratch.resumable.extend_from_slice(&func.labels);
        let mut changed = false;
        for &addr in &scratch.interpreted_addrs {
            if let Ok(pos) = func.instructions.binary_search(&addr) {
                if let Some(&next) = func.instructions.get(pos + 1) {
                    scratch.resumable.push(next);
                    changed = true;
                }
            }
        }
        if changed {
            scratch.resumable.sort_unstable();
            scratch.resumable.dedup();
            // Swap out `resumable` so we can borrow it immutably while mutating `scratch`.
            let resumable = std::mem::take(&mut scratch.resumable);
            emit_function_pass(
                text,
                known_targets,
                leaf_targets,
                pure_return_targets,
                func,
                func_idx,
                &resumable,
                used_vfp_mask,
                options,
                scratch,
            );
            scratch.resumable = resumable;
        }
    }

    let word_start = out.words.len() as u32;
    out.words.extend_from_slice(&scratch.buf.words);

    let label_start = out.label_words.len() as u32;
    let label_len = scratch.label_map.len() as u32;
    out.label_words.extend_from_slice(&scratch.label_map);

    let reloc_start = out.relocs.len() as u32;
    let reloc_len = scratch.relocs.len() as u32;
    out.relocs.extend_from_slice(&scratch.relocs);

    let mut spans = Vec::with_capacity(scratch.spans.len() + scratch.folded_spans.len());
    spans.extend_from_slice(&scratch.spans);
    spans.extend_from_slice(&scratch.folded_spans);

    out.funcs.push(CompiledFuncMeta {
        entry: func.entry,
        mode: func.mode,
        word_start,
        label_start,
        label_len,
        reloc_start,
        reloc_len,
        spans,
    });
}

#[allow(dead_code)]
pub(crate) struct UnpatchedA64Fn {
    pub code: Vec<u8>,
    pub align: usize,
    pub entry_key: u32,
    pub entry_local: u32,
    pub labels: Vec<(u32, u32)>,
    pub spans: Vec<(u32, u32)>,
    pub(crate) relocs: Vec<Reloc>,
}

#[allow(dead_code)]
impl UnpatchedA64Fn {
    pub(crate) fn patch_for_slab(
        &mut self,
        base_offset: usize,
        stubs: &RuntimeStubs,
    ) -> Result<(), String> {
        if !base_offset.is_multiple_of(4) {
            return Err(format!(
                "AArch64 lazy base_offset {base_offset} is not 4-byte aligned"
            ));
        }
        if !self.code.len().is_multiple_of(4) {
            return Err(format!(
                "AArch64 lazy code length {} is not 4-byte aligned",
                self.code.len()
            ));
        }
        if !self.entry_local.is_multiple_of(4) {
            return Err(format!(
                "AArch64 lazy entry_local {} is not 4-byte aligned",
                self.entry_local
            ));
        }
        let base_word = base_offset / 4;
        for rel in &self.relocs {
            let local_word = rel.local_word as usize;
            let local_byte = local_word
                .checked_mul(4)
                .ok_or_else(|| "AArch64 lazy reloc byte offset overflow".to_owned())?;
            let end = local_byte
                .checked_add(4)
                .ok_or_else(|| "AArch64 lazy reloc end overflow".to_owned())?;
            if end > self.code.len() {
                return Err(format!(
                    "AArch64 lazy reloc at word {local_word} out of bounds for code length {}",
                    self.code.len()
                ));
            }
            let at_word = base_word
                .checked_add(local_word)
                .ok_or_else(|| "AArch64 lazy reloc word offset overflow".to_owned())?;
            let target_word = match rel.kind {
                RelocKind::StubB(s) | RelocKind::StubBl(s) => stubs.word_of(s),
                RelocKind::DirectCall(k) if k == self.entry_key => base_word,
                RelocKind::DirectCall(_) => stubs.indirect_call,
                RelocKind::DirectTailJump(k) if k == self.entry_key => base_word
                    .checked_add((self.entry_local / 4) as usize)
                    .ok_or_else(|| "AArch64 lazy tail-jump target overflow".to_owned())?,
                RelocKind::DirectTailJump(_) => stubs.indirect_jump,
            };
            let delta = (target_word as i128) - (at_word as i128);
            if !(-0x0200_0000..0x0200_0000).contains(&delta) {
                return Err(format!(
                    "AArch64 lazy branch displacement {delta} words exceeds ±128 MiB"
                ));
            }
            let insn = match rel.kind {
                RelocKind::StubBl(_) | RelocKind::DirectCall(_) => a64::bl_rel(delta as i32),
                RelocKind::StubB(_) | RelocKind::DirectTailJump(_) => a64::b_rel(delta as i32),
            };
            self.code[local_byte..end].copy_from_slice(&insn.to_le_bytes());
        }
        Ok(())
    }
}

#[allow(dead_code)]
pub(crate) fn compile_single_unpatched(
    text: &Segment,
    entry: u32,
    mode: Mode,
    mut instructions: Vec<u32>,
    mut labels: Vec<u32>,
    options: CompileOptions,
) -> Option<UnpatchedA64Fn> {
    if instructions.is_empty() {
        return None;
    }
    let entry = entry & !1;
    if instructions.windows(2).any(|w| w[0] >= w[1]) {
        instructions.sort_unstable();
        instructions.dedup();
    }
    labels.sort_unstable();
    labels.dedup();
    if let Err(pos) = labels.binary_search(&entry) {
        labels.insert(pos, entry);
    }

    let func = DedupFunc { entry, mode, instructions, labels };
    let self_key = key(entry, mode);
    let mut known_targets = AddrBitSet::new(text.base, text.bytes.len());
    known_targets.insert(self_key);
    known_targets.finalize();

    let mut leaf_targets = AddrBitSet::new(text.base, text.bytes.len());
    let mut pure_return_targets = AddrBitSet::new(text.base, text.bytes.len());
    if is_pure_leaf_function(text, &func) {
        leaf_targets.insert(self_key);
        if is_pure_return_target(text, &func) {
            pure_return_targets.insert(self_key);
        }
    }
    leaf_targets.finalize();
    pure_return_targets.finalize();

    let mut scratch = ChunkScratch::default();
    let mut out = ChunkOut::with_capacity(1);
    compile_one_function(
        text,
        &known_targets,
        &leaf_targets,
        &pure_return_targets,
        &func,
        None,
        options,
        &mut scratch,
        &mut out,
    );

    let meta = out.funcs.pop()?;
    if out.words.is_empty() {
        return None;
    }
    debug_assert_eq!(meta.word_start, 0);
    let mut entry_local_word = None;
    let mut out_labels = Vec::with_capacity(out.label_words.len());
    for (label_addr, local_word) in out.label_words {
        if label_addr == entry {
            entry_local_word = Some(local_word);
        }
        out_labels.push((key(label_addr, mode), local_word * 4));
    }
    let entry_local = entry_local_word? * 4;
    let code: Vec<u8> = out.words.into_iter().flat_map(u32::to_le_bytes).collect();
    Some(UnpatchedA64Fn {
        code,
        align: 4,
        entry_key: self_key,
        entry_local,
        labels: out_labels,
        spans: meta.spans,
        relocs: out.relocs,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_function_pass(
    text: &Segment,
    known_targets: &AddrBitSet,
    leaf_targets: &AddrBitSet,
    pure_return_targets: &AddrBitSet,
    func: &DedupFunc,
    func_idx: Option<usize>,
    labels: &[u32],
    used_vfp_mask: u32,
    options: CompileOptions,
    scratch: &mut ChunkScratch,
) {
    scratch.clear_for_pass();
    let entry = func.entry;
    let mut em = FnEmitter {
        text,
        known_targets,
        leaf_targets,
        pure_return_targets,
        labels,
        mode: func.mode,
        options,
        used_vfp_mask,
        buf: &mut scratch.buf,
        relocs: &mut scratch.relocs,
        local_patches: &mut scratch.local_patches,
        epilogue_patches: &mut scratch.epilogue_patches,
        epilogue_cbnz_patches: &mut scratch.epilogue_cbnz_patches,
        epilogue_cbnz_untrampolined: 0,
        depth_overflow_patches: &mut scratch.depth_overflow_patches,
        depth_overflow_untrampolined: 0,
        oldest_far_cond: None,
        cold_mem_stubs: &mut scratch.cold_mem_stubs,
        cold_span_words: &mut scratch.cold_span_words,
        cold_vfp_vecs: &mut scratch.cold_vfp_vecs,
        tbnz_stubs: &mut scratch.tbnz_stubs,
        cbz_stubs: &mut scratch.cbz_stubs,
        oldest_cold_tbnz: None,
        oldest_cold_cbz: None,
        cold_mem_words_est: 0,
        stale_check: None,
        interpreted_addrs: &mut scratch.interpreted_addrs,
        folded_spans: &mut scratch.folded_spans,
        suppress_vfp_vector_check: false,
        hw_nzcv_valid: true,
        vmla_scratch: None,
        in_cond_arm: false,
    };

    let thumb = func.mode == Mode::Thumb;
    let insns = &func.instructions;
    // Standard prologue (`stp x29, x30, [sp, #-16]!; mov x29, sp`) is only needed when this
    // chunk owns its own `entry`; if `insns[0] != entry` (function has backward-branch blocks at
    // addresses below `entry`), jump from the prologue straight to `entry`!
    if labels.binary_search(&entry).is_ok() {
        em.buf.emit(a64::stp64_pre(29, 30, SP, -16));
        em.buf.emit(a64::mov_sp(29, SP));
        if insns.first().copied() != Some(entry) {
            let p = em.buf.emit(a64::nop());
            em.local_patches.push(LocalPatch { at_word: p, target_label: entry, cond: None });
        }
    }

    let label_map = &mut scratch.label_map;
    let spans = &mut scratch.spans;
    let mut lbl_cursor = 0usize;
    const MAX_VEC_RUN: usize = 64;

    let mut i = 0usize;
    while i < insns.len() {
        let address = insns[i];
        while lbl_cursor < labels.len() && labels[lbl_cursor] < address {
            lbl_cursor += 1;
        }
        let is_label = lbl_cursor < labels.len() && labels[lbl_cursor] == address;
        if is_label {
            lbl_cursor += 1;
            em.restore_vmla_scratch();
            em.ensure_hw_flags();
            debug_assert!(em.vmla_scratch.is_none());
            debug_assert!(label_map.last().is_none_or(|&(prev, _)| prev < address));
            label_map.push((address, em.buf.pos() as u32));
            if address == entry {
                if let Some(fidx) = func_idx {
                    em.buf.emit(a64::ldr64_uoff(16, 19, offsets::STALE_PTR));
                    // M5: Safe ±128 MiB guard (`cbz x16, +2; b stale_stub`).
                    em.buf.emit(a64::cbz64(16, 2));
                    let j_stale = em.buf.emit(a64::nop());
                    let resume_entry = em.buf.pos();
                    em.stale_check = Some((j_stale, resume_entry, entry, fidx));
                }
            }
            let mut run_cursor = lbl_cursor;
            let mut run = 1u32;
            for &next_a in &insns[i + 1..] {
                while run_cursor < labels.len() && labels[run_cursor] < next_a {
                    run_cursor += 1;
                }
                if run_cursor < labels.len() && labels[run_cursor] == next_a {
                    break;
                }
                run += 1;
            }
            em.emit_block_budget(address, run);
        }

        // Block-level contiguous `FPSCR.LEN` run hoist for ARM VFPv2 DP/ext ops with `rd >= bank`.
        if !thumb && em.options.emit_vfp_vectors {
            let first_op = text.read32(address).unwrap_or(0);
            if let Some(first_packed) = FnEmitter::decode_vfp_vector_packed(first_op) {
                let vec_start = em.cold_vfp_vecs.len();
                em.cold_vfp_vecs.push(first_packed);
                let mut probe_lbl = lbl_cursor;
                let mut j = i + 1;
                while j < insns.len() && em.cold_vfp_vecs.len() - vec_start < MAX_VEC_RUN {
                    let next_a = insns[j];
                    if next_a != insns[j - 1].wrapping_add(4) {
                        break;
                    }
                    while probe_lbl < labels.len() && labels[probe_lbl] < next_a {
                        probe_lbl += 1;
                    }
                    if probe_lbl < labels.len() && labels[probe_lbl] == next_a {
                        break;
                    }
                    let next_op = text.read32(next_a).unwrap_or(0);
                    let Some(next_packed) = FnEmitter::decode_vfp_vector_packed(next_op) else {
                        break;
                    };
                    em.cold_vfp_vecs.push(next_packed);
                    j += 1;
                }
                let vec_len = em.cold_vfp_vecs.len() - vec_start;
                if vec_len >= 2 {
                    em.restore_vmla_scratch();
                    em.buf.emit(a64::ldr64_uoff(16, 19, offsets::CTX_FPSCR));
                    em.buf.emit(a64::ldr32_uoff(16, 16, 0));
                    em.buf.emit(a64::ubfx32(16, 16, 16, 3));
                    let cbnz_patch = em.buf.emit(a64::nop());
                    em.suppress_vfp_vector_check = true;
                    for &v_addr in &insns[i..j] {
                        let v_op = text.read32(v_addr).unwrap_or(0);
                        let cont = em.lower_arm(v_addr, v_op);
                        debug_assert!(cont, "hoisted VFP vector op must continue");
                        match spans.last_mut() {
                            Some(last) if last.1 == v_addr => last.1 = v_addr.saturating_add(4),
                            _ => spans.push((v_addr, v_addr.saturating_add(4))),
                        }
                    }
                    em.suppress_vfp_vector_check = false;
                    em.restore_vmla_scratch();
                    let resume_word = em.buf.pos();
                    em.push_cold_mem_stub(ColdMemStub {
                        branch_patch: Some((cbnz_patch, ColdBranchKind::Cbnz32(16))),
                        tbnz_patch: None,
                        resume_word,
                        need_msr_nzcv: !em.hw_nzcv_valid,
                        kind: ColdMemKind::VfpVectorRun {
                            start: vec_start as u32,
                            len: vec_len as u32,
                        },
                    });
                    let next = insns[j - 1].wrapping_add(4);
                    i = j;
                    let fell_through = if insns.get(i) != Some(&next) {
                        em.emit_jump(next, false);
                        false
                    } else {
                        true
                    };
                    let need_cold = em.should_flush_cold_mem();
                    let need_far = em.should_flush_far_branches();
                    if need_cold || need_far {
                        em.flush_islands(fell_through, need_cold, need_far.then_some(80_000));
                    }
                    continue;
                }
                em.cold_vfp_vecs.truncate(vec_start);
            }
        }

        let (continues, size) = if thumb {
            let op = text.read16(address).unwrap_or(0) as u32;
            let second_opt = address.checked_add(2).and_then(|n| text.read16(n));
            let second = second_opt.unwrap_or(0) as u32;
            let sz = decode_thumb(op as u16, second_opt, address).1;
            (em.lower_thumb(address, op, second), sz)
        } else {
            let op = text.read32(address).unwrap_or(0);
            (em.lower_arm(address, op), 4)
        };

        if !continues {
            debug_assert!(
                em.hw_nzcv_valid,
                "non-continuing instruction at {address:#010x} left hw_nzcv_valid=false"
            );
            debug_assert!(
                em.vmla_scratch.is_none(),
                "non-continuing instruction at {address:#010x} left vmla_scratch active"
            );
        }

        match spans.last_mut() {
            Some(last) if last.1 == address => last.1 = address.saturating_add(size),
            _ => spans.push((address, address.saturating_add(size))),
        }

        let next = address.wrapping_add(size);
        let fell_through = if continues && insns.get(i + 1) != Some(&next) {
            em.emit_jump(next, thumb);
            false
        } else {
            continues
        };
        let need_cold = em.should_flush_cold_mem();
        let need_far = em.should_flush_far_branches();
        if need_cold || need_far {
            em.flush_islands(fell_through, need_cold, need_far.then_some(80_000));
        }
        i += 1;
    }

    em.restore_vmla_scratch();
    em.ensure_hw_flags();
    debug_assert!(em.hw_nzcv_valid, "end of function left hw_nzcv_valid=false");
    debug_assert!(em.vmla_scratch.is_none(), "end of function left vmla_scratch active");
    let est_tail = 32
        + em.cold_mem_words_est
        + em.depth_overflow_patches.len() * 4
        + em.epilogue_cbnz_patches.len();
    let force_far = em
        .oldest_far_cond
        .is_some_and(|o| em.buf.pos().saturating_add(est_tail).saturating_sub(o) >= 240_000);
    em.flush_islands(false, !em.cold_mem_stubs.is_empty(), force_far.then_some(0));

    // Cold stale-function unwind stub (triggers when guest text patched a directly-called callee):
    if let Some((j_stale, resume_entry, entry_addr, f_idx)) = em.stale_check {
        let here = em.buf.pos();
        em.buf.patch(j_stale, a64::b_rel(here as i32 - j_stale as i32));
        if f_idx <= 4095 {
            em.buf.emit(a64::ldrb_uoff(16, 16, f_idx as u16));
        } else {
            em.buf.mov_imm32(17, f_idx as u32);
            em.buf.emit(a64::add64_uxtw(16, 16, 17, 0));
            em.buf.emit(a64::ldrb_uoff(16, 16, 0));
        }
        let j_ok = em.buf.pos();
        let d_ok = resume_entry as i32 - j_ok as i32;
        if (-0x3F_FFF..=0x3F_FFF).contains(&d_ok) {
            em.buf.emit(a64::cbz32(16, d_ok));
        } else {
            em.buf.emit(a64::cbnz32(16, 2));
            let b_pos = em.buf.pos();
            em.buf.emit(a64::b_rel(resume_entry as i32 - b_pos as i32));
        }
        em.buf.mov_imm32(15, entry_addr);
        if thumb {
            em.buf.mov_imm32(16, 1);
            em.buf.emit(a64::strb_uoff(16, 19, offsets::CTX_THUMB));
        } else {
            em.buf.emit(a64::strb_uoff(ZR, 19, offsets::CTX_THUMB));
        }
        em.buf.mov_imm32(28, EXIT_UNWIND);
        em.emit_epilogue_jump();
    }

    // Cold depth-overflow stub (if this function contains any calls):
    if !em.depth_overflow_patches.is_empty() {
        em.depth_overflow_patches.sort_unstable_by_key(|p| p.target);
        let mut tail_jumps = Vec::new();
        let mut idx = 0usize;
        let len = em.depth_overflow_patches.len();
        while idx < len {
            let target = em.depth_overflow_patches[idx].target;
            let here = em.buf.pos();
            while idx < len && em.depth_overflow_patches[idx].target == target {
                let p = &em.depth_overflow_patches[idx];
                let delta = here as i32 - p.site as i32;
                if p.trampolined {
                    em.buf.patch(p.site, a64::b_rel(delta));
                } else {
                    assert!(
                        (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                        "depth overflow cbnz displacement {delta} words exceeds ±1 MiB"
                    );
                    em.buf.patch(p.site, a64::cbnz32(16, delta));
                }
                idx += 1;
            }
            em.buf.mov_imm32(15, target);
            if idx < len {
                tail_jumps.push(em.buf.emit(a64::nop()));
            }
        }
        let depth_tail = em.buf.pos();
        for j in tail_jumps {
            em.buf.patch(j, a64::b_rel(depth_tail as i32 - j as i32));
        }
        em.buf.mov_imm32(28, EXIT_UNWIND);
    }

    // Shared function epilogue:
    let epilogue = em.buf.pos();
    for p in em.epilogue_patches.iter() {
        let delta = epilogue as i32 - *p as i32;
        em.buf.patch(*p, a64::b_rel(delta));
    }
    for &(site, trampolined) in em.epilogue_cbnz_patches.iter() {
        if !trampolined {
            let delta = epilogue as i32 - site as i32;
            assert!(
                (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                "unwind check cbnz displacement {delta} words exceeds ±1 MiB"
            );
            em.buf.patch(site, a64::cbnz32(28, delta));
        }
    }
    em.buf.emit(a64::ldp64_post(29, 30, SP, 16));
    em.buf.emit(a64::ret());

    // Patch intra-function label branches (emitting a 1-word veneer at end of function if any
    // conditional branch exceeded `b.cond`'s ±1 MiB range).
    for lp in em.local_patches.iter() {
        let idx = label_map
            .binary_search_by_key(&lp.target_label, |&(a, _)| a)
            .expect("local branch target must exist in label_map");
        let target_word = label_map[idx].1 as usize;
        let delta = target_word as i32 - lp.at_word as i32;
        match lp.cond {
            None => em.buf.patch(lp.at_word, a64::b_rel(delta)),
            Some(c) if (-0x3F_FFF..=0x3F_FFF).contains(&delta) => {
                em.buf.patch(lp.at_word, a64::b_cond(c, delta));
            }
            Some(c) => {
                let veneer = em.buf.pos();
                let d1 = veneer as i32 - lp.at_word as i32;
                assert!(
                    (-0x3F_FFF..=0x3F_FFF).contains(&d1),
                    "local conditional veneer displacement {d1} words exceeds ±1 MiB"
                );
                em.buf.patch(lp.at_word, a64::b_cond(c, d1));
                let d2 = target_word as i32 - veneer as i32;
                em.buf.emit(a64::b_rel(d2));
            }
        }
    }
}

impl FnEmitter<'_> {
    #[inline]
    fn ensure_hw_flags(&mut self) {
        if !self.hw_nzcv_valid {
            self.buf.emit(a64::msr_nzcv(23));
            self.hw_nzcv_valid = true;
        }
    }

    #[inline]
    fn save_hw_flags_to_w23(&mut self) {
        if self.hw_nzcv_valid {
            self.buf.emit(a64::mrs_nzcv(23));
        }
    }

    #[inline]
    fn ensure_vmla_scratch(&mut self) -> Option<u8> {
        if self.in_cond_arm {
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
                    self.buf.emit(a64::stp_s_off(r0, r1, 19, offsets::SCRATCH_FP));
                } else {
                    self.buf.emit(a64::str_s_uoff(r0, 19, offsets::SCRATCH_FP as u16));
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
    fn restore_vmla_scratch(&mut self) {
        if let Some((r0, r1, _)) = self.vmla_scratch.take() {
            if let Some(r1) = r1 {
                self.buf.emit(a64::ldp_s_off(r0, r1, 19, offsets::SCRATCH_FP));
            } else {
                self.buf.emit(a64::ldr_s_uoff(r0, 19, offsets::SCRATCH_FP as u16));
            }
        }
    }

    #[inline]
    fn stub_call_raw(&mut self, id: StubId) {
        let at = self.buf.emit(a64::nop());
        self.relocs.push(Reloc { local_word: at as u32, kind: RelocKind::StubBl(id) });
    }

    #[inline]
    fn stub_call(&mut self, id: StubId) {
        self.ensure_hw_flags();
        self.stub_call_raw(id);
    }

    #[inline]
    fn stub_jump(&mut self, id: StubId) {
        self.ensure_hw_flags();
        let at = self.buf.emit(a64::nop());
        self.relocs.push(Reloc { local_word: at as u32, kind: RelocKind::StubB(id) });
    }

    fn emit_epilogue_jump(&mut self) {
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        let p = self.buf.emit(a64::nop());
        self.epilogue_patches.push(p);
    }

    fn emit_check_unwind(&mut self) {
        self.ensure_hw_flags();
        let p = self.buf.emit(a64::nop());
        self.record_far_cond(p);
        self.epilogue_cbnz_untrampolined += 1;
        self.epilogue_cbnz_patches.push((p, false));
    }

    fn emit_block_budget(&mut self, guest_addr: u32, count: u32) {
        if !self.options.emit_budget_checks {
            return;
        }
        if count <= 0xFFF {
            self.buf.emit(a64::sub64_imm(22, 22, count as u16, false));
        } else {
            self.buf.mov_imm32(16, count);
            self.buf.emit(a64::sub64_reg(22, 22, 16, Shift::Lsl, 0));
        }
        let tbnz_patch = self.buf.emit(a64::nop());
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: None,
            tbnz_patch: Some((tbnz_patch, 22, 63)),
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::BudgetExit { guest_addr, count },
        });
    }

    #[inline]
    fn has_label(&self, target: u32) -> bool {
        self.labels.binary_search(&target).is_ok()
    }

    #[inline]
    fn record_far_cond(&mut self, site: usize) {
        if self.oldest_far_cond.is_none_or(|o| site < o) {
            self.oldest_far_cond = Some(site);
        }
    }

    /// Reads guest `reg` (`0..=15`) into a register, materializing `pc_val` into `scratch` if `reg == 15`.
    fn get_reg(&mut self, reg: u32, pc_val: u32, scratch: u8) -> u8 {
        if reg == 15 {
            self.buf.mov_imm32(scratch, pc_val);
            scratch
        } else {
            reg as u8
        }
    }

    // -----------------------------------------------------------------------
    // Out-of-line Cold Memory / VFP-Vector Stubs & Far-Branch Trampolines
    // -----------------------------------------------------------------------

    fn should_flush_cold_mem(&self) -> bool {
        if self.cold_mem_words_est >= 5_000 {
            return true;
        }
        if let Some(first_tbnz) = self.oldest_cold_tbnz {
            if self.buf.pos().saturating_sub(first_tbnz) + self.cold_mem_words_est >= 6_000 {
                return true;
            }
        }
        if let Some(first_cbz) = self.oldest_cold_cbz {
            if self.buf.pos().saturating_sub(first_cbz) + self.cold_mem_words_est >= 200_000 {
                return true;
            }
        }
        false
    }

    fn should_flush_far_branches(&self) -> bool {
        let Some(oldest) = self.oldest_far_cond else {
            return false;
        };
        let pending = self.depth_overflow_untrampolined + self.epilogue_cbnz_untrampolined;
        self.buf.pos().saturating_sub(oldest) + pending >= 180_000
    }

    fn push_cold_mem_stub(&mut self, stub: ColdMemStub) {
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
        let est = match stub.kind {
            ColdMemKind::WordsSpan { len, .. } => 2 + (len as usize) * 4,
            ColdMemKind::VfpVectorRun { len, .. } => 2 + (len as usize) * 3,
            ColdMemKind::BudgetExit { .. } => 6,
            _ => 5,
        };
        self.cold_mem_words_est += est;
        self.cold_mem_stubs.push(stub);
    }

    fn flush_islands(&mut self, emit_skip: bool, flush_cold: bool, far_cutoff: Option<usize>) {
        let do_cold = flush_cold && !self.cold_mem_stubs.is_empty();
        let do_far = far_cutoff.is_some();
        if !do_cold && !do_far {
            return;
        }
        if do_cold {
            self.restore_vmla_scratch();
        }
        let skip_patch = if emit_skip { Some(self.buf.emit(a64::nop())) } else { None };

        if do_cold {
            // Emit `tbnz`-bearing stubs (±32 KiB range) before `cbz`/`cbnz`-only stubs (±1 MiB range)
            // so accumulated byte-access / VFP-vector stubs can never push a `tbnz` stub past ±8,191 words.
            self.tbnz_stubs.clear();
            self.cbz_stubs.clear();
            for stub in self.cold_mem_stubs.drain(..) {
                if stub.tbnz_patch.is_some() {
                    self.tbnz_stubs.push(stub);
                } else {
                    self.cbz_stubs.push(stub);
                }
            }
            self.oldest_cold_tbnz = None;
            self.oldest_cold_cbz = None;
            self.cold_mem_words_est = 0;

            let tbnz_len = self.tbnz_stubs.len();
            let cbz_len = self.cbz_stubs.len();
            for i in 0..(tbnz_len + cbz_len) {
                let stub = if i < tbnz_len {
                    self.tbnz_stubs[i]
                } else {
                    self.cbz_stubs[i - tbnz_len]
                };
                let here = self.buf.pos();
                if let Some((br_patch, br_kind)) = stub.branch_patch {
                    let br_delta = here as i32 - br_patch as i32;
                    assert!(
                        (-0x3F_FFF..=0x3F_FFF).contains(&br_delta),
                        "cold memory branch displacement {br_delta} words exceeds ±1 MiB"
                    );
                    let br_insn = match br_kind {
                        ColdBranchKind::Cbz64(r) => a64::cbz64(r, br_delta),
                        ColdBranchKind::Cbnz32(r) => a64::cbnz32(r, br_delta),
                    };
                    self.buf.patch(br_patch, br_insn);
                }
                if let Some((tbnz_patch, reg, bit)) = stub.tbnz_patch {
                    let tbnz_delta = here as i32 - tbnz_patch as i32;
                    assert!(
                        (-0x2000..0x2000).contains(&tbnz_delta),
                        "cold memory tbnz displacement {tbnz_delta} words exceeds ±32 KiB"
                    );
                    self.buf.patch(tbnz_patch, a64::tbnz(reg, bit, tbnz_delta));
                }
                if stub.need_msr_nzcv {
                    self.buf.emit(a64::msr_nzcv(23));
                }
                match stub.kind {
                    ColdMemKind::Read8 { dst, signed } => {
                        self.stub_call_raw(StubId::SlowRead8);
                        if signed {
                            self.buf.emit(a64::sxtb32(dst, 26));
                        } else if dst != 26 {
                            self.buf.emit(a64::mov32(dst, 26));
                        }
                    }
                    ColdMemKind::Read16 { dst, signed } => {
                        self.stub_call_raw(StubId::SlowRead16);
                        if signed {
                            self.buf.emit(a64::sxth32(dst, 26));
                        } else if dst != 26 {
                            self.buf.emit(a64::mov32(dst, 26));
                        }
                    }
                    ColdMemKind::Read32Gpr { dst } => {
                        self.stub_call_raw(StubId::SlowRead32);
                        if dst != 26 {
                            self.buf.emit(a64::mov32(dst, 26));
                        }
                    }
                    ColdMemKind::Read32Vfp { sd } => {
                        self.stub_call_raw(StubId::SlowRead32);
                        self.buf.emit(a64::fmov_s_from_w(sd, 26));
                    }
                    ColdMemKind::Write8 { val_reg } => {
                        if val_reg != 26 {
                            self.buf.emit(a64::mov32(26, val_reg));
                        }
                        self.stub_call_raw(StubId::SlowWrite8);
                    }
                    ColdMemKind::Write16 { val_reg } => {
                        if val_reg != 26 {
                            self.buf.emit(a64::mov32(26, val_reg));
                        }
                        self.stub_call_raw(StubId::SlowWrite16);
                    }
                    ColdMemKind::Write32Gpr { val_reg } => {
                        if val_reg != 26 {
                            self.buf.emit(a64::mov32(26, val_reg));
                        }
                        self.stub_call_raw(StubId::SlowWrite32);
                    }
                    ColdMemKind::Write32Vfp { sn } => {
                        self.buf.emit(a64::fmov_w_from_s(26, sn));
                        self.stub_call_raw(StubId::SlowWrite32);
                    }
                    ColdMemKind::WordsSpan { load, start, len } => {
                        let s = start as usize;
                        let l = len as usize;
                        for j in 0..l {
                            let item = self.cold_span_words[s + j];
                            let off = (j * 4) as u16;
                            if off == 0 {
                                self.buf.emit(a64::mov32(16, 27));
                            } else {
                                self.buf.emit(a64::add32_imm(16, 27, off, false));
                            }
                            match item {
                                SpanWord::Gpr(r) if load => {
                                    self.stub_call_raw(StubId::SlowRead32);
                                    if r != 26 {
                                        self.buf.emit(a64::mov32(r, 26));
                                    }
                                }
                                SpanWord::Gpr(r) => {
                                    if r != 26 {
                                        self.buf.emit(a64::mov32(26, r));
                                    }
                                    self.stub_call_raw(StubId::SlowWrite32);
                                }
                                SpanWord::Const(val) => {
                                    self.buf.mov_imm32(26, val);
                                    self.stub_call_raw(StubId::SlowWrite32);
                                }
                                SpanWord::Vfp(s_reg) if load => {
                                    self.stub_call_raw(StubId::SlowRead32);
                                    self.buf.emit(a64::fmov_s_from_w(s_reg, 26));
                                }
                                SpanWord::Vfp(s_reg) => {
                                    self.buf.emit(a64::fmov_w_from_s(26, s_reg));
                                    self.stub_call_raw(StubId::SlowWrite32);
                                }
                            }
                        }
                    }
                    ColdMemKind::VfpVector { packed } => {
                        self.buf.mov_imm32(16, packed);
                        self.stub_call_raw(StubId::VfpVector);
                    }
                    ColdMemKind::VfpVectorRun { start, len } => {
                        let s = start as usize;
                        let l = len as usize;
                        for j in 0..l {
                            let packed = self.cold_vfp_vecs[s + j];
                            self.buf.mov_imm32(16, packed);
                            self.stub_call_raw(StubId::VfpVector);
                        }
                    }
                    ColdMemKind::BudgetExit { guest_addr, count } => {
                        if count <= 0xFFF {
                            self.buf.emit(a64::add64_imm(22, 22, count as u16, false));
                        } else {
                            self.buf.mov_imm32(16, count);
                            self.buf.emit(a64::add64_reg(22, 22, 16, Shift::Lsl, 0));
                        }
                        self.buf.mov_imm32(15, guest_addr);
                        self.buf.mov_imm32(28, EXIT_BUDGET);
                        let p = self.buf.emit(a64::nop());
                        self.epilogue_patches.push(p);
                        continue;
                    }
                }
                let j_back = self.buf.pos();
                self.buf.emit(a64::b_rel(stub.resume_word as i32 - j_back as i32));
            }
            self.tbnz_stubs.clear();
            self.cbz_stubs.clear();
            self.cold_span_words.clear();
            self.cold_vfp_vecs.clear();
        }

        if let Some(cutoff) = far_cutoff {
            let mut next_oldest: Option<usize> = None;
            for p in self.depth_overflow_patches.iter_mut() {
                if !p.trampolined {
                    if self.buf.pos().saturating_sub(p.site) >= cutoff {
                        let tramp = self.buf.emit(a64::nop());
                        let delta = tramp as i32 - p.site as i32;
                        assert!(
                            (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                            "depth overflow trampoline displacement {delta} words exceeds ±1 MiB"
                        );
                        self.buf.patch(p.site, a64::cbnz32(16, delta));
                        p.site = tramp;
                        p.trampolined = true;
                        self.depth_overflow_untrampolined -= 1;
                    } else if next_oldest.is_none_or(|o| p.site < o) {
                        next_oldest = Some(p.site);
                    }
                }
            }
            for &mut (ref mut site, ref mut trampolined) in self.epilogue_cbnz_patches.iter_mut() {
                if !*trampolined {
                    if self.buf.pos().saturating_sub(*site) >= cutoff {
                        let tramp = self.buf.emit(a64::nop());
                        let delta = tramp as i32 - *site as i32;
                        assert!(
                            (-0x3F_FFF..=0x3F_FFF).contains(&delta),
                            "unwind check trampoline displacement {delta} words exceeds ±1 MiB"
                        );
                        self.buf.patch(*site, a64::cbnz32(28, delta));
                        self.epilogue_patches.push(tramp);
                        *site = tramp;
                        *trampolined = true;
                        self.epilogue_cbnz_untrampolined -= 1;
                    } else if next_oldest.is_none_or(|o| *site < o) {
                        next_oldest = Some(*site);
                    }
                }
            }
            self.oldest_far_cond = next_oldest;
        }

        if let Some(skip) = skip_patch {
            let after = self.buf.pos();
            self.buf.patch(skip, a64::b_rel(after as i32 - skip as i32));
        }
    }

    // -----------------------------------------------------------------------
    // Memory Access Emitters (Zero NZCV clobber, x27 always preserved!)
    // -----------------------------------------------------------------------

    fn emit_mask_addr(&mut self, dst: u8, src: u8, mask: u32) {
        if mask == u32::MAX {
            if dst != src {
                self.buf.emit(a64::mov32(dst, src));
            }
        } else if mask == 0 {
            self.buf.emit(a64::mov32(dst, ZR));
        } else if let Some(insn) = a64::and32_imm(dst, src, mask) {
            self.buf.emit(insn);
        } else {
            self.buf.mov_imm32(17, mask);
            self.buf.emit(a64::and32_reg(dst, src, 17, Shift::Lsl, 0));
        }
    }

    fn emit_fastmem_addr(&mut self, mask: Option<u32>) -> u8 {
        match mask {
            None => 16,
            Some(m) => {
                self.emit_mask_addr(25, 16, m);
                25
            }
        }
    }

    fn emit_read8(&mut self, dst: u8, signed: bool) {
        // Input: w16 = guest address.
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx_reg = self.emit_fastmem_addr(mask);
            if signed {
                self.buf.emit(a64::ldrsb32_reg_uxtw(dst, 20, idx_reg));
            } else {
                self.buf.emit(a64::ldrb_reg_uxtw(dst, 20, idx_reg));
            }
            return;
        }
        self.buf.emit(a64::lsr32_imm(17, 16, 12));
        self.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
        self.buf.emit(a64::ldr64_reg_lsl3(17, 20, 17));
        let cbz_patch = self.buf.emit(a64::nop());
        if signed {
            self.buf.emit(a64::ldrsb32_reg_uxtw(dst, 17, 25));
        } else {
            self.buf.emit(a64::ldrb_reg_uxtw(dst, 17, 25));
        }
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: None,
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::Read8 { dst, signed },
        });
    }

    fn emit_read16(&mut self, dst: u8, signed: bool) {
        // Input: w16 = guest address.
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx_reg = self.emit_fastmem_addr(mask);
            if signed {
                self.buf.emit(a64::ldrsh32_reg_uxtw(dst, 20, idx_reg));
            } else {
                self.buf.emit(a64::ldrh_reg_uxtw(dst, 20, idx_reg));
            }
            return;
        }
        self.buf.emit(a64::lsr32_imm(17, 16, 12));
        self.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
        self.buf.emit(a64::ldr64_reg_lsl3(17, 20, 17));
        self.buf.emit(a64::add32_imm(26, 25, 1, false));
        let tbnz_patch = self.buf.emit(a64::nop());
        let cbz_patch = self.buf.emit(a64::nop());
        if signed {
            self.buf.emit(a64::ldrsh32_reg_uxtw(dst, 17, 25));
        } else {
            self.buf.emit(a64::ldrh_reg_uxtw(dst, 17, 25));
        }
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 26, 12)),
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::Read16 { dst, signed },
        });
    }

    fn emit_read32_gpr(&mut self, dst: u8) {
        // Input: w16 = guest address.
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx_reg = self.emit_fastmem_addr(mask);
            self.buf.emit(a64::ldr32_reg_uxtw(dst, 20, idx_reg));
            return;
        }
        self.buf.emit(a64::lsr32_imm(17, 16, 12));
        self.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
        self.buf.emit(a64::ldr64_reg_lsl3(17, 20, 17));
        self.buf.emit(a64::add32_imm(26, 25, 3, false));
        let tbnz_patch = self.buf.emit(a64::nop());
        let cbz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::ldr32_reg_uxtw(dst, 17, 25));
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 26, 12)),
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::Read32Gpr { dst },
        });
    }

    fn emit_read32_vfp(&mut self, sd: u8) {
        // Input: w16 = guest address.
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx_reg = self.emit_fastmem_addr(mask);
            self.buf.emit(a64::ldr_s_reg_uxtw(sd, 20, idx_reg));
            return;
        }
        self.buf.emit(a64::lsr32_imm(17, 16, 12));
        self.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
        self.buf.emit(a64::ldr64_reg_lsl3(17, 20, 17));
        self.buf.emit(a64::add32_imm(26, 25, 3, false));
        let tbnz_patch = self.buf.emit(a64::nop());
        let cbz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::ldr_s_reg_uxtw(sd, 17, 25));
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 26, 12)),
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::Read32Vfp { sd },
        });
    }

    fn emit_write8(&mut self, val_reg: u8) {
        // Input: w16 = guest address, val_reg = value.
        debug_assert!(val_reg != 16 && val_reg != 17 && val_reg != 25);
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx_reg = self.emit_fastmem_addr(mask);
            self.buf.emit(a64::strb_reg_uxtw(val_reg, 20, idx_reg));
            return;
        }
        self.buf.emit(a64::lsr32_imm(17, 16, 12));
        self.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
        self.buf.emit(a64::ldr64_reg_lsl3(17, 21, 17));
        let cbz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::strb_reg_uxtw(val_reg, 17, 25));
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: None,
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::Write8 { val_reg },
        });
    }

    fn emit_write16(&mut self, val_reg: u8) {
        debug_assert!(val_reg != 16 && val_reg != 17 && val_reg != 25);
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx_reg = self.emit_fastmem_addr(mask);
            self.buf.emit(a64::strh_reg_uxtw(val_reg, 20, idx_reg));
            return;
        }
        self.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
        self.buf.emit(a64::add32_imm(17, 25, 1, false));
        let tbnz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::lsr32_imm(17, 16, 12));
        self.buf.emit(a64::ldr64_reg_lsl3(17, 21, 17));
        let cbz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::strh_reg_uxtw(val_reg, 17, 25));
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 17, 12)),
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::Write16 { val_reg },
        });
    }

    fn emit_write32_gpr(&mut self, val_reg: u8) {
        debug_assert!(val_reg != 16 && val_reg != 17 && val_reg != 25);
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx_reg = self.emit_fastmem_addr(mask);
            self.buf.emit(a64::str32_reg_uxtw(val_reg, 20, idx_reg));
            return;
        }
        self.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
        self.buf.emit(a64::add32_imm(17, 25, 3, false));
        let tbnz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::lsr32_imm(17, 16, 12));
        self.buf.emit(a64::ldr64_reg_lsl3(17, 21, 17));
        let cbz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::str32_reg_uxtw(val_reg, 17, 25));
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 17, 12)),
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::Write32Gpr { val_reg },
        });
    }

    fn emit_write32_vfp(&mut self, sn: u8) {
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx_reg = self.emit_fastmem_addr(mask);
            self.buf.emit(a64::str_s_reg_uxtw(sn, 20, idx_reg));
            return;
        }
        self.buf.emit(a64::and32_imm(25, 16, 0xFFF).unwrap());
        self.buf.emit(a64::add32_imm(17, 25, 3, false));
        let tbnz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::lsr32_imm(17, 16, 12));
        self.buf.emit(a64::ldr64_reg_lsl3(17, 21, 17));
        let cbz_patch = self.buf.emit(a64::nop());
        self.buf.emit(a64::str_s_reg_uxtw(sn, 17, 25));
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 17, 12)),
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::Write32Vfp { sn },
        });
    }

    // -----------------------------------------------------------------------
    // Control Flow Emitters (`call`, `jump`, `return`, `svc`, `interpret`)
    // -----------------------------------------------------------------------

    fn emit_post_call_guard(&mut self, link: u32, caller_thumb: bool, target_is_pure_return: bool) {
        self.emit_check_unwind();
        if !self.options.verify_return_pc || target_is_pure_return {
            return;
        }
        // RETURNED(link & !1): verify `w15 == (link & !1)` and `ctx.thumb == caller_thumb`!
        let expected_pc = link & !1;
        self.buf.mov_imm32(16, expected_pc);
        self.buf.emit(a64::sub32_reg(16, 15, 16, Shift::Lsl, 0));
        self.buf.emit(a64::ldrb_uoff(17, 19, offsets::CTX_THUMB));
        if caller_thumb {
            self.buf.emit(a64::eor32_imm(17, 17, 1).unwrap());
        }
        self.buf.emit(a64::orr32_reg(16, 16, 17, Shift::Lsl, 0));
        self.buf.emit(a64::cbz32(16, 2));
        self.stub_jump(StubId::IndirectJump);
    }

    fn emit_call(&mut self, link: u32, target: u32, callee_thumb: bool) -> bool {
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        let caller_thumb = (link & 1) != 0;
        let t_key = target | (callee_thumb as u32);
        let is_direct = self.known_targets.contains(t_key);
        let is_leaf = is_direct && self.leaf_targets.contains(t_key);
        let is_pure_return =
            is_leaf && caller_thumb == callee_thumb && self.pure_return_targets.contains(t_key);

        self.buf.mov_imm32(14, link);
        if !is_direct {
            self.buf.mov_imm32(15, target);
        }
        if callee_thumb != caller_thumb {
            if callee_thumb {
                self.buf.mov_imm32(16, 1);
                self.buf.emit(a64::strb_uoff(16, 19, offsets::CTX_THUMB));
            } else {
                self.buf.emit(a64::strb_uoff(ZR, 19, offsets::CTX_THUMB));
            }
        }
        // A6: Skip depth increment/limit-check/decrement on direct calls to pure leaf functions.
        if !is_leaf {
            // Depth check without clobbering NZCV: `depth >= 2048` iff `depth >> 11 != 0`.
            self.buf.emit(a64::lsr32_imm(16, 24, 11));
            let p_depth = self.buf.emit(a64::nop());
            self.record_far_cond(p_depth);
            self.depth_overflow_untrampolined += 1;
            self.depth_overflow_patches.push(DepthPatch {
                site: p_depth,
                target,
                trampolined: false,
            });
            self.buf.emit(a64::add32_imm(24, 24, 1, false));
        }

        if is_direct {
            let at = self.buf.emit(a64::nop());
            self.relocs.push(Reloc { local_word: at as u32, kind: RelocKind::DirectCall(t_key) });
        } else {
            self.stub_call(StubId::IndirectCall);
        }
        self.hw_nzcv_valid = true;

        if !is_leaf {
            self.buf.emit(a64::sub32_imm(24, 24, 1, false));
        }
        self.emit_post_call_guard(link, caller_thumb, is_pure_return);
        if !self.options.verify_return_pc && callee_thumb != caller_thumb {
            if caller_thumb {
                self.buf.mov_imm32(16, 1);
                self.buf.emit(a64::strb_uoff(16, 19, offsets::CTX_THUMB));
            } else {
                self.buf.emit(a64::strb_uoff(ZR, 19, offsets::CTX_THUMB));
            }
        }
        true
    }

    fn emit_jump(&mut self, target: u32, target_thumb: bool) -> bool {
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        let same_mode = (target_thumb && self.mode == Mode::Thumb) || (!target_thumb && self.mode == Mode::Arm);
        if same_mode && self.has_label(target) {
            let p = self.buf.emit(a64::nop());
            self.local_patches.push(LocalPatch { at_word: p, target_label: target, cond: None });
            return false;
        }
        if !same_mode {
            if target_thumb {
                self.buf.mov_imm32(16, 1);
                self.buf.emit(a64::strb_uoff(16, 19, offsets::CTX_THUMB));
            } else {
                self.buf.emit(a64::strb_uoff(ZR, 19, offsets::CTX_THUMB));
            }
        }
        let t_key = target | (target_thumb as u32);
        if self.known_targets.contains(t_key) {
            let at = self.buf.emit(a64::nop());
            self.relocs.push(Reloc { local_word: at as u32, kind: RelocKind::DirectTailJump(t_key) });
        } else {
            self.buf.mov_imm32(15, target);
            self.stub_jump(StubId::IndirectJump);
        }
        false
    }

    /// `RETURN_TO(val_reg)`: updates `ctx.thumb = val & 1`, `w15 = val & (thumb ? ~1 : ~3)`, returns.
    fn emit_return_to_reg(&mut self, val_reg: u8) -> bool {
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        if !self.options.verify_return_pc {
            self.buf.emit(a64::ldp64_post(29, 30, SP, 16));
            self.buf.emit(a64::ret());
            return false;
        }
        if val_reg != 16 {
            self.buf.emit(a64::mov32(16, val_reg));
        }
        let from_thumb = self.mode == Mode::Thumb;
        if !from_thumb {
            // Fast path when bit 0 == 0 (stays ARM):
            self.buf.emit(a64::tbz(16, 0, 5));
            self.buf.mov_imm32(17, 1);
            self.buf.emit(a64::strb_uoff(17, 19, offsets::CTX_THUMB));
            self.buf.emit(a64::and32_imm(15, 16, !1u32).unwrap());
            self.emit_epilogue_jump();
            self.buf.emit(a64::and32_imm(15, 16, !3u32).unwrap());
            self.emit_epilogue_jump();
        } else {
            // Fast path when bit 0 == 1 (stays Thumb):
            self.buf.emit(a64::tbnz(16, 0, 4));
            self.buf.emit(a64::strb_uoff(ZR, 19, offsets::CTX_THUMB));
            self.buf.emit(a64::and32_imm(15, 16, !3u32).unwrap());
            self.emit_epilogue_jump();
            self.buf.emit(a64::and32_imm(15, 16, !1u32).unwrap());
            self.emit_epilogue_jump();
        }
        false
    }

    /// `JUMP_TO(val_reg)`: interworking jump through a register (`BX Rm`, `LDR PC, ...`).
    fn emit_jump_to_reg(&mut self, val_reg: u8) -> bool {
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        if val_reg != 16 {
            self.buf.emit(a64::mov32(16, val_reg));
        }
        self.buf.emit(a64::and32_imm(17, 16, 1).unwrap());
        self.buf.emit(a64::strb_uoff(17, 19, offsets::CTX_THUMB));
        self.buf.emit(a64::and32_imm(15, 16, !3u32).unwrap());
        self.buf.emit(a64::cbz32(17, 2));
        self.buf.emit(a64::and32_imm(15, 16, !1u32).unwrap());
        self.stub_jump(StubId::IndirectJump);
        false
    }

    fn emit_svc(&mut self, next_pc: u32, imm: u32) -> bool {
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        self.buf.mov_imm32(15, next_pc);
        self.buf.mov_imm32(16, imm);
        self.buf.emit(a64::str32_uoff(16, 19, offsets::CTX_SVC));
        self.buf.mov_imm32(28, EXIT_SVC);
        self.emit_epilogue_jump();
        false
    }

    fn emit_interpret(&mut self, addr: u32, op: u32) -> bool {
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        self.interpreted_addrs.push(addr);
        self.buf.mov_imm32(16, addr);
        self.buf.mov_imm32(26, op);
        self.stub_call_raw(StubId::Interpret);
        self.hw_nzcv_valid = true; // `sync_in` executes `msr nzcv, x23`!
        self.emit_check_unwind();
        true
    }

    /// Updates only `N` and `Z` in `w23` from hardware `NZCV` (preserving `C` and `V`),
    /// or also updates `C` from `carry_reg` (`0` or `1`) when `Some(carry_reg)`.
    /// Callers MUST call `save_hw_flags_to_w23()` BEFORE emitting the `ands`/`bics` that sets N/Z!
    fn update_logical_flags(&mut self, carry_reg: Option<u8>) {
        self.buf.emit(a64::mrs_nzcv(16)); // x16[31:30] = N, Z; [29:28] = 0
        match carry_reg {
            None => {
                self.buf.emit(a64::and32_imm(23, 23, 0x3000_0000).unwrap());
                self.buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 0));
            }
            Some(c_reg) => {
                self.buf.emit(a64::and32_imm(23, 23, 0x1000_0000).unwrap());
                self.buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 0));
                self.buf.emit(a64::orr32_reg(23, 23, c_reg, Shift::Lsl, 29));
            }
        }
        self.hw_nzcv_valid = false;
    }

    /// Checks if signed 64-bit value in `x_val` overflows `i32`, setting `ctx.q = 1` if so.
    /// Zero `NZCV` clobber; clobbers `x17`.
    fn emit_accumulate_q(&mut self, rd: u8, x_val: u8) {
        debug_assert_ne!(x_val, 17);
        self.buf.emit(a64::sxtw64(17, x_val));
        self.buf.emit(a64::eor64_reg(17, 17, x_val, Shift::Lsl, 0));
        self.buf.emit(a64::cbz64(17, 3));
        self.buf.mov_imm32(17, 1);
        self.buf.emit(a64::strb_uoff(17, 19, offsets::CTX_Q));
        if rd != x_val {
            self.buf.emit(a64::mov32(rd, x_val));
        }
    }

    /// Saturates signed 64-bit value in `x_val` to `[-(1<<(bits-1)), (1<<(bits-1))-1]` (or
    /// unsigned `[0, (1<<bits)-1]`), setting `ctx.q = 1` on clamp, and writes `rd`.
    fn emit_saturate(&mut self, rd: u8, x_val: u8, bits: u32, unsigned: bool) {
        self.save_hw_flags_to_w23();
        self.hw_nzcv_valid = false;
        let (min_v, max_v): (i64, i64) = if unsigned {
            let max = if bits >= 32 { 0xFFFF_FFFF } else { (1i64 << bits) - 1 };
            (0, max)
        } else {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        };
        // Check > max_v:
        self.buf.mov_imm64(17, max_v as u64);
        self.buf.emit(a64::subs64_reg(ZR, x_val, 17, Shift::Lsl, 0));
        let j_le = self.buf.emit(a64::nop());
        self.buf.mov_imm32(25, 1);
        self.buf.emit(a64::strb_uoff(25, 19, offsets::CTX_Q));
        self.buf.emit(a64::mov32(rd, 17));
        let j_done1 = self.buf.emit(a64::nop());

        // Check < min_v:
        let check_min = self.buf.pos();
        self.buf.patch(j_le, a64::b_cond(cond::LE, check_min as i32 - j_le as i32));
        self.buf.mov_imm64(17, min_v as u64);
        self.buf.emit(a64::subs64_reg(ZR, x_val, 17, Shift::Lsl, 0));
        let j_ge = self.buf.emit(a64::nop());
        self.buf.mov_imm32(25, 1);
        self.buf.emit(a64::strb_uoff(25, 19, offsets::CTX_Q));
        self.buf.emit(a64::mov32(rd, 17));
        let j_done2 = self.buf.emit(a64::nop());

        let in_range = self.buf.pos();
        self.buf.patch(j_ge, a64::b_cond(cond::GE, in_range as i32 - j_ge as i32));
        if rd != x_val {
            self.buf.emit(a64::mov32(rd, x_val));
        }
        let done = self.buf.pos();
        self.buf.patch(j_done1, a64::b_rel(done as i32 - j_done1 as i32));
        self.buf.patch(j_done2, a64::b_rel(done as i32 - j_done2 as i32));
    }

    // -----------------------------------------------------------------------
    // ARMv6K Instruction Lowering
    // -----------------------------------------------------------------------

    fn lower_arm(&mut self, a: u32, op: u32) -> bool {
        let condition = (op >> 28) as u8;
        if condition == 0xF {
            return self.arm_unconditional(a, op);
        }
        if condition == 0xE {
            return self.arm_body(a, op);
        }
        // Fast-path conditional branch `B<cond> label` inside the same function:
        if (op >> 25) & 7 == 0b101 && (op & (1 << 24)) == 0 {
            let off = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
            let target = a.wrapping_add(8).wrapping_add(off << 2);
            if self.mode == Mode::Arm && self.has_label(target) {
                self.restore_vmla_scratch();
                self.ensure_hw_flags();
                let p = self.buf.emit(a64::nop());
                self.local_patches.push(LocalPatch { at_word: p, target_label: target, cond: Some(condition) });
                return true;
            }
        }
        self.restore_vmla_scratch();
        self.ensure_hw_flags();
        let skip_patch = self.buf.emit(a64::nop());
        self.in_cond_arm = true;
        let body_continues = self.arm_body(a, op);
        self.in_cond_arm = false;
        if !body_continues {
            debug_assert!(self.hw_nzcv_valid);
            // Taken path exited/jumped with authoritative hw NZCV; skipped path also had valid hw NZCV.
            self.hw_nzcv_valid = true;
        } else {
            // Both skipped and taken paths must arrive at `end` with authoritative hw NZCV.
            self.ensure_hw_flags();
        }
        let end = self.buf.pos();
        let delta = end as i32 - skip_patch as i32;
        self.buf.patch(skip_patch, a64::b_cond(cond::invert(condition), delta));
        true
    }

    fn arm_unconditional(&mut self, a: u32, op: u32) -> bool {
        self.restore_vmla_scratch();
        if op & 0xFE00_0000 == 0xFA00_0000 {
            let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
            let offset = (s24 << 2) | (((op >> 24) & 1) << 1);
            return self.emit_call(a.wrapping_add(4), a.wrapping_add(8).wrapping_add(offset) & !1, true);
        }
        if op & 0xFFF0_00F0 == 0xF570_0010 {
            self.buf.emit(a64::strb_uoff(ZR, 19, offsets::CTX_EXCLUSIVE));
            return true;
        }
        if matches!((op >> 25) & 7, 0b010 | 0b011) {
            return true; // PLD / barriers
        }
        self.emit_interpret(a, op)
    }

    fn arm_body(&mut self, a: u32, op: u32) -> bool {
        match (op >> 25) & 7 {
            0b000 => {
                self.restore_vmla_scratch();
                self.arm_register_space(a, op)
            }
            0b001 if (op >> 23) & 3 == 0b10 && (op & (1 << 20)) == 0 => {
                self.restore_vmla_scratch();
                if (op & (1 << 21)) != 0 && ((op >> 16) & 0xF) == 0 {
                    true // NOP / yield / hints
                } else {
                    self.arm_status_register(a, op)
                }
            }
            0b001 => {
                self.restore_vmla_scratch();
                self.arm_data_processing(a, op)
            }
            0b010 => {
                self.restore_vmla_scratch();
                self.arm_single_transfer(a, op)
            }
            0b011 if (op & 0x10) != 0 => {
                self.restore_vmla_scratch();
                self.arm_media(a, op)
            }
            0b011 => {
                self.restore_vmla_scratch();
                self.arm_single_transfer(a, op)
            }
            0b100 => {
                self.restore_vmla_scratch();
                self.arm_block_transfer(a, op)
            }
            0b101 => {
                self.restore_vmla_scratch();
                let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
                let target = a.wrapping_add(8).wrapping_add(s24 << 2);
                if (op & (1 << 24)) != 0 {
                    self.emit_call(a.wrapping_add(4), target, false)
                } else {
                    self.emit_jump(target, false)
                }
            }
            0b110 => self.vfp_load_store(a, op),
            0b111 if (op & (1 << 24)) != 0 => self.emit_svc(a.wrapping_add(4), op & 0x00FF_FFFF),
            0b111 if (op & 0x10) != 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
                self.vfp_register_transfer(a, op)
            }
            0b111 if (op & 0x10) != 0 => {
                self.restore_vmla_scratch();
                let rd = (op >> 12) & 0xF;
                let data_cache = (op & 0x0FFF_0F10) == 0x0E07_0F10 && !matches!(op & 0xF, 5 | 7 | 13);
                if (op & 0x0FFF_0FFF) == 0x0E1D_0F70 && rd != 15 {
                    self.buf.emit(a64::ldr32_uoff(rd as u8, 19, offsets::CTX_TLS));
                    true
                } else if data_cache {
                    true
                } else {
                    self.emit_interpret(a, op)
                }
            }
            _ => self.vfp_data_processing(a, op),
        }
    }

    fn arm_register_space(&mut self, a: u32, op: u32) -> bool {
        if (op & 0x90) == 0x90 {
            if ((op >> 5) & 3) != 0 {
                return self.arm_extra_transfer(a, op);
            }
            if (op & (1 << 24)) != 0 {
                return if (op & (1 << 23)) != 0 {
                    self.arm_exclusive(a, op)
                } else {
                    self.arm_swap(a, op)
                };
            }
            return match (op >> 21) & 7 {
                0b000 | 0b001 => self.arm_multiply(a, op),
                0b010 | 0b100..=0b111 => self.arm_multiply_long(a, op),
                _ => self.emit_interpret(a, op),
            };
        }
        if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
            return match (op >> 4) & 0xF {
                0b0000 => self.arm_status_register(a, op),
                0b0001 if ((op >> 21) & 3) == 0b11 => {
                    let rd = (op >> 12) & 0xF;
                    if rd == 15 {
                        return self.emit_interpret(a, op);
                    }
                    let rm = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                    self.buf.emit(a64::clz32(rd as u8, rm));
                    true
                }
                0b0001 | 0b0011 => self.arm_branch_exchange(a, op),
                0b0101 => self.arm_saturating(a, op),
                kind if (kind & 0b1001) == 0b1000 => self.arm_halfword_multiply(a, op),
                _ => self.emit_interpret(a, op),
            };
        }
        self.arm_data_processing(a, op)
    }

    fn arm_status_register(&mut self, a: u32, op: u32) -> bool {
        if (op & (1 << 22)) != 0 {
            return self.emit_interpret(a, op);
        }
        if (op & (1 << 21)) == 0 {
            // MRS Rd, CPSR
            let rd = (op >> 12) & 0xF;
            if rd == 15 {
                return self.emit_interpret(a, op);
            }
            self.save_hw_flags_to_w23();
            let d = rd as u8;
            self.buf.mov_imm32(16, 0x1F);
            self.buf.emit(a64::orr32_reg(16, 16, 23, Shift::Lsl, 0));
            self.buf.emit(a64::ldrb_uoff(17, 19, offsets::CTX_Q));
            self.buf.emit(a64::orr32_reg(16, 16, 17, Shift::Lsl, 27));
            self.buf.emit(a64::ldrb_uoff(17, 19, offsets::CTX_GE));
            self.buf.emit(a64::and32_imm(17, 17, 0xF).unwrap());
            self.buf.emit(a64::orr32_reg(d, 16, 17, Shift::Lsl, 16));
            return true;
        }
        let mask = (op >> 16) & 0xF;
        if (mask & 0b0011) != 0 {
            return self.emit_interpret(a, op);
        }
        let val = if (op & (1 << 25)) != 0 {
            let imm = (op & 0xFF).rotate_right(((op >> 8) & 0xF) * 2);
            self.buf.mov_imm32(16, imm);
            16u8
        } else {
            self.get_reg(op & 0xF, a.wrapping_add(8), 16)
        };
        if (mask & 0b1000) != 0 {
            self.buf.emit(a64::and32_imm(23, val, 0xF000_0000).unwrap());
            self.buf.emit(a64::ubfx32(17, val, 27, 1));
            self.buf.emit(a64::strb_uoff(17, 19, offsets::CTX_Q));
            self.hw_nzcv_valid = false;
        }
        if (mask & 0b0100) != 0 {
            self.buf.emit(a64::ubfx32(17, val, 16, 4));
            self.buf.emit(a64::strb_uoff(17, 19, offsets::CTX_GE));
        }
        true
    }

    /// Evaluates ARM shifter operand into `(b_reg, Option<carry_reg>)`.
    /// When `need_carry` is true, `None` means `sc == old_c` (unchanged); `Some(reg)` holds `0` or `1`.
    fn arm_shifter(&mut self, a: u32, op: u32, need_carry: bool) -> (u8, Option<u8>) {
        if (op & (1 << 25)) != 0 {
            let rotate = ((op >> 8) & 0xF) * 2;
            let value = (op & 0xFF).rotate_right(rotate);
            self.buf.mov_imm32(16, value);
            let sc = if need_carry && rotate != 0 {
                self.buf.mov_imm32(25, value >> 31);
                Some(25)
            } else {
                None
            };
            return (16, sc);
        }
        let rm_idx = op & 0xF;
        let kind = (op >> 5) & 3;
        if (op & (1 << 4)) != 0 {
            // Shift by register `Rs` (`r15` reads as `a + 12`):
            let rs_idx = (op >> 8) & 0xF;
            let rm = self.get_reg(rm_idx, a.wrapping_add(12), 16);
            if rm != 16 {
                self.buf.emit(a64::mov32(16, rm));
            }
            let rs = self.get_reg(rs_idx, a.wrapping_add(12), 17);
            if rs != 17 {
                self.buf.emit(a64::mov32(17, rs));
            }
            let stub = match kind {
                0 => StubId::ShiftLslC,
                1 => StubId::ShiftLsrC,
                2 => StubId::ShiftAsrC,
                _ => StubId::ShiftRorC,
            };
            self.ensure_hw_flags();
            self.stub_call_raw(stub);
            return (16, if need_carry { Some(25) } else { None });
        }

        let amount = ((op >> 7) & 0x1F) as u8;
        let m = self.get_reg(rm_idx, a.wrapping_add(8), 16);
        match (kind, amount) {
            (0, 0) => (m, None),
            (0, n) => {
                if need_carry {
                    self.buf.emit(a64::ubfx32(25, m, 32 - n, 1));
                }
                self.buf.emit(a64::lsl32_imm(16, m, n));
                (16, need_carry.then_some(25))
            }
            (1, 0) => {
                if need_carry {
                    self.buf.emit(a64::lsr32_imm(25, m, 31));
                }
                self.buf.mov_imm32(16, 0);
                (16, need_carry.then_some(25))
            }
            (1, n) => {
                if need_carry {
                    self.buf.emit(a64::ubfx32(25, m, n - 1, 1));
                }
                self.buf.emit(a64::lsr32_imm(16, m, n));
                (16, need_carry.then_some(25))
            }
            (2, 0) => {
                if need_carry {
                    self.buf.emit(a64::lsr32_imm(25, m, 31));
                }
                self.buf.emit(a64::asr32_imm(16, m, 31));
                (16, need_carry.then_some(25))
            }
            (2, n) => {
                if need_carry {
                    self.buf.emit(a64::ubfx32(25, m, n - 1, 1));
                }
                self.buf.emit(a64::asr32_imm(16, m, n));
                (16, need_carry.then_some(25))
            }
            (_, 0) => {
                // RRX: `(old_c << 31) | (m >> 1)`, carry_out = `m & 1`
                self.save_hw_flags_to_w23();
                if need_carry {
                    self.buf.emit(a64::and32_imm(25, m, 1).unwrap());
                }
                self.buf.emit(a64::lsr32_imm(16, m, 1));
                self.buf.emit(a64::ubfx32(17, 23, 29, 1));
                self.buf.emit(a64::orr32_reg(16, 16, 17, Shift::Lsl, 31));
                (16, need_carry.then_some(25))
            }
            (_, n) => {
                if need_carry {
                    self.buf.emit(a64::ubfx32(25, m, n - 1, 1));
                }
                self.buf.emit(a64::ror32_imm(16, m, n));
                (16, need_carry.then_some(25))
            }
        }
    }

    #[inline]
    fn encode_addsub_imm12(val: u32) -> Option<(u16, bool)> {
        if val <= 0xFFF {
            Some((val as u16, false))
        } else if (val & 0xFF00_0FFF) == 0 {
            Some(((val >> 12) as u16, true))
        } else {
            None
        }
    }

    fn arm_data_processing(&mut self, a: u32, op: u32) -> bool {
        let opcode = (op >> 21) & 0xF;
        let set_flags = (op & (1 << 20)) != 0;
        let rn = (op >> 16) & 0xF;
        let rd = (op >> 12) & 0xF;
        let compare = (8..=11).contains(&opcode);
        if set_flags && rd == 15 && !compare {
            return self.emit_interpret(a, op);
        }
        let register_shift = (op & (1 << 25)) == 0 && (op & (1 << 4)) != 0;
        let logical = matches!(opcode, 0 | 1 | 8 | 9 | 12..=15);
        let out_reg: u8 = if compare { ZR } else if rd == 15 { 27 } else { rd as u8 };

        let mut handled = false;
        if (op & (1 << 25)) != 0 {
            let rotate = ((op >> 8) & 0xF) * 2;
            let value = (op & 0xFF).rotate_right(rotate);
            if matches!(opcode, 2 | 4 | 10 | 11) {
                if let Some((imm12, sh12)) = Self::encode_addsub_imm12(value) {
                    let a_reg = self.get_reg(rn, a.wrapping_add(8), 26);
                    match (opcode, set_flags) {
                        (2, false) => { self.buf.emit(a64::sub32_imm(out_reg, a_reg, imm12, sh12)); }
                        (2, true) | (10, _) => {
                            self.buf.emit(a64::subs32_imm(out_reg, a_reg, imm12, sh12));
                            self.hw_nzcv_valid = true;
                        }
                        (4, false) => { self.buf.emit(a64::add32_imm(out_reg, a_reg, imm12, sh12)); }
                        _ => {
                            self.buf.emit(a64::adds32_imm(out_reg, a_reg, imm12, sh12));
                            self.hw_nzcv_valid = true;
                        }
                    }
                    handled = true;
                }
            } else if !set_flags {
                match opcode {
                    13 => {
                        self.buf.mov_imm32(out_reg, value);
                        handled = true;
                    }
                    15 => {
                        self.buf.mov_imm32(out_reg, !value);
                        handled = true;
                    }
                    0 => {
                        let a_reg = self.get_reg(rn, a.wrapping_add(8), 26);
                        if let Some(insn) = a64::and32_imm(out_reg, a_reg, value) {
                            self.buf.emit(insn);
                            handled = true;
                        }
                    }
                    1 => {
                        let a_reg = self.get_reg(rn, a.wrapping_add(8), 26);
                        if let Some(insn) = a64::eor32_imm(out_reg, a_reg, value) {
                            self.buf.emit(insn);
                            handled = true;
                        }
                    }
                    12 => {
                        let a_reg = self.get_reg(rn, a.wrapping_add(8), 26);
                        if let Some(insn) = a64::orr32_imm(out_reg, a_reg, value) {
                            self.buf.emit(insn);
                            handled = true;
                        }
                    }
                    14 => {
                        let a_reg = self.get_reg(rn, a.wrapping_add(8), 26);
                        if let Some(insn) = a64::and32_imm(out_reg, a_reg, !value) {
                            self.buf.emit(insn);
                            handled = true;
                        }
                    }
                    _ => {}
                }
            } else if rotate == 0 && matches!(opcode, 0 | 8) {
                let a_reg = self.get_reg(rn, a.wrapping_add(8), 26);
                if let Some(insn) = a64::ands32_imm(out_reg, a_reg, value) {
                    self.save_hw_flags_to_w23();
                    self.buf.emit(insn);
                    self.update_logical_flags(None);
                    handled = true;
                }
            }
        } else if !register_shift {
            let amount = ((op >> 7) & 0x1F) as u8;
            let kind = (op >> 5) & 3;
            if amount > 0 && !(set_flags && logical) {
                let shift = match kind {
                    0 => Shift::Lsl,
                    1 => Shift::Lsr,
                    2 => Shift::Asr,
                    _ => Shift::Ror,
                };
                if !set_flags && matches!(opcode, 0 | 1 | 12 | 14 | 15) {
                    let m_reg = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                    let a_reg = if opcode != 15 {
                        self.get_reg(rn, a.wrapping_add(8), 26)
                    } else {
                        ZR
                    };
                    match opcode {
                        0 => { self.buf.emit(a64::and32_reg(out_reg, a_reg, m_reg, shift, amount)); }
                        1 => { self.buf.emit(a64::eor32_reg(out_reg, a_reg, m_reg, shift, amount)); }
                        12 => { self.buf.emit(a64::orr32_reg(out_reg, a_reg, m_reg, shift, amount)); }
                        14 => { self.buf.emit(a64::bic32_reg(out_reg, a_reg, m_reg, shift, amount)); }
                        _ => { self.buf.emit(a64::orn32_reg(out_reg, ZR, m_reg, shift, amount)); }
                    }
                    handled = true;
                } else if kind != 3 && matches!(opcode, 2 | 4 | 10 | 11) {
                    let m_reg = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                    let a_reg = self.get_reg(rn, a.wrapping_add(8), 26);
                    match (opcode, set_flags) {
                        (2, false) => { self.buf.emit(a64::sub32_reg(out_reg, a_reg, m_reg, shift, amount)); }
                        (2, true) | (10, _) => {
                            self.buf.emit(a64::subs32_reg(out_reg, a_reg, m_reg, shift, amount));
                            self.hw_nzcv_valid = true;
                        }
                        (4, false) => { self.buf.emit(a64::add32_reg(out_reg, a_reg, m_reg, shift, amount)); }
                        _ => {
                            self.buf.emit(a64::adds32_reg(out_reg, a_reg, m_reg, shift, amount));
                            self.hw_nzcv_valid = true;
                        }
                    }
                    handled = true;
                }
            }
        }

        if !handled {
            let (b_reg, sc_reg) = self.arm_shifter(a, op, set_flags && logical);
            let a_reg = if !matches!(opcode, 13 | 15) {
                self.get_reg(rn, if register_shift { a.wrapping_add(12) } else { a.wrapping_add(8) }, 26)
            } else {
                ZR
            };

            if !set_flags {
                match opcode {
                    0 => { self.buf.emit(a64::and32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0)); }
                    1 => { self.buf.emit(a64::eor32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0)); }
                    2 => { self.buf.emit(a64::sub32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0)); }
                    3 => { self.buf.emit(a64::sub32_reg(out_reg, b_reg, a_reg, Shift::Lsl, 0)); }
                    4 => { self.buf.emit(a64::add32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0)); }
                    5 => {
                        self.ensure_hw_flags();
                        self.buf.emit(a64::adc32(out_reg, a_reg, b_reg));
                    }
                    6 => {
                        self.ensure_hw_flags();
                        self.buf.emit(a64::sbc32(out_reg, a_reg, b_reg));
                    }
                    7 => {
                        self.ensure_hw_flags();
                        self.buf.emit(a64::sbc32(out_reg, b_reg, a_reg));
                    }
                    12 => { self.buf.emit(a64::orr32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0)); }
                    13 => {
                        if out_reg != b_reg {
                            self.buf.emit(a64::mov32(out_reg, b_reg));
                        }
                    }
                    14 => { self.buf.emit(a64::bic32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0)); }
                    _ => { self.buf.emit(a64::mvn32(out_reg, b_reg)); }
                }
            } else {
                if logical {
                    self.save_hw_flags_to_w23();
                }
                match opcode {
                    0 | 8 => {
                        self.buf.emit(a64::ands32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0));
                        self.update_logical_flags(sc_reg);
                    }
                    1 | 9 => {
                        self.buf.emit(a64::eor32_reg(17, a_reg, b_reg, Shift::Lsl, 0));
                        if !compare {
                            self.buf.emit(a64::mov32(out_reg, 17));
                        }
                        self.buf.emit(a64::ands32_reg(ZR, 17, 17, Shift::Lsl, 0));
                        self.update_logical_flags(sc_reg);
                    }
                    2 | 10 => {
                        self.buf.emit(a64::subs32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0));
                        self.hw_nzcv_valid = true;
                    }
                    3 => {
                        self.buf.emit(a64::subs32_reg(out_reg, b_reg, a_reg, Shift::Lsl, 0));
                        self.hw_nzcv_valid = true;
                    }
                    4 | 11 => {
                        self.buf.emit(a64::adds32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0));
                        self.hw_nzcv_valid = true;
                    }
                    5 => {
                        self.ensure_hw_flags();
                        self.buf.emit(a64::adcs32(out_reg, a_reg, b_reg));
                        self.hw_nzcv_valid = true;
                    }
                    6 => {
                        self.ensure_hw_flags();
                        self.buf.emit(a64::sbcs32(out_reg, a_reg, b_reg));
                        self.hw_nzcv_valid = true;
                    }
                    7 => {
                        self.ensure_hw_flags();
                        self.buf.emit(a64::sbcs32(out_reg, b_reg, a_reg));
                        self.hw_nzcv_valid = true;
                    }
                    12 => {
                        self.buf.emit(a64::orr32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0));
                        self.buf.emit(a64::ands32_reg(ZR, out_reg, out_reg, Shift::Lsl, 0));
                        self.update_logical_flags(sc_reg);
                    }
                    13 => {
                        if out_reg != b_reg {
                            self.buf.emit(a64::mov32(out_reg, b_reg));
                        }
                        self.buf.emit(a64::ands32_reg(ZR, out_reg, out_reg, Shift::Lsl, 0));
                        self.update_logical_flags(sc_reg);
                    }
                    14 => {
                        self.buf.emit(a64::bics32_reg(out_reg, a_reg, b_reg, Shift::Lsl, 0));
                        self.update_logical_flags(sc_reg);
                    }
                    _ => {
                        self.buf.emit(a64::mvn32(out_reg, b_reg));
                        self.buf.emit(a64::ands32_reg(ZR, out_reg, out_reg, Shift::Lsl, 0));
                        self.update_logical_flags(sc_reg);
                    }
                }
            }
        }

        if compare || rd != 15 {
            true
        } else if opcode == 13 && (op & 0x0200_0FFF) == 14 {
            // `mov pc, lr` returns without mode switch:
            if !self.options.verify_return_pc {
                self.ensure_hw_flags();
                self.buf.emit(a64::ldp64_post(29, 30, SP, 16));
                self.buf.emit(a64::ret());
            } else {
                self.buf.emit(a64::and32_imm(15, out_reg, !3u32).unwrap());
                self.emit_epilogue_jump();
            }
            false
        } else {
            self.buf.emit(a64::and32_imm(15, out_reg, !3u32).unwrap());
            self.stub_jump(StubId::IndirectJump);
            false
        }
    }

    fn arm_single_transfer(&mut self, a: u32, op: u32) -> bool {
        let rn = (op >> 16) & 0xF;
        let rd = (op >> 12) & 0xF;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let byte = (op & (1 << 22)) != 0;
        let writeback = !pre || (op & (1 << 21)) != 0;
        let load = (op & (1 << 20)) != 0;
        if writeback && rn == 15 {
            return self.emit_interpret(a, op);
        }

        // PC-relative `.text` literal pool folding (`LDR Rd, [PC, ±#imm]` / `LDRB Rd, [PC, ±#imm]`):
        if self.options.fold_text_literals
            && load
            && rn == 15
            && pre
            && !writeback
            && (op & (1 << 25)) == 0
        {
            let imm = op & 0xFFF;
            let lit = if up {
                a.wrapping_add(8).wrapping_add(imm)
            } else {
                a.wrapping_add(8).wrapping_sub(imm)
            };
            if byte {
                if let Some(val) = self.text.read8(lit) {
                    self.folded_spans.push((lit, lit.saturating_add(1)));
                    if rd == 15 {
                        let v = val as u32;
                        let thumb = (v & 1) != 0;
                        return self.emit_jump(v & if thumb { !1 } else { !3 }, thumb);
                    }
                    self.buf.mov_imm32(rd as u8, val as u32);
                    return true;
                }
            } else if lit >= self.text.base
                && lit.checked_add(4).is_some_and(|end| end <= self.text.end())
            {
                if let Some(val) = self.text.read32(lit) {
                    self.folded_spans.push((lit, lit.saturating_add(4)));
                    if rd == 15 {
                        let thumb = (val & 1) != 0;
                        return self.emit_jump(val & if thumb { !1 } else { !3 }, thumb);
                    }
                    self.buf.mov_imm32(rd as u8, val);
                    return true;
                }
            }
        }

        // Direct unmasked Fastmem fast paths using `rn` as the index register directly.
        if matches!(self.options.memory_mode, MemoryMode::Fastmem { mask: None })
            && (op & (1 << 25)) == 0
            && rn != 15
        {
            let imm = op & 0xFFF;
            let delta = if up { imm } else { imm.wrapping_neg() };
            let r = rn as u8;
            if !pre {
                // Post-indexed: access [x20, wR, uxtw], then writeback R += delta.
                if load {
                    let dst = if rd == 15 { 16 } else { rd as u8 };
                    if byte {
                        self.buf.emit(a64::ldrb_reg_uxtw(dst, 20, r));
                    } else {
                        self.buf.emit(a64::ldr32_reg_uxtw(dst, 20, r));
                    }
                    if rn != rd {
                        self.buf.add_const32(r, r, delta, 17);
                    }
                    if rd == 15 {
                        let pop = rn == 13 && up && imm == 4;
                        return if pop {
                            self.emit_return_to_reg(16)
                        } else {
                            self.emit_jump_to_reg(16)
                        };
                    }
                } else {
                    let val_reg = self.get_reg(rd, a.wrapping_add(12), 26);
                    if byte {
                        self.buf.emit(a64::strb_reg_uxtw(val_reg, 20, r));
                    } else {
                        self.buf.emit(a64::str32_reg_uxtw(val_reg, 20, r));
                    }
                    self.buf.add_const32(r, r, delta, 17);
                }
                return true;
            } else if !writeback && imm == 0 {
                if load {
                    let dst = if rd == 15 { 16 } else { rd as u8 };
                    if byte {
                        self.buf.emit(a64::ldrb_reg_uxtw(dst, 20, r));
                    } else {
                        self.buf.emit(a64::ldr32_reg_uxtw(dst, 20, r));
                    }
                    if rd == 15 {
                        return self.emit_jump_to_reg(16);
                    }
                } else {
                    let val_reg = self.get_reg(rd, a.wrapping_add(12), 26);
                    if byte {
                        self.buf.emit(a64::strb_reg_uxtw(val_reg, 20, r));
                    } else {
                        self.buf.emit(a64::str32_reg_uxtw(val_reg, 20, r));
                    }
                }
                return true;
            } else if writeback && rd != rn {
                self.buf.add_const32(r, r, delta, 17);
                if load {
                    let dst = if rd == 15 { 16 } else { rd as u8 };
                    if byte {
                        self.buf.emit(a64::ldrb_reg_uxtw(dst, 20, r));
                    } else {
                        self.buf.emit(a64::ldr32_reg_uxtw(dst, 20, r));
                    }
                    if rd == 15 {
                        return self.emit_jump_to_reg(16);
                    }
                } else {
                    let val_reg = self.get_reg(rd, a.wrapping_add(12), 26);
                    if byte {
                        self.buf.emit(a64::strb_reg_uxtw(val_reg, 20, r));
                    } else {
                        self.buf.emit(a64::str32_reg_uxtw(val_reg, 20, r));
                    }
                }
                return true;
            }
        }

        // Compute `base` and `oa` (`w27 = oa` if writeback, `w16 = effective address`):
        let base_reg = self.get_reg(rn, a.wrapping_add(8), 25);
        if (op & (1 << 25)) != 0 {
            let m = self.get_reg(op & 0xF, a.wrapping_add(8), 17);
            let kind = (op >> 5) & 3;
            let amt = ((op >> 7) & 0x1F) as u8;
            match (kind, amt) {
                (0, n) => { self.buf.emit(a64::lsl32_imm(17, m, n)); }
                (1, 0) => { self.buf.mov_imm32(17, 0); }
                (1, n) => { self.buf.emit(a64::lsr32_imm(17, m, n)); }
                (2, 0) => { self.buf.emit(a64::asr32_imm(17, m, 31)); }
                (2, n) => { self.buf.emit(a64::asr32_imm(17, m, n)); }
                (_, 0) => {
                    self.save_hw_flags_to_w23();
                    self.buf.emit(a64::lsr32_imm(17, m, 1));
                    self.buf.emit(a64::ubfx32(26, 23, 29, 1));
                    self.buf.emit(a64::orr32_reg(17, 17, 26, Shift::Lsl, 31));
                }
                (_, n) => { self.buf.emit(a64::ror32_imm(17, m, n)); }
            }
            let oa_dst = if writeback { 27 } else { 16 };
            if up {
                self.buf.emit(a64::add32_reg(oa_dst, base_reg, 17, Shift::Lsl, 0));
            } else {
                self.buf.emit(a64::sub32_reg(oa_dst, base_reg, 17, Shift::Lsl, 0));
            }
        } else {
            let imm = op & 0xFFF;
            let delta = if up { imm } else { imm.wrapping_neg() };
            let oa_dst = if writeback { 27 } else { 16 };
            self.buf.add_const32(oa_dst, base_reg, delta, 17);
        }

        if writeback {
            if pre {
                self.buf.emit(a64::mov32(16, 27));
            } else {
                self.buf.emit(a64::mov32(16, base_reg));
            }
        }

        if load {
            let dst = if rd == 15 { 16 } else { rd as u8 };
            if byte {
                self.emit_read8(dst, false);
            } else {
                self.emit_read32_gpr(dst);
            }
            if writeback && rn != rd {
                self.buf.emit(a64::mov32(rn as u8, 27));
            }
            if rd == 15 {
                let pop = rn == 13 && !pre && up && (op & (1 << 25)) == 0 && (op & 0xFFF) == 4;
                return if pop { self.emit_return_to_reg(16) } else { self.emit_jump_to_reg(16) };
            }
        } else {
            let val_reg = self.get_reg(rd, a.wrapping_add(12), 26);
            if byte {
                self.emit_write8(val_reg);
            } else {
                self.emit_write32_gpr(val_reg);
            }
            if writeback {
                self.buf.emit(a64::mov32(rn as u8, 27));
            }
        }
        true
    }

    fn arm_extra_transfer(&mut self, a: u32, op: u32) -> bool {
        let rn = (op >> 16) & 0xF;
        let rd = (op >> 12) & 0xF;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let load = (op & (1 << 20)) != 0;
        let writeback = !pre || (op & (1 << 21)) != 0;
        let kind = (op >> 5) & 3;
        let pair = kind >= 2 && !load;
        if (writeback && rn == 15) || (load && rd == 15) || (pair && ((rd & 1) != 0 || rd == 14)) {
            return self.emit_interpret(a, op);
        }

        let base_reg = self.get_reg(rn, a.wrapping_add(8), 25);
        let oa_dst = if writeback || pair { 27 } else { 16 };
        if (op & (1 << 22)) != 0 {
            let imm = ((op >> 4) & 0xF0) | (op & 0xF);
            let delta = if up { imm } else { imm.wrapping_neg() };
            self.buf.add_const32(oa_dst, base_reg, delta, 17);
        } else {
            let m = self.get_reg(op & 0xF, a.wrapping_add(8), 17);
            if up {
                self.buf.emit(a64::add32_reg(oa_dst, base_reg, m, Shift::Lsl, 0));
            } else {
                self.buf.emit(a64::sub32_reg(oa_dst, base_reg, m, Shift::Lsl, 0));
            }
        }

        // For `pair` (`LDRD`/`STRD`), keep effective address in `w27` if `!writeback`, or if `writeback && !pre`,
        // handle `address` vs `oa` cleanly:
        match (kind, load) {
            (1, true) => {
                if writeback {
                    self.buf.emit(a64::mov32(16, if pre { 27 } else { base_reg }));
                }
                self.emit_read16(rd as u8, false);
                if writeback && rn != rd {
                    self.buf.emit(a64::mov32(rn as u8, 27));
                }
            }
            (1, false) => {
                if writeback {
                    self.buf.emit(a64::mov32(16, if pre { 27 } else { base_reg }));
                }
                let v = self.get_reg(rd, a.wrapping_add(8), 26);
                self.emit_write16(v);
                if writeback {
                    self.buf.emit(a64::mov32(rn as u8, 27));
                }
            }
            (2, true) => {
                if writeback {
                    self.buf.emit(a64::mov32(16, if pre { 27 } else { base_reg }));
                }
                self.emit_read8(rd as u8, true);
                if writeback && rn != rd {
                    self.buf.emit(a64::mov32(rn as u8, 27));
                }
            }
            (_, true) => {
                if writeback {
                    self.buf.emit(a64::mov32(16, if pre { 27 } else { base_reg }));
                }
                self.emit_read16(rd as u8, true);
                if writeback && rn != rd {
                    self.buf.emit(a64::mov32(rn as u8, 27));
                }
            }
            (2, false) => {
                // LDRD rd, rd+1:
                // Effective address in w16; save `oa` on stack or compute after if needed:
                // Notice: if `writeback && !pre`, `addr = base_reg`, `oa = w27`. Write `rn = w27`
                // AFTER saving `addr` in `w27`!
                if writeback && !pre {
                    self.buf.emit(a64::mov32(16, base_reg));
                    self.buf.emit(a64::mov32(rn as u8, 27));
                    self.buf.emit(a64::mov32(27, 16));
                } else {
                    if writeback {
                        self.buf.emit(a64::mov32(rn as u8, 27));
                    }
                    self.buf.emit(a64::mov32(16, 27));
                }
                self.emit_read32_gpr(rd as u8);
                self.buf.emit(a64::add32_imm(16, 27, 4, false));
                self.emit_read32_gpr((rd + 1) as u8);
            }
            (_, false) => {
                // STRD rd, rd+1:
                let eff_addr = if writeback && !pre { base_reg } else { 27 };
                // Save `oa` if `writeback && !pre`:
                if writeback && !pre {
                    // Temporarily store first word using `eff_addr`, keeping `oa` in `w27`!
                    self.buf.emit(a64::mov32(16, eff_addr));
                    self.emit_write32_gpr(rd as u8);
                    // Recompute `eff_addr + 4` = `oa - delta + 4`:
                    let imm = if (op & (1 << 22)) != 0 {
                        let raw = ((op >> 4) & 0xF0) | (op & 0xF);
                        if up { raw } else { raw.wrapping_neg() }
                    } else {
                        0 // handled below
                    };
                    if (op & (1 << 22)) != 0 {
                        self.buf.add_const32(16, 27, 4u32.wrapping_sub(imm), 17);
                    } else {
                        let m = self.get_reg(op & 0xF, a.wrapping_add(8), 17);
                        if up {
                            self.buf.emit(a64::sub32_reg(16, 27, m, Shift::Lsl, 0));
                        } else {
                            self.buf.emit(a64::add32_reg(16, 27, m, Shift::Lsl, 0));
                        }
                        self.buf.emit(a64::add32_imm(16, 16, 4, false));
                    }
                    self.emit_write32_gpr((rd + 1) as u8);
                    self.buf.emit(a64::mov32(rn as u8, 27));
                } else {
                    self.buf.emit(a64::mov32(16, 27));
                    self.emit_write32_gpr(rd as u8);
                    self.buf.emit(a64::add32_imm(16, 27, 4, false));
                    self.emit_write32_gpr((rd + 1) as u8);
                    if writeback {
                        self.buf.emit(a64::mov32(rn as u8, 27));
                    }
                }
            }
        }
        true
    }

    fn emit_words_span_body(&mut self, load: bool, start: usize, len: usize) {
        let mut i = 0usize;
        while i < len {
            let off = (i * 4) as u16;
            let cur = self.cold_span_words[start + i];
            if i + 1 < len && off <= 252 {
                let nxt = self.cold_span_words[start + i + 1];
                match (cur, nxt) {
                    (SpanWord::Gpr(r1), SpanWord::Gpr(r2))
                        if !load || (r1 != r2 && r1 != 17 && r2 != 17) =>
                    {
                        if load {
                            self.buf.emit(a64::ldp32_off(r1, r2, 17, off as i16));
                        } else {
                            self.buf.emit(a64::stp32_off(r1, r2, 17, off as i16));
                        }
                        i += 2;
                        continue;
                    }
                    (SpanWord::Vfp(s1), SpanWord::Vfp(s2)) if !load || s1 != s2 => {
                        if load {
                            self.buf.emit(a64::ldp_s_off(s1, s2, 17, off as i16));
                        } else {
                            self.buf.emit(a64::stp_s_off(s1, s2, 17, off as i16));
                        }
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
            match cur {
                SpanWord::Gpr(r) if load => { self.buf.emit(a64::ldr32_uoff(r, 17, off)); }
                SpanWord::Gpr(r) => { self.buf.emit(a64::str32_uoff(r, 17, off)); }
                SpanWord::Const(val) => {
                    self.buf.mov_imm32(16, val);
                    self.buf.emit(a64::str32_uoff(16, 17, off));
                }
                SpanWord::Vfp(s) if load => { self.buf.emit(a64::ldr_s_uoff(s, 17, off)); }
                SpanWord::Vfp(s) => { self.buf.emit(a64::str_s_uoff(s, 17, off)); }
            }
            i += 1;
        }
    }

    /// Emits a fast single-page span transfer with per-word fallback for `LDM`/`STM`/`VPUSH`/`VPOP`.
    /// `w27` must hold starting guest address `p`. `x27` is preserved!
    /// Caller must have pushed the span items to `self.cold_span_words[start..]`.
    fn emit_words_span(&mut self, load: bool, start: usize) {
        let len = self.cold_span_words.len() - start;
        if len == 1 {
            let single = self.cold_span_words.pop().unwrap();
            self.buf.emit(a64::mov32(16, 27));
            match single {
                SpanWord::Gpr(r) if load => self.emit_read32_gpr(r),
                SpanWord::Gpr(r) => self.emit_write32_gpr(r),
                SpanWord::Const(val) => {
                    self.buf.mov_imm32(26, val);
                    self.emit_write32_gpr(26);
                }
                SpanWord::Vfp(s) if load => self.emit_read32_vfp(s),
                SpanWord::Vfp(s) => self.emit_write32_vfp(s),
            }
            return;
        }

        match self.options.memory_mode {
            MemoryMode::Fastmem { mask: Some(m) } => {
                for i in 0..len {
                    let cur = self.cold_span_words[start + i];
                    let off = (i * 4) as u32;
                    if off == 0 {
                        self.emit_mask_addr(25, 27, m);
                    } else {
                        self.buf.add_const32(16, 27, off, 17);
                        self.emit_mask_addr(25, 16, m);
                    }
                    match cur {
                        SpanWord::Gpr(r) if load => { self.buf.emit(a64::ldr32_reg_uxtw(r, 20, 25)); }
                        SpanWord::Gpr(r) => { self.buf.emit(a64::str32_reg_uxtw(r, 20, 25)); }
                        SpanWord::Const(val) => {
                            self.buf.mov_imm32(16, val);
                            self.buf.emit(a64::str32_reg_uxtw(16, 20, 25));
                        }
                        SpanWord::Vfp(s) if load => { self.buf.emit(a64::ldr_s_reg_uxtw(s, 20, 25)); }
                        SpanWord::Vfp(s) => { self.buf.emit(a64::str_s_reg_uxtw(s, 20, 25)); }
                    }
                }
                self.cold_span_words.truncate(start);
                return;
            }
            MemoryMode::Fastmem { mask: None } => {
                self.buf.emit(a64::add64_uxtw(17, 20, 27, 0));
                self.emit_words_span_body(load, start, len);
                self.cold_span_words.truncate(start);
                return;
            }
            MemoryMode::PageTable => {}
        }

        let bytes = (len * 4) as u16;
        let pages_reg = if load { 20 } else { 21 };
        self.buf.emit(a64::and32_imm(25, 27, 0xFFF).unwrap());
        self.buf.emit(a64::add32_imm(17, 25, bytes - 1, false));
        let tbnz_patch = self.buf.emit(a64::nop()); // tbnz w17, #12, cold
        self.buf.emit(a64::lsr32_imm(17, 27, 12));
        self.buf.emit(a64::ldr64_reg_lsl3(17, pages_reg, 17));
        let cbz_patch = self.buf.emit(a64::nop()); // cbz x17, cold
        self.buf.emit(a64::add64_uxtw(17, 17, 25, 0));

        self.emit_words_span_body(load, start, len);
        let resume_word = self.buf.pos();
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbz_patch, ColdBranchKind::Cbz64(17))),
            tbnz_patch: Some((tbnz_patch, 17, 12)),
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::WordsSpan { load, start: start as u32, len: len as u32 },
        });
    }

    fn arm_block_transfer(&mut self, a: u32, op: u32) -> bool {
        let rn = (op >> 16) & 0xF;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let load = (op & (1 << 20)) != 0;
        let list = op & 0xFFFF;
        if (op & (1 << 22)) != 0 || list == 0 || rn == 15 {
            return self.emit_interpret(a, op);
        }
        let span = list.count_ones() * 4;
        let p_delta: u32 = match (up, pre) {
            (true, false) => 0,
            (true, true) => 4,
            (false, false) => (span - 4).wrapping_neg(),
            (false, true) => span.wrapping_neg(),
        };
        let fin_delta: u32 = if up { span } else { span.wrapping_neg() };

        // Clean unmasked Fastmem PUSH/POP/LDMIA/STMDB without copying through `w27`.
        if matches!(self.options.memory_mode, MemoryMode::Fastmem { mask: None })
            && (list & (1 << rn)) == 0
        {
            if load && p_delta == 0 {
                let start = self.cold_span_words.len();
                self.buf.emit(a64::add64_uxtw(17, 20, rn as u8, 0));
                if writeback {
                    self.buf.add_const32(rn as u8, rn as u8, fin_delta, 16);
                }
                for r in 0..16u32 {
                    if (list & (1 << r)) != 0 {
                        self.cold_span_words.push(SpanWord::Gpr(r as u8));
                    }
                }
                let len = self.cold_span_words.len() - start;
                self.emit_words_span_body(true, start, len);
                self.cold_span_words.truncate(start);
                if (list & (1 << 15)) != 0 {
                    return if rn == 13 {
                        self.emit_return_to_reg(15)
                    } else {
                        self.emit_jump_to_reg(15)
                    };
                }
                return true;
            }
            if !load && writeback && p_delta == fin_delta {
                let start = self.cold_span_words.len();
                self.buf.add_const32(rn as u8, rn as u8, fin_delta, 16);
                self.buf.emit(a64::add64_uxtw(17, 20, rn as u8, 0));
                for r in 0..16u32 {
                    if (list & (1 << r)) != 0 {
                        let word = if r == 15 {
                            SpanWord::Const(a.wrapping_add(12))
                        } else {
                            SpanWord::Gpr(r as u8)
                        };
                        self.cold_span_words.push(word);
                    }
                }
                let len = self.cold_span_words.len() - start;
                self.emit_words_span_body(false, start, len);
                self.cold_span_words.truncate(start);
                return true;
            }
        }

        // Put `p` in `w27`!
        self.buf.add_const32(27, rn as u8, p_delta, 16);

        let start = self.cold_span_words.len();
        if load {
            if writeback && (list & (1 << rn)) == 0 {
                self.buf.add_const32(rn as u8, rn as u8, fin_delta, 16);
            }
            for r in 0..16u32 {
                if (list & (1 << r)) != 0 {
                    self.cold_span_words.push(SpanWord::Gpr(r as u8));
                }
            }
            self.emit_words_span(true, start);
            if (list & (1 << 15)) != 0 {
                return if rn == 13 { self.emit_return_to_reg(15) } else { self.emit_jump_to_reg(15) };
            }
        } else {
            // If `rn` is in `list`, writeback value `fin` is needed if `rn` is NOT the lowest register!
            let rn_in_non_lowest = writeback && (list & (1 << rn)) != 0 && (list & ((1 << rn) - 1)) != 0;
            if rn_in_non_lowest {
                // Temporarily put `fin` into `w15` (guest PC is unused until next jump/exit!)
                self.buf.add_const32(15, rn as u8, fin_delta, 16);
            }
            for r in 0..16u32 {
                if (list & (1 << r)) != 0 {
                    let word = if r == 15 {
                        SpanWord::Const(a.wrapping_add(12))
                    } else if r == rn && rn_in_non_lowest {
                        SpanWord::Gpr(15)
                    } else {
                        SpanWord::Gpr(r as u8)
                    };
                    self.cold_span_words.push(word);
                }
            }
            self.emit_words_span(false, start);
            if writeback {
                if rn_in_non_lowest {
                    self.buf.emit(a64::mov32(rn as u8, 15));
                } else {
                    // Recompute `fin` from `p` (`w27`): `fin - p = fin_delta - p_delta`
                    self.buf.add_const32(rn as u8, 27, fin_delta.wrapping_sub(p_delta), 16);
                }
            }
        }
        true
    }

    fn arm_swap(&mut self, a: u32, op: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(a, op);
        }
        let rn = (op >> 16) & 0xF;
        let rm = op & 0xF;
        let byte = (op & (1 << 22)) != 0;
        let addr_r = self.get_reg(rn, a.wrapping_add(8), 27);
        if addr_r != 27 {
            self.buf.emit(a64::mov32(27, addr_r));
        }
        // Save `source` (`rm`) in `w15` in case `rd == rm`:
        let src_r = self.get_reg(rm, a.wrapping_add(8), 15);
        if src_r != 15 {
            self.buf.emit(a64::mov32(15, src_r));
        }
        self.buf.emit(a64::mov32(16, 27));
        if byte {
            self.emit_read8(rd as u8, false);
            self.buf.emit(a64::mov32(16, 27));
            self.emit_write8(15);
        } else {
            self.emit_read32_gpr(rd as u8);
            self.buf.emit(a64::mov32(16, 27));
            self.emit_write32_gpr(15);
        }
        true
    }

    fn arm_exclusive(&mut self, a: u32, op: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        let rm = op & 0xF;
        let rn = (op >> 16) & 0xF;
        let size = (op >> 21) & 3;
        let load = (op & (1 << 20)) != 0;
        if rd == 15 || (size == 0b01 && (if load { rd } else { rm }) >= 14) {
            return self.emit_interpret(a, op);
        }
        let addr_r = self.get_reg(rn, a.wrapping_add(8), 27);
        if addr_r != 27 {
            self.buf.emit(a64::mov32(27, addr_r));
        }
        if load {
            self.buf.mov_imm32(16, 1);
            self.buf.emit(a64::strb_uoff(16, 19, offsets::CTX_EXCLUSIVE));
            self.buf.emit(a64::str32_uoff(27, 19, offsets::CTX_EXCL_ADDR));
            self.buf.emit(a64::mov32(16, 27));
            match size {
                0b00 => self.emit_read32_gpr(rd as u8),
                0b01 => {
                    self.emit_read32_gpr(rd as u8);
                    self.buf.emit(a64::add32_imm(16, 27, 4, false));
                    self.emit_read32_gpr((rd + 1) as u8);
                }
                0b10 => self.emit_read8(rd as u8, false),
                _ => self.emit_read16(rd as u8, false),
            }
        } else {
            self.buf.emit(a64::ldrb_uoff(16, 19, offsets::CTX_EXCLUSIVE));
            // ARMv6K: executing STREX* always clears the local exclusive monitor,
            // whether the store succeeds or fails due to an address mismatch.
            self.buf.emit(a64::strb_uoff(ZR, 19, offsets::CTX_EXCLUSIVE));
            let j_fail1 = self.buf.emit(a64::nop()); // cbz w16, fail
            self.buf.emit(a64::ldr32_uoff(17, 19, offsets::CTX_EXCL_ADDR));
            self.buf.emit(a64::sub32_reg(17, 17, 27, Shift::Lsl, 0));
            let j_fail2 = self.buf.emit(a64::nop()); // cbnz w17, fail

            self.buf.emit(a64::mov32(16, 27));
            match size {
                0b00 => self.emit_write32_gpr(rm as u8),
                0b01 => {
                    self.emit_write32_gpr(rm as u8);
                    self.buf.emit(a64::add32_imm(16, 27, 4, false));
                    self.emit_write32_gpr((rm + 1) as u8);
                }
                0b10 => self.emit_write8(rm as u8),
                _ => self.emit_write16(rm as u8),
            }
            self.buf.mov_imm32(rd as u8, 0);
            let j_done = self.buf.emit(a64::nop());

            let fail_pos = self.buf.pos();
            self.buf.patch(j_fail1, a64::cbz32(16, fail_pos as i32 - j_fail1 as i32));
            self.buf.patch(j_fail2, a64::cbnz32(17, fail_pos as i32 - j_fail2 as i32));
            self.buf.mov_imm32(rd as u8, 1);

            let done_pos = self.buf.pos();
            self.buf.patch(j_done, a64::b_rel(done_pos as i32 - j_done as i32));
        }
        true
    }

    fn arm_multiply(&mut self, a: u32, op: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        if rd == 15 {
            return self.emit_interpret(a, op);
        }
        let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
        let s = self.get_reg((op >> 8) & 0xF, a.wrapping_add(8), 17);
        if (op & (1 << 21)) != 0 {
            let n = self.get_reg((op >> 12) & 0xF, a.wrapping_add(8), 25);
            self.buf.emit(a64::madd32(rd as u8, m, s, n));
        } else {
            self.buf.emit(a64::mul32(rd as u8, m, s));
        }
        if (op & (1 << 20)) != 0 {
            self.save_hw_flags_to_w23();
            self.buf.emit(a64::ands32_reg(ZR, rd as u8, rd as u8, Shift::Lsl, 0));
            self.update_logical_flags(None);
        }
        true
    }

    fn arm_multiply_long(&mut self, a: u32, op: u32) -> bool {
        let hi = (op >> 16) & 0xF;
        let lo = (op >> 12) & 0xF;
        if hi == 15 || lo == 15 {
            return self.emit_interpret(a, op);
        }
        let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
        let s = self.get_reg((op >> 8) & 0xF, a.wrapping_add(8), 17);
        let kind = (op >> 21) & 7;
        match kind {
            0b010 => {
                // UMAAL
                self.buf.emit(a64::umull(25, m, s));
                self.buf.emit(a64::add64_uxtw(25, 25, lo as u8, 0));
                self.buf.emit(a64::add64_uxtw(25, 25, hi as u8, 0));
            }
            0b100 => {
                self.buf.emit(a64::umull(25, m, s));
            }
            0b101 => {
                self.buf.emit(a64::mov32(26, lo as u8));
                self.buf.emit(a64::bfi64(26, hi as u8, 32, 32));
                self.buf.emit(a64::umaddl(25, m, s, 26));
            }
            0b110 => {
                self.buf.emit(a64::smull(25, m, s));
            }
            _ => {
                self.buf.emit(a64::mov32(26, lo as u8));
                self.buf.emit(a64::bfi64(26, hi as u8, 32, 32));
                self.buf.emit(a64::smaddl(25, m, s, 26));
            }
        }
        self.buf.emit(a64::mov32(lo as u8, 25));
        self.buf.emit(a64::lsr64_imm(hi as u8, 25, 32));
        if kind != 0b010 && (op & (1 << 20)) != 0 {
            // 64-bit N and Z (`tst x25, x25` clears C=0, V=0 for `update_logical_flags`):
            self.save_hw_flags_to_w23();
            self.buf.emit(a64::ands64_reg(ZR, 25, 25, Shift::Lsl, 0));
            self.update_logical_flags(None);
        }
        true
    }

    fn arm_halfword_multiply(&mut self, a: u32, op: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        let rn = (op >> 12) & 0xF;
        let kind = (op >> 21) & 3;
        if rd == 15 || (kind == 0b10 && rn == 15) {
            return self.emit_interpret(a, op);
        }
        let (x, y) = ((op >> 5) & 1 != 0, (op >> 6) & 1 != 0);
        let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
        let s = self.get_reg((op >> 8) & 0xF, a.wrapping_add(8), 17);

        let extract_half = |buf: &mut CodeBuf, dst: u8, src: u8, top: bool| {
            if top {
                buf.emit(a64::asr32_imm(dst, src, 16));
            } else {
                buf.emit(a64::sxth32(dst, src));
            }
        };

        match kind {
            0b00 => {
                // SMLAxy
                let n = self.get_reg(rn, a.wrapping_add(8), 25);
                self.buf.emit(a64::sxtw64(25, n));
                extract_half(self.buf, 16, m, x);
                extract_half(self.buf, 17, s, y);
                self.buf.emit(a64::smaddl(16, 16, 17, 25));
                self.emit_accumulate_q(rd as u8, 16);
            }
            0b01 => {
                // SMLAWy (x=0) / SMULWy (x=1)
                extract_half(self.buf, 17, s, y);
                self.buf.emit(a64::smull(16, m, 17));
                self.buf.emit(a64::asr64_imm(16, 16, 16));
                if x {
                    self.buf.emit(a64::mov32(rd as u8, 16));
                } else {
                    let n = self.get_reg(rn, a.wrapping_add(8), 25);
                    self.buf.emit(a64::sxtw64(25, n));
                    self.buf.emit(a64::add64_reg(16, 16, 25, Shift::Lsl, 0));
                    self.emit_accumulate_q(rd as u8, 16);
                }
            }
            0b10 => {
                // SMLALxy
                extract_half(self.buf, 16, m, x);
                extract_half(self.buf, 17, s, y);
                self.buf.emit(a64::mov32(25, rn as u8));
                self.buf.emit(a64::bfi64(25, rd as u8, 32, 32));
                self.buf.emit(a64::smaddl(25, 16, 17, 25));
                self.buf.emit(a64::mov32(rn as u8, 25));
                self.buf.emit(a64::lsr64_imm(rd as u8, 25, 32));
            }
            _ => {
                // SMULxy
                extract_half(self.buf, 16, m, x);
                extract_half(self.buf, 17, s, y);
                self.buf.emit(a64::mul32(rd as u8, 16, 17));
            }
        }
        true
    }

    fn arm_saturating(&mut self, a: u32, op: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(a, op);
        }
        let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
        let n = self.get_reg((op >> 16) & 0xF, a.wrapping_add(8), 26);
        let kind = (op >> 21) & 3;
        // Save `m` sign-extended in `x27`:
        self.buf.emit(a64::sxtw64(27, m));
        self.buf.emit(a64::sxtw64(16, n));
        if kind >= 2 {
            // QDADD / QDSUB: first saturate `2 * n` into `w16`, then sign-extend `w16` to `x16`:
            self.buf.emit(a64::lsl64_imm(16, 16, 1));
            self.emit_saturate(16, 16, 32, false);
            self.buf.emit(a64::sxtw64(16, 16));
        }
        if (kind & 1) == 0 {
            self.buf.emit(a64::add64_reg(16, 27, 16, Shift::Lsl, 0));
        } else {
            self.buf.emit(a64::sub64_reg(16, 27, 16, Shift::Lsl, 0));
        }
        self.emit_saturate(rd as u8, 16, 32, false);
        true
    }

    fn arm_branch_exchange(&mut self, a: u32, op: u32) -> bool {
        let rm = op & 0xF;
        if ((op >> 4) & 0xF) == 0b0011 {
            // BLX Rm
            self.ensure_hw_flags();
            let v = self.get_reg(rm, a.wrapping_add(8), 16);
            if v != 16 {
                self.buf.emit(a64::mov32(16, v));
            }
            let link_addr = a.wrapping_add(4);
            self.buf.mov_imm32(14, link_addr);
            self.buf.emit(a64::and32_imm(17, 16, 1).unwrap());
            self.buf.emit(a64::strb_uoff(17, 19, offsets::CTX_THUMB));
            self.buf.emit(a64::and32_imm(15, 16, !3u32).unwrap());
            self.buf.emit(a64::cbz32(17, 2));
            self.buf.emit(a64::and32_imm(15, 16, !1u32).unwrap());

            self.buf.emit(a64::lsr32_imm(17, 24, 11));
            let j_ok = self.buf.emit(a64::nop());
            self.buf.mov_imm32(28, EXIT_UNWIND);
            self.emit_epilogue_jump();
            let ok_pos = self.buf.pos();
            self.buf.patch(j_ok, a64::cbz32(17, ok_pos as i32 - j_ok as i32));
            self.buf.emit(a64::add32_imm(24, 24, 1, false));

            self.stub_call(StubId::IndirectCall);
            self.hw_nzcv_valid = true;
            self.buf.emit(a64::sub32_imm(24, 24, 1, false));
            self.emit_post_call_guard(link_addr, false, false);
            if !self.options.verify_return_pc {
                self.buf.emit(a64::strb_uoff(ZR, 19, offsets::CTX_THUMB));
            }
            return true;
        }
        if rm == 14 {
            self.emit_return_to_reg(14)
        } else {
            let v = self.get_reg(rm, a.wrapping_add(8), 16);
            self.emit_jump_to_reg(v)
        }
    }

    fn arm_media(&mut self, a: u32, op: u32) -> bool {
        let op1 = (op >> 20) & 0x1F;
        let op2 = (op >> 5) & 7;
        match op1 >> 3 {
            0b00 => self.arm_media_parallel(a, op, op1, op2),
            0b01 => self.arm_pack_saturate_extend(a, op, op1, op2),
            0b10 => self.arm_dual_multiply(a, op, op1),
            _ if op1 == 0b11000 && op2 == 0 => self.arm_usad8(a, op),
            _ => self.emit_interpret(a, op),
        }
    }

    fn arm_media_parallel(&mut self, a: u32, op: u32, op1: u32, op2: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        if rd == 15 || (op1 & 3) == 0 || matches!(op2, 5 | 6) {
            return self.emit_interpret(a, op);
        }
        let n = self.get_reg((op >> 16) & 0xF, a.wrapping_add(8), 17);
        let m = self.get_reg(op & 0xF, a.wrapping_add(8), 26);

        // Fast inline ASIMD path for non-GE saturating/halving straight-lane ops
        // (`UQSUB8`, `UHADD8`, `UQADD8`, `QADD16`, `QSUB16`, etc. — hot in Moflex decoder!):
        let neon_insn = match (op1 & 7, op2) {
            // Signed saturating (`op1 & 7 == 0b010`):
            (0b010, 0) => Some(a64::sqadd_4h(30, 30, 31)),
            (0b010, 3) => Some(a64::sqsub_4h(30, 30, 31)),
            (0b010, 4) => Some(a64::sqadd_8b(30, 30, 31)),
            (0b010, 7) => Some(a64::sqsub_8b(30, 30, 31)),
            // Signed halving (`op1 & 7 == 0b011`):
            (0b011, 0) => Some(a64::shadd_4h(30, 30, 31)),
            (0b011, 3) => Some(a64::shsub_4h(30, 30, 31)),
            (0b011, 4) => Some(a64::shadd_8b(30, 30, 31)),
            (0b011, 7) => Some(a64::shsub_8b(30, 30, 31)),
            // Unsigned saturating (`op1 & 7 == 0b110`):
            (0b110, 0) => Some(a64::uqadd_4h(30, 30, 31)),
            (0b110, 3) => Some(a64::uqsub_4h(30, 30, 31)),
            (0b110, 4) => Some(a64::uqadd_8b(30, 30, 31)),
            (0b110, 7) => Some(a64::uqsub_8b(30, 30, 31)),
            // Unsigned halving (`op1 & 7 == 0b111`):
            (0b111, 0) => Some(a64::uhadd_4h(30, 30, 31)),
            (0b111, 3) => Some(a64::uhsub_4h(30, 30, 31)),
            (0b111, 4) => Some(a64::uhadd_8b(30, 30, 31)),
            (0b111, 7) => Some(a64::uhsub_8b(30, 30, 31)),
            _ => None,
        };
        if let Some(vec_op) = neon_insn {
            self.buf.emit(a64::stp_s_off(30, 31, 19, offsets::SCRATCH_FP));
            self.buf.emit(a64::fmov_s_from_w(30, n));
            self.buf.emit(a64::fmov_s_from_w(31, m));
            self.buf.emit(vec_op);
            self.buf.emit(a64::fmov_w_from_s(rd as u8, 30));
            self.buf.emit(a64::ldp_s_off(30, 31, 19, offsets::SCRATCH_FP));
            return true;
        }

        // General / GE-setting / cross-lane parallel forms:
        let packed = (op1 << 3) | op2;
        if n != 17 {
            self.buf.emit(a64::mov32(17, n));
        }
        if m != 26 {
            self.buf.emit(a64::mov32(26, m));
        }
        self.buf.mov_imm32(16, packed);
        self.ensure_hw_flags();
        self.stub_call_raw(StubId::MediaParallel);
        self.hw_nzcv_valid = true;
        if rd as u8 != 26 {
            self.buf.emit(a64::mov32(rd as u8, 26));
        }
        true
    }

    fn arm_pack_saturate_extend(&mut self, a: u32, op: u32, op1: u32, op2: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(a, op);
        }
        let d = rd as u8;
        let rn = (op >> 16) & 0xF;
        let shift = ((op >> 7) & 0x1F) as u8;
        let unsigned = (op1 & 0b100) != 0;

        match (op1 & 7, op2) {
            (0b000, 0 | 2 | 4 | 6) if op1 == 0b01000 => {
                // PKHBT / PKHTB
                let n = self.get_reg(rn, a.wrapping_add(8), 16);
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 17);
                if (op & (1 << 6)) != 0 {
                    let s = if shift == 0 { 31 } else { shift };
                    self.buf.emit(a64::asr32_imm(17, m, s));
                    self.buf.emit(a64::uxth32(17, 17));
                    self.buf.emit(a64::and32_imm(16, n, 0xFFFF_0000).unwrap());
                    self.buf.emit(a64::orr32_reg(d, 16, 17, Shift::Lsl, 0));
                } else {
                    self.buf.emit(a64::uxth32(16, n));
                    self.buf.emit(a64::lsl32_imm(17, m, shift));
                    self.buf.emit(a64::and32_imm(17, 17, 0xFFFF_0000).unwrap());
                    self.buf.emit(a64::orr32_reg(d, 16, 17, Shift::Lsl, 0));
                }
            }
            (_, 0b011) => {
                // SXTB16/UXTB16/SXTB/SXTH/UXTB/UXTH (+ accumulate with Rn if Rn != 15)
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                let rotate = (((op >> 10) & 3) * 8) as u8;
                let x = if rotate == 0 {
                    m
                } else {
                    self.buf.emit(a64::ror32_imm(16, m, rotate));
                    16
                };
                let packed = match op1 & 7 {
                    0b000 => {
                        // SXTB16
                        self.buf.emit(a64::sxtb32(17, x));
                        self.buf.emit(a64::uxth32(17, 17));
                        self.buf.emit(a64::lsr32_imm(25, x, 16));
                        self.buf.emit(a64::sxtb32(25, 25));
                        self.buf.emit(a64::orr32_reg(16, 17, 25, Shift::Lsl, 16));
                        true
                    }
                    0b010 => {
                        self.buf.emit(a64::sxtb32(16, x));
                        false
                    }
                    0b011 => {
                        self.buf.emit(a64::sxth32(16, x));
                        false
                    }
                    0b100 => {
                        self.buf.emit(a64::and32_imm(16, x, 0x00FF_00FF).unwrap());
                        true
                    }
                    0b110 => {
                        self.buf.emit(a64::uxtb32(16, x));
                        false
                    }
                    0b111 => {
                        self.buf.emit(a64::uxth32(16, x));
                        false
                    }
                    _ => return self.emit_interpret(a, op),
                };
                match (rn, packed) {
                    (15, _) => {
                        if d != 16 {
                            self.buf.emit(a64::mov32(d, 16));
                        }
                    }
                    (_, true) => {
                        // Halfword-wise wrapping add `(rn + ext) & 0xFFFF | (((rn >> 16) + (ext >> 16)) << 16)`
                        self.buf.emit(a64::add32_reg(17, rn as u8, 16, Shift::Lsl, 0));
                        self.buf.emit(a64::uxth32(17, 17));
                        self.buf.emit(a64::lsr32_imm(25, rn as u8, 16));
                        self.buf.emit(a64::lsr32_imm(26, 16, 16));
                        self.buf.emit(a64::add32_reg(25, 25, 26, Shift::Lsl, 0));
                        self.buf.emit(a64::orr32_reg(d, 17, 25, Shift::Lsl, 16));
                    }
                    (_, false) => {
                        self.buf.emit(a64::add32_reg(d, rn as u8, 16, Shift::Lsl, 0));
                    }
                }
            }
            (0b000, 0b101) if op1 == 0b01000 => {
                // SEL Rd, Rn, Rm (9 branchless scalar insns!)
                let n = self.get_reg(rn, a.wrapping_add(8), 25);
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 26);
                self.buf.emit(a64::ldrb_uoff(16, 19, offsets::CTX_GE));
                self.buf.mov_imm32(17, 0x0020_4081);
                self.buf.emit(a64::mul32(16, 16, 17));
                self.buf.emit(a64::and32_imm(16, 16, 0x0101_0101).unwrap());
                self.buf.emit(a64::lsl32_imm(17, 16, 8));
                self.buf.emit(a64::sub32_reg(17, 17, 16, Shift::Lsl, 0)); // w17 = byte mask
                self.buf.emit(a64::and32_reg(16, n, 17, Shift::Lsl, 0));
                self.buf.emit(a64::bic32_reg(17, m, 17, Shift::Lsl, 0));
                self.buf.emit(a64::orr32_reg(d, 16, 17, Shift::Lsl, 0));
            }
            (0b011, 0b001) if op1 == 0b01011 => {
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                self.buf.emit(a64::rev32(d, m));
            }
            (0b011, 0b101) if op1 == 0b01011 => {
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                self.buf.emit(a64::rev16_32(d, m));
            }
            (0b111, 0b001) if op1 == 0b01111 => {
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                self.buf.emit(a64::rbit32(d, m));
            }
            (0b111, 0b101) if op1 == 0b01111 => {
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                self.buf.emit(a64::rev16_32(16, m));
                self.buf.emit(a64::sxth32(d, 16));
            }
            (0b010 | 0b110, 0b001) => {
                // SSAT16 / USAT16
                let bits = ((op >> 16) & 0xF) + (!unsigned as u32);
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 27);
                if m != 27 {
                    self.buf.emit(a64::mov32(27, m));
                }
                self.buf.emit(a64::sxth64(16, 27));
                self.emit_saturate(26, 16, bits, unsigned);
                self.buf.emit(a64::uxth32(26, 26));
                self.buf.emit(a64::asr32_imm(16, 27, 16));
                self.buf.emit(a64::sxtw64(16, 16));
                self.emit_saturate(16, 16, bits, unsigned);
                self.buf.emit(a64::orr32_reg(d, 26, 16, Shift::Lsl, 16));
            }
            (_, o) if (o & 1) == 0 && matches!((op1 >> 2) & 0b111, 0b010 | 0b011) => {
                // SSAT / USAT
                let bits = ((op >> 16) & 0x1F) + (!unsigned as u32);
                let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
                if (op & (1 << 6)) != 0 {
                    let s = if shift == 0 { 31 } else { shift };
                    self.buf.emit(a64::asr32_imm(16, m, s));
                } else {
                    self.buf.emit(a64::lsl32_imm(16, m, shift));
                }
                self.buf.emit(a64::sxtw64(16, 16));
                self.emit_saturate(d, 16, bits, unsigned);
            }
            _ => return self.emit_interpret(a, op),
        }
        true
    }

    fn arm_dual_multiply(&mut self, a: u32, op: u32, op1: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        let ra = (op >> 12) & 0xF;
        if rd == 15 || (op1 == 0b10100 && ra == 15) {
            return self.emit_interpret(a, op);
        }
        let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
        let s = self.get_reg((op >> 8) & 0xF, a.wrapping_add(8), 17);
        let bit5 = (op & (1 << 5)) != 0;
        let subtract = (op & (1 << 6)) != 0;

        match op1 {
            0b10000 | 0b10100 => {
                // SMLAD / SMUAD / SMLSD / SMUSD / SMLALD / SMLSLD
                let b = if bit5 {
                    self.buf.emit(a64::ror32_imm(17, s, 16));
                    17
                } else {
                    s
                };
                // p0 = (i16)m * (i16)b in x25:
                self.buf.emit(a64::sxth32(25, m));
                self.buf.emit(a64::sxth32(26, b));
                self.buf.emit(a64::smull(25, 25, 26));
                // p1 = (i16)(m >> 16) * (i16)(b >> 16):
                self.buf.emit(a64::asr32_imm(26, m, 16));
                self.buf.emit(a64::asr32_imm(17, b, 16));
                if subtract {
                    self.buf.emit(a64::smsubl(25, 26, 17, 25));
                } else {
                    self.buf.emit(a64::smaddl(25, 26, 17, 25));
                }
                if op1 == 0b10000 {
                    if ra != 15 {
                        self.buf.emit(a64::sxtw64(16, ra as u8));
                        self.buf.emit(a64::add64_reg(25, 25, 16, Shift::Lsl, 0));
                    }
                    self.emit_accumulate_q(rd as u8, 25);
                } else {
                    self.buf.emit(a64::mov32(16, ra as u8));
                    self.buf.emit(a64::bfi64(16, rd as u8, 32, 32));
                    self.buf.emit(a64::add64_reg(25, 25, 16, Shift::Lsl, 0));
                    self.buf.emit(a64::mov32(ra as u8, 25));
                    self.buf.emit(a64::lsr64_imm(rd as u8, 25, 32));
                }
            }
            0b10101 => {
                // SMMUL(R) / SMMLA(R) / SMMLS(R)
                self.buf.emit(a64::smull(25, m, s));
                if ra != 15 {
                    self.buf.emit(a64::lsl64_imm(26, ra as u8, 32));
                    if subtract {
                        self.buf.emit(a64::sub64_reg(25, 26, 25, Shift::Lsl, 0));
                    } else {
                        self.buf.emit(a64::add64_reg(25, 26, 25, Shift::Lsl, 0));
                    }
                } else if subtract {
                    self.buf.emit(a64::sub64_reg(25, ZR, 25, Shift::Lsl, 0));
                }
                if bit5 {
                    self.buf.mov_imm32(16, 0x8000_0000);
                    self.buf.emit(a64::add64_uxtw(25, 25, 16, 0));
                }
                self.buf.emit(a64::lsr64_imm(rd as u8, 25, 32));
            }
            _ => return self.emit_interpret(a, op),
        }
        true
    }

    fn arm_usad8(&mut self, a: u32, op: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        let ra = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(a, op);
        }
        self.save_hw_flags_to_w23();
        self.hw_nzcv_valid = false;
        let m = self.get_reg(op & 0xF, a.wrapping_add(8), 16);
        let s = self.get_reg((op >> 8) & 0xF, a.wrapping_add(8), 17);
        self.buf.mov_imm32(25, 0);
        for i in 0..4u8 {
            self.buf.emit(a64::ubfx32(26, m, i * 8, 8));
            self.buf.emit(a64::ubfx32(27, s, i * 8, 8));
            self.buf.emit(a64::subs32_reg(26, 26, 27, Shift::Lsl, 0));
            // abs(w26): if MI, negate!
            self.buf.emit(a64::b_cond(cond::PL, 2));
            self.buf.emit(a64::sub32_reg(26, ZR, 26, Shift::Lsl, 0));
            self.buf.emit(a64::add32_reg(25, 25, 26, Shift::Lsl, 0));
        }
        if ra == 15 {
            self.buf.emit(a64::mov32(rd as u8, 25));
        } else {
            self.buf.emit(a64::add32_reg(rd as u8, 25, ra as u8, Shift::Lsl, 0));
        }
        true
    }

    // -----------------------------------------------------------------------
    // VFPv2 Lowering
    // -----------------------------------------------------------------------

    #[inline(always)]
    fn sreg(vd: u32, extra: bool) -> u8 {
        (((vd << 1) | (extra as u32)) & 31) as u8
    }

    #[inline(always)]
    fn dreg(vd: u32, extra: bool) -> u8 {
        ((((extra as u32) << 4) | vd) & 15) as u8
    }

    /// Loads guest `d_reg` (`{s[2*d_reg], s[2*d_reg+1]}`) into `d_dst` (`30` or `31`).
    /// Note: if `s_{2*d_reg}` or `s_{2*d_reg+1}` is `30` or `31` (`d_reg == 15`), reads from
    /// `[x19, #SCRATCH_FP]` where `s30, s31` were saved!
    fn emit_load_vfp_d(&mut self, d_dst: u8, d_src: u8) {
        let lo_s = (d_src * 2) & 31;
        let hi_s = (d_src * 2 + 1) & 31;
        if lo_s == 30 {
            self.buf.emit(a64::ldp32_off(16, 17, 19, offsets::SCRATCH_FP));
        } else {
            self.buf.emit(a64::fmov_w_from_s(16, lo_s));
            self.buf.emit(a64::fmov_w_from_s(17, hi_s));
        }
        self.buf.emit(a64::bfi64(16, 17, 32, 32));
        self.buf.emit(a64::fmov_d_from_x(d_dst, 16));
    }

    /// Writes `d_src` (`30` or `31`) back into guest `d_dst` (`{s[2*d_dst], s[2*d_dst+1]}`),
    /// updating `[x19, #SCRATCH_FP]` if `d_dst == 15` (`s30, s31`) so the subsequent restore loads it!
    fn emit_store_vfp_d(&mut self, d_dst: u8, d_src: u8) {
        let lo_s = (d_dst * 2) & 31;
        let hi_s = (d_dst * 2 + 1) & 31;
        self.buf.emit(a64::fmov_x_from_d(16, d_src));
        if lo_s == 30 {
            self.buf.emit(a64::lsr64_imm(17, 16, 32));
            self.buf.emit(a64::stp32_off(16, 17, 19, offsets::SCRATCH_FP));
        } else {
            self.buf.emit(a64::fmov_s_from_w(lo_s, 16));
            self.buf.emit(a64::lsr64_imm(16, 16, 32));
            self.buf.emit(a64::fmov_s_from_w(hi_s, 16));
        }
    }

    /// Decodes an unconditional ARM VFPv2 DP/ext instruction into its `vfp_vector_helper`
    /// packed format (`wide << 20 | op << 16 | d << 10 | n << 5 | m`) when `op` is in `0..=12`
    /// and `rd >= bank`.
    fn decode_vfp_vector_packed(op: u32) -> Option<u32> {
        if (op >> 28) != 0xE
            || ((op >> 25) & 7) != 0b111
            || (op & 0x10) != 0
            || (op & (1 << 24)) != 0
        {
            return None;
        }
        let coproc = (op >> 8) & 0xF;
        if coproc != 10 && coproc != 11 {
            return None;
        }
        let double = coproc == 11;
        let bank = if double { 4 } else { 8 };
        let (vd, vn, vm) = ((op >> 12) & 0xF, (op >> 16) & 0xF, op & 0xF);
        let (d_bit, n_bit, m_bit) = ((op & (1 << 22)) != 0, (op & (1 << 7)) != 0, (op & (1 << 5)) != 0);
        let (rd, rn, rm) = if double {
            (Self::dreg(vd, d_bit), Self::dreg(vn, n_bit), Self::dreg(vm, m_bit))
        } else {
            (Self::sreg(vd, d_bit), Self::sreg(vn, n_bit), Self::sreg(vm, m_bit))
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

    fn vfp_maybe_vector<F>(&mut self, double: bool, op_code: u32, rd: u8, rn: u8, rm: u8, scalar_body: F) -> bool
    where
        F: FnOnce(&mut Self),
    {
        let bank = if double { 4 } else { 8 };
        if !self.options.emit_vfp_vectors || self.suppress_vfp_vector_check || rd < bank {
            scalar_body(self);
            return true;
        }
        // B1: Move VfpVector slow path out of inline hot path into `cold_mem_stubs`.
        self.restore_vmla_scratch();
        self.buf.emit(a64::ldr64_uoff(16, 19, offsets::CTX_FPSCR));
        self.buf.emit(a64::ldr32_uoff(16, 16, 0));
        self.buf.emit(a64::ubfx32(16, 16, 16, 3));
        let cbnz_patch = self.buf.emit(a64::nop());
        scalar_body(self);
        self.restore_vmla_scratch();
        let resume_word = self.buf.pos();
        let packed = ((double as u32) << 20)
            | ((op_code & 0xF) << 16)
            | (((rd as u32) & 31) << 10)
            | (((rn as u32) & 31) << 5)
            | ((rm as u32) & 31);
        self.push_cold_mem_stub(ColdMemStub {
            branch_patch: Some((cbnz_patch, ColdBranchKind::Cbnz32(16))),
            tbnz_patch: None,
            resume_word,
            need_msr_nzcv: !self.hw_nzcv_valid,
            kind: ColdMemKind::VfpVector { packed },
        });
        true
    }

    fn vfp_data_processing(&mut self, a: u32, op: u32) -> bool {
        let coproc = (op >> 8) & 0xF;
        if coproc != 10 && coproc != 11 {
            return self.emit_interpret(a, op);
        }
        let double = coproc == 11;
        let (vd, vn, vm) = ((op >> 12) & 0xF, (op >> 16) & 0xF, op & 0xF);
        let (d_bit, n_bit, m_bit) = ((op & (1 << 22)) != 0, (op & (1 << 7)) != 0, (op & (1 << 5)) != 0);
        let (rd, rn, rm) = if double {
            (Self::dreg(vd, d_bit), Self::dreg(vn, n_bit), Self::dreg(vm, m_bit))
        } else {
            (Self::sreg(vd, d_bit), Self::sreg(vn, n_bit), Self::sreg(vm, m_bit))
        };
        let negate = (op & (1 << 6)) != 0;
        let vop = match ((op >> 20) & 0b1011, negate) {
            (0b0000, false) => 0, // VMLA:  acc + a*b
            (0b0000, true) => 1,  // VMLS:  acc - a*b
            (0b0001, false) => 2, // VNMLS: -acc + a*b = (a*b) - acc
            (0b0001, true) => 3,  // VNMLA: -acc - a*b = -(a*b) - acc
            (0b0010, false) => 4, // VMUL:  a * b
            (0b0010, true) => 5,  // VNMUL: -(a * b)
            (0b0011, false) => 6, // VADD:  a + b
            (0b0011, true) => 7,  // VSUB:  a - b
            (0b1000, false) => 8, // VDIV:  a / b
            (0b1011, true) => return self.vfp_extension(a, op, double, rd, rm),
            _ => return self.emit_interpret(a, op),
        };

        if double {
            self.restore_vmla_scratch();
        }
        self.vfp_maybe_vector(double, vop, rd, rn, rm, |em| {
            if !double {
                match vop {
                    4 => { em.buf.emit(a64::fmul_s(rd, rn, rm)); }
                    5 => { em.buf.emit(a64::fnmul_s(rd, rn, rm)); }
                    6 => { em.buf.emit(a64::fadd_s(rd, rn, rm)); }
                    7 => { em.buf.emit(a64::fsub_s(rd, rn, rm)); }
                    8 => { em.buf.emit(a64::fdiv_s(rd, rn, rm)); }
                    0..=3 => {
                        // Chained VFPv2 multiply-accumulate (rounds product FIRST, then adds/subs!).
                        if let Some(tmp) = em.ensure_vmla_scratch() {
                            if vop == 3 {
                                em.buf.emit(a64::fnmul_s(tmp, rn, rm));
                                em.buf.emit(a64::fsub_s(rd, tmp, rd));
                            } else {
                                em.buf.emit(a64::fmul_s(tmp, rn, rm));
                                match vop {
                                    0 => { em.buf.emit(a64::fadd_s(rd, rd, tmp)); }
                                    1 => { em.buf.emit(a64::fsub_s(rd, rd, tmp)); }
                                    _ => { em.buf.emit(a64::fsub_s(rd, tmp, rd)); }
                                }
                            }
                        } else {
                            // Fallback when conditional or all 32 `s` regs are referenced.
                            let free_mask =
                                !(em.used_vfp_mask | (1u32 << rd) | (1u32 << rn) | (1u32 << rm));
                            let tmp = if free_mask != 0 {
                                (31 - free_mask.leading_zeros()) as u8
                            } else if rd != 31 && rn != 31 && rm != 31 {
                                31
                            } else if rd != 30 && rn != 30 && rm != 30 {
                                30
                            } else if rd != 29 && rn != 29 && rm != 29 {
                                29
                            } else {
                                28
                            };
                            em.buf.emit(a64::fmov_w_from_s(16, tmp));
                            if vop == 3 {
                                em.buf.emit(a64::fnmul_s(tmp, rn, rm));
                                em.buf.emit(a64::fsub_s(rd, tmp, rd));
                            } else {
                                em.buf.emit(a64::fmul_s(tmp, rn, rm));
                                match vop {
                                    0 => { em.buf.emit(a64::fadd_s(rd, rd, tmp)); }
                                    1 => { em.buf.emit(a64::fsub_s(rd, rd, tmp)); }
                                    _ => { em.buf.emit(a64::fsub_s(rd, tmp, rd)); }
                                }
                            }
                            em.buf.emit(a64::fmov_s_from_w(tmp, 16));
                        }
                    }
                    _ => unreachable!(),
                }
            } else {
                em.buf.emit(a64::stp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                em.emit_load_vfp_d(30, rn);
                em.emit_load_vfp_d(31, rm);
                match vop {
                    4 => { em.buf.emit(a64::fmul_d(30, 30, 31)); }
                    5 => { em.buf.emit(a64::fnmul_d(30, 30, 31)); }
                    6 => { em.buf.emit(a64::fadd_d(30, 30, 31)); }
                    7 => { em.buf.emit(a64::fsub_d(30, 30, 31)); }
                    8 => { em.buf.emit(a64::fdiv_d(30, 30, 31)); }
                    0..=3 => {
                        if vop == 3 {
                            em.buf.emit(a64::fnmul_d(30, 30, 31));
                            em.emit_load_vfp_d(31, rd);
                            em.buf.emit(a64::fsub_d(30, 30, 31));
                        } else {
                            em.buf.emit(a64::fmul_d(30, 30, 31));
                            em.emit_load_vfp_d(31, rd);
                            match vop {
                                0 => { em.buf.emit(a64::fadd_d(30, 31, 30)); }
                                1 => { em.buf.emit(a64::fsub_d(30, 31, 30)); }
                                _ => { em.buf.emit(a64::fsub_d(30, 30, 31)); }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                em.emit_store_vfp_d(rd, 30);
                em.buf.emit(a64::ldp_s_off(30, 31, 19, offsets::SCRATCH_FP));
            }
        })
    }

    fn vfp_extension(&mut self, a: u32, op: u32, double: bool, rd: u8, rm: u8) -> bool {
        let top = (op & (1 << 7)) != 0;
        match ((op >> 16) & 0xF, top) {
            (0b0000 | 0b0001, _) => {
                let second = ((op >> 16) & 1) != 0;
                let vop = 9 + (((second as u32) << 1) | (top as u32));
                self.vfp_maybe_vector(double, vop, rd, rd, rm, |em| {
                    if !double {
                        match (second, top) {
                            (false, false) => {
                                if rd != rm {
                                    em.buf.emit(a64::fmov_s(rd, rm));
                                }
                            }
                            (false, true) => { em.buf.emit(a64::fabs_s(rd, rm)); }
                            (true, false) => { em.buf.emit(a64::fneg_s(rd, rm)); }
                            (true, true) => { em.buf.emit(a64::fsqrt_s(rd, rm)); }
                        }
                    } else if second && top {
                        em.restore_vmla_scratch();
                        em.buf.emit(a64::stp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                        em.emit_load_vfp_d(30, rm);
                        em.buf.emit(a64::fsqrt_d(30, 30));
                        em.emit_store_vfp_d(rd, 30);
                        em.buf.emit(a64::ldp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                    } else {
                        // Raw bit VMOV/VABS/VNEG on `{s[2*m], s[2*m+1]}` without flushing subnormals!
                        let (dl, dh) = ((rd * 2) & 31, (rd * 2 + 1) & 31);
                        let (ml, mh) = ((rm * 2) & 31, (rm * 2 + 1) & 31);
                        em.buf.emit(a64::fmov_w_from_s(16, ml));
                        em.buf.emit(a64::fmov_w_from_s(17, mh));
                        match (second, top) {
                            (false, false) => {}
                            (false, true) => { em.buf.emit(a64::and32_imm(17, 17, 0x7FFF_FFFF).unwrap()); }
                            (true, false) => { em.buf.emit(a64::eor32_imm(17, 17, 0x8000_0000).unwrap()); }
                            _ => unreachable!(),
                        }
                        em.buf.emit(a64::fmov_s_from_w(dl, 16));
                        em.buf.emit(a64::fmov_s_from_w(dh, 17));
                    }
                })
            }
            (0b0100 | 0b0101, _) => {
                self.restore_vmla_scratch();
                self.save_hw_flags_to_w23();
                self.hw_nzcv_valid = false;
                let cmp_zero = ((op >> 16) & 0xF) == 0b0101;
                if !double {
                    if cmp_zero {
                        self.buf.emit(a64::fcmp_s_zero(rd));
                    } else {
                        self.buf.emit(a64::fcmp_s(rd, rm));
                    }
                } else {
                    self.buf.emit(a64::stp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                    self.emit_load_vfp_d(30, rd);
                    if cmp_zero {
                        self.buf.emit(a64::fcmp_d_zero(30));
                    } else {
                        self.emit_load_vfp_d(31, rm);
                        self.buf.emit(a64::fcmp_d(30, 31));
                    }
                    self.buf.emit(a64::ldp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                }
                self.buf.emit(a64::mrs_nzcv(16));
                self.buf.emit(a64::ldr64_uoff(17, 19, offsets::CTX_FPSCR));
                self.buf.emit(a64::ldr32_uoff(25, 17, 0));
                self.buf.emit(a64::and32_imm(25, 25, 0x0FFF_FFFF).unwrap());
                self.buf.emit(a64::orr32_reg(25, 25, 16, Shift::Lsl, 0));
                self.buf.emit(a64::str32_uoff(25, 17, 0));
                true
            }
            (0b0111, true) => {
                // VCVT.F32.F64 / VCVT.F64.F32
                self.restore_vmla_scratch();
                let (vd, vm) = ((op >> 12) & 0xF, op & 0xF);
                let (d_bit, m_bit) = ((op & (1 << 22)) != 0, (op & (1 << 5)) != 0);
                self.buf.emit(a64::stp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                if double {
                    let sd = Self::sreg(vd, d_bit);
                    self.emit_load_vfp_d(30, rm);
                    if sd >= 30 {
                        self.buf.emit(a64::fcvt_s_from_d(30, 30));
                        let slot = offsets::SCRATCH_FP as u16 + ((sd - 30) as u16) * 4;
                        self.buf.emit(a64::str_s_uoff(30, 19, slot));
                    } else {
                        self.buf.emit(a64::fcvt_s_from_d(sd, 30));
                    }
                } else {
                    let sm = Self::sreg(vm, m_bit);
                    let dd = Self::dreg(vd, d_bit);
                    if sm >= 30 {
                        let slot = offsets::SCRATCH_FP as u16 + ((sm - 30) as u16) * 4;
                        self.buf.emit(a64::ldr_s_uoff(30, 19, slot));
                        self.buf.emit(a64::fcvt_d_from_s(30, 30));
                    } else {
                        self.buf.emit(a64::fcvt_d_from_s(30, sm));
                    }
                    self.emit_store_vfp_d(dd, 30);
                }
                self.buf.emit(a64::ldp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                true
            }
            (0b1000, _) => {
                // VCVT from integer (`top` == signed)
                let src = Self::sreg(op & 0xF, (op & (1 << 5)) != 0);
                if !double {
                    if top {
                        self.buf.emit(a64::scvtf_s_asimd(rd, src));
                    } else {
                        self.buf.emit(a64::ucvtf_s_asimd(rd, src));
                    }
                } else {
                    self.restore_vmla_scratch();
                    self.buf.emit(a64::fmov_w_from_s(16, src));
                    self.buf.emit(a64::stp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                    if top {
                        self.buf.emit(a64::scvtf_d_from_w(30, 16));
                    } else {
                        self.buf.emit(a64::ucvtf_d_from_w(30, 16));
                    }
                    self.emit_store_vfp_d(rd, 30);
                    self.buf.emit(a64::ldp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                }
                true
            }
            (0b1100 | 0b1101, round_zero) => {
                // VCVT (round toward zero) / VCVTR (round using FPSCR.RMode) to integer
                let signed = ((op >> 16) & 1) != 0;
                let dst = Self::sreg((op >> 12) & 0xF, (op & (1 << 22)) != 0);
                if !double {
                    let src = if !round_zero {
                        self.buf.emit(a64::frinti_s(dst, rm));
                        dst
                    } else {
                        rm
                    };
                    if signed {
                        self.buf.emit(a64::fcvtzs_s_asimd(dst, src));
                    } else {
                        self.buf.emit(a64::fcvtzu_s_asimd(dst, src));
                    }
                } else {
                    self.restore_vmla_scratch();
                    self.buf.emit(a64::stp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                    self.emit_load_vfp_d(30, rm);
                    if !round_zero {
                        self.buf.emit(a64::frinti_d(30, 30));
                    }
                    if signed {
                        self.buf.emit(a64::fcvtzs_w_from_d(16, 30));
                    } else {
                        self.buf.emit(a64::fcvtzu_w_from_d(16, 30));
                    }
                    self.buf.emit(a64::ldp_s_off(30, 31, 19, offsets::SCRATCH_FP));
                    self.buf.emit(a64::fmov_s_from_w(dst, 16));
                }
                true
            }
            _ => self.emit_interpret(a, op),
        }
    }

    fn vfp_register_transfer(&mut self, a: u32, op: u32) -> bool {
        let coproc = (op >> 8) & 0xF;
        let load = (op & (1 << 20)) != 0;
        let rt = (op >> 12) & 0xF;
        match (coproc, (op >> 21) & 7) {
            (10 | 11, 7) if ((op >> 16) & 0xF) == 1 => {
                self.restore_vmla_scratch();
                if !load {
                    // VMSR FPSCR, Rt — also sync hardware FPCR [25:22]!
                    let v = self.get_reg(rt, a.wrapping_add(8), 16);
                    self.buf.emit(a64::ldr64_uoff(17, 19, offsets::CTX_FPSCR));
                    self.buf.emit(a64::str32_uoff(v, 17, 0));
                    self.buf.emit(a64::mrs_fpcr(17));
                    self.buf.mov_imm32(25, 0x03C0_0000);
                    self.buf.emit(a64::bic64_reg(17, 17, 25, Shift::Lsl, 0));
                    self.buf.emit(a64::and32_reg(25, v, 25, Shift::Lsl, 0));
                    self.buf.emit(a64::orr64_reg(17, 17, 25, Shift::Lsl, 0));
                    self.buf.emit(a64::msr_fpcr(17));
                } else if rt == 15 {
                    // VMRS APSR_nzcv, FPSCR (`FMSTAT`)
                    self.buf.emit(a64::ldr64_uoff(17, 19, offsets::CTX_FPSCR));
                    self.buf.emit(a64::ldr32_uoff(16, 17, 0));
                    self.buf.emit(a64::and32_imm(23, 16, 0xF000_0000).unwrap());
                    self.buf.emit(a64::msr_nzcv(23));
                    self.hw_nzcv_valid = true;
                } else {
                    self.buf.emit(a64::ldr64_uoff(17, 19, offsets::CTX_FPSCR));
                    self.buf.emit(a64::ldr32_uoff(rt as u8, 17, 0));
                }
                true
            }
            (10 | 11, 0) | (11, 1) if rt != 15 => {
                let sn = Self::sreg(
                    (op >> 16) & 0xF,
                    (coproc == 11 && ((op >> 21) & 7) == 1) || (op & (1 << 7)) != 0,
                );
                if load {
                    self.buf.emit(a64::fmov_w_from_s(rt as u8, sn));
                } else {
                    self.buf.emit(a64::fmov_s_from_w(sn, rt as u8));
                }
                true
            }
            _ => self.emit_interpret(a, op),
        }
    }

    fn vfp_load_store(&mut self, a: u32, op: u32) -> bool {
        let coproc = (op >> 8) & 0xF;
        if coproc != 10 && coproc != 11 {
            return self.emit_interpret(a, op);
        }
        let double = coproc == 11;
        if double || !matches!(self.options.memory_mode, MemoryMode::Fastmem { .. }) {
            self.restore_vmla_scratch();
        }
        if ((op >> 21) & 0x7F) == 0b110_0010 {
            return self.vfp_move_pair(a, op, double);
        }
        let load = (op & (1 << 20)) != 0;
        let pre = (op & (1 << 24)) != 0;
        let up = (op & (1 << 23)) != 0;
        let writeback = (op & (1 << 21)) != 0;
        let rn = (op >> 16) & 0xF;
        if writeback && rn == 15 {
            return self.emit_interpret(a, op);
        }
        let imm8 = op & 0xFF;
        let offset = imm8 * 4;
        let (vd, d_bit) = ((op >> 12) & 0xF, (op & (1 << 22)) != 0);
        let first = if double { Self::dreg(vd, d_bit) as u32 } else { Self::sreg(vd, d_bit) as u32 };
        let is_single_mem = pre && !writeback;
        // L3: VLDM/VSTM with imm8 == 0 (or double && imm8 <= 1) routes to interpreter fallback.
        if !is_single_mem && (imm8 == 0 || (double && imm8 <= 1)) {
            return self.emit_interpret(a, op);
        }
        let count = if is_single_mem {
            1
        } else if double {
            imm8 / 2
        } else {
            imm8
        };

        // PC-relative `.text` float/double literal pool folding (`VLDR Sd/Dd, [PC, ±#imm]`):
        if self.options.fold_text_literals && load && rn == 15 && pre && !writeback {
            let lit = if up {
                a.wrapping_add(8).wrapping_add(offset)
            } else {
                a.wrapping_add(8).wrapping_sub(offset)
            };
            let bytes = if double { 8u32 } else { 4u32 };
            if lit >= self.text.base
                && lit.checked_add(bytes).is_some_and(|end| end <= self.text.end())
            {
                if !double {
                    if let Some(bits) = self.text.read32(lit) {
                        self.folded_spans.push((lit, lit.saturating_add(4)));
                        let sd = first as u8;
                        if bits == 0 {
                            self.buf.emit(a64::fmov_s_from_w(sd, ZR));
                        } else {
                            self.buf.mov_imm32(16, bits);
                            self.buf.emit(a64::fmov_s_from_w(sd, 16));
                        }
                        return true;
                    }
                } else if let (Some(lo), Some(hi)) = (
                    self.text.read32(lit),
                    lit.checked_add(4).and_then(|next| self.text.read32(next)),
                ) {
                    self.folded_spans.push((lit, lit.saturating_add(8)));
                    let s_lo = ((first * 2) & 31) as u8;
                    let s_hi = ((first * 2 + 1) & 31) as u8;
                    if lo == 0 {
                        self.buf.emit(a64::fmov_s_from_w(s_lo, ZR));
                    } else {
                        self.buf.mov_imm32(16, lo);
                        self.buf.emit(a64::fmov_s_from_w(s_lo, 16));
                    }
                    if hi == 0 {
                        self.buf.emit(a64::fmov_s_from_w(s_hi, ZR));
                    } else {
                        self.buf.mov_imm32(16, hi);
                        self.buf.emit(a64::fmov_s_from_w(s_hi, 16));
                    }
                    return true;
                }
            }
        }

        let base_reg = self.get_reg(rn, a.wrapping_add(8), 25);
        let p_delta = match (up, pre && !writeback) {
            (true, true) => offset,
            (true, false) => 0,
            (false, _) => offset.wrapping_neg(),
        };
        self.buf.add_const32(27, base_reg, p_delta, 16);

        let start = self.cold_span_words.len();
        for i in 0..count {
            if double {
                self.cold_span_words.push(SpanWord::Vfp((((first + i) * 2) & 31) as u8));
                self.cold_span_words.push(SpanWord::Vfp((((first + i) * 2 + 1) & 31) as u8));
            } else {
                self.cold_span_words.push(SpanWord::Vfp(((first + i) & 31) as u8));
            }
        }
        self.emit_words_span(load, start);

        if writeback {
            let fin_delta = if up { offset } else { offset.wrapping_neg() };
            self.buf.add_const32(rn as u8, 27, fin_delta.wrapping_sub(p_delta), 16);
        }
        true
    }

    fn vfp_move_pair(&mut self, a: u32, op: u32, double: bool) -> bool {
        let load = (op & (1 << 20)) != 0;
        let rt = (op >> 12) & 0xF;
        let rt2 = (op >> 16) & 0xF;
        if rt == 15 || rt2 == 15 {
            return self.emit_interpret(a, op);
        }
        let (vm, m_bit) = (op & 0xF, (op & (1 << 5)) != 0);
        let (low, high) = if double {
            let dm = Self::dreg(vm, m_bit);
            ((dm * 2) & 31, (dm * 2 + 1) & 31)
        } else {
            let sm = Self::sreg(vm, m_bit);
            (sm, (sm + 1) & 31)
        };
        if load {
            self.buf.emit(a64::fmov_w_from_s(rt as u8, low));
            self.buf.emit(a64::fmov_w_from_s(rt2 as u8, high));
        } else {
            self.buf.emit(a64::fmov_s_from_w(low, rt as u8));
            self.buf.emit(a64::fmov_s_from_w(high, rt2 as u8));
        }
        true
    }

    // -----------------------------------------------------------------------
    // Thumb-1 Instruction Lowering
    // -----------------------------------------------------------------------

    fn lower_thumb(&mut self, a: u32, op: u32, second: u32) -> bool {
        self.restore_vmla_scratch();
        match op >> 13 {
            0b000 if ((op >> 11) & 3) == 0b11 => {
                // ADD / SUB 3-reg or 3-bit imm
                let field = ((op >> 6) & 7) as u8;
                let rn = ((op >> 3) & 7) as u8;
                let rd = (op & 7) as u8;
                let sub = (op & (1 << 9)) != 0;
                if (op & (1 << 10)) != 0 {
                    if sub {
                        self.buf.emit(a64::subs32_imm(rd, rn, field as u16, false));
                    } else {
                        self.buf.emit(a64::adds32_imm(rd, rn, field as u16, false));
                    }
                } else if sub {
                    self.buf.emit(a64::subs32_reg(rd, rn, field, Shift::Lsl, 0));
                } else {
                    self.buf.emit(a64::adds32_reg(rd, rn, field, Shift::Lsl, 0));
                }
                self.hw_nzcv_valid = true;
                true
            }
            0b000 => {
                // LSL / LSR / ASR imm5
                let amount = ((op >> 6) & 0x1F) as u8;
                let rm = ((op >> 3) & 7) as u8;
                let rd = (op & 7) as u8;
                let carry = match ((op >> 11) & 3, amount) {
                    (0, 0) => {
                        if rd != rm {
                            self.buf.emit(a64::mov32(rd, rm));
                        }
                        None
                    }
                    (0, n) => {
                        self.buf.emit(a64::ubfx32(25, rm, 32 - n, 1));
                        self.buf.emit(a64::lsl32_imm(rd, rm, n));
                        Some(25)
                    }
                    (1, 0) => {
                        self.buf.emit(a64::lsr32_imm(25, rm, 31));
                        self.buf.mov_imm32(rd, 0);
                        Some(25)
                    }
                    (1, n) => {
                        self.buf.emit(a64::ubfx32(25, rm, n - 1, 1));
                        self.buf.emit(a64::lsr32_imm(rd, rm, n));
                        Some(25)
                    }
                    (_, 0) => {
                        self.buf.emit(a64::lsr32_imm(25, rm, 31));
                        self.buf.emit(a64::asr32_imm(rd, rm, 31));
                        Some(25)
                    }
                    (_, n) => {
                        self.buf.emit(a64::ubfx32(25, rm, n - 1, 1));
                        self.buf.emit(a64::asr32_imm(rd, rm, n));
                        Some(25)
                    }
                };
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::ands32_reg(ZR, rd, rd, Shift::Lsl, 0));
                self.update_logical_flags(carry);
                true
            }
            0b001 => {
                // MOV / CMP / ADD / SUB imm8
                let rd = ((op >> 8) & 7) as u8;
                let imm = (op & 0xFF) as u16;
                match (op >> 11) & 3 {
                    0 => {
                        self.save_hw_flags_to_w23();
                        self.buf.mov_imm32(rd, imm as u32);
                        self.buf.emit(a64::ands32_reg(ZR, rd, rd, Shift::Lsl, 0));
                        self.update_logical_flags(None);
                    }
                    1 => {
                        self.buf.emit(a64::subs32_imm(ZR, rd, imm, false));
                        self.hw_nzcv_valid = true;
                    }
                    2 => {
                        self.buf.emit(a64::adds32_imm(rd, rd, imm, false));
                        self.hw_nzcv_valid = true;
                    }
                    _ => {
                        self.buf.emit(a64::subs32_imm(rd, rd, imm, false));
                        self.hw_nzcv_valid = true;
                    }
                }
                true
            }
            0b010 if (op & (1 << 12)) != 0 => {
                // Reg-offset load/store
                let rd = (op & 7) as u8;
                let rb = ((op >> 3) & 7) as u8;
                let ro = ((op >> 6) & 7) as u8;
                self.buf.emit(a64::add32_reg(16, rb, ro, Shift::Lsl, 0));
                let signed = (op & (1 << 9)) != 0;
                match ((op >> 10) & 3, signed) {
                    (0, true) => self.emit_write16(rd),
                    (1, true) => self.emit_read8(rd, true),
                    (2, true) => self.emit_read16(rd, false),
                    (_, true) => self.emit_read16(rd, true),
                    (0, false) => self.emit_write32_gpr(rd),
                    (1, false) => self.emit_write8(rd),
                    (2, false) => self.emit_read32_gpr(rd),
                    (_, false) => self.emit_read8(rd, false),
                }
                true
            }
            0b010 if (op & (1 << 11)) != 0 => {
                // LDR Rd, [PC, #imm]
                let rd = ((op >> 8) & 7) as u8;
                let lit = (a.wrapping_add(4) & !3).wrapping_add((op & 0xFF) * 4);
                if self.options.fold_text_literals
                    && lit >= self.text.base
                    && lit.checked_add(4).is_some_and(|end| end <= self.text.end())
                {
                    if let Some(val) = self.text.read32(lit) {
                        self.folded_spans.push((lit, lit.saturating_add(4)));
                        self.buf.mov_imm32(rd, val);
                        return true;
                    }
                }
                self.buf.mov_imm32(16, lit);
                self.emit_read32_gpr(rd);
                true
            }
            0b010 if (op & (1 << 10)) != 0 => self.thumb_high_register(a, op),
            0b010 => self.thumb_alu(op),
            0b011 => {
                let rd = (op & 7) as u8;
                let rb = ((op >> 3) & 7) as u8;
                let byte = (op & (1 << 12)) != 0;
                let off = (((op >> 6) & 0x1F) * if byte { 1 } else { 4 }) as u16;
                self.buf.emit(a64::add32_imm(16, rb, off, false));
                match ((op & (1 << 11)) != 0, byte) {
                    (true, false) => self.emit_read32_gpr(rd),
                    (true, true) => self.emit_read8(rd, false),
                    (false, false) => self.emit_write32_gpr(rd),
                    (false, true) => self.emit_write8(rd),
                }
                true
            }
            0b100 if (op & (1 << 12)) != 0 => {
                let rd = ((op >> 8) & 7) as u8;
                let off = ((op & 0xFF) * 4) as u16;
                self.buf.emit(a64::add32_imm(16, 13, off, false));
                if (op & (1 << 11)) != 0 {
                    self.emit_read32_gpr(rd);
                } else {
                    self.emit_write32_gpr(rd);
                }
                true
            }
            0b100 => {
                let rd = (op & 7) as u8;
                let rb = ((op >> 3) & 7) as u8;
                let off = (((op >> 6) & 0x1F) * 2) as u16;
                self.buf.emit(a64::add32_imm(16, rb, off, false));
                if (op & (1 << 11)) != 0 {
                    self.emit_read16(rd, false);
                } else {
                    self.emit_write16(rd);
                }
                true
            }
            0b101 if (op & (1 << 12)) != 0 => self.thumb_misc(a, op),
            0b101 => {
                let rd = ((op >> 8) & 7) as u8;
                let off = (op & 0xFF) * 4;
                if (op & (1 << 11)) != 0 {
                    self.buf.emit(a64::add32_imm(rd, 13, off as u16, false));
                } else {
                    self.buf.mov_imm32(rd, (a.wrapping_add(4) & !3).wrapping_add(off));
                }
                true
            }
            0b110 if (op & (1 << 12)) != 0 => {
                match (op >> 8) & 0xF {
                    0xF => self.emit_svc(a.wrapping_add(2), op & 0xFF),
                    0xE => self.emit_interpret(a, op),
                    c => {
                        let s8 = (((op & 0xFF) << 24) as i32 >> 24) as u32;
                        let target = a.wrapping_add(4).wrapping_add(s8 << 1);
                        self.ensure_hw_flags();
                        if self.mode == Mode::Thumb && self.has_label(target) {
                            let p = self.buf.emit(a64::nop());
                            self.local_patches.push(LocalPatch { at_word: p, target_label: target, cond: Some(c as u8) });
                        } else {
                            let skip = self.buf.emit(a64::nop());
                            let _ = self.emit_jump(target, true);
                            let end = self.buf.pos();
                            self.buf.patch(skip, a64::b_cond(cond::invert(c as u8), end as i32 - skip as i32));
                        }
                        true
                    }
                }
            }
            0b110 => {
                // LDMIA / STMIA
                let rb = ((op >> 8) & 7) as u8;
                let list = op & 0xFF;
                if list == 0 {
                    self.buf.emit(a64::add32_imm(rb, rb, 0x40, false));
                    return true;
                }
                let load = (op & (1 << 11)) != 0;
                let span = list.count_ones() * 4;
                self.buf.emit(a64::mov32(27, rb));
                let start = self.cold_span_words.len();
                for r in 0..8u32 {
                    if (list & (1 << r)) != 0 {
                        self.cold_span_words.push(SpanWord::Gpr(r as u8));
                    }
                }
                self.emit_words_span(load, start);
                if !(load && (list & (1 << rb)) != 0) {
                    self.buf.emit(a64::add32_imm(rb, 27, span as u16, false));
                }
                true
            }
            _ => match op >> 11 {
                0b11100 => {
                    let s11 = (((op & 0x7FF) << 21) as i32 >> 21) as u32;
                    self.emit_jump(a.wrapping_add(4).wrapping_add(s11 << 1), true)
                }
                0b11110 if matches!(second >> 11, 0b11111 | 0b11101) => {
                    let high = ((((op & 0x7FF) << 21) as i32 >> 21) << 12) as u32;
                    let pc4 = a.wrapping_add(4);
                    let target = pc4.wrapping_add(high).wrapping_add((second & 0x7FF) << 1);
                    if (second >> 11) == 0b11111 {
                        self.emit_call(pc4 | 1, target, true)
                    } else {
                        self.emit_call(pc4 | 1, target & !3, false)
                    }
                }
                _ => self.emit_interpret(a, op),
            },
        }
    }

    fn thumb_alu(&mut self, op: u32) -> bool {
        let rd = (op & 7) as u8;
        let rs = ((op >> 3) & 7) as u8;
        match (op >> 6) & 0xF {
            0x0 => {
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::ands32_reg(rd, rd, rs, Shift::Lsl, 0));
                self.update_logical_flags(None);
            }
            0x1 => {
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::eor32_reg(rd, rd, rs, Shift::Lsl, 0));
                self.buf.emit(a64::ands32_reg(ZR, rd, rd, Shift::Lsl, 0));
                self.update_logical_flags(None);
            }
            kind @ (0x2 | 0x3 | 0x4 | 0x7) => {
                self.ensure_hw_flags();
                self.buf.emit(a64::mov32(16, rd));
                self.buf.emit(a64::mov32(17, rs));
                let stub = match kind {
                    0x2 => StubId::ShiftLslC,
                    0x3 => StubId::ShiftLsrC,
                    0x4 => StubId::ShiftAsrC,
                    _ => StubId::ShiftRorC,
                };
                self.stub_call_raw(stub);
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::mov32(rd, 16));
                self.buf.emit(a64::ands32_reg(ZR, rd, rd, Shift::Lsl, 0));
                self.update_logical_flags(Some(25));
            }
            0x5 => {
                self.ensure_hw_flags();
                self.buf.emit(a64::adcs32(rd, rd, rs));
                self.hw_nzcv_valid = true;
            }
            0x6 => {
                self.ensure_hw_flags();
                self.buf.emit(a64::sbcs32(rd, rd, rs));
                self.hw_nzcv_valid = true;
            }
            0x8 => {
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::ands32_reg(ZR, rd, rs, Shift::Lsl, 0));
                self.update_logical_flags(None);
            }
            0x9 => {
                self.buf.emit(a64::subs32_reg(rd, ZR, rs, Shift::Lsl, 0));
                self.hw_nzcv_valid = true;
            }
            0xA => {
                self.buf.emit(a64::subs32_reg(ZR, rd, rs, Shift::Lsl, 0));
                self.hw_nzcv_valid = true;
            }
            0xB => {
                self.buf.emit(a64::adds32_reg(ZR, rd, rs, Shift::Lsl, 0));
                self.hw_nzcv_valid = true;
            }
            0xC => {
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::orr32_reg(rd, rd, rs, Shift::Lsl, 0));
                self.buf.emit(a64::ands32_reg(ZR, rd, rd, Shift::Lsl, 0));
                self.update_logical_flags(None);
            }
            0xD => {
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::mul32(rd, rd, rs));
                self.buf.emit(a64::ands32_reg(ZR, rd, rd, Shift::Lsl, 0));
                self.update_logical_flags(None);
            }
            0xE => {
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::bics32_reg(rd, rd, rs, Shift::Lsl, 0));
                self.update_logical_flags(None);
            }
            _ => {
                self.save_hw_flags_to_w23();
                self.buf.emit(a64::mvn32(rd, rs));
                self.buf.emit(a64::ands32_reg(ZR, rd, rd, Shift::Lsl, 0));
                self.update_logical_flags(None);
            }
        }
        true
    }

    fn thumb_high_register(&mut self, a: u32, op: u32) -> bool {
        let rd = (op & 7) | ((op >> 4) & 8);
        let rs = (op >> 3) & 0xF;
        let pc4 = a.wrapping_add(4);
        let src = self.get_reg(rs, pc4, 16);
        match (op >> 8) & 3 {
            0 if rd == 15 => {
                let d_val = self.get_reg(rd, pc4, 17);
                self.buf.emit(a64::add32_reg(15, d_val, src, Shift::Lsl, 0));
                self.buf.emit(a64::and32_imm(15, 15, !1u32).unwrap());
                self.stub_jump(StubId::IndirectJump);
                false
            }
            0 => {
                self.buf.emit(a64::add32_reg(rd as u8, rd as u8, src, Shift::Lsl, 0));
                true
            }
            1 => {
                let d_val = self.get_reg(rd, pc4, 17);
                self.buf.emit(a64::subs32_reg(ZR, d_val, src, Shift::Lsl, 0));
                self.hw_nzcv_valid = true;
                true
            }
            2 if rd == 15 && rs == 14 => {
                if !self.options.verify_return_pc {
                    self.ensure_hw_flags();
                    self.buf.emit(a64::ldp64_post(29, 30, SP, 16));
                    self.buf.emit(a64::ret());
                } else {
                    self.buf.emit(a64::and32_imm(15, 14, !1u32).unwrap());
                    self.emit_epilogue_jump();
                }
                false
            }
            2 if rd == 15 => {
                self.buf.emit(a64::and32_imm(15, src, !1u32).unwrap());
                self.stub_jump(StubId::IndirectJump);
                false
            }
            2 => {
                if rd as u8 != src {
                    self.buf.emit(a64::mov32(rd as u8, src));
                }
                true
            }
            _ if (op & (1 << 7)) != 0 => {
                // Thumb BLX Rm
                self.ensure_hw_flags();
                if src != 16 {
                    self.buf.emit(a64::mov32(16, src));
                }
                let next = a.wrapping_add(2);
                self.buf.mov_imm32(14, next | 1);
                self.buf.emit(a64::and32_imm(17, 16, 1).unwrap());
                self.buf.emit(a64::strb_uoff(17, 19, offsets::CTX_THUMB));
                self.buf.emit(a64::and32_imm(15, 16, !3u32).unwrap());
                self.buf.emit(a64::cbz32(17, 2));
                self.buf.emit(a64::and32_imm(15, 16, !1u32).unwrap());

                self.buf.emit(a64::lsr32_imm(17, 24, 11));
                let j_ok = self.buf.emit(a64::nop());
                self.buf.mov_imm32(28, EXIT_UNWIND);
                self.emit_epilogue_jump();
                let ok_pos = self.buf.pos();
                self.buf.patch(j_ok, a64::cbz32(17, ok_pos as i32 - j_ok as i32));
                self.buf.emit(a64::add32_imm(24, 24, 1, false));

                self.stub_call(StubId::IndirectCall);
                self.hw_nzcv_valid = true;
                self.buf.emit(a64::sub32_imm(24, 24, 1, false));
                self.emit_post_call_guard(next | 1, true, false);
                if !self.options.verify_return_pc {
                    self.buf.mov_imm32(16, 1);
                    self.buf.emit(a64::strb_uoff(16, 19, offsets::CTX_THUMB));
                }
                true
            }
            _ if rs == 14 => self.emit_return_to_reg(14),
            _ => self.emit_jump_to_reg(src),
        }
    }

    fn thumb_misc(&mut self, a: u32, op: u32) -> bool {
        let rd = (op & 7) as u8;
        let rm = ((op >> 3) & 7) as u8;
        match (op >> 8) & 0xF {
            0b0000 => {
                let off = ((op & 0x7F) * 4) as u16;
                if (op & (1 << 7)) != 0 {
                    self.buf.emit(a64::sub32_imm(13, 13, off, false));
                } else {
                    self.buf.emit(a64::add32_imm(13, 13, off, false));
                }
                true
            }
            0b0010 => {
                match (op >> 6) & 3 {
                    0 => { self.buf.emit(a64::sxth32(rd, rm)); }
                    1 => { self.buf.emit(a64::sxtb32(rd, rm)); }
                    2 => { self.buf.emit(a64::uxth32(rd, rm)); }
                    _ => { self.buf.emit(a64::uxtb32(rd, rm)); }
                }
                true
            }
            0b1010 => {
                match (op >> 6) & 3 {
                    0 => { self.buf.emit(a64::rev32(rd, rm)); }
                    1 => { self.buf.emit(a64::rev16_32(rd, rm)); }
                    3 => {
                        self.buf.emit(a64::rev16_32(16, rm));
                        self.buf.emit(a64::sxth32(rd, 16));
                    }
                    _ => return self.emit_interpret(a, op),
                }
                true
            }
            0b0110 | 0b1111 => true,
            0b0100 | 0b0101 | 0b1100 | 0b1101 => {
                let list = op & 0xFF;
                let extra = (op & (1 << 8)) != 0;
                let count = list.count_ones() + (extra as u32);
                if count == 0 {
                    return self.emit_interpret(a, op);
                }
                let start = self.cold_span_words.len();
                for r in 0..8u32 {
                    if (list & (1 << r)) != 0 {
                        self.cold_span_words.push(SpanWord::Gpr(r as u8));
                    }
                }
                if (op & (1 << 11)) != 0 {
                    // POP
                    self.buf.emit(a64::mov32(27, 13));
                    if extra {
                        self.cold_span_words.push(SpanWord::Gpr(15));
                    }
                    self.emit_words_span(true, start);
                    self.buf.emit(a64::add32_imm(13, 27, (count * 4) as u16, false));
                    if extra {
                        return self.emit_return_to_reg(15);
                    }
                } else {
                    // PUSH
                    self.buf.emit(a64::sub32_imm(27, 13, (count * 4) as u16, false));
                    if extra {
                        self.cold_span_words.push(SpanWord::Gpr(14));
                    }
                    self.emit_words_span(false, start);
                    self.buf.emit(a64::mov32(13, 27));
                }
                true
            }
            _ => self.emit_interpret(a, op),
        }
    }
}

#[derive(Clone, Copy)]
enum SpanWord {
    Gpr(u8),
    Const(u32),
    Vfp(u8),
}

// Keep unused warning quiet on helper re-exports
const _: fn(u32, u32) -> discover::Instruction = decode_arm;

#[cfg(test)]
mod size_tests {
    use super::*;

    struct TestCompiled {
        buf: CodeBuf,
        relocs: Vec<Reloc>,
    }

    fn compile_arm_snippet(arm_insns: &[u32]) -> TestCompiled {
        compile_arm_snippet_with_opts(arm_insns, CompileOptions::default())
    }

    fn compile_arm_snippet_with_opts(arm_insns: &[u32], options: CompileOptions) -> TestCompiled {
        let base = 0x0010_0000u32;
        let bytes: Vec<u8> = arm_insns.iter().flat_map(|w| w.to_le_bytes()).collect();
        let text = Segment { base, bytes };
        let text_len = text.bytes.len();
        let program = Program {
            text,
            seeds: Vec::new(),
            slots: None,
        };
        let instructions: Vec<u32> = (0..arm_insns.len()).map(|i| base + (i as u32) * 4).collect();
        let func = DedupFunc {
            entry: base,
            mode: Mode::Arm,
            instructions,
            labels: vec![base],
        };
        let mut known = AddrBitSet::new(base, text_len);
        known.insert(key(base, Mode::Arm));
        known.finalize();
        let leaves = AddrBitSet::empty();
        let pure_returns = AddrBitSet::empty();
        let mut scratch = ChunkScratch::default();
        let mut out = ChunkOut::with_capacity(1);
        compile_one_function(
            &program.text,
            &known,
            &leaves,
            &pure_returns,
            &func,
            Some(0),
            options,
            &mut scratch,
            &mut out,
        );
        TestCompiled {
            buf: CodeBuf { words: out.words },
            relocs: out.relocs,
        }
    }

    #[test]
    fn deferred_mrs_nzcv_eliminates_dead_flushes() {
        // ADDS r0, r0, r1; ADCS r2, r2, r3; SUBS r4, r4, #1; CMP r4, #0; BX lr
        let cf = compile_arm_snippet(&[
            0xE090_0001, // ADDS r0, r0, r1
            0xE0B2_2003, // ADCS r2, r2, r3
            0xE254_4001, // SUBS r4, r4, #1
            0xE354_0000, // CMP  r4, #0
            0xE12F_FF1E, // BX   lr
        ]);
        let mrs_count = cf.buf.words.iter().filter(|&&w| w == a64::mrs_nzcv(23)).count();
        let msr_count = cf.buf.words.iter().filter(|&&w| w == a64::msr_nzcv(23)).count();
        assert_eq!(mrs_count, 0, "expected 0 mrs x23, nzcv with live hw NZCV, got {mrs_count}");
        assert_eq!(msr_count, 0, "expected 0 msr nzcv, x23 across ADDS->ADCS, got {msr_count}");
    }

    #[test]
    fn giant_function_cold_mem_islands_respect_tbnz_range() {
        // CMP r0, r1 followed by 2500 LDR r2, [r3] (>17,500 A64 words > ±8,192 tbnz range!) + BX lr.
        let mut code = Vec::with_capacity(2502);
        code.push(0xE150_0001); // CMP r0, r1
        code.extend(std::iter::repeat_n(0xE593_2000, 2500)); // LDR r2, [r3, #0]
        code.push(0xE12F_FF1E); // BX lr
        let cf = compile_arm_snippet(&code);
        let mrs_count = cf.buf.words.iter().filter(|&&w| w == a64::mrs_nzcv(23)).count();
        assert_eq!(mrs_count, 0, "expected 0 mrs x23, nzcv with live hw NZCV, got {mrs_count}");
    }

    #[test]
    fn giant_ldrb_run_before_ldr_respects_tbnz_range() {
        // BUG A64-1 regression: >2,100 cbz-only byte accesses (`LDRB`/`STRB`, `tbnz_patch: None`)
        // preceding a `tbnz`-bearing 32-bit `LDR`/`STR` must never push the `tbnz` stub past ±32 KiB.
        let mut code1 = vec![0xE5D3_2000; 2800]; // LDRB r2, [r3, #0]
        code1.push(0xE593_2000); // LDR r2, [r3, #0]
        code1.push(0xE12F_FF1E); // BX lr
        let cf1 = compile_arm_snippet(&code1);
        assert!(!cf1.buf.words.is_empty());

        let mut code2 = Vec::with_capacity(2103);
        code2.push(0xE150_0001); // CMP r0, r1
        code2.extend(std::iter::repeat_n(0xE5D3_2000, 2100)); // LDRB r2, [r3, #0]
        code2.push(0xE593_2000); // LDR r2, [r3, #0]
        code2.push(0xE12F_FF1E); // BX lr
        let cf2 = compile_arm_snippet(&code2);
        let mrs_count = cf2.buf.words.iter().filter(|&&w| w == a64::mrs_nzcv(23)).count();
        assert_eq!(mrs_count, 0, "expected 0 mrs x23, nzcv with live hw NZCV, got {mrs_count}");
    }

    #[test]
    fn words_span_coalesces_ldp_stp_safely() {
        let cf = compile_arm_snippet(&[
            0xE92D_40F0, // STMFD sp!, {r4-r7, lr}
            0xED2D_8B08, // VPUSH {d8-d11} (s16..s23)
            0xECBD_8B08, // VPOP  {d8-d11}
            0xE8BD_80F0, // LDMFD sp!, {r4-r7, pc}
        ]);
        assert!(cf.buf.words.contains(&a64::stp32_off(4, 5, 17, 0)));
        assert!(cf.buf.words.contains(&a64::stp32_off(6, 7, 17, 8)));
        assert!(cf.buf.words.contains(&a64::stp_s_off(16, 17, 17, 0)));
        assert!(cf.buf.words.contains(&a64::ldp_s_off(16, 17, 17, 0)));
        assert!(cf.buf.words.contains(&a64::ldp32_off(4, 5, 17, 0)));
        assert!(cf.buf.words.contains(&a64::ldp32_off(6, 7, 17, 8)));
        // Ensure zero ldp instructions with duplicate target registers (ARMv8 UNPREDICTABLE).
        for &w in &cf.buf.words {
            let is_ldp_off = (w & 0x3BC0_0000) == 0x2940_0000;
            if is_ldp_off {
                let rt1 = w & 31;
                let rt2 = (w >> 10) & 31;
                assert_ne!(rt1, rt2, "found illegal ldp with duplicate target reg w{rt1}/s{rt1}");
            }
        }
    }

    #[test]
    fn fastmem_unmasked_and_no_budget_checks() {
        let cf_default = compile_arm_snippet(&[
            0xE593_2000, // LDR r2, [r3, #0]
            0xE12F_FF1E, // BX lr
        ]);
        assert!(
            cf_default
                .buf
                .words
                .iter()
                .any(|&w| w == a64::sub64_imm(22, 22, 2, false)),
            "default mode must emit 64-bit budget decrement sub x22, x22, #2"
        );
        assert!(
            cf_default
                .buf
                .words
                .iter()
                .any(|&w| (w & 0xFFF8_001F) == a64::tbnz(22, 63, 0)),
            "default mode must emit tbnz x22, #63 budget check"
        );

        let opts = CompileOptions {
            memory_mode: MemoryMode::Fastmem { mask: None },
            emit_budget_checks: false,
            ..CompileOptions::default()
        };
        let cf = compile_arm_snippet_with_opts(
            &[
                0xE593_2000, // LDR r2, [r3, #0]
                0xE12F_FF1E, // BX lr
            ],
            opts,
        );
        let ldr_fastmem_count = cf
            .buf
            .words
            .iter()
            .filter(|&&w| w == a64::ldr32_reg_uxtw(2, 20, 3))
            .count();
        assert_eq!(ldr_fastmem_count, 1, "expected single ldr w2, [x20, w3, uxtw]");
        assert!(
            !cf.buf.words.iter().any(|&w| w == a64::ldr64_reg_lsl3(17, 20, 17)),
            "fastmem must not emit page-table lookup"
        );
        assert!(
            !cf.buf.words.iter().any(|&w| (w & 0xFF00_001F) == a64::cbz64(17, 0)),
            "fastmem unmasked must not emit null-page check"
        );
        assert!(
            !cf.buf.words.iter().any(|&w| (w & 0x7F00_0000) == 0x3700_0000),
            "fastmem unmasked must not emit page-crossing tbnz check"
        );
        assert!(cf.relocs.is_empty(), "fastmem unmasked must emit zero cold stubs");
        assert!(
            !cf.buf.words.iter().any(|&w| w == a64::sub64_imm(22, 22, 2, false)),
            "emit_budget_checks: false must remove 64-bit budget decrement"
        );
    }

    #[test]
    fn bench_kernels_a64_codegen_invariants() {
        let turbo = CompileOptions {
            target: HostArch::AArch64,
            emit_vfp_vectors: false,
            memory_mode: MemoryMode::Fastmem { mask: None },
            emit_budget_checks: false,
            verify_return_pc: false,
            emit_stale_checks: false,
            ..CompileOptions::default()
        };

        // ALU loop: EOR r3, r3, r3, LSR #13; MUL r1, r3, r2; EOR r3, r0, r1, LSL #5; ADD r3, r1, r3; SUBS r0, r0, #1; BNE loop
        let alu_cf = compile_arm_snippet_with_opts(
            &[
                0xE023_36A3, // eor r3, r3, r3, lsr #13
                0xE001_0293, // mul r1, r3, r2
                0xE020_3281, // eor r3, r0, r1, lsl #5
                0xE081_3003, // add r3, r1, r3
                0xE250_0001, // subs r0, r0, #1
                0x1AFF_FFF9, // bne loop
                0xE12F_FF1E, // bx lr
            ],
            turbo,
        );
        assert!(alu_cf.buf.words.contains(&a64::eor32_reg(3, 3, 3, Shift::Lsr, 13)));
        assert!(alu_cf.buf.words.contains(&a64::eor32_reg(3, 0, 1, Shift::Lsl, 5)));
        assert!(alu_cf.buf.words.contains(&a64::subs32_imm(0, 0, 1, false)));
        assert!(!alu_cf.buf.words.contains(&a64::mrs_nzcv(23)));
        assert!(!alu_cf.buf.words.contains(&a64::msr_nzcv(23)));

        // Mem stride loop: LDR r6, [r4], #4; ADD r3, r3, r6; SUBS r5, r5, #1; BNE loop
        let mem_cf = compile_arm_snippet_with_opts(
            &[
                0xE494_6004, // ldr r6, [r4], #4
                0xE083_3006, // add r3, r3, r6
                0xE255_5001, // subs r5, r5, #1
                0x1AFF_FFFB, // bne loop
                0xE12F_FF1E, // bx lr
            ],
            turbo,
        );
        assert!(mem_cf.buf.words.contains(&a64::ldr32_reg_uxtw(6, 20, 4)));
        assert!(mem_cf.buf.words.contains(&a64::add32_imm(4, 4, 4, false)));
        assert!(mem_cf.buf.words.contains(&a64::subs32_imm(5, 5, 1, false)));
        assert!(!mem_cf.buf.words.contains(&a64::mrs_nzcv(23)));
        assert!(!mem_cf.buf.words.contains(&a64::msr_nzcv(23)));

        // Matvec loop: 4x (VMUL + 3x VMLA) + 4x VADD + 4x VMOV + SUBS + BNE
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
        let mut mv = Vec::new();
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
        mv.push(0xE252_2001); // subs r2, r2, #1
        mv.push(0x1AFF_FFE5); // bne loop
        mv.push(0xE12F_FF1E); // bx lr
        let mv_cf = compile_arm_snippet_with_opts(&mv, turbo);
        let fmov_ws_count = mv_cf
            .buf
            .words
            .iter()
            .filter(|&&w| (w & 0xFFFF_FC00) == 0x1E26_0000 || (w & 0xFFFF_FC00) == 0x1E27_0000)
            .count();
        assert_eq!(fmov_ws_count, 0, "expected 0 FP<->INT fmov in matvec loop, got {fmov_ws_count}");
        assert_eq!(
            mv_cf.buf.words.iter().filter(|&&w| w == a64::stp_s_off(31, 30, 19, offsets::SCRATCH_FP)).count(),
            1
        );
        assert_eq!(
            mv_cf.buf.words.iter().filter(|&&w| w == a64::ldp_s_off(31, 30, 19, offsets::SCRATCH_FP)).count(),
            1
        );
        assert!(!mv_cf.buf.words.contains(&a64::mrs_nzcv(23)));

        // Direct recursive call check: single not-taken `cbnz w28, epilogue` unwind check & no `cmp w24, #2048`.
        let fib_cf = compile_arm_snippet_with_opts(
            &[
                0xE350_0001, // cmp r0, #1
                0xD12F_FF1E, // bxle lr
                0xE92D_4070, // push {r4-r6, lr}
                0xE240_0001, // sub r0, r0, #1
                0xEBFF_FFFA, // bl fib (self)
                0xE8BD_8070, // pop {r4-r6, pc}
            ],
            CompileOptions {
                target: HostArch::AArch64,
                memory_mode: MemoryMode::Fastmem { mask: None },
                emit_budget_checks: false,
                verify_return_pc: false,
                emit_stale_checks: false,
                ..CompileOptions::default()
            },
        );
        assert!(fib_cf.buf.words.contains(&a64::lsr32_imm(16, 24, 11)));
        assert!(!fib_cf.buf.words.contains(&a64::cmp32_imm(24, RECOMP_DEPTH_LIMIT)));
        assert!(fib_cf.buf.words.iter().any(|&w| (w & 0xFF00_001F) == a64::cbnz32(28, 0)));
        assert!(!fib_cf.buf.words.iter().any(|&w| (w & 0xFF00_001F) == a64::cbz32(28, 0)));
    }

    #[test]
    fn vmla_scratch_safety_boundaries() {
        let vmla = |sd: u32, sn: u32, sm: u32| -> u32 {
            0xEE00_0A00
                | ((sd & 1) << 22)
                | ((sn >> 1) << 16)
                | ((sd >> 1) << 12)
                | ((sn & 1) << 7)
                | ((sm & 1) << 5)
                | (sm >> 1)
        };
        // 1. VMLA inside VfpVectorRun (rd >= 8, >= 2 ops) saves/restores cleanly around run.
        let vec_cf = compile_arm_snippet(&[
            vmla(8, 0, 1),
            vmla(9, 2, 3),
            0xE12F_FF1E,
        ]);
        assert!(vec_cf.buf.words.iter().any(|&w| w == a64::stp_s_off(31, 30, 19, offsets::SCRATCH_FP)));
        assert!(vec_cf.buf.words.iter().any(|&w| w == a64::ldp_s_off(31, 30, 19, offsets::SCRATCH_FP)));

        // 2. Conditional VMLAEQ falls back to inline fmov (never touches vmla_scratch).
        let cond_vmla = vmla(0, 1, 2) & 0x0FFF_FFFF; // cond = EQ (0)
        let cond_cf = compile_arm_snippet(&[cond_vmla, 0xE12F_FF1E]);
        assert!(!cond_cf.buf.words.iter().any(|&w| (w & 0xFFC0_0000) == 0x2D00_0000));
        assert!(cond_cf.buf.words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E26_0000));

        // 3. VMLA followed by PageTable VLDR restores before cold stub check.
        let pt_cf = compile_arm_snippet(&[
            vmla(0, 1, 2),
            0xED90_2A00, // vldr s4, [r0, #0]
            0xE12F_FF1E,
        ]);
        let stp_pos = pt_cf.buf.words.iter().position(|&w| w == a64::stp_s_off(31, 30, 19, offsets::SCRATCH_FP)).unwrap();
        let ldp_pos = pt_cf.buf.words.iter().position(|&w| w == a64::ldp_s_off(31, 30, 19, offsets::SCRATCH_FP)).unwrap();
        assert!(stp_pos < ldp_pos);

        // 4. VMLA followed by VCMP/VMRS restores and emits no extra msr between VCMP and VMRS.
        let cmp_cf = compile_arm_snippet(&[
            vmla(0, 1, 2),
            0xEEB4_0A41, // vcmp.f32 s0, s2
            0xEEF1_FA10, // vmrs apsr_nzcv, fpscr
            0xE12F_FF1E,
        ]);
        assert!(cmp_cf.buf.words.contains(&a64::ldp_s_off(31, 30, 19, offsets::SCRATCH_FP)));
        let fcmp_pos = cmp_cf.buf.words.iter().position(|&w| w == a64::fcmp_s(0, 2)).unwrap();
        let vmrs_msr = cmp_cf.buf.words[fcmp_pos..].iter().filter(|&&w| w == a64::msr_nzcv(23)).count();
        assert_eq!(vmrs_msr, 1, "expected only VMRS's own msr nzcv, x23, got {vmrs_msr}");

        // 5. All 32 s regs used (`used_vfp_mask == u32::MAX`) falls back safely without touching SCRATCH_FP.
        let mut all32: Vec<u32> = (0u32..16).map(|i| vmla(i * 2, i * 2, i * 2 + 1)).collect();
        all32.push(0xE12F_FF1E);
        let full_cf = compile_arm_snippet_with_opts(
            &all32,
            CompileOptions {
                emit_vfp_vectors: false,
                ..CompileOptions::default()
            },
        );
        assert!(!full_cf.buf.words.is_empty());
        assert!(full_cf.buf.words.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1E26_0000));
    }

    #[test]
    fn logical_s_cold_stub_emits_msr_nzcv() {
        let cf = compile_arm_snippet(&[
            0xE3B0_0000, // movs r0, #0 (sets hw_nzcv_valid = false)
            0xE592_1000, // ldr r1, [r2, #0] (PageTable cold stub must msr nzcv, x23)
            0xE12F_FF1E,
        ]);
        let msr_count = cf.buf.words.iter().filter(|&&w| w == a64::msr_nzcv(23)).count();
        // 1 at BX lr + 1 at start of the PageTable cold stub.
        assert_eq!(msr_count, 2, "expected 2 msr nzcv, x23 (cold stub + bx lr), got {msr_count}");
    }
}
