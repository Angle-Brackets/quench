//! Direct ARMv6K + Thumb-1 + VFPv2 -> x86_64 Ahead-of-Time (AOT) compiler.
//!
//! Register allocation inside x86_64 AOT execution (`extern "sysv64"`):
//! - `rbx`:   `*mut ExecContext` (`offset 0` is `Arm32Context`, so `[rbx + CTX_R0 + i*4]` holds `r[0..15]`)
//! - `r12`:   `ctx.read_pages` (`*const *mut u8`) or `Fastmem` arena base (`*mut u8`)
//! - `r14d`:  `ctx.budget` (`i32`)
//! - `r15d`:  Packed guest `NZCV` in bits `[31:28]` (`N=31, Z=30, C=29, V=28`), bits `[27:0] == 0`
//! - `edi`:   Pinned guest `r0`
//! - `esi`:   Pinned guest `r1`
//! - `ebp`:   Pinned guest `r2`
//! - `r13d`:  Pinned guest `r3`
//! - `r9d`:   Pinned guest `r4`
//! - `r8d`:   Pinned guest `r13` (`sp`)
//! - `rax, rcx, rdx, r10, r11`: Scratch GPRs (caller-saved; `r10`/`r11` preserved across memory helpers)
//! - `xmm0..xmm2`: Scalar SSE2 float/double scratch (`vfp` array lives at `[rbx + CTX_VFP]`)
//! - `xmm3..xmm15`: Per-basic-block 13-slot VFP register cache (preserved across memory, `VfpToInt`, `VfpVector`, & `MediaParallel` stubs)
//! - `rsp`: 16-byte aligned inside every AOT function body (`sub rsp, 8` on entry, `add rsp, 8; ret` on exit).

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use crate::arch::arm32::abi::{offsets, EXIT_BUDGET, EXIT_SVC, EXIT_UNWIND};
use crate::arch::arm32::discover::{
    analyze, build_origins, decode_thumb, key, recompiles, Mode, Program, Segment,
};
use crate::arch::GuestArch;
use crate::backend::x64::{
    cc, AluOp, ShiftOp, X64Buf, R10, R11, R12, R13, R14, R15, R8, R9, RAX, RBP, RBX, RCX, RDI, RDX,
    RSI, RSP, XMM3,
};
use crate::backend::HostArch;
use crate::binary::{BinaryLayout, NO_ORIGIN};
use crate::runtime::{CompileOptions, CompiledImage, MemoryMode, MAX_OVERRIDES};

pub(crate) const VFP_BASE_XMM: u8 = XMM3;
pub(crate) const VFP_SLOTS: usize = 13;

mod mem_media;
mod vfp_thumb;

pub(crate) const RECOMP_DEPTH_LIMIT: u16 = 2048;

// ---------------------------------------------------------------------------
// Zero-Dependency Compile-Time Maps & BitSets
// ---------------------------------------------------------------------------

pub(crate) struct FxU32Map {
    keys: Vec<u32>,
    vals: Vec<u32>,
    mask: usize,
    len: usize,
    max_key_val: Option<u32>,
}

impl FxU32Map {
    pub(crate) const EMPTY: u32 = u32::MAX;

    pub(crate) fn with_capacity(cap: usize) -> Self {
        let slots = cap.saturating_mul(2).max(16).next_power_of_two();
        Self {
            keys: vec![Self::EMPTY; slots],
            vals: vec![0; slots],
            mask: slots - 1,
            len: 0,
            max_key_val: None,
        }
    }

    #[inline(always)]
    fn hash(k: u32) -> usize {
        k.wrapping_mul(0x9E37_79B1) as usize
    }

    fn grow(&mut self) {
        let new_slots = self.keys.len() * 2;
        let new_mask = new_slots - 1;
        let mut new_keys = vec![Self::EMPTY; new_slots];
        let mut new_vals = vec![0; new_slots];
        for (&k, &v) in self.keys.iter().zip(self.vals.iter()) {
            if k == Self::EMPTY {
                continue;
            }
            let mut idx = Self::hash(k) & new_mask;
            while new_keys[idx] != Self::EMPTY {
                idx = (idx + 1) & new_mask;
            }
            new_keys[idx] = k;
            new_vals[idx] = v;
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }

    #[inline]
    pub(crate) fn get(&self, k: u32) -> Option<u32> {
        if k == Self::EMPTY {
            return self.max_key_val;
        }
        let mut idx = Self::hash(k) & self.mask;
        loop {
            let cur = self.keys[idx];
            if cur == k {
                return Some(self.vals[idx]);
            }
            if cur == Self::EMPTY {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub(crate) fn contains(&self, k: u32) -> bool {
        self.get(k).is_some()
    }

    #[inline]
    pub(crate) fn insert(&mut self, k: u32, v: u32) {
        if k == Self::EMPTY {
            self.max_key_val = Some(v);
            return;
        }
        if (self.len + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let mut idx = Self::hash(k) & self.mask;
        loop {
            let cur = self.keys[idx];
            if cur == k {
                self.vals[idx] = v;
                return;
            }
            if cur == Self::EMPTY {
                self.keys[idx] = k;
                self.vals[idx] = v;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub(crate) fn insert_if_vacant(&mut self, k: u32, v: u32) {
        if k == Self::EMPTY {
            if self.max_key_val.is_none() {
                self.max_key_val = Some(v);
            }
            return;
        }
        if (self.len + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let mut idx = Self::hash(k) & self.mask;
        loop {
            let cur = self.keys[idx];
            if cur == k {
                return;
            }
            if cur == Self::EMPTY {
                self.keys[idx] = k;
                self.vals[idx] = v;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

pub(crate) struct AddrBitSet {
    base: u32,
    bit_len: usize,
    words: Vec<u64>,
    overflow: Vec<u32>,
}

impl AddrBitSet {
    pub(crate) fn for_segment(text: &Segment) -> Self {
        let bit_len = text.bytes.len().saturating_add(2);
        Self {
            base: text.base,
            bit_len,
            words: vec![0u64; bit_len.div_ceil(64).max(1)],
            overflow: Vec::new(),
        }
    }

    /// Zero-allocation bitset containing exactly one address key.
    pub(crate) fn single(addr: u32) -> Self {
        Self {
            base: addr,
            bit_len: 1,
            words: Vec::new(),
            overflow: Vec::new(),
        }
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, addr: u32) {
        if self.words.is_empty() && self.bit_len == 1 {
            if addr == self.base {
                return;
            }
            if !self.overflow.contains(&addr) {
                self.overflow.push(addr);
            }
            return;
        }
        if addr >= self.base {
            let off = (addr - self.base) as usize;
            if off < self.bit_len {
                self.words[off >> 6] |= 1u64 << (off & 63);
                return;
            }
        }
        if !self.overflow.contains(&addr) {
            self.overflow.push(addr);
        }
    }

    #[inline(always)]
    pub(crate) fn contains(&self, addr: u32) -> bool {
        if self.words.is_empty() && self.bit_len == 1 {
            return addr == self.base || self.overflow.contains(&addr);
        }
        if addr >= self.base {
            let off = (addr - self.base) as usize;
            if off < self.bit_len {
                return ((self.words[off >> 6] >> (off & 63)) & 1) != 0;
            }
        }
        self.overflow.contains(&addr)
    }
}

struct DedupFunc {
    entry: u32,
    mode: Mode,
    instructions: Vec<u32>,
    labels: Vec<u32>,
}

#[inline(always)]
pub(crate) fn has_label(labels: &[u32], addr: u32) -> bool {
    labels.binary_search(&addr).is_ok()
}

/// Short 5-byte `and eax, imm32` encoding (`0x25 id`).
#[inline(always)]
pub(crate) fn and_eax_imm32(buf: &mut X64Buf, imm: u32) {
    buf.emit_u8(0x25);
    buf.emit_u32(imm);
}

/// Short 5-byte `cmp eax, imm32` encoding (`0x3D id`).
#[inline(always)]
pub(crate) fn cmp_eax_imm32(buf: &mut X64Buf, imm: u32) {
    buf.emit_u8(0x3D);
    buf.emit_u32(imm);
}

/// Returns the permanently pinned host GPR for the top-6 hot guest registers
/// (`r0 -> RDI`, `r1 -> RSI`, `r2 -> RBP`, `r3 -> R13`, `r4 -> R9`, `r13/sp -> R8`).
#[inline(always)]
pub(crate) const fn pinned_gpr(guest_reg: u32) -> Option<u8> {
    match guest_reg {
        0 => Some(RDI),
        1 => Some(RSI),
        2 => Some(RBP),
        3 => Some(R13),
        4 => Some(R9),
        13 => Some(R8),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum StubId {
    #[allow(dead_code)]
    SyncOut,
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    MediaParallel,
    #[allow(dead_code)]
    VfpVector,
    #[allow(dead_code)]
    VfpToInt,
    ShiftLslC,
    ShiftLsrC,
    ShiftAsrC,
    ShiftRorC,
    StaleCheck,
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
    pub(crate) vfp_to_int: usize,
    pub(crate) shift_lsl_c: usize,
    pub(crate) shift_lsr_c: usize,
    pub(crate) shift_asr_c: usize,
    pub(crate) shift_ror_c: usize,
    pub(crate) stale_check: usize,
}

impl RuntimeStubs {
    pub(crate) fn byte_of(&self, id: StubId) -> usize {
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
            StubId::VfpToInt => self.vfp_to_int,
            StubId::ShiftLslC => self.shift_lsl_c,
            StubId::ShiftLsrC => self.shift_lsr_c,
            StubId::ShiftAsrC => self.shift_asr_c,
            StubId::ShiftRorC => self.shift_ror_c,
            StubId::StaleCheck => self.stale_check,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum RelocKind {
    StubJmp(StubId),
    StubCall(StubId),
    DirectCall(u32),
    DirectTailJump(u32),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Reloc {
    pub local_disp_pos: u32,
    pub kind: RelocKind,
}

struct ChunkFuncMeta {
    entry: u32,
    mode: Mode,
    base_off: u32,
    entry_local: u32,
    label_start: u32,
    label_len: u32,
    #[cfg_attr(not(debug_assertions), allow(dead_code))]
    reloc_start: u32,
    #[cfg_attr(not(debug_assertions), allow(dead_code))]
    reloc_len: u32,
    span_start: u32,
    span_len: u32,
}

struct CompiledChunk {
    code: Vec<u8>,
    funcs: Vec<ChunkFuncMeta>,
    labels: Vec<(u32, u32)>,
    relocs: Vec<(u32, RelocKind)>,
    spans: Vec<(u32, u32)>,
}

#[derive(Default)]
struct FnScratch {
    buf: X64Buf,
    relocs: Vec<Reloc>,
    local_patches: Vec<LocalPatch>,
    epilogue_patches: Vec<usize>,
    depth_overflow_patches: Vec<(usize, Option<u32>)>,
    budget_exits: Vec<BudgetExit>,
    cold_tails: Vec<ColdTail>,
    interpreted_addrs: Vec<u32>,
    tmp_interpreted: Vec<u32>,
    folded_spans: Vec<(u32, u32)>,
    live_after: Vec<u8>,
    live_in: Vec<u8>,
    label_map: Vec<(u32, u32)>,
    resumable_labels: Vec<u32>,
    spans: Vec<(u32, u32)>,
    has_simple_loop: bool,
}

pub(crate) struct LocalPatch {
    pub disp_pos: usize,
    pub target_label: u32,
    #[allow(dead_code)]
    pub cc: Option<u8>,
}

pub(crate) const FLAG_N: u8 = 0b1000;
pub(crate) const FLAG_Z: u8 = 0b0100;
pub(crate) const FLAG_C: u8 = 0b0010;
pub(crate) const FLAG_V: u8 = 0b0001;
pub(crate) const FLAG_NZ: u8 = FLAG_N | FLAG_Z;
pub(crate) const FLAG_NZC: u8 = FLAG_N | FLAG_Z | FLAG_C;
pub(crate) const FLAG_ALL: u8 = FLAG_N | FLAG_Z | FLAG_C | FLAG_V;

pub(crate) struct BudgetExit {
    pub disp_pos: usize,
    pub guest_addr: u32,
    pub count: u32,
    pub vfp_flush: Vec<(u8, VfpReg)>,
    pub promoted_r10: Option<u32>,
    pub promoted_r11: Option<u32>,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) enum SpanWord {
    Gpr(u8),
    Const(u32),
    Vfp(u8),
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum SpanWords {
    Inline { words: [SpanWord; 32], len: u8 },
    Heap(Vec<SpanWord>),
}

impl SpanWords {
    fn from_slice(src: &[SpanWord]) -> Self {
        if src.len() <= 32 {
            let mut words = [SpanWord::Gpr(0); 32];
            words[..src.len()].copy_from_slice(src);
            Self::Inline { words, len: src.len() as u8 }
        } else {
            Self::Heap(src.to_vec())
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[SpanWord] {
        match self {
            Self::Inline { words, len } => &words[..*len as usize],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlagKind {
    Sub,
    Add,
    Logical,
}

pub(crate) enum ColdTail {
    SlowRead {
        j_cross: Option<usize>,
        j_null: usize,
        resume_pos: usize,
        addr_r32: u8,
        dst_r32: u8,
        size_bytes: u32,
        signed: bool,
    },
    SlowWrite {
        j_cross: Option<usize>,
        j_null: usize,
        resume_pos: usize,
        addr_r32: u8,
        val_r32: u8,
        size_bytes: u32,
    },
    SlowSpan {
        j_cross: usize,
        j_null: usize,
        resume_pos: usize,
        load: bool,
        regs: SpanWords,
        keep_last_pc_in_rax: bool,
    },
    VfpVector {
        j_vec: usize,
        resume_pos: usize,
        packed: u32,
        pre_slots: [Option<VfpSlot>; VFP_SLOTS],
        post_slots: [Option<VfpSlot>; VFP_SLOTS],
        reload_vfp_ptr: bool,
    },
    VfpVectorRun {
        j_vec: usize,
        resume_pos: usize,
        packed_ops: Vec<u32>,
        pre_slots: [Option<VfpSlot>; VFP_SLOTS],
        post_slots: [Option<VfpSlot>; VFP_SLOTS],
        reload_vfp_ptr: bool,
    },
    VfpToInt {
        j_slow: usize,
        resume_pos: usize,
        packed: u32,
        src_xmm: u8,
        src_double: bool,
        src_idx: u8,
        dst_xmm: u8,
        dst_sd: u8,
    },
    LoopExitLocal {
        j_exit: usize,
        target_label: u32,
        vfp_slots: [Option<VfpSlot>; VFP_SLOTS],
        promoted_r10: Option<u32>,
        promoted_r11: Option<u32>,
    },
    LoopExitJump {
        j_exit: usize,
        target: u32,
        target_thumb: bool,
        vfp_slots: [Option<VfpSlot>; VFP_SLOTS],
        promoted_r10: Option<u32>,
        promoted_r11: Option<u32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VfpReg {
    S(u8), // s0..s31
    D(u8), // d0..d15
}

impl VfpReg {
    #[inline(always)]
    pub(crate) fn is_double(self) -> bool {
        matches!(self, VfpReg::D(_))
    }

    #[inline(always)]
    pub(crate) fn byte_offset(self) -> i32 {
        match self {
            VfpReg::S(s) => (s as i32) * 4,
            VfpReg::D(d) => (d as i32) * 8,
        }
    }

    #[inline(always)]
    pub(crate) fn aliases(self, other: VfpReg) -> bool {
        match (self, other) {
            (VfpReg::S(a), VfpReg::S(b)) => a == b,
            (VfpReg::D(a), VfpReg::D(b)) => a == b,
            (VfpReg::S(s), VfpReg::D(d)) | (VfpReg::D(d), VfpReg::S(s)) => (s >> 1) == d,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VfpSlot {
    pub(crate) reg: VfpReg,
    pub(crate) dirty: bool,
    last_use: u32,
}

#[derive(Default)]
pub(crate) struct VfpCache {
    pub(crate) slots: [Option<VfpSlot>; VFP_SLOTS], // slot i -> VFP_BASE_XMM + i (XMM3..XMM15)
    clock: u32,
}

impl VfpCache {
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.slots.iter().all(|s| s.is_none())
    }

    #[inline(always)]
    pub(crate) fn is_full(&self) -> bool {
        self.slots.iter().all(|s| s.is_some())
    }

    #[inline(always)]
    fn next_tick(&mut self) -> u32 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }
}

struct SimpleLoop {
    header_idx: usize,
    back_idx: usize,
    header_addr: u32,
    vfp_regs: Vec<VfpReg>,
    vfp_written_regs: Vec<VfpReg>,
    promoted_r10: Option<u32>,
    promoted_r11: Option<u32>,
}

pub(crate) struct ActiveLoop {
    #[allow(dead_code)]
    pub(crate) header_idx: usize,
    pub(crate) back_idx: usize,
    pub(crate) header_addr: u32,
    pub(crate) body_pos: usize,
    pub(crate) vfp_written_regs: Vec<VfpReg>,
}

pub(crate) struct FnEmitter<'a> {
    #[allow(dead_code)]
    pub text: &'a Segment,
    pub(crate) known_targets: &'a AddrBitSet,
    pub(crate) leaf_targets: &'a AddrBitSet,
    pub(crate) pure_return_targets: &'a AddrBitSet,
    pub labels: &'a [u32],
    pub mode: Mode,
    #[allow(dead_code)]
    pub options: CompileOptions,
    pub buf: X64Buf,
    pub relocs: Vec<Reloc>,
    pub local_patches: Vec<LocalPatch>,
    pub epilogue_patches: Vec<usize>,
    pub depth_overflow_patches: Vec<(usize, Option<u32>)>,
    pub budget_exits: Vec<BudgetExit>,
    pub cold_tails: Vec<ColdTail>,
    pub stale_check: Option<(usize, usize, u32, u32)>,
    pub interpreted_addrs: Vec<u32>,
    pub folded_spans: Vec<(u32, u32)>,
    pub current_live_flags: u8,
    pub defer_flags: bool,
    pub deferred_kind: Option<FlagKind>,
    pub suppress_vfp_vector_check: bool,
    pub vfp_ptr_live: bool,
    pub next_vfp_ptr_live: bool,
    pub fwd_gpr: Option<(u32, u8)>,
    pub last_store: Option<(u32, u8)>,
    pub next_fwd_gpr: Option<(u32, u8)>,
    pub vfp_cache: VfpCache,
    pub(crate) locked_vfp_mask: u16,
    pub(crate) promoted_r10: Option<u32>,
    pub(crate) promoted_r11: Option<u32>,
    pub(crate) active_loop: Option<ActiveLoop>,
}

/// Compiles a guest binary image described by `layout` and `raw` into a position-independent x86_64 [`CompiledImage`].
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

/// Compiles a discovered [`Program`] into a position-independent x86_64 [`CompiledImage`].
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

    // Normalize & deduplicate override addresses against discovered function modes (H1).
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
            log::warn!(
                "skipping duplicate override 0x{ovr_raw:08X} (normalized 0x{f_key:08X})"
            );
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

    let raw_funcs: Vec<(u32, crate::arch::arm32::discover::Function)> = analysis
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

    // Global 1.0x instruction deduplication across shared tails / mid-function entries.
    let mut owner_of = FxU32Map::with_capacity(total_insns.max(raw_funcs.len()));
    let mut global_labels = AddrBitSet::for_segment(&program.text);
    for (entry, f) in &raw_funcs {
        let f_key = key(*entry, f.mode);
        owner_of.insert(f_key, f_key);
        for &lbl in &f.labels {
            global_labels.insert(key(lbl, f.mode));
        }
    }
    // Overridden functions claim their full instruction set first so raw body execution stays intact.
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

    // Mark fallthroughs crossing an ownership boundary as explicit target labels.
    for (_, f) in &raw_funcs {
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

    let mut dedup_funcs: Vec<DedupFunc> = Vec::with_capacity(raw_funcs.len());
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
        let mut labels = Vec::with_capacity(f.labels.len().min(instructions.len()));
        for &a in &instructions {
            if global_labels.contains(key(a, f.mode)) {
                labels.push(a);
            }
        }
        if labels.windows(2).any(|w| w[0] >= w[1]) {
            labels.sort_unstable();
            labels.dedup();
        }
        if has_label(&labels, entry) {
            known_targets.insert(f_key);
        }
        dedup_funcs.push(DedupFunc { entry, mode: f.mode, instructions, labels });
    }
    drop(owner_of);
    drop(global_labels);

    let total_funcs = dedup_funcs.len().max(1);
    let done_funcs = AtomicUsize::new(0);
    const CHUNK: usize = 256;

    let compile_all = |leaf_targets_out: &mut AddrBitSet,
                       pure_return_targets_out: &mut AddrBitSet,
                       kills_flags_out: &mut AddrBitSet|
     -> Vec<CompiledChunk> {
        let flags: Vec<(bool, bool, bool)> = dedup_funcs
            .par_iter()
            .map(|func| {
                let f_key = key(func.entry, func.mode);
                if known_targets.contains(f_key) && !override_map.contains(f_key) {
                    let is_leaf = is_pure_leaf_function(&program.text, func);
                    let is_pure_ret = is_leaf && is_pure_return_function(&program.text, func);
                    let kills_flags = is_kills_flags_on_entry(&program.text, func);
                    (is_leaf, is_pure_ret, kills_flags)
                } else {
                    (false, false, false)
                }
            })
            .collect();
        for (func, (is_leaf, is_pure_ret, kills_flags)) in dedup_funcs.iter().zip(flags) {
            let f_key = key(func.entry, func.mode);
            if is_leaf {
                leaf_targets_out.insert(f_key);
                if is_pure_ret {
                    pure_return_targets_out.insert(f_key);
                }
            }
            if kills_flags {
                kills_flags_out.insert(f_key);
            }
        }
        let leaf_targets: &AddrBitSet = leaf_targets_out;
        let pure_return_targets: &AddrBitSet = pure_return_targets_out;
        let kills_flags_on_entry: &AddrBitSet = kills_flags_out;

        dedup_funcs
            .par_chunks(CHUNK)
            .enumerate()
            .map_init(FnScratch::default, |scratch, (chunk_idx, slice)| {
                let base_idx = chunk_idx * CHUNK;
                let mut chunk = CompiledChunk {
                    code: Vec::with_capacity(slice.iter().map(|f| f.instructions.len() * 16 + 32).sum()),
                    funcs: Vec::with_capacity(slice.len()),
                    labels: Vec::with_capacity(slice.len() * 2),
                    relocs: Vec::with_capacity(slice.len() * 3),
                    spans: Vec::with_capacity(slice.len() * 2),
                };
                for (i, func) in slice.iter().enumerate() {
                    compile_one_function_into(
                        &program.text,
                        &known_targets,
                        leaf_targets,
                        pure_return_targets,
                        kills_flags_on_entry,
                        options.emit_stale_checks.then_some((base_idx + i) as u32),
                        func,
                        options,
                        scratch,
                        &mut chunk,
                    );
                }
                let prev = done_funcs.fetch_add(slice.len(), Ordering::Relaxed) + slice.len();
                let pct = 10 + (prev * 82) / total_funcs;
                progress(pct.min(92), 100);
                chunk
            })
            .collect()
    };

    let mut leaf_targets = AddrBitSet::for_segment(&program.text);
    let mut pure_return_targets = AddrBitSet::for_segment(&program.text);
    let mut kills_flags_on_entry = AddrBitSet::for_segment(&program.text);
    let compile_seq = |leaf_targets_out: &mut AddrBitSet,
                       pure_return_targets_out: &mut AddrBitSet,
                       kills_flags_out: &mut AddrBitSet|
     -> Vec<CompiledChunk> {
        let mut scratch = FnScratch::default();
        for func in &dedup_funcs {
            let f_key = key(func.entry, func.mode);
            if known_targets.contains(f_key) && !override_map.contains(f_key) {
                if is_pure_leaf_function(&program.text, func) {
                    leaf_targets_out.insert(f_key);
                    if is_pure_return_function(&program.text, func) {
                        pure_return_targets_out.insert(f_key);
                    }
                }
                if is_kills_flags_on_entry(&program.text, func) {
                    kills_flags_out.insert(f_key);
                }
            }
        }
        dedup_funcs
            .chunks(CHUNK)
            .enumerate()
            .map(|(chunk_idx, slice)| {
                let base_idx = chunk_idx * CHUNK;
                let mut chunk = CompiledChunk {
                    code: Vec::with_capacity(slice.iter().map(|f| f.instructions.len() * 16 + 32).sum()),
                    funcs: Vec::with_capacity(slice.len()),
                    labels: Vec::with_capacity(slice.len() * 2),
                    relocs: Vec::with_capacity(slice.len() * 3),
                    spans: Vec::with_capacity(slice.len() * 2),
                };
                for (i, func) in slice.iter().enumerate() {
                    compile_one_function_into(
                        &program.text,
                        &known_targets,
                        leaf_targets_out,
                        pure_return_targets_out,
                        kills_flags_out,
                        options.emit_stale_checks.then_some((base_idx + i) as u32),
                        func,
                        options,
                        &mut scratch,
                        &mut chunk,
                    );
                }
                let prev = done_funcs.fetch_add(slice.len(), Ordering::Relaxed) + slice.len();
                let pct = 10 + (prev * 82) / total_funcs;
                progress(pct.min(92), 100);
                chunk
            })
            .collect()
    };

    let compiled_chunks: Vec<CompiledChunk> = if cfg!(target_os = "horizon") || options.threads.is_some() {
        let num_threads = options.threads.unwrap_or(3).max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .stack_size(2 * 1024 * 1024)
            .thread_name(|i| format!("aot-{i}"))
            .build();
        match pool {
            Ok(pool) => pool.install(|| {
                compile_all(&mut leaf_targets, &mut pure_return_targets, &mut kills_flags_on_entry)
            }),
            Err(_) => {
                compile_seq(&mut leaf_targets, &mut pure_return_targets, &mut kills_flags_on_entry)
            }
        }
    } else if dedup_funcs.len() < CHUNK * 2 {
        compile_seq(&mut leaf_targets, &mut pure_return_targets, &mut kills_flags_on_entry)
    } else {
        compile_all(&mut leaf_targets, &mut pure_return_targets, &mut kills_flags_on_entry)
    };

    #[cfg(debug_assertions)]
    for chunk in &compiled_chunks {
        for fm in &chunk.funcs {
            let f_key = key(fm.entry, fm.mode);
            if pure_return_targets.contains(f_key) {
                assert!(
                    leaf_targets.contains(f_key),
                    "pure_return_targets must be a subset of leaf_targets for 0x{f_key:08X}"
                );
            }
            if leaf_targets.contains(f_key) {
                let rs = fm.reloc_start as usize;
                let re = rs + fm.reloc_len as usize;
                for &(_, kind) in &chunk.relocs[rs..re] {
                    assert!(
                        !matches!(
                            kind,
                            RelocKind::DirectCall(_)
                                | RelocKind::DirectTailJump(_)
                                | RelocKind::StubCall(StubId::IndirectCall | StubId::Interpret)
                                | RelocKind::StubJmp(StubId::IndirectJump)
                        ),
                        "leaf_targets false positive for 0x{f_key:08X}: {kind:?}"
                    );
                }
            }
        }
    }

    let total_code: usize = compiled_chunks.iter().map(|c| c.code.len()).sum();
    let total_labels: usize = compiled_chunks.iter().map(|c| c.labels.len()).sum();
    let total_relocs: usize = compiled_chunks.iter().map(|c| c.relocs.len()).sum();
    let mut final_buf = X64Buf::with_capacity(4096 + total_code + override_keys.len() * 96);
    let stubs = emit_runtime_stubs(&mut final_buf, options.emit_budget_checks);

    let mut prologue_bytes = FxU32Map::with_capacity(total_funcs);
    let mut body_bytes = FxU32Map::with_capacity(total_funcs);
    // (l_key, priority [0=non-entry, 1=entry, 2=override], byte_off, owner)
    let mut entries_raw: Vec<(u32, u8, u32, u32)> =
        Vec::with_capacity(total_labels + override_keys.len());
    let mut all_relocs: Vec<(usize, RelocKind)> =
        Vec::with_capacity(total_relocs + override_keys.len() * 2);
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

    patch_relocs(&mut final_buf, &stubs, &prologue_bytes, &body_bytes, all_relocs);

    progress(96, 100);

    let (entries, origins) =
        finalize_entries_and_origins(&program.text, entries_raw, &functions_spans);

    progress(100, 100);

    CompiledImage {
        guest_arch: GuestArch::Arm32,
        host_arch: HostArch::X86_64,
        flags: options.cache_flags(),
        fastmem_mask: match options.memory_mode {
            MemoryMode::Fastmem { mask } => mask,
            MemoryMode::PageTable => None,
        },
        program_id,
        text_hash,
        enter_offset: stubs.enter as u32,
        code: final_buf.into_bytes(),
        entries,
        origins,
        override_keys,
    }
}

// ---------------------------------------------------------------------------
// Shared Runtime Stubs Emitter
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn emit_stmxcsr_scratch_buf(buf: &mut X64Buf) {
    // stmxcsr dword ptr [rbx + SCRATCH_FP]
    buf.emit_u8(0x0F);
    buf.emit_u8(0xAE);
    buf.emit_u8(0x9B);
    buf.emit_u32((offsets::SCRATCH_FP as i32) as u32);
}

#[inline(always)]
pub(crate) fn emit_ldmxcsr_scratch_buf(buf: &mut X64Buf) {
    // ldmxcsr dword ptr [rbx + SCRATCH_FP]
    buf.emit_u8(0x0F);
    buf.emit_u8(0xAE);
    buf.emit_u8(0x93);
    buf.emit_u32((offsets::SCRATCH_FP as i32) as u32);
}

/// Syncs x86_64 MXCSR FTZ/DAZ/RC from guest `FPSCR` held in `eax`
/// (clobbers ONLY `rcx`, `rdx`, `r10`; preserves `rdi`, `rsi`, `r8`, `r9`, `r11`).
pub(crate) fn emit_sync_mxcsr_from_eax(buf: &mut X64Buf) {
    emit_stmxcsr_scratch_buf(buf);
    buf.ldr_r32_mem(RCX, RBX, offsets::SCRATCH_FP as i32);
    buf.alu_r32_imm32(AluOp::And, RCX, !0xE040u32 as i32);
    buf.mov_r32_imm32(RDX, 0x8040);
    buf.mov_r32_imm32(R10, 0);
    buf.test_r32_imm32(RAX, 1 << 24);
    buf.cmovcc_r32_r32(cc::Z, RDX, R10);
    buf.alu_r32_r32(AluOp::Or, RCX, RDX);
    // Map ARM RMode FPSCR[23:22] (00=RN, 01=+Inf, 10=-Inf, 11=RZ)
    // to x86 MXCSR RC[14:13]   (00=RN, 01=-Inf, 10=+Inf, 11=RZ) by swapping the 2 bits.
    buf.mov_r32_r32(RDX, RAX);
    buf.shift_r32_imm(ShiftOp::Shr, RDX, 22);
    buf.alu_r32_imm32(AluOp::And, RDX, 3);
    buf.mov_r32_r32(R10, RDX);
    buf.alu_r32_imm32(AluOp::And, RDX, 1);
    buf.shift_r32_imm(ShiftOp::Shl, RDX, 1);
    buf.shift_r32_imm(ShiftOp::Shr, R10, 1);
    buf.alu_r32_r32(AluOp::Or, RDX, R10);
    buf.shift_r32_imm(ShiftOp::Shl, RDX, 13);
    buf.alu_r32_r32(AluOp::Or, RCX, RDX);
    buf.str_r32_mem(RCX, RBX, offsets::SCRATCH_FP as i32);
    emit_ldmxcsr_scratch_buf(buf);
}

/// Syncs x86_64 MXCSR FTZ/DAZ/RC from `*ctx.fpscr`
/// (clobbers ONLY `rax`, `rcx`, `rdx`, `r10`; preserves `rdi`, `rsi`, `r8`, `r9`, `r11`).
pub(crate) fn emit_sync_mxcsr_from_fpscr(buf: &mut X64Buf) {
    buf.ldr_r64_mem(RAX, RBX, offsets::CTX_FPSCR as i32);
    buf.ldr_r32_mem(RAX, RAX, 0);
    emit_sync_mxcsr_from_eax(buf);
}

#[inline(always)]
pub(crate) fn emit_save_host_mxcsr_buf(buf: &mut X64Buf) {
    emit_stmxcsr_scratch_buf(buf);
    buf.ldr_r32_mem(RAX, RBX, offsets::SCRATCH_FP as i32);
    buf.str_r32_mem(RAX, RBX, offsets::HOST_MXCSR as i32);
}

#[inline(always)]
pub(crate) fn emit_restore_host_mxcsr_buf(buf: &mut X64Buf) {
    // ldmxcsr dword ptr [rbx + HOST_MXCSR]
    buf.emit_u8(0x0F);
    buf.emit_u8(0xAE);
    buf.emit_u8(0x93);
    buf.emit_u32((offsets::HOST_MXCSR as i32) as u32);
}

#[allow(dead_code)]
pub(crate) struct X64StubHeader {
    pub bytes: Vec<u8>,
    pub enter_offset: u32,
    pub stubs: RuntimeStubs,
}

#[allow(dead_code)]
pub(crate) fn emit_stub_header(options: CompileOptions) -> X64StubHeader {
    let mut buf = X64Buf::with_capacity(4096);
    let stubs = emit_runtime_stubs(&mut buf, options.emit_budget_checks);
    X64StubHeader {
        enter_offset: stubs.enter as u32,
        bytes: buf.into_bytes(),
        stubs,
    }
}

pub(crate) fn patch_relocs(
    buf: &mut X64Buf,
    stubs: &RuntimeStubs,
    prologue_bytes: &FxU32Map,
    body_bytes: &FxU32Map,
    relocs: impl IntoIterator<Item = (usize, RelocKind)>,
) {
    for (disp_pos, kind) in relocs {
        let target_byte = match kind {
            RelocKind::StubJmp(s) | RelocKind::StubCall(s) => stubs.byte_of(s),
            RelocKind::DirectCall(t_key) => prologue_bytes
                .get(t_key)
                .map(|v| v as usize)
                .unwrap_or(stubs.indirect_call),
            RelocKind::DirectTailJump(t_key) => body_bytes
                .get(t_key)
                .map(|v| v as usize)
                .unwrap_or(stubs.indirect_jump),
        };
        buf.patch_rel32(disp_pos, target_byte);
    }
}

pub(crate) fn finalize_entries_and_origins(
    text: &Segment,
    mut entries_raw: Vec<(u32, u8, u32, u32)>,
    functions_spans: &[(u32, Vec<(u32, u32)>)],
) -> (Vec<(u32, u32)>, crate::binary::OriginData) {
    // Highest priority (override > entry > non-entry) wins deterministically for each key.
    entries_raw.sort_unstable_by_key(|&(k, prio, _, owner)| (k, prio, owner));
    let mut entries = Vec::with_capacity(entries_raw.len());
    let mut entry_owners = Vec::with_capacity(entries_raw.len());
    for (k, _prio, byte_off, owner) in entries_raw {
        if let Some((prev_k, prev_off)) = entries.last_mut() {
            if *prev_k == k {
                *prev_off = byte_off;
                *entry_owners.last_mut().unwrap() = owner;
                continue;
            }
        }
        entries.push((k, byte_off));
        entry_owners.push(owner);
    }
    let origins = build_origins(text, functions_spans, &entry_owners);
    (entries, origins)
}

pub(crate) fn emit_runtime_stubs(buf: &mut X64Buf, emit_budget_checks: bool) -> RuntimeStubs {
    emit_runtime_stubs_with_pins(buf, emit_budget_checks, true)
}

pub(crate) fn emit_runtime_stubs_with_pins(
    buf: &mut X64Buf,
    emit_budget_checks: bool,
    sync_arm32_pins: bool,
) -> RuntimeStubs {
    let r14_off = if emit_budget_checks { offsets::CTX_BUDGET } else { offsets::CTX_DEPTH };
    // 1. sync_out: flushes r15d (NZCV), r14d (budget or depth), and (when
    //    `sync_arm32_pins`) pinned GPRs (r0=edi, r1=esi, r2=ebp, r3=r13d, r4=r9d, r13=r8d).
    //    Uses ONLY RAX so RCX, RDX, RSI, RDI, RBP, R13, R8, R9, R10, R11 are preserved.
    let sync_out = buf.pos();
    for (shift, off) in [
        (31u8, offsets::CTX_N),
        (30, offsets::CTX_Z),
        (29, offsets::CTX_C),
        (28, offsets::CTX_V),
    ] {
        buf.mov_r32_r32(RAX, R15);
        buf.shift_r32_imm(ShiftOp::Shr, RAX, shift);
        if shift < 31 {
            buf.alu_r32_imm32(AluOp::And, RAX, 1);
        }
        buf.str_r8_mem(RAX, RBX, off as i32);
    }
    buf.str_r32_mem(R14, RBX, r14_off as i32);
    if sync_arm32_pins {
        buf.str_r32_mem(RDI, RBX, offsets::CTX_R0 as i32);
        buf.str_r32_mem(RSI, RBX, (offsets::CTX_R0 + 4) as i32);
        buf.str_r32_mem(RBP, RBX, (offsets::CTX_R0 + 2 * 4) as i32);
        buf.str_r32_mem(R13, RBX, (offsets::CTX_R0 + 3 * 4) as i32);
        buf.str_r32_mem(R9, RBX, (offsets::CTX_R0 + 4 * 4) as i32);
        buf.str_r32_mem(R8, RBX, (offsets::CTX_R0 + 13 * 4) as i32);
    }
    buf.ret();

    // 2. sync_in: reloads r15d (NZCV), r14d (budget or depth), r12 (read_pages / fastmem base),
    //    and (when `sync_arm32_pins`) pinned GPRs (r0, r1, r2, r3, r4, r13).
    //    Uses ONLY RAX so caller-held scratch registers remain intact.
    let sync_in = buf.pos();
    for (i, (shift, off)) in [
        (31u8, offsets::CTX_N),
        (30, offsets::CTX_Z),
        (29, offsets::CTX_C),
        (28, offsets::CTX_V),
    ]
    .into_iter()
    .enumerate()
    {
        buf.ldr_u8_mem(RAX, RBX, off as i32);
        buf.alu_r32_imm32(AluOp::And, RAX, 1);
        buf.shift_r32_imm(ShiftOp::Shl, RAX, shift);
        if i == 0 {
            buf.mov_r32_r32(R15, RAX);
        } else {
            buf.alu_r32_r32(AluOp::Or, R15, RAX);
        }
    }
    buf.ldr_r32_mem(R14, RBX, r14_off as i32);
    buf.ldr_r64_mem(R12, RBX, offsets::CTX_READ_PAGES as i32);
    if sync_arm32_pins {
        buf.ldr_r32_mem(RDI, RBX, offsets::CTX_R0 as i32);
        buf.ldr_r32_mem(RSI, RBX, (offsets::CTX_R0 + 4) as i32);
        buf.ldr_r32_mem(RBP, RBX, (offsets::CTX_R0 + 2 * 4) as i32);
        buf.ldr_r32_mem(R13, RBX, (offsets::CTX_R0 + 3 * 4) as i32);
        buf.ldr_r32_mem(R9, RBX, (offsets::CTX_R0 + 4 * 4) as i32);
        buf.ldr_r32_mem(R8, RBX, (offsets::CTX_R0 + 13 * 4) as i32);
    }
    buf.ret();

    // invoke_r11 helper: establishes matching 8-byte frame (RSP % 16 == 0) before jumping into target body.
    let invoke_r11 = buf.pos();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
    buf.jmp_r64(R11);

    // 3. enter(rdi = ec, rsi = target_body_rx)
    let enter = buf.pos();
    buf.push_r64(RBP);
    buf.mov_r64_r64(RBP, RSP);
    buf.push_r64(RBX);
    buf.push_r64(R12);
    buf.push_r64(R13);
    buf.push_r64(R14);
    buf.push_r64(R15);
    buf.alu_r64_imm32(AluOp::Sub, RSP, 8); // 6 pushes (48B) + 8B -> RSP % 16 == 0
    buf.mov_r64_r64(RBX, RDI);
    buf.mov_r64_r64(R11, RSI);
    // Preserve outer `ec.HOST_MXCSR` on the native stack so nested `enter()` calls
    // (via `call_original`) never clobber the outer frame's saved MXCSR (L1).
    buf.ldr_r32_mem(RAX, RBX, offsets::HOST_MXCSR as i32);
    buf.str_r32_mem(RAX, RSP, 0);
    // Preserve caller host MXCSR in `ec.HOST_MXCSR` and sync MXCSR from `*ctx.fpscr`.
    emit_save_host_mxcsr_buf(buf);
    emit_sync_mxcsr_from_fpscr(buf);
    buf.call_to(sync_in);
    buf.call_to(invoke_r11);
    buf.call_to(sync_out);
    // Always restore caller host MXCSR and outer `ec.HOST_MXCSR` on return.
    emit_restore_host_mxcsr_buf(buf);
    buf.ldr_r32_mem(RAX, RSP, 0);
    buf.str_r32_mem(RAX, RBX, offsets::HOST_MXCSR as i32);
    buf.alu_r64_imm32(AluOp::Add, RSP, 8);
    buf.pop_r64(R15);
    buf.pop_r64(R14);
    buf.pop_r64(R13);
    buf.pop_r64(R12);
    buf.pop_r64(RBX);
    buf.pop_r64(RBP);
    buf.ret();

    // 4. Slow memory read stubs (input: r10d = addr; output: eax = val;
    //    preserves RDI, RSI, RBP, R13, R8, R9, R10, R11, XMM3..XMM15, RBX, R12, R14, R15)
    let emit_slow_read = |buf: &mut X64Buf, fn_off: u16| -> usize {
        let start = buf.pos();
        buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
        buf.alu_r64_imm32(AluOp::Sub, RSP, 144);
        buf.str_r64_mem(R10, RSP, 0);
        buf.str_r64_mem(R11, RSP, 8);
        for i in 0..VFP_SLOTS as u8 {
            buf.movsd_store(RSP, 32 + (i as i32) * 8, VFP_BASE_XMM + i);
        }
        buf.call_to(sync_out);
        buf.mov_r64_r64(RDI, RBX);
        buf.mov_r32_r32(RSI, R10);
        emit_restore_host_mxcsr_buf(buf);
        buf.call_mem64(RBX, fn_off as i32);
        buf.str_r32_mem(RAX, RSP, 16);
        buf.call_to(sync_in);
        emit_sync_mxcsr_from_fpscr(buf);
        for i in 0..VFP_SLOTS as u8 {
            buf.movsd_load(VFP_BASE_XMM + i, RSP, 32 + (i as i32) * 8);
        }
        buf.ldr_r32_mem(RAX, RSP, 16);
        buf.ldr_r64_mem(R10, RSP, 0);
        buf.ldr_r64_mem(R11, RSP, 8);
        buf.alu_r64_imm32(AluOp::Add, RSP, 144);
        buf.alu_r64_imm32(AluOp::Add, RSP, 8);
        buf.ret();
        start
    };
    let slow_read8 = emit_slow_read(buf, offsets::FN_SLOW_READ8);
    let slow_read16 = emit_slow_read(buf, offsets::FN_SLOW_READ16);
    let slow_read32 = emit_slow_read(buf, offsets::FN_SLOW_READ32);

    // 5. Slow write / interpret / VFP helper stubs (input: r10d = arg1, r11d = arg2;
    //    preserves RDI, RSI, RBP, R13, R8, R9, R10, R11, XMM3..XMM15, RBX, R12, R14, R15)
    let emit_slow_write = |buf: &mut X64Buf, fn_off: u16, use_host_mxcsr: bool| -> usize {
        let start = buf.pos();
        buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
        buf.alu_r64_imm32(AluOp::Sub, RSP, 128);
        buf.str_r64_mem(R10, RSP, 0);
        buf.str_r64_mem(R11, RSP, 8);
        for i in 0..VFP_SLOTS as u8 {
            buf.movsd_store(RSP, 16 + (i as i32) * 8, VFP_BASE_XMM + i);
        }
        buf.call_to(sync_out);
        buf.mov_r64_r64(RDI, RBX);
        buf.mov_r32_r32(RSI, R10);
        buf.mov_r32_r32(RDX, R11);
        if use_host_mxcsr {
            emit_restore_host_mxcsr_buf(buf);
        }
        buf.call_mem64(RBX, fn_off as i32);
        buf.call_to(sync_in);
        if use_host_mxcsr {
            emit_sync_mxcsr_from_fpscr(buf);
        }
        for i in 0..VFP_SLOTS as u8 {
            buf.movsd_load(VFP_BASE_XMM + i, RSP, 16 + (i as i32) * 8);
        }
        buf.ldr_r64_mem(R10, RSP, 0);
        buf.ldr_r64_mem(R11, RSP, 8);
        buf.alu_r64_imm32(AluOp::Add, RSP, 128);
        buf.alu_r64_imm32(AluOp::Add, RSP, 8);
        buf.ret();
        start
    };
    let slow_write8 = emit_slow_write(buf, offsets::FN_SLOW_WRITE8, true);
    let slow_write16 = emit_slow_write(buf, offsets::FN_SLOW_WRITE16, true);
    let slow_write32 = emit_slow_write(buf, offsets::FN_SLOW_WRITE32, true);

    // 6. Indirect call & indirect jump (uses 8192-slot direct-mapped icache; preserves RDI/RSI/RBP/R13/R8/R9)
    let indirect_call = buf.pos();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
    let indirect_jump = buf.pos();
    buf.ldr_r32_mem(RAX, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
    buf.ldr_u8_mem(RCX, RBX, offsets::CTX_THUMB as i32);
    buf.alu_r32_r32(AluOp::Or, RAX, RCX); // eax = key (zero-extended in rax)
    buf.mov_r32_imm32(RDX, 0x9E37_79B1);
    buf.imul_r32_r32(RDX, RAX);
    buf.shift_r32_imm(ShiftOp::Shr, RDX, 19);
    buf.shift_r32_imm(ShiftOp::Shl, RDX, 4); // 16 bytes/slot
    buf.ldr_r64_mem(RCX, RBX, offsets::ICACHE_PTR as i32);
    buf.alu_r64_r64(AluOp::Add, RCX, RDX);
    buf.ldr_r64_mem(R10, RCX, 0);
    buf.ldr_r64_mem(R11, RCX, 8);
    buf.alu_r64_r64(AluOp::Cmp, R10, RAX);
    let j_miss = buf.jcc_rel32(cc::NE);
    buf.test_r64_r64(R11, R11);
    let j_unw1 = buf.jcc_rel32(cc::Z);
    buf.jmp_r64(R11);

    let miss_pos = buf.pos();
    buf.patch_rel32(j_miss, miss_pos);
    buf.alu_r64_imm32(AluOp::Sub, RSP, 16);
    buf.str_r32_mem(RAX, RSP, 0);
    buf.call_to(sync_out);
    buf.mov_r64_r64(RDI, RBX);
    buf.ldr_r32_mem(RSI, RSP, 0);
    emit_restore_host_mxcsr_buf(buf);
    buf.call_mem64(RBX, offsets::FN_LOOKUP_BODY as i32);
    buf.str_r64_mem(RAX, RSP, 0);
    buf.call_to(sync_in);
    emit_sync_mxcsr_from_fpscr(buf);
    buf.ldr_r64_mem(R11, RSP, 0);
    buf.alu_r64_imm32(AluOp::Add, RSP, 16);
    buf.test_r64_r64(R11, R11);
    let j_unw2 = buf.jcc_rel32(cc::Z);
    buf.jmp_r64(R11);

    let unwind_pos = buf.pos();
    buf.patch_rel32(j_unw1, unwind_pos);
    buf.patch_rel32(j_unw2, unwind_pos);
    buf.str_imm32_mem(RBX, offsets::CTX_EXIT as i32, EXIT_UNWIND);
    buf.alu_r64_imm32(AluOp::Add, RSP, 8);
    buf.ret();

    // 7. Interpret stub (input: r10d = addr, r11d = op)
    let interpret = emit_slow_write(buf, offsets::FN_INTERPRET, true);

    // 8. Media parallel helper stub (input: eax = packed, r10d = a, r11d = b -> eax = res;
    //    preserves RDI, RSI, RBP, R13, R8, R9, XMM3..XMM15 via sync_out/sync_in + stack spill)
    let media_parallel = buf.pos();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
    buf.alu_r64_imm32(AluOp::Sub, RSP, 128);
    buf.str_r32_mem(RAX, RSP, 0);
    for i in 0..VFP_SLOTS as u8 {
        buf.movsd_store(RSP, 16 + (i as i32) * 8, VFP_BASE_XMM + i);
    }
    buf.call_to(sync_out);
    buf.mov_r64_r64(RDI, RBX);
    buf.ldr_r32_mem(RSI, RSP, 0);
    buf.mov_r32_r32(RDX, R10);
    buf.mov_r32_r32(RCX, R11);
    emit_restore_host_mxcsr_buf(buf);
    buf.call_mem64(RBX, offsets::FN_MEDIA_PARALLEL as i32);
    buf.str_r32_mem(RAX, RSP, 0);
    buf.call_to(sync_in);
    emit_sync_mxcsr_from_fpscr(buf);
    for i in 0..VFP_SLOTS as u8 {
        buf.movsd_load(VFP_BASE_XMM + i, RSP, 16 + (i as i32) * 8);
    }
    buf.ldr_r32_mem(RAX, RSP, 0);
    buf.alu_r64_imm32(AluOp::Add, RSP, 128);
    buf.alu_r64_imm32(AluOp::Add, RSP, 8);
    buf.ret();

    // 9. VFP vector & float-to-int helper stubs (input: r10d = packed)
    let vfp_vector = emit_slow_write(buf, offsets::FN_VFP_VECTOR, false);
    let vfp_to_int = emit_slow_write(buf, offsets::FN_VFP_TO_INT, true);

    // 10. Pure-scratch register-shift-with-carry subroutines.
    //     Input: eax = val, ecx = raw Rs, r15d = NZCV<<28.
    //     Output: eax = shifted, edx = carry (0/1). Preserves R8, R9, R10, R11.
    let emit_shift_preamble = |buf: &mut X64Buf| -> usize {
        buf.mov_r32_r32(RDX, R15);
        buf.shift_r32_imm(ShiftOp::Shr, RDX, 29);
        buf.alu_r32_imm32(AluOp::And, RDX, 1);
        buf.alu_r32_imm32(AluOp::And, RCX, 0xFF);
        buf.jcc_rel32(cc::Z)
    };

    let shift_lsl_c = buf.pos();
    let j_lsl_z = emit_shift_preamble(buf);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 32);
    let j_lsl_gt = buf.jcc_rel32(cc::A);
    let j_lsl_eq = buf.jcc_rel32(cc::E);
    buf.shift_r32_cl(ShiftOp::Shl, RAX);
    buf.mov_r32_imm32(RDX, 0);
    buf.setcc_r8(cc::C, RDX);
    buf.ret();
    buf.patch_rel32(j_lsl_eq, buf.pos());
    buf.mov_r32_r32(RDX, RAX);
    buf.alu_r32_imm32(AluOp::And, RDX, 1);
    buf.mov_r32_imm32(RAX, 0);
    buf.ret();
    buf.patch_rel32(j_lsl_gt, buf.pos());
    buf.mov_r32_imm32(RAX, 0);
    buf.mov_r32_imm32(RDX, 0);
    buf.patch_rel32(j_lsl_z, buf.pos());
    buf.ret();

    let shift_lsr_c = buf.pos();
    let j_lsr_z = emit_shift_preamble(buf);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 32);
    let j_lsr_gt = buf.jcc_rel32(cc::A);
    let j_lsr_eq = buf.jcc_rel32(cc::E);
    buf.shift_r32_cl(ShiftOp::Shr, RAX);
    buf.mov_r32_imm32(RDX, 0);
    buf.setcc_r8(cc::C, RDX);
    buf.ret();
    buf.patch_rel32(j_lsr_eq, buf.pos());
    buf.mov_r32_r32(RDX, RAX);
    buf.shift_r32_imm(ShiftOp::Shr, RDX, 31);
    buf.mov_r32_imm32(RAX, 0);
    buf.ret();
    buf.patch_rel32(j_lsr_gt, buf.pos());
    buf.mov_r32_imm32(RAX, 0);
    buf.mov_r32_imm32(RDX, 0);
    buf.patch_rel32(j_lsr_z, buf.pos());
    buf.ret();

    let shift_asr_c = buf.pos();
    let j_asr_z = emit_shift_preamble(buf);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 32);
    let j_asr_ge = buf.jcc_rel32(cc::AE);
    buf.shift_r32_cl(ShiftOp::Sar, RAX);
    buf.mov_r32_imm32(RDX, 0);
    buf.setcc_r8(cc::C, RDX);
    buf.ret();
    buf.patch_rel32(j_asr_ge, buf.pos());
    buf.shift_r32_imm(ShiftOp::Sar, RAX, 31);
    buf.mov_r32_r32(RDX, RAX);
    buf.alu_r32_imm32(AluOp::And, RDX, 1);
    buf.patch_rel32(j_asr_z, buf.pos());
    buf.ret();

    let shift_ror_c = buf.pos();
    let j_ror_z = emit_shift_preamble(buf);
    buf.shift_r32_cl(ShiftOp::Ror, RAX);
    buf.mov_r32_r32(RDX, RAX);
    buf.shift_r32_imm(ShiftOp::Shr, RDX, 31);
    buf.patch_rel32(j_ror_z, buf.pos());
    buf.ret();

    // 11. Shared stale-function check stub (input: rax = stale_ptr, ecx = func_idx, edx = entry | thumb).
    //     Entered via `call` from a function's cold block (`RSP % 16 == 8`).
    //     Returns normally if `stale_ptr[func_idx] == 0`; otherwise unwinds the caller frame.
    let stale_check = buf.pos();
    buf.ldr_u8_sib(RAX, RAX, RCX, 1, 0);
    buf.test_r32_r32(RAX, RAX);
    let j_not_stale = buf.jcc_rel8(cc::Z);
    buf.mov_r32_r32(RAX, RDX);
    buf.alu_r32_imm32(AluOp::And, RAX, 1);
    buf.str_r8_mem(RAX, RBX, offsets::CTX_THUMB as i32);
    buf.alu_r32_imm32(AluOp::And, RDX, !1u32 as i32);
    buf.str_r32_mem(RDX, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
    buf.str_imm32_mem(RBX, offsets::CTX_EXIT as i32, EXIT_UNWIND);
    buf.alu_r64_imm32(AluOp::Add, RSP, 16);
    buf.ret();
    buf.patch_rel8(j_not_stale, buf.pos());
    buf.ret();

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
        vfp_to_int,
        shift_lsl_c,
        shift_lsr_c,
        shift_asr_c,
        shift_ror_c,
        stale_check,
    }
}

pub(crate) fn emit_override_wrapper(
    buf: &mut X64Buf,
    ovr_idx: usize,
    raw_body_byte_offset: u32,
    f_key: u32,
) -> (usize, usize, Vec<Reloc>) {
    let mut relocs = Vec::new();
    let prologue = buf.pos();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
    let body = buf.pos();

    buf.ldr_r64_mem(RAX, RBX, (offsets::OVERRIDES_BASE + (ovr_idx as u16) * 8) as i32);
    buf.test_r64_r64(RAX, RAX);
    let j_null = buf.jcc_rel32(cc::Z);

    let s1 = buf.call_rel32();
    relocs.push(Reloc { local_disp_pos: s1 as u32, kind: RelocKind::StubCall(StubId::SyncOut) });

    // Record the callee entry (pc, thumb) so hooks always observe the real entry PC and
    // we can reliably detect whether a hook returned without calling `call_original` or
    // manually redirecting control flow.
    let entry_pc = f_key & !1;
    let entry_thumb = (f_key & 1) as u8;
    buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 15 * 4) as i32, entry_pc);
    buf.str_imm8_mem(RBX, offsets::CTX_THUMB as i32, entry_thumb);

    buf.mov_r64_r64(RDI, RBX);
    buf.ldr_r64_mem(RSI, RBX, offsets::RX_BASE as i32);
    buf.mov_r32_imm32(RAX, raw_body_byte_offset);
    buf.alu_r64_r64(AluOp::Add, RSI, RAX);
    emit_restore_host_mxcsr_buf(buf);
    buf.call_mem64(RBX, (offsets::OVERRIDES_BASE + (ovr_idx as u16) * 8) as i32);

    let s2 = buf.call_rel32();
    relocs.push(Reloc { local_disp_pos: s2 as u32, kind: RelocKind::StubCall(StubId::SyncIn) });
    emit_sync_mxcsr_from_fpscr(buf);

    // If override left ctx.exit == 0 and did not update (pc, thumb) from entry key,
    // advance pc/thumb from lr (ctx.r[14]) with interworking.
    buf.ldr_r32_mem(RAX, RBX, offsets::CTX_EXIT as i32);
    buf.test_r32_r32(RAX, RAX);
    let j_skip_exit = buf.jcc_rel8(cc::NZ);
    buf.ldr_r32_mem(RAX, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
    buf.alu_r32_imm32(AluOp::Cmp, RAX, entry_pc as i32);
    let j_skip_pc = buf.jcc_rel8(cc::NE);
    buf.ldr_u8_mem(RAX, RBX, offsets::CTX_THUMB as i32);
    buf.alu_r32_imm32(AluOp::Cmp, RAX, entry_thumb as i32);
    let j_skip_thumb = buf.jcc_rel8(cc::NE);

    buf.ldr_r32_mem(RAX, RBX, (offsets::CTX_R0 + 14 * 4) as i32);
    buf.mov_r32_r32(RCX, RAX);
    buf.alu_r32_imm32(AluOp::And, RCX, 1);
    buf.str_r8_mem(RCX, RBX, offsets::CTX_THUMB as i32);
    buf.shift_r32_imm(ShiftOp::Shl, RCX, 1);
    buf.alu_r32_imm32(AluOp::Or, RCX, !3u32 as i32);
    buf.alu_r32_r32(AluOp::And, RAX, RCX);
    buf.str_r32_mem(RAX, RBX, (offsets::CTX_R0 + 15 * 4) as i32);

    let done = buf.pos();
    buf.patch_rel8(j_skip_exit, done);
    buf.patch_rel8(j_skip_pc, done);
    buf.patch_rel8(j_skip_thumb, done);

    buf.alu_r64_imm32(AluOp::Add, RSP, 8);
    buf.ret();

    // Null override slot fallback (e.g. modded `.code` without attached override):
    buf.patch_rel32(j_null, buf.pos());
    buf.ldr_r64_mem(RAX, RBX, offsets::RX_BASE as i32);
    buf.mov_r32_imm32(RCX, raw_body_byte_offset);
    buf.alu_r64_r64(AluOp::Add, RAX, RCX);
    buf.jmp_r64(RAX);

    (prologue, body, relocs)
}

// ---------------------------------------------------------------------------
// Per-Function Compiler
// ---------------------------------------------------------------------------

/// Returns true iff `func` is a guaranteed pure leaf:
/// - Contains NO calls (`BL`/`BLX`/indirect call),
/// - Contains NO cross-function branches/jumps (only local branches within `func.labels` and returns),
/// - Contains NO `SVC` and NO `emit_interpret` fallbacks,
/// - Has NO fallthrough exiting `func.instructions`.
///
/// Calling a pure leaf adds at most 1 host stack frame that returns immediately, so callers can
/// elide the `ctx.depth` increment/limit-check/decrement around direct calls to it.
fn is_pure_leaf_function(text: &Segment, func: &DedupFunc) -> bool {
    let insns = &func.instructions;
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
                            if !has_label(&func.labels, target) {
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
                            if !has_label(&func.labels, target) {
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
                            let set_flags = (op & (1 << 20)) != 0;
                            let rd = (op >> 12) & 0xF;
                            let compare = (8..=11).contains(&opcode);
                            if rd == 15 && !compare {
                                return false;
                            }
                            let _ = set_flags;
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
                            if !has_label(&func.labels, target) {
                                return false;
                            }
                            false
                        }
                        0b110 => {
                            let coproc = (op >> 8) & 0xF;
                            if coproc != 10 && coproc != 11 {
                                return false;
                            }
                            if ((op >> 21) & 0x7F) == 0b110_0010 {
                                let rt = (op >> 12) & 0xF;
                                let rt2 = (op >> 16) & 0xF;
                                if rt == 15 || rt2 == 15 {
                                    return false;
                                }
                            } else {
                                let pre = (op & (1 << 24)) != 0;
                                let writeback = (op & (1 << 21)) != 0;
                                let is_scalar = pre && !writeback;
                                let imm8 = op & 0xFF;
                                if (writeback && ((op >> 16) & 0xF) == 15)
                                    || (!is_scalar && (imm8 == 0 || (coproc == 11 && imm8 <= 1)))
                                {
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

/// Returns true iff `func` is a guaranteed pure-return leaf (a strict subset of
/// [`is_pure_leaf_function`]):
/// - Its ONLY non-fallthrough exits are `BX lr` or `MOV pc, lr` (conditional or unconditional),
/// - It NEVER writes `r14` (`lr`).
///
/// Same-mode callers (`caller_thumb == callee_thumb`) can elide the post-call return-PC check.
fn is_pure_return_function(text: &Segment, func: &DedupFunc) -> bool {
    for &addr in &func.instructions {
        match func.mode {
            Mode::Thumb => {
                let Some(op16) = text.read16(addr) else {
                    return false;
                };
                let op = op16 as u32;
                match op >> 13 {
                    0b010 if (op & (1 << 12)) == 0 && (op & (1 << 11)) == 0 && (op & (1 << 10)) != 0 => {
                        let rd = (op & 7) | ((op >> 4) & 8);
                        let rs = (op >> 3) & 0xF;
                        match (op >> 8) & 3 {
                            0 | 2 if rd == 14 => return false, // ADD/MOV lr, Rs
                            2 if rd == 15 && rs != 14 => return false,
                            3 if (op & (1 << 7)) != 0 || rs != 14 => return false,
                            _ => {}
                        }
                    }
                    0b101
                        if (op & (1 << 12)) != 0
                            && matches!((op >> 8) & 0xF, 0b1100 | 0b1101)
                            && (op & (1 << 8)) != 0 =>
                    {
                        return false; // POP {..., pc}
                    }
                    _ => {}
                }
            }
            Mode::Arm => {
                let Some(op) = text.read32(addr) else {
                    return false;
                };
                if (op >> 28) == 0xF {
                    continue;
                }
                match (op >> 25) & 7 {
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
                                if (writeback && rn == 14)
                                    || (load && rd == 14)
                                    || (kind == 2 && !load && (rd == 13 || rd == 14))
                                    || (pair && writeback && rn == 14)
                                {
                                    return false;
                                }
                            } else if (op & (1 << 24)) != 0 {
                                let rd = (op >> 12) & 0xF;
                                if rd == 14 {
                                    return false;
                                }
                                if (op & (1 << 23)) != 0 {
                                    let size = (op >> 21) & 3;
                                    let load = (op & (1 << 20)) != 0;
                                    if load && size == 0b01 && rd == 13 {
                                        return false; // LDREXD r13, r14
                                    }
                                }
                            } else {
                                match (op >> 21) & 7 {
                                    0b000 | 0b001 if ((op >> 16) & 0xF) == 14 => return false,
                                    0b010 | 0b100..=0b111
                                        if ((op >> 16) & 0xF) == 14 || ((op >> 12) & 0xF) == 14 =>
                                    {
                                        return false;
                                    }
                                    _ => {}
                                }
                            }
                        } else if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
                            let rd = (op >> 12) & 0xF;
                            match (op >> 4) & 0xF {
                                0b0000 => {
                                    if (op & (1 << 21)) == 0 && rd == 14 {
                                        return false; // MRS lr, CPSR
                                    }
                                }
                                0b0001 if ((op >> 21) & 3) == 0b11 => {
                                    if rd == 14 {
                                        return false; // CLZ lr, Rm
                                    }
                                }
                                0b0001 => {
                                    if (op & 0x0FFF_FFFF) != 0x012F_FF1E {
                                        return false;
                                    }
                                }
                                0b0101 => {
                                    if rd == 14 {
                                        return false; // saturating into lr
                                    }
                                }
                                kind if (kind & 0b1001) == 0b1000 => {
                                    let rd_h = (op >> 16) & 0xF;
                                    let rn_h = (op >> 12) & 0xF;
                                    let hkind = (op >> 21) & 3;
                                    if rd_h == 14 || (hkind == 0b10 && rn_h == 14) {
                                        return false;
                                    }
                                }
                                _ => return false,
                            }
                        } else {
                            let opcode = (op >> 21) & 0xF;
                            let rd = (op >> 12) & 0xF;
                            let compare = (8..=11).contains(&opcode);
                            if !compare && rd == 14 {
                                return false;
                            }
                            if !compare && rd == 15 && (op & 0x0FFF_FFFF) != 0x01A0_F00E {
                                return false;
                            }
                        }
                    }
                    0b001 if !((op >> 23) & 3 == 0b10 && (op & (1 << 20)) == 0) => {
                        let opcode = (op >> 21) & 0xF;
                        let rd = (op >> 12) & 0xF;
                        if !(8..=11).contains(&opcode) && (rd == 14 || rd == 15) {
                            return false;
                        }
                    }
                    0b010 | 0b011 if (op >> 25) & 7 == 0b010 || (op & 0x10) == 0 => {
                        let rn = (op >> 16) & 0xF;
                        let rd = (op >> 12) & 0xF;
                        let pre = (op & (1 << 24)) != 0;
                        let writeback = !pre || (op & (1 << 21)) != 0;
                        let load = (op & (1 << 20)) != 0;
                        if (writeback && rn == 14) || (load && (rd == 14 || rd == 15)) {
                            return false;
                        }
                    }
                    0b011 => {
                        let op1 = (op >> 20) & 0x1F;
                        match op1 >> 3 {
                            0b00 | 0b01 if ((op >> 12) & 0xF) == 14 => return false,
                            0b10 if ((op >> 16) & 0xF) == 14
                                || (op1 == 0b10100 && ((op >> 12) & 0xF) == 14) =>
                            {
                                return false;
                            }
                            0b11 if ((op >> 16) & 0xF) == 14 => return false,
                            _ => {}
                        }
                    }
                    0b100 => {
                        let rn = (op >> 16) & 0xF;
                        let writeback = (op & (1 << 21)) != 0;
                        let load = (op & (1 << 20)) != 0;
                        let list = op & 0xFFFF;
                        if (writeback && rn == 14) || (load && (list & ((1 << 14) | (1 << 15))) != 0)
                        {
                            return false;
                        }
                    }
                    0b110 => {
                        if ((op >> 21) & 0x7F) == 0b110_0010 {
                            let load = (op & (1 << 20)) != 0;
                            let rt = (op >> 12) & 0xF;
                            let rt2 = (op >> 16) & 0xF;
                            if load && (rt == 14 || rt2 == 14) {
                                return false;
                            }
                        } else {
                            let writeback = (op & (1 << 21)) != 0;
                            let rn = (op >> 16) & 0xF;
                            if writeback && rn == 14 {
                                return false;
                            }
                        }
                    }
                    0b111 if (op & 0x10) != 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
                        let load = (op & (1 << 20)) != 0;
                        let rt = (op >> 12) & 0xF;
                        if load && rt == 14 {
                            return false;
                        }
                    }
                    0b111
                        if (op & 0x10) != 0
                            && (op & 0x0FFF_0FFF) == 0x0E1D_0F70
                            && ((op >> 12) & 0xF) == 14 =>
                    {
                        return false; // MRC TLS into lr
                    }
                    _ => {}
                }
            }
        }
    }
    true
}

/// Returns true iff starting from `func.entry`, linear straight-line flag-neutral ops reach an
/// unconditional `FLAG_ALL` writer with `reads == 0` before any branch, call, or flag reader.
fn is_kills_flags_on_entry(text: &Segment, func: &DedupFunc) -> bool {
    let insns = &func.instructions;
    let Ok(start_idx) = insns.binary_search(&func.entry) else {
        return false;
    };
    let mut expected = func.entry;
    for &addr in &insns[start_idx..insns.len().min(start_idx + 16)] {
        if addr != expected {
            return false;
        }
        let (reads, writes, falls_through, sz) = insn_flag_effect(func.mode, text, addr);
        if reads != 0 {
            return false;
        }
        if writes == FLAG_ALL {
            return true;
        }
        if !falls_through {
            return false;
        }
        expected = addr.wrapping_add(sz);
    }
    false
}

/// If `addr` is an unconditional direct `BL`/`BLX` targeting a `kills_flags_on_entry` function,
/// returns `Some((0, FLAG_ALL))`.
fn direct_bl_kills_flags(
    mode: Mode,
    text: &Segment,
    addr: u32,
    kills_flags_on_entry: &AddrBitSet,
) -> Option<(u8, u8)> {
    let t_key = match mode {
        Mode::Arm => {
            let op = text.read32(addr)?;
            if op & 0xFE00_0000 == 0xFA00_0000 {
                let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
                let offset = (s24 << 2) | (((op >> 24) & 1) << 1);
                key(addr.wrapping_add(8).wrapping_add(offset) & !1, Mode::Thumb)
            } else if (op >> 28) == 0xE && ((op >> 25) & 7) == 0b101 && (op & (1 << 24)) != 0 {
                let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
                key(addr.wrapping_add(8).wrapping_add(s24 << 2), Mode::Arm)
            } else {
                return None;
            }
        }
        Mode::Thumb => {
            let op = text.read16(addr)? as u32;
            if (op >> 11) != 0b11110 {
                return None;
            }
            let second = text.read16(addr.checked_add(2)?)? as u32;
            let high = ((((op & 0x7FF) << 21) as i32 >> 21) << 12) as u32;
            let pc4 = addr.wrapping_add(4);
            let target = pc4.wrapping_add(high).wrapping_add((second & 0x7FF) << 1);
            match second >> 11 {
                0b11111 => key(target, Mode::Thumb),
                0b11101 => key(target & !3, Mode::Arm),
                _ => return None,
            }
        }
    };
    kills_flags_on_entry.contains(t_key).then_some((0, FLAG_ALL))
}

#[allow(clippy::too_many_arguments)]
fn compile_one_function_into(
    text: &Segment,
    known_targets: &AddrBitSet,
    leaf_targets: &AddrBitSet,
    pure_return_targets: &AddrBitSet,
    kills_flags_on_entry: &AddrBitSet,
    func_idx: Option<u32>,
    func: &DedupFunc,
    options: CompileOptions,
    scratch: &mut FnScratch,
    chunk: &mut CompiledChunk,
) {
    emit_function_pass(
        text,
        known_targets,
        leaf_targets,
        pure_return_targets,
        kills_flags_on_entry,
        func_idx,
        func,
        &func.labels,
        options,
        scratch,
    );
    if !scratch.interpreted_addrs.is_empty() {
        scratch.tmp_interpreted.clear();
        std::mem::swap(&mut scratch.tmp_interpreted, &mut scratch.interpreted_addrs);
        scratch.resumable_labels.clear();
        scratch.resumable_labels.extend_from_slice(&func.labels);
        for &addr in &scratch.tmp_interpreted {
            if let Ok(pos) = func.instructions.binary_search(&addr) {
                if let Some(&next) = func.instructions.get(pos + 1) {
                    scratch.resumable_labels.push(next);
                }
            }
        }
        scratch.resumable_labels.sort_unstable();
        scratch.resumable_labels.dedup();
        // Temporarily swap out resumable_labels so scratch can be passed mutably.
        let resumable = std::mem::take(&mut scratch.resumable_labels);
        emit_function_pass(
            text,
            known_targets,
            leaf_targets,
            pure_return_targets,
            kills_flags_on_entry,
            func_idx,
            func,
            &resumable,
            options,
            scratch,
        );
        scratch.resumable_labels = resumable;
    }

    if scratch.has_simple_loop {
        let pad = (32 - (chunk.code.len() & 31)) & 31;
        if pad != 0 {
            chunk.code.resize(chunk.code.len() + pad, 0x90);
        }
    }
    let base_off = chunk.code.len() as u32;
    chunk.code.extend_from_slice(scratch.buf.bytes());

    let label_start = chunk.labels.len() as u32;
    let mut entry_local = u32::MAX;
    for &(label_addr, local_byte) in &scratch.label_map {
        chunk.labels.push((key(label_addr, func.mode), base_off + local_byte));
        if label_addr == func.entry {
            entry_local = local_byte;
        }
    }
    let label_len = (chunk.labels.len() as u32) - label_start;

    let reloc_start = chunk.relocs.len() as u32;
    for rel in &scratch.relocs {
        chunk.relocs.push((base_off + rel.local_disp_pos, rel.kind));
    }
    let reloc_len = (chunk.relocs.len() as u32) - reloc_start;

    let span_start = chunk.spans.len() as u32;
    chunk.spans.extend_from_slice(&scratch.spans);
    let span_len = (chunk.spans.len() as u32) - span_start;

    chunk.funcs.push(ChunkFuncMeta {
        entry: func.entry,
        mode: func.mode,
        base_off,
        entry_local,
        label_start,
        label_len,
        reloc_start,
        reloc_len,
        span_start,
        span_len,
    });
}

#[allow(dead_code)]
pub(crate) struct UnpatchedX64Fn {
    pub code: Vec<u8>,
    pub align: usize,
    pub entry_key: u32,
    pub entry_local: u32,
    pub labels: Vec<(u32, u32)>,
    pub spans: Vec<(u32, u32)>,
    pub(crate) relocs: Vec<(u32, RelocKind)>,
}

#[allow(dead_code)]
impl UnpatchedX64Fn {
    pub(crate) fn patch_for_slab(
        &mut self,
        base_offset: usize,
        stubs: &RuntimeStubs,
    ) -> Result<(), String> {
        for &(disp_pos_u32, kind) in &self.relocs {
            let disp_pos = disp_pos_u32 as usize;
            let end = disp_pos
                .checked_add(4)
                .ok_or_else(|| "x86_64 lazy reloc offset overflow".to_owned())?;
            if end > self.code.len() {
                return Err(format!(
                    "x86_64 lazy reloc at {disp_pos} out of bounds for code length {}",
                    self.code.len()
                ));
            }
            let target = match kind {
                RelocKind::StubJmp(s) | RelocKind::StubCall(s) => stubs.byte_of(s),
                RelocKind::DirectCall(t_key) if t_key == self.entry_key => base_offset,
                RelocKind::DirectCall(_) => stubs.indirect_call,
                RelocKind::DirectTailJump(t_key) if t_key == self.entry_key => base_offset
                    .checked_add(self.entry_local as usize)
                    .ok_or_else(|| "x86_64 lazy tail-jump target overflow".to_owned())?,
                RelocKind::DirectTailJump(_) => stubs.indirect_jump,
            };
            let target_i64 =
                i64::try_from(target).map_err(|_| "x86_64 lazy target offset overflow".to_owned())?;
            let next_ip = i64::try_from(base_offset)
                .ok()
                .and_then(|b| b.checked_add(disp_pos as i64))
                .and_then(|p| p.checked_add(4))
                .ok_or_else(|| "x86_64 lazy next_ip overflow".to_owned())?;
            let diff = target_i64
                .checked_sub(next_ip)
                .ok_or_else(|| "x86_64 lazy branch displacement overflow".to_owned())?;
            let rel = i32::try_from(diff).map_err(|_| {
                format!("x86_64 lazy branch displacement {diff} exceeds ±2 GiB")
            })?;
            self.code[disp_pos..end].copy_from_slice(&rel.to_le_bytes());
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
) -> Option<UnpatchedX64Fn> {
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
    let mut known_targets = AddrBitSet::for_segment(text);
    known_targets.insert(self_key);

    let mut leaf_targets = AddrBitSet::for_segment(text);
    let mut pure_return_targets = AddrBitSet::for_segment(text);
    let mut kills_flags_on_entry = AddrBitSet::for_segment(text);
    if is_pure_leaf_function(text, &func) {
        leaf_targets.insert(self_key);
        if is_pure_return_function(text, &func) {
            pure_return_targets.insert(self_key);
        }
    }
    if is_kills_flags_on_entry(text, &func) {
        kills_flags_on_entry.insert(self_key);
    }

    let mut scratch = FnScratch::default();
    let mut chunk = CompiledChunk {
        code: Vec::with_capacity(func.instructions.len() * 16 + 32),
        funcs: Vec::with_capacity(1),
        labels: Vec::with_capacity(func.labels.len() + 2),
        relocs: Vec::with_capacity(4),
        spans: Vec::with_capacity(2),
    };
    compile_one_function_into(
        text,
        &known_targets,
        &leaf_targets,
        &pure_return_targets,
        &kills_flags_on_entry,
        None,
        &func,
        options,
        &mut scratch,
        &mut chunk,
    );

    let fm = chunk.funcs.pop()?;
    if fm.entry_local == u32::MAX || chunk.code.is_empty() {
        return None;
    }
    debug_assert_eq!(fm.base_off, 0);
    let align = 32;
    Some(UnpatchedX64Fn {
        code: chunk.code,
        align,
        entry_key: self_key,
        entry_local: fm.entry_local,
        labels: chunk.labels,
        spans: chunk.spans,
        relocs: chunk.relocs,
    })
}

/// Conservative intra-block flag effect for a single guest instruction:
/// `(reads, writes, always_falls_through, size_bytes)`.
/// Any unknown, control-flow, conditional-branch, or potentially-interpreted instruction
/// conservatively returns `(FLAG_ALL, 0, false, size)`.
fn insn_flag_effect(mode: Mode, text: &Segment, addr: u32) -> (u8, u8, bool, u32) {
    if mode == Mode::Thumb {
        let op16 = text.read16(addr).unwrap_or(0);
        let op = op16 as u32;
        let second = addr.checked_add(2).and_then(|n| text.read16(n));
        let sz = decode_thumb(op16, second, addr).1;
        let (reads, writes, falls_through) = match op >> 13 {
            0b000 if ((op >> 11) & 3) == 0b11 => (0, FLAG_ALL, true), // ADDS/SUBS 3-reg/imm3
            0b000 => {
                // LSLS/LSRS/ASRS imm5
                let kind = (op >> 11) & 3;
                let amt = (op >> 6) & 0x1F;
                if kind == 0 && amt == 0 {
                    (0, FLAG_NZ, true)
                } else {
                    (0, FLAG_NZC, true)
                }
            }
            0b001 => {
                // MOVS / CMP / ADDS / SUBS imm8
                if ((op >> 11) & 3) == 0 {
                    (0, FLAG_NZ, true)
                } else {
                    (0, FLAG_ALL, true)
                }
            }
            0b010 if (op & (1 << 12)) != 0 => (0, 0, true), // reg-offset LDR/STR
            0b010 if (op & (1 << 11)) != 0 => (0, 0, true), // PC-rel LDR
            0b010 if (op & (1 << 10)) != 0 => {
                let rd = (op & 7) | ((op >> 4) & 8);
                match (op >> 8) & 3 {
                    0 | 2 if rd != 15 => (0, 0, true),
                    1 => (0, FLAG_ALL, true), // CMP hi-reg
                    _ => (FLAG_ALL, 0, false),
                }
            }
            0b010 => match (op >> 6) & 0xF {
                0x0 | 0x1 | 0x8 | 0xC | 0xD | 0xE | 0xF => (0, FLAG_NZ, true),
                0x2 | 0x3 | 0x4 | 0x7 => (FLAG_C, FLAG_NZ, true), // reg-shift preserves C if Rs==0
                0x5 | 0x6 => (FLAG_C, FLAG_ALL, true),            // ADC / SBC
                _ => (0, FLAG_ALL, true),                         // NEG / CMP / CMN
            },
            0b011 | 0b100 => (0, 0, true), // imm LDR/STR/LDRH/STRH/SP-rel
            0b101 if (op & (1 << 12)) == 0 => (0, 0, true), // ADD Rd, PC/SP, #imm
            0b101 => match (op >> 8) & 0xF {
                0b0000 | 0b0010 | 0b0110 | 0b1111 => (0, 0, true),
                0b1010 if ((op >> 6) & 3) != 2 => (0, 0, true),
                0b0100 | 0b0101 => {
                    // PUSH
                    let count = (op & 0xFF).count_ones() + (((op & (1 << 8)) != 0) as u32);
                    if count > 0 { (0, 0, true) } else { (FLAG_ALL, 0, false) }
                }
                0b1100 | 0b1101 => {
                    // POP (only falls through if PC not popped and list non-empty)
                    let extra = (op & (1 << 8)) != 0;
                    let count = (op & 0xFF).count_ones();
                    if !extra && count > 0 { (0, 0, true) } else { (FLAG_ALL, 0, false) }
                }
                _ => (FLAG_ALL, 0, false),
            },
            0b110 if (op & (1 << 12)) == 0 => (0, 0, true), // LDMIA/STMIA
            _ => (FLAG_ALL, 0, false),                      // Bcc, SVC, B, BL, BLX, UDF
        };
        return (reads, writes, falls_through, sz);
    }

    // ARM 32-bit instruction
    let op = text.read32(addr).unwrap_or(0);
    let cond = op >> 28;
    if cond == 0xF {
        if op & 0xFFF0_00F0 == 0xF570_0010 || matches!((op >> 25) & 7, 0b010 | 0b011) {
            return (0, 0, true, 4); // CLREX / PLD / barriers
        }
        return (FLAG_ALL, 0, false, 4);
    }

    let (body_reads, body_writes, falls_through) = match (op >> 25) & 7 {
        0b000 => {
            if (op & 0x90) == 0x90 {
                if ((op >> 5) & 3) != 0 {
                    // arm_extra_transfer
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
                        (FLAG_ALL, 0, false)
                    } else {
                        (0, 0, true)
                    }
                } else if (op & (1 << 24)) != 0 {
                    // swap / exclusive
                    let rd = (op >> 12) & 0xF;
                    if (op & (1 << 23)) != 0 {
                        let rm = op & 0xF;
                        let size = (op >> 21) & 3;
                        let load = (op & (1 << 20)) != 0;
                        if rd == 15 || (size == 0b01 && (if load { rd } else { rm }) >= 14) {
                            (FLAG_ALL, 0, false)
                        } else {
                            (0, 0, true)
                        }
                    } else if rd == 15 {
                        (FLAG_ALL, 0, false)
                    } else {
                        (0, 0, true)
                    }
                } else {
                    match (op >> 21) & 7 {
                        0b000 | 0b001 => {
                            let rd = (op >> 16) & 0xF;
                            if rd == 15 {
                                (FLAG_ALL, 0, false)
                            } else {
                                let w = if (op & (1 << 20)) != 0 { FLAG_NZ } else { 0 };
                                (0, w, true)
                            }
                        }
                        kind @ (0b010 | 0b100..=0b111) => {
                            let hi = (op >> 16) & 0xF;
                            let lo = (op >> 12) & 0xF;
                            if hi == 15 || lo == 15 {
                                (FLAG_ALL, 0, false)
                            } else {
                                let w = if kind != 0b010 && (op & (1 << 20)) != 0 { FLAG_NZ } else { 0 };
                                (0, w, true)
                            }
                        }
                        _ => (FLAG_ALL, 0, false),
                    }
                }
            } else if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
                let rd = (op >> 12) & 0xF;
                match (op >> 4) & 0xF {
                    0b0001 if ((op >> 21) & 3) == 0b11 && rd != 15 => (0, 0, true), // CLZ
                    0b0101 if rd != 15 => (0, 0, true),                             // saturating
                    kind if (kind & 0b1001) == 0b1000 => {
                        let rd_h = (op >> 16) & 0xF;
                        let rn_h = (op >> 12) & 0xF;
                        let hkind = (op >> 21) & 3;
                        if rd_h == 15 || (hkind == 0b10 && rn_h == 15) {
                            (FLAG_ALL, 0, false)
                        } else {
                            (0, 0, true)
                        }
                    }
                    _ => (FLAG_ALL, 0, false), // MRS, MSR, BX, BLX, other
                }
            } else {
                arm_dp_flag_effect(op)
            }
        }
        0b001 if (op >> 23) & 3 == 0b10 && (op & (1 << 20)) == 0 => {
            if (op & (1 << 21)) != 0 && ((op >> 16) & 0xF) == 0 {
                (0, 0, true) // NOP / yield / hints
            } else {
                (FLAG_ALL, 0, false) // MSR
            }
        }
        0b001 => arm_dp_flag_effect(op),
        0b010 => arm_single_transfer_flag_effect(op),
        0b011 if (op & 0x10) != 0 => (FLAG_ALL, 0, false), // media (conservative)
        0b011 => arm_single_transfer_flag_effect(op),
        0b100 => {
            // LDM / STM
            let rn = (op >> 16) & 0xF;
            let load = (op & (1 << 20)) != 0;
            let list = op & 0xFFFF;
            if (op & (1 << 22)) != 0 || list == 0 || rn == 15 || (load && (list & (1 << 15)) != 0) {
                (FLAG_ALL, 0, false)
            } else {
                (0, 0, true)
            }
        }
        0b101 => (FLAG_ALL, 0, false), // B / BL
        0b110 => {
            // vfp_load_store
            let coproc = (op >> 8) & 0xF;
            let _writeback = (op & (1 << 21)) != 0;
            let rn = (op >> 16) & 0xF;
            if coproc != 10 && coproc != 11 {
                (FLAG_ALL, 0, false)
            } else if ((op >> 21) & 0x7F) == 0b110_0010 {
                let rt = (op >> 12) & 0xF;
                let rt2 = (op >> 16) & 0xF;
                if rt == 15 || rt2 == 15 { (FLAG_ALL, 0, false) } else { (0, 0, true) }
            } else {
                let pre = (op & (1 << 24)) != 0;
                let writeback = (op & (1 << 21)) != 0;
                let is_scalar = pre && !writeback;
                let imm8 = op & 0xFF;
                if (writeback && rn == 15)
                    || (!is_scalar && (imm8 == 0 || (coproc == 11 && imm8 <= 1)))
                {
                    (FLAG_ALL, 0, false)
                } else {
                    (0, 0, true)
                }
            }
        }
        0b111 if (op & (1 << 24)) != 0 => (FLAG_ALL, 0, false), // SVC
        0b111 if (op & 0x10) != 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
            // vfp_register_transfer
            let coproc = (op >> 8) & 0xF;
            let load = (op & (1 << 20)) != 0;
            let rt = (op >> 12) & 0xF;
            match (coproc, (op >> 21) & 7) {
                (10 | 11, 7) if ((op >> 16) & 0xF) == 1 => {
                    if load && rt == 15 {
                        (0, FLAG_ALL, true) // VMRS APSR_nzcv, FPSCR
                    } else {
                        (0, 0, true)
                    }
                }
                (10 | 11, 0) | (11, 1) if rt != 15 => (0, 0, true),
                _ => (FLAG_ALL, 0, false),
            }
        }
        0b111 if (op & 0x10) != 0 => {
            let rd = (op >> 12) & 0xF;
            let data_cache = (op & 0x0FFF_0F10) == 0x0E07_0F10 && !matches!(op & 0xF, 5 | 7 | 13);
            if ((op & 0x0FFF_0FFF) == 0x0E1D_0F70 && rd != 15) || data_cache {
                (0, 0, true)
            } else {
                (FLAG_ALL, 0, false)
            }
        }
        _ => {
            // vfp_data_processing (never touches ARM NZCV)
            let coproc = (op >> 8) & 0xF;
            let negate = (op & (1 << 6)) != 0;
            let opc = (op >> 20) & 0b1011;
            if (coproc == 10 || coproc == 11)
                && matches!(
                    (opc, negate),
                    (0b0000..=0b0011, _) | (0b1000, false)
                )
            {
                (0, 0, true)
            } else if (coproc == 10 || coproc == 11) && (opc, negate) == (0b1011, true) {
                let top = (op & (1 << 7)) != 0;
                match ((op >> 16) & 0xF, top) {
                    (0b0000 | 0b0001 | 0b0100 | 0b0101 | 0b1000 | 0b1100 | 0b1101, _)
                    | (0b0111, true) => (0, 0, true),
                    _ => (FLAG_ALL, 0, false),
                }
            } else {
                (FLAG_ALL, 0, false)
            }
        }
    };

    if cond < 0xE {
        // Conditional ARM instruction: reads condition flags and may not execute (writes = 0).
        (FLAG_ALL, 0, falls_through, 4)
    } else {
        (body_reads, body_writes, falls_through, 4)
    }
}

fn arm_dp_flag_effect(op: u32) -> (u8, u8, bool) {
    let opcode = (op >> 21) & 0xF;
    let set_flags = (op & (1 << 20)) != 0;
    let rd = (op >> 12) & 0xF;
    let compare = (8..=11).contains(&opcode);
    if rd == 15 && !compare {
        return (FLAG_ALL, 0, false);
    }
    let logical = matches!(opcode, 0 | 1 | 8 | 9 | 12..=15);
    let mut reads = if matches!(opcode, 5..=7) { FLAG_C } else { 0 };
    let mut shifter_writes_c = false;
    if (op & (1 << 25)) != 0 {
        let rotate = (op >> 8) & 0xF;
        if rotate != 0 {
            shifter_writes_c = true;
        }
    } else if (op & (1 << 4)) != 0 {
        // Register shift: Shift*C reads old C when Rs == 0.
        if set_flags && logical {
            reads |= FLAG_C;
        }
    } else {
        let kind = (op >> 5) & 3;
        let amount = (op >> 7) & 0x1F;
        if kind == 3 && amount == 0 {
            reads |= FLAG_C; // RRX reads C
            shifter_writes_c = true;
        } else if !(kind == 0 && amount == 0) {
            shifter_writes_c = true;
        }
    }
    let writes = if !set_flags {
        0
    } else if logical {
        if shifter_writes_c { FLAG_NZC } else { FLAG_NZ }
    } else {
        FLAG_ALL
    };
    (reads, writes, true)
}

fn arm_single_transfer_flag_effect(op: u32) -> (u8, u8, bool) {
    let rn = (op >> 16) & 0xF;
    let rd = (op >> 12) & 0xF;
    let pre = (op & (1 << 24)) != 0;
    let writeback = !pre || (op & (1 << 21)) != 0;
    let load = (op & (1 << 20)) != 0;
    if (writeback && rn == 15) || (load && rd == 15) {
        return (FLAG_ALL, 0, false);
    }
    let reads = if (op & (1 << 25)) != 0 && ((op >> 5) & 3) == 3 && ((op >> 7) & 0x1F) == 0 {
        FLAG_C // RRX offset
    } else {
        0
    };
    (reads, 0, true)
}

fn compute_live_flags(
    mode: Mode,
    text: &Segment,
    insns: &[u32],
    labels: &[u32],
    kills_flags_on_entry: &AddrBitSet,
    live_after: &mut Vec<u8>,
    live_in: &mut Vec<u8>,
) {
    live_after.clear();
    live_after.resize(insns.len(), FLAG_ALL);
    live_in.clear();
    live_in.resize(insns.len(), FLAG_ALL);
    let mut live = FLAG_ALL;
    let mut lbl_end = labels.len();
    for i in (0..insns.len()).rev() {
        let addr = insns[i];
        if let Some((reads, writes)) = direct_bl_kills_flags(mode, text, addr, kills_flags_on_entry)
        {
            live_after[i] = FLAG_ALL;
            live = (FLAG_ALL & !writes) | reads;
            live_in[i] = live;
            continue;
        }
        let (reads, writes, falls_through, size) = insn_flag_effect(mode, text, addr);
        let next_in_same_block = match insns.get(i + 1) {
            Some(&next_addr) => {
                while lbl_end > 0 && labels[lbl_end - 1] > next_addr {
                    lbl_end -= 1;
                }
                let next_is_lbl = lbl_end > 0 && labels[lbl_end - 1] == next_addr;
                next_addr == addr.wrapping_add(size) && !next_is_lbl
            }
            None => false,
        };
        if !next_in_same_block || !falls_through {
            live = FLAG_ALL;
        }
        live_after[i] = live;
        live = if falls_through { (live & !writes) | reads } else { FLAG_ALL };
        live_in[i] = live;
    }
}

fn fused_x86_cc(arm_cond: u32, kind: FlagKind) -> Option<u8> {
    match (kind, arm_cond) {
        (_, 0) => Some(cc::E),
        (_, 1) => Some(cc::NE),
        (_, 4) => Some(cc::S),
        (_, 5) => Some(cc::NS),
        (FlagKind::Sub, 2) => Some(cc::NC),
        (FlagKind::Sub, 3) => Some(cc::C),
        (FlagKind::Sub, 6) => Some(cc::O),
        (FlagKind::Sub, 7) => Some(cc::NO),
        (FlagKind::Sub, 8) => Some(cc::A),
        (FlagKind::Sub, 9) => Some(cc::BE),
        (FlagKind::Sub, 10) => Some(cc::GE),
        (FlagKind::Sub, 11) => Some(cc::L),
        (FlagKind::Sub, 12) => Some(cc::G),
        (FlagKind::Sub, 13) => Some(cc::LE),
        (FlagKind::Add, 2) => Some(cc::C),
        (FlagKind::Add, 3) => Some(cc::NC),
        (FlagKind::Add, 6) => Some(cc::O),
        (FlagKind::Add, 7) => Some(cc::NO),
        (FlagKind::Add, 10) => Some(cc::GE),
        (FlagKind::Add, 11) => Some(cc::L),
        (FlagKind::Add, 12) => Some(cc::G),
        (FlagKind::Add, 13) => Some(cc::LE),
        _ => None,
    }
}

fn fusable_flag_setter(mode: Mode, op: u32) -> Option<FlagKind> {
    if mode == Mode::Thumb {
        return match op >> 13 {
            0b000 if ((op >> 11) & 3) == 0b11 => {
                Some(if (op & (1 << 9)) != 0 { FlagKind::Sub } else { FlagKind::Add })
            }
            0b001 => match (op >> 11) & 3 {
                0 => Some(FlagKind::Logical),
                1 | 3 => Some(FlagKind::Sub),
                _ => Some(FlagKind::Add),
            },
            0b010 if (op & (1 << 12)) == 0 && (op & (1 << 11)) == 0 && (op & (1 << 10)) != 0 => {
                if ((op >> 8) & 3) == 1 { Some(FlagKind::Sub) } else { None }
            }
            0b010 if (op & (1 << 12)) == 0 && (op & (1 << 11)) == 0 => match (op >> 6) & 0xF {
                0x0 | 0x1 | 0x8 | 0xC | 0xD | 0xE | 0xF => Some(FlagKind::Logical),
                0x5 | 0xB => Some(FlagKind::Add),
                0x6 | 0x9 | 0xA => Some(FlagKind::Sub),
                _ => None,
            },
            _ => None,
        };
    }
    if (op >> 28) != 0xE {
        return None;
    }
    let class = (op >> 25) & 7;
    if class != 0b000 && class != 0b001 {
        return None;
    }
    if class == 0b000
        && ((op & 0x90) == 0x90 || (((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0))
    {
        return None;
    }
    let set_flags = (op & (1 << 20)) != 0;
    let opcode = (op >> 21) & 0xF;
    let rd = (op >> 12) & 0xF;
    if !set_flags || (rd == 15 && !(8..=11).contains(&opcode)) {
        return None;
    }
    if class == 0b001 {
        // Immediate form
        match opcode {
            2 | 3 | 6 | 7 | 10 => Some(FlagKind::Sub),
            4 | 5 | 11 => Some(FlagKind::Add),
            0 | 1 | 8 | 9 | 12..=15 if ((op >> 8) & 0xF) == 0 => Some(FlagKind::Logical),
            _ => None,
        }
    } else if (op & (1 << 4)) != 0 {
        None
    } else {
        let kind = (op >> 5) & 3;
        let amount = (op >> 7) & 0x1F;
        match opcode {
            2 | 3 | 6 | 7 | 10 => Some(FlagKind::Sub),
            4 | 5 | 11 => Some(FlagKind::Add),
            0 | 1 | 8 | 9 | 12..=15 if kind == 0 && amount == 0 => Some(FlagKind::Logical),
            _ => None,
        }
    }
}

fn local_cond_branch(mode: Mode, op: u32, addr: u32, labels: &[u32]) -> Option<(u32, u32)> {
    if mode == Mode::Thumb {
        if (op >> 12) == 0b1101 {
            let c = (op >> 8) & 0xF;
            if c < 14 {
                let s8 = (((op & 0xFF) << 24) as i32 >> 24) as u32;
                let target = addr.wrapping_add(4).wrapping_add(s8 << 1);
                if has_label(labels, target) {
                    return Some((c, target));
                }
            }
        }
        None
    } else {
        let c = op >> 28;
        if c < 14 && ((op >> 25) & 7) == 0b101 && (op & (1 << 24)) == 0 {
            let off = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
            let target = addr.wrapping_add(8).wrapping_add(off << 2);
            if has_label(labels, target) {
                return Some((c, target));
            }
        }
        None
    }
}

#[inline(always)]
fn cond_arm_return(op: u32) -> Option<(u32, bool)> {
    let cond = op >> 28;
    if cond >= 0xE {
        return None;
    }
    match op & 0x0FFF_FFFF {
        0x012F_FF1E => Some((cond, true)),  // BX<cond> lr
        0x01A0_F00E => Some((cond, false)), // MOV<cond> pc, lr
        _ => None,
    }
}

fn loop_insn_size(mode: Mode, text: &Segment, addr: u32) -> u32 {
    if mode == Mode::Thumb {
        let op16 = text.read16(addr).unwrap_or(0);
        let sec16 = addr.checked_add(2).and_then(|n| text.read16(n));
        decode_thumb(op16, sec16, addr).1
    } else {
        4
    }
}

/// Returns `(target, is_cond, is_call)` for direct `B`/`B<cond>`/`BL`/`BLX imm` instructions.
fn direct_branch_target(mode: Mode, text: &Segment, addr: u32) -> Option<(u32, bool, bool)> {
    match mode {
        Mode::Arm => {
            let op = text.read32(addr)?;
            let cond = op >> 28;
            if cond == 0xF {
                if op & 0xFE00_0000 == 0xFA00_0000 {
                    let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
                    let offset = (s24 << 2) | (((op >> 24) & 1) << 1);
                    return Some((addr.wrapping_add(8).wrapping_add(offset) & !1, false, true));
                }
                return None;
            }
            if ((op >> 25) & 7) == 0b101 {
                let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
                let target = addr.wrapping_add(8).wrapping_add(s24 << 2);
                let is_call = (op & (1 << 24)) != 0;
                return Some((target, cond < 0xE, is_call));
            }
            None
        }
        Mode::Thumb => {
            let op = text.read16(addr)? as u32;
            match op >> 13 {
                0b110 if (op & (1 << 12)) != 0 => {
                    let c = (op >> 8) & 0xF;
                    if c < 14 {
                        let s8 = (((op & 0xFF) << 24) as i32 >> 24) as u32;
                        Some((addr.wrapping_add(4).wrapping_add(s8 << 1), true, false))
                    } else {
                        None
                    }
                }
                0b111 => match op >> 11 {
                    0b11100 => {
                        let s11 = (((op & 0x7FF) << 21) as i32 >> 21) as u32;
                        Some((addr.wrapping_add(4).wrapping_add(s11 << 1), false, false))
                    }
                    0b11110 => {
                        let second = text.read16(addr.checked_add(2)?)? as u32;
                        if !matches!(second >> 11, 0b11111 | 0b11101) {
                            return None;
                        }
                        let high = ((((op & 0x7FF) << 21) as i32 >> 21) << 12) as u32;
                        let pc4 = addr.wrapping_add(4);
                        let target = pc4.wrapping_add(high).wrapping_add((second & 0x7FF) << 1);
                        let target = if (second >> 11) == 0b11111 { target } else { target & !3 };
                        Some((target, false, true))
                    }
                    _ => None,
                },
                _ => None,
            }
        }
    }
}

fn prev_may_fallthrough(mode: Mode, text: &Segment, addr: u32) -> bool {
    match mode {
        Mode::Arm => {
            let Some(op) = text.read32(addr) else { return false };
            let cond = op >> 28;
            if cond == 0xF {
                return (op & 0xFE00_0000) == 0xFA00_0000
                    || (op & 0xFFF0_00F0) == 0xF570_0010
                    || matches!((op >> 25) & 7, 0b010 | 0b011);
            }
            if cond < 0xE {
                return true;
            }
            match (op >> 25) & 7 {
                0b101 => (op & (1 << 24)) != 0, // BL falls through; B does not
                0b000 if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 => {
                    !matches!((op >> 4) & 0xF, 0b0001) || ((op >> 21) & 3) == 0b11
                }
                0b000 | 0b001 => {
                    let opcode = (op >> 21) & 0xF;
                    let rd = (op >> 12) & 0xF;
                    rd != 15 || (8..=11).contains(&opcode)
                }
                0b010 | 0b011 if (op >> 25) & 7 == 0b010 || (op & 0x10) == 0 => {
                    let load = (op & (1 << 20)) != 0;
                    let rd = (op >> 12) & 0xF;
                    !(load && rd == 15)
                }
                0b100 => {
                    let load = (op & (1 << 20)) != 0;
                    let list = op & 0xFFFF;
                    !(load && (list & (1 << 15)) != 0)
                }
                0b111 if (op & (1 << 24)) != 0 => false, // SVC
                _ => true,
            }
        }
        Mode::Thumb => {
            let Some(op16) = text.read16(addr) else { return false };
            let op = op16 as u32;
            match op >> 13 {
                0b010 if (op & (1 << 12)) == 0 && (op & (1 << 11)) == 0 && (op & (1 << 10)) != 0 => {
                    let rd = (op & 7) | ((op >> 4) & 8);
                    match (op >> 8) & 3 {
                        0 | 2 => rd != 15,
                        1 => true,
                        _ => (op & (1 << 7)) != 0, // BLX falls through; BX does not
                    }
                }
                0b101 if (op & (1 << 12)) != 0 && matches!((op >> 8) & 0xF, 0b1100 | 0b1101) => {
                    (op & (1 << 8)) == 0
                }
                0b110 if (op & (1 << 12)) != 0 => ((op >> 8) & 0xF) < 14,
                0b111 => (op >> 11) != 0b11100,
                _ => true,
            }
        }
    }
}

/// Conservative check for whether an instruction is allowed inside a single-basic-block simple loop
/// (no calls, no indirect jumps, no `SVC`/`UDF`/interpret, no `LDM`/`STM`/`VLDM`/`VSTM`/`VMSR`/`VMRS`/
/// `media_parallel`, no non-branch predicated ARM instructions, no unconditional `B` before `back_idx`).
fn insn_allowed_in_simple_loop(mode: Mode, text: &Segment, addr: u32, is_back: bool) -> bool {
    match mode {
        Mode::Thumb => {
            let Some(op16) = text.read16(addr) else { return false };
            let op = op16 as u32;
            match op >> 13 {
                0b000 | 0b001 | 0b011 | 0b100 => true,
                0b010 if (op & (1 << 12)) != 0 || (op & (1 << 11)) != 0 => true,
                0b010 if (op & (1 << 10)) != 0 => {
                    let rd = (op & 7) | ((op >> 4) & 8);
                    match (op >> 8) & 3 {
                        0 | 2 => rd != 15,
                        1 => true,
                        _ => false, // BX / BLX
                    }
                }
                0b010 => true,
                0b101 if (op & (1 << 12)) == 0 => true,
                0b101 => matches!((op >> 8) & 0xF, 0b0000 | 0b0010 | 0b0110 | 0b1111)
                    || (((op >> 8) & 0xF) == 0b1010 && ((op >> 6) & 3) != 2),
                0b110 if (op & (1 << 12)) != 0 => ((op >> 8) & 0xF) < 14, // B<cond> only
                0b110 => false, // LDMIA / STMIA
                _ => is_back && (op >> 11) == 0b11100, // unconditional B only at back_idx
            }
        }
        Mode::Arm => {
            let Some(op) = text.read32(addr) else { return false };
            let cond = op >> 28;
            if cond == 0xF {
                return (op & 0xFFF0_00F0) == 0xF570_0010 || matches!((op >> 25) & 7, 0b010 | 0b011);
            }
            if ((op >> 25) & 7) == 0b101 {
                if (op & (1 << 24)) != 0 {
                    return false; // BL
                }
                return cond < 0xE || is_back;
            }
            // Reject non-branch predicated instructions (they call `flush_vfp_cache()`).
            if cond < 0xE {
                return false;
            }
            match (op >> 25) & 7 {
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
                            !(writeback && rn == 15 || load && rd == 15)
                                && !(pair && ((rd & 1) != 0 || rd == 14))
                        } else if (op & (1 << 24)) != 0 {
                            let rd = (op >> 12) & 0xF;
                            if (op & (1 << 23)) != 0 {
                                let rm = op & 0xF;
                                let size = (op >> 21) & 3;
                                let load = (op & (1 << 20)) != 0;
                                rd != 15 && !(size == 0b01 && (if load { rd } else { rm }) >= 14)
                            } else {
                                rd != 15
                            }
                        } else {
                            match (op >> 21) & 7 {
                                0b000 | 0b001 => ((op >> 16) & 0xF) != 15,
                                0b010 | 0b100..=0b111 => {
                                    ((op >> 16) & 0xF) != 15 && ((op >> 12) & 0xF) != 15
                                }
                                _ => false,
                            }
                        }
                    } else if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
                        let rd = (op >> 12) & 0xF;
                        match (op >> 4) & 0xF {
                            0b0000 => {
                                if (op & (1 << 22)) != 0 {
                                    false
                                } else if (op & (1 << 21)) == 0 {
                                    rd != 15
                                } else {
                                    (((op >> 16) & 0xF) & 0b0011) == 0
                                }
                            }
                            0b0001 if ((op >> 21) & 3) == 0b11 => rd != 15,
                            0b0101 => rd != 15,
                            kind if (kind & 0b1001) == 0b1000 => {
                                let rd_h = (op >> 16) & 0xF;
                                let rn_h = (op >> 12) & 0xF;
                                let hkind = (op >> 21) & 3;
                                rd_h != 15 && !(hkind == 0b10 && rn_h == 15)
                            }
                            _ => false, // BX / BLX / other
                        }
                    } else {
                        let opcode = (op >> 21) & 0xF;
                        let rd = (op >> 12) & 0xF;
                        rd != 15 || (8..=11).contains(&opcode)
                    }
                }
                0b001 if (op >> 23) & 3 == 0b10 && (op & (1 << 20)) == 0 => {
                    if (op & (1 << 21)) != 0 && ((op >> 16) & 0xF) == 0 {
                        true
                    } else {
                        (op & (1 << 22)) == 0
                            && !((op & (1 << 21)) == 0 && ((op >> 12) & 0xF) == 15)
                            && !((op & (1 << 21)) != 0 && (((op >> 16) & 0xF) & 0b0011) != 0)
                    }
                }
                0b001 => {
                    let opcode = (op >> 21) & 0xF;
                    let rd = (op >> 12) & 0xF;
                    rd != 15 || (8..=11).contains(&opcode)
                }
                0b010 | 0b011 if (op >> 25) & 7 == 0b010 || (op & 0x10) == 0 => {
                    let rn = (op >> 16) & 0xF;
                    let rd = (op >> 12) & 0xF;
                    let pre = (op & (1 << 24)) != 0;
                    let writeback = !pre || (op & (1 << 21)) != 0;
                    let load = (op & (1 << 20)) != 0;
                    !(writeback && rn == 15 || load && rd == 15)
                }
                0b011 => {
                    // Reject `media_parallel` (`op1 >> 3 == 0b00`).
                    let op1 = (op >> 20) & 0x1F;
                    let op2 = (op >> 5) & 7;
                    match op1 >> 3 {
                        0b01 => {
                            let rd = (op >> 12) & 0xF;
                            rd != 15
                                && (matches!(
                                    (op1 & 7, op2),
                                    (0b000, 0 | 2 | 4 | 6) if op1 == 0b01000
                                ) || matches!(
                                    (op1 & 7, op2),
                                    (0b000 | 0b010 | 0b011 | 0b100 | 0b110 | 0b111, 0b011)
                                        | (0b011, 0b001 | 0b101)
                                        | (0b111, 0b001 | 0b101)
                                        | (0b010 | 0b110, 0b001)
                                ) || (op1 == 0b01000 && op2 == 0b101)
                                    || ((op2 & 1) == 0
                                        && matches!((op1 >> 2) & 0b111, 0b010 | 0b011)))
                        }
                        0b10 => {
                            let rd = (op >> 16) & 0xF;
                            let ra = (op >> 12) & 0xF;
                            rd != 15
                                && !(op1 == 0b10100 && ra == 15)
                                && matches!(op1, 0b10000 | 0b10100 | 0b10101)
                        }
                        _ => op1 == 0b11000 && op2 == 0 && ((op >> 16) & 0xF) != 15,
                    }
                }
                0b100 => false, // LDM / STM
                0b101 => false,
                0b110 => {
                    let coproc = (op >> 8) & 0xF;
                    if coproc != 10 && coproc != 11 {
                        return false;
                    }
                    if ((op >> 21) & 0x7F) == 0b110_0010 {
                        // VMOV s, s+1, r, r2
                        ((op >> 12) & 0xF) != 15 && ((op >> 16) & 0xF) != 15
                    } else {
                        // Allow scalar VLDR / VSTR only (reject VLDM / VSTM).
                        let pre = (op & (1 << 24)) != 0;
                        let writeback = (op & (1 << 21)) != 0;
                        pre && !writeback
                    }
                }
                0b111 if (op & (1 << 24)) != 0 => false, // SVC
                0b111 if (op & 0x10) != 0 && matches!((op >> 8) & 0xF, 10 | 11) => {
                    // Allow VMOV s, r / VMOV r, s only (reject VMSR / VMRS).
                    let coproc = (op >> 8) & 0xF;
                    let rt = (op >> 12) & 0xF;
                    matches!((coproc, (op >> 21) & 7), (10 | 11, 0) | (11, 1)) && rt != 15
                }
                0b111 if (op & 0x10) != 0 => {
                    let rd = (op >> 12) & 0xF;
                    let data_cache =
                        (op & 0x0FFF_0F10) == 0x0E07_0F10 && !matches!(op & 0xF, 5 | 7 | 13);
                    ((op & 0x0FFF_0FFF) == 0x0E1D_0F70 && rd != 15) || data_cache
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
                        matches!(
                            ((op >> 16) & 0xF, top),
                            (0b0000 | 0b0001 | 0b0100 | 0b0101 | 0b1000 | 0b1100 | 0b1101, _)
                                | (0b0111, true)
                        )
                    } else {
                        false
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LoopVfpStat {
    reg: VfpReg,
    read: bool,
    write: bool,
    no_lock: bool,
    count: u32,
}

fn record_vfp_stat(stats: &mut Vec<LoopVfpStat>, reg: VfpReg, read: bool, write: bool, no_lock: bool) {
    if let Some(s) = stats.iter_mut().find(|s| s.reg == reg) {
        s.read |= read;
        s.write |= write;
        s.no_lock |= no_lock;
        s.count = s.count.saturating_add(1);
    } else {
        stats.push(LoopVfpStat { reg, read, write, no_lock, count: 1 });
    }
}

fn collect_loop_vfp_regs(
    mode: Mode,
    text: &Segment,
    insns: &[u32],
    header_idx: usize,
    back_idx: usize,
) -> (Vec<VfpReg>, Vec<VfpReg>) {
    if mode != Mode::Arm {
        return (Vec::new(), Vec::new());
    }
    let mut stats: Vec<LoopVfpStat> = Vec::new();
    // Ops whose operands must ALL be locked if > VFP_SLOTS distinct regs exist:
    let mut dp_dsts: Vec<VfpReg> = Vec::new();
    let mut non_stream_regs: Vec<VfpReg> = Vec::new();
    for &addr in &insns[header_idx..=back_idx] {
        let Some(op) = text.read32(addr) else { continue };
        if (op >> 28) != 0xE {
            continue;
        }
        let coproc = (op >> 8) & 0xF;
        if coproc != 10 && coproc != 11 {
            continue;
        }
        let double = coproc == 11;
        let sreg = |vd: u32, b: bool| -> u8 { (((vd << 1) | (b as u32)) & 31) as u8 };
        let dreg = |vd: u32, b: bool| -> u8 { ((((b as u32) << 4) | vd) & 15) as u8 };
        let vreg = |dbl: bool, idx: u8| if dbl { VfpReg::D(idx) } else { VfpReg::S(idx) };
        match (op >> 25) & 7 {
            0b110 => {
                if ((op >> 21) & 0x7F) == 0b110_0010 {
                    let load = (op & (1 << 20)) != 0;
                    let (vm, m_bit) = (op & 0xF, (op & (1 << 5)) != 0);
                    let (lo, hi) = if double {
                        let dm = dreg(vm, m_bit);
                        ((dm * 2) & 31, (dm * 2 + 1) & 31)
                    } else {
                        let sm = sreg(vm, m_bit);
                        (sm, (sm + 1) & 31)
                    };
                    record_vfp_stat(&mut stats, VfpReg::S(lo), load, !load, false);
                    record_vfp_stat(&mut stats, VfpReg::S(hi), load, !load, false);
                    non_stream_regs.push(VfpReg::S(lo));
                    non_stream_regs.push(VfpReg::S(hi));
                } else {
                    let load = (op & (1 << 20)) != 0;
                    let (vd, d_bit) = ((op >> 12) & 0xF, (op & (1 << 22)) != 0);
                    if double {
                        let dd = dreg(vd, d_bit);
                        record_vfp_stat(&mut stats, VfpReg::D(dd), !load, load, true);
                    } else {
                        let sd = sreg(vd, d_bit);
                        record_vfp_stat(&mut stats, VfpReg::S(sd), !load, load, false);
                    }
                }
            }
            0b111 if (op & 0x10) != 0 => {
                let load = (op & (1 << 20)) != 0;
                let sn = sreg(
                    (op >> 16) & 0xF,
                    (coproc == 11 && ((op >> 21) & 7) == 1) || (op & (1 << 7)) != 0,
                );
                let r = VfpReg::S(sn);
                record_vfp_stat(&mut stats, r, load, !load, false);
                non_stream_regs.push(r);
            }
            0b111 => {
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
                let negate = (op & (1 << 6)) != 0;
                match ((op >> 20) & 0b1011, negate) {
                    (0b0000..=0b0001, _) => {
                        let (r_d, r_n, r_m) = (vreg(double, rd), vreg(double, rn), vreg(double, rm));
                        record_vfp_stat(&mut stats, r_d, true, true, false);
                        record_vfp_stat(&mut stats, r_n, true, false, false);
                        record_vfp_stat(&mut stats, r_m, true, false, false);
                        dp_dsts.push(r_d);
                    }
                    (0b0010..=0b0011, _) | (0b1000, false) => {
                        let (r_d, r_n, r_m) = (vreg(double, rd), vreg(double, rn), vreg(double, rm));
                        record_vfp_stat(&mut stats, r_d, false, true, false);
                        record_vfp_stat(&mut stats, r_n, true, false, false);
                        record_vfp_stat(&mut stats, r_m, true, false, false);
                        dp_dsts.push(r_d);
                    }
                    (0b1011, true) => {
                        let top = (op & (1 << 7)) != 0;
                        match ((op >> 16) & 0xF, top) {
                            (0b0000 | 0b0001, _) => {
                                let (r_d, r_m) = (vreg(double, rd), vreg(double, rm));
                                record_vfp_stat(&mut stats, r_d, false, true, false);
                                record_vfp_stat(&mut stats, r_m, true, false, false);
                                non_stream_regs.push(r_d);
                                non_stream_regs.push(r_m);
                            }
                            (0b0100, _) => {
                                let (r_d, r_m) = (vreg(double, rd), vreg(double, rm));
                                record_vfp_stat(&mut stats, r_d, true, false, false);
                                record_vfp_stat(&mut stats, r_m, true, false, false);
                                non_stream_regs.push(r_d);
                                non_stream_regs.push(r_m);
                            }
                            (0b0101, _) => {
                                let r_d = vreg(double, rd);
                                record_vfp_stat(&mut stats, r_d, true, false, false);
                                non_stream_regs.push(r_d);
                            }
                            (0b0111, true) => {
                                let (r_d, r_m) = if double {
                                    (VfpReg::S(sreg(vd, d_bit)), VfpReg::D(rm))
                                } else {
                                    (VfpReg::D(dreg(vd, d_bit)), VfpReg::S(sreg(vm, m_bit)))
                                };
                                record_vfp_stat(&mut stats, r_d, false, true, false);
                                record_vfp_stat(&mut stats, r_m, true, false, false);
                                non_stream_regs.push(r_d);
                                non_stream_regs.push(r_m);
                            }
                            (0b1000, _) => {
                                let r_d = vreg(double, rd);
                                let r_m = VfpReg::S(sreg(vm, m_bit));
                                record_vfp_stat(&mut stats, r_d, false, true, false);
                                record_vfp_stat(&mut stats, r_m, true, false, false);
                                non_stream_regs.push(r_d);
                                non_stream_regs.push(r_m);
                            }
                            (0b1100 | 0b1101, _) => {
                                let r_d = VfpReg::S(sreg(vd, d_bit));
                                let r_m = vreg(double, rm);
                                record_vfp_stat(&mut stats, r_d, false, true, false);
                                record_vfp_stat(&mut stats, r_m, true, false, false);
                                non_stream_regs.push(r_d);
                                non_stream_regs.push(r_m);
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    if stats.is_empty() {
        return (Vec::new(), Vec::new());
    }
    // Reject VFP loop persistence if any conflicting S/D alias widths appear in the loop.
    for i in 0..stats.len() {
        for j in (i + 1)..stats.len() {
            if stats[i].reg.aliases(stats[j].reg) {
                return (Vec::new(), Vec::new());
            }
        }
    }
    let mut lockable: Vec<LoopVfpStat> = stats.iter().copied().filter(|s| !s.no_lock).collect();
    lockable.sort_unstable_by_key(|s| {
        let tier = if s.read && s.write {
            0u8
        } else if s.write {
            1u8
        } else {
            2u8
        };
        let (dbl, idx) = match s.reg {
            VfpReg::S(x) => (0u8, x),
            VfpReg::D(x) => (1u8, x),
        };
        (tier, std::cmp::Reverse(s.count), dbl, idx)
    });
    let cap = if stats.len() <= VFP_SLOTS {
        VFP_SLOTS
    } else {
        let top13: Vec<VfpReg> = lockable.iter().take(VFP_SLOTS).map(|s| s.reg).collect();
        let all_streamable = dp_dsts.iter().all(|r| top13.contains(r))
            && non_stream_regs.iter().all(|r| top13.contains(r));
        if all_streamable { VFP_SLOTS } else { VFP_SLOTS - 3 }
    };
    let chosen: Vec<LoopVfpStat> = lockable.into_iter().take(cap).collect();
    let vfp_regs: Vec<VfpReg> = chosen.iter().map(|s| s.reg).collect();
    let vfp_written: Vec<VfpReg> = chosen.iter().filter(|s| s.write).map(|s| s.reg).collect();
    (vfp_regs, vfp_written)
}

#[inline(always)]
fn cand_gpr_reg(g: u32, cand_r10: Option<u32>, cand_r11: Option<u32>) -> Option<u8> {
    if let Some(p) = pinned_gpr(g) {
        Some(p)
    } else if cand_r10 == Some(g) {
        Some(R10)
    } else if cand_r11 == Some(g) {
        Some(R11)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn loop_promo_is_safe(
    text: &Segment,
    options: CompileOptions,
    insns: &[u32],
    labels: &[u32],
    live_in: &[u8],
    header_idx: usize,
    back_idx: usize,
    header_addr: u32,
    cand_r10: Option<u32>,
    cand_r11: Option<u32>,
) -> bool {
    let check_r10 = cand_r10.is_some();
    let check_r11 = cand_r11.is_some();
    for i in header_idx..=back_idx {
        let addr = insns[i];
        let Some(op) = text.read32(addr) else { return false };
        let cond = op >> 28;
        if cond == 0xF {
            if (op & 0xFFF0_00F0) == 0xF570_0010 || matches!((op >> 25) & 7, 0b010 | 0b011) {
                continue;
            }
            return false;
        }
        if ((op >> 25) & 7) == 0b101 {
            continue; // B / B<cond> (emit_cond_test only uses RAX)
        }
        if cond < 0xE {
            return false;
        }
        match (op >> 25) & 7 {
            0b010 | 0b011 if (op >> 25) & 7 == 0b010 || (op & 0x10) == 0 => {
                // Single transfer: allow immediate offset only.
                if (op & (1 << 25)) != 0 {
                    return false;
                }
                let rn = (op >> 16) & 0xF;
                let rd = (op >> 12) & 0xF;
                let pre = (op & (1 << 24)) != 0;
                let writeback = !pre || (op & (1 << 21)) != 0;
                let load = (op & (1 << 20)) != 0;
                let imm = op & 0xFFF;
                if rd == 15 {
                    return false;
                }
                if options.fold_text_literals && load && rn == 15 && pre && !writeback {
                    continue;
                }
                let rn_reg = cand_gpr_reg(rn, cand_r10, cand_r11);
                let rd_reg = cand_gpr_reg(rd, cand_r10, cand_r11);
                if check_r10 {
                    if !pre {
                        if rn_reg.is_none() || (load && rn == rd) {
                            return false;
                        }
                    } else if !writeback && imm == 0 {
                        if rn_reg.is_none() {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                if check_r11 && !load && rd_reg.is_none() {
                    return false;
                }
            }
            0b000 if (op & 0x90) == 0x90 => {
                // Extra transfer: allow immediate halfword/signed-byte only (non-pair).
                let kind = (op >> 5) & 3;
                let load = (op & (1 << 20)) != 0;
                let pair = kind >= 2 && !load;
                let is_imm = (op & (1 << 22)) != 0;
                if kind == 0 || pair || !is_imm {
                    return false;
                }
                let rn = (op >> 16) & 0xF;
                let rd = (op >> 12) & 0xF;
                let pre = (op & (1 << 24)) != 0;
                let writeback = !pre || (op & (1 << 21)) != 0;
                let imm = ((op >> 4) & 0xF0) | (op & 0xF);
                let rn_reg = cand_gpr_reg(rn, cand_r10, cand_r11);
                let rd_reg = cand_gpr_reg(rd, cand_r10, cand_r11);
                if check_r10 {
                    if !pre {
                        if rn_reg.is_none() || (load && rn == rd) {
                            return false;
                        }
                    } else if !writeback && imm == 0 {
                        if rn_reg.is_none() {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                if check_r11 && !load && rd_reg.is_none() {
                    return false;
                }
            }
            0b000 | 0b001 => {
                if ((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0 {
                    if ((op >> 25) & 7) == 0b001 && (op & (1 << 21)) != 0 && ((op >> 16) & 0xF) == 0
                    {
                        continue; // NOP
                    }
                    return false;
                }
                let is_imm = (op & (1 << 25)) != 0;
                if !is_imm
                    && ((op & (1 << 4)) != 0
                        || ((op >> 5) & 3) != 0
                        || ((op >> 7) & 0x1F) != 0)
                {
                    return false; // shifted / reg-shift DP excluded
                }
                let opcode = (op >> 21) & 0xF;
                let set_flags = (op & (1 << 20)) != 0;
                let rn = (op >> 16) & 0xF;
                let rd = (op >> 12) & 0xF;
                let compare = (8..=11).contains(&opcode);
                let logical = matches!(opcode, 0 | 1 | 8 | 9 | 12..=15);
                if rd == 15 && !compare {
                    return false;
                }
                let rn_reg = cand_gpr_reg(rn, cand_r10, cand_r11);
                let rd_reg = cand_gpr_reg(rd, cand_r10, cand_r11);
                // Check if `i == back_idx - 1` fuses with `back_idx -> header_addr` (so `set_nzcv` only
                // runs on fallthrough exit AFTER promoted GPR write-back).
                let fused_at_back = set_flags
                    && i + 1 == back_idx
                    && insns[i + 1] == addr.wrapping_add(4)
                    && !has_label(labels, insns[i + 1])
                    && fusable_flag_setter(Mode::Arm, op).is_some_and(|fk| {
                        let bop = text.read32(insns[i + 1]).unwrap_or(0);
                        local_cond_branch(Mode::Arm, bop, insns[i + 1], labels)
                            .is_some_and(|(bc, tgt)| {
                                tgt == header_addr
                                    && fused_x86_cc(bc, fk).is_some()
                                    && live_in[header_idx] == 0
                            })
                    });
                if check_r11 && set_flags && !logical && !fused_at_back {
                    return false;
                }
                if is_imm {
                    match opcode {
                        0 | 1 | 2 | 4 | 12 | 14 => {
                            let mem_rmw = opcode != 14 && rd == rn && rd < 15 && rd_reg.is_none();
                            if check_r10 && !mem_rmw && rd_reg.is_none() {
                                return false;
                            }
                        }
                        3 | 7 => {
                            if check_r11 {
                                return false;
                            }
                            if check_r10 && (rn_reg.is_none() || rd_reg.is_none()) {
                                return false;
                            }
                        }
                        5 | 6 => {
                            if check_r10 && rd_reg.is_none() {
                                return false;
                            }
                        }
                        8 | 10 => {
                            if check_r10 && rn_reg.is_none() {
                                return false;
                            }
                        }
                        9 | 11 => {
                            if check_r10 {
                                return false;
                            }
                        }
                        13 | 15 => {
                            if check_r10 && rd_reg.is_none() && set_flags {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                } else {
                    let rm = op & 0xF;
                    let rm_reg = cand_gpr_reg(rm, cand_r10, cand_r11);
                    if check_r11 && rm_reg.is_none() {
                        return false;
                    }
                    let mem_rmw = rd == rn
                        && rd < 15
                        && rd_reg.is_none()
                        && rm_reg.is_some()
                        && matches!(opcode, 0 | 1 | 2 | 4 | 12);
                    match opcode {
                        3 | 7 | 14 => {
                            if check_r11 {
                                return false;
                            }
                            if check_r10 && (rd_reg.is_none() || (opcode != 14 && rn_reg.is_none()))
                            {
                                return false;
                            }
                        }
                        8 | 10 => {
                            if check_r10 && rn_reg.is_none() {
                                return false;
                            }
                        }
                        9 | 11 => {
                            if check_r10 {
                                return false;
                            }
                        }
                        13 => {}
                        _ => {
                            if check_r10 && !mem_rmw {
                                match rd_reg {
                                    None => return false,
                                    Some(p)
                                        if p == rm_reg.unwrap_or(R11)
                                            && rd != rn
                                            && opcode != 15 =>
                                    {
                                        return false;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
            0b110 => {
                // Allow scalar VLDR/VSTR only when R11 isn't promoted; R10 only safe if imm==0 and rn pinned/promoted.
                if ((op >> 21) & 0x7F) == 0b110_0010 || check_r11 {
                    return false;
                }
                let coproc = (op >> 8) & 0xF;
                let pre = (op & (1 << 24)) != 0;
                let writeback = (op & (1 << 21)) != 0;
                let rn = (op >> 16) & 0xF;
                let imm = op & 0xFF;
                if coproc != 10 || !pre || writeback {
                    return false;
                }
                if check_r10 && (imm != 0 || cand_gpr_reg(rn, cand_r10, cand_r11).is_none()) {
                    return false;
                }
            }
            0b111 if (op & 0x10) == 0 => {
                let coproc = (op >> 8) & 0xF;
                if coproc != 10 && coproc != 11 {
                    return false;
                }
                if check_r10 && options.emit_vfp_vectors {
                    if let Some((_, true)) = vfp_thumb::decode_vfp_vec_packed(op) {
                        return false; // VfpVector cold tail clobbers R10
                    }
                }
                let opc = (op >> 20) & 0b1011;
                let negate = (op & (1 << 6)) != 0;
                if check_r10
                    && (opc, negate) == (0b1011, true)
                    && matches!((op >> 16) & 0xF, 0b1100 | 0b1101)
                {
                    return false; // VfpToInt cold tail clobbers R10
                }
            }
            _ => return false,
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn plan_loop_gprs(
    mode: Mode,
    text: &Segment,
    options: CompileOptions,
    insns: &[u32],
    labels: &[u32],
    live_in: &[u8],
    header_idx: usize,
    back_idx: usize,
    header_addr: u32,
) -> (Option<u32>, Option<u32>) {
    if mode != Mode::Arm {
        return (None, None);
    }
    let mut reads = [0u32; 15];
    let mut writes = [0u32; 15];
    let mut bump_r = |r: u32| {
        if r < 15 && pinned_gpr(r).is_none() {
            reads[r as usize] = reads[r as usize].saturating_add(1);
        }
    };
    let mut bump_w = |r: u32| {
        if r < 15 && pinned_gpr(r).is_none() {
            writes[r as usize] = writes[r as usize].saturating_add(1);
        }
    };
    for &addr in &insns[header_idx..=back_idx] {
        let Some(op) = text.read32(addr) else { continue };
        if (op >> 28) != 0xE {
            continue;
        }
        match (op >> 25) & 7 {
            0b010 | 0b011 if (op >> 25) & 7 == 0b010 || (op & 0x10) == 0 => {
                let rn = (op >> 16) & 0xF;
                let rd = (op >> 12) & 0xF;
                let pre = (op & (1 << 24)) != 0;
                let writeback = !pre || (op & (1 << 21)) != 0;
                let load = (op & (1 << 20)) != 0;
                bump_r(rn);
                if writeback {
                    bump_w(rn);
                }
                if load {
                    bump_w(rd);
                } else {
                    bump_r(rd);
                }
            }
            0b000 if (op & 0x90) == 0x90 && ((op >> 5) & 3) != 0 => {
                let rn = (op >> 16) & 0xF;
                let rd = (op >> 12) & 0xF;
                let pre = (op & (1 << 24)) != 0;
                let writeback = !pre || (op & (1 << 21)) != 0;
                let load = (op & (1 << 20)) != 0;
                bump_r(rn);
                if writeback {
                    bump_w(rn);
                }
                if load {
                    bump_w(rd);
                } else {
                    bump_r(rd);
                }
            }
            0b000 | 0b001 if !(((op >> 23) & 3) == 0b10 && (op & (1 << 20)) == 0) => {
                let opcode = (op >> 21) & 0xF;
                let compare = (8..=11).contains(&opcode);
                if !matches!(opcode, 13 | 15) {
                    bump_r((op >> 16) & 0xF);
                }
                if (op & (1 << 25)) == 0 {
                    bump_r(op & 0xF);
                }
                if !compare {
                    bump_w((op >> 12) & 0xF);
                }
            }
            _ => {}
        }
    }
    let mut cands: Vec<u32> = (0..15u32)
        .filter(|&g| pinned_gpr(g).is_none() && (reads[g as usize] > 0 || writes[g as usize] > 0))
        .collect();
    cands.sort_unstable_by_key(|&g| {
        let w = writes[g as usize];
        let tot = reads[g as usize].saturating_add(w);
        (std::cmp::Reverse(w > 0), std::cmp::Reverse(tot), g)
    });
    let mut chosen_r10 = None;
    for &c in &cands {
        if loop_promo_is_safe(
            text,
            options,
            insns,
            labels,
            live_in,
            header_idx,
            back_idx,
            header_addr,
            Some(c),
            None,
        ) {
            chosen_r10 = Some(c);
            break;
        }
    }
    let mut chosen_r11 = None;
    for &c in &cands {
        if chosen_r10 == Some(c) {
            continue;
        }
        if loop_promo_is_safe(
            text,
            options,
            insns,
            labels,
            live_in,
            header_idx,
            back_idx,
            header_addr,
            chosen_r10,
            Some(c),
        ) {
            chosen_r11 = Some(c);
            break;
        }
    }
    (chosen_r10, chosen_r11)
}

#[allow(clippy::too_many_arguments)]
fn find_simple_loops(
    text: &Segment,
    func: &DedupFunc,
    known_targets: &AddrBitSet,
    labels: &[u32],
    live_in: &[u8],
    options: CompileOptions,
) -> Vec<SimpleLoop> {
    let insns = &func.instructions;
    let mode = func.mode;
    let mut loops = Vec::new();
    let mut min_next_header = 0usize;

    for (header_idx, &header_addr) in insns.iter().enumerate() {
        if header_idx < min_next_header || header_idx == 0 || header_addr == func.entry {
            continue;
        }
        if !has_label(labels, header_addr) || known_targets.contains(key(header_addr, mode)) {
            continue;
        }
        let prev_addr = insns[header_idx - 1];
        let prev_sz = loop_insn_size(mode, text, prev_addr);
        if prev_addr.wrapping_add(prev_sz) != header_addr
            || !prev_may_fallthrough(mode, text, prev_addr)
        {
            continue;
        }

        // Scan forward through contiguous, label-free instructions to find the furthest direct back-edge.
        let mut back_idx = None;
        let mut expected = header_addr;
        for (idx, &addr) in insns.iter().enumerate().skip(header_idx) {
            if idx > header_idx && (addr != expected || has_label(labels, addr)) {
                break;
            }
            if let Some((tgt, _is_cond, false)) = direct_branch_target(mode, text, addr) {
                if tgt == header_addr && idx > header_idx {
                    back_idx = Some(idx);
                }
            }
            expected = addr.wrapping_add(loop_insn_size(mode, text, addr));
        }
        let Some(back_idx) = back_idx else {
            continue;
        };

        // Ensure every instruction in `[header_idx..=back_idx]` is allowed.
        if !(header_idx..=back_idx)
            .all(|k| insn_allowed_in_simple_loop(mode, text, insns[k], k == back_idx))
        {
            continue;
        }

        // Ensure NO instruction outside `[header_idx..=back_idx]` directly branches/calls to `header_addr`.
        let external_branch_to_header = (0..header_idx)
            .chain((back_idx + 1)..insns.len())
            .any(|k| {
                direct_branch_target(mode, text, insns[k])
                    .is_some_and(|(tgt, _, _)| tgt == header_addr)
            });
        if external_branch_to_header {
            continue;
        }

        let (vfp_regs, vfp_written_regs) =
            collect_loop_vfp_regs(mode, text, insns, header_idx, back_idx);
        let (promoted_r10, promoted_r11) = plan_loop_gprs(
            mode,
            text,
            options,
            insns,
            labels,
            live_in,
            header_idx,
            back_idx,
            header_addr,
        );
        if vfp_regs.is_empty() && promoted_r10.is_none() && promoted_r11.is_none() {
            continue;
        }
        loops.push(SimpleLoop {
            header_idx,
            back_idx,
            header_addr,
            vfp_regs,
            vfp_written_regs,
            promoted_r10,
            promoted_r11,
        });
        min_next_header = back_idx + 1;
    }
    loops
}

#[allow(clippy::too_many_arguments)]
fn emit_function_pass(
    text: &Segment,
    known_targets: &AddrBitSet,
    leaf_targets: &AddrBitSet,
    pure_return_targets: &AddrBitSet,
    kills_flags_on_entry: &AddrBitSet,
    func_idx: Option<u32>,
    func: &DedupFunc,
    labels: &[u32],
    options: CompileOptions,
    scratch: &mut FnScratch,
) {
    let entry = func.entry;
    let thumb = func.mode == Mode::Thumb;
    let insns = &func.instructions;

    compute_live_flags(
        func.mode,
        text,
        insns,
        labels,
        kills_flags_on_entry,
        &mut scratch.live_after,
        &mut scratch.live_in,
    );

    let simple_loops = find_simple_loops(
        text,
        func,
        known_targets,
        labels,
        &scratch.live_in,
        options,
    );
    scratch.has_simple_loop = !simple_loops.is_empty();
    let mut loop_cursor = 0usize;

    scratch.buf.bytes.clear();
    scratch.relocs.clear();
    scratch.local_patches.clear();
    scratch.epilogue_patches.clear();
    scratch.depth_overflow_patches.clear();
    scratch.budget_exits.clear();
    scratch.cold_tails.clear();
    scratch.interpreted_addrs.clear();
    scratch.folded_spans.clear();
    scratch.label_map.clear();
    scratch.spans.clear();

    let mut em = FnEmitter {
        text,
        known_targets,
        leaf_targets,
        pure_return_targets,
        labels,
        mode: func.mode,
        options,
        buf: std::mem::take(&mut scratch.buf),
        relocs: std::mem::take(&mut scratch.relocs),
        local_patches: std::mem::take(&mut scratch.local_patches),
        epilogue_patches: std::mem::take(&mut scratch.epilogue_patches),
        depth_overflow_patches: std::mem::take(&mut scratch.depth_overflow_patches),
        budget_exits: std::mem::take(&mut scratch.budget_exits),
        cold_tails: std::mem::take(&mut scratch.cold_tails),
        stale_check: None,
        interpreted_addrs: std::mem::take(&mut scratch.interpreted_addrs),
        folded_spans: std::mem::take(&mut scratch.folded_spans),
        current_live_flags: FLAG_ALL,
        defer_flags: false,
        deferred_kind: None,
        suppress_vfp_vector_check: false,
        vfp_ptr_live: false,
        next_vfp_ptr_live: false,
        fwd_gpr: None,
        last_store: None,
        next_fwd_gpr: None,
        vfp_cache: VfpCache::default(),
        locked_vfp_mask: 0,
        promoted_r10: None,
        promoted_r11: None,
        active_loop: None,
    };

    if has_label(em.labels, entry) {
        em.buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
        if insns.first().copied() != Some(entry) {
            let p = em.buf.jmp_rel32();
            em.local_patches.push(LocalPatch { disp_pos: p, target_label: entry, cc: None });
        }
    }

    let mut lbl_cursor = 0usize;
    let mut i = 0usize;
    while i < insns.len() {
        let address = insns[i];
        while lbl_cursor < labels.len() && labels[lbl_cursor] < address {
            lbl_cursor += 1;
        }
        let is_label = lbl_cursor < labels.len() && labels[lbl_cursor] == address;
        if is_label {
            em.flush_vfp_cache();
            em.vfp_ptr_live = false;
            em.next_vfp_ptr_live = false;
            em.fwd_gpr = None;
            em.next_fwd_gpr = None;
            scratch.label_map.push((address, em.buf.pos() as u32));
            if address == entry {
                if let Some(fidx) = func_idx {
                    em.buf.ldr_r64_mem(RAX, RBX, offsets::STALE_PTR as i32);
                    em.buf.test_r64_r64(RAX, RAX);
                    let j_stale = em.buf.jcc_rel32(cc::NZ);
                    let resume_entry = em.buf.pos();
                    em.stale_check = Some((j_stale, resume_entry, entry, fidx));
                }
            }
            while loop_cursor < simple_loops.len() && simple_loops[loop_cursor].header_idx < i {
                loop_cursor += 1;
            }
            if loop_cursor < simple_loops.len() && simple_loops[loop_cursor].header_idx == i {
                let plan = &simple_loops[loop_cursor];
                for &reg in &plan.vfp_regs {
                    let xmm = em.vfp_read(reg, em.locked_vfp_mask);
                    em.locked_vfp_mask |= 1u16 << xmm;
                }
                if let Some(g) = plan.promoted_r10 {
                    em.buf.ldr_r32_mem(R10, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
                }
                if let Some(g) = plan.promoted_r11 {
                    em.buf.ldr_r32_mem(R11, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
                }
                em.promoted_r10 = plan.promoted_r10;
                em.promoted_r11 = plan.promoted_r11;
                em.vfp_ptr_live = false;
                em.next_vfp_ptr_live = false;
                em.fwd_gpr = None;
                em.next_fwd_gpr = None;
                let pad = (32 - (em.buf.pos() & 31)) & 31;
                if pad != 0 {
                    em.buf.nop_n(pad);
                }
                let body_pos = em.buf.pos();
                em.active_loop = Some(ActiveLoop {
                    header_idx: plan.header_idx,
                    back_idx: plan.back_idx,
                    header_addr: plan.header_addr,
                    body_pos,
                    vfp_written_regs: plan.vfp_written_regs.clone(),
                });
                loop_cursor += 1;
            }
            let mut run = 1u32;
            let mut lc = lbl_cursor + 1;
            for &next_a in &insns[i + 1..] {
                while lc < labels.len() && labels[lc] < next_a {
                    lc += 1;
                }
                if lc < labels.len() && labels[lc] == next_a {
                    break;
                }
                run += 1;
            }
            em.emit_block_budget(address, run);
        } else {
            em.vfp_ptr_live = em.next_vfp_ptr_live;
            em.next_vfp_ptr_live = false;
            em.fwd_gpr = em.next_fwd_gpr;
            em.next_fwd_gpr = None;
        }
        em.last_store = None;

        let (op, second, size) = if thumb {
            let op16 = text.read16(address).unwrap_or(0);
            let sec16 = address.checked_add(2).and_then(|n| text.read16(n));
            let sz = decode_thumb(op16, sec16, address).1;
            (op16 as u32, sec16.unwrap_or(0) as u32, sz)
        } else {
            (text.read32(address).unwrap_or(0), 0, 4)
        };

        // Try intra-block flag-setter + local B<cond> fusion (B2.1).
        let next_addr = address.wrapping_add(size);
        let mut fused = false;
        if let Some(kind) = fusable_flag_setter(func.mode, op) {
            if i + 1 < insns.len()
                && insns[i + 1] == next_addr
                && !has_label(labels, next_addr)
            {
                let (b_op, b_sz) = if thumb {
                    let bop16 = text.read16(next_addr).unwrap_or(0);
                    let bsec16 = next_addr.checked_add(2).and_then(|n| text.read16(n));
                    (bop16 as u32, decode_thumb(bop16, bsec16, next_addr).1)
                } else {
                    (text.read32(next_addr).unwrap_or(0), 4)
                };
                if let Some((b_cond, target)) = local_cond_branch(func.mode, b_op, next_addr, labels)
                {
                    if let Some(x86_cc) = fused_x86_cc(b_cond, kind) {
                        let target_live = insns
                            .binary_search(&target)
                            .map_or(FLAG_ALL, |ti| scratch.live_in[ti]);
                        if target_live == 0 {
                            let next_b = next_addr.wrapping_add(b_sz);
                            let fallthrough_live = if i + 2 < insns.len()
                                && insns[i + 2] == next_b
                                && !has_label(labels, next_b)
                            {
                                scratch.live_in[i + 2]
                            } else {
                                FLAG_ALL
                            };
                            em.defer_flags = true;
                            em.deferred_kind = None;
                            em.current_live_flags = FLAG_ALL;
                            let _ = if thumb {
                                em.lower_thumb(address, op, second)
                            } else {
                                em.lower_arm(address, op)
                            };
                            let got = em.deferred_kind.take();
                            em.defer_flags = false;
                            em.vfp_ptr_live = false;
                            debug_assert_eq!(got, Some(kind));
                            if let Some((active_header, active_back, active_body)) = em
                                .active_loop
                                .as_ref()
                                .map(|l| (l.header_addr, l.back_idx, l.body_pos))
                            {
                                if target == active_header {
                                    em.vfp_flush_unlocked();
                                    let p = em.buf.jcc_rel32(x86_cc);
                                    em.buf.patch_rel32(p, active_body);
                                    if i + 2 > active_back {
                                        // Write back promoted GPRs BEFORE `set_nzcv` (which may clobber R11).
                                        em.writeback_promoted_gprs();
                                        if fallthrough_live != 0 {
                                            em.current_live_flags = fallthrough_live;
                                            match kind {
                                                FlagKind::Sub => em.set_nzcv(true),
                                                FlagKind::Add => em.set_nzcv(false),
                                                FlagKind::Logical => em.update_logical_flags(None),
                                            }
                                            em.vfp_ptr_live = false;
                                        }
                                        em.flush_vfp_cache();
                                        em.reset_active_loop_state();
                                    } else if fallthrough_live != 0 {
                                        em.current_live_flags = fallthrough_live;
                                        match kind {
                                            FlagKind::Sub => em.set_nzcv(true),
                                            FlagKind::Add => em.set_nzcv(false),
                                            FlagKind::Logical => em.update_logical_flags(None),
                                        }
                                        em.vfp_ptr_live = false;
                                    }
                                } else {
                                    let j_exit = em.buf.jcc_rel32(x86_cc);
                                    em.cold_tails.push(ColdTail::LoopExitLocal {
                                        j_exit,
                                        target_label: target,
                                        vfp_slots: em.vfp_cache.slots,
                                        promoted_r10: em.promoted_r10,
                                        promoted_r11: em.promoted_r11,
                                    });
                                    if fallthrough_live != 0 {
                                        em.current_live_flags = fallthrough_live;
                                        match kind {
                                            FlagKind::Sub => em.set_nzcv(true),
                                            FlagKind::Add => em.set_nzcv(false),
                                            FlagKind::Logical => em.update_logical_flags(None),
                                        }
                                        em.vfp_ptr_live = false;
                                    }
                                    if i + 2 > active_back {
                                        em.exit_active_loop();
                                    }
                                }
                            } else {
                                em.flush_vfp_cache();
                                let p = em.buf.jcc_rel32(x86_cc);
                                em.local_patches.push(LocalPatch {
                                    disp_pos: p,
                                    target_label: target,
                                    cc: Some(x86_cc),
                                });
                                if fallthrough_live != 0 {
                                    em.current_live_flags = fallthrough_live;
                                    match kind {
                                        FlagKind::Sub => em.set_nzcv(true),
                                        FlagKind::Add => em.set_nzcv(false),
                                        FlagKind::Logical => em.update_logical_flags(None),
                                    }
                                }
                            }
                            em.current_live_flags = FLAG_ALL;
                            em.next_vfp_ptr_live = false;
                            em.next_fwd_gpr = None;

                            let end_a = address.saturating_add(size);
                            match scratch.spans.last_mut() {
                                Some(last) if last.1 == address => last.1 = end_a,
                                _ => scratch.spans.push((address, end_a)),
                            }
                            let end_b = next_addr.saturating_add(b_sz);
                            match scratch.spans.last_mut() {
                                Some(last) if last.1 == next_addr => last.1 = end_b,
                                _ => scratch.spans.push((next_addr, end_b)),
                            }
                            if insns.get(i + 2) != Some(&next_b) {
                                em.emit_jump(next_b, thumb);
                            }
                            i += 2;
                            fused = true;
                        }
                    }
                } else if !thumb {
                    if let Some((r_cond, is_bx_lr)) = cond_arm_return(b_op) {
                        if let Some(x86_cc) = fused_x86_cc(r_cond, kind) {
                            let next_b = next_addr.wrapping_add(4);
                            let fallthrough_live = if i + 2 < insns.len()
                                && insns[i + 2] == next_b
                                && !has_label(labels, next_b)
                            {
                                scratch.live_in[i + 2]
                            } else {
                                FLAG_ALL
                            };
                            // Require dead flags on the fallthrough so `skip_ret` needs no `setcc`s
                            // and stays free of cross-branch EFLAGS hazards.
                            if fallthrough_live == 0 {
                                em.defer_flags = true;
                                em.deferred_kind = None;
                                em.current_live_flags = FLAG_ALL;
                                let _ = em.lower_arm(address, op);
                                let got = em.deferred_kind.take();
                                em.defer_flags = false;
                                em.vfp_ptr_live = false;
                                debug_assert_eq!(got, Some(kind));
                                em.flush_vfp_cache();
                                let j_skip = em.buf.jcc_rel32(cc::invert(x86_cc));

                                // Taken return path: preserve exact caller-visible NZCV in `r15d` in Default mode;
                                // elide when `!options.verify_return_pc` (Turbo AAPCS mode).
                                if em.options.verify_return_pc {
                                    em.current_live_flags = FLAG_ALL;
                                    match kind {
                                        FlagKind::Sub => em.set_nzcv(true),
                                        FlagKind::Add => em.set_nzcv(false),
                                        FlagKind::Logical => em.update_logical_flags(None),
                                    }
                                    em.load_gpr(RAX, 14, next_addr.wrapping_add(8));
                                    if is_bx_lr {
                                        let _ = em.emit_return_to_reg(RAX);
                                    } else {
                                        em.buf.alu_r32_imm32(AluOp::And, RAX, !3u32 as i32);
                                        em.buf.str_r32_mem(RAX, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
                                        em.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
                                        em.buf.ret();
                                    }
                                } else {
                                    em.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
                                    em.buf.ret();
                                }

                                em.buf.patch_rel32(j_skip, em.buf.pos());
                                em.current_live_flags = FLAG_ALL;
                                em.next_vfp_ptr_live = false;
                                em.next_fwd_gpr = None;

                                let end_a = address.saturating_add(4);
                                match scratch.spans.last_mut() {
                                    Some(last) if last.1 == address => last.1 = end_a,
                                    _ => scratch.spans.push((address, end_a)),
                                }
                                let end_b = next_addr.saturating_add(4);
                                match scratch.spans.last_mut() {
                                    Some(last) if last.1 == next_addr => last.1 = end_b,
                                    _ => scratch.spans.push((next_addr, end_b)),
                                }
                                if insns.get(i + 2) != Some(&next_b) {
                                    em.emit_jump(next_b, false);
                                }
                                i += 2;
                                fused = true;
                            }
                        }
                    }
                }
            }
        }
        if fused {
            continue;
        }

        // Block-level contiguous `FPSCR.LEN != 0` run hoist for unconditional ARM VFP vector ops.
        if options.emit_vfp_vectors && !thumb {
            if let Some((packed0, true)) = vfp_thumb::decode_vfp_vec_packed(op) {
                let mut packed_ops = Vec::new();
                let mut j = i + 1;
                while j < insns.len() && packed_ops.len() + 1 < 64 {
                    let expected = address.wrapping_add(((j - i) as u32) * 4);
                    if insns[j] != expected || has_label(labels, expected) {
                        break;
                    }
                    let op_j = text.read32(expected).unwrap_or(0);
                    match vfp_thumb::decode_vfp_vec_packed(op_j) {
                        Some((packed_j, true)) => {
                            if packed_ops.is_empty() {
                                packed_ops.push(packed0);
                            }
                            packed_ops.push(packed_j);
                            j += 1;
                        }
                        _ => break,
                    }
                }
                if packed_ops.len() >= 2 {
                    let run_len = packed_ops.len();
                    let pre_slots = em.vfp_cache.slots;
                    em.clear_fwd_gpr();
                    em.buf.ldr_r64_mem(RCX, RBX, offsets::CTX_FPSCR as i32);
                    // test dword ptr [rcx], 0x0007_0000
                    em.buf.emit_u8(0xF7);
                    em.buf.emit_u8(0x01);
                    em.buf.emit_u32(0x0007_0000);
                    let j_vec = em.buf.jcc_rel32(cc::NZ);

                    em.suppress_vfp_vector_check = true;
                    for k in 0..run_len {
                        let addr_k = address.wrapping_add((k as u32) * 4);
                        let op_k = text.read32(addr_k).unwrap_or(0);
                        if k > 0 {
                            em.vfp_ptr_live = em.next_vfp_ptr_live;
                            em.next_vfp_ptr_live = false;
                            em.fwd_gpr = em.next_fwd_gpr;
                            em.next_fwd_gpr = None;
                            em.last_store = None;
                        }
                        em.current_live_flags = scratch.live_after[i + k];
                        let _ = em.lower_arm(addr_k, op_k);
                        em.current_live_flags = FLAG_ALL;
                        let end_k = addr_k.saturating_add(4);
                        match scratch.spans.last_mut() {
                            Some(last) if last.1 == addr_k => last.1 = end_k,
                            _ => scratch.spans.push((addr_k, end_k)),
                        }
                    }
                    em.suppress_vfp_vector_check = false;

                    let post_slots = em.vfp_cache.slots;
                    let reload_vfp_ptr = em.next_vfp_ptr_live;
                    let resume_pos = em.buf.pos();
                    em.cold_tails.push(ColdTail::VfpVectorRun {
                        j_vec,
                        resume_pos,
                        packed_ops,
                        pre_slots,
                        post_slots,
                        reload_vfp_ptr,
                    });

                    let last_next = address.wrapping_add((run_len as u32) * 4);
                    if insns.get(i + run_len) != Some(&last_next) {
                        em.emit_jump(last_next, false);
                        em.next_vfp_ptr_live = false;
                        em.next_fwd_gpr = None;
                    }
                    i += run_len;
                    continue;
                }
            }
        }

        em.current_live_flags = scratch.live_after[i];
        let continues = if thumb {
            em.lower_thumb(address, op, second)
        } else {
            em.lower_arm(address, op)
        };
        em.current_live_flags = FLAG_ALL;

        let end_a = address.saturating_add(size);
        match scratch.spans.last_mut() {
            Some(last) if last.1 == address => last.1 = end_a,
            _ => scratch.spans.push((address, end_a)),
        }

        if em.active_loop.as_ref().is_some_and(|l| i + 1 > l.back_idx) {
            if continues {
                em.exit_active_loop();
            } else {
                em.reset_active_loop_state();
            }
        }

        if continues && insns.get(i + 1) != Some(&next_addr) {
            em.vfp_ptr_live = em.next_vfp_ptr_live;
            em.emit_jump(next_addr, thumb);
            em.next_vfp_ptr_live = false;
            em.next_fwd_gpr = None;
        }
        i += 1;
    }
    debug_assert!(em.vfp_cache.is_empty(), "unflushed VFP cache at end of function 0x{entry:08X}");

    // Out-of-line cold slow paths (memory cache misses / page crossings, span fallbacks, VFP slowpaths):
    let cold_tails = std::mem::take(&mut em.cold_tails);
    for tail in cold_tails {
        match tail {
            ColdTail::SlowRead { j_cross, j_null, resume_pos, addr_r32, dst_r32, size_bytes, signed } => {
                let slow_pos = em.buf.pos();
                if let Some(j) = j_cross {
                    em.buf.patch_rel32(j, slow_pos);
                }
                em.buf.patch_rel32(j_null, slow_pos);
                if addr_r32 != R10 {
                    em.buf.mov_r32_r32(R10, addr_r32);
                }
                em.stub_call(match size_bytes {
                    1 => StubId::SlowRead8,
                    2 => StubId::SlowRead16,
                    _ => StubId::SlowRead32,
                });
                match (size_bytes, signed) {
                    (1, true) => em.buf.movsx_r32_r8(dst_r32, RAX),
                    (2, true) => em.buf.movsx_r32_r16(dst_r32, RAX),
                    _ if dst_r32 != RAX => em.buf.mov_r32_r32(dst_r32, RAX),
                    _ => {}
                }
                em.buf.jmp_to(resume_pos);
            }
            ColdTail::SlowWrite { j_cross, j_null, resume_pos, addr_r32, val_r32, size_bytes } => {
                let slow_pos = em.buf.pos();
                if let Some(j) = j_cross {
                    em.buf.patch_rel32(j, slow_pos);
                }
                em.buf.patch_rel32(j_null, slow_pos);
                if addr_r32 == R11 && val_r32 == R10 {
                    em.buf.mov_r32_r32(RAX, addr_r32);
                    em.buf.mov_r32_r32(R11, val_r32);
                    em.buf.mov_r32_r32(R10, RAX);
                } else if addr_r32 == R11 {
                    em.buf.mov_r32_r32(R10, addr_r32);
                    if val_r32 != R11 {
                        em.buf.mov_r32_r32(R11, val_r32);
                    }
                } else {
                    if val_r32 != R11 {
                        em.buf.mov_r32_r32(R11, val_r32);
                    }
                    if addr_r32 != R10 {
                        em.buf.mov_r32_r32(R10, addr_r32);
                    }
                }
                em.stub_call(match size_bytes {
                    1 => StubId::SlowWrite8,
                    2 => StubId::SlowWrite16,
                    _ => StubId::SlowWrite32,
                });
                em.buf.jmp_to(resume_pos);
            }
            ColdTail::SlowSpan { j_cross, j_null, resume_pos, load, regs, keep_last_pc_in_rax } => {
                let slow_pos = em.buf.pos();
                em.buf.patch_rel32(j_cross, slow_pos);
                em.buf.patch_rel32(j_null, slow_pos);
                let slice = regs.as_slice();
                let count = slice.len();
                for (i, &item) in slice.iter().enumerate() {
                    if i > 0 {
                        em.buf.alu_r32_imm32(AluOp::Add, R10, 4);
                    }
                    match item {
                        SpanWord::Gpr(15) if load && keep_last_pc_in_rax && i + 1 == count => {
                            em.stub_call(StubId::SlowRead32);
                        }
                        SpanWord::Gpr(r) if load => {
                            em.stub_call(StubId::SlowRead32);
                            if let Some(p) = pinned_gpr(r as u32) {
                                em.buf.mov_r32_r32(p, RAX);
                            } else {
                                em.buf.str_r32_mem(RAX, RBX, (offsets::CTX_R0 as i32) + (r as i32) * 4);
                            }
                        }
                        SpanWord::Gpr(r) => {
                            if let Some(p) = pinned_gpr(r as u32) {
                                em.buf.mov_r32_r32(R11, p);
                            } else {
                                em.buf.ldr_r32_mem(R11, RBX, (offsets::CTX_R0 as i32) + (r as i32) * 4);
                            }
                            em.stub_call(StubId::SlowWrite32);
                        }
                        SpanWord::Const(val) => {
                            em.buf.mov_r32_imm32(R11, val);
                            em.stub_call(StubId::SlowWrite32);
                        }
                        SpanWord::Vfp(s) if load => {
                            em.stub_call(StubId::SlowRead32);
                            em.buf.ldr_r64_mem(RCX, RBX, offsets::CTX_VFP as i32);
                            em.buf.str_r32_mem(RAX, RCX, (s as i32) * 4);
                        }
                        SpanWord::Vfp(s) => {
                            em.buf.ldr_r64_mem(RCX, RBX, offsets::CTX_VFP as i32);
                            em.buf.ldr_r32_mem(R11, RCX, (s as i32) * 4);
                            em.stub_call(StubId::SlowWrite32);
                        }
                    }
                }
                if count > 1 {
                    em.buf.alu_r32_imm32(AluOp::Sub, R10, ((count - 1) * 4) as i32);
                }
                em.buf.jmp_to(resume_pos);
            }
            ColdTail::VfpVector {
                j_vec,
                resume_pos,
                packed,
                pre_slots,
                post_slots,
                reload_vfp_ptr,
            } => {
                em.buf.patch_rel32(j_vec, em.buf.pos());
                let mut ptr_loaded = false;
                for (i, slot_opt) in pre_slots.iter().enumerate() {
                    if let Some(slot) = *slot_opt {
                        if slot.dirty {
                            if !ptr_loaded {
                                em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                                ptr_loaded = true;
                            }
                            let xmm = VFP_BASE_XMM + i as u8;
                            if slot.reg.is_double() {
                                em.buf.movsd_store(RAX, slot.reg.byte_offset(), xmm);
                            } else {
                                em.buf.movss_store(RAX, slot.reg.byte_offset(), xmm);
                            }
                        }
                    }
                }
                em.buf.mov_r32_imm32(R10, packed);
                em.stub_call(StubId::VfpVector);
                let mut ptr_loaded2 = false;
                for (i, slot_opt) in post_slots.iter().enumerate() {
                    if let Some(slot) = *slot_opt {
                        if !ptr_loaded2 {
                            em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                            ptr_loaded2 = true;
                        }
                        let xmm = VFP_BASE_XMM + i as u8;
                        if slot.reg.is_double() {
                            em.buf.movsd_load(xmm, RAX, slot.reg.byte_offset());
                        } else {
                            em.buf.movss_load(xmm, RAX, slot.reg.byte_offset());
                        }
                    }
                }
                if reload_vfp_ptr && !ptr_loaded2 {
                    em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                }
                em.buf.jmp_to(resume_pos);
            }
            ColdTail::VfpVectorRun {
                j_vec,
                resume_pos,
                packed_ops,
                pre_slots,
                post_slots,
                reload_vfp_ptr,
            } => {
                em.buf.patch_rel32(j_vec, em.buf.pos());
                let mut ptr_loaded = false;
                for (i, slot_opt) in pre_slots.iter().enumerate() {
                    if let Some(slot) = *slot_opt {
                        if slot.dirty {
                            if !ptr_loaded {
                                em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                                ptr_loaded = true;
                            }
                            let xmm = VFP_BASE_XMM + i as u8;
                            if slot.reg.is_double() {
                                em.buf.movsd_store(RAX, slot.reg.byte_offset(), xmm);
                            } else {
                                em.buf.movss_store(RAX, slot.reg.byte_offset(), xmm);
                            }
                        }
                    }
                }
                for packed in packed_ops {
                    em.buf.mov_r32_imm32(R10, packed);
                    em.stub_call(StubId::VfpVector);
                }
                let mut ptr_loaded2 = false;
                for (i, slot_opt) in post_slots.iter().enumerate() {
                    if let Some(slot) = *slot_opt {
                        if !ptr_loaded2 {
                            em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                            ptr_loaded2 = true;
                        }
                        let xmm = VFP_BASE_XMM + i as u8;
                        if slot.reg.is_double() {
                            em.buf.movsd_load(xmm, RAX, slot.reg.byte_offset());
                        } else {
                            em.buf.movss_load(xmm, RAX, slot.reg.byte_offset());
                        }
                    }
                }
                if reload_vfp_ptr && !ptr_loaded2 {
                    em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                }
                em.buf.jmp_to(resume_pos);
            }
            ColdTail::VfpToInt {
                j_slow,
                resume_pos,
                packed,
                src_xmm,
                src_double,
                src_idx,
                dst_xmm,
                dst_sd,
            } => {
                em.buf.patch_rel32(j_slow, em.buf.pos());
                em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                if src_double {
                    em.buf.movsd_store(RAX, (src_idx as i32) * 8, src_xmm);
                } else {
                    em.buf.movss_store(RAX, (src_idx as i32) * 4, src_xmm);
                }
                em.buf.mov_r32_imm32(R10, packed);
                em.stub_call(StubId::VfpToInt);
                em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                em.buf.movss_load(dst_xmm, RAX, (dst_sd as i32) * 4);
                em.buf.jmp_to(resume_pos);
            }
            ColdTail::LoopExitLocal {
                j_exit,
                target_label,
                vfp_slots,
                promoted_r10,
                promoted_r11,
            } => {
                em.buf.patch_rel32(j_exit, em.buf.pos());
                let mut ptr_loaded = false;
                for (i, slot_opt) in vfp_slots.iter().enumerate() {
                    if let Some(slot) = *slot_opt {
                        if slot.dirty {
                            if !ptr_loaded {
                                em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                                ptr_loaded = true;
                            }
                            let xmm = VFP_BASE_XMM + i as u8;
                            if slot.reg.is_double() {
                                em.buf.movsd_store(RAX, slot.reg.byte_offset(), xmm);
                            } else {
                                em.buf.movss_store(RAX, slot.reg.byte_offset(), xmm);
                            }
                        }
                    }
                }
                if let Some(g) = promoted_r10 {
                    em.buf.str_r32_mem(R10, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
                }
                if let Some(g) = promoted_r11 {
                    em.buf.str_r32_mem(R11, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
                }
                let p = em.buf.jmp_rel32();
                em.local_patches.push(LocalPatch { disp_pos: p, target_label, cc: None });
            }
            ColdTail::LoopExitJump {
                j_exit,
                target,
                target_thumb,
                vfp_slots,
                promoted_r10,
                promoted_r11,
            } => {
                em.buf.patch_rel32(j_exit, em.buf.pos());
                let mut ptr_loaded = false;
                for (i, slot_opt) in vfp_slots.iter().enumerate() {
                    if let Some(slot) = *slot_opt {
                        if slot.dirty {
                            if !ptr_loaded {
                                em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                                ptr_loaded = true;
                            }
                            let xmm = VFP_BASE_XMM + i as u8;
                            if slot.reg.is_double() {
                                em.buf.movsd_store(RAX, slot.reg.byte_offset(), xmm);
                            } else {
                                em.buf.movss_store(RAX, slot.reg.byte_offset(), xmm);
                            }
                        }
                    }
                }
                if let Some(g) = promoted_r10 {
                    em.buf.str_r32_mem(R10, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
                }
                if let Some(g) = promoted_r11 {
                    em.buf.str_r32_mem(R11, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
                }
                let same_mode = (target_thumb && em.mode == Mode::Thumb)
                    || (!target_thumb && em.mode == Mode::Arm);
                if !same_mode {
                    em.buf.str_imm8_mem(RBX, offsets::CTX_THUMB as i32, target_thumb as u8);
                }
                let t_key = target | (target_thumb as u32);
                if em.known_targets.contains(t_key) {
                    let disp = em.buf.jmp_rel32();
                    em.relocs.push(Reloc {
                        local_disp_pos: disp as u32,
                        kind: RelocKind::DirectTailJump(t_key),
                    });
                } else {
                    em.buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 15 * 4) as i32, target);
                    em.stub_jump(StubId::IndirectJump);
                }
            }
        }
    }

    // Cold stale-function unwind stub (delegates to shared `StubId::StaleCheck` — saves ~19 B/fn).
    if let Some((j_stale, resume_entry, entry_addr, f_idx)) = em.stale_check {
        em.buf.patch_rel32(j_stale, em.buf.pos());
        em.buf.mov_r32_imm32(RCX, f_idx);
        em.buf.mov_r32_imm32(RDX, entry_addr | (thumb as u32));
        em.stub_call(StubId::StaleCheck);
        em.buf.jmp_to(resume_entry);
    }

    // Cold depth-overflow stub (grouped by target without heap allocation):
    if !em.depth_overflow_patches.is_empty() {
        em.depth_overflow_patches.sort_unstable_by_key(|&(site, target)| (target, site));
        let mut tail_jumps = Vec::new();
        let mut none_start = 0usize;
        while none_start < em.depth_overflow_patches.len()
            && em.depth_overflow_patches[none_start].1.is_none()
        {
            none_start += 1;
        }
        let some_patches = &em.depth_overflow_patches[none_start..];
        let mut p_idx = 0usize;
        while p_idx < some_patches.len() {
            let target = some_patches[p_idx].1.unwrap();
            let here = em.buf.pos();
            while p_idx < some_patches.len() && some_patches[p_idx].1 == Some(target) {
                em.buf.patch_rel32(some_patches[p_idx].0, here);
                p_idx += 1;
            }
            em.buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 15 * 4) as i32, target);
            if p_idx < some_patches.len() {
                tail_jumps.push(em.buf.jmp_rel32());
            }
        }
        let depth_tail = em.buf.pos();
        for &(site, _) in &em.depth_overflow_patches[..none_start] {
            em.buf.patch_rel32(site, depth_tail);
        }
        for j in tail_jumps {
            em.buf.patch_rel32(j, depth_tail);
        }
        if !em.options.emit_budget_checks {
            em.buf.alu_r32_imm32(AluOp::Sub, R14, 1);
        } else {
            em.buf.ldr_r32_mem(RAX, RBX, offsets::CTX_DEPTH as i32);
            em.buf.alu_r32_imm32(AluOp::Sub, RAX, 1);
            em.buf.str_r32_mem(RAX, RBX, offsets::CTX_DEPTH as i32);
        }
        em.buf.str_imm32_mem(RBX, offsets::CTX_EXIT as i32, EXIT_UNWIND);
        let j_epi = em.buf.jmp_rel32();
        em.epilogue_patches.push(j_epi);
    }

    // Cold budget-exhausted stubs (falls straight into epilogue):
    if !em.budget_exits.is_empty() {
        let mut exit_jumps = Vec::with_capacity(em.budget_exits.len());
        let budget_exits = std::mem::take(&mut em.budget_exits);
        for be in budget_exits {
            em.buf.patch_rel32(be.disp_pos, em.buf.pos());
            if !be.vfp_flush.is_empty() {
                em.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                for (slot_idx, reg) in be.vfp_flush {
                    let xmm = VFP_BASE_XMM + slot_idx;
                    if reg.is_double() {
                        em.buf.movsd_store(RAX, reg.byte_offset(), xmm);
                    } else {
                        em.buf.movss_store(RAX, reg.byte_offset(), xmm);
                    }
                }
            }
            if let Some(g) = be.promoted_r10 {
                em.buf.str_r32_mem(R10, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
            }
            if let Some(g) = be.promoted_r11 {
                em.buf.str_r32_mem(R11, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
            }
            em.buf.alu_r32_imm32(AluOp::Add, R14, be.count as i32);
            em.buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 15 * 4) as i32, be.guest_addr);
            exit_jumps.push(em.buf.jmp_rel32());
        }
        let budget_out = em.buf.pos();
        for j in exit_jumps {
            em.buf.patch_rel32(j, budget_out);
        }
        em.buf.str_imm32_mem(RBX, offsets::CTX_EXIT as i32, EXIT_BUDGET);
    }

    // Shared function epilogue:
    let epilogue = em.buf.pos();
    for p in &em.epilogue_patches {
        em.buf.patch_rel32(*p, epilogue);
    }
    em.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
    em.buf.ret();

    for lp in &em.local_patches {
        let idx = scratch
            .label_map
            .binary_search_by_key(&lp.target_label, |&(a, _)| a)
            .expect("missing local patch target label");
        let target_byte = scratch.label_map[idx].1 as usize;
        em.buf.patch_rel32(lp.disp_pos, target_byte);
    }

    scratch.spans.extend_from_slice(&em.folded_spans);

    // Return owned scratch buffers back for reuse across the chunk.
    scratch.buf = em.buf;
    scratch.relocs = em.relocs;
    scratch.local_patches = em.local_patches;
    scratch.epilogue_patches = em.epilogue_patches;
    scratch.depth_overflow_patches = em.depth_overflow_patches;
    scratch.budget_exits = em.budget_exits;
    scratch.cold_tails = em.cold_tails;
    scratch.interpreted_addrs = em.interpreted_addrs;
    scratch.folded_spans = em.folded_spans;
}

impl FnEmitter<'_> {
    #[inline(always)]
    pub(crate) fn clear_fwd_gpr(&mut self) {
        self.fwd_gpr = None;
    }

    #[inline(always)]
    pub(crate) fn clobber_fwd(&mut self, host_r32: u8) {
        if matches!(self.fwd_gpr, Some((_, h)) if h == host_r32) {
            self.fwd_gpr = None;
        }
    }

    #[inline(always)]
    pub(crate) fn allow_fwd_from_last_store(&mut self) {
        self.next_fwd_gpr = self.last_store;
    }

    #[inline(always)]
    pub(crate) fn mark_vfp_ptr_live(&mut self) {
        self.next_vfp_ptr_live = self.vfp_ptr_live;
    }

    #[inline(always)]
    pub(crate) fn gpr_reg(&self, guest_reg: u32) -> Option<u8> {
        if let Some(p) = pinned_gpr(guest_reg) {
            Some(p)
        } else if self.promoted_r10 == Some(guest_reg) {
            Some(R10)
        } else if self.promoted_r11 == Some(guest_reg) {
            Some(R11)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn load_gpr(&mut self, host_r32: u8, guest_reg: u32, pc_val: u32) {
        if guest_reg == 15 {
            if host_r32 == RAX {
                self.vfp_ptr_live = false;
            }
            if let Some((_, h)) = self.fwd_gpr {
                if h == host_r32 {
                    self.fwd_gpr = None;
                }
            }
            self.buf.mov_r32_imm32(host_r32, pc_val);
        } else if let Some(p) = self.gpr_reg(guest_reg) {
            if host_r32 != p {
                if host_r32 == RAX {
                    self.vfp_ptr_live = false;
                }
                if let Some((_, h)) = self.fwd_gpr {
                    if h == host_r32 {
                        self.fwd_gpr = None;
                    }
                }
                self.buf.mov_r32_r32(host_r32, p);
            }
        } else if let Some((g, h)) = self.fwd_gpr {
            if g == guest_reg {
                if host_r32 != h {
                    if host_r32 == RAX {
                        self.vfp_ptr_live = false;
                    }
                    self.buf.mov_r32_r32(host_r32, h);
                } else {
                    self.fwd_gpr = None;
                }
                return;
            }
            if host_r32 == RAX {
                self.vfp_ptr_live = false;
            }
            if h == host_r32 {
                self.fwd_gpr = None;
            }
            self.buf.ldr_r32_mem(host_r32, RBX, (offsets::CTX_R0 as i32) + (guest_reg as i32) * 4);
        } else {
            if host_r32 == RAX {
                self.vfp_ptr_live = false;
            }
            self.buf.ldr_r32_mem(host_r32, RBX, (offsets::CTX_R0 as i32) + (guest_reg as i32) * 4);
        }
    }

    /// Returns the host register holding `guest_reg` with ZERO instructions if pinned/promoted
    /// or forwarded in `self.fwd_gpr` (provided the forwarded register is not in `avoid_mask`),
    /// otherwise loads it into `scratch` and returns `scratch`.
    #[inline]
    pub(crate) fn read_gpr_not(
        &mut self,
        guest_reg: u32,
        pc_val: u32,
        scratch: u8,
        avoid_mask: u16,
    ) -> u8 {
        if let Some(p) = self.gpr_reg(guest_reg) {
            p
        } else if let Some((g, h)) = self.fwd_gpr {
            if g == guest_reg && (avoid_mask & (1u16 << h)) == 0 {
                h
            } else {
                self.load_gpr(scratch, guest_reg, pc_val);
                scratch
            }
        } else {
            self.load_gpr(scratch, guest_reg, pc_val);
            scratch
        }
    }

    /// Returns the host register holding `guest_reg` with ZERO instructions if pinned/promoted
    /// or forwarded in `self.fwd_gpr`, otherwise loads it into `scratch` and returns `scratch`.
    #[inline]
    pub(crate) fn read_gpr(&mut self, guest_reg: u32, pc_val: u32, scratch: u8) -> u8 {
        self.read_gpr_not(guest_reg, pc_val, scratch, 0)
    }

    #[inline]
    pub(crate) fn store_gpr(&mut self, guest_reg: u32, host_r32: u8) {
        debug_assert!(guest_reg < 15);
        self.fwd_gpr = None;
        if let Some(p) = self.gpr_reg(guest_reg) {
            self.last_store = None;
            if host_r32 != p {
                self.buf.mov_r32_r32(p, host_r32);
            }
        } else {
            self.buf.str_r32_mem(host_r32, RBX, (offsets::CTX_R0 as i32) + (guest_reg as i32) * 4);
            self.last_store = Some((guest_reg, host_r32));
        }
    }

    /// Flushes and clears all unlocked VFP cache slots while leaving locked loop slots intact.
    /// NEVER modifies EFLAGS.
    pub(crate) fn vfp_flush_unlocked(&mut self) {
        let mut ptr_loaded = self.vfp_ptr_live;
        for i in 0..VFP_SLOTS {
            let xmm = VFP_BASE_XMM + i as u8;
            if (self.locked_vfp_mask & (1u16 << xmm)) != 0 {
                continue;
            }
            if let Some(slot) = self.vfp_cache.slots[i] {
                if slot.dirty {
                    if !ptr_loaded {
                        self.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                        ptr_loaded = true;
                        self.vfp_ptr_live = true;
                        self.fwd_gpr = None;
                    }
                    if slot.reg.is_double() {
                        self.buf.movsd_store(RAX, slot.reg.byte_offset(), xmm);
                    } else {
                        self.buf.movss_store(RAX, slot.reg.byte_offset(), xmm);
                    }
                }
                self.vfp_cache.slots[i] = None;
            }
        }
    }

    /// Writes back any loop-promoted `R10D`/`R11D` GPRs to `ctx.r[g]`. NEVER modifies EFLAGS.
    #[inline]
    pub(crate) fn writeback_promoted_gprs(&mut self) {
        if let Some(g) = self.promoted_r10 {
            self.buf.str_r32_mem(R10, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
        }
        if let Some(g) = self.promoted_r11 {
            self.buf.str_r32_mem(R11, RBX, (offsets::CTX_R0 as i32) + (g as i32) * 4);
        }
    }

    #[inline]
    pub(crate) fn reset_active_loop_state(&mut self) {
        self.vfp_cache.slots = [None; VFP_SLOTS];
        self.locked_vfp_mask = 0;
        self.promoted_r10 = None;
        self.promoted_r11 = None;
        self.active_loop = None;
    }

    pub(crate) fn exit_active_loop(&mut self) {
        self.vfp_ptr_live = false;
        self.flush_vfp_cache();
        self.writeback_promoted_gprs();
        self.reset_active_loop_state();
        self.next_vfp_ptr_live = false;
        self.next_fwd_gpr = None;
    }

    /// Flushes all dirty VFP cache slots back to `ctx.vfp` using `ptr_reg` as the base pointer
    /// scratch (ONLY clobbers `ptr_reg` if at least one slot is dirty; NEVER touches EFLAGS),
    /// and clears all 13 cache slots.
    pub(crate) fn flush_vfp_cache_using(&mut self, ptr_reg: u8) {
        let mut ptr_loaded = false;
        if ptr_reg == RAX {
            self.vfp_ptr_live = false;
        }
        for i in 0..VFP_SLOTS {
            if let Some(slot) = self.vfp_cache.slots[i] {
                if slot.dirty {
                    if !ptr_loaded {
                        self.buf.ldr_r64_mem(ptr_reg, RBX, offsets::CTX_VFP as i32);
                        ptr_loaded = true;
                        if ptr_reg == RAX {
                            self.vfp_ptr_live = true;
                            self.fwd_gpr = None;
                        }
                    }
                    let xmm = VFP_BASE_XMM + i as u8;
                    if slot.reg.is_double() {
                        self.buf.movsd_store(ptr_reg, slot.reg.byte_offset(), xmm);
                    } else {
                        self.buf.movss_store(ptr_reg, slot.reg.byte_offset(), xmm);
                    }
                }
                self.vfp_cache.slots[i] = None;
            }
        }
    }

    #[inline]
    pub(crate) fn flush_vfp_cache(&mut self) {
        self.flush_vfp_cache_using(RAX);
    }

    #[inline(always)]
    pub(crate) fn vfp_is_full(&self) -> bool {
        self.vfp_cache.is_full()
    }

    #[inline]
    pub(crate) fn ensure_vfp_ptr(&mut self) {
        if !self.vfp_ptr_live {
            self.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
            self.vfp_ptr_live = true;
            self.fwd_gpr = None;
        }
    }

    /// Flushes (if dirty) and evicts any strictly-different overlapping S/D alias for `reg`,
    /// then returns `Some(xmm)` on hit (updating LRU tick) or `None` on miss WITHOUT evicting anything.
    pub(crate) fn vfp_try_read_cached(&mut self, reg: VfpReg) -> Option<u8> {
        let mut ptr_loaded = self.vfp_ptr_live;
        for i in 0..VFP_SLOTS {
            if let Some(slot) = self.vfp_cache.slots[i] {
                if slot.reg != reg && slot.reg.aliases(reg) {
                    if slot.dirty {
                        if !ptr_loaded {
                            self.buf.ldr_r64_mem(RAX, RBX, offsets::CTX_VFP as i32);
                            ptr_loaded = true;
                            self.vfp_ptr_live = true;
                            self.fwd_gpr = None;
                        }
                        let xmm = VFP_BASE_XMM + i as u8;
                        if slot.reg.is_double() {
                            self.buf.movsd_store(RAX, slot.reg.byte_offset(), xmm);
                        } else {
                            self.buf.movss_store(RAX, slot.reg.byte_offset(), xmm);
                        }
                    }
                    self.vfp_cache.slots[i] = None;
                }
            }
        }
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

    /// Flushes (if dirty) and evicts `reg` AND any overlapping S/D alias from the VFP cache.
    pub(crate) fn vfp_flush_and_evict(&mut self, reg: VfpReg, ptr_reg: u8) {
        let mut ptr_loaded = ptr_reg == RAX && self.vfp_ptr_live;
        for i in 0..VFP_SLOTS {
            if let Some(slot) = self.vfp_cache.slots[i] {
                if slot.reg.aliases(reg) {
                    if slot.dirty {
                        if !ptr_loaded {
                            self.buf.ldr_r64_mem(ptr_reg, RBX, offsets::CTX_VFP as i32);
                            ptr_loaded = true;
                            if ptr_reg == RAX {
                                self.vfp_ptr_live = true;
                                self.fwd_gpr = None;
                            }
                        }
                        let xmm = VFP_BASE_XMM + i as u8;
                        if slot.reg.is_double() {
                            self.buf.movsd_store(ptr_reg, slot.reg.byte_offset(), xmm);
                        } else {
                            self.buf.movss_store(ptr_reg, slot.reg.byte_offset(), xmm);
                        }
                    }
                    self.vfp_cache.slots[i] = None;
                }
            }
        }
    }

    /// Allocates or hits a cached `XMM3..XMM15` register for `reg`, maintaining exact `S`/`D`
    /// aliasing coherence. Never evicts or allocates any XMM whose bit is set in `pinned_xmm_mask`.
    fn vfp_alloc_slot(
        &mut self,
        reg: VfpReg,
        load_if_miss: bool,
        mark_dirty: bool,
        pinned_xmm_mask: u16,
        ptr_reg: u8,
    ) -> u8 {
        let mut ptr_loaded = ptr_reg == RAX && self.vfp_ptr_live;
        // 1. Flush & evict any strictly-different overlapping S/D alias first.
        for i in 0..VFP_SLOTS {
            if let Some(slot) = self.vfp_cache.slots[i] {
                if slot.reg != reg && slot.reg.aliases(reg) {
                    if slot.dirty {
                        if !ptr_loaded {
                            self.buf.ldr_r64_mem(ptr_reg, RBX, offsets::CTX_VFP as i32);
                            ptr_loaded = true;
                            if ptr_reg == RAX {
                                self.vfp_ptr_live = true;
                                self.fwd_gpr = None;
                            }
                        }
                        let xmm = VFP_BASE_XMM + i as u8;
                        if slot.reg.is_double() {
                            self.buf.movsd_store(ptr_reg, slot.reg.byte_offset(), xmm);
                        } else {
                            self.buf.movss_store(ptr_reg, slot.reg.byte_offset(), xmm);
                        }
                    }
                    self.vfp_cache.slots[i] = None;
                }
            }
        }

        // 2. Hit existing slot for `reg`?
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

        // 3. Pick a free (preferred) or LRU slot not in `pinned_xmm_mask | self.locked_vfp_mask`.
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
                    let cur_u = self.vfp_cache.slots[i].unwrap().last_use;
                    let best_u = self.vfp_cache.slots[best].unwrap().last_use;
                    if cur_u < best_u { Some(i) } else { Some(best) }
                }
            };
        }
        let idx = victim.expect("VfpCache victim slot exhausted");
        let xmm = VFP_BASE_XMM + idx as u8;

        if let Some(old) = self.vfp_cache.slots[idx] {
            if old.dirty {
                if !ptr_loaded {
                    self.buf.ldr_r64_mem(ptr_reg, RBX, offsets::CTX_VFP as i32);
                    ptr_loaded = true;
                    if ptr_reg == RAX {
                        self.vfp_ptr_live = true;
                        self.fwd_gpr = None;
                    }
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
                self.buf.ldr_r64_mem(ptr_reg, RBX, offsets::CTX_VFP as i32);
                if ptr_reg == RAX {
                    self.vfp_ptr_live = true;
                    self.fwd_gpr = None;
                }
            }
            if reg.is_double() {
                self.buf.movsd_load(xmm, ptr_reg, reg.byte_offset());
            } else {
                self.buf.movss_load(xmm, ptr_reg, reg.byte_offset());
            }
        }

        let tick = self.vfp_cache.next_tick();
        self.vfp_cache.slots[idx] = Some(VfpSlot { reg, dirty: mark_dirty, last_use: tick });
        xmm
    }

    #[inline]
    pub(crate) fn vfp_read(&mut self, reg: VfpReg, pinned_xmm_mask: u16) -> u8 {
        self.vfp_alloc_slot(reg, true, false, pinned_xmm_mask, RAX)
    }

    #[inline]
    pub(crate) fn vfp_write(&mut self, reg: VfpReg, pinned_xmm_mask: u16) -> u8 {
        self.vfp_alloc_slot(reg, false, true, pinned_xmm_mask, RAX)
    }

    #[inline]
    pub(crate) fn vfp_read_write(&mut self, reg: VfpReg, pinned_xmm_mask: u16) -> u8 {
        self.vfp_alloc_slot(reg, true, true, pinned_xmm_mask, RAX)
    }

    #[inline]
    pub(crate) fn vfp_write_with(&mut self, reg: VfpReg, pinned_xmm_mask: u16, ptr_reg: u8) -> u8 {
        self.vfp_alloc_slot(reg, false, true, pinned_xmm_mask, ptr_reg)
    }

    #[inline]
    pub(crate) fn stub_call(&mut self, id: StubId) {
        self.clear_fwd_gpr();
        let disp = self.buf.call_rel32();
        self.relocs.push(Reloc { local_disp_pos: disp as u32, kind: RelocKind::StubCall(id) });
    }

    #[inline]
    pub(crate) fn stub_jump(&mut self, id: StubId) {
        self.clear_fwd_gpr();
        let disp = self.buf.jmp_rel32();
        self.relocs.push(Reloc { local_disp_pos: disp as u32, kind: RelocKind::StubJmp(id) });
    }

    fn emit_block_budget(&mut self, guest_addr: u32, count: u32) {
        if !self.options.emit_budget_checks {
            return;
        }
        let vfp_flush = if let Some(lp) = &self.active_loop {
            let mut list = Vec::with_capacity(lp.vfp_written_regs.len());
            for &reg in &lp.vfp_written_regs {
                if let Some(slot_idx) =
                    self.vfp_cache.slots.iter().position(|s| s.is_some_and(|x| x.reg == reg))
                {
                    list.push((slot_idx as u8, reg));
                }
            }
            list
        } else {
            Vec::new()
        };
        self.buf.alu_r32_imm32(AluOp::Sub, R14, count as i32);
        let disp_pos = self.buf.jcc_rel32(cc::L);
        self.budget_exits.push(BudgetExit {
            disp_pos,
            guest_addr,
            count,
            vfp_flush,
            promoted_r10: self.promoted_r10,
            promoted_r11: self.promoted_r11,
        });
    }

    /// Evaluates ARM condition `0..=13` from packed `r15d` (`NZCV` in `[31:28]`),
    /// returning the x86 condition code that is true when the ARM condition holds.
    /// Clobbers `rax` (for `8..=13`) and EFLAGS.
    fn emit_cond_test(&mut self, arm_cond: u32) -> u8 {
        match arm_cond {
            0 | 1 => {
                self.buf.bt_r32_imm8(R15, 30); // Z -> CF
                if arm_cond == 0 { cc::C } else { cc::NC }
            }
            2 | 3 => {
                self.buf.bt_r32_imm8(R15, 29); // C -> CF
                if arm_cond == 2 { cc::C } else { cc::NC }
            }
            4 | 5 => {
                self.buf.test_r32_r32(R15, R15); // N -> SF
                if arm_cond == 4 { cc::S } else { cc::NS }
            }
            6 | 7 => {
                self.buf.bt_r32_imm8(R15, 28); // V -> CF
                if arm_cond == 6 { cc::C } else { cc::NC }
            }
            8 | 9 => {
                // HI: C==1 && Z==0  <=>  (r15d & 0x6000_0000) == 0x2000_0000
                self.buf.mov_r32_r32(RAX, R15);
                self.buf.alu_r32_imm32(AluOp::And, RAX, 0x6000_0000);
                self.buf.alu_r32_imm32(AluOp::Cmp, RAX, 0x2000_0000);
                if arm_cond == 8 { cc::E } else { cc::NE }
            }
            10 | 11 => {
                // GE: N == V  <=>  ((r15d << 3) ^ r15d)[31] == 0
                self.buf.mov_r32_r32(RAX, R15);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 3);
                self.buf.alu_r32_r32(AluOp::Xor, RAX, R15);
                if arm_cond == 10 { cc::NS } else { cc::S }
            }
            12 | 13 => {
                // GT: Z == 0 && N == V  <=>  (((r15d << 3) ^ r15d) & 0xC000_0000) == 0
                // (relies on r15d[27:0] == 0 so bit 30 of (r15d << 3) is 0)
                self.buf.mov_r32_r32(RAX, R15);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 3);
                self.buf.alu_r32_r32(AluOp::Xor, RAX, R15);
                self.buf.alu_r32_imm32(AluOp::And, RAX, 0xC000_0000u32 as i32);
                if arm_cond == 12 { cc::E } else { cc::NE }
            }
            _ => unreachable!("invalid ARM condition {arm_cond}"),
        }
    }

    pub(crate) fn emit_cond_skip(&mut self, arm_cond: u32) -> Option<usize> {
        if arm_cond >= 14 {
            return None;
        }
        self.clear_fwd_gpr();
        self.flush_vfp_cache();
        let cond_true = self.emit_cond_test(arm_cond);
        Some(self.buf.jcc_rel32(cc::invert(cond_true)))
    }

    /// Emits a conditional local jump (`arm_cond` 0..=13, or unconditional if >= 14) to `target_label`.
    pub(crate) fn emit_cond_local_branch(&mut self, arm_cond: u32, target_label: u32) {
        self.clear_fwd_gpr();
        if let Some(lp) = &self.active_loop {
            let header_addr = lp.header_addr;
            let body_pos = lp.body_pos;
            if target_label == header_addr {
                self.vfp_flush_unlocked();
                if arm_cond >= 14 {
                    self.buf.jmp_to(body_pos);
                } else {
                    let cond_true = self.emit_cond_test(arm_cond);
                    let p = self.buf.jcc_rel32(cond_true);
                    self.buf.patch_rel32(p, body_pos);
                }
                return;
            }
            if arm_cond < 14 {
                let cond_true = self.emit_cond_test(arm_cond);
                let j_exit = self.buf.jcc_rel32(cond_true);
                self.cold_tails.push(ColdTail::LoopExitLocal {
                    j_exit,
                    target_label,
                    vfp_slots: self.vfp_cache.slots,
                    promoted_r10: self.promoted_r10,
                    promoted_r11: self.promoted_r11,
                });
                return;
            }
        }
        self.flush_vfp_cache();
        self.writeback_promoted_gprs();
        if arm_cond >= 14 {
            let p = self.buf.jmp_rel32();
            self.local_patches.push(LocalPatch { disp_pos: p, target_label, cc: None });
            return;
        }
        let cond_true = self.emit_cond_test(arm_cond);
        let p = self.buf.jcc_rel32(cond_true);
        self.local_patches.push(LocalPatch { disp_pos: p, target_label, cc: Some(cond_true) });
    }

    pub(crate) fn patch_cond_skip(&mut self, skip: Option<usize>) {
        if let Some(disp) = skip {
            self.buf.patch_rel32(disp, self.buf.pos());
        }
    }

    #[inline(always)]
    pub(crate) fn need_logical_flags(&self, has_carry: bool) -> bool {
        let mask = if has_carry { FLAG_NZC } else { FLAG_NZ };
        (self.current_live_flags & mask) != 0
    }

    fn set_nzcv(&mut self, sub: bool) {
        if self.defer_flags {
            self.deferred_kind = Some(if sub { FlagKind::Sub } else { FlagKind::Add });
            return;
        }
        let live = self.current_live_flags;
        if live == 0 {
            return;
        }
        self.clear_fwd_gpr();
        // Read only live flags BEFORE any flag-modifying instruction!
        // Clobbers subset of RAX, RCX, RDX, R11 (preserves R10 and all pinned GPRs RDI/RSI/RBP/R13/R8/R9).
        match live {
            FLAG_N => {
                self.buf.setcc_r8(cc::S, RAX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 31);
                self.buf.mov_r32_r32(R15, RAX);
            }
            FLAG_Z => {
                self.buf.setcc_r8(cc::Z, RAX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 30);
                self.buf.mov_r32_r32(R15, RAX);
            }
            FLAG_C => {
                self.buf.setcc_r8(if sub { cc::NC } else { cc::C }, RAX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 29);
                self.buf.mov_r32_r32(R15, RAX);
            }
            FLAG_V => {
                self.buf.setcc_r8(cc::O, RAX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 28);
                self.buf.mov_r32_r32(R15, RAX);
            }
            FLAG_NZ => {
                self.buf.setcc_r8(cc::S, RAX);
                self.buf.setcc_r8(cc::Z, RCX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.movzx_r32_r8(RCX, RCX);
                self.buf.lea_r32_sib(RAX, RCX, RAX, 2, 0);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 30);
                self.buf.mov_r32_r32(R15, RAX);
            }
            m if m == (FLAG_Z | FLAG_C) => {
                self.buf.setcc_r8(cc::Z, RAX);
                self.buf.setcc_r8(if sub { cc::NC } else { cc::C }, RCX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.movzx_r32_r8(RCX, RCX);
                self.buf.lea_r32_sib(RAX, RCX, RAX, 2, 0);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 29);
                self.buf.mov_r32_r32(R15, RAX);
            }
            m if m == (FLAG_N | FLAG_V) => {
                self.buf.setcc_r8(cc::S, RAX);
                self.buf.setcc_r8(cc::O, RCX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.movzx_r32_r8(RCX, RCX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 3);
                self.buf.alu_r32_r32(AluOp::Or, RAX, RCX);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 28);
                self.buf.mov_r32_r32(R15, RAX);
            }
            m if m == (FLAG_N | FLAG_Z | FLAG_V) => {
                self.buf.setcc_r8(cc::S, RAX);
                self.buf.setcc_r8(cc::Z, RCX);
                self.buf.setcc_r8(cc::O, RDX);
                self.buf.movzx_r32_r8(RAX, RAX);
                self.buf.movzx_r32_r8(RCX, RCX);
                self.buf.movzx_r32_r8(RDX, RDX);
                self.buf.lea_r32_sib(RAX, RCX, RAX, 2, 0);
                self.buf.lea_r32_sib(RAX, RDX, RAX, 4, 0);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 28);
                self.buf.mov_r32_r32(R15, RAX);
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
                // Parallel LEA packing tree: ((N*2 + Z)*4 + (C*2 + V)) << 28
                self.buf.lea_r32_sib(RAX, RCX, RAX, 2, 0);
                self.buf.lea_r32_sib(RDX, R11, RDX, 2, 0);
                self.buf.lea_r32_sib(RAX, RDX, RAX, 4, 0);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 28);
                self.buf.mov_r32_r32(R15, RAX);
            }
        }
    }

    /// Captures live x86 `SF, ZF, CF, OF` after an `ADD`/`ADC` operation into `r15d[31:28]`
    /// (ARM `C = x86 CF`). Clobbers `rax, rcx, rdx, r11`.
    pub(crate) fn set_nzcv_add(&mut self) {
        self.set_nzcv(false);
    }

    /// Captures live x86 `SF, ZF, CF, OF` after a `SUB`/`CMP`/`SBC`/`RSC`/`NEG` operation into
    /// `r15d[31:28]` (ARM `C = !x86 CF`). Clobbers `rax, rcx, rdx, r11`.
    pub(crate) fn set_nzcv_sub(&mut self) {
        self.set_nzcv(true);
    }

    pub(crate) fn emit_epilogue_jump(&mut self) {
        let p = self.buf.jmp_rel32();
        self.epilogue_patches.push(p);
    }

    pub(crate) fn emit_check_unwind(&mut self) {
        // cmp dword ptr [rbx + CTX_EXIT], 0 (4 bytes; does not clobber RAX)
        let disp = offsets::CTX_EXIT as i32;
        debug_assert!(i8::try_from(disp).is_ok());
        self.buf.emit_u8(0x83);
        self.buf.emit_u8(0x7B);
        self.buf.emit_u8(disp as i8 as u8);
        self.buf.emit_u8(0x00);
        let p = self.buf.jcc_rel32(cc::NZ);
        self.epilogue_patches.push(p);
    }

    /// Checks if signed 64-bit value in `x_val` overflows `i32`, setting `ctx.q = 1` if so,
    /// and writes the low 32 bits into host `rd`. Never touches `R8`/`R9` unless `rd` is `R8`/`R9`.
    pub(crate) fn emit_accumulate_q(&mut self, rd: u8, x_val: u8) {
        let tmp = [R10, R11, RAX, RCX, RDX]
            .into_iter()
            .find(|&r| r != x_val && r != rd)
            .unwrap();
        self.buf.movsxd_r64_r32(tmp, x_val);
        self.buf.alu_r64_r64(AluOp::Cmp, tmp, x_val);
        let j_ok = self.buf.jcc_rel8(cc::E);
        self.buf.str_imm8_mem(RBX, offsets::CTX_Q as i32, 1);
        self.buf.patch_rel8(j_ok, self.buf.pos());
        if rd != x_val {
            self.buf.mov_r32_r32(rd, x_val);
        }
    }

    /// Saturates signed 64-bit value in `x_val` to `[-(1<<(bits-1)), (1<<(bits-1))-1]` (or
    /// unsigned `[0, (1<<bits)-1]`), setting `ctx.q = 1` on clamp, and writes host 32-bit `rd`.
    pub(crate) fn emit_saturate(&mut self, rd: u8, x_val: u8, bits: u32, unsigned: bool) {
        let (min_v, max_v): (i64, i64) = if unsigned {
            let max = if bits >= 32 { 0xFFFF_FFFF } else { (1i64 << bits) - 1 };
            (0, max)
        } else {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        };
        let tmp = [R10, R11, RAX, RCX, RDX]
            .into_iter()
            .find(|&r| r != x_val && r != rd)
            .unwrap();

        self.buf.mov_r64_imm64(tmp, max_v as u64);
        self.buf.alu_r64_r64(AluOp::Cmp, x_val, tmp);
        let j_le = self.buf.jcc_rel8(cc::LE);
        self.buf.str_imm8_mem(RBX, offsets::CTX_Q as i32, 1);
        self.buf.mov_r32_imm32(rd, max_v as u32);
        let j_done1 = self.buf.jmp_rel8();

        self.buf.patch_rel8(j_le, self.buf.pos());
        self.buf.mov_r64_imm64(tmp, min_v as u64);
        self.buf.alu_r64_r64(AluOp::Cmp, x_val, tmp);
        let j_ge = self.buf.jcc_rel8(cc::GE);
        self.buf.str_imm8_mem(RBX, offsets::CTX_Q as i32, 1);
        self.buf.mov_r32_imm32(rd, min_v as u32);
        let j_done2 = self.buf.jmp_rel8();

        self.buf.patch_rel8(j_ge, self.buf.pos());
        if rd != x_val {
            self.buf.mov_r32_r32(rd, x_val);
        }
        let done = self.buf.pos();
        self.buf.patch_rel8(j_done1, done);
        self.buf.patch_rel8(j_done2, done);
    }

    fn emit_read_impl(&mut self, addr_r32: u8, dst_r32: u8, size_bytes: u32, signed: bool) {
        self.clear_fwd_gpr();
        self.vfp_ptr_live = false;
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let idx = if let Some(m) = mask {
                self.buf.mov_r32_r32(RAX, addr_r32);
                and_eax_imm32(&mut self.buf, m);
                RAX
            } else {
                addr_r32
            };
            match (size_bytes, signed) {
                (1, true) => self.buf.ldr_s8_sib(dst_r32, R12, idx, 1, 0),
                (1, false) => self.buf.ldr_u8_sib(dst_r32, R12, idx, 1, 0),
                (2, true) => self.buf.ldr_s16_sib(dst_r32, R12, idx, 1, 0),
                (2, false) => self.buf.ldr_u16_sib(dst_r32, R12, idx, 1, 0),
                _ => self.buf.ldr_r32_sib(dst_r32, R12, idx, 1, 0),
            }
            return;
        }
        let addr = if matches!(addr_r32, RAX | RCX | RDX) {
            self.buf.mov_r32_r32(R10, addr_r32);
            R10
        } else {
            addr_r32
        };
        let j_cross = if size_bytes > 1 {
            self.buf.mov_r32_r32(RAX, addr);
            and_eax_imm32(&mut self.buf, 0xFFF);
            cmp_eax_imm32(&mut self.buf, 0x1000 - size_bytes);
            Some(self.buf.jcc_rel32(cc::A))
        } else {
            None
        };
        self.buf.mov_r32_r32(RCX, addr);
        self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
        self.buf.ldr_r64_sib(RDX, R12, RCX, 8, 0);
        self.buf.test_r64_r64(RDX, RDX);
        let j_null = self.buf.jcc_rel32(cc::Z);
        if size_bytes == 1 {
            self.buf.mov_r32_r32(RAX, addr);
            and_eax_imm32(&mut self.buf, 0xFFF);
        }
        match (size_bytes, signed) {
            (1, true) => self.buf.ldr_s8_sib(dst_r32, RDX, RAX, 1, 0),
            (1, false) => self.buf.ldr_u8_sib(dst_r32, RDX, RAX, 1, 0),
            (2, true) => self.buf.ldr_s16_sib(dst_r32, RDX, RAX, 1, 0),
            (2, false) => self.buf.ldr_u16_sib(dst_r32, RDX, RAX, 1, 0),
            _ => self.buf.ldr_r32_sib(dst_r32, RDX, RAX, 1, 0),
        }
        let resume_pos = self.buf.pos();
        self.cold_tails.push(ColdTail::SlowRead {
            j_cross,
            j_null,
            resume_pos,
            addr_r32: addr,
            dst_r32,
            size_bytes,
            signed,
        });
    }

    fn emit_write_impl(&mut self, addr_r32: u8, val_r32: u8, size_bytes: u32) {
        self.clear_fwd_gpr();
        self.vfp_ptr_live = false;
        if let MemoryMode::Fastmem { mask } = self.options.memory_mode {
            let (idx, val) = if let Some(m) = mask {
                let val = if val_r32 == RAX {
                    let tmp = if addr_r32 == RCX { RDX } else { RCX };
                    self.buf.mov_r32_r32(tmp, val_r32);
                    tmp
                } else {
                    val_r32
                };
                self.buf.mov_r32_r32(RAX, addr_r32);
                and_eax_imm32(&mut self.buf, m);
                (RAX, val)
            } else {
                (addr_r32, val_r32)
            };
            match size_bytes {
                1 => self.buf.str_r8_sib(val, R12, idx, 1, 0),
                2 => self.buf.str_r16_sib(val, R12, idx, 1, 0),
                _ => self.buf.str_r32_sib(val, R12, idx, 1, 0),
            }
            return;
        }
        let (addr, val) = if matches!(addr_r32, RAX | RCX | RDX)
            || matches!(val_r32, RAX | RCX | RDX)
        {
            // Stage addr -> r10d, val -> r11d safely before fast path clobbers RAX/RCX/RDX.
            if addr_r32 == R11 && val_r32 == R10 {
                self.buf.mov_r32_r32(RAX, addr_r32);
                self.buf.mov_r32_r32(R11, val_r32);
                self.buf.mov_r32_r32(R10, RAX);
            } else if addr_r32 == R11 {
                self.buf.mov_r32_r32(R10, addr_r32);
                if val_r32 != R11 {
                    self.buf.mov_r32_r32(R11, val_r32);
                }
            } else {
                if val_r32 != R11 {
                    self.buf.mov_r32_r32(R11, val_r32);
                }
                if addr_r32 != R10 {
                    self.buf.mov_r32_r32(R10, addr_r32);
                }
            }
            (R10, R11)
        } else {
            (addr_r32, val_r32)
        };

        let j_cross = if size_bytes > 1 {
            self.buf.mov_r32_r32(RAX, addr);
            and_eax_imm32(&mut self.buf, 0xFFF);
            cmp_eax_imm32(&mut self.buf, 0x1000 - size_bytes);
            Some(self.buf.jcc_rel32(cc::A))
        } else {
            None
        };
        self.buf.mov_r32_r32(RCX, addr);
        self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
        self.buf.ldr_r64_mem(RDX, RBX, offsets::CTX_WRITE_PAGES as i32);
        self.buf.ldr_r64_sib(RDX, RDX, RCX, 8, 0);
        self.buf.test_r64_r64(RDX, RDX);
        let j_null = self.buf.jcc_rel32(cc::Z);
        if size_bytes == 1 {
            self.buf.mov_r32_r32(RAX, addr);
            and_eax_imm32(&mut self.buf, 0xFFF);
        }
        match size_bytes {
            1 => self.buf.str_r8_sib(val, RDX, RAX, 1, 0),
            2 => self.buf.str_r16_sib(val, RDX, RAX, 1, 0),
            _ => self.buf.str_r32_sib(val, RDX, RAX, 1, 0),
        }
        let resume_pos = self.buf.pos();
        self.cold_tails.push(ColdTail::SlowWrite {
            j_cross,
            j_null,
            resume_pos,
            addr_r32: addr,
            val_r32: val,
            size_bytes,
        });
    }

    /// Memory fast/slow helpers.
    /// Contract:
    /// - Preserves `RBX`, `R12`, `R14`, `R15`, all pinned GPRs (`RDI, RSI, RBP, R13, R8, R9`),
    ///   `XMM3..XMM15`, AND `R10` & `R11` (except when `dst_r32` or pre-staging writes them) across BOTH fast & slow paths!
    /// - Clobbers `RAX, RCX, RDX` (and EFLAGS).
    #[allow(dead_code)]
    pub(crate) fn emit_read8(&mut self, addr_r32: u8, dst_r32: u8, signed: bool) {
        self.emit_read_impl(addr_r32, dst_r32, 1, signed);
    }

    #[allow(dead_code)]
    pub(crate) fn emit_read16(&mut self, addr_r32: u8, dst_r32: u8, signed: bool) {
        self.emit_read_impl(addr_r32, dst_r32, 2, signed);
    }

    #[allow(dead_code)]
    pub(crate) fn emit_read32(&mut self, addr_r32: u8, dst_r32: u8) {
        self.emit_read_impl(addr_r32, dst_r32, 4, false);
    }

    #[allow(dead_code)]
    pub(crate) fn emit_write8(&mut self, addr_r32: u8, val_r32: u8) {
        self.emit_write_impl(addr_r32, val_r32, 1);
    }

    #[allow(dead_code)]
    pub(crate) fn emit_write16(&mut self, addr_r32: u8, val_r32: u8) {
        self.emit_write_impl(addr_r32, val_r32, 2);
    }

    #[allow(dead_code)]
    pub(crate) fn emit_write32(&mut self, addr_r32: u8, val_r32: u8) {
        self.emit_write_impl(addr_r32, val_r32, 4);
    }

    pub(crate) fn emit_depth_check(&mut self, unwind_pc: Option<u32>) {
        if !self.options.emit_budget_checks {
            self.buf.alu_r32_imm32(AluOp::Add, R14, 1);
            self.buf.alu_r32_imm32(AluOp::Cmp, R14, RECOMP_DEPTH_LIMIT as i32);
        } else {
            self.buf.ldr_r32_mem(RAX, RBX, offsets::CTX_DEPTH as i32);
            self.buf.alu_r32_imm32(AluOp::Add, RAX, 1);
            self.buf.str_r32_mem(RAX, RBX, offsets::CTX_DEPTH as i32);
            self.buf.alu_r32_imm32(AluOp::Cmp, RAX, RECOMP_DEPTH_LIMIT as i32);
        }
        let p_depth = self.buf.jcc_rel32(cc::A);
        self.depth_overflow_patches.push((p_depth, unwind_pc));
    }

    pub(crate) fn emit_post_call_guard(
        &mut self,
        expected_pc: u32,
        caller_thumb: bool,
        dec_depth: bool,
        skip_ret_verify: bool,
    ) {
        if dec_depth {
            if !self.options.emit_budget_checks {
                self.buf.alu_r32_imm32(AluOp::Sub, R14, 1);
            } else {
                self.buf.ldr_r32_mem(RAX, RBX, offsets::CTX_DEPTH as i32);
                self.buf.alu_r32_imm32(AluOp::Sub, RAX, 1);
                self.buf.str_r32_mem(RAX, RBX, offsets::CTX_DEPTH as i32);
            }
        }
        self.emit_check_unwind();

        if !self.options.verify_return_pc || skip_ret_verify {
            return;
        }

        self.buf.ldr_r32_mem(RAX, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
        self.buf.alu_r32_imm32(AluOp::Xor, RAX, expected_pc as i32);
        self.buf.ldr_u8_mem(RCX, RBX, offsets::CTX_THUMB as i32);
        if caller_thumb {
            self.buf.alu_r32_imm32(AluOp::Xor, RCX, 1);
        }
        self.buf.alu_r32_r32(AluOp::Or, RAX, RCX);
        let j_ok = self.buf.jcc_rel8(cc::Z);
        self.stub_jump(StubId::IndirectJump);
        self.buf.patch_rel8(j_ok, self.buf.pos());
    }

    pub(crate) fn emit_call(&mut self, link: u32, target: u32, callee_thumb: bool) -> bool {
        self.flush_vfp_cache();
        let caller_thumb = (link & 1) != 0;
        let t_key = target | (callee_thumb as u32);
        let is_direct = self.known_targets.contains(t_key);
        let is_leaf = is_direct && self.leaf_targets.contains(t_key);
        let is_pure_ret = is_leaf
            && caller_thumb == callee_thumb
            && self.pure_return_targets.contains(t_key);

        self.buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 14 * 4) as i32, link);
        if !is_direct {
            self.buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 15 * 4) as i32, target);
        }
        if callee_thumb != caller_thumb {
            self.buf.str_imm8_mem(RBX, offsets::CTX_THUMB as i32, callee_thumb as u8);
        }
        if !is_leaf {
            self.emit_depth_check(is_direct.then_some(target));
        }

        if is_direct {
            let disp = self.buf.call_rel32();
            self.relocs.push(Reloc { local_disp_pos: disp as u32, kind: RelocKind::DirectCall(t_key) });
        } else {
            self.stub_call(StubId::IndirectCall);
        }

        self.emit_post_call_guard(link & !1, caller_thumb, !is_leaf, is_pure_ret);
        if !self.options.verify_return_pc && callee_thumb != caller_thumb {
            self.buf.str_imm8_mem(RBX, offsets::CTX_THUMB as i32, caller_thumb as u8);
        }
        true
    }

    pub(crate) fn emit_jump(&mut self, target: u32, target_thumb: bool) -> bool {
        let same_mode = (target_thumb && self.mode == Mode::Thumb) || (!target_thumb && self.mode == Mode::Arm);
        if same_mode {
            if let Some(lp) = &self.active_loop {
                if target == lp.header_addr {
                    let body_pos = lp.body_pos;
                    self.clear_fwd_gpr();
                    self.vfp_flush_unlocked();
                    self.buf.jmp_to(body_pos);
                    return false;
                }
            }
        }
        self.flush_vfp_cache();
        self.writeback_promoted_gprs();
        if same_mode && has_label(self.labels, target) {
            let p = self.buf.jmp_rel32();
            self.local_patches.push(LocalPatch { disp_pos: p, target_label: target, cc: None });
            return false;
        }
        if !same_mode {
            self.buf.str_imm8_mem(RBX, offsets::CTX_THUMB as i32, target_thumb as u8);
        }
        let t_key = target | (target_thumb as u32);
        if self.known_targets.contains(t_key) {
            let disp = self.buf.jmp_rel32();
            self.relocs.push(Reloc { local_disp_pos: disp as u32, kind: RelocKind::DirectTailJump(t_key) });
        } else {
            self.buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 15 * 4) as i32, target);
            self.stub_jump(StubId::IndirectJump);
        }
        false
    }

    /// `RETURN_TO(val_r32)`: updates `ctx.thumb = val & 1`, `ctx.r[15] = val & (thumb ? !1 : !3)`, returns.
    pub(crate) fn emit_return_to_reg(&mut self, val_r32: u8) -> bool {
        if !self.options.verify_return_pc {
            self.flush_vfp_cache_using(if val_r32 == RAX { RCX } else { RAX });
            self.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
            self.buf.ret();
            return false;
        }
        let tmp = if val_r32 == RAX { RCX } else { RAX };
        self.flush_vfp_cache_using(tmp);
        let from_thumb = self.mode == Mode::Thumb;
        self.buf.mov_r32_r32(tmp, val_r32);
        if val_r32 == RAX {
            // test al, 1 (2 bytes)
            self.buf.emit_u8(0xA8);
            self.buf.emit_u8(0x01);
        } else {
            self.buf.test_r8_imm8(val_r32, 1);
        }
        if !from_thumb {
            let j_thumb = self.buf.jcc_rel8(cc::NZ);
            self.buf.alu_r32_imm32(AluOp::And, tmp, !3u32 as i32);
            self.buf.str_r32_mem(tmp, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
            self.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
            self.buf.ret();

            self.buf.patch_rel8(j_thumb, self.buf.pos());
            self.buf.str_imm8_mem(RBX, offsets::CTX_THUMB as i32, 1);
            self.buf.alu_r32_imm32(AluOp::And, tmp, !1u32 as i32);
            self.buf.str_r32_mem(tmp, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
            self.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
            self.buf.ret();
        } else {
            let j_arm = self.buf.jcc_rel8(cc::Z);
            self.buf.alu_r32_imm32(AluOp::And, tmp, !1u32 as i32);
            self.buf.str_r32_mem(tmp, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
            self.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
            self.buf.ret();

            self.buf.patch_rel8(j_arm, self.buf.pos());
            self.buf.str_imm8_mem(RBX, offsets::CTX_THUMB as i32, 0);
            self.buf.alu_r32_imm32(AluOp::And, tmp, !3u32 as i32);
            self.buf.str_r32_mem(tmp, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
            self.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
            self.buf.ret();
        }
        false
    }

    fn write_interworking_pc(&mut self, val_r32: u8) {
        let tmp1 = if val_r32 == RAX { RDX } else { RAX };
        let tmp2 = if val_r32 == RCX { R11 } else { RCX };
        self.buf.mov_r32_r32(tmp1, val_r32);
        self.buf.mov_r32_r32(tmp2, val_r32);
        self.buf.alu_r32_imm32(AluOp::And, tmp1, 1);
        self.buf.str_r8_mem(tmp1, RBX, offsets::CTX_THUMB as i32);
        self.buf.shift_r32_imm(ShiftOp::Shl, tmp1, 1);
        self.buf.alu_r32_imm32(AluOp::Or, tmp1, !3u32 as i32);
        self.buf.alu_r32_r32(AluOp::And, tmp2, tmp1);
        self.buf.str_r32_mem(tmp2, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
    }

    /// `JUMP_TO(val_r32)`: interworking jump through a register (`BX Rm`, `LDR PC, ...`).
    pub(crate) fn emit_jump_to_reg(&mut self, val_r32: u8) -> bool {
        self.flush_vfp_cache_using(if val_r32 == RAX { RCX } else { RAX });
        self.write_interworking_pc(val_r32);
        self.stub_jump(StubId::IndirectJump);
        false
    }

    #[allow(dead_code)]
    pub(crate) fn emit_svc(&mut self, next_pc: u32, imm: u32) -> bool {
        self.flush_vfp_cache();
        self.buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 15 * 4) as i32, next_pc);
        self.buf.str_imm32_mem(RBX, offsets::CTX_SVC as i32, imm);
        self.buf.str_imm32_mem(RBX, offsets::CTX_EXIT as i32, EXIT_SVC);
        self.emit_epilogue_jump();
        false
    }

    pub(crate) fn emit_interpret(&mut self, addr: u32, op: u32) -> bool {
        self.flush_vfp_cache();
        self.interpreted_addrs.push(addr);
        self.buf.mov_r32_imm32(R10, addr);
        self.buf.mov_r32_imm32(R11, op);
        self.stub_call(StubId::Interpret);
        self.emit_check_unwind();
        true
    }

    /// Updates N and Z in `r15d` from live `SF, ZF` (after `test res, res` or `alu`) and sets C
    /// from `carry_r32` bit 0 if `Some(reg)` (or preserves old C if `None`), preserving V in `r15d`.
    pub(crate) fn update_logical_flags(&mut self, carry_r32: Option<u8>) {
        if self.defer_flags {
            debug_assert!(carry_r32.is_none());
            self.deferred_kind = Some(FlagKind::Logical);
            return;
        }
        let effective_carry = if (self.current_live_flags & FLAG_C) != 0 { carry_r32 } else { None };
        if !self.need_logical_flags(effective_carry.is_some()) {
            return;
        }
        self.clear_fwd_gpr();
        // Choose N/Z capture registers from scratch pool that do not alias `effective_carry` or `R10`.
        let tmp_n = if effective_carry == Some(RAX) { R11 } else { RAX };
        let tmp_z = if effective_carry == Some(RCX) { RDX } else { RCX };

        if effective_carry.is_none() && self.current_live_flags == FLAG_Z {
            self.buf.setcc_r8(cc::Z, tmp_n);
            self.buf.movzx_r32_r8(tmp_n, tmp_n);
            self.buf.shift_r32_imm(ShiftOp::Shl, tmp_n, 30);
            self.buf.mov_r32_r32(R15, tmp_n);
            return;
        }
        if effective_carry.is_none() && self.current_live_flags == FLAG_N {
            self.buf.setcc_r8(cc::S, tmp_n);
            self.buf.movzx_r32_r8(tmp_n, tmp_n);
            self.buf.shift_r32_imm(ShiftOp::Shl, tmp_n, 31);
            self.buf.mov_r32_r32(R15, tmp_n);
            return;
        }

        self.buf.setcc_r8(cc::S, tmp_n);
        self.buf.setcc_r8(cc::Z, tmp_z);
        self.buf.movzx_r32_r8(tmp_n, tmp_n);
        self.buf.movzx_r32_r8(tmp_z, tmp_z);
        self.buf.lea_r32_sib(tmp_n, tmp_z, tmp_n, 2, 0); // (N << 1) | Z

        match effective_carry {
            None => {
                self.buf.shift_r32_imm(ShiftOp::Shl, tmp_n, 30);
                if (self.current_live_flags & (FLAG_C | FLAG_V)) == 0 {
                    self.buf.mov_r32_r32(R15, tmp_n);
                } else {
                    self.buf.alu_r32_imm32(AluOp::And, R15, 0x3000_0000);
                    self.buf.alu_r32_r32(AluOp::Or, R15, tmp_n);
                }
            }
            Some(c_reg) => {
                self.buf.mov_r32_r32(tmp_z, c_reg);
                self.buf.alu_r32_imm32(AluOp::And, tmp_z, 1);
                self.buf.lea_r32_sib(tmp_n, tmp_z, tmp_n, 2, 0); // (N << 2) | (Z << 1) | C
                self.buf.shift_r32_imm(ShiftOp::Shl, tmp_n, 29);
                if (self.current_live_flags & FLAG_V) == 0 {
                    self.buf.mov_r32_r32(R15, tmp_n);
                } else {
                    self.buf.alu_r32_imm32(AluOp::And, R15, 0x1000_0000);
                    self.buf.alu_r32_r32(AluOp::Or, R15, tmp_n);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // ARMv6K Instruction Lowering (Core & ALU)
    // -----------------------------------------------------------------------

    fn lower_arm(&mut self, a: u32, op: u32) -> bool {
        let condition = op >> 28;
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
            if self.mode == Mode::Arm && has_label(self.labels, target) {
                self.emit_cond_local_branch(condition, target);
                return true;
            }
        }
        let skip = self.emit_cond_skip(condition);
        self.vfp_ptr_live = false;
        self.fwd_gpr = None;
        let _ = self.arm_body(a, op);
        self.vfp_ptr_live = false;
        self.flush_vfp_cache();
        self.next_vfp_ptr_live = false;
        self.next_fwd_gpr = None;
        self.patch_cond_skip(skip);
        true
    }

    fn arm_unconditional(&mut self, a: u32, op: u32) -> bool {
        if op & 0xFE00_0000 == 0xFA00_0000 {
            let s24 = (((op & 0x00FF_FFFF) << 8) as i32 >> 8) as u32;
            let offset = (s24 << 2) | (((op >> 24) & 1) << 1);
            return self.emit_call(a.wrapping_add(4), a.wrapping_add(8).wrapping_add(offset) & !1, true);
        }
        if op & 0xFFF0_00F0 == 0xF570_0010 {
            self.buf.str_imm8_mem(RBX, offsets::CTX_EXCLUSIVE as i32, 0);
            return true;
        }
        if matches!((op >> 25) & 7, 0b010 | 0b011) {
            return true; // PLD / barriers
        }
        self.emit_interpret(a, op)
    }

    fn arm_body(&mut self, a: u32, op: u32) -> bool {
        match (op >> 25) & 7 {
            0b000 => self.arm_register_space(a, op),
            0b001 if (op >> 23) & 3 == 0b10 && (op & (1 << 20)) == 0 => {
                if (op & (1 << 21)) != 0 && ((op >> 16) & 0xF) == 0 {
                    true // NOP / yield / hints
                } else {
                    self.arm_status_register(a, op)
                }
            }
            0b001 => self.arm_data_processing(a, op),
            0b010 => self.arm_single_transfer(a, op),
            0b011 if (op & 0x10) != 0 => self.arm_media(a, op),
            0b011 => self.arm_single_transfer(a, op),
            0b100 => self.arm_block_transfer(a, op),
            0b101 => {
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
                let rd = (op >> 12) & 0xF;
                let data_cache = (op & 0x0FFF_0F10) == 0x0E07_0F10 && !matches!(op & 0xF, 5 | 7 | 13);
                if (op & 0x0FFF_0FFF) == 0x0E1D_0F70 && rd != 15 {
                    self.buf.ldr_r32_mem(RAX, RBX, offsets::CTX_TLS as i32);
                    self.store_gpr(rd, RAX);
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
                    self.load_gpr(RAX, op & 0xF, a.wrapping_add(8));
                    self.buf.test_r32_r32(RAX, RAX);
                    let j_zero = self.buf.jcc_rel8(cc::Z);
                    self.buf.bsr_r32(RCX, RAX);
                    self.buf.alu_r32_imm32(AluOp::Xor, RCX, 31);
                    let j_done = self.buf.jmp_rel8();
                    self.buf.patch_rel8(j_zero, self.buf.pos());
                    self.buf.mov_r32_imm32(RCX, 32);
                    self.buf.patch_rel8(j_done, self.buf.pos());
                    self.store_gpr(rd, RCX);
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
            self.buf.mov_r32_r32(RAX, R15);
            self.buf.alu_r32_imm32(AluOp::Or, RAX, 0x1F);
            self.buf.ldr_u8_mem(RCX, RBX, offsets::CTX_Q as i32);
            self.buf.alu_r32_imm32(AluOp::And, RCX, 1);
            self.buf.shift_r32_imm(ShiftOp::Shl, RCX, 27);
            self.buf.alu_r32_r32(AluOp::Or, RAX, RCX);
            self.buf.ldr_u8_mem(RCX, RBX, offsets::CTX_GE as i32);
            self.buf.alu_r32_imm32(AluOp::And, RCX, 0xF);
            self.buf.shift_r32_imm(ShiftOp::Shl, RCX, 16);
            self.buf.alu_r32_r32(AluOp::Or, RAX, RCX);
            self.store_gpr(rd, RAX);
            return true;
        }
        let mask = (op >> 16) & 0xF;
        if (mask & 0b0011) != 0 {
            return self.emit_interpret(a, op);
        }
        if (op & (1 << 25)) != 0 {
            let imm = (op & 0xFF).rotate_right(((op >> 8) & 0xF) * 2);
            self.buf.mov_r32_imm32(RAX, imm);
        } else {
            self.load_gpr(RAX, op & 0xF, a.wrapping_add(8));
        }
        if (mask & 0b1000) != 0 {
            self.buf.mov_r32_r32(R15, RAX);
            self.buf.alu_r32_imm32(AluOp::And, R15, 0xF000_0000u32 as i32);
            self.buf.mov_r32_r32(RCX, RAX);
            self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 27);
            self.buf.alu_r32_imm32(AluOp::And, RCX, 1);
            self.buf.str_r8_mem(RCX, RBX, offsets::CTX_Q as i32);
        }
        if (mask & 0b0100) != 0 {
            self.buf.mov_r32_r32(RCX, RAX);
            self.buf.shift_r32_imm(ShiftOp::Shr, RCX, 16);
            self.buf.alu_r32_imm32(AluOp::And, RCX, 0xF);
            self.buf.str_r8_mem(RCX, RBX, offsets::CTX_GE as i32);
        }
        true
    }

    /// Evaluates ARM register/shifted-register shifter operand into `(b_reg, Option<RDX>)`.
    /// `b_reg` is either a pinned GPR (for unshifted `Rm`) or `R11`.
    /// When `need_carry` is true, `None` means shifter carry == old `C`; `Some(RDX)` holds `0` or `1`.
    fn arm_shifter_reg(&mut self, a: u32, op: u32, need_carry: bool) -> (u8, Option<u8>) {
        let rm_idx = op & 0xF;
        let kind = (op >> 5) & 3;
        if (op & (1 << 4)) != 0 {
            // Shift by register `Rs` (`r15` reads as `a + 12`).
            let rs_idx = (op >> 8) & 0xF;
            let pc12 = a.wrapping_add(12);
            self.vfp_ptr_live = false;
            self.load_gpr(RAX, rm_idx, pc12);
            self.load_gpr(RCX, rs_idx, pc12);
            self.clear_fwd_gpr();
            let stub = match kind {
                0 => StubId::ShiftLslC,
                1 => StubId::ShiftLsrC,
                2 => StubId::ShiftAsrC,
                _ => StubId::ShiftRorC,
            };
            self.stub_call(stub);
            self.buf.mov_r32_r32(R11, RAX);
            return (R11, need_carry.then_some(RDX));
        }

        let pc8 = a.wrapping_add(8);
        let amount = ((op >> 7) & 0x1F) as u8;
        if kind == 0 && amount == 0 {
            let b_reg = self.read_gpr_not(rm_idx, pc8, R11, 1 << R10);
            return (b_reg, None);
        }

        self.load_gpr(R11, rm_idx, pc8);
        if need_carry || kind == 3 && amount == 0 {
            self.clear_fwd_gpr();
        }
        let extract_bit = |buf: &mut X64Buf, bit: u8| {
            buf.mov_r32_r32(RDX, R11);
            if bit > 0 {
                buf.shift_r32_imm(ShiftOp::Shr, RDX, bit);
            }
            if bit < 31 {
                buf.alu_r32_imm32(AluOp::And, RDX, 1);
            }
        };
        match (kind, amount) {
            (0, n) => {
                if need_carry {
                    extract_bit(&mut self.buf, 32 - n);
                }
                self.buf.shift_r32_imm(ShiftOp::Shl, R11, n);
                (R11, need_carry.then_some(RDX))
            }
            (1, 0) => {
                if need_carry {
                    extract_bit(&mut self.buf, 31);
                }
                self.buf.mov_r32_imm32(R11, 0);
                (R11, need_carry.then_some(RDX))
            }
            (1, n) => {
                if need_carry {
                    extract_bit(&mut self.buf, n - 1);
                }
                self.buf.shift_r32_imm(ShiftOp::Shr, R11, n);
                (R11, need_carry.then_some(RDX))
            }
            (2, 0) => {
                if need_carry {
                    extract_bit(&mut self.buf, 31);
                }
                self.buf.shift_r32_imm(ShiftOp::Sar, R11, 31);
                (R11, need_carry.then_some(RDX))
            }
            (2, n) => {
                if need_carry {
                    extract_bit(&mut self.buf, n - 1);
                }
                self.buf.shift_r32_imm(ShiftOp::Sar, R11, n);
                (R11, need_carry.then_some(RDX))
            }
            (_, 0) => {
                // RRX: `(old_c << 31) | (m >> 1)`, carry_out = `m & 1`
                if need_carry {
                    extract_bit(&mut self.buf, 0);
                }
                self.vfp_ptr_live = false;
                self.buf.shift_r32_imm(ShiftOp::Shr, R11, 1);
                self.buf.mov_r32_r32(RAX, R15);
                self.buf.alu_r32_imm32(AluOp::And, RAX, 0x2000_0000);
                self.buf.shift_r32_imm(ShiftOp::Shl, RAX, 2);
                self.buf.alu_r32_r32(AluOp::Or, R11, RAX);
                (R11, need_carry.then_some(RDX))
            }
            (_, n) => {
                if need_carry {
                    extract_bit(&mut self.buf, n - 1);
                }
                self.buf.shift_r32_imm(ShiftOp::Ror, R11, n);
                (R11, need_carry.then_some(RDX))
            }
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
        let is_imm = (op & (1 << 25)) != 0;
        let register_shift = !is_imm && (op & (1 << 4)) != 0;
        let logical = matches!(opcode, 0 | 1 | 8 | 9 | 12..=15);
        let need_shifter_carry =
            !self.defer_flags && set_flags && logical && (self.current_live_flags & FLAG_C) != 0;
        let pc_rn = if register_shift { a.wrapping_add(12) } else { a.wrapping_add(8) };

        let result_reg = if is_imm {
            let rotate = ((op >> 8) & 0xF) * 2;
            let imm = (op & 0xFF).rotate_right(rotate);
            let sc_reg = if need_shifter_carry && rotate != 0 {
                self.clear_fwd_gpr();
                self.buf.mov_r32_imm32(RDX, imm >> 31);
                Some(RDX)
            } else {
                None
            };
            let dst = if !compare && rd != 15 {
                self.gpr_reg(rd).unwrap_or(R10)
            } else {
                R10
            };

            match opcode {
                0 | 1 | 12 | 14 => {
                    let eff_imm = if opcode == 14 { !imm } else { imm };
                    let alu = match opcode {
                        0 | 14 => AluOp::And,
                        1 => AluOp::Xor,
                        _ => AluOp::Or,
                    };
                    if opcode != 14 && rd == rn && rd < 15 && self.gpr_reg(rd).is_none() {
                        self.buf.alu_mem32_imm32(
                            alu,
                            RBX,
                            (offsets::CTX_R0 as i32) + (rd as i32) * 4,
                            eff_imm as i32,
                        );
                        if set_flags {
                            self.update_logical_flags(sc_reg);
                        }
                        self.clear_fwd_gpr();
                        self.last_store = None;
                        return true;
                    }
                    self.load_gpr(dst, rn, pc_rn);
                    self.buf.alu_r32_imm32(alu, dst, eff_imm as i32);
                    if set_flags {
                        self.update_logical_flags(sc_reg);
                    }
                }
                2 | 4 => {
                    let is_sub = opcode == 2;
                    if rd == rn && rd < 15 && self.gpr_reg(rd).is_none() {
                        self.buf.alu_mem32_imm32(
                            if is_sub { AluOp::Sub } else { AluOp::Add },
                            RBX,
                            (offsets::CTX_R0 as i32) + (rd as i32) * 4,
                            imm as i32,
                        );
                        if set_flags {
                            if is_sub { self.set_nzcv_sub(); } else { self.set_nzcv_add(); }
                        }
                        self.clear_fwd_gpr();
                        self.last_store = None;
                        return true;
                    }
                    if (!set_flags || (!self.defer_flags && self.current_live_flags == 0)) && rd != rn {
                        if let Some(rn_p) = self.gpr_reg(rn) {
                            let disp = if is_sub { imm.wrapping_neg() as i32 } else { imm as i32 };
                            self.buf.lea_r32_mem(dst, rn_p, disp);
                        } else {
                            self.load_gpr(dst, rn, pc_rn);
                            self.buf.alu_r32_imm32(if is_sub { AluOp::Sub } else { AluOp::Add }, dst, imm as i32);
                        }
                    } else {
                        self.load_gpr(dst, rn, pc_rn);
                        self.buf.alu_r32_imm32(if is_sub { AluOp::Sub } else { AluOp::Add }, dst, imm as i32);
                        if set_flags {
                            if is_sub { self.set_nzcv_sub(); } else { self.set_nzcv_add(); }
                        }
                    }
                }
                3 | 7 => {
                    let rn_reg = self.read_gpr_not(rn, pc_rn, R10, 1 << R11);
                    self.clear_fwd_gpr();
                    self.buf.mov_r32_imm32(R11, imm);
                    if opcode == 7 {
                        self.buf.bt_r32_imm8(R15, 29);
                        self.buf.cmc();
                        self.buf.alu_r32_r32(AluOp::Sbb, R11, rn_reg);
                    } else {
                        self.buf.alu_r32_r32(AluOp::Sub, R11, rn_reg);
                    }
                    // `mov` preserves EFLAGS; save result out of R11 before `set_nzcv_sub` clobbers R11.
                    self.buf.mov_r32_r32(dst, R11);
                    if set_flags {
                        self.set_nzcv_sub();
                    }
                }
                5 | 6 => {
                    self.load_gpr(dst, rn, pc_rn);
                    self.buf.bt_r32_imm8(R15, 29);
                    if opcode == 6 {
                        self.buf.cmc();
                        self.buf.alu_r32_imm32(AluOp::Sbb, dst, imm as i32);
                        if set_flags {
                            self.set_nzcv_sub();
                        }
                    } else {
                        self.buf.alu_r32_imm32(AluOp::Adc, dst, imm as i32);
                        if set_flags {
                            self.set_nzcv_add();
                        }
                    }
                }
                8 => {
                    let rn_reg = self.read_gpr(rn, pc_rn, R10);
                    self.buf.test_r32_imm32(rn_reg, imm);
                    if set_flags {
                        self.update_logical_flags(sc_reg);
                    }
                }
                9 => {
                    self.load_gpr(R10, rn, pc_rn);
                    self.buf.alu_r32_imm32(AluOp::Xor, R10, imm as i32);
                    if set_flags {
                        self.update_logical_flags(sc_reg);
                    }
                }
                10 => {
                    if rn < 15
                        && self.gpr_reg(rn).is_none()
                        && !matches!(self.fwd_gpr, Some((g, _)) if g == rn)
                    {
                        self.buf.alu_mem32_imm32(
                            AluOp::Cmp,
                            RBX,
                            (offsets::CTX_R0 as i32) + (rn as i32) * 4,
                            imm as i32,
                        );
                        if set_flags {
                            self.set_nzcv_sub();
                        }
                        return true;
                    }
                    let rn_reg = self.read_gpr(rn, pc_rn, R10);
                    self.buf.alu_r32_imm32(AluOp::Cmp, rn_reg, imm as i32);
                    if set_flags {
                        self.set_nzcv_sub();
                    }
                }
                11 => {
                    self.load_gpr(R10, rn, pc_rn);
                    self.buf.alu_r32_imm32(AluOp::Add, R10, imm as i32);
                    if set_flags {
                        self.set_nzcv_add();
                    }
                }
                13 | 15 => {
                    let val = if opcode == 15 { !imm } else { imm };
                    let want_flags =
                        set_flags && (self.defer_flags || self.need_logical_flags(sc_reg.is_some()));
                    if !want_flags && rd != 15 && self.gpr_reg(rd).is_none() {
                        self.clear_fwd_gpr();
                        self.buf.str_imm32_mem(RBX, (offsets::CTX_R0 as i32) + (rd as i32) * 4, val);
                        return true;
                    }
                    self.buf.mov_r32_imm32(dst, val);
                    if want_flags {
                        self.buf.test_r32_r32(dst, dst);
                        self.update_logical_flags(sc_reg);
                    }
                }
                _ => unreachable!(),
            }
            dst
        } else {
            if !register_shift
                && ((op >> 5) & 3) == 0
                && ((op >> 7) & 0x1F) == 0
                && rd == rn
                && rd < 15
                && self.gpr_reg(rd).is_none()
                && matches!(opcode, 0 | 1 | 2 | 4 | 12)
            {
                if let Some(rm_p) = self.gpr_reg(op & 0xF) {
                    let alu = match opcode {
                        0 => AluOp::And,
                        1 => AluOp::Xor,
                        2 => AluOp::Sub,
                        4 => AluOp::Add,
                        _ => AluOp::Or,
                    };
                    self.buf.alu_mem32_r32(
                        alu,
                        RBX,
                        (offsets::CTX_R0 as i32) + (rd as i32) * 4,
                        rm_p,
                    );
                    if set_flags {
                        match opcode {
                            2 => self.set_nzcv_sub(),
                            4 => self.set_nzcv_add(),
                            _ => self.update_logical_flags(None),
                        }
                    }
                    self.clear_fwd_gpr();
                    self.last_store = None;
                    return true;
                }
            }
            let (b_reg, sc_reg) = self.arm_shifter_reg(a, op, need_shifter_carry);
            let dst = if !compare && rd != 15 {
                match self.gpr_reg(rd) {
                    Some(p)
                        if p != b_reg
                            || rd == rn
                            || matches!(opcode, 3 | 7 | 13 | 14 | 15) =>
                    {
                        p
                    }
                    _ => R10,
                }
            } else {
                R10
            };

            match opcode {
                0 => {
                    self.load_gpr(dst, rn, pc_rn);
                    self.buf.alu_r32_r32(AluOp::And, dst, b_reg);
                    if set_flags {
                        self.update_logical_flags(sc_reg);
                    }
                }
                1 | 9 => {
                    self.load_gpr(dst, rn, pc_rn);
                    self.buf.alu_r32_r32(AluOp::Xor, dst, b_reg);
                    if set_flags {
                        self.update_logical_flags(sc_reg);
                    }
                }
                2 | 10 => {
                    if compare {
                        let rn_reg = self.read_gpr(rn, pc_rn, R10);
                        self.buf.alu_r32_r32(AluOp::Cmp, rn_reg, b_reg);
                    } else {
                        self.load_gpr(dst, rn, pc_rn);
                        self.buf.alu_r32_r32(AluOp::Sub, dst, b_reg);
                    }
                    if set_flags {
                        self.set_nzcv_sub();
                    }
                }
                3 => {
                    let rn_reg = self.read_gpr_not(rn, pc_rn, R10, 1 << R11);
                    self.clear_fwd_gpr();
                    if b_reg != R11 {
                        self.buf.mov_r32_r32(R11, b_reg);
                    }
                    self.buf.alu_r32_r32(AluOp::Sub, R11, rn_reg);
                    self.buf.mov_r32_r32(dst, R11);
                    if set_flags {
                        self.set_nzcv_sub();
                    }
                }
                4 | 11 => {
                    if compare {
                        self.load_gpr(R10, rn, pc_rn);
                        self.buf.alu_r32_r32(AluOp::Add, R10, b_reg);
                    } else {
                        self.load_gpr(dst, rn, pc_rn);
                        self.buf.alu_r32_r32(AluOp::Add, dst, b_reg);
                    }
                    if set_flags {
                        self.set_nzcv_add();
                    }
                }
                5 => {
                    self.load_gpr(dst, rn, pc_rn);
                    self.buf.bt_r32_imm8(R15, 29);
                    self.buf.alu_r32_r32(AluOp::Adc, dst, b_reg);
                    if set_flags {
                        self.set_nzcv_add();
                    }
                }
                6 => {
                    self.load_gpr(dst, rn, pc_rn);
                    self.buf.bt_r32_imm8(R15, 29);
                    self.buf.cmc();
                    self.buf.alu_r32_r32(AluOp::Sbb, dst, b_reg);
                    if set_flags {
                        self.set_nzcv_sub();
                    }
                }
                7 => {
                    let rn_reg = self.read_gpr_not(rn, pc_rn, R10, 1 << R11);
                    self.clear_fwd_gpr();
                    if b_reg != R11 {
                        self.buf.mov_r32_r32(R11, b_reg);
                    }
                    self.buf.bt_r32_imm8(R15, 29);
                    self.buf.cmc();
                    self.buf.alu_r32_r32(AluOp::Sbb, R11, rn_reg);
                    self.buf.mov_r32_r32(dst, R11);
                    if set_flags {
                        self.set_nzcv_sub();
                    }
                }
                8 => {
                    let rn_reg = self.read_gpr(rn, pc_rn, R10);
                    self.buf.test_r32_r32(rn_reg, b_reg);
                    if set_flags {
                        self.update_logical_flags(sc_reg);
                    }
                }
                12 => {
                    self.load_gpr(dst, rn, pc_rn);
                    self.buf.alu_r32_r32(AluOp::Or, dst, b_reg);
                    if set_flags {
                        self.update_logical_flags(sc_reg);
                    }
                }
                13 => {
                    if !compare && rd != 15 && self.gpr_reg(rd).is_none() {
                        let want_flags = set_flags
                            && (self.defer_flags || self.need_logical_flags(sc_reg.is_some()));
                        self.store_gpr(rd, b_reg);
                        if want_flags {
                            self.buf.test_r32_r32(b_reg, b_reg);
                            self.update_logical_flags(sc_reg);
                        } else if !set_flags {
                            self.allow_fwd_from_last_store();
                        }
                        return true;
                    }
                    if dst != b_reg {
                        self.buf.mov_r32_r32(dst, b_reg);
                    }
                    if set_flags && (self.defer_flags || self.need_logical_flags(sc_reg.is_some())) {
                        self.buf.test_r32_r32(dst, dst);
                        self.update_logical_flags(sc_reg);
                    }
                }
                14 => {
                    self.clear_fwd_gpr();
                    if b_reg != R11 {
                        self.buf.mov_r32_r32(R11, b_reg);
                    }
                    self.buf.not_r32(R11);
                    self.load_gpr(dst, rn, pc_rn);
                    self.buf.alu_r32_r32(AluOp::And, dst, R11);
                    if set_flags {
                        self.update_logical_flags(sc_reg);
                    }
                }
                _ => {
                    if dst != b_reg {
                        self.buf.mov_r32_r32(dst, b_reg);
                    }
                    self.buf.not_r32(dst);
                    if set_flags && (self.defer_flags || self.need_logical_flags(sc_reg.is_some())) {
                        self.buf.test_r32_r32(dst, dst);
                        self.update_logical_flags(sc_reg);
                    }
                }
            }
            dst
        };

        if compare {
            true
        } else if rd != 15 {
            self.store_gpr(rd, result_reg);
            if !self.defer_flags {
                self.allow_fwd_from_last_store();
            }
            true
        } else if opcode == 13 && (op & 0x0200_0FFF) == 14 {
            // `mov pc, lr` returns without mode switch.
            self.vfp_ptr_live = false;
            self.flush_vfp_cache();
            if self.options.verify_return_pc {
                self.buf.alu_r32_imm32(AluOp::And, result_reg, !3u32 as i32);
                self.buf.str_r32_mem(result_reg, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
            }
            self.buf.alu_r64_imm32(AluOp::Add, RSP, 8);
            self.buf.ret();
            false
        } else {
            self.vfp_ptr_live = false;
            self.flush_vfp_cache();
            self.buf.alu_r32_imm32(AluOp::And, result_reg, !3u32 as i32);
            self.buf.str_r32_mem(result_reg, RBX, (offsets::CTX_R0 + 15 * 4) as i32);
            self.stub_jump(StubId::IndirectJump);
            false
        }
    }

    fn arm_multiply(&mut self, a: u32, op: u32) -> bool {
        let rd = (op >> 16) & 0xF;
        if rd == 15 {
            return self.emit_interpret(a, op);
        }
        let pc8 = a.wrapping_add(8);
        self.load_gpr(R10, op & 0xF, pc8);
        self.load_gpr(RCX, (op >> 8) & 0xF, pc8);
        self.clear_fwd_gpr();
        self.buf.imul_r32_r32(R10, RCX);
        if (op & (1 << 21)) != 0 {
            self.load_gpr(RCX, (op >> 12) & 0xF, pc8);
            self.buf.alu_r32_r32(AluOp::Add, R10, RCX);
        }
        if (op & (1 << 20)) != 0 && self.need_logical_flags(false) {
            self.buf.test_r32_r32(R10, R10);
            self.update_logical_flags(None);
        }
        self.store_gpr(rd, R10);
        self.allow_fwd_from_last_store();
        true
    }

    fn arm_multiply_long(&mut self, a: u32, op: u32) -> bool {
        let hi = (op >> 16) & 0xF;
        let lo = (op >> 12) & 0xF;
        if hi == 15 || lo == 15 {
            return self.emit_interpret(a, op);
        }
        let pc8 = a.wrapping_add(8);
        self.load_gpr(RAX, op & 0xF, pc8);
        self.load_gpr(RCX, (op >> 8) & 0xF, pc8);
        let kind = (op >> 21) & 7;
        let signed = kind >= 0b110;
        if signed {
            self.buf.movsxd_r64_r32(RAX, RAX);
            self.buf.movsxd_r64_r32(RCX, RCX);
        }
        self.buf.imul_r64_r64(RAX, RCX);
        match kind {
            0b010 => {
                // UMAAL
                self.load_gpr(RCX, lo, pc8);
                self.buf.alu_r64_r64(AluOp::Add, RAX, RCX);
                self.load_gpr(RCX, hi, pc8);
                self.buf.alu_r64_r64(AluOp::Add, RAX, RCX);
            }
            0b101 | 0b111 => {
                // UMLAL / SMLAL
                self.load_gpr(RCX, lo, pc8);
                self.load_gpr(RDX, hi, pc8);
                self.buf.shift_r64_imm(ShiftOp::Shl, RDX, 32);
                self.buf.alu_r64_r64(AluOp::Or, RCX, RDX);
                self.buf.alu_r64_r64(AluOp::Add, RAX, RCX);
            }
            _ => {}
        }
        self.store_gpr(lo, RAX);
        self.buf.mov_r64_r64(R10, RAX);
        self.buf.shift_r64_imm(ShiftOp::Shr, RAX, 32);
        self.store_gpr(hi, RAX);
        if kind != 0b010 && (op & (1 << 20)) != 0 && self.need_logical_flags(false) {
            self.buf.test_r64_r64(R10, R10);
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
        let extract_half = |buf: &mut X64Buf, reg: u8, top: bool| {
            if top {
                buf.shift_r32_imm(ShiftOp::Sar, reg, 16);
            } else {
                buf.movsx_r32_r16(reg, reg);
            }
        };

        let pc8 = a.wrapping_add(8);
        self.load_gpr(RAX, op & 0xF, pc8);
        self.load_gpr(RCX, (op >> 8) & 0xF, pc8);

        match kind {
            0b00 => {
                // SMLAxy
                extract_half(&mut self.buf, RAX, x);
                self.buf.movsxd_r64_r32(RAX, RAX);
                extract_half(&mut self.buf, RCX, y);
                self.buf.movsxd_r64_r32(RCX, RCX);
                self.buf.imul_r64_r64(RAX, RCX);
                self.load_gpr(RCX, rn, pc8);
                self.buf.movsxd_r64_r32(RCX, RCX);
                self.buf.alu_r64_r64(AluOp::Add, RAX, RCX);
                self.emit_accumulate_q(R10, RAX);
                self.store_gpr(rd, R10);
            }
            0b01 => {
                // SMLAWy (x=0) / SMULWy (x=1)
                self.buf.movsxd_r64_r32(RAX, RAX);
                extract_half(&mut self.buf, RCX, y);
                self.buf.movsxd_r64_r32(RCX, RCX);
                self.buf.imul_r64_r64(RAX, RCX);
                self.buf.shift_r64_imm(ShiftOp::Sar, RAX, 16);
                if x {
                    self.store_gpr(rd, RAX);
                } else {
                    self.load_gpr(RCX, rn, pc8);
                    self.buf.movsxd_r64_r32(RCX, RCX);
                    self.buf.alu_r64_r64(AluOp::Add, RAX, RCX);
                    self.emit_accumulate_q(R10, RAX);
                    self.store_gpr(rd, R10);
                }
            }
            0b10 => {
                // SMLALxy
                extract_half(&mut self.buf, RAX, x);
                self.buf.movsxd_r64_r32(RAX, RAX);
                extract_half(&mut self.buf, RCX, y);
                self.buf.movsxd_r64_r32(RCX, RCX);
                self.buf.imul_r64_r64(RAX, RCX);
                self.load_gpr(RCX, rn, pc8);
                self.load_gpr(RDX, rd, pc8);
                self.buf.shift_r64_imm(ShiftOp::Shl, RDX, 32);
                self.buf.alu_r64_r64(AluOp::Or, RCX, RDX);
                self.buf.alu_r64_r64(AluOp::Add, RAX, RCX);
                self.store_gpr(rn, RAX);
                self.buf.shift_r64_imm(ShiftOp::Shr, RAX, 32);
                self.store_gpr(rd, RAX);
            }
            _ => {
                // SMULxy
                extract_half(&mut self.buf, RAX, x);
                extract_half(&mut self.buf, RCX, y);
                self.buf.imul_r32_r32(RAX, RCX);
                self.store_gpr(rd, RAX);
            }
        }
        true
    }

    fn arm_saturating(&mut self, a: u32, op: u32) -> bool {
        let rd = (op >> 12) & 0xF;
        if rd == 15 {
            return self.emit_interpret(a, op);
        }
        let kind = (op >> 21) & 3;
        let pc8 = a.wrapping_add(8);
        self.load_gpr(R11, op & 0xF, pc8);
        self.buf.movsxd_r64_r32(R11, R11);
        self.load_gpr(RAX, (op >> 16) & 0xF, pc8);
        self.buf.movsxd_r64_r32(RAX, RAX);
        if kind >= 2 {
            // QDADD / QDSUB: first saturate `2 * Rn`
            self.buf.shift_r64_imm(ShiftOp::Shl, RAX, 1);
            self.emit_saturate(RAX, RAX, 32, false);
            self.buf.movsxd_r64_r32(RAX, RAX);
        }
        if (kind & 1) == 0 {
            self.buf.alu_r64_r64(AluOp::Add, R11, RAX);
        } else {
            self.buf.alu_r64_r64(AluOp::Sub, R11, RAX);
        }
        self.emit_saturate(R10, R11, 32, false);
        self.store_gpr(rd, R10);
        true
    }

    fn arm_branch_exchange(&mut self, a: u32, op: u32) -> bool {
        let rm = op & 0xF;
        let pc8 = a.wrapping_add(8);
        if ((op >> 4) & 0xF) == 0b0011 {
            // BLX Rm
            let pc4 = a.wrapping_add(4);
            self.flush_vfp_cache();
            self.load_gpr(R10, rm, pc8);
            self.buf.str_imm32_mem(RBX, (offsets::CTX_R0 + 14 * 4) as i32, pc4);
            self.write_interworking_pc(R10);
            self.emit_depth_check(None);
            self.stub_call(StubId::IndirectCall);
            self.emit_post_call_guard(pc4, false, true, false);
            if !self.options.verify_return_pc {
                self.buf.str_imm8_mem(RBX, offsets::CTX_THUMB as i32, 0);
            }
            return true;
        }
        if rm == 14 {
            self.load_gpr(RAX, 14, pc8);
            self.emit_return_to_reg(RAX)
        } else {
            self.load_gpr(RAX, rm, pc8);
            self.emit_jump_to_reg(RAX)
        }
    }
}
