//! Shared AArch64 runtime stubs, override wrapper, call veneer, branch patcher,
//! and lazy unpatched function descriptor used by [`crate::backend::ir_a64`] and
//! [`crate::runtime`].

use crate::arch::arm32::abi::EXIT_UNWIND;
use crate::arch::arm32::discover::{build_origins, Segment};
use crate::arch::GuestArch;
use crate::backend::a64::{self, cond, CodeBuf, Shift, SP, ZR};
use crate::backend::abi::ContextOffsets;
use crate::runtime::{CompileOptions, MemoryMode};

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


pub(crate) struct RawEntry {
    pub key: u32,
    pub byte_off: u32,
    pub owner: u32,
    pub prio: u8,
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
    PpcHelper,
    ShiftLslC,
    ShiftLsrC,
    ShiftAsrC,
    ShiftRorC,
    FaultBackpatch,
    PsqLoadQuant,
    PsqStoreQuant,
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
    pub(crate) ppc_helper: usize,
    pub(crate) shift_lsl_c: usize,
    pub(crate) shift_lsr_c: usize,
    pub(crate) shift_asr_c: usize,
    pub(crate) shift_ror_c: usize,
    pub(crate) fault_backpatch: usize,
    pub(crate) psq_load_quant: usize,
    pub(crate) psq_store_quant: usize,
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
            StubId::PpcHelper => self.ppc_helper,
            StubId::ShiftLslC => self.shift_lsl_c,
            StubId::ShiftLsrC => self.shift_lsr_c,
            StubId::ShiftAsrC => self.shift_asr_c,
            StubId::ShiftRorC => self.shift_ror_c,
            StubId::FaultBackpatch => self.fault_backpatch,
            StubId::PsqLoadQuant => self.psq_load_quant,
            StubId::PsqStoreQuant => self.psq_store_quant,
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
pub(crate) fn emit_stub_header_for(options: CompileOptions, abi: ContextOffsets) -> A64StubHeader {
    let mut buf = CodeBuf::with_capacity(1024);
    let stubs = emit_runtime_stubs_for(&mut buf, abi, options.memory_mode);
    A64StubHeader {
        enter_offset: (stubs.enter * 4) as u32,
        bytes: buf.into_bytes(),
        stubs,
    }
}

#[allow(dead_code)]
pub(crate) fn emit_stub_header() -> A64StubHeader {
    emit_stub_header_for(CompileOptions::default(), ContextOffsets::ARM32)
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

#[allow(dead_code)]
pub(crate) fn emit_runtime_stubs(buf: &mut CodeBuf) -> RuntimeStubs {
    emit_runtime_stubs_for(buf, ContextOffsets::ARM32, MemoryMode::PageTable)
}

pub(crate) fn emit_runtime_stubs_for(
    buf: &mut CodeBuf,
    abi: ContextOffsets,
    memory_mode: MemoryMode,
) -> RuntimeStubs {
    // 1. sync_out (uses ONLY x16, x17 so x25, x26, x27 are preserved!)
    let sync_out = buf.pos();
    if abi.guest_arch == GuestArch::Ppc32 {
        for i in 0..7u8 {
            buf.emit(a64::stp32_off(i * 2, i * 2 + 1, 19, abi.ctx_r0 as i16 + (i as i16) * 8));
        }
        buf.emit(a64::stp32_off(14, 15, 19, abi.ctx_r0 as i16 + 33 * 4)); // LR=132, CTR=136
    } else if abi.sync_arm32_pins {
        for i in 0..8u8 {
            buf.emit(a64::stp32_off(i * 2, i * 2 + 1, 19, (i as i16) * 8));
        }
    }
    buf.emit(a64::mrs_nzcv(23));
    buf.emit(a64::ubfx32(16, 23, 31, 1));
    buf.emit(a64::strb_uoff(16, 19, abi.ctx_n));
    buf.emit(a64::ubfx32(16, 23, 30, 1));
    buf.emit(a64::strb_uoff(16, 19, abi.ctx_z));
    buf.emit(a64::ubfx32(16, 23, 29, 1));
    buf.emit(a64::strb_uoff(16, 19, abi.ctx_c));
    buf.emit(a64::ubfx32(16, 23, 28, 1));
    buf.emit(a64::strb_uoff(16, 19, abi.ctx_v));
    buf.emit(a64::str32_uoff(22, 19, abi.ctx_budget));
    buf.emit(a64::str32_uoff(28, 19, abi.ctx_exit));
    buf.emit(a64::str32_uoff(24, 19, abi.ctx_depth));
    if abi.sync_arm32_pins {
        buf.emit(a64::ldr64_uoff(17, 19, abi.ctx_vfp));
        for i in 0..16u8 {
            buf.emit(a64::stp_s_off(i * 2, i * 2 + 1, 17, (i as i16) * 8));
        }
    }
    // Restore caller host FPCR before calling any Rust helper or returning from `enter`.
    buf.emit(a64::ldr64_uoff(16, 19, abi.host_fpcr));
    buf.emit(a64::msr_fpcr(16));
    buf.emit(a64::ret());

    // 2. sync_in (uses ONLY x16, x17 so x25, x26, x27 are preserved, and sets hardware NZCV = w23!)
    let sync_in = buf.pos();
    if abi.guest_arch == GuestArch::Ppc32 {
        for i in 0..7u8 {
            buf.emit(a64::ldp32_off(i * 2, i * 2 + 1, 19, abi.ctx_r0 as i16 + (i as i16) * 8));
        }
        buf.emit(a64::ldp32_off(14, 15, 19, abi.ctx_r0 as i16 + 33 * 4)); // LR=132, CTR=136
    } else if abi.sync_arm32_pins {
        for i in 0..8u8 {
            buf.emit(a64::ldp32_off(i * 2, i * 2 + 1, 19, (i as i16) * 8));
        }
    }
    buf.emit(a64::ldrb_uoff(23, 19, abi.ctx_n));
    buf.emit(a64::lsl32_imm(23, 23, 31));
    buf.emit(a64::ldrb_uoff(16, 19, abi.ctx_z));
    buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 30));
    buf.emit(a64::ldrb_uoff(16, 19, abi.ctx_c));
    buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 29));
    buf.emit(a64::ldrb_uoff(16, 19, abi.ctx_v));
    buf.emit(a64::orr32_reg(23, 23, 16, Shift::Lsl, 28));
    buf.emit(a64::ldrsw_uoff(22, 19, abi.ctx_budget));
    buf.emit(a64::ldr32_uoff(28, 19, abi.ctx_exit));
    buf.emit(a64::ldr32_uoff(24, 19, abi.ctx_depth));
    buf.emit(a64::ldr64_uoff(20, 19, abi.ctx_read_pages));
    buf.emit(a64::ldr64_uoff(21, 19, abi.ctx_write_pages));
    if abi.sync_arm32_pins {
        buf.emit(a64::ldr64_uoff(17, 19, abi.ctx_vfp));
        for i in 0..16u8 {
            buf.emit(a64::ldp_s_off(i * 2, i * 2 + 1, 17, (i as i16) * 8));
        }
    }
    // Sync hardware FPCR[25:22] (DN, FZ, RMode) from `*ctx.fpscr` using only x16/x17.
    buf.emit(a64::mrs_fpcr(17));
    buf.mov_imm32(16, 0x03C0_0000);
    buf.emit(a64::bic64_reg(17, 17, 16, Shift::Lsl, 0));
    buf.emit(a64::ldr64_uoff(16, 19, abi.ctx_fpscr));
    buf.emit(a64::ldr32_uoff(16, 16, 0));
    if abi.ppc_fpscr_mode {
        // Map PPC FPSCR.NI (bit 2) -> AArch64 FPCR.FZ (bit 24).
        buf.emit(a64::tbz(16, 2, 2));
        buf.emit(a64::orr64_bit(17, 17, 24));
        // Translate PPC FPSCR.RN[1:0] (00=RN, 01=RZ, 10=+Inf, 11=-Inf)
        // to AArch64 FPCR[23:22] (00=RN, 01=+Inf, 10=-Inf, 11=RZ).
        buf.emit(a64::and32_imm(16, 16, 3).unwrap());
        let j_rn = buf.emit(a64::nop());
        buf.emit(a64::cmp32_imm(16, 1));
        let j_not_rz = buf.emit(a64::nop());
        buf.mov_imm32(16, 3);
        let j_apply1 = buf.emit(a64::nop());
        let p_chk2 = buf.pos();
        buf.patch(j_not_rz, a64::b_cond(cond::NE, p_chk2 as i32 - j_not_rz as i32));
        buf.emit(a64::cmp32_imm(16, 2));
        let j_not_pinf = buf.emit(a64::nop());
        buf.mov_imm32(16, 1);
        let j_apply2 = buf.emit(a64::nop());
        let p_ninf = buf.pos();
        buf.patch(j_not_pinf, a64::b_cond(cond::NE, p_ninf as i32 - j_not_pinf as i32));
        buf.mov_imm32(16, 2);
        let p_apply = buf.pos();
        buf.patch(j_apply1, a64::b_rel(p_apply as i32 - j_apply1 as i32));
        buf.patch(j_apply2, a64::b_rel(p_apply as i32 - j_apply2 as i32));
        buf.emit(a64::orr64_reg(17, 17, 16, Shift::Lsl, 22));
        let p_rn = buf.pos();
        buf.patch(j_rn, a64::cbz32(16, p_rn as i32 - j_rn as i32));
    } else {
        buf.emit(a64::and32_imm(16, 16, 0x03C0_0000).unwrap());
        buf.emit(a64::orr64_reg(17, 17, 16, Shift::Lsl, 0));
    }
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
    if abi.enter_rsp != 0 {
        buf.emit(a64::str64_uoff(29, 19, abi.enter_rsp));
    }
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
    // L1: Preserve outer `[x19, #HOST_FPCR]` and `[x19, #ENTER_RSP]` across nested `enter` calls.
    buf.emit(a64::ldr64_uoff(16, 19, abi.host_fpcr));
    buf.emit(a64::str64_uoff(16, SP, 160));
    if abi.enter_rsp != 0 {
        buf.emit(a64::ldr64_uoff(16, 19, abi.enter_rsp));
        buf.emit(a64::str64_uoff(16, SP, 168));
    }
    buf.emit(a64::mrs_fpcr(16));
    buf.emit(a64::str64_uoff(16, 19, abi.host_fpcr));
    bl_to(buf, sync_in);
    bl_to(buf, invoke_x27);
    bl_to(buf, sync_out);
    if abi.enter_rsp != 0 {
        buf.emit(a64::ldr64_uoff(16, SP, 168));
        buf.emit(a64::str64_uoff(16, 19, abi.enter_rsp));
    }
    buf.emit(a64::ldr64_uoff(16, SP, 160));
    buf.emit(a64::str64_uoff(16, 19, abi.host_fpcr));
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
    let ppc_pt = abi.guest_arch == GuestArch::Ppc32 && memory_mode == MemoryMode::PageTable;
    let emit_slow_read = |buf: &mut CodeBuf, fn_off: u16, width: Option<u8>| -> usize {
        let start = buf.pos();
        if ppc_pt {
            if let Some(w) = width {
                // Inline PageTable fast-hit for ColdPageGroup reads straddling a 4 KiB boundary.
                // Preserve pinned PPC32 guest GPRs `x0..x3` across scratch use on every exit path.
                buf.emit(a64::mrs_nzcv(23));
                buf.emit(a64::stp64_pre(0, 1, SP, -32));
                buf.emit(a64::stp64_off(2, 3, SP, 16));
                let j_slow_tbl = buf.emit(a64::nop());
                buf.emit(a64::and32_imm(0, 16, 0xFFF).unwrap());
                let j_slow_cross = if w > 1 {
                    buf.emit(a64::cmp32_imm(0, 0x1000 - (w as u16)));
                    Some(buf.emit(a64::nop()))
                } else {
                    None
                };
                buf.emit(a64::lsr32_imm(1, 16, 12));
                buf.emit(a64::add64_reg(1, 20, 1, Shift::Lsl, 3));
                buf.emit(a64::ldr64_uoff(2, 1, 0));
                let j_slow_page = buf.emit(a64::nop());
                buf.emit(a64::add64_reg(2, 2, 0, Shift::Lsl, 0));
                match w {
                    1 => buf.emit(a64::ldrb_uoff(26, 2, 0)),
                    2 => {
                        buf.emit(a64::ldrh_uoff(26, 2, 0));
                        buf.emit(a64::rev16_32(26, 26))
                    }
                    4 => {
                        buf.emit(a64::ldr32_uoff(26, 2, 0));
                        buf.emit(a64::rev32(26, 26))
                    }
                    _ => unreachable!(),
                };
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
                buf.emit(a64::ret());
                let slow_pos = buf.pos();
                buf.patch(j_slow_tbl, a64::cbz64(20, slow_pos as i32 - j_slow_tbl as i32));
                if let Some(j) = j_slow_cross {
                    buf.patch(j, a64::b_cond(cond::HI, slow_pos as i32 - j as i32));
                }
                buf.patch(j_slow_page, a64::cbz64(2, slow_pos as i32 - j_slow_page as i32));
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
            }
        }
        if memory_mode == MemoryMode::FaultFastmem {
            if let Some(w) = width {
                // Inline RAM-range fast hit so backpatched mixed RAM+MMIO sites
                // serve normal RAM directly without a host FFI round-trip.
                // Preserves `x0..x3`, `x27`, and `NZCV` (uses `w23` as NZCV scratch).
                buf.emit(a64::mrs_nzcv(23));
                buf.emit(a64::stp64_pre(0, 1, SP, -32));
                buf.emit(a64::stp64_off(2, 3, SP, 16));
                let j_null = buf.emit(a64::nop());
                let mut hit_jumps = Vec::with_capacity(4);
                let mut end_jumps = Vec::with_capacity(4);
                for slot in 0..4usize {
                    let off = abi.fastmem_ram_ranges + (slot as u16) * 8;
                    buf.emit(a64::ldr32_uoff(0, 19, off));
                    buf.emit(a64::ldr32_uoff(1, 19, off + 4));
                    end_jumps.push(buf.emit(a64::nop()));
                    let j_skip = if w > 1 {
                        buf.emit(a64::cmp32_imm(1, (w - 1) as u16));
                        let j = buf.emit(a64::nop());
                        buf.emit(a64::sub32_imm(1, 1, (w - 1) as u16, false));
                        Some(j)
                    } else {
                        None
                    };
                    buf.emit(a64::sub32_reg(2, 16, 0, Shift::Lsl, 0));
                    buf.emit(a64::cmp32_reg(2, 1));
                    hit_jumps.push(buf.emit(a64::nop()));
                    if let Some(j) = j_skip {
                        let next = buf.pos();
                        buf.patch(j, a64::b_cond(cond::LS, next as i32 - j as i32));
                    }
                }
                let j_miss = buf.emit(a64::nop());
                let hit_pos = buf.pos();
                for j in hit_jumps {
                    buf.patch(j, a64::b_cond(cond::LO, hit_pos as i32 - j as i32));
                }
                buf.emit(a64::mov32(2, 16));
                buf.emit(a64::add64_reg(2, 20, 2, Shift::Lsl, 0));
                match (w, abi.guest_arch == GuestArch::Ppc32) {
                    (1, _) => buf.emit(a64::ldrb_uoff(26, 2, 0)),
                    (2, true) => {
                        buf.emit(a64::ldrh_uoff(26, 2, 0));
                        buf.emit(a64::rev16_32(26, 26))
                    }
                    (2, false) => buf.emit(a64::ldrh_uoff(26, 2, 0)),
                    (4, true) => {
                        buf.emit(a64::ldr32_uoff(26, 2, 0));
                        buf.emit(a64::rev32(26, 26))
                    }
                    (4, false) => buf.emit(a64::ldr32_uoff(26, 2, 0)),
                    _ => unreachable!(),
                };
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
                buf.emit(a64::ret());
                let slow_pos = buf.pos();
                buf.patch(j_null, a64::cbz64(20, slow_pos as i32 - j_null as i32));
                for j in end_jumps {
                    buf.patch(j, a64::cbz32(1, slow_pos as i32 - j as i32));
                }
                buf.patch(j_miss, a64::b_rel(slow_pos as i32 - j_miss as i32));
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
            }
        }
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
    let slow_read8 = emit_slow_read(buf, abi.fn_slow_read8, Some(1));
    let slow_read16 = emit_slow_read(buf, abi.fn_slow_read16, Some(2));
    let slow_read32 = emit_slow_read(buf, abi.fn_slow_read32, Some(4));

    // 5. Slow memory write stubs (input: w16 = addr, w26 = val; preserves x27 & NZCV)
    let emit_slow_write = |buf: &mut CodeBuf, fn_off: u16, gp_width: Option<u8>| -> usize {
        let start = buf.pos();
        if abi.guest_arch == GuestArch::Ppc32 {
            if let Some(width) = gp_width {
                // Fast path for GC/Wii GX write-gather pipe (0xCC00_8000 page).
                // Preserves pinned PPC32 guest GPRs `x0..x3`, x19..x29 (except x23 NZCV scratch),
                // x30, d8..d15, and NZCV across every exit path.
                buf.emit(a64::mrs_nzcv(23));
                buf.emit(a64::stp64_pre(0, 1, SP, -32));
                buf.emit(a64::stp64_off(2, 3, SP, 16));
                buf.emit(a64::and32_imm(0, 16, 0xFFFF_F000).unwrap());
                buf.mov_imm32(1, 0xCC00_8000);
                buf.emit(a64::cmp32_reg(0, 1));
                let j_slow_page = buf.emit(a64::nop());
                buf.emit(a64::ldr64_uoff(0, 19, abi.ctx_gather_pipe_ptr));
                let j_slow_ptr = buf.emit(a64::nop());
                buf.emit(a64::ldr64_uoff(1, 19, abi.ctx_gather_pipe_base));
                let j_slow_base = buf.emit(a64::nop());
                buf.emit(a64::ldr64_uoff(2, 1, 0));
                let j_slow_base_val = buf.emit(a64::nop());
                buf.emit(a64::ldr64_uoff(17, 0, 0));
                let j_slow_cur_val = buf.emit(a64::nop());

                match width {
                    1 => {
                        buf.emit(a64::strb_uoff(26, 17, 0));
                    }
                    2 => {
                        buf.emit(a64::rev16_32(3, 26));
                        buf.emit(a64::strh_uoff(3, 17, 0));
                    }
                    4 => {
                        buf.emit(a64::rev32(3, 26));
                        buf.emit(a64::str32_uoff(3, 17, 0));
                    }
                    _ => unreachable!(),
                }
                buf.emit(a64::add64_imm(17, 17, width as u16, false));
                buf.emit(a64::str64_uoff(17, 0, 0));
                buf.emit(a64::sub64_reg(17, 17, 2, Shift::Lsl, 0));
                buf.emit(a64::subs64_imm(ZR, 17, 32, false));
                let j_done = buf.emit(a64::nop());

                // Cold flush path (cursor - base >= 32): restore `x0..x3` and NZCV before `sync_out`.
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
                buf.emit(a64::stp64_pre(29, 30, SP, -16));
                buf.emit(a64::mov_sp(29, SP));
                bl_to(buf, sync_out);
                buf.emit(a64::mov64(0, 19));
                buf.emit(a64::ldr64_uoff(16, 19, abi.fn_gather_pipe_flush));
                buf.emit(a64::blr(16));
                bl_to(buf, sync_in);
                buf.emit(a64::ldp64_post(29, 30, SP, 16));
                buf.emit(a64::ret());

                let done_pos = buf.pos();
                buf.patch(j_done, a64::b_cond(cond::LO, done_pos as i32 - j_done as i32));
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
                buf.emit(a64::ret());

                let check_pt_pos = buf.pos();
                buf.patch(
                    j_slow_page,
                    a64::b_cond(cond::NE, check_pt_pos as i32 - j_slow_page as i32),
                );
                buf.patch(j_slow_ptr, a64::cbz64(0, check_pt_pos as i32 - j_slow_ptr as i32));
                buf.patch(j_slow_base, a64::cbz64(1, check_pt_pos as i32 - j_slow_base as i32));
                buf.patch(
                    j_slow_base_val,
                    a64::cbz64(2, check_pt_pos as i32 - j_slow_base_val as i32),
                );
                buf.patch(
                    j_slow_cur_val,
                    a64::cbz64(17, check_pt_pos as i32 - j_slow_cur_val as i32),
                );

                if ppc_pt {
                    // Inline PageTable fast-hit for ColdPageGroup stores straddling a 4 KiB boundary.
                    let j_pt_tbl = buf.emit(a64::nop());
                    buf.emit(a64::and32_imm(0, 16, 0xFFF).unwrap());
                    let j_pt_cross = if width > 1 {
                        buf.emit(a64::cmp32_imm(0, 0x1000 - (width as u16)));
                        Some(buf.emit(a64::nop()))
                    } else {
                        None
                    };
                    buf.emit(a64::lsr32_imm(1, 16, 12));
                    buf.emit(a64::add64_reg(1, 21, 1, Shift::Lsl, 3));
                    buf.emit(a64::ldr64_uoff(2, 1, 0));
                    let j_pt_page = buf.emit(a64::nop());
                    buf.emit(a64::add64_reg(2, 2, 0, Shift::Lsl, 0));
                    match width {
                        1 => {
                            buf.emit(a64::strb_uoff(26, 2, 0));
                        }
                        2 => {
                            buf.emit(a64::rev16_32(3, 26));
                            buf.emit(a64::strh_uoff(3, 2, 0));
                        }
                        4 => {
                            buf.emit(a64::rev32(3, 26));
                            buf.emit(a64::str32_uoff(3, 2, 0));
                        }
                        _ => unreachable!(),
                    }
                    let j_pt_done = buf.pos();
                    buf.emit(a64::b_rel(done_pos as i32 - j_pt_done as i32));
                    let slow_pos = buf.pos();
                    buf.patch(j_pt_tbl, a64::cbz64(21, slow_pos as i32 - j_pt_tbl as i32));
                    if let Some(j) = j_pt_cross {
                        buf.patch(j, a64::b_cond(cond::HI, slow_pos as i32 - j as i32));
                    }
                    buf.patch(j_pt_page, a64::cbz64(2, slow_pos as i32 - j_pt_page as i32));
                }
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
            }
        }
        if memory_mode == MemoryMode::FaultFastmem {
            if let Some(width) = gp_width {
                // Inline RAM-range fast hit for backpatched mixed RAM+MMIO writes.
                buf.emit(a64::mrs_nzcv(23));
                buf.emit(a64::stp64_pre(0, 1, SP, -32));
                buf.emit(a64::stp64_off(2, 3, SP, 16));
                let j_null = buf.emit(a64::nop());
                let mut hit_jumps = Vec::with_capacity(4);
                let mut end_jumps = Vec::with_capacity(4);
                for slot in 0..4usize {
                    let off = abi.fastmem_ram_ranges + (slot as u16) * 8;
                    buf.emit(a64::ldr32_uoff(0, 19, off));
                    buf.emit(a64::ldr32_uoff(1, 19, off + 4));
                    end_jumps.push(buf.emit(a64::nop()));
                    let j_skip = if width > 1 {
                        buf.emit(a64::cmp32_imm(1, (width - 1) as u16));
                        let j = buf.emit(a64::nop());
                        buf.emit(a64::sub32_imm(1, 1, (width - 1) as u16, false));
                        Some(j)
                    } else {
                        None
                    };
                    buf.emit(a64::sub32_reg(2, 16, 0, Shift::Lsl, 0));
                    buf.emit(a64::cmp32_reg(2, 1));
                    hit_jumps.push(buf.emit(a64::nop()));
                    if let Some(j) = j_skip {
                        let next = buf.pos();
                        buf.patch(j, a64::b_cond(cond::LS, next as i32 - j as i32));
                    }
                }
                let j_miss = buf.emit(a64::nop());
                let hit_pos = buf.pos();
                for j in hit_jumps {
                    buf.patch(j, a64::b_cond(cond::LO, hit_pos as i32 - j as i32));
                }
                buf.emit(a64::mov32(2, 16));
                buf.emit(a64::add64_reg(2, 21, 2, Shift::Lsl, 0));
                match (width, abi.guest_arch == GuestArch::Ppc32) {
                    (1, _) => {
                        buf.emit(a64::strb_uoff(26, 2, 0));
                    }
                    (2, true) => {
                        buf.emit(a64::rev16_32(3, 26));
                        buf.emit(a64::strh_uoff(3, 2, 0));
                    }
                    (2, false) => {
                        buf.emit(a64::strh_uoff(26, 2, 0));
                    }
                    (4, true) => {
                        buf.emit(a64::rev32(3, 26));
                        buf.emit(a64::str32_uoff(3, 2, 0));
                    }
                    (4, false) => {
                        buf.emit(a64::str32_uoff(26, 2, 0));
                    }
                    _ => unreachable!(),
                }
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
                buf.emit(a64::ret());
                let slow_pos = buf.pos();
                buf.patch(j_null, a64::cbz64(21, slow_pos as i32 - j_null as i32));
                for j in end_jumps {
                    buf.patch(j, a64::cbz32(1, slow_pos as i32 - j as i32));
                }
                buf.patch(j_miss, a64::b_rel(slow_pos as i32 - j_miss as i32));
                buf.emit(a64::ldp64_off(2, 3, SP, 16));
                buf.emit(a64::ldp64_post(0, 1, SP, 32));
                buf.emit(a64::msr_nzcv(23));
            }
        }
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
    let slow_write8 = emit_slow_write(buf, abi.fn_slow_write8, Some(1));
    let slow_write16 = emit_slow_write(buf, abi.fn_slow_write16, Some(2));
    let slow_write32 = emit_slow_write(buf, abi.fn_slow_write32, Some(4));

    // 6. Indirect call & indirect jump (uses 8192-slot direct-mapped icache!)
    let indirect_call = buf.pos();
    buf.emit(a64::stp64_pre(29, 30, SP, -16));
    buf.emit(a64::mov_sp(29, SP));
    let indirect_jump = buf.pos();
    if abi.sync_arm32_pins && abi.has_thumb {
        buf.emit(a64::ldrb_uoff(16, 19, abi.ctx_thumb));
        buf.emit(a64::orr32_reg(16, 15, 16, Shift::Lsl, 0)); // w16 = key (zero-extended in x16)
    } else {
        buf.emit(a64::ldr32_uoff(16, 19, abi.pc_offset));
        if abi.has_thumb {
            buf.emit(a64::ldrb_uoff(17, 19, abi.ctx_thumb));
            buf.emit(a64::orr32_reg(16, 16, 17, Shift::Lsl, 0));
        } else {
            buf.emit(a64::and32_imm(16, 16, !3u32).unwrap());
        }
    }
    buf.mov_imm32(17, 0x9E37_79B1);
    buf.emit(a64::mul32(17, 16, 17));
    buf.emit(a64::lsr32_imm(17, 17, 19)); // 8192 slots -> top 13 bits
    buf.emit(a64::ldr64_uoff(25, 19, abi.icache_ptr));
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
    buf.emit(a64::ldr64_uoff(16, 19, abi.fn_lookup_body));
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
    let interpret = emit_slow_write(buf, abi.fn_interpret, None);

    // 8. Media parallel helper stub (input: w16 = packed, w17 = a, w26 = b; output: w26 = res)
    let media_parallel = if abi.fn_media_parallel != 0 {
        let start = buf.pos();
        buf.emit(a64::stp64_pre(29, 30, SP, -32));
        buf.emit(a64::mov_sp(29, SP));
        buf.emit(a64::stp32_off(16, 17, SP, 16));
        buf.emit(a64::str32_uoff(26, SP, 24));
        bl_to(buf, sync_out);
        buf.emit(a64::mov64(0, 19));
        buf.emit(a64::ldp32_off(1, 2, SP, 16));
        buf.emit(a64::ldr32_uoff(3, SP, 24));
        buf.emit(a64::ldr64_uoff(16, 19, abi.fn_media_parallel));
        buf.emit(a64::blr(16));
        buf.emit(a64::str32_uoff(0, SP, 16));
        bl_to(buf, sync_in);
        buf.emit(a64::ldr32_uoff(26, SP, 16));
        buf.emit(a64::ldp64_post(29, 30, SP, 32));
        buf.emit(a64::ret());
        start
    } else {
        0
    };

    // 9. VFP short-vector helper stub (input: w16 = packed_vfp)
    let vfp_vector = if abi.fn_vfp_vector != 0 {
        emit_slow_write(buf, abi.fn_vfp_vector, None)
    } else {
        0
    };

    // 9b. PPC32 helper stub (input: w16 = arg0, w17 = arg1, w26 = packed_imm)
    let ppc_helper = if abi.fn_ppc_helper != 0 {
        let start = buf.pos();
        buf.emit(a64::stp64_pre(29, 30, SP, -32));
        buf.emit(a64::mov_sp(29, SP));
        buf.emit(a64::stp32_off(16, 17, SP, 16));
        buf.emit(a64::str32_uoff(26, SP, 24));
        bl_to(buf, sync_out);
        buf.emit(a64::mov64(0, 19));
        buf.emit(a64::ldp32_off(1, 2, SP, 16));
        buf.emit(a64::ldr32_uoff(3, SP, 24));
        buf.emit(a64::ldr64_uoff(16, 19, abi.fn_ppc_helper));
        buf.emit(a64::blr(16));
        bl_to(buf, sync_in);
        buf.emit(a64::ldp64_post(29, 30, SP, 32));
        buf.emit(a64::ret());
        start
    } else {
        0
    };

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

    // 11. FaultFastmem cold-stub backpatch trampoline.
    //     Entry: x30 = cold_slow_pc (= cold_fault_pc + 8), x17 = original caller x30.
    //     Saves x0..x17, NZCV, FPCR, cold_slow_pc, and q0..q31 (never touches x18),
    //     restores host FPCR before calling `fault_backpatch_helper(cold_fault_pc, cold_slow_pc)`,
    //     restores guest state, and branches to cold_slow_pc via x17.
    let fault_backpatch = buf.pos();
    buf.emit(a64::sub64_imm(SP, SP, 688, false));
    for pair in 0..9u8 {
        let r = pair * 2;
        buf.emit(a64::stp64_off(r, r + 1, SP, (pair as i16) * 16));
    }
    buf.emit(a64::mrs_nzcv(16));
    buf.emit(a64::stp64_off(30, 16, SP, 144));
    buf.emit(a64::mrs_fpcr(16));
    buf.emit(a64::str64_uoff(16, SP, 160));
    for pair in 0..16u8 {
        let q = pair * 2;
        buf.emit(a64::stp_q_off(q, q + 1, SP, 176 + (pair as i16) * 32));
    }
    buf.emit(a64::ldr64_uoff(16, 19, abi.host_fpcr));
    buf.emit(a64::msr_fpcr(16));
    buf.emit(a64::mov64(1, 30));
    buf.emit(a64::sub64_imm(0, 30, 8, false));
    buf.emit(a64::ldr64_uoff(16, 19, abi.fn_fault_backpatch));
    buf.emit(a64::blr(16));
    buf.emit(a64::ldr64_uoff(16, SP, 160));
    buf.emit(a64::msr_fpcr(16));
    for pair in 0..16u8 {
        let q = pair * 2;
        buf.emit(a64::ldp_q_off(q, q + 1, SP, 176 + (pair as i16) * 32));
    }
    buf.emit(a64::ldp64_off(17, 16, SP, 144));
    buf.emit(a64::msr_nzcv(16));
    buf.emit(a64::ldr64_uoff(30, SP, 136));
    for pair in 0..8u8 {
        let r = pair * 2;
        buf.emit(a64::ldp64_off(r, r + 1, SP, (pair as i16) * 16));
    }
    buf.emit(a64::ldr64_uoff(16, SP, 128));
    buf.emit(a64::add64_imm(SP, SP, 688, false));
    buf.emit(a64::br(17));

    // 12. PPC32 quantized paired-single stubs (`PsqLoadQuant` / `PsqStoreQuant`).
    //     ABI: w16 = ea, w17 = gqr, w26 = w(0|1); d30 = ps0, d31 = ps1.
    //     Preserves x0..x15, x19..x29 (including x23), d0..d29, NZCV. Never touches x18.
    let (psq_load_quant, psq_store_quant) = if abi.guest_arch == GuestArch::Ppc32 {
        let emit_psq_read_elem = |buf: &mut CodeBuf, elem_w: u8, signed: bool| {
            if let MemoryMode::Fastmem { mask } = memory_mode {
                if let Some(m) = mask {
                    buf.mov_imm32(17, m);
                    buf.emit(a64::and32_reg(16, 16, 17, Shift::Lsl, 0));
                }
                match (elem_w, signed) {
                    (1, false) => {
                        buf.emit(a64::ldrb_reg_uxtw(26, 20, 16));
                    }
                    (1, true) => {
                        buf.emit(a64::ldrsb32_reg_uxtw(26, 20, 16));
                    }
                    (2, false) => {
                        buf.emit(a64::ldrh_reg_uxtw(26, 20, 16));
                        buf.emit(a64::rev16_32(26, 26));
                        buf.emit(a64::uxth32(26, 26));
                    }
                    (2, true) => {
                        buf.emit(a64::ldrh_reg_uxtw(26, 20, 16));
                        buf.emit(a64::rev16_32(26, 26));
                        buf.emit(a64::sxth32(26, 26));
                    }
                    (4, _) => {
                        buf.emit(a64::ldr32_reg_uxtw(26, 20, 16));
                        buf.emit(a64::rev32(26, 26));
                    }
                    _ => unreachable!(),
                }
            } else {
                match (elem_w, signed) {
                    (1, false) => bl_to(buf, slow_read8),
                    (1, true) => {
                        bl_to(buf, slow_read8);
                        buf.emit(a64::sxtb32(26, 26));
                    }
                    (2, false) => {
                        bl_to(buf, slow_read16);
                        buf.emit(a64::uxth32(26, 26));
                    }
                    (2, true) => {
                        bl_to(buf, slow_read16);
                        buf.emit(a64::sxth32(26, 26));
                    }
                    (4, _) => {
                        bl_to(buf, slow_read32);
                    }
                    _ => unreachable!(),
                }
            }
        };

        // Frame (64B, 16B-aligned):
        //   [sp+16]: w, [sp+20]: ea, [sp+24]: gqr, [sp+28]: nzcv,
        //   [sp+32]: dequant/scale (f64), [sp+40]: ps0 (f64), [sp+48]: ps1 (f64).
        let load_start = buf.pos();
        buf.emit(a64::stp64_pre(29, 30, SP, -64));
        buf.emit(a64::mov_sp(29, SP));
        buf.emit(a64::mrs_nzcv(23));
        buf.emit(a64::str32_uoff(26, SP, 16));
        buf.emit(a64::str32_uoff(16, SP, 20));
        buf.emit(a64::str32_uoff(17, SP, 24));
        buf.emit(a64::str32_uoff(23, SP, 28));
        // dequant = f64::from_bits(((1023 - ld_scale) as u64) << 52)
        buf.emit(a64::ubfx32(16, 17, 24, 6));
        buf.emit(a64::lsl32_imm(16, 16, 26));
        buf.emit(a64::asr32_imm(16, 16, 26));
        buf.mov_imm32(17, 1023);
        buf.emit(a64::sub32_reg(16, 17, 16, Shift::Lsl, 0));
        buf.emit(a64::lsl64_imm(16, 16, 52));
        buf.emit(a64::str64_uoff(16, SP, 32));
        buf.emit(a64::ldr32_uoff(17, SP, 24));
        buf.emit(a64::ubfx32(17, 17, 16, 3));

        let mut j_ld_done = Vec::with_capacity(5);
        for &(ty, elem_w, signed) in &[
            (0u16, 4u8, false),
            (4, 1, false),
            (5, 2, false),
            (6, 1, true),
            (7, 2, true),
        ] {
            buf.emit(a64::cmp32_imm(17, ty));
            let j_skip = buf.emit(a64::nop());
            buf.emit(a64::ldr32_uoff(16, SP, 20));
            emit_psq_read_elem(buf, elem_w, signed);
            if ty == 0 {
                buf.emit(a64::fmov_s_from_w(30, 26));
                buf.emit(a64::fcvt_d_from_s(30, 30));
            } else {
                if signed {
                    buf.emit(a64::scvtf_d_from_w(30, 26));
                } else {
                    buf.emit(a64::ucvtf_d_from_w(30, 26));
                }
                buf.emit(a64::ldr64_uoff(16, SP, 32));
                buf.emit(a64::fmov_d_from_x(31, 16));
                buf.emit(a64::fmul_d(30, 30, 31));
                buf.emit(a64::fcvt_s_from_d(30, 30));
                buf.emit(a64::fcvt_d_from_s(30, 30));
            }
            buf.emit(a64::fmov_x_from_d(16, 30));
            buf.emit(a64::str64_uoff(16, SP, 40));
            buf.emit(a64::ldr32_uoff(16, SP, 16));
            let j_w1 = buf.emit(a64::nop());
            buf.emit(a64::ldr32_uoff(16, SP, 20));
            buf.emit(a64::add32_imm(16, 16, elem_w as u16, false));
            emit_psq_read_elem(buf, elem_w, signed);
            if ty == 0 {
                buf.emit(a64::fmov_s_from_w(31, 26));
                buf.emit(a64::fcvt_d_from_s(31, 31));
            } else {
                if signed {
                    buf.emit(a64::scvtf_d_from_w(31, 26));
                } else {
                    buf.emit(a64::ucvtf_d_from_w(31, 26));
                }
                buf.emit(a64::ldr64_uoff(16, SP, 32));
                buf.emit(a64::fmov_d_from_x(30, 16));
                buf.emit(a64::fmul_d(31, 31, 30));
                buf.emit(a64::fcvt_s_from_d(31, 31));
                buf.emit(a64::fcvt_d_from_s(31, 31));
            }
            buf.emit(a64::ldr64_uoff(16, SP, 40));
            buf.emit(a64::fmov_d_from_x(30, 16));
            let j_w_done = buf.emit(a64::nop());
            let w1_pos = buf.pos();
            buf.patch(j_w1, a64::cbnz32(16, w1_pos as i32 - j_w1 as i32));
            buf.mov_imm64(16, 0x3FF0_0000_0000_0000);
            buf.emit(a64::fmov_d_from_x(31, 16));
            let w_done_pos = buf.pos();
            buf.patch(j_w_done, a64::b_rel(w_done_pos as i32 - j_w_done as i32));
            j_ld_done.push(buf.emit(a64::nop()));
            let skip_pos = buf.pos();
            buf.patch(j_skip, a64::b_cond(cond::NE, skip_pos as i32 - j_skip as i32));
        }
        // Types 1, 2, 3 -> (0.0, if w { 1.0 } else { 0.0 })
        buf.emit(a64::fmov_d_from_x(30, ZR));
        buf.emit(a64::fmov_d_from_x(31, ZR));
        buf.emit(a64::ldr32_uoff(16, SP, 16));
        let j_ld_z = buf.emit(a64::nop());
        buf.mov_imm64(16, 0x3FF0_0000_0000_0000);
        buf.emit(a64::fmov_d_from_x(31, 16));
        let ld_end = buf.pos();
        buf.patch(j_ld_z, a64::cbz32(16, ld_end as i32 - j_ld_z as i32));
        for j in j_ld_done {
            buf.patch(j, a64::b_rel(ld_end as i32 - j as i32));
        }
        buf.emit(a64::ldr32_uoff(23, SP, 28));
        buf.emit(a64::msr_nzcv(23));
        buf.emit(a64::ldp64_post(29, 30, SP, 64));
        buf.emit(a64::ret());

        let emit_psq_write_elem = |buf: &mut CodeBuf, elem_w: u8| {
            if let MemoryMode::Fastmem { mask } = memory_mode {
                if let Some(m) = mask {
                    buf.mov_imm32(17, m);
                    buf.emit(a64::and32_reg(16, 16, 17, Shift::Lsl, 0));
                }
                match elem_w {
                    // Fastmem hot paths address the flat arena through x20 for both loads and stores.
                    1 => {
                        buf.emit(a64::strb_reg_uxtw(26, 20, 16));
                    }
                    2 => {
                        buf.emit(a64::rev16_32(17, 26));
                        buf.emit(a64::strh_reg_uxtw(17, 20, 16));
                    }
                    4 => {
                        buf.emit(a64::rev32(17, 26));
                        buf.emit(a64::str32_reg_uxtw(17, 20, 16));
                    }
                    _ => unreachable!(),
                }
            } else {
                match elem_w {
                    1 => bl_to(buf, slow_write8),
                    2 => bl_to(buf, slow_write16),
                    4 => bl_to(buf, slow_write32),
                    _ => unreachable!(),
                }
            }
        };
        let emit_quant_clamp = |buf: &mut CodeBuf, d_val: u8, d_tmp: u8, min_i: i32, max_i: i32| {
            buf.emit(a64::ldr64_uoff(16, SP, 32));
            buf.emit(a64::fmov_d_from_x(d_tmp, 16));
            buf.emit(a64::fmul_d(d_val, d_val, d_tmp));
            // ARMv8 `fcvtzs w, d` converts NaN->0 and saturates ±Inf/overflow to i32::MIN/MAX.
            buf.emit(a64::fcvtzs_w_from_d(26, d_val));
            buf.mov_imm32(17, min_i as u32);
            buf.emit(a64::cmp32_reg(26, 17));
            buf.emit(a64::csel32(26, 26, 17, cond::GE));
            buf.mov_imm32(17, max_i as u32);
            buf.emit(a64::cmp32_reg(26, 17));
            buf.emit(a64::csel32(26, 26, 17, cond::LE));
        };

        let store_start = buf.pos();
        buf.emit(a64::stp64_pre(29, 30, SP, -64));
        buf.emit(a64::mov_sp(29, SP));
        buf.emit(a64::mrs_nzcv(23));
        buf.emit(a64::str32_uoff(26, SP, 16));
        buf.emit(a64::str32_uoff(16, SP, 20));
        buf.emit(a64::str32_uoff(17, SP, 24));
        buf.emit(a64::str32_uoff(23, SP, 28));
        buf.emit(a64::stp_d_off(30, 31, SP, 40));
        // scale = f64::from_bits(((1023 + st_scale) as u64) << 52)
        buf.emit(a64::ubfx32(16, 17, 8, 6));
        buf.emit(a64::lsl32_imm(16, 16, 26));
        buf.emit(a64::asr32_imm(16, 16, 26));
        buf.mov_imm32(17, 1023);
        buf.emit(a64::add32_reg(16, 17, 16, Shift::Lsl, 0));
        buf.emit(a64::lsl64_imm(16, 16, 52));
        buf.emit(a64::str64_uoff(16, SP, 32));
        buf.emit(a64::ldr32_uoff(17, SP, 24));
        buf.emit(a64::and32_imm(17, 17, 7).unwrap());

        let mut j_st_done = Vec::with_capacity(5);
        // Type 0 (defensive: f64->f32 + write32_be).
        buf.emit(a64::cmp32_imm(17, 0));
        let j_st0_skip = buf.emit(a64::nop());
        buf.emit(a64::fcvt_s_from_d(30, 30));
        buf.emit(a64::fmov_w_from_s(26, 30));
        buf.emit(a64::ldr32_uoff(16, SP, 20));
        emit_psq_write_elem(buf, 4);
        buf.emit(a64::ldr32_uoff(16, SP, 16));
        let j_st0_w1 = buf.emit(a64::nop());
        buf.emit(a64::ldr64_uoff(16, SP, 48));
        buf.emit(a64::fmov_d_from_x(31, 16));
        buf.emit(a64::fcvt_s_from_d(31, 31));
        buf.emit(a64::fmov_w_from_s(26, 31));
        buf.emit(a64::ldr32_uoff(16, SP, 20));
        buf.emit(a64::add32_imm(16, 16, 4, false));
        emit_psq_write_elem(buf, 4);
        let st0_w1_pos = buf.pos();
        buf.patch(j_st0_w1, a64::cbnz32(16, st0_w1_pos as i32 - j_st0_w1 as i32));
        j_st_done.push(buf.emit(a64::nop()));
        let st0_skip_pos = buf.pos();
        buf.patch(j_st0_skip, a64::b_cond(cond::NE, st0_skip_pos as i32 - j_st0_skip as i32));

        for &(ty, elem_w, min_i, max_i) in &[
            (4u16, 1u8, 0i32, 255i32),
            (5, 2, 0, 65535),
            (6, 1, -128, 127),
            (7, 2, -32768, 32767),
        ] {
            buf.emit(a64::cmp32_imm(17, ty));
            let j_skip = buf.emit(a64::nop());
            emit_quant_clamp(buf, 30, 31, min_i, max_i);
            buf.emit(a64::ldr32_uoff(16, SP, 20));
            emit_psq_write_elem(buf, elem_w);
            buf.emit(a64::ldr32_uoff(16, SP, 16));
            let j_w1 = buf.emit(a64::nop());
            buf.emit(a64::ldr64_uoff(16, SP, 48));
            buf.emit(a64::fmov_d_from_x(31, 16));
            emit_quant_clamp(buf, 31, 30, min_i, max_i);
            buf.emit(a64::ldr32_uoff(16, SP, 20));
            buf.emit(a64::add32_imm(16, 16, elem_w as u16, false));
            emit_psq_write_elem(buf, elem_w);
            let w1_pos = buf.pos();
            buf.patch(j_w1, a64::cbnz32(16, w1_pos as i32 - j_w1 as i32));
            j_st_done.push(buf.emit(a64::nop()));
            let skip_pos = buf.pos();
            buf.patch(j_skip, a64::b_cond(cond::NE, skip_pos as i32 - j_skip as i32));
        }

        let st_end = buf.pos();
        for j in j_st_done {
            buf.patch(j, a64::b_rel(st_end as i32 - j as i32));
        }
        buf.emit(a64::ldr32_uoff(23, SP, 28));
        buf.emit(a64::msr_nzcv(23));
        buf.emit(a64::ldp64_post(29, 30, SP, 64));
        buf.emit(a64::ret());

        (load_start, store_start)
    } else {
        (0, 0)
    };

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
        ppc_helper,
        shift_lsl_c,
        shift_lsr_c,
        shift_asr_c,
        shift_ror_c,
        fault_backpatch,
        psq_load_quant,
        psq_store_quant,
    }
}

pub(crate) fn emit_override_wrapper(
    buf: &mut CodeBuf,
    ovr_idx: usize,
    raw_body_byte_offset: u32,
    f_key: u32,
) -> (usize, usize, Vec<Reloc>) {
    emit_override_wrapper_for(buf, ovr_idx, raw_body_byte_offset, f_key, ContextOffsets::ARM32)
}

pub(crate) fn emit_override_wrapper_for(
    buf: &mut CodeBuf,
    ovr_idx: usize,
    raw_body_byte_offset: u32,
    f_key: u32,
    abi: ContextOffsets,
) -> (usize, usize, Vec<Reloc>) {
    let mut relocs = Vec::new();
    let prologue = buf.pos();
    buf.emit(a64::stp64_pre(29, 30, SP, -16));
    buf.emit(a64::mov_sp(29, SP));
    let body = buf.pos();

    buf.emit(a64::ldr64_uoff(16, 19, abi.overrides_base + (ovr_idx as u16) * 8));
    let j_null = buf.emit(a64::nop());

    let s1 = buf.emit(a64::nop());
    relocs.push(Reloc { local_word: s1 as u32, kind: RelocKind::StubBl(StubId::SyncOut) });

    // Record the callee entry PC (and thumb on ARM32) so hooks always observe the real entry PC
    // and we can reliably detect whether a hook returned without calling `call_original` or
    // manually redirecting control flow.
    let entry_pc = if abi.has_thumb { f_key & !1 } else { f_key & !3 };
    let entry_thumb = f_key & 1;
    buf.mov_imm32(16, entry_pc);
    buf.emit(a64::str32_uoff(16, 19, abi.pc_offset));
    if abi.has_thumb {
        buf.mov_imm32(16, entry_thumb);
        buf.emit(a64::strb_uoff(16, 19, abi.ctx_thumb));
    }

    buf.emit(a64::mov64(0, 19));
    buf.emit(a64::ldr64_uoff(1, 19, abi.rx_base));
    buf.mov_imm32(16, raw_body_byte_offset);
    buf.emit(a64::add64_uxtw(1, 1, 16, 0));
    buf.emit(a64::ldr64_uoff(16, 19, abi.overrides_base + (ovr_idx as u16) * 8));
    buf.emit(a64::blr(16));

    let s2 = buf.emit(a64::nop());
    relocs.push(Reloc { local_word: s2 as u32, kind: RelocKind::StubBl(StubId::SyncIn) });

    // If override left ctx.exit == 0 and did not update (pc[, thumb]) from entry key,
    // advance pc from lr (ARM32: w14 with interworking; PPC32: ctx.lr at r0 + 33*4).
    let j_skip_exit = buf.emit(a64::nop()); // cbnz32(28, done)
    let j_skip_pc;
    let j_skip_thumb;
    if abi.sync_arm32_pins && abi.has_thumb {
        buf.mov_imm32(16, entry_pc);
        buf.emit(a64::cmp32_reg(15, 16));
        j_skip_pc = buf.emit(a64::nop()); // b_cond(cond::NE, done)
        buf.emit(a64::ldrb_uoff(16, 19, abi.ctx_thumb));
        buf.emit(a64::cmp32_imm(16, entry_thumb as u16));
        j_skip_thumb = Some(buf.emit(a64::nop())); // b_cond(cond::NE, done)

        buf.emit(a64::and32_imm(17, 14, 1).unwrap());
        buf.emit(a64::strb_uoff(17, 19, abi.ctx_thumb));
        buf.emit(a64::and32_imm(15, 14, !3u32).unwrap());
        buf.emit(a64::cbz32(17, 2));
        buf.emit(a64::and32_imm(15, 14, !1u32).unwrap());
        buf.emit(a64::str32_uoff(15, 19, abi.pc_offset));
    } else {
        buf.emit(a64::ldr32_uoff(17, 19, abi.pc_offset));
        buf.mov_imm32(16, entry_pc);
        buf.emit(a64::cmp32_reg(17, 16));
        j_skip_pc = buf.emit(a64::nop());
        j_skip_thumb = None;
        let lr_off = if abi.guest_arch == GuestArch::Ppc32 {
            abi.ctx_r0 + 33 * 4
        } else {
            abi.ctx_r0 + 14 * 4
        };
        buf.emit(a64::ldr32_uoff(16, 19, lr_off));
        buf.emit(a64::and32_imm(16, 16, !3u32).unwrap());
        buf.emit(a64::str32_uoff(16, 19, abi.pc_offset));
    }

    let done = buf.pos();
    buf.patch(j_skip_exit, a64::cbnz32(28, done as i32 - j_skip_exit as i32));
    buf.patch(j_skip_pc, a64::b_cond(cond::NE, done as i32 - j_skip_pc as i32));
    if let Some(j) = j_skip_thumb {
        buf.patch(j, a64::b_cond(cond::NE, done as i32 - j as i32));
    }
    // Restore hardware NZCV after the cmp instructions above.
    buf.emit(a64::msr_nzcv(23));

    buf.emit(a64::ldp64_post(29, 30, SP, 16));
    buf.emit(a64::ret());

    // Null override slot fallback (e.g. modded `.code` compiled with mismatched hashes):
    let fallback = buf.pos();
    buf.patch(j_null, a64::cbz64(16, fallback as i32 - j_null as i32));
    buf.emit(a64::ldr64_uoff(16, 19, abi.rx_base));
    buf.mov_imm32(17, raw_body_byte_offset);
    buf.emit(a64::add64_uxtw(16, 16, 17, 0));
    buf.emit(a64::br(16));

    (prologue, body, relocs)
}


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

#[allow(dead_code)]
pub(crate) struct UnpatchedA64Fn {
    pub code: Vec<u8>,
    pub align: usize,
    pub entry_key: u32,
    pub entry_local: u32,
    pub labels: Vec<(u32, u32)>,
    pub spans: Vec<(u32, u32)>,
    pub fault_entries: Vec<(u32, u32)>,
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
