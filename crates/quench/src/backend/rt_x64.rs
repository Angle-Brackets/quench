//! Shared x86_64 runtime stubs, override wrapper, reloc patcher, cache helpers,
//! and lazy unpatched function descriptor used by [`crate::backend::ir_x64`] and
//! [`crate::runtime`].

use crate::arch::arm32::abi::EXIT_UNWIND;
use crate::arch::arm32::discover::{build_origins, Segment};
use crate::arch::GuestArch;
use crate::backend::abi::ContextOffsets;
use crate::backend::x64::{
    cc, AluOp, ShiftOp, X64Buf, R10, R11, R12, R13, R14, R15, R8, R9, RAX, RBP, RBX, RCX, RDI,
    RDX, RSI, RSP, XMM3,
};
use crate::runtime::{CompileOptions, MemoryMode};

pub(crate) const VFP_BASE_XMM: u8 = XMM3;
pub(crate) const VFP_SLOTS: usize = 13;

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

const MAX_BITSET_SPAN: usize = 64 * 1024 * 1024; // 8 MiB bitset cap

pub(crate) struct AddrBitSet {
    base: u32,
    bit_len: usize,
    words: Vec<u64>,
    overflow: Vec<u32>,
    overflow_sorted: bool,
}

impl AddrBitSet {
    pub(crate) fn for_segment(text: &Segment) -> Self {
        Self::for_range(text.base, text.bytes.len())
    }

    pub(crate) fn for_range(base: u32, span: usize) -> Self {
        let bit_len = span.saturating_add(4).clamp(1, MAX_BITSET_SPAN);
        Self {
            base,
            bit_len,
            words: vec![0u64; bit_len.div_ceil(64).max(1)],
            overflow: Vec::new(),
            overflow_sorted: true,
        }
    }

    /// Zero-allocation bitset containing exactly one address key.
    pub(crate) fn single(addr: u32) -> Self {
        Self {
            base: addr,
            bit_len: 1,
            words: Vec::new(),
            overflow: Vec::new(),
            overflow_sorted: true,
        }
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, addr: u32) {
        if self.words.is_empty() && self.bit_len == 1 {
            if addr == self.base {
                return;
            }
            self.overflow.push(addr);
            self.overflow_sorted = false;
            return;
        }
        let off = addr.wrapping_sub(self.base) as usize;
        if off < self.bit_len {
            self.words[off >> 6] |= 1u64 << (off & 63);
            return;
        }
        self.overflow.push(addr);
        self.overflow_sorted = false;
    }

    pub(crate) fn finalize(&mut self) {
        if !self.overflow.is_empty() && !self.overflow_sorted {
            self.overflow.sort_unstable();
            self.overflow.dedup();
            self.overflow_sorted = true;
        }
    }

    #[inline(always)]
    pub(crate) fn contains(&self, addr: u32) -> bool {
        if self.words.is_empty() && self.bit_len == 1 {
            if addr == self.base {
                return true;
            }
            return if self.overflow.is_empty() {
                false
            } else if self.overflow_sorted {
                self.overflow.binary_search(&addr).is_ok()
            } else {
                self.overflow.contains(&addr)
            };
        }
        let off = addr.wrapping_sub(self.base) as usize;
        if off < self.bit_len {
            return ((self.words[off >> 6] >> (off & 63)) & 1) != 0;
        }
        if self.overflow.is_empty() {
            false
        } else if self.overflow_sorted {
            self.overflow.binary_search(&addr).is_ok()
        } else {
            self.overflow.contains(&addr)
        }
    }
}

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
    PpcHelper,
    ShiftLslC,
    ShiftLsrC,
    ShiftAsrC,
    ShiftRorC,
    StaleCheck,
    FaultBackpatch,
    FaultSlowMem,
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
    pub(crate) vfp_to_int: usize,
    pub(crate) ppc_helper: usize,
    pub(crate) shift_lsl_c: usize,
    pub(crate) shift_lsr_c: usize,
    pub(crate) shift_asr_c: usize,
    pub(crate) shift_ror_c: usize,
    pub(crate) stale_check: usize,
    pub(crate) fault_backpatch: usize,
    pub(crate) fault_slow_mem: usize,
    pub(crate) psq_load_quant: usize,
    pub(crate) psq_store_quant: usize,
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
            StubId::PpcHelper => self.ppc_helper,
            StubId::ShiftLslC => self.shift_lsl_c,
            StubId::ShiftLsrC => self.shift_lsr_c,
            StubId::ShiftAsrC => self.shift_asr_c,
            StubId::ShiftRorC => self.shift_ror_c,
            StubId::StaleCheck => self.stale_check,
            StubId::FaultBackpatch => self.fault_backpatch,
            StubId::FaultSlowMem => self.fault_slow_mem,
            StubId::PsqLoadQuant => self.psq_load_quant,
            StubId::PsqStoreQuant => self.psq_store_quant,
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


// Shared Runtime Stubs Emitter
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) fn emit_stmxcsr_scratch_for(buf: &mut X64Buf, abi: ContextOffsets) {
    // stmxcsr dword ptr [rbx + SCRATCH_FP]
    buf.emit_u8(0x0F);
    buf.emit_u8(0xAE);
    buf.emit_u8(0x9B);
    buf.emit_u32((abi.scratch_fp as i32) as u32);
}

#[inline(always)]
pub(crate) fn emit_ldmxcsr_scratch_for(buf: &mut X64Buf, abi: ContextOffsets) {
    // ldmxcsr dword ptr [rbx + SCRATCH_FP]
    buf.emit_u8(0x0F);
    buf.emit_u8(0xAE);
    buf.emit_u8(0x93);
    buf.emit_u32((abi.scratch_fp as i32) as u32);
}

#[inline(always)]
#[allow(dead_code)]
pub(crate) fn emit_stmxcsr_scratch_buf(buf: &mut X64Buf) {
    emit_stmxcsr_scratch_for(buf, ContextOffsets::ARM32);
}

#[inline(always)]
#[allow(dead_code)]
pub(crate) fn emit_ldmxcsr_scratch_buf(buf: &mut X64Buf) {
    emit_ldmxcsr_scratch_for(buf, ContextOffsets::ARM32);
}

/// Syncs x86_64 MXCSR FTZ/DAZ/RC from guest `FPSCR` held in `eax`
/// (clobbers ONLY `rcx`, `rdx`, `r10`; preserves `rdi`, `rsi`, `r8`, `r9`, `r11`).
pub(crate) fn emit_sync_mxcsr_from_eax_for(buf: &mut X64Buf, abi: ContextOffsets) {
    emit_stmxcsr_scratch_for(buf, abi);
    buf.ldr_r32_mem(RCX, RBX, abi.scratch_fp as i32);
    buf.alu_r32_imm32(AluOp::And, RCX, !0xE040u32 as i32);
    if abi.ppc_fpscr_mode {
        // Map PPC FPSCR.NI (bit 2) -> x86 MXCSR.FTZ (bit 15 = 0x8000), leaving DAZ off
        // so input denormals stay active per Gekko spec.
        buf.mov_r32_r32(RDX, RAX);
        buf.alu_r32_imm32(AluOp::And, RDX, 4);
        buf.shift_r32_imm(ShiftOp::Shl, RDX, 13);
        buf.alu_r32_r32(AluOp::Or, RCX, RDX);
        // Translate PPC FPSCR.RN[1:0] (00=RN, 01=RZ, 10=+Inf, 11=-Inf)
        // to x86 MXCSR RC[14:13]     (00=RN, 01=-Inf, 10=+Inf, 11=RZ):
        // a0 = b0, a1 = b0 ^ b1.
        buf.mov_r32_r32(RDX, RAX);
        buf.alu_r32_imm32(AluOp::And, RDX, 1);
        buf.mov_r32_r32(R10, RAX);
        buf.shift_r32_imm(ShiftOp::Shr, R10, 1);
        buf.alu_r32_imm32(AluOp::And, R10, 1);
        buf.alu_r32_r32(AluOp::Xor, R10, RDX);
        buf.shift_r32_imm(ShiftOp::Shl, R10, 1);
        buf.alu_r32_r32(AluOp::Or, RDX, R10);
        buf.shift_r32_imm(ShiftOp::Shl, RDX, 13);
        buf.alu_r32_r32(AluOp::Or, RCX, RDX);
    } else {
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
    }
    buf.str_r32_mem(RCX, RBX, abi.scratch_fp as i32);
    emit_ldmxcsr_scratch_for(buf, abi);
}

#[allow(dead_code)]
pub(crate) fn emit_sync_mxcsr_from_eax(buf: &mut X64Buf) {
    emit_sync_mxcsr_from_eax_for(buf, ContextOffsets::ARM32);
}

/// Syncs x86_64 MXCSR FTZ/DAZ/RC from `*ctx.fpscr`
/// (clobbers ONLY `rax`, `rcx`, `rdx`, `r10`; preserves `rdi`, `rsi`, `r8`, `r9`, `r11`).
pub(crate) fn emit_sync_mxcsr_from_fpscr_for(buf: &mut X64Buf, abi: ContextOffsets) {
    buf.ldr_r64_mem(RAX, RBX, abi.ctx_fpscr as i32);
    buf.ldr_r32_mem(RAX, RAX, 0);
    emit_sync_mxcsr_from_eax_for(buf, abi);
}

#[allow(dead_code)]
pub(crate) fn emit_sync_mxcsr_from_fpscr(buf: &mut X64Buf) {
    emit_sync_mxcsr_from_fpscr_for(buf, ContextOffsets::ARM32);
}

#[inline(always)]
pub(crate) fn emit_save_host_mxcsr_for(buf: &mut X64Buf, abi: ContextOffsets) {
    emit_stmxcsr_scratch_for(buf, abi);
    buf.ldr_r32_mem(RAX, RBX, abi.scratch_fp as i32);
    buf.str_r32_mem(RAX, RBX, abi.host_mxcsr as i32);
}

#[inline(always)]
pub(crate) fn emit_restore_host_mxcsr_for(buf: &mut X64Buf, abi: ContextOffsets) {
    // ldmxcsr dword ptr [rbx + HOST_MXCSR]
    buf.emit_u8(0x0F);
    buf.emit_u8(0xAE);
    buf.emit_u8(0x93);
    buf.emit_u32((abi.host_mxcsr as i32) as u32);
}

#[inline(always)]
#[allow(dead_code)]
pub(crate) fn emit_save_host_mxcsr_buf(buf: &mut X64Buf) {
    emit_save_host_mxcsr_for(buf, ContextOffsets::ARM32);
}

#[inline(always)]
#[allow(dead_code)]
pub(crate) fn emit_restore_host_mxcsr_buf(buf: &mut X64Buf) {
    emit_restore_host_mxcsr_for(buf, ContextOffsets::ARM32);
}

#[allow(dead_code)]
pub(crate) struct X64StubHeader {
    pub bytes: Vec<u8>,
    pub enter_offset: u32,
    pub stubs: RuntimeStubs,
}

#[allow(dead_code)]
pub(crate) fn emit_stub_header_for(options: CompileOptions, abi: ContextOffsets) -> X64StubHeader {
    let mut buf = X64Buf::with_capacity(4096);
    let stubs = emit_runtime_stubs_for(
        &mut buf,
        options.emit_budget_checks,
        abi.sync_arm32_pins,
        abi,
        options.memory_mode,
    );
    X64StubHeader {
        enter_offset: stubs.enter as u32,
        bytes: buf.into_bytes(),
        stubs,
    }
}

#[allow(dead_code)]
pub(crate) fn emit_stub_header(options: CompileOptions) -> X64StubHeader {
    emit_stub_header_for(options, ContextOffsets::ARM32)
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

#[allow(dead_code)]
pub(crate) fn emit_runtime_stubs(buf: &mut X64Buf, emit_budget_checks: bool) -> RuntimeStubs {
    emit_runtime_stubs_for(
        buf,
        emit_budget_checks,
        true,
        ContextOffsets::ARM32,
        MemoryMode::PageTable,
    )
}

pub(crate) fn emit_runtime_stubs_with_pins(
    buf: &mut X64Buf,
    emit_budget_checks: bool,
    sync_arm32_pins: bool,
    memory_mode: MemoryMode,
) -> RuntimeStubs {
    emit_runtime_stubs_for(
        buf,
        emit_budget_checks,
        sync_arm32_pins,
        ContextOffsets::ARM32,
        memory_mode,
    )
}

pub(crate) fn emit_runtime_stubs_for(
    buf: &mut X64Buf,
    emit_budget_checks: bool,
    sync_arm32_pins: bool,
    abi: ContextOffsets,
    memory_mode: MemoryMode,
) -> RuntimeStubs {
    let r14_off = if emit_budget_checks { abi.ctx_budget } else { abi.ctx_depth };
    // 1. sync_out: flushes r15d (NZCV), r14d (budget or depth), and pinned GPRs:
    //    - PPC32: r3=edi, r4=esi, r5=ebp, r6=r13d, r1=r8d, lr=r9d
    //    - ARM32 (`sync_arm32_pins`): r0=edi, r1=esi, r2=ebp, r3=r13d, r4=r9d, r13=r8d
    //    Uses ONLY RAX so RCX, RDX, RSI, RDI, RBP, R13, R8, R9, R10, R11 are preserved.
    let sync_out = buf.pos();
    for (shift, off) in [
        (31u8, abi.ctx_n),
        (30, abi.ctx_z),
        (29, abi.ctx_c),
        (28, abi.ctx_v),
    ] {
        buf.mov_r32_r32(RAX, R15);
        buf.shift_r32_imm(ShiftOp::Shr, RAX, shift);
        if shift < 31 {
            buf.alu_r32_imm32(AluOp::And, RAX, 1);
        }
        buf.str_r8_mem(RAX, RBX, off as i32);
    }
    buf.str_r32_mem(R14, RBX, r14_off as i32);
    if abi.guest_arch == GuestArch::Ppc32 {
        buf.str_r32_mem(RDI, RBX, (abi.ctx_r0 + 3 * 4) as i32);
        buf.str_r32_mem(RSI, RBX, (abi.ctx_r0 + 4 * 4) as i32);
        buf.str_r32_mem(RBP, RBX, (abi.ctx_r0 + 5 * 4) as i32);
        buf.str_r32_mem(R13, RBX, (abi.ctx_r0 + 6 * 4) as i32);
        buf.str_r32_mem(R8, RBX, (abi.ctx_r0 + 4) as i32);
        buf.str_r32_mem(R9, RBX, (abi.ctx_r0 + 33 * 4) as i32);
    } else if sync_arm32_pins {
        buf.str_r32_mem(RDI, RBX, abi.ctx_r0 as i32);
        buf.str_r32_mem(RSI, RBX, (abi.ctx_r0 + 4) as i32);
        buf.str_r32_mem(RBP, RBX, (abi.ctx_r0 + 2 * 4) as i32);
        buf.str_r32_mem(R13, RBX, (abi.ctx_r0 + 3 * 4) as i32);
        buf.str_r32_mem(R9, RBX, (abi.ctx_r0 + 4 * 4) as i32);
        buf.str_r32_mem(R8, RBX, (abi.ctx_r0 + 13 * 4) as i32);
    }
    buf.ret();

    // 2. sync_in: reloads r15d (NZCV), r14d (budget or depth), r12 (read_pages / fastmem base),
    //    and pinned GPRs matching `sync_out`.
    //    Uses ONLY RAX so caller-held scratch registers remain intact.
    let sync_in = buf.pos();
    for (i, (shift, off)) in [
        (31u8, abi.ctx_n),
        (30, abi.ctx_z),
        (29, abi.ctx_c),
        (28, abi.ctx_v),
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
    buf.ldr_r64_mem(R12, RBX, abi.ctx_read_pages as i32);
    if abi.guest_arch == GuestArch::Ppc32 {
        buf.ldr_r32_mem(RDI, RBX, (abi.ctx_r0 + 3 * 4) as i32);
        buf.ldr_r32_mem(RSI, RBX, (abi.ctx_r0 + 4 * 4) as i32);
        buf.ldr_r32_mem(RBP, RBX, (abi.ctx_r0 + 5 * 4) as i32);
        buf.ldr_r32_mem(R13, RBX, (abi.ctx_r0 + 6 * 4) as i32);
        buf.ldr_r32_mem(R8, RBX, (abi.ctx_r0 + 4) as i32);
        buf.ldr_r32_mem(R9, RBX, (abi.ctx_r0 + 33 * 4) as i32);
    } else if sync_arm32_pins {
        buf.ldr_r32_mem(RDI, RBX, abi.ctx_r0 as i32);
        buf.ldr_r32_mem(RSI, RBX, (abi.ctx_r0 + 4) as i32);
        buf.ldr_r32_mem(RBP, RBX, (abi.ctx_r0 + 2 * 4) as i32);
        buf.ldr_r32_mem(R13, RBX, (abi.ctx_r0 + 3 * 4) as i32);
        buf.ldr_r32_mem(R9, RBX, (abi.ctx_r0 + 4 * 4) as i32);
        buf.ldr_r32_mem(R8, RBX, (abi.ctx_r0 + 13 * 4) as i32);
    }
    buf.ret();

    // invoke_r11 helper: establishes matching 8-byte frame (RSP % 16 == 0) before jumping into target body.
    let invoke_r11 = buf.pos();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
    if abi.enter_rsp != 0 {
        buf.str_r64_mem(RSP, RBX, abi.enter_rsp as i32);
    }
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
    buf.alu_r64_imm32(AluOp::Sub, RSP, 24); // 6 pushes (48B) + 24B -> RSP % 16 == 0
    buf.mov_r64_r64(RBX, RDI);
    buf.mov_r64_r64(R11, RSI);
    // Preserve outer `ec.HOST_MXCSR` and `ec.ENTER_RSP` on the native stack so nested
    // `enter()` calls (via `call_original`) never clobber the outer frame (L1).
    buf.ldr_r32_mem(RAX, RBX, abi.host_mxcsr as i32);
    buf.str_r32_mem(RAX, RSP, 0);
    if abi.enter_rsp != 0 {
        buf.ldr_r64_mem(RAX, RBX, abi.enter_rsp as i32);
        buf.str_r64_mem(RAX, RSP, 8);
    }
    // Preserve caller host MXCSR in `ec.HOST_MXCSR` and sync MXCSR from `*ctx.fpscr`.
    emit_save_host_mxcsr_for(buf, abi);
    emit_sync_mxcsr_from_fpscr_for(buf, abi);
    buf.call_to(sync_in);
    buf.call_to(invoke_r11);
    buf.call_to(sync_out);
    // Always restore caller host MXCSR, outer `ec.HOST_MXCSR`, and outer `ec.ENTER_RSP` on return.
    emit_restore_host_mxcsr_for(buf, abi);
    if abi.enter_rsp != 0 {
        buf.ldr_r64_mem(RAX, RSP, 8);
        buf.str_r64_mem(RAX, RBX, abi.enter_rsp as i32);
    }
    buf.ldr_r32_mem(RAX, RSP, 0);
    buf.str_r32_mem(RAX, RBX, abi.host_mxcsr as i32);
    buf.alu_r64_imm32(AluOp::Add, RSP, 24);
    buf.pop_r64(R15);
    buf.pop_r64(R14);
    buf.pop_r64(R13);
    buf.pop_r64(R12);
    buf.pop_r64(RBX);
    buf.pop_r64(RBP);
    buf.ret();

    // 4. Slow memory read stubs (input: r10d = addr; output: eax = val;
    //    preserves RDI, RSI, RBP, R13, R8, R9, R10, R11, XMM3..XMM15, RBX, R12, R14, R15)
    let ppc_pt = abi.guest_arch == GuestArch::Ppc32 && memory_mode == MemoryMode::PageTable;
    let emit_slow_read = |buf: &mut X64Buf, fn_off: u16, width: Option<u8>| -> usize {
        let start = buf.pos();
        if ppc_pt {
            if let Some(w) = width {
                // Inline PageTable fast-hit for ColdPageGroup members straddling a 4 KiB boundary.
                let mut slow_jumps = Vec::with_capacity(3);
                buf.test_r64_r64(R12, R12);
                slow_jumps.push(buf.jcc_rel32(cc::Z));
                buf.mov_r32_r32(RAX, R10);
                and_eax_imm32(buf, 0xFFF);
                if w > 1 {
                    cmp_eax_imm32(buf, 0x1000 - (w as u32));
                    slow_jumps.push(buf.jcc_rel32(cc::A));
                }
                buf.mov_r32_r32(RCX, R10);
                buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
                buf.ldr_r64_sib(RDX, R12, RCX, 8, 0);
                buf.test_r64_r64(RDX, RDX);
                slow_jumps.push(buf.jcc_rel32(cc::Z));
                match w {
                    1 => buf.ldr_u8_sib(RAX, RDX, RAX, 1, 0),
                    2 => {
                        buf.ldr_u16_sib(RAX, RDX, RAX, 1, 0);
                        buf.bswap_r32(RAX);
                        buf.shift_r32_imm(ShiftOp::Shr, RAX, 16);
                    }
                    4 => {
                        buf.ldr_r32_sib(RAX, RDX, RAX, 1, 0);
                        buf.bswap_r32(RAX);
                    }
                    _ => unreachable!(),
                }
                buf.ret();
                let slow_pos = buf.pos();
                for j in slow_jumps {
                    buf.patch_rel32(j, slow_pos);
                }
            }
        }
        if memory_mode == MemoryMode::FaultFastmem {
            if let Some(w) = width {
                // Inline RAM-range fast hit so backpatched mixed RAM+MMIO sites
                // serve normal RAM directly without a host FFI round-trip.
                let mut miss_jumps = Vec::with_capacity(5);
                buf.test_r64_r64(R12, R12);
                miss_jumps.push(buf.jcc_rel32(cc::Z));
                let mut hit_jumps = Vec::with_capacity(4);
                for slot in 0..4usize {
                    let off = abi.fastmem_ram_ranges as i32 + (slot as i32) * 8;
                    buf.ldr_r32_mem(RCX, RBX, off + 4);
                    buf.test_r32_r32(RCX, RCX);
                    miss_jumps.push(buf.jcc_rel32(cc::Z));
                    let skip_slot = if w > 1 {
                        buf.alu_r32_imm32(AluOp::Sub, RCX, (w - 1) as i32);
                        Some(buf.jcc_rel32(cc::BE))
                    } else {
                        None
                    };
                    buf.mov_r32_r32(RAX, R10);
                    buf.alu_r32_mem(AluOp::Sub, RAX, RBX, off);
                    buf.alu_r32_r32(AluOp::Cmp, RAX, RCX);
                    hit_jumps.push(buf.jcc_rel32(cc::B));
                    if let Some(j_skip) = skip_slot {
                        let next = buf.pos();
                        buf.patch_rel32(j_skip, next);
                    }
                }
                miss_jumps.push(buf.jmp_rel32());
                let hit_pos = buf.pos();
                for j in hit_jumps {
                    buf.patch_rel32(j, hit_pos);
                }
                buf.mov_r32_r32(R10, R10);
                match (w, abi.guest_arch == GuestArch::Ppc32) {
                    (1, _) => buf.ldr_u8_sib(RAX, R12, R10, 1, 0),
                    (2, true) => {
                        buf.ldr_u16_sib(RAX, R12, R10, 1, 0);
                        buf.bswap_r32(RAX);
                        buf.shift_r32_imm(ShiftOp::Shr, RAX, 16);
                    }
                    (2, false) => buf.ldr_u16_sib(RAX, R12, R10, 1, 0),
                    (4, true) => {
                        buf.ldr_r32_sib(RAX, R12, R10, 1, 0);
                        buf.bswap_r32(RAX);
                    }
                    (4, false) => buf.ldr_r32_sib(RAX, R12, R10, 1, 0),
                    _ => unreachable!(),
                }
                buf.ret();
                let slow_pos = buf.pos();
                for j in miss_jumps {
                    buf.patch_rel32(j, slow_pos);
                }
            }
        }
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
        emit_restore_host_mxcsr_for(buf, abi);
        buf.call_mem64(RBX, fn_off as i32);
        buf.str_r32_mem(RAX, RSP, 16);
        buf.call_to(sync_in);
        emit_sync_mxcsr_from_fpscr_for(buf, abi);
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
    let slow_read8 = emit_slow_read(buf, abi.fn_slow_read8, Some(1));
    let slow_read16 = emit_slow_read(buf, abi.fn_slow_read16, Some(2));
    let slow_read32 = emit_slow_read(buf, abi.fn_slow_read32, Some(4));

    // 5. Slow write / interpret / VFP helper stubs (input: r10d = arg1, r11d = arg2;
    //    preserves RDI, RSI, RBP, R13, R8, R9, R10, R11, XMM3..XMM15, RBX, R12, R14, R15)
    let emit_slow_write =
        |buf: &mut X64Buf, fn_off: u16, use_host_mxcsr: bool, gp_width: Option<u8>| -> usize {
            let start = buf.pos();
            if abi.guest_arch == GuestArch::Ppc32 {
                if let Some(width) = gp_width {
                    // Fast path for GC/Wii GX write-gather pipe (0xCC00_8000 page).
                    // Preserves RDI, RSI, RBP, R13, R8, R9, R10, R11, XMM3..XMM15, RBX, R12, R14, R15.
                    let mut gp_miss_jumps = Vec::with_capacity(5);
                    buf.mov_r32_r32(RAX, R10);
                    and_eax_imm32(buf, 0xFFFF_F000);
                    cmp_eax_imm32(buf, 0xCC00_8000);
                    gp_miss_jumps.push(buf.jcc_rel32(cc::NE));
                    buf.ldr_r64_mem(RCX, RBX, abi.ctx_gather_pipe_ptr as i32);
                    buf.test_r64_r64(RCX, RCX);
                    gp_miss_jumps.push(buf.jcc_rel32(cc::Z));
                    buf.ldr_r64_mem(RDX, RBX, abi.ctx_gather_pipe_base as i32);
                    buf.test_r64_r64(RDX, RDX);
                    gp_miss_jumps.push(buf.jcc_rel32(cc::Z));
                    buf.ldr_r64_mem(RDX, RDX, 0);
                    buf.test_r64_r64(RDX, RDX);
                    gp_miss_jumps.push(buf.jcc_rel32(cc::Z));
                    buf.ldr_r64_mem(RAX, RCX, 0);
                    buf.test_r64_r64(RAX, RAX);
                    gp_miss_jumps.push(buf.jcc_rel32(cc::Z));

                    // Write big-endian bytes to *gather_pipe_ptr without mutating R11.
                    buf.mov_r32_r32(RDX, R11);
                    match width {
                        1 => buf.str_r8_mem(RDX, RAX, 0),
                        2 => {
                            buf.bswap_r32(RDX);
                            buf.shift_r32_imm(ShiftOp::Shr, RDX, 16);
                            buf.str_r16_mem(RDX, RAX, 0);
                        }
                        4 => {
                            buf.bswap_r32(RDX);
                            buf.str_r32_mem(RDX, RAX, 0);
                        }
                        _ => unreachable!(),
                    }
                    buf.alu_r64_imm32(AluOp::Add, RAX, width as i32);
                    buf.str_r64_mem(RAX, RCX, 0);
                    buf.ldr_r64_mem(RDX, RBX, abi.ctx_gather_pipe_base as i32);
                    buf.alu_r64_mem(AluOp::Sub, RAX, RDX, 0);
                    buf.alu_r64_imm32(AluOp::Cmp, RAX, 32);
                    let j_done = buf.jcc_rel32(cc::B);

                    // Cold flush path (cursor - base >= 32): sync context out/in so a
                    // flush callback inspecting `ctx` sees fresh state and preserves `R10, R11, XMM3..XMM15`.
                    // Entry RSP % 16 == 8, so sub 136 aligns RSP % 16 == 0.
                    buf.alu_r64_imm32(AluOp::Sub, RSP, 136);
                    buf.str_r64_mem(R10, RSP, 0);
                    buf.str_r64_mem(R11, RSP, 8);
                    for i in 0..VFP_SLOTS as u8 {
                        buf.movsd_store(RSP, 16 + (i as i32) * 8, VFP_BASE_XMM + i);
                    }
                    buf.call_to(sync_out);
                    buf.mov_r64_r64(RDI, RBX);
                    emit_restore_host_mxcsr_for(buf, abi);
                    buf.call_mem64(RBX, abi.fn_gather_pipe_flush as i32);
                    buf.call_to(sync_in);
                    emit_sync_mxcsr_from_fpscr_for(buf, abi);
                    for i in 0..VFP_SLOTS as u8 {
                        buf.movsd_load(VFP_BASE_XMM + i, RSP, 16 + (i as i32) * 8);
                    }
                    buf.ldr_r64_mem(R10, RSP, 0);
                    buf.ldr_r64_mem(R11, RSP, 8);
                    buf.alu_r64_imm32(AluOp::Add, RSP, 136);

                    let done_pos = buf.pos();
                    buf.patch_rel32(j_done, done_pos);
                    buf.ret();

                    let check_pt_pos = buf.pos();
                    for j in gp_miss_jumps {
                        buf.patch_rel32(j, check_pt_pos);
                    }

                    if ppc_pt {
                        // Inline PageTable fast-hit for ColdPageGroup stores straddling a 4 KiB boundary.
                        // Placed after gather-pipe check so GX writes pay zero extra loads; shares `done_pos`.
                        let mut pt_slow_jumps = Vec::with_capacity(3);
                        buf.ldr_r64_mem(RDX, RBX, abi.ctx_write_pages as i32);
                        buf.test_r64_r64(RDX, RDX);
                        pt_slow_jumps.push(buf.jcc_rel32(cc::Z));
                        buf.mov_r32_r32(RAX, R10);
                        and_eax_imm32(buf, 0xFFF);
                        if width > 1 {
                            cmp_eax_imm32(buf, 0x1000 - (width as u32));
                            pt_slow_jumps.push(buf.jcc_rel32(cc::A));
                        }
                        buf.mov_r32_r32(RCX, R10);
                        buf.shift_r32_imm(ShiftOp::Shr, RCX, 12);
                        buf.ldr_r64_sib(RCX, RDX, RCX, 8, 0);
                        buf.test_r64_r64(RCX, RCX);
                        pt_slow_jumps.push(buf.jcc_rel32(cc::Z));
                        buf.mov_r32_r32(RDX, R11);
                        match width {
                            1 => buf.str_r8_sib(RDX, RCX, RAX, 1, 0),
                            2 => {
                                buf.bswap_r32(RDX);
                                buf.shift_r32_imm(ShiftOp::Shr, RDX, 16);
                                buf.str_r16_sib(RDX, RCX, RAX, 1, 0);
                            }
                            4 => {
                                buf.bswap_r32(RDX);
                                buf.str_r32_sib(RDX, RCX, RAX, 1, 0);
                            }
                            _ => unreachable!(),
                        }
                        buf.jmp_to(done_pos);
                        let slow_pos = buf.pos();
                        for j in pt_slow_jumps {
                            buf.patch_rel32(j, slow_pos);
                        }
                    }
                }
            }
            if memory_mode == MemoryMode::FaultFastmem {
                if let Some(width) = gp_width {
                    // Inline RAM-range fast hit for backpatched mixed RAM+MMIO writes.
                    let mut miss_jumps = Vec::with_capacity(5);
                    buf.test_r64_r64(R12, R12);
                    miss_jumps.push(buf.jcc_rel32(cc::Z));
                    let mut hit_jumps = Vec::with_capacity(4);
                    for slot in 0..4usize {
                        let off = abi.fastmem_ram_ranges as i32 + (slot as i32) * 8;
                        buf.ldr_r32_mem(RCX, RBX, off + 4);
                        buf.test_r32_r32(RCX, RCX);
                        miss_jumps.push(buf.jcc_rel32(cc::Z));
                        let skip_slot = if width > 1 {
                            buf.alu_r32_imm32(AluOp::Sub, RCX, (width - 1) as i32);
                            Some(buf.jcc_rel32(cc::BE))
                        } else {
                            None
                        };
                        buf.mov_r32_r32(RAX, R10);
                        buf.alu_r32_mem(AluOp::Sub, RAX, RBX, off);
                        buf.alu_r32_r32(AluOp::Cmp, RAX, RCX);
                        hit_jumps.push(buf.jcc_rel32(cc::B));
                        if let Some(j_skip) = skip_slot {
                            let next = buf.pos();
                            buf.patch_rel32(j_skip, next);
                        }
                    }
                    miss_jumps.push(buf.jmp_rel32());
                    let hit_pos = buf.pos();
                    for j in hit_jumps {
                        buf.patch_rel32(j, hit_pos);
                    }
                    buf.mov_r32_r32(R10, R10);
                    buf.mov_r32_r32(RDX, R11);
                    match (width, abi.guest_arch == GuestArch::Ppc32) {
                        (1, _) => buf.str_r8_sib(RDX, R12, R10, 1, 0),
                        (2, true) => {
                            buf.bswap_r32(RDX);
                            buf.shift_r32_imm(ShiftOp::Shr, RDX, 16);
                            buf.str_r16_sib(RDX, R12, R10, 1, 0);
                        }
                        (2, false) => buf.str_r16_sib(RDX, R12, R10, 1, 0),
                        (4, true) => {
                            buf.bswap_r32(RDX);
                            buf.str_r32_sib(RDX, R12, R10, 1, 0);
                        }
                        (4, false) => buf.str_r32_sib(RDX, R12, R10, 1, 0),
                        _ => unreachable!(),
                    }
                    buf.ret();
                    let slow_pos = buf.pos();
                    for j in miss_jumps {
                        buf.patch_rel32(j, slow_pos);
                    }
                }
            }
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
                emit_restore_host_mxcsr_for(buf, abi);
            }
            buf.call_mem64(RBX, fn_off as i32);
            buf.call_to(sync_in);
            if use_host_mxcsr {
                emit_sync_mxcsr_from_fpscr_for(buf, abi);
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
    let slow_write8 = emit_slow_write(buf, abi.fn_slow_write8, true, Some(1));
    let slow_write16 = emit_slow_write(buf, abi.fn_slow_write16, true, Some(2));
    let slow_write32 = emit_slow_write(buf, abi.fn_slow_write32, true, Some(4));

    // 6. Indirect call & indirect jump (uses 8192-slot direct-mapped icache; preserves RDI/RSI/RBP/R13/R8/R9)
    let indirect_call = buf.pos();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
    let indirect_jump = buf.pos();
    buf.ldr_r32_mem(RAX, RBX, abi.pc_offset as i32);
    if abi.has_thumb {
        buf.ldr_u8_mem(RCX, RBX, abi.ctx_thumb as i32);
        buf.alu_r32_r32(AluOp::Or, RAX, RCX); // eax = key (zero-extended in rax)
    } else {
        buf.alu_r32_imm32(AluOp::And, RAX, !3u32 as i32);
    }
    buf.mov_r32_imm32(RDX, 0x9E37_79B1);
    buf.imul_r32_r32(RDX, RAX);
    buf.shift_r32_imm(ShiftOp::Shr, RDX, 19);
    buf.shift_r32_imm(ShiftOp::Shl, RDX, 4); // 16 bytes/slot
    buf.ldr_r64_mem(RCX, RBX, abi.icache_ptr as i32);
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
    emit_restore_host_mxcsr_for(buf, abi);
    buf.call_mem64(RBX, abi.fn_lookup_body as i32);
    buf.str_r64_mem(RAX, RSP, 0);
    buf.call_to(sync_in);
    emit_sync_mxcsr_from_fpscr_for(buf, abi);
    buf.ldr_r64_mem(R11, RSP, 0);
    buf.alu_r64_imm32(AluOp::Add, RSP, 16);
    buf.test_r64_r64(R11, R11);
    let j_unw2 = buf.jcc_rel32(cc::Z);
    buf.jmp_r64(R11);

    let unwind_pos = buf.pos();
    buf.patch_rel32(j_unw1, unwind_pos);
    buf.patch_rel32(j_unw2, unwind_pos);
    buf.str_imm32_mem(RBX, abi.ctx_exit as i32, EXIT_UNWIND);
    buf.alu_r64_imm32(AluOp::Add, RSP, 8);
    buf.ret();

    // 7. Interpret stub (input: r10d = addr, r11d = op)
    let interpret = emit_slow_write(buf, abi.fn_interpret, true, None);

    // 8. Media parallel helper stub (input: eax = packed, r10d = a, r11d = b -> eax = res;
    //    preserves RDI, RSI, RBP, R13, R8, R9, XMM3..XMM15 via sync_out/sync_in + stack spill)
    let media_parallel = if abi.fn_media_parallel != 0 {
        let start = buf.pos();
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
        emit_restore_host_mxcsr_for(buf, abi);
        buf.call_mem64(RBX, abi.fn_media_parallel as i32);
        buf.str_r32_mem(RAX, RSP, 0);
        buf.call_to(sync_in);
        emit_sync_mxcsr_from_fpscr_for(buf, abi);
        for i in 0..VFP_SLOTS as u8 {
            buf.movsd_load(VFP_BASE_XMM + i, RSP, 16 + (i as i32) * 8);
        }
        buf.ldr_r32_mem(RAX, RSP, 0);
        buf.alu_r64_imm32(AluOp::Add, RSP, 128);
        buf.alu_r64_imm32(AluOp::Add, RSP, 8);
        buf.ret();
        start
    } else {
        0
    };

    // 9. VFP vector & float-to-int helper stubs (input: r10d = packed)
    let vfp_vector = if abi.fn_vfp_vector != 0 {
        emit_slow_write(buf, abi.fn_vfp_vector, false, None)
    } else {
        0
    };
    let vfp_to_int = if abi.fn_vfp_to_int != 0 {
        emit_slow_write(buf, abi.fn_vfp_to_int, true, None)
    } else {
        0
    };

    // 9b. PPC32 helper stub (input: r10d = arg0, r11d = arg1, eax = packed_imm).
    //     Caller flushes GPR and FP caches before invoking.
    let ppc_helper = if abi.fn_ppc_helper != 0 {
        let start = buf.pos();
        buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
        buf.alu_r64_imm32(AluOp::Sub, RSP, 32);
        buf.str_r32_mem(RAX, RSP, 0);
        buf.str_r32_mem(R10, RSP, 8);
        buf.str_r32_mem(R11, RSP, 16);
        buf.call_to(sync_out);
        buf.mov_r64_r64(RDI, RBX);
        buf.ldr_r32_mem(RSI, RSP, 8);
        buf.ldr_r32_mem(RDX, RSP, 16);
        buf.ldr_r32_mem(RCX, RSP, 0);
        emit_restore_host_mxcsr_for(buf, abi);
        buf.call_mem64(RBX, abi.fn_ppc_helper as i32);
        buf.call_to(sync_in);
        emit_sync_mxcsr_from_fpscr_for(buf, abi);
        buf.alu_r64_imm32(AluOp::Add, RSP, 32);
        buf.alu_r64_imm32(AluOp::Add, RSP, 8);
        buf.ret();
        start
    } else {
        0
    };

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
    if abi.has_thumb {
        buf.mov_r32_r32(RAX, RDX);
        buf.alu_r32_imm32(AluOp::And, RAX, 1);
        buf.str_r8_mem(RAX, RBX, abi.ctx_thumb as i32);
        buf.alu_r32_imm32(AluOp::And, RDX, !1u32 as i32);
    } else {
        buf.alu_r32_imm32(AluOp::And, RDX, !3u32 as i32);
    }
    buf.str_r32_mem(RDX, RBX, abi.pc_offset as i32);
    buf.str_imm32_mem(RBX, abi.ctx_exit as i32, EXIT_UNWIND);
    buf.alu_r64_imm32(AluOp::Add, RSP, 16);
    buf.ret();
    buf.patch_rel8(j_not_stale, buf.pos());
    buf.ret();

    // 12. FaultFastmem cold-stub backpatch trampoline.
    //     Entered via `call` (5 bytes) at the head of each cold fault stub (`[rsp]` = cold_slow_pc,
    //     `RSP % 16 == 8`). Saves all caller-saved GPRs, RFLAGS, and XMM0..15, calls
    //     `fault_backpatch_helper(cold_fault_pc, cold_slow_pc)`, restores everything, and returns
    //     into `cold_slow_pc`.
    let fault_backpatch = buf.pos();
    buf.pushfq();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 336);
    buf.str_r64_mem(RAX, RSP, 0);
    buf.str_r64_mem(RCX, RSP, 8);
    buf.str_r64_mem(RDX, RSP, 16);
    buf.str_r64_mem(RDI, RSP, 24);
    buf.str_r64_mem(RSI, RSP, 32);
    buf.str_r64_mem(R8, RSP, 40);
    buf.str_r64_mem(R9, RSP, 48);
    buf.str_r64_mem(R10, RSP, 56);
    buf.str_r64_mem(R11, RSP, 64);
    for xmm in 0..16u8 {
        buf.movups_store(RSP, 80 + (xmm as i32) * 16, xmm);
    }
    buf.ldr_r64_mem(RSI, RSP, 344);
    buf.lea_r64_mem(RDI, RSI, -5);
    emit_restore_host_mxcsr_for(buf, abi);
    buf.call_mem64(RBX, abi.fn_fault_backpatch as i32);
    emit_sync_mxcsr_from_fpscr_for(buf, abi);
    for xmm in 0..16u8 {
        buf.movups_load(xmm, RSP, 80 + (xmm as i32) * 16);
    }
    buf.ldr_r64_mem(RAX, RSP, 0);
    buf.ldr_r64_mem(RCX, RSP, 8);
    buf.ldr_r64_mem(RDX, RSP, 16);
    buf.ldr_r64_mem(RDI, RSP, 24);
    buf.ldr_r64_mem(RSI, RSP, 32);
    buf.ldr_r64_mem(R8, RSP, 40);
    buf.ldr_r64_mem(R9, RSP, 48);
    buf.ldr_r64_mem(R10, RSP, 56);
    buf.ldr_r64_mem(R11, RSP, 64);
    buf.alu_r64_imm32(AluOp::Add, RSP, 336);
    buf.popfq();
    buf.ret();

    // 13. Shared FaultFastmem slow-memory trampoline (shrinks each cold fault stub to 20 bytes).
    //     Entered from `.cold` tail via:
    //       call FaultBackpatch; push imm32(packed_desc); call FaultSlowMem; jmp resume_pos
    //     Entry: RSP % 16 == 0, [rsp+0] = ret_addr, [rsp+8] = packed_desc.
    let fault_slow_mem = buf.pos();
    buf.pushfq();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 200); // RSP % 16 == 0
    for &(reg, off) in &[
        (RAX, 0),
        (RCX, 8),
        (RDX, 16),
        (RBP, 40),
        (RSI, 48),
        (RDI, 56),
        (R8, 64),
        (R9, 72),
        (R10, 80),
        (R11, 88),
        (R13, 104),
    ] {
        buf.str_r64_mem(reg, RSP, off);
    }
    buf.movups_store(RSP, 128, 0);
    buf.movups_store(RSP, 144, 1);
    buf.movups_store(RSP, 160, 2);

    buf.ldr_r32_mem(RDX, RSP, 216);
    buf.str_r32_mem(RDX, RSP, 176);

    // Stage exact original 32-bit guest address into R10d.
    buf.mov_r32_r32(RCX, RDX);
    buf.alu_r32_imm32(AluOp::And, RCX, 15);
    buf.ldr_r64_sib(R10, RSP, RCX, 8, 0);
    buf.test_r32_imm32(RDX, 1 << 14);
    let j_no_r12 = buf.jcc_rel8(cc::Z);
    buf.alu_r64_r64(AluOp::Sub, R10, R12);
    buf.patch_rel8(j_no_r12, buf.pos());
    buf.mov_r32_r32(R10, R10);

    // Dispatch read vs write.
    buf.test_r32_imm32(RDX, 1 << 10);
    let j_is_write = buf.jcc_rel32(cc::NZ);

    // --- READ PATH ---
    buf.mov_r32_r32(RCX, RDX);
    buf.shift_r32_imm(ShiftOp::Shr, RCX, 8);
    buf.alu_r32_imm32(AluOp::And, RCX, 3);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 0);
    let j_r8 = buf.jcc_rel32(cc::E);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 1);
    let j_r16 = buf.jcc_rel32(cc::E);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 2);
    let j_r32 = buf.jcc_rel32(cc::E);

    // W64 read (GPR or f64).
    buf.call_to(slow_read32);
    buf.str_r32_mem(RAX, RSP, 184);
    buf.alu_r32_imm32(AluOp::Add, R10, 4);
    buf.call_to(slow_read32);
    buf.ldr_r32_mem(RCX, RSP, 184);
    buf.ldr_r32_mem(RDX, RSP, 176);
    buf.test_r32_imm32(RDX, 1 << 15);
    let j_r64_arm = buf.jcc_rel8(cc::Z);
    buf.shift_r64_imm(ShiftOp::Shl, RCX, 32);
    let j_r64_join = buf.jmp_rel8();
    buf.patch_rel8(j_r64_arm, buf.pos());
    buf.shift_r64_imm(ShiftOp::Shl, RAX, 32);
    buf.patch_rel8(j_r64_join, buf.pos());
    buf.alu_r64_r64(AluOp::Or, RAX, RCX);
    buf.test_r32_imm32(RDX, 1 << 13);
    let j_r64_noswap = buf.jcc_rel8(cc::Z);
    buf.bswap_r64(RAX);
    buf.patch_rel8(j_r64_noswap, buf.pos());
    let j_read_done_64 = buf.jmp_rel32();

    // W8 read (always GPR).
    buf.patch_rel32(j_r8, buf.pos());
    buf.call_to(slow_read8);
    buf.ldr_r32_mem(RDX, RSP, 176);
    buf.test_r32_imm32(RDX, 1 << 12);
    let j_r8_done = buf.jcc_rel8(cc::Z);
    buf.movsx_r32_r8(RAX, RAX);
    buf.patch_rel8(j_r8_done, buf.pos());
    let j_read_done_8 = buf.jmp_rel32();

    // W16 read (always GPR).
    buf.patch_rel32(j_r16, buf.pos());
    buf.call_to(slow_read16);
    buf.ldr_r32_mem(RDX, RSP, 176);
    buf.test_r32_imm32(RDX, 1 << 13);
    let j_r16_noswap = buf.jcc_rel8(cc::Z);
    buf.bswap_r32(RAX);
    buf.shift_r32_imm(ShiftOp::Shr, RAX, 16);
    buf.patch_rel8(j_r16_noswap, buf.pos());
    buf.test_r32_imm32(RDX, 1 << 12);
    let j_r16_done = buf.jcc_rel8(cc::Z);
    buf.movsx_r32_r16(RAX, RAX);
    buf.patch_rel8(j_r16_done, buf.pos());
    let j_read_done_16 = buf.jmp_rel32();

    // W32 read (GPR or f32).
    buf.patch_rel32(j_r32, buf.pos());
    buf.call_to(slow_read32);
    buf.ldr_r32_mem(RDX, RSP, 176);
    buf.test_r32_imm32(RDX, 1 << 13);
    let j_r32_noswap = buf.jcc_rel8(cc::Z);
    buf.bswap_r32(RAX);
    buf.patch_rel8(j_r32_noswap, buf.pos());

    let read_store_pos = buf.pos();
    buf.patch_rel32(j_read_done_64, read_store_pos);
    buf.patch_rel32(j_read_done_8, read_store_pos);
    buf.patch_rel32(j_read_done_16, read_store_pos);
    buf.test_r32_imm32(RDX, 1 << 11);
    let j_read_fp = buf.jcc_rel8(cc::NZ);
    buf.mov_r32_r32(RCX, RDX);
    buf.shift_r32_imm(ShiftOp::Shr, RCX, 4);
    buf.alu_r32_imm32(AluOp::And, RCX, 15);
    buf.str_r64_sib(RAX, RSP, RCX, 8, 0);
    let j_restore_r = buf.jmp_rel32();

    buf.patch_rel8(j_read_fp, buf.pos());
    buf.str_r64_mem(RAX, RSP, 128);
    buf.str_imm32_mem(RSP, 136, 0);
    buf.str_imm32_mem(RSP, 140, 0);
    let j_restore_rfp = buf.jmp_rel32();

    // --- WRITE PATH ---
    buf.patch_rel32(j_is_write, buf.pos());
    buf.mov_r32_r32(RCX, RDX);
    buf.shift_r32_imm(ShiftOp::Shr, RCX, 4);
    buf.alu_r32_imm32(AluOp::And, RCX, 15);
    buf.test_r32_imm32(RDX, 1 << 11);
    let j_w_fp = buf.jcc_rel8(cc::NZ);
    buf.ldr_r64_sib(R11, RSP, RCX, 8, 0);
    let j_w_val_ready = buf.jmp_rel32();

    buf.patch_rel8(j_w_fp, buf.pos());
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 3);
    let j_w_xmm_hi = buf.jcc_rel8(cc::AE);
    buf.shift_r32_imm(ShiftOp::Shl, RCX, 4);
    buf.ldr_r64_sib(R11, RSP, RCX, 1, 128);
    let j_w_fp_ready = buf.jmp_rel32();

    buf.patch_rel8(j_w_xmm_hi, buf.pos());
    buf.alu_r64_imm32(AluOp::Sub, RSP, 208);
    for x in 3..16u8 {
        buf.movups_store(RSP, ((x - 3) as i32) * 16, x);
    }
    buf.alu_r32_imm32(AluOp::Sub, RCX, 3);
    buf.shift_r32_imm(ShiftOp::Shl, RCX, 4);
    buf.ldr_r64_sib(R11, RSP, RCX, 1, 0);
    buf.alu_r64_imm32(AluOp::Add, RSP, 208);

    let w_val_ready_pos = buf.pos();
    buf.patch_rel32(j_w_val_ready, w_val_ready_pos);
    buf.patch_rel32(j_w_fp_ready, w_val_ready_pos);

    buf.mov_r32_r32(RCX, RDX);
    buf.shift_r32_imm(ShiftOp::Shr, RCX, 8);
    buf.alu_r32_imm32(AluOp::And, RCX, 3);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 0);
    let j_w8 = buf.jcc_rel32(cc::E);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 1);
    let j_w16 = buf.jcc_rel32(cc::E);
    buf.alu_r32_imm32(AluOp::Cmp, RCX, 2);
    let j_w32 = buf.jcc_rel32(cc::E);

    // W64 write (GPR or f64).
    buf.test_r32_imm32(RDX, 1 << 16);
    let j_w64_pre = buf.jcc_rel8(cc::NZ);
    buf.test_r32_imm32(RDX, 1 << 13);
    let j_w64_noswap = buf.jcc_rel8(cc::Z);
    buf.bswap_r64(R11);
    buf.patch_rel8(j_w64_noswap, buf.pos());
    let j_w64_order = buf.jmp_rel8();
    buf.patch_rel8(j_w64_pre, buf.pos());
    buf.test_r32_imm32(RDX, 1 << 15);
    let j_w64_arm = buf.jcc_rel8(cc::Z);
    buf.bswap_r64(R11);
    buf.patch_rel8(j_w64_arm, buf.pos());
    buf.patch_rel8(j_w64_order, buf.pos());
    buf.test_r32_imm32(RDX, 1 << 15);
    let j_w64_no_ror = buf.jcc_rel8(cc::Z);
    buf.shift_r64_imm(ShiftOp::Ror, R11, 32);
    buf.patch_rel8(j_w64_no_ror, buf.pos());
    buf.call_to(slow_write32);
    buf.alu_r32_imm32(AluOp::Add, R10, 4);
    buf.shift_r64_imm(ShiftOp::Shr, R11, 32);
    buf.call_to(slow_write32);
    let j_restore_w64 = buf.jmp_rel32();

    // W8 write.
    buf.patch_rel32(j_w8, buf.pos());
    buf.call_to(slow_write8);
    let j_restore_w8 = buf.jmp_rel32();

    // W16 write.
    buf.patch_rel32(j_w16, buf.pos());
    buf.test_r32_imm32(RDX, 1 << 16);
    let j_w16_pre = buf.jcc_rel8(cc::NZ);
    buf.test_r32_imm32(RDX, 1 << 13);
    let j_w16_noswap = buf.jcc_rel8(cc::Z);
    buf.bswap_r32(R11);
    buf.shift_r32_imm(ShiftOp::Shr, R11, 16);
    buf.patch_rel8(j_w16_noswap, buf.pos());
    let j_w16_call = buf.jmp_rel8();
    buf.patch_rel8(j_w16_pre, buf.pos());
    buf.test_r32_imm32(RDX, 1 << 15);
    let j_w16_arm = buf.jcc_rel8(cc::Z);
    buf.bswap_r32(R11);
    buf.shift_r32_imm(ShiftOp::Shr, R11, 16);
    buf.patch_rel8(j_w16_arm, buf.pos());
    buf.patch_rel8(j_w16_call, buf.pos());
    buf.call_to(slow_write16);
    let j_restore_w16 = buf.jmp_rel32();

    // W32 write (GPR or f32).
    buf.patch_rel32(j_w32, buf.pos());
    buf.test_r32_imm32(RDX, 1 << 16);
    let j_w32_pre = buf.jcc_rel8(cc::NZ);
    buf.test_r32_imm32(RDX, 1 << 13);
    let j_w32_noswap = buf.jcc_rel8(cc::Z);
    buf.bswap_r32(R11);
    buf.patch_rel8(j_w32_noswap, buf.pos());
    let j_w32_call = buf.jmp_rel8();
    buf.patch_rel8(j_w32_pre, buf.pos());
    buf.test_r32_imm32(RDX, 1 << 15);
    let j_w32_arm = buf.jcc_rel8(cc::Z);
    buf.bswap_r32(R11);
    buf.patch_rel8(j_w32_arm, buf.pos());
    buf.patch_rel8(j_w32_call, buf.pos());
    buf.call_to(slow_write32);

    let restore_pos = buf.pos();
    for j in [
        j_restore_r,
        j_restore_rfp,
        j_restore_w64,
        j_restore_w8,
        j_restore_w16,
    ] {
        buf.patch_rel32(j, restore_pos);
    }
    buf.movups_load(0, RSP, 128);
    buf.movups_load(1, RSP, 144);
    buf.movups_load(2, RSP, 160);
    for &(reg, off) in &[
        (RAX, 0),
        (RCX, 8),
        (RDX, 16),
        (RSI, 48),
        (RDI, 56),
        (R8, 64),
        (R9, 72),
        (R10, 80),
        (R11, 88),
    ] {
        buf.ldr_r64_mem(reg, RSP, off);
    }
    // 32-bit loads preserve ARM32 audit invariant on pinned EBP / R13D;
    // PPC32 / generic modes restore full 64-bit registers.
    if abi.guest_arch == GuestArch::Arm32 {
        buf.ldr_r32_mem(RBP, RSP, 40);
        buf.ldr_r32_mem(R13, RSP, 104);
    } else {
        buf.ldr_r64_mem(RBP, RSP, 40);
        buf.ldr_r64_mem(R13, RSP, 104);
    }
    buf.alu_r64_imm32(AluOp::Add, RSP, 200);
    buf.popfq();
    buf.ret_imm16(8);

    // 14. PPC32 quantized paired-single stubs (`PsqLoadQuant` / `PsqStoreQuant`).
    //     Only emitted for PPC32 so ARM32 stub layout stays unchanged.
    let (psq_load_quant, psq_store_quant) = if abi.guest_arch == GuestArch::Ppc32 {
        let emit_psq_read_elem = |buf: &mut X64Buf, elem_w: u8, signed: bool| {
            if let MemoryMode::Fastmem { mask } = memory_mode {
                buf.mov_r32_r32(RAX, R10);
                if let Some(m) = mask {
                    buf.alu_r32_imm32(AluOp::And, RAX, m as i32);
                }
                match (elem_w, signed) {
                    (1, false) => buf.ldr_u8_sib(RAX, R12, RAX, 1, 0),
                    (1, true) => buf.ldr_s8_sib(RAX, R12, RAX, 1, 0),
                    (2, false) => {
                        buf.ldr_u16_sib(RAX, R12, RAX, 1, 0);
                        buf.bswap_r32(RAX);
                        buf.shift_r32_imm(ShiftOp::Shr, RAX, 16);
                    }
                    (2, true) => {
                        buf.ldr_u16_sib(RAX, R12, RAX, 1, 0);
                        buf.bswap_r32(RAX);
                        buf.shift_r32_imm(ShiftOp::Sar, RAX, 16);
                    }
                    (4, _) => {
                        buf.ldr_r32_sib(RAX, R12, RAX, 1, 0);
                        buf.bswap_r32(RAX);
                    }
                    _ => unreachable!(),
                }
            } else {
                match (elem_w, signed) {
                    (1, false) => buf.call_to(slow_read8),
                    (1, true) => {
                        buf.call_to(slow_read8);
                        buf.movsx_r32_r8(RAX, RAX);
                    }
                    (2, false) => {
                        buf.call_to(slow_read16);
                    }
                    (2, true) => {
                        buf.call_to(slow_read16);
                        buf.movsx_r32_r16(RAX, RAX);
                    }
                    (4, _) => {
                        buf.call_to(slow_read32);
                    }
                    _ => unreachable!(),
                }
            }
        };

        // PsqLoadQuant: in r10d=ea, r11d=gqr, eax=w(0|1); out xmm0=ps0(f64), xmm1=ps1(f64).
        // Frame: entry RSP%16==8 -> sub 24 -> RSP%16==0.
        //   [rsp+0]: w (u32), [rsp+4]: saved ea (u32), [rsp+8]: ps0 (f64), [rsp+16]: dequant (f64).
        let load_start = buf.pos();
        buf.alu_r64_imm32(AluOp::Sub, RSP, 24);
        buf.str_r32_mem(RAX, RSP, 0);
        buf.str_r32_mem(R10, RSP, 4);
        buf.mov_r32_r32(RCX, R11);
        buf.shift_r32_imm(ShiftOp::Shr, RCX, 24);
        buf.shift_r32_imm(ShiftOp::Shl, RCX, 26);
        buf.shift_r32_imm(ShiftOp::Sar, RCX, 26);
        buf.mov_r32_imm32(RDX, 1023);
        buf.alu_r32_r32(AluOp::Sub, RDX, RCX);
        buf.shift_r64_imm(ShiftOp::Shl, RDX, 52);
        buf.str_r64_mem(RDX, RSP, 16);
        buf.mov_r32_r32(RCX, R11);
        buf.shift_r32_imm(ShiftOp::Shr, RCX, 16);
        buf.alu_r32_imm32(AluOp::And, RCX, 7);

        let mut j_ld_done = Vec::with_capacity(5);
        for &(ty, elem_w, signed) in &[(0u32, 4u8, false), (4, 1, false), (5, 2, false), (6, 1, true), (7, 2, true)] {
            buf.alu_r32_imm32(AluOp::Cmp, RCX, ty as i32);
            let j_skip = buf.jcc_rel32(cc::NE);
            emit_psq_read_elem(buf, elem_w, signed);
            if ty == 0 {
                buf.movd_xmm_r32(0, RAX);
                buf.cvtss2sd(0, 0);
            } else {
                buf.movsd_load(2, RSP, 16);
                buf.cvtsi2sd_r32(0, RAX);
                buf.mulsd(0, 2);
                buf.cvtsd2ss(0, 0);
                buf.cvtss2sd(0, 0);
            }
            buf.movsd_store(RSP, 8, 0);
            buf.ldr_r32_mem(RCX, RSP, 0);
            buf.test_r32_r32(RCX, RCX);
            let j_w1 = buf.jcc_rel8(cc::NZ);
            buf.alu_r32_imm32(AluOp::Add, R10, elem_w as i32);
            emit_psq_read_elem(buf, elem_w, signed);
            if ty == 0 {
                buf.movd_xmm_r32(1, RAX);
                buf.cvtss2sd(1, 1);
            } else {
                buf.movsd_load(2, RSP, 16);
                buf.cvtsi2sd_r32(1, RAX);
                buf.mulsd(1, 2);
                buf.cvtsd2ss(1, 1);
                buf.cvtss2sd(1, 1);
            }
            buf.movsd_load(0, RSP, 8);
            let j_w_done = buf.jmp_rel8();
            buf.patch_rel8(j_w1, buf.pos());
            buf.mov_r64_imm64(RAX, 0x3FF0_0000_0000_0000);
            buf.movq_xmm_r64(1, RAX);
            buf.patch_rel8(j_w_done, buf.pos());
            j_ld_done.push(buf.jmp_rel32());
            buf.patch_rel32(j_skip, buf.pos());
        }
        // Types 1, 2, 3 -> (0.0, if w { 1.0 } else { 0.0 })
        buf.xorpd(0, 0);
        buf.xorpd(1, 1);
        buf.ldr_r32_mem(RCX, RSP, 0);
        buf.test_r32_r32(RCX, RCX);
        let j_ld_z = buf.jcc_rel8(cc::Z);
        buf.mov_r64_imm64(RAX, 0x3FF0_0000_0000_0000);
        buf.movq_xmm_r64(1, RAX);
        buf.patch_rel8(j_ld_z, buf.pos());

        let ld_end = buf.pos();
        for j in j_ld_done {
            buf.patch_rel32(j, ld_end);
        }
        buf.ldr_r32_mem(R10, RSP, 4);
        buf.alu_r64_imm32(AluOp::Add, RSP, 24);
        buf.ret();

        // PsqStoreQuant: in r10d=ea, r11d=gqr, eax=w(0|1), xmm0=ps0(f64), xmm1=ps1(f64).
        // Frame: entry RSP%16==8 -> sub 40 -> RSP%16==0.
        //   [rsp+0]: w, [rsp+4]: saved ea, [rsp+8]: saved gqr(r11), [rsp+16]: scale(f64), [rsp+24]: ps1(f64).
        let emit_psq_write_elem = |buf: &mut X64Buf, elem_w: u8| {
            if let MemoryMode::Fastmem { mask } = memory_mode {
                buf.mov_r32_r32(RCX, R10);
                if let Some(m) = mask {
                    buf.alu_r32_imm32(AluOp::And, RCX, m as i32);
                }
                match elem_w {
                    1 => buf.str_r8_sib(RAX, R12, RCX, 1, 0),
                    2 => {
                        buf.bswap_r32(RAX);
                        buf.shift_r32_imm(ShiftOp::Shr, RAX, 16);
                        buf.str_r16_sib(RAX, R12, RCX, 1, 0);
                    }
                    4 => {
                        buf.bswap_r32(RAX);
                        buf.str_r32_sib(RAX, R12, RCX, 1, 0);
                    }
                    _ => unreachable!(),
                }
            } else {
                buf.str_r32_mem(R11, RSP, 8);
                buf.mov_r32_r32(R11, RAX);
                match elem_w {
                    1 => buf.call_to(slow_write8),
                    2 => buf.call_to(slow_write16),
                    4 => buf.call_to(slow_write32),
                    _ => unreachable!(),
                }
                buf.ldr_r32_mem(R11, RSP, 8);
            }
        };
        let emit_quant_clamp = |buf: &mut X64Buf, val_xmm: u8, min_i: i32, max_i: i32| {
            buf.movsd_load(2, RSP, 16);
            buf.mulsd(val_xmm, 2);
            buf.ucomisd(val_xmm, val_xmm);
            let j_nan = buf.jcc_rel8(cc::P);
            buf.mov_r64_imm64(RAX, (min_i as f64).to_bits());
            buf.movq_xmm_r64(2, RAX);
            buf.maxsd(val_xmm, 2);
            buf.mov_r64_imm64(RAX, (max_i as f64).to_bits());
            buf.movq_xmm_r64(2, RAX);
            buf.minsd(val_xmm, 2);
            buf.cvttsd2si_r32(RAX, val_xmm);
            let j_ok = buf.jmp_rel8();
            buf.patch_rel8(j_nan, buf.pos());
            buf.mov_r32_imm32(RAX, 0);
            buf.patch_rel8(j_ok, buf.pos());
        };

        let store_start = buf.pos();
        buf.alu_r64_imm32(AluOp::Sub, RSP, 40);
        buf.str_r32_mem(RAX, RSP, 0);
        buf.str_r32_mem(R10, RSP, 4);
        buf.movsd_store(RSP, 24, 1);
        buf.mov_r32_r32(RCX, R11);
        buf.shift_r32_imm(ShiftOp::Shr, RCX, 8);
        buf.shift_r32_imm(ShiftOp::Shl, RCX, 26);
        buf.shift_r32_imm(ShiftOp::Sar, RCX, 26);
        buf.mov_r32_imm32(RDX, 1023);
        buf.alu_r32_r32(AluOp::Add, RDX, RCX);
        buf.shift_r64_imm(ShiftOp::Shl, RDX, 52);
        buf.str_r64_mem(RDX, RSP, 16);
        buf.mov_r32_r32(RCX, R11);
        buf.alu_r32_imm32(AluOp::And, RCX, 7);

        let mut j_st_done = Vec::with_capacity(5);
        // Type 0 (defensive: f64->f32 + write32_be).
        buf.alu_r32_imm32(AluOp::Cmp, RCX, 0);
        let j_st0_skip = buf.jcc_rel32(cc::NE);
        buf.cvtsd2ss(0, 0);
        buf.movd_r32_xmm(RAX, 0);
        emit_psq_write_elem(buf, 4);
        buf.ldr_r32_mem(RCX, RSP, 0);
        buf.test_r32_r32(RCX, RCX);
        let j_st0_w1 = buf.jcc_rel8(cc::NZ);
        buf.alu_r32_imm32(AluOp::Add, R10, 4);
        buf.movsd_load(1, RSP, 24);
        buf.cvtsd2ss(1, 1);
        buf.movd_r32_xmm(RAX, 1);
        emit_psq_write_elem(buf, 4);
        buf.patch_rel8(j_st0_w1, buf.pos());
        j_st_done.push(buf.jmp_rel32());
        buf.patch_rel32(j_st0_skip, buf.pos());

        for &(ty, elem_w, min_i, max_i) in &[
            (4u32, 1u8, 0i32, 255i32),
            (5, 2, 0, 65535),
            (6, 1, -128, 127),
            (7, 2, -32768, 32767),
        ] {
            buf.alu_r32_imm32(AluOp::Cmp, RCX, ty as i32);
            let j_skip = buf.jcc_rel32(cc::NE);
            emit_quant_clamp(buf, 0, min_i, max_i);
            emit_psq_write_elem(buf, elem_w);
            buf.ldr_r32_mem(RCX, RSP, 0);
            buf.test_r32_r32(RCX, RCX);
            let j_w1 = buf.jcc_rel32(cc::NZ);
            buf.alu_r32_imm32(AluOp::Add, R10, elem_w as i32);
            buf.movsd_load(1, RSP, 24);
            emit_quant_clamp(buf, 1, min_i, max_i);
            emit_psq_write_elem(buf, elem_w);
            buf.patch_rel32(j_w1, buf.pos());
            j_st_done.push(buf.jmp_rel32());
            buf.patch_rel32(j_skip, buf.pos());
        }

        let st_end = buf.pos();
        for j in j_st_done {
            buf.patch_rel32(j, st_end);
        }
        buf.ldr_r32_mem(R10, RSP, 4);
        buf.alu_r64_imm32(AluOp::Add, RSP, 40);
        buf.ret();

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
        vfp_to_int,
        ppc_helper,
        shift_lsl_c,
        shift_lsr_c,
        shift_asr_c,
        shift_ror_c,
        stale_check,
        fault_backpatch,
        fault_slow_mem,
        psq_load_quant,
        psq_store_quant,
    }
}

pub(crate) fn emit_override_wrapper(
    buf: &mut X64Buf,
    ovr_idx: usize,
    raw_body_byte_offset: u32,
    f_key: u32,
) -> (usize, usize, Vec<Reloc>) {
    emit_override_wrapper_for(buf, ovr_idx, raw_body_byte_offset, f_key, ContextOffsets::ARM32)
}

pub(crate) fn emit_override_wrapper_for(
    buf: &mut X64Buf,
    ovr_idx: usize,
    raw_body_byte_offset: u32,
    f_key: u32,
    abi: ContextOffsets,
) -> (usize, usize, Vec<Reloc>) {
    let mut relocs = Vec::new();
    let prologue = buf.pos();
    buf.alu_r64_imm32(AluOp::Sub, RSP, 8);
    let body = buf.pos();

    buf.ldr_r64_mem(RAX, RBX, (abi.overrides_base + (ovr_idx as u16) * 8) as i32);
    buf.test_r64_r64(RAX, RAX);
    let j_null = buf.jcc_rel32(cc::Z);

    let s1 = buf.call_rel32();
    relocs.push(Reloc { local_disp_pos: s1 as u32, kind: RelocKind::StubCall(StubId::SyncOut) });

    // Record the callee entry PC (and thumb on ARM32) so hooks always observe the real entry PC
    // and we can reliably detect whether a hook returned without calling `call_original` or
    // manually redirecting control flow.
    let entry_pc = if abi.has_thumb { f_key & !1 } else { f_key & !3 };
    let entry_thumb = (f_key & 1) as u8;
    buf.str_imm32_mem(RBX, abi.pc_offset as i32, entry_pc);
    if abi.has_thumb {
        buf.str_imm8_mem(RBX, abi.ctx_thumb as i32, entry_thumb);
    }

    buf.mov_r64_r64(RDI, RBX);
    buf.ldr_r64_mem(RSI, RBX, abi.rx_base as i32);
    buf.mov_r32_imm32(RAX, raw_body_byte_offset);
    buf.alu_r64_r64(AluOp::Add, RSI, RAX);
    emit_restore_host_mxcsr_for(buf, abi);
    buf.call_mem64(RBX, (abi.overrides_base + (ovr_idx as u16) * 8) as i32);

    let s2 = buf.call_rel32();
    relocs.push(Reloc { local_disp_pos: s2 as u32, kind: RelocKind::StubCall(StubId::SyncIn) });
    emit_sync_mxcsr_from_fpscr_for(buf, abi);

    // If override left ctx.exit == 0 and did not update (pc[, thumb]) from entry key,
    // advance pc from lr (ARM32: ctx.r[14] with interworking; PPC32: ctx.lr at r0 + 33*4).
    buf.ldr_r32_mem(RAX, RBX, abi.ctx_exit as i32);
    buf.test_r32_r32(RAX, RAX);
    let j_skip_exit = buf.jcc_rel8(cc::NZ);
    buf.ldr_r32_mem(RAX, RBX, abi.pc_offset as i32);
    buf.alu_r32_imm32(AluOp::Cmp, RAX, entry_pc as i32);
    let j_skip_pc = buf.jcc_rel8(cc::NE);
    let j_skip_thumb = if abi.has_thumb {
        buf.ldr_u8_mem(RAX, RBX, abi.ctx_thumb as i32);
        buf.alu_r32_imm32(AluOp::Cmp, RAX, entry_thumb as i32);
        let j = buf.jcc_rel8(cc::NE);
        buf.ldr_r32_mem(RAX, RBX, (abi.ctx_r0 + 14 * 4) as i32);
        buf.mov_r32_r32(RCX, RAX);
        buf.alu_r32_imm32(AluOp::And, RCX, 1);
        buf.str_r8_mem(RCX, RBX, abi.ctx_thumb as i32);
        buf.shift_r32_imm(ShiftOp::Shl, RCX, 1);
        buf.alu_r32_imm32(AluOp::Or, RCX, !3u32 as i32);
        buf.alu_r32_r32(AluOp::And, RAX, RCX);
        buf.str_r32_mem(RAX, RBX, abi.pc_offset as i32);
        Some(j)
    } else {
        let lr_off = if abi.guest_arch == GuestArch::Ppc32 {
            abi.ctx_r0 + 33 * 4
        } else {
            abi.ctx_r0 + 14 * 4
        };
        buf.ldr_r32_mem(RAX, RBX, lr_off as i32);
        buf.alu_r32_imm32(AluOp::And, RAX, !3u32 as i32);
        buf.str_r32_mem(RAX, RBX, abi.pc_offset as i32);
        None
    };

    let done = buf.pos();
    buf.patch_rel8(j_skip_exit, done);
    buf.patch_rel8(j_skip_pc, done);
    if let Some(j) = j_skip_thumb {
        buf.patch_rel8(j, done);
    }

    buf.alu_r64_imm32(AluOp::Add, RSP, 8);
    buf.ret();

    // Null override slot fallback (e.g. modded `.code` without attached override):
    buf.patch_rel32(j_null, buf.pos());
    buf.ldr_r64_mem(RAX, RBX, abi.rx_base as i32);
    buf.mov_r32_imm32(RCX, raw_body_byte_offset);
    buf.alu_r64_r64(AluOp::Add, RAX, RCX);
    buf.jmp_r64(RAX);

    (prologue, body, relocs)
}

#[allow(dead_code)]
pub(crate) struct UnpatchedX64Fn {
    pub code: Vec<u8>,
    pub align: usize,
    pub entry_key: u32,
    pub entry_local: u32,
    pub labels: Vec<(u32, u32)>,
    pub spans: Vec<(u32, u32)>,
    pub fault_entries: Vec<(u32, u32)>,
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

