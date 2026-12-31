//! Stage 2 flat micro-IR verification, differential oracle (`Direct == Ir`),
//! seeded differential fuzzer, pure-lazy IR test, and 32-GPR backend suite.

#![cfg(all(not(target_os = "horizon"), any(target_arch = "x86_64", target_arch = "aarch64")))]

use std::ffi::c_void;
use std::io::Cursor;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use quench::backend::ir_a64::compile_ir_function_a64;
use quench::backend::ir_x64::compile_ir_function_x64;
use quench::binary::{Program, SeedSource, Segment};
use quench::ir::opt::{optimize_function, IrOptScratch};
use quench::ir::regalloc::RegCacheConfig;
use quench::ir::{
    verify_ir, AluOp, FlagMask, FusedAluOp, GuestReg, IrCond, IrFunction, IrOp, IrWidth,
    PageGroupInfo, NO_PAGE_GROUP,
};
use quench::{
    call_original, compile_program, Arm32Code, Arm32Context, Arm32Host, CodeReader,
    CompileOptions, CompiledImage, ExecContext, HostArch, LazyConfig,
    LoadedModule, MemoryMode, PluginState, CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM_MASKED,
    CACHE_FLAG_NO_BUDGET, CACHE_FLAG_NO_STALE, CACHE_FLAG_NO_VERIFY_RET, EXIT_BUDGET, EXIT_NONE,
    EXIT_SVC, EXIT_UNWIND,
};
#[cfg(target_pointer_width = "64")]
use quench::FastmemArena;

const PAGE_SIZE: usize = 0x1000;
const BASE: u32 = 0x0010_0000;
const OVERLAY_BASE: u32 = 0x0040_0000;
const RETURN: u32 = 0xFFFF_FFF0;
const HEAP: u32 = 0x0800_0000;
const HEAP_SIZE: usize = 0x4000;
const SLOW_BASE: u32 = 0x0600_0000;
const SLOW_SIZE: usize = 0x2000;
const STACK_BASE: u32 = 0x0FFF_C000;
const STACK_SIZE: usize = 0x4000;
const STACK_TOP: u32 = STACK_BASE + STACK_SIZE as u32;
const WRAP_BASE: u32 = 0xFFFF_FFE0;
const WRAP_SIZE: usize = 0x40; // covers 0xFFFF_FFE0..=0x0000_001F wrapping around 0
const MASKED_SIZE: usize = 0x4_0000;
const MASKED_MASK: u32 = (MASKED_SIZE - 1) as u32; // 0x3_FFFF

const AL: u32 = 14;
const EQ: u32 = 0;
const NE: u32 = 1;
const CS: u32 = 2;
const GE: u32 = 10;
const LT: u32 = 11;

const LSL: u32 = 0;
const LSR: u32 = 1;
const ASR: u32 = 2;
const ROR: u32 = 3;

const OP_AND: u32 = 0;
const OP_EOR: u32 = 1;
const OP_SUB: u32 = 2;
const OP_RSB: u32 = 3;
const OP_ADD: u32 = 4;
const OP_ADC: u32 = 5;
const OP_SBC: u32 = 6;
const OP_RSC: u32 = 7;
const OP_TST: u32 = 8;
const OP_TEQ: u32 = 9;
const OP_CMP: u32 = 10;
const OP_CMN: u32 = 11;
const OP_ORR: u32 = 12;
const OP_MOV: u32 = 13;
const OP_BIC: u32 = 14;
const OP_MVN: u32 = 15;

// ---------------------------------------------------------------------------
// ARM32 / Thumb-1 / VFPv2 Encoding Helpers
// ---------------------------------------------------------------------------

const fn dp_imm(cond: u32, op: u32, s: bool, rn: u32, rd: u32, imm8: u32, rot4: u32) -> u32 {
    (cond << 28)
        | (1 << 25)
        | (op << 21)
        | ((s as u32) << 20)
        | (rn << 16)
        | (rd << 12)
        | ((rot4 & 15) << 8)
        | (imm8 & 0xFF)
}

#[allow(clippy::too_many_arguments)]
const fn dp_reg_imm(
    cond: u32,
    op: u32,
    s: bool,
    rn: u32,
    rd: u32,
    rm: u32,
    st: u32,
    imm5: u32,
) -> u32 {
    (cond << 28)
        | (op << 21)
        | ((s as u32) << 20)
        | (rn << 16)
        | (rd << 12)
        | ((imm5 & 31) << 7)
        | ((st & 3) << 5)
        | (rm & 15)
}

#[allow(clippy::too_many_arguments)]
const fn dp_reg_reg(
    cond: u32,
    op: u32,
    s: bool,
    rn: u32,
    rd: u32,
    rm: u32,
    st: u32,
    rs: u32,
) -> u32 {
    (cond << 28)
        | (op << 21)
        | ((s as u32) << 20)
        | (rn << 16)
        | (rd << 12)
        | ((rs & 15) << 8)
        | ((st & 3) << 5)
        | 0x10
        | (rm & 15)
}

const fn b_cond(cond: u32, cur: u32, target: u32) -> u32 {
    let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
    (cond << 28) | 0x0A00_0000 | ((off as u32) & 0x00FF_FFFF)
}

const fn bl_cond(cond: u32, cur: u32, target: u32) -> u32 {
    let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
    (cond << 28) | 0x0B00_0000 | ((off as u32) & 0x00FF_FFFF)
}

const fn blx_thumb(cur: u32, target_thumb: u32) -> u32 {
    let diff = target_thumb.wrapping_sub(cur.wrapping_add(8)) as i32;
    let h = ((diff >> 1) & 1) as u32;
    let imm24 = ((diff >> 2) as u32) & 0x00FF_FFFF;
    0xFA00_0000 | (h << 24) | imm24
}

const fn bx(cond: u32, rm: u32) -> u32 {
    (cond << 28) | 0x012F_FF10 | (rm & 15)
}

#[allow(dead_code)]
const fn blx_reg(cond: u32, rm: u32) -> u32 {
    (cond << 28) | 0x012F_FF30 | (rm & 15)
}

#[allow(clippy::too_many_arguments)]
const fn ldr_str_imm(
    cond: u32,
    load: bool,
    byte: bool,
    pre: bool,
    up: bool,
    wb: bool,
    rn: u32,
    rd: u32,
    off: u32,
) -> u32 {
    (cond << 28)
        | (1 << 26)
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | ((byte as u32) << 22)
        | ((wb as u32) << 21)
        | ((load as u32) << 20)
        | (rn << 16)
        | (rd << 12)
        | (off & 0xFFF)
}

#[allow(clippy::too_many_arguments)]
const fn extra_mem_imm(
    cond: u32,
    pre: bool,
    up: bool,
    wb: bool,
    load: bool,
    sh: u32,
    rn: u32,
    rd: u32,
    off: u32,
) -> u32 {
    (cond << 28)
        | ((pre as u32) << 24)
        | ((up as u32) << 23)
        | (1 << 22)
        | ((wb as u32) << 21)
        | ((load as u32) << 20)
        | (rn << 16)
        | (rd << 12)
        | (((off >> 4) & 0xF) << 8)
        | (1 << 7)
        | ((sh & 3) << 5)
        | (1 << 4)
        | (off & 0xF)
}

const fn vfp_dp(cond: u32, double: bool, opc1: u32, neg: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
    let (vn, nb) = if double { (rn & 0xF, (rn >> 4) & 1) } else { ((rn >> 1) & 0xF, rn & 1) };
    let (vm, mb) = if double { (rm & 0xF, (rm >> 4) & 1) } else { ((rm >> 1) & 0xF, rm & 1) };
    (cond << 28)
        | 0x0E00_0A00
        | ((double as u32) << 8)
        | ((opc1 & 0xB) << 20)
        | (db << 22)
        | (vn << 16)
        | (vd << 12)
        | (nb << 7)
        | ((neg as u32) << 6)
        | (mb << 5)
        | vm
}

#[allow(clippy::too_many_arguments)]
const fn vfp_ext_sd(cond: u32, double: bool, opc2: u32, top: bool, rd: u32, rm: u32) -> u32 {
    let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
    let (vm, mb) = if double { (rm & 0xF, (rm >> 4) & 1) } else { ((rm >> 1) & 0xF, rm & 1) };
    (cond << 28)
        | 0x0EB0_0A40
        | ((double as u32) << 8)
        | (db << 22)
        | ((opc2 & 0xF) << 16)
        | (vd << 12)
        | ((top as u32) << 7)
        | (mb << 5)
        | vm
}

const fn vfp_cvt_f64_f32(dd: u32, sm: u32) -> u32 {
    let (vd, db) = (dd & 0xF, (dd >> 4) & 1);
    let (vm, mb) = ((sm >> 1) & 0xF, sm & 1);
    0xEEB7_0AC0 | (db << 22) | (vd << 12) | (mb << 5) | vm
}

const fn vfp_cvt_f32_f64(sd: u32, dm: u32) -> u32 {
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    let (vm, mb) = (dm & 0xF, (dm >> 4) & 1);
    0xEEB7_0BC0 | (db << 22) | (vd << 12) | (mb << 5) | vm
}

const fn vfp_cvt_int_f(double: bool, signed: bool, rz: bool, sd: u32, rm: u32) -> u32 {
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    let (vm, mb) = if double { (rm & 0xF, (rm >> 4) & 1) } else { ((rm >> 1) & 0xF, rm & 1) };
    let opc2 = if signed { 13 } else { 12 };
    0xEEB0_0A40
        | ((double as u32) << 8)
        | (db << 22)
        | (opc2 << 16)
        | (vd << 12)
        | ((rz as u32) << 7)
        | (mb << 5)
        | vm
}

const fn vfp_cvt_f_int(double: bool, signed: bool, rd: u32, sm: u32) -> u32 {
    let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
    let (vm, mb) = ((sm >> 1) & 0xF, sm & 1);
    0xEEB8_0A40
        | ((double as u32) << 8)
        | (db << 22)
        | (vd << 12)
        | ((signed as u32) << 7)
        | (mb << 5)
        | vm
}

const fn vfp_vldr_s(sd: u32, rn: u32, off: u32) -> u32 {
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    0xED90_0A00 | (db << 22) | (rn << 16) | (vd << 12) | ((off / 4) & 0xFF)
}

const fn vfp_vstr_s(sd: u32, rn: u32, off: u32) -> u32 {
    let (vd, db) = ((sd >> 1) & 0xF, sd & 1);
    0xED80_0A00 | (db << 22) | (rn << 16) | (vd << 12) | ((off / 4) & 0xFF)
}

const fn vfp_vldr_d(dd: u32, rn: u32, off: u32) -> u32 {
    let (vd, db) = (dd & 0xF, (dd >> 4) & 1);
    0xED90_0B00 | (db << 22) | (rn << 16) | (vd << 12) | ((off / 4) & 0xFF)
}

const fn vfp_vstr_d(dd: u32, rn: u32, off: u32) -> u32 {
    let (vd, db) = (dd & 0xF, (dd >> 4) & 1);
    0xED80_0B00 | (db << 22) | (rn << 16) | (vd << 12) | ((off / 4) & 0xFF)
}

const fn vmov_s_rt(sn: u32, rt: u32) -> u32 {
    0xEE00_0A10 | ((sn >> 1) << 16) | (rt << 12) | ((sn & 1) << 7)
}

const fn vmov_rt_s(rt: u32, sn: u32) -> u32 {
    0xEE10_0A10 | ((sn >> 1) << 16) | (rt << 12) | ((sn & 1) << 7)
}

struct Builder {
    base: u32,
    bytes: Vec<u8>,
}

impl Builder {
    fn new(base: u32) -> Self {
        Self { base, bytes: Vec::new() }
    }
    fn addr(&self) -> u32 {
        self.base + self.bytes.len() as u32
    }
    fn align4(&mut self) {
        while !self.bytes.len().is_multiple_of(4) {
            self.bytes.extend_from_slice(&0x46C0u16.to_le_bytes());
        }
    }
    fn arm(&mut self, w: u32) -> u32 {
        let a = self.addr();
        self.bytes.extend_from_slice(&w.to_le_bytes());
        a
    }
    fn patch_arm(&mut self, addr: u32, w: u32) {
        let off = (addr - self.base) as usize;
        self.bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
    fn thumb(&mut self, hw: u16) -> u32 {
        let a = self.addr();
        self.bytes.extend_from_slice(&hw.to_le_bytes());
        a
    }
    fn patch_thumb(&mut self, addr: u32, hw: u16) {
        let off = (addr - self.base) as usize;
        self.bytes[off..off + 2].copy_from_slice(&hw.to_le_bytes());
    }
    fn thumb_bl(&mut self, target_thumb: u32) -> u32 {
        let cur = self.addr();
        let diff = target_thumb.wrapping_sub(cur.wrapping_add(4)) as i32;
        self.thumb(0xF000 | (((diff >> 12) as u16) & 0x7FF));
        self.thumb(0xF800 | (((diff >> 1) as u16) & 0x7FF));
        cur
    }
    fn thumb_blx_arm(&mut self, target_arm: u32) -> u32 {
        let cur = self.addr();
        let pc_al = cur.wrapping_add(4) & !3;
        let diff = target_arm.wrapping_sub(pc_al) as i32;
        self.thumb(0xF000 | (((diff >> 12) as u16) & 0x7FF));
        self.thumb(0xE800 | (((diff >> 1) as u16) & 0x7FE));
        cur
    }
}

// ---------------------------------------------------------------------------
// Host / Machine / Differential Oracle Harness
// ---------------------------------------------------------------------------

struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    fn new_zeroed(size: usize, align: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(size, align).expect("invalid layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "alloc_zeroed failed");
        Self { ptr, layout }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

#[derive(Clone)]
struct RamInit {
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    wrap: [u8; WRAP_SIZE],
    unmap_heap_page1: bool,
}

impl Default for RamInit {
    fn default() -> Self {
        Self {
            heap: vec![0u8; HEAP_SIZE],
            slow: vec![0u8; SLOW_SIZE],
            stack: vec![0u8; STACK_SIZE],
            wrap: [0u8; WRAP_SIZE],
            unmap_heap_page1: false,
        }
    }
}

impl RamInit {
    fn write_heap_u32(&mut self, addr: u32, val: u32) {
        let off = (addr - HEAP) as usize;
        self.heap[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
}

struct HostState {
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    wrap: [u8; WRAP_SIZE],
    code_pages: Vec<(u32, Vec<u8>)>,
    read_pages: Vec<*mut u8>,
    write_pages: Vec<*mut u8>,
    slow_reads: u64,
    slow_writes: u64,
    interpreted: Vec<(u32, u32)>,
}

impl HostState {
    fn from_ram(ram: &RamInit) -> Box<Self> {
        let mut s = Box::new(Self {
            heap: ram.heap.clone(),
            slow: ram.slow.clone(),
            stack: ram.stack.clone(),
            wrap: ram.wrap,
            code_pages: Vec::new(),
            read_pages: vec![null_mut(); 1 << 20],
            write_pages: vec![null_mut(); 1 << 20],
            slow_reads: 0,
            slow_writes: 0,
            interpreted: Vec::new(),
        });
        for (i, page) in s.heap.chunks_mut(PAGE_SIZE).enumerate() {
            if ram.unmap_heap_page1 && i == 1 {
                continue;
            }
            let idx = (HEAP as usize >> 12) + i;
            s.read_pages[idx] = page.as_mut_ptr();
            s.write_pages[idx] = page.as_mut_ptr();
        }
        for (i, page) in s.stack.chunks_mut(PAGE_SIZE).enumerate() {
            let idx = (STACK_BASE as usize >> 12) + i;
            s.read_pages[idx] = page.as_mut_ptr();
            s.write_pages[idx] = page.as_mut_ptr();
        }
        s
    }

    fn map_code(&mut self, base: u32, bytes: &[u8]) {
        assert!(base.is_multiple_of(PAGE_SIZE as u32));
        let padded_len = bytes.len().max(1).next_multiple_of(PAGE_SIZE);
        let mut buf = vec![0u8; padded_len];
        buf[..bytes.len()].copy_from_slice(bytes);
        for (i, page) in buf.chunks_mut(PAGE_SIZE).enumerate() {
            let idx = (base as usize >> 12) + i;
            self.read_pages[idx] = page.as_mut_ptr();
            self.write_pages[idx] = page.as_mut_ptr();
        }
        self.code_pages.push((base, buf));
    }

    fn write_code_bytes(&mut self, guest_addr: u32, data: &[u8]) {
        for (i, &byte) in data.iter().enumerate() {
            let a = guest_addr.wrapping_add(i as u32);
            let page = self.read_pages[a as usize >> 12];
            assert!(!page.is_null(), "code page unmapped at 0x{a:08X}");
            unsafe { *page.add((a & 0xFFF) as usize) = byte };
        }
    }

    fn read_byte(&self, addr: u32) -> u8 {
        if let Some(off) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            return self.heap[off as usize];
        }
        if let Some(off) = addr.checked_sub(STACK_BASE).filter(|&o| (o as usize) < self.stack.len()) {
            return self.stack[off as usize];
        }
        if let Some(off) = addr.checked_sub(SLOW_BASE).filter(|&o| (o as usize) < self.slow.len()) {
            return self.slow[off as usize];
        }
        let wrap_off = addr.wrapping_sub(WRAP_BASE) as usize;
        if wrap_off < self.wrap.len() {
            return self.wrap[wrap_off];
        }
        0
    }

    fn write_byte(&mut self, addr: u32, val: u8) {
        if let Some(off) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            self.heap[off as usize] = val;
        } else if let Some(off) = addr.checked_sub(STACK_BASE).filter(|&o| (o as usize) < self.stack.len()) {
            self.stack[off as usize] = val;
        } else if let Some(off) = addr.checked_sub(SLOW_BASE).filter(|&o| (o as usize) < self.slow.len()) {
            self.slow[off as usize] = val;
        } else {
            let wrap_off = addr.wrapping_sub(WRAP_BASE) as usize;
            if wrap_off < self.wrap.len() {
                self.wrap[wrap_off] = val;
            }
        }
    }
}

unsafe fn host_of<'a>(ctx: *mut Arm32Context) -> &'a mut HostState {
    unsafe { &mut *((*ctx).user as *mut HostState) }
}

unsafe extern "C" fn cb_read8(ctx: *mut Arm32Context, addr: u32) -> u8 {
    let h = unsafe { host_of(ctx) };
    h.slow_reads += 1;
    h.read_byte(addr)
}
unsafe extern "C" fn cb_read16(ctx: *mut Arm32Context, addr: u32) -> u16 {
    let h = unsafe { host_of(ctx) };
    h.slow_reads += 1;
    u16::from_le_bytes([h.read_byte(addr), h.read_byte(addr.wrapping_add(1))])
}
unsafe extern "C" fn cb_read32(ctx: *mut Arm32Context, addr: u32) -> u32 {
    let h = unsafe { host_of(ctx) };
    h.slow_reads += 1;
    u32::from_le_bytes([
        h.read_byte(addr),
        h.read_byte(addr.wrapping_add(1)),
        h.read_byte(addr.wrapping_add(2)),
        h.read_byte(addr.wrapping_add(3)),
    ])
}
unsafe extern "C" fn cb_write8(ctx: *mut Arm32Context, addr: u32, val: u8) {
    let h = unsafe { host_of(ctx) };
    h.slow_writes += 1;
    h.write_byte(addr, val);
}
unsafe extern "C" fn cb_write16(ctx: *mut Arm32Context, addr: u32, val: u16) {
    let h = unsafe { host_of(ctx) };
    h.slow_writes += 1;
    for (i, b) in val.to_le_bytes().into_iter().enumerate() {
        h.write_byte(addr.wrapping_add(i as u32), b);
    }
}
unsafe extern "C" fn cb_write32(ctx: *mut Arm32Context, addr: u32, val: u32) {
    let h = unsafe { host_of(ctx) };
    h.slow_writes += 1;
    for (i, b) in val.to_le_bytes().into_iter().enumerate() {
        h.write_byte(addr.wrapping_add(i as u32), b);
    }
}
unsafe extern "C" fn cb_interpret(ctx: *mut Arm32Context, addr: u32, opcode: u32) {
    let h = unsafe { host_of(ctx) };
    h.interpreted.push((addr, opcode));
    unsafe { (*ctx).exit = EXIT_UNWIND };
}
unsafe extern "C" fn cb_lookup(_ctx: *mut Arm32Context, _addr: u32) -> Option<Arm32Code> {
    None
}

static HOST: Arm32Host = Arm32Host {
    read8: cb_read8,
    read16: cb_read16,
    read32: cb_read32,
    write8: cb_write8,
    write16: cb_write16,
    write32: cb_write32,
    interpret: cb_interpret,
    lookup: cb_lookup,
};

static MINIMAL_HOST: Arm32Host =
    Arm32Host::minimal(cb_read8, cb_read16, cb_read32, cb_write8, cb_write16, cb_write32);
static FASTMEM_ONLY_HOST: Arm32Host = Arm32Host::fastmem_only();

#[derive(Clone, Debug)]
struct InitState {
    r: [u32; 16],
    n: u8,
    z: u8,
    c: u8,
    v: u8,
    q: u8,
    ge: u8,
    vfp: [u32; 32],
    fpscr: u32,
    budget: i32,
}

impl Default for InitState {
    fn default() -> Self {
        Self {
            r: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, STACK_TOP - 0x40, RETURN, 0],
            n: 0,
            z: 0,
            c: 0,
            v: 0,
            q: 0,
            ge: 0,
            vfp: [0u32; 32],
            fpscr: 0,
            budget: 100_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExecSnapshot {
    r: [u32; 16],
    n: u8,
    z: u8,
    c: u8,
    v: u8,
    q: u8,
    ge: u8,
    thumb: u8,
    vfp: [u32; 32],
    fpscr: u32,
    budget: i32,
    exit: u32,
    svc: u32,
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    wrap: [u8; WRAP_SIZE],
    interpreted: Vec<(u32, u32)>,
}

struct Machine {
    host: Box<HostState>,
    vfp: Box<[u32; 32]>,
    fpscr: Box<u32>,
    ctx: Arm32Context,
}

impl Machine {
    fn from_init(init: &InitState, ram: &RamInit, host_table: &'static Arm32Host) -> Self {
        let mut host = HostState::from_ram(ram);
        let mut vfp = Box::new(init.vfp);
        let mut fpscr = Box::new(init.fpscr);
        let ctx = Arm32Context {
            r: init.r,
            n: init.n,
            z: init.z,
            c: init.c,
            v: init.v,
            q: init.q,
            thumb: 0,
            ge: init.ge,
            exclusive: 0,
            budget: init.budget,
            exit: EXIT_NONE,
            svc: 0,
            depth: 0,
            exclusive_address: 0,
            tls: 0,
            read_pages: host.read_pages.as_ptr(),
            write_pages: host.write_pages.as_ptr(),
            vfp: vfp.as_mut_ptr(),
            fpscr: fpscr.as_mut(),
            host: host_table,
            user: host.as_mut() as *mut HostState as *mut c_void,
        };
        Self { host, vfp, fpscr, ctx }
    }

    fn run(&mut self, module: &LoadedModule, entry_key: u32, budget: i32) {
        self.ctx.r[14] = RETURN;
        self.ctx.r[15] = entry_key & !1;
        self.ctx.thumb = (entry_key & 1) as u8;
        self.ctx.budget = budget;
        self.ctx.exit = EXIT_NONE;
        self.ctx.svc = 0;
        self.ctx.depth = 0;
        let rx = module.lookup(entry_key).expect("entry point missing from module");
        unsafe { module.enter(&mut self.ctx, rx) };
    }

    fn run_pc(&mut self, module: &LoadedModule, entry_key: u32, budget: i32) -> bool {
        self.ctx.r[14] = RETURN;
        self.ctx.r[15] = entry_key & !1;
        self.ctx.thumb = (entry_key & 1) as u8;
        self.ctx.budget = budget;
        self.ctx.exit = EXIT_NONE;
        self.ctx.svc = 0;
        self.ctx.depth = 0;
        unsafe { module.enter_pc(&mut self.ctx, entry_key) }
    }

    fn snapshot(&self) -> ExecSnapshot {
        ExecSnapshot {
            r: self.ctx.r,
            n: self.ctx.n,
            z: self.ctx.z,
            c: self.ctx.c,
            v: self.ctx.v,
            q: self.ctx.q,
            ge: self.ctx.ge,
            thumb: self.ctx.thumb,
            vfp: *self.vfp,
            fpscr: *self.fpscr,
            budget: self.ctx.budget,
            exit: self.ctx.exit,
            svc: self.ctx.svc,
            heap: self.host.heap.clone(),
            slow: self.host.slow.clone(),
            stack: self.host.stack.clone(),
            wrap: self.host.wrap,
            interpreted: self.host.interpreted.clone(),
        }
    }
}

fn compile_loaded_with_opts(
    program: &Program,
    overrides: &[u32],
    opts: CompileOptions,
) -> (CompiledImage, LoadedModule) {
    let image = compile_program(1, 2, program, overrides, opts, |_, _| {});
    let cloned = CompiledImage {
        guest_arch: image.guest_arch,
        host_arch: image.host_arch,
        flags: image.flags,
        program_id: image.program_id,
        text_hash: image.text_hash,
        enter_offset: image.enter_offset,
        code: image.code.clone(),
        entries: image.entries.clone(),
        origins: image.origins.clone(),
        override_keys: image.override_keys.clone(),
        fault_entries: image.fault_entries.clone(),
        fastmem_mask: image.fastmem_mask,
    };
    let loaded = cloned.into_loaded_exec().expect("into_loaded_exec failed");
    (image, loaded)
}

fn run_one(
    module: &LoadedModule,
    entry: u32,
    init: &InitState,
    ram: &RamInit,
    mode: MemoryMode,
) -> ExecSnapshot {
    let mut m = Machine::from_init(init, ram, &HOST);
    match mode {
        MemoryMode::PageTable => {
            m.run(module, entry, init.budget);
            m.snapshot()
        }
        MemoryMode::Fastmem { mask: None } | MemoryMode::FaultFastmem => {
            #[cfg(target_pointer_width = "64")]
            {
                let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
                arena.map_ram(HEAP, HEAP_SIZE).expect("map heap");
                arena.map_ram(STACK_BASE, STACK_SIZE).expect("map stack");
                arena.write_slice(HEAP, &ram.heap).expect("write heap");
                arena.write_slice(STACK_BASE, &ram.stack).expect("write stack");
                m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
                m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
                m.run(module, entry, init.budget);
                let mut snap = m.snapshot();
                arena.read_slice(HEAP, &mut snap.heap).expect("read heap");
                arena.read_slice(STACK_BASE, &mut snap.stack).expect("read stack");
                snap
            }
            #[cfg(not(target_pointer_width = "64"))]
            {
                m.run(module, entry, init.budget);
                m.snapshot()
            }
        }
        MemoryMode::Fastmem { mask: Some(mask) } => {
            assert_eq!(mask, MASKED_MASK, "masked differential helper expects 0x3_FFFF");
            // Extra trailing page satisfies unaligned multi-byte reads near `mask`.
            let mut buf = AlignedBuf::new_zeroed(MASKED_SIZE + PAGE_SIZE, PAGE_SIZE);
            let heap_off = (HEAP & mask) as usize;
            let stack_off = (STACK_BASE & mask) as usize;
            buf.as_mut_slice()[heap_off..heap_off + HEAP_SIZE].copy_from_slice(&ram.heap);
            buf.as_mut_slice()[stack_off..stack_off + STACK_SIZE].copy_from_slice(&ram.stack);
            m.ctx.read_pages = buf.as_mut_ptr() as *const *mut u8;
            m.ctx.write_pages = buf.as_mut_ptr() as *const *mut u8;
            m.run(module, entry, init.budget);
            let mut snap = m.snapshot();
            snap.heap.copy_from_slice(&buf.as_slice()[heap_off..heap_off + HEAP_SIZE]);
            snap.stack.copy_from_slice(&buf.as_slice()[stack_off..stack_off + STACK_SIZE]);
            snap
        }
    }
}

fn assert_snapshots_eq(label: &str, d: &ExecSnapshot, ir: &ExecSnapshot, turbo: bool) {
    if turbo {
        assert_eq!(d.r[..13], ir.r[..13], "[{label}] r[0..13] mismatch");
        assert_eq!(d.r[13], ir.r[13], "[{label}] sp (r13) mismatch");
        assert_eq!(d.q, ir.q, "[{label}] q mismatch");
        assert_eq!(d.ge, ir.ge, "[{label}] ge mismatch");
        assert_eq!(d.vfp, ir.vfp, "[{label}] vfp mismatch");
        assert_eq!(d.fpscr, ir.fpscr, "[{label}] fpscr mismatch");
        assert_eq!(d.exit, ir.exit, "[{label}] exit mismatch");
        if d.exit == EXIT_SVC {
            assert_eq!(d.svc, ir.svc, "[{label}] svc mismatch");
        }
        assert_eq!(d.heap, ir.heap, "[{label}] heap RAM mismatch");
        assert_eq!(d.stack, ir.stack, "[{label}] stack RAM mismatch");
        assert_eq!(d.interpreted, ir.interpreted, "[{label}] interpreted mismatch");
    } else {
        assert_eq!(d, ir, "[{label}] full Arm32Context/RAM mismatch between AOT and Lazy");
    }
}

fn assert_direct_eq_ir(
    label: &str,
    program: &Program,
    entry: u32,
    init_ctx: &InitState,
    init_ram: &RamInit,
    opts: CompileOptions,
) -> ExecSnapshot {
    let (_, aot_mod) = compile_loaded_with_opts(program, &[], opts);
    let mut lazy_cfg = LazyConfig::default()
        .with_fold_literals(opts.fold_text_literals)
        .with_emit_vfp_vectors(opts.emit_vfp_vectors)
        .with_reader(CodeReader::StaticSlice {
            base: program.text.base,
            bytes: Arc::from(program.text.bytes.as_slice()),
        });
    if let MemoryMode::Fastmem { mask: Some(m) } = opts.memory_mode {
        lazy_cfg = lazy_cfg.with_fastmem_mask(Some(m));
    }
    let lazy_mod = LoadedModule::empty_lazy(opts, lazy_cfg).expect("empty_lazy failed");

    let aot_snap = run_one(&aot_mod, entry, init_ctx, init_ram, opts.memory_mode);
    let lazy_snap = run_one(&lazy_mod, entry, init_ctx, init_ram, opts.memory_mode);
    let is_turbo = !opts.verify_return_pc || !opts.emit_budget_checks;
    assert_snapshots_eq(label, &aot_snap, &lazy_snap, is_turbo);
    aot_snap
}

fn assert_direct_eq_ir_all_modes(
    label: &str,
    program: &Program,
    entry: u32,
    init_ctx: &InitState,
    init_ram: &RamInit,
) {
    let modes = [
        ("pagetable", CompileOptions::default()),
        (
            "fastmem_unmasked",
            CompileOptions {
                memory_mode: MemoryMode::Fastmem { mask: None },
                ..CompileOptions::default()
            },
        ),
        (
            "fastmem_masked",
            CompileOptions {
                memory_mode: MemoryMode::Fastmem { mask: Some(MASKED_MASK) },
                ..CompileOptions::default()
            },
        ),
        ("turbo", CompileOptions::turbo_fastmem(None)),
    ];
    for (mode_name, opts) in modes {
        assert_direct_eq_ir(&format!("{label}/{mode_name}"), program, entry, init_ctx, init_ram, opts);
    }
}

// ---------------------------------------------------------------------------
// 1. Differential Suite: ARM32 DP, Shifts, Conditionals, VCMP Flag Safety
// ---------------------------------------------------------------------------

#[test]
fn diff_arm32_dp_all_opcodes_shifts_and_conditionals() {
    let mut b = Builder::new(BASE);

    // Covers all 16 DP opcodes (S=0 and S=1), rotated imm carry, and diamond select.
    let dp_all_fn = b.addr();
    b.arm(dp_imm(AL, OP_MOV, true, 0, 12, 0xAB, 3)); // movs r12, #0xAB ror 6 (updates C!)
    for op in [
        OP_AND, OP_EOR, OP_SUB, OP_RSB, OP_ADD, OP_ADC, OP_SBC, OP_RSC, OP_ORR, OP_BIC,
    ] {
        b.arm(dp_reg_imm(AL, op, false, 0, 4, 1, LSL, 1));
        b.arm(dp_reg_imm(AL, op, true, 4, 4, 2, ROR, 3));
    }
    b.arm(dp_imm(AL, OP_MVN, true, 0, 5, 0x0F, 1));
    b.arm(dp_imm(AL, OP_TST, true, 4, 0, 0x55, 0));
    b.arm(dp_imm(AL, OP_TEQ, true, 5, 0, 0xAA, 2));
    b.arm(dp_reg_imm(AL, OP_CMN, true, 4, 0, 5, LSR, 4));
    b.arm(dp_reg_imm(AL, OP_CMP, true, 4, 0, 1, ASR, 0)); // asr #32
    // Diamond conditional block.
    b.arm(dp_imm(AL, OP_MOV, false, 0, 6, 10, 0));
    b.arm(dp_imm(LT, OP_ADD, false, 6, 6, 3, 0));
    b.arm(dp_imm(GE, OP_SUB, false, 6, 6, 7, 0));
    b.arm(b_cond(EQ, b.addr(), b.addr() + 12));
    b.arm(dp_imm(AL, OP_EOR, true, 6, 6, 0x1F, 0));
    b.arm(b_cond(AL, b.addr(), b.addr() + 8));
    b.arm(dp_imm(AL, OP_ORR, true, 6, 6, 0xF0, 0));
    b.arm(dp_reg_imm(AL, OP_ADD, false, 4, 0, 6, LSL, 0));
    b.arm(bx(AL, 14));

    // Edge-case immediate shifts: LSL #0, LSR #32, ASR #32, ROR #0 (RRX).
    let imm_shift_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_MOV, true, 0, 4, 0, LSL, 0));
    b.arm(dp_reg_imm(AL, OP_MOV, true, 0, 5, 0, LSR, 0)); // LSR #32
    b.arm(dp_reg_imm(AL, OP_MOV, true, 0, 6, 0, ASR, 0)); // ASR #32
    b.arm(dp_reg_imm(AL, OP_MOV, true, 0, 7, 1, ROR, 0)); // RRX
    b.arm(dp_reg_imm(AL, OP_ADD, true, 4, 8, 5, LSR, 31));
    b.arm(dp_reg_imm(AL, OP_SUB, true, 6, 9, 7, ASR, 31));
    b.arm(dp_reg_imm(AL, OP_ORR, true, 8, 10, 9, ROR, 17));
    b.arm(bx(AL, 14));

    // Register-shifted `ShiftCarry` across amount = 0, 1, 31, 32, 33, 255.
    let reg_shift_fn = b.addr();
    b.arm(dp_reg_reg(AL, OP_MOV, true, 0, 4, 0, LSL, 1));
    b.arm(dp_reg_reg(AL, OP_MOV, true, 0, 5, 0, LSR, 1));
    b.arm(dp_reg_reg(AL, OP_MOV, true, 0, 6, 0, ASR, 1));
    b.arm(dp_reg_reg(AL, OP_MOV, true, 0, 7, 0, ROR, 1));
    b.arm(dp_reg_reg(AL, OP_ADD, true, 4, 8, 5, LSL, 1));
    b.arm(dp_reg_reg(AL, OP_EOR, true, 6, 9, 7, ROR, 1));
    b.arm(bx(AL, 14));

    // `CMP r0, r1; VCMP.F32 s0, s1; BEQ target` must preserve CPSR NZCV across VCMP!
    let vcmp_flag_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0)); // sets Z=1 when r0 == r1
    b.arm(vfp_ext_sd(AL, false, 4, false, 0, 1)); // vcmp.f32 s0, s1 (must NOT clobber CPSR)
    let j_eq = b.arm(0);
    b.arm(dp_imm(AL, OP_MOV, false, 0, 2, 0x11, 0)); // not-equal path
    let j_done = b.arm(0);
    let target_eq = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 2, 0x22, 0)); // equal path
    let done = b.addr();
    b.arm(0xEEF1_FA10); // vmrs apsr_nzcv, fpscr (observe VCMP flags explicitly)
    b.arm(bx(AL, 14));
    b.patch_arm(j_eq, b_cond(EQ, j_eq, target_eq));
    b.patch_arm(j_done, b_cond(AL, j_done, done));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (dp_all_fn, SeedSource::Entry),
            (imm_shift_fn, SeedSource::Entry),
            (reg_shift_fn, SeedSource::Entry),
            (vcmp_flag_fn, SeedSource::Entry),
        ],
    );
    let ram = RamInit::default();

    let mut init = InitState::default();
    init.r[0] = 0x8000_00F3;
    init.r[1] = 0x1357_9BDF;
    init.r[2] = 0xFEDC_BA98;
    init.c = 1;
    assert_direct_eq_ir_all_modes("dp_all", &program, dp_all_fn, &init, &ram);

    for (val, c_in) in [(0x8000_0001u32, 0u8), (0x7FFF_FFFEu32, 1u8), (0u32, 1u8)] {
        let mut s = InitState::default();
        s.r[0] = val;
        s.c = c_in;
        assert_direct_eq_ir_all_modes(&format!("imm_shift_{val:x}_{c_in}"), &program, imm_shift_fn, &s, &ram);
    }

    for amt in [0u32, 1, 31, 32, 33, 255] {
        for c_in in [0u8, 1u8] {
            let mut s = InitState::default();
            s.r[0] = 0x8123_4567;
            s.r[1] = amt | 0xAB00;
            s.c = c_in;
            assert_direct_eq_ir(
                &format!("reg_shift_amt{amt}_c{c_in}"),
                &program,
                reg_shift_fn,
                &s,
                &ram,
                CompileOptions::default(),
            );
        }
    }

    for (r0, r1, s0, s1) in [
        (42u32, 42u32, 1.0f32, 5.0f32), // CPSR EQ while FPSCR LT
        (42u32, 43u32, 3.0f32, 3.0f32), // CPSR NE while FPSCR EQ
        (42u32, 42u32, f32::NAN, 1.0f32), // CPSR EQ while FPSCR unordered
    ] {
        let mut s = InitState::default();
        s.r[0] = r0;
        s.r[1] = r1;
        s.vfp[0] = s0.to_bits();
        s.vfp[1] = s1.to_bits();
        assert_direct_eq_ir_all_modes(&format!("vcmp_flag_{r0}_{r1}"), &program, vcmp_flag_fn, &s, &ram);
    }
}

// ---------------------------------------------------------------------------
// 2. Differential Suite: Multiply, Bit/Byte, Extend, Saturate & MediaParallel
// ---------------------------------------------------------------------------

#[test]
fn diff_arm32_mul_bit_sat_and_media_parallel() {
    let mut b = Builder::new(BASE);

    let mul_fn = b.addr();
    b.arm(0xE004_0190); // mul r4, r0, r1
    b.arm(0xE025_2190); // mla r5, r0, r1, r2
    b.arm(0xE087_6190); // umull r6, r7, r0, r1
    b.arm(0xE0A7_6392); // umlal r6, r7, r2, r3
    b.arm(0xE0C9_8190); // smull r8, r9, r0, r1
    b.arm(0xE0E9_8392); // smlal r8, r9, r2, r3
    b.arm(0xE04B_A190); // umaal r10, r11, r0, r1
    b.arm(0xE10C_2180); // smlabb r12, r0, r1, r2
    b.arm(0xE10C_21A0); // smlatb r12, r0, r1, r2
    b.arm(0xE10C_21C0); // smlabt r12, r0, r1, r2
    b.arm(0xE10C_21E0); // smlatt r12, r0, r1, r2
    b.arm(0xE704_2110); // smlad r4, r0, r1, r2
    b.arm(0xE705_F110); // smuad r5, r0, r1
    b.arm(0xE786_F110); // usad8 r6, r0, r1
    b.arm(0xE787_2110); // usada8 r7, r0, r1, r2
    b.arm(bx(AL, 14));

    let bit_sat_fn = b.addr();
    b.arm(0xE16F_4F10); // clz r4, r0
    b.arm(0xE6BF_5F30); // rev r5, r0
    b.arm(0xE6BF_6FB0); // rev16 r6, r0
    b.arm(0xE6FF_7FB0); // revsh r7, r0
    b.arm(0xE6FF_8F30); // rbit r8, r0
    b.arm(0xE6EF_9470); // uxtb r9, r0, ror #8
    b.arm(0xE6FF_A870); // uxth r10, r0, ror #16
    b.arm(0xE6E1_B470); // uxtab r11, r1, r0, ror #8
    b.arm(0xE6F1_C870); // uxtah r12, r1, r0, ror #16
    b.arm(0xE6AF_4470); // sxtb r4, r0, ror #8
    b.arm(0xE6BF_5870); // sxth r5, r0, ror #16
    b.arm(0xE6A4_6071); // sxtab r6, r4, r1
    b.arm(0xE6B5_7071); // sxtah r7, r5, r1
    b.arm(0xE680_8411); // pkhbt r8, r0, r1, lsl #8
    b.arm(0xE680_9451); // pkhtb r9, r0, r1, asr #8
    b.arm(0xE101_A050); // qadd r10, r0, r1
    b.arm(0xE121_B050); // qsub r11, r0, r1
    b.arm(0xE141_C050); // qdadd r12, r0, r1
    b.arm(0xE161_4050); // qdsub r4, r0, r1
    b.arm(0xE6A7_5110); // ssat r5, #8, r0, lsl #2
    b.arm(0xE6E7_6050); // usat r6, #7, r0, asr #0
    b.arm(0xE6E0_7012); // usat r7, #0, r2 (edge case: USAT #0)
    b.arm(bx(AL, 14));

    let media_fn = b.addr();
    b.arm(0xE610_4F91); // sadd8 r4, r0, r1
    b.arm(0xE650_5F91); // uadd8 r5, r0, r1
    b.arm(0xE680_6FB1); // sel r6, r0, r1
    b.arm(bx(AL, 14));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (mul_fn, SeedSource::Entry),
            (bit_sat_fn, SeedSource::Entry),
            (media_fn, SeedSource::Entry),
        ],
    );
    let ram = RamInit::default();

    let mut init = InitState::default();
    init.r[0] = 0x8123_C4D5;
    init.r[1] = 0x7F01_92A3;
    init.r[2] = 0xFFFF_FFFE;
    init.r[3] = 0x0000_0005;
    assert_direct_eq_ir_all_modes("mul_all", &program, mul_fn, &init, &ram);
    assert_direct_eq_ir_all_modes("bit_sat_all", &program, bit_sat_fn, &init, &ram);

    init.r[2] = 0x0000_0010;
    assert_direct_eq_ir_all_modes("bit_sat_usat0_pos", &program, bit_sat_fn, &init, &ram);
    init.r[2] = 0;
    assert_direct_eq_ir_all_modes("bit_sat_usat0_zero", &program, bit_sat_fn, &init, &ram);
    assert_direct_eq_ir_all_modes("media_parallel", &program, media_fn, &init, &ram);
}

// ---------------------------------------------------------------------------
// 3. Differential Suite: Memory, LDM/STM, Page-Crossing & page_group Bursts
// ---------------------------------------------------------------------------

#[test]
fn diff_memory_modes_ldm_stm_page_crossing_and_page_group_bursts() {
    let mut b = Builder::new(BASE);

    // Scalar memory ops, pre/post/writeback, halfword/byte signed/unsigned, LDRD/STRD, PUSH/POP.
    let mem_fn = b.addr();
    b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 1, 0)); // str r1, [r0]
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 4, 0)); // ldr r4, [r0]
    b.arm(ldr_str_imm(AL, false, true, true, true, true, 0, 1, 4)); // strb r1, [r0, #4]!
    b.arm(ldr_str_imm(AL, true, true, false, true, false, 0, 5, 4)); // ldrb r5, [r0], #4
    b.arm(extra_mem_imm(AL, true, true, false, false, 1, 0, 1, 0)); // strh r1, [r0]
    b.arm(extra_mem_imm(AL, true, true, false, true, 1, 0, 6, 0)); // ldrh r6, [r0]
    b.arm(extra_mem_imm(AL, true, true, false, true, 3, 0, 7, 0)); // ldrsh r7, [r0]
    b.arm(extra_mem_imm(AL, true, true, false, true, 2, 0, 8, 0)); // ldrsb r8, [r0]
    b.arm(extra_mem_imm(AL, true, true, false, false, 3, 0, 2, 8)); // strd r2, r3, [r0, #8]
    b.arm(extra_mem_imm(AL, true, true, false, false, 2, 0, 10, 8)); // ldrd r10, r11, [r0, #8] (L=0, sh=10)
    b.arm(0xE92D_00F0); // push {r4-r7}
    b.arm(0xE8BD_0F00); // pop {r8-r11}
    b.arm(bx(AL, 14));

    // STM with base in reglist (lowest AND non-lowest, non-wb and wb) + LDM.
    let stm_base_fn = b.addr();
    b.arm(0xE880_0007); // stmia r0, {r0, r1, r2} (base lowest)
    b.arm(0xE884_001D); // stmia r4, {r0, r2, r3, r4} (base non-lowest)
    b.arm(0xE8A5_0060); // stmia r5!, {r5, r6} (base lowest + wb)
    b.arm(0xE8A7_00C0); // stmia r7!, {r6, r7} (base non-lowest + wb)
    b.arm(0xE898_0F00); // ldmia r8, {r8, r9, r10, r11}
    b.arm(bx(AL, 14));

    // Contiguous 8-word read burst + 8-word write burst (page_group coalescing & mid-group fallback).
    let burst_fn = b.addr();
    for i in 0..8u32 {
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 4 + (i & 7), i * 4));
    }
    for i in 0..8u32 {
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 1, 4 + (i & 7), i * 4));
    }
    b.arm(bx(AL, 14));

    // Negative displacement burst + wraparound burst around 0xFFFF_FFF4..=0x0000_0000.
    let neg_disp_fn = b.addr();
    b.arm(ldr_str_imm(AL, true, false, true, false, false, 0, 4, 8)); // ldr r4, [r0, #-8]
    b.arm(ldr_str_imm(AL, true, false, true, false, false, 0, 5, 4)); // ldr r5, [r0, #-4]
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 6, 0)); // ldr r6, [r0, #0]
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 7, 4)); // ldr r7, [r0, #4]
    b.arm(ldr_str_imm(AL, false, false, true, false, false, 1, 4, 8));
    b.arm(ldr_str_imm(AL, false, false, true, false, false, 1, 5, 4));
    b.arm(ldr_str_imm(AL, false, false, true, true, false, 1, 6, 0));
    b.arm(ldr_str_imm(AL, false, false, true, true, false, 1, 7, 4));
    b.arm(bx(AL, 14));

    let page_cross_fn = b.addr();
    b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 1, 0)); // str r1, [HEAP + 0x0FFE]
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 4, 0)); // ldr r4, [HEAP + 0x0FFE]
    b.arm(extra_mem_imm(AL, true, true, false, false, 1, 0, 1, 1)); // strh r1, [HEAP + 0x0FFF]
    b.arm(extra_mem_imm(AL, true, true, false, true, 1, 0, 5, 1)); // ldrh r5, [HEAP + 0x0FFF]
    b.arm(bx(AL, 14));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (mem_fn, SeedSource::Entry),
            (stm_base_fn, SeedSource::Entry),
            (burst_fn, SeedSource::Entry),
            (neg_disp_fn, SeedSource::Entry),
            (page_cross_fn, SeedSource::Entry),
        ],
    );

    let mut ram = RamInit::default();
    for i in 0..64u32 {
        ram.write_heap_u32(HEAP + i * 4, 0x1000_0000u32.wrapping_add(i * 0x0101_0103));
        ram.write_heap_u32(HEAP + 0x0FE0 + i * 4, 0x2000_0000u32.wrapping_add(i.wrapping_mul(0x1111_0001)));
    }
    for i in 0..WRAP_SIZE / 4 {
        let w = 0xCAFE_0000u32.wrapping_add(i as u32);
        ram.wrap[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }

    let mut init = InitState::default();
    init.r[0] = HEAP + 0x40;
    init.r[1] = 0xA5B6_C7D8;
    init.r[2] = 0x1122_3344;
    init.r[3] = 0x5566_7788;
    assert_direct_eq_ir_all_modes("scalar_mem", &program, mem_fn, &init, &ram);

    let mut s_stm = InitState::default();
    s_stm.r[0] = HEAP + 0x100;
    s_stm.r[1] = 0x1111_1111;
    s_stm.r[2] = 0x2222_2222;
    s_stm.r[3] = 0x3333_3333;
    s_stm.r[4] = HEAP + 0x120;
    s_stm.r[5] = HEAP + 0x140;
    s_stm.r[6] = 0x6666_6666;
    s_stm.r[7] = HEAP + 0x160;
    s_stm.r[8] = HEAP + 0x100;
    assert_direct_eq_ir_all_modes("stm_base_in_reglist", &program, stm_base_fn, &s_stm, &ram);

    // 8-word burst on same page (all modes) and crossing page boundary (all modes).
    for (label, src, dst) in [
        ("burst_same_page", HEAP + 0x20, HEAP + 0x200),
        ("burst_cross_page", HEAP + 0x0FF0, HEAP + 0x1FF0),
    ] {
        let mut s = InitState::default();
        s.r[0] = src;
        s.r[1] = dst;
        assert_direct_eq_ir_all_modes(label, &program, burst_fn, &s, &ram);
    }

    // 8-word burst hitting unmapped page mid-group (PageTable fallback).
    let mut ram_unmap = ram.clone();
    ram_unmap.unmap_heap_page1 = true;
    let mut s_unmap = InitState::default();
    s_unmap.r[0] = HEAP + 0x0FF0;
    s_unmap.r[1] = HEAP + 0x0FF0;
    assert_direct_eq_ir(
        "burst_unmapped_mid_group",
        &program,
        burst_fn,
        &s_unmap,
        &ram_unmap,
        CompileOptions::default(),
    );

    // Negative displacement burst (same page + straddling page boundary).
    for (label, src, dst) in [
        ("neg_disp_same_page", HEAP + 0x20, HEAP + 0x220),
        ("neg_disp_cross_page", HEAP + 0x1004, HEAP + 0x2004),
    ] {
        let mut s = InitState::default();
        s.r[0] = src;
        s.r[1] = dst;
        assert_direct_eq_ir_all_modes(label, &program, neg_disp_fn, &s, &ram);
    }

    // Address wraparound near 0xFFFF_FFF0 / 0xFFFF_FFFF (PageTable).
    let mut s_wrap = InitState::default();
    s_wrap.r[0] = 0xFFFF_FFF4;
    s_wrap.r[1] = 0xFFFF_FFF4;
    assert_direct_eq_ir(
        "burst_wrap_ffff_fff4",
        &program,
        burst_fn,
        &s_wrap,
        &ram,
        CompileOptions::default(),
    );
    assert_direct_eq_ir(
        "neg_disp_wrap_0000_0004",
        &program,
        neg_disp_fn,
        &InitState {
            r: [
                0x0000_0004,
                0x0000_0004,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                STACK_TOP - 0x40,
                RETURN,
                0,
            ],
            ..InitState::default()
        },
        &ram,
        CompileOptions::default(),
    );

    // Page-crossing unaligned access (`HEAP + 0x0FFE`).
    let mut s_cross = InitState::default();
    s_cross.r[0] = HEAP + 0x0FFE;
    s_cross.r[1] = 0xDEAD_BEEF;
    assert_direct_eq_ir_all_modes("page_cross_unaligned", &program, page_cross_fn, &s_cross, &ram);
}

// ---------------------------------------------------------------------------
// 4. Differential Suite: Upper-Register Tight Loop (r5..r11)
// ---------------------------------------------------------------------------

#[test]
fn diff_upper_reg_tight_loop_and_hot_cache() {
    let mut b = Builder::new(BASE);
    let fnv_loop = b.addr();
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 5, 0, LSL, 0)); // r5 = ptr
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 6, 1, LSL, 0)); // r6 = count
    b.arm(dp_imm(AL, OP_MOV, false, 0, 7, 0x81, 0)); // r7 = hash seed
    b.arm(dp_imm(AL, OP_MOV, false, 0, 8, 0x1B, 0)); // r8 = prime mix
    b.arm(dp_imm(AL, OP_MOV, false, 0, 9, 0x55, 0)); // r9 = acc
    b.arm(dp_imm(AL, OP_MOV, false, 0, 10, 0x33, 0)); // r10 = xor lane
    b.arm(dp_imm(AL, OP_MOV, false, 0, 11, 0x0F, 0)); // r11 = rotate mix
    let hdr = b.addr();
    b.arm(ldr_str_imm(AL, true, false, false, true, false, 5, 12, 4)); // ldr r12, [r5], #4
    b.arm(dp_reg_imm(AL, OP_EOR, false, 7, 7, 12, LSL, 0));
    b.arm(0xE007_0897); // mul r7, r7, r8
    b.arm(dp_reg_imm(AL, OP_ADD, false, 9, 9, 7, ROR, 7));
    b.arm(dp_reg_imm(AL, OP_EOR, false, 10, 10, 9, LSL, 3));
    b.arm(dp_reg_imm(AL, OP_ADD, false, 11, 11, 10, LSR, 5));
    b.arm(dp_imm(AL, OP_SUB, true, 6, 6, 1, 0)); // subs r6, r6, #1
    let j_back = b.arm(0);
    b.patch_arm(j_back, b_cond(NE, j_back, hdr));
    b.arm(dp_reg_imm(AL, OP_EOR, false, 7, 0, 11, LSL, 0));
    b.arm(bx(AL, 14));

    let program = Program::new(Segment::new(BASE, b.bytes), vec![(fnv_loop, SeedSource::Entry)]);
    let mut ram = RamInit::default();
    for i in 0..32u32 {
        ram.write_heap_u32(HEAP + i * 4, i.wrapping_mul(0x9E37_79B1) ^ 0xA5A5_5A5A);
    }
    let mut init = InitState::default();
    init.r[0] = HEAP;
    init.r[1] = 24;
    assert_direct_eq_ir_all_modes("upper_reg_fnv_loop", &program, fnv_loop, &init, &ram);
}

// ---------------------------------------------------------------------------
// 5. Differential Suite: Thumb-1 & Interworking BL/BLX/BX + MOV pc, lr
// ---------------------------------------------------------------------------

#[test]
fn diff_thumb1_and_interworking_blx_mov_pc_lr() {
    let mut b = Builder::new(BASE);

    let arm_callee = b.addr();
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 17, 0));
    b.arm(bx(AL, 14));

    let thumb_helper = b.addr();
    b.thumb(0x3003); // adds r0, #3
    b.thumb(0x4770); // bx lr
    b.align4();

    let thumb_callee = b.addr();
    b.thumb(0xB510); // push {r4, lr}
    b.thumb(0x2405); // movs r4, #5
    b.thumb(0x1900); // adds r0, r0, r4
    b.thumb(0x40A0); // lsls r0, r4
    b.thumb(0x40E0); // lsrs r0, r4
    b.thumb(0x4120); // asrs r0, r4
    b.thumb(0x41E0); // rors r0, r4
    b.thumb(0x4360); // muls r0, r4
    b.thumb_bl(thumb_helper);
    b.thumb_blx_arm(arm_callee);
    b.thumb(0xBD10); // pop {r4, pc}
    b.align4();

    let arm_entry = b.addr();
    b.arm(0xE92D_4010); // push {r4, lr}
    let j_blx = b.arm(0);
    b.patch_arm(j_blx, blx_thumb(j_blx, thumb_callee));
    b.arm(0xE8BD_8010); // pop {r4, pc}

    // Cross-mode BLX from Thumb to ARM leaf returning via `MOV pc, lr`.
    let thumb_caller = b.addr();
    let t_blx_off = b.addr();
    b.thumb(0);
    b.thumb(0);
    b.thumb(0x3009); // adds r0, #9
    b.thumb(0x4770); // bx lr
    b.align4();

    let arm_mov_pc_lr = b.addr();
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 5, 0));
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 15, 14, LSL, 0)); // mov pc, lr

    let pc_al = t_blx_off.wrapping_add(4) & !3;
    let diff = arm_mov_pc_lr.wrapping_sub(pc_al) as i32;
    b.patch_thumb(t_blx_off, 0xF000 | (((diff >> 12) as u16) & 0x7FF));
    b.patch_thumb(t_blx_off + 2, 0xE800 | (((diff >> 1) as u16) & 0x7FE));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (arm_entry, SeedSource::Entry),
            (thumb_callee | 1, SeedSource::Call),
            (thumb_helper | 1, SeedSource::Call),
            (arm_callee, SeedSource::Call),
            (thumb_caller | 1, SeedSource::Entry),
            (arm_mov_pc_lr, SeedSource::Call),
        ],
    );
    let ram = RamInit::default();
    let mut init = InitState::default();
    init.r[0] = 0x1234;
    assert_direct_eq_ir_all_modes("thumb_interwork", &program, arm_entry, &init, &ram);

    // Cross-mode `BLX` to `MOV pc, lr`: keeps Thumb in Turbo; in Default, `verify_return_pc`
    // catches the Thumb/ARM mismatch and redirects via IndirectJump (unwinds without a code
    // reader, or lazily decodes `t_blx_off + 4` as ARM when readable via `StaticSlice`).
    init.r[0] = 7;
    let (_, d_aot_nolazy) = compile_loaded_with_opts(&program, &[], CompileOptions::default());
    let d_aot_nolazy = d_aot_nolazy.without_lazy_fallback();
    let d_unw = run_one(&d_aot_nolazy, thumb_caller | 1, &init, &ram, MemoryMode::PageTable);
    assert_eq!(d_unw.exit, EXIT_UNWIND);
    assert_eq!(d_unw.r[0], 12);
    assert_eq!(d_unw.r[15], t_blx_off + 4);
    assert_eq!(d_unw.thumb, 0);

    let reader_cfg = || {
        LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: program.text.base,
            bytes: Arc::from(program.text.bytes.as_slice()),
        })
    };
    let (_, d_aot_reader) = compile_loaded_with_opts(&program, &[], CompileOptions::default());
    let d_aot_reader = d_aot_reader.with_lazy_config(reader_cfg()).expect("with_lazy_config failed");
    let d_lazy = LoadedModule::empty_lazy(CompileOptions::default(), reader_cfg())
        .expect("empty_lazy failed");
    let d_aot_snap = run_one(&d_aot_reader, thumb_caller | 1, &init, &ram, MemoryMode::PageTable);
    let d_lazy_snap = run_one(&d_lazy, thumb_caller | 1, &init, &ram, MemoryMode::PageTable);
    assert_snapshots_eq("cross_mode_blx_mov_pc_lr_default", &d_aot_snap, &d_lazy_snap, false);
    assert_eq!(d_aot_snap.exit, EXIT_NONE);
    assert_eq!(d_aot_snap.r[0], 17);
    assert_eq!(d_aot_snap.r[15], t_blx_off + 4);
    assert_eq!(d_aot_snap.thumb, 0);
    let t_cross = assert_direct_eq_ir(
        "cross_mode_blx_mov_pc_lr_turbo",
        &program,
        thumb_caller | 1,
        &init,
        &ram,
        CompileOptions::turbo_fastmem(None),
    );
    assert_eq!(t_cross.exit, EXIT_NONE);
}

// ---------------------------------------------------------------------------
// 6. Differential Suite: VFPv2 Scalar, Short-Vector & VLDM/VSTM imm8 == 0
// ---------------------------------------------------------------------------

#[test]
fn diff_vfpv2_scalar_short_vector_and_imm8_zero() {
    let mut b = Builder::new(BASE);

    let vfp_scalar_fn = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 4, 0, 1)); // vadd.f32 s4, s0, s1
    b.arm(vfp_dp(AL, false, 0b0011, true, 5, 0, 1)); // vsub.f32 s5, s0, s1
    b.arm(vfp_dp(AL, false, 0b0010, false, 6, 0, 1)); // vmul.f32 s6, s0, s1
    b.arm(vfp_dp(AL, false, 0b0010, true, 7, 0, 1)); // vnmul.f32 s7, s0, s1
    b.arm(vfp_dp(AL, false, 0b0000, false, 2, 0, 1)); // vmla.f32 s2, s0, s1
    b.arm(vfp_dp(AL, false, 0b0000, true, 3, 0, 1)); // vmls.f32 s3, s0, s1
    b.arm(vfp_dp(AL, false, 0b0001, true, 16, 0, 1)); // vnmla.f32 s16, s0, s1
    b.arm(vfp_dp(AL, false, 0b0001, false, 17, 0, 1)); // vnmls.f32 s17, s0, s1
    b.arm(vfp_dp(AL, false, 0b1000, false, 18, 0, 1)); // vdiv.f32 s18, s0, s1
    b.arm(vfp_ext_sd(AL, false, 0, true, 19, 5)); // vabs.f32 s19, s5
    b.arm(vfp_ext_sd(AL, false, 1, false, 20, 4)); // vneg.f32 s20, s4
    b.arm(vfp_ext_sd(AL, false, 1, true, 21, 19)); // vsqrt.f32 s21, s19
    b.arm(vfp_cvt_f64_f32(12, 4)); // vcvt.f64.f32 d12, s4
    b.arm(vfp_dp(AL, true, 0b0011, false, 13, 12, 12)); // vadd.f64 d13, d12, d12
    b.arm(vfp_cvt_f32_f64(22, 13)); // vcvt.f32.f64 s22, d13
    b.arm(vfp_cvt_int_f(false, true, true, 23, 22)); // vcvt.s32.f32 s23, s22
    b.arm(vfp_cvt_int_f(false, false, true, 24, 22)); // vcvt.u32.f32 s24, s22
    b.arm(vfp_cvt_f_int(false, true, 25, 23)); // vcvt.f32.s32 s25, s23
    b.arm(vfp_cvt_f_int(false, false, 26, 24)); // vcvt.f32.u32 s26, s24
    b.arm(vfp_ext_sd(AL, false, 4, false, 4, 5)); // vcmp.f32 s4, s5
    b.arm(0xEEF1_FA10); // vmrs apsr_nzcv, fpscr
    b.arm(vfp_vstr_s(22, 0, 0));
    b.arm(vfp_vldr_s(27, 0, 0));
    b.arm(vfp_vstr_d(13, 0, 8));
    b.arm(vfp_vldr_d(14, 0, 8));
    b.arm(vmov_rt_s(1, 23));
    b.arm(vmov_s_rt(30, 1));
    b.arm(bx(AL, 14));

    // Short-vector run including conditional VFP ops!
    let vfp_vec_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0));
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 16, 24)); // vadd.f32 s8, s16, s24
    b.arm(vfp_dp(EQ, false, 0b0010, false, 12, 16, 24)); // vmuleq.f32 s12, s16, s24
    b.arm(vfp_dp(NE, false, 0b0011, true, 12, 16, 24)); // vsubne.f32 s12, s16, s24
    b.arm(bx(AL, 14));

    // VLDM/VSTM with imm8 == 0 must route to Interpret identically.
    let vldm0_fn = b.addr();
    b.arm(0xEC90_0A00); // vldmia.f32 r0, {}
    b.arm(bx(AL, 14));
    let vstm0_fn = b.addr();
    b.arm(0xEC80_0A00); // vstmia.f32 r0, {}
    b.arm(bx(AL, 14));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (vfp_scalar_fn, SeedSource::Entry),
            (vfp_vec_fn, SeedSource::Entry),
            (vldm0_fn, SeedSource::Entry),
            (vstm0_fn, SeedSource::Entry),
        ],
    );
    let ram = RamInit::default();

    let mut init = InitState::default();
    init.r[0] = HEAP + 0x20;
    init.vfp[0] = 6.5f32.to_bits();
    init.vfp[1] = (-2.25f32).to_bits();
    init.vfp[2] = 3.0f32.to_bits();
    init.vfp[3] = 4.0f32.to_bits();
    init.vfp[16] = 1.5f32.to_bits();
    init.vfp[17] = 2.5f32.to_bits();
    assert_direct_eq_ir_all_modes("vfp_scalar", &program, vfp_scalar_fn, &init, &ram);

    for (len, r0, r1) in [(0u32, 1u32, 1u32), (3u32, 1u32, 1u32), (2u32, 1u32, 2u32)] {
        let mut s = InitState::default();
        s.r[0] = r0;
        s.r[1] = r1;
        s.fpscr = len << 16;
        for i in 8..32 {
            s.vfp[i] = ((i as f32) * 0.75 - 10.0).to_bits();
        }
        assert_direct_eq_ir(
            &format!("vfp_vec_len{len}_r0_{r0}_r1_{r1}"),
            &program,
            vfp_vec_fn,
            &s,
            &ram,
            CompileOptions::default(),
        );
    }

    let mut s_v0 = InitState::default();
    s_v0.r[0] = HEAP;
    assert_direct_eq_ir("vldm_imm8_zero", &program, vldm0_fn, &s_v0, &ram, CompileOptions::default());
    assert_direct_eq_ir("vstm_imm8_zero", &program, vstm0_fn, &s_v0, &ram, CompileOptions::default());
}

// ---------------------------------------------------------------------------
// 7. Overrides, PluginState, Staleness, SVC, Budget & QUENCH01 Roundtrip
// ---------------------------------------------------------------------------

static IR_OVR_TARGET: AtomicU32 = AtomicU32::new(0);

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn ir_override_hook(ec: *mut ExecContext, orig_body: *const u8) {
    unsafe {
        (*ec).plugin_state.0[0] += 1;
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_mul(2);
        let ok = call_original(ec, orig_body, IR_OVR_TARGET.load(Ordering::Relaxed), false);
        assert!(ok);
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add((*ec).plugin_state.0[0] as u32);
    }
}
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn ir_override_hook(ec: *mut ExecContext, orig_body: *const u8) {
    unsafe {
        (*ec).plugin_state.0[0] += 1;
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_mul(2);
        let ok = call_original(ec, orig_body, IR_OVR_TARGET.load(Ordering::Relaxed), false);
        assert!(ok);
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add((*ec).plugin_state.0[0] as u32);
    }
}

#[test]
fn diff_override_plugin_state_stale_svc_budget_and_cache_roundtrip() {
    let mut b = Builder::new(BASE);

    let ovr_target = b.addr();
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 10, 0));
    b.arm(bx(AL, 14));

    let ovr_caller = b.addr();
    b.arm(0xE92D_4000); // push {lr}
    let j_ovr = b.arm(0);
    b.arm(0xE8BD_8000); // pop {pc}
    b.patch_arm(j_ovr, bl_cond(AL, j_ovr, ovr_target));

    for _ in 0..4 {
        b.arm(0xE1A0_0000);
    }

    let stale_a = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 11, 0));
    b.arm(bx(AL, 14));
    for _ in 0..4 {
        b.arm(0xE1A0_0000);
    }
    let stale_b = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 22, 0));
    b.arm(bx(AL, 14));

    let svc_fn = b.addr();
    b.arm(0xEF00_002A); // svc #0x2A
    b.arm(bx(AL, 14));

    let spin_fn = b.addr();
    let spin_top = b.addr();
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 1, 0));
    let j_spin = b.arm(0);
    b.patch_arm(j_spin, b_cond(AL, j_spin, spin_top));

    let program = Program::new(
        Segment::new(BASE, b.bytes.clone()),
        vec![
            (ovr_caller, SeedSource::Entry),
            (ovr_target, SeedSource::Override),
            (stale_a, SeedSource::Entry),
            (stale_b, SeedSource::Entry),
            (svc_fn, SeedSource::Entry),
            (spin_fn, SeedSource::Entry),
        ],
    );
    IR_OVR_TARGET.store(ovr_target, Ordering::Relaxed);

    // Override + PluginState + call_original + QUENCH01 roundtrip.
    let (ir_img, mut ir_ovr) =
        compile_loaded_with_opts(&program, &[ovr_target], CompileOptions::default());
    ir_ovr = ir_ovr
        .with_overrides(&[(ovr_target, ir_override_hook)])
        .with_plugin_state(PluginState([100, 0, 0, 0]));

    let ram = RamInit::default();
    let mut init = InitState::default();
    init.r[0] = 5;
    let ir_snap = run_one(&ir_ovr, ovr_caller, &init, &ram, MemoryMode::PageTable);
    assert_eq!(ir_snap.r[0], 121);

    // Staleness check invalidates only modified function.
    let mut guest_ram = b.bytes.clone();
    assert_eq!(
        ir_ovr.check(|addr, out| {
            let s = (addr - BASE) as usize;
            out.copy_from_slice(&guest_ram[s..s + out.len()]);
        }),
        0
    );
    guest_ram[(stale_a - BASE) as usize] ^= 0xFF;
    let stale_cnt = ir_ovr.check(|addr, out| {
        let s = (addr - BASE) as usize;
        out.copy_from_slice(&guest_ram[s..s + out.len()]);
    });
    assert!(stale_cnt >= 1);
    assert!(ir_ovr.lookup(stale_a).is_none());
    assert!(ir_ovr.lookup(stale_b).is_some());
    assert_eq!(run_one(&ir_ovr, stale_b, &init, &ram, MemoryMode::PageTable).r[0], 22);

    // SVC exit & budget exhaustion (Direct == Ir).
    let svc_snap =
        assert_direct_eq_ir("svc_exit", &program, svc_fn, &init, &ram, CompileOptions::default());
    assert_eq!(svc_snap.exit, EXIT_SVC);
    assert_eq!(svc_snap.svc, 0x2A);
    let mut spin_init = InitState::default();
    spin_init.r[0] = 0;
    spin_init.budget = 50;
    let bud_snap = assert_direct_eq_ir(
        "budget_exhaustion",
        &program,
        spin_fn,
        &spin_init,
        &ram,
        CompileOptions::default(),
    );
    assert_eq!(bud_snap.exit, EXIT_BUDGET);

    // QUENCH01 serialize/deserialize roundtrip (Default + Turbo).
    let mut raw_default = Vec::new();
    ir_img.write_to(&mut raw_default).expect("write_to default");
    let reloaded_default =
        LoadedModule::read_exec(Cursor::new(&raw_default)).expect("read_exec default");
    let snap_rt = run_one(&reloaded_default, stale_b, &init, &ram, MemoryMode::PageTable);
    assert_eq!(snap_rt.exit, EXIT_NONE);
    assert_eq!(snap_rt.r[0], 22);

    let (turbo_img, _) =
        compile_loaded_with_opts(&program, &[], CompileOptions::turbo_fastmem(None));
    let expected_flags = CACHE_FLAG_FASTMEM
        | CACHE_FLAG_NO_BUDGET
        | CACHE_FLAG_NO_VERIFY_RET
        | CACHE_FLAG_NO_STALE;
    assert_eq!(turbo_img.flags, expected_flags);
    assert_eq!(turbo_img.flags & CACHE_FLAG_FASTMEM_MASKED, 0);
    let mut raw_turbo = Vec::new();
    turbo_img.write_to(&mut raw_turbo).expect("write_to turbo");
    let hdr = CompiledImage::read_header(Cursor::new(&raw_turbo)).expect("read_header turbo");
    assert_eq!(hdr.flags, expected_flags);
    let reloaded_turbo =
        LoadedModule::read_exec(Cursor::new(&raw_turbo)).expect("read_exec turbo");
    let snap_turbo = run_one(
        &reloaded_turbo,
        stale_b,
        &init,
        &ram,
        MemoryMode::Fastmem { mask: None },
    );
    assert_eq!(snap_turbo.exit, EXIT_NONE);
    assert_eq!(snap_turbo.r[0], 22);
}

// ---------------------------------------------------------------------------
// 8. Deterministic Seeded Differential Fuzzer (220 programs)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

fn gen_fuzz_program(rng: &mut Rng) -> (Program, u32, InitState, RamInit) {
    let mut b = Builder::new(BASE);

    // Optional Thumb leaf called via BLX from ARM.
    let thumb_leaf = b.addr();
    let t_ops = 2 + rng.range(5);
    for _ in 0..t_ops {
        let rd = rng.next_u32() as u16 & 7;
        let rn = rng.next_u32() as u16 & 7;
        match rng.range(5) {
            0 => {
                b.thumb(0x2000 | (rd << 8) | (rng.next_u32() as u16 & 0xFF)); // movs
            }
            1 => {
                b.thumb(0x3000 | (rd << 8) | (rng.next_u32() as u16 & 0xFF)); // adds
            }
            2 => {
                b.thumb(0x1800 | ((rng.next_u32() as u16 & 7) << 6) | (rn << 3) | rd); // adds reg
            }
            3 => {
                b.thumb(0x4000 | ((rng.next_u32() as u16 & 15) << 6) | (rn << 3) | rd); // ALU
            }
            _ => {
                b.thumb(((rng.next_u32() as u16 & 31) << 6) | (rn << 3) | rd); // lsls imm
            }
        }
    }
    b.thumb(0x4770); // bx lr
    b.align4();

    // Optional ARM leaf called via BL. Preserve r8 (safe base), r9 (loop counter), r13..r15.
    let pick_reg = |rng: &mut Rng| -> u32 {
        const SAFE: [u32; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12];
        SAFE[rng.range(SAFE.len())]
    };
    let arm_leaf = b.addr();
    let a_ops = 2 + rng.range(5);
    for _ in 0..a_ops {
        let rd = pick_reg(rng);
        let rn = pick_reg(rng);
        let rm = pick_reg(rng);
        let op = rng.range(16) as u32;
        if op == OP_TST || op == OP_TEQ || op == OP_CMP || op == OP_CMN {
            b.arm(dp_imm(AL, op, true, rn, 0, rng.next_u32() & 0xFF, rng.next_u32() & 15));
        } else {
            b.arm(dp_reg_imm(AL, op, (rng.next_u32() & 1) != 0, rn, rd, rm, rng.next_u32() & 3, rng.next_u32() & 31));
        }
    }
    b.arm(bx(AL, 14));

    // Main entry function. Keep r8 pointing at HEAP+0x100 and r9 as bounded loop counter.
    let entry = b.addr();
    b.arm(0xE92D_40F0); // push {r4-r7, lr}

    // Randomized straight-line body (ALU, shifts, mul, mem bursts, VFP scalar, conditional chain).
    let body_len = 8 + rng.range(14);
    for _ in 0..body_len {
        let cond = match rng.range(6) {
            0 => EQ,
            1 => NE,
            2 => CS,
            3 => LT,
            _ => AL,
        };
        let rd = pick_reg(rng);
        let rn = pick_reg(rng);
        let rm = pick_reg(rng);
        let rs = pick_reg(rng);
        match rng.range(18) {
            0..=3 => {
                let op = rng.range(16) as u32;
                let s = matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) || (rng.next_u32() & 1) != 0;
                let d = if matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) { 0 } else { rd };
                b.arm(dp_imm(cond, op, s, rn, d, rng.next_u32() & 0xFF, rng.next_u32() & 15));
            }
            4..=6 => {
                let op = rng.range(12) as u32;
                let s = matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) || (rng.next_u32() & 1) != 0;
                let d = if matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) { 0 } else { rd };
                b.arm(dp_reg_imm(cond, op, s, rn, d, rm, rng.next_u32() & 3, rng.next_u32() & 31));
            }
            7 => {
                let op = [OP_AND, OP_EOR, OP_SUB, OP_ADD, OP_ORR, OP_MOV][rng.range(6)];
                b.arm(dp_reg_reg(cond, op, (rng.next_u32() & 1) != 0, rn, rd, rm, rng.next_u32() & 3, rs));
            }
            8 => {
                // Safe multi-offset struct read/write relative to r8 (`HEAP + 0x100`).
                let off = (rng.range(8) * 4) as u32;
                let load = (rng.next_u32() & 1) != 0;
                b.arm(ldr_str_imm(cond, load, false, true, true, false, 8, rd, off));
            }
            9 => {
                // Contiguous 3-word burst (exercises page_group in PageTable mode).
                let base_off = (rng.range(5) * 4) as u32;
                let load = (rng.next_u32() & 1) != 0;
                for k in 0..3u32 {
                    b.arm(ldr_str_imm(AL, load, false, true, true, false, 8, (rd + k) % 8, base_off + k * 4));
                }
            }
            10 => {
                // Multiply / CLZ / REV / RBIT.
                match rng.range(4) {
                    0 => b.arm((cond << 28) | 0x0000_0090 | (rd << 16) | (rs << 8) | rm),
                    1 => b.arm((cond << 28) | 0x016F_0F10 | (rd << 12) | rm),
                    2 => b.arm((cond << 28) | 0x06BF_0F30 | (rd << 12) | rm),
                    _ => b.arm((cond << 28) | 0x06FF_0F30 | (rd << 12) | rm),
                };
            }
            11 => {
                // VFP scalar arithmetic on s0..s7 (avoids short-vector mode).
                let vd = rng.range(8) as u32;
                let vn = rng.range(8) as u32;
                let vm = rng.range(8) as u32;
                let opc1 = [0b0000, 0b0010, 0b0011][rng.range(3)];
                b.arm(vfp_dp(cond, false, opc1, (rng.next_u32() & 1) != 0, vd, vn, vm));
            }
            12 => {
                let s = rng.range(8) as u32;
                b.arm(vfp_ext_sd(cond, false, 4, false, s, (s + 1) & 7)); // vcmp
            }
            13 => {
                let j = b.arm(0);
                b.patch_arm(j, bl_cond(cond, j, arm_leaf));
                b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0)); // cmp r0, r1 (AAPCS: redefine NZCV after call)
            }
            14 => {
                let j = b.arm(0);
                b.patch_arm(j, blx_thumb(j, thumb_leaf));
                b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0)); // cmp r0, r1 (AAPCS: redefine NZCV after call)
            }
            15 => {
                b.arm((cond << 28) | 0x0680_0FB0 | (rn << 16) | (rd << 12) | rm); // sel
            }
            16 => {
                b.arm((cond << 28) | 0x0650_0F90 | (rn << 16) | (rd << 12) | rm); // uadd8
            }
            _ => {
                // Halfword / byte load/store relative to r8.
                let off = (rng.range(16) * 2) as u32;
                let load = (rng.next_u32() & 1) != 0;
                b.arm(extra_mem_imm(cond, true, true, false, load, 1, 8, rd, off));
            }
        }
    }

    // Bounded upper-register loop driven by r9 (always terminates in <= 10 iters).
    let loop_hdr = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 5, 5, 6, LSL, 1));
    b.arm(dp_reg_imm(AL, OP_EOR, false, 10, 10, 5, ROR, 3));
    b.arm(dp_reg_imm(AL, OP_ADD, false, 11, 11, 10, LSR, 2));
    b.arm(dp_imm(AL, OP_SUB, true, 9, 9, 1, 0));
    let j_loop = b.arm(0);
    b.patch_arm(j_loop, b_cond(NE, j_loop, loop_hdr));

    b.arm(0xE8BD_80F0); // pop {r4-r7, pc}

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (entry, SeedSource::Entry),
            (arm_leaf, SeedSource::Call),
            (thumb_leaf | 1, SeedSource::Call),
        ],
    );

    let mut init = InitState::default();
    for i in 0..8 {
        init.r[i] = rng.next_u32();
    }
    init.r[8] = HEAP + 0x100;
    init.r[9] = 2 + (rng.range(9) as u32);
    init.r[10] = rng.next_u32();
    init.r[11] = rng.next_u32();
    init.r[12] = rng.next_u32();
    init.c = (rng.next_u32() & 1) as u8;
    init.budget = 20_000;
    for s in 0..8 {
        // Finite modest floats avoid NaN payload differences between engines.
        let v = ((rng.range(200) as i32) - 100) as f32 * 0.25;
        init.vfp[s] = v.to_bits();
    }

    let mut ram = RamInit::default();
    for i in 0..64u32 {
        ram.write_heap_u32(HEAP + 0x100 + i * 4, rng.next_u32());
    }

    (program, entry, init, ram)
}

#[test]
fn fuzz_aot_vs_lazy_and_turbo_differential() {
    let mut rng = Rng(0x51A6_E2F0_9D3C_B741);
    for case_idx in 0..220usize {
        let (program, entry, init, ram) = gen_fuzz_program(&mut rng);
        let def_snap = assert_direct_eq_ir(
            &format!("fuzz_{case_idx}/default"),
            &program,
            entry,
            &init,
            &ram,
            CompileOptions::default(),
        );
        let turbo_snap = assert_direct_eq_ir(
            &format!("fuzz_{case_idx}/turbo"),
            &program,
            entry,
            &init,
            &ram,
            CompileOptions::turbo_fastmem(None),
        );
        assert_snapshots_eq(
            &format!("fuzz_{case_idx}/default_vs_turbo"),
            &def_snap,
            &turbo_snap,
            true,
        );
    }
}

// ---------------------------------------------------------------------------
// 9. Pure-Lazy IR Compilation & Overlay Invalidation
// ---------------------------------------------------------------------------

#[test]
fn pure_lazy_ir_and_overlay_invalidation() {
    let mut b = Builder::new(BASE);

    let callee = b.addr();
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 7, 0));
    b.arm(bx(AL, 14));

    let entry = b.addr();
    b.arm(0xE92D_4010); // push {r4, lr}
    let j_cal = b.arm(0);
    b.patch_arm(j_cal, bl_cond(AL, j_cal, callee));
    b.arm(dp_imm(AL, OP_MOV, false, 0, 4, 3, 0));
    b.arm(0xE000_0490); // mul r0, r0, r4
    b.arm(0xE8BD_8010); // pop {r4, pc}

    let mut ov1 = Builder::new(OVERLAY_BASE);
    ov1.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x33, 0));
    ov1.arm(bx(AL, 14));

    let mut ov2 = Builder::new(OVERLAY_BASE);
    ov2.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x77, 0));
    ov2.arm(bx(AL, 14));

    // 1. Default IR lazy mode (`PageTable`) + overlay hot-swap.
    let mut loaded = LoadedModule::empty_lazy(CompileOptions::default(), LazyConfig::default())
        .expect("empty_lazy ir_default failed");
    let ram = RamInit::default();
    let mut m = Machine::from_init(&InitState::default(), &ram, &MINIMAL_HOST);
    m.host.map_code(BASE, &b.bytes);
    m.host.map_code(OVERLAY_BASE, &ov1.bytes);
    m.ctx.read_pages = m.host.read_pages.as_ptr();
    m.ctx.write_pages = m.host.write_pages.as_ptr();

    m.ctx.r[0] = 5;
    assert!(m.run_pc(&loaded, entry, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 36); // (5 + 7) * 3
    let discovered = loaded.lazy_discovered_entries();
    assert!(discovered.contains(&entry), "entry missing from {discovered:?}");

    assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
    assert_eq!(m.ctx.r[0], 0x33);

    m.host.write_code_bytes(OVERLAY_BASE, &ov2.bytes);
    assert!(loaded.invalidate_code_range(OVERLAY_BASE, OVERLAY_BASE + 0x100) >= 1);
    assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
    assert_eq!(m.ctx.r[0], 0x77);

    // 2. Turbo fastmem IR lazy mode (`CodeReader::StaticSlice`).
    #[cfg(target_pointer_width = "64")]
    {
        let code_arc: Arc<[u8]> = Arc::from(b.bytes.as_slice());
        let turbo_lazy = LoadedModule::empty_lazy(
            CompileOptions::turbo_fastmem(None),
            LazyConfig::default().with_reader(CodeReader::StaticSlice {
                base: BASE,
                bytes: code_arc,
            }),
        )
        .expect("empty_lazy ir_turbo_fastmem failed");
        let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
        arena.map_ram(HEAP, HEAP_SIZE).expect("map heap");
        arena.map_ram(STACK_BASE, STACK_SIZE).expect("map stack");

        let mut mt = Machine::from_init(&InitState::default(), &ram, &FASTMEM_ONLY_HOST);
        mt.ctx.read_pages = arena.base_ptr() as *const *mut u8;
        mt.ctx.write_pages = arena.base_ptr() as *const *mut u8;
        mt.ctx.r[0] = 6;
        assert!(mt.run_pc(&turbo_lazy, entry, 100_000));
        assert_eq!(mt.ctx.exit, EXIT_NONE);
        assert_eq!(mt.ctx.r[0], 39); // (6 + 7) * 3
        assert!(turbo_lazy.lazy_discovered_entries().contains(&entry));
    }
}

// ---------------------------------------------------------------------------
// 10. Synthetic 32-GPR IR Execution, LoadFusedAlu, page_group & A64 Structural
// ---------------------------------------------------------------------------

fn sign_ext_i64(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as u64) << shift) as i64 >> shift
}

fn verify_a64_structural_and_objdump(label: &str, image: &CompiledImage) {
    assert_eq!(image.host_arch, HostArch::AArch64);
    let code = image.code_bytes();
    assert!(!code.is_empty());
    assert!(code.len().is_multiple_of(4), "[{label}] A64 code len not 4-byte aligned");
    assert!(
        image.enter_offset.is_multiple_of(4) && (image.enter_offset as usize) < code.len(),
        "[{label}] invalid enter_offset {}",
        image.enter_offset
    );
    for &(key, off) in &image.entries {
        assert!(
            off.is_multiple_of(4) && (off as usize) < code.len(),
            "[{label}] invalid entry 0x{key:08X} -> {off}"
        );
    }

    let words = code.len() / 4;
    for wi in 0..words {
        let off = wi * 4;
        let insn = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
        let rel_words: Option<i64> = if (insn & 0x7C00_0000) == 0x1400_0000 {
            Some(sign_ext_i64(insn & 0x03FF_FFFF, 26))
        } else if (insn & 0xFF00_0010) == 0x5400_0000
            || (insn & 0x7E00_0000) == 0x3400_0000
        {
            Some(sign_ext_i64((insn >> 5) & 0x7_FFFF, 19))
        } else if (insn & 0x7E00_0000) == 0x3600_0000 {
            Some(sign_ext_i64((insn >> 5) & 0x3FFF, 14))
        } else {
            None
        };
        if let Some(delta) = rel_words {
            let target = wi as i64 + delta;
            assert!(
                target >= 0 && (target as usize) < words,
                "[{label}] branch out of bounds at word {wi} -> {target} (len={words})"
            );
        }
    }

    let candidates = if cfg!(target_arch = "aarch64") {
        vec!["aarch64-linux-gnu-objdump", "objdump"]
    } else {
        vec!["aarch64-linux-gnu-objdump"]
    };
    let objdump = candidates.into_iter().find(|bin| {
        std::process::Command::new(bin)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("GNU"))
    });
    if let Some(bin) = objdump {
        let path = std::env::temp_dir().join(format!(
            "quench_ir_stage2_{}_{label}.bin",
            std::process::id()
        ));
        std::fs::write(&path, code).expect("write temp a64 bin");
        let output = std::process::Command::new(bin)
            .args(["-D", "-b", "binary", "-m", "aarch64"])
            .arg(&path)
            .output()
            .expect("run aarch64 objdump");
        let _ = std::fs::remove_file(&path);
        assert!(output.status.success(), "[{label}] objdump failed");
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines() {
            let Some((addr_part, rest)) = line.split_once(':') else {
                continue;
            };
            if addr_part.trim().is_empty() || !addr_part.trim().chars().all(|c| c.is_ascii_hexdigit()) {
                continue;
            }
            let trimmed = rest.trim();
            assert!(!trimmed.contains(".inst") && !trimmed.contains("undefined"), "[{label}] bad insn: {line}");
            if let Some((_, disasm)) = trimmed.split_once('\t') {
                let bytes = disasm.as_bytes();
                let mut i = 0;
                while i + 2 < bytes.len() {
                    if (bytes[i] == b'x' || bytes[i] == b'w')
                        && bytes[i + 1] == b'1'
                        && bytes[i + 2] == b'8'
                    {
                        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
                        let next_ok = i + 3 == bytes.len() || !bytes[i + 3].is_ascii_alphanumeric();
                        assert!(!(prev_ok && next_ok), "[{label}] forbidden x18/w18: {line}");
                    }
                    i += 1;
                }
            }
        }
    }
}

fn build_32gpr_ir_fn() -> IrFunction {
    let mut f = IrFunction::new();
    f.entry_guest_pc = BASE;
    f.entry_thumb = false;
    f.is_entry = true;

    // Block 0: seed r16..r31 from r0..r7 and initialize loop counter in r31.
    let b0 = f.begin_block(BASE, false);
    let mut inputs = [quench::ir::VReg::NONE; 8];
    for (i, slot) in inputs.iter_mut().enumerate() {
        let v = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: v, reg: GuestReg(i as u8) });
        *slot = v;
    }
    for g in 16u8..31u8 {
        let idx = (g - 16) as usize;
        let a = inputs[idx & 7];
        let b = inputs[(idx + 3) & 7];
        let mix = f.alloc_vreg();
        let op = match idx % 3 {
            0 => AluOp::Add,
            1 => AluOp::Xor,
            _ => AluOp::Sub,
        };
        f.push_op(IrOp::Alu {
            dst: mix,
            op,
            lhs: a,
            rhs: b,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        let c = f.alloc_vreg();
        f.push_op(IrOp::AluImm {
            dst: c,
            op: AluOp::Add,
            lhs: mix,
            imm: ((idx as i32) + 1) * 0x1021,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(g), src: c });
    }
    let cnt = f.alloc_vreg();
    f.push_op(IrOp::Const { dst: cnt, val: 4, width: IrWidth::W32 });
    f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(31), src: cnt });
    f.push_op(IrOp::Branch { target_block: 1 });
    f.end_block(b0);

    // Block 1: counted loop mixing r16..r30 heavily (exceeds both x64 10-reg and a64 3-reg pools).
    let b1 = f.begin_block(BASE + 0x100, false);
    for g in 16u8..31u8 {
        let next = 16 + ((g - 16 + 1) % 15);
        let vx = f.alloc_vreg();
        let vy = f.alloc_vreg();
        let vz = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: vx, reg: GuestReg(g) });
        f.push_op(IrOp::ReadGuestGpr { dst: vy, reg: GuestReg(next) });
        f.push_op(IrOp::Alu {
            dst: vz,
            op: if g & 1 == 0 { AluOp::Add } else { AluOp::Xor },
            lhs: vx,
            rhs: vy,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(g), src: vz });
    }
    let c_cur = f.alloc_vreg();
    let c_nxt = f.alloc_vreg();
    f.push_op(IrOp::ReadGuestGpr { dst: c_cur, reg: GuestReg(31) });
    f.push_op(IrOp::AluImm {
        dst: c_nxt,
        op: AluOp::Sub,
        lhs: c_cur,
        imm: 1,
        width: IrWidth::W32,
        set_flags: FlagMask::NZCV,
    });
    f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(31), src: c_nxt });
    f.push_op(IrOp::BranchCond { cond: IrCond::Ne, target_block: b1, fallthrough_block: 2 });
    f.end_block(b1);

    // Block 2: write results to r0..r3 and guest RAM at [r8 + {0, 4, 8, 12}], then return.
    let b2 = f.begin_block(BASE + 0x200, false);
    let base = f.alloc_vreg();
    f.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(8) });
    for i in 0..4u8 {
        let lo = f.alloc_vreg();
        let hi = f.alloc_vreg();
        let sum = f.alloc_vreg();
        f.push_op(IrOp::ReadGuestGpr { dst: lo, reg: GuestReg(16 + i * 2) });
        f.push_op(IrOp::ReadGuestGpr { dst: hi, reg: GuestReg(24 + (i % 7)) });
        f.push_op(IrOp::Alu {
            dst: sum,
            op: AluOp::Xor,
            lhs: lo,
            rhs: hi,
            width: IrWidth::W32,
            set_flags: FlagMask::NONE,
        });
        f.push_op(IrOp::WriteGuestGpr { reg: GuestReg(i), src: sum });
        f.push_op(IrOp::Store {
            base,
            disp: (i as i32) * 4,
            src: sum,
            width: IrWidth::W32,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
    }
    let lr = f.alloc_vreg();
    f.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
    f.push_op(IrOp::Return { target: lr });
    f.end_block(b2);

    f.compute_preds_and_loops();
    f
}

fn eval_32gpr_reference(inputs: [u32; 8]) -> [u32; 4] {
    let mut g = [0u32; 32];
    for idx in 0..15usize {
        let a = inputs[idx & 7];
        let b = inputs[(idx + 3) & 7];
        let mix = match idx % 3 {
            0 => a.wrapping_add(b),
            1 => a ^ b,
            _ => a.wrapping_sub(b),
        };
        g[16 + idx] = mix.wrapping_add(((idx as u32) + 1) * 0x1021);
    }
    for _ in 0..4 {
        for r in 16..31usize {
            let next = 16 + ((r - 16 + 1) % 15);
            g[r] = if r & 1 == 0 {
                g[r].wrapping_add(g[next])
            } else {
                g[r] ^ g[next]
            };
        }
    }
    let mut out = [0u32; 4];
    for i in 0..4usize {
        out[i] = g[16 + i * 2] ^ g[24 + (i % 7)];
    }
    out
}

#[test]
fn synthetic_32gpr_ir_exec_and_a64_structural() {
    let inputs = [
        0x1234_5678u32,
        0x9ABC_DEF0,
        0x0FED_CBA9,
        0x8765_4321,
        0xDEAD_BEEF,
        0xCAFE_BABE,
        0x1357_2468,
        0x2468_ACE0,
    ];
    let expected = eval_32gpr_reference(inputs);

    let mut func = build_32gpr_ir_fn();
    assert!(verify_ir(&func).is_ok(), "raw 32-GPR IR failed verify_ir");

    let x64_opts = CompileOptions::default();
    let mut opt_scratch = IrOptScratch::new();
    optimize_function(&mut func, x64_opts, &mut opt_scratch);
    assert!(verify_ir(&func).is_ok(), "optimized 32-GPR IR failed verify_ir");

    let x64_img = compile_ir_function_x64(&func, x64_opts, RegCacheConfig::x86_64_generic32());
    #[cfg(target_arch = "x86_64")]
    {
        let x64_loaded = x64_img.into_loaded_exec().expect("load 32-GPR x64 image");
        let ram = RamInit::default();
        let mut init = InitState::default();
        init.r[..8].copy_from_slice(&inputs);
        init.r[8] = HEAP + 0x40;
        let snap = run_one(&x64_loaded, BASE, &init, &ram, MemoryMode::PageTable);
        assert_eq!(snap.exit, EXIT_NONE);
        assert_eq!(&snap.r[..4], &expected);
        for (i, &exp) in expected.iter().enumerate() {
            let off = 0x40 + i * 4;
            let got = u32::from_le_bytes(snap.heap[off..off + 4].try_into().unwrap());
            assert_eq!(got, exp, "RAM word {i} mismatch");
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = x64_img;

    let a64_opts = CompileOptions {
        target: HostArch::AArch64,
        ..CompileOptions::default()
    };
    let a64_img = compile_ir_function_a64(&func, a64_opts, RegCacheConfig::aarch64_arm32());
    verify_a64_structural_and_objdump("synthetic_32gpr", &a64_img);
    #[cfg(target_arch = "aarch64")]
    {
        let a64_loaded = a64_img.into_loaded_exec().expect("load 32-GPR a64 image");
        let ram = RamInit::default();
        let mut init = InitState::default();
        init.r[..8].copy_from_slice(&inputs);
        init.r[8] = HEAP + 0x40;
        let snap = run_one(&a64_loaded, BASE, &init, &ram, MemoryMode::PageTable);
        assert_eq!(snap.exit, EXIT_NONE);
        assert_eq!(&snap.r[..4], &expected);
        for (i, &exp) in expected.iter().enumerate() {
            let off = 0x40 + i * 4;
            let got = u32::from_le_bytes(snap.heap[off..off + 4].try_into().unwrap());
            assert_eq!(got, exp, "A64 RAM word {i} mismatch");
        }
    }

    // LoadFusedAlu test (`Add`, `Sub`, `Cmp`, `And`, `Or`, `Xor`) on Fastmem unmasked vs PageTable.
    let mut fused_fn = IrFunction::new();
    fused_fn.entry_guest_pc = BASE;
    fused_fn.is_entry = true;
    let bf = fused_fn.begin_block(BASE, false);
    let cases = [
        (0u8, AluOp::Add, FlagMask::NONE, 10u8),
        (1u8, AluOp::Sub, FlagMask::NONE, 11u8),
        (2u8, AluOp::And, FlagMask::NONE, 12u8),
        (3u8, AluOp::Or, FlagMask::NONE, 9u8),
        (4u8, AluOp::Xor, FlagMask::NONE, 6u8),
        (5u8, AluOp::Cmp, FlagMask::NZCV, 7u8),
    ];
    let acc_init = fused_fn.alloc_vreg();
    fused_fn.push_op(IrOp::ReadGuestGpr { dst: acc_init, reg: GuestReg(8) });
    let mut prev_acc = acc_init;
    for (idx, &(ptr_reg, op, flags, out_reg)) in cases.iter().enumerate() {
        let base = fused_fn.alloc_vreg();
        let ld = fused_fn.alloc_vreg();
        fused_fn.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(ptr_reg) });
        fused_fn.push_op(IrOp::Load {
            dst: ld,
            base,
            disp: 0,
            width: IrWidth::W32,
            signed: false,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
        if op == AluOp::Cmp {
            fused_fn.push_op(IrOp::Alu {
                dst: quench::ir::VReg::NONE,
                op,
                lhs: prev_acc,
                rhs: ld,
                width: IrWidth::W32,
                set_flags: flags,
            });
            let _ = (idx, out_reg);
        } else {
            let res = fused_fn.alloc_vreg();
            let (lhs, rhs) = if idx == 0 { (ld, prev_acc) } else { (prev_acc, ld) };
            fused_fn.push_op(IrOp::Alu {
                dst: res,
                op,
                lhs,
                rhs,
                width: IrWidth::W32,
                set_flags: flags,
            });
            fused_fn.push_op(IrOp::WriteGuestGpr { reg: GuestReg(out_reg), src: res });
            prev_acc = res;
        }
    }
    let lr = fused_fn.alloc_vreg();
    fused_fn.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
    fused_fn.push_op(IrOp::Return { target: lr });
    fused_fn.end_block(bf);
    assert!(verify_ir(&fused_fn).is_ok());

    let fast_opts = CompileOptions {
        memory_mode: MemoryMode::Fastmem { mask: None },
        ..CompileOptions::default()
    };
    let mut fused_opt = IrFunction {
        ops: fused_fn.ops.clone(),
        blocks: fused_fn.blocks.clone(),
        page_groups: fused_fn.page_groups.clone(),
        guest_to_block: fused_fn.guest_to_block.clone(),
        next_vreg: fused_fn.next_vreg,
        entry_guest_pc: fused_fn.entry_guest_pc,
        entry_thumb: fused_fn.entry_thumb,
        func_idx: fused_fn.func_idx,
        is_entry: fused_fn.is_entry,
    };
    optimize_function(&mut fused_opt, fast_opts, &mut opt_scratch);
    assert!(verify_ir(&fused_opt).is_ok());
    for target_op in [
        FusedAluOp::Add,
        FusedAluOp::Sub,
        FusedAluOp::And,
        FusedAluOp::Or,
        FusedAluOp::Xor,
        FusedAluOp::Cmp,
    ] {
        assert!(
            fused_opt
                .ops
                .iter()
                .any(|o| matches!(o, IrOp::LoadFusedAlu { op, .. } if *op == target_op)),
            "expected LoadFusedAlu::{target_op:?} in optimized IR"
        );
    }

    #[cfg(target_arch = "x86_64")]
    {
        let pt_img = compile_ir_function_x64(
            &fused_fn,
            CompileOptions::default(),
            RegCacheConfig::x86_64_arm32(),
        );
        let fm_img = compile_ir_function_x64(&fused_fn, fast_opts, RegCacheConfig::x86_64_arm32());
        let pt_loaded = pt_img.into_loaded_exec().expect("load pt fused");
        let fm_loaded = fm_img.into_loaded_exec().expect("load fm fused");
        let mut ram = RamInit::default();
        let vals = [0x1111_2222u32, 0x0102_0304, 0xFF0F_FFFF, 0x00F0_0001, 0x5A5A_A5A5, 0x3333_3333];
        for (i, &v) in vals.iter().enumerate() {
            ram.write_heap_u32(HEAP + (i as u32) * 4, v);
        }
        let mut init = InitState::default();
        for i in 0..6u32 {
            init.r[i as usize] = HEAP + i * 4;
        }
        init.r[8] = 0x8000_0005;
        let pt_snap = run_one(&pt_loaded, BASE, &init, &ram, MemoryMode::PageTable);
        let fm_snap = run_one(&fm_loaded, BASE, &init, &ram, MemoryMode::Fastmem { mask: None });
        assert_snapshots_eq("load_fused_alu", &pt_snap, &fm_snap, false);

        let a0 = init.r[8].wrapping_add(vals[0]);
        let a1 = a0.wrapping_sub(vals[1]);
        let a2 = a1 & vals[2];
        let a3 = a2 | vals[3];
        let a4 = a3 ^ vals[4];
        assert_eq!((fm_snap.r[10], fm_snap.r[11], fm_snap.r[12], fm_snap.r[9], fm_snap.r[6]), (a0, a1, a2, a3, a4));
        let diff = a4.wrapping_sub(vals[5]);
        assert_eq!(fm_snap.n, ((diff >> 31) & 1) as u8);
        assert_eq!(fm_snap.z, u8::from(diff == 0));
        assert_eq!(fm_snap.c, u8::from(a4 >= vals[5]));
        assert_eq!(
            fm_snap.v,
            u8::from(((a4 ^ vals[5]) & (a4 ^ diff) & 0x8000_0000) != 0)
        );
    }

    // Synthetic page_group negative-disp + wraparound verification (optimizer + x64 + a64).
    let mut pg_fn = IrFunction::new();
    pg_fn.entry_guest_pc = BASE;
    pg_fn.is_entry = true;
    let bp = pg_fn.begin_block(BASE, false);
    let base = pg_fn.alloc_vreg();
    pg_fn.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(0) });
    for (idx, disp) in [-8i32, -4, 0, 4, 8, 12].iter().enumerate() {
        let dst = pg_fn.alloc_vreg();
        pg_fn.push_op(IrOp::Load {
            dst,
            base,
            disp: *disp,
            width: IrWidth::W32,
            signed: false,
            big_endian: false,
            page_group: NO_PAGE_GROUP,
        });
        pg_fn.push_op(IrOp::WriteGuestGpr { reg: GuestReg(4 + idx as u8), src: dst });
    }
    let lr = pg_fn.alloc_vreg();
    pg_fn.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
    pg_fn.push_op(IrOp::Return { target: lr });
    pg_fn.end_block(bp);

    let mut pg_opt = pg_fn;
    optimize_function(&mut pg_opt, CompileOptions::default(), &mut opt_scratch);
    assert!(verify_ir(&pg_opt).is_ok());
    assert!(!pg_opt.page_groups.is_empty(), "expected page_group coalescing on contiguous loads");

    let pg_a64 = compile_ir_function_a64(&pg_opt, a64_opts, RegCacheConfig::aarch64_arm32());
    verify_a64_structural_and_objdump("synthetic_page_group_neg_wrap", &pg_a64);

    #[cfg(target_arch = "x86_64")]
    {
        let pg_x64 = compile_ir_function_x64(
            &pg_opt,
            CompileOptions::default(),
            RegCacheConfig::x86_64_arm32(),
        );
        let pg_loaded = pg_x64.into_loaded_exec().expect("load page_group x64");
        let mut ram = RamInit::default();
        for i in 0..WRAP_SIZE / 4 {
            let w = 0xBEEF_1000u32.wrapping_add(i as u32);
            ram.wrap[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut init = InitState::default();
        init.r[0] = 0xFFFF_FFF8; // offsets -8..+12 wrap from 0xFFFF_FFF0 through 0x0000_0004!
        let snap = run_one(&pg_loaded, BASE, &init, &ram, MemoryMode::PageTable);
        assert_eq!(snap.exit, EXIT_NONE);
        for (idx, disp) in [-8i32, -4, 0, 4, 8, 12].iter().enumerate() {
            let addr = init.r[0].wrapping_add(*disp as u32);
            let off = addr.wrapping_sub(WRAP_BASE) as usize;
            let exp = u32::from_le_bytes(ram.wrap[off..off + 4].try_into().unwrap());
            assert_eq!(snap.r[4 + idx], exp, "wrap page_group disp={disp} addr=0x{addr:08X}");
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Wave 4 Adversarial Regression Suite
// ---------------------------------------------------------------------------

#[test]
fn reg_return_and_jump_indirect_with_dirty_hot_cache_r10() {
    let mut b = Builder::new(BASE);

    let emit_dirty_r5_to_r11 = |b: &mut Builder| {
        b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 5, 1, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_EOR, false, 5, 6, 2, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_ADD, false, 6, 7, 3, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_EOR, false, 7, 8, 0, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_ADD, false, 8, 9, 1, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_EOR, false, 9, 10, 2, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_ADD, false, 10, 11, 3, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_ADD, false, 7, 7, 10, LSL, 1));
        b.arm(dp_reg_imm(AL, OP_EOR, false, 10, 10, 7, ROR, 3));
        b.arm(dp_reg_imm(AL, OP_ADD, false, 7, 7, 11, LSL, 2));
        b.arm(dp_reg_imm(AL, OP_EOR, false, 10, 10, 5, LSL, 1));
    };

    // Ends with `BX lr` while all dynamic HotRegCache slots (including R10) hold dirty GPRs.
    let ret_dirty_fn = b.addr();
    emit_dirty_r5_to_r11(&mut b);
    b.arm(bx(AL, 14));

    // Preserves r0..r12 untouched so snapshots observe every dirty GPR flushed before `BX r12`.
    let jmp_target_fn = b.addr();
    b.arm(bx(AL, 14));

    // Ends with `BX r12` (JumpIndirect) while r12 is untouched (reloaded from backing mem).
    let jmp_dirty_fn = b.addr();
    emit_dirty_r5_to_r11(&mut b);
    b.arm(bx(AL, 12));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (ret_dirty_fn, SeedSource::Entry),
            (jmp_dirty_fn, SeedSource::Entry),
            (jmp_target_fn, SeedSource::Call),
        ],
    );

    let r0 = 0x1357_9BDFu32;
    let r1 = 0x2468_ACE1u32;
    let r2 = 0xDEAD_BEEFu32;
    let r3 = 0xCAFE_BABEu32;
    let exp_r5 = r0.wrapping_add(r1);
    let exp_r6 = exp_r5 ^ r2;
    let mut exp_r7 = exp_r6.wrapping_add(r3);
    let exp_r8 = exp_r7 ^ r0;
    let exp_r9 = exp_r8.wrapping_add(r1);
    let mut exp_r10 = exp_r9 ^ r2;
    let exp_r11 = exp_r10.wrapping_add(r3);
    exp_r7 = exp_r7.wrapping_add(exp_r10 << 1);
    exp_r10 ^= exp_r7.rotate_right(3);
    exp_r7 = exp_r7.wrapping_add(exp_r11 << 2);
    exp_r10 ^= exp_r5 << 1;

    let ram = RamInit::default();
    let mut init = InitState::default();
    init.r[0] = r0;
    init.r[1] = r1;
    init.r[2] = r2;
    init.r[3] = r3;
    init.r[12] = jmp_target_fn;

    for (label, entry) in [
        ("reg_ret_dirty_r10", ret_dirty_fn),
        ("reg_jmp_indirect_dirty_r10", jmp_dirty_fn),
    ] {
        for (mode_name, opts) in [
            ("pagetable", CompileOptions::default()),
            (
                "fastmem_unmasked",
                CompileOptions {
                    memory_mode: MemoryMode::Fastmem { mask: None },
                    ..CompileOptions::default()
                },
            ),
            (
                "fastmem_masked",
                CompileOptions {
                    memory_mode: MemoryMode::Fastmem { mask: Some(MASKED_MASK) },
                    ..CompileOptions::default()
                },
            ),
            ("turbo", CompileOptions::turbo_fastmem(None)),
        ] {
            let snap = assert_direct_eq_ir(
                &format!("{label}/{mode_name}"),
                &program,
                entry,
                &init,
                &ram,
                opts,
            );
            assert_eq!(
                &snap.r[5..12],
                &[exp_r5, exp_r6, exp_r7, exp_r8, exp_r9, exp_r10, exp_r11],
                "[{label}/{mode_name}] dirty upper GPRs clobbered across return/indirect jump"
            );
            assert_eq!(snap.exit, EXIT_NONE);
        }
    }
}

#[test]
fn reg_w64_big_endian_cold_read_and_write_fp_double_page_group() {
    // (a) W64 big_endian: true Load hitting PageTable slow-path (low/high halves must not swap).
    let mut be64_fn = IrFunction::new();
    be64_fn.entry_guest_pc = BASE;
    be64_fn.is_entry = true;
    let b0 = be64_fn.begin_block(BASE, false);
    let src_ptr = be64_fn.alloc_vreg();
    let out_ptr = be64_fn.alloc_vreg();
    let val = be64_fn.alloc_vreg();
    let lo = be64_fn.alloc_vreg();
    let hi = be64_fn.alloc_vreg();
    let lr = be64_fn.alloc_vreg();
    be64_fn.push_op(IrOp::ReadGuestGpr { dst: src_ptr, reg: GuestReg(0) });
    be64_fn.push_op(IrOp::ReadGuestGpr { dst: out_ptr, reg: GuestReg(1) });
    be64_fn.push_op(IrOp::Load {
        dst: val,
        base: src_ptr,
        disp: 0,
        width: IrWidth::W64,
        signed: false,
        big_endian: true,
        page_group: NO_PAGE_GROUP,
    });
    be64_fn.push_op(IrOp::Store {
        base: out_ptr,
        disp: 0,
        src: val,
        width: IrWidth::W64,
        big_endian: false,
        page_group: NO_PAGE_GROUP,
    });
    be64_fn.push_op(IrOp::Load {
        dst: lo,
        base: out_ptr,
        disp: 0,
        width: IrWidth::W32,
        signed: false,
        big_endian: false,
        page_group: NO_PAGE_GROUP,
    });
    be64_fn.push_op(IrOp::WriteGuestGpr { reg: GuestReg(4), src: lo });
    be64_fn.push_op(IrOp::Load {
        dst: hi,
        base: out_ptr,
        disp: 4,
        width: IrWidth::W32,
        signed: false,
        big_endian: false,
        page_group: NO_PAGE_GROUP,
    });
    be64_fn.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: hi });
    be64_fn.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
    be64_fn.push_op(IrOp::Return { target: lr });
    be64_fn.end_block(b0);
    assert!(verify_ir(&be64_fn).is_ok(), "be64_fn failed verify_ir");

    let slow_bytes = [0x01u8, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF];
    let expected_u64 = u64::from_be_bytes(slow_bytes);
    let expected_lo = expected_u64 as u32;
    let expected_hi = (expected_u64 >> 32) as u32;

    let mut be_ram = RamInit::default();
    be_ram.slow[..8].copy_from_slice(&slow_bytes);
    let mut be_init = InitState::default();
    be_init.r[0] = SLOW_BASE;
    be_init.r[1] = HEAP + 0x40;

    let a64_opts = CompileOptions {
        target: HostArch::AArch64,
        ..CompileOptions::default()
    };
    let be_a64_img = compile_ir_function_a64(&be64_fn, a64_opts, RegCacheConfig::aarch64_arm32());
    verify_a64_structural_and_objdump("reg_w64_be_cold_read", &be_a64_img);

    let be_x64_img = compile_ir_function_x64(
        &be64_fn,
        CompileOptions::default(),
        RegCacheConfig::x86_64_arm32(),
    );
    #[cfg(target_arch = "x86_64")]
    {
        let loaded = be_x64_img.into_loaded_exec().expect("load be64 x64");
        let mut m = Machine::from_init(&be_init, &be_ram, &HOST);
        m.run(&loaded, BASE, be_init.budget);
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert!(m.host.slow_reads >= 2, "expected W64 cold slow-path read callbacks");
        let got_u64 = u64::from_le_bytes(m.host.heap[0x40..0x48].try_into().unwrap());
        assert_eq!(got_u64, expected_u64, "W64 big-endian cold read halves swapped");
        assert_eq!(m.ctx.r[4], expected_lo);
        assert_eq!(m.ctx.r[5], expected_hi);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = be_x64_img;

    #[cfg(target_arch = "aarch64")]
    {
        let loaded = be_a64_img.into_loaded_exec().expect("load be64 a64");
        let mut m = Machine::from_init(&be_init, &be_ram, &HOST);
        m.run(&loaded, BASE, be_init.budget);
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert!(m.host.slow_reads >= 2, "expected A64 W64 cold slow-path read callbacks");
        let got_u64 = u64::from_le_bytes(m.host.heap[0x40..0x48].try_into().unwrap());
        assert_eq!(got_u64, expected_u64, "A64 W64 big-endian cold read halves swapped");
        assert_eq!(m.ctx.r[4], expected_lo);
        assert_eq!(m.ctx.r[5], expected_hi);
    }

    // (b) page_group write burst with WriteGuestFp { double: true } from GuestFpD (d2 != d4) & Const.
    let d2_bits = 0x401A_6666_6666_6666u64; // 6.6f64
    let const_bits = 0x4009_21FB_5444_2D18u64; // pi (f64)

    let mut pg_fp_a64 = IrFunction::new();
    pg_fp_a64.entry_guest_pc = BASE;
    pg_fp_a64.is_entry = true;
    let bp = pg_fp_a64.begin_block(BASE, false);
    let base = pg_fp_a64.alloc_vreg();
    let d2_v = pg_fp_a64.alloc_vreg();
    let c_v = pg_fp_a64.alloc_vreg();
    let lr2 = pg_fp_a64.alloc_vreg();
    pg_fp_a64.push_op(IrOp::ReadGuestGpr { dst: base, reg: GuestReg(0) });
    pg_fp_a64.push_op(IrOp::ReadGuestFp { dst: d2_v, reg: 2, double: true });
    pg_fp_a64.push_op(IrOp::Const { dst: c_v, val: const_bits, width: IrWidth::W64 });
    pg_fp_a64.push_op(IrOp::StoreFp {
        base,
        disp: 0,
        src: d2_v,
        double: true,
        big_endian: false,
        page_group: 0,
    });
    pg_fp_a64.push_op(IrOp::WriteGuestFp { reg: 4, src: d2_v, double: true });
    pg_fp_a64.push_op(IrOp::StoreFp {
        base,
        disp: 8,
        src: c_v,
        double: true,
        big_endian: false,
        page_group: 0,
    });
    pg_fp_a64.push_op(IrOp::WriteGuestFp { reg: 5, src: c_v, double: true });
    pg_fp_a64.push_op(IrOp::ReadGuestGpr { dst: lr2, reg: GuestReg(14) });
    pg_fp_a64.push_op(IrOp::Return { target: lr2 });
    pg_fp_a64.end_block(bp);
    pg_fp_a64.page_groups.push(PageGroupInfo {
        base,
        min_disp: 0,
        span: 16,
        is_write: true,
        count: 2,
    });
    assert!(verify_ir(&pg_fp_a64).is_ok(), "pg_fp_a64 failed verify_ir");

    let pg_fp_a64_img =
        compile_ir_function_a64(&pg_fp_a64, a64_opts, RegCacheConfig::aarch64_arm32());
    verify_a64_structural_and_objdump("reg_write_fp_d_page_group", &pg_fp_a64_img);

    // Sibling x86_64/portable IR feeding the constant double via FpFromGpr (read_fp_xmm requires FP VLoc on x64).
    let mut pg_fp_x64 = IrFunction::new();
    pg_fp_x64.entry_guest_pc = BASE;
    pg_fp_x64.is_entry = true;
    let bx = pg_fp_x64.begin_block(BASE, false);
    let x_base = pg_fp_x64.alloc_vreg();
    let x_d2 = pg_fp_x64.alloc_vreg();
    let x_clo = pg_fp_x64.alloc_vreg();
    let x_chi = pg_fp_x64.alloc_vreg();
    let x_c_fp = pg_fp_x64.alloc_vreg();
    let x_lr = pg_fp_x64.alloc_vreg();
    pg_fp_x64.push_op(IrOp::ReadGuestGpr { dst: x_base, reg: GuestReg(0) });
    pg_fp_x64.push_op(IrOp::ReadGuestFp { dst: x_d2, reg: 2, double: true });
    pg_fp_x64.push_op(IrOp::Const { dst: x_clo, val: const_bits as u32 as u64, width: IrWidth::W32 });
    pg_fp_x64.push_op(IrOp::Const { dst: x_chi, val: const_bits >> 32, width: IrWidth::W32 });
    pg_fp_x64.push_op(IrOp::FpFromGpr {
        dst: x_c_fp,
        src_lo: x_clo,
        src_hi: x_chi,
        double: true,
    });
    pg_fp_x64.push_op(IrOp::StoreFp {
        base: x_base,
        disp: 0,
        src: x_d2,
        double: true,
        big_endian: false,
        page_group: 0,
    });
    pg_fp_x64.push_op(IrOp::WriteGuestFp { reg: 4, src: x_d2, double: true });
    pg_fp_x64.push_op(IrOp::StoreFp {
        base: x_base,
        disp: 8,
        src: x_c_fp,
        double: true,
        big_endian: false,
        page_group: 0,
    });
    pg_fp_x64.push_op(IrOp::WriteGuestFp { reg: 5, src: x_c_fp, double: true });
    pg_fp_x64.push_op(IrOp::ReadGuestGpr { dst: x_lr, reg: GuestReg(14) });
    pg_fp_x64.push_op(IrOp::Return { target: x_lr });
    pg_fp_x64.end_block(bx);
    pg_fp_x64.page_groups.push(PageGroupInfo {
        base: x_base,
        min_disp: 0,
        span: 16,
        is_write: true,
        count: 2,
    });
    assert!(verify_ir(&pg_fp_x64).is_ok(), "pg_fp_x64 failed verify_ir");

    let check_fp_pg = |loaded: &LoadedModule, label: &str| {
        let ram = RamInit::default();
        let mut init = InitState::default();
        init.vfp[4] = d2_bits as u32;
        init.vfp[5] = (d2_bits >> 32) as u32;

        // Hot path (mapped HEAP page)
        init.r[0] = HEAP + 0x80;
        let mut mh = Machine::from_init(&init, &ram, &HOST);
        mh.run(loaded, BASE, init.budget);
        assert_eq!(mh.ctx.exit, EXIT_NONE, "[{label}/hot] early exit");
        assert_eq!(mh.host.slow_writes, 0, "[{label}/hot] unexpected slow write");
        assert_eq!(
            &mh.host.heap[0x80..0x88],
            &d2_bits.to_le_bytes(),
            "[{label}/hot] StoreFp d2 mismatch"
        );
        assert_eq!(
            &mh.host.heap[0x88..0x90],
            &const_bits.to_le_bytes(),
            "[{label}/hot] StoreFp const mismatch"
        );
        assert_eq!(
            [mh.vfp[8], mh.vfp[9]],
            [d2_bits as u32, (d2_bits >> 32) as u32],
            "[{label}/hot] WriteGuestFp d4 <- d2 mismatch"
        );
        assert_eq!(
            [mh.vfp[10], mh.vfp[11]],
            [const_bits as u32, (const_bits >> 32) as u32],
            "[{label}/hot] WriteGuestFp d5 <- const mismatch"
        );

        // Cold slow-path (unmapped SLOW_BASE)
        init.r[0] = SLOW_BASE;
        let mut mc = Machine::from_init(&init, &ram, &HOST);
        mc.run(loaded, BASE, init.budget);
        assert_eq!(mc.ctx.exit, EXIT_NONE, "[{label}/cold] early exit");
        assert!(mc.host.slow_writes >= 4, "[{label}/cold] expected slow write callbacks");
        assert_eq!(
            &mc.host.slow[0..8],
            &d2_bits.to_le_bytes(),
            "[{label}/cold] StoreFp d2 mismatch"
        );
        assert_eq!(
            &mc.host.slow[8..16],
            &const_bits.to_le_bytes(),
            "[{label}/cold] StoreFp const mismatch"
        );
        assert_eq!(
            [mc.vfp[8], mc.vfp[9]],
            [d2_bits as u32, (d2_bits >> 32) as u32],
            "[{label}/cold] WriteGuestFp d4 <- d2 mismatch"
        );
        assert_eq!(
            [mc.vfp[10], mc.vfp[11]],
            [const_bits as u32, (const_bits >> 32) as u32],
            "[{label}/cold] WriteGuestFp d5 <- const mismatch"
        );
    };

    let pg_fp_x64_img = compile_ir_function_x64(
        &pg_fp_x64,
        CompileOptions::default(),
        RegCacheConfig::x86_64_arm32(),
    );
    #[cfg(target_arch = "x86_64")]
    {
        let loaded = pg_fp_x64_img.into_loaded_exec().expect("load pg_fp_x64");
        check_fp_pg(&loaded, "pg_fp_x64");
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = pg_fp_x64_img;

    #[cfg(target_arch = "aarch64")]
    {
        let loaded = pg_fp_a64_img.into_loaded_exec().expect("load pg_fp_a64");
        check_fp_pg(&loaded, "pg_fp_a64");
    }
}

#[test]
fn reg_partial_flag_fusion_and_budget_live_flags() {
    // (a) Z-only setter followed by Cs-reading BranchCond must NOT fuse onto EFLAGS.CF!
    let mut pf = IrFunction::new();
    pf.entry_guest_pc = BASE;
    pf.is_entry = true;
    let b0 = pf.begin_block(BASE, false);
    let a = pf.alloc_vreg();
    let b_v = pf.alloc_vreg();
    let diff = pf.alloc_vreg();
    pf.push_op(IrOp::ReadGuestGpr { dst: a, reg: GuestReg(0) });
    pf.push_op(IrOp::ReadGuestGpr { dst: b_v, reg: GuestReg(1) });
    pf.push_op(IrOp::Alu {
        dst: diff,
        op: AluOp::Sub,
        lhs: a,
        rhs: b_v,
        width: IrWidth::W32,
        set_flags: FlagMask::Z,
    });
    pf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: diff });
    pf.push_op(IrOp::BranchCond { cond: IrCond::Cs, target_block: 1, fallthrough_block: 2 });
    pf.end_block(b0);

    let b1 = pf.begin_block(BASE + 0x10, false);
    let c_taken = pf.alloc_vreg();
    let lr1 = pf.alloc_vreg();
    pf.push_op(IrOp::Const { dst: c_taken, val: 0x1111, width: IrWidth::W32 });
    pf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(4), src: c_taken });
    pf.push_op(IrOp::ReadGuestGpr { dst: lr1, reg: GuestReg(14) });
    pf.push_op(IrOp::Return { target: lr1 });
    pf.end_block(b1);

    let b2 = pf.begin_block(BASE + 0x20, false);
    let c_fall = pf.alloc_vreg();
    let lr2 = pf.alloc_vreg();
    pf.push_op(IrOp::Const { dst: c_fall, val: 0x2222, width: IrWidth::W32 });
    pf.push_op(IrOp::WriteGuestGpr { reg: GuestReg(4), src: c_fall });
    pf.push_op(IrOp::ReadGuestGpr { dst: lr2, reg: GuestReg(14) });
    pf.push_op(IrOp::Return { target: lr2 });
    pf.end_block(b2);

    pf.compute_preds_and_loops();
    assert!(verify_ir(&pf).is_ok(), "partial flag IR failed verify_ir");

    let run_pf = |loaded: &LoadedModule, label: &str| {
        let ram = RamInit::default();
        for (r0, r1, c_in, exp_r4) in [
            (10u32, 5u32, 0u8, 0x2222u32), // EFLAGS.CF=0 would wrongly take Cs if fused!
            (5u32, 10u32, 1u8, 0x1111u32), // EFLAGS.CF=1 would wrongly skip Cs if fused!
            (10u32, 5u32, 1u8, 0x1111u32),
            (5u32, 10u32, 0u8, 0x2222u32),
        ] {
            let mut init = InitState::default();
            init.r[0] = r0;
            init.r[1] = r1;
            init.c = c_in;
            let snap = run_one(loaded, BASE, &init, &ram, MemoryMode::PageTable);
            assert_eq!(snap.exit, EXIT_NONE);
            assert_eq!(
                snap.r[4], exp_r4,
                "[{label}] r0={r0} r1={r1} c_in={c_in}: wrong Cs branch target"
            );
            assert_eq!(snap.r[5], r0.wrapping_sub(r1));
            assert_eq!(snap.c, c_in, "[{label}] Z-only Alu must preserve C");
            assert_eq!(snap.z, u8::from(r0 == r1));
        }
    };

    let pf_x64 = compile_ir_function_x64(
        &pf,
        CompileOptions::default(),
        RegCacheConfig::x86_64_arm32(),
    );
    #[cfg(target_arch = "x86_64")]
    run_pf(&pf_x64.into_loaded_exec().expect("load pf x64"), "pf_x64");
    #[cfg(not(target_arch = "x86_64"))]
    let _ = pf_x64;

    let a64_opts = CompileOptions {
        target: HostArch::AArch64,
        ..CompileOptions::default()
    };
    let pf_a64 = compile_ir_function_a64(&pf, a64_opts, RegCacheConfig::aarch64_arm32());
    verify_a64_structural_and_objdump("reg_partial_flag_fusion", &pf_a64);
    #[cfg(target_arch = "aarch64")]
    run_pf(&pf_a64.into_loaded_exec().expect("load pf a64"), "pf_a64");

    // (b) CMP r0, r1; B loop_hdr where loop_hdr begins with BudgetCheck; B.EQ eq_lbl
    //     + counted loop with dead flags entering BudgetCheck.
    let mut b = Builder::new(BASE);

    let live_z_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0)); // cmp r0, r1
    let j_to_hdr = b.arm(0);
    let loop_hdr = b.addr();
    let j_eq = b.arm(0); // b.eq eq_lbl (reads Z across BudgetCheck!)
    b.arm(dp_imm(AL, OP_ADD, false, 3, 3, 1, 0));
    b.arm(dp_imm(AL, OP_SUB, true, 2, 2, 1, 0));
    let j_back = b.arm(0);
    b.arm(dp_imm(AL, OP_MOV, false, 0, 4, 0x33, 0));
    b.arm(bx(AL, 14));
    let eq_lbl = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 4, 0x77, 0));
    b.arm(bx(AL, 14));
    b.patch_arm(j_to_hdr, b_cond(AL, j_to_hdr, loop_hdr));
    b.patch_arm(j_eq, b_cond(EQ, j_eq, eq_lbl));
    b.patch_arm(j_back, b_cond(NE, j_back, loop_hdr));

    let dead_flag_loop_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0)); // dead before BudgetCheck
    let j_d_hdr = b.arm(0);
    let d_hdr = b.addr();
    b.arm(dp_imm(AL, OP_ADD, false, 3, 3, 1, 0));
    b.arm(dp_imm(AL, OP_SUB, true, 2, 2, 1, 0));
    let j_d_back = b.arm(0);
    b.arm(dp_imm(AL, OP_MOV, false, 0, 4, 0x55, 0));
    b.arm(bx(AL, 14));
    b.patch_arm(j_d_hdr, b_cond(AL, j_d_hdr, d_hdr));
    b.patch_arm(j_d_back, b_cond(NE, j_d_back, d_hdr));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (live_z_fn, SeedSource::Entry),
            (dead_flag_loop_fn, SeedSource::Entry),
        ],
    );
    let ram = RamInit::default();

    for (r0, r1, r2, budget, exp_r3, exp_r4, exp_exit) in [
        (9u32, 9u32, 3u32, 100_000i32, 0u32, 0x77u32, EXIT_NONE),
        (9u32, 10u32, 4u32, 100_000i32, 4u32, 0x33u32, EXIT_NONE),
        (9u32, 9u32, 3u32, 1i32, 0u32, 0u32, EXIT_BUDGET),
    ] {
        let mut init = InitState::default();
        init.r[0] = r0;
        init.r[1] = r1;
        init.r[2] = r2;
        init.budget = budget;
        let snap = assert_direct_eq_ir(
            &format!("budget_live_z_{r0}_{r1}_bud{budget}"),
            &program,
            live_z_fn,
            &init,
            &ram,
            CompileOptions::default(),
        );
        assert_eq!(snap.exit, exp_exit);
        assert_eq!(snap.r[3], exp_r3);
        assert_eq!(snap.r[4], exp_r4);
    }

    for budget in [2i32, 100_000i32] {
        let mut init = InitState::default();
        init.r[0] = 7;
        init.r[1] = 7;
        init.r[2] = 5;
        init.budget = budget;
        let opts = CompileOptions::default();
        if budget == 2 {
            // `BudgetCheck::flags_read()` is intentionally `FlagMask::NONE`, so dead flags
            // entering a counted loop's `BudgetCheck` are elided under IR.
            let (_, ir_mod) = compile_loaded_with_opts(&program, &[], opts);
            let ir = run_one(&ir_mod, dead_flag_loop_fn, &init, &ram, opts.memory_mode);
            assert_eq!(ir.exit, EXIT_BUDGET, "[budget_dead_flags_bud2] exit mismatch");
            assert_eq!(ir.budget, 0, "[budget_dead_flags_bud2] budget mismatch");
            let lazy_mod = LoadedModule::empty_lazy(
                opts,
                LazyConfig::default().with_reader(CodeReader::StaticSlice {
                    base: program.text.base,
                    bytes: Arc::from(program.text.bytes.as_slice()),
                }),
            )
            .expect("empty_lazy failed");
            let lz = run_one(&lazy_mod, dead_flag_loop_fn, &init, &ram, opts.memory_mode);
            assert_snapshots_eq("budget_dead_flags_bud2", &ir, &lz, false);
        } else {
            assert_direct_eq_ir(
                &format!("budget_dead_flags_bud{budget}"),
                &program,
                dead_flag_loop_fn,
                &init,
                &ram,
                opts,
            );
        }
    }
}

#[test]
fn reg_ir_x64_zero_rsp_and_standalone_vfp_vector_guard() {
    // 1. Conditional VFP short-vector op (FPSCR.LEN != 0) must execute lane 0 exactly once.
    let mut vb = Builder::new(BASE);
    let vfp_cond_vec_fn = vb.addr();
    vb.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0));
    vb.arm(vfp_dp(EQ, false, 0b0011, false, 8, 8, 16)); // vaddeq.f32 s8, s8, s16 (self-acc!)
    vb.arm(vfp_dp(NE, false, 0b0011, true, 12, 12, 24)); // vsubne.f32 s12, s12, s24 (self-acc!)
    vb.arm(bx(AL, 14));

    let vfp_prog = Program::new(
        Segment::new(BASE, vb.bytes),
        vec![(vfp_cond_vec_fn, SeedSource::Entry)],
    );
    let ram = RamInit::default();
    let mut base_vfp = [0u32; 32];
    for lane in 0..4usize {
        base_vfp[8 + lane] = (3.0f32 + lane as f32).to_bits();
        base_vfp[16 + lane] = (5.0f32 * (lane as f32 + 1.0)).to_bits();
        base_vfp[12 + lane] = (10.0f32 * (lane as f32 + 1.0)).to_bits();
        base_vfp[24 + lane] = (1.0f32 + lane as f32).to_bits();
    }
    for (r0, r1, is_eq) in [(7u32, 7u32, true), (7u32, 8u32, false)] {
        let mut init = InitState::default();
        init.r[0] = r0;
        init.r[1] = r1;
        init.fpscr = 3 << 16; // LEN = 3 (4 lanes), STRIDE = 0 (stride 1)
        init.vfp = base_vfp;
        for (mode_name, opts) in [
            ("pagetable", CompileOptions::default()),
            (
                "fastmem_unmasked",
                CompileOptions {
                    memory_mode: MemoryMode::Fastmem { mask: None },
                    ..CompileOptions::default()
                },
            ),
        ] {
            let snap = assert_direct_eq_ir(
                &format!("vfp_cond_vec_eq{is_eq}/{mode_name}"),
                &vfp_prog,
                vfp_cond_vec_fn,
                &init,
                &ram,
                opts,
            );
            if is_eq {
                assert_eq!(snap.vfp[8], 8.0f32.to_bits(), "lane 0 must execute once (3+5=8)");
                assert_eq!(snap.vfp[9], 14.0f32.to_bits());
                assert_eq!(snap.vfp[10], 20.0f32.to_bits());
                assert_eq!(snap.vfp[11], 26.0f32.to_bits());
                assert_eq!(&snap.vfp[12..16], &base_vfp[12..16]);
            } else {
                assert_eq!(&snap.vfp[8..12], &base_vfp[8..12]);
                assert_eq!(snap.vfp[12], 9.0f32.to_bits(), "lane 0 must execute once (10-1=9)");
                assert_eq!(snap.vfp[13], 18.0f32.to_bits());
                assert_eq!(snap.vfp[14], 27.0f32.to_bits());
                assert_eq!(snap.vfp[15], 36.0f32.to_bits());
            }
        }
    }

    // 2. `ir_default` `thumb_fn` with `push {r4, lr}` must keep `frame_bytes == 0` (exact `sub rsp, 8`).
    let mut tb = Builder::new(BASE);
    let thumb_fn = tb.addr();
    tb.thumb(0xB510); // push {r4, lr}
    tb.thumb(0x242A); // movs r4, #42
    tb.thumb(0x1900); // adds r0, r0, r4
    tb.thumb(0x40A0); // lsls r0, r4
    tb.thumb(0x40E0); // lsrs r0, r4
    tb.thumb(0x4120); // asrs r0, r4
    tb.thumb(0x41E0); // rors r0, r4
    tb.thumb(0x4360); // muls r0, r4
    tb.thumb(0xBD10); // pop {r4, pc}
    tb.align4();

    let thumb_prog = Program::new(
        Segment::new(BASE, tb.bytes),
        vec![(thumb_fn | 1, SeedSource::Entry)],
    );
    let x64_opts = CompileOptions {
        target: HostArch::X86_64,
        ..CompileOptions::default()
    };
    let thumb_x64_img = compile_program(1, 2, &thumb_prog, &[], x64_opts, |_, _| {});
    let code = thumb_x64_img.code_bytes();
    let entry_off = thumb_x64_img
        .entries
        .iter()
        .find(|&&(k, _)| k == (thumb_fn | 1))
        .expect("thumb_fn entry missing")
        .1 as usize;
    assert_eq!(
        &code[entry_off - 4..entry_off],
        &[0x48, 0x83, 0xEC, 0x08],
        "thumb_fn prologue must be exact `sub rsp, 8`"
    );
    let epilogue_rel = code[entry_off..]
        .windows(5)
        .position(|w| w == [0x48, 0x83, 0xC4, 0x08, 0xC3])
        .expect("thumb_fn must use exact `add rsp, 8; ret` epilogue (frame_bytes == 0)");
    let body = &code[entry_off..entry_off + epilogue_rel];
    assert!(
        !body.windows(3).any(|w| w == [0x48, 0x83, 0xEC] || w == [0x48, 0x81, 0xEC]),
        "thumb_fn regressed host RSP inside body (expected frame_bytes == 0)"
    );

    let mut t_init = InitState::default();
    t_init.r[0] = 0x1234;
    t_init.r[4] = 0xCAFE_BABE;
    assert_direct_eq_ir(
        "thumb_fn_zero_rsp_pagetable",
        &thumb_prog,
        thumb_fn | 1,
        &t_init,
        &ram,
        CompileOptions::default(),
    );
    assert_direct_eq_ir(
        "thumb_fn_zero_rsp_fastmem",
        &thumb_prog,
        thumb_fn | 1,
        &t_init,
        &ram,
        CompileOptions {
            memory_mode: MemoryMode::Fastmem { mask: None },
            ..CompileOptions::default()
        },
    );
}

// ---------------------------------------------------------------------------
// 15. Regression: R10 / Flag-Clobber Scratch Pool Exhaustion
// ---------------------------------------------------------------------------

#[test]
fn reg_r10_flag_clobber_and_single_gpr_flag_loop() {
    let mut b = Builder::new(BASE);

    // 1. Straight-line sequence keeping unpinned `r5` live across unfused NZCV-setting ops.
    // Reads `r5` along with multiple other unpinned regs first so `HotRegCache` fills slots
    // including `R10`, then keeps `NZCV` live after each op via conditional instructions / ADC.
    let straight_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 4, 4, 5, LSL, 0));
    b.arm(dp_reg_imm(AL, OP_ADD, false, 6, 6, 7, LSL, 0));
    b.arm(dp_reg_imm(AL, OP_ADD, false, 8, 8, 5, LSL, 0));
    b.arm(dp_imm(AL, OP_CMN, true, 5, 0, 7, 0)); // cmn r5, #7 (clobbers RAX/RCX/RDX/R11)
    b.arm(dp_imm(CS, OP_ADD, false, 4, 4, 1, 0));
    b.arm(dp_imm(AL, OP_TEQ, true, 5, 0, 3, 0)); // teq r5, #3
    b.arm(dp_imm(NE, OP_ADD, false, 6, 6, 2, 0));
    b.arm(dp_imm(AL, OP_ADD, true, 5, 6, 1, 0)); // adds r6, r5, #1 (r5 still live)
    b.arm(dp_reg_imm(AL, OP_ADC, false, 8, 8, 5, LSL, 0)); // reads C + r5
    b.arm(dp_reg_imm(AL, OP_ADD, true, 5, 7, 5, LSL, 0)); // adds r7, r5, r5 (r5 still live)
    b.arm(dp_reg_imm(LT, OP_ADD, false, 4, 4, 5, LSL, 0)); // reads N/V + r5
    b.arm(bx(AL, 14));

    // 2. Tight single-block loop with a single unpinned GPR (`r5`) doing an unfused
    // `adds r5, r5, #1` where `NZCV` is live on exit via `adc` / `bne`.
    let loop_fn = b.addr();
    let loop_hdr = b.addr();
    b.arm(dp_imm(AL, OP_ADD, true, 5, 5, 1, 0)); // adds r5, r5, #1
    let j_loop = b.arm(0);
    b.patch_arm(j_loop, b_cond(NE, j_loop, loop_hdr));
    b.arm(dp_imm(AL, OP_ADC, false, 0, 0, 0, 0)); // keep C live out of loop
    b.arm(bx(AL, 14));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (straight_fn, SeedSource::Entry),
            (loop_fn, SeedSource::Entry),
        ],
    );
    let ram = RamInit::default();

    let mut s_init = InitState::default();
    s_init.r[4] = 10;
    s_init.r[5] = 0xFFFF_FFFA; // triggers C/N/Z/V edge cases
    s_init.r[6] = 20;
    s_init.r[7] = 30;
    s_init.r[8] = 40;
    s_init.budget = 20_000;
    assert_direct_eq_ir(
        "r10_flag_clobber_straight/default",
        &program,
        straight_fn,
        &s_init,
        &ram,
        CompileOptions::default(),
    );
    assert_direct_eq_ir(
        "r10_flag_clobber_straight/turbo",
        &program,
        straight_fn,
        &s_init,
        &ram,
        CompileOptions::turbo_fastmem(None),
    );

    let mut l_init = InitState::default();
    l_init.r[0] = 5;
    l_init.r[5] = 0xFFFF_FFF8; // wraps to 0 in 8 iterations
    l_init.budget = 20_000;
    assert_direct_eq_ir(
        "single_gpr_flag_loop/default",
        &program,
        loop_fn,
        &l_init,
        &ram,
        CompileOptions::default(),
    );
    assert_direct_eq_ir(
        "single_gpr_flag_loop/turbo",
        &program,
        loop_fn,
        &l_init,
        &ram,
        CompileOptions::turbo_fastmem(None),
    );
}

#[test]
fn emit_x64_fwd_gpr_not_clobbered_by_store_addr() {
    // Regression test for Dynarmic fuzz case #6 (seed 0xc5ebb169f8f7be5c):
    // `ADC r9, r9, r3` leaves unpinned `r9` forwarded in `R10`; subsequent `STR`/`STRH`/`STRD`
    // with pinned base `r0` and non-zero offset overwrote `R10` with the effective address
    // before `read_gpr(rd, ..., R11)`, storing the address instead of `r9`.
    let mut b = Builder::new(BASE);
    let entry = b.addr();
    // STR r9, [r0, #7]
    b.arm(dp_reg_imm(AL, OP_ADC, false, 9, 9, 3, LSL, 0));
    b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 9, 7));
    // STRH r9, [r0, #16]
    b.arm(dp_reg_imm(AL, OP_ADD, false, 9, 9, 2, LSL, 0));
    b.arm(extra_mem_imm(AL, true, true, false, false, 1, 0, 9, 16));
    // STRD r8, r9, [r0, #24] (SH=11, L=0)
    b.arm(dp_reg_imm(AL, OP_ADD, false, 9, 9, 1, LSL, 0));
    b.arm(extra_mem_imm(AL, true, true, false, false, 3, 0, 8, 24));
    b.arm(bx(AL, 14));

    let program = Program::new(Segment::new(BASE, b.bytes), vec![(entry, SeedSource::Entry)]);
    let ram = RamInit::default();
    let mut init = InitState::default();
    init.r[0] = HEAP + 0x100;
    init.r[2] = 0x0000_0200;
    init.r[3] = 0x0000_0085;
    init.r[8] = 0x1122_3344;
    init.r[9] = 0x0000_0001;
    init.c = 1;

    let d_snap = assert_direct_eq_ir(
        "emit_x64_fwd_gpr_store_addr/default",
        &program,
        entry,
        &init,
        &ram,
        CompileOptions::default(),
    );
    let expected_str = init.r[9].wrapping_add(init.r[3]).wrapping_add(1);
    let expected_strh = expected_str.wrapping_add(init.r[2]) as u16;
    let expected_strd_hi = expected_str.wrapping_add(init.r[2]).wrapping_add(init.r[1]);
    let off = 0x100usize;
    assert_eq!(
        u32::from_le_bytes(d_snap.heap[off + 7..off + 11].try_into().unwrap()),
        expected_str,
        "STR must store r9 value, not effective address"
    );
    assert_eq!(
        u16::from_le_bytes(d_snap.heap[off + 16..off + 18].try_into().unwrap()),
        expected_strh,
        "STRH must store r9 value, not effective address"
    );
    assert_eq!(
        u32::from_le_bytes(d_snap.heap[off + 24..off + 28].try_into().unwrap()),
        init.r[8],
    );
    assert_eq!(
        u32::from_le_bytes(d_snap.heap[off + 28..off + 32].try_into().unwrap()),
        expected_strd_hi,
        "STRD high word must store r9 value, not effective address"
    );
    assert_direct_eq_ir(
        "emit_x64_fwd_gpr_store_addr/turbo",
        &program,
        entry,
        &init,
        &ram,
        CompileOptions::turbo_fastmem(None),
    );
}

#[test]
fn ir_x64_slow_vstr_preserves_dirty_r11_cached_gpr() {
    // Regression test for Dynarmic fuzz case #102 (seed 0x9ff4dae0bcb9c58c):
    // `emit_store_fp` (PageTable path) omitted `1 << R11` from `invalidate_gpr_mask`,
    // allowing `ColdSlowFp` (SlowWrite32) to overwrite a dirty unpinned guest GPR cached in `R11`.
    let mut b = Builder::new(BASE);
    let entry = b.addr();
    // Exact pattern from case #102: dirty r9 = r7 + (r6 << 7) = 0x80, then slow VSTR.F32 / VSTR.F64.
    b.arm(dp_imm(AL, OP_ADD, true, 1, 2, 0x11, 0));
    b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 10, 0x34));
    b.arm(ldr_str_imm(AL, false, false, true, false, false, 0, 6, 0x24));
    b.arm(dp_reg_imm(AL, OP_ADD, false, 7, 9, 6, LSL, 7)); // r9 = 0x80
    b.arm(dp_reg_imm(AL, OP_SUB, false, 3, 11, 5, LSR, 2));
    b.arm(vfp_vstr_s(14, 0, 0x4C)); // VSTR s14, [r0, #0x4c] -> SLOW_BASE
    b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 7, 0xAC));
    b.arm(vfp_vstr_d(7, 0, 0x58)); // VSTR d7, [r0, #0x58] -> SLOW_BASE (64-bit slow path)
    b.arm(dp_reg_imm(AL, OP_ADD, false, 3, 3, 9, LSL, 15));
    b.arm(bx(AL, 14));

    let program = Program::new(Segment::new(BASE, b.bytes), vec![(entry, SeedSource::Entry)]);
    let ram = RamInit::default();
    let mut init = InitState::default();
    init.r[0] = SLOW_BASE + 0x1C0;
    init.r[1] = 0xCC31_28EF;
    init.r[3] = 0x0000_C910;
    init.r[5] = 0x7A2A_E2DF;
    init.r[6] = 0xFFFF_FFFF;
    init.r[7] = 0x0000_0100;
    init.r[10] = 0x1234_5678;
    init.vfp[14] = 0x3F80_0000; // 1.0f
    init.vfp[15] = 0x4000_0000; // 2.0f

    let snap = assert_direct_eq_ir(
        "ir_x64_slow_vstr_r11/default",
        &program,
        entry,
        &init,
        &ram,
        CompileOptions::default(),
    );
    assert_eq!(snap.r[9], 0x0000_0080, "slow VSTR must not clobber dirty cached r9 in R11");
}

#[test]
fn emit_x64_vfp_ptr_live_clobber_after_vcmp_vmrs_and_ldr_jump() {
    // Regression test for Kid Icarus Direct SIGSEGV:
    // 1. Dirty VFP reg (`vfp_ptr_live == true`) -> conditional `VCMP.F32` clobbers `RAX`
    //    with FPSCR flags before `lower_arm`'s `flush_vfp_cache()`.
    // 2. Dirty VFP reg -> conditional `VMRS apsr_nzcv, fpscr` clobbers `RAX`.
    // 3. Dirty VFP reg -> `LDR` + non-fallthrough branch calls `emit_jump -> flush_vfp_cache()`.
    let mut b = Builder::new(BASE);
    let entry = b.addr();
    b.arm(dp_imm(AL, OP_CMP, true, 0, 0, 0, 0)); // Z=0 when r0 != 0 -> NE taken
    // Dirty s1 via VADD.F32 s1, s2, s3 (sets vfp_ptr_live = true).
    b.arm(0xEE31_0A21); // vadd.f32 s0, s2, s3
    b.arm(0xEE71_0A21); // vadd.f32 s1, s2, s3
    // Conditional VCMPNE.F32 s0, s1 (previously clobbered RAX then flushed s1 to [0x20000004]!).
    b.arm(vfp_ext_sd(NE, false, 4, false, 0, 1));
    // Dirty s1 again, then conditional VMRSNE apsr_nzcv, fpscr.
    b.arm(0xEE71_0A21); // vadd.f32 s1, s2, s3
    b.arm(0x1EF1_FA10); // vmrsne apsr_nzcv, fpscr
    // Dirty s1 again, then LDR (clobbers RAX in PageTable mode) + jump over literal gap.
    b.arm(0xEE71_0A21); // vadd.f32 s1, s2, s3
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 1, 2, 0)); // ldr r2, [r1, #0]
    let j_skip = b.arm(0);
    b.arm(0x0000_0000); // dead gap forces non-fallthrough emit_jump after LDR
    let after = b.addr();
    b.patch_arm(j_skip, b_cond(AL, j_skip, after));
    // Self-aliased register-shifted LSL r5, r5, r5.
    b.arm(dp_imm(AL, OP_ADD, false, 0, 5, 2, 0));
    b.arm(dp_reg_reg(AL, OP_MOV, false, 0, 5, 5, LSL, 5));
    b.arm(bx(AL, 14));

    let program = Program::new(Segment::new(BASE, b.bytes), vec![(entry, SeedSource::Entry)]);
    let mut ram = RamInit::default();
    ram.write_heap_u32(HEAP, 0xCAFE_BABE);
    let mut init = InitState::default();
    init.r[0] = 1;
    init.r[1] = HEAP;
    init.vfp[2] = 1.5f32.to_bits();
    init.vfp[3] = 2.5f32.to_bits();

    let snap = assert_direct_eq_ir(
        "emit_x64_vfp_ptr_live_clobber/default",
        &program,
        entry,
        &init,
        &ram,
        CompileOptions::default(),
    );
    assert_eq!(f32::from_bits(snap.vfp[1]), 4.0);
    assert_eq!(snap.r[2], 0xCAFE_BABE);
    assert_eq!(snap.r[5], 3u32 << 3);
    assert_direct_eq_ir_all_modes(
        "emit_x64_vfp_ptr_live_clobber",
        &program,
        entry,
        &init,
        &ram,
    );
}

// ---------------------------------------------------------------------------
// 11. Native Exclusive-Monitor Ops (CLREX / LDREX* / STREX*) & Lazy Reuse
// ---------------------------------------------------------------------------

const fn clrex() -> u32 {
    0xF57F_F01F
}

const fn ldrex(cond: u32, size: u32, rn: u32, rd: u32) -> u32 {
    (cond << 28) | 0x0190_0F9F | ((size & 3) << 21) | (rn << 16) | (rd << 12)
}

const fn strex(cond: u32, size: u32, rn: u32, rd: u32, rm: u32) -> u32 {
    (cond << 28) | 0x0180_0F90 | ((size & 3) << 21) | (rn << 16) | (rd << 12) | rm
}

const fn mrs_cpsr(cond: u32, rd: u32) -> u32 {
    (cond << 28) | 0x010F_0000 | (rd << 12)
}

#[test]
fn diff_exclusive_monitor_all_widths_aliasing_flags_and_modes() {
    let mut b = Builder::new(BASE);

    // 1. All widths (W32, W8, W16, D) success + back-to-back fail + mismatch clears monitor + CLREX.
    let fn_all = b.addr();
    // W32: LDREX r2, [r0]; STREX r3, r4, [r0] (expect ok=0), then STREX r5, r6, [r0] (expect fail=1).
    b.arm(ldrex(AL, 0b00, 0, 2));
    b.arm(strex(AL, 0b00, 0, 3, 4));
    b.arm(strex(AL, 0b00, 0, 5, 6));
    // Mismatch clears monitor: LDREX r7, [r0]; STREX r8, r6, [r1] (fail=1, clears);
    // subsequent STREX r9, r6, [r0] MUST also fail (1) and leave [r0] == r4!
    b.arm(ldrex(AL, 0b00, 0, 7));
    b.arm(strex(AL, 0b00, 1, 8, 6));
    b.arm(strex(AL, 0b00, 0, 9, 6));
    // CLREX clears monitor: LDREX r7, [r0]; CLREX; STREX r10, r6, [r0] (fail=1).
    b.arm(ldrex(AL, 0b00, 0, 7));
    b.arm(clrex());
    b.arm(strex(AL, 0b00, 0, 10, 6));
    // W8: LDREXB r11, [r1]; STREXB r12, r4, [r1] (ok=0).
    b.arm(ldrex(AL, 0b10, 1, 11));
    b.arm(strex(AL, 0b10, 1, 12, 4));
    b.arm(bx(AL, 14));

    // 2. Halfword + Doubleword + aliasing edge cases (LDREXD rd==rn, rd+1==rn; STREX rd==rn, rd==rm; STREXD rd==rm, rd==rm+1).
    let fn_alias = b.addr();
    // W16: LDREXH r2, [r0]; STREXH r2, r3, [r0] (rd unused for src).
    b.arm(ldrex(AL, 0b11, 0, 2));
    b.arm(strex(AL, 0b11, 0, 4, 3));
    // STREX with rd == rm == rn (must still read addr/val before storing status 0 to r5!).
    b.arm(ldrex(AL, 0b00, 5, 6));
    b.arm(strex(AL, 0b00, 5, 5, 5));
    // LDREXD r8, r9, [r8] (rd == rn) and STREXD r10, r10, r11, [r1] (rd == rm).
    b.arm(ldrex(AL, 0b01, 8, 8));
    b.arm(strex(AL, 0b01, 1, 10, 10));
    // LDREXD r6, r7, [r7] (rd + 1 == rn) and STREXD r11, r10, r11, [r12] (rd == rm + 1).
    b.arm(ldrex(AL, 0b01, 7, 6));
    b.arm(strex(AL, 0b01, 12, 11, 10));
    b.arm(bx(AL, 14));

    // 3. CPSR preservation across CLREX, LDREX, STREX (success & fail), and conditional STREXNE (taken & skipped).
    let fn_flags = b.addr();
    // Set N=1, Z=0, C=1, V=1 via r2 = 0x8000_0000 - 1 (0x7FFF_FFFF -> actually N=0, C=1, V=1);
    // use r2 = 0x7FFF_FFFF + 1 -> N=1, Z=0, C=0, V=1.
    b.arm(dp_reg_imm(AL, OP_ADD, true, 2, 12, 3, LSL, 0)); // sets NZCV from init r2 + r3
    b.arm(ldrex(AL, 0b00, 0, 4));
    b.arm(mrs_cpsr(AL, 5)); // flags after LDREX
    b.arm(strex(AL, 0b00, 0, 6, 7)); // success path (ok=0)
    b.arm(mrs_cpsr(AL, 8)); // flags after STREX success
    b.arm(strex(AL, 0b00, 0, 9, 7)); // fail path (fail=1)
    b.arm(mrs_cpsr(AL, 10)); // flags after STREX fail
    b.arm(ldrex(AL, 0b00, 0, 4));
    // Conditional STREXNE skipped when Z==1; armed monitor must remain valid!
    b.arm(strex(NE, 0b00, 0, 11, 7));
    b.arm(clrex());
    b.arm(mrs_cpsr(AL, 12)); // flags after CLREX
    b.arm(bx(AL, 14));

    // 4. Conditional STREXNE actually skipped preserves monitor until unconditional STREX succeeds.
    let fn_cond_keep = b.addr();
    b.arm(dp_imm(AL, OP_CMP, true, 2, 0, 0, 0)); // Z=1 when r2 == 0
    b.arm(ldrex(AL, 0b00, 0, 4));
    b.arm(strex(NE, 0b00, 0, 5, 6)); // skipped when Z==1 -> monitor stays armed!
    b.arm(strex(EQ, 0b00, 0, 7, 8)); // taken when Z==1 -> succeeds (r7=0, [r0]=r8)
    b.arm(mrs_cpsr(AL, 9));
    b.arm(bx(AL, 14));

    // 5. Guarded invalid encodings (`rd == 15`, `LDREXD rd=14`, `STREXD rm=14`) still Interpret.
    let fn_guard_rd15 = b.addr();
    b.arm(ldrex(AL, 0b00, 0, 15));
    b.arm(bx(AL, 14));
    let fn_guard_ldrexd14 = b.addr();
    b.arm(ldrex(AL, 0b01, 0, 14));
    b.arm(bx(AL, 14));
    let fn_guard_strexd14 = b.addr();
    b.arm(strex(AL, 0b01, 0, 2, 14));
    b.arm(bx(AL, 14));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (fn_all, SeedSource::Entry),
            (fn_alias, SeedSource::Entry),
            (fn_flags, SeedSource::Entry),
            (fn_cond_keep, SeedSource::Entry),
            (fn_guard_rd15, SeedSource::Entry),
            (fn_guard_ldrexd14, SeedSource::Entry),
            (fn_guard_strexd14, SeedSource::Entry),
        ],
    );

    let mut ram = RamInit::default();
    ram.write_heap_u32(HEAP, 0x1122_3344);
    ram.write_heap_u32(HEAP + 0x10, 0xAABB_CCDD);
    ram.write_heap_u32(HEAP + 0x20, 0xDEAD_BEEF);
    ram.write_heap_u32(HEAP + 0x24, 0xCAFE_BABE);
    ram.write_heap_u32(HEAP + 0x30, 0x1357_2468);
    ram.write_heap_u32(HEAP + 0x34, 0x9ACE_0246);
    ram.write_heap_u32(HEAP + 0x40, 0x0000_9999);

    let mut init1 = InitState::default();
    init1.r[0] = HEAP;
    init1.r[1] = HEAP + 0x10;
    init1.r[4] = 0x5566_7788;
    init1.r[6] = 0x99AA_BBCC;
    let s1 = assert_direct_eq_ir(
        "exclusive_all/pagetable",
        &program,
        fn_all,
        &init1,
        &ram,
        CompileOptions::default(),
    );
    assert_eq!(s1.r[2], 0x1122_3344);
    assert_eq!(s1.r[3], 0);
    assert_eq!(s1.r[5], 1);
    assert_eq!(s1.r[8], 1);
    assert_eq!(s1.r[9], 1);
    assert_eq!(s1.r[10], 1);
    assert_eq!(s1.r[11], 0xDD);
    assert_eq!(s1.r[12], 0);
    assert_eq!(s1.interpreted.len(), 0);
    assert_eq!(u32::from_le_bytes(s1.heap[0..4].try_into().unwrap()), 0x5566_7788);
    assert_eq!(s1.heap[0x10], 0x88);
    assert_direct_eq_ir_all_modes("exclusive_all", &program, fn_all, &init1, &ram);

    let mut init2 = InitState::default();
    init2.r[0] = HEAP + 0x40;
    init2.r[1] = HEAP + 0x20;
    init2.r[3] = 0xBEEF_1234;
    init2.r[5] = HEAP;
    init2.r[7] = HEAP + 0x30;
    init2.r[8] = HEAP + 0x20;
    init2.r[10] = 0x1111_2222;
    init2.r[11] = 0x3333_4444;
    init2.r[12] = HEAP + 0x30;
    let s2 = assert_direct_eq_ir(
        "exclusive_alias/pagetable",
        &program,
        fn_alias,
        &init2,
        &ram,
        CompileOptions::default(),
    );
    assert_eq!(s2.r[4], 0);
    assert_eq!(s2.r[5], 0); // STREX rd==rn==rm succeeded -> rd=0
    assert_eq!(s2.r[8], 0xDEAD_BEEF);
    assert_eq!(s2.r[9], 0xCAFE_BABE);
    assert_eq!(s2.r[10], 0); // STREXD rd==rm succeeded -> rd=0
    assert_eq!(s2.r[6], 0x1357_2468);
    assert_eq!(s2.r[7], 0x9ACE_0246);
    assert_eq!(s2.r[11], 0); // STREXD rd==rm+1 succeeded -> rd=0
    assert_eq!(s2.interpreted.len(), 0);
    assert_direct_eq_ir_all_modes("exclusive_alias", &program, fn_alias, &init2, &ram);

    let mut init3 = InitState::default();
    init3.r[0] = HEAP;
    init3.r[2] = 0x7FFF_FFFF;
    init3.r[3] = 1; // N=1, Z=0, C=0, V=1 -> 0x9000_0000
    init3.r[7] = 0xFEED_FACE;
    let s3 = assert_direct_eq_ir(
        "exclusive_flags/pagetable",
        &program,
        fn_flags,
        &init3,
        &ram,
        CompileOptions::default(),
    );
    assert_eq!(s3.r[5] & 0xF000_0000, 0x9000_0000);
    assert_eq!(s3.r[8] & 0xF000_0000, 0x9000_0000);
    assert_eq!(s3.r[10] & 0xF000_0000, 0x9000_0000);
    assert_eq!(s3.r[12] & 0xF000_0000, 0x9000_0000);
    assert_eq!(s3.r[6], 0);
    assert_eq!(s3.r[9], 1);
    assert_eq!(s3.interpreted.len(), 0);
    assert_direct_eq_ir_all_modes("exclusive_flags", &program, fn_flags, &init3, &ram);

    let mut init4 = InitState::default();
    init4.r[0] = HEAP;
    init4.r[2] = 0; // Z=1
    init4.r[5] = 0xAAAA_AAAA;
    init4.r[6] = 0x1111_1111;
    init4.r[8] = 0x2222_2222;
    let s4 = assert_direct_eq_ir(
        "exclusive_cond_keep/pagetable",
        &program,
        fn_cond_keep,
        &init4,
        &ram,
        CompileOptions::default(),
    );
    assert_eq!(s4.r[5], 0xAAAA_AAAA); // STREXNE skipped
    assert_eq!(s4.r[7], 0); // STREXEQ succeeded
    assert_eq!(u32::from_le_bytes(s4.heap[0..4].try_into().unwrap()), 0x2222_2222);
    assert_eq!(s4.r[9] & 0xF000_0000, 0x6000_0000); // Z=1, C=1 preserved
    assert_eq!(s4.interpreted.len(), 0);
    assert_direct_eq_ir_all_modes("exclusive_cond_keep", &program, fn_cond_keep, &init4, &ram);

    for (name, g_fn) in [
        ("guard_rd15", fn_guard_rd15),
        ("guard_ldrexd14", fn_guard_ldrexd14),
        ("guard_strexd14", fn_guard_strexd14),
    ] {
        let sg = assert_direct_eq_ir(
            name,
            &program,
            g_fn,
            &init1,
            &ram,
            CompileOptions::default(),
        );
        assert_eq!(sg.interpreted.len(), 1, "{name} must still interpret");
    }
}

#[test]
fn ir_a64_exclusive_ops_structural_and_flag_preservation() {
    let mut b = Builder::new(BASE);
    let entry = b.addr();
    b.arm(dp_imm(AL, OP_CMP, true, 0, 0, 0, 0));
    b.arm(ldrex(AL, 0b00, 0, 2));
    b.arm(strex(AL, 0b00, 0, 3, 4));
    b.arm(ldrex(AL, 0b01, 0, 6));
    b.arm(strex(AL, 0b01, 0, 8, 6));
    b.arm(ldrex(AL, 0b10, 0, 9));
    b.arm(strex(AL, 0b10, 0, 10, 9));
    b.arm(ldrex(AL, 0b11, 0, 11));
    b.arm(strex(NE, 0b11, 0, 12, 11));
    b.arm(clrex());
    b.arm(bx(AL, 14));

    let program = Program::new(Segment::new(BASE, b.bytes), vec![(entry, SeedSource::Entry)]);
    let a64_opts = CompileOptions {
        target: HostArch::AArch64,
        ..CompileOptions::default()
    };
    let img = compile_program(1, 2, &program, &[], a64_opts, |_, _| {});
    verify_a64_structural_and_objdump("ir_a64_exclusive_ops", &img);

    // Ensure zero `ldrb w17, [x19, #71]` checks are followed by flag-setting `subs`/`adds`/`ands`/`bics`
    // before the `b done` of `CheckAndClearExclusive`.
    let words: Vec<u32> = img
        .code_bytes()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let ldrb_excl = 0x3941_1E71u32; // ldrb w17, [x19, #71]
    let mut found = 0usize;
    for (i, &w) in words.iter().enumerate() {
        if w == ldrb_excl {
            found += 1;
            let end = (i + 12).min(words.len());
            for &dw in &words[i + 1..end] {
                // Break on unconditional `b` (`0x1400_0000` mask `0xFC00_0000`).
                if (dw & 0xFC00_0000) == 0x1400_0000 {
                    break;
                }
                let is_flag_setting_dp = ((dw & 0x7F00_0000) == 0x6B00_0000) // ADDS/SUBS reg
                    || ((dw & 0x7F00_0000) == 0x7100_0000) // SUBS imm
                    || ((dw & 0x7F00_0000) == 0x3100_0000) // ADDS imm
                    || ((dw & 0x7F00_0000) == 0x6A00_0000); // ANDS/BICS reg
                assert!(
                    !is_flag_setting_dp,
                    "CheckAndClearExclusive at word {i} emitted flag-setting insn 0x{dw:08X}"
                );
            }
        }
    }
    assert!(
        found >= 4,
        "expected >= 4 native CheckAndClearExclusive sequences in ir_a64 output, found {found}"
    );
}

#[test]
fn pure_lazy_ir_scratch_reuse_and_exclusive_invalidation() {
    let mut b = Builder::new(BASE);
    let mut addrs = Vec::with_capacity(120);
    for i in 0..120u32 {
        let a = b.addr();
        addrs.push(a);
        if i == 119 {
            // Include an LDREX/STREX function through the persistent lazy IR scratch path.
            b.arm(ldrex(AL, 0b00, 1, 2));
            b.arm(dp_imm(AL, OP_ADD, false, 2, 2, 5, 0));
            b.arm(strex(AL, 0b00, 1, 3, 2));
            b.arm(dp_reg_imm(AL, OP_ADD, false, 2, 0, 3, LSL, 0));
            b.arm(bx(AL, 14));
        } else {
            b.arm(dp_imm(AL, OP_MOV, false, 0, 0, i & 0xFF, 0));
            if i % 3 == 0 {
                // Multi-block conditional diamond.
                b.arm(dp_imm(AL, OP_CMP, true, 1, 0, 0, 0));
                let j = b.arm(0);
                b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 1, 0));
                let after = b.addr();
                b.patch_arm(j, b_cond(EQ, j, after));
            } else if i % 5 == 0 {
                // Larger function forcing spill/pool reuse across misses.
                for k in 0..12u32 {
                    b.arm(dp_imm(AL, OP_ADD, false, 0, (k % 8) + 4, k + 1, 0));
                }
                b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 4, LSL, 0));
                b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 11, LSL, 0));
            }
            b.arm(bx(AL, 14));
        }
    }

    let mut loaded = LoadedModule::empty_lazy(CompileOptions::default(), LazyConfig::default())
        .expect("empty_lazy ir_default failed");
    let mut ram = RamInit::default();
    ram.write_heap_u32(HEAP, 40);
    let mut m = Machine::from_init(&InitState::default(), &ram, &MINIMAL_HOST);
    m.host.map_code(BASE, &b.bytes);
    m.ctx.read_pages = m.host.read_pages.as_ptr();
    m.ctx.write_pages = m.host.write_pages.as_ptr();

    for (i, &addr) in addrs.iter().enumerate() {
        m.ctx.r[1] = if i == 119 { HEAP } else { 1 };
        assert!(m.run_pc(&loaded, addr, 100_000), "lazy IR fn {i} failed");
        assert_eq!(m.ctx.exit, EXIT_NONE);
        if i == 119 {
            assert_eq!(m.ctx.r[3], 0, "lazy STREX should succeed");
            assert_eq!(m.ctx.r[0], 45, "lazy LDREX+5 should return 45");
        } else if i % 3 == 0 {
            assert_eq!(m.ctx.r[0], (i as u32 & 0xFF) + 1);
        } else if i % 5 == 0 {
            let base = i as u32 & 0xFF;
            assert_eq!(m.ctx.r[0], base + (base + 9) + (base + 8));
        } else {
            assert_eq!(m.ctx.r[0], i as u32 & 0xFF);
        }
    }
    assert_eq!(loaded.lazy_stats().compiled_functions, 120);

    // Invalidate and recompile one function to confirm scratch reuse stays clean across resets.
    let target = addrs[119];
    assert!(loaded.invalidate_code_range(target, target + 20) >= 1);
    m.ctx.r[1] = HEAP;
    assert!(m.run_pc(&loaded, target, 100_000));
    assert_eq!(m.ctx.r[3], 0);
    assert_eq!(m.ctx.r[0], 50);
}

#[test]
fn reg_emit_x64_media_stale_fwd_gpr() {
    let sel = |rn: u32, rd: u32, rm: u32| 0xE680_0FB0 | (rn << 16) | (rd << 12) | rm;
    let ssat16 = |bits: u32, rd: u32, rm: u32| 0xE6A0_0F30 | ((bits - 1) << 16) | (rd << 12) | rm;
    let usat16 = |bits: u32, rd: u32, rm: u32| 0xE6E0_0F30 | (bits << 16) | (rd << 12) | rm;
    let smlad = |rd: u32, ra: u32, rs: u32, rm: u32| {
        0xE700_0010 | (rd << 16) | (ra << 12) | (rs << 8) | rm
    };
    let smlald = |rdhi: u32, rdlo: u32, rs: u32, rm: u32| {
        0xE740_0010 | (rdhi << 16) | (rdlo << 12) | (rs << 8) | rm
    };
    let usada8 = |rd: u32, ra: u32, rs: u32, rm: u32| {
        0xE780_0010 | (rd << 16) | (ra << 12) | (rs << 8) | rm
    };

    let mut b = Builder::new(BASE);

    // 1a. Exact fuzz_case_4646 repro: LDR r8, [r0, #0x10]; SEL r2, r8, r8
    let sel_same_fn = b.addr();
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 8, 0x10));
    b.arm(sel(8, 2, 8));
    b.arm(bx(AL, 14));

    // 1b. SEL with distinct operands: LDR r8, [r0, #0x10]; SEL r2, r8, r9
    let sel_diff_fn = b.addr();
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 8, 0x10));
    b.arm(sel(8, 2, 9));
    b.arm(bx(AL, 14));

    // 2a. SSAT16 with fwd_gpr = Some((8, R10))
    let ssat16_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 8, 1, LSL, 0));
    b.arm(ssat16(8, 2, 8));
    b.arm(bx(AL, 14));

    // 2b. USAT16 with fwd_gpr = Some((8, R11))
    let usat16_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 8, 0, LSL, 1));
    b.arm(usat16(8, 2, 8));
    b.arm(bx(AL, 14));

    // 3a. SMLAD with fwd_gpr = Some((9, R10))
    let smlad_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 9, 1, LSL, 0));
    b.arm(smlad(2, 9, 6, 5));
    b.arm(bx(AL, 14));

    // 3b. SMLALD with fwd_gpr = Some((9, R10))
    let smlald_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 9, 1, LSL, 0));
    b.arm(smlald(10, 9, 6, 5));
    b.arm(bx(AL, 14));

    // 4a. USADA8 with fwd_gpr = Some((9, RAX))
    let usada8_ldr_fn = b.addr();
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 9, 0x10));
    b.arm(usada8(2, 9, 6, 5));
    b.arm(bx(AL, 14));

    // 4b. USADA8 with fwd_gpr = Some((9, R10))
    let usada8_add_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 9, 1, LSL, 0));
    b.arm(usada8(2, 9, 6, 5));
    b.arm(bx(AL, 14));

    let program = Program::new(
        Segment::new(BASE, b.bytes),
        vec![
            (sel_same_fn, SeedSource::Entry),
            (sel_diff_fn, SeedSource::Entry),
            (ssat16_fn, SeedSource::Entry),
            (usat16_fn, SeedSource::Entry),
            (smlad_fn, SeedSource::Entry),
            (smlald_fn, SeedSource::Entry),
            (usada8_ldr_fn, SeedSource::Entry),
            (usada8_add_fn, SeedSource::Entry),
        ],
    );

    let opts = CompileOptions::default();

    let mut ram = RamInit::default();
    ram.write_heap_u32(HEAP + 0x10, 0x7FFF_FFFF);
    let mut init = InitState::default();
    init.r[0] = HEAP;
    init.ge = 0xE;
    let snap = assert_direct_eq_ir("sel_same_fwd_rax", &program, sel_same_fn, &init, &ram, opts);
    assert_eq!(snap.r[2], 0x7FFF_FFFF);

    let mut ram = RamInit::default();
    ram.write_heap_u32(HEAP + 0x10, 0x1122_3344);
    let mut init = InitState::default();
    init.r[0] = HEAP;
    init.r[9] = 0xAABB_CCDD;
    init.ge = 0x5;
    let snap = assert_direct_eq_ir("sel_diff_fwd_rax", &program, sel_diff_fn, &init, &ram, opts);
    assert_eq!(snap.r[2], 0xAA22_CC44);

    let ram = RamInit::default();
    let mut init = InitState::default();
    init.r[0] = 0x0500_0000;
    init.r[1] = 0x0000_FF80;
    let snap = assert_direct_eq_ir("ssat16_fwd_r10", &program, ssat16_fn, &init, &ram, opts);
    assert_eq!(snap.r[2], 0x007F_FF80);
    assert_eq!(snap.q, 1);

    let mut init = InitState::default();
    init.r[0] = 0x0100_0020;
    let snap = assert_direct_eq_ir("usat16_fwd_r11", &program, usat16_fn, &init, &ram, opts);
    assert_eq!(snap.r[2], 0x00FF_0040);
    assert_eq!(snap.q, 1);

    let mut init = InitState::default();
    init.r[0] = 1000;
    init.r[1] = 234;
    init.r[5] = 0x0003_0002;
    init.r[6] = 0x0005_0004;
    let snap = assert_direct_eq_ir("smlad_fwd_r10", &program, smlad_fn, &init, &ram, opts);
    assert_eq!(snap.r[2], 1257);

    let mut init = InitState::default();
    init.r[0] = 0xFFFF_FFF0;
    init.r[1] = 0x0000_0005;
    init.r[5] = 0x0003_0002;
    init.r[6] = 0x0005_0004;
    init.r[10] = 1;
    let snap = assert_direct_eq_ir("smlald_fwd_r10", &program, smlald_fn, &init, &ram, opts);
    assert_eq!(snap.r[9], 0x0000_000C);
    assert_eq!(snap.r[10], 2);

    let mut ram = RamInit::default();
    ram.write_heap_u32(HEAP + 0x10, 1000);
    let mut init = InitState::default();
    init.r[0] = HEAP;
    init.r[5] = 0x1020_3040;
    init.r[6] = 0x141A_3530;
    let snap = assert_direct_eq_ir("usada8_fwd_rax", &program, usada8_ldr_fn, &init, &ram, opts);
    assert_eq!(snap.r[2], 1031);

    let ram = RamInit::default();
    let mut init = InitState::default();
    init.r[0] = 500;
    init.r[1] = 77;
    init.r[5] = 0x1020_3040;
    init.r[6] = 0x141A_3530;
    let snap = assert_direct_eq_ir("usada8_fwd_r10", &program, usada8_add_fn, &init, &ram, opts);
    assert_eq!(snap.r[2], 608);
}
