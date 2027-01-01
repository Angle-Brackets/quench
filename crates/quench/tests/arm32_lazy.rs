//! Native end-to-end integration tests for Quench's opt-out lazy on-demand
//! compilation fallback, overlay invalidation, slab GC, fastmem ABI interop,
//! and `x86_64` `iced-x86` disassembly auditing of lazily emitted code.

#![cfg(all(not(target_os = "horizon"), any(target_arch = "x86_64", target_arch = "aarch64")))]

use std::collections::HashMap;
use std::ffi::c_void;
use std::io::Cursor;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
#[cfg(target_pointer_width = "64")]
use std::sync::Mutex;

use quench::binary::{Program, SeedSource, Segment};
use quench::{
    compile_program, Arm32Context, Arm32Host, CodeReader, CompileOptions, CompiledImage,
    ExecContext, LazyConfig, LoadedModule, MemoryMode, EXIT_NONE, EXIT_UNDEF, EXIT_UNWIND,
};
#[cfg(target_pointer_width = "64")]
use quench::FastmemArena;

const PAGE_SIZE: usize = 0x1000;
const BASE: u32 = 0x0010_0000;
const CODE2_BASE: u32 = 0x0020_0000;
const ALLOWED_BASE: u32 = 0x0030_0000;
const FORBIDDEN_BASE: u32 = 0x0038_0000;
const OVERLAY_BASE: u32 = 0x0040_0000;
const NEG_CACHE_BASE: u32 = 0x0050_0000;
const STRESS_BASE: u32 = 0x0060_0000;
const RETURN: u32 = 0xFFFF_FFF0;
const HEAP: u32 = 0x0800_0000;
const HEAP_SIZE: usize = 0x4000;
const SLOW_BASE: u32 = 0x0600_0000;
const SLOW_SIZE: usize = 0x2000;
const STACK_BASE: u32 = 0x0FFF_C000;
const STACK_SIZE: usize = 0x4000;
const STACK_TOP: u32 = STACK_BASE + STACK_SIZE as u32;

const AL: u32 = 14;
const NE: u32 = 1;
const HI: u32 = 8;
const LT: u32 = 11;
const LSL: u32 = 0;
const OP_SUB: u32 = 2;
const OP_ADD: u32 = 4;
const OP_CMP: u32 = 10;
const OP_ORR: u32 = 12;
const OP_MOV: u32 = 13;

const fn dp_imm(cond: u32, op: u32, s: bool, rn: u32, rd: u32, imm8: u32, rot4: u32) -> u32 {
    (cond << 28)
        | (1 << 25)
        | (op << 21)
        | ((s as u32) << 20)
        | (rn << 16)
        | (rd << 12)
        | (rot4 << 8)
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
        | rm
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
        | ((rs & 0xF) << 8)
        | ((st & 3) << 5)
        | (1 << 4)
        | (rm & 0xF)
}

const fn b_cond(cond: u32, cur: u32, target: u32) -> u32 {
    let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
    (cond << 28) | 0x0A00_0000 | ((off as u32) & 0x00FF_FFFF)
}

const fn bl_cond(cond: u32, cur: u32, target: u32) -> u32 {
    let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
    (cond << 28) | 0x0B00_0000 | ((off as u32) & 0x00FF_FFFF)
}

const fn vfp_dp(cond: u32, double: bool, opc1: u32, neg: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    let (vd, db) = if double {
        (rd & 0xF, (rd >> 4) & 1)
    } else {
        ((rd >> 1) & 0xF, rd & 1)
    };
    let (vn, nb) = if double {
        (rn & 0xF, (rn >> 4) & 1)
    } else {
        ((rn >> 1) & 0xF, rn & 1)
    };
    let (vm, mb) = if double {
        (rm & 0xF, (rm >> 4) & 1)
    } else {
        ((rm >> 1) & 0xF, rm & 1)
    };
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

const fn vfp_sqrt_s(rd: u32, rm: u32) -> u32 {
    let (vd, db) = ((rd >> 1) & 0xF, rd & 1);
    let (vm, mb) = ((rm >> 1) & 0xF, rm & 1);
    0xEEB1_0AC0 | (db << 22) | (vd << 12) | (mb << 5) | vm
}

struct Builder {
    base: u32,
    bytes: Vec<u8>,
}

impl Builder {
    fn new(base: u32) -> Self {
        Self {
            base,
            bytes: Vec::new(),
        }
    }

    fn addr(&self) -> u32 {
        self.base + self.bytes.len() as u32
    }

    #[allow(dead_code)]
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

    fn word(&mut self, w: u32) -> u32 {
        let a = self.addr();
        self.bytes.extend_from_slice(&w.to_le_bytes());
        a
    }
}

struct HostState {
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    code_pages: HashMap<u32, Box<[u8]>>,
    read_pages: Vec<*mut u8>,
    write_pages: Vec<*mut u8>,
    slow_reads: u64,
    slow_writes: u64,
    live_override_hits: u32,
    live_override_removed: usize,
}

impl HostState {
    fn new() -> Box<Self> {
        let mut s = Box::new(Self {
            heap: vec![0u8; HEAP_SIZE],
            slow: vec![0u8; SLOW_SIZE],
            stack: vec![0u8; STACK_SIZE],
            code_pages: HashMap::new(),
            read_pages: vec![null_mut(); 1 << 20],
            write_pages: vec![null_mut(); 1 << 20],
            slow_reads: 0,
            slow_writes: 0,
            live_override_hits: 0,
            live_override_removed: 0,
        });
        for (base, buf) in [(HEAP, &mut s.heap), (STACK_BASE, &mut s.stack)] {
            for (i, page) in buf.chunks_mut(PAGE_SIZE).enumerate() {
                let idx = (base as usize >> 12) + i;
                s.read_pages[idx] = page.as_mut_ptr();
                s.write_pages[idx] = page.as_mut_ptr();
            }
        }
        s
    }

    fn map_code(&mut self, base: u32, bytes: &[u8]) {
        assert_eq!(base & 0xFFF, 0, "code mapping base must be page-aligned");
        let padded_len = bytes.len().max(1).next_multiple_of(PAGE_SIZE);
        let mut buf = vec![0u8; padded_len].into_boxed_slice();
        buf[..bytes.len()].copy_from_slice(bytes);
        for (i, page) in buf.chunks_mut(PAGE_SIZE).enumerate() {
            let idx = (base as usize >> 12) + i;
            self.read_pages[idx] = page.as_mut_ptr();
            self.write_pages[idx] = page.as_mut_ptr();
        }
        self.code_pages.insert(base, buf);
    }

    fn write_code_bytes(&mut self, guest_addr: u32, data: &[u8]) {
        for (i, &byte) in data.iter().enumerate() {
            let a = guest_addr.wrapping_add(i as u32);
            let page = self.read_pages[a as usize >> 12];
            assert!(!page.is_null(), "guest code address 0x{a:08X} is not mapped");
            unsafe { *page.add((a & 0xFFF) as usize) = byte };
        }
    }

    fn write_heap_u32(&mut self, guest_addr: u32, val: u32) {
        let off = (guest_addr - HEAP) as usize;
        self.heap[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn read_heap_u32(&self, guest_addr: u32) -> u32 {
        let off = (guest_addr - HEAP) as usize;
        u32::from_le_bytes(self.heap[off..off + 4].try_into().unwrap())
    }

    fn read_byte(&self, addr: u32) -> u8 {
        if let Some(off) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            return self.heap[off as usize];
        }
        if let Some(off) = addr
            .checked_sub(STACK_BASE)
            .filter(|&o| (o as usize) < self.stack.len())
        {
            return self.stack[off as usize];
        }
        if let Some(off) = addr
            .checked_sub(SLOW_BASE)
            .filter(|&o| (o as usize) < self.slow.len())
        {
            return self.slow[off as usize];
        }
        0
    }

    fn write_byte(&mut self, addr: u32, val: u8) {
        if let Some(off) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            self.heap[off as usize] = val;
        } else if let Some(off) = addr
            .checked_sub(STACK_BASE)
            .filter(|&o| (o as usize) < self.stack.len())
        {
            self.stack[off as usize] = val;
        } else if let Some(off) = addr
            .checked_sub(SLOW_BASE)
            .filter(|&o| (o as usize) < self.slow.len())
        {
            self.slow[off as usize] = val;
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

static MINIMAL_HOST: Arm32Host =
    Arm32Host::minimal(cb_read8, cb_read16, cb_read32, cb_write8, cb_write16, cb_write32);
static FASTMEM_ONLY_HOST: Arm32Host = Arm32Host::fastmem_only();

struct Machine {
    host: Box<HostState>,
    vfp: Box<[u32; 32]>,
    _fpscr: Box<u32>,
    ctx: Arm32Context,
}

impl Machine {
    fn new(host_table: &'static Arm32Host) -> Self {
        let mut host = HostState::new();
        let mut vfp = Box::new([0u32; 32]);
        let mut fpscr = Box::new(0u32);
        let ctx = Arm32Context {
            r: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, STACK_TOP - 0x40, RETURN, 0],
            n: 0,
            z: 0,
            c: 0,
            v: 0,
            q: 0,
            thumb: 0,
            ge: 0,
            exclusive: 0,
            budget: 1_000_000,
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
        Self { host, vfp, _fpscr: fpscr, ctx }
    }

    fn reset_call(&mut self, budget: i32) {
        self.ctx.r[13] = STACK_TOP - 0x40;
        self.ctx.r[14] = RETURN;
        self.ctx.budget = budget;
        self.ctx.exit = EXIT_NONE;
        self.ctx.svc = 0;
        self.ctx.depth = 0;
    }

    fn run_pc(&mut self, module: &LoadedModule, entry_key: u32, budget: i32) -> bool {
        self.reset_call(budget);
        unsafe { module.enter_pc(&mut self.ctx, entry_key) }
    }
}

fn compile_loaded_with_opts(
    bytes: Vec<u8>,
    seeds: &[(u32, SeedSource)],
    overrides: &[u32],
    opts: CompileOptions,
) -> (CompiledImage, LoadedModule) {
    let program = Program::new(Segment::new(BASE, bytes), seeds.to_vec());
    let image = compile_program(1, 2, &program, overrides, opts, |_, _| {});
    let clone_for_load = CompiledImage {
        guest_arch: image.guest_arch,
        host_arch: image.host_arch,
        flags: image.flags,
        fastmem_mask: image.fastmem_mask,
        program_id: image.program_id,
        text_hash: image.text_hash,
        enter_offset: image.enter_offset,
        code: image.code.clone(),
        entries: image.entries.clone(),
        origins: image.origins.clone(),
        override_keys: image.override_keys.clone(),
        fault_entries: image.fault_entries.clone(),
    };
    let loaded = clone_for_load
        .into_loaded_exec()
        .expect("into_loaded_exec failed");
    (image, loaded)
}

fn emit_mov_imm16(b: &mut Builder, rd: u32, val: u16) -> u32 {
    let first = b.arm(dp_imm(AL, OP_MOV, false, 0, rd, (val & 0xFF) as u32, 0));
    b.arm(dp_imm(AL, OP_ORR, false, rd, rd, ((val >> 8) & 0xFF) as u32, 12));
    first
}

fn mov_imm16_words(rd: u32, val: u16) -> [u8; 8] {
    let w0 = dp_imm(AL, OP_MOV, false, 0, rd, (val & 0xFF) as u32, 0);
    let w1 = dp_imm(AL, OP_ORR, false, rd, rd, ((val >> 8) & 0xFF) as u32, 12);
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out
}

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
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

// ---------------------------------------------------------------------------
// Scenario 1: Default drop-in opt-out & BYOI toggle
// ---------------------------------------------------------------------------

#[test]
fn lazy_default_drop_in_and_opt_out_toggle() {
    let mut b1 = Builder::new(BASE);
    let caller = b1.addr();
    b1.arm(0xE92D_4000); // push {lr}
    b1.arm(0xE12F_FF31); // blx r1 (undiscovered ARM callee_arm)
    b1.arm(0xE8BD_4000); // pop {lr}
    b1.arm(0xE12F_FF12); // bx r2 (tail-call undiscovered Thumb callee_thumb)

    let caller2 = b1.addr();
    b1.arm(0xE12F_FF13); // bx r3 (tail-call second undiscovered target)

    // Keep undiscovered ARM & Thumb functions in a separate code segment at CODE2_BASE
    // so AOT `discover::fill_gap_starts()` can never pre-compile them.
    let mut b2 = Builder::new(CODE2_BASE);
    let callee_arm = b2.addr();
    b2.arm(dp_imm(AL, OP_ADD, false, 0, 0, 17, 0)); // add r0, r0, #17
    b2.arm(0xE12F_FF1E); // bx lr

    let callee_arm2 = b2.addr();
    b2.arm(dp_imm(AL, OP_ADD, false, 0, 0, 29, 0)); // add r0, r0, #29
    b2.arm(0xE12F_FF1E); // bx lr

    let callee_thumb = b2.addr();
    b2.thumb(0x3007); // adds r0, #7
    b2.thumb(0x0040); // lsls r0, r0, #1
    b2.thumb(0x4770); // bx lr

    // AOT compiles only `caller` and `caller2`; neither callee is seeded.
    let (_, loaded_default) = compile_loaded_with_opts(
        b1.bytes.clone(),
        &[(caller, SeedSource::Entry), (caller2, SeedSource::Entry)],
        &[],
        CompileOptions::default(),
    );
    assert!(!loaded_default.entries.iter().any(|&(k, _)| k == callee_arm));
    assert!(!loaded_default
        .entries
        .iter()
        .any(|&(k, _)| k == (callee_thumb | 1)));
    assert!(loaded_default.is_lazy_enabled());

    // Zero lazy config call: default `LoadedModule` seamlessly compiles & executes both.
    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b1.bytes);
    m.host.map_code(CODE2_BASE, &b2.bytes);
    m.ctx.r[0] = 5;
    m.ctx.r[1] = callee_arm;
    m.ctx.r[2] = callee_thumb | 1;
    assert!(m.run_pc(&loaded_default, caller, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(m.ctx.r[0], (5 + 17 + 7) * 2);
    let discovered = loaded_default.lazy_discovered_entries();
    assert!(discovered.contains(&callee_arm));
    assert!(discovered.contains(&(callee_thumb | 1)));
    assert!(loaded_default.lazy_stats().compiled_functions >= 2);

    // BYOI opt-out via `.without_lazy_fallback()`.
    let (_, mut loaded_opt_out) = compile_loaded_with_opts(
        b1.bytes.clone(),
        &[(caller, SeedSource::Entry), (caller2, SeedSource::Entry)],
        &[],
        CompileOptions::default(),
    );
    loaded_opt_out = loaded_opt_out.without_lazy_fallback();
    assert!(!loaded_opt_out.is_lazy_enabled());

    m.ctx.r[0] = 5;
    m.ctx.r[1] = callee_arm;
    m.ctx.r[2] = callee_thumb | 1;
    assert!(m.run_pc(&loaded_opt_out, caller, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], callee_arm);
    assert_eq!(loaded_opt_out.lazy_stats().compiled_functions, 0);

    // Dynamic toggle: enable -> compiles callee_arm + callee_thumb; disable -> blocks new callee_arm2.
    loaded_opt_out.set_lazy_enabled(true);
    assert!(loaded_opt_out.is_lazy_enabled());
    m.ctx.r[0] = 10;
    m.ctx.r[1] = callee_arm;
    m.ctx.r[2] = callee_thumb | 1;
    assert!(m.run_pc(&loaded_opt_out, caller, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], (10 + 17 + 7) * 2);
    let compiled_after_enable = loaded_opt_out.lazy_stats().compiled_functions;
    assert!(compiled_after_enable >= 2);

    loaded_opt_out.set_lazy_enabled(false);
    assert!(!loaded_opt_out.is_lazy_enabled());
    m.ctx.r[0] = 3;
    m.ctx.r[3] = callee_arm2;
    assert!(m.run_pc(&loaded_opt_out, caller2, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], callee_arm2);
    assert_eq!(
        loaded_opt_out.lazy_stats().compiled_functions,
        compiled_after_enable
    );
}

// ---------------------------------------------------------------------------
// Scenario 2: JumpTable, AddressTable, & internal resumable label hits
// ---------------------------------------------------------------------------

#[test]
fn lazy_jump_table_address_table_and_internal_label_reuse() {
    let mut b = Builder::new(BASE);

    // JumpTable: `ADD pc, pc, r0, LSL #2` + contiguous unconditional `B` table.
    let jt_fn = b.addr();
    b.arm(dp_imm(AL, OP_CMP, true, 0, 0, 3, 0)); // cmp r0, #3
    let j_oob = b.arm(0); // bhi jt_default
    b.arm(0xE08F_F100); // add pc, pc, r0, lsl #2
    let j_def_slot = b.arm(0); // addr + 4: b jt_default (keeps table contiguous for explorer)
    let j_c0 = b.arm(0);
    let j_c1 = b.arm(0);
    let j_c2 = b.arm(0);
    let j_c3 = b.arm(0);

    let jt_case0 = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 10, 0));
    b.arm(0xE12F_FF1E);
    let jt_case1 = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 20, 0));
    b.arm(0xE12F_FF1E);
    let jt_case2 = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 30, 0));
    b.arm(0xE12F_FF1E);
    let jt_case3 = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 40, 0));
    b.arm(0xE12F_FF1E);
    let jt_default = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 99, 0));
    b.arm(0xE12F_FF1E);

    b.patch_arm(j_oob, b_cond(HI, j_oob, jt_default));
    b.patch_arm(j_def_slot, b_cond(AL, j_def_slot, jt_default));
    b.patch_arm(j_c0, b_cond(AL, j_c0, jt_case0));
    b.patch_arm(j_c1, b_cond(AL, j_c1, jt_case1));
    b.patch_arm(j_c2, b_cond(AL, j_c2, jt_case2));
    b.patch_arm(j_c3, b_cond(AL, j_c3, jt_case3));

    // AddressTable: `CMP r0, #3; LDRLS pc, [pc, r0, LSL #2]; B fallback; .word ...`
    let at_fn = b.addr();
    b.arm(dp_imm(AL, OP_CMP, true, 0, 0, 3, 0)); // cmp r0, #3
    b.arm(0x979F_F100); // ldrls pc, [pc, r0, lsl #2]
    let j_at_fb = b.arm(0); // skipped when r0 <= 3; table starts at ldrls + 8
    let at_table = b.addr();
    b.word(0);
    b.word(0);
    b.word(0);
    b.word(0);

    let at_case0 = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 101, 0));
    b.arm(0xE12F_FF1E);
    let at_case1 = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 102, 0));
    b.arm(0xE12F_FF1E);
    let at_case2 = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 103, 0));
    b.arm(0xE12F_FF1E);
    let at_case3 = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 104, 0));
    b.arm(0xE12F_FF1E);
    let at_fallback = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0xEE, 0));
    b.arm(0xE12F_FF1E);

    b.patch_arm(j_at_fb, b_cond(AL, j_at_fb, at_fallback));
    for (i, target) in [at_case0, at_case1, at_case2, at_case3].into_iter().enumerate() {
        b.patch_arm(at_table + (i as u32) * 4, target);
    }

    let loaded = LoadedModule::empty_lazy(CompileOptions::default(), LazyConfig::default())
        .expect("empty_lazy failed");
    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b.bytes);

    for (idx, exp) in [(0, 10), (1, 20), (2, 30), (3, 40), (4, 99), (99, 99)] {
        m.ctx.r[0] = idx;
        assert!(m.run_pc(&loaded, jt_fn, 100_000));
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[0], exp, "JumpTable case {idx}");
    }
    let compiled_after_jt = loaded.lazy_stats().compiled_functions;
    assert_eq!(compiled_after_jt, 1);

    // Jumping directly to internal labels inside `jt_fn` hits LazyTable with zero recompilation.
    for (label_pc, exp) in [
        (jt_case0, 10),
        (jt_case2, 30),
        (jt_case3, 40),
        (jt_default, 99),
    ] {
        m.ctx.r[0] = 0;
        assert!(m.run_pc(&loaded, label_pc, 100_000));
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[0], exp, "internal label 0x{label_pc:08X}");
        assert_eq!(loaded.lazy_stats().compiled_functions, compiled_after_jt);
    }

    for (idx, exp) in [(0, 101), (1, 102), (2, 103), (3, 104), (4, 0xEE), (500, 0xEE)] {
        m.ctx.r[0] = idx;
        assert!(m.run_pc(&loaded, at_fn, 100_000));
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[0], exp, "AddressTable case {idx}");
    }
    let compiled_after_at = loaded.lazy_stats().compiled_functions;
    assert_eq!(compiled_after_at, 2);

    m.ctx.r[0] = 0;
    assert!(m.run_pc(&loaded, at_case2, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 103);
    assert_eq!(loaded.lazy_stats().compiled_functions, compiled_after_at);
}

// ---------------------------------------------------------------------------
// Scenario 3: Pure-lazy zero-AOT execution with `Arm32Host::minimal`
// ---------------------------------------------------------------------------

#[test]
fn pure_lazy_zero_aot_with_minimal_host() {
    let mut b = Builder::new(BASE);

    // 1. ALU tight loop (`SimpleLoop` promoting r10/r11 -> 32-byte aligned on x86_64).
    let loop_fn = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 10, 0, 0)); // mov r10, #0
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 11, 0, LSL, 0)); // mov r11, r0
    let loop_top = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 10, 10, 11, LSL, 0)); // add r10, r10, r11
    b.arm(dp_imm(AL, OP_SUB, true, 11, 11, 1, 0)); // subs r11, r11, #1
    let j_loop = b.arm(0);
    b.patch_arm(j_loop, b_cond(NE, j_loop, loop_top));
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 0, 10, LSL, 0)); // mov r0, r10
    b.arm(0xE12F_FF1E); // bx lr

    // 2. Self-recursive `fib(15)` exercising direct `BL` inside lazy code.
    let fib_fn = b.addr();
    b.arm(dp_imm(AL, OP_CMP, true, 0, 0, 2, 0)); // cmp r0, #2
    b.arm((LT << 28) | 0x012F_FF1E); // bxlt lr
    b.arm(0xE92D_4030); // push {r4, r5, lr}
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 4, 0, LSL, 0)); // mov r4, r0
    b.arm(dp_imm(AL, OP_SUB, false, 4, 0, 1, 0)); // sub r0, r4, #1
    let j_fib1 = b.arm(0);
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 5, 0, LSL, 0)); // mov r5, r0
    b.arm(dp_imm(AL, OP_SUB, false, 4, 0, 2, 0)); // sub r0, r4, #2
    let j_fib2 = b.arm(0);
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 5, LSL, 0)); // add r0, r0, r5
    b.arm(0xE8BD_8030); // pop {r4, r5, pc}
    b.patch_arm(j_fib1, bl_cond(AL, j_fib1, fib_fn));
    b.patch_arm(j_fib2, bl_cond(AL, j_fib2, fib_fn));

    // 3. Memory load/store stride loop (+ slow-path read/write via `Arm32Host::minimal`).
    let mem_fn = b.addr();
    let mem_top = b.addr();
    b.arm(0xE490_3004); // ldr r3, [r0], #4
    b.arm(dp_imm(AL, OP_ADD, false, 3, 3, 5, 0)); // add r3, r3, #5
    b.arm(0xE481_3004); // str r3, [r1], #4
    b.arm(dp_imm(AL, OP_SUB, true, 2, 2, 1, 0)); // subs r2, r2, #1
    let j_mem = b.arm(0);
    b.patch_arm(j_mem, b_cond(NE, j_mem, mem_top));
    b.arm(0xE594_5000); // ldr r5, [r4] (slow read)
    b.arm(dp_imm(AL, OP_ADD, false, 5, 5, 11, 0)); // add r5, r5, #11
    b.arm(0xE584_5000); // str r5, [r4] (slow write)
    b.arm(0xE12F_FF1E); // bx lr

    // 4. VFPv2 scalar float arithmetic (add/mul/sub/sqrt).
    let vfp_fn = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 4, 0, 1)); // vadd.f32 s4, s0, s1
    b.arm(vfp_dp(AL, false, 0b0010, false, 5, 4, 2)); // vmul.f32 s5, s4, s2
    b.arm(vfp_dp(AL, false, 0b0011, true, 6, 5, 3)); // vsub.f32 s6, s5, s3
    b.arm(vfp_sqrt_s(7, 6)); // vsqrt.f32 s7, s6
    b.arm(0xE12F_FF1E); // bx lr

    let loaded = LoadedModule::empty_lazy(CompileOptions::default(), LazyConfig::default())
        .expect("empty_lazy failed");
    assert_eq!(loaded.entry_count(), 0);
    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b.bytes);

    m.ctx.r[0] = 100;
    assert!(m.run_pc(&loaded, loop_fn, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(m.ctx.r[0], 5050);

    #[cfg(target_arch = "x86_64")]
    {
        let rx_loop = loaded.lookup_uncached(loop_fn).expect("loop_fn missing");
        let prologue_addr = (rx_loop as usize) - 4; // 4-byte `sub rsp, 8` prologue precedes body entry
        assert_eq!(
            prologue_addr % 32,
            0,
            "SimpleLoop lazy function prologue should be 32-byte aligned"
        );
    }

    m.ctx.r[0] = 15;
    assert!(m.run_pc(&loaded, fib_fn, 1_000_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 610);
    assert_eq!(loaded.lazy_stats().compiled_functions, 2);

    for i in 0..8u32 {
        m.host.write_heap_u32(HEAP + i * 4, i * 10);
    }
    m.host.slow[0..4].copy_from_slice(&31u32.to_le_bytes());
    m.ctx.r[0] = HEAP;
    m.ctx.r[1] = HEAP + 0x400;
    m.ctx.r[2] = 8;
    m.ctx.r[4] = SLOW_BASE;
    assert!(m.run_pc(&loaded, mem_fn, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    for i in 0..8u32 {
        assert_eq!(m.host.read_heap_u32(HEAP + 0x400 + i * 4), i * 10 + 5);
    }
    assert_eq!(u32::from_le_bytes(m.host.slow[0..4].try_into().unwrap()), 42);
    assert_eq!((m.host.slow_reads, m.host.slow_writes), (1, 1));

    m.vfp[0] = 7.0f32.to_bits();
    m.vfp[1] = 2.0f32.to_bits();
    m.vfp[2] = 3.0f32.to_bits();
    m.vfp[3] = 2.0f32.to_bits();
    assert!(m.run_pc(&loaded, vfp_fn, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(f32::from_bits(m.vfp[4]), 9.0);
    assert_eq!(f32::from_bits(m.vfp[5]), 27.0);
    assert_eq!(f32::from_bits(m.vfp[6]), 25.0);
    assert_eq!(f32::from_bits(m.vfp[7]), 5.0);
    assert_eq!(loaded.lazy_stats().compiled_functions, 4);
}

// ---------------------------------------------------------------------------
// Scenario 4: Overlay hot-swap, live AOT patching, negative icache eviction,
//             and `invalidate_code_range_live` from inside an override hook
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn live_patch_override(ec: *mut ExecContext, _orig_body: *const u8) {
    unsafe {
        let host = &mut *((*ec).ctx.user as *mut HostState);
        host.live_override_hits += 1;
        let mut v2 = [0u8; 12];
        v2[0..8].copy_from_slice(&mov_imm16_words(0, 0x2222));
        v2[8..12].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes());
        host.write_code_bytes(OVERLAY_BASE, &v2);
        let loaded = &*(*ec).loaded_ptr;
        host.live_override_removed =
            loaded.invalidate_code_range_live(OVERLAY_BASE, OVERLAY_BASE + 0x100);
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn live_patch_override(ec: *mut ExecContext, _orig_body: *const u8) {
    unsafe {
        let host = &mut *((*ec).ctx.user as *mut HostState);
        host.live_override_hits += 1;
        let mut v2 = [0u8; 12];
        v2[0..8].copy_from_slice(&mov_imm16_words(0, 0x2222));
        v2[8..12].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes());
        host.write_code_bytes(OVERLAY_BASE, &v2);
        let loaded = &*(*ec).loaded_ptr;
        host.live_override_removed =
            loaded.invalidate_code_range_live(OVERLAY_BASE, OVERLAY_BASE + 0x100);
    }
}

#[test]
fn overlay_hotswap_aot_patching_negative_icache_and_live_invalidation() {
    let mut b = Builder::new(BASE);

    let caller_indirect = b.addr();
    b.arm(0xE92D_4000); // push {lr}
    b.arm(0xE12F_FF31); // blx r1
    b.arm(0xE8BD_8000); // pop {pc}

    let caller_direct = b.addr();
    b.arm(0xE92D_4000); // push {lr}
    let j_patched = b.arm(0);
    b.arm(0xE8BD_8000); // pop {pc}

    // Padding so `patched_fn` stays in its own origin piece.
    for _ in 0..4 {
        b.arm(0xE1A0_0000);
    }
    let patched_fn = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x33, 0));
    b.arm(0xE12F_FF1E);
    b.patch_arm(j_patched, bl_cond(AL, j_patched, patched_fn));

    for _ in 0..4 {
        b.arm(0xE1A0_0000);
    }
    let trigger_override = b.addr();
    b.arm(0xE12F_FF1E);

    let driver = b.addr();
    b.arm(0xE92D_4070); // push {r4, r5, r6, lr}
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 6, 1, LSL, 0)); // mov r6, r1 (OVERLAY_BASE)
    b.arm(0xE12F_FF36); // blx r6 -> v1
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 4, 0, LSL, 0)); // mov r4, r0
    let j_trig = b.arm(0); // bl trigger_override
    b.arm(0xE12F_FF36); // blx r6 -> v2
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 5, 0, LSL, 0)); // mov r5, r0
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 0, 4, LSL, 0)); // mov r0, r4
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 1, 5, LSL, 0)); // mov r1, r5
    b.arm(0xE8BD_8070); // pop {r4, r5, r6, pc}
    b.patch_arm(j_trig, bl_cond(AL, j_trig, trigger_override));

    let mut ov1 = Builder::new(OVERLAY_BASE);
    emit_mov_imm16(&mut ov1, 0, 0x1111);
    ov1.arm(0xE12F_FF1E);

    let mut ov2 = Builder::new(OVERLAY_BASE);
    emit_mov_imm16(&mut ov2, 0, 0x2222);
    ov2.arm(0xE12F_FF1E);

    let (_, mut loaded) = compile_loaded_with_opts(
        b.bytes.clone(),
        &[
            (caller_indirect, SeedSource::Entry),
            (caller_direct, SeedSource::Entry),
            (patched_fn, SeedSource::Call),
            (driver, SeedSource::Entry),
            (trigger_override, SeedSource::Override),
        ],
        &[trigger_override],
        CompileOptions::default(),
    );
    loaded.set_overrides(&[(trigger_override, live_patch_override)]);

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b.bytes);
    m.host.map_code(OVERLAY_BASE, &ov1.bytes);

    // 4a. Overlay v1 -> hot-swap to v2 via `invalidate_code_range`.
    assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x1111);

    m.host.write_code_bytes(OVERLAY_BASE, &ov2.bytes);
    assert!(loaded.invalidate_code_range(OVERLAY_BASE, OVERLAY_BASE + 0x100) >= 1);
    assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x2222);

    // 4b. Patch already-AOT-compiled function: test indirect call transparent recompile.
    assert!(m.run_pc(&loaded, caller_direct, 100_000));
    assert_eq!(m.ctx.r[0], 0x33);

    let patch_77 = [dp_imm(AL, OP_MOV, false, 0, 0, 0x77, 0), 0xE12F_FF1E];
    let patch_77_bytes: Vec<u8> = patch_77.into_iter().flat_map(u32::to_le_bytes).collect();
    m.host.write_code_bytes(patched_fn, &patch_77_bytes);
    assert!(loaded.invalidate_code_range(patched_fn, patched_fn + 8) >= 1);

    m.ctx.r[0] = 0;
    m.ctx.r[1] = patched_fn;
    assert!(m.run_pc(&loaded, caller_indirect, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x77);

    // Patch again to 0x88 and invalidate so LazyTable is empty; direct BL unwinds via stale_check
    // and resumes in lazily recompiled patched code.
    let patch_88 = [dp_imm(AL, OP_MOV, false, 0, 0, 0x88, 0), 0xE12F_FF1E];
    let patch_88_bytes: Vec<u8> = patch_88.into_iter().flat_map(u32::to_le_bytes).collect();
    m.host.write_code_bytes(patched_fn, &patch_88_bytes);
    assert!(loaded.invalidate_code_range(patched_fn, patched_fn + 8) >= 1);

    m.ctx.r[0] = 0;
    assert!(m.run_pc(&loaded, caller_direct, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], patched_fn);
    while m.ctx.exit == EXIT_UNWIND {
        let resume_pc = m.ctx.r[15] | (m.ctx.thumb as u32);
        m.ctx.exit = EXIT_NONE;
        assert!(unsafe { loaded.enter_pc(&mut m.ctx, resume_pc) });
    }
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x88);
    // `patched_fn` ran at depth 0 and returned to `caller_direct + 8` (`pop {pc}`).
    let ret_site = m.ctx.r[15];
    assert_eq!(ret_site, caller_direct + 8);
    assert!(unsafe { loaded.enter_pc(&mut m.ctx, ret_site) });
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(m.ctx.r[0], 0x88);

    // 4c. Negative icache eviction for newly mapped code at 0x0050_0000.
    m.ctx.r[1] = NEG_CACHE_BASE;
    assert!(m.run_pc(&loaded, caller_indirect, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], NEG_CACHE_BASE);
    let rej_after_first = loaded.lazy_stats().rejected_misses;
    assert!(rej_after_first >= 1);

    // Second miss must hit the negative icache slot (no additional rejected_misses).
    m.ctx.r[1] = NEG_CACHE_BASE;
    assert!(m.run_pc(&loaded, caller_indirect, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(loaded.lazy_stats().rejected_misses, rej_after_first);

    let mut late = Builder::new(NEG_CACHE_BASE);
    late.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x55, 0));
    late.arm(0xE12F_FF1E);
    m.host.map_code(NEG_CACHE_BASE, &late.bytes);
    loaded.invalidate_code_range(NEG_CACHE_BASE, NEG_CACHE_BASE + 0x1000);

    m.ctx.r[0] = 0;
    m.ctx.r[1] = NEG_CACHE_BASE;
    assert!(m.run_pc(&loaded, caller_indirect, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x55);

    // 4d. Live invalidation from inside an OverrideFn during `enter()`.
    m.host.write_code_bytes(OVERLAY_BASE, &ov1.bytes);
    loaded.invalidate_code_range(OVERLAY_BASE, OVERLAY_BASE + 0x100);
    m.ctx.r[0] = 0;
    m.ctx.r[1] = OVERLAY_BASE;
    assert!(m.run_pc(&loaded, driver, 100_000));
    assert_eq!(
        m.host.live_override_hits, 1,
        "live_patch_override should run once (got {} hits; ctx.r[15]=0x{:08X}, ctx.r[14]=0x{:08X})",
        m.host.live_override_hits, m.ctx.r[15], m.ctx.r[14]
    );
    assert!(m.host.live_override_removed >= 1);
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x1111);
    assert_eq!(m.ctx.r[1], 0x2222);
}

#[test]
fn arm32_live_invalidation_clears_negative_icache_from_lookup_body() {
    let mut b = Builder::new(BASE);
    let caller_indirect = b.addr();
    b.arm(0xE92D_4000); // push {lr}
    b.arm(0xE12F_FF31); // blx r1
    b.arm(0xE8BD_8000); // pop {pc}

    let (_, loaded) = compile_loaded_with_opts(
        b.bytes.clone(),
        &[(caller_indirect, SeedSource::Entry)],
        &[],
        CompileOptions::default(),
    );

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b.bytes);

    // Trigger a negative icache entry from inside enter() via arm32::helpers::lookup_body.
    m.ctx.r[1] = NEG_CACHE_BASE;
    assert!(m.run_pc(&loaded, caller_indirect, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], NEG_CACHE_BASE);
    let rej = loaded.lazy_stats().rejected_misses;
    assert_eq!(rej, 1);

    // Second miss hits the negative icache slot (no re-exploration).
    m.ctx.r[1] = NEG_CACHE_BASE;
    assert!(m.run_pc(&loaded, caller_indirect, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(loaded.lazy_stats().rejected_misses, rej);

    // Map code and call invalidate_code_range_live (NOT full invalidate_code_range).
    let mut late = Builder::new(NEG_CACHE_BASE);
    late.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x66, 0));
    late.arm(0xE12F_FF1E);
    m.host.map_code(NEG_CACHE_BASE, &late.bytes);
    loaded.invalidate_code_range_live(NEG_CACHE_BASE, NEG_CACHE_BASE + 0x100);

    m.ctx.r[0] = 0;
    m.ctx.r[1] = NEG_CACHE_BASE;
    assert!(m.run_pc(&loaded, caller_indirect, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x66);
}

// ---------------------------------------------------------------------------
// Scenario 5: Sentinel PCs, code_ranges, misaligned ARM, & UDF -> EXIT_UNDEF
// ---------------------------------------------------------------------------

#[test]
fn sentinels_code_ranges_misaligned_arm_and_udf() {
    let mut b = Builder::new(BASE);
    let ret_only = b.addr();
    b.arm(0xE12F_FF1E); // bx lr -> RETURN

    let jump_r1 = b.addr();
    b.arm(0xE12F_FF11); // bx r1

    let udf_fn = b.addr();
    b.arm(0xE7F0_00F0); // UDF

    let mut allowed = Builder::new(ALLOWED_BASE);
    allowed.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x42, 0));
    allowed.arm(0xE12F_FF1E);

    let mut forbidden = Builder::new(FORBIDDEN_BASE);
    forbidden.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x99, 0));
    forbidden.arm(0xE12F_FF1E);

    let (_, loaded) = compile_loaded_with_opts(
        b.bytes.clone(),
        &[(ret_only, SeedSource::Entry), (jump_r1, SeedSource::Entry)],
        &[],
        CompileOptions::default(),
    );
    let loaded = loaded
        .with_lazy_config(
            LazyConfig::default()
                .with_code_ranges(vec![(ALLOWED_BASE, ALLOWED_BASE + 0x1000)]),
        )
        .expect("with_lazy_config failed");

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b.bytes);
    m.host.map_code(ALLOWED_BASE, &allowed.bytes);
    m.host.map_code(FORBIDDEN_BASE, &forbidden.bytes);

    // Return to unmapped sentinel RETURN -> EXIT_NONE, 0 compilations.
    assert!(m.run_pc(&loaded, ret_only, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(loaded.lazy_stats().compiled_functions, 0);

    // Indirect jump to unmapped sentinel PCs -> EXIT_UNWIND, 0 compilations.
    for sentinel in [RETURN, 0x0000_0000] {
        m.ctx.r[1] = sentinel;
        assert!(m.run_pc(&loaded, jump_r1, 100_000));
        assert_eq!(m.ctx.exit, EXIT_UNWIND);
        assert_eq!(m.ctx.r[15], sentinel);
        assert_eq!(loaded.lazy_stats().compiled_functions, 0);
    }

    // code_ranges allowlist rejects FORBIDDEN_BASE and allows ALLOWED_BASE.
    let rej_before = loaded.lazy_stats().rejected_misses;
    m.ctx.r[1] = FORBIDDEN_BASE;
    assert!(m.run_pc(&loaded, jump_r1, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], FORBIDDEN_BASE);
    assert_eq!(loaded.lazy_stats().compiled_functions, 0);
    assert!(loaded.lazy_stats().rejected_misses > rej_before);

    m.ctx.r[0] = 0;
    m.ctx.r[1] = ALLOWED_BASE;
    assert!(m.run_pc(&loaded, jump_r1, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x42);
    assert_eq!(loaded.lazy_stats().compiled_functions, 1);

    // Misaligned ARM PC (`addr | 2`) is rejected without compiling by `enter_pc` /
    // `lookup_with_ctx`. (Note: ARMv6K `BX Rm` clears bits [1:0] when bit 0 == 0.)
    let compiled_before_mis = loaded.lazy_stats().compiled_functions;
    let rej_before_mis = loaded.lazy_stats().rejected_misses;
    let misaligned = ALLOWED_BASE | 2;
    assert!(!m.run_pc(&loaded, misaligned, 100_000));
    assert!(loaded.lazy_stats().rejected_misses > rej_before_mis);
    assert_eq!(loaded.lazy_stats().compiled_functions, compiled_before_mis);

    // Confirm ARM `BX Rm` masks `FORBIDDEN_BASE | 2` to `FORBIDDEN_BASE` and still unwinds.
    let misaligned_forbidden = FORBIDDEN_BASE | 2;
    m.ctx.r[1] = misaligned_forbidden;
    assert!(m.run_pc(&loaded, jump_r1, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], FORBIDDEN_BASE);
    assert_eq!(loaded.lazy_stats().compiled_functions, compiled_before_mis);

    // ARM UDF (0xE7F0_00F0) via Arm32Host::minimal -> EXIT_UNDEF.
    let udf_loaded = LoadedModule::empty_lazy(CompileOptions::default(), LazyConfig::default())
        .expect("empty_lazy failed");
    assert!(m.run_pc(&udf_loaded, udf_fn, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNDEF);
    assert_eq!(m.ctx.r[15], udf_fn);
    assert_eq!(m.ctx.svc, 0xE7F0_00F0);
}

// ---------------------------------------------------------------------------
// Scenario 6: Slab exhaustion & GC stress test
// ---------------------------------------------------------------------------

#[test]
fn lazy_slab_exhaustion_and_gc_stress() {
    const NUM_FNS: usize = 80;
    const ALU_STEPS: usize = 96;

    let mut b_aot = Builder::new(BASE);
    // AOT driver walks an array of function pointers at r0 (count = r1), summing r0 returns in r5.
    let driver = b_aot.addr();
    b_aot.arm(0xE92D_4000); // push {lr} (blx r2 below clobbers lr)
    b_aot.arm(dp_reg_imm(AL, OP_MOV, false, 0, 4, 0, LSL, 0)); // mov r4, r0
    b_aot.arm(dp_imm(AL, OP_MOV, false, 0, 5, 0, 0)); // mov r5, #0
    b_aot.arm(dp_reg_imm(AL, OP_MOV, false, 0, 6, 1, LSL, 0)); // mov r6, r1
    let top = b_aot.addr();
    b_aot.arm(0xE494_2004); // ldr r2, [r4], #4
    b_aot.arm(0xE12F_FF32); // blx r2
    b_aot.arm(dp_reg_imm(AL, OP_ADD, false, 5, 5, 0, LSL, 0)); // add r5, r5, r0
    b_aot.arm(dp_imm(AL, OP_SUB, true, 6, 6, 1, 0)); // subs r6, r6, #1
    let j_top = b_aot.arm(0);
    b_aot.patch_arm(j_top, b_cond(NE, j_top, top));
    b_aot.arm(dp_reg_imm(AL, OP_MOV, false, 0, 0, 5, LSL, 0)); // mov r0, r5
    b_aot.arm(0xE8BD_8000); // pop {pc}

    let mut b_stress = Builder::new(STRESS_BASE);
    let mut fns: Vec<(u32, u32)> = Vec::with_capacity(NUM_FNS);
    for i in 0..NUM_FNS {
        let fn_addr = b_stress.addr();
        let seed = (i as u32) + 1;
        b_stress.arm(dp_imm(AL, OP_ADD, false, 7, 0, seed & 0xFF, 0));
        let mut expected = seed & 0xFF;
        // Unrolled non-trivial ALU chain so each compiled function is ~0.5-1 KiB native code.
        for step in 0..ALU_STEPS {
            let imm = ((i * 7 + step * 3) as u32 & 0x7F) + 1;
            if (step & 1) == 0 {
                b_stress.arm(dp_imm(AL, OP_ADD, false, 0, 0, imm, 0));
                expected = expected.wrapping_add(imm);
            } else {
                b_stress.arm(dp_imm(AL, OP_ORR, false, 0, 0, imm, 0));
                expected |= imm;
            }
        }
        b_stress.arm(0xE12F_FF1E); // bx lr
        fns.push((fn_addr, expected));
    }

    let (_, loaded) = compile_loaded_with_opts(
        b_aot.bytes.clone(),
        &[(driver, SeedSource::Entry)],
        &[],
        CompileOptions::default(),
    );
    let loaded = loaded
        .with_lazy_config(
            LazyConfig::default()
                .with_slab_bytes(16 * 1024)
                .with_max_slabs(2),
        )
        .expect("with_lazy_config failed");

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b_aot.bytes);
    m.host.map_code(STRESS_BASE, &b_stress.bytes);

    // Pass 1: Separate `enter_pc` calls force outside-`enter()` slab GC.
    let mut expected_sum = 0u32;
    for (i, &(addr, exp)) in fns.iter().enumerate() {
        m.host.write_heap_u32(HEAP + (i as u32) * 4, addr);
        expected_sum = expected_sum.wrapping_add(exp);
        m.ctx.r[0] = 0;
        assert!(m.run_pc(&loaded, addr, 100_000));
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[0], exp, "separate call fn {i}");
    }
    let stats_p1 = loaded.lazy_stats();
    assert!(
        stats_p1.retired_slabs >= 1,
        "expected >=1 retired slab in pass 1, got {stats_p1:?}"
    );
    assert!(stats_p1.slab_count <= 2);

    // Pass 2: Dispatch all 80 functions inside a single `enter()` loop to hit `pending_gc`.
    let retired_before_p2 = stats_p1.retired_slabs;
    m.ctx.r[0] = HEAP;
    m.ctx.r[1] = NUM_FNS as u32;
    m.ctx.r[5] = 0;
    let mut unwind_resumes = 0u32;
    assert!(m.run_pc(&loaded, driver, 10_000_000));
    let mut rescheds = 0u32;
    while m.ctx.exit == EXIT_UNWIND || (m.ctx.exit == EXIT_NONE && m.ctx.r[15] != RETURN) {
        if m.ctx.exit == EXIT_UNWIND {
            unwind_resumes += 1;
        }
        rescheds += 1;
        assert!(rescheds < 400, "too many resumes during GC stress");
        let resume_pc = m.ctx.r[15] | (m.ctx.thumb as u32);
        m.ctx.exit = EXIT_NONE;
        m.ctx.budget = 10_000_000;
        assert!(unsafe { loaded.enter_pc(&mut m.ctx, resume_pc) });
    }
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(m.ctx.r[0], expected_sum);
    let stats_p2 = loaded.lazy_stats();
    assert!(
        unwind_resumes >= 1,
        "expected at least one pending_gc unwind inside enter(), got {unwind_resumes}"
    );
    assert!(
        stats_p2.retired_slabs > retired_before_p2,
        "expected GC reclamation during pass 2: before={retired_before_p2}, after={}",
        stats_p2.retired_slabs
    );
    assert!(stats_p2.slab_count <= 2);
}

#[test]
fn lazy_reclaim_slabs_clears_icache_regression() {
    // Bug-1 / C3 regression: with max_slabs = 1, compile & run fn_0 via enter_pc
    // to populate icache, compile enough functions outside enter() to trigger
    // reclaim_slabs(), then call fn_0 via indirect `blx r1` inside enter().
    const NUM_FNS: usize = 64;
    const ALU_STEPS: usize = 96;

    let mut b_aot = Builder::new(BASE);
    let caller = b_aot.addr();
    b_aot.arm(0xE92D_4000); // push {lr}
    b_aot.arm(0xE12F_FF31); // blx r1
    b_aot.arm(0xE8BD_8000); // pop {pc}

    let mut b_stress = Builder::new(STRESS_BASE);
    let mut fns: Vec<(u32, u32)> = Vec::with_capacity(NUM_FNS);
    for i in 0..NUM_FNS {
        let fn_addr = b_stress.addr();
        let seed = (i as u32) + 1;
        b_stress.arm(dp_imm(AL, OP_ADD, false, 7, 0, seed & 0xFF, 0));
        let mut expected = seed & 0xFF;
        for step in 0..ALU_STEPS {
            let imm = ((i * 7 + step * 3) as u32 & 0x7F) + 1;
            if (step & 1) == 0 {
                b_stress.arm(dp_imm(AL, OP_ADD, false, 0, 0, imm, 0));
                expected = expected.wrapping_add(imm);
            } else {
                b_stress.arm(dp_imm(AL, OP_ORR, false, 0, 0, imm, 0));
                expected |= imm;
            }
        }
        b_stress.arm(0xE12F_FF1E); // bx lr
        fns.push((fn_addr, expected));
    }

    let (_, loaded) = compile_loaded_with_opts(
        b_aot.bytes.clone(),
        &[(caller, SeedSource::Entry)],
        &[],
        CompileOptions::default(),
    );
    let loaded = loaded
        .with_lazy_config(
            LazyConfig::default()
                .with_slab_bytes(16 * 1024)
                .with_max_slabs(1),
        )
        .expect("with_lazy_config failed");

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b_aot.bytes);
    m.host.map_code(STRESS_BASE, &b_stress.bytes);

    let slot0 = quench::runtime::icache_slot(fns[0].0);
    m.ctx.r[0] = 0;
    assert!(m.run_pc(&loaded, fns[0].0, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], fns[0].1);

    let mut reclaimed = false;
    for (i, &(addr, exp)) in fns.iter().enumerate().skip(1) {
        if quench::runtime::icache_slot(addr) == slot0 {
            continue;
        }
        m.ctx.r[0] = 0;
        assert!(m.run_pc(&loaded, addr, 100_000));
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[0], exp, "filler fn {i}");
        if loaded.lazy_stats().retired_slabs >= 1 {
            reclaimed = true;
            break;
        }
    }
    assert!(reclaimed, "expected max_slabs=1 reclaim_slabs() to fire");
    assert_eq!(loaded.lazy_stats().slab_count, 1);

    let compiled_before_recall = loaded.lazy_stats().compiled_functions;
    m.ctx.r[0] = 0;
    m.ctx.r[1] = fns[0].0;
    assert!(m.run_pc(&loaded, caller, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(m.ctx.r[0], fns[0].1);
    assert!(
        loaded.lazy_stats().compiled_functions > compiled_before_recall,
        "fn_0 must be recompiled after reclaim_slabs() rather than hitting stale icache"
    );
}

// ---------------------------------------------------------------------------
// Scenario 7: Turbo / Fastmem AOT <-> Lazy ABI interop
// ---------------------------------------------------------------------------

#[cfg(target_pointer_width = "64")]
#[test]
fn fastmem_unmasked_masked_and_default_pagetable_guard() {
    // 7a. Unmasked Turbo Fastmem AOT -> Lazy ARM + Thumb with `Arm32Host::fastmem_only()`.
    let mut b1 = Builder::new(BASE);
    let caller = b1.addr();
    b1.arm(0xE92D_4000); // push {lr}
    b1.arm(0xE12F_FF31); // blx r1 (lazy ARM)
    b1.arm(0xE8BD_4000); // pop {lr}
    b1.arm(0xE12F_FF12); // bx r2 (lazy Thumb)

    // Keep lazy ARM + Thumb callees in CODE2_BASE so AOT `fill_gap_starts()` cannot discover them.
    let mut b2 = Builder::new(CODE2_BASE);
    let callee_arm = b2.addr();
    b2.arm(0xE92D_4010); // push {r4, lr}
    b2.arm(0xE583_0000); // str r0, [r3]
    b2.arm(0xE593_4000); // ldr r4, [r3]
    b2.arm(dp_imm(AL, OP_ADD, false, 4, 0, 11, 0)); // add r0, r4, #11
    b2.arm(0xE8BD_8010); // pop {r4, pc}

    let callee_thumb = b2.addr();
    b2.thumb(0x6018); // str r0, [r3, #0]
    b2.thumb(0x681A); // ldr r2, [r3, #0]
    b2.thumb(0x3005); // adds r0, #5
    b2.thumb(0x1810); // adds r0, r2, r0
    b2.thumb(0x4770); // bx lr

    let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
    arena.map_ram(BASE, PAGE_SIZE).expect("map BASE");
    arena.map_ram(CODE2_BASE, PAGE_SIZE).expect("map CODE2_BASE");
    arena.map_ram(HEAP, HEAP_SIZE).expect("map HEAP");
    arena.map_ram(STACK_BASE, STACK_SIZE).expect("map STACK");
    arena.write_slice(BASE, &b1.bytes).expect("write b1");
    arena.write_slice(CODE2_BASE, &b2.bytes).expect("write b2");
    let base_ptr = arena.base_ptr();
    let arena_shared = Arc::new(Mutex::new(arena));

    let reader_arena = Arc::clone(&arena_shared);
    let (_, turbo_loaded) = compile_loaded_with_opts(
        b1.bytes.clone(),
        &[(caller, SeedSource::Entry)],
        &[],
        CompileOptions::turbo_fastmem(None),
    );
    let turbo_loaded = turbo_loaded
        .with_lazy_config(LazyConfig::default().with_reader(CodeReader::Custom(Box::new(
            move |addr, out| reader_arena.lock().unwrap().read_mapped_prefix(addr, out),
        ))))
        .expect("with_lazy_config for unmasked fastmem failed");

    let mut m = Machine::new(&FASTMEM_ONLY_HOST);
    m.ctx.read_pages = base_ptr as *const *mut u8;
    m.ctx.write_pages = base_ptr as *const *mut u8;
    m.ctx.r[0] = 20;
    m.ctx.r[1] = callee_arm;
    m.ctx.r[2] = callee_thumb | 1;
    m.ctx.r[3] = HEAP + 0x40;
    assert!(m.run_pc(&turbo_loaded, caller, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 67); // (20 + 11) + (20 + 11 + 5)
    let mut word = [0u8; 4];
    arena_shared
        .lock()
        .unwrap()
        .read_slice(HEAP + 0x40, &mut word)
        .unwrap();
    assert_eq!(u32::from_le_bytes(word), 31);
    assert!(turbo_loaded.lazy_stats().compiled_functions >= 2);

    // 7b. Masked fastmem v1 disk-cache reload & in-memory mask propagation.
    let mut b_mask = Builder::new(BASE);
    let aot_stub = b_mask.addr();
    b_mask.arm(0xE12F_FF1E);

    let mut lazy_mask = Builder::new(CODE2_BASE);
    let masked_fn = lazy_mask.addr();
    lazy_mask.arm(0xE580_1000); // str r1, [r0] (writes HEAP + 0x10 -> wraps to 0x10)
    lazy_mask.arm(0xE592_3000); // ldr r3, [r2] (reads HEAP + 0x1_0010 -> wraps to 0x10)
    lazy_mask.arm(0xE12F_FF1E); // bx lr

    let masked_opts = CompileOptions {
        memory_mode: MemoryMode::Fastmem { mask: Some(0xFFFF) },
        ..CompileOptions::default()
    };
    let (masked_img, masked_in_mem) = compile_loaded_with_opts(
        b_mask.bytes,
        &[(aot_stub, SeedSource::Entry)],
        &[],
        masked_opts,
    );
    assert_eq!(masked_in_mem.fastmem_mask(), Some(0xFFFF));

    let mut serialized = Vec::new();
    masked_img.write_to(&mut serialized).expect("write_to failed");
    let reloaded = LoadedModule::read_exec(Cursor::new(&serialized)).expect("read_exec failed");
    assert_eq!(reloaded.fastmem_mask(), None);

    let code_arc: Arc<[u8]> = Arc::from(lazy_mask.bytes.clone());
    // Missing fastmem_mask on reloaded masked-fastmem v1 cache must be rejected.
    assert!(reloaded
        .with_lazy_config(LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: CODE2_BASE,
            bytes: Arc::clone(&code_arc),
        }))
        .is_err());

    let reloaded = LoadedModule::read_exec(Cursor::new(&serialized)).expect("read_exec failed");
    let reloaded = reloaded
        .with_lazy_config(
            LazyConfig::default()
                .with_fastmem_mask(Some(0xFFFF))
                .with_reader(CodeReader::StaticSlice {
                    base: CODE2_BASE,
                    bytes: Arc::clone(&code_arc),
                }),
        )
        .expect("reloaded masked fastmem with mask should succeed");

    let masked_in_mem = masked_in_mem
        .with_lazy_config(LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: CODE2_BASE,
            bytes: code_arc,
        }))
        .expect("in-memory masked fastmem should inherit mask automatically");

    for (label, module) in [("reloaded", &reloaded), ("in_mem", &masked_in_mem)] {
        let mut masked_buf = AlignedBuf::new_zeroed(0x1_0010, 0x1_0000);
        let mut m = Machine::new(&FASTMEM_ONLY_HOST);
        m.ctx.read_pages = masked_buf.as_mut_ptr() as *const *mut u8;
        m.ctx.write_pages = masked_buf.as_mut_ptr() as *const *mut u8;
        m.ctx.r[0] = HEAP + 0x10;
        m.ctx.r[1] = 0xCAFE_BABE;
        m.ctx.r[2] = HEAP + 0x1_0010; // wraps to offset 0x10 under mask 0xFFFF
        assert!(m.run_pc(module, masked_fn, 100_000), "{label}");
        assert_eq!(m.ctx.exit, EXIT_NONE, "{label}");
        assert_eq!(m.ctx.r[3], 0xCAFE_BABE, "{label}");
        assert_eq!(
            &masked_buf.as_slice()[0x10..0x14],
            &0xCAFE_BABEu32.to_le_bytes(),
            "{label}"
        );
    }

    // 7c. Default opt-out Fastmem module with default CodeReader::PageTable never crashes.
    let (_, guarded_fastmem) = compile_loaded_with_opts(
        b1.bytes.clone(),
        &[(caller, SeedSource::Entry)],
        &[],
        CompileOptions::turbo_fastmem(None),
    );
    let mut m = Machine::new(&FASTMEM_ONLY_HOST);
    m.ctx.read_pages = base_ptr as *const *mut u8;
    m.ctx.write_pages = base_ptr as *const *mut u8;
    m.ctx.r[1] = callee_arm;
    m.ctx.r[2] = callee_thumb | 1;
    assert!(m.run_pc(&guarded_fastmem, caller, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], callee_arm);
    assert_eq!(guarded_fastmem.lazy_stats().compiled_functions, 0);

    // Explicit `with_lazy_config` rejects `CodeReader::PageTable` on Fastmem modules.
    assert!(guarded_fastmem
        .with_lazy_config(LazyConfig::default())
        .is_err());
}

// ---------------------------------------------------------------------------
// Scenario 8: `iced-x86` disassembly audit of lazily compiled x86_64 code
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
mod x64_lazy_audit {
    use super::*;
    use iced_x86::{
        Code, Decoder, DecoderOptions, FastFormatter, FlowControl, Instruction,
        InstructionInfoFactory, InstructionInfoOptions, Mnemonic, OpAccess, OpKind, Register,
    };
    use quench::arch::arm32::abi::offsets;
    use std::collections::{BTreeMap, VecDeque};

    fn fmt_insn(instr: &Instruction) -> String {
        let mut out = String::new();
        let mut fmt = FastFormatter::new();
        fmt.format(instr, &mut out);
        format!("0x{:016X}: {out}", instr.ip())
    }

    #[cfg(target_os = "linux")]
    fn readable_spans_around(anchor: u64) -> Option<Vec<(u64, u64)>> {
        let lo = anchor.saturating_sub(0x1000);
        let hi = anchor.saturating_add(0x4000);
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for line in maps.lines() {
            let mut cols = line.split_whitespace();
            let (Some(range), Some(perms)) = (cols.next(), cols.next()) else {
                continue;
            };
            if !perms.starts_with('r') {
                continue;
            }
            let Some((s_hex, e_hex)) = range.split_once('-') else {
                continue;
            };
            let (Ok(s), Ok(e)) = (u64::from_str_radix(s_hex, 16), u64::from_str_radix(e_hex, 16))
            else {
                continue;
            };
            if e > lo && s < hi {
                spans.push((s, e));
            }
        }
        spans.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
        for (s, e) in spans {
            if let Some(last) = merged.last_mut().filter(|last| s <= last.1) {
                last.1 = last.1.max(e);
            } else {
                merged.push((s, e));
            }
        }
        Some(merged)
    }

    #[cfg(not(target_os = "linux"))]
    fn readable_spans_around(_anchor: u64) -> Option<Vec<(u64, u64)>> {
        None
    }

    fn safe_read_len(ip: u64, spans: Option<&[(u64, u64)]>) -> usize {
        if let Some(spans) = spans {
            for &(s, e) in spans {
                if ip >= s && ip < e {
                    return ((e - ip) as usize).min(15);
                }
            }
            return 0;
        }
        (0x1000usize - (ip as usize & 0xFFF)).min(15)
    }

    // Decodes a single instruction from live RX memory without ever reading past
    // the known readable mapping (on Linux) or current 4 KiB page boundary into PROT_NONE.
    unsafe fn decode_rx_at(ip: u64, spans: Option<&[(u64, u64)]>) -> Instruction {
        let len = safe_read_len(ip, spans);
        assert!(len > 0, "attempt to decode unreadable address 0x{ip:016X}");
        let slice = unsafe { std::slice::from_raw_parts(ip as *const u8, len) };
        let mut dec = Decoder::with_ip(64, slice, ip, DecoderOptions::NONE);
        dec.decode()
    }

    fn audit_lazy_fn(name: &str, rx_entry: *const u8, check_align_32: bool) {
        let entry_ip = rx_entry as u64;
        assert!(!rx_entry.is_null(), "{name}: null rx_entry");
        let spans = readable_spans_around(entry_ip);
        let spans_ref = spans.as_deref();
        // On x86_64, `rx_entry` points to `raw_body`, 4 bytes after the aligned
        // `sub rsp, 8` prologue (`raw_prologue`).
        let prologue_ip = entry_ip - 4;
        let prologue = unsafe { decode_rx_at(prologue_ip, spans_ref) };
        assert!(
            prologue.mnemonic() == Mnemonic::Sub
                && prologue.op0_kind() == OpKind::Register
                && prologue.op0_register() == Register::RSP
                && matches!(
                    prologue.op1_kind(),
                    OpKind::Immediate8to64 | OpKind::Immediate32to64
                )
                && prologue.immediate(1) == 8,
            "{name}: expected 4-byte `sub rsp, 8` prologue at 0x{prologue_ip:X}, got {}",
            fmt_insn(&prologue)
        );
        assert_eq!(prologue_ip % 16, 0, "{name}: prologue not 16-byte aligned");
        if check_align_32 {
            assert_eq!(
                prologue_ip % 32,
                0,
                "{name}: SimpleLoop prologue not 32-byte aligned"
            );
        }

        // Follow reachable intra-function blocks starting at `entry_ip` (entered with
        // `RSP % 16 == 0` after `sub rsp, 8`), keeping stub header jumps/calls distinct.
        let mut insns: BTreeMap<u64, Instruction> = BTreeMap::new();
        let mut rsp_mod16: BTreeMap<u64, u8> = BTreeMap::new();
        let mut live_flags: BTreeMap<u64, u32> = BTreeMap::new();
        let mut prev_of: BTreeMap<u64, Instruction> = BTreeMap::new();
        let mut queue: VecDeque<(u64, u8, u32)> = VecDeque::new();
        queue.push_back((entry_ip, 0, 0));

        // Conservative intra-function span around `entry_ip`.
        let fn_lo = entry_ip;
        let fn_hi = entry_ip + 0x4000;
        let mut info_factory = InstructionInfoFactory::new();

        while let Some((ip, cur_mod16, cur_flags)) = queue.pop_front() {
            if let Some(&prev_mod16) = rsp_mod16.get(&ip) {
                assert_eq!(
                    prev_mod16, cur_mod16,
                    "{name}: inconsistent RSP%16 at 0x{ip:X}: {prev_mod16} vs {cur_mod16}"
                );
                let prev_f = live_flags.get(&ip).copied().unwrap_or(0);
                let joined = prev_f & cur_flags;
                if joined != prev_f {
                    live_flags.insert(ip, joined);
                }
                continue;
            }
            let instr = unsafe { decode_rx_at(ip, spans_ref) };
            assert!(
                !instr.is_invalid()
                    && instr.code() != Code::INVALID
                    && instr.mnemonic() != Mnemonic::Ud2
                    && instr.mnemonic() != Mnemonic::Int3,
                "{name}: invalid/trap instruction at {}",
                fmt_insn(&instr)
            );
            insns.insert(ip, instr);
            rsp_mod16.insert(ip, cur_mod16);
            live_flags.insert(ip, cur_flags);

            // EFLAGS read check everywhere (including entry and right after calls/branches).
            let rflags_read = instr.rflags_read();
            if (rflags_read & !cur_flags) != 0 {
                panic!(
                    "{name}: EFLAGS hazard at {}: reads 0x{rflags_read:X} with live=0x{cur_flags:X}",
                    fmt_insn(&instr)
                );
            }

            // HOST_MXCSR check on indirect host calls `[rbx + disp]`.
            if instr.mnemonic() == Mnemonic::Call && instr.op0_kind() == OpKind::Memory {
                assert!(
                    instr.memory_base() == Register::RBX && instr.memory_index() == Register::None,
                    "{name}: unexpected indirect memory call at {}",
                    fmt_insn(&instr)
                );
                let disp = instr.memory_displacement64();
                if disp != offsets::FN_VFP_VECTOR as u64 {
                    let prev = prev_of.get(&ip).unwrap_or_else(|| {
                        panic!("{name}: host call missing predecessor at {}", fmt_insn(&instr))
                    });
                    assert!(
                        prev.mnemonic() == Mnemonic::Ldmxcsr
                            && prev.op0_kind() == OpKind::Memory
                            && prev.memory_base() == Register::RBX
                            && prev.memory_index() == Register::None
                            && prev.memory_displacement64() == offsets::HOST_MXCSR as u64,
                        "{name}: host call [rbx + {disp}] not preceded by ldmxcsr [rbx + {}]:\n  prev: {}\n  call: {}",
                        offsets::HOST_MXCSR,
                        fmt_insn(prev),
                        fmt_insn(&instr)
                    );
                }
            }

            // Pinned register invariants inside compiled lazy function body.
            let info = info_factory.info_options(&instr, InstructionInfoOptions::NO_MEMORY_USAGE);
            let mut next_mod16 = cur_mod16;
            for ri in info.used_registers() {
                if !matches!(
                    ri.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) {
                    continue;
                }
                let reg = ri.register();
                let full = reg.full_register();
                assert!(
                    full != Register::RBX && full != Register::R12,
                    "{name}: pinned register {full:?} written at {}",
                    fmt_insn(&instr)
                );
                if full == Register::RBP && reg != Register::EBP {
                    let ok32 = instr.op_count() >= 1
                        && instr.op0_kind() == OpKind::Register
                        && instr.op0_register() == Register::EBP;
                    assert!(ok32, "{name}: illegal RBP write at {}", fmt_insn(&instr));
                }
                if full == Register::R13 && reg != Register::R13D {
                    let ok32 = instr.op_count() >= 1
                        && instr.op0_kind() == OpKind::Register
                        && instr.op0_register() == Register::R13D;
                    assert!(ok32, "{name}: illegal R13 write at {}", fmt_insn(&instr));
                }
                if full == Register::R14 {
                    assert!(
                        matches!(instr.mnemonic(), Mnemonic::Add | Mnemonic::Sub),
                        "{name}: illegal R14 write at {}",
                        fmt_insn(&instr)
                    );
                }
                if full == Register::R15 {
                    assert!(
                        matches!(instr.mnemonic(), Mnemonic::Mov | Mnemonic::And | Mnemonic::Or),
                        "{name}: illegal R15 write at {}",
                        fmt_insn(&instr)
                    );
                }
                if full == Register::RSP {
                    let is_sub8 = instr.mnemonic() == Mnemonic::Sub
                        && instr.op0_kind() == OpKind::Register
                        && instr.op0_register() == Register::RSP
                        && matches!(instr.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64)
                        && instr.immediate(1) == 8;
                    let is_add8 = instr.mnemonic() == Mnemonic::Add
                        && instr.op0_kind() == OpKind::Register
                        && instr.op0_register() == Register::RSP
                        && matches!(instr.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64)
                        && instr.immediate(1) == 8;
                    let is_ret = instr.flow_control() == FlowControl::Return;
                    let is_call = matches!(
                        instr.flow_control(),
                        FlowControl::Call | FlowControl::IndirectCall
                    );
                    if is_sub8 || is_add8 {
                        next_mod16 = (next_mod16 + 8) & 15;
                    } else {
                        assert!(
                            is_ret || is_call,
                            "{name}: illegal RSP write at {}",
                            fmt_insn(&instr)
                        );
                    }
                }
            }

            let defined =
                instr.rflags_written() | instr.rflags_cleared() | instr.rflags_set();
            let undef = instr.rflags_undefined();
            let next_flags = (cur_flags & !undef) | defined;

            match instr.flow_control() {
                FlowControl::Return => {
                    assert_eq!(
                        cur_mod16, 8,
                        "{name}: return with RSP%16={cur_mod16} at {}",
                        fmt_insn(&instr)
                    );
                    let prev = prev_of.get(&ip).unwrap_or_else(|| {
                        panic!("{name}: ret without predecessor at {}", fmt_insn(&instr))
                    });
                    assert!(
                        prev.mnemonic() == Mnemonic::Add
                            && prev.op0_kind() == OpKind::Register
                            && prev.op0_register() == Register::RSP
                            && matches!(
                                prev.op1_kind(),
                                OpKind::Immediate8to64 | OpKind::Immediate32to64
                            )
                            && prev.immediate(1) == 8,
                        "{name}: ret not preceded by `add rsp, 8`:\n  prev: {}\n  ret: {}",
                        fmt_insn(prev),
                        fmt_insn(&instr)
                    );
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    assert_eq!(
                        cur_mod16, 0,
                        "{name}: call with RSP%16={cur_mod16} at {}",
                        fmt_insn(&instr)
                    );
                    let next_ip = instr.next_ip();
                    prev_of.insert(next_ip, instr);
                    queue.push_back((next_ip, next_mod16, 0));
                }
                FlowControl::UnconditionalBranch => {
                    let tgt = instr.near_branch64();
                    if (fn_lo..fn_hi).contains(&tgt) {
                        queue.push_back((tgt, next_mod16, 0));
                    }
                }
                FlowControl::ConditionalBranch => {
                    let tgt = instr.near_branch64();
                    if (fn_lo..fn_hi).contains(&tgt) {
                        queue.push_back((tgt, next_mod16, 0));
                    }
                    let next_ip = instr.next_ip();
                    prev_of.insert(next_ip, instr);
                    queue.push_back((next_ip, next_mod16, next_flags));
                }
                FlowControl::IndirectBranch => {
                    assert_eq!(
                        cur_mod16, 0,
                        "{name}: indirect tail-jump with RSP%16={cur_mod16} at {}",
                        fmt_insn(&instr)
                    );
                }
                FlowControl::Next => {
                    let next_ip = instr.next_ip();
                    prev_of.insert(next_ip, instr);
                    queue.push_back((next_ip, next_mod16, next_flags));
                }
                other => panic!("{name}: unexpected FlowControl {other:?} at {}", fmt_insn(&instr)),
            }
        }

        // Verify all intra-function branch targets land on decoded instruction starts.
        for instr in insns.values() {
            if matches!(
                instr.flow_control(),
                FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
            ) {
                let tgt = instr.near_branch64();
                if (fn_lo..fn_hi).contains(&tgt) {
                    assert!(
                        insns.contains_key(&tgt),
                        "{name}: branch target 0x{tgt:X} not on instruction boundary from {}",
                        fmt_insn(instr)
                    );
                }
            }
        }
        assert!(!insns.is_empty(), "{name}: decoded zero instructions");
    }

    #[test]
    fn lazy_x64_iced_disassembly_audit_default_and_turbo() {
        let mut b = Builder::new(BASE);

        // SimpleLoop (ALU r10/r11)
        let loop_fn = b.addr();
        b.arm(dp_imm(AL, OP_MOV, false, 0, 10, 0, 0));
        b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 11, 0, LSL, 0));
        let top = b.addr();
        b.arm(dp_reg_imm(AL, OP_ADD, false, 10, 10, 11, LSL, 0));
        b.arm(dp_imm(AL, OP_SUB, true, 11, 11, 1, 0));
        let j_loop = b.arm(0);
        b.patch_arm(j_loop, b_cond(NE, j_loop, top));
        b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 0, 10, LSL, 0));
        b.arm(0xE12F_FF1E);

        // Thumb-1 function
        let thumb_fn = b.addr();
        b.thumb(0x3009); // adds r0, #9
        b.thumb(0x0040); // lsls r0, r0, #1
        b.thumb(0x4770); // bx lr
        b.align4();

        // VFPv2 scalar float
        let vfp_fn = b.addr();
        b.arm(vfp_dp(AL, false, 0b0011, false, 4, 0, 1));
        b.arm(vfp_dp(AL, false, 0b0010, false, 5, 4, 2));
        b.arm(vfp_sqrt_s(6, 5));
        b.arm(0xE12F_FF1E);

        // Self-recursive BL (`fib`)
        let fib_fn = b.addr();
        b.arm(dp_imm(AL, OP_CMP, true, 0, 0, 2, 0));
        b.arm((LT << 28) | 0x012F_FF1E);
        b.arm(0xE92D_4030);
        b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 4, 0, LSL, 0));
        b.arm(dp_imm(AL, OP_SUB, false, 4, 0, 1, 0));
        let j_f1 = b.arm(0);
        b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 5, 0, LSL, 0));
        b.arm(dp_imm(AL, OP_SUB, false, 4, 0, 2, 0));
        let j_f2 = b.arm(0);
        b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 5, LSL, 0));
        b.arm(0xE8BD_8030);
        b.patch_arm(j_f1, bl_cond(AL, j_f1, fib_fn));
        b.patch_arm(j_f2, bl_cond(AL, j_f2, fib_fn));

        // Slow-path memory (for Default mode)
        let slow_fn = b.addr();
        b.arm(0xE590_2000); // ldr r2, [r0]
        b.arm(dp_imm(AL, OP_ADD, false, 2, 2, 3, 0));
        b.arm(0xE580_2000); // str r2, [r0]
        b.arm(0xE12F_FF1E);

        let code_arc: Arc<[u8]> = Arc::from(b.bytes.clone());

        // 1. Default options
        let default_mod = LoadedModule::empty_lazy(
            CompileOptions::default(),
            LazyConfig::default().with_reader(CodeReader::StaticSlice {
                base: BASE,
                bytes: Arc::clone(&code_arc),
            }),
        )
        .expect("empty_lazy default failed");
        let mut m = Machine::new(&MINIMAL_HOST);
        m.ctx.r[0] = 20;
        assert!(m.run_pc(&default_mod, loop_fn, 100_000));
        assert_eq!(m.ctx.r[0], 210);
        m.ctx.r[0] = 6;
        assert!(m.run_pc(&default_mod, thumb_fn | 1, 100_000));
        assert_eq!(m.ctx.r[0], 30);
        m.vfp[0] = 2.0f32.to_bits();
        m.vfp[1] = 2.0f32.to_bits();
        m.vfp[2] = 4.0f32.to_bits();
        assert!(m.run_pc(&default_mod, vfp_fn, 100_000));
        assert_eq!(f32::from_bits(m.vfp[6]), 4.0);
        m.ctx.r[0] = 10;
        assert!(m.run_pc(&default_mod, fib_fn, 100_000));
        assert_eq!(m.ctx.r[0], 55);
        m.host.slow[0..4].copy_from_slice(&14u32.to_le_bytes());
        m.ctx.r[0] = SLOW_BASE;
        assert!(m.run_pc(&default_mod, slow_fn, 100_000));
        assert_eq!(u32::from_le_bytes(m.host.slow[0..4].try_into().unwrap()), 17);

        audit_lazy_fn("default/loop", default_mod.lookup_uncached(loop_fn).unwrap(), true);
        audit_lazy_fn("default/thumb", default_mod.lookup_uncached(thumb_fn | 1).unwrap(), false);
        audit_lazy_fn("default/vfp", default_mod.lookup_uncached(vfp_fn).unwrap(), false);
        audit_lazy_fn("default/fib", default_mod.lookup_uncached(fib_fn).unwrap(), false);
        audit_lazy_fn("default/slow", default_mod.lookup_uncached(slow_fn).unwrap(), false);

        // 2. Turbo fastmem options
        let turbo_mod = LoadedModule::empty_lazy(
            CompileOptions::turbo_fastmem(None),
            LazyConfig::default().with_reader(CodeReader::StaticSlice {
                base: BASE,
                bytes: code_arc,
            }),
        )
        .expect("empty_lazy turbo failed");
        let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
        arena.map_ram(HEAP, HEAP_SIZE).expect("map HEAP");
        arena.map_ram(STACK_BASE, STACK_SIZE).expect("map STACK");
        arena.write_slice(HEAP, &14u32.to_le_bytes()).unwrap();

        let mut mt = Machine::new(&FASTMEM_ONLY_HOST);
        mt.ctx.read_pages = arena.base_ptr() as *const *mut u8;
        mt.ctx.write_pages = arena.base_ptr() as *const *mut u8;
        mt.ctx.r[0] = 20;
        assert!(mt.run_pc(&turbo_mod, loop_fn, 100_000));
        assert_eq!(mt.ctx.r[0], 210);
        mt.ctx.r[0] = 6;
        assert!(mt.run_pc(&turbo_mod, thumb_fn | 1, 100_000));
        assert_eq!(mt.ctx.r[0], 30);
        mt.vfp[0] = 2.0f32.to_bits();
        mt.vfp[1] = 2.0f32.to_bits();
        mt.vfp[2] = 4.0f32.to_bits();
        assert!(mt.run_pc(&turbo_mod, vfp_fn, 100_000));
        assert_eq!(f32::from_bits(mt.vfp[6]), 4.0);
        mt.ctx.r[0] = 10;
        assert!(mt.run_pc(&turbo_mod, fib_fn, 100_000));
        assert_eq!(mt.ctx.r[0], 55);
        mt.ctx.r[0] = HEAP;
        assert!(mt.run_pc(&turbo_mod, slow_fn, 100_000));
        let mut out = [0u8; 4];
        arena.read_slice(HEAP, &mut out).unwrap();
        assert_eq!(u32::from_le_bytes(out), 17);

        audit_lazy_fn("turbo/loop", turbo_mod.lookup_uncached(loop_fn).unwrap(), true);
        audit_lazy_fn("turbo/thumb", turbo_mod.lookup_uncached(thumb_fn | 1).unwrap(), false);
        audit_lazy_fn("turbo/vfp", turbo_mod.lookup_uncached(vfp_fn).unwrap(), false);
        audit_lazy_fn("turbo/fib", turbo_mod.lookup_uncached(fib_fn).unwrap(), false);
        audit_lazy_fn("turbo/mem", turbo_mod.lookup_uncached(slow_fn).unwrap(), false);
    }
}

// ---------------------------------------------------------------------------
// Regression tests for Adversarial Red-Team findings
// ---------------------------------------------------------------------------

#[test]
fn c1_vfp_ptr_live_rrx_and_reg_shift_default_and_turbo() {
    const EQ: u32 = 0;
    const ROR: u32 = 3;

    let mut b = Builder::new(BASE);

    // 1. VADD.F32 s8, s9, s10; CMP r0, r1, RRX; BEQ local_label (dead flags at local_label)
    let fn_cmp_beq = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 9, 10)); // vadd.f32 s8, s9, s10
    b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, ROR, 0)); // cmp r0, r1, rrx
    let j_eq = b.arm(0); // beq local_label
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 2, 0)); // mov r0, #2
    b.arm(0xE12F_FF1E); // bx lr
    let local_label = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 1, 0)); // mov r0, #1 (flags dead)
    b.arm(0xE12F_FF1E); // bx lr
    b.patch_arm(j_eq, b_cond(EQ, j_eq, local_label));

    // 2. VADD.F32 s8, s9, s10; CMP r0, r1, RRX; BXEQ lr
    let fn_cmp_bxeq = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 9, 10)); // vadd.f32 s8, s9, s10
    b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, ROR, 0)); // cmp r0, r1, rrx
    b.arm((EQ << 28) | 0x012F_FF1E); // bxeq lr
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 2, 0)); // mov r0, #2
    b.arm(0xE12F_FF1E); // bx lr

    // Shared branch target for ADD pc variants.
    let target_fn = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x44, 0)); // mov r0, #0x44
    b.arm(0xE12F_FF1E); // bx lr

    // 3. VADD.F32 s8, s9, s10; ADD pc, r5, r6, RRX
    let fn_add_pc_rrx = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 9, 10)); // vadd.f32 s8, s9, s10
    b.arm(dp_reg_imm(AL, OP_ADD, false, 5, 15, 6, ROR, 0)); // add pc, r5, r6, rrx

    // 4. VADD.F32 s8, s9, s10; ADD pc, r5, r6, LSL r7
    let fn_add_pc_lsl = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 9, 10)); // vadd.f32 s8, s9, s10
    b.arm(dp_reg_reg(AL, OP_ADD, false, 5, 15, 6, LSL, 7)); // add pc, r5, r6, lsl r7

    let verify_all = |label: &str, module: &LoadedModule, m: &mut Machine| {
        let reset_vfp = |m: &mut Machine| {
            m.vfp[8] = 0;
            m.vfp[9] = 1.5f32.to_bits();
            m.vfp[10] = 2.25f32.to_bits();
        };

        // BEQ taken (c = 0, 0x20 RRX = 0x10 == r0)
        reset_vfp(m);
        m.ctx.c = 0;
        m.ctx.r[0] = 0x10;
        m.ctx.r[1] = 0x20;
        assert!(m.run_pc(module, fn_cmp_beq, 100_000), "{label}/beq_taken");
        assert_eq!(m.ctx.exit, EXIT_NONE, "{label}/beq_taken");
        assert_eq!(m.ctx.r[0], 1, "{label}/beq_taken");
        assert_eq!(f32::from_bits(m.vfp[8]), 3.75, "{label}/beq_taken");

        // BEQ taken with c = 1 (0x20 RRX = 0x8000_0010 == r0)
        reset_vfp(m);
        m.ctx.c = 1;
        m.ctx.r[0] = 0x8000_0010;
        m.ctx.r[1] = 0x20;
        assert!(m.run_pc(module, fn_cmp_beq, 100_000), "{label}/beq_c1");
        assert_eq!(m.ctx.exit, EXIT_NONE, "{label}/beq_c1");
        assert_eq!(m.ctx.r[0], 1, "{label}/beq_c1");
        assert_eq!(f32::from_bits(m.vfp[8]), 3.75, "{label}/beq_c1");

        // BEQ not taken
        reset_vfp(m);
        m.ctx.c = 0;
        m.ctx.r[0] = 0x11;
        m.ctx.r[1] = 0x20;
        assert!(m.run_pc(module, fn_cmp_beq, 100_000), "{label}/beq_fall");
        assert_eq!(m.ctx.exit, EXIT_NONE, "{label}/beq_fall");
        assert_eq!(m.ctx.r[0], 2, "{label}/beq_fall");
        assert_eq!(f32::from_bits(m.vfp[8]), 3.75, "{label}/beq_fall");

        // BXEQ taken
        reset_vfp(m);
        m.ctx.c = 0;
        m.ctx.r[0] = 0x10;
        m.ctx.r[1] = 0x20;
        assert!(m.run_pc(module, fn_cmp_bxeq, 100_000), "{label}/bxeq_taken");
        assert_eq!(m.ctx.exit, EXIT_NONE, "{label}/bxeq_taken");
        assert_eq!(m.ctx.r[0], 0x10, "{label}/bxeq_taken");
        assert_eq!(f32::from_bits(m.vfp[8]), 3.75, "{label}/bxeq_taken");

        // BXEQ not taken
        reset_vfp(m);
        m.ctx.c = 0;
        m.ctx.r[0] = 0x11;
        m.ctx.r[1] = 0x20;
        assert!(m.run_pc(module, fn_cmp_bxeq, 100_000), "{label}/bxeq_fall");
        assert_eq!(m.ctx.exit, EXIT_NONE, "{label}/bxeq_fall");
        assert_eq!(m.ctx.r[0], 2, "{label}/bxeq_fall");
        assert_eq!(f32::from_bits(m.vfp[8]), 3.75, "{label}/bxeq_fall");

        // ADD pc, r5, r6, RRX (8 RRX with c=0 -> 4)
        reset_vfp(m);
        m.ctx.c = 0;
        m.ctx.r[0] = 0;
        m.ctx.r[5] = target_fn - 4;
        m.ctx.r[6] = 8;
        assert!(m.run_pc(module, fn_add_pc_rrx, 100_000), "{label}/add_pc_rrx");
        assert_eq!(m.ctx.exit, EXIT_NONE, "{label}/add_pc_rrx");
        assert_eq!(m.ctx.r[0], 0x44, "{label}/add_pc_rrx");
        assert_eq!(f32::from_bits(m.vfp[8]), 3.75, "{label}/add_pc_rrx");

        // ADD pc, r5, r6, LSL r7 (2 << 3 -> 16)
        reset_vfp(m);
        m.ctx.r[0] = 0;
        m.ctx.r[5] = target_fn - 16;
        m.ctx.r[6] = 2;
        m.ctx.r[7] = 3;
        assert!(m.run_pc(module, fn_add_pc_lsl, 100_000), "{label}/add_pc_lsl");
        assert_eq!(m.ctx.exit, EXIT_NONE, "{label}/add_pc_lsl");
        assert_eq!(m.ctx.r[0], 0x44, "{label}/add_pc_lsl");
        assert_eq!(f32::from_bits(m.vfp[8]), 3.75, "{label}/add_pc_lsl");
    };

    let code_arc: Arc<[u8]> = Arc::from(b.bytes);
    let default_mod = LoadedModule::empty_lazy(
        CompileOptions::default(),
        LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: BASE,
            bytes: Arc::clone(&code_arc),
        }),
    )
    .expect("empty_lazy default failed");
    let mut m_def = Machine::new(&MINIMAL_HOST);
    verify_all("default", &default_mod, &mut m_def);

    #[cfg(target_pointer_width = "64")]
    {
        let turbo_mod = LoadedModule::empty_lazy(
            CompileOptions::turbo_fastmem(None),
            LazyConfig::default().with_reader(CodeReader::StaticSlice {
                base: BASE,
                bytes: code_arc,
            }),
        )
        .expect("empty_lazy turbo failed");
        let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
        arena.map_ram(HEAP, HEAP_SIZE).expect("map HEAP");
        arena.map_ram(STACK_BASE, STACK_SIZE).expect("map STACK");
        let mut m_turbo = Machine::new(&FASTMEM_ONLY_HOST);
        m_turbo.ctx.read_pages = arena.base_ptr() as *const *mut u8;
        m_turbo.ctx.write_pages = arena.base_ptr() as *const *mut u8;
        verify_all("turbo", &turbo_mod, &mut m_turbo);
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn bug2_turbo_vfp_ldr_pc_and_ldm_pc() {
    let mut b = Builder::new(BASE);

    // VADD.F32 s4, s0, s1; LDR pc, [sp], #4
    let fn_ldr_pc = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 4, 0, 1));
    b.arm(0xE49D_F004); // ldr pc, [sp], #4

    // VADD.F32 s4, s0, s1; LDM sp!, {r4, pc}
    let fn_ldm_pc = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 4, 0, 1));
    b.arm(0xE8BD_8010); // ldm sp!, {r4, pc}

    let code_arc: Arc<[u8]> = Arc::from(b.bytes);
    let turbo_mod = LoadedModule::empty_lazy(
        CompileOptions::turbo_fastmem(None),
        LazyConfig::default().with_reader(CodeReader::StaticSlice {
            base: BASE,
            bytes: code_arc,
        }),
    )
    .expect("empty_lazy turbo failed");

    let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
    arena.map_ram(STACK_BASE, STACK_SIZE).expect("map STACK");

    let mut m = Machine::new(&FASTMEM_ONLY_HOST);
    m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
    m.ctx.write_pages = arena.base_ptr() as *const *mut u8;

    let sp = STACK_TOP - 0x40;
    arena.write_slice(sp, &RETURN.to_le_bytes()).unwrap();
    m.vfp[0] = 3.25f32.to_bits();
    m.vfp[1] = 6.25f32.to_bits();
    m.vfp[4] = 0;
    assert!(m.run_pc(&turbo_mod, fn_ldr_pc, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[13], sp + 4);
    assert_eq!(f32::from_bits(m.vfp[4]), 9.5);

    arena.write_slice(sp, &0x1234_5678u32.to_le_bytes()).unwrap();
    arena.write_slice(sp + 4, &RETURN.to_le_bytes()).unwrap();
    m.ctx.r[4] = 0;
    m.vfp[0] = 3.25f32.to_bits();
    m.vfp[1] = 6.25f32.to_bits();
    m.vfp[4] = 0;
    assert!(m.run_pc(&turbo_mod, fn_ldm_pc, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[4], 0x1234_5678);
    assert_eq!(m.ctx.r[13], sp + 8);
    assert_eq!(f32::from_bits(m.vfp[4]), 9.5);
}

#[test]
fn h2_code_ranges_blocks_branch_and_fallthrough_escape() {
    let mut allowed_buf = vec![0u8; 0x2000];
    let allowed_branch = ALLOWED_BASE;
    let w0 = dp_imm(AL, OP_MOV, false, 0, 0, 0x12, 0);
    let w1 = b_cond(AL, ALLOWED_BASE + 4, FORBIDDEN_BASE);
    allowed_buf[0..4].copy_from_slice(&w0.to_le_bytes());
    allowed_buf[4..8].copy_from_slice(&w1.to_le_bytes());

    // Place a fallthrough instruction at the very last word of the allowed range.
    let allowed_fallthrough = ALLOWED_BASE + 0x0FFC;
    let after_allowed = ALLOWED_BASE + 0x1000;
    let wf0 = dp_imm(AL, OP_MOV, false, 0, 0, 0x11, 0);
    let wf1 = dp_imm(AL, OP_MOV, false, 0, 0, 0x77, 0);
    let wf2 = 0xE12F_FF1Eu32;
    allowed_buf[0x0FFC..0x1000].copy_from_slice(&wf0.to_le_bytes());
    allowed_buf[0x1000..0x1004].copy_from_slice(&wf1.to_le_bytes());
    allowed_buf[0x1004..0x1008].copy_from_slice(&wf2.to_le_bytes());

    let mut forbidden = Builder::new(FORBIDDEN_BASE);
    forbidden.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x99, 0));
    forbidden.arm(0xE12F_FF1E);

    let loaded = LoadedModule::empty_lazy(
        CompileOptions::default(),
        LazyConfig::default().with_code_ranges(vec![(ALLOWED_BASE, after_allowed)]),
    )
    .expect("empty_lazy failed");

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(ALLOWED_BASE, &allowed_buf);
    m.host.map_code(FORBIDDEN_BASE, &forbidden.bytes);

    m.ctx.r[0] = 0;
    assert!(m.run_pc(&loaded, allowed_branch, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], FORBIDDEN_BASE);
    assert_ne!(m.ctx.r[0], 0x99);
    assert_eq!(m.ctx.r[0], 0x12);
    assert!(!loaded.lazy_discovered_entries().contains(&FORBIDDEN_BASE));
    assert!(loaded.lookup_with_ctx(FORBIDDEN_BASE, &m.ctx).is_none());

    m.ctx.r[0] = 0;
    assert!(m.run_pc(&loaded, allowed_fallthrough, 100_000));
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], after_allowed);
    assert_ne!(m.ctx.r[0], 0x77);
    assert_eq!(m.ctx.r[0], 0x11);
    assert!(!loaded.lazy_discovered_entries().contains(&after_allowed));
    assert!(loaded.lookup_with_ctx(after_allowed, &m.ctx).is_none());
}

#[test]
fn h3_max_span_bytes_validation_and_gap_read_count() {
    let stub = vec![0x1E, 0xFF, 0x2F, 0xE1];
    let (_, loaded_zero) =
        compile_loaded_with_opts(stub.clone(), &[(BASE, SeedSource::Entry)], &[], CompileOptions::default());
    assert!(loaded_zero
        .with_lazy_config(LazyConfig::default().with_max_span_bytes(0))
        .is_err());

    let (_, loaded_over) =
        compile_loaded_with_opts(stub, &[(BASE, SeedSource::Entry)], &[], CompileOptions::default());
    assert!(loaded_over
        .with_lazy_config(LazyConfig::default().with_max_span_bytes(16 * 1024 * 1024 + 1))
        .is_err());

    // 2-instruction function spanning a 64 KiB unmapped gap:
    //   BASE:           b (BASE + 0x1_0000)
    //   BASE + 0x10000: bx lr
    let far_addr = BASE + 0x1_0000;
    let insn0 = b_cond(AL, BASE, far_addr).to_le_bytes();
    let insn1 = 0xE12F_FF1Eu32.to_le_bytes();

    let read_calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&read_calls);
    let loaded = LoadedModule::empty_lazy(
        CompileOptions::default(),
        LazyConfig::default().with_reader(CodeReader::Custom(Box::new(move |addr, out| {
            counter.fetch_add(1, Ordering::Relaxed);
            let chunk = if (BASE..BASE + 4).contains(&addr) {
                let off = (addr - BASE) as usize;
                &insn0[off..]
            } else if (far_addr..far_addr + 4).contains(&addr) {
                let off = (addr - far_addr) as usize;
                &insn1[off..]
            } else {
                return 0;
            };
            let n = chunk.len().min(out.len());
            out[..n].copy_from_slice(&chunk[..n]);
            n
        }))),
    )
    .expect("empty_lazy failed");

    let mut m = Machine::new(&MINIMAL_HOST);
    m.ctx.r[0] = 0x1234;
    assert!(m.run_pc(&loaded, BASE, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x1234);

    let calls = read_calls.load(Ordering::Relaxed);
    assert!(
        calls < 1_000,
        "expected far fewer than 1,000 CodeReader::Custom calls across 64 KiB unmapped gap, got {calls}"
    );
}

#[test]
fn h4_fold_literals_unmapped_gap_does_not_fold_to_zero() {
    const GAP_LITERAL_ADDR: u32 = BASE + 0x1000;
    const GAP_SENTINEL: u32 = 0xDEAD_BEEF;

    unsafe extern "C" fn cb_read32_gap_sentinel(ctx: *mut Arm32Context, addr: u32) -> u32 {
        let h = unsafe { host_of(ctx) };
        h.slow_reads += 1;
        if addr == GAP_LITERAL_ADDR {
            return GAP_SENTINEL;
        }
        u32::from_le_bytes([
            h.read_byte(addr),
            h.read_byte(addr.wrapping_add(1)),
            h.read_byte(addr.wrapping_add(2)),
            h.read_byte(addr.wrapping_add(3)),
        ])
    }

    static GAP_HOST: Arm32Host = Arm32Host::minimal(
        cb_read8,
        cb_read16,
        cb_read32_gap_sentinel,
        cb_write8,
        cb_write16,
        cb_write32,
    );

    // Block 1 at BASE:
    //   BASE + 0x00: ldr r0, [pc, #0xFF8]  -> reads BASE + 0x1000 (inside unmapped gap)
    //   BASE + 0x04: b (BASE + 0x2000)
    // Unmapped gap: [BASE + 0x0008, BASE + 0x2000)
    // Block 2 at BASE + 0x2000:
    //   BASE + 0x2000: bx lr
    let block2_addr = BASE + 0x2000;
    let mut block1 = [0u8; 8];
    block1[0..4].copy_from_slice(&0xE59F_0FF8u32.to_le_bytes());
    block1[4..8].copy_from_slice(&b_cond(AL, BASE + 4, block2_addr).to_le_bytes());
    let block2 = 0xE12F_FF1Eu32.to_le_bytes();

    let loaded = LoadedModule::empty_lazy(
        CompileOptions::default(),
        LazyConfig::default()
            .with_fold_literals(true)
            .with_reader(CodeReader::Custom(Box::new(move |addr, out| {
                let chunk = if (BASE..BASE + 8).contains(&addr) {
                    &block1[(addr - BASE) as usize..]
                } else if (block2_addr..block2_addr + 4).contains(&addr) {
                    &block2[(addr - block2_addr) as usize..]
                } else {
                    return 0;
                };
                let n = chunk.len().min(out.len());
                out[..n].copy_from_slice(&chunk[..n]);
                n
            }))),
    )
    .expect("empty_lazy failed");

    // Leave BASE + 0x1000 unmapped in m.host.read_pages so the load hits slow-path read32.
    let mut m = Machine::new(&GAP_HOST);
    m.ctx.r[0] = 0;
    assert!(m.run_pc(&loaded, BASE, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert!(
        m.host.slow_reads >= 1,
        "expected slow-path read32 for unmapped gap literal with fold_literals=true"
    );
    assert_eq!(m.ctx.r[0], GAP_SENTINEL);
}

#[test]
fn m1_oversized_lazy_function_preserves_existing_slab() {
    let mut b_small = Builder::new(BASE);
    let small_fn = b_small.addr();
    b_small.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x42, 0));
    b_small.arm(0xE12F_FF1E);

    // 1500 LDR/ADD pairs + BX lr = 3001 guest instructions (< 4096 limit) emitting far > 16 KiB.
    let mut b_giant = Builder::new(CODE2_BASE);
    let giant_fn = b_giant.addr();
    for _ in 0..1500 {
        b_giant.arm(0xE591_2000); // ldr r2, [r1]
        b_giant.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 2, LSL, 0)); // add r0, r0, r2
    }
    b_giant.arm(0xE12F_FF1E);

    let loaded = LoadedModule::empty_lazy(
        CompileOptions::default(),
        LazyConfig::default()
            .with_slab_bytes(16 * 1024)
            .with_max_slabs(1),
    )
    .expect("empty_lazy failed");

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b_small.bytes);
    m.host.map_code(CODE2_BASE, &b_giant.bytes);

    m.ctx.r[0] = 0;
    assert!(m.run_pc(&loaded, small_fn, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x42);
    let stats_before = loaded.lazy_stats();
    assert_eq!(stats_before.compiled_functions, 1);
    assert_eq!(stats_before.slab_count, 1);

    // Oversized compile must reject cleanly without wiping the existing slab or small_fn.
    m.ctx.r[0] = 0;
    m.ctx.r[1] = HEAP;
    assert!(!m.run_pc(&loaded, giant_fn, 100_000));
    let stats_after = loaded.lazy_stats();
    assert!(stats_after.rejected_misses > stats_before.rejected_misses);
    assert_eq!(stats_after.compiled_functions, 1);
    assert_eq!(stats_after.retired_slabs, stats_before.retired_slabs);
    assert_eq!(stats_after.slab_count, 1);

    // small_fn must still be resident (no recompilation needed).
    assert!(loaded.lookup_uncached(small_fn).is_some());
    m.ctx.r[0] = 0;
    assert!(m.run_pc(&loaded, small_fn, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x42);
    assert_eq!(loaded.lazy_stats().compiled_functions, 1);
}

#[test]
fn no_stale_rejects_aot_invalidation_and_allows_disjoint_lazy_overlay() {
    let mut b_aot = Builder::new(BASE);
    let aot_fn = b_aot.addr();
    b_aot.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x33, 0));
    b_aot.arm(0xE12F_FF1E);

    let mut ov1 = Builder::new(OVERLAY_BASE);
    emit_mov_imm16(&mut ov1, 0, 0x1111);
    ov1.arm(0xE12F_FF1E);

    let mut ov2 = Builder::new(OVERLAY_BASE);
    emit_mov_imm16(&mut ov2, 0, 0x2222);
    ov2.arm(0xE12F_FF1E);

    let opts = CompileOptions {
        emit_stale_checks: false,
        ..CompileOptions::default()
    };
    let (_, mut loaded) = compile_loaded_with_opts(
        b_aot.bytes.clone(),
        &[(aot_fn, SeedSource::Entry)],
        &[],
        opts,
    );
    assert_ne!(loaded.flags() & quench::CACHE_FLAG_NO_STALE, 0);

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.map_code(BASE, &b_aot.bytes);
    m.host.map_code(OVERLAY_BASE, &ov1.bytes);

    // Disjoint lazy overlay runs and hot-swaps cleanly on a NO_STALE module.
    assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
    assert_eq!(m.ctx.r[0], 0x1111);
    m.host.write_code_bytes(OVERLAY_BASE, &ov2.bytes);
    assert_eq!(
        loaded.try_invalidate_code_range(OVERLAY_BASE, OVERLAY_BASE + 0x100),
        Ok(1)
    );
    assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
    assert_eq!(m.ctx.r[0], 0x2222);

    // Overlapping AOT invalidation fails loudly without mutating staleness or breaking AOT.
    assert!(loaded.try_invalidate_code_range(aot_fn, aot_fn + 8).is_err());
    assert!(loaded.lookup(aot_fn).is_some());
    assert!(m.run_pc(&loaded, aot_fn, 100_000));
    assert_eq!(m.ctx.r[0], 0x33);

    // Unmodified check() succeeds; modified check() returns Err without mutating staleness.
    let unmodified = b_aot.bytes.clone();
    assert_eq!(
        loaded.try_check(|addr, out| {
            let s = (addr - BASE) as usize;
            out.copy_from_slice(&unmodified[s..s + out.len()]);
        }),
        Ok(0)
    );
    let mut modified = b_aot.bytes.clone();
    modified[0] ^= 0xFF;
    assert!(loaded
        .try_check(|addr, out| {
            let s = (addr - BASE) as usize;
            out.copy_from_slice(&modified[s..s + out.len()]);
        })
        .is_err());
    assert!(loaded.lookup(aot_fn).is_some());
}

#[test]
#[should_panic(expected = "CACHE_FLAG_NO_STALE")]
fn no_stale_invalidate_code_range_panics_on_aot_overlap() {
    let mut b_aot = Builder::new(BASE);
    let aot_fn = b_aot.addr();
    b_aot.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x33, 0));
    b_aot.arm(0xE12F_FF1E);

    let opts = CompileOptions {
        emit_stale_checks: false,
        ..CompileOptions::default()
    };
    let (_, mut loaded) = compile_loaded_with_opts(
        b_aot.bytes,
        &[(aot_fn, SeedSource::Entry)],
        &[],
        opts,
    );
    let _ = loaded.invalidate_code_range(aot_fn, aot_fn + 4);
}

#[test]
#[should_panic(expected = "CACHE_FLAG_NO_STALE")]
fn no_stale_check_panics_on_modified_aot() {
    let mut b_aot = Builder::new(BASE);
    let aot_fn = b_aot.addr();
    b_aot.arm(dp_imm(AL, OP_MOV, false, 0, 0, 0x33, 0));
    b_aot.arm(0xE12F_FF1E);

    let opts = CompileOptions {
        emit_stale_checks: false,
        ..CompileOptions::default()
    };
    let (_, mut loaded) = compile_loaded_with_opts(
        b_aot.bytes.clone(),
        &[(aot_fn, SeedSource::Entry)],
        &[],
        opts,
    );
    let mut modified = b_aot.bytes;
    modified[0] ^= 0xFF;
    let _ = loaded.check(|addr, out| {
        let s = (addr - BASE) as usize;
        out.copy_from_slice(&modified[s..s + out.len()]);
    });
}

#[cfg(target_pointer_width = "64")]
#[test]
fn arm32_lazy_fault_fastmem_mmio_and_slab_reclaim() {
    use quench::fault_stats;

    let mut ov1 = Builder::new(OVERLAY_BASE);
    // ldr r0, [r1]; str r0, [r1, #4]; add r0, r0, #1; bx lr
    ov1.arm(0xE591_0000);
    ov1.arm(0xE581_0004);
    ov1.arm(dp_imm(AL, OP_ADD, false, 0, 0, 1, 0));
    ov1.arm(0xE12F_FF1E);

    let mut ov2 = Builder::new(OVERLAY_BASE);
    // ldr r0, [r1]; add r0, r0, #10; bx lr
    ov2.arm(0xE591_0000);
    ov2.arm(dp_imm(AL, OP_ADD, false, 0, 0, 10, 0));
    ov2.arm(0xE12F_FF1E);

    let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
    arena.map_ram(OVERLAY_BASE, PAGE_SIZE).expect("map overlay page");
    arena.write_slice(OVERLAY_BASE, &ov1.bytes).unwrap();
    let arena_shared = Arc::new(Mutex::new(arena));
    let reader_arena = Arc::clone(&arena_shared);
    let cfg = LazyConfig::default()
        .with_max_slabs(1)
        .with_reader(CodeReader::Custom(Box::new(move |addr, out| {
            reader_arena.lock().unwrap().read_mapped_prefix(addr, out)
        })));
    let mut loaded =
        LoadedModule::empty_lazy(CompileOptions::fault_fastmem(), cfg).expect("empty_lazy");

    let mut m = Machine::new(&MINIMAL_HOST);
    m.host.slow[0..4].copy_from_slice(&0x100u32.to_le_bytes());
    {
        let a = arena_shared.lock().unwrap();
        m.ctx.read_pages = a.base_ptr() as *const *mut u8;
        m.ctx.write_pages = a.base_ptr() as *const *mut u8;
    }
    let before = fault_stats();
    for _ in 0..16 {
        m.ctx.r[1] = SLOW_BASE;
        assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[0], 0x101);
        assert_eq!(&m.host.slow[4..8], &0x100u32.to_le_bytes());
    }
    let mid = fault_stats();
    assert!(
        mid.backpatched_sites > before.backpatched_sites,
        "expected lazy FaultFastmem slab sites to backpatch: {before:?} -> {mid:?}"
    );
    for _ in 0..500 {
        m.ctx.r[1] = SLOW_BASE;
        assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
        assert_eq!(m.ctx.r[0], 0x101);
    }
    let after = fault_stats();
    assert_eq!(
        after.handled_faults - mid.handled_faults,
        0,
        "expected 0 additional signals after lazy slab backpatch, got {}",
        after.handled_faults - mid.handled_faults
    );

    // Overwrite overlay in fastmem, invalidate (reclaims slab), and re-run lazily.
    arena_shared
        .lock()
        .unwrap()
        .write_slice(OVERLAY_BASE, &ov2.bytes)
        .unwrap();
    assert_eq!(
        loaded.invalidate_code_range(OVERLAY_BASE, OVERLAY_BASE + 0x100),
        1
    );
    assert_eq!(loaded.lazy_stats().retired_slabs, 1);
    m.ctx.r[1] = SLOW_BASE;
    assert!(m.run_pc(&loaded, OVERLAY_BASE, 100_000));
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 0x10A);
}
