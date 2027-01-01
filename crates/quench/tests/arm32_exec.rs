//! Native execution tests compiling real ARMv6K + Thumb-1 + VFPv2 machine code
//! in-process via `quench`, mapping it W->RX, and running it on the host CPU.

#![cfg(all(not(target_os = "horizon"), any(target_arch = "x86_64", target_arch = "aarch64")))]

use std::ffi::c_void;
use std::io::Cursor;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, Ordering};

use quench::binary::{Program, SeedSource, Segment};
use quench::{
    call_original, compile_program, Arm32Code, Arm32Context, Arm32Host, CompileOptions,
    CompiledImage, ExecContext, LoadedModule, MemoryMode, PluginState, CACHE_FLAG_FASTMEM,
    CACHE_FLAG_FASTMEM_MASKED, CACHE_FLAG_NO_BUDGET, CACHE_FLAG_NO_STALE, CACHE_FLAG_NO_VERIFY_RET,
    EXIT_BUDGET, EXIT_NONE, EXIT_SVC, EXIT_UNWIND,
};
#[cfg(target_pointer_width = "64")]
use quench::FastmemArena;

const PAGE_SIZE: usize = 0x1000;
const BASE: u32 = 0x0010_0000;
const RETURN: u32 = 0xFFFF_FFF0;
const HEAP: u32 = 0x0800_0000;
const HEAP_SIZE: usize = 0x4000;
const SLOW_BASE: u32 = 0x0600_0000;
const SLOW_SIZE: usize = 0x2000;
const STACK_BASE: u32 = 0x0FFF_C000;
const STACK_SIZE: usize = 0x4000;
const STACK_TOP: u32 = STACK_BASE + STACK_SIZE as u32;

const AL: u32 = 14;
const EQ: u32 = 0;
const NE: u32 = 1;
const LE: u32 = 13;
const LSL: u32 = 0;
const ROR: u32 = 3;
const OP_AND: u32 = 0;
const OP_EOR: u32 = 1;
const OP_SUB: u32 = 2;
const OP_ADD: u32 = 4;
const OP_ADC: u32 = 5;
const OP_SBC: u32 = 6;
const OP_TST: u32 = 8;
const OP_CMP: u32 = 10;
const OP_ORR: u32 = 12;
const OP_MOV: u32 = 13;

const fn dp_imm(cond: u32, op: u32, s: bool, rn: u32, rd: u32, imm8: u32, rot4: u32) -> u32 {
    (cond << 28) | (1 << 25) | (op << 21) | ((s as u32) << 20) | (rn << 16) | (rd << 12) | (rot4 << 8) | (imm8 & 0xFF)
}

#[allow(clippy::too_many_arguments)]
const fn dp_reg_imm(cond: u32, op: u32, s: bool, rn: u32, rd: u32, rm: u32, st: u32, imm5: u32) -> u32 {
    (cond << 28) | (op << 21) | ((s as u32) << 20) | (rn << 16) | (rd << 12) | ((imm5 & 31) << 7) | ((st & 3) << 5) | rm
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

const fn vfp_dp(cond: u32, double: bool, opc1: u32, neg: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
    let (vn, nb) = if double { (rn & 0xF, (rn >> 4) & 1) } else { ((rn >> 1) & 0xF, rn & 1) };
    let (vm, mb) = if double { (rm & 0xF, (rm >> 4) & 1) } else { ((rm >> 1) & 0xF, rm & 1) };
    (cond << 28) | 0x0E00_0A00 | ((double as u32) << 8) | ((opc1 & 0xB) << 20) | (db << 22) | (vn << 16) | (vd << 12) | (nb << 7) | ((neg as u32) << 6) | (mb << 5) | vm
}

const fn vfp_sqrt_s(rd: u32, rm: u32) -> u32 {
    let (vd, db) = ((rd >> 1) & 0xF, rd & 1);
    let (vm, mb) = ((rm >> 1) & 0xF, rm & 1);
    0xEEB1_0AC0 | (db << 22) | (vd << 12) | (mb << 5) | vm
}

const fn vfp_cmp_s(rd: u32, rm: u32) -> u32 {
    let (vd, db) = ((rd >> 1) & 0xF, rd & 1);
    let (vm, mb) = ((rm >> 1) & 0xF, rm & 1);
    0xEEB4_0A40 | (db << 22) | (vd << 12) | (mb << 5) | vm
}

const fn vfp_cvt_s32_f32(rd: u32, rm: u32, rz: bool) -> u32 {
    let (vd, db) = ((rd >> 1) & 0xF, rd & 1);
    let (vm, mb) = ((rm >> 1) & 0xF, rm & 1);
    0xEEBD_0A40 | (db << 22) | (vd << 12) | ((rz as u32) << 7) | (mb << 5) | vm
}

const fn vfp_cvt_f32_s32(rd: u32, rm: u32) -> u32 {
    let (vd, db) = ((rd >> 1) & 0xF, rd & 1);
    let (vm, mb) = ((rm >> 1) & 0xF, rm & 1);
    0xEEB8_0AC0 | (db << 22) | (vd << 12) | (mb << 5) | vm
}

struct Builder {
    base: u32,
    bytes: Vec<u8>,
}

impl Builder {
    fn new(base: u32) -> Self { Self { base, bytes: Vec::new() } }
    fn addr(&self) -> u32 { self.base + self.bytes.len() as u32 }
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
}

struct HostState {
    heap: Vec<u8>,
    slow: Vec<u8>,
    stack: Vec<u8>,
    read_pages: Vec<*mut u8>,
    write_pages: Vec<*mut u8>,
    slow_reads: u64,
    slow_writes: u64,
    interpreted: Vec<(u32, u32)>,
}

impl HostState {
    fn new() -> Box<Self> {
        let mut s = Box::new(Self {
            heap: vec![0u8; HEAP_SIZE],
            slow: vec![0u8; SLOW_SIZE],
            stack: vec![0u8; STACK_SIZE],
            read_pages: vec![null_mut(); 1 << 20],
            write_pages: vec![null_mut(); 1 << 20],
            slow_reads: 0,
            slow_writes: 0,
            interpreted: Vec::new(),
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

    fn read_byte(&mut self, addr: u32) -> u8 {
        if let Some(off) = addr.checked_sub(HEAP).filter(|&o| (o as usize) < self.heap.len()) {
            return self.heap[off as usize];
        }
        if let Some(off) = addr.checked_sub(STACK_BASE).filter(|&o| (o as usize) < self.stack.len()) {
            return self.stack[off as usize];
        }
        if let Some(off) = addr.checked_sub(SLOW_BASE).filter(|&o| (o as usize) < self.slow.len()) {
            return self.slow[off as usize];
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

struct Machine {
    host: Box<HostState>,
    vfp: Box<[u32; 32]>,
    fpscr: Box<u32>,
    ctx: Arm32Context,
}

impl Machine {
    fn new() -> Self {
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
            budget: 100_000,
            exit: EXIT_NONE,
            svc: 0,
            depth: 0,
            exclusive_address: 0,
            tls: 0,
            read_pages: host.read_pages.as_ptr(),
            write_pages: host.write_pages.as_ptr(),
            vfp: vfp.as_mut_ptr(),
            fpscr: fpscr.as_mut(),
            host: &HOST,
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
        self.ctx.depth = 0;
        let rx = module.lookup(entry_key).expect("entry point missing from module");
        unsafe { module.enter(&mut self.ctx, rx) };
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
    let bytes_for_load = CompiledImage {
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
    let loaded = bytes_for_load.into_loaded_exec().expect("into_loaded_exec failed");
    (image, loaded)
}

fn compile_loaded(
    bytes: Vec<u8>,
    seeds: &[(u32, SeedSource)],
    overrides: &[u32],
) -> (CompiledImage, LoadedModule) {
    let opts = CompileOptions {
        fold_text_literals: true,
        emit_vfp_vectors: true,
        ..CompileOptions::default()
    };
    compile_loaded_with_opts(bytes, seeds, overrides, opts)
}

#[test]
fn arm32_alu_shifts_flags_cond_loop() {
    let mut b = Builder::new(BASE);
    let loop_fn = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 1, 0, 0)); // mov r1, #0
    b.arm(dp_imm(AL, OP_MOV, false, 0, 2, 3, 0)); // mov r2, #3
    let top = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 1, 1, 0, LSL, 1)); // add r1, r1, r0, lsl #1
    b.arm(dp_reg_imm(AL, OP_ADD, false, 1, 1, 2, ROR, 1)); // add r1, r1, r2, ror #1
    b.arm(dp_imm(AL, OP_TST, true, 0, 0, 1, 0)); // tst r0, #1
    b.arm(dp_imm(EQ, OP_ADD, false, 1, 1, 5, 0)); // addeq r1, r1, #5
    b.arm(dp_imm(NE, OP_ADD, false, 1, 1, 7, 0)); // addne r1, r1, #7
    b.arm(dp_imm(AL, OP_SUB, true, 0, 0, 1, 0)); // subs r0, r0, #1
    let j = b.arm(0);
    b.patch_arm(j, b_cond(NE, j, top));
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 0, 1, LSL, 0)); // mov r0, r1
    b.arm(0xE12F_FF1E); // bx lr

    let add64_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, true, 0, 0, 2, LSL, 0)); // adds r0, r0, r2
    b.arm(dp_reg_imm(AL, OP_ADC, false, 1, 1, 3, LSL, 0)); // adc r1, r1, r3
    b.arm(dp_reg_imm(AL, OP_SUB, true, 4, 4, 5, LSL, 0)); // subs r4, r4, r5
    b.arm(dp_reg_imm(AL, OP_SBC, false, 6, 6, 7, LSL, 0)); // sbc r6, r6, r7
    b.arm(0xE12F_FF1E); // bx lr

    let (_, loaded) = compile_loaded(
        b.bytes,
        &[(loop_fn, SeedSource::Entry), (add64_fn, SeedSource::Entry)],
        &[],
    );
    let mut m = Machine::new();
    m.ctx.r[0] = 6;
    m.run(&loaded, loop_fn, 100_000);
    let mut expected = 0u32;
    for i in (1..=6u32).rev() {
        expected = expected.wrapping_add(i << 1);
        expected = expected.wrapping_add(3u32.rotate_right(1));
        expected = expected.wrapping_add(if i & 1 == 0 { 5 } else { 7 });
    }
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], expected);
    assert_eq!(m.ctx.z, 1);
    assert_eq!(m.ctx.c, 1);

    m.ctx.r[0] = 0xFFFF_FFFF;
    m.ctx.r[1] = 0x0000_0000;
    m.ctx.r[2] = 0x0000_0002;
    m.ctx.r[3] = 0x0000_0001;
    m.ctx.r[4] = 0x0000_0000;
    m.ctx.r[5] = 0x0000_0001;
    m.ctx.r[6] = 0x0000_0005;
    m.ctx.r[7] = 0x0000_0002;
    m.run(&loaded, add64_fn, 100_000);
    assert_eq!(m.ctx.r[0], 1);
    assert_eq!(m.ctx.r[1], 2);
    assert_eq!(m.ctx.r[4], 0xFFFF_FFFF);
    assert_eq!(m.ctx.r[6], 2); // 5 - 2 - borrow(1) = 2
}

#[test]
fn arm32_mul_clz_rev_sat_media_ge() {
    let mut b = Builder::new(BASE);
    let math_fn = b.addr();
    b.arm(0xE003_0190); // mul r3, r0, r1
    b.arm(0xE024_2190); // mla r4, r0, r1, r2
    b.arm(0xE086_5190); // umull r5, r6, r0, r1
    b.arm(0xE0C8_7190); // smull r7, r8, r0, r1
    b.arm(0xE16F_9F12); // clz r9, r2
    b.arm(0xE6BF_AF32); // rev r10, r2
    b.arm(0xE6FF_BF32); // rbit r11, r2
    b.arm(0xE101_C050); // qadd r12, r0, r1
    b.arm(0xE6E7_0012); // usat r0, #7, r2
    b.arm(0xE12F_FF1E); // bx lr

    let media_fn = b.addr();
    b.arm(0xE650_2F91); // uadd8 r2, r0, r1
    b.arm(0xE680_3FB1); // sel r3, r0, r1
    b.arm(0xE12F_FF1E); // bx lr

    let (_, loaded) = compile_loaded(
        b.bytes,
        &[(math_fn, SeedSource::Entry), (media_fn, SeedSource::Entry)],
        &[],
    );
    let mut m = Machine::new();
    let r0 = 0x7000_0003u32;
    let r1 = 0x7000_0005u32;
    let r2 = 0x0001_0203u32;
    m.ctx.r[0] = r0;
    m.ctx.r[1] = r1;
    m.ctx.r[2] = r2;
    m.run(&loaded, math_fn, 100_000);
    let uprod = (r0 as u64) * (r1 as u64);
    let sprod = (r0 as i32 as i64) * (r1 as i32 as i64);
    assert_eq!(m.ctx.r[3], r0.wrapping_mul(r1));
    assert_eq!(m.ctx.r[4], r0.wrapping_mul(r1).wrapping_add(r2));
    assert_eq!(m.ctx.r[5], uprod as u32);
    assert_eq!(m.ctx.r[6], (uprod >> 32) as u32);
    assert_eq!(m.ctx.r[7], sprod as u32);
    assert_eq!(m.ctx.r[8], (sprod as u64 >> 32) as u32);
    assert_eq!(m.ctx.r[9], r2.leading_zeros());
    assert_eq!(m.ctx.r[10], r2.swap_bytes());
    assert_eq!(m.ctx.r[11], r2.reverse_bits());
    assert_eq!(m.ctx.r[12], i32::MAX as u32);
    assert_eq!(m.ctx.r[0], 127);
    assert_eq!(m.ctx.q, 1);

    m.ctx.r[0] = 0xFF01_FE02;
    m.ctx.r[1] = 0x0203_0504;
    m.ctx.ge = 0;
    m.run(&loaded, media_fn, 100_000);
    assert_eq!(m.ctx.r[2], 0x0104_0306);
    assert_eq!(m.ctx.ge, 0b1010);
    assert_eq!(m.ctx.r[3], 0xFF03_FE04);
}

#[test]
fn thumb1_interworking_blx() {
    let mut b = Builder::new(BASE);
    let caller = b.addr();
    b.arm(0xE92D_4010); // push {r4, lr}
    b.arm(0xE1A0_4000); // mov r4, r0
    let j_blx = b.arm(0);
    b.arm(0xE080_0004); // add r0, r0, r4
    b.arm(0xE8BD_8010); // pop {r4, pc}

    let thumb_fn = b.addr();
    b.thumb(0xB510); // push {r4, lr}
    b.thumb(0x240A); // movs r4, #10
    b.thumb(0x1900); // adds r0, r0, r4
    b.thumb(0x0040); // lsls r0, r0, #1
    let t_blx_off = b.addr();
    b.thumb(0);
    b.thumb(0);
    b.thumb(0x3803); // subs r0, #3
    b.thumb(0xBD10); // pop {r4, pc}
    b.align4();

    let arm_leaf = b.addr();
    b.arm(0xE280_0005); // add r0, r0, #5
    b.arm(0xE12F_FF1E); // bx lr

    b.patch_arm(j_blx, blx_thumb(j_blx, thumb_fn));
    let pc_al = (t_blx_off.wrapping_add(4)) & !3;
    let diff = arm_leaf.wrapping_sub(pc_al) as i32;
    let hw0 = 0xF000 | (((diff >> 12) as u16) & 0x7FF);
    let hw1 = 0xE800 | (((diff >> 1) as u16) & 0x7FE);
    let off = (t_blx_off - BASE) as usize;
    b.bytes[off..off + 2].copy_from_slice(&hw0.to_le_bytes());
    b.bytes[off + 2..off + 4].copy_from_slice(&hw1.to_le_bytes());

    let (_, loaded) = compile_loaded(
        b.bytes,
        &[(caller, SeedSource::Entry), (thumb_fn | 1, SeedSource::Call)],
        &[],
    );
    let mut m = Machine::new();
    m.ctx.r[0] = 7;
    m.run(&loaded, caller, 100_000);
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(m.ctx.thumb, 0);
    assert_eq!(m.ctx.r[0], 43); // ((7 + 10) * 2 + 5) - 3 + 7
}

#[test]
fn vfpv2_scalar_and_short_vector() {
    let mut b = Builder::new(BASE);
    let scalar_fn = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 4, 0, 1)); // vadd.f32 s4, s0, s1
    b.arm(vfp_dp(AL, false, 0b0011, true, 5, 0, 1)); // vsub.f32 s5, s0, s1
    b.arm(vfp_dp(AL, false, 0b0010, false, 6, 0, 1)); // vmul.f32 s6, s0, s1
    b.arm(vfp_dp(AL, false, 0b1000, false, 7, 0, 1)); // vdiv.f32 s7, s0, s1
    b.arm(vfp_dp(AL, false, 0b0000, false, 2, 0, 1)); // vmla.f32 s2, s0, s1
    b.arm(vfp_sqrt_s(17, 16)); // vsqrt.f32 s17, s16
    b.arm(vfp_cmp_s(4, 5)); // vcmp.f32 s4, s5
    b.arm(0xEEF1_FA10); // fmstat
    b.arm(vfp_cvt_s32_f32(18, 19, true)); // vcvt.s32.f32 s18, s19
    b.arm(vfp_cvt_f32_s32(20, 18)); // vcvt.f32.s32 s20, s18
    b.arm(0xE12F_FF1E); // bx lr

    let vec_fn = b.addr();
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 16, 24)); // vadd.f32 s8, s16, s24 (4-lane when LEN=3)
    b.arm(0xE12F_FF1E); // bx lr

    let (_, loaded) = compile_loaded(
        b.bytes,
        &[(scalar_fn, SeedSource::Entry), (vec_fn, SeedSource::Entry)],
        &[],
    );
    let mut m = Machine::new();
    m.vfp[0] = 6.0f32.to_bits();
    m.vfp[1] = 2.0f32.to_bits();
    m.vfp[2] = 3.0f32.to_bits();
    m.vfp[16] = 9.0f32.to_bits();
    m.vfp[19] = 3.75f32.to_bits();
    m.run(&loaded, scalar_fn, 100_000);
    assert_eq!(f32::from_bits(m.vfp[4]), 8.0);
    assert_eq!(f32::from_bits(m.vfp[5]), 4.0);
    assert_eq!(f32::from_bits(m.vfp[6]), 12.0);
    assert_eq!(f32::from_bits(m.vfp[7]), 3.0);
    assert_eq!(f32::from_bits(m.vfp[2]), 15.0);
    assert_eq!(f32::from_bits(m.vfp[17]), 3.0);
    assert_eq!((m.ctx.n, m.ctx.z, m.ctx.c, m.ctx.v), (0, 0, 1, 0));
    assert_eq!(m.vfp[18] as i32, 3);
    assert_eq!(f32::from_bits(m.vfp[20]), 3.0);

    *m.fpscr = 3 << 16; // LEN = 3 (4 elements), STRIDE = 1
    for i in 0..4 {
        m.vfp[8 + i] = 0;
        m.vfp[16 + i] = ((i + 1) as f32).to_bits();
        m.vfp[24 + i] = (((i + 1) * 10) as f32).to_bits();
    }
    m.run(&loaded, vec_fn, 100_000);
    assert_eq!(f32::from_bits(m.vfp[8]), 11.0);
    assert_eq!(f32::from_bits(m.vfp[9]), 22.0);
    assert_eq!(f32::from_bits(m.vfp[10]), 33.0);
    assert_eq!(f32::from_bits(m.vfp[11]), 44.0);
}

#[test]
fn memory_fast_and_slow_paths_and_page_crossing() {
    let mut b = Builder::new(BASE);
    let mem_fn = b.addr();
    b.arm(0xE580_1000); // str r1, [r0] (fast heap)
    b.arm(0xE590_2000); // ldr r2, [r0]
    b.arm(0xE586_1000); // str r1, [r6] (page-crossing at HEAP + 0x0FFE)
    b.arm(0xE596_7000); // ldr r7, [r6]
    b.arm(0xE588_1000); // str r1, [r8] (unmapped slow path)
    b.arm(0xE598_3000); // ldr r3, [r8]
    b.arm(0xE1C8_10B4); // strh r1, [r8, #4]
    b.arm(0xE1D8_40B4); // ldrh r4, [r8, #4]
    b.arm(0xE5C8_1006); // strb r1, [r8, #6]
    b.arm(0xE5D8_5006); // ldrb r5, [r8, #6]
    b.arm(0xE92D_0030); // stmdb sp!, {r4, r5}
    b.arm(0xE8BD_0600); // ldmia sp!, {r9, r10}
    b.arm(0xE12F_FF1E); // bx lr

    let (_, loaded) = compile_loaded(b.bytes, &[(mem_fn, SeedSource::Entry)], &[]);
    let mut m = Machine::new();
    m.ctx.r[0] = HEAP + 0x10;
    m.ctx.r[1] = 0xA1B2_C3D4;
    m.ctx.r[6] = HEAP + 0x0FFE;
    m.ctx.r[8] = SLOW_BASE + 0x20;
    m.run(&loaded, mem_fn, 100_000);
    assert_eq!(m.ctx.r[2], 0xA1B2_C3D4);
    assert_eq!(m.ctx.r[7], 0xA1B2_C3D4);
    assert_eq!(m.ctx.r[3], 0xA1B2_C3D4);
    assert_eq!(m.ctx.r[4], 0xC3D4);
    assert_eq!(m.ctx.r[5], 0xD4);
    assert_eq!(m.ctx.r[9], 0xC3D4);
    assert_eq!(m.ctx.r[10], 0xD4);
    assert!(m.host.slow_reads >= 4);
    assert!(m.host.slow_writes >= 4);
    assert!(m.host.interpreted.is_empty());
}

#[test]
fn indirect_calls_blx_bx_populate_icache() {
    let mut b = Builder::new(BASE);
    let caller = b.addr();
    b.arm(0xE92D_4000); // push {lr}
    b.arm(0xE12F_FF31); // blx r1
    b.arm(0xE8BD_4000); // pop {lr}
    b.arm(0xE12F_FF12); // bx r2

    let callee1 = b.addr();
    b.arm(0xE280_0064); // add r0, r0, #100
    b.arm(0xE12F_FF1E); // bx lr

    let callee2 = b.addr();
    b.arm(0xE280_0017); // add r0, r0, #23
    b.arm(0xE12F_FF1E); // bx lr

    let (_, loaded) = compile_loaded(
        b.bytes,
        &[
            (caller, SeedSource::Entry),
            (callee1, SeedSource::Pointer),
            (callee2, SeedSource::Pointer),
        ],
        &[],
    );
    let mut m = Machine::new();
    for initial in [5u32, 42u32] {
        m.ctx.r[0] = initial;
        m.ctx.r[1] = callee1;
        m.ctx.r[2] = callee2;
        m.run(&loaded, caller, 100_000);
        assert_eq!(m.ctx.r[15], RETURN);
        assert_eq!(m.ctx.r[0], initial + 123);
    }
    assert!(loaded.has_code(callee1));
    assert!(loaded.has_code(callee2));
}

static TARGET_ADDR_FOR_HOOK: AtomicU32 = AtomicU32::new(0);

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn test_override_hook(ec: *mut ExecContext, orig_body: *const u8) {
    unsafe {
        (*ec).plugin_state.0[0] += 1;
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_mul(2);
        let ok = call_original(ec, orig_body, TARGET_ADDR_FOR_HOOK.load(Ordering::Relaxed), false);
        assert!(ok);
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add((*ec).plugin_state.0[0] as u32);
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn test_override_hook(ec: *mut ExecContext, orig_body: *const u8) {
    unsafe {
        (*ec).plugin_state.0[0] += 1;
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_mul(2);
        let ok = call_original(ec, orig_body, TARGET_ADDR_FOR_HOOK.load(Ordering::Relaxed), false);
        assert!(ok);
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add((*ec).plugin_state.0[0] as u32);
    }
}

#[test]
fn native_override_call_original_and_plugin_state() {
    let mut b = Builder::new(BASE);
    let target = b.addr();
    b.arm(0xE280_000A); // add r0, r0, #10
    b.arm(0xE12F_FF1E); // bx lr

    let caller = b.addr();
    b.arm(0xE92D_4000); // push {lr}
    let j_bl = b.arm(0);
    b.arm(0xE8BD_8000); // pop {pc}
    b.patch_arm(j_bl, bl_cond(AL, j_bl, target));

    TARGET_ADDR_FOR_HOOK.store(target, Ordering::Relaxed);
    let (_, loaded) = compile_loaded(
        b.bytes,
        &[(caller, SeedSource::Entry), (target, SeedSource::Override)],
        &[target],
    );
    let loaded = loaded
        .with_overrides(&[(target, test_override_hook)])
        .with_plugin_state(PluginState([100, 0, 0, 0]));
    assert!(loaded.has_active_overrides());

    let mut m = Machine::new();
    m.ctx.r[0] = 5;
    m.run(&loaded, caller, 100_000);
    assert_eq!(m.ctx.r[0], 121); // (5 * 2 + 10) + 101

    m.ctx.r[0] = 1;
    m.run(&loaded, caller, 100_000);
    assert_eq!(m.ctx.r[0], 114); // (1 * 2 + 10) + 102
}

#[test]
fn staleness_check_invalidates_only_modified_function() {
    let mut b = Builder::new(BASE);
    let fn_a = b.addr();
    b.arm(0xE3A0_000B); // mov r0, #11
    b.arm(0xE12F_FF1E); // bx lr
    for _ in 0..4 {
        b.arm(0xE1A0_0000);
    }
    let fn_b = b.addr();
    b.arm(0xE3A0_0016); // mov r0, #22
    b.arm(0xE12F_FF1E); // bx lr

    let mut ram = b.bytes.clone();
    let (_, mut loaded) = compile_loaded(
        b.bytes,
        &[(fn_a, SeedSource::Entry), (fn_b, SeedSource::Entry)],
        &[],
    );
    let mut m = Machine::new();
    m.run(&loaded, fn_a, 100_000);
    assert_eq!(m.ctx.r[0], 11);
    m.run(&loaded, fn_b, 100_000);
    assert_eq!(m.ctx.r[0], 22);

    assert_eq!(
        loaded.check(|addr, out| {
            let s = (addr - BASE) as usize;
            out.copy_from_slice(&ram[s..s + out.len()]);
        }),
        0
    );

    ram[0] ^= 0xFF;
    let stale_count = loaded.check(|addr, out| {
        let s = (addr - BASE) as usize;
        out.copy_from_slice(&ram[s..s + out.len()]);
    });
    assert!(stale_count >= 1);
    assert!(loaded.lookup(fn_a).is_none());
    assert!(loaded.lookup(fn_b).is_some());

    m.ctx.r[0] = 0;
    m.run(&loaded, fn_b, 100_000);
    assert_eq!(m.ctx.r[0], 22);
}

#[test]
fn svc_exit_budget_exhaustion_and_cache_roundtrip() {
    let mut b = Builder::new(BASE);
    let svc_fn = b.addr();
    b.arm(0xEF00_002A); // svc #0x2A
    b.arm(0xE12F_FF1E); // bx lr

    let spin_fn = b.addr();
    let loop_top = b.addr();
    b.arm(0xE280_0001); // add r0, r0, #1
    let j = b.arm(0);
    b.patch_arm(j, b_cond(AL, j, loop_top));

    let ret_fn = b.addr();
    b.arm(0xE280_002A); // add r0, r0, #42
    b.arm(0xE12F_FF1E); // bx lr

    let (image, loaded) = compile_loaded(
        b.bytes,
        &[
            (svc_fn, SeedSource::Entry),
            (spin_fn, SeedSource::Entry),
            (ret_fn, SeedSource::Entry),
        ],
        &[],
    );
    let mut m = Machine::new();
    m.run(&loaded, svc_fn, 100_000);
    assert_eq!(m.ctx.exit, EXIT_SVC);
    assert_eq!(m.ctx.svc, 0x2A);

    m.ctx.r[0] = 0;
    m.run(&loaded, spin_fn, 50);
    assert_eq!(m.ctx.exit, EXIT_BUDGET);
    assert!(m.ctx.r[0] > 0);

    let mut serialized = Vec::new();
    image.write_to(&mut serialized).expect("write_to failed");
    let reloaded = LoadedModule::read_exec(Cursor::new(&serialized)).expect("read_exec failed");
    m.ctx.r[0] = 8;
    m.run(&reloaded, ret_fn, 100_000);
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[15], RETURN);
    assert_eq!(m.ctx.r[0], 50);
}

static HOOK_A_CALLS: AtomicU32 = AtomicU32::new(0);
static HOOK_B_CALLS: AtomicU32 = AtomicU32::new(0);
static HOOK_T_CALLS: AtomicU32 = AtomicU32::new(0);

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn hook_a(ec: *mut ExecContext, _orig_body: *const u8) {
    HOOK_A_CALLS.fetch_add(1, Ordering::Relaxed);
    unsafe { (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(100) };
}
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn hook_a(ec: *mut ExecContext, _orig_body: *const u8) {
    HOOK_A_CALLS.fetch_add(1, Ordering::Relaxed);
    unsafe { (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(100) };
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn hook_b(ec: *mut ExecContext, _orig_body: *const u8) {
    HOOK_B_CALLS.fetch_add(1, Ordering::Relaxed);
    unsafe { (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(200) };
}
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn hook_b(ec: *mut ExecContext, _orig_body: *const u8) {
    HOOK_B_CALLS.fetch_add(1, Ordering::Relaxed);
    unsafe { (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(200) };
}

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn hook_t(ec: *mut ExecContext, _orig_body: *const u8) {
    HOOK_T_CALLS.fetch_add(1, Ordering::Relaxed);
    unsafe { (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(300) };
}
#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn hook_t(ec: *mut ExecContext, _orig_body: *const u8) {
    HOOK_T_CALLS.fetch_add(1, Ordering::Relaxed);
    unsafe { (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(300) };
}

#[test]
fn override_out_of_order_subset_and_thumb_without_bit0() {
    let mut b = Builder::new(BASE);
    let fn_a = b.addr();
    b.arm(0xE280_0001); // add r0, r0, #1
    b.arm(0xE12F_FF1E); // bx lr
    let fn_b = b.addr();
    b.arm(0xE280_0002); // add r0, r0, #2
    b.arm(0xE12F_FF1E); // bx lr
    let thumb_fn = b.addr();
    b.thumb(0x3003); // adds r0, #3
    b.thumb(0x4770); // bx lr
    b.align4();

    let (_, mut loaded) = compile_loaded(
        b.bytes,
        &[
            (fn_a, SeedSource::Override),
            (fn_b, SeedSource::Override),
            (thumb_fn | 1, SeedSource::Override),
        ],
        &[fn_a, fn_b, thumb_fn | 1],
    );

    // Out-of-order attachment plus Thumb override supplied without bit 0.
    HOOK_A_CALLS.store(0, Ordering::Relaxed);
    HOOK_B_CALLS.store(0, Ordering::Relaxed);
    HOOK_T_CALLS.store(0, Ordering::Relaxed);
    loaded.set_overrides(&[
        (fn_b, hook_b),
        (thumb_fn & !1, hook_t),
        (fn_a, hook_a),
    ]);
    assert!(loaded.has_active_overrides());

    let mut m = Machine::new();
    m.ctx.r[0] = 10;
    m.run(&loaded, fn_a, 100_000);
    assert_eq!(m.ctx.r[0], 110);
    assert_eq!(
        (
            HOOK_A_CALLS.load(Ordering::Relaxed),
            HOOK_B_CALLS.load(Ordering::Relaxed),
            HOOK_T_CALLS.load(Ordering::Relaxed),
        ),
        (1, 0, 0)
    );

    m.ctx.r[0] = 10;
    m.run(&loaded, fn_b, 100_000);
    assert_eq!(m.ctx.r[0], 210);
    assert_eq!(
        (
            HOOK_A_CALLS.load(Ordering::Relaxed),
            HOOK_B_CALLS.load(Ordering::Relaxed),
            HOOK_T_CALLS.load(Ordering::Relaxed),
        ),
        (1, 1, 0)
    );

    m.ctx.r[0] = 10;
    m.run(&loaded, thumb_fn | 1, 100_000);
    assert_eq!(m.ctx.r[0], 310);
    assert_eq!(
        (
            HOOK_A_CALLS.load(Ordering::Relaxed),
            HOOK_B_CALLS.load(Ordering::Relaxed),
            HOOK_T_CALLS.load(Ordering::Relaxed),
        ),
        (1, 1, 1)
    );

    // Subset attachment: only fn_b is overridden; fn_a and thumb_fn fall back to original bodies.
    HOOK_A_CALLS.store(0, Ordering::Relaxed);
    HOOK_B_CALLS.store(0, Ordering::Relaxed);
    HOOK_T_CALLS.store(0, Ordering::Relaxed);
    loaded.set_overrides(&[(fn_b, hook_b)]);

    m.ctx.r[0] = 10;
    m.run(&loaded, fn_a, 100_000);
    assert_eq!(m.ctx.r[0], 11);

    m.ctx.r[0] = 10;
    m.run(&loaded, thumb_fn | 1, 100_000);
    assert_eq!(m.ctx.r[0], 13);

    m.ctx.r[0] = 10;
    m.run(&loaded, fn_b, 100_000);
    assert_eq!(m.ctx.r[0], 210);
    assert_eq!(
        (
            HOOK_A_CALLS.load(Ordering::Relaxed),
            HOOK_B_CALLS.load(Ordering::Relaxed),
            HOOK_T_CALLS.load(Ordering::Relaxed),
        ),
        (0, 1, 0)
    );
}

#[test]
fn check_with_empty_pieces_clears_any_stale() {
    let mut b = Builder::new(BASE);
    let fn_a = b.addr();
    b.arm(0xE3A0_000B); // mov r0, #11
    b.arm(0xE12F_FF1E); // bx lr

    let mut ram = b.bytes.clone();
    let (_, mut loaded) = compile_loaded(b.bytes, &[(fn_a, SeedSource::Entry)], &[]);

    ram[0] ^= 0xFF;
    let stale_count = loaded.check(|addr, out| {
        let s = (addr - BASE) as usize;
        out.copy_from_slice(&ram[s..s + out.len()]);
    });
    assert!(stale_count >= 1);
    assert!(loaded.lookup(fn_a).is_none());

    loaded.origins.pieces.clear();
    let res = loaded.check(|_, _| panic!("read callback must not run for empty pieces"));
    assert_eq!(res, 0);
    assert!(loaded.lookup(fn_a).is_some());

    let mut m = Machine::new();
    m.ctx.r[0] = 0;
    m.run(&loaded, fn_a, 100_000);
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 11);
}

#[test]
fn vldm_vstm_imm8_zero_routes_to_interpret() {
    let mut b = Builder::new(BASE);
    let vldm_s_fn = b.addr();
    b.arm(0xEC90_0A00); // vldmia.f32 r0, {}
    b.arm(0xE12F_FF1E); // bx lr
    let vstm_s_fn = b.addr();
    b.arm(0xEC80_0A00); // vstmia.f32 r0, {}
    b.arm(0xE12F_FF1E); // bx lr
    let vldm_d_fn = b.addr();
    b.arm(0xEC90_0B00); // vldmia.f64 r0, {}
    b.arm(0xE12F_FF1E); // bx lr

    let (_, loaded) = compile_loaded(
        b.bytes,
        &[
            (vldm_s_fn, SeedSource::Entry),
            (vstm_s_fn, SeedSource::Entry),
            (vldm_d_fn, SeedSource::Entry),
        ],
        &[],
    );

    for (entry, expected_op) in [
        (vldm_s_fn, 0xEC90_0A00u32),
        (vstm_s_fn, 0xEC80_0A00u32),
        (vldm_d_fn, 0xEC90_0B00u32),
    ] {
        let mut m = Machine::new();
        m.ctx.r[0] = HEAP;
        m.run(&loaded, entry, 100_000);
        assert_eq!(m.ctx.exit, EXIT_UNWIND);
        assert_eq!(m.host.interpreted, vec![(entry, expected_op)]);
    }
}

static R2R3_TARGET: AtomicU32 = AtomicU32::new(0);
static R2R3_PRE_R2: AtomicU32 = AtomicU32::new(0);
static R2R3_PRE_R3: AtomicU32 = AtomicU32::new(0);
static R2R3_POST_R2: AtomicU32 = AtomicU32::new(0);
static R2R3_POST_R3: AtomicU32 = AtomicU32::new(0);
static R2R3_CALLS: AtomicU32 = AtomicU32::new(0);

#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn r2r3_override_hook(ec: *mut ExecContext, orig_body: *const u8) {
    unsafe {
        R2R3_PRE_R2.store((*ec).ctx.r[2], Ordering::Relaxed);
        R2R3_PRE_R3.store((*ec).ctx.r[3], Ordering::Relaxed);
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(11);
        let ok = call_original(ec, orig_body, R2R3_TARGET.load(Ordering::Relaxed), false);
        assert!(ok);
        R2R3_POST_R2.store((*ec).ctx.r[2], Ordering::Relaxed);
        R2R3_POST_R3.store((*ec).ctx.r[3], Ordering::Relaxed);
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(7);
        R2R3_CALLS.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe extern "C" fn r2r3_override_hook(ec: *mut ExecContext, orig_body: *const u8) {
    unsafe {
        R2R3_PRE_R2.store((*ec).ctx.r[2], Ordering::Relaxed);
        R2R3_PRE_R3.store((*ec).ctx.r[3], Ordering::Relaxed);
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(11);
        let ok = call_original(ec, orig_body, R2R3_TARGET.load(Ordering::Relaxed), false);
        assert!(ok);
        R2R3_POST_R2.store((*ec).ctx.r[2], Ordering::Relaxed);
        R2R3_POST_R3.store((*ec).ctx.r[3], Ordering::Relaxed);
        (*ec).ctx.r[0] = (*ec).ctx.r[0].wrapping_add(7);
        R2R3_CALLS.fetch_add(1, Ordering::Relaxed);
    }
}

fn ref_uadd8(a: u32, b: u32) -> (u32, u8) {
    let mut out = 0u32;
    let mut ge = 0u8;
    for i in 0..4u32 {
        let ba = (a >> (i * 8)) & 0xFF;
        let bb = (b >> (i * 8)) & 0xFF;
        let sum = ba + bb;
        out |= (sum & 0xFF) << (i * 8);
        if sum >= 0x100 {
            ge |= 1 << i;
        }
    }
    (out, ge)
}

fn ref_sel(a: u32, b: u32, ge: u8) -> u32 {
    let mut out = 0u32;
    for i in 0..4u32 {
        let byte = if (ge & (1 << i)) != 0 {
            (a >> (i * 8)) & 0xFF
        } else {
            (b >> (i * 8)) & 0xFF
        };
        out |= byte << (i * 8);
    }
    out
}

#[test]
fn r2_r3_pinned_preserved_across_calls_slowmem_and_overrides() {
    let mut b = Builder::new(BASE);
    let leaf_fn = b.addr();
    b.arm(0xE588_2000); // str r2, [r8, #0]
    b.arm(0xE588_3004); // str r3, [r8, #4]
    b.arm(0xE598_4000); // ldr r4, [r8, #0]
    b.arm(0xE598_5004); // ldr r5, [r8, #4]
    b.arm(0xE652_6F93); // uadd8 r6, r2, r3
    b.arm(0xE682_7FB3); // sel r7, r2, r3
    b.arm(0xE588_6014); // str r6, [r8, #20]
    b.arm(0xE588_7018); // str r7, [r8, #24]
    b.arm(0xE280_0005); // add r0, r0, #5
    b.arm(0xE12F_FF1E); // bx lr

    let mid_fn = b.addr();
    b.arm(0xE92D_40F0); // push {r4-r7, lr}
    b.arm(0xE588_2008); // str r2, [r8, #8]
    b.arm(0xE598_9008); // ldr r9, [r8, #8]
    let j_leaf = b.arm(0);
    b.arm(0xE652_AF93); // uadd8 r10, r2, r3
    b.arm(0xE682_BFB3); // sel r11, r2, r3
    b.arm(0xE588_200C); // str r2, [r8, #12]
    b.arm(0xE588_3010); // str r3, [r8, #16]
    b.arm(0xE598_C00C); // ldr r12, [r8, #12]
    b.arm(0xE8BD_80F0); // pop {r4-r7, pc}

    let top_fn = b.addr();
    b.arm(0xE92D_4000); // push {lr}
    let j_mid = b.arm(0);
    b.arm(dp_reg_imm(AL, OP_EOR, false, 2, 1, 3, LSL, 0)); // eor r1, r2, r3
    b.arm(0xE8BD_8000); // pop {pc}

    b.patch_arm(j_leaf, bl_cond(AL, j_leaf, leaf_fn));
    b.patch_arm(j_mid, bl_cond(AL, j_mid, mid_fn));

    R2R3_TARGET.store(leaf_fn, Ordering::Relaxed);
    let (_, loaded) = compile_loaded(
        b.bytes,
        &[
            (top_fn, SeedSource::Entry),
            (mid_fn, SeedSource::Call),
            (leaf_fn, SeedSource::Override),
        ],
        &[leaf_fn],
    );
    let loaded = loaded.with_overrides(&[(leaf_fn, r2r3_override_hook)]);

    for (r0_init, r2_val, r3_val) in [
        (100u32, 0xDEAD_BEEFu32, 0xF123_4567u32),
        (5u32, 0x8000_0001u32, 0xFFFF_FFFEu32),
    ] {
        R2R3_PRE_R2.store(0, Ordering::Relaxed);
        R2R3_PRE_R3.store(0, Ordering::Relaxed);
        R2R3_POST_R2.store(0, Ordering::Relaxed);
        R2R3_POST_R3.store(0, Ordering::Relaxed);
        R2R3_CALLS.store(0, Ordering::Relaxed);

        let (exp_uadd8, exp_ge) = ref_uadd8(r2_val, r3_val);
        let exp_sel = ref_sel(r2_val, r3_val, exp_ge);

        let mut m = Machine::new();
        m.ctx.r[0] = r0_init;
        m.ctx.r[2] = r2_val;
        m.ctx.r[3] = r3_val;
        m.ctx.r[8] = SLOW_BASE + 0x40;
        m.run(&loaded, top_fn, 100_000);

        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[15], RETURN);
        assert_eq!(m.ctx.r[0], r0_init.wrapping_add(23)); // +11 (pre) +5 (leaf) +7 (post)
        assert_eq!(m.ctx.r[1], r2_val ^ r3_val);
        assert_eq!(m.ctx.r[2], r2_val);
        assert_eq!(m.ctx.r[3], r3_val);
        assert_eq!(m.ctx.r[9], r2_val);
        assert_eq!(m.ctx.r[10], exp_uadd8);
        assert_eq!(m.ctx.r[11], exp_sel);
        assert_eq!(m.ctx.r[12], r2_val);
        assert_eq!(m.ctx.ge, exp_ge);

        assert_eq!(R2R3_CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(R2R3_PRE_R2.load(Ordering::Relaxed), r2_val);
        assert_eq!(R2R3_PRE_R3.load(Ordering::Relaxed), r3_val);
        assert_eq!(R2R3_POST_R2.load(Ordering::Relaxed), r2_val);
        assert_eq!(R2R3_POST_R3.load(Ordering::Relaxed), r3_val);

        let slow_word = |off: usize| -> u32 {
            u32::from_le_bytes(m.host.slow[0x40 + off..0x40 + off + 4].try_into().unwrap())
        };
        assert_eq!(slow_word(0), r2_val);
        assert_eq!(slow_word(4), r3_val);
        assert_eq!(slow_word(8), r2_val);
        assert_eq!(slow_word(12), r2_val);
        assert_eq!(slow_word(16), r3_val);
        assert_eq!(slow_word(20), exp_uadd8);
        assert_eq!(slow_word(24), exp_sel);
        assert!(m.host.slow_reads >= 4);
        assert!(m.host.slow_writes >= 7);
    }
}

#[test]
fn vfp_contiguous_vector_run_cold_path_exact() {
    let mut b = Builder::new(BASE);
    let vec_run_fn = b.addr();
    // Contiguous 4-instruction VFP DP sequence using only banks >= s8, with no labels inside.
    b.arm(vfp_dp(AL, false, 0b0010, false, 8, 16, 24)); // vmul.f32 s8, s16, s24
    b.arm(vfp_dp(AL, false, 0b0011, false, 9, 17, 25)); // vadd.f32 s9, s17, s25
    b.arm(vfp_dp(AL, false, 0b0011, true, 10, 18, 26)); // vsub.f32 s10, s18, s26
    b.arm(vfp_dp(AL, false, 0b0000, false, 11, 19, 27)); // vmla.f32 s11, s19, s27
    b.arm(0xE12F_FF1E); // bx lr

    let (_, loaded) = compile_loaded(b.bytes, &[(vec_run_fn, SeedSource::Entry)], &[]);

    let init_vfp = |vfp: &mut [u32; 32]| {
        for (i, slot) in vfp.iter_mut().enumerate().skip(8) {
            let val = ((i as f32) - 14.3) * 0.37 + 1.1;
            *slot = val.to_bits();
        }
    };
    let bank_lane = |base_reg: usize, lane: usize| -> usize {
        (base_reg & !7) | ((base_reg + lane) & 7)
    };

    for len in [0u32, 3u32] {
        let mut expected = [0u32; 32];
        init_vfp(&mut expected);
        let lanes = (len + 1) as usize;
        for lane in 0..lanes {
            let d = bank_lane(8, lane);
            let n = bank_lane(16, lane);
            let m = bank_lane(24, lane);
            expected[d] = (f32::from_bits(expected[n]) * f32::from_bits(expected[m])).to_bits();
        }
        for lane in 0..lanes {
            let d = bank_lane(9, lane);
            let n = bank_lane(17, lane);
            let m = bank_lane(25, lane);
            expected[d] = (f32::from_bits(expected[n]) + f32::from_bits(expected[m])).to_bits();
        }
        for lane in 0..lanes {
            let d = bank_lane(10, lane);
            let n = bank_lane(18, lane);
            let m = bank_lane(26, lane);
            expected[d] = (f32::from_bits(expected[n]) - f32::from_bits(expected[m])).to_bits();
        }
        for lane in 0..lanes {
            let d = bank_lane(11, lane);
            let n = bank_lane(19, lane);
            let m = bank_lane(27, lane);
            let prod = f32::from_bits(expected[n]) * f32::from_bits(expected[m]);
            expected[d] = (f32::from_bits(expected[d]) + prod).to_bits();
        }

        let mut m = Machine::new();
        init_vfp(&mut m.vfp);
        *m.fpscr = len << 16; // STRIDE = 1
        m.run(&loaded, vec_run_fn, 100_000);
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[15], RETURN);
        for (reg, &exp) in expected.iter().enumerate().take(16).skip(8) {
            assert_eq!(
                m.vfp[reg], exp,
                "mismatch at s{reg} for FPSCR.LEN={len}: got 0x{:08X}, expected 0x{:08X}",
                m.vfp[reg], exp
            );
        }
    }
}

#[test]
fn cmp_bx_cond_fusion_and_rmw_alu_flags() {
    let mut b = Builder::new(BASE);

    let cmp_bxle_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0)); // cmp r0, r1
    b.arm((LE << 28) | 0x012F_FF1E); // bxle lr
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 100, 0)); // add r0, r0, #100
    b.arm(0xE12F_FF1E); // bx lr

    let subs_bxne_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_SUB, true, 0, 0, 1, LSL, 0)); // subs r0, r0, r1
    b.arm((NE << 28) | 0x012F_FF1E); // bxne lr
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 77, 0)); // mov r0, #77
    b.arm(0xE12F_FF1E); // bx lr

    let adds_moveq_pc_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, true, 0, 0, 1, LSL, 0)); // adds r0, r0, r1
    b.arm(dp_reg_imm(EQ, OP_MOV, false, 0, 15, 14, LSL, 0)); // moveq pc, lr
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 1, 0)); // add r0, r0, #1
    b.arm(0xE12F_FF1E); // bx lr

    let tst_bxne_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_TST, true, 0, 0, 1, LSL, 0)); // tst r0, r1
    b.arm((NE << 28) | 0x012F_FF1E); // bxne lr
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 42, 0)); // add r0, r0, #42
    b.arm(0xE12F_FF1E); // bx lr

    let rmw_non_s_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 5, 5, 6, LSL, 0)); // add r5, r5, r6
    b.arm(dp_reg_imm(AL, OP_SUB, false, 6, 6, 7, LSL, 0)); // sub r6, r6, r7
    b.arm(dp_reg_imm(AL, OP_AND, false, 7, 7, 5, LSL, 0)); // and r7, r7, r5
    b.arm(dp_imm(AL, OP_ORR, false, 5, 5, 0xF0, 0)); // orr r5, r5, #0xF0
    b.arm(dp_reg_imm(AL, OP_EOR, false, 6, 6, 7, LSL, 0)); // eor r6, r6, r7
    b.arm(dp_reg_imm(AL, OP_CMP, true, 5, 0, 6, LSL, 0)); // cmp r5, r6
    b.arm(0xE12F_FF1E); // bx lr

    let rmw_adds_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, true, 5, 5, 6, LSL, 0)); // adds r5, r5, r6
    b.arm(0xE12F_FF1E);

    let rmw_subs_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_SUB, true, 6, 6, 7, LSL, 0)); // subs r6, r6, r7
    b.arm(0xE12F_FF1E);

    let rmw_ands_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_AND, true, 7, 7, 5, LSL, 0)); // ands r7, r7, r5
    b.arm(0xE12F_FF1E);

    let rmw_orrs_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ORR, true, 5, 5, 7, LSL, 0)); // orrs r5, r5, r7
    b.arm(0xE12F_FF1E);

    let rmw_eors_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_EOR, true, 6, 6, 5, LSL, 0)); // eors r6, r6, r5
    b.arm(0xE12F_FF1E);

    let rmw_cmp_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_CMP, true, 7, 0, 6, LSL, 0)); // cmp r7, r6
    b.arm(0xE12F_FF1E);

    let (_, loaded) = compile_loaded(
        b.bytes,
        &[
            (cmp_bxle_fn, SeedSource::Entry),
            (subs_bxne_fn, SeedSource::Entry),
            (adds_moveq_pc_fn, SeedSource::Entry),
            (tst_bxne_fn, SeedSource::Entry),
            (rmw_non_s_fn, SeedSource::Entry),
            (rmw_adds_fn, SeedSource::Entry),
            (rmw_subs_fn, SeedSource::Entry),
            (rmw_ands_fn, SeedSource::Entry),
            (rmw_orrs_fn, SeedSource::Entry),
            (rmw_eors_fn, SeedSource::Entry),
            (rmw_cmp_fn, SeedSource::Entry),
        ],
        &[],
    );

    let mut m = Machine::new();
    let nzcv = |m: &Machine| (m.ctx.n, m.ctx.z, m.ctx.c, m.ctx.v);

    // CMP + BXLE lr
    for (r0, r1, exp_r0, exp_nzcv) in [
        (5u32, 5u32, 5u32, (0, 1, 1, 0)),
        (0xFFFF_FFFF, 1, 0xFFFF_FFFF, (1, 0, 1, 0)),
        (10, 5, 110, (0, 0, 1, 0)),
        (0x8000_0000, 1, 0x8000_0000, (0, 0, 1, 1)),
    ] {
        m.ctx.r[0] = r0;
        m.ctx.r[1] = r1;
        m.run(&loaded, cmp_bxle_fn, 100_000);
        assert_eq!(m.ctx.r[0], exp_r0);
        assert_eq!(nzcv(&m), exp_nzcv);
    }

    // SUBS + BXNE lr
    for (r0, r1, exp_r0, exp_nzcv) in [
        (10u32, 3u32, 7u32, (0, 0, 1, 0)),
        (5, 5, 77, (0, 1, 1, 0)),
        (0x8000_0000, 1, 0x7FFF_FFFF, (0, 0, 1, 1)),
    ] {
        m.ctx.r[0] = r0;
        m.ctx.r[1] = r1;
        m.run(&loaded, subs_bxne_fn, 100_000);
        assert_eq!(m.ctx.r[0], exp_r0);
        assert_eq!(nzcv(&m), exp_nzcv);
    }

    // ADDS + MOVEQ pc, lr
    for (r0, r1, exp_r0, exp_nzcv) in [
        (0xFFFF_FFFFu32, 1u32, 0u32, (0, 1, 1, 0)),
        (0x7FFF_FFFF, 1, 0x8000_0001, (1, 0, 0, 1)),
    ] {
        m.ctx.r[0] = r0;
        m.ctx.r[1] = r1;
        m.run(&loaded, adds_moveq_pc_fn, 100_000);
        assert_eq!(m.ctx.r[0], exp_r0);
        assert_eq!(nzcv(&m), exp_nzcv);
    }

    // TST + BXNE lr (C preserved from caller)
    for (r0, r1, carry_in, exp_r0, exp_nzcv) in [
        (0b1010u32, 0b0010u32, 1u8, 0b1010u32, (0, 0, 1, 0)),
        (0x8000_0000, 0x8000_0000, 0, 0x8000_0000, (1, 0, 0, 0)),
        (0b1010, 0b0101, 1, 52, (0, 1, 1, 0)),
    ] {
        m.ctx.r[0] = r0;
        m.ctx.r[1] = r1;
        m.ctx.c = carry_in;
        m.ctx.v = 0;
        m.run(&loaded, tst_bxne_fn, 100_000);
        assert_eq!(m.ctx.r[0], exp_r0);
        assert_eq!(nzcv(&m), exp_nzcv);
    }

    // Unpinned r5/r6/r7 RMW sequence + CMP
    m.ctx.r[5] = 0x1020_3001;
    m.ctx.r[6] = 0x0102_0304;
    m.ctx.r[7] = 0xF000_0305;
    m.run(&loaded, rmw_non_s_fn, 100_000);
    let e5 = 0x1020_3001u32.wrapping_add(0x0102_0304);
    let e6 = 0x0102_0304u32.wrapping_sub(0xF000_0305);
    let e7 = 0xF000_0305u32 & e5;
    let e5 = e5 | 0xF0;
    let e6 = e6 ^ e7;
    let diff = e5.wrapping_sub(e6);
    assert_eq!((m.ctx.r[5], m.ctx.r[6], m.ctx.r[7]), (e5, e6, e7));
    assert_eq!(
        nzcv(&m),
        (
            ((diff >> 31) & 1) as u8,
            u8::from(diff == 0),
            u8::from(e5 >= e6),
            u8::from(((e5 ^ e6) & (e5 ^ diff) & 0x8000_0000) != 0),
        )
    );

    // Individual flag-setting RMW ops on r5/r6/r7
    m.ctx.r[5] = 0xFFFF_FFF0;
    m.ctx.r[6] = 0x0000_0010;
    m.run(&loaded, rmw_adds_fn, 100_000);
    assert_eq!(m.ctx.r[5], 0);
    assert_eq!(nzcv(&m), (0, 1, 1, 0));

    m.ctx.r[6] = 0x0000_0001;
    m.ctx.r[7] = 0x0000_0002;
    m.run(&loaded, rmw_subs_fn, 100_000);
    assert_eq!(m.ctx.r[6], 0xFFFF_FFFF);
    assert_eq!(nzcv(&m), (1, 0, 0, 0));

    m.ctx.r[5] = 0x00FF_00FF;
    m.ctx.r[7] = 0xFF00_FF00;
    m.ctx.c = 1;
    m.ctx.v = 1;
    m.run(&loaded, rmw_ands_fn, 100_000);
    assert_eq!(m.ctx.r[7], 0);
    assert_eq!(nzcv(&m), (0, 1, 1, 1));

    m.ctx.r[5] = 0x8000_0001;
    m.ctx.r[7] = 0x0000_0002;
    m.ctx.c = 0;
    m.ctx.v = 0;
    m.run(&loaded, rmw_orrs_fn, 100_000);
    assert_eq!(m.ctx.r[5], 0x8000_0003);
    assert_eq!(nzcv(&m), (1, 0, 0, 0));

    m.ctx.r[5] = 0xAAAA_5555;
    m.ctx.r[6] = 0xAAAA_5555;
    m.ctx.c = 1;
    m.ctx.v = 0;
    m.run(&loaded, rmw_eors_fn, 100_000);
    assert_eq!(m.ctx.r[6], 0);
    assert_eq!(nzcv(&m), (0, 1, 1, 0));

    m.ctx.r[7] = 0x8000_0000;
    m.ctx.r[6] = 0x0000_0001;
    m.run(&loaded, rmw_cmp_fn, 100_000);
    assert_eq!(nzcv(&m), (0, 0, 1, 1));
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

#[test]
fn fastmem_masked_and_4gb_arena_execution() {
    let mut b = Builder::new(BASE);
    let mem_fn = b.addr();
    b.arm(0xE580_1000); // str r1, [r0, #0]
    b.arm(0xE590_2000); // ldr r2, [r0, #0]
    b.arm(0xE1C0_10B4); // strh r1, [r0, #4]
    b.arm(0xE1D0_30B4); // ldrh r3, [r0, #4]
    b.arm(0xE1D0_40F4); // ldrsh r4, [r0, #4]
    b.arm(0xE5C0_1008); // strb r1, [r0, #8]
    b.arm(0xE5D0_5008); // ldrb r5, [r0, #8]
    b.arm(0xE1D0_60D8); // ldrsb r6, [r0, #8]
    b.arm(0xED80_0A03); // vstr s0, [r0, #12]
    b.arm(0xEDD0_0A03); // vldr s1, [r0, #12]
    b.arm(0xE588_1000); // str r1, [r8, #0] (out-of-range wrap in masked mode)
    b.arm(0xE598_7000); // ldr r7, [r8, #0]
    b.arm(0xE590_9010); // ldr r9, [r0, #16]
    b.arm(0xE92D_0070); // stmdb sp!, {r4, r5, r6}
    b.arm(0xE8BD_1C00); // ldmia sp!, {r10, r11, r12}
    b.arm(0xE12F_FF1E); // bx lr

    let val = 0xA5B6_C7D8u32;
    let fp_val = 3.25f32.to_bits();

    // 1. Masked fastmem with 16 KiB aligned buffer and wrapping out-of-range guest address.
    let masked_opts = CompileOptions {
        memory_mode: MemoryMode::Fastmem { mask: Some(0x3FFF) },
        ..CompileOptions::default()
    };
    let (masked_img, masked_loaded) =
        compile_loaded_with_opts(b.bytes.clone(), &[(mem_fn, SeedSource::Entry)], &[], masked_opts);
    assert_eq!(
        masked_img.flags & (CACHE_FLAG_FASTMEM | CACHE_FLAG_FASTMEM_MASKED),
        CACHE_FLAG_FASTMEM | CACHE_FLAG_FASTMEM_MASKED
    );
    let mut masked_buf = AlignedBuf::new_zeroed(0x4000, 0x4000);
    let mut m = Machine::new();
    let orig_sp = m.ctx.r[13];
    m.ctx.read_pages = masked_buf.as_mut_ptr() as *const *mut u8;
    m.ctx.write_pages = masked_buf.as_mut_ptr() as *const *mut u8;
    m.ctx.r[0] = HEAP; // wraps to 0x0000
    m.ctx.r[1] = val;
    m.ctx.r[8] = 0x0800_4010; // wraps safely to 0x0010
    m.vfp[0] = fp_val;
    m.run(&masked_loaded, mem_fn, 100_000);
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[2], val);
    assert_eq!(m.ctx.r[3], 0x0000_C7D8);
    assert_eq!(m.ctx.r[4], 0xFFFF_C7D8);
    assert_eq!(m.ctx.r[5], 0x0000_00D8);
    assert_eq!(m.ctx.r[6], 0xFFFF_FFD8);
    assert_eq!(m.ctx.r[7], val);
    assert_eq!(m.ctx.r[9], val);
    assert_eq!(m.ctx.r[10], 0xFFFF_C7D8);
    assert_eq!(m.ctx.r[11], 0x0000_00D8);
    assert_eq!(m.ctx.r[12], 0xFFFF_FFD8);
    assert_eq!(m.ctx.r[13], orig_sp);
    assert_eq!(m.vfp[1], fp_val);
    assert_eq!(&masked_buf.as_slice()[0x10..0x14], &val.to_le_bytes());
    assert_eq!((m.host.slow_reads, m.host.slow_writes), (0, 0));

    // 2. Unmasked 4 GiB FastmemArena mapping heap and stack pages.
    #[cfg(target_pointer_width = "64")]
    {
        let arena_opts = CompileOptions {
            memory_mode: MemoryMode::Fastmem { mask: None },
            ..CompileOptions::default()
        };
        let (arena_img, arena_loaded) =
            compile_loaded_with_opts(b.bytes, &[(mem_fn, SeedSource::Entry)], &[], arena_opts);
        assert_eq!(arena_img.flags & CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM);
        assert_eq!(arena_img.flags & CACHE_FLAG_FASTMEM_MASKED, 0);

        let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
        arena.map_ram(HEAP, HEAP_SIZE).expect("map heap failed");
        arena.map_ram(STACK_BASE, STACK_SIZE).expect("map stack failed");

        let mut m = Machine::new();
        let orig_sp = m.ctx.r[13];
        m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.r[0] = HEAP;
        m.ctx.r[1] = val;
        m.ctx.r[8] = HEAP + 0x10;
        m.vfp[0] = fp_val;
        m.run(&arena_loaded, mem_fn, 100_000);
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[2], val);
        assert_eq!(m.ctx.r[3], 0x0000_C7D8);
        assert_eq!(m.ctx.r[4], 0xFFFF_C7D8);
        assert_eq!(m.ctx.r[5], 0x0000_00D8);
        assert_eq!(m.ctx.r[6], 0xFFFF_FFD8);
        assert_eq!(m.ctx.r[7], val);
        assert_eq!(m.ctx.r[9], val);
        assert_eq!(m.ctx.r[10], 0xFFFF_C7D8);
        assert_eq!(m.ctx.r[11], 0x0000_00D8);
        assert_eq!(m.ctx.r[12], 0xFFFF_FFD8);
        assert_eq!(m.ctx.r[13], orig_sp);
        assert_eq!(m.vfp[1], fp_val);
        let mut word = [0u8; 4];
        arena.read_slice(HEAP + 0x10, &mut word).expect("read_slice failed");
        assert_eq!(word, val.to_le_bytes());
        assert_eq!((m.host.slow_reads, m.host.slow_writes), (0, 0));
    }
}

#[test]
fn turbo_options_cache_roundtrip() {
    let mut b = Builder::new(BASE);
    let leaf_fn = b.addr();
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 1, LSL, 0)); // add r0, r0, r1
    b.arm(0xE12F_FF1E); // bx lr

    let main_fn = b.addr();
    b.arm(0xE92D_4010); // push {r4, lr}
    b.arm(0xE582_0000); // str r0, [r2, #0]
    b.arm(0xE592_4000); // ldr r4, [r2, #0]
    let j_leaf = b.arm(0);
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 4, LSL, 0)); // add r0, r0, r4
    b.arm(0xE8BD_8010); // pop {r4, pc}
    b.patch_arm(j_leaf, bl_cond(AL, j_leaf, leaf_fn));

    let opts = CompileOptions::turbo_fastmem(None);
    let (image, _) = compile_loaded_with_opts(
        b.bytes,
        &[(main_fn, SeedSource::Entry), (leaf_fn, SeedSource::Call)],
        &[],
        opts,
    );
    let expected_flags = CACHE_FLAG_FASTMEM
        | CACHE_FLAG_NO_BUDGET
        | CACHE_FLAG_NO_VERIFY_RET
        | CACHE_FLAG_NO_STALE;
    assert_eq!(image.flags, expected_flags);
    assert_eq!(image.flags & CACHE_FLAG_FASTMEM_MASKED, 0);

    let mut serialized = Vec::new();
    image.write_to(&mut serialized).expect("write_to failed");

    let hdr = CompiledImage::read_header(Cursor::new(&serialized)).expect("read_header failed");
    assert_eq!(hdr.flags, expected_flags);

    let reloaded = LoadedModule::read_exec(Cursor::new(&serialized)).expect("read_exec failed");

    #[cfg(target_pointer_width = "64")]
    {
        let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
        arena.map_ram(HEAP, HEAP_SIZE).expect("map heap failed");
        arena.map_ram(STACK_BASE, STACK_SIZE).expect("map stack failed");

        let mut m = Machine::new();
        m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.r[0] = 17;
        m.ctx.r[1] = 25;
        m.ctx.r[2] = HEAP + 0x20;
        m.run(&reloaded, main_fn, 100_000);
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[0], 59); // (17 + 25) + 17
        let mut word = [0u8; 4];
        arena.read_slice(HEAP + 0x20, &mut word).expect("read_slice failed");
        assert_eq!(word, 17u32.to_le_bytes());
        assert_eq!((m.host.slow_reads, m.host.slow_writes), (0, 0));
    }
    #[cfg(not(target_pointer_width = "64"))]
    let _ = reloaded;
}

#[test]
fn stale_pure_return_callee_still_unwinds_without_budget_checks() {
    let mut b = Builder::new(BASE);
    let caller = b.addr();
    b.arm(0xE92D_4000); // push {lr}
    let j_bl = b.arm(0);
    b.arm(0xE8BD_8000); // pop {pc}
    for _ in 0..4 {
        b.arm(0xE1A0_0000); // nop padding to keep caller and leaf in separate pieces
    }
    let leaf = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 0, 99, 0)); // mov r0, #99
    b.arm(0xE12F_FF1E); // bx lr
    b.patch_arm(j_bl, bl_cond(AL, j_bl, leaf));

    let mut ram = b.bytes.clone();
    let opts = CompileOptions {
        memory_mode: MemoryMode::PageTable,
        emit_budget_checks: false,
        verify_return_pc: false,
        ..CompileOptions::default()
    };
    let (image, mut loaded) = compile_loaded_with_opts(
        b.bytes,
        &[(caller, SeedSource::Entry), (leaf, SeedSource::Call)],
        &[],
        opts,
    );
    assert_eq!(
        image.flags,
        CACHE_FLAG_NO_BUDGET | CACHE_FLAG_NO_VERIFY_RET
    );

    let mut m = Machine::new();
    m.ctx.r[0] = 0;
    m.run(&loaded, caller, 100_000);
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!(m.ctx.r[0], 99);

    assert_eq!(
        loaded.check(|addr, out| {
            let s = (addr - BASE) as usize;
            out.copy_from_slice(&ram[s..s + out.len()]);
        }),
        0
    );

    let leaf_off = (leaf - BASE) as usize;
    ram[leaf_off] ^= 0xFF;
    let stale_count = loaded.check(|addr, out| {
        let s = (addr - BASE) as usize;
        out.copy_from_slice(&ram[s..s + out.len()]);
    });
    assert!(stale_count >= 1);
    assert!(loaded.lookup(caller).is_some());
    assert!(loaded.lookup(leaf).is_none());

    m.ctx.r[0] = 0;
    m.run(&loaded, caller, 100_000);
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.r[15], leaf);
    assert_eq!(m.ctx.thumb, 0);
    assert_eq!(m.ctx.r[0], 0);
}

#[test]
fn cross_mode_blx_to_mov_pc_lr_keeps_thumb_mode() {
    let mut b = Builder::new(BASE);
    let thumb_caller = b.addr();
    let t_blx_off = b.addr();
    b.thumb(0);
    b.thumb(0);
    let svc_addr = b.addr();
    b.thumb(0xDF42); // svc #0x42
    b.thumb(0x4770); // bx lr
    b.align4();

    let arm_leaf = b.addr();
    b.arm(0xE280_0005); // add r0, r0, #5
    b.arm(0xE1A0_F00E); // mov pc, lr

    let pc_al = (t_blx_off.wrapping_add(4)) & !3;
    let diff = arm_leaf.wrapping_sub(pc_al) as i32;
    let hw0 = 0xF000 | (((diff >> 12) as u16) & 0x7FF);
    let hw1 = 0xE800 | (((diff >> 1) as u16) & 0x7FE);
    let off = (t_blx_off - BASE) as usize;
    b.bytes[off..off + 2].copy_from_slice(&hw0.to_le_bytes());
    b.bytes[off + 2..off + 4].copy_from_slice(&hw1.to_le_bytes());

    let seeds = [(thumb_caller | 1, SeedSource::Entry), (arm_leaf, SeedSource::Call)];

    #[cfg(target_pointer_width = "64")]
    {
        let (_, turbo_loaded) = compile_loaded_with_opts(
            b.bytes.clone(),
            &seeds,
            &[],
            CompileOptions::turbo_fastmem(None),
        );
        let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
        arena.map_ram(HEAP, HEAP_SIZE).expect("map heap failed");
        arena.map_ram(STACK_BASE, STACK_SIZE).expect("map stack failed");

        let mut m = Machine::new();
        m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.r[0] = 7;
        m.run(&turbo_loaded, thumb_caller | 1, 100_000);
        assert_eq!(m.ctx.exit, EXIT_SVC);
        assert_eq!(m.ctx.svc, 0x42);
        assert_eq!(m.ctx.thumb, 1);
        assert_eq!(m.ctx.r[0], 12);
        assert_eq!(m.ctx.r[15], svc_addr + 2);
        assert_eq!((m.host.slow_reads, m.host.slow_writes), (0, 0));
    }

    // Under `CompileOptions::default()`, ARMv6 `MOV pc, lr` is non-interworking, so
    // returning to a Thumb caller leaves `ctx.thumb == 0` and `verify_return_pc`
    // cleanly triggers `EXIT_UNWIND` instead of silently skipping mode verification.
    let (_, default_loaded) =
        compile_loaded_with_opts(b.bytes, &seeds, &[], CompileOptions::default());
    let mut m = Machine::new();
    m.ctx.r[0] = 7;
    m.run(&default_loaded, thumb_caller | 1, 100_000);
    assert_eq!(m.ctx.exit, EXIT_UNWIND);
    assert_eq!(m.ctx.thumb, 0);
    assert_eq!(m.ctx.r[0], 12);
}

#[test]
fn loop_persistent_vfp_and_promoted_gpr_loops_exact() {
    const fn vfp_vldr_s(sd: u32, rn: u32, imm_words: u32) -> u32 {
        let (vd, d) = ((sd >> 1) & 0xF, sd & 1);
        0xED90_0A00 | (d << 22) | (rn << 16) | (vd << 12) | (imm_words & 0xFF)
    }

    let mut b = Builder::new(BASE);
    let loop_fn = b.addr();
    let top = b.addr();
    for reg in 0..16u32 {
        b.arm(vfp_vldr_s(reg, 0, reg)); // vldr.f32 s{reg}, [r0, #{reg * 4}]
    }
    b.arm(vfp_dp(AL, false, 0b0011, false, 0, 0, 6)); // vadd.f32 s0, s0, s6
    b.arm(vfp_dp(AL, false, 0b0011, false, 1, 1, 7)); // vadd.f32 s1, s1, s7
    b.arm(vfp_dp(AL, false, 0b0011, false, 16, 16, 0)); // vadd.f32 s16, s16, s0
    b.arm(vfp_dp(AL, false, 0b0011, false, 17, 17, 1)); // vadd.f32 s17, s17, s1
    b.arm(vfp_dp(AL, false, 0b0011, false, 18, 18, 2)); // vadd.f32 s18, s18, s2
    b.arm(vfp_dp(AL, false, 0b0011, false, 19, 19, 3)); // vadd.f32 s19, s19, s3
    b.arm(vfp_dp(AL, false, 0b0011, false, 16, 16, 8)); // vadd.f32 s16, s16, s8
    b.arm(vfp_dp(AL, false, 0b0011, false, 17, 17, 12)); // vadd.f32 s17, s17, s12
    b.arm(vfp_dp(AL, false, 0b0011, true, 18, 18, 4)); // vsub.f32 s18, s18, s4
    b.arm(vfp_dp(AL, false, 0b0011, true, 19, 19, 5)); // vsub.f32 s19, s19, s5
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 4, 0)); // add r0, r0, #4
    b.arm(dp_reg_imm(AL, OP_CMP, true, 5, 0, 6, LSL, 0)); // cmp r5, r6
    let j_early = b.arm(0);
    b.arm(dp_imm(AL, OP_SUB, true, 5, 5, 1, 0)); // subs r5, r5, #1
    let j_back = b.arm(0);
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 16, 0)); // normal exit: add r0, r0, #16
    b.arm(0xE12F_FF1E); // bx lr
    let early_exit = b.addr();
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 64, 0)); // early exit: add r0, r0, #64
    b.arm(0xE12F_FF1E); // bx lr

    b.patch_arm(j_early, b_cond(EQ, j_early, early_exit));
    b.patch_arm(j_back, b_cond(NE, j_back, top));

    let stream_words: Vec<f32> = (0..32usize)
        .map(|i| (((i % 7) as i32) - 3) as f32 * 0.25)
        .collect();
    let stream_bytes: Vec<u8> = stream_words
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    let bank_lane = |base_reg: usize, lane: usize| -> usize {
        (base_reg & !7) | ((base_reg + lane) & 7)
    };
    let init_vfp = |vfp: &mut [u32; 32]| {
        for (i, slot) in vfp.iter_mut().enumerate().take(24).skip(16) {
            *slot = (((i - 15) as f32) * 0.5).to_bits();
        }
    };
    let simulate = |len: u32, r5_init: u32, r6_stop: u32| -> (u32, u32, [u32; 32]) {
        let mut r0 = HEAP;
        let mut r5 = r5_init;
        let mut vfp = [0u32; 32];
        init_vfp(&mut vfp);
        let apply = |vfp: &mut [u32; 32], sub: bool, vd: usize, vn: usize, vm: usize| {
            let lanes = if vd < 8 { 1 } else { (len + 1) as usize };
            for lane in 0..lanes {
                let d = if vd < 8 { vd } else { bank_lane(vd, lane) };
                let n = if vn < 8 { vn } else { bank_lane(vn, lane) };
                let m = if vm < 8 { vm } else { bank_lane(vm, lane) };
                let a = f32::from_bits(vfp[n]);
                let b = f32::from_bits(vfp[m]);
                vfp[d] = if sub { a - b } else { a + b }.to_bits();
            }
        };
        loop {
            let base_word = ((r0 - HEAP) / 4) as usize;
            for (reg, slot) in vfp.iter_mut().enumerate().take(16) {
                *slot = stream_words[base_word + reg].to_bits();
            }
            apply(&mut vfp, false, 0, 0, 6);
            apply(&mut vfp, false, 1, 1, 7);
            apply(&mut vfp, false, 16, 16, 0);
            apply(&mut vfp, false, 17, 17, 1);
            apply(&mut vfp, false, 18, 18, 2);
            apply(&mut vfp, false, 19, 19, 3);
            apply(&mut vfp, false, 16, 16, 8);
            apply(&mut vfp, false, 17, 17, 12);
            apply(&mut vfp, true, 18, 18, 4);
            apply(&mut vfp, true, 19, 19, 5);
            r0 = r0.wrapping_add(4);
            if r5 == r6_stop {
                r0 = r0.wrapping_add(64);
                break;
            }
            r5 = r5.wrapping_sub(1);
            if r5 == 0 {
                r0 = r0.wrapping_add(16);
                break;
            }
        }
        (r0, r5, vfp)
    };

    let seeds = [(loop_fn, SeedSource::Entry)];
    let cases = [
        ("normal", 5u32, 99u32),
        ("early", 5u32, 3u32),
    ];

    #[cfg(target_pointer_width = "64")]
    {
        let (_, turbo_loaded) = compile_loaded_with_opts(
            b.bytes.clone(),
            &seeds,
            &[],
            CompileOptions::turbo_fastmem(None),
        );
        let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb failed");
        arena.map_ram(HEAP, HEAP_SIZE).expect("map heap failed");
        arena.map_ram(STACK_BASE, STACK_SIZE).expect("map stack failed");
        arena.write_slice(HEAP, &stream_bytes).expect("write_slice failed");

        for (label, r5_init, r6_stop) in cases {
            let (exp_r0, exp_r5, exp_vfp) = simulate(0, r5_init, r6_stop);
            let mut m = Machine::new();
            m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
            m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
            m.ctx.r[0] = HEAP;
            m.ctx.r[5] = r5_init;
            m.ctx.r[6] = r6_stop;
            init_vfp(&mut m.vfp);
            *m.fpscr = 0;
            m.run(&turbo_loaded, loop_fn, 100_000);
            assert_eq!(m.ctx.exit, EXIT_NONE, "turbo/{label}");
            assert_eq!(m.ctx.r[0], exp_r0, "turbo/{label} r0");
            assert_eq!(m.ctx.r[5], exp_r5, "turbo/{label} r5");
            for (reg, &exp) in exp_vfp.iter().enumerate().take(24) {
                assert_eq!(
                    m.vfp[reg], exp,
                    "turbo/{label} s{reg}: got 0x{:08X}, expected 0x{:08X}",
                    m.vfp[reg], exp
                );
            }
            assert_eq!((m.host.slow_reads, m.host.slow_writes), (0, 0), "turbo/{label}");
        }
    }

    let (_, default_loaded) =
        compile_loaded_with_opts(b.bytes, &seeds, &[], CompileOptions::default());
    for len in [0u32, 3u32] {
        for (label, r5_init, r6_stop) in cases {
            let (exp_r0, exp_r5, exp_vfp) = simulate(len, r5_init, r6_stop);
            let mut m = Machine::new();
            m.host.heap[..stream_bytes.len()].copy_from_slice(&stream_bytes);
            m.ctx.r[0] = HEAP;
            m.ctx.r[5] = r5_init;
            m.ctx.r[6] = r6_stop;
            init_vfp(&mut m.vfp);
            *m.fpscr = len << 16; // STRIDE = 1
            m.run(&default_loaded, loop_fn, 100_000);
            assert_eq!(m.ctx.exit, EXIT_NONE, "default/len={len}/{label}");
            assert_eq!(m.ctx.r[15], RETURN, "default/len={len}/{label}");
            assert_eq!(m.ctx.r[0], exp_r0, "default/len={len}/{label} r0");
            assert_eq!(m.ctx.r[5], exp_r5, "default/len={len}/{label} r5");
            for (reg, &exp) in exp_vfp.iter().enumerate().take(24) {
                assert_eq!(
                    m.vfp[reg], exp,
                    "default/len={len}/{label} s{reg}: got 0x{:08X}, expected 0x{:08X}",
                    m.vfp[reg], exp
                );
            }
        }
    }
}

#[test]
fn arm32_init_and_enter_exec_zero_copy() {
    let mut b = Builder::new(BASE);
    let arm_fn = b.addr();
    // add r0, r0, r1; bx lr
    b.arm(0xE080_0001);
    b.arm(0xE12F_FF1E);

    let thumb_fn = b.addr();
    // Thumb: adds r0, r0, #5; bx lr
    b.thumb(0x3005);
    b.thumb(0x4770);
    b.align4();

    let (_, loaded) = compile_loaded(
        b.bytes,
        &[
            (arm_fn, SeedSource::Entry),
            (thumb_fn | 1, SeedSource::Entry),
        ],
        &[],
    );
    let loaded = loaded.with_plugin_state(PluginState([0xCAFE, 0, 0, 0]));
    let mut m = Machine::new();
    m.ctx.r[0] = 10;
    m.ctx.r[1] = 32;
    m.ctx.r[14] = RETURN;
    let mut ec = loaded.init_arm32_exec(m.ctx);
    assert!(unsafe { loaded.enter_exec(&mut ec, arm_fn) });
    assert_eq!(ec.ctx.exit, EXIT_NONE);
    assert_eq!(ec.ctx.r[0], 42);
    assert_eq!(ec.plugin_state.0[0], 0xCAFE);

    // Second zero-copy call into Thumb entry reuses `ec`.
    ec.ctx.r[14] = RETURN;
    ec.ctx.budget = 10_000;
    assert!(unsafe { loaded.enter_exec(&mut ec, thumb_fn | 1) });
    assert_eq!(ec.ctx.exit, EXIT_NONE);
    assert_eq!(ec.ctx.r[0], 47);

    // Unmapped entry returns false without touching r[0].
    assert!(!unsafe { loaded.enter_exec(&mut ec, 0x00F0_0000) });
    assert_eq!(ec.ctx.r[0], 47);
}

#[cfg(target_pointer_width = "64")]
static FAULT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_pointer_width = "64")]
#[test]
fn arm32_fault_fastmem_mmio_straddle_cache_and_concurrent() {
    use quench::CACHE_FLAG_FASTMEM_FAULT;
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let mut b = Builder::new(BASE);
    let entry = b.addr();
    // r0 = RAM base (HEAP), r1 = MMIO base (SLOW_BASE), r2 = straddle addr (page_end - 2)
    // Preserve live NZCV across faulting accesses: compare 10 vs 10 -> Z=1, C=1, N=0, V=0.
    b.arm(dp_imm(AL, OP_CMP, true, 12, 0, 0, 0)); // r12 initialized to 0 -> Z=1, C=1
    // Scalar MMIO loads (unsigned + signed W8/W16/W32) & stores.
    b.arm(0xE5D1_3000); // ldrb  r3, [r1, #0]
    b.arm(0xE1D1_40D1); // ldrsb r4, [r1, #1]
    b.arm(0xE1D1_50B2); // ldrh  r5, [r1, #2]
    b.arm(0xE1D1_60F4); // ldrsh r6, [r1, #4]
    b.arm(0xE591_7008); // ldr   r7, [r1, #8]
    b.arm(0xE5C1_3020); // strb  r3, [r1, #0x20]
    b.arm(0xE1C1_52B2); // strh  r5, [r1, #0x22]
    b.arm(0xE581_7024); // str   r7, [r1, #0x24]
    // W64 ldrd/strd on MMIO (r8,r9).
    b.arm(0xE1C1_80DC); // ldrd  r8, [r1, #0x0C]
    b.arm(0xE1C1_82F8); // strd  r8, [r1, #0x28]
    // VFP f32/f64 loads & stores on MMIO.
    b.arm(0xED91_0A05); // vldr  s0, [r1, #0x14]
    b.arm(0xED81_0A0C); // vstr  s0, [r1, #0x30]
    b.arm(0xED91_1B06); // vldr  d1, [r1, #0x18]
    b.arm(0xED81_1B0E); // vstr  d1, [r1, #0x38]
    // RAM write/read (zero slow calls).
    b.arm(0xE580_7000); // str   r7, [r0, #0]
    b.arm(0xE590_B000); // ldr   r11, [r0, #0]
    // Page-straddling W32 load from mapped RAM -> unmapped page (`r2 = HEAP + PAGE_SIZE - 2`).
    b.arm(0xE592_A000); // ldr   r10, [r2, #0]
    // Verify NZCV (Z=1, C=1) survived every single fault!
    b.arm(dp_imm(EQ, OP_MOV, false, 0, 12, 0xAA, 0)); // moveq r12, #0xAA
    b.arm(dp_imm(AL, OP_ADC, false, 12, 12, 0, 0));    // adc   r12, r12, #0 -> 0xAB
    b.arm(0xE12F_FF1E); // bx lr

    let opts = CompileOptions::fault_fastmem();
    assert_eq!(
        opts.cache_flags(),
        CACHE_FLAG_FASTMEM | CACHE_FLAG_FASTMEM_FAULT
    );
    let (image, loaded) = compile_loaded_with_opts(
        b.bytes,
        &[(entry, SeedSource::Entry)],
        &[],
        opts,
    );
    assert!(!image.fault_entries.is_empty(), "FaultFastmem must emit fault entries");

    // QUENCH01 disk cache roundtrip preserves fault table and executes identically.
    let mut cache_bytes = Vec::new();
    image.write_to(&mut cache_bytes).expect("write FaultFastmem cache");
    let reloaded = LoadedModule::read_exec(Cursor::new(&cache_bytes))
        .expect("reload FaultFastmem cache");
    assert_eq!(reloaded.flags(), CACHE_FLAG_FASTMEM | CACHE_FLAG_FASTMEM_FAULT);

    // Reject invalid flag combination FASTMEM_FAULT | FASTMEM_MASKED.
    let mut bad_flags = cache_bytes.clone();
    let bad = CACHE_FLAG_FASTMEM | CACHE_FLAG_FASTMEM_MASKED | CACHE_FLAG_FASTMEM_FAULT;
    bad_flags[14..16].copy_from_slice(&bad.to_le_bytes());
    assert!(LoadedModule::read_exec(Cursor::new(&bad_flags)).is_err());

    // Reject corrupt unsorted fault table inside QUENCH01 payload.
    if image.fault_entries.len() >= 2 {
        let meta_end = 56 // header: 8 magic + 4 ver + 2 arch + 2 flags + 8 pid + 8 hash + 4 enter + 4 code + 5*4 counts
            + image.entries.len() * 12
            + image.override_keys.len() * 4
            + image.origins.pieces.len() * 16
            + image.origins.functions.len() * 12
            + image.origins.runs.len() * 8;
        let mut unsorted = cache_bytes.clone();
        let e0_off = meta_end + 4;
        let e1_off = e0_off + 8;
        let mut e0 = [0u8; 8];
        let mut e1 = [0u8; 8];
        e0.copy_from_slice(&unsorted[e0_off..e0_off + 8]);
        e1.copy_from_slice(&unsorted[e1_off..e1_off + 8]);
        unsorted[e0_off..e0_off + 8].copy_from_slice(&e1);
        unsorted[e1_off..e1_off + 8].copy_from_slice(&e0);
        assert!(LoadedModule::read_exec(Cursor::new(&unsorted)).is_err());
    }

    let run_check = move |module: &LoadedModule| {
        let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
        // Map ONLY page 0 of HEAP so HEAP + PAGE_SIZE - 2 straddles into PROT_NONE.
        arena.map_ram(HEAP, PAGE_SIZE).expect("map 1 heap page");
        arena.write_slice(HEAP + PAGE_SIZE as u32 - 2, &[0x34, 0x12]).unwrap();

        let mut m = Machine::new();
        m.host.heap[PAGE_SIZE - 2..PAGE_SIZE].copy_from_slice(&[0x34, 0x12]);
        m.host.slow[0] = 0xFE; // lb = 0xFE
        m.host.slow[1] = 0x85; // lsb = -123 (0xFFFF_FF85)
        m.host.slow[2..4].copy_from_slice(&0xBEEFu16.to_le_bytes());
        m.host.slow[4..6].copy_from_slice(&(-1234i16).to_le_bytes());
        m.host.slow[8..12].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        m.host.slow[12..20].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        m.host.slow[20..24].copy_from_slice(&3.5f32.to_bits().to_le_bytes());
        m.host.slow[24..32].copy_from_slice(&(-7.25f64).to_bits().to_le_bytes());

        m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.r[0] = HEAP;
        m.ctx.r[1] = SLOW_BASE;
        m.ctx.r[2] = HEAP + PAGE_SIZE as u32 - 2;
        m.ctx.r[12] = 0;
        m.run(module, entry, 100_000);

        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[3], 0xFE);
        assert_eq!(m.ctx.r[4], (-123i32) as u32);
        assert_eq!(m.ctx.r[5], 0xBEEF);
        assert_eq!(m.ctx.r[6], (-1234i32) as u32);
        assert_eq!(m.ctx.r[7], 0x1234_5678);
        assert_eq!(m.ctx.r[8], 0x0506_0708);
        assert_eq!(m.ctx.r[9], 0x0102_0304);
        assert_eq!(m.vfp[0], 3.5f32.to_bits());
        assert_eq!(
            (m.vfp[2] as u64) | ((m.vfp[3] as u64) << 32),
            (-7.25f64).to_bits()
        );
        assert_eq!(m.ctx.r[11], 0x1234_5678);
        // Straddling read at HEAP + PAGE_SIZE - 2 must return exact bytes [0x34, 0x12, 0x00, 0x00]
        // (proving cold stub received original unaligned guest_addr, NOT si_addr on next page!).
        assert_eq!(m.ctx.r[10], 0x0000_1234);
        assert_eq!(m.ctx.r[12], 0xAB, "NZCV flags must survive faults");
        assert_eq!(m.host.slow[0x20], 0xFE);
        assert_eq!(&m.host.slow[0x22..0x24], &0xBEEFu16.to_le_bytes());
        assert_eq!(&m.host.slow[0x24..0x28], &0x1234_5678u32.to_le_bytes());
        assert_eq!(
            &m.host.slow[0x28..0x30],
            &0x0102_0304_0506_0708u64.to_le_bytes()
        );
        assert_eq!(&m.host.slow[0x30..0x34], &3.5f32.to_bits().to_le_bytes());
        assert_eq!(&m.host.slow[0x38..0x40], &(-7.25f64).to_bits().to_le_bytes());
        assert!(m.host.slow_reads >= 9);
        assert!(m.host.slow_writes >= 7);
    };

    run_check(&loaded);
    run_check(&reloaded);

    // Concurrent two-thread execution with independent arenas and fault regions.
    let cache_a = cache_bytes.clone();
    let cache_b = cache_bytes;
    let h1 = std::thread::spawn(move || {
        let mod_a = LoadedModule::read_exec(Cursor::new(&cache_a)).unwrap();
        for _ in 0..4 {
            run_check(&mod_a);
        }
    });
    let h2 = std::thread::spawn(move || {
        let mod_b = LoadedModule::read_exec(Cursor::new(&cache_b)).unwrap();
        for _ in 0..4 {
            run_check(&mod_b);
        }
    });
    h1.join().expect("thread 1 panicked");
    h2.join().expect("thread 2 panicked");
}

#[cfg(target_pointer_width = "64")]
#[test]
fn arm32_fault_fastmem_backpatch_loop_and_concurrent() {
    use quench::fault_stats;
    use std::io::Cursor;
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // r0 = iteration count, r1 = SLOW_BASE, r2 = accumulator.
    let mut b = Builder::new(BASE);
    let entry = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 2, 0, 0)); // mov r2, #0
    let loop_top = b.addr();
    b.arm(0xE591_3000); // ldr r3, [r1, #0]
    b.arm(dp_reg_imm(AL, OP_ADD, false, 2, 2, 3, LSL, 0)); // add r2, r2, r3
    b.arm(0xE581_2004); // str r2, [r1, #4]
    b.arm(0xED91_0A02); // vldr s0, [r1, #8]
    b.arm(0xED81_0A03); // vstr s0, [r1, #12]
    b.arm(dp_imm(AL, OP_SUB, true, 0, 0, 1, 0)); // subs r0, r0, #1
    let j_back = b.arm(0);
    b.patch_arm(j_back, b_cond(NE, j_back, loop_top));
    b.arm(0xE12F_FF1E); // bx lr

    let (_image, loaded) = compile_loaded_with_opts(
        b.bytes,
        &[(entry, SeedSource::Entry)],
        &[],
        CompileOptions::fault_fastmem(),
    );

    let run_iters = |module: &LoadedModule, iters: u32| -> u32 {
        let arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
        let mut m = Machine::new();
        m.host.slow[0..4].copy_from_slice(&7u32.to_le_bytes());
        m.host.slow[8..12].copy_from_slice(&1.5f32.to_bits().to_le_bytes());
        m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
        m.ctx.r[0] = iters;
        m.ctx.r[1] = SLOW_BASE;
        m.run(module, entry, 1_000_000);
        assert_eq!(m.ctx.exit, EXIT_NONE);
        assert_eq!(m.ctx.r[2], iters * 7);
        assert_eq!(&m.host.slow[4..8], &(iters * 7).to_le_bytes());
        assert_eq!(&m.host.slow[12..16], &1.5f32.to_bits().to_le_bytes());
        assert_eq!(m.host.slow_reads, iters as u64 * 2);
        assert_eq!(m.host.slow_writes, iters as u64 * 2);
        m.ctx.r[2]
    };

    let before = fault_stats();
    // 100 iterations x 4 MMIO sites = 400 accesses; each site backpatches on fault #4.
    run_iters(&loaded, 100);
    let mid = fault_stats();
    assert!(
        mid.handled_faults > before.handled_faults,
        "expected initial FaultFastmem signals: {before:?} -> {mid:?}"
    );
    assert!(
        mid.backpatched_sites > before.backpatched_sites,
        "expected hot MMIO sites to be backpatched: {before:?} -> {mid:?}"
    );

    // Next 1,000 iterations = 4,000 MMIO accesses; all 4 sites are now direct branches.
    run_iters(&loaded, 1_000);
    let after = fault_stats();
    let delta = after.handled_faults - mid.handled_faults;
    assert_eq!(
        delta, 0,
        "expected 0 additional signals across 4,000 backpatched MMIO accesses, got {delta}"
    );

    // Concurrent 4-thread stress loading and backpatching from the same cache image.
    let (img2, _m2) = compile_loaded_with_opts(
        {
            let mut b2 = Builder::new(BASE);
            b2.arm(dp_imm(AL, OP_MOV, false, 0, 2, 0, 0));
            let lt = b2.addr();
            b2.arm(0xE591_3000);
            b2.arm(dp_reg_imm(AL, OP_ADD, false, 2, 2, 3, LSL, 0));
            b2.arm(0xE581_2004);
            b2.arm(dp_imm(AL, OP_SUB, true, 0, 0, 1, 0));
            let jb = b2.arm(0);
            b2.patch_arm(jb, b_cond(NE, jb, lt));
            b2.arm(0xE12F_FF1E);
            b2.bytes
        },
        &[(BASE, SeedSource::Entry)],
        &[],
        CompileOptions::fault_fastmem(),
    );
    let mut cache_bytes = Vec::new();
    img2.write_to(&mut cache_bytes).expect("write_to");
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let bytes = cache_bytes.clone();
            std::thread::spawn(move || {
                let loaded_t = LoadedModule::read_exec(Cursor::new(&bytes)).expect("read_exec");
                let arena = FastmemArena::new_4gb().unwrap();
                let mut m = Machine::new();
                m.host.slow[0..4].copy_from_slice(&3u32.to_le_bytes());
                m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
                m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
                m.ctx.r[0] = 200;
                m.ctx.r[1] = SLOW_BASE;
                m.run(&loaded_t, BASE, 1_000_000);
                assert_eq!(m.ctx.exit, EXIT_NONE);
                assert_eq!(m.ctx.r[2], 600);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("concurrent backpatch thread panicked");
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn arm32_fault_fastmem_mixed_ram_and_mmio_ranges() {
    use quench::fault_stats;
    let _fault_guard = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    const RAM_BASE: u32 = 0x2000_0000;
    const RAM_SIZE: usize = 0x1_0000;

    // r0 = src, r1 = dst, r2 = iterations; loops over the exact same load/store sites.
    let mut b = Builder::new(BASE);
    let entry = b.addr();
    let loop_top = b.addr();
    b.arm(0xE5D0_3000); // ldrb r3, [r0, #0]
    b.arm(0xE1D0_40B0); // ldrh r4, [r0, #0]
    b.arm(0xE590_5000); // ldr  r5, [r0, #0]
    b.arm(0xE5C1_3000); // strb r3, [r1, #0]
    b.arm(0xE1C1_40B0); // strh r4, [r1, #0]
    b.arm(0xE581_5000); // str  r5, [r1, #0]
    b.arm(dp_imm(AL, OP_SUB, true, 2, 2, 1, 0)); // subs r2, r2, #1
    let j_back = b.arm(0);
    b.patch_arm(j_back, b_cond(NE, j_back, loop_top));
    b.arm(0xE12F_FF1E); // bx lr

    let (_image, mut loaded) = compile_loaded_with_opts(
        b.bytes,
        &[(entry, SeedSource::Entry)],
        &[],
        CompileOptions::fault_fastmem(),
    );
    let mut arena = FastmemArena::new_4gb().expect("FastmemArena::new_4gb");
    arena.map_ram(RAM_BASE, RAM_SIZE).expect("map_ram");
    loaded.set_fastmem_ram_ranges(&arena.ram_ranges());

    let mut m = Machine::new();
    m.ctx.read_pages = arena.base_ptr() as *const *mut u8;
    m.ctx.write_pages = arena.base_ptr() as *const *mut u8;
    m.host.slow[0..4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
    arena.write_slice(RAM_BASE, &0xA1B2_C3D4u32.to_le_bytes()).unwrap();

    // 1. Trigger backpatch on all 6 sites via MMIO.
    let before = fault_stats();
    m.ctx.r[0] = SLOW_BASE;
    m.ctx.r[1] = SLOW_BASE + 4;
    m.ctx.r[2] = 16;
    m.run(&loaded, entry, 1_000_000);
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!((m.ctx.r[3], m.ctx.r[4], m.ctx.r[5]), (0x44, 0x3344, 0x1122_3344));
    assert_eq!(m.host.slow_reads, 48);
    assert_eq!(m.host.slow_writes, 48);
    let mid = fault_stats();
    assert!(mid.handled_faults > before.handled_faults);
    assert!(mid.backpatched_sites > before.backpatched_sites);

    // 2. Run 500 RAM iterations through the backpatched sites: 0 signals AND 0 host FFI calls.
    m.host.slow_reads = 0;
    m.host.slow_writes = 0;
    m.ctx.r[0] = RAM_BASE;
    m.ctx.r[1] = RAM_BASE + 16;
    m.ctx.r[2] = 500;
    m.run(&loaded, entry, 1_000_000);
    let after = fault_stats();
    assert_eq!(m.ctx.exit, EXIT_NONE);
    assert_eq!((m.ctx.r[3], m.ctx.r[4], m.ctx.r[5]), (0xD4, 0xC3D4, 0xA1B2_C3D4));
    assert_eq!(after.handled_faults - mid.handled_faults, 0);
    assert_eq!(m.host.slow_reads, 0);
    assert_eq!(m.host.slow_writes, 0);
    let mut out = [0u8; 4];
    arena.read_slice(RAM_BASE + 16, &mut out).unwrap();
    assert_eq!(u32::from_le_bytes(out), 0xA1B2_C3D4);

    // 3. Boundary: end-4 hits RAM (0 host calls), end-3 falls back to host FFI for W32.
    let end_m4 = RAM_BASE + (RAM_SIZE as u32) - 4;
    arena.write_slice(end_m4, &0x5566_7788u32.to_le_bytes()).unwrap();
    m.host.slow_reads = 0;
    m.host.slow_writes = 0;
    m.ctx.r[0] = end_m4;
    m.ctx.r[1] = RAM_BASE + 32;
    m.ctx.r[2] = 1;
    m.run(&loaded, entry, 1_000_000);
    assert_eq!((m.ctx.r[3], m.ctx.r[4], m.ctx.r[5]), (0x88, 0x7788, 0x5566_7788));
    assert_eq!(m.host.slow_reads, 0);
    assert_eq!(m.host.slow_writes, 0);

    let end_m3 = RAM_BASE + (RAM_SIZE as u32) - 3;
    m.host.slow_reads = 0;
    m.host.slow_writes = 0;
    m.ctx.r[0] = end_m3;
    m.ctx.r[1] = RAM_BASE + 32;
    m.ctx.r[2] = 1;
    m.run(&loaded, entry, 1_000_000);
    assert_eq!((m.ctx.r[3], m.ctx.r[4]), (0x77, 0x6677));
    assert_eq!(m.host.slow_reads, 1);
    assert_eq!(m.host.slow_writes, 0);
}
