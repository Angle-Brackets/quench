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
    ExecContext, LoadedModule, PluginState, EXIT_BUDGET, EXIT_NONE, EXIT_SVC, EXIT_UNWIND,
};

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
const LSL: u32 = 0;
const ROR: u32 = 3;
const OP_SUB: u32 = 2;
const OP_ADD: u32 = 4;
const OP_ADC: u32 = 5;
const OP_SBC: u32 = 6;
const OP_TST: u32 = 8;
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

fn compile_loaded(bytes: Vec<u8>, seeds: &[(u32, SeedSource)], overrides: &[u32]) -> (quench::CompiledImage, LoadedModule) {
    let program = Program::new(Segment::new(BASE, bytes), seeds.to_vec());
    let opts = CompileOptions {
        fold_text_literals: true,
        emit_vfp_vectors: true,
        ..CompileOptions::default()
    };
    let image = compile_program(1, 2, &program, overrides, opts, |_, _| {});
    let bytes_for_load = quench::CompiledImage {
        guest_arch: image.guest_arch,
        host_arch: image.host_arch,
        program_id: image.program_id,
        text_hash: image.text_hash,
        enter_offset: image.enter_offset,
        code: image.code.clone(),
        entries: image.entries.clone(),
        origins: image.origins.clone(),
        override_keys: image.override_keys.clone(),
    };
    let loaded = bytes_for_load.into_loaded_exec().expect("into_loaded_exec failed");
    (image, loaded)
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
