//! Static AArch64 machine-code disassembly & ABI invariant auditor for `quench`.
//!
//! Runs on any host (including `x86_64`) by targeting `HostArch::AArch64` and
//! checking 4-byte alignment, direct PC-relative branch bounds, and — when
//! `aarch64-linux-gnu-objdump` or `objdump` (on native AArch64) is installed —
//! verifying zero invalid encodings and zero references to platform-reserved
//! register `x18`/`w18`.

use std::process::Command;

use quench::binary::{Program, SeedSource, Segment};
use quench::{
    compile_ppc32_program, compile_program, CompileOptions, CompiledImage, GuestArch, HostArch,
    MemoryMode,
};

const BASE: u32 = 0x0010_0000;
const AL: u32 = 0xE;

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
    0xFA00_0000 | (h << 24) | (((diff >> 2) as u32) & 0x00FF_FFFF)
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
    fn thumb(&mut self, hw: u16) -> u32 {
        let a = self.addr();
        self.bytes.extend_from_slice(&hw.to_le_bytes());
        a
    }
    fn patch_arm(&mut self, addr: u32, w: u32) {
        let off = (addr - self.base) as usize;
        self.bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
}

fn sign_ext_i64(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as u64) << shift) as i64 >> shift
}

fn verify_a64_structure(image: &CompiledImage) {
    verify_a64_structure_for(image, GuestArch::Arm32);
}

fn verify_a64_structure_for(image: &CompiledImage, expected_guest: GuestArch) {
    assert_eq!(image.guest_arch, expected_guest);
    assert_eq!(image.host_arch, HostArch::AArch64);
    let code = image.code_bytes();
    assert!(!code.is_empty());
    assert!(
        code.len().is_multiple_of(4),
        "AArch64 code length {} not 4-byte aligned",
        code.len()
    );
    assert!(
        image.enter_offset.is_multiple_of(4) && (image.enter_offset as usize) < code.len(),
        "invalid AArch64 enter_offset {}",
        image.enter_offset
    );
    for &(key, off) in &image.entries {
        assert!(
            off.is_multiple_of(4) && (off as usize) < code.len(),
            "entry 0x{key:08X} offset {off} invalid for code len {}",
            code.len()
        );
    }

    let words = code.len() / 4;
    for wi in 0..words {
        let off = wi * 4;
        let insn = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
        let rel_words: Option<i64> = if (insn & 0x7C00_0000) == 0x1400_0000 {
            // B / BL imm26
            Some(sign_ext_i64(insn & 0x03FF_FFFF, 26))
        } else if (insn & 0xFF00_0010) == 0x5400_0000 {
            // B.cond imm19
            Some(sign_ext_i64((insn >> 5) & 0x7_FFFF, 19))
        } else if (insn & 0x7E00_0000) == 0x3400_0000 {
            // CBZ / CBNZ imm19
            Some(sign_ext_i64((insn >> 5) & 0x7_FFFF, 19))
        } else if (insn & 0x7E00_0000) == 0x3600_0000 {
            // TBZ / TBNZ imm14
            Some(sign_ext_i64((insn >> 5) & 0x3FFF, 14))
        } else {
            None
        };
        if let Some(delta) = rel_words {
            let target = wi as i64 + delta;
            assert!(
                target >= 0 && (target as usize) < words,
                "AArch64 branch at word {wi} (0x{off:06X}, insn=0x{insn:08X}) targets out-of-bounds word {target} (len={words})"
            );
        }
    }
}

fn find_a64_objdump() -> Option<String> {
    let mut candidates = vec!["aarch64-linux-gnu-objdump"];
    if cfg!(target_arch = "aarch64") {
        candidates.push("objdump");
    }
    for bin in candidates {
        if Command::new(bin)
            .arg("--version")
            .output()
            .is_ok_and(|o| {
                o.status.success()
                    && String::from_utf8_lossy(&o.stdout).contains("GNU")
            })
        {
            return Some(bin.to_owned());
        }
    }
    None
}

fn line_uses_reg18(operands: &str) -> bool {
    let bytes = operands.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if (bytes[i] == b'x' || bytes[i] == b'w')
            && i + 2 < bytes.len()
            && bytes[i + 1] == b'1'
            && bytes[i + 2] == b'8'
        {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            let next_ok = i + 3 == bytes.len() || !bytes[i + 3].is_ascii_alphanumeric();
            if prev_ok && next_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn verify_a64_objdump(label: &str, image: &CompiledImage, objdump: &str) {
    let path = std::env::temp_dir().join(format!(
        "quench_audit_a64_{}_{label}.bin",
        std::process::id()
    ));
    std::fs::write(&path, image.code_bytes()).expect("write temp A64 binary");
    let output = Command::new(objdump)
        .args(["-D", "-b", "binary", "-m", "aarch64"])
        .arg(&path)
        .output()
        .expect("run aarch64 objdump");
    let _ = std::fs::remove_file(&path);
    assert!(
        output.status.success(),
        "{objdump} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut decoded_lines = 0usize;
    for line in stdout.lines() {
        let Some((addr_part, rest)) = line.split_once(':') else {
            continue;
        };
        if !addr_part.trim().chars().all(|c| c.is_ascii_hexdigit()) || addr_part.trim().is_empty() {
            continue;
        }
        decoded_lines += 1;
        let trimmed = rest.trim();
        assert!(
            !trimmed.contains(".inst") && !trimmed.contains("undefined"),
            "[{label}] invalid AArch64 encoding at {line}"
        );
        if let Some((_, disasm)) = trimmed.split_once('\t') {
            assert!(
                !line_uses_reg18(disasm),
                "[{label}] forbidden platform-reserved register x18/w18 used at {line}"
            );
        }
    }
    assert_eq!(
        decoded_lines,
        image.code_bytes().len() / 4,
        "[{label}] objdump decoded {decoded_lines} instructions, expected {}",
        image.code_bytes().len() / 4
    );
}

#[test]
fn audit_synthetic_a64_images_structure_and_objdump() {
    let mut b = Builder::new(BASE);

    let arm_entry = b.addr();
    b.arm(0xE92D_4070); // push {r4, r5, r6, lr}
    let j_loop = b.arm(0xE590_4000); // ldr r4, [r0]
    b.arm(0xE580_4004); // str r4, [r0, #4]
    b.arm(0xE12F_FF31); // blx r1
    let j_bl_ovr = b.arm(0);
    let j_blx_t = b.arm(0);
    b.arm(0xE252_2001); // subs r2, r2, #1
    b.arm(b_cond(1, b.addr(), j_loop)); // bne loop
    b.arm(0xE8BD_8070); // pop {r4, r5, r6, pc}

    let vfp_fn = b.addr();
    b.arm(0xEE30_2A01); // vadd.f32 s4, s0, s1
    b.arm(0xEE22_2A03); // vmul.f32 s4, s4, s3
    b.arm(0xEE00_2A01); // vmla.f32 s4, s0, s1
    b.arm(0xEE00_2A41); // vmls.f32 s4, s0, s1
    b.arm(0xEE10_2A01); // vnmls.f32 s4, s0, s1
    b.arm(0xEE10_2A41); // vnmla.f32 s4, s0, s1
    b.arm(0xE100_4051); // qadd r4, r1, r0
    b.arm(0xE784_F110); // usad8 r4, r0, r1
    b.arm(0xE104_0182); // smlabb r4, r2, r1, r0
    b.arm(0xE3B0_5000); // movs r5, #0
    b.arm(0xE023_36A3); // eor r3, r3, r3, lsr #13
    b.arm(0xE1A0_6314); // lsl r6, r4, r3
    b.arm(0xE494_6004); // ldr r6, [r4], #4
    b.arm(0xEEB1_2AC2); // vsqrt.f32 s4, s2
    b.arm(0xEEB4_2A40); // vcmp.f32 s4, s0
    b.arm(0xEEF1_FA10); // vmrs apsr_nzcv, fpscr
    b.arm(0xEEBD_3A42); // vcvt.s32.f32 s6, s4
    b.arm(0xEE13_0A10); // vmov r0, s6
    b.arm(0xEF00_002A); // svc #0x2A
    b.arm(0xE7F0_00F0); // udf
    b.arm(0xE12F_FF1E); // bx lr

    let arm_ovr = b.addr();
    b.arm(0xE280_0007); // add r0, r0, #7
    b.arm(0xE12F_FF1E); // bx lr

    let thumb_fn = b.addr();
    b.thumb(0xB510); // push {r4, lr}
    b.thumb(0x3005); // adds r0, #5
    b.thumb(0x4798); // blx r3
    b.thumb(0xBD10); // pop {r4, pc}
    b.align4();

    let thumb_ovr = b.addr();
    b.thumb(0x3009); // adds r0, #9
    b.thumb(0x4770); // bx lr
    b.align4();

    b.patch_arm(j_bl_ovr, bl_cond(AL, j_bl_ovr, arm_ovr));
    b.patch_arm(j_blx_t, blx_thumb(j_blx_t, thumb_fn));

    let program = Program {
        text: Segment::new(BASE, b.bytes),
        seeds: vec![
            (arm_entry, SeedSource::Entry),
            (vfp_fn, SeedSource::Pointer),
            (arm_ovr, SeedSource::Override),
            (thumb_fn | 1, SeedSource::Call),
            (thumb_ovr | 1, SeedSource::Override),
        ],
        slots: None,
        yield_pcs: Vec::new(),
    };
    let overrides = [arm_ovr, thumb_ovr | 1];
    let objdump = find_a64_objdump();
    if objdump.is_none() {
        eprintln!("note: aarch64 objdump not found; running structural audit only");
    }

    let configs = [
        (
            "default",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                ..CompileOptions::default()
            },
        ),
        (
            "fastmem_unmasked",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                memory_mode: MemoryMode::Fastmem { mask: None },
                ..CompileOptions::default()
            },
        ),
        (
            "fastmem_masked",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                memory_mode: MemoryMode::Fastmem {
                    mask: Some(0x00FF_FFFF),
                },
                ..CompileOptions::default()
            },
        ),
        (
            "turbo_no_stale",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                ..CompileOptions::turbo_fastmem(None)
            },
        ),
    ];

    for (label, opts) in configs {
        let image = compile_program(0xCAFE_BABE, 0x1234_5678, &program, &overrides, opts, |_, _| {});
        assert_eq!(image.flags, opts.cache_flags(), "{label} flags");
        verify_a64_structure(&image);
        if let Some(ref bin) = objdump {
            verify_a64_objdump(label, &image, bin);
        }
    }
}

#[test]
fn audit_ir_a64_default_and_turbo_and_objdump() {
    let mut b = Builder::new(BASE);

    let arm_entry = b.addr();
    b.arm(0xE92D_4070); // push {r4, r5, r6, lr}
    let j_loop = b.arm(0xE590_4000); // ldr r4, [r0]
    b.arm(0xE580_4004); // str r4, [r0, #4]
    // 8-word read/write page_group bursts + negative offsets.
    for i in 0..8u32 {
        b.arm(0xE590_0000 | ((4 + (i & 3)) << 12) | (i * 4));
    }
    for i in 0..8u32 {
        b.arm(0xE581_0000 | ((4 + (i & 3)) << 12) | (i * 4));
    }
    b.arm(0xE510_4008); // ldr r4, [r0, #-8]
    b.arm(0xE501_4004); // str r4, [r1, #-4]
    b.arm(0xE12F_FF31); // blx r1
    let j_bl_ovr = b.arm(0);
    let j_blx_t = b.arm(0);
    b.arm(0xE252_2001); // subs r2, r2, #1
    b.arm(b_cond(1, b.addr(), j_loop)); // bne loop
    b.arm(0xE8BD_8070); // pop {r4, r5, r6, pc}

    let upper_loop = b.addr();
    b.arm(0xE3A0_5010); // mov r5, #16
    let uhdr = b.arm(0xE496_7004); // ldr r7, [r6], #4
    b.arm(0xE088_8087); // add r8, r8, r7, lsl #1
    b.arm(0xE029_91E8); // eor r9, r9, r8, ror #3
    b.arm(0xE08A_A2A9); // add r10, r10, r9, lsr #5
    b.arm(0xE08B_B00A); // add r11, r11, r10
    b.arm(0xE255_5001); // subs r5, r5, #1
    b.arm(b_cond(1, b.addr(), uhdr)); // bne uhdr
    b.arm(0xE12F_FF1E); // bx lr

    let vfp_fn = b.addr();
    b.arm(0xEE30_2A01); // vadd.f32 s4, s0, s1
    b.arm(0xEE22_2A03); // vmul.f32 s4, s4, s3
    b.arm(0xEE00_2A01); // vmla.f32 s4, s0, s1
    b.arm(0xEE00_2A41); // vmls.f32 s4, s0, s1
    b.arm(0xEE10_2A01); // vnmls.f32 s4, s0, s1
    b.arm(0xEE10_2A41); // vnmla.f32 s4, s0, s1
    b.arm(0xEE80_2A01); // vdiv.f32 s4, s0, s1
    b.arm(0xE100_4051); // qadd r4, r1, r0
    b.arm(0xE784_F110); // usad8 r4, r0, r1
    b.arm(0xE104_0182); // smlabb r4, r2, r1, r0
    b.arm(0xE3B0_5000); // movs r5, #0
    b.arm(0xE023_36A3); // eor r3, r3, r3, lsr #13
    b.arm(0xE1A0_6314); // lsl r6, r4, r3
    b.arm(0xE494_6004); // ldr r6, [r4], #4
    b.arm(0xEEB1_2AC2); // vsqrt.f32 s4, s2
    b.arm(0xEEB4_2A40); // vcmp.f32 s4, s0
    b.arm(0xEEF1_FA10); // vmrs apsr_nzcv, fpscr
    b.arm(0xEEBD_3A42); // vcvt.s32.f32 s6, s4
    b.arm(0xEE13_0A10); // vmov r0, s6
    b.arm(0xEF00_002A); // svc #0x2A
    b.arm(0xE7F0_00F0); // udf
    b.arm(0xE12F_FF1E); // bx lr

    let arm_ovr = b.addr();
    b.arm(0xE280_0007); // add r0, r0, #7
    b.arm(0xE12F_FF1E); // bx lr

    let thumb_fn = b.addr();
    b.thumb(0xB510); // push {r4, lr}
    b.thumb(0x3005); // adds r0, #5
    b.thumb(0x4798); // blx r3
    b.thumb(0xBD10); // pop {r4, pc}
    b.align4();

    let thumb_ovr = b.addr();
    b.thumb(0x3009); // adds r0, #9
    b.thumb(0x4770); // bx lr
    b.align4();

    b.patch_arm(j_bl_ovr, bl_cond(AL, j_bl_ovr, arm_ovr));
    b.patch_arm(j_blx_t, blx_thumb(j_blx_t, thumb_fn));

    let program = Program {
        text: Segment::new(BASE, b.bytes),
        seeds: vec![
            (arm_entry, SeedSource::Entry),
            (upper_loop, SeedSource::Entry),
            (vfp_fn, SeedSource::Pointer),
            (arm_ovr, SeedSource::Override),
            (thumb_fn | 1, SeedSource::Call),
            (thumb_ovr | 1, SeedSource::Override),
        ],
        slots: None,
        yield_pcs: Vec::new(),
    };
    let overrides = [arm_ovr, thumb_ovr | 1];
    let objdump = find_a64_objdump();
    if objdump.is_none() {
        eprintln!("note: aarch64 objdump not found; running IR structural audit only");
    }

    let configs = [
        (
            "ir_default",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                ..CompileOptions::default()
            },
        ),
        (
            "ir_fastmem_unmasked",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                memory_mode: MemoryMode::Fastmem { mask: None },
                ..CompileOptions::default()
            },
        ),
        (
            "ir_fastmem_masked",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                memory_mode: MemoryMode::Fastmem {
                    mask: Some(0x00FF_FFFF),
                },
                ..CompileOptions::default()
            },
        ),
        (
            "ir_turbo_no_stale",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                ..CompileOptions::turbo_fastmem(None)
            },
        ),
    ];

    for (label, opts) in configs {
        let image = compile_program(0xCAFE_2002, 0x1234_5678, &program, &overrides, opts, |_, _| {});
        assert_eq!(image.flags, opts.cache_flags(), "{label} flags");
        verify_a64_structure(&image);
        if let Some(ref bin) = objdump {
            verify_a64_objdump(label, &image, bin);
        }
    }
}

#[test]
fn audit_ppc32_a64_structure_and_objdump() {
    const PPC_BASE: u32 = 0x8000_0000;
    let mut bytes = Vec::new();
    let mut emit = |w: u32| -> u32 {
        let addr = PPC_BASE + bytes.len() as u32;
        bytes.extend_from_slice(&w.to_be_bytes());
        addr
    };
    let d_form = |op: u32, rd: u32, ra: u32, imm: i16| {
        (op << 26) | (rd << 21) | (ra << 16) | ((imm as u16) as u32)
    };
    let x_form = |op: u32, rd: u32, ra: u32, rb: u32, xo: u32, rc: bool| {
        (op << 26) | (rd << 21) | (ra << 16) | (rb << 11) | (xo << 1) | (rc as u32)
    };
    let a_form = |op: u32, frd: u32, fra: u32, frb: u32, frc: u32, xo: u32, rc: bool| {
        (op << 26) | (frd << 21) | (fra << 16) | (frb << 11) | (frc << 6) | (xo << 1) | (rc as u32)
    };
    let psq_d = |op: u32, fr: u32, ra: u32, w: u32, gqr: u32, disp: i16| {
        (op << 26) | (fr << 21) | (ra << 16) | (w << 15) | (gqr << 12) | (((disp as u16) as u32) & 0xFFF)
    };

    let ovr_addr = emit(d_form(14, 3, 3, 7)); // addi r3, r3, 7
    emit(0x4E80_0020); // blr

    let entry_addr = emit(d_form(37, 1, 1, -16)); // stwu r1, -16(r1)
    emit(x_form(31, 0, 8, 0, 339, false)); // mflr r0
    emit(d_form(36, 0, 1, 20)); // stw r0, 20(r1)
    emit(x_form(31, 5, 3, 4, (1 << 9) | 266, true)); // addo. r5, r3, r4
    emit(x_form(31, 5, 6, 4, 792, true)); // sraw. r6, r5, r4
    emit((21 << 26) | (6 << 21) | (7 << 16) | (13 << 11) | (28 << 6) | (5 << 1) | 1); // rlwinm. wrap
    emit(x_form(31, 8, 3, 4, 491, true)); // divw. r8, r3, r4
    emit(x_form(31, 9, 3, 4, 20, false)); // lwarx r9, r3, r4
    emit(x_form(31, 9, 3, 4, 150, true)); // stwcx. r9, r3, r4
    emit(x_form(31, 0, 3, 4, 1014, false)); // dcbz r3, r4
    emit(d_form(48, 1, 3, 0)); // lfs f1, 0(r3)
    emit(d_form(50, 2, 3, 8)); // lfd f2, 8(r3)
    emit(a_form(63, 3, 1, 2, 1, 29, false)); // fmadd f3, f1, f1, f2
    emit(a_form(63, 4, 1, 2, 3, 28, false)); // fmsub
    emit(a_form(63, 5, 1, 2, 3, 31, false)); // fnmadd
    emit(a_form(63, 6, 1, 2, 3, 30, false)); // fnmsub
    emit(a_form(59, 7, 1, 2, 3, 29, false)); // fmadds
    emit(a_form(59, 8, 1, 0, 2, 25, false)); // fmuls
    emit(x_form(63, 9, 0, 2, 12, false)); // frsp
    emit(a_form(63, 4, 3, 1, 2, 23, false)); // fsel f4, f3, f2, f1
    emit(x_form(63, 5, 0, 4, 14, false)); // fctiw f5, f4
    emit((63 << 26) | (3 << 23) | (1 << 16) | (2 << 11)); // fcmpu cr3, f1, f2
    emit(a_form(59, 6, 0, 1, 0, 24, false)); // fres f6, f1
    emit(a_form(63, 7, 0, 2, 0, 26, false)); // frsqrte f7, f2
    emit(a_form(4, 10, 1, 2, 0, 21, false)); // ps_add f10, f1, f2
    emit(a_form(4, 11, 1, 2, 3, 14, false)); // ps_madds0 f11, f1, f2, f3
    emit(a_form(4, 12, 1, 0, 2, 25, false)); // ps_mul
    emit(a_form(4, 13, 1, 2, 3, 29, false)); // ps_madd
    emit(a_form(4, 14, 1, 2, 3, 31, false)); // ps_nmadd
    emit(x_form(4, 12, 1, 2, 560, false)); // ps_merge01 f12, f1, f2
    emit(a_form(4, 13, 1, 2, 3, 10, false)); // ps_sum0 f13, f1, f2, f3
    emit(a_form(4, 14, 1, 2, 3, 23, false)); // ps_sel f14, f1, f2, f3
    emit(a_form(4, 15, 0, 1, 0, 24, false)); // ps_res f15, f1
    emit(a_form(4, 16, 0, 2, 0, 26, false)); // ps_rsqrte f16, f2
    emit((4 << 26) | (4 << 23) | (1 << 16) | (2 << 11)); // ps_cmpu0 cr4, f1, f2
    emit(psq_d(56, 17, 3, 0, 0, 0)); // psq_l f17, 0(r3), 0, 0
    emit(psq_d(60, 17, 3, 1, 1, 8)); // psq_st f17, 8(r3), 1, 1
    emit(d_form(3, 8, 3, 10)); // twi GT_s, r3, 10
    let bl_pc = emit(0); // patched below
    emit(0x4E80_0421); // bctrl
    emit(0x4400_0002); // sc
    emit(d_form(32, 0, 1, 20)); // lwz r0, 20(r1)
    emit(x_form(31, 0, 8, 0, 467, false)); // mtlr r0
    emit(d_form(14, 1, 1, 16)); // addi r1, r1, 16
    emit(0x4E80_0020); // blr
    let call_off = ovr_addr.wrapping_sub(bl_pc);
    let bl_off = (bl_pc - PPC_BASE) as usize;
    bytes[bl_off..bl_off + 4].copy_from_slice(&((18 << 26) | (call_off & 0x03FF_FFFC) | 1).to_be_bytes());

    let seg = Segment::new(PPC_BASE, bytes);
    let prog = Program::new(
        seg.clone(),
        vec![(entry_addr, SeedSource::Entry), (ovr_addr, SeedSource::Override)],
    );
    let overrides = [ovr_addr];
    let objdump = find_a64_objdump();
    if objdump.is_none() {
        eprintln!("note: aarch64 objdump not found; running PPC32 A64 structural audit only");
    }

    for (label, opts) in [
        ("ppc32_default", CompileOptions { target: HostArch::AArch64, threads: Some(1), ..CompileOptions::default() }),
        ("ppc32_fastmem_unmasked", CompileOptions { target: HostArch::AArch64, threads: Some(1), memory_mode: MemoryMode::Fastmem { mask: None }, ..CompileOptions::default() }),
        ("ppc32_fastmem_masked", CompileOptions { target: HostArch::AArch64, threads: Some(1), memory_mode: MemoryMode::Fastmem { mask: Some(0x3_FFFF) }, ..CompileOptions::default() }),
        ("ppc32_turbo", CompileOptions { target: HostArch::AArch64, threads: Some(1), ..CompileOptions::turbo_fastmem(None) }),
        ("ppc32_fault_fastmem", CompileOptions { target: HostArch::AArch64, threads: Some(1), ..CompileOptions::fault_fastmem() }),
    ] {
        let image = compile_ppc32_program(0xCAFE_3201, seg.hash(), &prog, &overrides, opts, |_, _| {});
        assert_eq!(image.flags, opts.cache_flags(), "{label} flags");
        verify_a64_structure_for(&image, GuestArch::Ppc32);
        // Verify clean AArch64 `enter` prologue (`stp x29, x30, [sp, #-176]!` = 0xA9B57BFD).
        let code = image.code_bytes();
        let e = image.enter_offset as usize;
        let enter_w0 = u32::from_le_bytes([code[e], code[e + 1], code[e + 2], code[e + 3]]);
        assert_eq!(enter_w0, 0xA9B5_7BFD, "[{label}] unexpected enter prologue 0x{enter_w0:08X}");
        if let Some(ref bin) = objdump {
            verify_a64_objdump(label, &image, bin);
        }
    }
}

#[test]
fn audit_ppc32_a64_hot_gpr_pinning_in_mem_stride_loop() {
    const PPC_BASE: u32 = 0x8000_0000;
    let d_form = |op: u32, rd: u32, ra: u32, imm: i16| -> u32 {
        (op << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((imm as u16) as u32)
    };
    let xo_form = |rd: u32, ra: u32, rb: u32, xo: u32| -> u32 {
        (31 << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((rb & 31) << 11) | (xo << 1)
    };
    let mut words = vec![
        d_form(32, 5, 3, 0),    // loop: lwz r5, 0(r3)
        xo_form(6, 6, 5, 266),  //       add r6, r6, r5
        d_form(14, 3, 3, 4),    //       addi r3, r3, 4
        0x4200_FFF4,            //       bdnz loop (-12)
        0x4E80_0020,            //       blr
    ];
    let bytes: Vec<u8> = words.drain(..).flat_map(u32::to_be_bytes).collect();
    let seg = Segment::new(PPC_BASE, bytes);
    let prog = Program::new(seg.clone(), vec![(PPC_BASE, SeedSource::Entry)]);
    let opts = CompileOptions {
        target: HostArch::AArch64,
        threads: Some(1),
        ..CompileOptions::turbo_fastmem(None)
    };
    let image = compile_ppc32_program(0xBEEF_0001, seg.hash(), &prog, &[], opts, |_, _| {});
    verify_a64_structure_for(&image, GuestArch::Ppc32);

    let objdump = find_a64_objdump();
    if let Some(ref bin) = objdump {
        verify_a64_objdump("ppc32_mem_stride_pinned", &image, bin);
    }

    // Locate the compiled function bytes starting at entry offset and inspect raw encodings:
    // none of the loop body instructions may load/store `[x19, #imm]` (unsigned offset ldr/str
    // with Rn == 19) for guest GPRs r3, r5, r6, or CTR.
    let code = image.code_bytes();
    let entry_off = image
        .entries
        .iter()
        .find(|&&(k, _)| k == PPC_BASE)
        .expect("entry missing")
        .1 as usize;
    let mut ctx_mem_ops = 0usize;
    let mut saw_fastmem_ldr = false;
    let mut saw_ctr_sub = false;
    for chunk in code[entry_off..].chunks_exact(4).take(16) {
        let insn = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        // `ldr/str w*, [x19, #uoff]`: 0xB940_0000 / 0xB900_0000 with Rn (bits 9..5) == 19.
        if (insn & 0xFFC0_03E0) == 0xB940_0260 || (insn & 0xFFC0_03E0) == 0xB900_0260 {
            ctx_mem_ops += 1;
        }
        // `ldr w*, [x20, w3, uxtw]`: 0xB863_4A80 mask over Rd.
        if (insn & 0xFFFF_FFE0) == 0xB863_4A80 {
            saw_fastmem_ldr = true;
        }
        // `subs w15, w15, #1` (0x7100_05EF) or `sub w15, w15, #1` (0x5100_05EF).
        if insn == 0x7100_05EF || insn == 0x5100_05EF {
            saw_ctr_sub = true;
        }
        if insn == 0xD65F_03C0 {
            break;
        }
    }
    assert_eq!(
        ctx_mem_ops, 0,
        "PPC32 AArch64 BE mem stride loop must keep r3/r5/r6/CTR in pinned w3/w5/w6/w15 with zero [x19, #off] reloads/stores"
    );
    assert!(saw_fastmem_ldr, "expected fastmem ldr w*, [x20, w3, uxtw]");
    assert!(saw_ctr_sub, "expected pinned CTR decrement on w15");
}

#[test]
fn audit_ppc32_a64_fault_fastmem_backpatch_stub() {
    const PPC_BASE: u32 = 0x8000_0000;
    let mut bytes = Vec::new();
    let emit = |buf: &mut Vec<u8>, w: u32| buf.extend_from_slice(&w.to_be_bytes());
    emit(&mut bytes, (32 << 26) | (5 << 21) | (4 << 16)); // lwz r5, 0(r4)
    emit(&mut bytes, (36 << 26) | (5 << 21) | (4 << 16) | 4); // stw r5, 4(r4)
    emit(&mut bytes, (48 << 26) | (1 << 21) | (4 << 16) | 8); // lfs f1, 8(r4)
    emit(&mut bytes, (52 << 26) | (1 << 21) | (4 << 16) | 12); // stfs f1, 12(r4)
    emit(&mut bytes, 0x4E80_0020); // blr

    let seg = Segment::new(PPC_BASE, bytes);
    let prog = Program::new(seg.clone(), vec![(PPC_BASE, SeedSource::Entry)]);
    let opts = CompileOptions {
        target: HostArch::AArch64,
        threads: Some(1),
        ..CompileOptions::fault_fastmem()
    };
    let image = compile_ppc32_program(0xCAFE_F401, seg.hash(), &prog, &[], opts, |_, _| {});
    assert!(!image.fault_entries.is_empty());
    verify_a64_structure_for(&image, GuestArch::Ppc32);

    let code = image.code_bytes();
    for &(fault_off, cold_off) in &image.fault_entries {
        assert_eq!(fault_off % 4, 0);
        assert_eq!(cold_off % 4, 0);
        // First word of cold stub must be `mov x17, x30` (`0xAA1E_03F1`), second must be `bl` (`0x94..`).
        let w0 = u32::from_le_bytes(code[cold_off as usize..cold_off as usize + 4].try_into().unwrap());
        let w1 = u32::from_le_bytes(code[cold_off as usize + 4..cold_off as usize + 8].try_into().unwrap());
        assert_eq!(w0, 0xAA1E_03F1, "expected mov x17, x30 at cold stub head");
        assert_eq!(w1 & 0xFC00_0000, 0x9400_0000, "expected bl FaultBackpatch at cold_off + 4");
    }

    if let Some(ref objdump) = find_a64_objdump() {
        verify_a64_objdump("ppc32_a64_fault_backpatch", &image, objdump);
        let path = std::env::temp_dir().join(format!(
            "quench_audit_a64_{}_ppc32_fp_q.bin",
            std::process::id()
        ));
        std::fs::write(&path, code).unwrap();
        let output = Command::new(objdump)
            .args(["-D", "-b", "binary", "-m", "aarch64"])
            .arg(&path)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        let dis = String::from_utf8_lossy(&output.stdout);
        assert!(dis.contains("stp\tq0, q1"), "expected stp q0, q1 in FaultBackpatch stub");
        assert!(dis.contains("ldp\tq0, q1"), "expected ldp q0, q1 in FaultBackpatch stub");
    }
}
