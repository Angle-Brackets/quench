//! Static AArch64 machine-code disassembly & ABI invariant auditor for `quench`.
//!
//! Runs on any host (including `x86_64`) by targeting `HostArch::AArch64` and
//! checking 4-byte alignment, direct PC-relative branch bounds, and — when
//! `aarch64-linux-gnu-objdump` or `objdump` (on native AArch64) is installed —
//! verifying zero invalid encodings and zero references to platform-reserved
//! register `x18`/`w18`.

use std::process::Command;

use quench::binary::{Program, SeedSource, Segment};
use quench::{compile_program, CompileOptions, CompiledImage, GuestArch, HostArch, MemoryMode};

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
    assert_eq!(image.guest_arch, GuestArch::Arm32);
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
                emit_vfp_vectors: false,
                memory_mode: MemoryMode::Fastmem { mask: None },
                emit_budget_checks: false,
                verify_return_pc: false,
                emit_stale_checks: false,
                ..CompileOptions::default()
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
                ..CompileOptions::ir_default()
            },
        ),
        (
            "ir_fastmem_unmasked",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                memory_mode: MemoryMode::Fastmem { mask: None },
                ..CompileOptions::ir_default()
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
                ..CompileOptions::ir_default()
            },
        ),
        (
            "ir_turbo_no_stale",
            CompileOptions {
                target: HostArch::AArch64,
                threads: Some(1),
                ..CompileOptions::ir_turbo_fastmem(None)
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
