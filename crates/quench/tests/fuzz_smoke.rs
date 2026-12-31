//! Tier-1 deterministic seeded fuzzing & robustness tests for `quench`.

use std::io::Cursor;

use quench::binary::{Program, SeedSource, Segment, NO_ORIGIN};
use quench::{
    compile_program, CompileOptions, CompiledImage, ExecBuffer, GuestArch, HostArch, LoadedModule,
    MemoryMode, CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM_MASKED, CACHE_FLAG_NO_BUDGET,
    CACHE_FLAG_NO_STALE, CACHE_FLAG_NO_VERIFY_RET, MAX_OVERRIDES,
};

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

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn gen_arm_word(rng: &mut Rng, cur: u32, base: u32, span: u32) -> u32 {
    let cond = match rng.range(8) {
        0 => 0,  // EQ
        1 => 1,  // NE
        2 => 10, // GE
        _ => 14, // AL
    };
    let rd = rng.next_u32() & 15;
    let rn = rng.next_u32() & 15;
    let rm = rng.next_u32() & 15;
    match rng.range(16) {
        0..=2 => (cond << 28) | (1 << 25) | ((rng.next_u32() & 15) << 21) | ((rng.next_u32() & 1) << 20) | (rn << 16) | (rd << 12) | (rng.next_u32() & 0xFFF),
        3..=4 => (cond << 28) | ((rng.next_u32() & 15) << 21) | (rn << 16) | (rd << 12) | ((rng.next_u32() & 31) << 7) | ((rng.next_u32() & 3) << 5) | rm,
        5 => {
            let target = base.wrapping_add((rng.next_u32() % span.max(4)) & !3);
            let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
            (cond << 28) | (0x0A00_0000 | ((rng.next_u32() & 1) << 24)) | ((off as u32) & 0x00FF_FFFF)
        }
        6 => {
            let target = base.wrapping_add((rng.next_u32() % span.max(4)) & !1);
            let diff = target.wrapping_sub(cur.wrapping_add(8)) as i32;
            let h = ((diff >> 1) & 1) as u32;
            0xFA00_0000 | (h << 24) | (((diff >> 2) as u32) & 0x00FF_FFFF)
        }
        7 => (cond << 28) | 0x012F_FF10 | ((rng.next_u32() & 1) << 5) | rm, // BX / BLX Rm
        8 => (cond << 28) | 0x0590_0000 | (rn << 16) | (rd << 12) | (rng.next_u32() & 0x3F), // LDR
        9 => (cond << 28) | 0x0580_0000 | (rn << 16) | (rd << 12) | (rng.next_u32() & 0x3F), // STR
        10 => (cond << 28) | 0x092D_0000 | (rng.next_u32() & 0xFFFF), // STMDB sp!
        11 => (cond << 28) | 0x08BD_0000 | (rng.next_u32() & 0xFFFF), // LDMIA sp!
        12 => (cond << 28) | 0x0E30_0A00 | ((rng.next_u32() & 0xF) << 16) | ((rng.next_u32() & 0xF) << 12) | (rng.next_u32() & 0xF), // VADD.F32
        13 => (cond << 28) | 0x0F00_0000 | (rng.next_u32() & 0xFF), // SVC
        14 => 0xE7F0_00F0, // UDF
        _ => rng.next_u32(), // arbitrary opcode / literal pool word
    }
}

fn gen_thumb_halfword(rng: &mut Rng) -> u16 {
    match rng.range(12) {
        0 => 0xB500 | (rng.next_u32() as u16 & 0xFF), // push {.., lr}
        1 => 0xBD00 | (rng.next_u32() as u16 & 0xFF), // pop {.., pc}
        2 => 0x4770,                                  // bx lr
        3 => 0x4700 | ((rng.next_u32() as u16 & 0x1F) << 3), // bx / blx rm
        4 => 0x2000 | (rng.next_u32() as u16 & 0x07FF), // movs rd, #imm8
        5 => 0x3000 | (rng.next_u32() as u16 & 0x07FF), // adds rd, #imm8
        6 => 0x4000 | (rng.next_u32() as u16 & 0x03FF), // ALU reg
        7 => 0x4800 | (rng.next_u32() as u16 & 0x07FF), // ldr rd, [pc, #imm]
        8 => 0xD000 | (rng.next_u32() as u16 & 0x0FFF), // b.cond / udf / svc
        9 => 0xE000 | (rng.next_u32() as u16 & 0x07FF), // b
        10 => 0xF000 | (rng.next_u32() as u16 & 0x07FF), // bl/blx hi
        _ => rng.next_u32() as u16,
    }
}

#[cfg(target_arch = "x86_64")]
fn verify_x64_reachable(code: &[u8], enter_offset: u32, entries: &[(u32, u32)]) {
    use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind};
    use std::collections::VecDeque;

    let mut visited = vec![false; code.len()];
    let mut queue = VecDeque::new();
    queue.push_back(enter_offset as usize);
    for &(_, off) in entries {
        queue.push_back(off as usize);
    }

    while let Some(start) = queue.pop_front() {
        if start >= code.len() || visited[start] {
            continue;
        }
        let mut decoder = Decoder::with_ip(64, &code[start..], start as u64, DecoderOptions::NONE);
        while decoder.can_decode() {
            let instr = decoder.decode();
            let ip = instr.ip() as usize;
            if ip >= code.len() || visited[ip] {
                break;
            }
            visited[ip] = true;
            assert!(
                !instr.is_invalid()
                    && instr.code() != Code::INVALID
                    && instr.mnemonic() != Mnemonic::Ud2
                    && instr.mnemonic() != Mnemonic::Int3,
                "invalid/trap x86_64 instruction at 0x{ip:X}"
            );
            match instr.flow_control() {
                FlowControl::Next | FlowControl::IndirectCall => {}
                FlowControl::Return | FlowControl::IndirectBranch => break,
                FlowControl::UnconditionalBranch => {
                    assert_eq!(instr.op0_kind(), OpKind::NearBranch64);
                    let target = instr.near_branch64() as usize;
                    assert!(target < code.len(), "jmp target 0x{target:X} >= len 0x{:X}", code.len());
                    queue.push_back(target);
                    break;
                }
                FlowControl::ConditionalBranch | FlowControl::Call => {
                    assert_eq!(instr.op0_kind(), OpKind::NearBranch64);
                    let target = instr.near_branch64() as usize;
                    assert!(target < code.len(), "branch target 0x{target:X} >= len 0x{:X}", code.len());
                    queue.push_back(target);
                }
                other => panic!("unexpected FlowControl {other:?} at 0x{ip:X}"),
            }
        }
    }
}

#[test]
fn fuzz_compile_random_arm_thumb_vfp_programs() {
    let mut rng = Rng(0x517C_C1B7_2722_0A95);
    let bases = [0x0010_0000u32, 0x0020_0000, 0x7FFF_F800, 0xFFFF_F800];

    for i in 0..220usize {
        let base = bases[i % bases.len()];
        let num_words = 8 + rng.range(48);
        let span = (num_words * 4) as u32;
        let thumb_mode = i % 3 == 1;
        let mut bytes = Vec::with_capacity(num_words * 4);
        if thumb_mode {
            for _ in 0..num_words * 2 {
                let hw = gen_thumb_halfword(&mut rng);
                bytes.extend_from_slice(&hw.to_le_bytes());
            }
        } else {
            for w in 0..num_words {
                let cur = base + (w * 4) as u32;
                let word = gen_arm_word(&mut rng, cur, base, span);
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }

        let seed_count = 1 + rng.range(5);
        let mut seeds = Vec::with_capacity(seed_count);
        for s in 0..seed_count {
            let off = ((rng.range(num_words)) * 4) as u32;
            let is_thumb = thumb_mode || (i % 5 == 0 && s == 1);
            let addr = base + off + (is_thumb as u32);
            let src = if s == 0 { SeedSource::Entry } else { SeedSource::Pointer };
            seeds.push((addr, src));
        }

        let program = Program::new(Segment::new(base, bytes), seeds);
        for target in [HostArch::X86_64, HostArch::AArch64] {
            let mut configs = vec![(
                CompileOptions {
                    target,
                    fold_text_literals: i % 2 == 0,
                    emit_vfp_vectors: i % 3 != 0,
                    threads: Some(1),
                    ..CompileOptions::default()
                },
                0u16,
            )];
            match i % 4 {
                0 => configs.push((
                    CompileOptions {
                        target,
                        fold_text_literals: i % 2 == 0,
                        emit_vfp_vectors: i % 3 != 0,
                        memory_mode: MemoryMode::Fastmem { mask: None },
                        threads: Some(1),
                        ..CompileOptions::default()
                    },
                    CACHE_FLAG_FASTMEM,
                )),
                1 => configs.push((
                    CompileOptions {
                        target,
                        fold_text_literals: i % 2 == 0,
                        emit_vfp_vectors: i % 3 != 0,
                        memory_mode: MemoryMode::Fastmem {
                            mask: Some(0x00FF_FFFF),
                        },
                        threads: Some(1),
                        ..CompileOptions::default()
                    },
                    CACHE_FLAG_FASTMEM | CACHE_FLAG_FASTMEM_MASKED,
                )),
                2 => {
                    let mut turbo = CompileOptions::turbo_fastmem(None);
                    turbo.target = target;
                    turbo.threads = Some(1);
                    configs.push((
                        turbo,
                        CACHE_FLAG_FASTMEM
                            | CACHE_FLAG_NO_BUDGET
                            | CACHE_FLAG_NO_VERIFY_RET
                            | CACHE_FLAG_NO_STALE,
                    ));
                }
                _ => {}
            }
            for (opts, expected_flags) in configs {
                let image = compile_program(
                    i as u64,
                    0xABCD_0000 ^ i as u64,
                    &program,
                    &[],
                    opts,
                    |_, _| {},
                );
                assert_eq!(image.guest_arch, GuestArch::Arm32);
                assert_eq!(image.host_arch, target);
                assert_eq!(image.flags, expected_flags);
                assert!(!image.code.is_empty());
                assert!((image.enter_offset as usize) < image.code.len());
                assert_eq!(image.entries.len(), image.origins.owners.len());
                assert!(!image.entries.windows(2).any(|w| w[0].0 >= w[1].0));
                for &(addr, off) in &image.entries {
                    assert!(
                        (off as usize) < image.code.len(),
                        "entry 0x{addr:08X} out of bounds"
                    );
                }
                for &owner in &image.origins.owners {
                    assert!(
                        owner == NO_ORIGIN || (owner as usize) < image.origins.functions.len()
                    );
                }
                #[cfg(target_arch = "x86_64")]
                if target == HostArch::X86_64 {
                    verify_x64_reachable(&image.code, image.enter_offset, &image.entries);
                }
            }
        }
    }
}

fn guarded_read(buf: &[u8]) -> Result<LoadedModule, String> {
    LoadedModule::read_streaming(Cursor::new(buf), |len, fill| {
        if len > 16 * 1024 * 1024 {
            return Err(format!("refusing oversized fuzz alloc {len}"));
        }
        let mut mem = vec![0u8; len].into_boxed_slice();
        fill(&mut mem)?;
        let ptr = mem.as_ptr();
        Ok(unsafe { ExecBuffer::from_external(ptr, len, Some(Box::new(move || drop(mem)))) })
    })
}

fn make_valid_cache_bytes() -> (Vec<u8>, usize, usize, usize, usize, usize, usize) {
    let base = 0x0010_0000u32;
    let code_words = [
        0xE280_0001u32, 0xE12F_FF1E, 0xE1A0_0000, 0xE1A0_0000,
        0xE280_0002u32, 0xE12F_FF1E,
    ];
    let bytes: Vec<u8> = code_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = Program::new(
        Segment::new(base, bytes),
        vec![(base, SeedSource::Entry), (base + 16, SeedSource::Entry)],
    );
    let image = compile_program(42, 99, &program, &[], CompileOptions::default(), |_, _| {});
    let mut buf = Vec::new();
    image.write_to(&mut buf).unwrap();
    let entry_cnt = image.entries.len();
    let override_cnt = image.override_keys.len();
    let piece_cnt = image.origins.pieces.len();
    let func_cnt = image.origins.functions.len();
    let run_cnt = image.origins.runs.len();
    let code_len = image.code.len();
    (buf, entry_cnt, override_cnt, piece_cnt, func_cnt, run_cnt, code_len)
}

#[test]
fn fuzz_quench01_cache_mutations_and_corruption() {
    let (valid, entry_cnt, override_cnt, piece_cnt, func_cnt, run_cnt, code_len) =
        make_valid_cache_bytes();
    assert!(guarded_read(&valid).is_ok());

    let header_len = 60usize;
    let entries_off = header_len;
    let owners_off = entries_off + entry_cnt * 8;
    let overrides_off = owners_off + entry_cnt * 4;
    let pieces_off = overrides_off + override_cnt * 4;
    let funcs_off = pieces_off + piece_cnt * 16;
    let runs_off = funcs_off + func_cnt * 12;

    let set_u32 = |b: &mut Vec<u8>, off: usize, v: u32| {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };

    // Targeted invalid cases that must return Err cleanly.
    let mut bad_cases: Vec<(&str, Vec<u8>)> = Vec::new();

    for &len in &[0usize, 1, 4, 8, 12, 59, header_len, valid.len() - 1] {
        bad_cases.push(("truncated", valid[..len].to_vec()));
    }
    let mut b = valid.clone(); b[0] ^= 1; bad_cases.push(("bad_magic", b));
    let mut b = valid.clone(); set_u32(&mut b, 8, 0); bad_cases.push(("version_0", b));
    let mut b = valid.clone(); set_u32(&mut b, 8, 999); bad_cases.push(("version_999", b));
    let mut b = valid.clone(); b[12] = 0; bad_cases.push(("bad_guest_arch_0", b));
    let mut b = valid.clone(); b[12] = 255; bad_cases.push(("bad_guest_arch_255", b));
    let mut b = valid.clone(); b[13] = 0; bad_cases.push(("bad_host_arch_0", b));
    let mut b = valid.clone(); b[13] = match HostArch::native().unwrap_or(HostArch::X86_64) {
        HostArch::X86_64 => HostArch::AArch64 as u8,
        HostArch::AArch64 => HostArch::X86_64 as u8,
    }; bad_cases.push(("wrong_host_arch", b));
    let mut b = valid.clone();
    b[14..16].copy_from_slice(&0x8000u16.to_le_bytes());
    bad_cases.push(("unknown_flag_bit_0x8000", b));
    let mut b = valid.clone();
    b[14..16].copy_from_slice(&CACHE_FLAG_FASTMEM_MASKED.to_le_bytes());
    bad_cases.push(("fastmem_masked_without_fastmem", b));
    let mut b = valid.clone(); set_u32(&mut b, 32, code_len as u32); bad_cases.push(("enter_eq_len", b));
    let mut b = valid.clone(); set_u32(&mut b, 32, u32::MAX); bad_cases.push(("enter_max", b));
    let mut b = valid.clone(); set_u32(&mut b, 36, 0); bad_cases.push(("code_len_0", b));
    let mut b = valid.clone(); set_u32(&mut b, 36, u32::MAX); bad_cases.push(("code_len_max", b));
    let mut b = valid.clone(); set_u32(&mut b, 40, u32::MAX); bad_cases.push(("entry_count_oom", b));
    let mut b = valid.clone(); set_u32(&mut b, 44, u32::MAX); bad_cases.push(("piece_count_oom", b));
    let mut b = valid.clone(); set_u32(&mut b, 48, u32::MAX); bad_cases.push(("func_count_oom", b));
    let mut b = valid.clone(); set_u32(&mut b, 52, u32::MAX); bad_cases.push(("run_count_oom", b));
    let mut b = valid.clone(); set_u32(&mut b, 56, u32::MAX); bad_cases.push(("override_count_oom", b));
    let mut b = valid.clone(); b.push(0xAA); bad_cases.push(("trailing_garbage", b));

    if entry_cnt >= 2 {
        let mut b = valid.clone();
        set_u32(&mut b, entries_off, 0x0010_0020);
        set_u32(&mut b, entries_off + 8, 0x0010_0010);
        bad_cases.push(("unsorted_entries", b));
    }
    if entry_cnt >= 1 {
        let mut b = valid.clone();
        set_u32(&mut b, entries_off + 4, code_len as u32);
        bad_cases.push(("oob_entry_offset", b));

        let mut b = valid.clone();
        set_u32(&mut b, owners_off, func_cnt as u32);
        bad_cases.push(("oob_owner", b));
    }
    if piece_cnt >= 1 {
        let mut b = valid.clone();
        set_u32(&mut b, pieces_off, 0x0010_0020);
        set_u32(&mut b, pieces_off + 4, 0x0010_0010);
        bad_cases.push(("inverted_piece", b));

        let mut b = valid.clone();
        let last_off = pieces_off + (piece_cnt - 1) * 16;
        set_u32(&mut b, pieces_off, 0x0010_0000);
        set_u32(&mut b, last_off + 4, 0x1010_0000);
        bad_cases.push(("huge_origin_span", b));
    }
    if piece_cnt >= 2 {
        let mut b = valid.clone();
        let p0_end = u32::from_le_bytes(b[pieces_off + 4..pieces_off + 8].try_into().unwrap());
        set_u32(&mut b, pieces_off + 16, p0_end.saturating_sub(4));
        bad_cases.push(("overlapping_pieces", b));
    }
    if func_cnt >= 1 {
        let mut b = valid.clone();
        set_u32(&mut b, funcs_off, run_cnt as u32);
        set_u32(&mut b, funcs_off + 4, 1);
        bad_cases.push(("oob_func_run", b));
    }
    if run_cnt >= 1 {
        let mut b = valid.clone();
        set_u32(&mut b, runs_off, 1);
        set_u32(&mut b, runs_off + 4, 0);
        bad_cases.push(("inverted_run", b));

        let mut b = valid.clone();
        set_u32(&mut b, runs_off + 4, piece_cnt as u32 + 1);
        bad_cases.push(("oob_run_piece", b));
    }

    for (name, buf) in bad_cases {
        assert!(guarded_read(&buf).is_err(), "expected Err for mutation case '{name}'");
    }

    let mut valid_fastmem = valid.clone();
    valid_fastmem[14..16].copy_from_slice(&CACHE_FLAG_FASTMEM.to_le_bytes());
    assert!(
        guarded_read(&valid_fastmem).is_ok(),
        "expected Ok for valid CACHE_FLAG_FASTMEM"
    );

    // 320 seeded random mutations across header, tables, code, and lengths.
    let mut rng = Rng(0xDEAD_BEEF_1234_5678);
    for _ in 0..320 {
        let mut buf = valid.clone();
        match rng.range(4) {
            0 => {
                let idx = rng.range(buf.len());
                buf[idx] ^= 1u8 << (rng.range(8) as u8);
            }
            1 => {
                let flips = 1 + rng.range(6);
                for _ in 0..flips {
                    let idx = rng.range(buf.len());
                    buf[idx] = rng.next_u32() as u8;
                }
            }
            2 => {
                let new_len = rng.range(buf.len());
                buf.truncate(new_len);
            }
            _ => {
                let field_off = rng.range(header_len.saturating_sub(4));
                set_u32(&mut buf, field_off, rng.next_u32());
            }
        }
        let _ = guarded_read(&buf);
    }
}

#[test]
fn edge_case_compile_tests() {
    let target = HostArch::native().unwrap_or(HostArch::X86_64);
    let opts = CompileOptions { target, ..CompileOptions::default() };

    // 1. Empty segment, 0 seeds
    let empty_prog = Program::new(Segment::empty(0x0010_0000), vec![]);
    let empty_img = compile_program(1, 0, &empty_prog, &[], opts, |_, _| {});
    assert!(!empty_img.code.is_empty());
    assert!((empty_img.enter_offset as usize) < empty_img.code.len());

    // 2. Non-empty segment, 0 seeds
    let no_seeds = Program::new(Segment::new(0x0010_0000, vec![0x1E, 0xFF, 0x2F, 0xE1]), vec![]);
    let no_seed_img = compile_program(2, 0, &no_seeds, &[], opts, |_, _| {});
    assert!(!no_seed_img.code.is_empty());

    // 3. Single UDF instruction
    let udf_prog = Program::new(
        Segment::new(0x0010_0000, 0xE7F0_00F0u32.to_le_bytes().to_vec()),
        vec![(0x0010_0000, SeedSource::Entry)],
    );
    let udf_img = compile_program(3, 0, &udf_prog, &[], opts, |_, _| {});
    assert!(!udf_img.code.is_empty());
    assert!((udf_img.enter_offset as usize) < udf_img.code.len());

    // 4. More than MAX_OVERRIDES (70 overrides)
    let mut bytes = Vec::new();
    let mut seeds = Vec::new();
    let mut overrides = Vec::new();
    for i in 0..(MAX_OVERRIDES + 6) {
        let addr = 0x0010_0000 + (i as u32) * 8;
        bytes.extend_from_slice(&0xE280_0001u32.to_le_bytes());
        bytes.extend_from_slice(&0xE12F_FF1Eu32.to_le_bytes());
        seeds.push((addr, SeedSource::Override));
        overrides.push(addr);
    }
    let ovr_prog = Program::new(Segment::new(0x0010_0000, bytes), seeds);
    let ovr_img = compile_program(4, 0, &ovr_prog, &overrides, opts, |_, _| {});
    assert!(!ovr_img.code.is_empty());

    // 5. Cross-target `into_loaded_exec()` rejection on non-native HostArch
    let foreign = match target {
        HostArch::X86_64 => HostArch::AArch64,
        HostArch::AArch64 => HostArch::X86_64,
    };
    let foreign_img = compile_program(
        5,
        0,
        &udf_prog,
        &[],
        CompileOptions { target: foreign, ..opts },
        |_, _| {},
    );
    assert_eq!(foreign_img.host_arch, foreign);
    assert!(foreign_img.into_loaded_exec().is_err());

    // 6. PageTable + no budget checks + no return-PC verification with Thumb BLX -> ARM MOV pc, lr
    let base = 0x0010_0000u32;
    let mut cm_bytes = Vec::new();
    cm_bytes.extend_from_slice(&0xF000u16.to_le_bytes()); // blx base + 8 (hi)
    cm_bytes.extend_from_slice(&0xE802u16.to_le_bytes()); // blx base + 8 (lo)
    cm_bytes.extend_from_slice(&0xDF42u16.to_le_bytes()); // svc #0x42
    cm_bytes.extend_from_slice(&0x4770u16.to_le_bytes()); // bx lr
    cm_bytes.extend_from_slice(&0xE280_0005u32.to_le_bytes()); // add r0, r0, #5
    cm_bytes.extend_from_slice(&0xE1A0_F00Eu32.to_le_bytes()); // mov pc, lr
    let cm_prog = Program::new(
        Segment::new(base, cm_bytes),
        vec![(base | 1, SeedSource::Entry), (base + 8, SeedSource::Call)],
    );
    let no_guard_opts = CompileOptions {
        target,
        memory_mode: MemoryMode::PageTable,
        emit_budget_checks: false,
        verify_return_pc: false,
        ..CompileOptions::default()
    };
    let cm_img = compile_program(6, 0, &cm_prog, &[], no_guard_opts, |_, _| {});
    assert_eq!(
        cm_img.flags,
        CACHE_FLAG_NO_BUDGET | CACHE_FLAG_NO_VERIFY_RET
    );
    assert!(!cm_img.code.is_empty());
    assert!((cm_img.enter_offset as usize) < cm_img.code.len());
    let mut cm_buf = Vec::new();
    cm_img.write_to(&mut cm_buf).unwrap();
    assert!(guarded_read(&cm_buf).is_ok());
}

#[test]
fn compile_at_top_of_u32_address_space_no_panic() {
    let arm_base = 0xFFFF_FFFCu32;
    let arm_prog = Program::new(
        Segment::new(arm_base, 0xE12F_FF1Eu32.to_le_bytes().to_vec()),
        vec![(arm_base, SeedSource::Entry)],
    );
    let thumb_base = 0xFFFF_FFFEu32;
    let thumb_prog = Program::new(
        Segment::new(thumb_base, 0x4770u16.to_le_bytes().to_vec()),
        vec![(thumb_base | 1, SeedSource::Entry)],
    );

    for target in [HostArch::X86_64, HostArch::AArch64] {
        let opts = CompileOptions {
            target,
            threads: Some(1),
            ..CompileOptions::default()
        };
        for prog in [&arm_prog, &thumb_prog] {
            let img = compile_program(10, 20, prog, &[], opts, |_, _| {});
            assert!(!img.code.is_empty());
            assert!((img.enter_offset as usize) < img.code.len());
        }
    }
}

fn clone_image(img: &CompiledImage) -> CompiledImage {
    CompiledImage {
        guest_arch: img.guest_arch,
        host_arch: img.host_arch,
        flags: img.flags,
        fastmem_mask: img.fastmem_mask,
        program_id: img.program_id,
        text_hash: img.text_hash,
        enter_offset: img.enter_offset,
        code: img.code.clone(),
        entries: img.entries.clone(),
        origins: img.origins.clone(),
        override_keys: img.override_keys.clone(),
        fault_entries: img.fault_entries.clone(),
    }
}

#[test]
fn into_loaded_exec_and_read_streaming_validation() {
    let base = 0x0010_0000u32;
    let code_words = [
        0xE280_0001u32, 0xE12F_FF1E, 0xE1A0_0000, 0xE1A0_0000,
        0xE280_0002u32, 0xE12F_FF1E,
    ];
    let bytes: Vec<u8> = code_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let program = Program::new(
        Segment::new(base, bytes),
        vec![(base, SeedSource::Override), (base + 16, SeedSource::Override)],
    );
    let target = HostArch::native().unwrap_or(HostArch::X86_64);
    let opts = CompileOptions { target, ..CompileOptions::default() };
    let valid_img = compile_program(7, 13, &program, &[base, base + 16], opts, |_, _| {});
    assert_eq!(valid_img.override_keys, vec![base, base + 16]);
    assert!(clone_image(&valid_img).into_loaded_exec().is_ok());

    // 1. Unsorted entries
    let mut bad = clone_image(&valid_img);
    assert!(bad.entries.len() >= 2);
    bad.entries.swap(0, 1);
    assert!(bad.into_loaded_exec().is_err(), "expected Err for unsorted entries");

    // 2. Mismatched owners.len()
    let mut bad = clone_image(&valid_img);
    bad.origins.owners.pop();
    assert!(bad.into_loaded_exec().is_err(), "expected Err for mismatched owners.len()");

    // 3. OOB entry offset
    let mut bad = clone_image(&valid_img);
    bad.entries[0].1 = bad.code.len() as u32;
    assert!(bad.into_loaded_exec().is_err(), "expected Err for OOB entry offset");

    // 4. Invalid origin owner index
    let mut bad = clone_image(&valid_img);
    bad.origins.owners[0] = bad.origins.functions.len() as u32;
    assert!(bad.into_loaded_exec().is_err(), "expected Err for invalid owner index");

    // 5. Invalid origin function run range
    if !valid_img.origins.functions.is_empty() {
        let mut bad = clone_image(&valid_img);
        bad.origins.functions[0].first = bad.origins.runs.len() as u32;
        bad.origins.functions[0].count = 1;
        assert!(bad.into_loaded_exec().is_err(), "expected Err for invalid function run range");
    }

    // 6. Invalid origin piece range
    if !valid_img.origins.pieces.is_empty() {
        let mut bad = clone_image(&valid_img);
        bad.origins.pieces[0].start = bad.origins.pieces[0].end.saturating_add(4);
        assert!(bad.into_loaded_exec().is_err(), "expected Err for invalid piece range");
    }

    // 7. Duplicate override_keys
    let mut bad = clone_image(&valid_img);
    bad.override_keys = vec![base, base];
    assert!(bad.into_loaded_exec().is_err(), "expected Err for duplicate override_keys");

    // 8. override_keys.len() > MAX_OVERRIDES
    let mut bad = clone_image(&valid_img);
    bad.override_keys = (0..=(MAX_OVERRIDES as u32)).map(|i| base + i * 4).collect();
    assert!(bad.into_loaded_exec().is_err(), "expected Err for too many override_keys");

    // 9. AArch64 unaligned enter_offset
    #[cfg(target_arch = "aarch64")]
    {
        let mut bad = clone_image(&valid_img);
        let unaligned = if ((bad.enter_offset + 1) as usize) < bad.code.len() {
            bad.enter_offset + 1
        } else {
            bad.enter_offset.saturating_sub(1)
        };
        assert_ne!(unaligned & 3, 0);
        bad.enter_offset = unaligned;
        assert!(bad.into_loaded_exec().is_err(), "expected Err for unaligned AArch64 enter_offset");
    }

    // Serialized cache validation via read_streaming
    let mut serialized = Vec::new();
    valid_img.write_to(&mut serialized).unwrap();
    assert!(guarded_read(&serialized).is_ok());

    // Short ExecBuffer returned by caller allocator (len < code_len)
    let short_res = LoadedModule::read_streaming(Cursor::new(&serialized), |len, fill| {
        let mut mem = vec![0u8; len].into_boxed_slice();
        fill(&mut mem)?;
        let ptr = mem.as_ptr();
        let short_len = len.saturating_sub(1);
        Ok(unsafe { ExecBuffer::from_external(ptr, short_len, Some(Box::new(move || drop(mem)))) })
    });
    assert!(short_res.is_err(), "expected Err for short ExecBuffer");

    // Flag validation: reject unknown bit 0x8000 and MASKED without FASTMEM; accept FASTMEM.
    let mut bad_flags = serialized.clone();
    bad_flags[14..16].copy_from_slice(&0x8000u16.to_le_bytes());
    assert!(
        guarded_read(&bad_flags).is_err(),
        "expected Err for unknown flag bit 0x8000"
    );
    let mut masked_only = serialized.clone();
    masked_only[14..16].copy_from_slice(&CACHE_FLAG_FASTMEM_MASKED.to_le_bytes());
    assert!(
        guarded_read(&masked_only).is_err(),
        "expected Err for CACHE_FLAG_FASTMEM_MASKED without CACHE_FLAG_FASTMEM"
    );
    let mut valid_fastmem = serialized.clone();
    valid_fastmem[14..16].copy_from_slice(&CACHE_FLAG_FASTMEM.to_le_bytes());
    assert!(
        guarded_read(&valid_fastmem).is_ok(),
        "expected Ok for valid CACHE_FLAG_FASTMEM"
    );

    // Trailing garbage bytes
    let mut trailing = serialized.clone();
    trailing.extend_from_slice(&[0xDE, 0xAD]);
    assert!(guarded_read(&trailing).is_err(), "expected Err for trailing garbage");

    // Duplicate override_keys in serialized stream
    let overrides_off = 60 + valid_img.entries.len() * 12;
    let mut dup_ovr = serialized.clone();
    dup_ovr[overrides_off + 4..overrides_off + 8].copy_from_slice(&base.to_le_bytes());
    assert!(guarded_read(&dup_ovr).is_err(), "expected Err for duplicate override_keys in stream");

    // override_count > MAX_OVERRIDES in serialized stream (with matching table bytes)
    let mut too_many_ovr = serialized.clone();
    let bad_ovr_count = (MAX_OVERRIDES + 1) as u32;
    too_many_ovr[56..60].copy_from_slice(&bad_ovr_count.to_le_bytes());
    let extra_keys: Vec<u8> = (valid_img.override_keys.len() as u32..bad_ovr_count)
        .flat_map(|i| (base + 0x100 + i * 4).to_le_bytes())
        .collect();
    let insert_at = overrides_off + valid_img.override_keys.len() * 4;
    too_many_ovr.splice(insert_at..insert_at, extra_keys);
    assert!(guarded_read(&too_many_ovr).is_err(), "expected Err for override_count > MAX_OVERRIDES");
}
