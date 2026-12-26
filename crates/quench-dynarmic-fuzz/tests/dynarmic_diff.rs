//! 3-way differential verification suites (`Dynarmic == Quench Direct == Quench IR`
//! plus pure-lazy IR) covering:
//! 1. Page groups (contiguous/strided bursts, LDM/STM, VLDM/VSTM, intervening ALU, pressure)
//! 2. Cold paths (page-crossing `tbnz #12`, unmapped `cbz` MMIO, mixed mapped->unmapped,
//!    budget/resume, SVC, pure-lazy call graphs)
//! 3. Partial flags (narrowing vs live preservation, logical ops + shift edges, diamonds,
//!    partial flags across cold stubs, Q/GE, Thumb-1, VFPv2 VCMP/VMRS)
//! 4. Randomized 3-way fuzzer (`QUENCH_DYNARMIC_CASES`, `QUENCH_DYNARMIC_SEED`)

use quench::binary::SeedSource;
use quench::CompileOptions;
use quench_dynarmic_fuzz::*;

// ---------------------------------------------------------------------------
// 1. Smoke Suite (3-way basics: ARM, Thumb, BLX interworking, SVC, TLS, MMIO)
// ---------------------------------------------------------------------------

#[test]
fn dynarmic_smoke_basics() {
    let mut h = DiffHarness::new();
    let mut rng = Rng(0x1111_2222_3333_4444);
    let ram = RamInit::seeded(&mut rng);

    // ARM calling Thumb helper via BLX + MRC TPIDRURO + SLOW_BASE read/write.
    let mut b = Builder::new(CODE_BASE);
    let entry = b.addr();
    b.arm(ldm_stm(AL, true, false, true, false, 13, 0x4000)); // push {lr}
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 4, 1, LSL, 0));
    b.arm(mrc_tpidruro(AL, 5));
    let j_blx = b.arm(0);
    b.load_imm32(6, SLOW_BASE + 0x10);
    b.arm(ldr_str_imm(AL, true, false, true, true, false, 6, 7, 0));
    b.arm(dp_reg_imm(AL, OP_EOR, false, 7, 8, 5, LSL, 0));
    b.arm(ldr_str_imm(AL, false, false, true, true, false, 6, 8, 4));
    b.arm(dp_reg_imm(AL, OP_ADD, false, 0, 0, 8, LSL, 0));
    b.arm(ldm_stm(AL, false, true, true, true, 13, 0x4000)); // pop {lr}
    b.arm(bx(AL, 14));
    b.align4();
    let th_fn = b.addr();
    b.thumb(0x1820); // adds r0, r4, r0
    b.thumb(0x3007); // adds r0, #7
    b.thumb(0x4770); // bx lr
    b.patch_arm(j_blx, blx_thumb(j_blx, th_fn));

    let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
    let mut init = InitState::default();
    init.r[0] = 100;
    init.r[1] = 23;
    init.tls = 0xDEAD_BEEF;

    let stats = h.check_3way(
        "smoke_arm_thumb_tls_mmio",
        &prog,
        entry,
        &init,
        &ram,
        CheckConfig {
            check_turbo: false, // accesses SLOW_BASE (MMIO)
            ..Default::default()
        },
    );
    assert_eq!(stats.dyn_mmio_events, 2, "expected 1 MMIO read + 1 MMIO write");
    assert!(stats.direct_slow_hits >= 2 && stats.ir_slow_hits >= 2);
}

// ---------------------------------------------------------------------------
// 2. Page Groups Suite
// ---------------------------------------------------------------------------

#[test]
fn dynarmic_diff_page_groups() {
    let mut h = DiffHarness::new();
    let mut rng = Rng(0x2222_3333_4444_5555);
    let ram = RamInit::seeded(&mut rng);

    // 2a. Contiguous/strided struct transform: 8 loads, intervening ALU, 8 stores
    //     + high register pressure (10 live values across burst).
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, HEAP_BASE + 0x100);
        b.load_imm32(1, HEAP_BASE + 0x200);
        for i in 0..8u32 {
            b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 2 + i, i * 4));
        }
        // Intervening ALU ops inside page-group burst
        b.arm(dp_reg_imm(AL, OP_ADD, false, 2, 2, 3, LSL, 1));
        b.arm(dp_reg_imm(AL, OP_EOR, false, 4, 4, 5, ROR, 7));
        b.arm(mul(AL, false, 10, 6, 7));
        b.arm(dp_reg_imm(AL, OP_SUB, false, 8, 8, 9, LSR, 3));
        b.arm(dp_reg_imm(AL, OP_ORR, false, 2, 11, 10, LSL, 0));
        // Mixed-width + positive/negative offset stores back into base 0 & base 1
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 1, 2, 0));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 1, 4, 4));
        b.arm(extra_mem_imm(AL, true, true, false, false, 1, 1, 6, 8)); // STRH
        b.arm(ldr_str_imm(AL, false, true, true, true, false, 1, 7, 10)); // STRB
        b.arm(ldr_str_imm(AL, false, false, true, false, false, 1, 8, 4)); // neg off -4
        b.arm(ldr_str_imm(AL, false, false, true, false, false, 1, 9, 8)); // neg off -8
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 1, 10, 12));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 1, 11, 16));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 0, 64)); // src == base!
        b.arm(extra_mem_imm(AL, true, true, false, true, 2, 1, 3, 10)); // LDRSB
        b.arm(extra_mem_imm(AL, true, true, false, true, 3, 1, 5, 8)); // LDRSH
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        h.check_3way(
            "page_group_struct_mixed_pressure",
            &prog,
            entry,
            &InitState::default(),
            &ram,
            CheckConfig::default(),
        );
    }

    // 2b. All 4 LDM/STM addressing modes (IA/IB/DA/DB) with & without writeback + push/pop.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, HEAP_BASE + 0x400);
        b.arm(ldm_stm(AL, false, true, false, false, 0, 0x00FC)); // STMIA r0, {r2-r7}
        b.arm(ldm_stm(AL, false, true, true, true, 0, 0x00F0)); // LDMIA r0!, {r4-r7}
        b.arm(ldm_stm(AL, true, true, true, false, 0, 0x003C)); // STMIB r0!, {r2-r5}
        b.arm(ldm_stm(AL, false, false, false, true, 0, 0x003C)); // LDMDA r0, {r2-r5}
        b.arm(ldm_stm(AL, true, false, true, false, 0, 0x00FC)); // STMDB r0!, {r2-r7}
        b.arm(ldm_stm(AL, true, true, true, true, 0, 0x03C0)); // LDMIB r0!, {r6-r9}
        b.arm(ldm_stm(AL, false, false, true, true, 0, 0x000E)); // LDMDA r0!, {r1-r3}
        // PUSH/POP chain on SP (r13)
        b.arm(ldm_stm(AL, true, false, true, false, 13, 0x00FE)); // PUSH {r1-r7}
        b.arm(dp_reg_imm(AL, OP_ADD, false, 1, 1, 2, LSL, 0));
        b.arm(ldm_stm(AL, false, true, true, true, 13, 0x00FE)); // POP {r1-r7}
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let mut init = InitState::default();
        for i in 1..10 {
            init.r[i] = 0x1000_0000 + (i as u32) * 0x1111;
        }
        h.check_3way(
            "page_group_ldm_stm_all_modes",
            &prog,
            entry,
            &init,
            &ram,
            CheckConfig::default(),
        );
    }

    // 2c. LDRD/STRD + overlapping alias inside burst + load clobbering base.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, HEAP_BASE + 0x600);
        b.arm(ldrd_strd_imm(AL, true, true, false, false, 0, 2, 0)); // LDRD r2, r3, [r0]
        b.arm(dp_reg_imm(AL, OP_ADD, false, 2, 4, 3, LSL, 1));
        b.arm(dp_reg_imm(AL, OP_SUB, false, 3, 5, 2, LSR, 2));
        b.arm(ldrd_strd_imm(AL, true, true, false, true, 0, 4, 8)); // STRD r4, r5, [r0, #8]
        // Alias: write byte + halfword into word slot, then reload full word!
        b.arm(ldr_str_imm(AL, false, true, true, true, false, 0, 4, 16));
        b.arm(extra_mem_imm(AL, true, true, false, false, 1, 0, 5, 18));
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 6, 16));
        // Load overwriting base register ends group cleanly!
        b.load_imm32(7, HEAP_BASE + 0x620);
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 7, 20));
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 0, 20));
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 8, 0));
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        h.check_3way(
            "page_group_ldrd_strd_alias_clobber",
            &prog,
            entry,
            &InitState::default(),
            &ram,
            CheckConfig::default(),
        );
    }

    // 2d. VFPv2 VLDR/VSTR/VLDM/VSTM (single & double) burst with intervening ALU & VFP ops.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, HEAP_BASE + 0x800);
        b.arm(vfp_vldm_s(AL, true, false, 0, 0, 4)); // VLDMIA r0, {s0-s3}
        b.arm(vfp_vldr_d(AL, 4, 0, true, 16)); // VLDR d4, [r0, #16]
        b.arm(dp_imm(AL, OP_ADD, false, 1, 1, 7, 0));
        b.arm(vfp_dp(AL, false, 3, false, 8, 0, 1)); // VADD.F32 s8, s0, s1
        b.arm(vfp_dp(AL, true, 2, false, 5, 4, 4)); // VMUL.F64 d5, d4, d4
        b.arm(vfp_vstr_s(AL, 8, 0, true, 32));
        b.arm(vfp_vstr_d(AL, 5, 0, true, 40));
        b.arm(vfp_vstm_d(AL, true, true, 0, 4, 2)); // VSTMIA r0!, {d4-d5}
        b.arm(vfp_vldm_d(AL, false, true, 0, 6, 2)); // VLDMDB r0!, {d6-d7}
        b.arm(vfp_vstm_s(AL, true, false, 0, 0, 4));
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let mut init = InitState::default();
        let vals = [1.5f32, -2.25, 3.0, 0.5];
        for (i, v) in vals.iter().enumerate() {
            init.vfp[i] = v.to_bits();
        }
        let mut ram2 = ram.clone();
        ram2.write_u32(HEAP_BASE + 0x810, 2.5f64.to_bits() as u32);
        ram2.write_u32(HEAP_BASE + 0x814, (2.5f64.to_bits() >> 32) as u32);

        h.check_3way(
            "page_group_vfp_vldm_vstm",
            &prog,
            entry,
            &init,
            &ram2,
            CheckConfig::default(),
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Cold Paths Suite
// ---------------------------------------------------------------------------

#[test]
fn dynarmic_diff_cold_paths() {
    let mut h = DiffHarness::new();
    let mut rng = Rng(0x3333_4444_5555_6666);
    let ram = RamInit::seeded(&mut rng);

    // 3a. Page-crossing `tbnz #12` cold replays on HEAP boundary (0x0800_1000 - k).
    // k in [1,2,3,4,6,8,12,16] genuinely cross 0x0800_1000; k=24 stays inside page 0 (control).
    for k in [1u32, 2, 3, 4, 6, 8, 12, 16, 24] {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        let base = HEAP_BASE + 0x1000 - k;
        b.load_imm32(0, base);
        // Set live partial flags before page-crossing burst (exercises ColdStub::need_msr_nzcv!).
        b.load_imm32(10, 0x7FFF_FFFF);
        b.arm(dp_imm(AL, OP_ADD, true, 10, 11, 1, 0)); // ADDS r11, r10, #1 -> N=1,V=1,Z=0,C=0
        b.arm(dp_imm(AL, OP_AND, true, 11, 12, 0xFF, 0)); // ANDS r12, r11, #0xFF -> preserves V=1,C=0!

        // Multi-op page_group burst crossing HEAP page 0 -> page 1!
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 2, 0));
        b.arm(extra_mem_imm(AL, true, true, false, true, 1, 0, 3, 2)); // LDRH
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 4, 4));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 2, 8));
        b.arm(extra_mem_imm(AL, true, true, false, false, 1, 0, 3, 12)); // STRH
        b.arm(ldr_str_imm(AL, false, true, true, true, false, 0, 4, 15)); // STRB
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 5, 16));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 5, 20));
        // Double / aligned VFP + 64-bit cold replay when aligned to 4 bytes
        if k % 4 == 0 && k <= 16 {
            b.arm(ldrd_strd_imm(AL, true, true, false, false, 0, 6, 0));
            b.arm(ldrd_strd_imm(AL, true, true, false, true, 0, 6, 8));
            // Place 8-byte VLDR.D / VSTR.D right across 0x0800_0FFC..0x0800_1004 so every k in {4,8,12,16}
            // genuinely triggers the 8-byte page-crossing cold replay!
            b.arm(vfp_vldr_d(AL, 0, 0, true, k - 4));
            b.arm(vfp_vstr_d(AL, 0, 0, true, k - 4));
        }
        // Consume preserved V=1 & C=0 after cold replays!
        b.arm(mrs_cpsr(AL, 9));
        b.arm(dp_reg_imm(AL, OP_ADC, false, 2, 8, 3, LSL, 0));
        b.arm(dp_imm(VS, OP_ADD, false, 8, 8, 0x55, 0));
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let stats = h.check_3way(
            &format!("cold_page_cross_k{k}"),
            &prog,
            entry,
            &InitState::default(),
            &ram,
            CheckConfig {
                check_turbo: true,
                check_mmio: true,
                ..Default::default()
            },
        );
        if k == 24 {
            assert_eq!(stats.direct_slow_hits, 0, "k=24 stays inside page 0");
            assert_eq!(stats.ir_slow_hits, 0, "k=24 stays inside page 0");
            assert_eq!(stats.ir_lazy_slow_hits, 0, "k=24 stays inside page 0");
        } else {
            // At least one access in the burst straddles 0x0800_1000 for k in [1,2,3,4,6,8,12,16]
            // (e.g., k=1..3 via +0 32-bit, k=4 via +0 LDRD/VLDR.D, k=6 via +4, k=8 via +8 LDRD, k=12 via +12, k=16 via +16 VLDR.D).
            assert!(
                stats.direct_slow_hits >= 1
                    && stats.ir_slow_hits >= 1
                    && stats.ir_lazy_slow_hits >= 1,
                "k={k} expected >= 1 cold hit, got direct={} ir={} lazy={}",
                stats.direct_slow_hits,
                stats.ir_slow_hits,
                stats.ir_lazy_slow_hits
            );
        }
    }

    // 3b. Unmapped `cbz` slow MMIO callbacks on SLOW_BASE with exact trace equality.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, SLOW_BASE + 0x40);
        b.load_imm32(10, 0x8000_0000);
        b.arm(dp_imm(AL, OP_SUB, true, 10, 11, 1, 0)); // V=1, C=1, N=0, Z=0
        b.arm(dp_imm(AL, OP_ORR, true, 11, 12, 0x0F, 0)); // preserves V=1, C=1
        // Full page_group burst on unmapped pages!
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 2, 0));
        b.arm(extra_mem_imm(AL, true, true, false, true, 1, 0, 3, 4));
        b.arm(ldr_str_imm(AL, true, true, true, true, false, 0, 4, 6));
        b.arm(ldrd_strd_imm(AL, true, true, false, false, 0, 6, 8));
        b.arm(dp_reg_imm(AL, OP_EOR, false, 2, 2, 6, LSL, 0));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 2, 16));
        b.arm(extra_mem_imm(AL, true, true, false, false, 1, 0, 3, 20));
        b.arm(ldr_str_imm(AL, false, true, true, true, false, 0, 4, 22));
        b.arm(ldrd_strd_imm(AL, true, true, false, true, 0, 6, 24));
        b.arm(ldm_stm(AL, false, true, false, false, 0, 0x001C)); // STMIA r0, {r2,r3,r4}
        b.arm(vfp_vldr_d(AL, 0, 0, true, 8));
        b.arm(vfp_vstr_d(AL, 0, 0, true, 32));
        b.arm(mrs_cpsr(AL, 8));
        b.arm(dp_reg_imm(AL, OP_ADC, false, 2, 9, 7, LSL, 0));
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let stats = h.check_3way(
            "cold_slow_mmio_burst_and_flags",
            &prog,
            entry,
            &InitState::default(),
            &ram,
            CheckConfig {
                check_turbo: false,
                check_mmio: true,
                ..Default::default()
            },
        );
        assert_eq!(stats.dyn_mmio_events, 17, "expected exact 17 MMIO events");
        assert_eq!(stats.direct_slow_hits, 17);
        assert_eq!(stats.ir_slow_hits, 17);
        assert_eq!(stats.ir_lazy_slow_hits, 17);
    }

    // 3c. Mixed mapped->unmapped straddling bursts on MIXED_BASE (page 0 mapped, page 1 null).
    for start in [
        MIXED_BASE + 0x0FF0,
        MIXED_BASE + 0x0FF4,
        MIXED_BASE + 0x0FF8,
        MIXED_BASE + 0x0FFC,
        MIXED_BASE + 0x0FFE,
    ] {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, start);
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 2, 0));
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 3, 4));
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 4, 8));
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, 8, 16));
        b.arm(dp_reg_imm(AL, OP_ADD, false, 2, 5, 3, LSL, 0));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 5, 0));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 4, 4));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 2, 8));
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, 8, 16));
        // Negative offset straddling backwards from page 1 into page 0.
        b.load_imm32(1, MIXED_BASE + 0x1004);
        b.arm(ldr_str_imm(AL, true, false, true, false, false, 1, 6, 8)); // 0x0FFC (mapped)
        b.arm(ldr_str_imm(AL, true, false, true, true, false, 1, 7, 0)); // 0x1004 (unmapped)
        b.arm(ldr_str_imm(AL, false, false, true, false, false, 1, 6, 0)); // 0x1004 (unmapped)
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let stats = h.check_3way(
            &format!("cold_mixed_straddle_{start:#x}"),
            &prog,
            entry,
            &InitState::default(),
            &ram,
            CheckConfig {
                check_turbo: false,
                check_mmio: true,
                ..Default::default()
            },
        );
        let expected_mmio = match start - MIXED_BASE {
            0x0FF0 => 4, // +16 load, +16 store, 0x1004 load, 0x1004 store
            0x0FF4 => 4,
            0x0FF8 => 6, // +8, +16 loads/stores + 0x1004
            0x0FFC => 8, // +4, +8, +16 loads/stores + 0x1004
            0x0FFE => 10, // +0 straddling 0x0FFE..0x1002 + +4 + +8 + +16 + 0x1004
            _ => unreachable!(),
        };
        assert_eq!(stats.dyn_mmio_events, expected_mmio, "mixed straddle at {start:#x}");
        // `ir_slow_hits` may exceed `expected_mmio` when a coalesced `page_group` straddles page 0 -> page 1
        // and replays the entire group through slow callbacks (only page-1 accesses are recorded in `mmio_log`).
        assert!(stats.direct_slow_hits >= expected_mmio as u64);
        assert!(stats.ir_slow_hits >= expected_mmio as u64);
        assert!(stats.ir_lazy_slow_hits >= expected_mmio as u64);
    }

    // 3d. SVC, budget exhaustion, and multi-function lazy call graph (`BL`, `BLX`, `BX`).
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.arm(svc(AL, 0x42));
        b.arm(bx(AL, 14));
        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        h.check_3way(
            "cold_svc",
            &prog,
            entry,
            &InitState::default(),
            &ram,
            CheckConfig {
                ignore_r15_on_svc: true,
                ..Default::default()
            },
        );

        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, 600);
        b.arm(dp_imm(AL, OP_MOV, false, 0, 1, 0, 0));
        let loop_top = b.addr();
        b.arm(dp_imm(AL, OP_ADD, false, 1, 1, 3, 0));
        b.arm(dp_imm(AL, OP_SUB, true, 0, 0, 1, 0));
        b.arm(b_cond(NE, b.addr(), loop_top));
        b.arm(bx(AL, 14));
        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let init = InitState { budget: 120, ..Default::default() };
        let (dyn_fin, dyn_exits) = h.run_dynarmic_resuming(&prog, entry, &init, &ram, 200);
        assert!(dyn_exits >= 1, "Dynarmic did not preempt on budget");
        assert_eq!(dyn_fin.exit, ExitKind::Return);
        assert_eq!(dyn_fin.r[1], 1800);

        let (_, d_mod) =
            DiffHarness::compile_loaded(&prog, CompileOptions::legacy_direct_default());
        let (d_fin, d_exits) = h.run_quench_resuming(&d_mod, &prog, entry, &init, &ram, false, 200);
        assert!(d_exits >= 1, "LegacyDirect did not preempt on budget");
        assert_match("cold_budget_resume", "LegacyDirect(Default)", &prog, &dyn_fin, &d_fin, CheckConfig::default());

        let (_, i_mod) = DiffHarness::compile_loaded(&prog, CompileOptions::ir_default());
        let (i_fin, i_exits) = h.run_quench_resuming(&i_mod, &prog, entry, &init, &ram, false, 200);
        assert!(i_exits >= 1, "IR did not preempt on budget");
        assert_match("cold_budget_resume", "IR(Default)", &prog, &dyn_fin, &i_fin, CheckConfig::default());

        let l_mod = DiffHarness::compile_lazy_ir(&prog, CompileOptions::ir_default());
        let (l_fin, l_exits) = h.run_quench_resuming(&l_mod, &prog, entry, &init, &ram, true, 200);
        assert!(l_exits >= 1, "IR(Lazy) did not preempt on budget");
        assert_match("cold_budget_resume", "IR(Lazy Default)", &prog, &dyn_fin, &l_fin, CheckConfig::default());

        // Multi-function lazy compilation (ARM -> ARM BL -> Thumb BLX -> indirect BLX r9).
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.arm(ldm_stm(AL, true, false, true, false, 13, 0x4000)); // push {lr}
        let j_f1 = b.arm(0);
        b.arm(ldm_stm(AL, false, true, true, true, 13, 0x4000)); // pop {lr}
        b.arm(bx(AL, 14));

        let f1 = b.addr();
        b.arm(ldm_stm(AL, true, false, true, false, 13, 0x4000));
        b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 9, 0));
        let j_f2 = b.arm(0);
        b.arm(ldm_stm(AL, false, true, true, true, 13, 0x4000));
        b.arm(bx(AL, 14));

        let f2_thumb = b.addr();
        b.thumb(0x0080); // lsls r0, r0, #2
        b.thumb(0x3003); // adds r0, #3
        b.thumb(0x4770); // bx lr
        b.align4();

        let f3_indirect = b.addr();
        b.arm(dp_imm(AL, OP_EOR, false, 0, 0, 0x5A, 0));
        b.arm(bx(AL, 14));

        let f1_entry = b.addr();
        b.arm(ldm_stm(AL, true, false, true, false, 13, 0x4000));
        b.load_imm32(9, f3_indirect);
        b.arm(blx_reg(AL, 9));
        let j_f1_body = b.arm(0);
        b.arm(ldm_stm(AL, false, true, true, true, 13, 0x4000));
        b.arm(bx(AL, 14));

        b.patch_arm(j_f1, bl_cond(AL, j_f1, f1_entry));
        b.patch_arm(j_f1_body, bl_cond(AL, j_f1_body, f1));
        b.patch_arm(j_f2, blx_thumb(j_f2, f2_thumb));

        let prog = b.into_program(vec![(entry, SeedSource::Entry), (f3_indirect, SeedSource::Pointer)]);
        let mut init = InitState::default();
        init.r[0] = 5;
        let stats = h.check_3way(
            "cold_lazy_multifn_graph",
            &prog,
            entry,
            &init,
            &ram,
            CheckConfig::default(),
        );
        assert!(stats.lazy_compiled >= 4, "expected >=4 lazy compiled fns, got {}", stats.lazy_compiled);
    }
}

// ---------------------------------------------------------------------------
// 4. Partial Flags Suite
// ---------------------------------------------------------------------------

#[test]
fn dynarmic_diff_partial_flags() {
    let mut h = DiffHarness::new();
    let ram = RamInit::default();

    // 4a. Dead-flag narrowing vs live-flag preservation for every condition family.
    let conds = [EQ, NE, CS, CC, MI, PL, VS, VC, HI, LS, GE, LT, GT, LE];
    for (ci, &cnd) in conds.iter().enumerate() {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.arm(dp_reg_imm(AL, OP_ADD, true, 0, 2, 1, LSL, 0));
        b.arm(dp_imm(cnd, OP_MOV, false, 0, 3, 1, 0));
        b.arm(dp_reg_imm(AL, OP_SUB, true, 4, 5, 6, LSL, 0));
        b.arm(dp_imm(cnd, OP_ADD, false, 3, 3, 2, 0));
        b.arm(dp_reg_imm(AL, OP_CMP, true, 2, 0, 5, LSL, 0));
        b.arm(dp_imm(cnd, OP_ADD, false, 3, 3, 4, 0));
        b.arm(dp_reg_imm(AL, OP_CMN, true, 2, 0, 5, LSL, 0));
        b.arm(dp_imm(cnd, OP_ADD, false, 3, 3, 8, 0));
        b.arm(mrs_cpsr(AL, 7));
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        for (a, bv) in [
            (0x7FFF_FFFFu32, 1u32),
            (0x8000_0000, 0x8000_0000),
            (0, 0),
            (5, 9),
            (0xFFFF_FFFF, 2),
        ] {
            let mut init = InitState::default();
            init.r[0] = a;
            init.r[1] = bv;
            init.r[4] = bv.wrapping_add(0x7FFF_FFFE);
            init.r[6] = a;
            h.check_3way(
                &format!("partial_cond_{ci}_{a:#x}_{bv:#x}"),
                &prog,
                entry,
                &init,
                &ram,
                CheckConfig::default(),
            );
        }
    }

    // 4b. Logical flag ops preserving live C & V + barrel shifter & register-shift edges!
    for rs_val in [0u32, 1, 7, 15, 31, 32, 33, 64, 255, 0x100, 0x101, 0x120] {
        for &init_c in &[0u8, 1] {
            for &init_v in &[0u8, 1] {
                let mut b = Builder::new(CODE_BASE);
                let entry = b.addr();
                // Logical imm rot=0 preserves C & V
                b.arm(dp_imm(AL, OP_AND, true, 0, 2, 0x5A, 0));
                b.arm(mrs_cpsr(AL, 3));
                // Logical reg LSL #0 preserves C & V
                b.arm(dp_reg_imm(AL, OP_ORR, true, 0, 4, 1, LSL, 0));
                b.arm(mrs_cpsr(AL, 5));
                // Register-shifted logical ops (Rs == 0 or 0x100 preserves C!)
                b.arm(dp_reg_reg(AL, OP_EOR, true, 0, 6, 1, LSL, 10));
                b.arm(mrs_cpsr(AL, 7));
                b.arm(dp_reg_reg(AL, OP_BIC, true, 0, 8, 1, LSR, 10));
                b.arm(mrs_cpsr(AL, 12)); // observe BIC flags before TST overwrites!
                b.arm(dp_reg_reg(AL, OP_TST, true, 0, 0, 1, ASR, 10));
                b.arm(mrs_cpsr(AL, 9));
                b.arm(dp_reg_reg(AL, OP_MOV, true, 0, 11, 1, ROR, 10));
                // MULS preserves C & V on ARMv6K
                b.arm(mul(AL, true, 6, 0, 1));
                b.arm(bx(AL, 14));

                let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
                let mut init = InitState::default();
                init.r[0] = 0xA55A_C33C;
                init.r[1] = 0x8000_0001;
                init.r[10] = rs_val;
                init.c = init_c;
                init.v = init_v;
                h.check_3way(
                    &format!("partial_shift_rs{rs_val:#x}_c{init_c}_v{init_v}"),
                    &prog,
                    entry,
                    &init,
                    &ram,
                    CheckConfig::default(),
                );
            }
        }
    }

    // 4c. Conditional diamond flag merges + ROR #0 (RRX) + ADC/SBC/RSC.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0));
        b.arm(dp_reg_imm(NE, OP_ADD, true, 0, 2, 1, LSL, 0));
        b.arm(dp_imm(EQ, OP_AND, true, 0, 2, 0xFF, 0));
        b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 3, 2, ROR, 0)); // RRX uses C!
        b.arm(dp_reg_imm(AL, OP_ADC, true, 2, 4, 3, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_SBC, true, 4, 5, 1, LSL, 0));
        b.arm(dp_reg_imm(AL, OP_RSC, false, 5, 6, 0, LSL, 0));
        b.arm(mrs_cpsr(AL, 7));
        // Q & GE flags
        b.arm(qadd_sub(AL, 0, 8, 0, 1));
        b.arm(ssat(AL, 7, 9, 0, false, 0));
        b.arm(media_par(AL, 1, 0, 10, 4, 1)); // SADD8
        b.arm(sel(AL, 11, 0, 1));
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        for (a, bv, c0, v0) in [
            (0x7FFF_FFFF, 0x7FFF_FFFF, 0, 0),
            (0x1234_5678, 0x1234_5678, 1, 1),
            (0x8000_0000, 0x0000_0001, 1, 0),
            (0xFFFF_00FF, 0x0001_FF01, 0, 1),
        ] {
            let mut init = InitState::default();
            init.r[0] = a;
            init.r[1] = bv;
            init.c = c0;
            init.v = v0;
            h.check_3way(
                &format!("partial_diamond_q_ge_{a:#x}_{bv:#x}"),
                &prog,
                entry,
                &init,
                &ram,
                CheckConfig::default(),
            );
        }
    }

    // 4d. MSR CPSR_f clearing sticky Q & restoring NZCV + Thumb-1 LSL #0 / reg shift / ADC / SBC.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.arm(qadd_sub(AL, 0, 2, 0, 1)); // likely sets Q
        b.arm(mrs_cpsr(AL, 3));
        b.arm(msr_cpsr_f_imm(AL, 0xA0, 0)); // N=1, Z=0, C=1, V=0, Q=0
        b.arm(mrs_cpsr(AL, 4));
        b.arm(ldm_stm(AL, true, false, true, false, 13, 0x4000)); // push {lr}
        let j_th = b.arm(0);
        b.arm(ldm_stm(AL, false, true, true, true, 13, 0x4000)); // pop {lr}
        b.arm(bx(AL, 14));
        b.align4();
        let th_fn = b.addr();
        b.thumb(0x000A); // lsls r2, r1, #0 (preserves C!)
        b.thumb(0x4148); // adcs r0, r1
        b.thumb(0x4188); // sbcs r0, r1
        b.thumb(0x40A0); // lsls r0, r4 (reg shift)
        b.thumb(0x40E0); // rors r0, r4
        b.thumb(0x4348); // muls r0, r1
        b.thumb(0x4208); // tst r0, r1
        b.thumb(0x4770); // bx lr
        b.patch_arm(j_th, blx_thumb(j_th, th_fn));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        for r4 in [0u32, 1, 31, 32, 33, 256] {
            let mut init = InitState::default();
            init.r[0] = 0x7FFF_FFFF;
            init.r[1] = 0x7FFF_FFFF;
            init.r[4] = r4;
            h.check_3way(
                &format!("partial_msr_thumb_r4_{r4}"),
                &prog,
                entry,
                &init,
                &ram,
                CheckConfig::default(),
            );
        }
    }

    // 4e. VFPv2 VCMP + VMRS APSR_nzcv (`<`, `==`, `>`, unordered NaN, +0.0 == -0.0, VCMP #0.0).
    let vcmp_pairs: &[(f32, f32)] = &[
        (1.0, 2.0),
        (2.0, 2.0),
        (3.0, 2.0),
        (0.0, -0.0),
        (-0.0, 0.0),
        (f32::NAN, 1.0),
        (1.0, f32::NAN),
        (f32::NAN, f32::NAN),
        (f32::NEG_INFINITY, f32::INFINITY),
    ];
    for (i, &(x, y)) in vcmp_pairs.iter().enumerate() {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.arm(vfp_vcmp(AL, false, false, false, 0, 1));
        b.arm(vmrs_apsr(AL));
        b.arm(mrs_cpsr(AL, 2));
        b.arm(dp_imm(GT, OP_ORR, false, 3, 3, 0x01, 0));
        b.arm(dp_imm(LT, OP_ORR, false, 3, 3, 0x02, 0));
        b.arm(dp_imm(EQ, OP_ORR, false, 3, 3, 0x04, 0));
        b.arm(dp_imm(VS, OP_ORR, false, 3, 3, 0x08, 0));
        b.arm(dp_imm(HI, OP_ORR, false, 3, 3, 0x10, 0));
        b.arm(dp_imm(LS, OP_ORR, false, 3, 3, 0x20, 0));
        b.arm(vfp_vcmp(AL, false, false, true, 0, 0)); // VCMP s0, #0.0
        b.arm(vmrs_apsr(AL));
        b.arm(mrs_cpsr(AL, 4));
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let mut init = InitState::default();
        init.vfp[0] = x.to_bits();
        init.vfp[1] = y.to_bits();
        h.check_3way(
            &format!("partial_vcmp_{i}"),
            &prog,
            entry,
            &init,
            &ram,
            CheckConfig {
                allow_nan_payload_diff: true,
                ..Default::default()
            },
        );
    }
}

#[test]
fn dynarmic_diff_exclusives() {
    let mut h = DiffHarness::new();
    let mut rng = Rng(0x4444_5555_6666_7777);
    let ram = RamInit::seeded(&mut rng);

    // 1. All widths (W32, W8, W16, D), back-to-back fail, mismatch clears monitor, CLREX,
    //    conditional STREXNE skipped (preserves monitor) & STREXEQ taken, live partial NZCV/Q/GE,
    //    dirty unpinned GPRs, and live VFP regs across both success & fail paths.
    for (name, addr0, addr1, check_turbo, check_mmio) in [
        ("excl_heap", HEAP_BASE + 0x200, HEAP_BASE + 0x240, true, false),
        ("excl_heap_cross_page", HEAP_BASE + 0x0FFC, HEAP_BASE + 0x1008, true, true),
        ("excl_slow_mmio", SLOW_BASE + 0x80, SLOW_BASE + 0xC0, false, true),
        ("excl_mixed_boundary", MIXED_BASE + 0x0FF8, MIXED_BASE + 0x1004, false, true),
    ] {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, addr0);
        b.load_imm32(1, addr1);
        b.load_imm32(4, 0x1357_9BDF);
        b.load_imm32(5, 0x2468_ACE0);
        b.load_imm32(6, 0xDEAD_BEEF);
        b.load_imm32(7, 0xCAFE_BABE);
        // Dirty unpinned GPRs + live Q/GE + live VFP register
        b.arm(dp_reg_imm(AL, OP_ADD, false, 4, 8, 5, LSL, 1));
        b.arm(qadd_sub(AL, 0, 9, 4, 6));
        b.arm(media_par(AL, 1, 4, 10, 4, 5));
        b.arm(vfp_dp(AL, false, 3, false, 2, 0, 1));
        // Set partial NZCV (N=1, V=1, Z=0, C=0), then narrow check preserving V/C.
        b.load_imm32(11, 0x7FFF_FFFF);
        b.arm(dp_imm(AL, OP_ADD, true, 11, 12, 1, 0));
        b.arm(dp_imm(AL, OP_AND, true, 12, 12, 0xFF, 0));

        // W32 success + back-to-back fail
        b.arm(ldrex(AL, 0b00, 0, 2));
        b.arm(strex(AL, 0b00, 0, 3, 4));
        b.arm(mrs_cpsr(AL, 11));
        b.arm(strex(AL, 0b00, 0, 12, 5)); // fails -> 1, flags preserved!
        // Mismatch clears monitor: LDREX [r0], STREX [r1] (fails, clears), STREX [r0] (must fail!)
        b.arm(ldrex(AL, 0b00, 0, 2));
        b.arm(strex(AL, 0b00, 1, 3, 5));
        b.arm(strex(AL, 0b00, 0, 12, 5));
        // CLREX clears monitor
        b.arm(ldrex(AL, 0b00, 0, 2));
        b.arm(clrex());
        b.arm(strex(AL, 0b00, 0, 3, 5));
        // Conditional STREXNE skipped (monitor stays armed) then STREXEQ succeeds!
        b.arm(dp_imm(AL, OP_CMP, true, 3, 0, 1, 0)); // r3 == 1 -> Z=1, C=1
        b.arm(ldrex(AL, 0b00, 0, 2));
        b.arm(strex(NE, 0b00, 0, 12, 6)); // skipped!
        b.arm(strex(EQ, 0b00, 0, 3, 4)); // succeeds!
        // W8 & W16
        b.arm(ldrex(AL, 0b10, 0, 2));
        b.arm(strex(AL, 0b10, 0, 3, 5));
        b.arm(ldrex(AL, 0b11, 0, 2));
        b.arm(strex(AL, 0b11, 0, 3, 6));
        // 64-bit pair LDREXD/STREXD (even registers r6/r7, r4/r5)
        b.arm(ldrex(AL, 0b01, 0, 6));
        b.arm(strex(AL, 0b01, 0, 3, 4));
        b.arm(sel(AL, 12, 8, 9)); // consume GE
        b.arm(mrs_cpsr(AL, 11));
        b.arm(bx(AL, 14));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let mut init = InitState::default();
        init.vfp[0] = 1.5f32.to_bits();
        init.vfp[1] = 2.5f32.to_bits();
        let stats = h.check_3way(
            name,
            &prog,
            entry,
            &init,
            &ram,
            CheckConfig {
                check_turbo,
                check_mmio,
                ..Default::default()
            },
        );
        if name == "excl_slow_mmio" {
            assert!(
                stats.dyn_mmio_events >= 10,
                "expected >=10 exclusive MMIO events, got {}",
                stats.dyn_mmio_events
            );
            assert!(
                stats.direct_slow_hits >= 10
                    && stats.ir_slow_hits >= 10
                    && stats.ir_lazy_slow_hits >= 10
            );
        }
    }

    // 2. Unaligned W32 LDREX/STREX genuinely straddling HEAP_BASE + 0x0FFE -> 0x1002.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, HEAP_BASE + 0x0FFE);
        b.load_imm32(4, 0xAABB_CCDD);
        b.arm(ldrex(AL, 0b00, 0, 2));
        b.arm(strex(AL, 0b00, 0, 3, 4));
        b.arm(mrs_cpsr(AL, 11));
        b.arm(bx(AL, 14));
        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let stats = h.check_3way(
            "excl_unaligned_page_cross_0xffe",
            &prog,
            entry,
            &InitState::default(),
            &ram,
            CheckConfig {
                check_turbo: true,
                check_mmio: true,
                ..Default::default()
            },
        );
        assert!(
            stats.direct_slow_hits >= 2
                && stats.ir_slow_hits >= 2
                && stats.ir_lazy_slow_hits >= 2
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Randomized 3-Way Differential Fuzzer
// ---------------------------------------------------------------------------

#[test]
fn dynarmic_fuzz_3way() {
    let cases: usize = std::env::var("QUENCH_DYNARMIC_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);
    let seed: u64 = std::env::var("QUENCH_DYNARMIC_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xD14A_81C0_F022_0001);

    let mut h = DiffHarness::new();
    let mut master_rng = Rng(seed);
    let mut total_mmio = 0usize;
    let mut total_lazy = 0usize;
    let mut total_excl = 0usize;

    for case in 0..cases {
        let case_seed = master_rng.next_u64();
        let mut rng = Rng(case_seed);
        let bucket = case % 24;
        let label = format!("fuzz_case_{case}_seed_{case_seed:#018x}_b{bucket}");

        if bucket < 4 {
            // Page-group & burst programs (aligned + boundary + intervening ALU + occasional exclusive barriers)
            fuzz_page_group_case(&mut h, &mut rng, &label, &mut total_mmio, &mut total_lazy);
        } else if bucket < 8 {
            // Cold-path & mixed mapped/unmapped MMIO programs (+ occasional exclusive barriers)
            fuzz_cold_path_case(&mut h, &mut rng, &label, &mut total_mmio, &mut total_lazy);
        } else if bucket < 13 {
            // Partial-flag, barrel-shifter edge, conditional diamond, Q/GE programs
            fuzz_partial_flag_case(&mut h, &mut rng, &label, &mut total_lazy);
        } else if bucket < 18 {
            // Exclusive-monitor (`CLREX`, `LDREX{,B,H,D}`, `STREX{,B,H,D}`) + flags/MMIO/page-cross
            fuzz_exclusive_case(&mut h, &mut rng, &label, &mut total_mmio, &mut total_lazy);
            total_excl += 1;
        } else if bucket < 21 {
            // Thumb-1 + ARM interworking & calls
            fuzz_thumb_case(&mut h, &mut rng, &label, &mut total_lazy);
        } else {
            // VFPv2 scalar + VCMP/VMRS + VCVT
            fuzz_vfp_case(&mut h, &mut rng, &label, &mut total_lazy);
        }
    }

    assert!(total_mmio > 0, "expected fuzzer to exercise MMIO slow paths");
    assert!(total_lazy >= cases, "expected fuzzer to lazily compile every case");
    assert!(
        total_excl > 0 || cases < 14,
        "expected fuzzer to exercise exclusive monitor cases"
    );
    println!(
        "dynarmic_fuzz_3way PASSED: {cases} cases (seed={seed:#018x}, excl_cases={total_excl}, mmio_events={total_mmio}, lazy_compiled={total_lazy})"
    );
}

fn emit_rand_exclusive(b: &mut Builder, rng: &mut Rng, addr_regs: &[u32], avoid_dest_mask: u32) {
    let all_conds = [AL, AL, AL, AL, EQ, NE, CS, CC, MI, PL, VS, VC, HI, LS, GE, LT, GT, LE];
    let cond = *rng.choose(&all_conds);
    let rn = *rng.choose(addr_regs);
    match rng.range(5) {
        0 => {
            b.arm(clrex());
        }
        1..=2 => {
            let size = rng.range(4);
            let rd = if size == 0b01 {
                let mut r = rng.range(6) * 2;
                while (avoid_dest_mask & (3u32 << r)) != 0 {
                    r = (r + 2) % 12;
                }
                r
            } else {
                let mut r = 2 + rng.range(10);
                while (avoid_dest_mask & (1u32 << r)) != 0 {
                    r = 2 + ((r - 1) % 10);
                }
                r
            };
            b.arm(ldrex(cond, size, rn, rd));
        }
        _ => {
            let size = rng.range(4);
            let rm = if size == 0b01 {
                rng.range(6) * 2
            } else {
                rng.range(12)
            };
            let forbidden = avoid_dest_mask
                | (1u32 << rn)
                | if size == 0b01 {
                    3u32 << rm
                } else {
                    1u32 << rm
                };
            let mut rd = 2u32;
            let start = rng.range(10);
            for step in 0..10 {
                let cand = 2 + ((start + step) % 10);
                if (forbidden & (1u32 << cand)) == 0 {
                    rd = cand;
                    break;
                }
            }
            if (forbidden & (1u32 << rd)) != 0 {
                b.arm(clrex());
            } else {
                b.arm(strex(cond, size, rn, rd, rm));
            }
        }
    }
}

fn rand_init(rng: &mut Rng) -> InitState {
    let mut init = InitState::default();
    for i in 0..13 {
        init.r[i] = match rng.range(10) {
            0 => 0,
            1 => 1,
            2 => 0x7FFF_FFFF,
            3 => 0x8000_0000,
            4 => 0xFFFF_FFFF,
            5 => 32,
            6 => 0x100,
            _ => rng.next_u32(),
        };
    }
    init.n = rng.bool() as u8;
    init.z = rng.bool() as u8;
    init.c = rng.bool() as u8;
    init.v = rng.bool() as u8;
    init.q = rng.bool() as u8;
    init.ge = (rng.next_u32() & 0xF) as u8;
    init.fpscr = if rng.bool() { FPSCR_RUNFAST } else { FPSCR_DEFAULT };
    init
}

fn fuzz_page_group_case(
    h: &mut DiffHarness,
    rng: &mut Rng,
    label: &str,
    total_mmio: &mut usize,
    total_lazy: &mut usize,
) {
    let ram = RamInit::seeded(rng);
    let init = rand_init(rng);
    let mut b = Builder::new(CODE_BASE);
    let entry = b.addr();
    let use_slow = rng.range(4) == 0;
    let base = if use_slow {
        SLOW_BASE + 0x100 + (rng.range(64) * 4)
    } else if rng.bool() {
        HEAP_BASE + 0x0FE0 + rng.range(64)
    } else {
        HEAP_BASE + 0x400 + (rng.range(256) * 4)
    };
    b.load_imm32(0, base);
    b.arm(dp_imm(AL, OP_ADD, true, 1, 2, 0x11, 0)); // live flags before burst

    let ops = 6 + rng.range(12);
    for _ in 0..ops {
        let rt = 2 + rng.range(10); // avoid r0 (base), r1 (flag seed), r12+
        let off = rng.range(48) * if rng.bool() { 1 } else { 4 };
        let up = rng.bool();
        match rng.range(11) {
            0..=1 => b.arm(ldr_str_imm(AL, true, false, true, up, false, 0, rt, off & 0xFF)),
            2..=3 => b.arm(ldr_str_imm(AL, false, false, true, up, false, 0, rt, off & 0xFF)),
            4 => b.arm(ldr_str_imm(AL, rng.bool(), true, true, up, false, 0, rt, off & 0xFF)),
            5 => b.arm(extra_mem_imm(AL, true, up, false, true, 1 + rng.range(3), 0, rt, off & 0x7E)),
            6 => b.arm(extra_mem_imm(AL, true, up, false, false, 1, 0, rt, off & 0x7E)),
            7 => {
                // Intervening pure ALU op inside page_group!
                let op = [OP_ADD, OP_SUB, OP_EOR, OP_ORR, OP_AND][rng.range_usize(5)];
                let rn = 2 + rng.range(10);
                let rm = 2 + rng.range(10);
                b.arm(dp_reg_imm(AL, op, false, rn, rt, rm, rng.range(4), rng.range(16)))
            }
            8 => b.arm(vfp_vldr_s(AL, rng.range(16), 0, up, off & 0x7C)),
            9 => b.arm(vfp_vstr_s(AL, rng.range(16), 0, up, off & 0x7C)),
            _ => {
                emit_rand_exclusive(&mut b, rng, &[0], 0b11);
                continue;
            }
        };
    }
    b.arm(mrs_cpsr(AL, 12));
    b.arm(bx(AL, 14));

    let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
    let stats = h.check_3way(
        label,
        &prog,
        entry,
        &init,
        &ram,
        CheckConfig {
            check_turbo: !use_slow,
            check_mmio: use_slow,
            ..Default::default()
        },
    );
    *total_mmio += stats.dyn_mmio_events;
    *total_lazy += stats.lazy_compiled;
}

fn fuzz_cold_path_case(
    h: &mut DiffHarness,
    rng: &mut Rng,
    label: &str,
    total_mmio: &mut usize,
    total_lazy: &mut usize,
) {
    let ram = RamInit::seeded(rng);
    let init = rand_init(rng);
    let mut b = Builder::new(CODE_BASE);
    let entry = b.addr();
    let mix_base = if rng.bool() {
        MIXED_BASE + 0x0FF0 + rng.range(24)
    } else {
        SLOW_BASE + 0x200 + rng.range(128)
    };
    b.load_imm32(0, mix_base);
    b.arm(dp_imm(AL, OP_ADD, true, 1, 2, 1, 0));
    b.arm(dp_imm(AL, OP_AND, true, 2, 3, 0xFF, 0)); // partial live flags before cold stub!

    let n = 4 + rng.range(8);
    for _ in 0..n {
        let rt = 4 + rng.range(7);
        let off = rng.range(28);
        match rng.range(7) {
            0 => b.arm(ldr_str_imm(AL, true, false, true, true, false, 0, rt, off)),
            1 => b.arm(ldr_str_imm(AL, false, false, true, true, false, 0, rt, off)),
            2 => b.arm(ldr_str_imm(AL, rng.bool(), true, true, true, false, 0, rt, off)),
            3 => b.arm(extra_mem_imm(AL, true, true, false, true, 1, 0, rt, off & !1)),
            4 => b.arm(extra_mem_imm(AL, true, true, false, false, 1, 0, rt, off & !1)),
            5 => b.arm(dp_reg_imm(AL, OP_ADC, false, rt, rt, 3, LSL, 0)),
            _ => {
                emit_rand_exclusive(&mut b, rng, &[0], 0b11);
                continue;
            }
        };
    }
    b.arm(mrs_cpsr(AL, 12));
    b.arm(bx(AL, 14));

    let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
    let stats = h.check_3way(
        label,
        &prog,
        entry,
        &init,
        &ram,
        CheckConfig {
            check_turbo: false,
            check_mmio: true,
            ..Default::default()
        },
    );
    *total_mmio += stats.dyn_mmio_events;
    *total_lazy += stats.lazy_compiled;
}

fn fuzz_partial_flag_case(
    h: &mut DiffHarness,
    rng: &mut Rng,
    label: &str,
    total_lazy: &mut usize,
) {
    let ram = RamInit::default();
    let mut init = rand_init(rng);
    let shift_edges = [0u32, 1, 7, 15, 31, 32, 33, 64, 255, 256, 257];
    init.r[10] = *rng.choose(&shift_edges);
    init.r[11] = *rng.choose(&shift_edges);

    let mut b = Builder::new(CODE_BASE);
    let entry = b.addr();
    let all_conds = [AL, AL, AL, EQ, NE, CS, CC, MI, PL, VS, VC, HI, LS, GE, LT, GT, LE];
    let dp_ops = [
        OP_AND, OP_EOR, OP_SUB, OP_RSB, OP_ADD, OP_ADC, OP_SBC, OP_RSC, OP_TST, OP_TEQ, OP_CMP,
        OP_CMN, OP_ORR, OP_MOV, OP_BIC, OP_MVN,
    ];
    let n = 8 + rng.range(16);
    for _ in 0..n {
        let cond = *rng.choose(&all_conds);
        let rd = rng.range(10);
        let rn = rng.range(10);
        let rm = rng.range(10);
        match rng.range(8) {
            0..=1 => {
                let op = *rng.choose(&dp_ops);
                let rn = if matches!(op, OP_MOV | OP_MVN) { 0 } else { rn };
                let rd = if matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) { 0 } else { rd };
                b.arm(dp_imm(cond, op, true, rn, rd, rng.next_u32() & 0xFF, rng.range(16)));
            }
            2..=3 => {
                let op = *rng.choose(&dp_ops);
                let s = matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) || rng.bool();
                let rn = if matches!(op, OP_MOV | OP_MVN) { 0 } else { rn };
                let rd = if matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) { 0 } else { rd };
                b.arm(dp_reg_imm(cond, op, s, rn, rd, rm, rng.range(4), rng.range(32)));
            }
            4 => {
                let op = *rng.choose(&dp_ops);
                let s = matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) || rng.bool();
                let rn = if matches!(op, OP_MOV | OP_MVN) { 0 } else { rn };
                let rd = if matches!(op, OP_TST | OP_TEQ | OP_CMP | OP_CMN) { 0 } else { rd };
                let rs = if rng.bool() { 10 } else { 11 };
                b.arm(dp_reg_reg(cond, op, s, rn, rd, rm, rng.range(4), rs));
            }
            5 => {
                b.arm(mul(cond, rng.bool(), rd, rn, rm));
            }
            6 => {
                b.arm(mrs_cpsr(cond, rd));
            }
            _ => {
                match rng.range(4) {
                    0 => b.arm(qadd_sub(cond, rng.range(4), rd, rm, rn)),
                    1 => b.arm(ssat(cond, rng.range(32), rd, rn, rng.bool(), rng.range(32))),
                    2 => b.arm(usat(cond, rng.range(32), rd, rn, rng.bool(), rng.range(32))),
                    _ => b.arm(sel(cond, rd, rn, rm)),
                };
            }
        };
    }
    b.arm(mrs_cpsr(AL, 12));
    b.arm(bx(AL, 14));

    let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
    let stats = h.check_3way(
        label,
        &prog,
        entry,
        &init,
        &ram,
        CheckConfig {
            check_turbo: true,
            ..Default::default()
        },
    );
    *total_lazy += stats.lazy_compiled;
}

fn fuzz_exclusive_case(
    h: &mut DiffHarness,
    rng: &mut Rng,
    label: &str,
    total_mmio: &mut usize,
    total_lazy: &mut usize,
) {
    let ram = RamInit::seeded(rng);
    let init = rand_init(rng);
    let mut b = Builder::new(CODE_BASE);
    let entry = b.addr();

    let (base0, base1, is_slow) = match rng.range(4) {
        0 => (
            HEAP_BASE + 0x200 + (rng.range(64) * 8),
            HEAP_BASE + 0x200 + (rng.range(64) * 8),
            false,
        ),
        1 => (
            HEAP_BASE + 0x0FF8 + (rng.range(4) * 4),
            HEAP_BASE + 0x0FF8 + (rng.range(4) * 4),
            false,
        ),
        2 => (
            SLOW_BASE + 0x100 + (rng.range(32) * 8),
            SLOW_BASE + 0x100 + (rng.range(32) * 8),
            true,
        ),
        _ => (
            MIXED_BASE + 0x0FF0 + (rng.range(6) * 4),
            MIXED_BASE + 0x0FF0 + (rng.range(6) * 4),
            true,
        ),
    };
    b.load_imm32(0, base0);
    b.load_imm32(1, base1);
    b.arm(dp_imm(AL, OP_ADD, true, 2, 3, 0x13, 0));

    let all_conds = [AL, AL, AL, EQ, NE, CS, CC, MI, PL, VS, VC, HI, LS, GE, LT, GT, LE];
    let n = 8 + rng.range(14);
    for _ in 0..n {
        match rng.range(10) {
            0..=5 => emit_rand_exclusive(&mut b, rng, &[0, 1], 0b11),
            6 => {
                let cond = *rng.choose(&all_conds);
                let op = [OP_ADD, OP_SUB, OP_ADC, OP_AND, OP_ORR, OP_EOR, OP_CMP][rng.range_usize(7)];
                let rd = 2 + rng.range(10);
                let rn = 2 + rng.range(10);
                let rm = 2 + rng.range(10);
                let s = op == OP_CMP || rng.bool();
                let rd = if op == OP_CMP { 0 } else { rd };
                b.arm(dp_reg_imm(cond, op, s, rn, rd, rm, rng.range(4), rng.range(16)));
            }
            7 => {
                let rd = 2 + rng.range(10);
                b.arm(mrs_cpsr(AL, rd));
            }
            8 => {
                let rd = 2 + rng.range(10);
                let rn = 2 + rng.range(10);
                let rm = 2 + rng.range(10);
                if rng.bool() {
                    b.arm(qadd_sub(AL, rng.range(4), rd, rm, rn));
                } else {
                    b.arm(sel(AL, rd, rn, rm));
                }
            }
            _ => {
                let rn = if rng.bool() { 0 } else { 1 };
                let rt = 2 + rng.range(10);
                let off = rng.range(8) * 4;
                b.arm(ldr_str_imm(AL, rng.bool(), false, true, true, false, rn, rt, off));
            }
        }
    }
    b.arm(mrs_cpsr(AL, 12));
    b.arm(bx(AL, 14));

    let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
    let stats = h.check_3way(
        label,
        &prog,
        entry,
        &init,
        &ram,
        CheckConfig {
            check_turbo: !is_slow,
            check_mmio: is_slow,
            ..Default::default()
        },
    );
    *total_mmio += stats.dyn_mmio_events;
    *total_lazy += stats.lazy_compiled;
}

fn fuzz_thumb_case(
    h: &mut DiffHarness,
    rng: &mut Rng,
    label: &str,
    total_lazy: &mut usize,
) {
    let ram = RamInit::seeded(rng);
    let init = rand_init(rng);
    let mut b = Builder::new(CODE_BASE);
    let entry = b.addr();
    b.arm(ldm_stm(AL, true, false, true, false, 13, 0x4000)); // push {lr}
    let j_th = b.arm(0);
    b.arm(mrs_cpsr(AL, 7));
    b.arm(ldm_stm(AL, false, true, true, true, 13, 0x4000)); // pop {lr}
    b.arm(bx(AL, 14));
    b.align4();

    let th_fn = b.addr();
    b.thumb(0xB500); // push {lr}
    b.thumb(0xB088); // sub sp, #0x20 (private scratch frame)
    let n = 6 + rng.range(12);
    for _ in 0..n {
        let rd = rng.range(7) as u16;
        let rn = rng.range(7) as u16;
        let rm = rng.range(7) as u16;
        match rng.range(10) {
            0 => b.thumb((rng.range(3) as u16) << 11 | ((rng.range(32) as u16) << 6) | (rn << 3) | rd), // LSL/LSR/ASR imm
            1 => b.thumb(0x1800 | (rm << 6) | (rn << 3) | rd), // ADDS reg
            2 => b.thumb(0x1A00 | (rm << 6) | (rn << 3) | rd), // SUBS reg
            3 => b.thumb(0x2000 | (rd << 8) | (rng.next_u32() as u16 & 0xFF)), // MOVS imm
            4 => b.thumb(0x3000 | (rd << 8) | (rng.next_u32() as u16 & 0xFF)), // ADDS imm
            5 => b.thumb(0x3800 | (rd << 8) | (rng.next_u32() as u16 & 0xFF)), // SUBS imm
            6 => b.thumb(0x4000 | ((rng.range(16) as u16) << 6) | (rn << 3) | rd), // Thumb ALU op
            7 => b.thumb(0x4280 | (rn << 3) | rd), // CMP reg
            8 => b.thumb(0x9000 | (rd << 8) | (1 + rng.range(7) as u16)), // STR rd, [sp, #4..=28] (preserve saved lr at [sp, #0])
            _ => b.thumb(0x9800 | (rd << 8) | (rng.range(8) as u16)), // LDR rd, [sp, #imm]
        };
    }
    b.thumb(0xB008); // add sp, #0x20
    b.thumb(0xBD00); // pop {pc}
    b.patch_arm(j_th, blx_thumb(j_th, th_fn));

    let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
    let stats = h.check_3way(
        label,
        &prog,
        entry,
        &init,
        &ram,
        CheckConfig {
            check_turbo: false, // ARM caller reads CPSR immediately after BLX return (unspecified in Turbo AAPCS)
            ..Default::default()
        },
    );
    *total_lazy += stats.lazy_compiled;
}

fn fuzz_vfp_case(
    h: &mut DiffHarness,
    rng: &mut Rng,
    label: &str,
    total_lazy: &mut usize,
) {
    let ram = RamInit::default();
    let mut init = rand_init(rng);
    let f32_edges: &[f32] = &[
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 3.5, -7.25, 1e6, -1e6, 1e-6, f32::NAN,
    ];
    for i in 0..16 {
        init.vfp[i] = rng.choose(f32_edges).to_bits();
    }
    // Keep FPSCR RunFast in half the cases, IEEE default in the other half.
    init.fpscr = if rng.bool() { FPSCR_RUNFAST } else { FPSCR_DEFAULT };

    let mut b = Builder::new(CODE_BASE);
    let entry = b.addr();
    let n = 6 + rng.range(10);
    for _ in 0..n {
        let sd = rng.range(16);
        let sn = rng.range(16);
        let sm = rng.range(16);
        match rng.range(8) {
            0 => b.arm(vfp_dp(AL, false, 3, false, sd, sn, sm)), // VADD
            1 => b.arm(vfp_dp(AL, false, 3, true, sd, sn, sm)), // VSUB
            2 => b.arm(vfp_dp(AL, false, 2, false, sd, sn, sm)), // VMUL
            3 => b.arm(vfp_dp(AL, false, 8, false, sd, sn, sm)), // VDIV
            4 => b.arm(vfp_ext_sd(AL, false, 0, true, sd, sm)), // VABS
            5 => b.arm(vfp_ext_sd(AL, false, 1, false, sd, sm)), // VNEG
            6 => {
                b.arm(vfp_vcmp(AL, false, false, false, sn, sm));
                b.arm(vmrs_apsr(AL))
            }
            _ => {
                let dd = rng.range(8);
                b.arm(vfp_cvt_f64_f32(dd, sn));
                b.arm(vfp_cvt_f32_f64(sd, dd))
            }
        };
    }
    b.arm(mrs_cpsr(AL, 12));
    b.arm(bx(AL, 14));

    let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
    let stats = h.check_3way(
        label,
        &prog,
        entry,
        &init,
        &ram,
        CheckConfig {
            check_turbo: true,
            allow_nan_payload_diff: true,
            allow_f64_nan_diff: true,
            ..Default::default()
        },
    );
    *total_lazy += stats.lazy_compiled;
}

// ---------------------------------------------------------------------------
// 6. Targeted Audit Additions (Ungrouped Slow FP, VFP Arith/CVT, Diamonds, Cold LDM, Thumb Slow)
// ---------------------------------------------------------------------------

#[test]
fn dynarmic_diff_ungrouped_slow_fp_and_cold_ldm() {
    let mut h = DiffHarness::new();
    let mut rng = Rng(0x5555_6666_7777_8888);
    let ram = RamInit::seeded(&mut rng);

    // 6a. Barrier-separated ungrouped single VLDR/VSTR (.f32 & .f64) on SLOW_BASE, MIXED_BASE,
    //     and page-crossing HEAP_BASE with live dirty unpinned GPRs and live partial NZCV/Q/GE.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.load_imm32(0, SLOW_BASE + 0x20);
        b.load_imm32(1, MIXED_BASE + 0x0FFE); // straddles page 0 -> unmapped page 1
        b.load_imm32(2, HEAP_BASE + 0x0FFE); // straddles mapped page 0 -> mapped page 1
        b.arm(dp_imm(AL, OP_ADD, true, 5, 6, 0x11, 0));
        b.arm(qadd_sub(AL, 0, 7, 5, 6)); // sets Q
        b.arm(media_par(AL, 1, 5, 8, 4, 6)); // sets GE
        b.arm(dp_reg_imm(AL, OP_ADD, false, 7, 9, 8, LSL, 3)); // dirty unpinned r9
        b.arm(dp_reg_imm(AL, OP_SUB, false, 8, 10, 6, LSR, 1)); // dirty unpinned r10
        // Separate every FP access with a conditional branch barrier so page_group never merges them.
        b.arm(dp_imm(AL, OP_CMP, true, 5, 0, 0, 0));
        let j1 = b.arm(0);
        let l1 = b.addr();
        b.arm(vfp_vstr_s(AL, 14, 0, true, 0));
        b.arm(dp_imm(AL, OP_CMP, true, 5, 0, 1, 0));
        let j2 = b.arm(0);
        let l2 = b.addr();
        b.arm(vfp_vldr_s(AL, 15, 0, true, 0));
        b.arm(dp_imm(AL, OP_CMP, true, 5, 0, 2, 0));
        let j3 = b.arm(0);
        let l3 = b.addr();
        b.arm(vfp_vstr_d(AL, 7, 0, true, 8));
        b.arm(dp_imm(AL, OP_CMP, true, 5, 0, 3, 0));
        let j4 = b.arm(0);
        let l4 = b.addr();
        b.arm(vfp_vldr_d(AL, 8, 0, true, 8));
        // Unaligned mixed & heap cross-page single FP accesses
        let l5 = b.addr();
        b.arm(vfp_vstr_s(AL, 14, 1, true, 0));
        b.arm(dp_imm(AL, OP_CMP, true, 5, 0, 4, 0));
        let j5 = b.arm(0);
        let l6 = b.addr();
        b.arm(vfp_vldr_d(AL, 9, 2, true, 0));
        b.arm(sel(AL, 11, 9, 10)); // consume GE
        b.arm(mrs_cpsr(AL, 12)); // observe Q/GE/NZCV
        b.arm(bx(AL, 14));
        b.patch_arm(j1, b_cond(EQ, j1, l1));
        b.patch_arm(j2, b_cond(EQ, j2, l2));
        b.patch_arm(j3, b_cond(EQ, j3, l3));
        b.patch_arm(j4, b_cond(EQ, j4, l4));
        b.patch_arm(j5, b_cond(EQ, j5, l6));
        let _ = l5;

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        let mut init = InitState::default();
        init.r[5] = 0x7FFF_FFFF;
        init.vfp[14] = 0x3F80_0000;
        init.vfp[15] = 0x4000_0000;
        let stats = h.check_3way(
            "ungrouped_slow_fp_and_q_ge",
            &prog,
            entry,
            &init,
            &ram,
            CheckConfig {
                check_turbo: false,
                check_mmio: true,
                ..Default::default()
            },
        );
        assert!(stats.dyn_mmio_events >= 7, "expected >=7 slow FP MMIO events, got {}", stats.dyn_mmio_events);
        assert!(stats.direct_slow_hits >= 8 && stats.ir_slow_hits >= 8 && stats.ir_lazy_slow_hits >= 8);
    }

    // 6b. Multi-block Bcc diamond merging partial live flags + LDM/STM on SLOW_BASE/MIXED_BASE
    //     + negative min_disp backward crossing + Thumb-1 SLOW_BASE/page-crossing.
    {
        let mut b = Builder::new(CODE_BASE);
        let entry = b.addr();
        b.arm(dp_reg_imm(AL, OP_CMP, true, 0, 0, 1, LSL, 0));
        let j_else = b.arm(0);
        // Then: ADDS setting V/C
        b.arm(dp_reg_imm(AL, OP_ADD, true, 2, 3, 4, LSL, 0));
        let j_merge = b.arm(0);
        let l_else = b.addr();
        // Else: ANDS preserving C & V from CMP!
        b.arm(dp_imm(AL, OP_AND, true, 2, 3, 0xFF, 0));
        let l_merge = b.addr();
        b.arm(dp_reg_imm(AL, OP_ADC, false, 3, 5, 4, LSL, 0));
        b.arm(dp_imm(VS, OP_ADD, false, 5, 5, 0x77, 0));
        b.arm(mrs_cpsr(AL, 6));
        // LDM/STM on SLOW_BASE and straddling MIXED_BASE
        b.load_imm32(7, SLOW_BASE + 0x100);
        b.arm(ldm_stm(AL, false, true, false, false, 7, 0x000F)); // STMIA {r0-r3}
        b.arm(ldm_stm(AL, true, false, false, true, 7, 0x00F0)); // LDMDB {r4-r7}
        b.load_imm32(8, MIXED_BASE + 0x0FF8);
        b.arm(ldm_stm(AL, false, true, false, false, 8, 0x000F)); // straddles page 0 -> page 1!
        b.arm(ldm_stm(AL, false, true, false, true, 8, 0x0303)); // reads page 0 + page 1!
        // Negative min_disp backward crossing on HEAP_BASE
        b.load_imm32(9, HEAP_BASE + 0x1004);
        b.arm(ldr_str_imm(AL, true, false, true, false, false, 9, 10, 0x120)); // -0x120 (page 0)
        b.arm(dp_reg_imm(AL, OP_EOR, false, 10, 10, 5, LSL, 0));
        b.arm(ldr_str_imm(AL, false, false, true, false, false, 9, 10, 0x100)); // -0x100 (page 0)
        b.arm(ldr_str_imm(AL, false, false, true, true, false, 9, 10, 0x04)); // +4 (page 1)
        // Call Thumb helper accessing SLOW_BASE & unaligned HEAP crossing
        b.arm(ldm_stm(AL, true, false, true, false, 13, 0x4000)); // push {lr}
        b.load_imm32(0, SLOW_BASE + 0x200);
        b.load_imm32(1, HEAP_BASE + 0x0FFE);
        let j_th = b.arm(0);
        b.arm(ldm_stm(AL, false, true, true, true, 13, 0x4000)); // pop {lr}
        b.arm(bx(AL, 14));
        b.align4();
        let th_fn = b.addr();
        b.thumb(0x6802); // ldr r2, [r0]
        b.thumb(0x6042); // str r2, [r0, #4]
        b.thumb(0x880B); // ldrh r3, [r1]
        b.thumb(0x680C); // ldr r4, [r1] (cross-page!)
        b.thumb(0x6044); // str r4, [r1, #4]
        b.thumb(0x4770); // bx lr
        b.patch_arm(j_else, b_cond(EQ, j_else, l_else));
        b.patch_arm(j_merge, b_cond(AL, j_merge, l_merge));
        b.patch_arm(j_th, blx_thumb(j_th, th_fn));

        let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
        for (a, bv) in [(1u32, 2u32), (5, 5)] {
            let mut init = InitState::default();
            init.r[0] = a;
            init.r[1] = bv;
            init.r[2] = 0x7FFF_FFFF;
            init.r[4] = 1;
            let stats = h.check_3way(
                &format!("diamond_cold_ldm_thumb_{a}_{bv}"),
                &prog,
                entry,
                &init,
                &ram,
                CheckConfig {
                    check_turbo: false,
                    check_mmio: true,
                    ..Default::default()
                },
            );
            assert!(stats.dyn_mmio_events >= 14, "expected >=14 MMIO events, got {}", stats.dyn_mmio_events);
            assert!(stats.direct_slow_hits >= 15 && stats.ir_slow_hits >= 15);
        }
    }
}

#[test]
fn dynarmic_diff_vfp_arith_and_cvt() {
    let mut h = DiffHarness::new();
    let ram = RamInit::default();

    let mut b = Builder::new(CODE_BASE);
    let entry = b.addr();
    // VMLA/VMLS/VSQRT on f32 & f64 (including d8..d15)
    b.arm(vfp_dp(AL, false, 0, false, 2, 0, 1)); // VMLA.F32 s2, s0, s1
    b.arm(vfp_dp(AL, false, 0, true, 3, 0, 1)); // VMLS.F32 s3, s0, s1
    b.arm(vfp_ext_sd(AL, false, 1, true, 4, 0)); // VSQRT.F32 s4, s0
    b.arm(vfp_dp(AL, true, 0, false, 9, 8, 10)); // VMLA.F64 d9, d8, d10
    b.arm(vfp_dp(AL, true, 8, false, 11, 8, 10)); // VDIV.F64 d11, d8, d10
    b.arm(vfp_ext_sd(AL, true, 1, true, 12, 8)); // VSQRT.F64 d12, d8
    // VCVT int <-> float (signed/unsigned, RZ and FPSCR RMode)
    b.arm(vfp_cvt_int_f(false, true, true, 5, 0)); // VCVT.S32.F32 s5, s0
    b.arm(vfp_cvt_int_f(false, false, true, 6, 0)); // VCVT.U32.F32 s6, s0
    b.arm(vfp_cvt_int_f(true, true, false, 7, 8)); // VCVTR.S32.F64 s7, d8
    b.arm(vfp_cvt_int_f(true, false, true, 13, 8)); // VCVT.U32.F64 s13, d8
    b.arm(vfp_cvt_f_int(false, true, 14, 5)); // VCVT.F32.S32 s14, s5
    b.arm(vfp_cvt_f_int(true, false, 13, 6)); // VCVT.F64.U32 d13, s6
    // VCMP.F64 + VCMPE + VMRS APSR_nzcv + VMRS FPSCR
    b.arm(vfp_vcmp(AL, true, false, false, 8, 10));
    b.arm(vmrs_apsr(AL));
    b.arm(mrs_cpsr(AL, 2));
    b.arm(vfp_vcmp(AL, false, true, false, 0, 1)); // VCMPE.F32
    b.arm(vmrs_apsr(AL));
    b.arm(vmrs_fpscr(AL, 3));
    // Mask out sticky IEEE exception flags [7:0] & unimplemented QC/AHP bits before comparing r3.
    b.load_imm32(5, FPSCR_CMP_MASK);
    b.arm(dp_reg_imm(AL, OP_AND, false, 3, 3, 5, LSL, 0));
    b.arm(vmov_rt_s(4, 5));
    b.arm(vmov_s_rt(15, 4));
    b.arm(bx(AL, 14));

    let prog = b.into_program(vec![(entry, SeedSource::Entry)]);
    let cases: &[(f32, f32, f64, f64, u32)] = &[
        (9.0, 2.5, 16.0, 3.0, FPSCR_RUNFAST),
        (-3.75, 1.5, 25.5, -4.0, FPSCR_DEFAULT),
        (1e20, 0.0, -1e20, 0.0, FPSCR_RUNFAST),
        (f32::NAN, 1.0, f64::NAN, 2.0, FPSCR_RUNFAST),
        (f32::INFINITY, 2.0, f64::NEG_INFINITY, 2.0, FPSCR_DEFAULT),
    ];
    for (i, &(s0, s1, d8, d10, fpscr)) in cases.iter().enumerate() {
        let mut init = InitState { fpscr, ..Default::default() };
        init.vfp[0] = s0.to_bits();
        init.vfp[1] = s1.to_bits();
        init.vfp[2] = 1.25f32.to_bits();
        init.vfp[3] = (-2.5f32).to_bits();
        let d8b = d8.to_bits();
        let d10b = d10.to_bits();
        let d9b = 4.5f64.to_bits();
        init.vfp[16] = d8b as u32;
        init.vfp[17] = (d8b >> 32) as u32;
        init.vfp[18] = d9b as u32;
        init.vfp[19] = (d9b >> 32) as u32;
        init.vfp[20] = d10b as u32;
        init.vfp[21] = (d10b >> 32) as u32;
        h.check_3way(
            &format!("vfp_arith_cvt_{i}"),
            &prog,
            entry,
            &init,
            &ram,
            CheckConfig {
                check_turbo: true,
                allow_nan_payload_diff: true,
                allow_f64_nan_diff: true,
                ..Default::default()
            },
        );
    }
}
