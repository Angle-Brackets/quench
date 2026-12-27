//! Structured and randomized differential verification suites for Quench PPC32:
//! - Unicorn (`PPC32 | BIG_ENDIAN`) vs Quench (`Default`, `Lazy Default`, `Turbo`)
//! - Pure-Rust Gekko Paired-Singles + `psq_*` reference checker vs Quench

use quench::binary::SeedSource;
use quench::{CompileOptions, MemoryMode};
use quench_ppc_fuzz::*;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| {
            let trimmed = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"));
            if let Some(hex) = trimmed {
                u64::from_str_radix(hex, 16).ok()
            } else {
                s.parse().ok()
            }
        })
        .unwrap_or(default)
}

const EDGE_U32: &[u32] = &[
    0x0000_0000,
    0x0000_0001,
    0x0000_0002,
    0x0000_001F,
    0x0000_0020,
    0x0000_003F,
    0x0000_7FFF,
    0x0000_8000,
    0x0000_FFFF,
    0x7FFF_FFFF,
    0x8000_0000,
    0x8000_0001,
    0xFFFF_FFFE,
    0xFFFF_FFFF,
    0x1234_5678,
    0xA55A_C33C,
    0xDEAD_BEEF,
];

const EDGE_F32: &[f32] = &[
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    1.5,
    -2.5,
    3.25,
    -7.75,
    42.0,
    -100.125,
    1e-6,
    -1e6,
    127.0,
    -128.0,
    255.0,
    32767.0,
    -32768.0,
    65535.0,
];

const EDGE_F64: &[f64] = &[
    0.0,
    -0.0,
    0.25,
    0.5,
    -0.5,
    1.0,
    -1.0,
    1.5,
    -1.5,
    2.5,
    -2.5,
    3.5,
    -3.5,
    1.0 / 3.0,
    -123.456789,
    1e12,
    -1e-12,
    2147483647.0,
    -2147483648.0,
    f64::INFINITY,
    f64::NEG_INFINITY,
];

// ---------------------------------------------------------------------------
// 1. ALU, XER (`SO`/`OV`/`CA`), CR, `rA==0`, mul/div
// ---------------------------------------------------------------------------

#[test]
fn unicorn_diff_alu_xer_cr() {
    let mut h = PpcDiffHarness::new();
    let ram = RamInit::default();

    // Test every integer ALU op, OE=0/1, Rc=0/1, rA==0 on addi/addis, and edge operands.
    let mut b = PpcBuilder::new(CODE_BASE);
    // rA==0 special behavior on addi / addis
    b.emit(addi(10, 0, -17));
    b.emit(addis(11, 0, -2));
    b.emit(addi(12, 3, 123));
    b.emit(addis(13, 3, 0x1234));
    b.emit(addic(14, 4, -1));
    b.emit(addic_rc(15, 5, 1));
    b.emit(subfic(16, 4, 0));
    b.emit(mulli(17, 4, -7));
    // Logical immediates
    b.emit(ori(18, 4, 0x55AA));
    b.emit(oris(18, 18, 0xAA55));
    b.emit(xori(19, 18, 0x0F0F));
    b.emit(xoris(19, 19, 0xF0F0));
    b.emit(andi_rc(20, 19, 0xFFFF));
    b.emit(andis_rc(21, 19, 0x8000));
    // XO-form add/sub/neg family (OE=0 and OE=1, Rc=1)
    b.emit(op_xo(31, 22, 3, 4, true, 266, true)); // addo.
    b.emit(op_xo(31, 23, 3, 4, true, 10, true)); // addco.
    b.emit(op_xo(31, 24, 4, 5, true, 138, true)); // addeo.
    b.emit(op_xo(31, 25, 4, 0, true, 202, true)); // addzeo.
    b.emit(op_xo(31, 26, 5, 0, true, 234, true)); // addmeo.
    b.emit(op_xo(31, 27, 3, 4, true, 40, true)); // subfo.
    b.emit(op_xo(31, 28, 3, 4, true, 8, true)); // subfco.
    b.emit(op_xo(31, 29, 4, 5, true, 136, true)); // subfeo.
    b.emit(op_xo(31, 30, 5, 0, true, 200, true)); // subfzeo.
    b.emit(op_xo(31, 31, 4, 0, true, 232, true)); // subfmeo.
    b.emit(op_xo(31, 6, 4, 0, true, 104, true)); // nego.
    // Multiply family
    b.emit(op_xo(31, 7, 3, 4, true, 235, true)); // mullwo.
    b.emit(op_x(31, 8, 3, 4, 75, true)); // mulhw.
    b.emit(op_x(31, 9, 3, 4, 11, true)); // mulhwu.
    // Logical X-form
    b.emit(op_x(31, 22, 3, 4, 28, true)); // and.
    b.emit(op_x(31, 23, 3, 4, 444, true)); // or.
    b.emit(op_x(31, 24, 3, 4, 316, true)); // xor.
    b.emit(op_x(31, 25, 3, 4, 476, true)); // nand.
    b.emit(op_x(31, 26, 3, 4, 124, true)); // nor.
    b.emit(op_x(31, 27, 3, 4, 284, true)); // eqv.
    b.emit(op_x(31, 28, 3, 4, 60, true)); // andc.
    b.emit(op_x(31, 29, 3, 4, 412, true)); // orc.
    // Compares & CR logicals + mfcr/mtcrf/mcrf
    b.emit(cmpi(0, 3, -5));
    b.emit(cmpli(1, 3, 0x8000));
    b.emit(cmp(2, 3, 4));
    b.emit(cmpl(3, 3, 4));
    b.emit(op_x(19, 4 << 2, 2 << 2, 0, 0, false)); // mcrf cr4, cr2
    b.emit(op_x(19, 20, 0, 8, 257, false)); // crand
    b.emit(op_x(19, 21, 1, 9, 449, false)); // cror
    b.emit(op_x(19, 22, 2, 10, 193, false)); // crxor
    b.emit(op_x(19, 23, 3, 11, 33, false)); // crnor
    b.emit(op_x(19, 24, 0, 5, 129, false)); // crandc
    b.emit(op_x(19, 25, 1, 6, 225, false)); // crnand
    b.emit(op_x(19, 26, 2, 7, 289, false)); // creqv
    b.emit(op_x(19, 27, 3, 4, 417, false)); // crorc
    b.emit(mfcr(30));
    b.emit(mtcrf(0xA5, 30));
    b.emit(mfxer(31));
    b.emit(blr());
    let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);

    let pairs: &[(u32, u32, u32, u32)] = &[
        (0x7FFF_FFFF, 1, 0, 0),
        (0x8000_0000, 0xFFFF_FFFF, 0x8000_0000, 0),
        (0x8000_0000, 0, 0x7FFF_FFFF, XER_CA),
        (0xFFFF_FFFF, 0x0000_0001, 0xFFFF_FFFF, XER_CA),
        (0x1234_5678, 0x9ABC_DEF0, 0x0FED_CBA9, XER_SO | XER_CA),
        (0x0000_0000, 0x0000_0000, 0x0000_0000, 0),
        (0x0000_0005, 0x0000_0005, 0xFFFF_FFFB, XER_OV | XER_SO),
    ];
    for &(r3, r4, r5, xer) in pairs {
        let mut init = InitState::default();
        init.r[3] = r3;
        init.r[4] = r4;
        init.r[5] = r5;
        init.xer = xer;
        h.check_all(
            &format!("alu_{r3:#x}_{r4:#x}_{r5:#x}_xer{xer:#x}"),
            &prog,
            CODE_BASE,
            &init,
            &ram,
            CheckConfig::default(),
        );
    }

    // Division: normal cases (strict match), plus explicit probe of divw/divwu edge cases
    // (divide by 0 and INT_MIN / -1) to document QEMU/Unicorn vs Quench/Gekko behavior.
    let mut b_div = PpcBuilder::new(CODE_BASE);
    b_div.emit(op_xo(31, 10, 3, 4, true, 491, true)); // divwo.
    b_div.emit(op_xo(31, 11, 3, 4, true, 459, true)); // divwuo.
    b_div.emit(blr());
    let prog_div = b_div.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
    for &(a, bv) in &[
        (100u32, 7u32),
        ((-100i32) as u32, 7u32),
        ((-100i32) as u32, (-7i32) as u32),
        (0x8000_0000, 2),
        (0xFFFF_FFFF, 3),
        (0, 1),
    ] {
        let mut init = InitState::default();
        init.r[3] = a;
        init.r[4] = bv;
        h.check_all(
            &format!("div_normal_{a:#x}_{bv:#x}"),
            &prog_div,
            CODE_BASE,
            &init,
            &ram,
            CheckConfig::default(),
        );
    }

    // Probe div-by-0 and INT_MIN/-1 in Unicorn vs Quench (log any QEMU-vs-Gekko difference).
    for &(name, a, bv) in &[
        ("div_pos_by_zero", 42u32, 0u32),
        ("div_neg_by_zero", (-42i32) as u32, 0u32),
        ("div_intmin_by_neg1", 0x8000_0000u32, 0xFFFF_FFFFu32),
    ] {
        let mut init = InitState::default();
        init.r[3] = a;
        init.r[4] = bv;
        let uc_s = h.run_unicorn(&prog_div, CODE_BASE, &init, &ram);
        let (_, m) = PpcDiffHarness::compile_loaded(&prog_div, CompileOptions::default());
        let q_s = h.run_quench(&m, &prog_div, CODE_BASE, &init, &ram, MemoryMode::PageTable, false);
        println!(
            "[probe:{name}] divwo={:#010x}/{:#010x} divwuo={:#010x}/{:#010x} xer={:#010x}/{:#010x} cr={:#010x}/{:#010x} (uc/qch)",
            uc_s.r[10], q_s.r[10], uc_s.r[11], q_s.r[11], uc_s.xer, q_s.xer, uc_s.cr, q_s.cr
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Shifts (`0..63`), Rotates (`MB > ME` wrap), `extsb`/`extsh`/`cntlzw`
// ---------------------------------------------------------------------------

#[test]
fn unicorn_diff_shifts_rotates_bits() {
    let mut h = PpcDiffHarness::new();
    let ram = RamInit::default();

    // Sweep shift amounts 0..=63 (plus 64, 65, 95, 127, -2) for slw, srw, sraw.
    // Note: PPC X-form shifts/logicals/extends/cntlzw encode (rS in 25..21, rA dst in 20..16).
    let mut b = PpcBuilder::new(CODE_BASE);
    b.emit(op_x(31, 3, 10, 4, 24, true)); // slw. r10, r3, r4
    b.emit(op_x(31, 3, 11, 4, 536, true)); // srw. r11, r3, r4
    b.emit(op_x(31, 3, 12, 4, 792, true)); // sraw. r12, r3, r4
    b.emit(op_x(31, 3, 13, 0, 954, true)); // extsb. r13, r3
    b.emit(op_x(31, 3, 14, 0, 922, true)); // extsh. r14, r3
    b.emit(op_x(31, 3, 15, 0, 26, true)); // cntlzw. r15, r3
    // rlwnm. with normal and wrap-around masks (MB > ME)
    b.emit(op_m(23, 3, 16, 4, 4, 27, true));
    b.emit(op_m(23, 3, 17, 4, 28, 3, true)); // MB > ME!
    b.emit(op_m(23, 3, 18, 4, 15, 15, true));
    b.emit(op_m(23, 3, 19, 4, 16, 15, true)); // full wrap!
    b.emit(blr());
    let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);

    let shift_vals: Vec<u32> = (0..64u32).chain([64, 65, 95, 127, 0xFFFF_FFFE]).collect();
    for &src in &[0x0000_0000u32, 0x0000_0001, 0x8000_0000, 0x8000_0001, 0xA55A_C38F, 0xFFFF_FFFF] {
        for &sh in &shift_vals {
            let mut init = InitState::default();
            init.r[3] = src;
            init.r[4] = sh;
            init.xer = if (sh & 1) != 0 { XER_CA } else { 0 };
            h.check_all(
                &format!("shift_{src:#x}_{sh:#x}"),
                &prog,
                CODE_BASE,
                &init,
                &ram,
                CheckConfig { check_turbo: sh == 0 || sh == 31 || sh == 32 || sh == 63, check_lazy: sh == 0 || sh == 31 || sh == 32 || sh == 63, ..Default::default() },
            );
        }
    }

    // srawi across all SH = 0..=31 plus rlwinm/rlwimi across MB <= ME and MB > ME.
    let mut b2 = PpcBuilder::new(CODE_BASE);
    for sh in 0..32u32 {
        b2.emit(op_x(31, 3, 10, sh, 824, true)); // srawi. r10, r3, sh
        b2.emit(mfxer(11));
        b2.emit(op_x(31, 12, 12, 10, 316, false)); // xor r12, r12, r10
        b2.emit(op_x(31, 13, 13, 11, 316, false)); // xor r13, r13, r11
    }
    for &(sh, mb, me) in &[
        (0u32, 0u32, 31u32),
        (4, 0, 27),
        (4, 4, 31),
        (7, 28, 3),
        (16, 16, 15),
        (31, 31, 0),
        (13, 20, 5),
        (0, 8, 15),
        (0, 15, 8),
    ] {
        b2.emit(op_m(21, 3, 14, sh, mb, me, true)); // rlwinm.
        b2.emit(op_m(20, 3, 15, sh, mb, me, true)); // rlwimi.
    }
    b2.emit(blr());
    let prog2 = b2.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
    for &src in EDGE_U32 {
        let mut init = InitState::default();
        init.r[3] = src;
        init.r[15] = 0x5A5A_A5A5;
        h.check_all(
            &format!("srawi_rlw_{src:#x}"),
            &prog2,
            CODE_BASE,
            &init,
            &ram,
            CheckConfig::default(),
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Memory (BE scalar, update, `*brx`, `lmw`/`stmw`) & Branches
// ---------------------------------------------------------------------------

#[test]
fn unicorn_diff_memory_and_branches() {
    let mut h = PpcDiffHarness::new();
    let mut rng = Rng(0xABCD_1234_5678_EF01);
    let ram = RamInit::seeded(&mut rng);

    // 3a. BE scalar, update, indexed, byte-reversed `*brx`, `lmw`/`stmw`.
    {
        let mut b = PpcBuilder::new(CODE_BASE);
        b.load_imm32(3, RAM_BASE + 0x100);
        b.load_imm32(4, 0x1122_3344);
        b.load_imm32(5, 0xAABB_CCDD);
        b.load_imm32(6, 0x10);
        b.emit(op_d(36, 4, 3, 0)); // stw
        b.emit(op_d(37, 5, 3, 8)); // stwu (r3 += 8)
        b.emit(op_d(38, 4, 3, 4)); // stb
        b.emit(op_d(39, 5, 3, 6)); // stbu
        b.emit(op_d(44, 4, 3, 8)); // sth
        b.emit(op_d(45, 5, 3, 12)); // sthu
        b.emit(op_d(32, 7, 3, -12i16 as u16)); // lwz
        b.emit(op_d(33, 8, 3, 4)); // lwzu
        b.emit(op_d(34, 9, 3, 1)); // lbz
        b.emit(op_d(35, 10, 3, 2)); // lbzu
        b.emit(op_d(40, 11, 3, 2)); // lhz
        b.emit(op_d(41, 12, 3, 4)); // lhzu
        b.emit(op_d(42, 13, 3, 0)); // lha
        b.emit(op_d(43, 14, 3, 2)); // lhau
        // Indexed + update + byte-reversed
        b.emit(op_x(31, 4, 3, 6, 151, false)); // stwx
        b.emit(op_x(31, 5, 3, 6, 183, false)); // stwux
        b.emit(op_x(31, 4, 3, 6, 662, false)); // stwbrx
        b.emit(op_x(31, 5, 3, 6, 918, false)); // sthbrx
        b.emit(op_x(31, 15, 3, 6, 534, false)); // lwbrx
        b.emit(op_x(31, 16, 3, 6, 790, false)); // lhbrx
        b.emit(op_x(31, 17, 3, 6, 23, false)); // lwzx
        b.emit(op_x(31, 18, 3, 6, 55, false)); // lwzux
        b.emit(op_x(31, 19, 3, 6, 87, false)); // lbzx
        b.emit(op_x(31, 20, 3, 6, 119, false)); // lbzux
        b.emit(op_x(31, 21, 3, 6, 279, false)); // lhzx
        b.emit(op_x(31, 22, 3, 6, 311, false)); // lhzux
        b.emit(op_x(31, 23, 3, 6, 343, false)); // lhax
        b.emit(op_x(31, 24, 3, 6, 375, false)); // lhaux
        // stmw / lmw on stack & RAM (valid form: rA=25 is strictly below rD=26)
        b.load_imm32(25, RAM_BASE + 0x400);
        b.emit(op_d(47, 26, 25, 0)); // stmw r26, 0(r25)
        b.emit(op_d(46, 26, 25, 0)); // lmw r26, 0(r25)
        b.emit(op_d(47, 20, 1, -64i16 as u16)); // stmw r20, -64(r1)
        b.emit(op_d(46, 20, 1, -64i16 as u16)); // lmw r20, -64(r1)
        b.emit(blr());

        let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
        let mut init = InitState::default();
        for i in 26..32 {
            init.r[i] = 0xDEAD_0000 + i as u32;
        }
        h.check_all("mem_scalar_brx_lmw_stmw", &prog, CODE_BASE, &init, &ram, CheckConfig::default());
    }

    // 3b. Branches: `bc` CTR countdown loop, untaken `bcl`, `bclr`/`bclrl`, `bcctr`/`bcctrl`.
    {
        let mut b = PpcBuilder::new(CODE_BASE);
        let entry = b.addr();
        b.emit(op_d(37, 1, 1, -16i16 as u16)); // stwu r1, -16(r1)
        b.emit(mflr(0));
        b.emit(op_d(36, 0, 1, 20)); // stw r0, 20(r1)

        // CTR countdown loop via bdnz (BO=16, BI=0)
        b.emit(li(3, 5));
        b.emit(mtctr(3));
        b.emit(li(4, 0));
        let loop1 = b.addr();
        b.emit(addi(4, 4, 7));
        let j_loop1 = b.emit(0);
        b.patch(j_loop1, bc_rel(16, 0, j_loop1, loop1, false));

        // Combined CR + CTR branch (`bdnzf eq`)
        b.emit(li(3, 4));
        b.emit(mtctr(3));
        b.emit(cmpi(0, 4, 999)); // eq=0
        b.emit(li(5, 0));
        let loop2 = b.addr();
        b.emit(addi(5, 5, 3));
        let j_loop2 = b.emit(0);
        b.patch(j_loop2, bc_rel(0, 2, j_loop2, loop2, false)); // BO=0 (dec CTR, CTR!=0 && CR0.EQ==0)

        // Untaken `bcl` (must STILL write LR = next_pc!)
        b.emit(cmpi(0, 4, 0)); // not equal
        let j_untaken = b.emit(0);
        let after_untaken = b.emit(mflr(6));
        b.emit(op_x(31, 6, 6, 6, 444, false)); // save r6

        // Direct `bl` helper that does conditional `bclr` (`beqlr`, `bnelr`)
        let j_call1 = b.emit(0);

        // Indirect `bctrl` (and untaken `bclrl`!)
        let j_load_fn = b.addr();
        b.emit(0); // placeholder lis
        b.emit(0); // placeholder ori
        b.emit(mtctr(12));
        b.emit(bctrl());

        // Untaken `bclrl` (must STILL update LR to next_pc!)
        b.emit(cmpi(0, 4, 0));
        b.emit(bclr(12, 2, true)); // beqlrl (untaken!)
        b.emit(mflr(7));

        // Epilogue
        b.emit(op_d(32, 0, 1, 20)); // lwz r0, 20(r1)
        b.emit(mtlr(0));
        b.emit(addi(1, 1, 16));
        b.emit(blr());

        // Helper 1: conditional bclr
        let helper1 = b.addr();
        b.emit(cmpi(0, 4, 35)); // true!
        b.emit(addi(8, 0, 11));
        b.emit(bclr(12, 2, false)); // beqlr (taken!)
        b.emit(addi(8, 0, 99)); // skipped
        b.emit(blr());

        // Helper 2 (called via bctrl)
        let helper2 = b.addr();
        b.emit(addi(9, 4, 100));
        b.emit(blr());

        b.patch(j_untaken, bc_rel(12, 2, j_untaken, helper1, true));
        b.patch(j_call1, bl_rel(j_call1, helper1));
        b.patch(j_load_fn, lis(12, (helper2 >> 16) as i16));
        b.patch(j_load_fn + 4, ori(12, 12, helper2 as u16));
        let _ = after_untaken;

        let prog = b.into_program(vec![(entry, SeedSource::Entry), (helper2, SeedSource::Pointer)]);
        let (uc_s, q_s) = h.check_all(
            "branches_loops_bcl_bclr_bcctr",
            &prog,
            entry,
            &InitState::default(),
            &ram,
            CheckConfig::default(),
        );
        assert_eq!(uc_s.r[4], 35);
        assert_eq!(uc_s.r[5], 12);
        assert_eq!(uc_s.r[6], after_untaken);
        assert_eq!(q_s.r[8], 11);
        assert_eq!(q_s.r[9], 135);
    }
}

// ---------------------------------------------------------------------------
// 4. Scalar FP & `FPSCR` Rounding Modes
// ---------------------------------------------------------------------------

#[test]
fn unicorn_diff_scalar_fp() {
    let mut h = PpcDiffHarness::new();
    let ram = RamInit::default();

    // 4a. Loads/stores (`lfs`/`lfd`/`stfs`/`stfd`/`stfiwx`), arithmetic (`fadd[s]..fdiv[s]`),
    //     FMAs (`fmadd[s]..fnmsub[s]`), unary (`fmr`/`fabs`/`fneg`/`fnabs`/`frsp`), `fsel`,
    //     `fcmpu`/`fcmpo`, across all 4 FPSCR rounding modes (`00=RN, 01=RZ, 10=+Inf, 11=-Inf`).
    let mut b = PpcBuilder::new(CODE_BASE);
    b.load_imm32(3, RAM_BASE + 0x200);
    b.emit(op_d(48, 10, 3, 0)); // lfs f10, 0(r3)
    b.emit(op_d(50, 11, 3, 8)); // lfd f11, 8(r3)
    b.emit(op_d(52, 10, 3, 16)); // stfs f10, 16(r3)
    b.emit(op_d(54, 11, 3, 24)); // stfd f11, 24(r3)
    // Single-precision ops (op 59)
    b.emit(op_a(59, 12, 1, 2, 0, 21, false)); // fadds
    b.emit(op_a(59, 13, 1, 2, 0, 20, false)); // fsubs
    b.emit(op_a(59, 14, 1, 0, 2, 25, false)); // fmuls
    b.emit(op_a(59, 15, 1, 2, 0, 18, false)); // fdivs
    b.emit(op_a(59, 16, 1, 2, 3, 29, false)); // fmadds
    b.emit(op_a(59, 17, 1, 2, 3, 28, false)); // fmsubs
    b.emit(op_a(59, 18, 1, 2, 3, 31, false)); // fnmadds
    b.emit(op_a(59, 19, 1, 2, 3, 30, false)); // fnmsubs
    // Double-precision ops (op 63)
    b.emit(op_a(63, 20, 1, 2, 0, 21, false)); // fadd
    b.emit(op_a(63, 21, 1, 2, 0, 20, false)); // fsub
    b.emit(op_a(63, 22, 1, 0, 2, 25, false)); // fmul
    b.emit(op_a(63, 23, 1, 2, 0, 18, false)); // fdiv
    b.emit(op_a(63, 24, 1, 2, 3, 29, false)); // fmadd
    b.emit(op_a(63, 25, 1, 2, 3, 28, false)); // fmsub
    b.emit(op_a(63, 26, 1, 2, 3, 31, false)); // fnmadd
    b.emit(op_a(63, 27, 1, 2, 3, 30, false)); // fnmsub
    // Unary + fsel + frsp
    b.emit(op_x(63, 28, 0, 1, 72, false)); // fmr
    b.emit(op_x(63, 29, 0, 1, 264, false)); // fabs
    b.emit(op_x(63, 30, 0, 1, 40, false)); // fneg
    b.emit(op_x(63, 31, 0, 1, 136, false)); // fnabs
    b.emit(op_x(63, 4, 0, 2, 12, false)); // frsp
    b.emit(op_a(63, 5, 1, 2, 3, 23, false)); // fsel
    // Compares
    b.emit(fcmpu(0, 1, 2));
    b.emit(fcmpo(1, 2, 3));
    b.emit(fcmpu(2, 1, 1));
    // stfiwx from f11 raw bits
    b.emit(li(4, 32));
    b.emit(op_x(31, 11, 3, 4, 983, false)); // stfiwx f11, r3, r4
    b.emit(blr());
    let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);

    let mut ram_fp = ram.clone();
    ram_fp.write_f32_be(RAM_BASE + 0x200, -3.75);
    ram_fp.write_f64_be(RAM_BASE + 0x208, 1.0 / 7.0);

    let fp_cases: &[(f64, f64, f64)] = &[
        (1.5, -2.25, 0.75),
        (-0.0, 0.0, 1.0),
        (1.0 / 3.0, 1.0 / 7.0, 1e-10),
        (1e10, 3.0, -1e10),
        (f64::NAN, 2.0, 3.0),
        (2.0, f64::INFINITY, -1.0),
        (0.0, f64::INFINITY, 1.0),
    ];
    for rn in 0..4u32 {
        // Build sequence per rounding mode: Unicorn 2.1.5 / QEMU 5.0 SoftFloat negates *before*
        // rounding on `fnmadd`/`fnmsub` (`-round(a*c+b)` vs `round(-(a*c+b))`), which diverges from
        // IBM PowerPC Book I / Gekko hardware under directed rounding (`RN=2` +Inf, `RN=3` -Inf).
        // All 4 modes of `fnmadd[s]`/`fnmsub[s]` are verified exact against IBM spec in `tests/ppc32.rs`.
        let mut b_rn = PpcBuilder::new(CODE_BASE);
        b_rn.load_imm32(3, RAM_BASE + 0x200);
        b_rn.emit(op_d(48, 10, 3, 0)); // lfs f10, 0(r3)
        b_rn.emit(op_d(50, 11, 3, 8)); // lfd f11, 8(r3)
        b_rn.emit(op_d(52, 10, 3, 16)); // stfs f10, 16(r3)
        b_rn.emit(op_d(54, 11, 3, 24)); // stfd f11, 24(r3)
        b_rn.emit(op_a(59, 12, 1, 2, 0, 21, false)); // fadds
        b_rn.emit(op_a(59, 13, 1, 2, 0, 20, false)); // fsubs
        // Round frC copies to f32 so Gekko Force25Bit matches generic Unicorn PPC32.
        b_rn.emit(op_x(63, 8, 0, 2, 12, false)); // frsp f8, f2
        b_rn.emit(op_x(63, 9, 0, 3, 12, false)); // frsp f9, f3
        b_rn.emit(op_a(59, 14, 1, 0, 8, 25, false)); // fmuls
        b_rn.emit(op_a(59, 15, 1, 2, 0, 18, false)); // fdivs
        b_rn.emit(op_a(59, 16, 1, 2, 9, 29, false)); // fmadds
        b_rn.emit(op_a(59, 17, 1, 2, 9, 28, false)); // fmsubs
        if rn <= 1 {
            b_rn.emit(op_a(59, 18, 1, 2, 9, 31, false)); // fnmadds
            b_rn.emit(op_a(59, 19, 1, 2, 9, 30, false)); // fnmsubs
        }
        b_rn.emit(op_a(63, 20, 1, 2, 0, 21, false)); // fadd
        b_rn.emit(op_a(63, 21, 1, 2, 0, 20, false)); // fsub
        b_rn.emit(op_a(63, 22, 1, 0, 2, 25, false)); // fmul
        b_rn.emit(op_a(63, 23, 1, 2, 0, 18, false)); // fdiv
        b_rn.emit(op_a(63, 24, 1, 2, 3, 29, false)); // fmadd
        b_rn.emit(op_a(63, 25, 1, 2, 3, 28, false)); // fmsub
        if rn <= 1 {
            b_rn.emit(op_a(63, 26, 1, 2, 3, 31, false)); // fnmadd
            b_rn.emit(op_a(63, 27, 1, 2, 3, 30, false)); // fnmsub
        }
        b_rn.emit(op_x(63, 28, 0, 1, 72, false)); // fmr
        b_rn.emit(op_x(63, 29, 0, 1, 264, false)); // fabs
        b_rn.emit(op_x(63, 30, 0, 1, 40, false)); // fneg
        b_rn.emit(op_x(63, 31, 0, 1, 136, false)); // fnabs
        b_rn.emit(op_x(63, 4, 0, 2, 12, false)); // frsp
        b_rn.emit(op_a(63, 5, 1, 2, 3, 23, false)); // fsel
        b_rn.emit(fcmpu(0, 1, 2));
        b_rn.emit(fcmpo(1, 2, 3));
        b_rn.emit(fcmpu(2, 1, 1));
        b_rn.emit(li(4, 32));
        b_rn.emit(op_x(31, 11, 3, 4, 983, false)); // stfiwx f11, r3, r4
        b_rn.emit(blr());
        let prog_rn = b_rn.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
        for (idx, &(f1, f2, f3)) in fp_cases.iter().enumerate() {
            let mut init = InitState {
                fpscr: rn,
                ..InitState::default()
            };
            init.fpr[1][0] = f1;
            init.fpr[2][0] = f2;
            init.fpr[3][0] = f3;
            h.check_all(
                &format!("scalar_fp_rn{rn}_case{idx}"),
                &prog_rn,
                CODE_BASE,
                &init,
                &ram_fp,
                CheckConfig {
                    allow_nan_payload_diff: true,
                    allow_fma_1ulp: false,
                    fpscr_mask: 0x0000_F003, // FPCC + RN
                    ..Default::default()
                },
            );
        }
    }
    let _ = prog;

    // 4b. Dedicated probe + check for `fctiwz` / `fctiw`.
    // Note: Unicorn/QEMU 2.1.5 differs from IBM PowerPC 750/Gekko on:
    //   - Upper 32 bits: QEMU writes `0x0000_0000`, IBM PowerPC/Quench writes `0xFFF8_0000`.
    //   - Positive overflow (`x > i32::MAX`, e.g., `1e20` / `+Inf`): QEMU writes `0x8000_0000`,
    //     IBM PowerPC/Quench saturates to `0x7FFF_FFFF`.
    let mut b_cvt = PpcBuilder::new(CODE_BASE);
    b_cvt.emit(op_x(63, 4, 0, 1, 15, false)); // fctiwz f4, f1
    b_cvt.emit(op_x(63, 5, 0, 1, 14, false)); // fctiw f5, f1
    b_cvt.emit(mtfsfi(7, 2, false)); // RN = +Inf
    b_cvt.emit(op_x(63, 6, 0, 1, 14, false)); // fctiw f6, f1
    b_cvt.emit(mtfsfi(7, 3, false)); // RN = -Inf
    b_cvt.emit(op_x(63, 7, 0, 1, 14, false)); // fctiw f7, f1
    b_cvt.emit(blr());
    let prog_cvt = b_cvt.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
    let mut saw_upper_diff = false;
    for &x in &[0.0f64, -0.0, 1.5, -1.5, 2.5, -2.5, 2.75, -2.75, -1e20, f64::NAN, f64::NEG_INFINITY] {
        let mut init = InitState::default();
        init.fpr[1][0] = x;
        let (uc_s, q_s) = h.check_all(
            &format!("fctiw_lo_{x}"),
            &prog_cvt,
            CODE_BASE,
            &init,
            &ram,
            CheckConfig {
                ignore_fctiw_upper: true,
                compare_fpr_mask: 0xF0, // f4..f7
                ..Default::default()
            },
        );
        if (uc_s.fpr[4][0] >> 32) != (q_s.fpr[4][0] >> 32) && !saw_upper_diff {
            saw_upper_diff = true;
            println!(
                "[probe:fctiwz_upper] x={x}: uc={:#018x} qch={:#018x}",
                uc_s.fpr[4][0], q_s.fpr[4][0]
            );
        }
    }
    for &x in &[1e20f64, f64::INFINITY] {
        let mut init = InitState::default();
        init.fpr[1][0] = x;
        let uc_s = h.run_unicorn(&prog_cvt, CODE_BASE, &init, &ram);
        let (_, m) = PpcDiffHarness::compile_loaded(&prog_cvt, CompileOptions::default());
        let q_s = h.run_quench(&m, &prog_cvt, CODE_BASE, &init, &ram, MemoryMode::PageTable, false);
        assert_eq!(q_s.fpr[4][0], 0xFFF8_0000_7FFF_FFFF, "IBM PPC/Quench fctiwz({x})");
        println!(
            "[probe:fctiwz_pos_ovf] x={x}: uc={:#018x} qch={:#018x}",
            uc_s.fpr[4][0], q_s.fpr[4][0]
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Randomized Unicorn-vs-Quench Differential Fuzzer
// ---------------------------------------------------------------------------

#[test]
fn unicorn_fuzz_ppc32() {
    let cases = env_usize("QUENCH_PPC_FUZZ_CASES", 500);
    let seed = env_u64("QUENCH_PPC_FUZZ_SEED", 0x5050_4333_3246_555A);
    let mut rng = Rng(seed);
    let mut h = PpcDiffHarness::new();

    for case_idx in 0..cases {
        let mut b = PpcBuilder::new(CODE_BASE);
        let mut init = InitState::default();
        let ram = RamInit::seeded(&mut rng);

        // Seed integer GPRs (keep r1/r2 pointing into valid RAM/STACK for memory ops).
        for r in 0..32usize {
            init.r[r] = if rng.bool() {
                *rng.choose(EDGE_U32)
            } else {
                rng.next_u32()
            };
        }
        init.r[0] = 0x10;
        init.r[1] = STACK_BASE + 0x8000;
        init.r[2] = RAM_BASE + 0x8000;
        init.r[3] = RAM_BASE + 0x4000;
        init.r[4] = STACK_BASE + 0x4000;
        init.cr = rng.next_u32();
        init.xer = rng.next_u32() & (XER_SO | XER_OV | XER_CA);
        init.fpscr = rng.range(4); // RN mode 0..3
        for f in 0..32usize {
            init.fpr[f][0] = if rng.bool() {
                *rng.choose(EDGE_F64)
            } else {
                (*rng.choose(EDGE_F32)) as f64
            };
        }

        let n_insns = 16 + rng.range(40) as usize;
        for insn_idx in 0..n_insns {
            let pick = rng.range(100);
            let rd = 5 + rng.range(27); // keep r1..r4 valid base pointers most of the time
            let ra = 5 + rng.range(27);
            let rb = 5 + rng.range(27);
            let rc_bit = rng.bool();
            let oe_bit = rng.bool();
            let insn = match pick {
                0..=4 => addi(rd, if rng.range(8) == 0 { 0 } else { ra }, rng.next_u32() as i16),
                5..=7 => addis(rd, if rng.range(8) == 0 { 0 } else { ra }, rng.next_u32() as i16),
                8..=9 => addic(rd, ra, rng.next_u32() as i16),
                10..=11 => addic_rc(rd, ra, rng.next_u32() as i16),
                12..=13 => subfic(rd, ra, rng.next_u32() as i16),
                14..=15 => mulli(rd, ra, rng.next_u32() as i16),
                16..=18 => op_xo(31, rd, ra, rb, oe_bit, 266, rc_bit), // add
                19..=20 => op_xo(31, rd, ra, rb, oe_bit, 10, rc_bit), // addc
                21..=22 => op_xo(31, rd, ra, rb, oe_bit, 138, rc_bit), // adde
                23 => op_xo(31, rd, ra, 0, oe_bit, 202, rc_bit), // addze
                24 => op_xo(31, rd, ra, 0, oe_bit, 234, rc_bit), // addme
                25..=26 => op_xo(31, rd, ra, rb, oe_bit, 40, rc_bit), // subf
                27..=28 => op_xo(31, rd, ra, rb, oe_bit, 8, rc_bit), // subfc
                29 => op_xo(31, rd, ra, rb, oe_bit, 136, rc_bit), // subfe
                30 => op_xo(31, rd, ra, 0, oe_bit, 200, rc_bit), // subfze
                31 => op_xo(31, rd, ra, 0, oe_bit, 232, rc_bit), // subfme
                32 => op_xo(31, rd, ra, 0, oe_bit, 104, rc_bit), // neg
                33..=34 => op_xo(31, rd, ra, rb, oe_bit, 235, rc_bit), // mullw
                35 => op_x(31, rd, ra, rb, 75, rc_bit), // mulhw
                36 => op_x(31, rd, ra, rb, 11, rc_bit), // mulhwu
                // Logical X-form (rS in 25..21, rA dst in 20..16)
                37..=44 => {
                    let xo = [28u32, 444, 316, 476, 124, 284, 60, 412][rng.range_usize(8)];
                    op_x(31, ra, rd, rb, xo, rc_bit)
                }
                45..=47 => {
                    let imm = rng.next_u32() as u16;
                    match rng.range(6) {
                        0 => ori(ra, rd, imm),
                        1 => oris(ra, rd, imm),
                        2 => xori(ra, rd, imm),
                        3 => xoris(ra, rd, imm),
                        4 => andi_rc(ra, rd, imm),
                        _ => andis_rc(ra, rd, imm),
                    }
                }
                48..=51 => {
                    let xo = [24u32, 536, 792][rng.range_usize(3)]; // slw/srw/sraw
                    op_x(31, ra, rd, rb, xo, rc_bit)
                }
                52..=53 => op_x(31, ra, rd, rng.range(32), 824, rc_bit), // srawi
                54..=56 => op_m(21, rd, ra, rng.range(32), rng.range(32), rng.range(32), rc_bit), // rlwinm
                57..=58 => op_m(23, rd, ra, rb, rng.range(32), rng.range(32), rc_bit), // rlwnm
                59..=60 => op_m(20, rd, ra, rng.range(32), rng.range(32), rng.range(32), rc_bit), // rlwimi
                61 => op_x(31, ra, rd, 0, 954, rc_bit), // extsb
                62 => op_x(31, ra, rd, 0, 922, rc_bit), // extsh
                63 => op_x(31, ra, rd, 0, 26, rc_bit), // cntlzw
                64..=66 => {
                    let bf = rng.range(8);
                    match rng.range(4) {
                        0 => cmpi(bf, ra, rng.next_u32() as i16),
                        1 => cmpli(bf, ra, rng.next_u32() as u16),
                        2 => cmp(bf, ra, rb),
                        _ => cmpl(bf, ra, rb),
                    }
                }
                67..=68 => {
                    let xo = [33u32, 129, 193, 225, 257, 289, 417, 449][rng.range_usize(8)];
                    op_x(19, rng.range(32), rng.range(32), rng.range(32), xo, false)
                }
                69..=74 => {
                    // Valid RAM/STACK loads/stores using r1..r4 + small signed offset (-256..256 aligned).
                    let base_r = 1 + rng.range(4);
                    let disp = (((rng.range(128) as i32) - 64) * 4) as i16;
                    let op = [32u32, 34, 36, 38, 40, 42, 44][rng.range_usize(7)];
                    op_d(op, rd, base_r, disp as u16)
                }
                75..=76 => {
                    // Byte-reversed lwbrx/lhbrx/stwbrx/sthbrx into RAM via safe temp r0.
                    let base_r = 2 + rng.range(2);
                    let off = (rng.range(64) * 4) as i16;
                    b.emit(li(0, off));
                    let xo = [534u32, 790, 662, 918][rng.range_usize(4)];
                    op_x(31, rd, base_r, 0, xo, false)
                }
                77..=89 => {
                    // Scalar FP ops including ALL fused FMAs (`allow_fma_1ulp: false` — strict 0-ULP!).
                    // Round `frC` with `frsp` before `op 59` multiplies/FMAs so Gekko's `Force25Bit`
                    // quirk agrees with generic Unicorn PPC32. Skip `fnmadd[s]`/`fnmsub[s]` under
                    // directed rounding (`RN=2/3`) due to Unicorn 2.1.5 / QEMU 5.0 SoftFloat's
                    // pre-rounding negation bug (verified exact in `tests/ppc32.rs`).
                    let frd = rng.range(32);
                    let fra = rng.range(32);
                    let frb = rng.range(32);
                    let frc = rng.range(32);
                    match rng.range(18) {
                        0 => op_a(59, frd, fra, frb, 0, 21, false), // fadds
                        1 => op_a(59, frd, fra, frb, 0, 20, false), // fsubs
                        2 => {
                            b.emit(op_x(63, frc, 0, frc, 12, false));
                            op_a(59, frd, fra, 0, frc, 25, false) // fmuls
                        }
                        3 => op_a(59, frd, fra, frb, 0, 18, false), // fdivs
                        4 => {
                            b.emit(op_x(63, frc, 0, frc, 12, false));
                            op_a(59, frd, fra, frb, frc, 29, false) // fmadds
                        }
                        5 => {
                            b.emit(op_x(63, frc, 0, frc, 12, false));
                            op_a(59, frd, fra, frb, frc, 28, false) // fmsubs
                        }
                        6 => {
                            b.emit(op_x(63, frc, 0, frc, 12, false));
                            let xo = if init.fpscr >= 2 { 29 } else { 31 };
                            op_a(59, frd, fra, frb, frc, xo, false) // fnmadds / fmadds
                        }
                        7 => {
                            b.emit(op_x(63, frc, 0, frc, 12, false));
                            let xo = if init.fpscr >= 2 { 28 } else { 30 };
                            op_a(59, frd, fra, frb, frc, xo, false) // fnmsubs / fmsubs
                        }
                        8 => op_a(63, frd, fra, frb, 0, 21, false), // fadd
                        9 => op_a(63, frd, fra, frb, 0, 20, false), // fsub
                        10 => op_a(63, frd, fra, 0, frc, 25, false), // fmul
                        11 => op_a(63, frd, fra, frb, 0, 18, false), // fdiv
                        12 => op_a(63, frd, fra, frb, frc, 29, false), // fmadd
                        13 => op_a(63, frd, fra, frb, frc, 28, false), // fmsub
                        14 => {
                            let xo = if init.fpscr >= 2 { 29 } else { 31 };
                            op_a(63, frd, fra, frb, frc, xo, false) // fnmadd / fmadd
                        }
                        15 => {
                            let xo = if init.fpscr >= 2 { 28 } else { 30 };
                            op_a(63, frd, fra, frb, frc, xo, false) // fnmsub / fmsub
                        }
                        16 => op_a(63, frd, fra, frb, frc, 23, false), // fsel
                        _ => {
                            if rng.bool() {
                                op_x(
                                    63,
                                    frd,
                                    0,
                                    frb,
                                    [72u32, 264, 40, 136, 12][rng.range_usize(5)],
                                    false,
                                )
                            } else if rng.bool() {
                                fcmpu(rng.range(8), fra, frb)
                            } else {
                                fcmpo(rng.range(8), fra, frb)
                            }
                        }
                    }
                }
                90..=92 => {
                    // Safe forward-only conditional branch skipping 1..3 instructions,
                    // never jumping past the final `blr`.
                    let cur = b.addr();
                    let remaining = (n_insns - insn_idx) as u32;
                    let max_skip = remaining.min(3);
                    if max_skip == 0 {
                        nop()
                    } else {
                        let skip = (1 + rng.range(max_skip)) * 4;
                        let bo = if rng.bool() { 12 } else { 4 };
                        bc_rel(bo, rng.range(32), cur, cur + skip, false)
                    }
                }
                93..=94 => {
                    let base_r = 1 + rng.range(4);
                    let disp = (((rng.range(64) as i32) - 32) * 8) as i16;
                    let fr = rng.range(32);
                    let op = [48u32, 50, 52, 54][rng.range_usize(4)];
                    if op == 52 {
                        // PowerPC Book I requires `fr` to hold a single-precision value before `stfs`.
                        b.emit(op_x(63, fr, 0, fr, 12, false)); // frsp fr, fr
                    }
                    op_d(op, fr, base_r, disp as u16)
                }
                95 => mfcr(rd),
                96 => mtcrf(rng.next_u32() & 0xFF, ra),
                97 => mfxer(rd),
                _ => op_x(19, rng.range(8) << 2, rng.range(8) << 2, 0, 0, false), // mcrf
            };
            b.emit(insn);
        }
        b.emit(blr());

        let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
        h.check_all(
            &format!("fuzz_ppc32_seed{seed:#x}_case{case_idx}"),
            &prog,
            CODE_BASE,
            &init,
            &ram,
            CheckConfig {
                allow_nan_payload_diff: true,
                check_turbo: case_idx < 100 || case_idx % 5 == 0,
                check_lazy: case_idx < 100 || case_idx % 5 == 0,
                ..Default::default()
            },
        );
    }
    println!("unicorn_fuzz_ppc32 summary: PASSED {cases} cases (seed={seed:#x})");
}

// ---------------------------------------------------------------------------
// 6. Randomized Gekko Paired-Singles + `psq_*` Reference Checker Fuzzer
// ---------------------------------------------------------------------------

#[test]
fn gekko_fuzz_paired_singles_and_psq() {
    let cases = env_usize("QUENCH_PPC_FUZZ_CASES", 500);
    let seed = env_u64("QUENCH_PPC_FUZZ_SEED", 0x4745_4B4B_4F5F_5053);
    let mut rng = Rng(seed);
    let mut h = PpcDiffHarness::new();

    const GQR_TYPES: &[u32] = &[0, 4, 5, 6, 7]; // f32, u8, u16, s8, s16

    for case_idx in 0..cases {
        let mut b = PpcBuilder::new(CODE_BASE);
        let mut init = InitState {
            hid2: HID2_PSE | HID2_LSQE,
            fpscr: rng.range(4),
            ..InitState::default()
        };
        let ram = RamInit::seeded(&mut rng);

        // r1..r5 point into RAM/STACK with plenty of headroom for +/-2048 signed 12-bit disp!
        init.r[1] = STACK_BASE + 0x8000;
        init.r[2] = RAM_BASE + 0x4000;
        init.r[3] = RAM_BASE + 0x8000;
        init.r[4] = RAM_BASE + 0xC000;
        init.r[5] = STACK_BASE + 0x4000;
        for r in 6..12 {
            init.r[r] = (((rng.range(64) as i32) - 32) * 8) as u32;
        }
        // Populate all 8 GQRs with every format (0,4,5,6,7) and full signed scales -32..=31.
        // Guarantee GQR0 == 0 sometimes to exercise the fast path too!
        for i in 0..8usize {
            if i == 0 && rng.bool() {
                init.gqr[i] = 0;
            } else {
                let ld_type = *rng.choose(GQR_TYPES);
                let st_type = *rng.choose(GQR_TYPES);
                let ld_scale = (rng.range(64) as i32 - 32) as u32 & 0x3F;
                let st_scale = (rng.range(64) as i32 - 32) as u32 & 0x3F;
                init.gqr[i] = (ld_scale << 24) | (ld_type << 16) | (st_scale << 8) | st_type;
            }
        }
        for f in 0..32usize {
            init.fpr[f][0] = if rng.range(4) == 0 {
                *rng.choose(EDGE_F64)
            } else {
                (*rng.choose(EDGE_F32)) as f64
            };
            init.fpr[f][1] = if rng.range(4) == 0 {
                *rng.choose(EDGE_F64)
            } else {
                (*rng.choose(EDGE_F32)) as f64
            };
        }

        let n_insns = 20 + rng.range(36) as usize;
        for _ in 0..n_insns {
            let frd = rng.range(32);
            let fra = rng.range(32);
            let frb = rng.range(32);
            let frc = rng.range(32);
            let pick = rng.range(100);
            let insn = match pick {
                0..=59 => {
                    // Paired-single arithmetic, sum, madds, sel, unary, merges, compares!
                    match rng.range(26) {
                        0 => op_a(4, frd, fra, frb, 0, 21, false), // ps_add
                        1 => op_a(4, frd, fra, frb, 0, 20, false), // ps_sub
                        2 => op_a(4, frd, fra, frb, 0, 18, false), // ps_div
                        3 => op_a(4, frd, fra, 0, frc, 25, false), // ps_mul
                        4 => op_a(4, frd, fra, 0, frc, 12, false), // ps_muls0
                        5 => op_a(4, frd, fra, 0, frc, 13, false), // ps_muls1
                        6 => op_a(4, frd, fra, frb, frc, 29, false), // ps_madd
                        7 => op_a(4, frd, fra, frb, frc, 28, false), // ps_msub
                        8 => op_a(4, frd, fra, frb, frc, 31, false), // ps_nmadd
                        9 => op_a(4, frd, fra, frb, frc, 30, false), // ps_nmsub
                        10 => op_a(4, frd, fra, frb, frc, 14, false), // ps_madds0
                        11 => op_a(4, frd, fra, frb, frc, 15, false), // ps_madds1
                        12 => op_a(4, frd, fra, frb, frc, 10, false), // ps_sum0
                        13 => op_a(4, frd, fra, frb, frc, 11, false), // ps_sum1
                        14 => op_a(4, frd, fra, frb, frc, 23, false), // ps_sel
                        15 => op_x(4, frd, 0, frb, 72, false), // ps_mr
                        16 => op_x(4, frd, 0, frb, 264, false), // ps_abs
                        17 => op_x(4, frd, 0, frb, 136, false), // ps_nabs
                        18 => op_x(4, frd, 0, frb, 40, false), // ps_neg
                        19 => op_x(4, frd, fra, frb, 528, false), // ps_merge00
                        20 => op_x(4, frd, fra, frb, 560, false), // ps_merge01
                        21 => op_x(4, frd, fra, frb, 592, false), // ps_merge10
                        22 => op_x(4, frd, fra, frb, 624, false), // ps_merge11
                        23 => ps_cmp(rng.range(8), fra, frb, 0), // ps_cmpu0
                        24 => ps_cmp(rng.range(8), fra, frb, 32), // ps_cmpo0
                        _ => ps_cmp(rng.range(8), fra, frb, if rng.bool() { 64 } else { 96 }), // ps_cmp{u,o}1
                    }
                }
                60..=79 => {
                    // D-form psq_l / psq_lu / psq_st / psq_stu (all 5 formats, W=0/1, signed disp!)
                    let base_r = 2 + rng.range(4); // keep r2..r5 well inside RAM/STACK
                    let disp = (((rng.range(64) as i32) - 32) * 8) as i16;
                    let w = rng.range(2);
                    let gqr_i = rng.range(8);
                    let op = [56u32, 57, 60, 61][rng.range_usize(4)];
                    psq_d(op, frd, base_r, w, gqr_i, disp)
                }
                _ => {
                    // X-form psq_lx / psq_lux / psq_stx / psq_stux (W=0/1, all GQRs!)
                    let base_r = 2 + rng.range(4);
                    let idx_r = 6 + rng.range(6);
                    let w = rng.range(2);
                    let gqr_i = rng.range(8);
                    let xo6 = [6u32, 38, 7, 39][rng.range_usize(4)];
                    psq_x(frd, base_r, idx_r, w, gqr_i, xo6)
                }
            };
            b.emit(insn);
        }
        b.emit(blr());

        let mut ref_state = PsRefState::from_init(&init, &ram);
        ref_exec_paired_singles(&b.words, &mut ref_state);

        let prog = b.into_program(vec![(CODE_BASE, SeedSource::Entry)]);
        let (_, def_mod) = PpcDiffHarness::compile_loaded(&prog, CompileOptions::default());
        let def_snap = h.run_quench(
            &def_mod,
            &prog,
            CODE_BASE,
            &init,
            &ram,
            MemoryMode::PageTable,
            false,
        );
        assert_ps_match(
            &format!("gekko_ps_case{case_idx}"),
            "Quench(Default)",
            &prog,
            &ref_state,
            &def_snap,
            true,
        );

        if case_idx < 100 || case_idx % 5 == 0 {
            let lazy_mod = PpcDiffHarness::compile_lazy(&prog, CompileOptions::default());
            let lazy_snap = h.run_quench(
                &lazy_mod,
                &prog,
                CODE_BASE,
                &init,
                &ram,
                MemoryMode::PageTable,
                true,
            );
            assert_ps_match(
                &format!("gekko_ps_case{case_idx}"),
                "Quench(Lazy Default)",
                &prog,
                &ref_state,
                &lazy_snap,
                true,
            );

            let (_, turbo_mod) =
                PpcDiffHarness::compile_loaded(&prog, CompileOptions::turbo_fastmem(None));
            let turbo_snap = h.run_quench(
                &turbo_mod,
                &prog,
                CODE_BASE,
                &init,
                &ram,
                MemoryMode::Fastmem { mask: None },
                false,
            );
            assert_ps_match(
                &format!("gekko_ps_case{case_idx}"),
                "Quench(Turbo)",
                &prog,
                &ref_state,
                &turbo_snap,
                true,
            );
        }
    }
    println!("gekko_fuzz_paired_singles_and_psq: PASSED {cases} cases (seed={seed:#x})");
}
