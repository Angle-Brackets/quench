//! Unit & integration tests for binary layout slicing, segment boundary safety,
//! ARM32/Thumb-1 instruction flow decoding, CFG discovery, containers, and origins.

use std::collections::{BTreeMap, BTreeSet};

use quench::arch::arm32::discover::{
    analyze, build_origins, containers, decode_arm, decode_thumb, key, recompiles, Byte, Flow,
    Function, Mode, ALWAYS, OWN_FUNCTION,
};
use quench::binary::{
    BinaryImage, BinaryLayout, CodeHash, SeedSource, Segment, SegmentDesc, NO_ORIGIN,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn arm_b(cur: u32, target: u32) -> u32 {
    let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
    0xEA00_0000 | ((off as u32) & 0x00FF_FFFF)
}

fn arm_bl(cur: u32, target: u32) -> u32 {
    let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
    0xEB00_0000 | ((off as u32) & 0x00FF_FFFF)
}

fn arm_blx_thumb(cur: u32, target_thumb: u32) -> u32 {
    let diff = target_thumb.wrapping_sub(cur.wrapping_add(8)) as i32;
    let h = ((diff >> 1) & 1) as u32;
    let imm24 = ((diff >> 2) as u32) & 0x00FF_FFFF;
    0xFA00_0000 | (h << 24) | imm24
}

fn thumb_bl(cur: u32, target: u32) -> [u16; 2] {
    let diff = target.wrapping_sub(cur.wrapping_add(4)) as i32;
    [
        0xF000 | (((diff >> 12) as u16) & 0x7FF),
        0xF800 | (((diff >> 1) as u16) & 0x7FF),
    ]
}

fn thumb_blx_arm(cur: u32, target_arm: u32) -> [u16; 2] {
    let pc_al = (cur.wrapping_add(4)) & !3;
    let diff = target_arm.wrapping_sub(pc_al) as i32;
    [
        0xF000 | (((diff >> 12) as u16) & 0x7FF),
        0xE800 | (((diff >> 1) as u16) & 0x7FE),
    ]
}

#[test]
fn binary_layout_hash_and_slice_image() {
    let mut raw = vec![0u8; 64];
    raw[0..8].copy_from_slice(&[0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80]);
    raw[16..20].copy_from_slice(&0x0010_0004u32.to_le_bytes());
    raw[20..24].copy_from_slice(&0x0010_0009u32.to_le_bytes()); // Thumb pointer
    raw[32..36].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());

    let layout = BinaryLayout {
        entry: 0x0010_0000,
        text: SegmentDesc { base: 0x0010_0000, file_offset: 0, size: 12 },
        rodata: Some(SegmentDesc { base: 0x0020_0000, file_offset: 16, size: 8 }),
        data: Some(SegmentDesc { base: 0x0030_0000, file_offset: 32, size: 4 }),
    };
    assert_eq!(layout.text_hash(&raw), CodeHash::hash_bytes(&raw[0..12]));

    let image = layout.slice_image(&raw);
    assert_eq!(image.entry, 0x0010_0000);
    assert_eq!(image.text.bytes, &raw[0..12]);
    assert_eq!(image.rodata.base, 0x0020_0000);
    assert_eq!(image.rodata.bytes, &raw[16..24]);
    assert_eq!(image.data.base, 0x0030_0000);
    assert_eq!(image.data.bytes, &raw[32..36]);

    let program = image.into_program(&[0x0010_0008], &[0x0010_0004]);
    assert!(program.seeds.contains(&(0x0010_0000, SeedSource::Entry)));
    assert!(program.seeds.contains(&(0x0010_0008, SeedSource::Override)));
    assert!(program.seeds.contains(&(0x0010_0004, SeedSource::Hint)));
    assert!(program.seeds.contains(&(0x0010_0004, SeedSource::Pointer)));
    assert!(program.seeds.contains(&(0x0010_0009, SeedSource::Pointer)));
    assert!(!program.seeds.iter().any(|&(a, _)| a == 0xDEAD_BEEF));

    // Overflow / out-of-bounds descriptors produce empty slices safely.
    let bad_layout = BinaryLayout {
        entry: 0,
        text: SegmentDesc { base: 0x1000, file_offset: usize::MAX - 2, size: 16 },
        rodata: None,
        data: Some(SegmentDesc { base: 0x2000, file_offset: 1000, size: 4 }),
    };
    assert_eq!(bad_layout.text_hash(&raw), CodeHash::hash_bytes(&[]));
    let empty_img = bad_layout.slice_image(&raw);
    assert!(empty_img.text.bytes.is_empty());
    assert!(empty_img.rodata.bytes.is_empty());
    assert!(empty_img.data.bytes.is_empty());
}

#[test]
fn segment_high_address_wraparound_safety() {
    let bytes: Vec<u8> = (0u8..16).collect();
    let seg = Segment::new(0xFFFF_FFF0, bytes);

    assert_eq!(seg.end(), u32::MAX);
    assert!(!seg.contains(0xFFFF_FFEF));
    assert!(seg.contains(0xFFFF_FFF0));
    assert!(seg.contains(0xFFFF_FFFF));
    assert!(!seg.contains(0x0000_0000));

    assert_eq!(seg.read8(0xFFFF_FFF0), Some(0x00));
    assert_eq!(seg.read8(0xFFFF_FFFF), Some(0x0F));
    assert_eq!(seg.read8(0x0000_0000), None);

    assert_eq!(seg.read16(0xFFFF_FFFE), Some(0x0F0E));
    assert_eq!(seg.read16_be(0xFFFF_FFFE), Some(0x0E0F));
    assert_eq!(seg.read16(0xFFFF_FFFF), None);

    assert_eq!(seg.read32(0xFFFF_FFFC), Some(0x0F0E_0D0C));
    assert_eq!(seg.read32_be(0xFFFF_FFFC), Some(0x0C0D_0E0F));
    assert_eq!(seg.read32(0xFFFF_FFFD), None);

    let words: Vec<(u32, u32)> = seg.words().collect();
    assert_eq!(
        words,
        vec![
            (0xFFFF_FFF0, 0x0302_0100),
            (0xFFFF_FFF4, 0x0706_0504),
            (0xFFFF_FFF8, 0x0B0A_0908),
            (0xFFFF_FFFC, 0x0F0E_0D0C),
        ]
    );
}

#[test]
fn decode_arm_covers_control_flow_and_literals() {
    let base = 0x0010_0000;
    assert_eq!(
        decode_arm(arm_b(base, base + 0x20), base).flow,
        Flow::Branch { target: base + 0x20, link: false }
    );
    assert_eq!(
        decode_arm(arm_bl(base, base + 0x40), base).flow,
        Flow::Branch { target: base + 0x40, link: true }
    );
    let beq = decode_arm(arm_b(base, base + 0x10) & 0x0FFF_FFFF, base);
    assert_eq!(beq.condition, 0);
    assert_eq!(beq.flow, Flow::Branch { target: base + 0x10, link: false });

    assert_eq!(
        decode_arm(arm_blx_thumb(base, base + 0x16), base).flow,
        Flow::CallOtherMode { target: base + 0x16 }
    );
    assert_eq!(decode_arm(0xE12F_FF1E, base).flow, Flow::Return); // bx lr
    assert_eq!(
        decode_arm(0xE12F_FF13, base).flow,
        Flow::BranchRegister { register: 3, link: false }
    );
    assert_eq!(
        decode_arm(0xE12F_FF34, base).flow,
        Flow::BranchRegister { register: 4, link: true }
    );
    assert_eq!(decode_arm(0xE1A0_F00E, base).flow, Flow::Return); // mov pc, lr
    assert_eq!(decode_arm(0xE8BD_8010, base).flow, Flow::Return); // pop {r4, pc}
    assert_eq!(decode_arm(0xE49D_F004, base).flow, Flow::Return); // ldr pc, [sp], #4
    assert_eq!(decode_arm(0xE08F_F102, base).flow, Flow::JumpTable); // add pc, pc, r2, lsl #2
    assert_eq!(
        decode_arm(0x979F_F103, base).flow,
        Flow::AddressTable { index: 3 }
    ); // ldrls pc, [pc, r3, lsl #2]
    assert_eq!(
        decode_arm(0xE59F_0010, base).flow,
        Flow::LiteralLoad { literal: base + 0x18, size: 4 }
    );
    assert_eq!(
        decode_arm(0xE51F_0004, base).flow,
        Flow::LiteralLoad { literal: base + 0x04, size: 4 }
    );
    assert_eq!(
        decode_arm(0xE59F_F008, base).flow,
        Flow::LoadPcLiteral { literal: base + 0x10 }
    );
    assert_eq!(
        decode_arm(0xED9F_0A01, base).flow,
        Flow::LiteralLoad { literal: base + 0x0C, size: 4 }
    ); // vldr s0, [pc, #4]
    assert_eq!(
        decode_arm(0xED9F_0B02, base).flow,
        Flow::LiteralLoad { literal: base + 0x10, size: 8 }
    ); // vldr d0, [pc, #8]
    assert_eq!(decode_arm(0xEF00_002A, base).flow, Flow::Svc);
    assert_eq!(decode_arm(0xE280_0001, base).flow, Flow::Other);
    assert_eq!(decode_arm(0xE280_0001, base).condition, ALWAYS);
}

#[test]
fn decode_thumb_covers_control_flow_and_edge_cases() {
    let base = 0x0010_0000;
    assert_eq!(decode_thumb(0xD002, None, base), (
        quench::arch::arm32::discover::Instruction {
            condition: 0,
            flow: Flow::Branch { target: base + 8, link: false },
        },
        2,
    ));
    assert_eq!(decode_thumb(0xDF12, None, base).0.flow, Flow::Svc);
    assert_eq!(decode_thumb(0xDE00, None, base).0.flow, Flow::Undefined);
    assert_eq!(decode_thumb(0xE003, None, base).0.flow, Flow::Branch { target: base + 10, link: false });
    assert_eq!(decode_thumb(0x4902, None, base).0.flow, Flow::LiteralLoad { literal: base + 12, size: 4 });
    assert_eq!(decode_thumb(0xBD10, None, base).0.flow, Flow::Return);
    assert_eq!(decode_thumb(0x4770, None, base).0.flow, Flow::Return);
    assert_eq!(decode_thumb(0x4718, None, base).0.flow, Flow::BranchRegister { register: 3, link: false });
    assert_eq!(decode_thumb(0x4798, None, base).0.flow, Flow::BranchRegister { register: 3, link: true });
    assert_eq!(decode_thumb(0x46F7, None, base).0.flow, Flow::Return); // mov pc, lr
    assert_eq!(decode_thumb(0x4487, None, base).0.flow, Flow::IndirectJump); // add pc, r0

    let bl = thumb_bl(base, base + 0x20);
    assert_eq!(
        decode_thumb(bl[0], Some(bl[1]), base),
        (
            quench::arch::arm32::discover::Instruction {
                condition: ALWAYS,
                flow: Flow::Branch { target: base + 0x20, link: true },
            },
            4,
        )
    );
    let blx = thumb_blx_arm(base, base + 0x24);
    assert_eq!(
        decode_thumb(blx[0], Some(blx[1]), base).0.flow,
        Flow::CallOtherMode { target: base + 0x24 }
    );
    assert_eq!(decode_thumb(0xF000, None, base), (
        quench::arch::arm32::discover::Instruction { condition: ALWAYS, flow: Flow::Undefined },
        2,
    ));
    assert_eq!(decode_thumb(0xF800, None, base).0.flow, Flow::Undefined);
    assert_eq!(decode_thumb(0xF000, Some(0x1234), base).0.flow, Flow::Undefined);
}

#[test]
fn analyze_discovers_calls_blx_tables_literals_and_gaps() {
    const BASE: u32 = 0x0010_0000;
    let mut bytes = Vec::new();
    let emit_arm = |b: &mut Vec<u8>, w: u32| -> u32 {
        let a = BASE + b.len() as u32;
        b.extend_from_slice(&w.to_le_bytes());
        a
    };
    let patch_arm = |b: &mut Vec<u8>, addr: u32, w: u32| {
        let off = (addr - BASE) as usize;
        b[off..off + 4].copy_from_slice(&w.to_le_bytes());
    };
    let emit_thumb = |b: &mut Vec<u8>, hw: u16| -> u32 {
        let a = BASE + b.len() as u32;
        b.extend_from_slice(&hw.to_le_bytes());
        a
    };

    // Main ARM function: literal load, BL to ARM callee, BLX to Thumb callee, jump table, return.
    let main_fn = BASE;
    let j_lit = emit_arm(&mut bytes, 0);
    let j_bl = emit_arm(&mut bytes, 0);
    let j_blx = emit_arm(&mut bytes, 0);
    let jt_addr = emit_arm(&mut bytes, 0xE08F_F100); // add pc, pc, r0, lsl #2
    emit_arm(&mut bytes, 0xE1A0_0000); // nop padding at +4
    let jt_b0 = emit_arm(&mut bytes, 0);
    let jt_b1 = emit_arm(&mut bytes, 0);
    let jt_target0 = emit_arm(&mut bytes, 0xE12F_FF1E); // bx lr
    let jt_target1 = emit_arm(&mut bytes, 0xE12F_FF1E); // bx lr
    patch_arm(&mut bytes, jt_b0, arm_b(jt_b0, jt_target0));
    patch_arm(&mut bytes, jt_b1, arm_b(jt_b1, jt_target1));
    let lit_addr = emit_arm(&mut bytes, 0x1122_3344);
    patch_arm(&mut bytes, j_lit, 0xE59F_0000 | (lit_addr - (j_lit + 8)));
    assert_eq!(decode_arm(u32::from_le_bytes(bytes[(jt_addr - BASE) as usize..][..4].try_into().unwrap()), jt_addr).flow, Flow::JumpTable);

    // ARM callee using an address table (`CMP r0, #1; LDRLS pc, [pc, r0, lsl #2]`).
    let arm_callee = emit_arm(&mut bytes, 0xE350_0001); // cmp r0, #1
    let at_ldr = emit_arm(&mut bytes, 0x979F_F100); // ldrls pc, [pc, r0, lsl #2]
    emit_arm(&mut bytes, 0xE1A0_0000); // nop at +4
    let at_slot0 = emit_arm(&mut bytes, 0);
    let at_slot1 = emit_arm(&mut bytes, 0);
    let at_case0 = emit_arm(&mut bytes, 0xE280_0001);
    emit_arm(&mut bytes, 0xE12F_FF1E); // bx lr
    patch_arm(&mut bytes, at_slot0, at_case0);

    // Thumb callee discovered via ARM BLX, calling back into an ARM leaf via Thumb BLX.
    let thumb_fn = emit_thumb(&mut bytes, 0xB500); // push {lr}
    let t_blx_addr = BASE + bytes.len() as u32;
    emit_thumb(&mut bytes, 0);
    emit_thumb(&mut bytes, 0);
    emit_thumb(&mut bytes, 0xBD00); // pop {pc}
    while bytes.len() % 4 != 0 {
        emit_thumb(&mut bytes, 0x46C0);
    }
    let arm_leaf = emit_arm(&mut bytes, 0xE12F_FF1E); // bx lr
    let t_blx = thumb_blx_arm(t_blx_addr, arm_leaf);
    bytes[(t_blx_addr - BASE) as usize..(t_blx_addr - BASE) as usize + 2].copy_from_slice(&t_blx[0].to_le_bytes());
    bytes[(t_blx_addr - BASE) as usize + 2..(t_blx_addr - BASE) as usize + 4].copy_from_slice(&t_blx[1].to_le_bytes());

    patch_arm(&mut bytes, j_bl, arm_bl(j_bl, arm_callee));
    patch_arm(&mut bytes, j_blx, arm_blx_thumb(j_blx, thumb_fn));
    patch_arm(&mut bytes, at_slot1, thumb_fn | 1);

    // Gap with non-ALWAYS word followed by an unreferenced `push {r4, lr}; pop {r4, pc}`.
    emit_arm(&mut bytes, 0x0000_0000);
    let gap_fn = emit_arm(&mut bytes, 0xE92D_4010);
    emit_arm(&mut bytes, 0xE8BD_8010);

    let program = BinaryImage::new(main_fn, Segment::new(BASE, bytes)).into_program(&[], &[]);
    let analysis = analyze(&program);

    assert!(analysis.jump_tables >= 2, "expected both jump & address tables, got {}", analysis.jump_tables);
    assert!(analysis.functions.contains_key(&main_fn));
    assert_eq!(analysis.functions[&arm_callee].source, SeedSource::Call);
    assert_eq!(analysis.functions[&thumb_fn].mode, Mode::Thumb);
    assert_eq!(analysis.functions[&arm_leaf].mode, Mode::Arm);
    assert!(analysis.functions.contains_key(&gap_fn));
    assert_eq!(analysis.functions[&gap_fn].source, SeedSource::Scan);
    assert_eq!(analysis.map[(lit_addr - BASE) as usize], Byte::Literal);
    assert_eq!(analysis.map[(at_slot0 - BASE) as usize], Byte::Literal);
    assert_eq!(analysis.map[(at_slot1 - BASE) as usize], Byte::Literal);
    assert!(analysis.functions[&arm_callee].instructions.contains(&at_case0));
    assert!(analysis.functions[&arm_callee].instructions.contains(&at_ldr));
    assert!(recompiles(main_fn, &analysis.functions[&main_fn]));
    assert_eq!(key(main_fn, Mode::Arm), main_fn);
    assert_eq!(key(thumb_fn, Mode::Thumb), thumb_fn | 1);
}

#[test]
fn containers_and_build_origins() {
    let base = 0x0010_0000;
    let make_fn = |start: u32, count: usize, mode: Mode, extra_labels: &[u32]| {
        let step = if mode == Mode::Thumb { 2 } else { 4 };
        let instructions: Vec<u32> = (0..count).map(|i| start + i as u32 * step).collect();
        let mut labels = BTreeSet::new();
        labels.insert(start);
        labels.extend(extra_labels.iter().copied());
        Function { source: SeedSource::Call, mode, instructions, labels }
    };

    let parent_len = OWN_FUNCTION + 80;
    let child_len = OWN_FUNCTION + 40;
    let grandchild_len = OWN_FUNCTION + 10;
    let child_start = base + 16 * 4;
    let grandchild_start = child_start + 8 * 4;
    let small_start = base + 20 * 4;
    let thumb_start = base + 28 * 4;

    let parent = make_fn(base, parent_len, Mode::Arm, &[child_start, grandchild_start, small_start, thumb_start]);
    let child = make_fn(child_start, child_len, Mode::Arm, &[grandchild_start]);
    let grandchild = make_fn(grandchild_start, grandchild_len, Mode::Arm, &[]);
    let small = make_fn(small_start, OWN_FUNCTION, Mode::Arm, &[]);
    let thumb_other = make_fn(thumb_start, OWN_FUNCTION + 5, Mode::Thumb, &[]);

    let mut map: BTreeMap<u32, &Function> = BTreeMap::new();
    map.insert(base, &parent);
    map.insert(child_start, &child);
    map.insert(grandchild_start, &grandchild);
    map.insert(small_start, &small);
    map.insert(thumb_start, &thumb_other);

    let cont = containers(&map);
    assert_eq!(cont.get(&child_start).copied(), Some(base));
    assert_eq!(cont.get(&grandchild_start).copied(), Some(base));
    assert!(!cont.contains_key(&small_start));
    assert!(!cont.contains_key(&thumb_start));

    let text = Segment::new(base, words_to_bytes(&(0..16u32).collect::<Vec<_>>()));
    let origins = build_origins(
        &text,
        &[
            (base, vec![(base, base + 16), (base + 12, base + 24)]),
            (base + 8, vec![(base + 8, base + 20)]),
            (base + 32, vec![(base + 32, base + 40)]),
        ],
        &[0, 1, NO_ORIGIN],
    );
    assert_eq!(origins.owners, vec![0, 1, NO_ORIGIN]);
    let ranges: Vec<(u32, u32)> = origins.pieces.iter().map(|p| (p.start, p.end)).collect();
    assert_eq!(
        ranges,
        vec![
            (base, base + 8),
            (base + 8, base + 20),
            (base + 20, base + 24),
            (base + 32, base + 40),
        ]
    );
    for piece in &origins.pieces {
        let s = (piece.start - base) as usize;
        let e = (piece.end - base) as usize;
        assert_eq!(piece.hash, CodeHash::hash_bytes(&text.bytes[s..e]));
    }
    assert_eq!(origins.runs[0].first, 0);
    assert_eq!(origins.runs[0].end, 3);
    assert_eq!(origins.runs[1].first, 1);
    assert_eq!(origins.runs[1].end, 2);
    assert_eq!(origins.runs[2].first, 3);
    assert_eq!(origins.runs[2].end, 4);

    let empty_origins = build_origins(&text, &[(base, vec![])], &[0]);
    assert!(empty_origins.pieces.is_empty());
    assert!(empty_origins.runs.is_empty());
    assert_eq!(empty_origins.functions.len(), 1);
    assert_eq!(empty_origins.owners, vec![0]);
}
