//! Static `x86_64` machine-code disassembly & ABI invariant auditor for `quench`.

#![cfg(target_arch = "x86_64")]

use std::collections::VecDeque;

use iced_x86::{
    Code, Decoder, DecoderOptions, FastFormatter, FlowControl, Instruction,
    InstructionInfoFactory, InstructionInfoOptions, Mnemonic, OpAccess, OpKind, Register,
    RflagsBits,
};
use quench::arch::arm32::abi::offsets;
use quench::arch::ppc32::abi::offsets as ppc32_offsets;
use quench::binary::{Program, Segment, SeedSource};
use quench::{
    compile_ppc32_program, compile_program, CompileOptions, CompiledImage, GuestArch, HostArch,
    MemoryMode, CACHE_FLAG_X64_FMA3,
};

#[derive(Debug, Clone, Copy)]
pub struct AuditStats {
    pub total_bytes: usize,
    pub total_insns: u64,
    pub total_entries: usize,
    pub total_branches: u64,
    pub total_host_calls: u64,
    pub stub_bytes: usize,
}

struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    fn new(len: usize) -> Self {
        Self { words: vec![0u64; (len + 64) / 64], len }
    }

    #[inline]
    fn set(&mut self, idx: usize) {
        assert!(idx < self.len, "bitset index {idx} out of bounds (len={})", self.len);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        idx < self.len && ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }
}

fn fmt_insn(instr: &Instruction) -> String {
    let mut out = String::new();
    let mut fmt = FastFormatter::new();
    fmt.format(instr, &mut out);
    format!("0x{:08X}: {out}", instr.ip())
}

fn dump_window(code: &[u8], focus_ip: u64) -> String {
    let start = focus_ip.saturating_sub(32) as usize;
    let end = (focus_ip as usize + 32).min(code.len());
    let mut decoder = Decoder::with_ip(64, &code[start..end], start as u64, DecoderOptions::NONE);
    let mut fmt = FastFormatter::new();
    let mut lines = Vec::new();
    while decoder.can_decode() {
        let instr = decoder.decode();
        let mut s = String::new();
        fmt.format(&instr, &mut s);
        let mark = if instr.ip() == focus_ip { " <--" } else { "" };
        lines.push(format!("  0x{:08X}: {s}{mark}", instr.ip()));
    }
    lines.join("\n")
}

#[derive(Clone, Copy)]
struct StubLayout {
    sync_in_start: u64,
    invoke_r11_start: u64,
    enter_start: u64,
    enter_end: u64,
    stub_bytes: usize,
}

fn locate_stubs_for(
    code: &[u8],
    enter_offset: u32,
    min_entry_off: Option<usize>,
    expected_post_enter_rets: usize,
) -> StubLayout {
    let enter_start = enter_offset as u64;
    assert!(
        (enter_start as usize) < code.len(),
        "enter_offset {enter_offset} >= code.len() {}",
        code.len()
    );

    let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    let mut ret_count_pre_enter = 0usize;
    let mut sync_in_start = None;
    let mut invoke_r11_start = None;
    let mut enter_end = None;
    let mut post_enter_rets = 0usize;
    let mut stub_bytes = None;

    while decoder.can_decode() {
        let instr = decoder.decode();
        let ip = instr.ip();
        let next_ip = instr.next_ip();

        if ip < enter_start {
            if instr.flow_control() == FlowControl::Return {
                ret_count_pre_enter += 1;
                if ret_count_pre_enter == 1 {
                    sync_in_start = Some(next_ip);
                } else if ret_count_pre_enter == 2 {
                    invoke_r11_start = Some(next_ip);
                }
            }
        } else if enter_end.is_none() {
            if instr.flow_control() == FlowControl::Return {
                enter_end = Some(next_ip);
            }
        } else if instr.flow_control() == FlowControl::Return {
            post_enter_rets += 1;
            // ARM32: 11 frame stubs (+6 RAM-range fast-hit rets in FaultFastmem) + 9 shift rets + 2 stale_check rets + 1 fault_backpatch ret + 1 fault_slow_mem ret.
            // PPC32: 12..18 frame stubs + 9 shift rets + 2 stale_check rets + 1 fault_backpatch ret + 1 fault_slow_mem ret + 2 psq quant rets.
            if post_enter_rets == expected_post_enter_rets {
                stub_bytes = Some(next_ip as usize);
                break;
            }
        }
    }

    let sync_in_start = sync_in_start.expect("failed to locate sync_in stub end");
    let invoke_r11_start = invoke_r11_start.expect("failed to locate invoke_r11 stub start");
    let enter_end = enter_end.expect("failed to locate enter stub end");
    let stub_bytes = stub_bytes.expect("failed to locate end of runtime stubs");

    assert!(
        sync_in_start < invoke_r11_start && invoke_r11_start < enter_start && enter_start < enter_end,
        "invalid stub ordering: sync_in={sync_in_start:#x} invoke_r11={invoke_r11_start:#x} enter=[{enter_start:#x},{enter_end:#x})"
    );
    assert!(
        stub_bytes <= code.len(),
        "stub_bytes {stub_bytes} exceeds code.len() {}",
        code.len()
    );
    if let Some(min_off) = min_entry_off {
        assert!(
            stub_bytes <= min_off,
            "stub_bytes {stub_bytes:#x} exceeds earliest entry offset {min_off:#x}"
        );
    }
    if stub_bytes < code.len() {
        let mut first_fn = stub_bytes;
        let aligned_end = stub_bytes.next_multiple_of(32).min(code.len());
        while first_fn < aligned_end && code[first_fn] == 0x90 {
            first_fn += 1;
        }
        let mut d = Decoder::with_ip(64, &code[first_fn..], first_fn as u64, DecoderOptions::NONE);
        let i0 = d.decode();
        assert!(
            i0.mnemonic() == Mnemonic::Sub
                && i0.op0_kind() == OpKind::Register
                && i0.op0_register() == Register::RSP
                && matches!(i0.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64)
                && i0.immediate(1) == 8,
            "expected first compiled function prologue `sub rsp, 8` at stub_bytes={stub_bytes:#x}, got:\n{}",
            fmt_insn(&i0),
        );
    }

    StubLayout { sync_in_start, invoke_r11_start, enter_start, enter_end, stub_bytes }
}

fn verify_stub_stack_alignment_for(
    code: &[u8],
    layout: &StubLayout,
    frame_stubs: usize,
    expected_post_enter_rets: usize,
    pc_disp: u64,
) {
    // Decode all stub instructions into a compact offset-indexed table so we can
    // propagate `rsp % 16` along control-flow edges in `0..layout.stub_bytes`.
    let stub_len = layout.stub_bytes;
    let mut decoder = Decoder::with_ip(64, &code[..stub_len], 0, DecoderOptions::NONE);
    let mut insns: Vec<Instruction> = Vec::new();
    let mut idx_at = vec![u32::MAX; stub_len];
    while decoder.can_decode() {
        let instr = decoder.decode();
        let ip = instr.ip() as usize;
        idx_at[ip] = insns.len() as u32;
        insns.push(instr);
    }

    let mut rsp_mod16: Vec<Option<u8>> = vec![None; insns.len()];
    let mut queue: VecDeque<(usize, u8)> = VecDeque::new();
    let mut seed_ip = |ip: usize, mod16: u8| {
        if ip < stub_len {
            let idx = idx_at[ip];
            assert_ne!(idx, u32::MAX, "stub seed 0x{ip:X} not at instruction start");
            queue.push_back((idx as usize, mod16));
        }
    };

    // Function/call-style stub entries start with `RSP % 16 == 8` (caller `call` pushed 8 bytes):
    seed_ip(0, 8);
    seed_ip(layout.sync_in_start as usize, 8);
    seed_ip(layout.invoke_r11_start as usize, 8);
    seed_ip(layout.enter_start as usize, 8);

    // After `enter_end`, each of the 11 frame stubs starts right after the previous `ret`.
    // Also detect the 4 shift stubs (which have multiple `ret`s each, all at `mod16 == 8`).
    let mut post_enter_rets = 0usize;
    let mut next_is_frame_stub = true;
    for instr in &insns {
        let ip = instr.ip() as usize;
        if ip < layout.enter_end as usize {
            continue;
        }
        if next_is_frame_stub {
            seed_ip(ip, 8);
            next_is_frame_stub = false;
        }
        if instr.flow_control() == FlowControl::Return {
            post_enter_rets += 1;
            if post_enter_rets < frame_stubs {
                next_is_frame_stub = true;
            } else if post_enter_rets == frame_stubs
                || post_enter_rets == frame_stubs + 3
                || post_enter_rets == frame_stubs + 6
                || post_enter_rets == frame_stubs + 8
                || post_enter_rets == frame_stubs + 9
                || post_enter_rets == frame_stubs + 11
            {
                // Entry of shift_lsl_c, shift_lsr_c, shift_asr_c, shift_ror_c, stale_check,
                // and fault_backpatch.
                seed_ip(instr.next_ip() as usize, 8);
            } else if post_enter_rets == frame_stubs + 12 {
                // Entry of fault_slow_mem (called after `push imm32(desc)` -> RSP % 16 == 0).
                seed_ip(instr.next_ip() as usize, 0);
            } else if expected_post_enter_rets == frame_stubs + 15
                && (post_enter_rets == frame_stubs + 13 || post_enter_rets == frame_stubs + 14)
            {
                // Entry of PPC32 PsqLoadQuant and PsqStoreQuant (normal `call` -> RSP % 16 == 8).
                seed_ip(instr.next_ip() as usize, 8);
            }
        }
    }

    // `indirect_jump` (immediately after `indirect_call`'s `sub rsp, 8`) is
    // entered by tail-jumps with `RSP % 16 == 0`.
    let mut found_indirect_jump = false;
    for w in insns.windows(2) {
        if w[0].ip() >= layout.enter_end
            && w[0].mnemonic() == Mnemonic::Sub
            && w[0].op0_kind() == OpKind::Register
            && w[0].op0_register() == Register::RSP
            && matches!(w[0].op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64)
            && w[0].immediate(1) == 8
            && w[1].mnemonic() == Mnemonic::Mov
            && w[1].op0_kind() == OpKind::Register
            && w[1].op0_register() == Register::EAX
            && w[1].op1_kind() == OpKind::Memory
            && w[1].memory_base() == Register::RBX
            && w[1].memory_displacement64() == pc_disp
        {
            seed_ip(w[1].ip() as usize, 0);
            found_indirect_jump = true;
            break;
        }
    }
    assert!(found_indirect_jump, "failed to locate indirect_jump stub entry");

    while let Some((idx, cur_mod16)) = queue.pop_front() {
        if let Some(prev) = rsp_mod16[idx] {
            assert_eq!(
                prev, cur_mod16,
                "inconsistent stack alignment in stub at {}: {prev} vs {cur_mod16}",
                fmt_insn(&insns[idx])
            );
            continue;
        }
        rsp_mod16[idx] = Some(cur_mod16);
        let instr = &insns[idx];

        let mut next_mod16 = cur_mod16;
        match instr.mnemonic() {
            Mnemonic::Push | Mnemonic::Pushfq => next_mod16 = (next_mod16 + 8) & 15,
            Mnemonic::Pop | Mnemonic::Popfq => next_mod16 = (next_mod16 + 8) & 15,
            Mnemonic::Sub
                if instr.op0_kind() == OpKind::Register
                    && instr.op0_register() == Register::RSP
                    && matches!(instr.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64) =>
            {
                let imm = instr.immediate(1);
                next_mod16 = ((next_mod16 as i64 - imm as i64).rem_euclid(16)) as u8;
            }
            Mnemonic::Add
                if instr.op0_kind() == OpKind::Register
                    && instr.op0_register() == Register::RSP
                    && matches!(instr.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64) =>
            {
                let imm = instr.immediate(1);
                next_mod16 = ((next_mod16 as i64 + imm as i64).rem_euclid(16)) as u8;
            }
            _ => {}
        }

        match instr.flow_control() {
            FlowControl::Return => {
                let is_ret_8 = instr.op_count() == 1 && instr.immediate(0) == 8;
                let expected_mod16 = if is_ret_8 { 0 } else { 8 };
                assert_eq!(
                    cur_mod16, expected_mod16,
                    "stub return with unaligned RSP%16={cur_mod16} (expected {expected_mod16}) at {}",
                    fmt_insn(instr)
                );
            }
            FlowControl::Call | FlowControl::IndirectCall => {
                assert_eq!(
                    cur_mod16, 0,
                    "stub call with unaligned RSP%16={cur_mod16} (must be 0 before call) at {}",
                    fmt_insn(instr)
                );
                if (instr.next_ip() as usize) < stub_len {
                    let next_idx = idx_at[instr.next_ip() as usize] as usize;
                    queue.push_back((next_idx, next_mod16));
                }
            }
            FlowControl::UnconditionalBranch => {
                let target = instr.near_branch64() as usize;
                assert!(target < stub_len);
                queue.push_back((idx_at[target] as usize, next_mod16));
            }
            FlowControl::ConditionalBranch => {
                let target = instr.near_branch64() as usize;
                assert!(target < stub_len);
                queue.push_back((idx_at[target] as usize, next_mod16));
                if (instr.next_ip() as usize) < stub_len {
                    queue.push_back((idx_at[instr.next_ip() as usize] as usize, next_mod16));
                }
            }
            FlowControl::IndirectBranch => {
                assert_eq!(
                    cur_mod16, 0,
                    "stub indirect tail jump with RSP%16={cur_mod16} (expected 0) at {}",
                    fmt_insn(instr)
                );
            }
            FlowControl::Next => {
                if (instr.next_ip() as usize) < stub_len {
                    queue.push_back((idx_at[instr.next_ip() as usize] as usize, next_mod16));
                }
            }
            other => panic!("unexpected stub FlowControl {other:?} at {}", fmt_insn(instr)),
        }
    }

    for (i, m) in rsp_mod16.iter().enumerate() {
        assert!(m.is_some(), "unreachable stub instruction at {}", fmt_insn(&insns[i]));
    }
}

fn audit_aot_image(image: &CompiledImage) -> AuditStats {
    let frame_stubs = if (image.flags & quench::CACHE_FLAG_FASTMEM_FAULT) != 0 {
        17
    } else {
        11
    };
    audit_aot_image_for(
        image,
        GuestArch::Arm32,
        offsets::HOST_MXCSR as u64,
        frame_stubs,
        13,
        (offsets::CTX_R0 + 15 * 4) as u64,
        Some(offsets::FN_VFP_VECTOR as u64),
    )
}

fn audit_ppc32_x64_image(image: &CompiledImage) -> AuditStats {
    let frame_stubs = if (image.flags & quench::CACHE_FLAG_FASTMEM_FAULT) != 0 {
        18
    } else if (image.flags & quench::CACHE_FLAG_FASTMEM) == 0 {
        15
    } else {
        12
    };
    audit_aot_image_for(
        image,
        GuestArch::Ppc32,
        ppc32_offsets::HOST_MXCSR as u64,
        frame_stubs,
        15,
        ppc32_offsets::CTX_PC as u64,
        None,
    )
}

fn audit_aot_image_for(
    image: &CompiledImage,
    expected_guest: GuestArch,
    host_mxcsr_off: u64,
    frame_stubs: usize,
    extra_post_enter_rets: usize,
    pc_disp: u64,
    vfp_vector_off: Option<u64>,
) -> AuditStats {
    assert_eq!(image.guest_arch, expected_guest);
    assert_eq!(image.host_arch, HostArch::X86_64);
    let code = image.code_bytes();
    assert!(!code.is_empty(), "AOT image code buffer is empty");

    let mut insn_starts = BitSet::new(code.len() + 1);
    let mut branch_targets = BitSet::new(code.len() + 1);
    let mut total_insns = 0u64;
    let mut total_branches = 0u64;

    // Pass 1: Linear decode, instruction validity, branch-target capture.
    {
        let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
        while decoder.can_decode() {
            let instr = decoder.decode();
            let ip = instr.ip() as usize;
            assert!(
                !instr.is_invalid()
                    && instr.code() != Code::INVALID
                    && instr.mnemonic() != Mnemonic::Ud2
                    && instr.mnemonic() != Mnemonic::Int3,
                "invalid/trap instruction decoded at 0x{ip:08X}:\n{}",
                dump_window(code, ip as u64)
            );
            insn_starts.set(ip);
            total_insns += 1;

            match instr.flow_control() {
                FlowControl::Next | FlowControl::Return => {}
                FlowControl::ConditionalBranch
                | FlowControl::UnconditionalBranch
                | FlowControl::Call => {
                    total_branches += 1;
                    assert_eq!(
                        instr.op0_kind(),
                        OpKind::NearBranch64,
                        "expected NearBranch64 operand at {}",
                        fmt_insn(&instr)
                    );
                    let target = instr.near_branch64() as usize;
                    assert!(
                        target < code.len(),
                        "out-of-bounds branch target 0x{target:08X} (code len 0x{:X}) at {}",
                        code.len(),
                        fmt_insn(&instr)
                    );
                    branch_targets.set(target);
                }
                FlowControl::IndirectBranch | FlowControl::IndirectCall => {
                    total_branches += 1;
                }
                other => {
                    panic!("unexpected FlowControl {other:?} at {}", fmt_insn(&instr));
                }
            }
        }
        assert_eq!(
            decoder.position(),
            code.len(),
            "decoder stopped early at {} of {} bytes",
            decoder.position(),
            code.len()
        );
    }

    assert!(
        (image.enter_offset as usize) < code.len(),
        "enter_offset {} out of bounds ({})",
        image.enter_offset,
        code.len()
    );
    branch_targets.set(image.enter_offset as usize);

    let mut min_entry_off: Option<usize> = None;
    for &(guest_key, byte_off) in &image.entries {
        let off = byte_off as usize;
        assert!(
            off < code.len(),
            "entry 0x{guest_key:08X} byte offset {off} >= code.len() {}",
            code.len()
        );
        branch_targets.set(off);
        min_entry_off = Some(min_entry_off.map_or(off, |m| m.min(off)));
    }

    for (word_idx, (&bt, &is)) in branch_targets
        .words
        .iter()
        .zip(insn_starts.words.iter())
        .enumerate()
    {
        let bad = bt & !is;
        if bad != 0 {
            let bit = bad.trailing_zeros() as usize;
            let off = (word_idx << 6) + bit;
            panic!(
                "branch/entry target 0x{off:08X} does NOT land on an instruction boundary!\n{}",
                dump_window(code, off as u64)
            );
        }
    }

    let expected_post_enter_rets = frame_stubs + extra_post_enter_rets;
    let layout = locate_stubs_for(code, image.enter_offset, min_entry_off, expected_post_enter_rets);
    verify_stub_stack_alignment_for(code, &layout, frame_stubs, expected_post_enter_rets, pc_disp);

    // Pass 2: Register pinning, stack frame integrity, HOST_MXCSR restore, and EFLAGS dataflow.
    let mut total_host_calls = 0u64;
    let mut live_flags: u32 = 0;
    let mut prev_instr: Option<Instruction> = None;
    let mut info_factory = InstructionInfoFactory::new();

    // Check `enter` prologue/epilogue callee-saved restore and HOST_MXCSR save/restore.
    let mut enter_saved_host_mxcsr = false;
    let mut enter_restored_host_mxcsr = false;
    let mut enter_pops = Vec::new();
    let mut pending_ret_after_add_rsp_8 = false;

    let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    while decoder.can_decode() {
        let instr = decoder.decode();
        let ip = instr.ip();
        let in_enter = ip >= layout.enter_start && ip < layout.enter_end;
        let in_sync_in = ip >= layout.sync_in_start && ip < layout.invoke_r11_start;
        let in_stubs = (ip as usize) < layout.stub_bytes;

        if ip == 0 || ip == image.enter_offset as u64 || branch_targets.get(ip as usize) {
            live_flags = 0;
        }

        // Verify paired epilogue invariants (`add rsp, 8; ret`) in compiled code.
        if !in_stubs {
            if pending_ret_after_add_rsp_8 {
                assert!(
                    instr.flow_control() == FlowControl::Return,
                    "compiled `add rsp, 8` not immediately followed by `ret` at {}\n{}",
                    fmt_insn(&instr),
                    dump_window(code, ip)
                );
                pending_ret_after_add_rsp_8 = false;
            } else if instr.flow_control() == FlowControl::Return {
                panic!(
                    "compiled `ret` not immediately preceded by `add rsp, 8` at {}\n{}",
                    fmt_insn(&instr),
                    dump_window(code, ip)
                );
            }
        }

        // EFLAGS read check before updating live_flags (`pushfq` snapshots opaque caller flags).
        let rflags_read = instr.rflags_read();
        if instr.mnemonic() != Mnemonic::Pushfq && (rflags_read & !live_flags) != 0 {
            panic!(
                "EFLAGS hazard at {}: reads 0x{rflags_read:X} while live_flags=0x{live_flags:X} (missing=0x{:X})\n{}",
                fmt_insn(&instr),
                rflags_read & !live_flags,
                dump_window(code, ip)
            );
        }

        // HOST_MXCSR check on `call qword ptr [rbx + disp]`
        if instr.mnemonic() == Mnemonic::Call && instr.op0_kind() == OpKind::Memory {
            assert!(
                instr.memory_base() == Register::RBX && instr.memory_index() == Register::None,
                "unexpected indirect memory call target at {}\n{}",
                fmt_insn(&instr),
                dump_window(code, ip)
            );
            total_host_calls += 1;
            let disp = instr.memory_displacement64();
            if Some(disp) != vfp_vector_off {
                let prev = prev_instr.as_ref().unwrap_or_else(|| {
                    panic!("host call without preceding instruction at {}", fmt_insn(&instr))
                });
                let ok_ldmxcsr = prev.mnemonic() == Mnemonic::Ldmxcsr
                    && prev.op0_kind() == OpKind::Memory
                    && prev.memory_base() == Register::RBX
                    && prev.memory_index() == Register::None
                    && prev.memory_displacement64() == host_mxcsr_off;
                assert!(
                    ok_ldmxcsr,
                    "host call [rbx + {disp}] not preceded by `ldmxcsr dword ptr [rbx + {host_mxcsr_off}]`!\n  prev: {}\n  call: {}\n{}",
                    fmt_insn(prev),
                    fmt_insn(&instr),
                    dump_window(code, ip)
                );
            }
        }

        // Track `enter` invariants.
        if in_enter {
            if instr.mnemonic() == Mnemonic::Mov
                && instr.op0_kind() == OpKind::Memory
                && instr.memory_base() == Register::RBX
                && instr.memory_displacement64() == host_mxcsr_off
            {
                enter_saved_host_mxcsr = true;
            }
            if instr.mnemonic() == Mnemonic::Ldmxcsr
                && instr.op0_kind() == OpKind::Memory
                && instr.memory_base() == Register::RBX
                && instr.memory_displacement64() == host_mxcsr_off
            {
                enter_restored_host_mxcsr = true;
            }
            if instr.mnemonic() == Mnemonic::Pop && instr.op0_kind() == OpKind::Register {
                enter_pops.push(instr.op0_register());
            }
        }

        // Pinned register & stack register write checks.
        let info = info_factory.info_options(&instr, InstructionInfoOptions::NO_MEMORY_USAGE);
        for reg_info in info.used_registers() {
            if !matches!(
                reg_info.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) {
                continue;
            }
            let reg = reg_info.register();
            let full = reg.full_register();
            if full == Register::RBX && !in_enter {
                panic!(
                    "RBX written outside `enter` at {}\n{}",
                    fmt_insn(&instr),
                    dump_window(code, ip)
                );
            }
            if full == Register::R12 && !in_enter && !in_sync_in {
                panic!(
                    "{full:?} written outside `enter`/`sync_in` at {}\n{}",
                    fmt_insn(&instr),
                    dump_window(code, ip)
                );
            }
            if expected_guest == GuestArch::Arm32 && !in_enter && full == Register::RBP && reg != Register::EBP {
                // `iced-x86` may report the full 64-bit register `RBP` on 32-bit writes to `EBP`
                // because x86_64 zero-extends the upper 32 bits; allow only true 32-bit `EBP` writes.
                let is_32bit_ebp_write = instr.op_count() >= 1
                    && instr.op0_kind() == OpKind::Register
                    && instr.op0_register() == Register::EBP;
                if !is_32bit_ebp_write {
                    panic!(
                        "RBP (guest r2) written with non-32-bit register {reg:?} outside `enter` at {}\n{}",
                        fmt_insn(&instr),
                        dump_window(code, ip)
                    );
                }
            }
            if expected_guest == GuestArch::Arm32 && !in_enter && full == Register::R13 && reg != Register::R13D {
                let is_32bit_r13d_write = instr.op_count() >= 1
                    && instr.op0_kind() == OpKind::Register
                    && instr.op0_register() == Register::R13D;
                if !is_32bit_r13d_write {
                    panic!(
                        "R13 (guest r3) written with non-32-bit register {reg:?} outside `enter` at {}\n{}",
                        fmt_insn(&instr),
                        dump_window(code, ip)
                    );
                }
            }
            if !in_stubs {
                if full == Register::R14
                    && !matches!(instr.mnemonic(), Mnemonic::Add | Mnemonic::Sub)
                {
                    panic!(
                        "R14 (budget/depth) written by non-Add/Sub at {}\n{}",
                        fmt_insn(&instr),
                        dump_window(code, ip)
                    );
                }
                if full == Register::R15
                    && !matches!(instr.mnemonic(), Mnemonic::Mov | Mnemonic::And | Mnemonic::Or)
                {
                    panic!(
                        "R15 (NZCV) written by unexpected op at {}\n{}",
                        fmt_insn(&instr),
                        dump_window(code, ip)
                    );
                }
                // `RBP` and `R13` are permanently pinned guest `r2` and `r3` and may be written freely.
                if full == Register::RSP {
                    let is_sub_rsp_8 = instr.mnemonic() == Mnemonic::Sub
                        && instr.op0_kind() == OpKind::Register
                        && instr.op0_register() == Register::RSP
                        && matches!(instr.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64)
                        && instr.immediate(1) == 8;
                    let is_add_rsp_8 = instr.mnemonic() == Mnemonic::Add
                        && instr.op0_kind() == OpKind::Register
                        && instr.op0_register() == Register::RSP
                        && matches!(instr.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64)
                        && {
                            let imm = instr.immediate(1);
                            imm == 8
                                || (expected_guest == GuestArch::Ppc32
                                    && (8..=4104).contains(&imm)
                                    && (imm & 15) == 8)
                        };
                    let is_ppc_spill_adj = expected_guest == GuestArch::Ppc32
                        && matches!(instr.mnemonic(), Mnemonic::Sub | Mnemonic::Add)
                        && instr.op0_kind() == OpKind::Register
                        && instr.op0_register() == Register::RSP
                        && matches!(instr.op1_kind(), OpKind::Immediate8to64 | OpKind::Immediate32to64)
                        && {
                            let imm = instr.immediate(1);
                            imm > 0 && imm <= 4096 && (imm & 15) == 0
                        };
                    let is_fault_stub_rsp = (image.flags & quench::CACHE_FLAG_FASTMEM_FAULT) != 0
                        && instr.mnemonic() == Mnemonic::Push
                        && matches!(
                            instr.op0_kind(),
                            OpKind::Immediate8to64 | OpKind::Immediate32to64
                        );
                    let is_ret = instr.flow_control() == FlowControl::Return;
                    let is_call_rsp = matches!(
                        instr.flow_control(),
                        FlowControl::Call | FlowControl::IndirectCall
                    );

                    if is_add_rsp_8 && !is_fault_stub_rsp {
                        pending_ret_after_add_rsp_8 = true;
                    } else if !(is_sub_rsp_8
                        || is_ppc_spill_adj
                        || is_fault_stub_rsp
                        || is_ret
                        || is_call_rsp)
                    {
                        panic!(
                            "compiled instruction illegally writes RSP at {}\n{}",
                            fmt_insn(&instr),
                            dump_window(code, ip)
                        );
                    }
                }
            }
        }

        // Update live_flags for next linear instruction.
        let mut defined =
            instr.rflags_written() | instr.rflags_cleared() | instr.rflags_set();
        let mut undef = instr.rflags_undefined();
        if in_stubs
            && matches!(instr.mnemonic(), Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar)
            && instr.op_count() >= 2
            && instr.op1_kind() == OpKind::Register
            && instr.op1_register() == Register::CL
        {
            // Stub shift helpers explicitly guard `1 <= cl <= 31` before executing
            // `shl/shr/sar eax, cl`, so x86 always defines CF dynamically here.
            defined |= RflagsBits::CF;
            undef &= !RflagsBits::CF;
        }
        live_flags = (live_flags & !undef) | defined;

        if matches!(
            instr.flow_control(),
            FlowControl::Call
                | FlowControl::IndirectCall
                | FlowControl::IndirectBranch
                | FlowControl::UnconditionalBranch
                | FlowControl::Return
        ) {
            live_flags = 0;
        }

        prev_instr = Some(instr);
    }

    assert!(!pending_ret_after_add_rsp_8, "trailing `add rsp, 8` at end of buffer");
    assert!(enter_saved_host_mxcsr, "`enter` did not save HOST_MXCSR");
    assert!(enter_restored_host_mxcsr, "`enter` did not restore HOST_MXCSR");
    assert_eq!(
        enter_pops,
        vec![
            Register::R15,
            Register::R14,
            Register::R13,
            Register::R12,
            Register::RBX,
            Register::RBP,
        ],
        "`enter` did not restore callee-saved registers in expected order"
    );

    AuditStats {
        total_bytes: code.len(),
        total_insns,
        total_entries: image.entries.len(),
        total_branches,
        total_host_calls,
        stub_bytes: layout.stub_bytes,
    }
}

// ---------------------------------------------------------------------------
// Synthetic ARM + Thumb + VFP + DSP + Overrides + Slowpaths Audit Test
// ---------------------------------------------------------------------------

#[allow(dead_code)]
mod synth {
    pub const EQ: u32 = 0;
    pub const NE: u32 = 1;
    pub const AL: u32 = 14;

    pub const LSL: u32 = 0;
    pub const LSR: u32 = 1;
    pub const ASR: u32 = 2;
    pub const ROR: u32 = 3;

    pub const OP_ADD: u32 = 4;
    pub const OP_ADC: u32 = 5;
    pub const OP_SBC: u32 = 6;
    pub const OP_RSB: u32 = 3;
    pub const OP_MOV: u32 = 13;

    pub const fn dp_imm(cond: u32, op: u32, s: bool, rn: u32, rd: u32, imm8: u32, rot4: u32) -> u32 {
        (cond << 28) | (1 << 25) | (op << 21) | ((s as u32) << 20) | (rn << 16) | (rd << 12) | (rot4 << 8) | (imm8 & 0xFF)
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn dp_reg_imm(cond: u32, op: u32, s: bool, rn: u32, rd: u32, rm: u32, st: u32, imm5: u32) -> u32 {
        (cond << 28) | (op << 21) | ((s as u32) << 20) | (rn << 16) | (rd << 12) | ((imm5 & 31) << 7) | ((st & 3) << 5) | rm
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn dp_reg_reg(cond: u32, op: u32, s: bool, rn: u32, rd: u32, rm: u32, st: u32, rs: u32) -> u32 {
        (cond << 28) | (op << 21) | ((s as u32) << 20) | (rn << 16) | (rd << 12) | ((rs & 15) << 8) | ((st & 3) << 5) | 0x10 | rm
    }

    pub const fn b_cond(cond: u32, cur: u32, target: u32) -> u32 {
        let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
        (cond << 28) | 0x0A00_0000 | ((off as u32) & 0x00FF_FFFF)
    }

    pub const fn bl_cond(cond: u32, cur: u32, target: u32) -> u32 {
        let off = (target.wrapping_sub(cur.wrapping_add(8)) as i32) >> 2;
        (cond << 28) | 0x0B00_0000 | ((off as u32) & 0x00FF_FFFF)
    }

    pub const fn blx_thumb(cur: u32, target_thumb: u32) -> u32 {
        let diff = target_thumb.wrapping_sub(cur.wrapping_add(8)) as i32;
        let h = ((diff >> 1) & 1) as u32;
        let imm24 = ((diff >> 2) as u32) & 0x00FF_FFFF;
        0xFA00_0000 | (h << 24) | imm24
    }

    pub const fn bx(cond: u32, rm: u32) -> u32 { (cond << 28) | 0x012F_FF10 | rm }
    pub const fn blx_reg(cond: u32, rm: u32) -> u32 { (cond << 28) | 0x012F_FF30 | rm }
    pub const fn clz(cond: u32, rd: u32, rm: u32) -> u32 { (cond << 28) | 0x016F_0F10 | (rd << 12) | rm }
    pub const fn mrs_cpsr(cond: u32, rd: u32) -> u32 { (cond << 28) | 0x010F_0000 | (rd << 12) }
    pub const fn msr_cpsr_f_imm(cond: u32, imm8: u32) -> u32 { (cond << 28) | 0x0328_F000 | (imm8 & 0xFF) }

    pub const fn ldr_pc_rel(cond: u32, rd: u32, byte: bool, cur: u32, lit: u32) -> u32 {
        let up = lit >= cur + 8;
        let off = if up { lit - (cur + 8) } else { (cur + 8) - lit };
        (cond << 28) | (1 << 26) | (1 << 24) | ((up as u32) << 23) | ((byte as u32) << 22) | (1 << 20) | (15 << 16) | (rd << 12) | (off & 0xFFF)
    }

    pub const fn vldr_pc_rel(cond: u32, double: bool, rd: u32, cur: u32, lit: u32) -> u32 {
        let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
        let up = lit >= cur + 8;
        let words = (if up { lit - (cur + 8) } else { (cur + 8) - lit }) / 4;
        (cond << 28) | 0x0D1F_0A00 | ((double as u32) << 8) | (db << 22) | ((up as u32) << 23) | (vd << 12) | (words & 0xFF)
    }

    pub const fn vfp_dp(cond: u32, double: bool, opc1: u32, neg: bool, rd: u32, rn: u32, rm: u32) -> u32 {
        let (vd, db) = if double { (rd & 0xF, (rd >> 4) & 1) } else { ((rd >> 1) & 0xF, rd & 1) };
        let (vn, nb) = if double { (rn & 0xF, (rn >> 4) & 1) } else { ((rn >> 1) & 0xF, rn & 1) };
        let (vm, mb) = if double { (rm & 0xF, (rm >> 4) & 1) } else { ((rm >> 1) & 0xF, rm & 1) };
        (cond << 28) | 0x0E00_0A00 | ((double as u32) << 8) | ((opc1 & 0xB) << 20) | (db << 22) | (vn << 16) | (vd << 12) | (nb << 7) | ((neg as u32) << 6) | (mb << 5) | vm
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn vfp_ext(cond: u32, double: bool, opc2: u32, top: bool, vd: u32, db: u32, vm: u32, mb: u32) -> u32 {
        (cond << 28) | 0x0EB0_0A40 | ((double as u32) << 8) | (db << 22) | ((opc2 & 0xF) << 16) | (vd << 12) | ((top as u32) << 7) | (mb << 5) | vm
    }

    pub struct Builder {
        pub base: u32,
        pub bytes: Vec<u8>,
    }

    impl Builder {
        pub fn new(base: u32) -> Self { Self { base, bytes: Vec::new() } }
        pub fn addr(&self) -> u32 { self.base + self.bytes.len() as u32 }
        pub fn align4(&mut self) { while !self.bytes.len().is_multiple_of(4) { self.bytes.extend_from_slice(&0x46C0u16.to_le_bytes()); } }
        pub fn arm(&mut self, w: u32) -> u32 { let a = self.addr(); self.bytes.extend_from_slice(&w.to_le_bytes()); a }
        pub fn patch_arm(&mut self, addr: u32, w: u32) {
            let off = (addr - self.base) as usize;
            self.bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        pub fn thumb(&mut self, hw: u16) -> u32 { let a = self.addr(); self.bytes.extend_from_slice(&hw.to_le_bytes()); a }
        pub fn patch_thumb(&mut self, addr: u32, hw: u16) {
            let off = (addr - self.base) as usize;
            self.bytes[off..off + 2].copy_from_slice(&hw.to_le_bytes());
        }
        pub fn thumb_pair(&mut self, pair: [u16; 2]) -> u32 { let a = self.addr(); self.thumb(pair[0]); self.thumb(pair[1]); a }
    }
}

#[test]
fn audit_synthetic_x64_image_with_overrides_vfp_thumb_and_slowpaths() {
    use synth::*;

    const SYNTH_BASE: u32 = 0x0010_0000;
    let mut b = Builder::new(SYNTH_BASE);

    // 1. Overridden ARM function (`arm_ovr`)
    let arm_ovr = b.addr();
    b.arm(dp_imm(AL, OP_ADD, true, 0, 0, 1, 0)); // adds r0, r0, #1
    b.arm(bx(AL, 14));

    // 2. Thumb callee (`thumb_fn`) + Thumb overridden leaf (`thumb_ovr`)
    let thumb_ovr = b.addr();
    b.thumb(0x3007); // adds r0, #7
    b.thumb(0x4770); // bx lr

    let thumb_fn = b.addr();
    b.thumb(0xB510); // push {r4, lr}
    b.thumb(0x242A); // movs r4, #42
    b.thumb(0x1900); // adds r0, r0, r4
    b.thumb(0x4160); // adcs r0, r4
    b.thumb(0x41A0); // sbcs r0, r4
    b.thumb(0x4264); // negs r4, r4
    b.thumb(0x40A0); // lsls r0, r4 (ShiftLslC)
    b.thumb(0x40E0); // lsrs r0, r4 (ShiftLsrC)
    b.thumb(0x4120); // asrs r0, r4 (ShiftAsrC)
    b.thumb(0x41E0); // rors r0, r4 (ShiftRorC)
    b.thumb(0x4360); // muls r0, r4
    #[allow(clippy::identity_op)]
    b.thumb(0x4480 | (8 & 7) | (1 << 7)); // add r8, r0
    b.thumb(0x4501); // cmp r1, r0
    let j_t_cond = b.thumb(0);
    b.thumb(0x3001); // adds r0, #1
    let t_after_cond = b.addr();
    let diff_t = ((t_after_cond.wrapping_sub(j_t_cond + 4)) as i32) >> 1;
    b.patch_thumb(j_t_cond, 0xD000 | ((diff_t as u16) & 0xFF)); // beq t_after_cond
    b.thumb(0x4798); // blx r3 (IndirectCall)
    // BL to thumb_ovr
    let diff_bl = thumb_ovr.wrapping_sub(b.addr() + 4) as i32;
    b.thumb_pair([
        0xF000 | (((diff_bl >> 12) as u16) & 0x7FF),
        0xF800 | (((diff_bl >> 1) as u16) & 0x7FF),
    ]);
    // BLX to arm_ovr
    let pc_al = (b.addr() + 4) & !3;
    let diff_blx = arm_ovr.wrapping_sub(pc_al) as i32;
    b.thumb_pair([
        0xF000 | (((diff_blx >> 12) as u16) & 0x7FF),
        0xE800 | (((diff_blx >> 1) as u16) & 0x7FE),
    ]);
    b.thumb(0xBD10); // pop {r4, pc}
    b.align4();

    // 3. ARM tail-jump caller into `arm_ovr`
    let arm_tail_ovr = b.addr();
    let j_tail = b.arm(0);
    b.patch_arm(j_tail, b_cond(AL, j_tail, arm_ovr));

    // 4. Main ARM function covering ALU, conditional skips/branches, memory, DSP/media,
    //    VFP scalar + short vector, literal folding, DirectCall/IndirectCall, Interpret, SVC.
    let arm_main = b.addr();
    let j_ldr_lit = b.arm(0);
    let j_vldr_s = b.arm(0);
    let j_vldr_d = b.arm(0);
    b.arm(dp_reg_imm(AL, OP_ADD, true, 0, 4, 1, LSL, 3)); // adds r4, r0, r1, lsl #3
    b.arm(dp_reg_imm(EQ, OP_ADC, true, 4, 5, 2, ROR, 0)); // adceqs r5, r4, r2, ror #0 (RRX)
    b.arm(dp_reg_reg(NE, OP_SBC, true, 5, 6, 1, LSL, 2)); // sbcnes r6, r5, r1, lsl r2
    b.arm(dp_reg_reg(AL, OP_MOV, true, 0, 7, 1, ASR, 2)); // movs r7, r1, asr r2
    b.arm(dp_imm(AL, OP_RSB, true, 7, 7, 1, 0)); // rsbs r7, r7, #1
    b.arm(clz(AL, 8, 7));
    b.arm(mrs_cpsr(AL, 9));
    b.arm(msr_cpsr_f_imm(AL, 0xF0));
    let j_cond_br = b.arm(0);
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 5, 0));
    let arm_cond_target = b.addr();
    b.patch_arm(j_cond_br, b_cond(EQ, j_cond_br, arm_cond_target));

    // Memory ops (LDR/STR/LDRB/STRH/LDRD/STRD/LDMIA/STMDB/LDREX/STREX/CLREX)
    b.arm(0xE580_2000); // str r2, [r0]
    b.arm(0xE590_3000); // ldr r3, [r0]
    b.arm(0xE1C0_20B2); // strh r2, [r0, #2]
    b.arm(0xE1D0_40F2); // ldrsh r4, [r0, #2]
    b.arm(0xE1C0_20F0); // strd r2, [r0]
    b.arm(0xE1C0_40D0); // ldrd r4, [r0]
    b.arm(0xE92D_4030); // push {r4, r5, lr}
    b.arm(0xE8BD_4030); // pop {r4, r5, lr}
    b.arm(0xE190_A99F); // ldrex r10, [r0]
    b.arm(0xE180_B993); // strex r11, r3, [r0]
    b.arm(0xF57F_F01F); // clrex
    b.arm(0xEE1D_0F70); // mrc p15, 0, r0, c13, c0, 3

    // DSP / Media / Parallel SIMD (exercises MediaParallel stub + inline saturation/byte ops)
    b.arm(0xE100_4051); // qadd r4, r1, r0
    b.arm(0xE140_5051); // qdadd r5, r1, r0
    b.arm(0xE107_1280); // smlabb r7, r0, r2, r1
    b.arm(0xE0C6_5291); // smlal r5, r6, r1, r2
    b.arm(0xE709_1210); // smlad r9, r0, r2, r1
    b.arm(0xE75A_1230); // smmlar r10, r0, r2, r1
    b.arm(0xE650_4F12); // uadd16 r4, r0, r2 (MediaParallel)
    b.arm(0xE680_5FB2); // sel r5, r0, r2
    b.arm(0xE6BF_9F30); // rev r9, r0
    b.arm(0xE6FF_AF30); // rbit r10, r0
    b.arm(0xE6ED_C110); // usat r12, #13, r0, lsl #2
    b.arm(0xE781_2210); // usada8 r1, r0, r2, r2

    // VFP scalar & short-vector (s8..s15 / d4..d7 -> VfpVector stub when emit_vfp_vectors=true)
    b.arm(vfp_dp(AL, false, 0b0011, false, 2, 0, 1)); // vadd.f32 s2, s0, s1 (scalar)
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 9, 10)); // vadd.f32 s8, s9, s10 (vector check!)
    b.arm(vfp_dp(AL, true, 0b0011, true, 4, 5, 6)); // vsub.f64 d4, d5, d6 (vector check!)
    b.arm(vfp_dp(AL, false, 0b0000, false, 12, 13, 14)); // vmla.f32 s12, s13, s14 (vector check!)
    b.arm(vfp_ext(AL, false, 0b0001, true, 16 >> 1, 16 & 1, 17 >> 1, 17 & 1)); // vsqrt.f32 s16, s17
    b.arm(0xEEB4_3AC2); // vcmpe.f32 s6, s5
    b.arm(0xEEF1_FA10); // fmstat
    b.arm(0xEEFD_7AC2); // vcvt.s32.f32 s15, s5 (VfpToInt)
    b.arm(0xEEB8_7AC0); // vcvt.f32.s32 s14, s0
    b.arm(0xEE00_0A10); // vmov s0, r0
    b.arm(0xEE10_0A10); // vmov r0, s0
    b.arm(0xED2D_0A04); // vpush {s0-s3}
    b.arm(0xECBD_0A04); // vpop {s0-s3}
    b.arm(0xEEE1_0A10); // vmsr fpscr, r0

    // DirectCall (to overridden ARM + to Thumb), IndirectCall, Interpret fallback, conditional SVC, return
    let j_call_ovr = b.arm(0);
    b.patch_arm(j_call_ovr, bl_cond(AL, j_call_ovr, arm_ovr));
    let j_call_thumb = b.arm(0);
    b.patch_arm(j_call_thumb, blx_thumb(j_call_thumb, thumb_fn));
    b.arm(blx_reg(AL, 9)); // IndirectCall
    b.arm(0xE7F0_00F0); // UDF -> Interpret stub
    b.arm(0x0F00_0021); // svceq #0x21
    b.arm(0xE1A0_F00E); // mov pc, lr

    // Literal pool after function return (folded when fold_text_literals = true)
    let lit_word = b.arm(0x1234_5678);
    let lit_f32 = b.arm(3.25_f32.to_bits());
    let lit_f64_lo = b.arm(0x0000_0000);
    let _lit_f64_hi = b.arm(0x4004_0000);
    b.patch_arm(j_ldr_lit, ldr_pc_rel(AL, 0, false, j_ldr_lit, lit_word));
    b.patch_arm(j_vldr_s, vldr_pc_rel(AL, false, 0, j_vldr_s, lit_f32));
    b.patch_arm(j_vldr_d, vldr_pc_rel(AL, true, 1, j_vldr_d, lit_f64_lo));

    let program = Program {
        text: Segment { base: SYNTH_BASE, bytes: b.bytes },
        seeds: vec![
            (arm_main, SeedSource::Entry),
            (arm_tail_ovr, SeedSource::Entry),
            (arm_ovr, SeedSource::Override),
            (thumb_fn | 1, SeedSource::Call),
            (thumb_ovr | 1, SeedSource::Override),
        ],
        slots: None,
        yield_pcs: Vec::new(),
    };

    let options = CompileOptions {
        target: HostArch::X86_64,
        fold_text_literals: true,
        emit_vfp_vectors: true,
        threads: None,
        ..CompileOptions::default()
    };
    let overrides = [arm_ovr, thumb_ovr | 1];
    let image = compile_program(0xCAFE_BABE, 0x1234_5678, &program, &overrides, options, |_, _| {});
    assert_eq!(image.flags, options.cache_flags());
    let stats = audit_aot_image(&image);
    println!("Synthetic x64 AOT audit passed: {stats:?}");
    assert!(stats.total_insns > 100);
    assert!(stats.total_branches > 10);
    assert!(stats.total_host_calls >= 10);
}

#[test]
fn audit_fastmem_and_turbo_x64_images() {
    use synth::*;

    const SYNTH_BASE: u32 = 0x0020_0000;
    let mut b = Builder::new(SYNTH_BASE);

    // Pure-return leaf with fused `cmp r0, #1; bxle lr` and unpinned RMW (`r5..r8`).
    let pure_leaf = b.addr();
    b.arm(dp_imm(AL, 10, true, 0, 0, 1, 0)); // cmp r0, #1
    b.arm(bx(13, 14)); // bxle lr
    b.arm(dp_imm(AL, OP_ADD, false, 5, 5, 3, 0)); // add r5, r5, #3 (mem RMW imm)
    b.arm(dp_imm(AL, 2, false, 6, 6, 1, 0)); // sub r6, r6, #1 (mem RMW imm)
    b.arm(dp_imm(AL, 0, false, 7, 7, 0xFF, 0)); // and r7, r7, #0xFF (mem RMW imm)
    b.arm(dp_imm(AL, 12, false, 8, 8, 0x10, 0)); // orr r8, r8, #0x10 (mem RMW imm)
    b.arm(dp_imm(AL, 1, false, 9, 9, 0x55, 0)); // eor r9, r9, #0x55 (mem RMW imm)
    b.arm(dp_imm(AL, 10, true, 5, 0, 42, 0)); // cmp r5, #42 (mem cmp imm)
    b.arm(dp_reg_imm(AL, OP_ADD, false, 5, 5, 2, LSL, 0)); // add r5, r5, r2 (mem RMW reg pinned r2=RBP)
    b.arm(dp_reg_imm(AL, 2, false, 6, 6, 3, LSL, 0)); // sub r6, r6, r3 (mem RMW reg pinned r3=R13)
    b.arm(0x01A0_F00E); // moveq pc, lr
    b.arm(bx(AL, 14));

    // Main exercising r2/r3 memory base/index, LDM/STM, contiguous VFP vector run, and 13+ live VFP slots.
    let main_fn = b.addr();
    b.arm(0xE92D_403C); // push {r2, r3, r4, r5, lr}
    b.arm(0xE582_3000); // str r3, [r2]
    b.arm(0xE592_3004); // ldr r3, [r2, #4]
    b.arm(0xE593_2000); // ldr r2, [r3]
    b.arm(0xE792_0003); // ldr r0, [r2, r3]
    b.arm(0xE1C2_00F0); // strd r0, [r2]
    b.arm(0xE1C3_00D0); // ldrd r0, [r3]
    b.arm(0xE892_000F); // ldmia r2, {r0-r3}
    b.arm(0xE883_000F); // stmia r3, {r0-r3}

    // Fill 13+ VFP slots then issue VMLA/VADD/VMUL/VSUB/VDIV to trigger memory-source SSE2 ops.
    for s in 0..15u32 {
        b.arm(vfp_dp(AL, false, 0b0011, false, s, s, s));
    }
    b.arm(vfp_dp(AL, false, 0b0000, false, 0, 15, 16)); // vmla.f32 s0, s15, s16
    b.arm(vfp_dp(AL, false, 0b0011, false, 1, 17, 18)); // vadd.f32 s1, s17, s18
    b.arm(vfp_dp(AL, false, 0b0010, false, 2, 2, 19)); // vmul.f32 s2, s2, s19
    b.arm(vfp_dp(AL, false, 0b0011, true, 3, 20, 3)); // vsub.f32 s3, s20, s3
    b.arm(vfp_dp(AL, false, 0b1000, false, 4, 21, 22)); // vdiv.f32 s4, s21, s22

    // Contiguous FPSCR.LEN vector run (>= 2 ops with rd >= 8, including unary ops).
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 9, 10)); // vadd.f32 s8, s9, s10
    b.arm(vfp_dp(AL, false, 0b0010, false, 11, 12, 13)); // vmul.f32 s11, s12, s13
    b.arm(vfp_dp(AL, false, 0b0000, false, 14, 15, 16)); // vmla.f32 s14, s15, s16
    b.arm(vfp_ext(AL, false, 0b0000, true, 16 >> 1, 16 & 1, 8 >> 1, 8 & 1)); // vabs.f32 s16, s8
    b.arm(vfp_ext(AL, false, 0b0001, false, 17 >> 1, 17 & 1, 11 >> 1, 11 & 1)); // vneg.f32 s17, s11
    b.arm(vfp_ext(AL, false, 0b0001, true, 18 >> 1, 18 & 1, 14 >> 1, 14 & 1)); // vsqrt.f32 s18, s14

    // Direct call to pure-return leaf (elides return-PC verification).
    let j_call = b.arm(0);
    b.patch_arm(j_call, bl_cond(AL, j_call, pure_leaf));
    b.arm(0xE8BD_803C); // pop {r2, r3, r4, r5, pc}

    // Tight mem-style loop (promotes r5 -> R10D, r6 -> R11D, forwards r6 in EAX if unpromoted).
    let mem_loop_fn = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 3, 0, 0)); // mov r3, #0 (preheader)
    let mem_hdr = b.addr();
    b.arm(0xE494_6004); // ldr r6, [r4], #4
    b.arm(dp_reg_imm(AL, OP_ADD, false, 3, 3, 6, LSL, 0)); // add r3, r3, r6
    b.arm(dp_imm(AL, 2, true, 5, 5, 1, 0)); // subs r5, r5, #1
    let j_mem_back = b.arm(0);
    b.patch_arm(j_mem_back, b_cond(NE, j_mem_back, mem_hdr));
    b.arm(bx(AL, 14));

    // Tight VFP matvec-style loop (<= 13 VFP regs: loop-persistent locked VfpCache).
    let vfp_loop_fn = b.addr();
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 0, 0)); // add r0, r0, #0 (preheader)
    let vfp_hdr = b.addr();
    b.arm(0xED90_1A00); // vldr s2, [r0, #0]
    b.arm(vfp_dp(AL, false, 0b0000, false, 0, 2, 1)); // vmla.f32 s0, s2, s1
    b.arm(dp_imm(AL, OP_ADD, false, 0, 0, 4, 0)); // add r0, r0, #4
    b.arm(dp_imm(AL, 2, true, 5, 5, 1, 0)); // subs r5, r5, #1
    let j_vfp_back = b.arm(0);
    b.patch_arm(j_vfp_back, b_cond(NE, j_vfp_back, vfp_hdr));
    b.arm(bx(AL, 14));

    // Recursive callee that kills flags on entry (`cmp r0, #1; bxle lr; ...; bl fib`).
    let fib_fn = b.addr();
    b.arm(dp_imm(AL, 10, true, 0, 0, 1, 0)); // cmp r0, #1
    b.arm(bx(13, 14)); // bxle lr
    b.arm(0xE92D_4010); // push {r4, lr}
    b.arm(dp_reg_imm(AL, OP_MOV, false, 0, 4, 0, LSL, 0)); // mov r4, r0
    b.arm(dp_imm(AL, 2, false, 0, 0, 1, 0)); // sub r0, r0, #1
    let j_fib1 = b.arm(0);
    b.patch_arm(j_fib1, bl_cond(AL, j_fib1, fib_fn));
    b.arm(0xE8BD_8010); // pop {r4, pc}

    let program = Program {
        text: Segment { base: SYNTH_BASE, bytes: b.bytes },
        seeds: vec![
            (main_fn, SeedSource::Entry),
            (pure_leaf, SeedSource::Call),
            (mem_loop_fn, SeedSource::Entry),
            (vfp_loop_fn, SeedSource::Entry),
            (fib_fn, SeedSource::Entry),
        ],
        slots: None,
        yield_pcs: Vec::new(),
    };

    for options in [
        CompileOptions::default(),
        CompileOptions::turbo_fastmem(None),
        CompileOptions {
            memory_mode: MemoryMode::Fastmem { mask: Some(0x00FF_FFFF) },
            emit_budget_checks: false,
            verify_return_pc: false,
            ..CompileOptions::default()
        },
    ] {
        let image = compile_program(0xDEAD_BEEF, 0xABCD_EF01, &program, &[], options, |_, _| {});
        assert_eq!(image.flags, options.cache_flags());
        let stats = audit_aot_image(&image);
        println!("Turbo/Fastmem x64 audit ({:?}) passed: {stats:?}", options.memory_mode);
        assert!(stats.total_insns > 50);
    }
}

#[test]
fn audit_ir_x64_default_and_turbo_and_fuzz() {
    use synth::*;

    const IR_BASE: u32 = 0x0030_0000;
    let mut b = Builder::new(IR_BASE);

    // Overridden ARM & Thumb leaves.
    let arm_ovr = b.addr();
    b.arm(dp_imm(AL, OP_ADD, true, 0, 0, 1, 0));
    b.arm(bx(AL, 14));

    let thumb_ovr = b.addr();
    b.thumb(0x3007); // adds r0, #7
    b.thumb(0x4770); // bx lr
    b.align4();

    let thumb_fn = b.addr();
    b.thumb(0xB510); // push {r4, lr}
    b.thumb(0x242A); // movs r4, #42
    b.thumb(0x1900); // adds r0, r0, r4
    b.thumb(0x40A0); // lsls r0, r4
    b.thumb(0x40E0); // lsrs r0, r4
    b.thumb(0x4120); // asrs r0, r4
    b.thumb(0x41E0); // rors r0, r4
    b.thumb(0x4360); // muls r0, r4
    b.thumb(0x4798); // blx r3
    let diff_bl = thumb_ovr.wrapping_sub(b.addr() + 4) as i32;
    b.thumb_pair([
        0xF000 | (((diff_bl >> 12) as u16) & 0x7FF),
        0xF800 | (((diff_bl >> 1) as u16) & 0x7FF),
    ]);
    let pc_al = (b.addr() + 4) & !3;
    let diff_blx = arm_ovr.wrapping_sub(pc_al) as i32;
    b.thumb_pair([
        0xF000 | (((diff_blx >> 12) as u16) & 0x7FF),
        0xE800 | (((diff_blx >> 1) as u16) & 0x7FE),
    ]);
    b.thumb(0xBD10); // pop {r4, pc}
    b.align4();

    // Main ARM function covering ALU, shifts, memory, page_group bursts, DSP/media,
    // VFP scalar/vector, literals, overrides, slow paths, Interpret, and SVC.
    let arm_main = b.addr();
    let j_ldr_lit = b.arm(0);
    let j_vldr_s = b.arm(0);
    b.arm(dp_reg_imm(AL, OP_ADD, true, 0, 4, 1, LSL, 3));
    b.arm(dp_reg_imm(EQ, OP_ADC, true, 4, 5, 2, ROR, 0));
    b.arm(dp_reg_reg(NE, OP_SBC, true, 5, 6, 1, LSL, 2));
    b.arm(dp_reg_reg(AL, OP_MOV, true, 0, 7, 1, ASR, 2));
    b.arm(clz(AL, 8, 7));
    b.arm(mrs_cpsr(AL, 9));
    b.arm(msr_cpsr_f_imm(AL, 0xF0));
    // Contiguous 8-word read + write page_group burst.
    for i in 0..8u32 {
        b.arm(0xE590_0000 | ((4 + (i & 3)) << 12) | (i * 4));
    }
    for i in 0..8u32 {
        b.arm(0xE581_0000 | ((4 + (i & 3)) << 12) | (i * 4));
    }
    b.arm(0xE1C0_20F0); // strd r2, [r0]
    b.arm(0xE1C0_40D0); // ldrd r4, [r0]
    b.arm(0xE92D_4030); // push {r4, r5, lr}
    b.arm(0xE8BD_4030); // pop {r4, r5, lr}
    b.arm(0xE100_4051); // qadd r4, r1, r0
    b.arm(0xE650_4F12); // uadd16 r4, r0, r2 (MediaParallel)
    b.arm(0xE680_5FB2); // sel r5, r0, r2
    b.arm(0xE6BF_9F30); // rev r9, r0
    b.arm(0xE6FF_AF30); // rbit r10, r0
    b.arm(0xE6ED_C110); // usat r12, #13, r0, lsl #2
    b.arm(vfp_dp(AL, false, 0b0011, false, 2, 0, 1));
    b.arm(vfp_dp(AL, false, 0b0011, false, 8, 9, 10));
    b.arm(vfp_dp(AL, false, 0b0000, false, 12, 13, 14));
    b.arm(vfp_ext(AL, false, 0b0001, true, 16 >> 1, 16 & 1, 17 >> 1, 17 & 1));
    b.arm(0xEEB4_3AC2); // vcmpe.f32 s6, s5
    b.arm(0xEEF1_FA10); // vmrs apsr_nzcv, fpscr
    b.arm(0xEEFD_7AC2); // vcvt.s32.f32 s15, s5
    let j_call_ovr = b.arm(0);
    b.patch_arm(j_call_ovr, bl_cond(AL, j_call_ovr, arm_ovr));
    let j_call_thumb = b.arm(0);
    b.patch_arm(j_call_thumb, blx_thumb(j_call_thumb, thumb_fn));
    b.arm(blx_reg(AL, 9));
    b.arm(0xE7F0_00F0); // udf
    b.arm(0x0F00_0021); // svceq #0x21
    b.arm(0xE1A0_F00E); // mov pc, lr

    let lit_word = b.arm(0x1234_5678);
    let lit_f32 = b.arm(3.25_f32.to_bits());
    b.patch_arm(j_ldr_lit, ldr_pc_rel(AL, 0, false, j_ldr_lit, lit_word));
    b.patch_arm(j_vldr_s, vldr_pc_rel(AL, false, 0, j_vldr_s, lit_f32));

    // Upper-register tight loop (`r5..r11`).
    let upper_loop = b.addr();
    b.arm(dp_imm(AL, OP_MOV, false, 0, 5, 16, 0));
    let loop_hdr = b.addr();
    b.arm(0xE496_7004); // ldr r7, [r6], #4
    b.arm(dp_reg_imm(AL, OP_ADD, false, 8, 8, 7, LSL, 1));
    b.arm(dp_reg_imm(AL, 1, false, 9, 9, 8, ROR, 3)); // eor r9, r9, r8, ror #3
    b.arm(dp_reg_imm(AL, OP_ADD, false, 10, 10, 9, LSR, 5));
    b.arm(dp_reg_imm(AL, OP_ADD, false, 11, 11, 10, LSL, 0));
    b.arm(dp_imm(AL, 2, true, 5, 5, 1, 0)); // subs r5, r5, #1
    let j_back = b.arm(0);
    b.patch_arm(j_back, b_cond(NE, j_back, loop_hdr));
    b.arm(bx(AL, 14));

    let program = Program {
        text: Segment { base: IR_BASE, bytes: b.bytes },
        seeds: vec![
            (arm_main, SeedSource::Entry),
            (upper_loop, SeedSource::Entry),
            (arm_ovr, SeedSource::Override),
            (thumb_fn | 1, SeedSource::Call),
            (thumb_ovr | 1, SeedSource::Override),
        ],
        slots: None,
        yield_pcs: Vec::new(),
    };
    let overrides = [arm_ovr, thumb_ovr | 1];

    for (label, opts) in [
        ("ir_default", CompileOptions::default()),
        (
            "ir_fastmem_unmasked",
            CompileOptions {
                memory_mode: MemoryMode::Fastmem { mask: None },
                ..CompileOptions::default()
            },
        ),
        (
            "ir_fastmem_masked",
            CompileOptions {
                memory_mode: MemoryMode::Fastmem { mask: Some(0x00FF_FFFF) },
                ..CompileOptions::default()
            },
        ),
        ("ir_turbo", CompileOptions::turbo_fastmem(None)),
    ] {
        let image = compile_program(0xBEEF_2002, 0x1357_9BDF, &program, &overrides, opts, |_, _| {});
        assert_eq!(image.flags, opts.cache_flags(), "{label} flags");
        let stats = audit_aot_image(&image);
        println!("IR x64 audit ({label}) passed: {stats:?}");
        assert!(stats.total_insns > 100);
    }

    // Seeded random ARM32 + Thumb-1 + VFPv2 programs through IR pipeline.
    let mut state = 0x2026_1225_ABCD_EF01u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for idx in 0..40usize {
        let mut fb = Builder::new(IR_BASE + (idx as u32) * 0x1000);
        let base_addr = fb.addr();
        let count = 24 + ((next_u64() as usize) % 24);
        for _ in 0..count {
            let cur = fb.addr();
            let cond = match (next_u64() as usize) % 6 {
                0 => 0,
                1 => 1,
                2 => 10,
                _ => 14,
            };
            let rd = (next_u64() as u32) & 15;
            let rn = (next_u64() as u32) & 15;
            let rm = (next_u64() as u32) & 15;
            let w = match (next_u64() as usize) % 10 {
                0..=2 => (cond << 28) | (1 << 25) | (((next_u64() as u32) & 15) << 21) | (((next_u64() as u32) & 1) << 20) | (rn << 16) | (rd << 12) | ((next_u64() as u32) & 0xFFF),
                3 => (cond << 28) | (((next_u64() as u32) & 15) << 21) | (rn << 16) | (rd << 12) | (((next_u64() as u32) & 31) << 7) | (((next_u64() as u32) & 3) << 5) | rm,
                4 => (cond << 28) | 0x0590_0000 | (rn << 16) | (rd << 12) | ((next_u64() as u32) & 0x3C),
                5 => (cond << 28) | 0x0580_0000 | (rn << 16) | (rd << 12) | ((next_u64() as u32) & 0x3C),
                6 => {
                    let target = base_addr.wrapping_add(((next_u64() as u32) % ((count as u32) * 4)) & !3);
                    b_cond(cond, cur, target)
                }
                7 => vfp_dp(cond, false, 0b0011, (next_u64() & 1) != 0, rd, rn, rm),
                8 => (cond << 28) | 0x012F_FF10 | rm,
                _ => next_u64() as u32,
            };
            fb.arm(w);
        }
        fb.arm(bx(AL, 14));
        let prog = Program {
            text: Segment { base: base_addr, bytes: fb.bytes },
            seeds: vec![(base_addr, SeedSource::Entry)],
            slots: None,
        yield_pcs: Vec::new(),
        };
        let opts = if idx & 1 == 0 {
            CompileOptions::default()
        } else {
            CompileOptions::turbo_fastmem(None)
        };
        let img = compile_program(idx as u64, 0xFACE_0000 + idx as u64, &prog, &[], opts, |_, _| {});
        let _ = audit_aot_image(&img);
    }
}

#[test]
fn audit_ppc32_x64_disassembly_and_abi() {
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

    // Overridden leaf (`ppc_ovr`)
    let ovr_addr = emit(d_form(14, 3, 3, 7)); // addi r3, r3, 7
    emit(0x4E80_0020); // blr

    // Main PPC32 function covering ALU, shifts/rotates, branches, BE mem, atomic, dcbz, FP, PS, psq, sc, twi.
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

    for (label, opts) in [
        ("ppc32_default", CompileOptions { target: HostArch::X86_64, threads: Some(1), ..CompileOptions::default() }),
        ("ppc32_soft_fma", CompileOptions { target: HostArch::X86_64, threads: Some(1), use_x64_fma3: false, ..CompileOptions::default() }),
        ("ppc32_fastmem", CompileOptions { target: HostArch::X86_64, threads: Some(1), memory_mode: MemoryMode::Fastmem { mask: None }, ..CompileOptions::default() }),
        ("ppc32_fastmem_masked", CompileOptions { target: HostArch::X86_64, threads: Some(1), memory_mode: MemoryMode::Fastmem { mask: Some(0x3_FFFF) }, ..CompileOptions::default() }),
        ("ppc32_turbo", CompileOptions { target: HostArch::X86_64, threads: Some(1), ..CompileOptions::turbo_fastmem(None) }),
        ("ppc32_fault_fastmem", CompileOptions { target: HostArch::X86_64, threads: Some(1), ..CompileOptions::fault_fastmem() }),
    ] {
        let image = compile_ppc32_program(0xCAFE_3200, seg.hash(), &prog, &overrides, opts, |_, _| {});
        let expected_flags =
            opts.cache_flags() | if opts.use_x64_fma3 { CACHE_FLAG_X64_FMA3 } else { 0 };
        assert_eq!(image.flags, expected_flags, "{label} flags");
        let stats = audit_ppc32_x64_image(&image);
        if opts.memory_mode == MemoryMode::FaultFastmem {
            assert!(!image.fault_entries.is_empty(), "{label} must emit fault_entries");
            let code = image.code_bytes();
            let max_entry_off = image.entries.iter().map(|&(_, o)| o).max().unwrap_or(0);
            let mut dec = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
            for &(fault_off, cold_off) in &image.fault_entries {
                dec.set_ip(fault_off as u64);
                dec.set_position(fault_off as usize).unwrap();
                let insn = dec.decode();
                let len = insn.len();
                assert!(
                    (5..=8).contains(&len),
                    "{label} fault insn at 0x{fault_off:X} has length {len} outside 5..=8"
                );
                assert!(
                    (fault_off as usize & 7) + len <= 8,
                    "{label} fault insn at 0x{fault_off:X} (len {len}) crosses 8-byte qword boundary"
                );
                let c = cold_off as usize;
                assert!(
                    cold_off > max_entry_off,
                    "{label} cold stub at 0x{cold_off:X} must follow all hot entries (max=0x{max_entry_off:X})"
                );
                assert!(c + 20 <= code.len(), "{label} cold stub truncated at 0x{cold_off:X}");
                assert_eq!(code[c], 0xE8, "{label} cold stub +0 must be call FaultBackpatch");
                assert_eq!(code[c + 5], 0x68, "{label} cold stub +5 must be push imm32");
                assert_eq!(code[c + 10], 0xE8, "{label} cold stub +10 must be call FaultSlowMem");
                assert_eq!(code[c + 15], 0xE9, "{label} cold stub +15 must be jmp resume");
            }
        }
        println!("PPC32 x64 audit ({label}) passed: {stats:?}");
        assert!(stats.total_insns > 100);
        assert!(stats.total_host_calls >= 5);
    }
}

#[test]
fn audit_arm32_non_loop_fault_fastmem_alignment() {
    const BASE: u32 = 0x0010_0000;
    let mut words: Vec<u32> = Vec::new();
    let mut emit = |w: u32| -> u32 {
        let addr = BASE + (words.len() as u32) * 4;
        words.push(w);
        addr
    };

    // Function 1 (non-loop, odd emitted length): integer load + store + return.
    let f1 = emit(0xE590_1000); // ldr r1, [r0, #0]
    emit(0xE580_1004); // str r1, [r0, #4]
    emit(0xE12F_FF1E); // bx lr

    // Function 2 (non-loop): byte/half loads + FP load/store + return.
    let f2 = emit(0xE5D0_2000); // ldrb r2, [r0, #0]
    emit(0xE1D0_30B2); // ldrh r3, [r0, #2]
    emit(0xED90_0A01); // vldr s0, [r0, #4]
    emit(0xED80_0A02); // vstr s0, [r0, #8]
    emit(0xE082_2003); // add r2, r2, r3
    emit(0xE12F_FF1E); // bx lr

    // Function 3 (non-loop): double FP load/store + word store + return.
    let f3 = emit(0xED90_1B00); // vldr d1, [r0, #0]
    emit(0xED80_1B02); // vstr d1, [r0, #8]
    emit(0xE5C0_1010); // strb r1, [r0, #16]
    emit(0xE1C0_21B2); // strh r2, [r0, #18]
    emit(0xE12F_FF1E); // bx lr

    let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let seg = Segment::new(BASE, bytes);
    let prog = Program::new(
        seg.clone(),
        vec![
            (f1, SeedSource::Entry),
            (f2, SeedSource::Entry),
            (f3, SeedSource::Entry),
        ],
    );
    let opts = CompileOptions {
        target: HostArch::X86_64,
        threads: Some(1),
        ..CompileOptions::fault_fastmem()
    };
    let image = compile_program(0xCAFE_F402, seg.hash(), &prog, &[], opts, |_, _| {});
    assert!(
        image.fault_entries.len() >= 10,
        "expected >= 10 ARM32 FaultFastmem entries across 3 non-loop functions, got {}",
        image.fault_entries.len()
    );
    let code = image.code_bytes();
    let max_entry_off = image.entries.iter().map(|&(_, o)| o).max().unwrap_or(0);
    let mut dec = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
    for &(fault_off, cold_off) in &image.fault_entries {
        dec.set_ip(fault_off as u64);
        dec.set_position(fault_off as usize).unwrap();
        let insn = dec.decode();
        let len = insn.len();
        assert!(
            (5..=8).contains(&len),
            "ARM32 fault insn at 0x{fault_off:X} has length {len} outside 5..=8"
        );
        assert!(
            (fault_off as usize & 7) + len <= 8,
            "ARM32 fault insn at 0x{fault_off:X} (len {len}) crosses 8-byte qword boundary"
        );
        let c = cold_off as usize;
        assert!(
            cold_off > max_entry_off,
            "ARM32 cold stub at 0x{cold_off:X} must follow all hot entries (max=0x{max_entry_off:X})"
        );
        assert!(c + 20 <= code.len(), "ARM32 cold stub truncated at 0x{cold_off:X}");
        assert_eq!(code[c], 0xE8, "ARM32 cold stub +0 must be call FaultBackpatch");
        assert_eq!(code[c + 5], 0x68, "ARM32 cold stub +5 must be push imm32");
        assert_eq!(code[c + 10], 0xE8, "ARM32 cold stub +10 must be call FaultSlowMem");
        assert_eq!(code[c + 15], 0xE9, "ARM32 cold stub +15 must be jmp resume");
    }
}
