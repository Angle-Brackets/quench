//! Control-flow discovery, switch-table heuristics, and code-hash piece
//! segmentation for PowerPC 32-bit (GameCube Gekko / Wii Broadway) binaries.

use std::collections::{BTreeSet, VecDeque};

use crate::arch::arm32::discover::build_origins;
use crate::binary::{OriginData, Program, Segment};

const MAX_SWITCH_ENTRIES: usize = 256;
const SWITCH_WINDOW: usize = 16;
const MAX_GAP_READ_BYTES: usize = 4096;

#[derive(Debug, Clone)]
pub struct Function {
    pub entry: u32,
    pub instructions: Vec<(u32, u32)>, // sorted by pc ascending
    pub labels: BTreeSet<u32>,
    pub jump_tables: Vec<(u32, u32)>,
}

#[derive(Debug, Clone)]
pub struct ExploredFunction {
    pub func: Function,
    pub segment: Segment,
    pub hit_unmapped: bool,
}

#[derive(Clone)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(64)],
        }
    }

    #[inline]
    fn contains(&self, idx: usize) -> bool {
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    fn insert(&mut self, idx: usize) -> bool {
        let word = &mut self.words[idx >> 6];
        let bit = 1u64 << (idx & 63);
        if (*word & bit) != 0 {
            false
        } else {
            *word |= bit;
            true
        }
    }

    #[inline]
    fn clear(&mut self, idx: usize) {
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }
}

/// Reads a big-endian 32-bit instruction word from `text` at `addr`.
#[inline]
pub fn read_be32(text: &Segment, addr: u32) -> Option<u32> {
    text.read32_be(addr)
}

#[inline]
fn read_be32_fn(read_byte: &mut dyn FnMut(u32) -> Option<u8>, addr: u32) -> Option<u32> {
    let b0 = read_byte(addr)?;
    let b1 = read_byte(addr.checked_add(1)?)?;
    let b2 = read_byte(addr.checked_add(2)?)?;
    let b3 = read_byte(addr.checked_add(3)?)?;
    Some(u32::from_be_bytes([b0, b1, b2, b3]))
}

#[inline]
fn sign_extend_26(value: u32) -> i32 {
    ((value << 6) as i32) >> 6
}

#[inline]
fn sign_extend_16(value: u32) -> i32 {
    (value as u16 as i16) as i32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Flow {
    /// `b`/`bl`/`ba`/`bla` (op 18) or `bc`/`bcl`/`bca`/`bcla` (op 16).
    Branch {
        target: u32,
        link: bool,
        unconditional: bool,
    },
    /// `bclr`/`bclrl` (op 19, xo 16).
    BranchLr { link: bool, unconditional: bool },
    /// `bcctr`/`bcctrl` (op 19, xo 528).
    BranchCtr { link: bool, unconditional: bool },
    /// `rfi` (op 19, xo 50).
    Rfi,
    /// `sc` (op 17).
    Syscall,
    /// Primary opcode 0 (invalid / zero padding).
    Invalid,
    /// Non-control-flow instruction.
    Other,
}

#[inline]
fn decode_flow(insn: u32, pc: u32) -> Flow {
    match insn >> 26 {
        0 => Flow::Invalid,
        18 => {
            let li = sign_extend_26(insn & 0x03FF_FFFC) as u32;
            let aa = (insn & 2) != 0;
            let link = (insn & 1) != 0;
            let target = if aa { li } else { pc.wrapping_add(li) };
            Flow::Branch {
                target,
                link,
                unconditional: true,
            }
        }
        16 => {
            let bo = (insn >> 21) & 0x1F;
            let bd = sign_extend_16(insn & 0xFFFC) as u32;
            let aa = (insn & 2) != 0;
            let link = (insn & 1) != 0;
            let unconditional = (bo & 0x14) == 0x14;
            let target = if aa { bd } else { pc.wrapping_add(bd) };
            Flow::Branch {
                target,
                link,
                unconditional,
            }
        }
        17 => Flow::Syscall,
        19 => {
            let xo = (insn >> 1) & 0x3FF;
            let bo = (insn >> 21) & 0x1F;
            let link = (insn & 1) != 0;
            let unconditional = (bo & 0x14) == 0x14;
            match xo {
                16 => Flow::BranchLr {
                    link,
                    unconditional,
                },
                528 => Flow::BranchCtr {
                    link,
                    unconditional,
                },
                50 => Flow::Rfi,
                _ => Flow::Other,
            }
        }
        _ => Flow::Other,
    }
}

#[inline]
fn is_mtctr(insn: u32) -> Option<u32> {
    if (insn >> 26) == 31 && ((insn >> 1) & 0x3FF) == 467 && ((insn >> 11) & 0x3FF) == 0x120 {
        Some((insn >> 21) & 31)
    } else {
        None
    }
}

#[inline]
fn is_lwzx(insn: u32) -> Option<(u32, u32, u32)> {
    if (insn >> 26) == 31 && ((insn >> 1) & 0x3FF) == 23 {
        Some(((insn >> 21) & 31, (insn >> 16) & 31, (insn >> 11) & 31))
    } else {
        None
    }
}

#[inline]
fn is_lis(insn: u32) -> Option<(u32, u32)> {
    if (insn >> 26) == 15 && ((insn >> 16) & 31) == 0 {
        Some(((insn >> 21) & 31, insn & 0xFFFF))
    } else {
        None
    }
}

#[inline]
fn is_addi(insn: u32) -> Option<(u32, u32, i32)> {
    if (insn >> 26) == 14 {
        let ra = (insn >> 16) & 31;
        if ra != 0 {
            return Some(((insn >> 21) & 31, ra, (insn as i16) as i32));
        }
    }
    None
}

#[inline]
fn is_ori(insn: u32) -> Option<(u32, u32, u32)> {
    if (insn >> 26) == 24 {
        Some(((insn >> 16) & 31, (insn >> 21) & 31, insn & 0xFFFF))
    } else {
        None
    }
}

#[inline]
fn is_cmplwi(insn: u32) -> Option<(u32, u32)> {
    if (insn >> 26) == 10 && ((insn >> 21) & 1) == 0 {
        Some(((insn >> 16) & 31, insn & 0xFFFF))
    } else {
        None
    }
}

#[inline]
fn is_rlwinm_sh2(insn: u32) -> Option<(u32, u32)> {
    if (insn >> 26) == 21
        && ((insn >> 11) & 31) == 2
        && ((insn >> 6) & 31) == 0
        && ((insn >> 1) & 31) == 29
    {
        Some(((insn >> 16) & 31, (insn >> 21) & 31))
    } else {
        None
    }
}

#[inline]
fn is_hard_flow_barrier(insn: u32, pc: u32) -> bool {
    matches!(
        decode_flow(insn, pc),
        Flow::Invalid
            | Flow::Rfi
            | Flow::Branch {
                link: false,
                unconditional: true,
                ..
            }
            | Flow::BranchLr {
                link: false,
                unconditional: true,
            }
            | Flow::BranchCtr {
                link: false,
                unconditional: true,
            }
    )
}

#[inline]
fn is_prologue_stwu(insn: u32) -> bool {
    // stwu r1, -N(r1) with negative, 4-byte-aligned displacement.
    (insn & 0xFFFF_0000) == 0x9421_0000 && (insn & 0x8000) != 0 && (insn & 3) == 0
}

#[inline]
fn is_function_boundary(prev: u32) -> bool {
    prev == 0x0000_0000
        || prev == 0x4E80_0020 // blr
        || prev == 0x4E80_0420 // bctr
        || prev == 0x4C00_0064 // rfi
        || prev == 0x6000_0000 // nop (alignment padding)
        || ((prev >> 26) == 18 && (prev & 1) == 0) // unconditional b/ba
}

#[inline]
fn in_code_ranges(addr: u32, size: u32, code_ranges: &[(u32, u32)]) -> bool {
    if code_ranges.is_empty() {
        return true;
    }
    let end = addr as u64 + size as u64;
    code_ranges
        .iter()
        .any(|&(s, e)| s < e && addr >= s && end <= e as u64)
}

#[inline]
fn within_bounds(addr: u32, size: u32, min_addr: u32, max_end: u64, max_span: u32) -> bool {
    let end = addr as u64 + size as u64;
    if end > (u32::MAX as u64) + 1 {
        return false;
    }
    let new_min = min_addr.min(addr) as u64;
    let new_max = max_end.max(end);
    new_max - new_min <= max_span as u64
}

/// Conservatively returns `true` if `insn` may overwrite GPR `reg`.
#[inline]
fn insn_clobbers_gpr(insn: u32, reg: u32) -> bool {
    let op = insn >> 26;
    let rd = (insn >> 21) & 31;
    let ra = (insn >> 16) & 31;
    match op {
        3 | 10 | 11 | 16 | 17 | 18 | 19 | 36 | 38 | 44 | 47 | 48 | 50 | 52 | 54 | 56 | 59 | 60
        | 63 => false,
        4 => {
            let xo6 = (insn >> 1) & 0x3F;
            (insn & 1) == 0 && matches!(xo6, 38 | 39) && ra != 0 && ra == reg
        }
        7 | 8 | 12 | 13 | 14 | 15 | 32 | 34 | 40 | 42 => rd == reg,
        20 | 21 | 23 | 24..=29 => ra == reg,
        33 | 35 | 41 | 43 => rd == reg || (ra != 0 && ra == reg),
        37 | 39 | 45 | 49 | 51 | 53 | 55 | 57 | 61 => ra != 0 && ra == reg,
        46 => reg >= rd && (ra == 0 || reg != ra),
        31 => {
            let xo10 = (insn >> 1) & 0x3FF;
            let xo9 = (insn >> 1) & 0x1FF;
            match xo10 {
                0 | 32 | 4 | 144 | 146 | 150 | 151 | 215 | 407 | 662 | 918 | 535 | 599 | 663
                | 727 | 983 | 1014 | 54 | 86 | 246 | 278 | 470 | 598 | 854 | 982 | 467 => false,
                183 | 247 | 439 | 567 | 631 | 695 | 759 => ra != 0 && ra == reg,
                55 | 119 | 311 | 375 => rd == reg || (ra != 0 && ra == reg),
                28 | 444 | 316 | 476 | 124 | 284 | 60 | 412 | 954 | 922 | 26 | 24 | 536 | 792
                | 824 => ra == reg,
                19 | 83 | 339 | 371 | 75 | 11 | 23 | 87 | 279 | 343 | 534 | 790 | 20 => rd == reg,
                _ if matches!(
                    xo9,
                    266 | 10 | 138 | 202 | 234 | 40 | 8 | 136 | 200 | 232 | 104 | 235 | 491 | 459
                ) =>
                {
                    rd == reg
                }
                _ => true,
            }
        }
        _ => true,
    }
}

/// Scans up to `SWITCH_WINDOW` instructions backward from a `bctr` at `bctr_pc`
/// for `lis rT, hi; addi/ori rT, rT, lo` + `lwzx` + `mtctr` + `bctr` and reads
/// validated 4-byte-aligned branch targets.
fn find_switch_table(
    bctr_pc: u32,
    read_word: &mut dyn FnMut(u32) -> Option<u32>,
    is_already_code: &dyn Fn(u32) -> bool,
    is_valid_target: &mut dyn FnMut(u32) -> bool,
) -> Option<(u32, Vec<u32>)> {
    let mut window = [0u32; SWITCH_WINDOW];
    let mut count = 0usize;
    let mut cur = bctr_pc;
    while count < SWITCH_WINDOW {
        let Some(prev_pc) = cur.checked_sub(4) else {
            break;
        };
        let Some(insn) = read_word(prev_pc) else {
            break;
        };
        if is_hard_flow_barrier(insn, prev_pc) {
            break;
        }
        window[count] = insn;
        count += 1;
        cur = prev_pc;
    }
    let recent = &window[..count];

    let (mtctr_pos, ctr_reg) = recent
        .iter()
        .enumerate()
        .find_map(|(i, &insn)| is_mtctr(insn).map(|rs| (i, rs)))?;

    let (lwzx_pos, ra, rb) = recent[mtctr_pos + 1..]
        .iter()
        .enumerate()
        .find_map(|(rel, &insn)| {
            let (rd, ra, rb) = is_lwzx(insn)?;
            (rd == ctr_reg).then_some((mtctr_pos + 1 + rel, ra, rb))
        })?;

    let mut candidates = [(0u32, 0u32); 2];
    let mut num_cand = 0usize;
    if ra != 0 {
        candidates[num_cand] = (ra, rb);
        num_cand += 1;
    }
    if rb != ra {
        candidates[num_cand] = (rb, ra);
        num_cand += 1;
    }

    let mut table_info: Option<(u32, u32)> = None;
    'cand: for &(base_reg, idx_reg) in &candidates[..num_cand] {
        for (rel, &insn) in recent[lwzx_pos + 1..].iter().enumerate() {
            let lo_pos = lwzx_pos + 1 + rel;
            let (src_reg, lo_val, is_add) = if let Some((dst, src, simm)) = is_addi(insn) {
                if dst != base_reg {
                    if insn_clobbers_gpr(insn, base_reg) {
                        break;
                    }
                    continue;
                }
                (src, simm as u32, true)
            } else if let Some((dst, src, uimm)) = is_ori(insn) {
                if dst != base_reg {
                    if insn_clobbers_gpr(insn, base_reg) {
                        break;
                    }
                    continue;
                }
                (src, uimm, false)
            } else {
                if insn_clobbers_gpr(insn, base_reg) {
                    break;
                }
                continue;
            };

            for &hi_insn in &recent[lo_pos + 1..] {
                if let Some((dst, hi)) = is_lis(hi_insn) {
                    if dst == src_reg {
                        let base = hi << 16;
                        let addr = if is_add {
                            base.wrapping_add(lo_val)
                        } else {
                            base | lo_val
                        };
                        table_info = Some((addr, idx_reg));
                        break 'cand;
                    }
                }
                if insn_clobbers_gpr(hi_insn, src_reg)
                    || (base_reg != src_reg && insn_clobbers_gpr(hi_insn, base_reg))
                {
                    break;
                }
            }
            break;
        }
    }

    let (table_addr, idx_reg) = table_info?;
    if (table_addr & 3) != 0 {
        return None;
    }

    let mut tracked_idx = idx_reg;
    let mut bound: Option<usize> = None;
    for &insn in &recent[lwzx_pos + 1..] {
        if let Some((dst, src)) = is_rlwinm_sh2(insn) {
            if dst == tracked_idx {
                tracked_idx = src;
            }
        } else if let Some((r, limit)) = is_cmplwi(insn) {
            if r == tracked_idx {
                bound = Some((limit as usize).saturating_add(1));
                break;
            }
        } else if insn_clobbers_gpr(insn, tracked_idx) {
            break;
        }
    }

    let max_entries = bound.unwrap_or(MAX_SWITCH_ENTRIES).min(MAX_SWITCH_ENTRIES);
    let mut targets = Vec::new();
    for i in 0..max_entries {
        let Some(off) = (i as u32).checked_mul(4) else {
            break;
        };
        let Some(slot) = table_addr.checked_add(off) else {
            break;
        };
        if is_already_code(slot) {
            break;
        }
        let Some(target) = read_word(slot) else {
            break;
        };
        if target == 0 || (target & 3) != 0 || !is_valid_target(target) {
            break;
        }
        let Some(target_insn) = read_word(target) else {
            break;
        };
        if (target_insn >> 26) == 0 {
            break;
        }
        targets.push(target);
    }

    if targets.len() >= 2 || (bound.is_some() && !targets.is_empty()) {
        Some((table_addr, targets))
    } else {
        None
    }
}

struct Analyzer<'a> {
    text: &'a Segment,
    aligned_base: u32,
    start_off: usize,
    num_words: usize,
    entry_bits: BitSet,
    seed_bits: BitSet,
    code_bits: BitSet,
    literal_bits: BitSet,
    seen_bits: BitSet,
    seen_touched: Vec<usize>,
    queue: VecDeque<u32>,
    worklist: Vec<u32>,
    labels_raw: Vec<u32>,
}

impl<'a> Analyzer<'a> {
    fn new(text: &'a Segment) -> Option<Self> {
        if text.bytes.len() < 4 {
            return None;
        }
        let aligned_base = text.base.checked_next_multiple_of(4)?;
        let start_off = aligned_base.checked_sub(text.base)? as usize;
        if start_off >= text.bytes.len() || text.bytes.len() - start_off < 4 {
            return None;
        }
        let byte_words = (text.bytes.len() - start_off) / 4;
        let max_addr_words = ((u32::MAX - aligned_base) / 4) as usize + 1;
        let num_words = byte_words.min(max_addr_words);
        if num_words == 0 {
            return None;
        }
        Some(Self {
            text,
            aligned_base,
            start_off,
            num_words,
            entry_bits: BitSet::new(num_words),
            seed_bits: BitSet::new(num_words),
            code_bits: BitSet::new(num_words),
            literal_bits: BitSet::new(num_words),
            seen_bits: BitSet::new(num_words),
            seen_touched: Vec::new(),
            queue: VecDeque::new(),
            worklist: Vec::new(),
            labels_raw: Vec::new(),
        })
    }

    #[inline]
    fn word_index(&self, addr: u32) -> Option<usize> {
        if (addr & 3) != 0 {
            return None;
        }
        let idx = (addr.checked_sub(self.aligned_base)? / 4) as usize;
        (idx < self.num_words).then_some(idx)
    }

    #[inline]
    fn addr_of(&self, idx: usize) -> u32 {
        self.aligned_base + (idx as u32) * 4
    }

    #[inline]
    fn word_at(&self, idx: usize) -> u32 {
        let off = self.start_off + idx * 4;
        let b = &self.text.bytes[off..off + 4];
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    }

    #[inline]
    fn enqueue_seed(&mut self, addr: u32) -> bool {
        let Some(idx) = self.word_index(addr) else {
            return false;
        };
        if (self.word_at(idx) >> 26) == 0 {
            return false;
        }
        if self.entry_bits.contains(idx) || !self.seed_bits.insert(idx) {
            return false;
        }
        self.queue.push_back(addr);
        true
    }

    fn run_queue(&mut self, out: &mut Vec<Function>) {
        while let Some(entry) = self.queue.pop_front() {
            let Some(entry_idx) = self.word_index(entry) else {
                continue;
            };
            if !self.entry_bits.insert(entry_idx) {
                continue;
            }
            if let Some(func) = self.explore(entry) {
                out.push(func);
            }
        }
    }

    fn scan_prologues(&mut self) -> bool {
        let mut found = false;
        for idx in 0..self.num_words {
            if self.entry_bits.contains(idx)
                || self.seed_bits.contains(idx)
                || self.code_bits.contains(idx)
                || self.literal_bits.contains(idx)
            {
                continue;
            }
            let insn = self.word_at(idx);
            if !is_prologue_stwu(insn) {
                continue;
            }
            let boundary = idx == 0 || is_function_boundary(self.word_at(idx - 1));
            if boundary && self.enqueue_seed(self.addr_of(idx)) {
                found = true;
            }
        }
        found
    }

    fn explore(&mut self, entry: u32) -> Option<Function> {
        self.worklist.clear();
        self.labels_raw.clear();
        self.worklist.push(entry);

        let mut instructions: Vec<(u32, u32)> = Vec::new();
        let mut jump_tables: Vec<(u32, u32)> = Vec::new();
        let mut sorted = true;
        let mut prev_pc = 0u32;

        while let Some(start) = self.worklist.pop() {
            self.labels_raw.push(start);
            let mut pc = start;
            while let Some(idx) = self.word_index(pc) {
                if self.literal_bits.contains(idx) || !self.seen_bits.insert(idx) {
                    break;
                }
                self.seen_touched.push(idx);
                let insn = self.word_at(idx);
                let flow = decode_flow(insn, pc);
                if flow == Flow::Invalid {
                    break;
                }
                self.code_bits.insert(idx);
                if !instructions.is_empty() && pc < prev_pc {
                    sorted = false;
                }
                prev_pc = pc;
                instructions.push((pc, insn));

                match flow {
                    Flow::Branch {
                        target,
                        link,
                        unconditional,
                    } => {
                        if link {
                            // Skip PIC idiom `bcl 20, 31, $+4` (and `bl $+4`) so fallthrough isn't seeded as a separate function.
                            if target != pc.wrapping_add(4) {
                                self.enqueue_seed(target);
                            }
                            if let Some(next) = pc.checked_add(4) {
                                self.labels_raw.push(next);
                            }
                        } else if let Some(t_idx) = self.word_index(target) {
                            let is_other_entry = unconditional
                                && target != entry
                                && (self.entry_bits.contains(t_idx)
                                    || self.seed_bits.contains(t_idx));
                            if !is_other_entry {
                                self.labels_raw.push(target);
                                self.worklist.push(target);
                            }
                        }
                        if unconditional && !link {
                            break;
                        }
                    }
                    Flow::BranchLr {
                        link,
                        unconditional,
                    } => {
                        if link {
                            if let Some(next) = pc.checked_add(4) {
                                self.labels_raw.push(next);
                            }
                        } else if unconditional {
                            break;
                        }
                    }
                    Flow::BranchCtr {
                        link,
                        unconditional,
                    } => {
                        if link {
                            if let Some(next) = pc.checked_add(4) {
                                self.labels_raw.push(next);
                            }
                        } else if unconditional {
                            let text_ref = self.text;
                            let aligned_base = self.aligned_base;
                            let start_off = self.start_off;
                            let num_words = self.num_words;
                            let word_idx_of = |addr: u32| -> Option<usize> {
                                if (addr & 3) != 0 {
                                    return None;
                                }
                                let i = (addr.checked_sub(aligned_base)? / 4) as usize;
                                (i < num_words).then_some(i)
                            };
                            let mut read_word = |addr: u32| -> Option<u32> {
                                let i = word_idx_of(addr)?;
                                let off = start_off + i * 4;
                                let b = &text_ref.bytes[off..off + 4];
                                Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
                            };
                            let is_code = |addr: u32| -> bool {
                                word_idx_of(addr).is_some_and(|i| {
                                    self.code_bits.contains(i)
                                        || self.seen_bits.contains(i)
                                        || self.entry_bits.contains(i)
                                        || self.seed_bits.contains(i)
                                })
                            };
                            let mut is_valid_target = |addr: u32| -> bool {
                                word_idx_of(addr).is_some_and(|i| !self.literal_bits.contains(i))
                            };
                            if let Some((table_addr, targets)) = find_switch_table(
                                pc,
                                &mut read_word,
                                &is_code,
                                &mut is_valid_target,
                            ) {
                                jump_tables.push((table_addr, targets.len() as u32));
                                for i in 0..targets.len() {
                                    if let Some(slot) = (i as u32)
                                        .checked_mul(4)
                                        .and_then(|o| table_addr.checked_add(o))
                                    {
                                        if let Some(s_idx) = self.word_index(slot) {
                                            self.literal_bits.insert(s_idx);
                                        }
                                    }
                                }
                                for target in targets {
                                    self.labels_raw.push(target);
                                    self.worklist.push(target);
                                }
                            }
                            break;
                        }
                    }
                    Flow::Rfi => break,
                    Flow::Syscall => {
                        if let Some(next) = pc.checked_add(4) {
                            self.labels_raw.push(next);
                        }
                    }
                    Flow::Invalid => break,
                    Flow::Other => {}
                }

                let Some(next) = pc.checked_add(4) else {
                    break;
                };
                pc = next;
            }
        }

        for idx in self.seen_touched.drain(..) {
            self.seen_bits.clear(idx);
        }

        if instructions.is_empty() {
            return None;
        }
        if !sorted {
            instructions.sort_unstable_by_key(|&(pc, _)| pc);
            instructions.dedup_by_key(|item| item.0);
        }

        let mut labels = BTreeSet::new();
        labels.insert(entry);
        self.labels_raw.sort_unstable();
        self.labels_raw.dedup();
        let mut ci = 0usize;
        for &label in &self.labels_raw {
            if ci >= instructions.len() {
                break;
            }
            match instructions[ci..].binary_search_by_key(&label, |&(pc, _)| pc) {
                Ok(rel) => {
                    labels.insert(label);
                    ci += rel + 1;
                }
                Err(rel) => {
                    ci += rel;
                }
            }
        }

        Some(Function {
            entry,
            instructions,
            labels,
            jump_tables,
        })
    }
}

/// Runs recursive-descent PowerPC 32-bit CFG discovery over `program`, returning
/// discovered functions sorted by ascending entry address.
pub fn analyze(program: &Program) -> Vec<Function> {
    let Some(mut analyzer) = Analyzer::new(&program.text) else {
        return Vec::new();
    };
    for &(addr, _) in &program.seeds {
        analyzer.enqueue_seed(addr);
    }
    for &addr in &program.yield_pcs {
        if (addr & 3) == 0 && program.text.read32_be(addr).is_some() {
            analyzer.enqueue_seed(addr);
        }
    }
    let mut funcs = Vec::new();
    analyzer.run_queue(&mut funcs);
    while analyzer.scan_prologues() {
        analyzer.run_queue(&mut funcs);
    }
    funcs.sort_unstable_by_key(|f| f.entry);
    funcs
}

/// Builds deduplicated code-hash [`OriginData`] covering every contiguous
/// instruction run across `funcs`.
///
/// Leaves `owners` empty so `compile_ppc32_ir_{x64,a64}` populates `owners`
/// aligned to the final deduplicated `entries` table.
pub fn build_ppc32_origins(text: &Segment, funcs: &[Function]) -> OriginData {
    let mut functions_spans: Vec<(u32, Vec<(u32, u32)>)> = Vec::with_capacity(funcs.len());
    for func in funcs {
        let mut spans: Vec<(u32, u32)> = Vec::new();
        for &(pc, _) in &func.instructions {
            let end = pc.saturating_add(4);
            if pc >= end {
                continue;
            }
            if let Some(last) = spans.last_mut() {
                if pc <= last.1 {
                    last.1 = last.1.max(end);
                    continue;
                }
            }
            spans.push((pc, end));
        }
        functions_spans.push((func.entry, spans));
    }
    build_origins(text, &functions_spans, &[])
}

enum ExploreReader<'a> {
    Word(&'a mut dyn FnMut(u32) -> Option<u32>),
    Byte(&'a mut dyn FnMut(u32) -> Option<u8>),
}

impl ExploreReader<'_> {
    #[inline]
    fn read_word(&mut self, addr: u32) -> Option<u32> {
        match self {
            Self::Word(f) => f(addr),
            Self::Byte(f) => read_be32_fn(*f, addr),
        }
    }

    #[inline]
    fn fills_gaps(&self) -> bool {
        matches!(self, Self::Byte(_))
    }

    #[inline]
    fn read_gap_byte(&mut self, addr: u32) -> Option<u8> {
        match self {
            Self::Word(_) => None,
            Self::Byte(f) => f(addr),
        }
    }
}

/// Performs bounded intra-function CFG discovery for a single big-endian
/// PowerPC 32-bit entry point, reading guest memory lazily via `read_byte`.
pub fn explore_single(
    entry: u32,
    read_byte: &mut dyn FnMut(u32) -> Option<u8>,
    max_insns: usize,
    max_span: u32,
    code_ranges: &[(u32, u32)],
) -> Option<ExploredFunction> {
    explore_single_core(
        entry,
        &mut ExploreReader::Byte(read_byte),
        max_insns,
        max_span,
        code_ranges,
    )
}

/// Fast word-oriented variant for Quench's lazy PPC32 compiler, which lifts only
/// discovered instruction tuples and skips unused byte-by-byte gap reads.
pub(crate) fn explore_single_fast(
    entry: u32,
    read_word: &mut dyn FnMut(u32) -> Option<u32>,
    max_insns: usize,
    max_span: u32,
    code_ranges: &[(u32, u32)],
) -> Option<ExploredFunction> {
    explore_single_core(
        entry,
        &mut ExploreReader::Word(read_word),
        max_insns,
        max_span,
        code_ranges,
    )
}

fn explore_single_core(
    entry: u32,
    reader: &mut ExploreReader<'_>,
    max_insns: usize,
    max_span: u32,
    code_ranges: &[(u32, u32)],
) -> Option<ExploredFunction> {
    if (entry & 3) != 0 || !in_code_ranges(entry, 4, code_ranges) {
        return None;
    }
    let first_insn = reader.read_word(entry)?;
    if (first_insn >> 26) == 0 {
        return None;
    }

    let max_insns = max_insns.max(1);
    let mut min_addr = entry;
    let mut max_end = entry as u64 + 4;
    let mut hit_unmapped = false;

    let mut seen = BTreeSet::new();
    let mut queued = BTreeSet::new();
    let mut literal_bits = BTreeSet::new();
    let mut instructions: Vec<(u32, u32)> = Vec::new();
    let mut labels_raw: Vec<u32> = Vec::new();
    let mut jump_tables: Vec<(u32, u32)> = Vec::new();
    let mut worklist: Vec<u32> = vec![entry];
    queued.insert(entry);
    let mut first = Some(first_insn);

    while let Some(start) = worklist.pop() {
        if instructions.len() >= max_insns {
            break;
        }
        if literal_bits.contains(&start) {
            continue;
        }
        labels_raw.push(start);
        let mut pc = start;
        while instructions.len() < max_insns {
            if (pc & 3) != 0 || seen.contains(&pc) || literal_bits.contains(&pc) {
                break;
            }
            if !instructions.is_empty()
                && (!within_bounds(pc, 4, min_addr, max_end, max_span)
                    || !in_code_ranges(pc, 4, code_ranges))
            {
                break;
            }
            let insn = match first.take() {
                Some(w) => w,
                None => match reader.read_word(pc) {
                    Some(w) => w,
                    None => {
                        hit_unmapped = true;
                        break;
                    }
                },
            };
            let flow = decode_flow(insn, pc);
            if flow == Flow::Invalid {
                break;
            }
            seen.insert(pc);
            min_addr = min_addr.min(pc);
            max_end = max_end.max(pc as u64 + 4);
            instructions.push((pc, insn));

            match flow {
                Flow::Branch {
                    target,
                    link,
                    unconditional,
                } => {
                    if link {
                        if let Some(next) = pc.checked_add(4) {
                            labels_raw.push(next);
                        }
                    } else {
                        if (target & 3) == 0
                            && !literal_bits.contains(&target)
                            && within_bounds(target, 4, min_addr, max_end, max_span)
                            && in_code_ranges(target, 4, code_ranges)
                        {
                            labels_raw.push(target);
                            if queued.insert(target) {
                                worklist.push(target);
                            }
                        }
                        if unconditional {
                            break;
                        }
                    }
                }
                Flow::BranchLr {
                    link,
                    unconditional,
                } => {
                    if link {
                        if let Some(next) = pc.checked_add(4) {
                            labels_raw.push(next);
                        }
                    } else if unconditional {
                        break;
                    }
                }
                Flow::BranchCtr {
                    link,
                    unconditional,
                } => {
                    if link {
                        if let Some(next) = pc.checked_add(4) {
                            labels_raw.push(next);
                        }
                    } else if unconditional {
                        let mut t_min = min_addr;
                        let mut t_max = max_end;
                        let mut read_word = |addr: u32| reader.read_word(addr);
                        let is_code = |addr: u32| seen.contains(&addr);
                        let mut is_valid_target = |addr: u32| -> bool {
                            if literal_bits.contains(&addr)
                                || !in_code_ranges(addr, 4, code_ranges)
                                || !within_bounds(addr, 4, t_min, t_max, max_span)
                            {
                                return false;
                            }
                            t_min = t_min.min(addr);
                            t_max = t_max.max(addr as u64 + 4);
                            true
                        };
                        if let Some((table_addr, targets)) =
                            find_switch_table(pc, &mut read_word, &is_code, &mut is_valid_target)
                        {
                            jump_tables.push((table_addr, targets.len() as u32));
                            for i in 0..targets.len() {
                                if let Some(slot) = (i as u32)
                                    .checked_mul(4)
                                    .and_then(|o| table_addr.checked_add(o))
                                {
                                    literal_bits.insert(slot);
                                }
                            }
                            for target in targets {
                                if literal_bits.contains(&target) {
                                    continue;
                                }
                                labels_raw.push(target);
                                if instructions.len().saturating_add(worklist.len()) >= max_insns {
                                    continue;
                                }
                                if queued.insert(target) {
                                    worklist.push(target);
                                }
                            }
                        }
                        break;
                    }
                }
                Flow::Rfi => break,
                Flow::Syscall => {
                    if let Some(next) = pc.checked_add(4) {
                        labels_raw.push(next);
                    }
                }
                Flow::Invalid => break,
                Flow::Other => {}
            }

            let Some(next) = pc.checked_add(4) else {
                break;
            };
            pc = next;
        }
    }

    instructions.sort_unstable_by_key(|&(pc, _)| pc);
    instructions.dedup_by_key(|item| item.0);

    let mut labels = BTreeSet::new();
    labels.insert(entry);
    labels_raw.sort_unstable();
    labels_raw.dedup();
    let mut ci = 0usize;
    for &label in &labels_raw {
        if ci >= instructions.len() {
            break;
        }
        match instructions[ci..].binary_search_by_key(&label, |&(pc, _)| pc) {
            Ok(rel) => {
                labels.insert(label);
                ci += rel + 1;
            }
            Err(rel) => {
                ci += rel;
            }
        }
    }

    let seg_len = (max_end - min_addr as u64) as usize;
    let fill_gaps = reader.fills_gaps();
    let bytes = if !fill_gaps && !instructions.is_empty() {
        Vec::new()
    } else {
        let mut bytes = vec![0u8; seg_len];
        let mut covered = if fill_gaps && seg_len <= MAX_GAP_READ_BYTES {
            vec![false; seg_len]
        } else {
            Vec::new()
        };
        for &(pc, insn) in &instructions {
            let off = (pc - min_addr) as usize;
            bytes[off..off + 4].copy_from_slice(&insn.to_be_bytes());
            if !covered.is_empty() {
                covered[off..off + 4].fill(true);
            }
        }
        if fill_gaps && !covered.is_empty() {
            for off in 0..seg_len {
                if covered[off] {
                    continue;
                }
                if let Some(addr) = min_addr.checked_add(off as u32) {
                    match reader.read_gap_byte(addr) {
                        Some(b) => bytes[off] = b,
                        None => hit_unmapped = true,
                    }
                }
            }
        }
        bytes
    };

    Some(ExploredFunction {
        func: Function {
            entry,
            instructions,
            labels,
            jump_tables,
        },
        segment: Segment::new(min_addr, bytes),
        hit_unmapped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary::{CodeHash, SeedSource};

    const NOP: u32 = 0x6000_0000;
    const BLR: u32 = 0x4E80_0020;
    const BCTR: u32 = 0x4E80_0420;
    const SC: u32 = 0x4400_0002;
    const RFI: u32 = 0x4C00_0064;

    fn be_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn slice_reader<'a>(base: u32, mem: &'a [u8]) -> impl FnMut(u32) -> Option<u8> + 'a {
        move |addr: u32| {
            let off = addr.checked_sub(base)? as usize;
            mem.get(off).copied()
        }
    }

    fn enc_b(from: u32, to: u32, link: bool) -> u32 {
        let delta = to.wrapping_sub(from) & 0x03FF_FFFC;
        (18 << 26) | delta | (link as u32)
    }

    fn enc_bc(bo: u32, bi: u32, from: u32, to: u32, link: bool) -> u32 {
        let delta = to.wrapping_sub(from) & 0xFFFC;
        (16 << 26) | ((bo & 31) << 21) | ((bi & 31) << 16) | delta | (link as u32)
    }

    fn enc_lis(rd: u32, hi: u16) -> u32 {
        (15 << 26) | ((rd & 31) << 21) | (hi as u32)
    }

    fn enc_addi(rd: u32, ra: u32, simm: i16) -> u32 {
        (14 << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((simm as u16) as u32)
    }

    fn enc_ori(rd: u32, rs: u32, uimm: u16) -> u32 {
        (24 << 26) | ((rs & 31) << 21) | ((rd & 31) << 16) | (uimm as u32)
    }

    fn enc_lwzx(rd: u32, ra: u32, rb: u32) -> u32 {
        (31 << 26) | ((rd & 31) << 21) | ((ra & 31) << 16) | ((rb & 31) << 11) | (23 << 1)
    }

    fn enc_mtctr(rs: u32) -> u32 {
        (31 << 26) | ((rs & 31) << 21) | (0x120 << 11) | (467 << 1)
    }

    fn enc_cmplwi(ra: u32, uimm: u16) -> u32 {
        (10 << 26) | ((ra & 31) << 16) | (uimm as u32)
    }

    fn enc_rlwinm_sh2(ra: u32, rs: u32) -> u32 {
        (21 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | (2 << 11) | (29 << 1)
    }

    #[test]
    fn read_be32_decodes_big_endian_and_bounds() {
        let base = 0x8000_3100u32;
        let seg = Segment::new(base, vec![0x94, 0x21, 0xFF, 0xF0, 0x4E, 0x80, 0x00, 0x20]);
        assert_eq!(read_be32(&seg, base), Some(0x9421_FFF0));
        assert_eq!(read_be32(&seg, base + 4), Some(BLR));
        assert_eq!(read_be32(&seg, base + 6), None);
        assert_eq!(read_be32(&seg, base - 4), None);
    }

    #[test]
    fn explore_single_handles_b_bl_bc_bclr_sc_and_rfi() {
        let base = 0x8000_4000u32;
        let callee = base + 0x40;
        let mut words = vec![
            enc_bc(4, 2, base, base + 0x14, false), // 0x00: bne skip
            enc_b(base + 0x04, callee, true),       // 0x04: bl callee
            SC,                                     // 0x08: sc (fallthrough continues)
            enc_b(base + 0x0C, base + 0x1C, false), // 0x0C: b done
            NOP,                                    // 0x10: unreachable
            0x4D82_0020,                            // 0x14: skip: beqlr (conditional return)
            enc_b(base + 0x18, base + 0x1C, false), // 0x18: b done
            BLR,                                    // 0x1C: done: blr
        ];
        words.resize(0x10, NOP);
        words.extend_from_slice(&[RFI]); // 0x40: callee: rfi
        let mem = be_bytes(&words);
        let mut read = slice_reader(base, &mem);
        let res = explore_single(base, &mut read, 64, 0x1000, &[]).unwrap();

        assert!(!res.hit_unmapped);
        let pcs: Vec<u32> = res.func.instructions.iter().map(|&(pc, _)| pc).collect();
        assert_eq!(
            pcs,
            vec![
                base,
                base + 0x04,
                base + 0x08,
                base + 0x0C,
                base + 0x14,
                base + 0x18,
                base + 0x1C,
            ]
        );
        assert!(res.func.labels.contains(&base));
        assert!(res.func.labels.contains(&(base + 0x08)));
        assert!(res.func.labels.contains(&(base + 0x0C)));
        assert!(res.func.labels.contains(&(base + 0x14)));
        assert!(res.func.labels.contains(&(base + 0x1C)));
        assert!(!pcs.contains(&callee));
        assert_eq!(res.segment.base, base);
        assert_eq!(res.segment.read32_be(base + 0x04), Some(words[1]));
    }

    #[test]
    fn explore_single_and_analyze_follow_bcctr_switch_tables() {
        let base = 0x8001_0000u32;
        let table = base + 0x24;
        let case0 = base + 0x2C;
        let case1 = base + 0x30;
        let hi = (table >> 16) as u16;
        let lo_ori = (table & 0xFFFF) as u16;
        let lo_add = (table & 0xFFFF) as i16;
        let hi_ha = hi.wrapping_add(if (lo_add as i32) < 0 { 1 } else { 0 });

        let words_ori = [
            enc_cmplwi(3, 1),          // 0x00: cmplwi r3, 1
            enc_bc(12, 1, base + 4, case0, false), // 0x04: bgt case0
            enc_rlwinm_sh2(4, 3),      // 0x08: rlwinm r4, r3, 2, 0, 29
            enc_lis(5, hi),            // 0x0C: lis r5, table@h
            enc_ori(5, 5, lo_ori),     // 0x10: ori r5, r5, table@l
            enc_lwzx(0, 5, 4),         // 0x14: lwzx r0, r5, r4
            enc_mtctr(0),              // 0x18: mtctr r0
            BCTR,                      // 0x1C: bctr
            NOP,                       // 0x20: padding
            case0,                     // 0x24: table[0]
            case1,                     // 0x28: table[1]
            BLR,                       // 0x2C: case0: blr
            BLR,                       // 0x30: case1: blr
        ];
        let mem_ori = be_bytes(&words_ori);
        let mut read = slice_reader(base, &mem_ori);
        let explored = explore_single(base, &mut read, 64, 0x1000, &[]).unwrap();
        assert_eq!(explored.func.jump_tables, vec![(table, 2)]);
        assert!(explored.func.labels.contains(&case0));
        assert!(explored.func.labels.contains(&case1));
        assert!(explored.func.instructions.iter().any(|&(pc, _)| pc == case1));

        let mut words_addi = words_ori;
        words_addi[3] = enc_lis(5, hi_ha);
        words_addi[4] = enc_addi(5, 5, lo_add);
        let program = Program::new(
            Segment::new(base, be_bytes(&words_addi)),
            vec![(base, SeedSource::Entry)],
        );
        let funcs = analyze(&program);
        assert_eq!(funcs.len(), 1);
        assert_eq!(funcs[0].jump_tables, vec![(table, 2)]);
        assert!(funcs[0].labels.contains(&case0));
        assert!(funcs[0].labels.contains(&case1));
    }

    #[test]
    fn explore_single_enforces_code_ranges_max_insns_and_max_span() {
        let base = 0x8002_0000u32;
        let far = base + 0x100;
        let mut words = vec![
            enc_bc(4, 2, base, far, false), // 0x00: bne far
            NOP,                            // 0x04
            NOP,                            // 0x08
            BLR,                            // 0x0C
        ];
        words.resize(0x40, NOP);
        words.push(BLR); // 0x100: far: blr
        let mem = be_bytes(&words);

        let ranges = [(base, base + 0x08)];
        let mut read = slice_reader(base, &mem);
        assert!(explore_single(base + 0x08, &mut read, 64, 0x1000, &ranges).is_none());
        let r = explore_single(base, &mut read, 64, 0x1000, &ranges).unwrap();
        let pcs: Vec<u32> = r.func.instructions.iter().map(|&(pc, _)| pc).collect();
        assert_eq!(pcs, vec![base, base + 0x04]);
        assert!(!r.func.labels.contains(&far));

        let r_insns = explore_single(base, &mut read, 2, 0x1000, &[]).unwrap();
        assert_eq!(r_insns.func.instructions.len(), 2);

        let r_span = explore_single(base, &mut read, 64, 0x20, &[]).unwrap();
        assert!(!r_span.func.labels.contains(&far));
        assert_eq!(r_span.func.instructions.len(), 4);
    }

    #[test]
    fn explore_single_rejects_unaligned_zero_and_unmapped_entries() {
        let base = 0x8003_0000u32;
        let mem = be_bytes(&[0x0000_0000, BLR]);
        let mut read = slice_reader(base, &mem);
        assert!(explore_single(base + 1, &mut read, 64, 0x1000, &[]).is_none());
        assert!(explore_single(base + 2, &mut read, 64, 0x1000, &[]).is_none());
        assert!(explore_single(base, &mut read, 64, 0x1000, &[]).is_none());
        assert!(explore_single(base + 0x100, &mut read, 64, 0x1000, &[]).is_none());

        // Mid-function unmapped fallthrough sets hit_unmapped.
        let mem_partial = be_bytes(&[NOP]);
        let mut read_partial = slice_reader(base, &mem_partial);
        let res = explore_single(base, &mut read_partial, 64, 0x1000, &[]).unwrap();
        assert!(res.hit_unmapped);
        assert_eq!(res.func.instructions, vec![(base, NOP)]);
    }

    #[test]
    fn explore_single_handles_end_of_address_space() {
        let addr = 0xFFFF_FFFCu32;
        let mem = be_bytes(&[BLR]);
        let mut read = slice_reader(addr, &mem);
        let res = explore_single(addr, &mut read, 64, 0x1000, &[]).unwrap();
        assert!(!res.hit_unmapped);
        assert_eq!(res.func.instructions, vec![(addr, BLR)]);
        assert!(res.func.labels.contains(&addr));
        assert_eq!(res.segment.base, addr);
        assert_eq!(res.segment.bytes, mem);
    }

    #[test]
    fn analyze_discovers_bl_callees_and_stwu_prologues() {
        let base = 0x8004_0000u32;
        let callee = base + 0x10;
        let scanned = base + 0x18;
        let words = [
            0x9421_FFF0,                  // 0x00: stwu r1, -16(r1)
            enc_b(base + 4, callee, true), // 0x04: bl callee
            BLR,                          // 0x08: blr
            0x0000_0000,                  // 0x0C: padding
            NOP,                          // 0x10: callee: nop
            BLR,                          // 0x14: blr
            0x9421_FFE0,                  // 0x18: scanned: stwu r1, -32(r1)
            BLR,                          // 0x1C: blr
        ];
        let program = Program::new(
            Segment::new(base, be_bytes(&words)),
            vec![(base, SeedSource::Entry)],
        );
        let funcs = analyze(&program);
        let entries: Vec<u32> = funcs.iter().map(|f| f.entry).collect();
        assert_eq!(entries, vec![base, callee, scanned]);
    }

    #[test]
    fn build_ppc32_origins_tracks_contiguous_runs_and_empty_owners() {
        let base = 0x8005_0000u32;
        let words = [NOP, BLR, NOP, NOP, BLR];
        let text = Segment::new(base, be_bytes(&words));
        let mut l0 = BTreeSet::new();
        l0.insert(base);
        let mut l1 = BTreeSet::new();
        l1.insert(base + 0x08);
        let funcs = vec![
            Function {
                entry: base,
                instructions: vec![(base, NOP), (base + 0x04, BLR)],
                labels: l0,
                jump_tables: Vec::new(),
            },
            Function {
                entry: base + 0x08,
                instructions: vec![(base + 0x08, NOP), (base + 0x10, BLR)],
                labels: l1,
                jump_tables: Vec::new(),
            },
        ];
        let origins = build_ppc32_origins(&text, &funcs);
        assert!(origins.owners.is_empty());
        assert_eq!(origins.functions.len(), 2);
        assert_eq!(origins.functions[0].count, 1);
        assert_eq!(origins.functions[1].count, 2);
        assert_eq!(origins.pieces.len(), 3);
        assert_eq!(origins.pieces[0].start, base);
        assert_eq!(origins.pieces[0].end, base + 0x08);
        assert_eq!(
            origins.pieces[0].hash,
            CodeHash::hash_bytes(&text.bytes[0..8])
        );
        assert_eq!(origins.pieces[1].start, base + 0x08);
        assert_eq!(origins.pieces[1].end, base + 0x0C);
        assert_eq!(origins.pieces[2].start, base + 0x10);
        assert_eq!(origins.pieces[2].end, base + 0x14);
    }

    #[test]
    fn switch_table_rejects_clobbered_base_or_src_and_records_literals() {
        let base = 0x8006_0000u32;
        let table = base + 0x28;
        let case0 = base + 0x30;
        let case1 = base + 0x34;
        let hi = (table >> 16) as u16;
        let lo = (table & 0xFFFF) as u16;

        // Clobbering `src_reg` (r5) between `lis r5` and `ori r5, r5, lo` rejects the table.
        let clobber_src = [
            enc_cmplwi(3, 1),
            enc_rlwinm_sh2(4, 3),
            enc_lis(5, hi),
            enc_addi(5, 0, 0), // li r5, 0 overwrites r5 before ori
            enc_ori(5, 5, lo),
            enc_lwzx(0, 5, 4),
            enc_mtctr(0),
            BCTR,
            NOP,
            NOP,
            case0,
            case1,
            BLR,
            BLR,
        ];
        let mem_src = be_bytes(&clobber_src);
        let mut r_src = slice_reader(base, &mem_src);
        let res_src = explore_single(base, &mut r_src, 64, 0x1000, &[]).unwrap();
        assert!(res_src.func.jump_tables.is_empty());

        // Clobbering `base_reg` (r5) between `ori r5, r5, lo` and `lwzx r0, r5, r4` rejects the table.
        let clobber_base = [
            enc_cmplwi(3, 1),
            enc_rlwinm_sh2(4, 3),
            enc_lis(5, hi),
            enc_ori(5, 5, lo),
            enc_addi(5, 0, 0), // li r5, 0 overwrites base_reg before lwzx
            enc_lwzx(0, 5, 4),
            enc_mtctr(0),
            BCTR,
            NOP,
            NOP,
            case0,
            case1,
            BLR,
            BLR,
        ];
        let mem_base = be_bytes(&clobber_base);
        let mut r_base = slice_reader(base, &mem_base);
        let res_base = explore_single(base, &mut r_base, 64, 0x1000, &[]).unwrap();
        assert!(res_base.func.jump_tables.is_empty());

        // Valid table where a spurious branch targets table[0]: explore_single must NOT decode table slots.
        let table2 = base + 0x24;
        let c0 = base + 0x2C;
        let c1 = base + 0x30;
        let with_spurious = [
            enc_cmplwi(3, 1),
            enc_rlwinm_sh2(4, 3),
            enc_lis(5, (table2 >> 16) as u16),
            enc_ori(5, 5, (table2 & 0xFFFF) as u16),
            enc_lwzx(0, 5, 4),
            enc_mtctr(0),
            enc_bc(12, 1, base + 0x18, table2, false), // discovered after switch table? push table2
            BCTR,
            NOP,
            c0,
            c1,
            BLR,
            BLR,
        ];
        let mem_sp = be_bytes(&with_spurious);
        let mut r_sp = slice_reader(base, &mem_sp);
        let res_sp = explore_single(base, &mut r_sp, 64, 0x1000, &[]).unwrap();
        assert_eq!(res_sp.func.jump_tables, vec![(table2, 2)]);
        assert!(!res_sp.func.instructions.iter().any(|&(pc, _)| pc == table2));
        assert!(!res_sp.func.instructions.iter().any(|&(pc, _)| pc == table2 + 4));
    }

    #[test]
    fn analyze_skips_pic_bcl_next_insn_seed() {
        let base = 0x8007_0000u32;
        let words = [
            enc_bc(20, 31, base, base + 4, true), // bcl 20, 31, $+4
            0x7C68_02A6,                          // mflr r3
            BLR,
        ];
        let program = Program::new(
            Segment::new(base, be_bytes(&words)),
            vec![(base, SeedSource::Entry)],
        );
        let funcs = analyze(&program);
        assert_eq!(funcs.len(), 1);
        assert_eq!(funcs[0].entry, base);
        assert!(funcs[0].labels.contains(&(base + 4)));
    }
}
