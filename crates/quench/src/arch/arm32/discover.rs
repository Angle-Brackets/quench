//! Control-flow discovery, function container deduplication, and code-hash
//! piece segmentation for ARMv6K + Thumb-1 executables.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub use crate::binary::{
    CodeHash, FuncOrigin, OriginData, Piece, Program, Run, SeedSource as Source, Segment, NO_ORIGIN,
};

pub const ALWAYS: u32 = 0xE;
const PC: u32 = 15;
const LR: u32 = 14;
const SP: u32 = 13;
const HUGE: usize = 10_000;
const FAR: u32 = 0x4000;
pub const OWN_FUNCTION: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mode {
    Arm,
    Thumb,
}

impl Mode {
    fn other(self) -> Mode {
        match self {
            Mode::Arm => Mode::Thumb,
            Mode::Thumb => Mode::Arm,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Function {
    pub source: Source,
    pub mode: Mode,
    pub instructions: Vec<u32>,
    pub labels: BTreeSet<u32>,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Byte {
    Unknown = 0,
    Code = 1,
    Literal = 2,
}

pub struct Analysis {
    pub functions: BTreeMap<u32, Function>,
    pub map: Vec<Byte>,
    pub indirect_sites: usize,
    pub jump_tables: usize,
    pub svc_sites: usize,
    pub dead_ends: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    Branch { target: u32, link: bool },
    CallOtherMode { target: u32 },
    BranchRegister { register: u32, link: bool },
    Return,
    JumpTable,
    AddressTable { index: u32 },
    IndirectJump,
    LoadPcLiteral { literal: u32 },
    LiteralLoad { literal: u32, size: u32 },
    Svc,
    Undefined,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Instruction {
    pub condition: u32,
    pub flow: Flow,
}

impl Instruction {
    pub fn is_conditional(self) -> bool {
        self.condition != ALWAYS
    }
}

fn sign_extend_24(value: u32) -> i32 {
    ((value << 8) as i32) >> 8
}

fn sign_extend(value: u32, bits: u32) -> i32 {
    ((value << (32 - bits)) as i32) >> (32 - bits)
}

fn compare_immediate(word: u32) -> Option<(u32, u32)> {
    if word & 0x0FF0_F000 != 0x0350_0000 {
        return None;
    }
    let rotate = ((word >> 8) & 0xF) * 2;
    Some(((word >> 16) & 0xF, (word & 0xFF).rotate_right(rotate)))
}

pub fn decode_arm(word: u32, address: u32) -> Instruction {
    let condition = word >> 28;
    let pc = address.wrapping_add(8);
    let rd = (word >> 12) & 0xF;
    let rn = (word >> 16) & 0xF;

    let flow = if condition == 0xF {
        if word & 0x0E00_0000 == 0x0A00_0000 {
            let half = (word >> 24) & 1;
            let offset = (sign_extend_24(word & 0x00FF_FFFF) << 2) + (half << 1) as i32;
            Flow::CallOtherMode { target: pc.wrapping_add(offset as u32) }
        } else {
            Flow::Other
        }
    } else if word & 0x0E00_0000 == 0x0A00_0000 {
        let offset = sign_extend_24(word & 0x00FF_FFFF) << 2;
        Flow::Branch { target: pc.wrapping_add(offset as u32), link: word & (1 << 24) != 0 }
    } else if word & 0x0FFF_FFD0 == 0x012F_FF10 {
        let register = word & 0xF;
        let link = word & (1 << 5) != 0;
        if register == LR && !link {
            Flow::Return
        } else {
            Flow::BranchRegister { register, link }
        }
    } else if word & 0x0F00_0000 == 0x0F00_0000 {
        Flow::Svc
    } else if word & 0x0C00_0000 == 0x0400_0000 {
        arm_single_transfer(word, pc, rd, rn)
    } else if word & 0x0E00_0000 == 0x0800_0000 {
        let load = word & (1 << 20) != 0;
        if load && word & (1 << 15) != 0 {
            if rn == SP { Flow::Return } else { Flow::IndirectJump }
        } else {
            Flow::Other
        }
    } else if word & 0x0F30_0E00 == 0x0D10_0A00 && rn == PC {
        let offset = (word & 0xFF) * 4;
        let literal = if word & (1 << 23) != 0 {
            (pc & !3).wrapping_add(offset)
        } else {
            (pc & !3).wrapping_sub(offset)
        };
        let size = if word & (1 << 8) != 0 { 8 } else { 4 };
        Flow::LiteralLoad { literal, size }
    } else if word & 0x0C00_0000 == 0 {
        arm_data_processing(word, rd, rn)
    } else {
        Flow::Other
    };
    Instruction { condition, flow }
}

fn arm_single_transfer(word: u32, pc: u32, rd: u32, rn: u32) -> Flow {
    let load = word & (1 << 20) != 0;
    let register_offset = word & (1 << 25) != 0;
    if !load {
        return Flow::Other;
    }
    if rd == PC && rn == PC && register_offset && word & 0x0170_0FF0 == 0x0110_0100 {
        return Flow::AddressTable { index: word & 0xF };
    }
    if rn == PC && !register_offset && word & (1 << 24) != 0 {
        let offset = word & 0xFFF;
        let literal = if word & (1 << 23) != 0 {
            pc.wrapping_add(offset)
        } else {
            pc.wrapping_sub(offset)
        };
        let size = if word & (1 << 22) != 0 { 1 } else { 4 };
        return if rd == PC { Flow::LoadPcLiteral { literal } } else { Flow::LiteralLoad { literal, size } };
    }
    if rd == PC {
        if rn == SP && word & (1 << 24) == 0 { Flow::Return } else { Flow::IndirectJump }
    } else {
        Flow::Other
    }
}

fn arm_data_processing(word: u32, rd: u32, rn: u32) -> Flow {
    let immediate = word & (1 << 25) != 0;
    if !immediate && word & 0x90 == 0x90 {
        return Flow::Other;
    }
    let opcode = (word >> 21) & 0xF;
    let sets_flags = word & (1 << 20) != 0;
    if (8..=11).contains(&opcode) || rd != PC {
        return Flow::Other;
    }
    let rm = word & 0xF;
    let shift = (word >> 4) & 0xFF;
    match opcode {
        0xD if !immediate && rm == LR && shift == 0 => Flow::Return,
        0x4 if !immediate && rn == PC && shift == 0x10 && !sets_flags => Flow::JumpTable,
        _ => Flow::IndirectJump,
    }
}

pub fn decode_thumb(halfword: u16, next: Option<u16>, address: u32) -> (Instruction, u32) {
    let pc = address.wrapping_add(4);
    let always = |flow| Instruction { condition: ALWAYS, flow };
    let word = halfword as u32;

    match halfword >> 11 {
        0b11010 | 0b11011 => {
            let condition = (word >> 8) & 0xF;
            let flow = match condition {
                0xF => Flow::Svc,
                0xE => Flow::Undefined,
                _ => Flow::Branch { target: pc.wrapping_add((sign_extend(word & 0xFF, 8) << 1) as u32), link: false },
            };
            (Instruction { condition, flow }, 2)
        }
        0b11100 => {
            let target = pc.wrapping_add((sign_extend(word & 0x7FF, 11) << 1) as u32);
            (always(Flow::Branch { target, link: false }), 2)
        }
        0b11110 => {
            let high = sign_extend(word & 0x7FF, 11) << 12;
            let Some(second) = next else { return (always(Flow::Undefined), 2) };
            let low = ((second & 0x7FF) as i32) << 1;
            let target = pc.wrapping_add((high + low) as u32);
            match second >> 11 {
                0b11111 => (always(Flow::Branch { target, link: true }), 4),
                0b11101 => (always(Flow::CallOtherMode { target: target & !3 }), 4),
                _ => (always(Flow::Undefined), 2),
            }
        }
        0b11111 | 0b11101 => (always(Flow::Undefined), 2),
        0b01001 => {
            let literal = (pc & !3).wrapping_add((word & 0xFF) * 4);
            (always(Flow::LiteralLoad { literal, size: 4 }), 2)
        }
        _ => (always(thumb_other(halfword)), 2),
    }
}

fn thumb_other(halfword: u16) -> Flow {
    if halfword & 0xFF00 == 0xBD00 {
        return Flow::Return;
    }
    if halfword & 0xFF07 == 0x4700 {
        let register = ((halfword >> 3) & 0xF) as u32;
        let link = halfword & 0x80 != 0;
        return if register == LR && !link { Flow::Return } else { Flow::BranchRegister { register, link } };
    }
    if halfword & 0xFC87 == 0x4487 {
        let source = ((halfword >> 3) & 0xF) as u32;
        let mov = halfword & 0x0300 == 0x0200;
        return if mov && source == LR { Flow::Return } else { Flow::IndirectJump };
    }
    Flow::Other
}

#[derive(Clone)]
struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    fn new(len: usize) -> Self {
        Self { words: vec![0; len.div_ceil(64)] }
    }

    #[inline]
    fn contains(&self, offset: usize) -> bool {
        (self.words[offset >> 6] & (1u64 << (offset & 63))) != 0
    }

    #[inline]
    fn insert(&mut self, offset: usize) -> bool {
        let word = &mut self.words[offset >> 6];
        let bit = 1u64 << (offset & 63);
        if (*word & bit) != 0 {
            false
        } else {
            *word |= bit;
            true
        }
    }

    #[inline]
    fn clear_bit(&mut self, offset: usize) {
        self.words[offset >> 6] &= !(1u64 << (offset & 63));
    }
}

struct Discovery<'a> {
    text: &'a Segment,
    slots: Option<&'a BTreeSet<u32>>,
    analysis: Analysis,
    entry_bits: BitSet,
    seen_bits: BitSet,
    seen_touched: Vec<u32>,
    blocks_buf: Vec<u32>,
    labels_buf: Vec<u32>,
    split_entry_bits: Option<BitSet>,
    queue: VecDeque<(u32, Mode, Source)>,
    guesses: VecDeque<(u32, Mode, Source)>,
    first_unknown: usize,
    pending_functions: Vec<(u32, Function)>,
}

pub fn analyze(program: &Program) -> Analysis {
    let text_len = program.text.bytes.len();
    let first_unknown = program
        .text
        .base
        .checked_next_multiple_of(4)
        .map_or(text_len, |aligned| (aligned - program.text.base) as usize);
    let mut discovery = Discovery {
        text: &program.text,
        slots: program.slots.as_ref(),
        analysis: Analysis {
            functions: BTreeMap::new(),
            map: vec![Byte::Unknown; text_len],
            indirect_sites: 0,
            jump_tables: 0,
            svc_sites: 0,
            dead_ends: 0,
        },
        entry_bits: BitSet::new(text_len),
        seen_bits: BitSet::new(text_len),
        seen_touched: Vec::new(),
        blocks_buf: Vec::new(),
        labels_buf: Vec::new(),
        split_entry_bits: None,
        queue: VecDeque::new(),
        guesses: VecDeque::new(),
        first_unknown,
        pending_functions: Vec::new(),
    };
    for &slot in program.slots.iter().flatten() {
        discovery.mark(slot, 4, Byte::Literal);
    }
    for &(address, source) in &program.seeds {
        discovery.code_pointer(address, source);
    }
    discovery.run();
    while discovery.fill_gap_starts() {
        discovery.run();
    }
    discovery.flush_functions();
    discovery.split_huge();
    discovery.analysis
}

impl Discovery<'_> {
    #[inline]
    fn offset_of(&self, address: u32) -> Option<usize> {
        let off = address.checked_sub(self.text.base)? as usize;
        (off < self.text.bytes.len()).then_some(off)
    }

    #[inline]
    fn read32_at(&self, off: usize) -> Option<u32> {
        let end = off.checked_add(4)?;
        let bytes = self.text.bytes.get(off..end)?;
        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn flush_functions(&mut self) {
        if self.pending_functions.is_empty() {
            return;
        }
        self.pending_functions.sort_unstable_by_key(|(entry, _)| *entry);
        if self.analysis.functions.is_empty() {
            self.analysis.functions = self.pending_functions.drain(..).collect();
        } else {
            for (entry, func) in self.pending_functions.drain(..) {
                self.analysis.functions.insert(entry, func);
            }
        }
    }

    fn split_huge(&mut self) {
        let huge: Vec<(u32, Mode)> = self
            .analysis
            .functions
            .iter()
            .filter(|(_, f)| f.instructions.len() > HUGE)
            .map(|(&entry, f)| (entry, f.mode))
            .collect();
        if huge.is_empty() {
            return;
        }
        let counts = (
            self.analysis.indirect_sites,
            self.analysis.jump_tables,
            self.analysis.svc_sites,
            self.analysis.dead_ends,
        );
        self.split_entry_bits = Some(self.entry_bits.clone());
        let mut huge = huge;
        for _ in 0..4 {
            for &(entry, mode) in &huge {
                let (instructions, labels) = self.explore(entry, mode);
                if let Some(function) = self.analysis.functions.get_mut(&entry) {
                    function.instructions = instructions;
                    function.labels = labels;
                }
            }
            self.run();
            self.flush_functions();
            let still: Vec<(u32, Mode)> = self
                .analysis
                .functions
                .iter()
                .filter(|(_, f)| f.instructions.len() > HUGE)
                .map(|(&entry, f)| (entry, f.mode))
                .collect();
            if still.is_empty() || still == huge {
                break;
            }
            huge = still;
        }
        self.split_entry_bits = None;
        (
            self.analysis.indirect_sites,
            self.analysis.jump_tables,
            self.analysis.svc_sites,
            self.analysis.dead_ends,
        ) = counts;
    }

    fn run(&mut self) {
        while let Some((entry, mode, source)) = self.queue.pop_front().or_else(|| self.guesses.pop_front()) {
            let Some(off) = self.offset_of(entry) else { continue };
            if self.entry_bits.insert(off) {
                let (instructions, labels) = self.explore(entry, mode);
                self.pending_functions.push((entry, Function { source, mode, instructions, labels }));
            }
        }
    }

    #[inline]
    fn mark_code_at(&mut self, address: u32, off: usize, size: u32) {
        let len = size as usize;
        if address.checked_add(size - 1).is_some() {
            if let Some(end) = off.checked_add(len) {
                if let Some(slice) = self.analysis.map.get_mut(off..end) {
                    slice.fill(Byte::Code);
                    return;
                }
            }
        }
        self.mark(address, size, Byte::Code);
    }

    fn mark(&mut self, address: u32, size: u32, kind: Byte) {
        if size == 0 {
            return;
        }
        if let Some(off) = self.offset_of(address) {
            let len = size as usize;
            if address.checked_add(size - 1).is_some() {
                if let Some(end) = off.checked_add(len) {
                    if let Some(slice) = self.analysis.map.get_mut(off..end) {
                        if kind == Byte::Code {
                            slice.fill(Byte::Code);
                        } else {
                            for slot in slice {
                                if *slot != Byte::Code {
                                    *slot = kind;
                                }
                            }
                        }
                        return;
                    }
                }
            }
        }
        let base = self.text.base as u64;
        let map_end = base.saturating_add(self.analysis.map.len() as u64).min(u32::MAX as u64 + 1);
        let addr_start = address as u64;
        let addr_end = addr_start.saturating_add(size as u64);
        let lo = addr_start.max(base);
        let hi = addr_end.min(map_end);
        if lo >= hi {
            return;
        }
        let start_off = (lo - base) as usize;
        let end_off = (hi - base) as usize;
        for slot in &mut self.analysis.map[start_off..end_off] {
            if *slot != Byte::Code {
                *slot = kind;
            }
        }
    }

    fn fill_gap_starts(&mut self) -> bool {
        let max_len = self.text.bytes.len().min(self.analysis.map.len());
        if max_len < 4 {
            return false;
        }
        let max_off_bytes = max_len - 4;
        let max_off_addr = (u32::MAX - self.text.base) as usize;
        let last_off = max_off_bytes.min(max_off_addr);
        let mut off = self.first_unknown;
        let bytes = &self.text.bytes;
        let map = &self.analysis.map;
        while off <= last_off && map[off..off + 4] != [Byte::Unknown; 4] {
            let Some(next) = off.checked_add(4) else {
                self.first_unknown = max_len;
                return false;
            };
            off = next;
        }
        self.first_unknown = off;
        if off > last_off {
            return false;
        }
        let mut found = false;
        let mut in_gap = false;
        let base = self.text.base;
        while off <= last_off {
            let unknown = map[off..off + 4] == [Byte::Unknown; 4];
            if unknown && !self.entry_bits.contains(off) {
                let address = base + off as u32;
                let word = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
                let push = word & 0xFFFF_0000 == 0xE92D_0000 && word & 0xFFFF != 0;
                if push {
                    self.queue.push_back((address, Mode::Arm, Source::Scan));
                    found = true;
                } else if !in_gap {
                    let instruction = decode_arm(word, address);
                    if instruction.condition == ALWAYS && instruction.flow != Flow::Undefined {
                        self.queue.push_back((address, Mode::Arm, Source::Scan));
                        found = true;
                    }
                }
            }
            in_gap = unknown;
            let Some(next) = off.checked_add(4) else { break };
            off = next;
        }
        found
    }

    fn may_point(&self, address: u32) -> bool {
        self.slots.is_none_or(|slots| slots.contains(&address))
    }

    #[inline]
    fn code_pointer(&mut self, value: u32, source: Source) {
        let (address, mode) = if value & 1 != 0 {
            (value & !1, Mode::Thumb)
        } else if value & 3 == 0 {
            (value, Mode::Arm)
        } else {
            return;
        };
        if let Some(off) = self.offset_of(address) {
            if !self.entry_bits.contains(off) {
                if source == Source::Pointer {
                    self.guesses.push_back((address, mode, source));
                } else {
                    self.queue.push_back((address, mode, source));
                }
            }
        }
    }

    #[inline]
    fn call(&mut self, target: u32, mode: Mode) {
        if let Some(off) = self.offset_of(target) {
            self.call_at(target, off, mode);
        }
    }

    #[inline]
    fn call_at(&mut self, target: u32, off: usize, mode: Mode) {
        if !self.entry_bits.contains(off) {
            self.queue.push_back((target, mode, Source::Call));
        }
    }

    #[inline]
    fn decode_at(&self, address: u32, off: usize, mode: Mode) -> Option<(Instruction, u32)> {
        match mode {
            Mode::Arm => {
                let word = self.read32_at(off)?;
                Some((decode_arm(word, address), 4))
            }
            Mode::Thumb => {
                let end = off.checked_add(2)?;
                let b = self.text.bytes.get(off..end)?;
                let halfword = u16::from_le_bytes([b[0], b[1]]);
                let next = address.checked_add(2).and_then(|_| {
                    let n_end = end.checked_add(2)?;
                    let nb = self.text.bytes.get(end..n_end)?;
                    Some(u16::from_le_bytes([nb[0], nb[1]]))
                });
                Some(decode_thumb(halfword, next, address))
            }
        }
    }

    fn explore(&mut self, entry: u32, mode: Mode) -> (Vec<u32>, BTreeSet<u32>) {
        self.blocks_buf.clear();
        self.labels_buf.clear();
        self.blocks_buf.push(entry);
        let mut code = Vec::new();
        let mut sorted = true;
        let mut prev_code = 0u32;

        while let Some(start) = self.blocks_buf.pop() {
            self.labels_buf.push(start);
            let mut address = start;
            while let Some(off) = self.offset_of(address) {
                if !self.seen_bits.insert(off) {
                    break;
                }
                self.seen_touched.push(off as u32);
                if self.analysis.map[off] == Byte::Literal {
                    break;
                }
                let Some((instruction, size)) = self.decode_at(address, off, mode) else { break };
                if instruction.flow == Flow::Undefined {
                    self.analysis.dead_ends += 1;
                    break;
                }
                self.mark_code_at(address, off, size);
                if address < prev_code {
                    sorted = false;
                }
                prev_code = address;
                code.push(address);
                let conditional = instruction.is_conditional();

                let returns = matches!(
                    instruction.flow,
                    Flow::Branch { link: true, .. }
                        | Flow::CallOtherMode { .. }
                        | Flow::BranchRegister { link: true, .. }
                        | Flow::Svc
                );
                if returns {
                    if let Some(next) = address.checked_add(size) {
                        self.labels_buf.push(next);
                    }
                }
                match instruction.flow {
                    Flow::Branch { target, link: true } => self.call(target, mode),
                    Flow::CallOtherMode { target } => self.call(target, mode.other()),
                    Flow::Branch { target, link: false } => {
                        let far = target < entry || target.abs_diff(address) > FAR;
                        let target_off = self.offset_of(target);
                        let tail_call = target != entry
                            && self.split_entry_bits.as_ref().is_some_and(|entries| {
                                far || target_off.is_some_and(|t_off| entries.contains(t_off))
                            });
                        if let Some(t_off) = target_off {
                            if tail_call {
                                if let Some(entries) = self.split_entry_bits.as_mut() {
                                    entries.insert(t_off);
                                }
                                self.call_at(target, t_off, mode);
                            } else {
                                self.blocks_buf.push(target);
                            }
                        }
                        if !conditional {
                            break;
                        }
                    }
                    Flow::BranchRegister { link: true, .. } => self.analysis.indirect_sites += 1,
                    Flow::BranchRegister { link: false, .. } | Flow::IndirectJump => {
                        self.analysis.indirect_sites += 1;
                        if !conditional {
                            break;
                        }
                    }
                    Flow::Return => {
                        if !conditional {
                            break;
                        }
                    }
                    Flow::JumpTable => {
                        self.branch_table(address);
                        break;
                    }
                    Flow::AddressTable { index } => {
                        self.address_table(address, index);
                        if !conditional {
                            break;
                        }
                    }
                    Flow::LoadPcLiteral { literal } => {
                        self.mark(literal, 4, Byte::Literal);
                        if let Some(target) = self.text.read32(literal).filter(|_| self.may_point(literal)) {
                            self.code_pointer(target, Source::Pointer);
                        }
                        if !conditional {
                            break;
                        }
                    }
                    Flow::LiteralLoad { literal, size } => {
                        if let Some(lit_off) = self.offset_of(literal) {
                            if self.analysis.map[lit_off] != Byte::Code {
                                self.mark(literal, size, Byte::Literal);
                                if size == 4 && self.may_point(literal) {
                                    if let Some(value) = self.read32_at(lit_off) {
                                        self.code_pointer(value, Source::Pointer);
                                    }
                                }
                            }
                        }
                    }
                    Flow::Svc => self.analysis.svc_sites += 1,
                    Flow::Undefined | Flow::Other => {}
                }
                let Some(next) = address.checked_add(size) else { break };
                address = next;
            }
        }
        for &off in &self.seen_touched {
            self.seen_bits.clear_bit(off as usize);
        }
        self.seen_touched.clear();

        if !sorted {
            code.sort_unstable();
        }
        let mut labels = BTreeSet::new();
        if !code.is_empty() && !self.labels_buf.is_empty() {
            self.labels_buf.sort_unstable();
            self.labels_buf.dedup();
            let mut ci = 0;
            for &label in &self.labels_buf {
                if ci >= code.len() {
                    break;
                }
                if code[ci] == label {
                    labels.insert(label);
                    ci += 1;
                } else {
                    match code[ci..].binary_search(&label) {
                        Ok(rel) => {
                            labels.insert(label);
                            ci += rel + 1;
                        }
                        Err(rel) => {
                            ci += rel;
                        }
                    }
                }
            }
        }
        (code, labels)
    }

    fn branch_table(&mut self, address: u32) {
        self.analysis.jump_tables += 1;
        let Some(mut entry) = address.checked_add(4) else { return };
        while let Some(word) = self.text.read32(entry) {
            match decode_arm(word, entry) {
                Instruction { condition: ALWAYS, flow: Flow::Branch { link: false, .. } } => {
                    self.blocks_buf.push(entry);
                    let Some(next) = entry.checked_add(4) else { break };
                    entry = next;
                }
                _ => break,
            }
        }
    }

    fn address_table(&mut self, address: u32, index: u32) {
        self.analysis.jump_tables += 1;
        let entries = address
            .checked_sub(4)
            .and_then(|previous| self.text.read32(previous))
            .and_then(compare_immediate)
            .filter(|&(register, _)| register == index)
            .map(|(_, limit)| (limit as usize).saturating_add(1));
        let Some(table) = address.checked_add(8) else { return };
        for i in 0..entries.unwrap_or(256) {
            let Some(slot) = u32::try_from(i)
                .ok()
                .and_then(|n| n.checked_mul(4))
                .and_then(|off| table.checked_add(off))
            else {
                break;
            };
            let Some(target) = self.text.read32(slot) else { break };
            if !self.text.contains(target & !1) || !self.may_point(slot) {
                break;
            }
            self.mark(slot, 4, Byte::Literal);
            if target & 3 == 0 {
                self.blocks_buf.push(target);
            } else {
                self.code_pointer(target, Source::Pointer);
            }
        }
    }
}

pub fn recompiles(entry: u32, function: &Function) -> bool {
    function.labels.contains(&entry)
}

pub fn key(address: u32, mode: Mode) -> u32 {
    address | (mode == Mode::Thumb) as u32
}

/// Finds functions completely enclosed inside larger functions of the same mode.
pub fn containers(functions: &BTreeMap<u32, &Function>) -> BTreeMap<u32, u32> {
    let mut owners: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&entry, function) in functions {
        for &label in &function.labels {
            owners.entry(label).or_default().push(entry);
        }
    }
    let rank = |entry: u32| (functions[&entry].instructions.len(), std::cmp::Reverse(entry));
    let mut parent = BTreeMap::new();
    for (&entry, function) in functions {
        if function.instructions.len() <= OWN_FUNCTION {
            continue;
        }
        let contains = |other: u32| {
            let code = &functions[&other].instructions;
            function.instructions.iter().all(|address| code.binary_search(address).is_ok())
        };
        let best = owners[&entry]
            .iter()
            .copied()
            .filter(|&other| functions[&other].mode == function.mode && rank(other) > rank(entry))
            .filter(|&other| contains(other))
            .max_by_key(|&other| rank(other));
        if let Some(best) = best {
            parent.insert(entry, best);
        }
    }
    parent
        .keys()
        .map(|&entry| {
            let mut container = parent[&entry];
            while let Some(&next) = parent.get(&container) {
                container = next;
            }
            (entry, container)
        })
        .collect()
}

pub fn build_origins(
    text: &Segment,
    functions_spans: &[(u32, Vec<(u32, u32)>)],
    entry_owners: &[u32],
) -> OriginData {
    let mut all_merged: Vec<(u32, u32)> = Vec::with_capacity(functions_spans.len());
    let mut span_counts: Vec<u32> = Vec::with_capacity(functions_spans.len());
    let mut scratch: Vec<(u32, u32)> = Vec::new();
    for (_, raw) in functions_spans {
        let before = all_merged.len();
        coalesce_into(raw, &mut scratch, &mut all_merged);
        span_counts.push((all_merged.len() - before) as u32);
    }

    if all_merged.is_empty() {
        return OriginData {
            pieces: Vec::new(),
            functions: functions_spans
                .iter()
                .map(|&(start, _)| FuncOrigin { first: 0, count: 0, start })
                .collect(),
            runs: Vec::new(),
            owners: entry_owners.to_vec(),
        };
    }

    let piece_ranges = cut_pieces(&all_merged);
    if piece_ranges.is_empty() {
        return OriginData {
            pieces: Vec::new(),
            functions: functions_spans
                .iter()
                .map(|&(start, _)| FuncOrigin { first: 0, count: 0, start })
                .collect(),
            runs: Vec::new(),
            owners: entry_owners.to_vec(),
        };
    }

    let base = text.base;
    let text_bytes = &text.bytes;
    let pieces: Vec<Piece> = piece_ranges
        .iter()
        .map(|&(start, end)| {
            let bytes = start
                .checked_sub(base)
                .zip(end.checked_sub(base))
                .and_then(|(s, e)| text_bytes.get(s as usize..e as usize))
                .unwrap_or_default();
            Piece { start, end, hash: CodeHash::hash_bytes(bytes) }
        })
        .collect();

    let mut functions = Vec::with_capacity(functions_spans.len());
    let mut runs = Vec::with_capacity(all_merged.len());
    let mut offset = 0usize;
    let num_pieces = piece_ranges.len();
    for (&count, &(entry, _)) in span_counts.iter().zip(functions_spans.iter()) {
        functions.push(FuncOrigin { first: runs.len() as u32, count, start: entry });
        let end_off = offset + count as usize;
        let mut hint = 0usize;
        for &(start, end) in &all_merged[offset..end_off] {
            let first = if hint < num_pieces && piece_ranges[hint].0 == start {
                hint
            } else {
                hint + piece_ranges[hint..].partition_point(|&(piece, _)| piece < start)
            };
            let last = if first < num_pieces && piece_ranges[first].1 == end {
                first + 1
            } else {
                first + piece_ranges[first..].partition_point(|&(piece, _)| piece < end)
            };
            hint = last;
            runs.push(Run { first: first as u32, end: last as u32 });
        }
        offset = end_off;
    }

    OriginData { pieces, functions, runs, owners: entry_owners.to_vec() }
}

fn coalesce_into(raw: &[(u32, u32)], scratch: &mut Vec<(u32, u32)>, out: &mut Vec<(u32, u32)>) {
    match raw {
        [] => {}
        &[(s, e)] => {
            if s < e {
                out.push((s, e));
            }
        }
        _ => {
            scratch.clear();
            let mut sorted = true;
            let mut prev_start = 0u32;
            for &(s, e) in raw {
                if s < e {
                    if !scratch.is_empty() && s < prev_start {
                        sorted = false;
                    }
                    prev_start = s;
                    scratch.push((s, e));
                }
            }
            if !sorted {
                scratch.sort_unstable();
            }
            let before = out.len();
            for &(s, e) in scratch.iter() {
                if out.len() > before {
                    let last = out.last_mut().unwrap();
                    if s <= last.1 {
                        last.1 = last.1.max(e);
                        continue;
                    }
                }
                out.push((s, e));
            }
        }
    }
}

fn cut_pieces(spans: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut events: Vec<u64> = Vec::with_capacity(spans.len().saturating_mul(2));
    for &(start, end) in spans {
        events.push(((start as u64) << 1) | 1);
        events.push((end as u64) << 1);
    }
    events.sort_unstable();
    let mut pieces = Vec::with_capacity(spans.len());
    let mut depth: i64 = 0;
    let mut prev = 0u32;
    let mut i = 0;
    while i < events.len() {
        let addr = (events[i] >> 1) as u32;
        if depth > 0 {
            pieces.push((prev, addr));
        }
        while i < events.len() && ((events[i] >> 1) as u32) == addr {
            depth += if events[i] & 1 != 0 { 1 } else { -1 };
            i += 1;
        }
        prev = addr;
    }
    pieces
}
