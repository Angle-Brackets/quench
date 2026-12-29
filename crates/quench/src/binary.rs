//! Console-agnostic binary layout, segment representation, code hashing, and
//! origin tracking tables for staleness detection (mods, cheats, overlays).

use std::collections::BTreeSet;

/// Sentinel owner index indicating an entry is served by a native override
/// rather than a guest-origin-tracked compiled function.
pub const NO_ORIGIN: u32 = u32::MAX;

/// 64-bit FNV-1a streaming hasher for guest code segments and origin pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeHash(u64);

impl Default for CodeHash {
    fn default() -> Self {
        Self(0xCBF2_9CE4_8422_2325)
    }
}

impl CodeHash {
    /// Feeds `bytes` into the FNV-1a hash state.
    #[inline]
    pub fn add(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &byte in bytes {
            h = (h ^ byte as u64).wrapping_mul(0x0100_0000_01B3);
        }
        self.0 = h;
    }

    /// Returns the current 64-bit hash value.
    #[inline]
    pub fn value(&self) -> u64 {
        self.0
    }

    /// Convenience helper to hash a contiguous byte slice in one call.
    #[inline]
    pub fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h = Self::default();
        h.add(bytes);
        h.value()
    }
}

/// A non-overlapping guest code byte range and its original FNV-1a hash.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub start: u32,
    pub end: u32,
    pub hash: u64,
}

/// A half-open range `[first, end)` of indices into [`OriginData::pieces`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    pub first: u32,
    pub end: u32,
}

/// Maps a compiled function to its slice of [`Run`] entries in [`OriginData::runs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuncOrigin {
    pub first: u32,
    pub count: u32,
    pub start: u32,
}

/// Serialized origin tables for `LoadedModule::check()` staleness detection.
#[derive(Clone, Default)]
pub struct OriginData {
    pub pieces: Vec<Piece>,
    pub functions: Vec<FuncOrigin>,
    pub runs: Vec<Run>,
    pub owners: Vec<u32>,
}

/// Descriptor for a contiguous segment inside a raw binary blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentDesc {
    pub base: u32,
    pub file_offset: usize,
    pub size: usize,
}

/// Console-agnostic memory layout describing a guest executable blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryLayout {
    pub entry: u32,
    pub text: SegmentDesc,
    pub rodata: Option<SegmentDesc>,
    pub data: Option<SegmentDesc>,
}

impl BinaryLayout {
    /// Computes the FNV-1a hash of the `.text` segment directly from `raw`
    /// without allocating copies of `.text`, `.rodata`, or `.data`.
    pub fn text_hash(&self, raw: &[u8]) -> u64 {
        let slice = self
            .text
            .file_offset
            .checked_add(self.text.size)
            .and_then(|end| raw.get(self.text.file_offset..end))
            .unwrap_or_default();
        CodeHash::hash_bytes(slice)
    }

    /// Slices `raw` into owned [`Segment`] buffers forming a [`BinaryImage`].
    pub fn slice_image(&self, raw: &[u8]) -> BinaryImage {
        let slice = |desc: SegmentDesc| {
            let bytes = desc
                .file_offset
                .checked_add(desc.size)
                .and_then(|end| raw.get(desc.file_offset..end))
                .unwrap_or_default()
                .to_vec();
            Segment { base: desc.base, bytes }
        };
        let empty = Segment::empty(0);
        BinaryImage {
            entry: self.entry,
            text: slice(self.text),
            rodata: self.rodata.map_or_else(|| empty.clone(), slice),
            data: self.data.map_or(empty, slice),
        }
    }
}

/// A mapped guest memory segment with its virtual base address and raw bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub base: u32,
    pub bytes: Vec<u8>,
}

impl Segment {
    /// Creates a new segment at `base` holding `bytes`.
    pub fn new(base: u32, bytes: Vec<u8>) -> Self {
        Self { base, bytes }
    }

    /// Creates an empty segment anchored at `base`.
    pub fn empty(base: u32) -> Self {
        Self { base, bytes: Vec::new() }
    }

    /// Exclusive end address (saturating at `u32::MAX` to avoid wraparound).
    #[inline]
    pub fn end(&self) -> u32 {
        (self.base as u64)
            .saturating_add(self.bytes.len() as u64)
            .min(u32::MAX as u64) as u32
    }

    /// Returns `true` if `address` falls inside `[base, base + bytes.len())`
    /// without 32-bit wraparound.
    #[inline]
    pub fn contains(&self, address: u32) -> bool {
        address
            .checked_sub(self.base)
            .is_some_and(|off| (off as usize) < self.bytes.len())
    }

    #[inline]
    pub fn read8(&self, address: u32) -> Option<u8> {
        let offset = address.checked_sub(self.base)? as usize;
        self.bytes.get(offset).copied()
    }

    #[inline]
    pub fn read16(&self, address: u32) -> Option<u16> {
        let offset = address.checked_sub(self.base)? as usize;
        let end = offset.checked_add(2)?;
        let bytes = self.bytes.get(offset..end)?;
        Some(u16::from_le_bytes(bytes.try_into().unwrap()))
    }

    #[inline]
    pub fn read32(&self, address: u32) -> Option<u32> {
        let offset = address.checked_sub(self.base)? as usize;
        let end = offset.checked_add(4)?;
        let bytes = self.bytes.get(offset..end)?;
        Some(u32::from_le_bytes(bytes.try_into().unwrap()))
    }

    #[inline]
    pub fn read16_be(&self, address: u32) -> Option<u16> {
        let offset = address.checked_sub(self.base)? as usize;
        let end = offset.checked_add(2)?;
        let bytes = self.bytes.get(offset..end)?;
        Some(u16::from_be_bytes(bytes.try_into().unwrap()))
    }

    #[inline]
    pub fn read32_be(&self, address: u32) -> Option<u32> {
        let offset = address.checked_sub(self.base)? as usize;
        let end = offset.checked_add(4)?;
        let bytes = self.bytes.get(offset..end)?;
        Some(u32::from_be_bytes(bytes.try_into().unwrap()))
    }

    /// Computes the 64-bit FNV-1a hash of this segment's bytes.
    pub fn hash(&self) -> u64 {
        CodeHash::hash_bytes(&self.bytes)
    }

    /// Iterates aligned 32-bit little-endian words as `(guest_addr, value)` pairs.
    pub fn words(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, word)| {
                let off = u32::try_from(i).ok()?.checked_mul(4)?;
                let addr = self.base.checked_add(off)?;
                Some((addr, u32::from_le_bytes(*word)))
            })
    }
}

/// Owned guest executable image composed of `.text`, `.rodata`, and `.data` segments.
#[derive(Clone, Debug)]
pub struct BinaryImage {
    pub entry: u32,
    pub text: Segment,
    pub rodata: Segment,
    pub data: Segment,
}

impl BinaryImage {
    /// Creates a new image with only a `.text` segment.
    pub fn new(entry: u32, text: Segment) -> Self {
        Self {
            entry,
            text,
            rodata: Segment::empty(0),
            data: Segment::empty(0),
        }
    }

    pub fn with_rodata(mut self, rodata: Segment) -> Self {
        self.rodata = rodata;
        self
    }

    pub fn with_data(mut self, data: Segment) -> Self {
        self.data = data;
        self
    }

    /// Converts this image into a discovery [`Program`], seeding from `entry`,
    /// native `overrides`, explicit `hints`, and `.rodata`/`.data` code pointers.
    pub fn into_program(self, overrides: &[u32], hints: &[u32]) -> Program {
        let entry = std::iter::once((self.entry, SeedSource::Entry));
        let ovr = overrides.iter().map(|&a| (a, SeedSource::Override));
        let hnt = hints.iter().map(|&a| (a, SeedSource::Hint));
        let pointers = [&self.rodata, &self.data]
            .into_iter()
            .flat_map(Segment::words)
            .filter(|&(_, value)| self.text.contains(value & !1))
            .map(|(_, value)| (value, SeedSource::Pointer));
        let seeds = entry.chain(ovr).chain(hnt).chain(pointers).collect();
        Program {
            text: self.text,
            seeds,
            slots: None,
            yield_pcs: Vec::new(),
        }
    }
}

/// Origin of a discovered function entry seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SeedSource {
    Entry,
    Call,
    Pointer,
    Scan,
    Override,
    Hint,
}

/// Self-contained input to guest CFG discovery and compilation.
#[derive(Clone, Debug)]
pub struct Program {
    pub text: Segment,
    pub seeds: Vec<(u32, SeedSource)>,
    pub slots: Option<BTreeSet<u32>>,
    /// Optional aligned guest PCs where explicit branches (`b`/`bc`) exit with
    /// [`crate::EXIT_BUDGET`] so the host can fast-forward idle/wait loops.
    pub yield_pcs: Vec<u32>,
}

impl Program {
    pub fn new(text: Segment, seeds: Vec<(u32, SeedSource)>) -> Self {
        Self { text, seeds, slots: None, yield_pcs: Vec::new() }
    }

    /// Configures guest PCs where explicit branches yield back to the host
    /// with `EXIT_BUDGET` and `ctx.pc == target`.
    pub fn with_yield_pcs(mut self, pcs: impl Into<Vec<u32>>) -> Self {
        self.yield_pcs = pcs.into();
        self
    }
}
