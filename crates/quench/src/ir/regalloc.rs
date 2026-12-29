//! Generic 64-GPR hot-register cache and loop-register analyzer.
//!
//! Uses `u64` masks and fixed inline slot arrays (`MAX_CACHE_SLOTS = 16`) so zero heap
//! allocations occur during register allocation. Works uniformly across 16-GPR ARM32
//! (with pinned host registers) and 32+-GPR guests such as MIPS or PowerPC.

use crate::ir::{GuestReg, IrFunction, IrOp, MAX_GUEST_REGS};

/// Maximum number of simultaneous dynamic cache slots.
pub const MAX_CACHE_SLOTS: usize = 16;

type SpillSlot = (GuestReg, u8);
type VictimChoice = (usize, u8, Option<SpillSlot>);
type VictimCandidate = (usize, u32, u8, Option<SpillSlot>);

/// x86_64 pinned ARM32 GPR assignments.
const fn x64_pinned_arm32() -> [Option<u8>; MAX_GUEST_REGS] {
    let mut p = [None; MAX_GUEST_REGS];
    p[0] = Some(7); // r0 -> RDI
    p[1] = Some(6); // r1 -> RSI
    p[2] = Some(5); // r2 -> RBP
    p[3] = Some(13); // r3 -> R13
    p[4] = Some(9); // r4 -> R9
    p[13] = Some(8); // r13 (sp) -> R8
    p
}

/// x86_64 pinned PPC32 ABI GPR assignments (same 6 host registers as ARM32).
const fn x64_pinned_ppc32() -> [Option<u8>; MAX_GUEST_REGS] {
    let mut p = [None; MAX_GUEST_REGS];
    p[3] = Some(7); // r3 -> RDI
    p[4] = Some(6); // r4 -> RSI
    p[5] = Some(5); // r5 -> RBP
    p[6] = Some(13); // r6 -> R13
    p[1] = Some(8); // r1 (sp) -> R8
    p[33] = Some(9); // lr -> R9
    p
}

/// AArch64 pinned ARM32 GPR assignments.
const fn a64_pinned_arm32() -> [Option<u8>; MAX_GUEST_REGS] {
    let mut p = [None; MAX_GUEST_REGS];
    let mut i = 0;
    while i < 16 {
        p[i] = Some(i as u8);
        i += 1;
    }
    p
}

/// Dynamic scratch GPR pool for x86_64 ARM32 (`R10`, `R11`, `RDX`, `RCX`).
pub const X64_DYNAMIC_ARM32: &[u8] = &[10, 11, 2, 1];

/// Dynamic scratch GPR pool for AArch64 ARM32 (`x25`, `x26`, `x27`; never `x18`).
pub const A64_DYNAMIC_ARM32: &[u8] = &[25, 26, 27];

/// Dynamic host GPR pool for generic 32+-GPR guests on x86_64.
pub const X64_DYNAMIC_GENERIC32: &[u8] = &[7, 6, 5, 13, 9, 8, 10, 11, 2, 1];

/// Dynamic host GPR pool for generic 32+-GPR guests on AArch64 (`x0..x15`; never `x18`).
pub const A64_DYNAMIC_GENERIC32: &[u8] =
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Target-specific pinned map and dynamic host register pool.
#[derive(Debug, Clone, Copy)]
pub struct RegCacheConfig {
    pub pinned: [Option<u8>; MAX_GUEST_REGS],
    pub dynamic_pool: &'static [u8],
}

impl RegCacheConfig {
    /// ARM32 configuration using Quench's pinned x86_64 ABI registers.
    pub const fn x86_64_arm32() -> Self {
        Self {
            pinned: x64_pinned_arm32(),
            dynamic_pool: X64_DYNAMIC_ARM32,
        }
    }

    /// ARM32 configuration using Quench's pinned AArch64 ABI registers (`r0..r15 -> w0..w15`).
    pub const fn aarch64_arm32() -> Self {
        Self {
            pinned: a64_pinned_arm32(),
            dynamic_pool: A64_DYNAMIC_ARM32,
        }
    }

    /// Generic 32+-GPR configuration for x86_64 (all 10 GPRs dynamically cached).
    pub const fn x86_64_generic32() -> Self {
        Self {
            pinned: [None; MAX_GUEST_REGS],
            dynamic_pool: X64_DYNAMIC_GENERIC32,
        }
    }

    /// Generic 32+-GPR configuration for AArch64 (16 dynamic GPRs; excludes `x18`).
    pub const fn aarch64_generic32() -> Self {
        Self {
            pinned: [None; MAX_GUEST_REGS],
            dynamic_pool: A64_DYNAMIC_GENERIC32,
        }
    }

    /// PPC32 configuration for x86_64 (6 hottest ABI GPRs pinned, matching ARM32's pool).
    pub const fn x86_64_ppc32() -> Self {
        Self {
            pinned: x64_pinned_ppc32(),
            dynamic_pool: X64_DYNAMIC_ARM32,
        }
    }

    /// PPC32 configuration for AArch64 (dynamic GPR cache, zero ARM32 pins).
    pub const fn aarch64_ppc32() -> Self {
        Self::aarch64_generic32()
    }
}

/// Active dynamic register-cache slot mapping one guest GPR to one host GPR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheSlot {
    pub guest: GuestReg,
    pub host: u8,
    pub dirty: bool,
    pub locked: bool,
    pub last_use: u32,
}

/// Outcome of requesting a host register for a guest GPR read or write.
///
/// On [`CacheAction::Load`] returned by [`HotRegCache::access_write`], the caller only needs
/// to perform `spill` (if `Some`) and may overwrite `host` without loading `guest` from memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheAction {
    Hit { host: u8 },
    Load { host: u8, guest: GuestReg, spill: Option<(GuestReg, u8)> },
}

/// Reusable scratch arrays for [`analyze_loop_hot_regs`].
#[derive(Debug, Clone)]
pub struct RegAllocScratch {
    pub freq: [u32; MAX_GUEST_REGS],
    pub reads: u64,
    pub writes: u64,
}

impl Default for RegAllocScratch {
    fn default() -> Self {
        Self {
            freq: [0; MAX_GUEST_REGS],
            reads: 0,
            writes: 0,
        }
    }
}

impl RegAllocScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.freq = [0; MAX_GUEST_REGS];
        self.reads = 0;
        self.writes = 0;
    }
}

/// Fixed-capacity LRU dynamic register cache backed by `u64` guest masks and `u32` host masks.
pub struct HotRegCache {
    config: RegCacheConfig,
    slots: [Option<CacheSlot>; MAX_CACHE_SLOTS],
    clock: u32,
    resident_mask: u64,
    dirty_mask: u64,
    host_used_mask: u32,
}

impl HotRegCache {
    pub fn new(config: RegCacheConfig) -> Self {
        Self {
            config,
            slots: [None; MAX_CACHE_SLOTS],
            clock: 0,
            resident_mask: 0,
            dirty_mask: 0,
            host_used_mask: 0,
        }
    }

    #[inline]
    pub fn config(&self) -> &RegCacheConfig {
        &self.config
    }

    #[inline]
    pub fn reset(&mut self) {
        self.clock = 0;
        if self.resident_mask == 0 {
            return;
        }
        self.slots = [None; MAX_CACHE_SLOTS];
        self.resident_mask = 0;
        self.dirty_mask = 0;
        self.host_used_mask = 0;
    }

    #[inline]
    pub fn pinned_host(&self, guest: GuestReg) -> Option<u8> {
        if guest.is_valid() {
            self.config.pinned[guest.index()]
        } else {
            None
        }
    }

    /// Returns the resident host register for `guest` (pinned first, then dynamic cache).
    #[inline]
    pub fn lookup(&self, guest: GuestReg) -> Option<u8> {
        if !guest.is_valid() {
            return None;
        }
        if let Some(h) = self.config.pinned[guest.index()] {
            return Some(h);
        }
        if (self.resident_mask & guest.bit()) == 0 {
            return None;
        }
        self.slots
            .iter()
            .flatten()
            .find(|s| s.guest == guest)
            .map(|s| s.host)
    }

    #[inline]
    pub fn is_dirty(&self, guest: GuestReg) -> bool {
        guest.is_valid() && (self.dirty_mask & guest.bit()) != 0
    }

    #[inline]
    pub fn resident_mask(&self) -> u64 {
        self.resident_mask
    }

    #[inline]
    pub fn dirty_mask(&self) -> u64 {
        self.dirty_mask
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    fn tick(&mut self) -> u32 {
        if self.clock == u32::MAX {
            // Re-compact timestamps monotonically in-place on the rare wraparound.
            let mut ranked = [(u32::MAX, MAX_CACHE_SLOTS); MAX_CACHE_SLOTS];
            let mut count = 0usize;
            for (idx, slot) in self.slots.iter().enumerate() {
                if let Some(s) = slot {
                    ranked[count] = (s.last_use, idx);
                    count += 1;
                }
            }
            ranked[..count].sort_unstable_by_key(|&(t, _)| t);
            for (order, &(_, idx)) in ranked[..count].iter().enumerate() {
                if let Some(s) = &mut self.slots[idx] {
                    s.last_use = order as u32 + 1;
                }
            }
            self.clock = count as u32;
        }
        self.clock += 1;
        self.clock
    }

    fn find_slot_by_guest(&self, guest: GuestReg) -> Option<usize> {
        if (self.resident_mask & guest.bit()) == 0 {
            return None;
        }
        self.slots
            .iter()
            .position(|s| matches!(s, Some(slot) if slot.guest == guest))
    }

    fn find_slot_by_host(&self, host: u8) -> Option<usize> {
        if host >= 32 || (self.host_used_mask & (1u32 << host)) == 0 {
            return None;
        }
        self.slots
            .iter()
            .position(|s| matches!(s, Some(slot) if slot.host == host))
    }

    fn pick_victim_or_free(&self, avoid_host_mask: u32) -> Option<VictimChoice> {
        // 1. Prefer an unused host register in `dynamic_pool` not blocked by `avoid_host_mask`.
        if let Some(free_idx) = self.slots.iter().position(|s| s.is_none()) {
            for &h in self.config.dynamic_pool {
                if h >= 32 {
                    continue;
                }
                let bit = 1u32 << h;
                if (avoid_host_mask & bit) == 0 && (self.host_used_mask & bit) == 0 {
                    return Some((free_idx, h, None));
                }
            }
        }

        // 2. Otherwise evict the LRU unlocked slot whose host is not in `avoid_host_mask`.
        let mut best: Option<VictimCandidate> = None;
        for (idx, entry) in self.slots.iter().enumerate() {
            let Some(slot) = entry else {
                continue;
            };
            if slot.locked || slot.host >= 32 || (avoid_host_mask & (1u32 << slot.host)) != 0 {
                continue;
            }
            if best.is_none_or(|(_, best_t, _, _)| slot.last_use < best_t) {
                let spill = slot.dirty.then_some((slot.guest, slot.host));
                best = Some((idx, slot.last_use, slot.host, spill));
            }
        }
        best.map(|(idx, _, host, spill)| (idx, host, spill))
    }

    fn access(&mut self, guest: GuestReg, avoid_host_mask: u32, is_write: bool) -> CacheAction {
        assert!(guest.is_valid(), "invalid guest register {}", guest.0);
        if let Some(h) = self.config.pinned[guest.index()] {
            return CacheAction::Hit { host: h };
        }

        let now = self.tick();
        if let Some(idx) = self.find_slot_by_guest(guest) {
            let slot = self.slots[idx].as_mut().unwrap();
            let host = slot.host;
            slot.last_use = now;
            if is_write {
                slot.dirty = true;
                self.dirty_mask |= guest.bit();
            }
            return CacheAction::Hit { host };
        }

        let (idx, host, spill) = self
            .pick_victim_or_free(avoid_host_mask)
            .expect("no unlocked, non-avoided host register available in dynamic pool");

        if let Some(old) = self.slots[idx].take() {
            self.resident_mask &= !old.guest.bit();
            self.dirty_mask &= !old.guest.bit();
            if old.host < 32 {
                self.host_used_mask &= !(1u32 << old.host);
            }
        }

        self.slots[idx] = Some(CacheSlot {
            guest,
            host,
            dirty: is_write,
            locked: false,
            last_use: now,
        });
        self.resident_mask |= guest.bit();
        if is_write {
            self.dirty_mask |= guest.bit();
        }
        self.host_used_mask |= 1u32 << host;

        CacheAction::Load { host, guest, spill }
    }

    /// Requests a host register holding `guest` for reading.
    #[inline]
    pub fn access_read(&mut self, guest: GuestReg, avoid_host_mask: u32) -> CacheAction {
        self.access(guest, avoid_host_mask, false)
    }

    /// Requests a host register for overwriting `guest` (marks dirty; caller skips loading `guest`).
    #[inline]
    pub fn access_write(&mut self, guest: GuestReg, avoid_host_mask: u32) -> CacheAction {
        self.access(guest, avoid_host_mask, true)
    }

    /// Evicts the slot occupying `host`, returning `(guest, host)` if it was dirty.
    pub fn evict_host(&mut self, host: u8) -> Option<(GuestReg, u8)> {
        let idx = self.find_slot_by_host(host)?;
        let slot = self.slots[idx].unwrap();
        assert!(!slot.locked, "cannot evict locked host register {host}");
        self.slots[idx] = None;
        self.resident_mask &= !slot.guest.bit();
        self.dirty_mask &= !slot.guest.bit();
        self.host_used_mask &= !(1u32 << host);
        slot.dirty.then_some((slot.guest, host))
    }

    /// Writes back dirty slots whose host is in `host_mask` and marks them clean while
    /// keeping them resident.
    pub fn spill_mask(&mut self, host_mask: u32, out: &mut [(GuestReg, u8); MAX_CACHE_SLOTS]) -> usize {
        let mut n = 0usize;
        for slot in self.slots.iter_mut().flatten() {
            if slot.host < 32 && (host_mask & (1u32 << slot.host)) != 0 && slot.dirty {
                out[n] = (slot.guest, slot.host);
                n += 1;
                slot.dirty = false;
                self.dirty_mask &= !slot.guest.bit();
            }
        }
        n
    }

    /// Spills and clears all unlocked slots while leaving locked loop-hot slots intact.
    pub fn flush_dirty_unlocked(&mut self, out: &mut [(GuestReg, u8); MAX_CACHE_SLOTS]) -> usize {
        if self.resident_mask == 0 {
            return 0;
        }
        let mut n = 0usize;
        for entry in &mut self.slots {
            let Some(slot) = *entry else {
                continue;
            };
            if slot.locked {
                continue;
            }
            if slot.dirty {
                out[n] = (slot.guest, slot.host);
                n += 1;
            }
            self.resident_mask &= !slot.guest.bit();
            self.dirty_mask &= !slot.guest.bit();
            if slot.host < 32 {
                self.host_used_mask &= !(1u32 << slot.host);
            }
            *entry = None;
        }
        n
    }

    /// Spills all dirty slots (including locked ones) and empties the dynamic cache.
    pub fn flush_all(&mut self, out: &mut [(GuestReg, u8); MAX_CACHE_SLOTS]) -> usize {
        if self.resident_mask == 0 {
            return 0;
        }
        let mut n = 0usize;
        for entry in &mut self.slots {
            if let Some(slot) = entry.take() {
                if slot.dirty {
                    out[n] = (slot.guest, slot.host);
                    n += 1;
                }
            }
        }
        self.resident_mask = 0;
        self.dirty_mask = 0;
        self.host_used_mask = 0;
        n
    }

    /// Spills dirty slots whose host is in `host_mask` and removes them from the cache.
    pub fn invalidate_volatile(
        &mut self,
        host_mask: u32,
        out: &mut [(GuestReg, u8); MAX_CACHE_SLOTS],
    ) -> usize {
        let mut n = 0usize;
        for entry in &mut self.slots {
            let Some(slot) = *entry else {
                continue;
            };
            if slot.host >= 32 || (host_mask & (1u32 << slot.host)) == 0 {
                continue;
            }
            assert!(
                !slot.locked,
                "cannot invalidate locked host register {}",
                slot.host
            );
            if slot.dirty {
                out[n] = (slot.guest, slot.host);
                n += 1;
            }
            self.resident_mask &= !slot.guest.bit();
            self.dirty_mask &= !slot.guest.bit();
            self.host_used_mask &= !(1u32 << slot.host);
            *entry = None;
        }
        n
    }

    /// Locks up to the available non-avoided dynamic pool registers for `guests`
    /// (typically hot unpinned GPRs inside a single-header loop).
    ///
    /// Call on a clean/flushed cache so locking cannot discard dirty resident values.
    pub fn lock_hot_regs(&mut self, guests: &[GuestReg], avoid_host_mask: u32) {
        for &guest in guests {
            if !guest.is_valid() || self.config.pinned[guest.index()].is_some() {
                continue;
            }
            if let Some(idx) = self.find_slot_by_guest(guest) {
                let slot = self.slots[idx].as_mut().unwrap();
                if slot.host < 32 && (avoid_host_mask & (1u32 << slot.host)) == 0 {
                    slot.locked = true;
                }
                continue;
            }
            let Some((idx, host, spill)) = self.pick_victim_or_free(avoid_host_mask) else {
                break;
            };
            assert!(
                spill.is_none(),
                "flush cache before calling lock_hot_regs"
            );
            if let Some(old) = self.slots[idx].take() {
                self.resident_mask &= !old.guest.bit();
                self.dirty_mask &= !old.guest.bit();
                if old.host < 32 {
                    self.host_used_mask &= !(1u32 << old.host);
                }
            }
            let now = self.tick();
            self.slots[idx] = Some(CacheSlot {
                guest,
                host,
                dirty: false,
                locked: true,
                last_use: now,
            });
            self.resident_mask |= guest.bit();
            self.host_used_mask |= 1u32 << host;
        }
    }
}

/// Identifies the hottest unpinned guest GPRs inside a clean single-header loop body.
///
/// Clears `out` and leaves it empty if the loop contains calls, indirect jumps, returns,
/// SVC/interpret/helper ops, or if no dynamic host registers remain after masking out
/// `clobbered_host_mask`.
#[allow(clippy::too_many_arguments)]
pub fn analyze_loop_hot_regs(
    func: &IrFunction,
    header_block: u32,
    body_blocks: &[u32],
    config: &RegCacheConfig,
    clobbered_host_mask: u32,
    max_regs: usize,
    scratch: &mut RegAllocScratch,
    out: &mut Vec<GuestReg>,
) {
    out.clear();
    scratch.clear();

    let mut seen_hosts = 0u32;
    let mut avail_hosts = 0usize;
    for &h in config.dynamic_pool {
        if h >= 32 {
            continue;
        }
        let bit = 1u32 << h;
        if (clobbered_host_mask & bit) == 0 && (seen_hosts & bit) == 0 {
            seen_hosts |= bit;
            avail_hosts += 1;
        }
    }
    let limit = max_regs.min(avail_hosts).min(MAX_CACHE_SLOTS);
    if limit == 0 {
        return;
    }

    let mut scan_block = |b_id: u32| -> bool {
        let Some(b) = func.blocks.get(b_id as usize) else {
            return false;
        };
        let start = b.op_start as usize;
        let end = start + b.op_len as usize;
        for &op in &func.ops[start..end] {
            match op {
                IrOp::CallDirect { .. }
                | IrOp::CallIndirect { .. }
                | IrOp::TailJumpDirect { .. }
                | IrOp::JumpIndirect { .. }
                | IrOp::ResetJumpIndirect { .. }
                | IrOp::Yield { .. }
                | IrOp::Return { .. }
                | IrOp::Svc { .. }
                | IrOp::Interpret { .. }
                | IrOp::ArmMediaParallel { .. }
                | IrOp::ArmVfpVectorGuard { .. }
                | IrOp::ArmVfpToInt { .. }
                | IrOp::PpcHelper { .. } => return false,
                IrOp::ReadGuestGpr { reg, .. }
                    if reg.is_valid() && config.pinned[reg.index()].is_none() =>
                {
                    scratch.freq[reg.index()] = scratch.freq[reg.index()].saturating_add(1);
                    scratch.reads |= reg.bit();
                }
                IrOp::WriteGuestGpr { reg, .. }
                    if reg.is_valid() && config.pinned[reg.index()].is_none() =>
                {
                    scratch.freq[reg.index()] = scratch.freq[reg.index()].saturating_add(1);
                    scratch.writes |= reg.bit();
                }
                _ => {}
            }
        }
        true
    };

    if !body_blocks.contains(&header_block) && !scan_block(header_block) {
        return;
    }
    for &b_id in body_blocks {
        if !scan_block(b_id) {
            return;
        }
    }

    let mut candidates = [0u8; MAX_GUEST_REGS];
    let mut count = 0usize;
    for g in 0..MAX_GUEST_REGS {
        if scratch.freq[g] > 0 {
            candidates[count] = g as u8;
            count += 1;
        }
    }
    candidates[..count].sort_unstable_by(|&a, &b| {
        scratch.freq[b as usize]
            .cmp(&scratch.freq[a as usize])
            .then_with(|| a.cmp(&b))
    });
    for &g in candidates[..count].iter().take(limit) {
        out.push(GuestReg(g));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AluOp, FlagMask, IrCond, IrWidth};

    #[test]
    fn arm32_presets_exclude_x18_and_match_abi() {
        let x64 = RegCacheConfig::x86_64_arm32();
        assert_eq!(x64.pinned[0], Some(7));
        assert_eq!(x64.pinned[1], Some(6));
        assert_eq!(x64.pinned[2], Some(5));
        assert_eq!(x64.pinned[3], Some(13));
        assert_eq!(x64.pinned[4], Some(9));
        assert_eq!(x64.pinned[13], Some(8));
        assert_eq!(x64.dynamic_pool, &[10, 11, 2, 1]);

        let a64 = RegCacheConfig::aarch64_arm32();
        assert_eq!(a64.pinned[15], Some(15));
        assert!(!a64.dynamic_pool.contains(&18));
        assert!(!RegCacheConfig::aarch64_generic32().dynamic_pool.contains(&18));

        let ppc_x64 = RegCacheConfig::x86_64_ppc32();
        assert_eq!(ppc_x64.pinned[3], Some(7));
        assert_eq!(ppc_x64.pinned[4], Some(6));
        assert_eq!(ppc_x64.pinned[5], Some(5));
        assert_eq!(ppc_x64.pinned[6], Some(13));
        assert_eq!(ppc_x64.pinned[1], Some(8));
        assert_eq!(ppc_x64.pinned[33], Some(9));
        assert_eq!(ppc_x64.dynamic_pool, &[10, 11, 2, 1]);
    }

    #[test]
    fn mips32_lru_dirty_spill_and_avoid_mask() {
        let mut cache = HotRegCache::new(RegCacheConfig::x86_64_generic32());
        let mut hits = 0usize;
        let mut loads = 0usize;
        let mut spills = 0usize;

        // Avoid RCX (1), RAX (0), RDX (2) across a 32-GPR hot working set.
        let avoid = (1u32 << 0) | (1u32 << 1) | (1u32 << 2);

        // Warm 8 registers (all fit in the 8 remaining pool regs: 7,6,5,13,9,8,10,11).
        for g in 1u8..=8 {
            match cache.access_write(GuestReg(g), avoid) {
                CacheAction::Load { host, spill, .. } => {
                    assert_eq!(avoid & (1u32 << host), 0);
                    assert!(spill.is_none());
                    loads += 1;
                }
                CacheAction::Hit { .. } => hits += 1,
            }
        }
        assert_eq!(loads, 8);
        assert_eq!(hits, 0);

        // Re-access those 8 -> 100% cache hits.
        for g in 1u8..=8 {
            match cache.access_read(GuestReg(g), avoid) {
                CacheAction::Hit { host } => {
                    assert_eq!(avoid & (1u32 << host), 0);
                    hits += 1;
                }
                CacheAction::Load { .. } => panic!("expected hit for r{g}"),
            }
        }
        assert_eq!(hits, 8);

        // Touch r9..r12 -> LRU evicts dirty r1..r4 and reports spills.
        for g in 9u8..=12 {
            match cache.access_read(GuestReg(g), avoid) {
                CacheAction::Load { host, spill, .. } => {
                    assert_eq!(avoid & (1u32 << host), 0);
                    let (evicted, _) = spill.expect("expected dirty spill");
                    assert_eq!(evicted, GuestReg(g - 8));
                    spills += 1;
                }
                CacheAction::Hit { .. } => panic!("expected eviction for r{g}"),
            }
        }
        assert_eq!(spills, 4);

        // Flush remaining dirty slots (r5..r8).
        let mut out = [(GuestReg(0), 0u8); MAX_CACHE_SLOTS];
        let n = cache.flush_all(&mut out);
        assert_eq!(n, 4);
        assert_eq!(cache.resident_mask(), 0);
        assert_eq!(cache.dirty_mask(), 0);
    }

    #[test]
    fn evict_spill_invalidate_and_lock() {
        let mut cache = HotRegCache::new(RegCacheConfig::x86_64_arm32());
        let mut out = [(GuestReg(0), 0u8); MAX_CACHE_SLOTS];

        cache.lock_hot_regs(&[GuestReg(5), GuestReg(6)], (1u32 << 1) | (1u32 << 2));
        // Locked regs occupy R10 (10) and R11 (11).
        assert_eq!(cache.lookup(GuestReg(5)), Some(10));
        assert_eq!(cache.lookup(GuestReg(6)), Some(11));

        // Access r7 (unlocked) avoiding RCX/RDX -> no slot left! Should work when RCX/RDX allowed.
        let act = cache.access_write(GuestReg(7), 0);
        assert!(matches!(act, CacheAction::Load { host: 2, guest: GuestReg(7), spill: None }));

        // `spill_mask` marks clean without evicting.
        let n = cache.spill_mask(1u32 << 2, &mut out);
        assert_eq!(n, 1);
        assert_eq!(out[0], (GuestReg(7), 2));
        assert_eq!(cache.lookup(GuestReg(7)), Some(2));
        assert!(!cache.is_dirty(GuestReg(7)));

        // Re-dirty r7, then `invalidate_volatile` spills & removes it while preserving locked regs.
        assert_eq!(cache.access_write(GuestReg(7), 0), CacheAction::Hit { host: 2 });
        let n = cache.invalidate_volatile(1u32 << 2, &mut out);
        assert_eq!(n, 1);
        assert_eq!(cache.lookup(GuestReg(7)), None);
        assert_eq!(cache.lookup(GuestReg(5)), Some(10));
        assert_eq!(cache.lookup(GuestReg(6)), Some(11));
    }

    #[test]
    fn analyze_loop_hot_regs_ranks_and_bails_on_calls() {
        let mut func = IrFunction::new();
        let b = func.begin_block(0x8000, false);
        let v0 = func.alloc_vreg();
        let v1 = func.alloc_vreg();
        let v2 = func.alloc_vreg();
        for _ in 0..3 {
            func.push_op(IrOp::ReadGuestGpr { dst: v0, reg: GuestReg(7) });
        }
        func.push_op(IrOp::ReadGuestGpr { dst: v1, reg: GuestReg(5) });
        func.push_op(IrOp::WriteGuestGpr { reg: GuestReg(5), src: v1 });
        func.push_op(IrOp::ReadGuestGpr { dst: v2, reg: GuestReg(0) }); // pinned on x64_arm32
        func.push_op(IrOp::AluImm {
            dst: v1,
            op: AluOp::Sub,
            lhs: v1,
            imm: 1,
            width: IrWidth::W32,
            set_flags: FlagMask::NZCV,
        });
        func.push_op(IrOp::BranchCond { cond: IrCond::Ne, target_block: b, fallthrough_block: 1 });
        func.end_block(b);
        let b1 = func.begin_block(0x8020, false);
        let lr = func.alloc_vreg();
        func.push_op(IrOp::ReadGuestGpr { dst: lr, reg: GuestReg(14) });
        func.push_op(IrOp::Return { target: lr });
        func.end_block(b1);

        let cfg = RegCacheConfig::x86_64_arm32();
        let mut sc = RegAllocScratch::new();
        let mut out = Vec::new();
        analyze_loop_hot_regs(&func, b, &[b], &cfg, (1u32 << 1) | (1u32 << 2), 4, &mut sc, &mut out);
        assert_eq!(out, vec![GuestReg(7), GuestReg(5)]);

        // Fully clobbered pool -> empty.
        analyze_loop_hot_regs(&func, b, &[b], &cfg, u32::MAX, 4, &mut sc, &mut out);
        assert!(out.is_empty());

        // Loop containing a call -> empty.
        let b_call = func.begin_block(0x9000, false);
        func.push_op(IrOp::ReadGuestGpr { dst: v0, reg: GuestReg(7) });
        func.push_op(IrOp::CallDirect {
            target_key: 0xA000,
            link_pc: 0x9004,
            caller_thumb: false,
            callee_thumb: false,
            callee_kills_flags: false,
        });
        func.push_op(IrOp::BranchCond { cond: IrCond::Ne, target_block: b_call, fallthrough_block: b1 });
        func.end_block(b_call);
        analyze_loop_hot_regs(&func, b_call, &[b_call], &cfg, 0, 4, &mut sc, &mut out);
        assert!(out.is_empty());
    }
}
