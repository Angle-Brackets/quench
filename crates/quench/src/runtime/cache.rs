//! Position-independent `QUENCH01` binary cache serialization and hardened
//! streaming deserialization.

use std::io::{Read, Write};

use crate::arch::GuestArch;
use crate::backend::HostArch;
use crate::binary::{FuncOrigin, OriginData, Piece, Run, NO_ORIGIN};
use crate::runtime::exec_buf::{read_exact_staged, ExecBuffer};
use crate::runtime::{LoadedModule, MAX_OVERRIDES};

/// Magic signature identifying a Quench position-independent binary cache.
pub const CACHE_MAGIC: &[u8; 8] = b"QUENCH01";

/// Binary cache format version.
pub const FORMAT_VERSION: u32 = 1;

/// Cache flag indicating code was compiled for direct 4 GiB fastmem addressing.
pub const CACHE_FLAG_FASTMEM: u16 = 1 << 0;
/// Cache flag indicating fastmem guest addresses are masked (requires [`CACHE_FLAG_FASTMEM`]).
pub const CACHE_FLAG_FASTMEM_MASKED: u16 = 1 << 1;
/// Cache flag indicating cooperative cycle-budget checks were omitted.
pub const CACHE_FLAG_NO_BUDGET: u16 = 1 << 2;
/// Cache flag indicating indirect return-PC verification was omitted.
pub const CACHE_FLAG_NO_VERIFY_RET: u16 = 1 << 3;
/// Cache flag indicating per-function AOT entry stale checks were omitted.
pub const CACHE_FLAG_NO_STALE: u16 = 1 << 4;
/// Cache flag indicating PPC32 `x86_64` code uses hardware FMA3 instructions.
pub const CACHE_FLAG_X64_FMA3: u16 = 1 << 5;
/// Cache flag indicating PPC32 code checks `MSR.FP` before executing FP instructions.
pub const CACHE_FLAG_PPC_MSR_FP: u16 = 1 << 6;
/// Cache flag indicating unmasked fastmem code uses OS fault-handled slow-path stubs
/// (requires [`CACHE_FLAG_FASTMEM`] and forbids [`CACHE_FLAG_FASTMEM_MASKED`]).
pub const CACHE_FLAG_FASTMEM_FAULT: u16 = 1 << 7;
/// Bitmask of all recognized `QUENCH01` cache header flags.
pub const CACHE_FLAG_KNOWN_MASK: u16 = 0x00FF;

fn check_host_cpu_features(flags: u16) -> Result<(), String> {
    if (flags & CACHE_FLAG_X64_FMA3) != 0 {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("fma") {
            return Err("Quench image requires x86_64 FMA3 CPU support".to_owned());
        }
    }
    Ok(())
}

fn validate_cache_flags(flags: u16) -> Result<(), String> {
    if (flags & !CACHE_FLAG_KNOWN_MASK) != 0 {
        return Err(format!("unsupported Quench cache flags 0x{flags:04X}"));
    }
    if (flags & CACHE_FLAG_FASTMEM_MASKED) != 0 && (flags & CACHE_FLAG_FASTMEM) == 0 {
        return Err(format!(
            "invalid Quench cache flags 0x{flags:04X}: FASTMEM_MASKED requires FASTMEM"
        ));
    }
    if (flags & CACHE_FLAG_FASTMEM_FAULT) != 0 {
        if (flags & CACHE_FLAG_FASTMEM) == 0 {
            return Err(format!(
                "invalid Quench cache flags 0x{flags:04X}: FASTMEM_FAULT requires FASTMEM"
            ));
        }
        if (flags & CACHE_FLAG_FASTMEM_MASKED) != 0 {
            return Err(format!(
                "invalid Quench cache flags 0x{flags:04X}: FASTMEM_FAULT cannot be combined with FASTMEM_MASKED"
            ));
        }
    }
    Ok(())
}

/// Upper bound on serialized machine-code payload size when loading a cache (256 MiB).
pub const MAX_CACHE_CODE_BYTES: usize = 256 * 1024 * 1024;

/// Upper bound on serialized metadata tables size when loading a cache (64 MiB).
pub const MAX_CACHE_META_BYTES: usize = 64 * 1024 * 1024;

/// Upper bound on origin span size for `LoadedModule::check()` allocation safety (128 MiB).
pub(crate) const MAX_ORIGIN_SPAN_BYTES: u32 = 128 * 1024 * 1024;

/// Compiled position-independent native code image ready to serialize or load.
pub struct CompiledImage {
    pub guest_arch: GuestArch,
    pub host_arch: HostArch,
    pub flags: u16,
    pub fastmem_mask: Option<u32>,
    pub program_id: u64,
    pub text_hash: u64,
    pub enter_offset: u32,
    pub code: Vec<u8>,
    /// Sorted by `address` (`guest_pc | thumb`). `offset` is byte offset in `code`.
    pub entries: Vec<(u32, u32)>,
    pub origins: OriginData,
    /// Normalized override keys (`key(addr & !1, mode)`) indexed by override slot `0..MAX_OVERRIDES`.
    pub override_keys: Vec<u32>,
    /// Sorted `(fault_byte_off, cold_byte_off)` table for `MemoryMode::FaultFastmem` images.
    /// Serialized only when `CACHE_FLAG_FASTMEM_FAULT` is set.
    pub fault_entries: Vec<(u32, u32)>,
}

/// Parsed header of a `QUENCH01` cache file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheHeader {
    pub format_version: u32,
    pub guest_arch: GuestArch,
    pub host_arch: HostArch,
    pub flags: u16,
    pub program_id: u64,
    pub text_hash: u64,
    pub enter_offset: u32,
    pub code_bytes_len: u32,
    pub entry_count: u32,
    pub piece_count: u32,
    pub func_count: u32,
    pub run_count: u32,
    pub override_count: u32,
}

/// Validates compiled image metadata, alignment, and bounds before execution or loading.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_image_tables(
    host_arch: HostArch,
    enter_offset: u32,
    code_len: usize,
    entries: &[(u32, u32)],
    origins: &OriginData,
    override_keys: &[u32],
) -> Result<(), String> {
    if code_len == 0 || code_len > MAX_CACHE_CODE_BYTES {
        return Err(format!(
            "corrupt Quench image: code length {code_len} out of allowed range (1..={MAX_CACHE_CODE_BYTES})"
        ));
    }
    if (enter_offset as usize) >= code_len {
        return Err(format!(
            "corrupt Quench image: invalid enter_offset {enter_offset} for code length {code_len}"
        ));
    }
    if host_arch == HostArch::AArch64 {
        if !enter_offset.is_multiple_of(4) {
            return Err(format!(
                "corrupt Quench image: AArch64 enter_offset {enter_offset} is not 4-byte aligned"
            ));
        }
        if !code_len.is_multiple_of(4) {
            return Err(format!(
                "corrupt Quench image: AArch64 code length {code_len} is not 4-byte aligned"
            ));
        }
        if let Some(&(addr, off)) = entries.iter().find(|&&(_, off)| !off.is_multiple_of(4)) {
            return Err(format!(
                "corrupt Quench image: AArch64 entry 0x{addr:08X} offset {off} is not 4-byte aligned"
            ));
        }
    }
    if entries.len() != origins.owners.len() {
        return Err(format!(
            "corrupt Quench image: entries length ({}) != owners length ({})",
            entries.len(),
            origins.owners.len()
        ));
    }
    if entries.windows(2).any(|w| w[0].0 >= w[1].0) {
        return Err("corrupt Quench image: entry table is not strictly sorted".to_owned());
    }
    if let Some(&(addr, off)) = entries.iter().find(|&&(_, off)| (off as usize) >= code_len) {
        return Err(format!(
            "corrupt Quench image: entry 0x{addr:08X} offset {off} out of bounds ({code_len})"
        ));
    }
    let n_funcs = origins.functions.len();
    let n_runs = origins.runs.len();
    let n_pieces = origins.pieces.len();
    if origins
        .owners
        .iter()
        .any(|&owner| owner != NO_ORIGIN && (owner as usize) >= n_funcs)
    {
        return Err("corrupt Quench image: owner index out of bounds".to_owned());
    }
    if let (Some(first), Some(last)) = (origins.pieces.first(), origins.pieces.last()) {
        if origins.pieces.iter().any(|p| p.start > p.end)
            || origins.pieces.windows(2).any(|w| w[0].end > w[1].start)
        {
            return Err("corrupt Quench image: origin piece ranges invalid or unsorted".to_owned());
        }
        let span = last
            .end
            .checked_sub(first.start)
            .ok_or_else(|| "corrupt Quench image: origin span underflow".to_owned())?;
        if span > MAX_ORIGIN_SPAN_BYTES {
            return Err(format!(
                "corrupt Quench image: origin span {span} exceeds 128 MiB"
            ));
        }
    }
    if origins
        .functions
        .iter()
        .any(|f| f.first.checked_add(f.count).is_none_or(|end| end as usize > n_runs))
    {
        return Err("corrupt Quench image: function run range out of bounds".to_owned());
    }
    if origins
        .runs
        .iter()
        .any(|r| r.first > r.end || (r.end as usize) > n_pieces)
    {
        return Err("corrupt Quench image: origin run piece index out of bounds".to_owned());
    }
    if override_keys.len() > MAX_OVERRIDES {
        return Err(format!(
            "corrupt Quench image: override count {} exceeds MAX_OVERRIDES ({MAX_OVERRIDES})",
            override_keys.len()
        ));
    }
    for i in 0..override_keys.len() {
        if override_keys[i + 1..].contains(&override_keys[i]) {
            return Err(format!(
                "corrupt Quench image: duplicate override key 0x{:08X}",
                override_keys[i]
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_fault_table(
    host_arch: HostArch,
    code_len: usize,
    fault_entries: &[(u32, u32)],
) -> Result<(), String> {
    if fault_entries.windows(2).any(|w| w[0].0 >= w[1].0) {
        return Err("corrupt Quench image: fault table is not strictly sorted".to_owned());
    }
    for &(fault_off, cold_off) in fault_entries {
        if (fault_off as usize) >= code_len || (cold_off as usize) >= code_len {
            return Err(format!(
                "corrupt Quench image: fault entry (0x{fault_off:X}, 0x{cold_off:X}) out of bounds ({code_len})"
            ));
        }
        if fault_off == cold_off {
            return Err(format!(
                "corrupt Quench image: fault entry (0x{fault_off:X}, 0x{cold_off:X}) loops to itself"
            ));
        }
        if host_arch == HostArch::AArch64
            && (!fault_off.is_multiple_of(4) || !cold_off.is_multiple_of(4))
        {
            return Err(format!(
                "corrupt Quench image: AArch64 fault entry (0x{fault_off:X}, 0x{cold_off:X}) is not 4-byte aligned"
            ));
        }
    }
    let mut cold_offs: Vec<u32> = fault_entries.iter().map(|&(_, c)| c).collect();
    cold_offs.sort_unstable();
    if cold_offs.windows(2).any(|w| w[0] == w[1]) {
        return Err("corrupt Quench image: duplicate cold_off in fault table".to_owned());
    }
    Ok(())
}

impl CompiledImage {
    #[inline]
    pub fn code_bytes(&self) -> &[u8] {
        &self.code
    }

    /// Serializes this compiled image into the `QUENCH01` binary cache format.
    pub fn write_to(&self, mut w: impl Write) -> std::io::Result<()> {
        debug_assert_eq!(self.entries.len(), self.origins.owners.len());
        if self.entries.len() != self.origins.owners.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "entries length does not match origins.owners length",
            ));
        }
        if self.override_keys.len() > MAX_OVERRIDES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "override_keys length exceeds MAX_OVERRIDES",
            ));
        }
        for i in 0..self.override_keys.len() {
            if self.override_keys[i + 1..].contains(&self.override_keys[i]) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "override_keys contains duplicate keys",
                ));
            }
        }
        let code_len = u32::try_from(self.code.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "code size exceeds u32")
        })?;
        let entry_count = u32::try_from(self.entries.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "entry count exceeds u32")
        })?;
        let piece_count = u32::try_from(self.origins.pieces.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "piece count exceeds u32")
        })?;
        let func_count = u32::try_from(self.origins.functions.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "function count exceeds u32")
        })?;
        let run_count = u32::try_from(self.origins.runs.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "run count exceeds u32")
        })?;
        let override_count = self.override_keys.len() as u32;
        validate_cache_flags(self.flags)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        if (self.flags & CACHE_FLAG_FASTMEM_FAULT) != 0 {
            validate_fault_table(self.host_arch, self.code.len(), &self.fault_entries)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        }

        w.write_all(CACHE_MAGIC)?;
        w.write_all(&FORMAT_VERSION.to_le_bytes())?;
        w.write_all(&[self.guest_arch as u8, self.host_arch as u8])?;
        w.write_all(&self.flags.to_le_bytes())?;
        w.write_all(&self.program_id.to_le_bytes())?;
        w.write_all(&self.text_hash.to_le_bytes())?;
        w.write_all(&self.enter_offset.to_le_bytes())?;
        w.write_all(&code_len.to_le_bytes())?;
        w.write_all(&entry_count.to_le_bytes())?;
        w.write_all(&piece_count.to_le_bytes())?;
        w.write_all(&func_count.to_le_bytes())?;
        w.write_all(&run_count.to_le_bytes())?;
        w.write_all(&override_count.to_le_bytes())?;

        for &(addr, off) in &self.entries {
            w.write_all(&addr.to_le_bytes())?;
            w.write_all(&off.to_le_bytes())?;
        }
        for &owner in &self.origins.owners {
            w.write_all(&owner.to_le_bytes())?;
        }
        for &key in &self.override_keys {
            w.write_all(&key.to_le_bytes())?;
        }
        for p in &self.origins.pieces {
            w.write_all(&p.start.to_le_bytes())?;
            w.write_all(&p.end.to_le_bytes())?;
            w.write_all(&p.hash.to_le_bytes())?;
        }
        for f in &self.origins.functions {
            w.write_all(&f.first.to_le_bytes())?;
            w.write_all(&f.count.to_le_bytes())?;
            w.write_all(&f.start.to_le_bytes())?;
        }
        for r in &self.origins.runs {
            w.write_all(&r.first.to_le_bytes())?;
            w.write_all(&r.end.to_le_bytes())?;
        }
        if (self.flags & CACHE_FLAG_FASTMEM_FAULT) != 0 {
            let fault_count = u32::try_from(self.fault_entries.len()).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "fault count exceeds u32")
            })?;
            w.write_all(&fault_count.to_le_bytes())?;
            for &(fault_off, cold_off) in &self.fault_entries {
                w.write_all(&fault_off.to_le_bytes())?;
                w.write_all(&cold_off.to_le_bytes())?;
            }
        }
        w.write_all(self.code_bytes())?;
        w.flush()
    }

    /// Reads and validates a `QUENCH01` cache header without reading tables or code.
    pub fn read_header(mut r: impl Read) -> Result<CacheHeader, String> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != CACHE_MAGIC {
            return Err("invalid Quench cache magic".to_owned());
        }
        let u16_le = |r: &mut dyn Read| -> Result<u16, String> {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u16::from_le_bytes(b))
        };
        let u32_le = |r: &mut dyn Read| -> Result<u32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(b))
        };
        let u64_le = |r: &mut dyn Read| -> Result<u64, String> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u64::from_le_bytes(b))
        };

        let format_version = u32_le(&mut r)?;
        if format_version != FORMAT_VERSION {
            return Err(format!(
                "Quench cache version {format_version} != current {FORMAT_VERSION}"
            ));
        }
        let mut arch_bytes = [0u8; 2];
        r.read_exact(&mut arch_bytes).map_err(|e| e.to_string())?;
        let guest_arch = GuestArch::from_u8(arch_bytes[0])
            .ok_or_else(|| format!("unknown guest arch tag {}", arch_bytes[0]))?;
        let host_arch = HostArch::from_u8(arch_bytes[1])
            .ok_or_else(|| format!("unknown host arch tag {}", arch_bytes[1]))?;
        let flags = u16_le(&mut r)?;

        Ok(CacheHeader {
            format_version,
            guest_arch,
            host_arch,
            flags,
            program_id: u64_le(&mut r)?,
            text_hash: u64_le(&mut r)?,
            enter_offset: u32_le(&mut r)?,
            code_bytes_len: u32_le(&mut r)?,
            entry_count: u32_le(&mut r)?,
            piece_count: u32_le(&mut r)?,
            func_count: u32_le(&mut r)?,
            run_count: u32_le(&mut r)?,
            override_count: u32_le(&mut r)?,
        })
    }

    /// Maps this image into executable host memory if it targets the native host ISA.
    #[cfg(not(target_os = "horizon"))]
    pub fn into_loaded_exec(self) -> Result<LoadedModule, String> {
        validate_cache_flags(self.flags)?;
        let native = HostArch::native()
            .ok_or_else(|| "unsupported host architecture for native execution".to_owned())?;
        if self.host_arch != native {
            return Err(format!(
                "cannot execute {} image on {} host",
                self.host_arch, native
            ));
        }
        check_host_cpu_features(self.flags)?;
        validate_image_tables(
            self.host_arch,
            self.enter_offset,
            self.code.len(),
            &self.entries,
            &self.origins,
            &self.override_keys,
        )?;
        if (self.flags & CACHE_FLAG_FASTMEM_FAULT) != 0 {
            validate_fault_table(self.host_arch, self.code.len(), &self.fault_entries)?;
        }
        let exec = if (self.flags & CACHE_FLAG_FASTMEM_FAULT) != 0 {
            ExecBuffer::exec_copy_patchable(self.code_bytes())?
        } else {
            ExecBuffer::exec_copy(self.code_bytes())?
        };
        let module = LoadedModule::new(
            self.guest_arch,
            self.host_arch,
            self.program_id,
            self.text_hash,
            self.enter_offset,
            exec,
            self.entries,
            self.origins,
        )
        .with_flags(self.flags)
        .with_fastmem_mask(self.fastmem_mask)
        .with_override_keys(self.override_keys);
        if (self.flags & CACHE_FLAG_FASTMEM_FAULT) != 0 && !self.fault_entries.is_empty() {
            module.with_fault_entries(&self.fault_entries)
        } else {
            Ok(module)
        }
    }

    #[cfg(all(unix, not(target_os = "horizon")))]
    pub fn into_loaded_mmap(self) -> Result<LoadedModule, String> {
        self.into_loaded_exec()
    }
}

/// Reads and strictly validates a `QUENCH01` stream into a caller-provided executable allocator.
type StreamingAllocFn =
    fn(usize, &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<ExecBuffer, String>;

#[cfg(not(target_os = "horizon"))]
pub(crate) fn read_exec_module<R: Read>(r: R) -> Result<LoadedModule, String> {
    read_streaming_module_inner::<R, StreamingAllocFn>(r, None)
}

pub(crate) fn read_streaming_module<R: Read>(
    r: R,
    alloc_exec: impl FnOnce(
        usize,
        &mut dyn FnMut(&mut [u8]) -> Result<(), String>,
    ) -> Result<ExecBuffer, String>,
) -> Result<LoadedModule, String> {
    read_streaming_module_inner(r, Some(alloc_exec))
}

fn read_streaming_module_inner<R: Read, F>(
    mut r: R,
    custom_alloc: Option<F>,
) -> Result<LoadedModule, String>
where
    F: FnOnce(usize, &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<ExecBuffer, String>,
{
    let hdr = CompiledImage::read_header(&mut r)?;
    validate_cache_flags(hdr.flags)?;
    let native = HostArch::native()
        .ok_or_else(|| "unsupported host architecture for native execution".to_owned())?;
    if hdr.host_arch != native {
        return Err(format!(
            "Quench cache targets {} but running host is {}",
            hdr.host_arch, native
        ));
    }
    check_host_cpu_features(hdr.flags)?;

    let n_entries = hdr.entry_count as usize;
    let n_pieces = hdr.piece_count as usize;
    let n_funcs = hdr.func_count as usize;
    let n_runs = hdr.run_count as usize;
    let n_overrides = hdr.override_count as usize;
    if n_overrides > MAX_OVERRIDES {
        return Err(format!(
            "corrupt Quench image: override count {n_overrides} exceeds MAX_OVERRIDES ({MAX_OVERRIDES})"
        ));
    }

    let meta_bytes = n_entries
        .checked_mul(12)
        .and_then(|v| v.checked_add(n_overrides.checked_mul(4)?))
        .and_then(|v| v.checked_add(n_pieces.checked_mul(16)?))
        .and_then(|v| v.checked_add(n_funcs.checked_mul(12)?))
        .and_then(|v| v.checked_add(n_runs.checked_mul(8)?))
        .ok_or_else(|| "Quench header metadata size overflow".to_owned())?;

    if meta_bytes > MAX_CACHE_META_BYTES {
        return Err(format!(
            "Quench cache metadata ({meta_bytes} bytes) exceeds limit ({MAX_CACHE_META_BYTES})"
        ));
    }

    let code_len = hdr.code_bytes_len as usize;
    if code_len == 0 || code_len > MAX_CACHE_CODE_BYTES {
        return Err(format!(
            "corrupt Quench image: code length {code_len} out of allowed range (1..={MAX_CACHE_CODE_BYTES})"
        ));
    }
    if (hdr.enter_offset as usize) >= code_len {
        return Err(format!(
            "corrupt Quench image: invalid enter_offset {} for code length {code_len}",
            hdr.enter_offset
        ));
    }

    let mut meta = vec![0u8; meta_bytes];
    r.read_exact(&mut meta).map_err(|e| e.to_string())?;
    let mut cursor = 0usize;
    let next_u32 = |buf: &[u8], cur: &mut usize| -> u32 {
        let v = u32::from_le_bytes([buf[*cur], buf[*cur + 1], buf[*cur + 2], buf[*cur + 3]]);
        *cur += 4;
        v
    };
    let next_u64 = |buf: &[u8], cur: &mut usize| -> u64 {
        let v = u64::from_le_bytes([
            buf[*cur],
            buf[*cur + 1],
            buf[*cur + 2],
            buf[*cur + 3],
            buf[*cur + 4],
            buf[*cur + 5],
            buf[*cur + 6],
            buf[*cur + 7],
        ]);
        *cur += 8;
        v
    };

    let mut entries = Vec::with_capacity(n_entries);
    for _ in 0..n_entries {
        let a = next_u32(&meta, &mut cursor);
        let b = next_u32(&meta, &mut cursor);
        entries.push((a, b));
    }
    let mut owners = Vec::with_capacity(n_entries);
    for _ in 0..n_entries {
        owners.push(next_u32(&meta, &mut cursor));
    }
    let mut override_keys = Vec::with_capacity(n_overrides);
    for _ in 0..n_overrides {
        override_keys.push(next_u32(&meta, &mut cursor));
    }
    let mut pieces = Vec::with_capacity(n_pieces);
    for _ in 0..n_pieces {
        let start = next_u32(&meta, &mut cursor);
        let end = next_u32(&meta, &mut cursor);
        let hash = next_u64(&meta, &mut cursor);
        pieces.push(Piece { start, end, hash });
    }
    let mut functions = Vec::with_capacity(n_funcs);
    for _ in 0..n_funcs {
        let first = next_u32(&meta, &mut cursor);
        let count = next_u32(&meta, &mut cursor);
        let start = next_u32(&meta, &mut cursor);
        functions.push(FuncOrigin { first, count, start });
    }
    let mut runs = Vec::with_capacity(n_runs);
    for _ in 0..n_runs {
        let first = next_u32(&meta, &mut cursor);
        let end = next_u32(&meta, &mut cursor);
        runs.push(Run { first, end });
    }
    drop(meta);

    let fault_entries = if (hdr.flags & CACHE_FLAG_FASTMEM_FAULT) != 0 {
        let mut fc_bytes = [0u8; 4];
        r.read_exact(&mut fc_bytes).map_err(|e| e.to_string())?;
        let n_faults = u32::from_le_bytes(fc_bytes) as usize;
        let fault_bytes = n_faults
            .checked_mul(8)
            .and_then(|v| v.checked_add(4))
            .ok_or_else(|| "Quench fault table size overflow".to_owned())?;
        let total_meta = meta_bytes
            .checked_add(fault_bytes)
            .ok_or_else(|| "Quench metadata + fault table size overflow".to_owned())?;
        if total_meta > MAX_CACHE_META_BYTES {
            return Err(format!(
                "Quench cache metadata + fault table ({total_meta} bytes) exceeds limit ({MAX_CACHE_META_BYTES})"
            ));
        }
        let mut fbuf = vec![0u8; n_faults * 8];
        r.read_exact(&mut fbuf).map_err(|e| e.to_string())?;
        let mut fcur = 0usize;
        let mut out = Vec::with_capacity(n_faults);
        for _ in 0..n_faults {
            let f_off = next_u32(&fbuf, &mut fcur);
            let c_off = next_u32(&fbuf, &mut fcur);
            out.push((f_off, c_off));
        }
        validate_fault_table(hdr.host_arch, code_len, &out)?;
        out
    } else {
        Vec::new()
    };

    let origins = OriginData {
        pieces,
        functions,
        runs,
        owners,
    };
    validate_image_tables(
        hdr.host_arch,
        hdr.enter_offset,
        code_len,
        &entries,
        &origins,
        &override_keys,
    )?;

    let mut fill = |dst: &mut [u8]| {
        if cfg!(target_os = "macos") {
            read_exact_staged(&mut r, dst).map_err(|e| e.to_string())
        } else {
            r.read_exact(dst).map_err(|e| e.to_string())
        }
    };
    let exec = if let Some(alloc_exec) = custom_alloc {
        alloc_exec(code_len, &mut fill)?
    } else {
        #[cfg(not(target_os = "horizon"))]
        {
            if (hdr.flags & CACHE_FLAG_FASTMEM_FAULT) != 0 {
                ExecBuffer::exec_stream_patchable(code_len, fill)?
            } else {
                ExecBuffer::exec_stream(code_len, fill)?
            }
        }
        #[cfg(target_os = "horizon")]
        {
            return Err("read_exec is not supported on Horizon".to_owned());
        }
    };
    if exec.len() < code_len {
        return Err(format!(
            "executable buffer too small: got {} bytes, need {code_len}",
            exec.len()
        ));
    }
    let mut extra = [0u8; 1];
    if r.read(&mut extra).map_err(|e| e.to_string())? != 0 {
        return Err("corrupt Quench image: trailing bytes after code payload".to_owned());
    }

    let module = LoadedModule::new(
        hdr.guest_arch,
        hdr.host_arch,
        hdr.program_id,
        hdr.text_hash,
        hdr.enter_offset,
        exec,
        entries,
        origins,
    )
    .with_flags(hdr.flags)
    .with_override_keys(override_keys);
    if (hdr.flags & CACHE_FLAG_FASTMEM_FAULT) != 0 && !fault_entries.is_empty() {
        module.with_fault_entries(&fault_entries)
    } else {
        Ok(module)
    }
}
