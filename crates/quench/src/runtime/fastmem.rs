//! Virtual 4 GiB fastmem arena with a trailing guard region for 64-bit hosts.

#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
mod imp {
    /// Size of the guest 32-bit virtual address space (`4 GiB`).
    pub const ARENA_SIZE: usize = 1usize << 32;

    /// Trailing `PROT_NONE` / `PAGE_NOACCESS` guard tail so unaligned multi-byte
    /// loads/stores near `0xFFFF_FFFF` cannot escape the reservation.
    pub const ARENA_GUARD_TAIL: usize = 64 * 1024;

    /// Total reserved virtual address range (`4 GiB + 64 KiB`).
    pub const ARENA_RESERVE: usize = ARENA_SIZE + ARENA_GUARD_TAIL;

    #[cfg(windows)]
    extern "system" {
        fn VirtualAlloc(
            addr: *mut core::ffi::c_void,
            size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut core::ffi::c_void;
        fn VirtualFree(
            addr: *mut core::ffi::c_void,
            size: usize,
            dw_free_type: u32,
        ) -> i32;
    }

    #[cfg(windows)]
    const MEM_COMMIT: u32 = 0x1000;
    #[cfg(windows)]
    const MEM_RESERVE: u32 = 0x2000;
    #[cfg(windows)]
    const MEM_RELEASE: u32 = 0x8000;
    #[cfg(windows)]
    const PAGE_NOACCESS: u32 = 0x01;
    #[cfg(windows)]
    const PAGE_READWRITE: u32 = 0x04;

    /// Owns a reserved `4 GiB + 64 KiB` virtual memory arena backing direct guest RAM access.
    pub struct FastmemArena {
        base: *mut u8,
        page_size: usize,
        // Sorted, non-overlapping, non-adjacent half-open byte intervals `[start, end)`.
        mapped: Vec<(u64, u64)>,
    }

    // SAFETY: `FastmemArena` exclusively owns its virtual memory reservation and does not
    // expose interior mutability (`Sync` is intentionally not implemented because `base_ptr`
    // returns a raw `*mut u8`).
    unsafe impl Send for FastmemArena {}

    impl Drop for FastmemArena {
        fn drop(&mut self) {
            if self.base.is_null() {
                return;
            }
            #[cfg(unix)]
            unsafe {
                libc::munmap(self.base as *mut libc::c_void, ARENA_RESERVE);
            }
            #[cfg(windows)]
            unsafe {
                VirtualFree(self.base as *mut core::ffi::c_void, 0, MEM_RELEASE);
            }
        }
    }

    impl FastmemArena {
        /// Reserves a `4 GiB + 64 KiB` inaccessible virtual memory arena.
        pub fn new_4gb() -> Result<Self, String> {
            let page_size = host_page_size();
            #[cfg(unix)]
            let base = {
                let ptr = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        ARENA_RESERVE,
                        libc::PROT_NONE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                        -1,
                        0,
                    )
                };
                if ptr == libc::MAP_FAILED {
                    return Err(format!(
                        "mmap(PROT_NONE, {ARENA_RESERVE} bytes) failed for fastmem arena: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                ptr as *mut u8
            };
            #[cfg(windows)]
            let base = {
                let ptr = unsafe {
                    VirtualAlloc(
                        core::ptr::null_mut(),
                        ARENA_RESERVE,
                        MEM_RESERVE,
                        PAGE_NOACCESS,
                    )
                };
                if ptr.is_null() {
                    return Err(format!(
                        "VirtualAlloc(MEM_RESERVE, {ARENA_RESERVE} bytes) failed for fastmem arena: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                ptr as *mut u8
            };
            #[cfg(not(any(unix, windows)))]
            let base: *mut u8 = {
                let _ = page_size;
                return Err("FastmemArena is not supported on this OS".to_owned());
            };
            Ok(Self {
                base,
                page_size,
                mapped: Vec::new(),
            })
        }

        /// Commits read/write backing pages covering `[guest_addr, guest_addr + len)`,
        /// rounded outward to the host OS page size, and returns the host pointer for `guest_addr`.
        pub fn map_ram(&mut self, guest_addr: u32, len: usize) -> Result<*mut u8, String> {
            let start = guest_addr as u64;
            let end = start
                .checked_add(len as u64)
                .ok_or_else(|| "fastmem range overflow".to_owned())?;
            if end > ARENA_SIZE as u64 {
                return Err(format!(
                    "fastmem range [0x{start:08X}, 0x{end:X}) exceeds 4 GiB guest address space"
                ));
            }
            if len == 0 {
                return Ok(unsafe { self.base.add(start as usize) });
            }
            let page_mask = (self.page_size as u64) - 1;
            let page_start = start & !page_mask;
            let page_end = end
                .checked_add(page_mask)
                .map(|v| v & !page_mask)
                .ok_or_else(|| "fastmem page-aligned end overflow".to_owned())?;
            if page_end > ARENA_SIZE as u64 {
                return Err(format!(
                    "fastmem page-aligned range [0x{page_start:08X}, 0x{page_end:X}) exceeds 4 GiB guest address space"
                ));
            }
            if !self
                .mapped
                .iter()
                .any(|&(s, e)| s <= page_start && page_end <= e)
            {
                let page_len = (page_end - page_start) as usize;
                #[cfg(unix)]
                {
                    let rc = unsafe {
                        libc::mprotect(
                            self.base.add(page_start as usize) as *mut libc::c_void,
                            page_len,
                            libc::PROT_READ | libc::PROT_WRITE,
                        )
                    };
                    if rc != 0 {
                        return Err(format!(
                            "mprotect(PROT_READ | PROT_WRITE) failed for fastmem range [0x{page_start:08X}, 0x{page_end:X}): {}",
                            std::io::Error::last_os_error()
                        ));
                    }
                }
                #[cfg(windows)]
                {
                    let ptr = unsafe {
                        VirtualAlloc(
                            self.base.add(page_start as usize) as *mut core::ffi::c_void,
                            page_len,
                            MEM_COMMIT,
                            PAGE_READWRITE,
                        )
                    };
                    if ptr.is_null() {
                        return Err(format!(
                            "VirtualAlloc(MEM_COMMIT) failed for fastmem range [0x{page_start:08X}, 0x{page_end:X}): {}",
                            std::io::Error::last_os_error()
                        ));
                    }
                }
                #[cfg(not(any(unix, windows)))]
                {
                    let _ = page_len;
                    return Err("FastmemArena is not supported on this OS".to_owned());
                }
                self.record_mapped(page_start, page_end);
            }
            Ok(unsafe { self.base.add(start as usize) })
        }

        /// Copies `data` into guest memory after verifying the entire range is mapped RAM.
        pub fn write_slice(&mut self, guest_addr: u32, data: &[u8]) -> Result<(), String> {
            if data.is_empty() {
                return Ok(());
            }
            if !self.is_mapped(guest_addr, data.len()) {
                return Err(format!(
                    "fastmem write to unmapped or out-of-bounds range [0x{guest_addr:08X}, 0x{:X})",
                    (guest_addr as u64).saturating_add(data.len() as u64)
                ));
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.base.add(guest_addr as usize),
                    data.len(),
                );
            }
            Ok(())
        }

        /// Copies guest memory into `out` after verifying the entire range is mapped RAM.
        pub fn read_slice(&self, guest_addr: u32, out: &mut [u8]) -> Result<(), String> {
            if out.is_empty() {
                return Ok(());
            }
            if !self.is_mapped(guest_addr, out.len()) {
                return Err(format!(
                    "fastmem read from unmapped or out-of-bounds range [0x{guest_addr:08X}, 0x{:X})",
                    (guest_addr as u64).saturating_add(out.len() as u64)
                ));
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.base.add(guest_addr as usize),
                    out.as_mut_ptr(),
                    out.len(),
                );
            }
            Ok(())
        }

        /// Copies the contiguous mapped prefix starting at `guest_addr` into
        /// `out` and returns the number of bytes copied, stopping at the end of
        /// the mapped interval without touching unmapped (`PROT_NONE`) memory.
        pub fn read_mapped_prefix(&self, guest_addr: u32, out: &mut [u8]) -> usize {
            if out.is_empty() {
                return 0;
            }
            let start = guest_addr as u64;
            let idx = self.mapped.partition_point(|&(_, e)| e <= start);
            if idx >= self.mapped.len() || self.mapped[idx].0 > start {
                return 0;
            }
            let e = self.mapped[idx].1;
            let avail = (e - start).min(out.len() as u64) as usize;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.base.add(guest_addr as usize),
                    out.as_mut_ptr(),
                    avail,
                );
            }
            avail
        }

        /// Returns `true` if `[guest_addr, guest_addr + len)` lies completely within mapped
        /// (page-aligned) RAM intervals.
        #[inline]
        pub fn is_mapped(&self, guest_addr: u32, len: usize) -> bool {
            let start = guest_addr as u64;
            let Some(end) = start.checked_add(len as u64) else {
                return false;
            };
            if end > ARENA_SIZE as u64 {
                return false;
            }
            if len == 0 {
                return true;
            }
            self.mapped.iter().any(|&(s, e)| s <= start && end <= e)
        }

        /// Returns the base pointer of the reserved `4 GiB + 64 KiB` virtual arena.
        ///
        /// Callers accessing through this raw pointer must ensure accesses target mapped RAM
        /// and obey Rust aliasing/synchronization rules.
        #[inline]
        pub fn base_ptr(&self) -> *mut u8 {
            self.base
        }

        fn record_mapped(&mut self, mut start: u64, mut end: u64) {
            let mut merged = Vec::with_capacity(self.mapped.len() + 1);
            let mut inserted = false;
            for &(s, e) in &self.mapped {
                if e < start {
                    merged.push((s, e));
                } else if end < s {
                    if !inserted {
                        merged.push((start, end));
                        inserted = true;
                    }
                    merged.push((s, e));
                } else {
                    start = start.min(s);
                    end = end.max(e);
                }
            }
            if !inserted {
                merged.push((start, end));
            }
            self.mapped = merged;
        }
    }

    fn host_page_size() -> usize {
        #[cfg(unix)]
        {
            let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if ps > 0 && (ps as usize).is_power_of_two() {
                ps as usize
            } else {
                4096
            }
        }
        #[cfg(not(unix))]
        {
            4096
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn map_read_write_roundtrip_and_unmapped_errors() {
            let mut arena = FastmemArena::new_4gb().expect("reserve 4 GiB fastmem arena");
            assert!(!arena.base_ptr().is_null());
            assert!(!arena.is_mapped(0x0010_0000, 16));

            let p = arena.map_ram(0x0010_0010, 64).expect("map RAM page");
            assert_eq!(p, unsafe { arena.base_ptr().add(0x0010_0010) });
            assert!(arena.is_mapped(0x0010_0010, 64));

            let payload = b"quench-fastmem!";
            arena.write_slice(0x0010_0010, payload).unwrap();
            let mut readback = [0u8; 15];
            arena.read_slice(0x0010_0010, &mut readback).unwrap();
            assert_eq!(&readback, payload);

            // Unmapped read/write must fail cleanly without faulting.
            let unmapped_addr = 0x2000_0000u32;
            assert!(arena.write_slice(unmapped_addr, b"nope").is_err());
            let mut scratch = [0u8; 4];
            assert!(arena.read_slice(unmapped_addr, &mut scratch).is_err());

            // Straddling past the end of the mapped page must fail cleanly.
            let page_end = arena.mapped[0].1 as u32;
            assert!(!arena.is_mapped(page_end - 2, 4));
            assert!(arena.write_slice(page_end - 2, b"abcd").is_err());
            assert!(arena.read_slice(page_end - 2, &mut scratch).is_err());
        }

        #[test]
        fn overflow_zero_len_and_coalescing() {
            let mut arena = FastmemArena::new_4gb().expect("reserve 4 GiB fastmem arena");
            let ps = arena.page_size;

            // len == 0 succeeds without mapping pages.
            let p = arena.map_ram(0x0040_0000, 0).unwrap();
            assert_eq!(p, unsafe { arena.base_ptr().add(0x0040_0000) });
            assert!(arena.mapped.is_empty());
            assert!(arena.is_mapped(0x0040_0000, 0));
            arena.write_slice(0x0040_0000, &[]).unwrap();
            let mut empty = [];
            arena.read_slice(0x0040_0000, &mut empty).unwrap();

            // Overflow past 4 GiB rejected.
            assert!(arena.map_ram(u32::MAX, 2).is_err());
            assert!(arena.map_ram(0xFFFF_F000, 0x2000).is_err());
            assert!(!arena.is_mapped(u32::MAX, 2));
            assert!(arena.write_slice(u32::MAX, b"ab").is_err());
            let mut two = [0u8; 2];
            assert!(arena.read_slice(u32::MAX, &mut two).is_err());

            // Adjacent and overlapping mappings coalesce into a single interval.
            let base = 0x0100_0000u32;
            arena.map_ram(base, ps).unwrap();
            arena.map_ram(base + (ps as u32) * 2, ps).unwrap();
            assert_eq!(arena.mapped.len(), 2);

            arena.map_ram(base + ps as u32, ps).unwrap();
            assert_eq!(arena.mapped.len(), 1);
            assert_eq!(
                arena.mapped[0],
                (base as u64, base as u64 + (ps as u64) * 3)
            );

            // Re-mapping an already-mapped subrange is a no-op.
            arena.map_ram(base + 16, ps).unwrap();
            assert_eq!(arena.mapped.len(), 1);

            // Overlapping extension rounds up to page boundary (5 pages) and merges cleanly.
            arena.map_ram(base + (ps as u32) * 2 + 8, ps * 2).unwrap();
            assert_eq!(arena.mapped.len(), 1);
            assert_eq!(
                arena.mapped[0],
                (base as u64, base as u64 + (ps as u64) * 5)
            );
            assert!(arena.is_mapped(base, ps * 5));
        }

        #[test]
        fn read_mapped_prefix_stops_at_boundary_and_avoids_unmapped_or_overflow() {
            let mut arena = FastmemArena::new_4gb().expect("reserve 4 GiB fastmem arena");
            let ps = arena.page_size;

            // Empty output returns 0 even for unmapped addresses.
            assert_eq!(arena.read_mapped_prefix(0x2000_0000, &mut []), 0);
            assert_eq!(arena.read_mapped_prefix(u32::MAX, &mut []), 0);

            // Unmapped address returns 0 without faulting.
            let mut buf = [0xEEu8; 8];
            assert_eq!(arena.read_mapped_prefix(0x2000_0000, &mut buf), 0);
            assert_eq!(buf, [0xEE; 8]);
            assert_eq!(arena.read_mapped_prefix(u32::MAX, &mut buf), 0);
            assert_eq!(buf, [0xEE; 8]);

            // Mapped prefix stops cleanly at the page boundary.
            let base = 0x0200_0000u32;
            arena.map_ram(base, ps).unwrap();
            let page_end = base + ps as u32;
            arena.write_slice(page_end - 3, &[0x12, 0x34, 0x56]).unwrap();
            assert_eq!(arena.read_mapped_prefix(page_end - 3, &mut buf), 3);
            assert_eq!(&buf[..3], &[0x12, 0x34, 0x56]);
            assert_eq!(&buf[3..], &[0xEE; 5]);
            assert_eq!(arena.read_mapped_prefix(page_end, &mut buf), 0);

            // Last byte of the 4 GiB guest space does not overflow.
            let last_page = (ARENA_SIZE - ps) as u32;
            arena.map_ram(last_page, ps).unwrap();
            arena.write_slice(u32::MAX, &[0x7F]).unwrap();
            let mut tail = [0xAAu8; 4];
            assert_eq!(arena.read_mapped_prefix(u32::MAX, &mut tail), 1);
            assert_eq!(tail, [0x7F, 0xAA, 0xAA, 0xAA]);
        }
    }
}

#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
pub use imp::{FastmemArena, ARENA_GUARD_TAIL, ARENA_RESERVE, ARENA_SIZE};
