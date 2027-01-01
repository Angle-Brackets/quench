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
        fn GetModuleHandleA(lp_module_name: *const u8) -> *mut core::ffi::c_void;
        fn GetProcAddress(
            h_module: *mut core::ffi::c_void,
            lp_proc_name: *const u8,
        ) -> *mut core::ffi::c_void;
        fn CreateFileMappingA(
            h_file: *mut core::ffi::c_void,
            lp_file_mapping_attributes: *mut core::ffi::c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u8,
        ) -> *mut core::ffi::c_void;
        fn CloseHandle(h_object: *mut core::ffi::c_void) -> i32;
        fn UnmapViewOfFile(lp_base_address: *const core::ffi::c_void) -> i32;
    }

    #[cfg(windows)]
    type VirtualAlloc2Fn = unsafe extern "system" fn(
        process: *mut core::ffi::c_void,
        base_address: *mut core::ffi::c_void,
        size: usize,
        allocation_type: u32,
        page_protection: u32,
        extended_parameters: *mut core::ffi::c_void,
        parameter_count: u32,
    ) -> *mut core::ffi::c_void;

    #[cfg(windows)]
    type MapViewOfFile3Fn = unsafe extern "system" fn(
        file_mapping: *mut core::ffi::c_void,
        process: *mut core::ffi::c_void,
        base_address: *mut core::ffi::c_void,
        offset: u64,
        view_size: usize,
        allocation_type: u32,
        page_protection: u32,
        extended_parameters: *mut core::ffi::c_void,
        parameter_count: u32,
    ) -> *mut core::ffi::c_void;

    #[cfg(windows)]
    type UnmapViewOfFileExFn =
        unsafe extern "system" fn(base_address: *const core::ffi::c_void, unmap_flags: u32) -> i32;

    #[cfg(windows)]
    struct WinPlaceholderFns {
        virtual_alloc2: VirtualAlloc2Fn,
        map_view_of_file3: MapViewOfFile3Fn,
        unmap_view_of_file_ex: Option<UnmapViewOfFileExFn>,
    }

    #[cfg(windows)]
    fn win_placeholder_fns() -> Option<&'static WinPlaceholderFns> {
        use std::sync::OnceLock;
        static FNS: OnceLock<Option<WinPlaceholderFns>> = OnceLock::new();
        FNS.get_or_init(|| unsafe {
            let h = GetModuleHandleA(b"kernelbase.dll\0".as_ptr());
            if h.is_null() {
                return None;
            }
            let va2 = GetProcAddress(h, b"VirtualAlloc2\0".as_ptr());
            let mv3 = GetProcAddress(h, b"MapViewOfFile3\0".as_ptr());
            let uvx = GetProcAddress(h, b"UnmapViewOfFileEx\0".as_ptr());
            if va2.is_null() || mv3.is_null() {
                return None;
            }
            Some(WinPlaceholderFns {
                virtual_alloc2: core::mem::transmute::<*mut core::ffi::c_void, VirtualAlloc2Fn>(
                    va2,
                ),
                map_view_of_file3: core::mem::transmute::<*mut core::ffi::c_void, MapViewOfFile3Fn>(
                    mv3,
                ),
                unmap_view_of_file_ex: if uvx.is_null() {
                    None
                } else {
                    Some(core::mem::transmute::<
                        *mut core::ffi::c_void,
                        UnmapViewOfFileExFn,
                    >(uvx))
                },
            })
        })
        .as_ref()
    }

    #[cfg(windows)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum WinRegionKind {
        Placeholder,
        Committed,
        MappedView,
    }

    #[cfg(windows)]
    const WIN_ALLOC_GRANULARITY: usize = 64 * 1024;
    #[cfg(windows)]
    const MEM_COMMIT: u32 = 0x1000;
    #[cfg(windows)]
    const MEM_RESERVE: u32 = 0x2000;
    #[cfg(windows)]
    const MEM_RELEASE: u32 = 0x8000;
    #[cfg(windows)]
    const MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
    #[cfg(windows)]
    const MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
    #[cfg(windows)]
    const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
    #[cfg(windows)]
    const PAGE_NOACCESS: u32 = 0x01;
    #[cfg(windows)]
    const PAGE_READWRITE: u32 = 0x04;
    #[cfg(windows)]
    const INVALID_HANDLE_VALUE: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;

    #[cfg(unix)]
    fn create_alias_backing_fd(len: usize) -> Result<libc::c_int, String> {
        #[cfg(not(target_os = "android"))]
        let try_shm = || -> Result<libc::c_int, String> {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SHM_SEQ: AtomicU64 = AtomicU64::new(0);

            let pid = unsafe { libc::getpid() } as u32;
            for _ in 0..64 {
                let seq = SHM_SEQ.fetch_add(1, Ordering::Relaxed);
                let name = format!("/qfm_{pid:x}_{seq:x}\0");
                // Do not pass O_CLOEXEC to shm_open: XNU (macOS) rejects it with EINVAL.
                // Apply FD_CLOEXEC via fcntl immediately after opening instead.
                let fd = unsafe {
                    libc::shm_open(
                        name.as_ptr() as *const libc::c_char,
                        libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                        0o600 as libc::c_uint,
                    )
                };
                if fd >= 0 {
                    unsafe {
                        libc::shm_unlink(name.as_ptr() as *const libc::c_char);
                        libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
                    }
                    return Ok(fd);
                }
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::EEXIST) {
                    return Err(format!("shm_open failed for aliased fastmem backing: {err}"));
                }
            }
            Err("shm_open failed to allocate a unique name after 64 attempts".to_owned())
        };

        #[cfg(any(target_os = "linux", target_os = "android"))]
        let fd = {
            const MFD_CLOEXEC: libc::c_uint = 1;
            let name = b"quench_fastmem\0";
            let raw = unsafe {
                libc::syscall(libc::SYS_memfd_create, name.as_ptr(), MFD_CLOEXEC) as libc::c_int
            };
            if raw >= 0 {
                raw
            } else {
                let err = std::io::Error::last_os_error();
                #[cfg(not(target_os = "android"))]
                if matches!(
                    err.raw_os_error(),
                    Some(libc::ENOSYS | libc::EPERM | libc::EINVAL)
                ) {
                    try_shm()?
                } else {
                    return Err(format!(
                        "memfd_create failed for aliased fastmem backing: {err}"
                    ));
                }
                #[cfg(target_os = "android")]
                return Err(format!(
                    "memfd_create failed for aliased fastmem backing: {err}"
                ));
            }
        };
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let fd = try_shm()?;

        let off_len = match libc::off_t::try_from(len) {
            Ok(v) => v,
            Err(_) => {
                unsafe {
                    libc::close(fd);
                }
                return Err(format!("aliased fastmem length {len} overflows off_t"));
            }
        };
        let rc = unsafe { libc::ftruncate(fd, off_len) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(fd);
            }
            return Err(format!(
                "ftruncate({len} bytes) failed for aliased fastmem backing: {err}"
            ));
        }
        Ok(fd)
    }

    /// Owns a reserved `4 GiB + 64 KiB` virtual memory arena backing direct guest RAM access.
    pub struct FastmemArena {
        base: *mut u8,
        page_size: usize,
        // Sorted, non-overlapping, non-adjacent half-open byte intervals `[start, end)`.
        mapped: Vec<(u64, u64)>,
        #[cfg(windows)]
        win_placeholder_mode: bool,
        #[cfg(windows)]
        win_regions: Vec<(u64, u64, WinRegionKind)>,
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
                if self.win_placeholder_mode {
                    for &(start, _end, kind) in &self.win_regions {
                        let ptr = self.base.add(start as usize);
                        match kind {
                            WinRegionKind::MappedView => {
                                UnmapViewOfFile(ptr as *const core::ffi::c_void);
                            }
                            WinRegionKind::Committed | WinRegionKind::Placeholder => {
                                VirtualFree(ptr as *mut core::ffi::c_void, 0, MEM_RELEASE);
                            }
                        }
                    }
                } else {
                    VirtualFree(self.base as *mut core::ffi::c_void, 0, MEM_RELEASE);
                }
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
            let (base, win_placeholder_mode, win_regions) = {
                let mut ph_mode = false;
                let mut ptr = core::ptr::null_mut();
                if let Some(fns) = win_placeholder_fns() {
                    ptr = unsafe {
                        (fns.virtual_alloc2)(
                            core::ptr::null_mut(),
                            core::ptr::null_mut(),
                            ARENA_RESERVE,
                            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                            PAGE_NOACCESS,
                            core::ptr::null_mut(),
                            0,
                        )
                    };
                    if !ptr.is_null() {
                        ph_mode = true;
                    }
                }
                if ptr.is_null() {
                    ptr = unsafe {
                        VirtualAlloc(
                            core::ptr::null_mut(),
                            ARENA_RESERVE,
                            MEM_RESERVE,
                            PAGE_NOACCESS,
                        )
                    };
                }
                if ptr.is_null() {
                    return Err(format!(
                        "VirtualAlloc(MEM_RESERVE, {ARENA_RESERVE} bytes) failed for fastmem arena: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                let regions = if ph_mode {
                    vec![(0u64, ARENA_RESERVE as u64, WinRegionKind::Placeholder)]
                } else {
                    Vec::new()
                };
                (ptr as *mut u8, ph_mode, regions)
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
                #[cfg(windows)]
                win_placeholder_mode,
                #[cfg(windows)]
                win_regions,
            })
        }

        /// Required alignment for `guest_bases` entries and `len` passed to [`Self::map_ram_aliased`].
        #[inline]
        pub fn alias_granularity(&self) -> usize {
            #[cfg(windows)]
            {
                WIN_ALLOC_GRANULARITY.max(self.page_size)
            }
            #[cfg(not(windows))]
            {
                self.page_size
            }
        }

        /// Returns up to 4 coalesced `(base, len)` mapped RAM intervals inside the
        /// 4 GiB guest space (zero-filled for unused slots), suitable for passing to
        /// [`crate::LoadedModule::set_fastmem_ram_ranges`].
        pub fn ram_ranges(&self) -> [(u32, u32); 4] {
            let mut out = [(0u32, 0u32); 4];
            let mut idx = 0usize;
            for &(start, end) in &self.mapped {
                if idx >= out.len() {
                    break;
                }
                if start >= 0x1_0000_0000 || end <= start {
                    continue;
                }
                let clamped_end = end.min(0x1_0000_0000);
                let len = clamped_end - start;
                if let Ok(len_u32) = u32::try_from(len) {
                    if len_u32 > 0 {
                        out[idx] = (start as u32, len_u32);
                        idx += 1;
                    }
                }
            }
            out
        }

        #[cfg(windows)]
        fn split_placeholder(&mut self, start: u64, end: u64) -> Result<usize, String> {
            let idx = self
                .win_regions
                .iter()
                .position(|&(rs, re, kind)| {
                    kind == WinRegionKind::Placeholder && rs <= start && end <= re
                })
                .ok_or_else(|| {
                    format!(
                        "range [0x{start:08X}, 0x{end:X}) is not contained within a Windows placeholder region"
                    )
                })?;
            let (rs, re, _) = self.win_regions[idx];
            if start > rs || end < re {
                let rc = unsafe {
                    VirtualFree(
                        self.base.add(start as usize) as *mut core::ffi::c_void,
                        (end - start) as usize,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    )
                };
                if rc == 0 {
                    return Err(format!(
                        "VirtualFree(MEM_PRESERVE_PLACEHOLDER) failed for [0x{start:08X}, 0x{end:X}): {}",
                        std::io::Error::last_os_error()
                    ));
                }
            }
            let mut replacement = Vec::with_capacity(3);
            if start > rs {
                replacement.push((rs, start, WinRegionKind::Placeholder));
            }
            let mid_idx = idx + replacement.len();
            replacement.push((start, end, WinRegionKind::Placeholder));
            if end < re {
                replacement.push((end, re, WinRegionKind::Placeholder));
            }
            self.win_regions.splice(idx..=idx, replacement);
            Ok(mid_idx)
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
                    let _ = page_len;
                    if self.win_placeholder_mode {
                        let fns = win_placeholder_fns()
                            .ok_or_else(|| "VirtualAlloc2 unavailable".to_owned())?;
                        let gran_mask = (WIN_ALLOC_GRANULARITY as u64) - 1;
                        let g_start = page_start & !gran_mask;
                        let g_end = page_end
                            .checked_add(gran_mask)
                            .map(|v| v & !gran_mask)
                            .ok_or_else(|| "fastmem granularity-aligned end overflow".to_owned())?;
                        let mut to_commit = Vec::new();
                        for &(rs, re, kind) in &self.win_regions {
                            if re <= g_start || rs >= g_end {
                                continue;
                            }
                            if kind == WinRegionKind::Placeholder {
                                to_commit.push((rs.max(g_start), re.min(g_end)));
                            }
                        }
                        for (cs, ce) in to_commit {
                            let mid = self.split_placeholder(cs, ce)?;
                            let ptr = unsafe {
                                (fns.virtual_alloc2)(
                                    core::ptr::null_mut(),
                                    self.base.add(cs as usize) as *mut core::ffi::c_void,
                                    (ce - cs) as usize,
                                    MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    core::ptr::null_mut(),
                                    0,
                                )
                            };
                            if ptr.is_null() {
                                return Err(format!(
                                    "VirtualAlloc2(MEM_REPLACE_PLACEHOLDER) failed for [0x{cs:08X}, 0x{ce:X}): {}",
                                    std::io::Error::last_os_error()
                                ));
                            }
                            self.win_regions[mid].2 = WinRegionKind::Committed;
                        }
                    } else {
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

        /// Mirrors a single shared physical RAM backing of `len` bytes at multiple guest
        /// virtual base addresses (e.g. `&[0x8000_0000, 0xC000_0000]` for cached/uncached MEM1).
        ///
        /// Every entry in `guest_bases` and `len` must be aligned to
        /// [`Self::alias_granularity`], pairwise non-overlapping, within 4 GiB, and
        /// disjoint from previously mapped ranges. Returns the host pointer for
        /// `guest_bases[0]`.
        pub fn map_ram_aliased(
            &mut self,
            guest_bases: &[u32],
            len: usize,
        ) -> Result<*mut u8, String> {
            if guest_bases.is_empty() {
                return Err("map_ram_aliased requires at least one guest base".to_owned());
            }
            if len == 0 {
                return Ok(unsafe { self.base.add(guest_bases[0] as usize) });
            }
            let gran = self.alias_granularity();
            if !len.is_multiple_of(gran) {
                return Err(format!(
                    "map_ram_aliased length {len} is not aligned to granularity {gran}"
                ));
            }
            let len_u64 = len as u64;
            let mut sorted = Vec::with_capacity(guest_bases.len());
            for &b in guest_bases {
                if !(b as usize).is_multiple_of(gran) {
                    return Err(format!(
                        "map_ram_aliased guest base 0x{b:08X} is not aligned to granularity {gran}"
                    ));
                }
                let start = b as u64;
                let end = start
                    .checked_add(len_u64)
                    .ok_or_else(|| "map_ram_aliased range overflow".to_owned())?;
                if end > ARENA_SIZE as u64 {
                    return Err(format!(
                        "map_ram_aliased range [0x{start:08X}, 0x{end:X}) exceeds 4 GiB guest address space"
                    ));
                }
                if self.mapped.iter().any(|&(ms, me)| ms < end && start < me) {
                    return Err(format!(
                        "map_ram_aliased range [0x{start:08X}, 0x{end:X}) overlaps an already mapped range"
                    ));
                }
                sorted.push((start, end));
            }
            sorted.sort_unstable();
            if sorted.windows(2).any(|w| w[0].1 > w[1].0) {
                return Err("map_ram_aliased guest_bases overlap each other".to_owned());
            }

            #[cfg(unix)]
            {
                let fd = create_alias_backing_fd(len)?;
                let mut mapped_bases: Vec<u32> = Vec::with_capacity(guest_bases.len());
                for &b in guest_bases {
                    let target = unsafe { self.base.add(b as usize) as *mut libc::c_void };
                    let ptr = unsafe {
                        libc::mmap(
                            target,
                            len,
                            libc::PROT_READ | libc::PROT_WRITE,
                            libc::MAP_SHARED | libc::MAP_FIXED,
                            fd,
                            0,
                        )
                    };
                    if ptr == libc::MAP_FAILED || ptr != target {
                        let err = std::io::Error::last_os_error();
                        for prev in mapped_bases {
                            let rb = unsafe {
                                libc::mmap(
                                    self.base.add(prev as usize) as *mut libc::c_void,
                                    len,
                                    libc::PROT_NONE,
                                    libc::MAP_PRIVATE
                                        | libc::MAP_ANONYMOUS
                                        | libc::MAP_NORESERVE
                                        | libc::MAP_FIXED,
                                    -1,
                                    0,
                                )
                            };
                            if rb == libc::MAP_FAILED {
                                log::warn!(
                                    "failed to restore PROT_NONE guard on alias 0x{prev:08X} ({len} bytes): {}",
                                    std::io::Error::last_os_error()
                                );
                            }
                        }
                        unsafe {
                            libc::close(fd);
                        }
                        return Err(format!(
                            "mmap(MAP_SHARED | MAP_FIXED) failed for alias 0x{b:08X} ({len} bytes): {err}"
                        ));
                    }
                    mapped_bases.push(b);
                }
                unsafe {
                    libc::close(fd);
                }
            }
            #[cfg(windows)]
            {
                if !self.win_placeholder_mode {
                    return Err(
                        "map_ram_aliased requires Windows VirtualAlloc2/MapViewOfFile3 (Windows 10 1803+)"
                            .to_owned(),
                    );
                }
                let fns = win_placeholder_fns()
                    .ok_or_else(|| "Windows VirtualAlloc2/MapViewOfFile3 unavailable".to_owned())?;
                for &(start, end) in &sorted {
                    if !self
                        .win_regions
                        .iter()
                        .any(|&(rs, re, kind)| kind == WinRegionKind::Placeholder && rs <= start && end <= re)
                    {
                        return Err(format!(
                            "map_ram_aliased range [0x{start:08X}, 0x{end:X}) overlaps a committed/mapped Windows 64 KiB region"
                        ));
                    }
                }
                let size_hi = ((len as u64) >> 32) as u32;
                let size_lo = len as u32;
                let section = unsafe {
                    CreateFileMappingA(
                        INVALID_HANDLE_VALUE,
                        core::ptr::null_mut(),
                        PAGE_READWRITE,
                        size_hi,
                        size_lo,
                        core::ptr::null(),
                    )
                };
                if section.is_null() {
                    return Err(format!(
                        "CreateFileMappingA({len} bytes) failed for aliased fastmem backing: {}",
                        std::io::Error::last_os_error()
                    ));
                }
                let mut mapped_starts: Vec<u64> = Vec::with_capacity(guest_bases.len());
                let rollback_views = |this: &mut Self, starts: Vec<u64>| {
                    for prev in starts {
                        let ptr = unsafe {
                            this.base.add(prev as usize) as *const core::ffi::c_void
                        };
                        if let Some(uvx) = fns.unmap_view_of_file_ex {
                            if unsafe { uvx(ptr, MEM_PRESERVE_PLACEHOLDER) } != 0 {
                                if let Some(entry) =
                                    this.win_regions.iter_mut().find(|r| r.0 == prev)
                                {
                                    entry.2 = WinRegionKind::Placeholder;
                                }
                                continue;
                            }
                        }
                        unsafe {
                            UnmapViewOfFile(ptr);
                        }
                        this.win_regions.retain(|&(rs, _, _)| rs != prev);
                    }
                };
                for &(start, end) in &sorted {
                    let mid = match self.split_placeholder(start, end) {
                        Ok(idx) => idx,
                        Err(e) => {
                            rollback_views(self, mapped_starts);
                            unsafe {
                                CloseHandle(section);
                            }
                            return Err(e);
                        }
                    };
                    let view = unsafe {
                        (fns.map_view_of_file3)(
                            section,
                            core::ptr::null_mut(),
                            self.base.add(start as usize) as *mut core::ffi::c_void,
                            0,
                            len,
                            MEM_REPLACE_PLACEHOLDER,
                            PAGE_READWRITE,
                            core::ptr::null_mut(),
                            0,
                        )
                    };
                    if view.is_null() {
                        let err = std::io::Error::last_os_error();
                        rollback_views(self, mapped_starts);
                        unsafe {
                            CloseHandle(section);
                        }
                        return Err(format!(
                            "MapViewOfFile3(MEM_REPLACE_PLACEHOLDER) failed for alias 0x{start:08X}: {err}"
                        ));
                    }
                    self.win_regions[mid].2 = WinRegionKind::MappedView;
                    mapped_starts.push(start);
                }
                unsafe {
                    CloseHandle(section);
                }
            }
            #[cfg(not(any(unix, windows)))]
            {
                return Err("FastmemArena::map_ram_aliased is not supported on this OS".to_owned());
            }

            for (start, end) in sorted {
                self.record_mapped(start, end);
            }
            Ok(unsafe { self.base.add(guest_bases[0] as usize) })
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

        #[test]
        fn map_ram_aliased_mirrors_writes_and_validates_inputs() {
            let mut arena = FastmemArena::new_4gb().expect("reserve 4 GiB fastmem arena");
            let gran = arena.alias_granularity();
            let len = gran * 2;
            let b0 = 0x8000_0000u32;
            let b1 = 0xC000_0000u32;

            // Validation failures leave arena untouched.
            assert!(arena.map_ram_aliased(&[], len).is_err());
            assert!(arena.map_ram_aliased(&[b0 + 4, b1], len).is_err());
            assert!(arena.map_ram_aliased(&[b0, b1], len + 4).is_err());
            assert!(arena.map_ram_aliased(&[b0, b0 + gran as u32], len).is_err());
            assert!(arena.map_ram_aliased(&[0xFFFF_0000], 0x2_0000).is_err());

            // Zero-length alias succeeds without mapping.
            let z = arena.map_ram_aliased(&[b0, b1], 0).unwrap();
            assert_eq!(z, unsafe { arena.base_ptr().add(b0 as usize) });
            assert!(!arena.is_mapped(b0, 4));

            // Map GameCube-style cached/uncached MEM1 aliases.
            let p0 = arena.map_ram_aliased(&[b0, b1], len).expect("map aliased RAM");
            assert_eq!(p0, unsafe { arena.base_ptr().add(b0 as usize) });
            assert!(arena.is_mapped(b0, len));
            assert!(arena.is_mapped(b1, len));

            // Cannot remap overlapping an existing alias or regular map_ram.
            assert!(arena.map_ram_aliased(&[b0 + gran as u32, 0x9000_0000], len).is_err());
            arena.map_ram(0x1000_0000, gran).unwrap();
            assert!(arena.map_ram_aliased(&[0x1000_0000, 0x2000_0000], gran).is_err());

            // Write through alias 0, read back through alias 1, and vice versa.
            let msg_a = [0xDE, 0xAD, 0xBE, 0xEF, 0x12, 0x34, 0x56, 0x78];
            arena.write_slice(b0 + 0x120, &msg_a).unwrap();
            let mut rb = [0u8; 8];
            arena.read_slice(b1 + 0x120, &mut rb).unwrap();
            assert_eq!(rb, msg_a);

            let msg_b = [0xCA, 0xFE, 0xBA, 0xBE];
            arena.write_slice(b1 + gran as u32 + 0x40, &msg_b).unwrap();
            let mut rb2 = [0u8; 4];
            arena.read_slice(b0 + gran as u32 + 0x40, &mut rb2).unwrap();
            assert_eq!(rb2, msg_b);

            // read_mapped_prefix stops cleanly at alias boundary.
            let mut tail = [0xEEu8; 8];
            arena.write_slice(b1 + len as u32 - 3, &[1, 2, 3]).unwrap();
            assert_eq!(arena.read_mapped_prefix(b0 + len as u32 - 3, &mut tail), 3);
            assert_eq!(&tail[..3], &[1, 2, 3]);
            assert_eq!(&tail[3..], &[0xEE; 5]);
        }
    }
}

#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
pub use imp::{FastmemArena, ARENA_GUARD_TAIL, ARENA_RESERVE, ARENA_SIZE};
