//! Cross-platform W->RX executable memory buffer management (`MAP_JIT` on macOS,
//! `mmap` + `mprotect` on Linux/Android, `VirtualAlloc` + `VirtualProtect` +
//! `FlushInstructionCache` on Windows, and external streaming buffers on Horizon).

use std::io::Read;

/// Owns a read-execute native code mapping produced by Quench or supplied externally.
pub struct ExecBuffer {
    rx_ptr: *const u8,
    rw_ptr: *mut u8,
    len: usize,
    drop_fn: Option<Box<dyn FnOnce() + Send>>,
}

unsafe impl Send for ExecBuffer {}
unsafe impl Sync for ExecBuffer {}

impl ExecBuffer {
    /// Wraps externally-allocated executable code memory (such as libnx `jitCreate`).
    ///
    /// # Safety
    /// `rx_ptr` must point to `len` readable and executable bytes valid until `drop_fn` runs.
    pub unsafe fn from_external(
        rx_ptr: *const u8,
        len: usize,
        drop_fn: Option<Box<dyn FnOnce() + Send>>,
    ) -> Self {
        Self {
            rx_ptr,
            rw_ptr: core::ptr::null_mut(),
            len,
            drop_fn,
        }
    }

    #[cfg(not(target_os = "horizon"))]
    pub fn exec_copy(bytes: &[u8]) -> Result<Self, String> {
        Self::exec_stream(bytes.len(), |dst| {
            dst.copy_from_slice(bytes);
            Ok(())
        })
    }

    #[cfg(not(target_os = "horizon"))]
    pub fn exec_copy_patchable(bytes: &[u8]) -> Result<Self, String> {
        Self::exec_stream_patchable(bytes.len(), |dst| {
            dst.copy_from_slice(bytes);
            Ok(())
        })
    }

    #[cfg(not(target_os = "horizon"))]
    pub fn exec_stream(
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        #[cfg(unix)]
        {
            Self::mmap_stream(len, fill)
        }
        #[cfg(windows)]
        {
            Self::win_alloc_stream(len, fill)
        }
    }

    /// Allocates an executable buffer that supports concurrent cold-stub backpatching:
    /// dual RW+RX shared mapping on Linux/Android (falling back to non-patchable W^X
    /// `mmap_stream` if dual mapping is denied by the kernel/sandbox), `MAP_JIT` on
    /// macOS (with per-thread APRR toggle on Apple Silicon; RWX on Intel macOS), and
    /// `VirtualAlloc` on Windows (transient `PAGE_EXECUTE_READWRITE` under `MUTATE_LOCK`).
    #[cfg(not(target_os = "horizon"))]
    pub fn exec_stream_patchable(
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let page_size = unix_page_size();
            let alloc_len = len
                .max(page_size)
                .checked_next_multiple_of(page_size)
                .ok_or_else(|| "executable buffer size overflow".to_owned())?;
            match create_dual_shared_mapping(alloc_len) {
                Ok((rw_ptr, rx_ptr)) => {
                    Self::finish_dual_mapping(rw_ptr, rx_ptr, alloc_len, len, fill)
                }
                Err(_) => Self::mmap_stream(len, fill),
            }
        }
        #[cfg(target_os = "macos")]
        {
            let mut buf = Self::mmap_stream(len, fill)?;
            buf.rw_ptr = buf.rx_ptr as *mut u8;
            Ok(buf)
        }
        #[cfg(windows)]
        {
            let mut buf = Self::win_alloc_stream(len, fill)?;
            buf.rw_ptr = buf.rx_ptr as *mut u8;
            Ok(buf)
        }
    }

    #[cfg(all(unix, not(target_os = "horizon")))]
    pub fn mmap_copy(bytes: &[u8]) -> Result<Self, String> {
        Self::mmap_stream(bytes.len(), |dst| {
            dst.copy_from_slice(bytes);
            Ok(())
        })
    }

    #[cfg(target_os = "macos")]
    pub fn mmap_stream(
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        #[cfg(target_arch = "aarch64")]
        struct JitWriteGuard;
        #[cfg(target_arch = "aarch64")]
        impl JitWriteGuard {
            fn enter() -> Self {
                extern "C" {
                    fn pthread_jit_write_protect_np(enabled: libc::c_int);
                }
                unsafe { pthread_jit_write_protect_np(0) };
                Self
            }
        }
        #[cfg(target_arch = "aarch64")]
        impl Drop for JitWriteGuard {
            fn drop(&mut self) {
                extern "C" {
                    fn pthread_jit_write_protect_np(enabled: libc::c_int);
                }
                unsafe { pthread_jit_write_protect_np(1) };
            }
        }

        extern "C" {
            fn sys_icache_invalidate(start: *mut libc::c_void, len: usize);
        }

        let page_size = unix_page_size();
        let alloc_len = len
            .max(page_size)
            .checked_next_multiple_of(page_size)
            .ok_or_else(|| "executable buffer size overflow".to_owned())?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_JIT,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err("mmap(MAP_JIT) failed for executable buffer".to_owned());
        }
        let munmap_guard = MunmapGuard {
            ptr,
            len: alloc_len,
        };
        let rw = ptr as *mut u8;
        {
            #[cfg(target_arch = "aarch64")]
            let _guard = JitWriteGuard::enter();
            fill(unsafe { std::slice::from_raw_parts_mut(rw, len) })?;
        }
        unsafe {
            sys_icache_invalidate(rw as *mut libc::c_void, len);
        }
        let addr = ptr as usize;
        let drop_fn: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
            libc::munmap(addr as *mut libc::c_void, alloc_len);
        });
        core::mem::forget(munmap_guard);
        Ok(Self {
            rx_ptr: rw as *const u8,
            rw_ptr: core::ptr::null_mut(),
            len,
            drop_fn: Some(drop_fn),
        })
    }

    #[cfg(all(unix, not(target_os = "horizon"), not(target_os = "macos")))]
    pub fn mmap_stream(
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        let page_size = unix_page_size();
        let alloc_len = len
            .max(page_size)
            .checked_next_multiple_of(page_size)
            .ok_or_else(|| "executable buffer size overflow".to_owned())?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err("mmap failed for executable buffer".to_owned());
        }
        let munmap_guard = MunmapGuard {
            ptr,
            len: alloc_len,
        };
        let rw = ptr as *mut u8;
        fill(unsafe { std::slice::from_raw_parts_mut(rw, len) })?;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            clear_icache(rw, len);
        }
        let rc = unsafe { libc::mprotect(ptr, alloc_len, libc::PROT_READ | libc::PROT_EXEC) };
        if rc != 0 {
            return Err("mprotect(PROT_READ | PROT_EXEC) failed".to_owned());
        }
        let addr = ptr as usize;
        let drop_fn: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
            libc::munmap(addr as *mut libc::c_void, alloc_len);
        });
        core::mem::forget(munmap_guard);
        Ok(Self {
            rx_ptr: rw as *const u8,
            rw_ptr: core::ptr::null_mut(),
            len,
            drop_fn: Some(drop_fn),
        })
    }

    #[cfg(all(unix, not(target_os = "horizon"), not(target_os = "macos")))]
    fn finish_dual_mapping(
        rw_ptr: *mut u8,
        rx_ptr: *const u8,
        alloc_len: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        let rw_guard = MunmapGuard {
            ptr: rw_ptr as *mut libc::c_void,
            len: alloc_len,
        };
        let rx_guard = MunmapGuard {
            ptr: rx_ptr as *mut libc::c_void,
            len: alloc_len,
        };
        fill(unsafe { std::slice::from_raw_parts_mut(rw_ptr, len) })?;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            clear_icache_dual(rw_ptr, rx_ptr, len);
        }
        let rw_addr = rw_ptr as usize;
        let rx_addr = rx_ptr as usize;
        let drop_fn: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
            libc::munmap(rx_addr as *mut libc::c_void, alloc_len);
            libc::munmap(rw_addr as *mut libc::c_void, alloc_len);
        });
        core::mem::forget(rx_guard);
        core::mem::forget(rw_guard);
        Ok(Self {
            rx_ptr,
            rw_ptr,
            len,
            drop_fn: Some(drop_fn),
        })
    }

    #[cfg(windows)]
    pub fn win_alloc_stream(
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Self, String> {
        extern "system" {
            fn VirtualAlloc(
                addr: *mut core::ffi::c_void,
                size: usize,
                fl_allocation_type: u32,
                fl_protect: u32,
            ) -> *mut core::ffi::c_void;
            fn VirtualProtect(
                addr: *mut core::ffi::c_void,
                size: usize,
                fl_new_protect: u32,
                lpfl_old_protect: *mut u32,
            ) -> i32;
            fn VirtualFree(
                addr: *mut core::ffi::c_void,
                size: usize,
                dw_free_type: u32,
            ) -> i32;
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn FlushInstructionCache(
                h_process: *mut core::ffi::c_void,
                lp_base_address: *const core::ffi::c_void,
                dw_size: usize,
            ) -> i32;
        }
        const MEM_COMMIT_RESERVE: u32 = 0x3000;
        const MEM_RELEASE: u32 = 0x8000;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_EXECUTE_READ: u32 = 0x20;

        let alloc_len = len
            .max(4096)
            .checked_next_multiple_of(4096)
            .ok_or_else(|| "executable buffer size overflow".to_owned())?;
        let ptr = unsafe {
            VirtualAlloc(
                core::ptr::null_mut(),
                alloc_len,
                MEM_COMMIT_RESERVE,
                PAGE_READWRITE,
            )
        };
        if ptr.is_null() {
            return Err("VirtualAlloc failed for executable buffer".to_owned());
        }
        struct VirtualFreeGuard {
            ptr: *mut core::ffi::c_void,
            free: unsafe extern "system" fn(*mut core::ffi::c_void, usize, u32) -> i32,
            mem_release: u32,
        }
        impl Drop for VirtualFreeGuard {
            fn drop(&mut self) {
                unsafe { (self.free)(self.ptr, 0, self.mem_release) };
            }
        }
        let free_guard = VirtualFreeGuard {
            ptr,
            free: VirtualFree,
            mem_release: MEM_RELEASE,
        };
        let rw = ptr as *mut u8;
        fill(unsafe { core::slice::from_raw_parts_mut(rw, len) })?;
        let mut old_protect = 0u32;
        if unsafe { VirtualProtect(ptr, alloc_len, PAGE_EXECUTE_READ, &mut old_protect) } == 0 {
            return Err("VirtualProtect(PAGE_EXECUTE_READ) failed".to_owned());
        }
        unsafe {
            FlushInstructionCache(GetCurrentProcess(), ptr, len);
        }
        let addr = ptr as usize;
        let drop_fn: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
            VirtualFree(addr as *mut core::ffi::c_void, 0, MEM_RELEASE);
        });
        core::mem::forget(free_guard);
        Ok(Self {
            rx_ptr: rw as *const u8,
            rw_ptr: core::ptr::null_mut(),
            len,
            drop_fn: Some(drop_fn),
        })
    }

    #[inline(always)]
    pub fn rx_ptr(&self) -> *const u8 {
        self.rx_ptr
    }

    #[inline(always)]
    pub fn rw_ptr(&self) -> *mut u8 {
        self.rw_ptr
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ExecBuffer {
    fn drop(&mut self) {
        if let Some(f) = self.drop_fn.take() {
            f();
        }
    }
}

#[cfg(all(unix, not(target_os = "horizon")))]
struct MunmapGuard {
    ptr: *mut libc::c_void,
    len: usize,
}

#[cfg(all(unix, not(target_os = "horizon")))]
impl Drop for MunmapGuard {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr, self.len) };
    }
}

#[cfg(all(unix, not(target_os = "horizon")))]
pub(crate) fn unix_page_size() -> usize {
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size > 0 {
        page_size as usize
    } else {
        4096
    }
}

#[cfg(all(unix, not(target_os = "horizon"), not(target_os = "macos")))]
fn map_dual_from_fd(
    fd: libc::c_int,
    alloc_len: usize,
) -> Result<(*mut u8, *const u8), (Option<i32>, String)> {
    let off_len = match libc::off_t::try_from(alloc_len) {
        Ok(v) => v,
        Err(_) => {
            unsafe { libc::close(fd) };
            return Err((
                None,
                format!("dual executable mapping length {alloc_len} overflows off_t"),
            ));
        }
    };
    loop {
        if unsafe { libc::ftruncate(fd, off_len) } == 0 {
            break;
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        unsafe { libc::close(fd) };
        return Err((
            err.raw_os_error(),
            format!("ftruncate({alloc_len}) failed for dual mapping: {err}"),
        ));
    }

    let rw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            alloc_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if rw == libc::MAP_FAILED {
        let err = std::io::Error::last_os_error();
        unsafe { libc::close(fd) };
        return Err((
            err.raw_os_error(),
            format!("mmap(RW, MAP_SHARED, {alloc_len}) failed: {err}"),
        ));
    }
    let rx = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            alloc_len,
            libc::PROT_READ | libc::PROT_EXEC,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    let _ = unsafe { libc::close(fd) };
    if rx == libc::MAP_FAILED {
        let err = std::io::Error::last_os_error();
        unsafe { libc::munmap(rw, alloc_len) };
        return Err((
            err.raw_os_error(),
            format!("mmap(RX, MAP_SHARED, {alloc_len}) failed: {err}"),
        ));
    }
    Ok((rw as *mut u8, rx as *const u8))
}

/// Creates a dual RW+RX shared anonymous mapping of `alloc_len` bytes on Linux/Android.
/// Uses `memfd_create` (`MFD_CLOEXEC`), falling back to `shm_open` + `shm_unlink` +
/// `fcntl(FD_CLOEXEC)` on non-Android Unix when `memfd_create` fails with
/// `ENOSYS`/`EPERM`/`EINVAL` or `mmap(RX)` fails with `EPERM`/`EACCES`.
#[cfg(all(unix, not(target_os = "horizon"), not(target_os = "macos")))]
pub(crate) fn create_dual_shared_mapping(alloc_len: usize) -> Result<(*mut u8, *const u8), String> {
    #[cfg(not(target_os = "android"))]
    let try_shm = || -> Result<libc::c_int, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SHM_SEQ: AtomicU64 = AtomicU64::new(0);
        let pid = unsafe { libc::getpid() } as u32;
        for _ in 0..64 {
            let seq = SHM_SEQ.fetch_add(1, Ordering::Relaxed);
            let name = format!("/qex_{pid:x}_{seq:x}\0");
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
                return Err(format!("shm_open failed for dual executable mapping: {err}"));
            }
        }
        Err("shm_open failed to allocate a unique name after 64 attempts".to_owned())
    };

    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        const MFD_CLOEXEC: libc::c_uint = 1;
        let name = b"quench_exec\0";
        let raw = unsafe {
            libc::syscall(libc::SYS_memfd_create, name.as_ptr(), MFD_CLOEXEC) as libc::c_int
        };
        if raw >= 0 {
            match map_dual_from_fd(raw, alloc_len) {
                Ok(pair) => return Ok(pair),
                #[cfg(not(target_os = "android"))]
                Err((Some(libc::EPERM | libc::EACCES), _)) => {
                    let shm_fd = try_shm()?;
                    return map_dual_from_fd(shm_fd, alloc_len).map_err(|(_, msg)| msg);
                }
                Err((_, msg)) => return Err(msg),
            }
        }
        let err = std::io::Error::last_os_error();
        #[cfg(not(target_os = "android"))]
        if matches!(
            err.raw_os_error(),
            Some(libc::ENOSYS | libc::EPERM | libc::EINVAL)
        ) {
            let shm_fd = try_shm()?;
            return map_dual_from_fd(shm_fd, alloc_len).map_err(|(_, msg)| msg);
        }
        Err(format!(
            "memfd_create failed for dual executable mapping: {err}"
        ))
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let shm_fd = try_shm()?;
        map_dual_from_fd(shm_fd, alloc_len).map_err(|(_, msg)| msg)
    }
}

/// Atomically patches one 32-bit AArch64 instruction at byte offset `off` and
/// invalidates the instruction cache line. Returns `false` if `rw_ptr` is null,
/// `off` is unaligned, or Windows `VirtualProtect` fails.
///
/// # Safety
/// `rx_ptr` and `rw_ptr` must alias the same patchable code mapping of at least
/// `off + 4` bytes.
#[cfg(all(target_arch = "aarch64", not(target_os = "horizon")))]
pub(crate) unsafe fn patch_code_u32(
    rx_ptr: *const u8,
    rw_ptr: *mut u8,
    off: usize,
    val: u32,
) -> bool {
    use core::sync::atomic::{AtomicU32, Ordering};
    if rw_ptr.is_null() || !off.is_multiple_of(4) {
        return false;
    }

    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_jit_write_protect_np(enabled: libc::c_int);
            fn sys_icache_invalidate(start: *mut libc::c_void, len: usize);
        }
        pthread_jit_write_protect_np(0);
        let slot = &*(rw_ptr.add(off) as *const AtomicU32);
        slot.store(val, Ordering::Release);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(rx_ptr.add(off) as *mut libc::c_void, 4);
        true
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let slot = &*(rw_ptr.add(off) as *const AtomicU32);
        slot.store(val, Ordering::Release);
        clear_icache_dual(rw_ptr.add(off), rx_ptr.add(off), 4);
        true
    }
    #[cfg(windows)]
    {
        extern "system" {
            fn VirtualProtect(
                addr: *mut core::ffi::c_void,
                size: usize,
                fl_new_protect: u32,
                lpfl_old_protect: *mut u32,
            ) -> i32;
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn FlushInstructionCache(
                h_process: *mut core::ffi::c_void,
                lp_base_address: *const core::ffi::c_void,
                dw_size: usize,
            ) -> i32;
        }
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;
        let page_base = (rw_ptr.add(off) as usize) & !0xFFF;
        let mut old_prot = 0u32;
        if VirtualProtect(
            page_base as *mut core::ffi::c_void,
            4096,
            PAGE_EXECUTE_READWRITE,
            &mut old_prot,
        ) == 0
        {
            return false;
        }
        let slot = &*(rw_ptr.add(off) as *const AtomicU32);
        slot.store(val, Ordering::Release);
        FlushInstructionCache(GetCurrentProcess(), rx_ptr.add(off) as *const core::ffi::c_void, 4);
        let mut tmp = 0u32;
        VirtualProtect(
            page_base as *mut core::ffi::c_void,
            4096,
            old_prot,
            &mut tmp,
        );
        true
    }
}

/// Atomically patches a 5-byte `x86_64` `jmp rel32` (`E9 xx xx xx xx`) at `off`
/// using a single aligned 64-bit store so concurrent readers never see a torn
/// branch displacement. Returns `false` if `(off & 7) + 5 > 8` or `rw_ptr` is null.
///
/// # Safety
/// `rx_ptr` and `rw_ptr` must alias the same patchable code mapping covering
/// the containing 8-byte aligned qword at `off & !7`.
#[cfg(all(target_arch = "x86_64", not(target_os = "horizon")))]
pub(crate) unsafe fn patch_code_x64_jmp5(
    rx_ptr: *const u8,
    rw_ptr: *mut u8,
    off: usize,
    rel32: i32,
) -> bool {
    use core::sync::atomic::{AtomicU64, Ordering};
    if rw_ptr.is_null() {
        return false;
    }
    let in_q = off & 7;
    if in_q + 5 > 8 {
        return false;
    }
    let qword_off = off & !7;
    let slot = &*(rw_ptr.add(qword_off) as *const AtomicU64);
    let cur = slot.load(Ordering::Relaxed);
    let mut bytes = cur.to_le_bytes();
    bytes[in_q] = 0xE9;
    bytes[in_q + 1..in_q + 5].copy_from_slice(&rel32.to_le_bytes());
    let next = u64::from_le_bytes(bytes);

    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sys_icache_invalidate(start: *mut libc::c_void, len: usize);
        }
        slot.store(next, Ordering::Release);
        sys_icache_invalidate(rx_ptr.add(off) as *mut libc::c_void, 5);
        true
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = rx_ptr;
        slot.store(next, Ordering::Release);
        true
    }
    #[cfg(windows)]
    {
        extern "system" {
            fn VirtualProtect(
                addr: *mut core::ffi::c_void,
                size: usize,
                fl_new_protect: u32,
                lpfl_old_protect: *mut u32,
            ) -> i32;
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn FlushInstructionCache(
                h_process: *mut core::ffi::c_void,
                lp_base_address: *const core::ffi::c_void,
                dw_size: usize,
            ) -> i32;
        }
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;
        let page_base = (rw_ptr.add(qword_off) as usize) & !0xFFF;
        let mut old_prot = 0u32;
        if VirtualProtect(
            page_base as *mut core::ffi::c_void,
            4096,
            PAGE_EXECUTE_READWRITE,
            &mut old_prot,
        ) == 0
        {
            return false;
        }
        slot.store(next, Ordering::Release);
        FlushInstructionCache(GetCurrentProcess(), rx_ptr.add(off) as *const core::ffi::c_void, 5);
        let mut tmp = 0u32;
        VirtualProtect(
            page_base as *mut core::ffi::c_void,
            4096,
            old_prot,
            &mut tmp,
        );
        true
    }
}

/// Cleans data cache lines via `rw_ptr` (the VA where stores occurred), issues
/// `dsb ish`, invalidates instruction cache lines via `rx_ptr`, and finishes
/// with `dsb ish; isb`.
#[cfg(all(
    unix,
    not(target_os = "horizon"),
    not(target_os = "macos"),
    target_arch = "aarch64"
))]
pub(crate) unsafe fn clear_icache_dual(rw_ptr: *const u8, rx_ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let ctr: u64;
    unsafe { core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nostack, nomem, preserves_flags)) };
    let dline = 4usize << ((ctr >> 16) & 0xF);
    let iline = 4usize << (ctr & 0xF);
    let d_end = (rw_ptr as usize).saturating_add(len);
    let i_end = (rx_ptr as usize).saturating_add(len);

    let mut addr = (rw_ptr as usize) & !(dline - 1);
    while addr < d_end {
        unsafe { core::arch::asm!("dc cvau, {}", in(reg) addr, options(nostack, preserves_flags)) };
        addr += dline;
    }
    unsafe { core::arch::asm!("dsb ish", options(nostack, preserves_flags)) };
    let mut addr = (rx_ptr as usize) & !(iline - 1);
    while addr < i_end {
        unsafe { core::arch::asm!("ic ivau, {}", in(reg) addr, options(nostack, preserves_flags)) };
        addr += iline;
    }
    unsafe { core::arch::asm!("dsb ish\n\tisb", options(nostack, preserves_flags)) };
}

#[cfg(all(
    unix,
    not(target_os = "horizon"),
    not(target_os = "macos"),
    target_arch = "aarch64"
))]
pub(crate) unsafe fn clear_icache(ptr: *const u8, len: usize) {
    unsafe { clear_icache_dual(ptr, ptr, len) };
}

/// Streams `dst.len()` bytes from `r` through a reusable 1 MiB heap buffer before
/// copying into `dst` from userspace (avoiding `EFAULT` when `dst` is `MAP_JIT` on macOS).
pub(crate) fn read_exact_staged<R: Read>(r: &mut R, dst: &mut [u8]) -> std::io::Result<()> {
    const STAGE_BYTES: usize = 1 << 20;
    let mut stage = vec![0u8; STAGE_BYTES.min(dst.len())];
    let mut offset = 0;
    while offset < dst.len() {
        let chunk_len = stage.len().min(dst.len() - offset);
        r.read_exact(&mut stage[..chunk_len])?;
        dst[offset..offset + chunk_len].copy_from_slice(&stage[..chunk_len]);
        offset += chunk_len;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(unix, not(target_os = "horizon")))]
    #[test]
    fn unix_page_size_is_valid_power_of_two() {
        let ps = unix_page_size();
        assert!(ps >= 4096 && ps.is_power_of_two(), "unexpected page size: {ps}");
    }

    #[cfg(all(unix, not(target_os = "horizon")))]
    #[test]
    fn mmap_stream_copies_bytes_and_handles_fill_error() {
        let payload = [0x90u8, 0xC3, 0x90, 0xC3];
        let buf = ExecBuffer::mmap_stream(payload.len(), |dst| {
            dst.copy_from_slice(&payload);
            Ok(())
        })
        .unwrap();
        assert_eq!(buf.len(), payload.len());
        let read_back = unsafe { std::slice::from_raw_parts(buf.rx_ptr(), buf.len()) };
        assert_eq!(read_back, &payload);

        let err = ExecBuffer::mmap_stream(16, |_| Err("simulated fill failure".to_owned()));
        assert!(err.is_err());
    }

    #[test]
    fn read_exact_staged_handles_multi_chunk_and_short_eof() {
        let src: Vec<u8> = (0..(2 * 1024 * 1024 + 137))
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let mut dst = vec![0u8; src.len()];
        let mut cursor = std::io::Cursor::new(&src);
        read_exact_staged(&mut cursor, &mut dst).expect("multi-chunk staged read succeeds");
        assert_eq!(dst, src);

        let mut short_dst = vec![0u8; 64];
        let mut short_src = std::io::Cursor::new(&src[..32]);
        let err = read_exact_staged(&mut short_src, &mut short_dst).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    }
}
