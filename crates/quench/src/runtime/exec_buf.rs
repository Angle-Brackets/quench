//! Cross-platform W->RX executable memory buffer management (`MAP_JIT` on macOS,
//! `mmap` + `mprotect` on Linux/Android, `VirtualAlloc` + `VirtualProtect` +
//! `FlushInstructionCache` on Windows, and external streaming buffers on Horizon).

use std::io::Read;

/// Owns a read-execute native code mapping produced by Quench or supplied externally.
pub struct ExecBuffer {
    rx_ptr: *const u8,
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
        Self { rx_ptr, len, drop_fn }
    }

    #[cfg(not(target_os = "horizon"))]
    pub fn exec_copy(bytes: &[u8]) -> Result<Self, String> {
        Self::exec_stream(bytes.len(), |dst| {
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
            len,
            drop_fn: Some(drop_fn),
        })
    }

    #[inline(always)]
    pub fn rx_ptr(&self) -> *const u8 {
        self.rx_ptr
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

#[cfg(all(
    unix,
    not(target_os = "horizon"),
    not(target_os = "macos"),
    target_arch = "aarch64"
))]
pub(crate) unsafe fn clear_icache(ptr: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let ctr: u64;
    unsafe { core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nostack, nomem, preserves_flags)) };
    let dline = 4usize << ((ctr >> 16) & 0xF);
    let iline = 4usize << (ctr & 0xF);
    let end = (ptr as usize).saturating_add(len);

    let mut addr = (ptr as usize) & !(dline - 1);
    while addr < end {
        unsafe { core::arch::asm!("dc cvau, {}", in(reg) addr, options(nostack, preserves_flags)) };
        addr += dline;
    }
    unsafe { core::arch::asm!("dsb ish", options(nostack, preserves_flags)) };
    let mut addr = (ptr as usize) & !(iline - 1);
    while addr < end {
        unsafe { core::arch::asm!("ic ivau, {}", in(reg) addr, options(nostack, preserves_flags)) };
        addr += iline;
    }
    unsafe { core::arch::asm!("dsb ish\n\tisb", options(nostack, preserves_flags)) };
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
