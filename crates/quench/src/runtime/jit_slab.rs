//! Strict W^X dynamic executable slab allocator for lazy on-demand compilation.
//!
//! Reserves a contiguous executable address range (up to [`MAX_SLAB_BYTES`] so
//! AArch64 `BL rel26` displacements stay within ±128 MiB) and appends code
//! chunks strictly through W->RX transitions:
//! - **Linux / Android:** `mmap(PROT_NONE | MAP_NORESERVE)` with per-append
//!   `mprotect(PROT_READ | PROT_WRITE)` -> write -> icache flush ->
//!   `mprotect(PROT_READ | PROT_EXEC)`.
//! - **macOS:** `mmap(MAP_JIT)` with `pthread_jit_write_protect_np` toggling on
//!   Apple Silicon and `sys_icache_invalidate`.
//! - **Windows:** `VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS)` with lazy
//!   `MEM_COMMIT` / `VirtualProtect(PAGE_READWRITE)` -> write ->
//!   `VirtualProtect(PAGE_EXECUTE_READ)` -> `FlushInstructionCache`.
//! - **Horizon / dual-mapped external:** caller-supplied RW/RX alias pointers
//!   via [`JitSlab::from_dual_external`].

/// Default dynamic JIT slab reservation (`8 MiB`).
pub const DEFAULT_SLAB_BYTES: usize = 8 * 1024 * 1024;

/// Maximum dynamic JIT slab reservation (`64 MiB`), keeping AArch64 `BL rel26`
/// displacements (±128 MiB) safely in range within the slab.
pub const MAX_SLAB_BYTES: usize = 64 * 1024 * 1024;

#[cfg(windows)]
mod win {
    extern "system" {
        pub fn VirtualAlloc(
            addr: *mut core::ffi::c_void,
            size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut core::ffi::c_void;
        pub fn VirtualProtect(
            addr: *mut core::ffi::c_void,
            size: usize,
            fl_new_protect: u32,
            lpfl_old_protect: *mut u32,
        ) -> i32;
        pub fn VirtualFree(
            addr: *mut core::ffi::c_void,
            size: usize,
            dw_free_type: u32,
        ) -> i32;
        pub fn GetCurrentProcess() -> *mut core::ffi::c_void;
        pub fn FlushInstructionCache(
            h_process: *mut core::ffi::c_void,
            lp_base_address: *const core::ffi::c_void,
            dw_size: usize,
        ) -> i32;
    }

    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_NOACCESS: u32 = 0x01;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;
}

/// Bump-allocated, W^X executable code slab supporting incremental appends.
///
/// `JitSlab` is `Send` but intentionally `!Sync`; callers must not execute code
/// from a page while [`Self::append_aligned`] is modifying that page on
/// single-mapped hosts.
pub struct JitSlab {
    rx_base: *const u8,
    rw_base: *mut u8,
    capacity: usize,
    len: usize,
    // Used by Linux/Android/Windows incremental slabs and tests; unused on macOS MAP_JIT.
    #[allow(dead_code)]
    committed: usize,
    #[allow(dead_code)]
    page_size: usize,
    dual_external: bool,
    patchable: bool,
    sync_fn: Option<Box<dyn Fn(usize, usize) + Send>>,
    drop_fn: Option<Box<dyn FnOnce() + Send>>,
}

// SAFETY: `JitSlab` exclusively owns its mapping (or external dual mapping
// callbacks, which are `Send`) and is `!Sync`, so ownership may move between
// threads without unsynchronized concurrent mutation.
unsafe impl Send for JitSlab {}

impl Drop for JitSlab {
    fn drop(&mut self) {
        if let Some(f) = self.drop_fn.take() {
            f();
        }
    }
}

impl JitSlab {
    /// Reserves a new W^X executable slab of at least `capacity` bytes (rounded
    /// up to the host page size), failing if `capacity == 0` or the rounded
    /// size exceeds [`MAX_SLAB_BYTES`].
    #[cfg(not(target_os = "horizon"))]
    pub fn new(capacity: usize) -> Result<Self, String> {
        #[cfg(unix)]
        let page_size = crate::runtime::exec_buf::unix_page_size();
        #[cfg(not(unix))]
        let page_size = 4096usize;

        if page_size == 0 || !page_size.is_power_of_two() {
            return Err(format!("invalid host page size for JitSlab: {page_size}"));
        }
        if capacity == 0 {
            return Err("JitSlab capacity must be greater than zero".to_owned());
        }
        if capacity > MAX_SLAB_BYTES {
            return Err(format!(
                "JitSlab capacity {capacity} exceeds MAX_SLAB_BYTES ({MAX_SLAB_BYTES})"
            ));
        }
        let alloc_cap = capacity.checked_next_multiple_of(page_size).ok_or_else(|| {
            format!("JitSlab capacity {capacity} overflows page alignment {page_size}")
        })?;
        if alloc_cap > MAX_SLAB_BYTES {
            return Err(format!(
                "JitSlab page-aligned capacity {alloc_cap} exceeds MAX_SLAB_BYTES ({MAX_SLAB_BYTES})"
            ));
        }

        #[cfg(target_os = "macos")]
        {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    alloc_cap,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(format!(
                    "mmap(MAP_JIT, {alloc_cap} bytes) failed for JitSlab: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let addr = ptr as usize;
            let drop_fn: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
                libc::munmap(addr as *mut libc::c_void, alloc_cap);
            });
            Ok(Self {
                rx_base: ptr as *const u8,
                rw_base: ptr as *mut u8,
                capacity: alloc_cap,
                len: 0,
                committed: alloc_cap,
                page_size,
                dual_external: false,
                patchable: false,
                sync_fn: None,
                drop_fn: Some(drop_fn),
            })
        }

        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    alloc_cap,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(format!(
                    "mmap(PROT_NONE, {alloc_cap} bytes) failed for JitSlab: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let addr = ptr as usize;
            let drop_fn: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
                libc::munmap(addr as *mut libc::c_void, alloc_cap);
            });
            Ok(Self {
                rx_base: ptr as *const u8,
                rw_base: ptr as *mut u8,
                capacity: alloc_cap,
                len: 0,
                committed: 0,
                page_size,
                dual_external: false,
                patchable: false,
                sync_fn: None,
                drop_fn: Some(drop_fn),
            })
        }

        #[cfg(windows)]
        {
            let ptr = unsafe {
                win::VirtualAlloc(
                    core::ptr::null_mut(),
                    alloc_cap,
                    win::MEM_RESERVE,
                    win::PAGE_NOACCESS,
                )
            };
            if ptr.is_null() {
                return Err(format!(
                    "VirtualAlloc(MEM_RESERVE, {alloc_cap} bytes) failed for JitSlab: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let addr = ptr as usize;
            let drop_fn: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
                win::VirtualFree(addr as *mut core::ffi::c_void, 0, win::MEM_RELEASE);
            });
            Ok(Self {
                rx_base: ptr as *const u8,
                rw_base: ptr as *mut u8,
                capacity: alloc_cap,
                len: 0,
                committed: 0,
                page_size,
                dual_external: false,
                patchable: false,
                sync_fn: None,
                drop_fn: Some(drop_fn),
            })
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = alloc_cap;
            Err("JitSlab::new is not supported on this OS".to_owned())
        }
    }

    /// Wraps an externally-allocated dual-mapped RW/RX slab (such as Horizon
    /// libnx `jitCreate`).
    ///
    /// # Safety
    /// - `rw_ptr` must be valid for writes and `rx_ptr` must be valid for reads
    ///   and execution across `capacity` bytes until `drop_fn` runs (or for the
    ///   lifetime of this `JitSlab` if `drop_fn` is `None`).
    /// - If provided, `sync_fn(offset, len)` must make writes performed through
    ///   `rw_ptr[offset..offset + len]` visible for execution through `rx_ptr`.
    pub unsafe fn from_dual_external(
        rw_ptr: *mut u8,
        rx_ptr: *const u8,
        capacity: usize,
        sync_fn: Option<Box<dyn Fn(usize, usize) + Send>>,
        drop_fn: Option<Box<dyn FnOnce() + Send>>,
    ) -> Self {
        debug_assert!(!rw_ptr.is_null());
        debug_assert!(!rx_ptr.is_null());
        debug_assert!(capacity > 0 && capacity <= MAX_SLAB_BYTES);

        #[cfg(all(unix, not(target_os = "horizon")))]
        let page_size = crate::runtime::exec_buf::unix_page_size();
        #[cfg(not(all(unix, not(target_os = "horizon"))))]
        let page_size = 4096usize;

        Self {
            rx_base: rx_ptr,
            rw_base: rw_ptr,
            capacity,
            len: 0,
            committed: capacity,
            page_size,
            dual_external: true,
            patchable: false,
            sync_fn,
            drop_fn,
        }
    }

    /// Reserves a slab that supports concurrent cold-stub backpatching: dual
    /// RW+RX shared mapping on Linux/Android (falling back to non-patchable
    /// W^X [`Self::new`] if dual mapping is denied), `MAP_JIT` on macOS (APRR
    /// toggle on Apple Silicon; RWX on Intel macOS), and `VirtualAlloc` on
    /// Windows (transient `PAGE_EXECUTE_READWRITE` under `MUTATE_LOCK`).
    #[cfg(not(target_os = "horizon"))]
    pub fn new_patchable(capacity: usize) -> Result<Self, String> {
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let page_size = crate::runtime::exec_buf::unix_page_size();
            if page_size == 0 || !page_size.is_power_of_two() {
                return Err(format!("invalid host page size for JitSlab: {page_size}"));
            }
            if capacity == 0 {
                return Err("JitSlab capacity must be greater than zero".to_owned());
            }
            if capacity > MAX_SLAB_BYTES {
                return Err(format!(
                    "JitSlab capacity {capacity} exceeds MAX_SLAB_BYTES ({MAX_SLAB_BYTES})"
                ));
            }
            let alloc_cap = capacity.checked_next_multiple_of(page_size).ok_or_else(|| {
                format!("JitSlab capacity {capacity} overflows page alignment {page_size}")
            })?;
            if alloc_cap > MAX_SLAB_BYTES {
                return Err(format!(
                    "JitSlab page-aligned capacity {alloc_cap} exceeds MAX_SLAB_BYTES ({MAX_SLAB_BYTES})"
                ));
            }
            let Ok((rw_ptr, rx_ptr)) =
                crate::runtime::exec_buf::create_dual_shared_mapping(alloc_cap)
            else {
                return Self::new(capacity);
            };
            let rw_addr = rw_ptr as usize;
            let rx_addr = rx_ptr as usize;
            #[cfg(target_arch = "aarch64")]
            let sync_fn: Option<Box<dyn Fn(usize, usize) + Send>> =
                Some(Box::new(move |off, len| unsafe {
                    crate::runtime::exec_buf::clear_icache_dual(
                        (rw_addr as *const u8).add(off),
                        (rx_addr as *const u8).add(off),
                        len,
                    );
                }));
            #[cfg(not(target_arch = "aarch64"))]
            let sync_fn: Option<Box<dyn Fn(usize, usize) + Send>> = None;
            let drop_fn: Box<dyn FnOnce() + Send> = Box::new(move || unsafe {
                libc::munmap(rx_addr as *mut libc::c_void, alloc_cap);
                libc::munmap(rw_addr as *mut libc::c_void, alloc_cap);
            });
            let mut slab = unsafe {
                Self::from_dual_external(rw_ptr, rx_ptr, alloc_cap, sync_fn, Some(drop_fn))
            };
            slab.patchable = true;
            Ok(slab)
        }
        #[cfg(any(target_os = "macos", windows))]
        {
            let mut slab = Self::new(capacity)?;
            slab.patchable = true;
            Ok(slab)
        }
    }

    /// Returns the next offset `>= self.len()` aligned to `align` (treating `0`
    /// as `1`), or `None` if `align` is not a power of two or rounding overflows.
    #[inline]
    pub fn next_aligned_offset(&self, align: usize) -> Option<usize> {
        let a = align.max(1);
        if !a.is_power_of_two() {
            return None;
        }
        self.len.checked_next_multiple_of(a)
    }

    /// Returns the aligned start offset if `byte_len` bytes fit at `align`
    /// within [`Self::capacity`], or `None` otherwise.
    #[inline]
    pub fn can_fit(&self, align: usize, byte_len: usize) -> Option<usize> {
        let aligned_off = self.next_aligned_offset(align)?;
        let end = aligned_off.checked_add(byte_len)?;
        (end <= self.capacity).then_some(aligned_off)
    }

    /// Appends `bytes` at the next `align`-aligned offset, filling any
    /// inter-chunk padding with NOP (`0x90`) on `x86_64` or `0x00` elsewhere.
    ///
    /// Returns `(aligned_offset, rx_ptr)` pointing to the start of `bytes` in
    /// the executable view.
    pub fn append_aligned(&mut self, align: usize, bytes: &[u8]) -> Result<(usize, *const u8), String> {
        let aligned_off = self.can_fit(align, bytes.len()).ok_or_else(|| {
            format!(
                "JitSlab cannot fit {} bytes at align {align} (len={}, capacity={})",
                bytes.len(),
                self.len,
                self.capacity
            )
        })?;
        if bytes.is_empty() && aligned_off == self.len {
            return Ok((aligned_off, unsafe { self.rx_base.add(aligned_off) }));
        }

        let pad_start = self.len;
        let write_end = aligned_off + bytes.len();
        let pad_byte: u8 = if cfg!(target_arch = "x86_64") {
            0x90
        } else {
            0x00
        };

        if self.dual_external {
            unsafe {
                self.write_chunk(pad_start, aligned_off, pad_byte, bytes);
            }
            if let Some(sync) = &self.sync_fn {
                sync(pad_start, write_end - pad_start);
            }
        } else {
            self.append_native(pad_start, aligned_off, pad_byte, bytes)?;
        }

        self.len = write_end;
        Ok((aligned_off, unsafe { self.rx_base.add(aligned_off) }))
    }

    /// Resets the bump cursor to `0` for reuse outside guest execution while
    /// keeping the reservation and committed RX pages intact.
    #[inline]
    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Returns the base executable pointer of the slab.
    #[inline(always)]
    pub fn rx_ptr(&self) -> *const u8 {
        self.rx_base
    }

    /// Returns the writable alias pointer for backpatching, or null if this slab
    /// was not created with [`Self::new_patchable`].
    #[inline(always)]
    pub fn patch_rw_ptr(&self) -> *mut u8 {
        if self.patchable {
            self.rw_base
        } else {
            core::ptr::null_mut()
        }
    }

    /// Returns the number of bytes currently allocated from the slab.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns the total byte capacity of the slab.
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of unallocated bytes remaining in the slab.
    #[inline(always)]
    pub fn remaining(&self) -> usize {
        self.capacity - self.len
    }

    /// Returns `true` if no bytes are currently allocated from the slab.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// # Safety
    /// Caller must ensure `rw_base[pad_start..aligned_off + bytes.len()]` is
    /// mapped and writable for the duration of the call.
    #[inline]
    unsafe fn write_chunk(
        &mut self,
        pad_start: usize,
        aligned_off: usize,
        pad_byte: u8,
        bytes: &[u8],
    ) {
        let pad_len = aligned_off - pad_start;
        if pad_len > 0 {
            unsafe {
                core::ptr::write_bytes(self.rw_base.add(pad_start), pad_byte, pad_len);
            }
        }
        if !bytes.is_empty() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.rw_base.add(aligned_off),
                    bytes.len(),
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn append_native(
        &mut self,
        pad_start: usize,
        aligned_off: usize,
        pad_byte: u8,
        bytes: &[u8],
    ) -> Result<(), String> {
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

        let dirty_len = aligned_off + bytes.len() - pad_start;
        {
            #[cfg(target_arch = "aarch64")]
            let _guard = JitWriteGuard::enter();
            unsafe {
                self.write_chunk(pad_start, aligned_off, pad_byte, bytes);
            }
        }
        unsafe {
            sys_icache_invalidate(
                self.rx_base.add(pad_start) as *mut libc::c_void,
                dirty_len,
            );
        }
        Ok(())
    }

    #[cfg(all(unix, not(target_os = "horizon"), not(target_os = "macos")))]
    fn append_native(
        &mut self,
        pad_start: usize,
        aligned_off: usize,
        pad_byte: u8,
        bytes: &[u8],
    ) -> Result<(), String> {
        let write_end = aligned_off + bytes.len();
        let dirty_len = write_end - pad_start;
        let page_mask = self.page_size - 1;
        let page_start = pad_start & !page_mask;
        let page_end = write_end.checked_next_multiple_of(self.page_size).ok_or_else(|| {
            format!("JitSlab page end overflow for write_end={write_end}")
        })?;
        let old_committed = self.committed;
        let region_len = page_end - page_start;
        let page_ptr = unsafe { self.rw_base.add(page_start) as *mut libc::c_void };

        let rc = unsafe { libc::mprotect(page_ptr, region_len, libc::PROT_READ | libc::PROT_WRITE) };
        if rc != 0 {
            return Err(format!(
                "mprotect(PROT_READ | PROT_WRITE) failed for JitSlab range [0x{page_start:X}, 0x{page_end:X}): {}",
                std::io::Error::last_os_error()
            ));
        }

        struct RestoreRxGuard {
            ptr: *mut libc::c_void,
            len: usize,
        }
        impl Drop for RestoreRxGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = libc::mprotect(self.ptr, self.len, libc::PROT_READ | libc::PROT_EXEC);
                }
            }
        }
        let rx_guard = (page_start < old_committed).then(|| RestoreRxGuard {
            ptr: page_ptr,
            len: old_committed.min(page_end) - page_start,
        });

        unsafe {
            self.write_chunk(pad_start, aligned_off, pad_byte, bytes);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            crate::runtime::exec_buf::clear_icache(self.rx_base.add(pad_start), dirty_len);
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = dirty_len;

        let rc = unsafe { libc::mprotect(page_ptr, region_len, libc::PROT_READ | libc::PROT_EXEC) };
        if rc != 0 {
            return Err(format!(
                "mprotect(PROT_READ | PROT_EXEC) failed for JitSlab range [0x{page_start:X}, 0x{page_end:X}): {}",
                std::io::Error::last_os_error()
            ));
        }
        if let Some(guard) = rx_guard {
            core::mem::forget(guard);
        }
        self.committed = self.committed.max(page_end);
        Ok(())
    }

    #[cfg(windows)]
    fn append_native(
        &mut self,
        pad_start: usize,
        aligned_off: usize,
        pad_byte: u8,
        bytes: &[u8],
    ) -> Result<(), String> {
        let write_end = aligned_off + bytes.len();
        let dirty_len = write_end - pad_start;
        let page_mask = self.page_size - 1;
        let page_start = pad_start & !page_mask;
        let page_end = write_end.checked_next_multiple_of(self.page_size).ok_or_else(|| {
            format!("JitSlab page end overflow for write_end={write_end}")
        })?;

        let old_committed = self.committed;
        if page_end > old_committed {
            let commit_start = old_committed;
            let commit_len = page_end - commit_start;
            let ptr = unsafe {
                win::VirtualAlloc(
                    self.rw_base.add(commit_start) as *mut core::ffi::c_void,
                    commit_len,
                    win::MEM_COMMIT,
                    win::PAGE_READWRITE,
                )
            };
            if ptr.is_null() {
                return Err(format!(
                    "VirtualAlloc(MEM_COMMIT, PAGE_READWRITE) failed for JitSlab range [0x{commit_start:X}, 0x{page_end:X}): {}",
                    std::io::Error::last_os_error()
                ));
            }
            self.committed = page_end;
        }

        struct RestoreRxGuard {
            ptr: *mut core::ffi::c_void,
            len: usize,
        }
        impl Drop for RestoreRxGuard {
            fn drop(&mut self) {
                let mut old_protect = 0u32;
                unsafe {
                    let _ = win::VirtualProtect(
                        self.ptr,
                        self.len,
                        win::PAGE_EXECUTE_READ,
                        &mut old_protect,
                    );
                }
            }
        }
        let mut rx_guard = None;
        if page_start < old_committed {
            let rw_ptr = unsafe { self.rw_base.add(page_start) as *mut core::ffi::c_void };
            let rw_len = old_committed.min(page_end) - page_start;
            let mut old_protect = 0u32;
            let ok = unsafe {
                win::VirtualProtect(rw_ptr, rw_len, win::PAGE_READWRITE, &mut old_protect)
            };
            if ok == 0 {
                return Err(format!(
                    "VirtualProtect(PAGE_READWRITE) failed for JitSlab range [0x{page_start:X}, 0x{:X}): {}",
                    page_start + rw_len,
                    std::io::Error::last_os_error()
                ));
            }
            rx_guard = Some(RestoreRxGuard {
                ptr: rw_ptr,
                len: rw_len,
            });
        }

        unsafe {
            self.write_chunk(pad_start, aligned_off, pad_byte, bytes);
        }

        let mut old_protect = 0u32;
        let ok = unsafe {
            win::VirtualProtect(
                self.rw_base.add(page_start) as *mut core::ffi::c_void,
                page_end - page_start,
                win::PAGE_EXECUTE_READ,
                &mut old_protect,
            )
        };
        if ok == 0 {
            return Err(format!(
                "VirtualProtect(PAGE_EXECUTE_READ) failed for JitSlab range [0x{page_start:X}, 0x{page_end:X}): {}",
                std::io::Error::last_os_error()
            ));
        }
        if let Some(guard) = rx_guard {
            core::mem::forget(guard);
        }
        unsafe {
            win::FlushInstructionCache(
                win::GetCurrentProcess(),
                self.rx_base.add(pad_start) as *const core::ffi::c_void,
                dirty_len,
            );
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    fn append_native(
        &mut self,
        _pad_start: usize,
        _aligned_off: usize,
        _pad_byte: u8,
        _bytes: &[u8],
    ) -> Result<(), String> {
        Err("JitSlab::append_aligned is not supported for native slabs on this OS".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    #[cfg(not(target_os = "horizon"))]
    #[test]
    fn reject_invalid_capacities() {
        assert!(JitSlab::new(0).is_err());
        assert!(JitSlab::new(MAX_SLAB_BYTES + 1).is_err());
        assert!(JitSlab::new(usize::MAX).is_err());
    }

    #[cfg(not(target_os = "horizon"))]
    #[test]
    fn align_can_fit_overflow_and_reset() {
        let mut slab = JitSlab::new(64 * 1024).expect("create 64 KiB JitSlab");
        assert!(slab.capacity() >= 64 * 1024);
        assert!(slab.is_empty());
        assert_eq!(slab.len(), 0);
        assert_eq!(slab.remaining(), slab.capacity());

        assert_eq!(slab.next_aligned_offset(0), Some(0));
        assert_eq!(slab.next_aligned_offset(3), None);
        assert_eq!(slab.can_fit(3, 8), None);
        assert_eq!(slab.can_fit(32, usize::MAX), None);
        assert_eq!(slab.can_fit(32, slab.capacity() + 1), None);

        let (off0, p0) = slab.append_aligned(32, &[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(off0, 0);
        assert_eq!(p0, slab.rx_ptr());
        assert_eq!(slab.len(), 5);
        assert!(!slab.is_empty());
        assert_eq!(slab.remaining(), slab.capacity() - 5);

        assert_eq!(slab.next_aligned_offset(32), Some(32));
        assert_eq!(slab.can_fit(32, slab.capacity() - 32), Some(32));
        assert_eq!(slab.can_fit(32, slab.capacity() - 31), None);

        let (off1, p1) = slab.append_aligned(32, &[9, 8, 7]).unwrap();
        assert_eq!(off1, 32);
        assert_eq!(p1, unsafe { slab.rx_ptr().add(32) });
        assert_eq!(slab.len(), 35);

        // Verify empty append at current offset is a no-op.
        let (off_noop, p_noop) = slab.append_aligned(1, &[]).unwrap();
        assert_eq!(off_noop, 35);
        assert_eq!(p_noop, unsafe { slab.rx_ptr().add(35) });
        assert_eq!(slab.len(), 35);

        // Verify empty append with larger alignment emits padding only.
        let (off_pad, _) = slab.append_aligned(64, &[]).unwrap();
        assert_eq!(off_pad, 64);
        assert_eq!(slab.len(), 64);

        let cap = slab.capacity();
        assert!(slab.append_aligned(32, &vec![0u8; cap]).is_err());
        assert_eq!(slab.len(), 64);

        // Verify pad bytes and payloads are readable in RX view.
        let expected_pad = if cfg!(target_arch = "x86_64") {
            0x90
        } else {
            0x00
        };
        let view = unsafe { std::slice::from_raw_parts(slab.rx_ptr(), 64) };
        assert_eq!(&view[0..5], &[1, 2, 3, 4, 5]);
        assert!(view[5..32].iter().all(|&b| b == expected_pad));
        assert_eq!(&view[32..35], &[9, 8, 7]);
        assert!(view[35..64].iter().all(|&b| b == expected_pad));

        slab.reset();
        assert!(slab.is_empty());
        assert_eq!(slab.len(), 0);
        assert_eq!(slab.remaining(), slab.capacity());
        assert_eq!(slab.capacity(), cap);
    }

    #[cfg(not(target_os = "horizon"))]
    #[test]
    fn append_across_pages_and_partial_tail() {
        let mut slab = JitSlab::new(64 * 1024).expect("create 64 KiB JitSlab");
        let ps = slab.page_size;

        // First chunk ends 3 bytes before the end of page 0.
        let chunk0 = vec![0x11u8; ps - 3];
        let (off0, _) = slab.append_aligned(1, &chunk0).unwrap();
        assert_eq!(off0, 0);

        // Second chunk straddles page 0 -> page 1 -> page 2 -> partial tail on page 2.
        let chunk1 = vec![0x22u8; ps + 19];
        let (off1, _) = slab.append_aligned(1, &chunk1).unwrap();
        assert_eq!(off1, ps - 3);

        // Third chunk appends into the already-RX partial tail page with alignment.
        let chunk2 = [0x33u8; 7];
        let (off2, _) = slab.append_aligned(32, &chunk2).unwrap();
        assert_eq!(off2, (off1 + chunk1.len()).next_multiple_of(32));

        let view = unsafe { std::slice::from_raw_parts(slab.rx_ptr(), slab.len()) };
        assert!(view[..chunk0.len()].iter().all(|&b| b == 0x11));
        assert!(view[off1..off1 + chunk1.len()].iter().all(|&b| b == 0x22));
        assert!(view[off2..off2 + chunk2.len()].iter().all(|&b| b == 0x33));
    }

    #[cfg(all(not(target_os = "horizon"), any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[test]
    fn execute_stub_on_page0_and_straddling_page_boundary() {
        #[cfg(target_arch = "x86_64")]
        let stub42: [u8; 6] = [0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3]; // mov eax, 42; ret
        #[cfg(target_arch = "aarch64")]
        let stub42: [u8; 8] = [0x40, 0x05, 0x80, 0x52, 0xC0, 0x03, 0x5F, 0xD6]; // mov w0, #42; ret

        #[cfg(target_arch = "x86_64")]
        let stub99: [u8; 6] = [0xB8, 0x63, 0x00, 0x00, 0x00, 0xC3]; // mov eax, 99; ret
        #[cfg(target_arch = "aarch64")]
        let stub99: [u8; 8] = [0x60, 0x0C, 0x80, 0x52, 0xC0, 0x03, 0x5F, 0xD6]; // mov w0, #99; ret

        let mut slab = JitSlab::new(64 * 1024).expect("create 64 KiB JitSlab");
        let ps = slab.page_size;

        let (_, p0) = slab.append_aligned(16, &stub42).unwrap();
        let f0: extern "C" fn() -> u32 = unsafe { core::mem::transmute(p0) };
        assert_eq!(f0(), 42);

        // Advance to just before the end of page 0 so the next stub straddles the boundary.
        let filler_len = ps - slab.len() - (stub42.len() / 2);
        let pad_byte = if cfg!(target_arch = "x86_64") {
            0x90
        } else {
            0x00
        };
        slab.append_aligned(1, &vec![pad_byte; filler_len]).unwrap();

        let (cross_off, p_cross) = slab.append_aligned(1, &stub42).unwrap();
        assert!(cross_off < ps && cross_off + stub42.len() > ps);
        let f_cross: extern "C" fn() -> u32 = unsafe { core::mem::transmute(p_cross) };
        assert_eq!(f_cross(), 42);
        // Earlier page-0 stub remains valid and executable.
        assert_eq!(f0(), 42);

        // Reset and overwrite page 0 to exercise RX -> RW -> RX + icache invalidation on reuse.
        slab.reset();
        let (reuse_off, p_reuse) = slab.append_aligned(16, &stub99).unwrap();
        assert_eq!(reuse_off, 0);
        let f_reuse: extern "C" fn() -> u32 = unsafe { core::mem::transmute(p_reuse) };
        assert_eq!(f_reuse(), 99);
    }

    #[test]
    fn from_dual_external_invokes_sync_and_drop() {
        let mut rw = vec![0u8; 256];
        let rx_dummy = vec![0xAAu8; 256];
        let syncs = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let syncs_cb = Arc::clone(&syncs);
        let dropped = Arc::new(AtomicBool::new(false));
        let dropped_cb = Arc::clone(&dropped);

        let mut slab = unsafe {
            JitSlab::from_dual_external(
                rw.as_mut_ptr(),
                rx_dummy.as_ptr(),
                rw.len(),
                Some(Box::new(move |off, len| {
                    syncs_cb.lock().unwrap().push((off, len));
                })),
                Some(Box::new(move || {
                    dropped_cb.store(true, Ordering::SeqCst);
                })),
            )
        };

        let (off0, p0) = slab.append_aligned(16, &[1, 2, 3]).unwrap();
        assert_eq!(off0, 0);
        assert_eq!(p0, rx_dummy.as_ptr());
        let (off1, p1) = slab.append_aligned(16, &[4, 5, 6, 7]).unwrap();
        assert_eq!(off1, 16);
        assert_eq!(p1, unsafe { rx_dummy.as_ptr().add(16) });

        let expected_pad = if cfg!(target_arch = "x86_64") {
            0x90
        } else {
            0x00
        };
        assert_eq!(&rw[0..3], &[1, 2, 3]);
        assert!(rw[3..16].iter().all(|&b| b == expected_pad));
        assert_eq!(&rw[16..20], &[4, 5, 6, 7]);
        assert_eq!(*syncs.lock().unwrap(), vec![(0, 3), (3, 17)]);
        assert!(!dropped.load(Ordering::SeqCst));

        drop(slab);
        assert!(dropped.load(Ordering::SeqCst));
        assert!(rx_dummy.iter().all(|&b| b == 0xAA));
    }
}
