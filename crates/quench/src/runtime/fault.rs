//! Async-signal-safe fault table registry and OS signal / VEH handlers for
//! [`crate::runtime::MemoryMode::FaultFastmem`].
//!
//! When a compiled fastmem load or store accesses an unmapped guest address inside
//! the reserved `4 GiB + 64 KiB` arena (`[R12/X20, R12/X20 + ARENA_RESERVE)`),
//! the handler binary-searches the faulting module/slab's sorted `(fault_off, cold_off)`
//! table without acquiring locks or allocating memory and redirects `RIP`/`PC` to a
//! cold slow-path stub that preserves registers and flags.

/// Maps a faulting native instruction byte offset to its cold slow-path stub byte offset.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultEntry {
    pub fault_off: u32,
    pub cold_off: u32,
}

#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
mod imp {
    use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
    use std::sync::{Mutex, Once};

    use super::FaultEntry;
    use crate::runtime::fastmem::ARENA_RESERVE;

    const MAX_FAULT_REGIONS: usize = 256;

    /// Minimum plausible `FastmemArena` base address (rejects null/small bogus `R12`/`X20`).
    const MIN_ARENA_BASE: usize = 0x1_0000;

    /// Immutable single-pointer snapshot published atomically into a `FaultSlot`.
    /// Storing `rx_start`, `rx_end`, and `entries` together prevents torn reads.
    struct FaultTable {
        rx_start: usize,
        rx_end: usize,
        entries: Box<[FaultEntry]>,
    }

    struct FaultSlot {
        table: AtomicPtr<FaultTable>,
    }

    impl FaultSlot {
        const fn new() -> Self {
            Self {
                table: AtomicPtr::new(core::ptr::null_mut()),
            }
        }
    }

    static SLOTS: [FaultSlot; MAX_FAULT_REGIONS] = [const { FaultSlot::new() }; MAX_FAULT_REGIONS];
    /// Counts threads actively executing inside `lookup_fault_target`. Paired with
    /// `SeqCst` slot swaps, guarantees retired `FaultTable`s and dropped RX mappings
    /// are never freed while a signal/VEH handler could still dereference them.
    static IN_FLIGHT_HANDLERS: AtomicUsize = AtomicUsize::new(0);
    static MUTATE_LOCK: Mutex<()> = Mutex::new(());
    static INSTALL_ONCE: Once = Once::new();
    static mut INSTALL_RESULT: bool = false;

    struct InFlightGuard;

    impl Drop for InFlightGuard {
        #[inline]
        fn drop(&mut self) {
            IN_FLIGHT_HANDLERS.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// RAII handle owning a registered fault table slot.
    ///
    /// Must be stored BEFORE the owning `ExecBuffer` or `JitSlab` in any struct so
    /// Rust drops and unregisters the fault slot before unmapping executable memory.
    pub struct FaultRegionGuard {
        slot: usize,
        rx_start: usize,
        retired_tables: Vec<*mut FaultTable>,
    }

    // SAFETY: `retired_tables` holds unique detached allocations from `Box::into_raw`
    // that are freed only after a `SeqCst` slot swap and quiescent `IN_FLIGHT_HANDLERS == 0`.
    unsafe impl Send for FaultRegionGuard {}

    fn wait_handlers_quiescent() {
        let mut spins = 0u32;
        while IN_FLIGHT_HANDLERS.load(Ordering::SeqCst) != 0 {
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }

    impl FaultRegionGuard {
        fn drain_retired_if_idle(&mut self) {
            if !self.retired_tables.is_empty() && IN_FLIGHT_HANDLERS.load(Ordering::SeqCst) == 0 {
                for ptr in self.retired_tables.drain(..) {
                    unsafe {
                        drop(Box::from_raw(ptr));
                    }
                }
            }
        }
    }

    impl Drop for FaultRegionGuard {
        fn drop(&mut self) {
            let _guard = MUTATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let old = SLOTS[self.slot]
                .table
                .swap(core::ptr::null_mut(), Ordering::SeqCst);
            if !old.is_null() {
                self.retired_tables.push(old);
            }
            if !self.retired_tables.is_empty() {
                wait_handlers_quiescent();
                for ptr in self.retired_tables.drain(..) {
                    unsafe {
                        drop(Box::from_raw(ptr));
                    }
                }
            }
        }
    }

    fn build_table(
        rx_start: usize,
        rx_len: usize,
        entries: &[FaultEntry],
    ) -> Result<(usize, Box<FaultTable>), String> {
        if rx_start == 0 || rx_len == 0 {
            return Err("invalid empty FaultFastmem code region".to_owned());
        }
        let rx_end = rx_start
            .checked_add(rx_len)
            .ok_or_else(|| "FaultFastmem code region overflow".to_owned())?;
        let mut owned = entries.to_vec();
        if owned.windows(2).any(|w| w[0].fault_off >= w[1].fault_off) {
            owned.sort_unstable_by_key(|e| e.fault_off);
            if owned.windows(2).any(|w| w[0].fault_off == w[1].fault_off) {
                return Err("duplicate fault_off in FaultFastmem table".to_owned());
            }
        }
        for e in &owned {
            if (e.fault_off as usize) >= rx_len || (e.cold_off as usize) >= rx_len {
                return Err(format!(
                    "FaultFastmem entry (0x{:X}, 0x{:X}) out of bounds ({rx_len})",
                    e.fault_off, e.cold_off
                ));
            }
            if e.fault_off == e.cold_off {
                return Err(format!(
                    "FaultFastmem entry (0x{:X}, 0x{:X}) loops to itself",
                    e.fault_off, e.cold_off
                ));
            }
        }
        Ok((
            rx_end,
            Box::new(FaultTable {
                rx_start,
                rx_end,
                entries: owned.into_boxed_slice(),
            }),
        ))
    }

    /// Registers `[rx_start, rx_start + rx_len)` and its sorted `FaultEntry` table,
    /// lazily installing the OS signal / VEH handler on first use.
    pub fn register_region(
        rx_start: usize,
        rx_len: usize,
        entries: &[FaultEntry],
    ) -> Result<FaultRegionGuard, String> {
        let (_rx_end, table) = build_table(rx_start, rx_len, entries)?;
        ensure_handler_installed()?;

        let _guard = MUTATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot_idx = SLOTS
            .iter()
            .position(|s| s.table.load(Ordering::Relaxed).is_null())
            .ok_or_else(|| {
                format!("FaultFastmem registry full ({MAX_FAULT_REGIONS} active regions)")
            })?;
        let new_ptr = Box::into_raw(table);
        SLOTS[slot_idx].table.store(new_ptr, Ordering::SeqCst);

        Ok(FaultRegionGuard {
            slot: slot_idx,
            rx_start,
            retired_tables: Vec::new(),
        })
    }

    impl FaultRegionGuard {
        /// Publishes an expanded sorted table for an append-only `JitSlab`, reclaiming
        /// retired tables once no signal/VEH handler is actively executing a lookup.
        pub fn update_region(&mut self, rx_len: usize, entries: &[FaultEntry]) -> Result<(), String> {
            let (_rx_end, table) = build_table(self.rx_start, rx_len, entries)?;
            let new_ptr = Box::into_raw(table);
            let _guard = MUTATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let old = SLOTS[self.slot].table.swap(new_ptr, Ordering::SeqCst);
            if !old.is_null() {
                self.retired_tables.push(old);
            }
            self.drain_retired_if_idle();
            Ok(())
        }
    }

    /// Async-signal-safe, lock-free lookup. Returns the absolute cold stub PC on match.
    #[inline]
    unsafe fn lookup_fault_target(
        fault_pc: usize,
        arena_base: usize,
        fault_addr: usize,
    ) -> Option<usize> {
        if arena_base < MIN_ARENA_BASE {
            return None;
        }
        if fault_addr.wrapping_sub(arena_base) >= ARENA_RESERVE {
            return None;
        }
        IN_FLIGHT_HANDLERS.fetch_add(1, Ordering::SeqCst);
        let _in_flight = InFlightGuard;
        for slot in &SLOTS {
            let ptr = slot.table.load(Ordering::SeqCst);
            if ptr.is_null() {
                continue;
            }
            let table_ref = &*ptr;
            if fault_pc < table_ref.rx_start || fault_pc >= table_ref.rx_end {
                continue;
            }
            if table_ref.entries.is_empty() {
                return None;
            }
            let off_usize = fault_pc - table_ref.rx_start;
            let off = u32::try_from(off_usize).ok()?;
            let idx = table_ref
                .entries
                .binary_search_by_key(&off, |e| e.fault_off)
                .ok()?;
            let cold_off = table_ref.entries[idx].cold_off as usize;
            let target = table_ref.rx_start.checked_add(cold_off)?;
            if target >= table_ref.rx_end {
                return None;
            }
            return Some(target);
        }
        None
    }

    #[cfg(all(
        unix,
        any(target_os = "linux", target_os = "android", target_os = "macos"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    mod unix_handler {
        use std::cell::UnsafeCell;
        use std::mem::MaybeUninit;

        use super::lookup_fault_target;

        struct SavedAction(UnsafeCell<libc::sigaction>);
        // SAFETY: Written exactly once inside `INSTALL_ONCE` before installing our handler,
        // then only read inside signal handlers.
        unsafe impl Sync for SavedAction {}

        static PREV_SIGSEGV: SavedAction =
            SavedAction(UnsafeCell::new(unsafe { MaybeUninit::zeroed().assume_init() }));
        #[cfg(target_os = "macos")]
        static PREV_SIGBUS: SavedAction =
            SavedAction(UnsafeCell::new(unsafe { MaybeUninit::zeroed().assume_init() }));

        #[cfg(target_os = "macos")]
        #[repr(C)]
        struct DarwinUContext {
            _uc_onstack: libc::c_int,
            _uc_sigmask: libc::sigset_t,
            _uc_stack: libc::stack_t,
            _uc_link: *mut DarwinUContext,
            _uc_mcsize: libc::size_t,
            uc_mcontext: *mut DarwinMContext64,
        }

        #[cfg(target_os = "macos")]
        const _: () = {
            assert!(core::mem::offset_of!(DarwinUContext, uc_mcontext) == 48);
        };

        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        #[repr(C)]
        struct DarwinX86ExceptionState64 {
            _trapno: u16,
            _cpu: u16,
            _err: u32,
            _faultvaddr: u64,
        }

        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        #[repr(C)]
        struct DarwinX86ThreadState64 {
            _rax: u64,
            _rbx: u64,
            _rcx: u64,
            _rdx: u64,
            _rdi: u64,
            _rsi: u64,
            _rbp: u64,
            _rsp: u64,
            _r8: u64,
            _r9: u64,
            _r10: u64,
            _r11: u64,
            r12: u64,
            _r13: u64,
            _r14: u64,
            _r15: u64,
            rip: u64,
            _rflags: u64,
            _cs: u64,
            _fs: u64,
            _gs: u64,
        }

        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        #[repr(C)]
        struct DarwinMContext64 {
            _es: DarwinX86ExceptionState64,
            ss: DarwinX86ThreadState64,
        }

        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        const _: () = {
            assert!(core::mem::offset_of!(DarwinMContext64, ss) == 16);
            assert!(core::mem::offset_of!(DarwinX86ThreadState64, r12) == 96);
            assert!(core::mem::offset_of!(DarwinX86ThreadState64, rip) == 128);
        };

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        #[repr(C)]
        struct DarwinArmExceptionState64 {
            _far: u64,
            _esr: u32,
            _exception: u32,
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        #[repr(C)]
        struct DarwinArmThreadState64 {
            x: [u64; 29],
            _fp: u64,
            _lr: u64,
            _sp: u64,
            pc: u64,
            _cpsr: u32,
            _pad: u32,
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        #[repr(C)]
        struct DarwinMContext64 {
            _es: DarwinArmExceptionState64,
            ss: DarwinArmThreadState64,
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        const _: () = {
            assert!(core::mem::offset_of!(DarwinMContext64, ss) == 16);
            assert!(core::mem::offset_of!(DarwinArmThreadState64, x) == 0);
            assert!(core::mem::offset_of!(DarwinArmThreadState64, pc) == 256);
        };

        #[cfg(not(target_os = "macos"))]
        type OsUContext = libc::ucontext_t;
        #[cfg(target_os = "macos")]
        type OsUContext = DarwinUContext;

        #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "x86_64"))]
        #[inline]
        unsafe fn read_regs(uc: *mut OsUContext) -> (usize, usize) {
            let gregs = &(*uc).uc_mcontext.gregs;
            (
                gregs[libc::REG_RIP as usize] as usize,
                gregs[libc::REG_R12 as usize] as usize,
            )
        }

        #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "x86_64"))]
        #[inline]
        unsafe fn write_pc(uc: *mut OsUContext, target: usize) {
            (*uc).uc_mcontext.gregs[libc::REG_RIP as usize] = target as libc::greg_t;
        }

        #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "aarch64"))]
        #[inline]
        unsafe fn read_regs(uc: *mut OsUContext) -> (usize, usize) {
            let mc = &(*uc).uc_mcontext;
            (mc.pc as usize, mc.regs[20] as usize)
        }

        #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "aarch64"))]
        #[inline]
        unsafe fn write_pc(uc: *mut OsUContext, target: usize) {
            (*uc).uc_mcontext.pc = target as u64;
        }

        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        #[inline]
        unsafe fn read_regs(uc: *mut DarwinUContext) -> (usize, usize) {
            let ss = &(*(*uc).uc_mcontext).ss;
            (ss.rip as usize, ss.r12 as usize)
        }

        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        #[inline]
        unsafe fn write_pc(uc: *mut DarwinUContext, target: usize) {
            (*(*uc).uc_mcontext).ss.rip = target as u64;
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        #[inline]
        unsafe fn read_regs(uc: *mut DarwinUContext) -> (usize, usize) {
            let ss = &(*(*uc).uc_mcontext).ss;
            (ss.pc as usize, ss.x[20] as usize)
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        #[inline]
        unsafe fn write_pc(uc: *mut DarwinUContext, target: usize) {
            (*(*uc).uc_mcontext).ss.pc = target as u64;
        }

        #[inline]
        unsafe fn chain_previous(
            sig: libc::c_int,
            info: *mut libc::siginfo_t,
            uctx: *mut libc::c_void,
        ) {
            #[cfg(target_os = "macos")]
            let prev = if sig == libc::SIGBUS {
                &*PREV_SIGBUS.0.get()
            } else {
                &*PREV_SIGSEGV.0.get()
            };
            #[cfg(not(target_os = "macos"))]
            let prev = &*PREV_SIGSEGV.0.get();

            let handler = prev.sa_sigaction;
            if (prev.sa_flags & libc::SA_SIGINFO) != 0
                && handler != 0
                && handler != libc::SIG_DFL
                && handler != libc::SIG_IGN
            {
                let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
                    core::mem::transmute(handler);
                f(sig, info, uctx);
                return;
            }
            if handler != 0 && handler != libc::SIG_DFL && handler != libc::SIG_IGN {
                let f: extern "C" fn(libc::c_int) = core::mem::transmute(handler);
                f(sig);
                return;
            }
            let mut dfl: libc::sigaction = core::mem::zeroed();
            dfl.sa_sigaction = libc::SIG_DFL;
            libc::sigemptyset(&mut dfl.sa_mask);
            libc::sigaction(sig, &dfl, core::ptr::null_mut());
        }

        extern "C" fn signal_handler(
            sig: libc::c_int,
            info: *mut libc::siginfo_t,
            uctx: *mut libc::c_void,
        ) {
            unsafe {
                if !info.is_null() && !uctx.is_null() {
                    let uc = uctx as *mut OsUContext;
                    #[cfg(target_os = "macos")]
                    if (*uc).uc_mcontext.is_null() {
                        chain_previous(sig, info, uctx);
                        return;
                    }
                    let (fault_pc, arena_base) = read_regs(uc);
                    let fault_addr = (*info).si_addr() as usize;
                    if let Some(target) = lookup_fault_target(fault_pc, arena_base, fault_addr) {
                        write_pc(uc, target);
                        return;
                    }
                }
                chain_previous(sig, info, uctx);
            }
        }

        pub fn install() -> bool {
            unsafe {
                let mut sa: libc::sigaction = core::mem::zeroed();
                sa.sa_sigaction = signal_handler as *const () as libc::sighandler_t;
                sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigemptyset(&mut sa.sa_mask);

                if libc::sigaction(libc::SIGSEGV, &sa, PREV_SIGSEGV.0.get()) != 0 {
                    return false;
                }
                #[cfg(target_os = "macos")]
                if libc::sigaction(libc::SIGBUS, &sa, PREV_SIGBUS.0.get()) != 0 {
                    libc::sigaction(libc::SIGSEGV, PREV_SIGSEGV.0.get(), core::ptr::null_mut());
                    return false;
                }
                true
            }
        }
    }

    #[cfg(all(windows, any(target_arch = "x86_64", target_arch = "aarch64")))]
    mod win_handler {
        use core::ffi::c_void;
        use core::mem::offset_of;

        use super::lookup_fault_target;

        const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
        const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
        const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

        #[repr(C)]
        struct ExceptionRecord {
            exception_code: u32,
            exception_flags: u32,
            exception_record: *mut ExceptionRecord,
            exception_address: *mut c_void,
            number_parameters: u32,
            _unused_alignment: u32,
            exception_information: [usize; 15],
        }

        #[cfg(target_arch = "x86_64")]
        #[repr(C, align(16))]
        struct WinContext {
            _head: [u8; 216],
            r12: u64,
            _mid: [u8; 24],
            rip: u64,
        }

        #[cfg(target_arch = "x86_64")]
        const _: () = {
            assert!(offset_of!(WinContext, r12) == 216);
            assert!(offset_of!(WinContext, rip) == 248);
        };

        #[cfg(target_arch = "aarch64")]
        #[repr(C, align(16))]
        struct WinContext {
            _head: [u8; 8],
            x: [u64; 29],
            _fp: u64,
            _lr: u64,
            _sp: u64,
            pc: u64,
        }

        #[cfg(target_arch = "aarch64")]
        const _: () = {
            assert!(offset_of!(WinContext, x) == 8);
            assert!(offset_of!(WinContext, pc) == 264);
        };

        #[repr(C)]
        struct ExceptionPointers {
            exception_record: *mut ExceptionRecord,
            context_record: *mut WinContext,
        }

        type VectoredHandler = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;

        extern "system" {
            fn AddVectoredExceptionHandler(first: u32, handler: VectoredHandler) -> *mut c_void;
        }

        unsafe extern "system" fn veh_handler(ep: *mut ExceptionPointers) -> i32 {
            if ep.is_null() {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let rec = (*ep).exception_record;
            let ctx = (*ep).context_record;
            if rec.is_null() || ctx.is_null() {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            if (*rec).exception_code != EXCEPTION_ACCESS_VIOLATION || (*rec).number_parameters < 2 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let fault_addr = (*rec).exception_information[1];
            #[cfg(target_arch = "x86_64")]
            let (fault_pc, arena_base) = ((*ctx).rip as usize, (*ctx).r12 as usize);
            #[cfg(target_arch = "aarch64")]
            let (fault_pc, arena_base) = ((*ctx).pc as usize, (*ctx).x[20] as usize);

            if let Some(target) = lookup_fault_target(fault_pc, arena_base, fault_addr) {
                #[cfg(target_arch = "x86_64")]
                {
                    (*ctx).rip = target as u64;
                }
                #[cfg(target_arch = "aarch64")]
                {
                    (*ctx).pc = target as u64;
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }

        pub fn install() -> bool {
            unsafe { !AddVectoredExceptionHandler(1, veh_handler).is_null() }
        }
    }

    fn ensure_handler_installed() -> Result<(), String> {
        INSTALL_ONCE.call_once(|| {
            #[cfg(all(
                unix,
                any(target_os = "linux", target_os = "android", target_os = "macos"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let ok = unix_handler::install();
            #[cfg(all(windows, any(target_arch = "x86_64", target_arch = "aarch64")))]
            let ok = win_handler::install();
            #[cfg(not(any(
                all(
                    unix,
                    any(target_os = "linux", target_os = "android", target_os = "macos"),
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ),
                all(windows, any(target_arch = "x86_64", target_arch = "aarch64"))
            )))]
            let ok = false;
            unsafe {
                INSTALL_RESULT = ok;
            }
        });
        if unsafe { INSTALL_RESULT } {
            Ok(())
        } else {
            Err("FaultFastmem OS exception/signal handler is unsupported or failed to install".to_owned())
        }
    }
}

#[cfg(all(target_pointer_width = "64", not(target_os = "horizon")))]
pub use imp::{register_region, FaultRegionGuard};
