//! ABI-uniform slow-path & ISA runtime helpers invoked from compiled ARM32
//! `x86_64` (`extern "sysv64"`) and `aarch64` (`extern "C"`) machine code.

use crate::runtime::lazy::LazyLookup;
use crate::runtime::{icache_slot, ExecContext, ICacheSlot};

macro_rules! aot_helper_fn {
    ($vis:vis unsafe fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        #[cfg(target_arch = "x86_64")]
        $vis unsafe extern "sysv64" fn $name($($arg: $ty),*) $(-> $ret)? $body
        #[cfg(not(target_arch = "x86_64"))]
        $vis unsafe extern "C" fn $name($($arg: $ty),*) $(-> $ret)? $body
    };
}

aot_helper_fn!(pub(crate) unsafe fn slow_read8(ec: *mut ExecContext, addr: u32) -> u32 {
    unsafe { ((*(*ec).ctx.host).read8)(&mut (*ec).ctx, addr) as u32 }
});

aot_helper_fn!(pub(crate) unsafe fn slow_read16(ec: *mut ExecContext, addr: u32) -> u32 {
    unsafe { ((*(*ec).ctx.host).read16)(&mut (*ec).ctx, addr) as u32 }
});

aot_helper_fn!(pub(crate) unsafe fn slow_read32(ec: *mut ExecContext, addr: u32) -> u32 {
    unsafe { ((*(*ec).ctx.host).read32)(&mut (*ec).ctx, addr) }
});

aot_helper_fn!(pub(crate) unsafe fn slow_write8(ec: *mut ExecContext, addr: u32, val: u32) {
    unsafe { ((*(*ec).ctx.host).write8)(&mut (*ec).ctx, addr, val as u8) };
});

aot_helper_fn!(pub(crate) unsafe fn slow_write16(ec: *mut ExecContext, addr: u32, val: u32) {
    unsafe { ((*(*ec).ctx.host).write16)(&mut (*ec).ctx, addr, val as u16) };
});

aot_helper_fn!(pub(crate) unsafe fn slow_write32(ec: *mut ExecContext, addr: u32, val: u32) {
    unsafe { ((*(*ec).ctx.host).write32)(&mut (*ec).ctx, addr, val) };
});

aot_helper_fn!(pub(crate) unsafe fn lookup_body(ec: *mut ExecContext, key: u32) -> *const u8 {
    let loaded_ptr = unsafe { (*ec).loaded_ptr };
    if loaded_ptr.is_null() {
        return std::ptr::null();
    }
    let icache_ptr = unsafe { (*ec).icache_ptr };
    let (ptr, cacheable, reclaimed) =
        match unsafe { (*loaded_ptr).lookup_or_compile(key, Some(&(*ec).ctx)) } {
            LazyLookup::Hit { rx, reclaimed } => (rx, true, reclaimed),
            LazyLookup::MissCacheable { reclaimed } => (std::ptr::null(), true, reclaimed),
            LazyLookup::MissTransient { reclaimed } => (std::ptr::null(), false, reclaimed),
        };
    if reclaimed && !icache_ptr.is_null() {
        for i in 0..crate::runtime::ICACHE_SLOTS {
            unsafe {
                *icache_ptr.add(i) = ICacheSlot::default();
            }
        }
    }
    if cacheable && !icache_ptr.is_null() {
        let slot = icache_slot(key);
        unsafe {
            *icache_ptr.add(slot) = ICacheSlot {
                key: key as u64,
                rx_body: ptr as u64,
            };
        }
    }
    ptr
});

aot_helper_fn!(pub(crate) unsafe fn do_interpret(ec: *mut ExecContext, addr: u32, opcode: u32) {
    unsafe { ((*(*ec).ctx.host).interpret)(&mut (*ec).ctx, addr, opcode) };
});

fn saturate_signed(value: i64, bits: u32) -> i64 {
    let max = (1i64 << (bits - 1)) - 1;
    let min = -(1i64 << (bits - 1));
    value.clamp(min, max)
}

fn saturate_unsigned(value: i64, bits: u32) -> i64 {
    let max = if bits >= 32 {
        0xFFFF_FFFF
    } else {
        (1i64 << bits) - 1
    };
    value.clamp(0, max)
}

fn media_lane(
    a: u32,
    b: u32,
    width: u32,
    sub: bool,
    is_signed: bool,
    saturating: bool,
    halving: bool,
) -> (u32, bool) {
    let mask = if width == 16 { 0xFFFFu32 } else { 0xFFu32 };
    let (wide, ge) = if is_signed {
        let (x, y) = if width == 16 {
            (a as u16 as i16 as i32, b as u16 as i16 as i32)
        } else {
            (a as u8 as i8 as i32, b as u8 as i8 as i32)
        };
        let w = if sub { x - y } else { x + y };
        (w, w >= 0)
    } else {
        let (x, y) = ((a & mask) as i32, (b & mask) as i32);
        let w = if sub { x - y } else { x + y };
        let g = if sub { w >= 0 } else { w > mask as i32 };
        (w, g)
    };
    let val = if halving {
        (wide >> 1) as i64
    } else if saturating {
        if is_signed {
            saturate_signed(wide as i64, width)
        } else {
            saturate_unsigned(wide as i64, width)
        }
    } else {
        wide as i64
    };
    ((val as u32) & mask, ge)
}

aot_helper_fn!(pub(crate) unsafe fn media_parallel_helper(
    ec: *mut ExecContext,
    packed: u32,
    a: u32,
    b: u32,
) -> u32 {
    let op1 = (packed >> 3) & 0x1F;
    let op2 = packed & 7;
    let is_signed = (op1 & 4) == 0;
    let saturating = (op1 & 3) == 2;
    let halving = (op1 & 3) == 3;
    let mut result = 0u32;
    let mut ge = 0u8;
    if op2 <= 3 {
        let cross = op2 == 1 || op2 == 2;
        let b_lo = if cross { b >> 16 } else { b & 0xFFFF };
        let b_hi = if cross { b & 0xFFFF } else { b >> 16 };
        let (lo, g0) = media_lane(
            a & 0xFFFF,
            b_lo,
            16,
            op2 == 1 || op2 == 3,
            is_signed,
            saturating,
            halving,
        );
        if g0 {
            ge |= 0b0011;
        }
        let (hi, g1) = media_lane(
            a >> 16,
            b_hi,
            16,
            op2 == 2 || op2 == 3,
            is_signed,
            saturating,
            halving,
        );
        if g1 {
            ge |= 0b1100;
        }
        result = lo | (hi << 16);
    } else {
        for i in 0..4 {
            let (lane, g) = media_lane(
                a >> (8 * i),
                b >> (8 * i),
                8,
                op2 == 7,
                is_signed,
                saturating,
                halving,
            );
            result |= lane << (8 * i);
            if g {
                ge |= 1 << i;
            }
        }
    }
    if !saturating && !halving {
        unsafe { (*ec).ctx.ge = ge };
    }
    result
});

// Short-vector VFPv2 helper (`packed`: `wide << 20 | op << 16 | d << 10 | n << 5 | m`).
// Rounding-mode contract: `x86_64` runs under guest MXCSR for exact `FPSCR.RMode`,
// whereas `aarch64` currently runs under host FPCR RN after `sync_out`.
aot_helper_fn!(pub(crate) unsafe fn vfp_vector_helper(ec: *mut ExecContext, packed: u32, _unused: u32) {
    let ctx = unsafe { &mut (*ec).ctx };
    let wide = ((packed >> 20) & 1) != 0;
    let op = (packed >> 16) & 0xF;
    let d = ((packed >> 10) & 31) as usize;
    let n = ((packed >> 5) & 31) as usize;
    let m = (packed & 31) as usize;

    let fpscr = unsafe { *ctx.fpscr };
    let length = (((fpscr >> 16) & 7) + 1) as usize;
    let stride = if ((fpscr >> 20) & 3) == 3 { 2 } else { 1 };
    let bank = if wide { 4 } else { 8 };
    let step = |reg: usize, i: usize| (reg & !(bank - 1)) | ((reg + i * stride) & (bank - 1));
    let fz = (fpscr & (1 << 24)) != 0;

    let flush_s = |v: f32| -> u32 {
        let b = v.to_bits();
        if fz && (b & 0x7F80_0000) == 0 {
            b & 0x8000_0000
        } else {
            b
        }
    };
    let flush_d = |v: f64| -> u64 {
        let b = v.to_bits();
        if fz && (b & 0x7FF0_0000_0000_0000) == 0 {
            b & 0x8000_0000_0000_0000
        } else {
            b
        }
    };
    let get_d = |vfp: *mut u32, idx: usize| -> f64 {
        let lo = unsafe { *vfp.add((idx * 2) & 31) } as u64;
        let hi = unsafe { *vfp.add((idx * 2 + 1) & 31) } as u64;
        f64::from_bits(lo | (hi << 32))
    };

    for i in 0..length {
        let dd = step(d, i);
        let nn = step(n, i);
        let mm = if m < bank { m } else { step(m, i) };
        if wide && (9..=11).contains(&op) {
            let lo = unsafe { *ctx.vfp.add(2 * (mm & 15)) };
            let hi = unsafe { *ctx.vfp.add(2 * (mm & 15) + 1) };
            let out_hi = match op {
                9 => hi,
                10 => hi & 0x7FFF_FFFF,
                _ => hi ^ 0x8000_0000,
            };
            unsafe {
                *ctx.vfp.add(2 * (dd & 15)) = lo;
                *ctx.vfp.add(2 * (dd & 15) + 1) = out_hi;
            }
        } else if wide {
            let prop_d = |x: f64, y: f64| -> Option<f64> {
                if x.is_nan() {
                    Some(f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000))
                } else if y.is_nan() {
                    Some(f64::from_bits(y.to_bits() | 0x0008_0000_0000_0000))
                } else {
                    None
                }
            };
            let add_d = |x: f64, y: f64| prop_d(x, y).unwrap_or(x + y);
            let sub_d = |x: f64, y: f64| prop_d(x, y).unwrap_or(x - y);
            let mul_d = |x: f64, y: f64| prop_d(x, y).unwrap_or(x * y);
            let div_d = |x: f64, y: f64| prop_d(x, y).unwrap_or_else(|| x / y);
            let read_d = |vfp: *mut u32, idx: usize| -> f64 { f64::from_bits(flush_d(get_d(vfp, idx))) };
            let a = read_d(ctx.vfp, nn & 15);
            let b = read_d(ctx.vfp, mm & 15);
            let acc = read_d(ctx.vfp, dd & 15);
            let prod = || f64::from_bits(flush_d(mul_d(a, b)));
            let res = match op {
                0 => add_d(acc, prod()),
                1 => sub_d(acc, prod()),
                2 => sub_d(prod(), acc),
                3 => sub_d(-prod(), acc),
                4 => prod(),
                5 => -prod(),
                6 => add_d(a, b),
                7 => sub_d(a, b),
                8 => div_d(a, b),
                _ => b.sqrt(),
            };
            let bits = flush_d(res);
            unsafe {
                *ctx.vfp.add(2 * (dd & 15)) = bits as u32;
                *ctx.vfp.add(2 * (dd & 15) + 1) = (bits >> 32) as u32;
            }
        } else if (9..=11).contains(&op) {
            let bits = unsafe { *ctx.vfp.add(mm) };
            let out = match op {
                9 => bits,
                10 => bits & 0x7FFF_FFFF,
                _ => bits ^ 0x8000_0000,
            };
            unsafe { *ctx.vfp.add(dd) = out };
        } else {
            let prop_s = |x: f32, y: f32| -> Option<f32> {
                if x.is_nan() {
                    Some(f32::from_bits(x.to_bits() | 0x0040_0000))
                } else if y.is_nan() {
                    Some(f32::from_bits(y.to_bits() | 0x0040_0000))
                } else {
                    None
                }
            };
            let add_s = |x: f32, y: f32| prop_s(x, y).unwrap_or(x + y);
            let sub_s = |x: f32, y: f32| prop_s(x, y).unwrap_or(x - y);
            let mul_s = |x: f32, y: f32| prop_s(x, y).unwrap_or(x * y);
            let div_s = |x: f32, y: f32| prop_s(x, y).unwrap_or_else(|| x / y);
            let read_s = |idx: usize| -> f32 {
                f32::from_bits(flush_s(f32::from_bits(unsafe { *ctx.vfp.add(idx) })))
            };
            let a = read_s(nn);
            let b = read_s(mm);
            let acc = read_s(dd);
            let prod = || f32::from_bits(flush_s(mul_s(a, b)));
            let res = match op {
                0 => add_s(acc, prod()),
                1 => sub_s(acc, prod()),
                2 => sub_s(prod(), acc),
                3 => sub_s(-prod(), acc),
                4 => prod(),
                5 => -prod(),
                6 => add_s(a, b),
                7 => sub_s(a, b),
                8 => div_s(a, b),
                _ => b.sqrt(),
            };
            unsafe { *ctx.vfp.add(dd) = flush_s(res) };
        }
    }
});

// Exact ARM VFPv2 float-to-integer conversion (`NaN -> 0`, rounding mode from
// `FPSCR[23:22]` or `trunc()` when `round_zero`, saturating to `i32` / `u32`).
//
// `packed`: `(double << 12) | (signed << 11) | (round_zero << 10) | (sd << 5) | rm`
aot_helper_fn!(pub(crate) unsafe fn vfp_to_int_helper(ec: *mut ExecContext, packed: u32, _unused: u32) {
    let ctx = unsafe { &mut (*ec).ctx };
    let double = ((packed >> 12) & 1) != 0;
    let signed = ((packed >> 11) & 1) != 0;
    let round_zero = ((packed >> 10) & 1) != 0;
    let sd = ((packed >> 5) & 31) as usize;
    let rm = (packed & 31) as usize;
    let fpscr = unsafe { *ctx.fpscr };
    let fz = (fpscr & (1 << 24)) != 0;

    let source = if double {
        let lo = unsafe { *ctx.vfp.add((rm & 15) * 2) } as u64;
        let hi = unsafe { *ctx.vfp.add((rm & 15) * 2 + 1) } as u64;
        let mut bits = lo | (hi << 32);
        if fz && (bits & 0x7FF0_0000_0000_0000) == 0 {
            bits &= 0x8000_0000_0000_0000;
        }
        f64::from_bits(bits)
    } else {
        let mut bits = unsafe { *ctx.vfp.add(rm) };
        if fz && (bits & 0x7F80_0000) == 0 {
            bits &= 0x8000_0000;
        }
        f32::from_bits(bits) as f64
    };

    let rounded = if round_zero {
        source.trunc()
    } else {
        match (fpscr >> 22) & 3 {
            0b00 => {
                let r = source.round();
                if (source - source.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
                    r - source.signum()
                } else {
                    r
                }
            }
            0b01 => source.ceil(),
            0b10 => source.floor(),
            _ => source.trunc(),
        }
    };

    let bits_out = if signed {
        let val = if rounded.is_nan() {
            0
        } else if rounded >= i32::MAX as f64 {
            i32::MAX
        } else if rounded <= i32::MIN as f64 {
            i32::MIN
        } else {
            rounded as i32
        };
        val as u32
    } else if rounded.is_nan() {
        0
    } else if rounded >= u32::MAX as f64 {
        u32::MAX
    } else if rounded <= 0.0 {
        0
    } else {
        rounded as u32
    };
    unsafe { *ctx.vfp.add(sd) = bits_out };
});
