//! ABI-uniform slow-path & ISA runtime helpers invoked from compiled PPC32
//! `x86_64` (`extern "sysv64"`) and `aarch64` (`extern "C"`) machine code.

use crate::arch::ppc32::abi::{
    mem_read16_be, mem_read32_be, mem_read8, mem_write16_be, mem_write32_be, mem_write8,
    Ppc32Context, Ppc32ExecContext,
};
use crate::arch::ppc32::fp::{round_f64_to_f32_rn, soft_fma_f32_single, soft_fma_f64};
use crate::runtime::cache::{
    CACHE_FLAG_FASTMEM, CACHE_FLAG_FASTMEM_FAULT, CACHE_FLAG_FASTMEM_MASKED,
};

macro_rules! aot_helper_fn {
    ($(#[$meta:meta])* $vis:vis unsafe fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        $vis unsafe extern "sysv64" fn $name($($arg: $ty),*) $(-> $ret)? $body
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        $vis unsafe extern "C" fn $name($($arg: $ty),*) $(-> $ret)? $body
    };
}

aot_helper_fn!(pub(crate) unsafe fn ppc_slow_read8(ec: *mut Ppc32ExecContext, addr: u32) -> u32 {
    unsafe { ((*(*ec).ctx.host).read8)(&mut (*ec).ctx, addr) as u32 }
});

aot_helper_fn!(pub(crate) unsafe fn ppc_slow_read16(ec: *mut Ppc32ExecContext, addr: u32) -> u32 {
    unsafe { ((*(*ec).ctx.host).read16)(&mut (*ec).ctx, addr) as u32 }
});

aot_helper_fn!(pub(crate) unsafe fn ppc_slow_read32(ec: *mut Ppc32ExecContext, addr: u32) -> u32 {
    unsafe { ((*(*ec).ctx.host).read32)(&mut (*ec).ctx, addr) }
});

aot_helper_fn!(pub(crate) unsafe fn ppc_slow_write8(ec: *mut Ppc32ExecContext, addr: u32, val: u32) {
    unsafe { ((*(*ec).ctx.host).write8)(&mut (*ec).ctx, addr, val as u8) };
});

aot_helper_fn!(pub(crate) unsafe fn ppc_slow_write16(ec: *mut Ppc32ExecContext, addr: u32, val: u32) {
    unsafe { ((*(*ec).ctx.host).write16)(&mut (*ec).ctx, addr, val as u16) };
});

aot_helper_fn!(pub(crate) unsafe fn ppc_slow_write32(ec: *mut Ppc32ExecContext, addr: u32, val: u32) {
    unsafe { ((*(*ec).ctx.host).write32)(&mut (*ec).ctx, addr, val) };
});

aot_helper_fn!(pub(crate) unsafe fn ppc_lookup_body(ec: *mut Ppc32ExecContext, key: u32) -> *const u8 {
    let loaded_ptr = unsafe { (*ec).loaded_ptr };
    if loaded_ptr.is_null() {
        return std::ptr::null();
    }
    unsafe { (*loaded_ptr).lookup_with_ppc32_ctx(key & !3, &(*ec).ctx) }
        .unwrap_or(std::ptr::null())
});

aot_helper_fn!(pub(crate) unsafe fn ppc_do_interpret(ec: *mut Ppc32ExecContext, addr: u32, opcode: u32) {
    if (opcode >> 26) == 31 {
        let xo = (opcode >> 1) & 0x3FF;
        if xo == 982 {
            // icbi rA, rB: automatically invalidate overlapping lazy overlay entries.
            let ra = ((opcode >> 16) & 31) as usize;
            let rb = ((opcode >> 11) & 31) as usize;
            let base = if ra == 0 { 0 } else { unsafe { (*ec).ctx.r[ra] } };
            let ea = base.wrapping_add(unsafe { (*ec).ctx.r[rb] }) & !31;
            let loaded_ptr = unsafe { (*ec).loaded_ptr };
            if !loaded_ptr.is_null() {
                unsafe { (*loaded_ptr).invalidate_code_range_live(ea, ea.saturating_add(32)) };
            }
        } else if xo == 467 {
            // mtspr HID0, rS with HID0.ICFI (bit 0x0800): flash-invalidate all lazy entries.
            let spr = ((opcode >> 16) & 0x1F) | (((opcode >> 11) & 0x1F) << 5);
            if spr == 1008 {
                let rs = ((opcode >> 21) & 31) as usize;
                if (unsafe { (*ec).ctx.r[rs] } & 0x0800) != 0 {
                    let loaded_ptr = unsafe { (*ec).loaded_ptr };
                    if !loaded_ptr.is_null() {
                        unsafe { (*loaded_ptr).invalidate_code_range_live(0, u32::MAX) };
                    }
                }
            }
        }
    }
    unsafe { ((*(*ec).ctx.host).interpret)(&mut (*ec).ctx, addr, opcode) };
});

aot_helper_fn!(pub(crate) unsafe fn ppc_gather_pipe_flush(ec: *mut Ppc32ExecContext) {
    if let Some(flush) = unsafe { (*ec).ctx.gather_pipe_flush } {
        unsafe { flush((*ec).ctx.gather_pipe_user) };
    }
});

/// PowerPC 32-bit helper operation tags stored in `imm[31:29]`.
const HELPER_PSQ_LOAD: u32 = 0;
const HELPER_PSQ_STORE: u32 = 1;
const HELPER_FRES: u32 = 2;
const HELPER_FRSQRTE: u32 = 3;
const HELPER_DCBZ: u32 = 4;
const HELPER_SOFT_FMA: u32 = 5;

/// 32-entry Chebyshev piecewise-linear `(base, dec)` table for `2 / m - 1`
/// on `m in [1.0, 2.0)` scaled by `2^20` (max relative error `< 1 / 8401`,
/// strictly tighter than the PowerPC 750CL `1 / 4096` estimate bound).
const FRES_LUT: [(u32, u32); 32] = [
    (1048332, 63550),
    (984803, 59812),
    (925010, 56394),
    (868633, 53261),
    (815387, 50382),
    (765018, 47730),
    (717300, 45283),
    (672028, 43019),
    (629019, 40920),
    (588108, 38971),
    (549145, 37159),
    (511993, 35470),
    (476530, 33893),
    (442643, 32420),
    (410229, 31040),
    (379194, 29747),
    (349452, 28533),
    (320923, 27391),
    (293536, 26317),
    (267223, 25305),
    (241921, 24350),
    (217574, 23448),
    (194129, 22596),
    (171536, 21789),
    (149750, 21024),
    (128728, 20299),
    (108431, 19611),
    (88823, 18957),
    (69867, 18336),
    (51533, 17744),
    (33791, 17181),
    (16611, 16644),
];

/// 32-entry Chebyshev piecewise-linear `(base, dec)` table for `2 / sqrt(m) - 1`
/// scaled by `2^20`: entries `0..16` cover even exponents `m in [1.0, 2.0)`,
/// entries `16..32` cover odd exponents `m in [2.0, 4.0)` (max relative error
/// `< 1 / 5754`, strictly tighter than the PowerPC 750CL `1 / 4096` estimate bound).
const FRSQRTE_LUT: [(u32, u32); 32] = [
    (1048220, 62616),
    (985653, 57322),
    (928371, 52735),
    (875668, 48729),
    (826967, 45205),
    (781785, 42087),
    (739717, 39312),
    (700423, 36828),
    (663609, 34596),
    (629026, 32580),
    (596457, 30753),
    (565713, 29090),
    (536631, 27573),
    (509066, 26182),
    (482891, 24905),
    (457992, 23728),
    (434083, 44276),
    (389841, 40533),
    (349336, 37289),
    (312070, 34457),
    (277633, 31965),
    (245685, 29760),
    (215938, 27797),
    (188153, 26042),
    (162122, 24463),
    (137668, 23038),
    (114638, 21746),
    (92899, 20570),
    (72335, 19497),
    (52843, 18514),
    (34335, 17610),
    (16728, 16778),
];

/// Deterministic reciprocal estimate (`fres` / `ps_res`) rounded to `f32` then widened to `f64`.
#[inline]
fn fres_estimate(x: f64) -> f64 {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let exp = (bits >> 52) & 0x7FF;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;

    if exp == 0x7FF {
        if mant != 0 {
            return f64::from_bits(bits | 0x0008_0000_0000_0000);
        }
        return f64::from_bits(sign);
    }
    if exp == 0 {
        // Zero overflows f32 reciprocal to +-Inf; subnormals clamp to +-f32::MAX on 750CL.
        if mant == 0 {
            return f64::from_bits(sign | 0x7FF0_0000_0000_0000);
        }
        return f64::from_bits(sign | (f32::MAX as f64).to_bits());
    }

    let e = (exp as i32) - 1023;
    if exp >= 1149 {
        return f64::from_bits(sign);
    }
    if exp < 895 {
        return f64::from_bits(sign | (f32::MAX as f64).to_bits());
    }

    let idx = ((mant >> 47) & 0x1F) as usize;
    let sub_mant = mant & ((1u64 << 47) - 1);
    let (base, dec) = FRES_LUT[idx];
    let interp = ((dec as u64) * sub_mant) >> 47;
    let y = (base as i64) - (interp as i64);

    let (out_exp, out_mant) = if y < 0 {
        (1021 - e, (((1i64 << 19) + y) as u64) << 33)
    } else {
        (1022 - e, (y as u64) << 32)
    };
    let val = f64::from_bits(sign | ((out_exp as u64) << 52) | out_mant);
    (val as f32) as f64
}

/// Deterministic reciprocal square-root estimate (`frsqrte` / `ps_rsqrte`).
#[inline]
fn frsqrte_estimate(x: f64) -> f64 {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let exp = (bits >> 52) & 0x7FF;
    let mut mant = bits & 0x000F_FFFF_FFFF_FFFF;

    if exp == 0x7FF {
        if mant != 0 {
            return f64::from_bits(bits | 0x0008_0000_0000_0000);
        }
        return if sign != 0 {
            f64::from_bits(0x7FF8_0000_0000_0000)
        } else {
            0.0
        };
    }
    if exp == 0 && mant == 0 {
        return f64::from_bits(sign | 0x7FF0_0000_0000_0000);
    }
    if sign != 0 {
        return f64::from_bits(0x7FF8_0000_0000_0000);
    }

    let mut e = (exp as i32) - 1023;
    if exp == 0 {
        e = -1022;
        while (mant & (1u64 << 52)) == 0 {
            mant <<= 1;
            e -= 1;
        }
        mant &= (1u64 << 52) - 1;
    }

    let q = e.div_euclid(2);
    let odd = (e & 1) as usize;
    let idx = (odd << 4) | (((mant >> 48) & 0xF) as usize);
    let sub_mant = mant & ((1u64 << 48) - 1);
    let (base, dec) = FRSQRTE_LUT[idx];
    let interp = ((dec as u64) * sub_mant) >> 48;
    let y = (base as i64) - (interp as i64);

    let (out_exp, out_mant) = if y < 0 {
        (1021 - q, (((1i64 << 19) + y) as u64) << 33)
    } else {
        (1022 - q, (y as u64) << 32)
    };
    f64::from_bits(((out_exp as u64) << 52) | out_mant)
}

#[derive(Clone, Copy)]
struct MemAccess {
    fastmem: bool,
    fault_fastmem: bool,
    mask: Option<u32>,
    ram_ranges: [(u32, u32); 4],
}

impl MemAccess {
    #[inline]
    unsafe fn from_ec(ec: *mut Ppc32ExecContext) -> Self {
        let loaded_ptr = unsafe { (*ec).loaded_ptr };
        if loaded_ptr.is_null() {
            return Self {
                fastmem: false,
                fault_fastmem: false,
                mask: None,
                ram_ranges: [(0, 0); 4],
            };
        }
        let flags = unsafe { (*loaded_ptr).flags() };
        let fault_fastmem = (flags & CACHE_FLAG_FASTMEM_FAULT) != 0;
        let fastmem = (flags & CACHE_FLAG_FASTMEM) != 0 && !fault_fastmem;
        let mask = if fastmem && (flags & CACHE_FLAG_FASTMEM_MASKED) != 0 {
            unsafe { (*loaded_ptr).fastmem_mask() }
        } else {
            None
        };
        let ram_ranges = if fault_fastmem {
            unsafe { (*ec).fastmem_ram_ranges }
        } else {
            [(0, 0); 4]
        };
        Self {
            fastmem,
            fault_fastmem,
            mask,
            ram_ranges,
        }
    }

    #[inline(always)]
    fn in_ram(self, addr: u32, width: u32) -> bool {
        for &(base, len) in &self.ram_ranges {
            if len == 0 {
                break;
            }
            if len >= width && addr.wrapping_sub(base) <= len - width {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn eff(self, addr: u32) -> u32 {
        match self.mask {
            Some(m) => addr & m,
            None => addr,
        }
    }

    #[inline]
    unsafe fn read8(self, ctx: &mut Ppc32Context, addr: u32) -> u8 {
        if self.fault_fastmem {
            let base = ctx.read_pages as *const u8;
            if !base.is_null() && self.in_ram(addr, 1) {
                return unsafe { *base.add(addr as usize) };
            }
            return unsafe { ((*ctx.host).read8)(ctx, addr) };
        }
        if self.fastmem {
            let base = ctx.read_pages as *const u8;
            if !base.is_null() {
                return unsafe { *base.add(self.eff(addr) as usize) };
            }
        }
        unsafe { mem_read8(ctx, addr) }
    }

    #[inline]
    unsafe fn read16_be(self, ctx: &mut Ppc32Context, addr: u32) -> u16 {
        if self.fault_fastmem {
            let base = ctx.read_pages as *const u8;
            if !base.is_null() && self.in_ram(addr, 2) {
                return u16::from_be(unsafe {
                    (base.add(addr as usize) as *const u16).read_unaligned()
                });
            }
            return unsafe { ((*ctx.host).read16)(ctx, addr) };
        }
        if self.fastmem {
            let base = ctx.read_pages as *const u8;
            if !base.is_null() {
                return u16::from_be(unsafe {
                    (base.add(self.eff(addr) as usize) as *const u16).read_unaligned()
                });
            }
        }
        unsafe { mem_read16_be(ctx, addr) }
    }

    #[inline]
    unsafe fn read32_be(self, ctx: &mut Ppc32Context, addr: u32) -> u32 {
        if self.fault_fastmem {
            let base = ctx.read_pages as *const u8;
            if !base.is_null() && self.in_ram(addr, 4) {
                return u32::from_be(unsafe {
                    (base.add(addr as usize) as *const u32).read_unaligned()
                });
            }
            return unsafe { ((*ctx.host).read32)(ctx, addr) };
        }
        if self.fastmem {
            let base = ctx.read_pages as *const u8;
            if !base.is_null() {
                return u32::from_be(unsafe {
                    (base.add(self.eff(addr) as usize) as *const u32).read_unaligned()
                });
            }
        }
        unsafe { mem_read32_be(ctx, addr) }
    }

    #[inline]
    unsafe fn write8(self, ctx: &mut Ppc32Context, addr: u32, val: u8) {
        if self.fault_fastmem {
            let base = ctx.write_pages as *mut u8;
            if !base.is_null() && self.in_ram(addr, 1) {
                unsafe { *base.add(addr as usize) = val };
                return;
            }
            unsafe { ((*ctx.host).write8)(ctx, addr, val) };
            return;
        }
        if self.fastmem {
            let base = ctx.write_pages as *mut u8;
            if !base.is_null() {
                unsafe { *base.add(self.eff(addr) as usize) = val };
                return;
            }
        }
        unsafe { mem_write8(ctx, addr, val) };
    }

    #[inline]
    unsafe fn write16_be(self, ctx: &mut Ppc32Context, addr: u32, val: u16) {
        if self.fault_fastmem {
            let base = ctx.write_pages as *mut u8;
            if !base.is_null() && self.in_ram(addr, 2) {
                unsafe { (base.add(addr as usize) as *mut u16).write_unaligned(val.to_be()) };
                return;
            }
            unsafe { ((*ctx.host).write16)(ctx, addr, val) };
            return;
        }
        if self.fastmem {
            let base = ctx.write_pages as *mut u8;
            if !base.is_null() {
                unsafe {
                    (base.add(self.eff(addr) as usize) as *mut u16).write_unaligned(val.to_be())
                };
                return;
            }
        }
        unsafe { mem_write16_be(ctx, addr, val) };
    }

    #[inline]
    unsafe fn write32_be(self, ctx: &mut Ppc32Context, addr: u32, val: u32) {
        if self.fault_fastmem {
            let base = ctx.write_pages as *mut u8;
            if !base.is_null() && self.in_ram(addr, 4) {
                unsafe { (base.add(addr as usize) as *mut u32).write_unaligned(val.to_be()) };
                return;
            }
            unsafe { ((*ctx.host).write32)(ctx, addr, val) };
            return;
        }
        if self.fastmem {
            let base = ctx.write_pages as *mut u8;
            if !base.is_null() {
                unsafe {
                    (base.add(self.eff(addr) as usize) as *mut u32).write_unaligned(val.to_be())
                };
                return;
            }
        }
        unsafe { mem_write32_be(ctx, addr, val) };
    }
}

#[inline(always)]
fn quantize_to_i32(val: f64, scale: f64, min: i32, max: i32) -> i32 {
    let s = val * scale;
    if s.is_nan() {
        0
    } else {
        (s as i32).clamp(min, max)
    }
}

aot_helper_fn!(
    /// Unified PowerPC 32-bit runtime helper covering quantized paired-single
    /// loads/stores (`psq_l`/`psq_st`), reciprocal / reciprocal square-root
    /// estimates (`fres`/`ps_res`, `frsqrte`/`ps_rsqrte`), and `dcbz`.
    ///
    /// # Safety
    /// `ec` must be a valid, writable pointer to a live `Ppc32ExecContext`.
    pub unsafe fn ppc_helper(
    ec: *mut Ppc32ExecContext,
    arg0: u32,
    arg1: u32,
    imm: u32,
) {
    let kind = imm >> 29;
    let payload = imm & 0x1FFF_FFFF;

    match kind {
        HELPER_PSQ_LOAD => {
            let mem = unsafe { MemAccess::from_ec(ec) };
            let ctx = unsafe { &mut (*ec).ctx };
            let ea = arg0;
            let gqr = arg1;
            let fr = ((payload >> 1) & 31) as usize;
            let w = (payload & 1) != 0;
            let ld_scale = (((((gqr >> 24) & 0x3F) as i8) << 2) >> 2) as i32;
            let ld_type = (gqr >> 16) & 7;
            let dequant = f64::from_bits(((1023 - ld_scale) as u64) << 52);

            let (ps0, ps1) = match ld_type {
                0 => {
                    let v0 = f32::from_bits(unsafe { mem.read32_be(ctx, ea) }) as f64;
                    let v1 = if w {
                        1.0
                    } else {
                        f32::from_bits(unsafe { mem.read32_be(ctx, ea.wrapping_add(4)) }) as f64
                    };
                    (v0, v1)
                }
                4 => {
                    let v0 = ((unsafe { mem.read8(ctx, ea) } as f64 * dequant) as f32) as f64;
                    let v1 = if w {
                        1.0
                    } else {
                        ((unsafe { mem.read8(ctx, ea.wrapping_add(1)) } as f64 * dequant) as f32)
                            as f64
                    };
                    (v0, v1)
                }
                5 => {
                    let v0 = ((unsafe { mem.read16_be(ctx, ea) } as f64 * dequant) as f32) as f64;
                    let v1 = if w {
                        1.0
                    } else {
                        ((unsafe { mem.read16_be(ctx, ea.wrapping_add(2)) } as f64 * dequant)
                            as f32) as f64
                    };
                    (v0, v1)
                }
                6 => {
                    let v0 =
                        (((unsafe { mem.read8(ctx, ea) } as i8) as f64 * dequant) as f32) as f64;
                    let v1 = if w {
                        1.0
                    } else {
                        (((unsafe { mem.read8(ctx, ea.wrapping_add(1)) } as i8) as f64 * dequant)
                            as f32) as f64
                    };
                    (v0, v1)
                }
                7 => {
                    let v0 = (((unsafe { mem.read16_be(ctx, ea) } as i16) as f64 * dequant) as f32)
                        as f64;
                    let v1 = if w {
                        1.0
                    } else {
                        (((unsafe { mem.read16_be(ctx, ea.wrapping_add(2)) } as i16) as f64
                            * dequant) as f32) as f64
                    };
                    (v0, v1)
                }
                _ => (0.0, if w { 1.0 } else { 0.0 }),
            };
            ctx.fpr[fr][0] = ps0;
            ctx.fpr[fr][1] = ps1;
        }
        HELPER_PSQ_STORE => {
            let mem = unsafe { MemAccess::from_ec(ec) };
            let ctx = unsafe { &mut (*ec).ctx };
            let ea = arg0;
            let gqr = arg1;
            let fr = ((payload >> 1) & 31) as usize;
            let w = (payload & 1) != 0;
            let st_scale = (((((gqr >> 8) & 0x3F) as i8) << 2) >> 2) as i32;
            let st_type = gqr & 7;
            let scale = f64::from_bits(((1023 + st_scale) as u64) << 52);
            let ps0 = ctx.fpr[fr][0];
            let ps1 = ctx.fpr[fr][1];

            match st_type {
                0 => {
                    let rn = ctx.fpscr & 3;
                    let ftz = (ctx.fpscr & 4) != 0;
                    unsafe {
                        mem.write32_be(ctx, ea, (round_f64_to_f32_rn(ps0, rn, ftz) as f32).to_bits())
                    };
                    if !w {
                        unsafe {
                            mem.write32_be(
                                ctx,
                                ea.wrapping_add(4),
                                (round_f64_to_f32_rn(ps1, rn, ftz) as f32).to_bits(),
                            )
                        };
                    }
                }
                4 => {
                    let v0 = quantize_to_i32(ps0, scale, 0, 255) as u8;
                    unsafe { mem.write8(ctx, ea, v0) };
                    if !w {
                        let v1 = quantize_to_i32(ps1, scale, 0, 255) as u8;
                        unsafe { mem.write8(ctx, ea.wrapping_add(1), v1) };
                    }
                }
                5 => {
                    let v0 = quantize_to_i32(ps0, scale, 0, 65535) as u16;
                    unsafe { mem.write16_be(ctx, ea, v0) };
                    if !w {
                        let v1 = quantize_to_i32(ps1, scale, 0, 65535) as u16;
                        unsafe { mem.write16_be(ctx, ea.wrapping_add(2), v1) };
                    }
                }
                6 => {
                    let v0 = quantize_to_i32(ps0, scale, -128, 127) as i8 as u8;
                    unsafe { mem.write8(ctx, ea, v0) };
                    if !w {
                        let v1 = quantize_to_i32(ps1, scale, -128, 127) as i8 as u8;
                        unsafe { mem.write8(ctx, ea.wrapping_add(1), v1) };
                    }
                }
                7 => {
                    let v0 = quantize_to_i32(ps0, scale, -32768, 32767) as i16 as u16;
                    unsafe { mem.write16_be(ctx, ea, v0) };
                    if !w {
                        let v1 = quantize_to_i32(ps1, scale, -32768, 32767) as i16 as u16;
                        unsafe { mem.write16_be(ctx, ea.wrapping_add(2), v1) };
                    }
                }
                _ => {}
            }
        }
        HELPER_FRES => {
            let ctx = unsafe { &mut (*ec).ctx };
            let frd = ((payload >> 6) & 31) as usize;
            let frb = ((payload >> 1) & 31) as usize;
            let paired = (payload & 1) != 0;
            let b0 = ctx.fpr[frb][0];
            if paired {
                let b1 = ctx.fpr[frb][1];
                ctx.fpr[frd][0] = fres_estimate(b0);
                ctx.fpr[frd][1] = fres_estimate(b1);
            } else {
                ctx.fpr[frd][0] = fres_estimate(b0);
            }
        }
        HELPER_FRSQRTE => {
            let ctx = unsafe { &mut (*ec).ctx };
            let frd = ((payload >> 6) & 31) as usize;
            let frb = ((payload >> 1) & 31) as usize;
            let paired = (payload & 1) != 0;
            let b0 = ctx.fpr[frb][0];
            if paired {
                let b1 = ctx.fpr[frb][1];
                ctx.fpr[frd][0] = (frsqrte_estimate(b0) as f32) as f64;
                ctx.fpr[frd][1] = (frsqrte_estimate(b1) as f32) as f64;
            } else {
                ctx.fpr[frd][0] = frsqrte_estimate(b0);
            }
        }
        HELPER_DCBZ => {
            let mem = unsafe { MemAccess::from_ec(ec) };
            let ctx = unsafe { &mut (*ec).ctx };
            let ea = arg0 & !31;
            if mem.fault_fastmem && !ctx.write_pages.is_null() && mem.in_ram(ea, 32) {
                unsafe { std::ptr::write_bytes((ctx.write_pages as *mut u8).add(ea as usize), 0, 32) };
                return;
            }
            if !mem.fastmem && !mem.fault_fastmem && !ctx.write_pages.is_null() {
                let page = unsafe { *ctx.write_pages.add((ea >> 12) as usize) };
                let off = (ea & 0xFFF) as usize;
                if !page.is_null() && off <= 0xFE0 {
                    unsafe { std::ptr::write_bytes(page.add(off), 0, 32) };
                    return;
                }
            }
            for i in (0..32u32).step_by(4) {
                unsafe { mem.write32_be(ctx, ea.wrapping_add(i), 0) };
            }
        }
        HELPER_SOFT_FMA => {
            let ec_ref = unsafe { &mut *ec };
            let a = f64::from_bits(ec_ref.soft_fma_args[0]);
            let c = f64::from_bits(ec_ref.soft_fma_args[1]);
            let b = f64::from_bits(ec_ref.soft_fma_args[2]);
            let sub = (payload & 1) != 0;
            let single = (payload & 2) != 0;
            let rn = ec_ref.ctx.fpscr & 3;
            let ftz = (ec_ref.ctx.fpscr & 4) != 0;
            let b_s = if sub && !b.is_nan() {
                f64::from_bits(b.to_bits() ^ (1u64 << 63))
            } else {
                b
            };
            let res = if single {
                soft_fma_f32_single(a, c, b_s, rn, ftz)
            } else {
                soft_fma_f64(a, c, b_s, rn)
            };
            ec_ref.soft_fma_args[0] = res.to_bits();
        }
        _ => {}
    }
});
