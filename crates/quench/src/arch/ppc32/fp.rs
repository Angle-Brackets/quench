//! Clean-room pure-Rust IEEE-754 exact FMA and GameCube/Wii Gekko single-precision
//! floating-point utilities.
//!
//! Used by the `ppc32` software-FMA fallback helper (`use_x64_fma3 = false`) and
//! by differential tests / reference interpreters.

/// Rounds a double-precision `frC` operand to 25 significant mantissa bits
/// (Gekko/Broadway single-precision multiply / FMA input quirk).
///
/// Matches `(bits & 0xFFFF_FFFF_F800_0000).wrapping_add(bits & 0x0800_0000)`
/// and AArch64 `URSHR #28; SHL #28` bit-for-bit for all 64-bit values, and is
/// an exact identity for all `f32`-representable values.
#[inline]
pub fn force_25_bit(d: f64) -> f64 {
    f64::from_bits(d.to_bits().wrapping_add(0x0800_0000) & !0x0FFF_FFFF)
}

/// Negates `d` only when it is not NaN (PowerPC `fnmadd`/`fnmsub`/`ps_nmadd`/`ps_nmsub`
/// leave NaN bits untouched after rounding).
#[inline]
pub fn ppc_neg_f64(d: f64) -> f64 {
    if d.is_nan() {
        d
    } else {
        f64::from_bits(d.to_bits() ^ (1u64 << 63))
    }
}

#[inline(always)]
fn u256_shr_sticky(mut hi: u128, mut lo: u128, shift: u32, mut sticky: bool) -> (u128, u128, bool) {
    if shift == 0 {
        return (hi, lo, sticky);
    }
    if shift >= 256 {
        sticky |= (hi | lo) != 0;
        return (0, 0, sticky);
    }
    if shift >= 128 {
        sticky |= lo != 0;
        let s = shift - 128;
        if s > 0 {
            sticky |= (hi & ((1u128 << s) - 1)) != 0;
            lo = hi >> s;
        } else {
            lo = hi;
        }
        hi = 0;
    } else {
        sticky |= (lo & ((1u128 << shift) - 1)) != 0;
        lo = (lo >> shift) | (hi << (128 - shift));
        hi >>= shift;
    }
    (hi, lo, sticky)
}

#[inline(always)]
fn u256_add(a_hi: u128, a_lo: u128, b_hi: u128, b_lo: u128) -> (u128, u128) {
    let (lo, carry) = a_lo.overflowing_add(b_lo);
    let hi = a_hi.wrapping_add(b_hi).wrapping_add(carry as u128);
    (hi, lo)
}

#[inline(always)]
fn u256_sub(a_hi: u128, a_lo: u128, b_hi: u128, b_lo: u128) -> (u128, u128) {
    let (lo, borrow) = a_lo.overflowing_sub(b_lo);
    let hi = a_hi.wrapping_sub(b_hi).wrapping_sub(borrow as u128);
    (hi, lo)
}

#[inline(always)]
fn unpack_finite_nonzero(bits: u64) -> (bool, i32, u64) {
    let sign = (bits >> 63) != 0;
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    let mut frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if raw_exp != 0 {
        (sign, raw_exp - 1023, (1u64 << 52) | frac)
    } else {
        let mut exp = -1022;
        let shift = frac.leading_zeros() - 11;
        frac <<= shift;
        exp -= shift as i32;
        (sign, exp, frac)
    }
}

#[inline(always)]
fn should_round_up(sign: bool, lsb_odd: bool, guard: bool, sticky: bool, rn: u32) -> bool {
    match rn & 3 {
        0 => guard && (sticky || lsb_odd),
        1 => false,
        2 => !sign && (guard || sticky),
        _ => sign && (guard || sticky),
    }
}

const CANONICAL_QNAN_F64: u64 = 0x7FF8_0000_0000_0000;
const QUIET_BIT_F64: u64 = 0x0008_0000_0000_0000;

/// Exact IEEE-754 binary64 single-rounding `fma(a, c, b)` honoring PowerPC rounding modes
/// (`0 = RN`, `1 = RZ`, `2 = +Inf`, `3 = -Inf`) and PowerPC NaN precedence (`a`, `b`, `c`).
pub fn soft_fma_f64(a: f64, c: f64, b: f64, rn: u32) -> f64 {
    let rn = rn & 3;
    let ab = a.to_bits();
    let cb = c.to_bits();
    let bb = b.to_bits();

    let a_exp = (ab >> 52) & 0x7FF;
    let c_exp = (cb >> 52) & 0x7FF;
    let b_exp = (bb >> 52) & 0x7FF;
    let a_frac = ab & 0x000F_FFFF_FFFF_FFFF;
    let c_frac = cb & 0x000F_FFFF_FFFF_FFFF;
    let b_frac = bb & 0x000F_FFFF_FFFF_FFFF;

    // PowerPC NaN check order is (a, b, c).
    if a_exp == 0x7FF && a_frac != 0 {
        return f64::from_bits(ab | QUIET_BIT_F64);
    }
    if b_exp == 0x7FF && b_frac != 0 {
        return f64::from_bits(bb | QUIET_BIT_F64);
    }
    if c_exp == 0x7FF && c_frac != 0 {
        return f64::from_bits(cb | QUIET_BIT_F64);
    }

    let sa = (ab >> 63) != 0;
    let sc = (cb >> 63) != 0;
    let sb = (bb >> 63) != 0;
    let sp = sa ^ sc;

    let a_zero = a_exp == 0 && a_frac == 0;
    let c_zero = c_exp == 0 && c_frac == 0;
    let b_zero = b_exp == 0 && b_frac == 0;
    let a_inf = a_exp == 0x7FF;
    let c_inf = c_exp == 0x7FF;
    let b_inf = b_exp == 0x7FF;

    if a_inf || c_inf {
        if a_zero || c_zero {
            return f64::from_bits(CANONICAL_QNAN_F64);
        }
        if b_inf && sb != sp {
            return f64::from_bits(CANONICAL_QNAN_F64);
        }
        return f64::from_bits(((sp as u64) << 63) | 0x7FF0_0000_0000_0000);
    }
    if b_inf {
        return b;
    }

    if a_zero || c_zero {
        if b_zero {
            let z_sign = if sp == sb { sp } else { rn == 3 };
            return f64::from_bits((z_sign as u64) << 63);
        }
        return b;
    }

    // Exact product: pm in [2^104, 2^106), normalize so MSB is at bit 105.
    let (_, ae, am) = unpack_finite_nonzero(ab);
    let (_, ce, cm) = unpack_finite_nonzero(cb);
    let mut pe = ae + ce;
    let mut pm = (am as u128) * (cm as u128);
    if (pm >> 105) != 0 {
        pe += 1;
    } else {
        pm <<= 1;
    }

    let (sign, mut exp, mut hi, mut lo, mut sticky) = if b_zero {
        // Place MSB (bit 105) at bit 253 of (hi, lo) => hi = pm << 20, lo = 0.
        (sp, pe, pm << 20, 0u128, false)
    } else {
        let (_, be, bm) = unpack_finite_nonzero(bb);
        let bm128 = (bm as u128) << 53;

        let p_ge_b = (pe > be) || (pe == be && pm >= bm128);
        if pe == be && pm == bm128 && sp != sb {
            return f64::from_bits(((rn == 3) as u64) << 63);
        }

        let (ls, le, lm, ss, se, sm) = if p_ge_b {
            (sp, pe, pm, sb, be, bm128)
        } else {
            (sb, be, bm128, sp, pe, pm)
        };

        let l_hi = lm << 20;
        let l_lo = 0u128;
        let diff = (le - se) as u32;
        let (s_hi, s_lo, s_sticky) = if diff <= 148 {
            let lsh = 148 - diff;
            if lsh >= 128 {
                (sm << (lsh - 128), 0, false)
            } else if lsh == 0 {
                (0, sm, false)
            } else {
                (sm >> (128 - lsh), sm << lsh, false)
            }
        } else {
            let rsh = diff - 148;
            u256_shr_sticky(0, sm, rsh, false)
        };

        if ls == ss {
            let (h, l) = u256_add(l_hi, l_lo, s_hi, s_lo);
            (ls, le, h, l, s_sticky)
        } else {
            let (mut h, mut l) = u256_sub(l_hi, l_lo, s_hi, s_lo);
            if s_sticky {
                let (nl, borrow) = l.overflowing_sub(1);
                l = nl;
                h = h.wrapping_sub(borrow as u128);
            }
            (ls, le, h, l, s_sticky)
        }
    };

    // Normalize so MSB sits at bit 253 (hi bit 125).
    if (hi >> 126) != 0 {
        sticky |= (lo & 1) != 0;
        lo = (lo >> 1) | (hi << 127);
        hi >>= 1;
        exp += 1;
    } else if (hi >> 125) == 0 {
        let shift = if hi != 0 {
            hi.leading_zeros() - 2
        } else {
            126 + lo.leading_zeros()
        };
        if shift >= 128 {
            hi = lo << (shift - 128);
            lo = 0;
        } else {
            hi = (hi << shift) | (lo >> (128 - shift));
            lo <<= shift;
        }
        exp -= shift as i32;
    }

    // Handle subnormal exponent shift before rounding to 53 bits.
    let mut biased_exp = exp + 1023;
    if biased_exp <= 0 {
        let sub_shift = (1 - biased_exp) as u32;
        let (nh, nl, nst) = u256_shr_sticky(hi, lo, sub_shift, sticky);
        hi = nh;
        lo = nl;
        sticky = nst;
        biased_exp = 0;
    }

    // Extract 53-bit significand from hi[125..=73], guard = hi[72], sticky = rest.
    let mut sig53 = (hi >> 73) as u64;
    let guard = ((hi >> 72) & 1) != 0;
    let rem_sticky = sticky || lo != 0 || (hi & ((1u128 << 72) - 1)) != 0;
    if should_round_up(sign, (sig53 & 1) != 0, guard, rem_sticky, rn) {
        sig53 += 1;
        if biased_exp == 0 {
            if sig53 == (1u64 << 52) {
                biased_exp = 1;
            }
        } else if sig53 == (1u64 << 53) {
            sig53 >>= 1;
            biased_exp += 1;
        }
    }

    if biased_exp >= 2047 {
        let overflow_inf = rn == 0 || (rn == 2 && !sign) || (rn == 3 && sign);
        let mag = if overflow_inf {
            0x7FF0_0000_0000_0000
        } else {
            0x7FEF_FFFF_FFFF_FFFF
        };
        return f64::from_bits(((sign as u64) << 63) | mag);
    }

    if biased_exp == 0 && sig53 == 0 {
        return f64::from_bits((sign as u64) << 63);
    }

    f64::from_bits(
        ((sign as u64) << 63)
            | ((biased_exp as u64) << 52)
            | (sig53 & 0x000F_FFFF_FFFF_FFFF),
    )
}

/// Rounds an `f64` to IEEE-754 `f32` and widens back to `f64`, honoring PowerPC
/// rounding modes (`0 = RN`, `1 = RZ`, `2 = +Inf`, `3 = -Inf`) and optional
/// `FPSCR.NI` flush-to-zero on single-precision subnormal outputs.
pub fn round_f64_to_f32_rn(x: f64, rn: u32, ftz: bool) -> f64 {
    let bits = x.to_bits();
    let sign = (bits >> 63) != 0;
    let abs_bits = bits & 0x7FFF_FFFF_FFFF_FFFF;
    let raw_exp = (bits >> 52) & 0x7FF;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;

    if raw_exp == 0x7FF {
        return if frac != 0 { (x as f32) as f64 } else { x };
    }
    if abs_bits == 0 {
        return x;
    }

    // Gekko `FPSCR.NI` quirk: if pre-rounding magnitude is below smallest normal f32 (2^-126),
    // flush directly to signed zero even if rounding would have carried into normal.
    if ftz && abs_bits < 0x3810_0000_0000_0000 {
        return f64::from_bits((sign as u64) << 63);
    }

    let rn = rn & 3;
    let (_, exp, sig53) = unpack_finite_nonzero(bits);
    let mut biased_exp = exp + 127;

    let (mut sig24, guard, sticky) = if biased_exp <= 0 {
        let sub_shift = (1 - biased_exp) as u32;
        biased_exp = 0;
        let total = 29 + sub_shift;
        if total >= 64 {
            (0u32, false, true)
        } else {
            let s = (sig53 >> total) as u32;
            let g = ((sig53 >> (total - 1)) & 1) != 0;
            let st = (sig53 & ((1u64 << (total - 1)) - 1)) != 0;
            (s, g, st)
        }
    } else {
        let s = (sig53 >> 29) as u32;
        let g = ((sig53 >> 28) & 1) != 0;
        let st = (sig53 & 0x0FFF_FFFF) != 0;
        (s, g, st)
    };

    if should_round_up(sign, (sig24 & 1) != 0, guard, sticky, rn) {
        sig24 += 1;
        if biased_exp == 0 {
            if sig24 == (1u32 << 23) {
                biased_exp = 1;
            }
        } else if sig24 == (1u32 << 24) {
            sig24 >>= 1;
            biased_exp += 1;
        }
    }

    if biased_exp >= 255 {
        let overflow_inf = rn == 0 || (rn == 2 && !sign) || (rn == 3 && sign);
        let mag = if overflow_inf { 0x7F80_0000 } else { 0x7F7F_FFFF };
        return (f32::from_bits(((sign as u32) << 31) | mag)) as f64;
    }

    if biased_exp == 0 && sig24 == 0 {
        return f64::from_bits((sign as u64) << 63);
    }

    (f32::from_bits(((sign as u32) << 31) | ((biased_exp as u32) << 23) | (sig24 & 0x007F_FFFF)))
        as f64
}

/// Exact single-rounding single-precision FMA (`fmadds`/`fmsubs`/`ps_madd*`),
/// eliminating double rounding on `RN = 0` ties via Ole Møller's 2Sum EFT.
///
/// Callers apply `force_25_bit(c)` first when modelling Gekko's `frC` truncation quirk.
pub fn soft_fma_f32_single(a: f64, c: f64, b: f64, rn: u32, ftz: bool) -> f64 {
    let rn = rn & 3;
    let mut s = soft_fma_f64(a, c, b, rn);
    if rn == 0 && (s.to_bits() & 0x1FFF_FFFF) == 0x1000_0000 {
        let a_prime = b - s;
        let b_prime = s + a_prime;
        let delta_a = soft_fma_f64(a, c, a_prime, 0);
        let delta_b = b - b_prime;
        let err = delta_a + delta_b;
        if err != 0.0 && !err.is_nan() {
            let s_bits = s.to_bits();
            let same_sign = ((err.to_bits() ^ s_bits) >> 63) == 0;
            let adjusted = if same_sign {
                s_bits.wrapping_add(1)
            } else {
                s_bits.wrapping_sub(1)
            };
            s = f64::from_bits(adjusted);
        }
    }
    round_f64_to_f32_rn(s, rn, ftz)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    #[test]
    fn force_25_bit_identities_and_rounding() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 3.25, 1.0 / 3.0, 1e-30, 1e30, f32::MIN_POSITIVE] {
            let d = v as f64;
            assert_eq!(force_25_bit(d).to_bits(), d.to_bits());
        }
        assert_eq!(
            force_25_bit(f64::from_bits(0x3FF0_0000_0800_0000)).to_bits(),
            0x3FF0_0000_1000_0000
        );
        assert_eq!(
            force_25_bit(f64::from_bits(0x3FF0_0000_07FF_FFFF)).to_bits(),
            0x3FF0_0000_0000_0000
        );
        for &d in &[1.0f64 / 3.0, 1.0 / 7.0, -123.456789, f64::from_bits(0x0000_0000_0800_0001)] {
            let bits = d.to_bits();
            let ref_bits = (bits & 0xFFFF_FFFF_F800_0000).wrapping_add(bits & 0x0800_0000);
            assert_eq!(force_25_bit(d).to_bits(), ref_bits);
        }
    }

    #[test]
    fn soft_fma_f64_matches_mul_add_rn() {
        let edges: &[f64] = &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.5,
            -1.5,
            1.0 / 3.0,
            1.0 / 7.0,
            -123.456789,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            f64::MAX,
            f64::MIN,
            1e155,
            1e-155,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut checked = 0usize;
        for &a in edges {
            for &c in edges {
                for &b in &[0.0, -0.0, 1.0, -1.0, -123.456789, f64::MAX, f64::MIN_POSITIVE, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                    let got = soft_fma_f64(a, c, b, 0);
                    let exp = a.mul_add(c, b);
                    if exp.is_nan() {
                        assert!(got.is_nan(), "expected NaN for ({a:e}, {c:e}, {b:e}), got {got:e}");
                    } else {
                        assert_eq!(
                            got.to_bits(),
                            exp.to_bits(),
                            "mismatch for ({:#018x}, {:#018x}, {:#018x}): got={:#018x} exp={:#018x}",
                            a.to_bits(),
                            c.to_bits(),
                            b.to_bits(),
                            got.to_bits(),
                            exp.to_bits()
                        );
                    }
                    checked += 1;
                }
            }
        }
        let mut rng = Rng(0xF0A6_4000_1234_5678);
        for _ in 0..10_000 {
            let a = f64::from_bits(rng.next_u64());
            let c = f64::from_bits(rng.next_u64());
            let b = f64::from_bits(rng.next_u64());
            let got = soft_fma_f64(a, c, b, 0);
            let exp = a.mul_add(c, b);
            if exp.is_nan() {
                assert!(got.is_nan());
            } else {
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "rand mismatch ({:#018x}, {:#018x}, {:#018x}): got={:#018x} exp={:#018x}",
                    a.to_bits(),
                    c.to_bits(),
                    b.to_bits(),
                    got.to_bits(),
                    exp.to_bits()
                );
            }
            checked += 1;
        }
        assert!(checked > 10_000);
    }

    #[test]
    fn soft_fma_f32_single_mario_strikers_and_ties() {
        // Mario Strikers Charged single-rounding case (would double-round to 0xbf55_bf18).
        let a = f32::from_bits(0x4248_0000) as f64;
        let c = f32::from_bits(0xbc88_cc38) as f64;
        let b = f32::from_bits(0x1b1c_72a0) as f64;
        assert_eq!(
            (soft_fma_f32_single(a, c, b, 0, false) as f32).to_bits(),
            0xbf55_bf17
        );
        // Double-rounding tie down vs tie up (all 4 signs/parities).
        let base_even = 1.0f64;
        let half_ulp_f32 = f64::from_bits(0x3E70_0000_0000_0000); // 2^-24
        let tiny = f64::from_bits(0x3C00_0000_0000_0000); // 2^-63
        // Case 1: tie down to even + tiny positive -> round UP past even.
        let r1 = soft_fma_f32_single(base_even, half_ulp_f32 + tiny, base_even, 0, false);
        assert_eq!(r1, (1.0f32 + f32::EPSILON) as f64);
        // Case 2: just below tie to odd + tiny positive -> round UP (tie broke downward in f64).
        let base_odd = (1.0f32 + f32::EPSILON) as f64;
        let r2 = soft_fma_f32_single(base_odd, 1.0, half_ulp_f32 - tiny, 0, false);
        assert_eq!(r2, base_odd);
        // Case 3: negative tie to odd - tiny negative -> round DOWN away from 0.
        let r3 = soft_fma_f32_single(-base_odd, 1.0, -(half_ulp_f32 - tiny), 0, false);
        assert_eq!(r3, -base_odd);
        // Case 4: negative tie to even - tiny negative -> round DOWN (away from 0).
        let r4 = soft_fma_f32_single(-base_even, 1.0, -(half_ulp_f32 + tiny), 0, false);
        assert_eq!(r4, -(1.0f32 + f32::EPSILON) as f64);
    }
}
