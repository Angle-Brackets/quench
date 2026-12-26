//! Guest architecture frontends.

use std::fmt;

pub mod arm32;
pub mod ppc32;

/// Guest CPU architecture compiled by Quench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[non_exhaustive]
pub enum GuestArch {
    /// ARMv6K + Thumb-1 + VFPv2 (32-bit little-endian).
    Arm32 = 1,
    /// PowerPC 32-bit Gekko / Broadway (GameCube & Wii, big-endian).
    Ppc32 = 2,
}

impl GuestArch {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Arm32),
            2 => Some(Self::Ppc32),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arm32 => "arm32",
            Self::Ppc32 => "ppc32",
        }
    }
}

impl fmt::Display for GuestArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
