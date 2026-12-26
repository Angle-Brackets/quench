//! Target host architecture selection and zero-dependency machine-code encoders.

use std::fmt;

pub mod a64;
pub(crate) mod abi;
pub mod ir_a64;
pub mod ir_x64;
pub(crate) mod rt_a64;
pub(crate) mod rt_x64;
pub mod x64;

/// Native host ISA targeted by Quench's emitters and cache files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HostArch {
    X86_64 = 1,
    AArch64 = 2,
}

impl HostArch {
    /// Returns the running host's architecture if supported by Quench.
    #[inline]
    pub const fn native() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            Some(Self::X86_64)
        }
        #[cfg(target_arch = "aarch64")]
        {
            Some(Self::AArch64)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            None
        }
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::X86_64),
            2 => Some(Self::AArch64),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::AArch64 => "aarch64",
        }
    }
}

impl fmt::Display for HostArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
