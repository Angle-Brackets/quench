//! ARMv6K + Thumb-1 + VFPv2 guest frontend and native code emitters.

pub mod abi;
pub mod discover;
pub mod emit_a64;
pub mod emit_x64;
pub mod helpers;

use crate::backend::HostArch;
use crate::binary::{BinaryLayout, Program};
use crate::runtime::{CompileOptions, CompiledImage};

/// Compiles an ARM32 binary described by `layout` and `raw` for `options.target`.
pub fn compile_layout(
    program_id: u64,
    layout: &BinaryLayout,
    raw: &[u8],
    override_addrs: &[u32],
    hints: &[u32],
    options: CompileOptions,
    progress: impl Fn(usize, usize) + Sync,
) -> CompiledImage {
    match options.target {
        HostArch::X86_64 => emit_x64::compile_layout(
            program_id,
            layout,
            raw,
            override_addrs,
            hints,
            options,
            progress,
        ),
        HostArch::AArch64 => emit_a64::compile_layout(
            program_id,
            layout,
            raw,
            override_addrs,
            hints,
            options,
            progress,
        ),
    }
}

/// Compiles a discovered ARM32 [`Program`] for `options.target`.
pub fn compile_program(
    program_id: u64,
    text_hash: u64,
    program: &Program,
    override_addrs: &[u32],
    options: CompileOptions,
    progress: impl Fn(usize, usize) + Sync,
) -> CompiledImage {
    match options.target {
        HostArch::X86_64 => emit_x64::compile_program(
            program_id,
            text_hash,
            program,
            override_addrs,
            options,
            progress,
        ),
        HostArch::AArch64 => emit_a64::compile_program(
            program_id,
            text_hash,
            program,
            override_addrs,
            options,
            progress,
        ),
    }
}
