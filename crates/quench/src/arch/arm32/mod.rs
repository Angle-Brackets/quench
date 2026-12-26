//! ARMv6K + Thumb-1 + VFPv2 guest frontend and native code emitters.

pub mod abi;
pub mod discover;
pub mod emit_a64;
pub mod emit_x64;
pub mod helpers;
pub mod lift;

use crate::backend::{ir_a64, ir_x64, HostArch};
use crate::binary::{BinaryLayout, Program};
use crate::runtime::{CompileOptions, CompilePipeline, CompiledImage};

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
    match (options.pipeline, options.target) {
        (CompilePipeline::LegacyDirect, HostArch::X86_64) => emit_x64::compile_layout(
            program_id,
            layout,
            raw,
            override_addrs,
            hints,
            options,
            progress,
        ),
        (CompilePipeline::LegacyDirect, HostArch::AArch64) => emit_a64::compile_layout(
            program_id,
            layout,
            raw,
            override_addrs,
            hints,
            options,
            progress,
        ),
        (CompilePipeline::Ir, HostArch::X86_64) => ir_x64::compile_layout(
            program_id,
            layout,
            raw,
            override_addrs,
            hints,
            options,
            progress,
        ),
        (CompilePipeline::Ir, HostArch::AArch64) => ir_a64::compile_layout(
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
    match (options.pipeline, options.target) {
        (CompilePipeline::LegacyDirect, HostArch::X86_64) => emit_x64::compile_program(
            program_id,
            text_hash,
            program,
            override_addrs,
            options,
            progress,
        ),
        (CompilePipeline::LegacyDirect, HostArch::AArch64) => emit_a64::compile_program(
            program_id,
            text_hash,
            program,
            override_addrs,
            options,
            progress,
        ),
        (CompilePipeline::Ir, HostArch::X86_64) => ir_x64::compile_program(
            program_id,
            text_hash,
            program,
            override_addrs,
            options,
            progress,
        ),
        (CompilePipeline::Ir, HostArch::AArch64) => ir_a64::compile_program(
            program_id,
            text_hash,
            program,
            override_addrs,
            options,
            progress,
        ),
    }
}
