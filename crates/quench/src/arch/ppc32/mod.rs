//! PowerPC 32-bit (GameCube Gekko / Wii Broadway) guest frontend and lifter.

pub mod abi;
pub mod discover;
pub mod fp;
pub mod helpers;
pub mod lift;

use rayon::prelude::*;

use crate::backend::{ir_a64, ir_x64, HostArch};
use crate::binary::{BinaryLayout, Program, SeedSource, Segment, SegmentDesc};
use crate::ir::{IrArena, IrFunction};
use crate::runtime::{CompileOptions, CompiledImage, MAX_OVERRIDES};

fn slice_segment(raw: &[u8], desc: SegmentDesc, name: &str) -> Result<Segment, String> {
    let end = desc
        .file_offset
        .checked_add(desc.size)
        .ok_or_else(|| format!("PPC32 {name} segment file range overflows"))?;
    let bytes = raw
        .get(desc.file_offset..end)
        .ok_or_else(|| {
            format!(
                "PPC32 {name} segment [{}..{}] exceeds input length {}",
                desc.file_offset,
                end,
                raw.len()
            )
        })?
        .to_vec();
    let v_end = (desc.base as u64)
        .checked_add(desc.size as u64)
        .ok_or_else(|| format!("PPC32 {name} virtual range overflows"))?;
    if v_end > (u32::MAX as u64) + 1 {
        return Err(format!(
            "PPC32 {name} virtual range [0x{:08X}..0x{:X}) exceeds 32-bit address space",
            desc.base, v_end
        ));
    }
    Ok(Segment::new(desc.base, bytes))
}

/// Compiles a big-endian PowerPC 32-bit binary described by `layout` and `raw`
/// for `options.target`, returning an error if any segment or the entry point is invalid.
pub fn compile_ppc32_layout(
    program_id: u64,
    layout: &BinaryLayout,
    raw: &[u8],
    overrides: &[u32],
    options: CompileOptions,
    on_progress: impl Fn(usize, usize) + Sync,
) -> Result<CompiledImage, String> {
    if layout.text.size < 4 {
        return Err(format!(
            "PPC32 .text segment size {} is smaller than one instruction",
            layout.text.size
        ));
    }
    let text = slice_segment(raw, layout.text, ".text")?;
    let rodata = layout
        .rodata
        .map(|d| slice_segment(raw, d, ".rodata"))
        .transpose()?;
    let data = layout
        .data
        .map(|d| slice_segment(raw, d, ".data"))
        .transpose()?;

    if (layout.entry & 3) != 0 {
        return Err(format!(
            "PPC32 entry point 0x{:08X} is not 4-byte aligned",
            layout.entry
        ));
    }
    if text.read32_be(layout.entry).is_none() {
        return Err(format!(
            "PPC32 entry point 0x{:08X} lies outside .text [0x{:08X}..0x{:X})",
            layout.entry,
            text.base,
            (text.base as u64) + (text.bytes.len() as u64)
        ));
    }

    let text_hash = text.hash();
    let mut seeds = Vec::with_capacity(1 + overrides.len());
    seeds.push((layout.entry, SeedSource::Entry));
    for &ovr in overrides {
        let key = ovr & !3;
        if text.read32_be(key).is_some() {
            seeds.push((key, SeedSource::Override));
        }
    }
    for seg in [rodata.as_ref(), data.as_ref()].into_iter().flatten() {
        for word in seg.bytes.as_chunks::<4>().0 {
            let value = u32::from_be_bytes(*word);
            if (value & 3) == 0 && text.read32_be(value).is_some() {
                seeds.push((value, SeedSource::Pointer));
            }
        }
    }

    let program = Program::new(text, seeds);
    Ok(compile_ppc32_program(
        program_id,
        text_hash,
        &program,
        overrides,
        options,
        on_progress,
    ))
}

/// Compiles a discovered PowerPC 32-bit [`Program`] for `options.target`.
pub fn compile_ppc32_program(
    program_id: u64,
    text_hash: u64,
    program: &Program,
    overrides: &[u32],
    options: CompileOptions,
    on_progress: impl Fn(usize, usize) + Sync,
) -> CompiledImage {
    let funcs = discover::analyze(program);
    let origins = discover::build_ppc32_origins(&program.text, &funcs);

    let mut override_keys: Vec<u32> = Vec::with_capacity(overrides.len().min(MAX_OVERRIDES));
    for (i, &ovr_raw) in overrides.iter().enumerate() {
        let key = ovr_raw & !3;
        if override_keys.contains(&key) {
            log::warn!(
                "skipping duplicate PPC32 override 0x{ovr_raw:08X} (normalized 0x{key:08X})"
            );
            continue;
        }
        if override_keys.len() >= MAX_OVERRIDES {
            log::warn!(
                "PPC32 override limit ({MAX_OVERRIDES}) reached; ignoring {} remaining override(s)",
                overrides.len() - i
            );
            break;
        }
        override_keys.push(key);
    }

    let mut known_entries: Vec<u32> = funcs.iter().map(|f| f.entry & !3).collect();
    known_entries.sort_unstable();
    known_entries.dedup();
    let known_targets = |addr: u32| known_entries.binary_search(&(addr & !3)).is_ok();

    let mut yield_pcs: Vec<u32> = program.yield_pcs.iter().copied().map(|pc| pc & !3).collect();
    yield_pcs.sort_unstable();
    yield_pcs.dedup();

    let lift_one =
        |scratch: &mut lift::LiftScratch, idx: usize, func: &discover::Function| -> IrFunction {
            let mut arena = IrArena::new();
            lift::lift_function_with_scratch(
                func.entry,
                func,
                idx as u32,
                &program.text,
                &known_targets,
                &yield_pcs,
                options,
                &mut arena,
                scratch,
            );
            arena
        };

    let mut ir_funcs: Vec<IrFunction> = if funcs.len() < 256 || cfg!(target_os = "horizon") {
        let mut scratch = lift::LiftScratch::new();
        funcs
            .iter()
            .enumerate()
            .map(|(idx, func)| lift_one(&mut scratch, idx, func))
            .collect()
    } else if let Some(threads) = options.threads {
        let num_threads = threads.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .stack_size(2 * 1024 * 1024)
            .thread_name(|i| format!("ppc32-lift-{i}"))
            .build();
        match pool {
            Ok(pool) => pool.install(|| {
                funcs
                    .par_iter()
                    .enumerate()
                    .map_init(lift::LiftScratch::new, |sc, (idx, func)| {
                        lift_one(sc, idx, func)
                    })
                    .collect()
            }),
            Err(_) => {
                let mut scratch = lift::LiftScratch::new();
                funcs
                    .iter()
                    .enumerate()
                    .map(|(idx, func)| lift_one(&mut scratch, idx, func))
                    .collect()
            }
        }
    } else {
        funcs
            .par_iter()
            .enumerate()
            .map_init(lift::LiftScratch::new, |sc, (idx, func)| {
                lift_one(sc, idx, func)
            })
            .collect()
    };

    match options.target {
        HostArch::X86_64 => ir_x64::compile_ppc32_ir_x64(
            program_id,
            text_hash,
            &mut ir_funcs,
            origins,
            override_keys,
            options,
            on_progress,
        ),
        HostArch::AArch64 => ir_a64::compile_ppc32_ir_a64(
            program_id,
            text_hash,
            &mut ir_funcs,
            origins,
            override_keys,
            options,
            on_progress,
        ),
    }
}
