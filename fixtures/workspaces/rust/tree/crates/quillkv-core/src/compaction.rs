//! Leveled compaction: choosing what to merge and performing the merge.
//!
//! Level 0 holds fresh flushes whose key ranges may overlap, so it is measured
//! by file count (`L0_COMPACTION_TRIGGER`). Level 1 and below are measured by
//! total bytes: level N may hold `L1_MAX_BYTES * LEVEL_SIZE_MULTIPLIER^(N-1)`.
//! The level with the highest score at or above 1.0 is compacted into the next.

use crate::error::Result;
use crate::iterator::{EntryIter, MergingIterator};
use crate::manifest::VersionEdit;
use crate::options::{Options, L1_MAX_BYTES, LEVEL_SIZE_MULTIPLIER, NUM_LEVELS, TARGET_FILE_BYTES};
use crate::sstable_writer::{self, TableBuilder};
use crate::table_cache::TableCache;
use crate::types::{SeqNo, ValueKind};
use crate::version::{FileMeta, Version};
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// What one compaction job will read.
#[derive(Clone, Debug)]
pub struct CompactionPlan {
    /// Level the job drains; output goes to `level + 1`.
    pub level: usize,
    /// Files taken from `level`.
    pub inputs: Vec<Arc<FileMeta>>,
    /// Overlapping files from `level + 1` that must be rewritten with them.
    pub next_inputs: Vec<Arc<FileMeta>>,
}

/// Counters describing a finished job.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactionStats {
    /// Input file bytes read.
    pub bytes_read: u64,
    /// Output file bytes written.
    pub bytes_written: u64,
    /// Entries discarded because they were shadowed or were bottom tombstones.
    pub entries_dropped: u64,
    /// Number of output files produced.
    pub outputs: usize,
}

/// Everything a job needs besides the plan itself.
pub struct CompactionContext<'a> {
    /// Database directory (output files are created here).
    pub dir: &'a Path,
    /// Shared table cache used to open the inputs.
    pub cache: &'a TableCache,
    /// Engine options (block size, bloom budget).
    pub options: &'a Options,
    /// The version the plan was made against.
    pub version: &'a Version,
    /// Oldest sequence number any reader may still observe.
    pub smallest_snapshot: SeqNo,
}

/// Byte budget of `level` (meaningful for level 1 and deeper).
pub fn max_bytes_for_level(level: usize) -> u64 {
    let mut budget = L1_MAX_BYTES;
    for _ in 1..level {
        budget = budget.saturating_mul(LEVEL_SIZE_MULTIPLIER);
    }
    budget
}

/// How overfull `level` is; 1.0 or more means it wants compacting.
pub fn level_score(version: &Version, level: usize, l0_trigger: usize) -> f64 {
    if level == 0 {
        version.num_files(0) as f64 / l0_trigger.max(1) as f64
    } else {
        version.level_bytes(level) as f64 / max_bytes_for_level(level) as f64
    }
}

/// Picks the most overfull level and the files to merge, if any level qualifies.
pub fn pick(version: &Version, l0_trigger: usize) -> Option<CompactionPlan> {
    // The bottom level has nowhere to go, so it is never a source.
    let mut best: Option<(usize, f64)> = None;
    for level in 0..NUM_LEVELS - 1 {
        let score = level_score(version, level, l0_trigger);
        if score >= 1.0 && best.map_or(true, |(_, s)| score > s) {
            best = Some((level, score));
        }
    }
    let (level, _) = best?;

    let inputs: Vec<Arc<FileMeta>> = if level == 0 {
        // Level 0 files overlap each other, so they all go together.
        version.levels[0].clone()
    } else {
        // Deeper levels: take the biggest file to free the most space.
        let biggest = version.levels[level].iter().max_by_key(|f| f.size)?;
        vec![Arc::clone(biggest)]
    };
    if inputs.is_empty() {
        return None;
    }

    // The union of the input ranges decides which next-level files overlap.
    let lo = inputs.iter().map(|f| f.smallest_user()).min()?;
    let hi = inputs.iter().map(|f| f.largest_user()).max()?;
    let next_inputs = version.overlapping(level + 1, lo, hi);
    Some(CompactionPlan { level, inputs, next_inputs })
}

/// Executes `plan` and returns the edit that installs its result.
///
/// `alloc` hands out file numbers for the output tables. On failure every
/// output file written so far is removed, leaving the tree untouched.
pub fn run(
    plan: &CompactionPlan,
    ctx: &CompactionContext<'_>,
    alloc: &mut dyn FnMut() -> u64,
) -> Result<(VersionEdit, CompactionStats)> {
    let out_level = plan.level + 1;
    let mut edit = VersionEdit::default();
    let mut stats = CompactionStats::default();
    for f in &plan.inputs {
        edit.delete_file(plan.level, f.number);
    }
    for f in &plan.next_inputs {
        edit.delete_file(out_level, f.number);
    }

    // Trivial move: one file with nothing to merge against just changes level.
    if plan.level > 0 && plan.inputs.len() == 1 && plan.next_inputs.is_empty() {
        edit.add_file(out_level, (*plan.inputs[0]).clone());
        return Ok((edit, stats));
    }

    stats.bytes_read = plan.inputs.iter().chain(plan.next_inputs.iter()).map(|f| f.size).sum();
    let mut outputs: Vec<FileMeta> = Vec::new();
    let mut current: Option<TableBuilder> = None;
    match write_outputs(plan, ctx, alloc, &mut stats, &mut outputs, &mut current) {
        Ok(()) => {
            stats.bytes_written = outputs.iter().map(|m| m.size).sum();
            stats.outputs = outputs.len();
            for meta in outputs {
                edit.add_file(out_level, meta);
            }
            Ok((edit, stats))
        }
        Err(e) => {
            // Roll back: drop the half-written file and every finished output.
            if let Some(builder) = current.take() {
                builder.abandon();
            }
            for meta in &outputs {
                let _ = fs::remove_file(ctx.dir.join(sstable_writer::file_name(meta.number)));
            }
            Err(e)
        }
    }
}

/// The merge loop behind [`run`]: streams the inputs through the drop rules
/// and cuts output files at `TARGET_FILE_BYTES`.
fn write_outputs(
    plan: &CompactionPlan,
    ctx: &CompactionContext<'_>,
    alloc: &mut dyn FnMut() -> u64,
    stats: &mut CompactionStats,
    outputs: &mut Vec<FileMeta>,
    current: &mut Option<TableBuilder>,
) -> Result<()> {
    let out_level = plan.level + 1;

    // Source order matters for ties: newest level-0 files first, then the rest.
    let mut ordered: Vec<Arc<FileMeta>> = plan.inputs.clone();
    if plan.level == 0 {
        ordered.sort_by(|a, b| b.number.cmp(&a.number));
    }
    ordered.extend(plan.next_inputs.iter().cloned());

    let mut sources: Vec<EntryIter> = Vec::with_capacity(ordered.len());
    for f in &ordered {
        sources.push(Box::new(ctx.cache.get(f.number)?.iter()));
    }

    let mut last_user_key: Option<Vec<u8>> = None;
    // Sequence number of the previous (newer) entry of the same user key.
    let mut newer_seq: SeqNo = 0;

    for item in MergingIterator::new(sources) {
        let entry = item?;
        let same_key = last_user_key.as_deref() == Some(entry.key.user_key.as_slice());

        let drop_it = if same_key {
            // Shadowed: a newer version that every reader can see exists.
            newer_seq <= ctx.smallest_snapshot
        } else {
            // A tombstone can go once nothing deeper could be hidden by it.
            entry.key.kind == ValueKind::Delete
                && entry.key.seq <= ctx.smallest_snapshot
                && !ctx.version.has_overlap_below(out_level, &entry.key.user_key)
        };
        newer_seq = entry.key.seq;
        if !same_key {
            last_user_key = Some(entry.key.user_key.clone());
        }
        if drop_it {
            stats.entries_dropped += 1;
            continue;
        }

        // Cut a new file only between user keys, so a key never straddles two
        // files of the same level.
        let full = current.as_ref().map_or(false, |b| b.estimated_size() >= TARGET_FILE_BYTES);
        if full && !same_key {
            if let Some(builder) = current.take() {
                outputs.push(builder.finish()?);
            }
        }
        if current.is_none() {
            let number = alloc();
            let path = ctx.dir.join(sstable_writer::file_name(number));
            *current = Some(TableBuilder::create(&path, number, ctx.options)?);
        }
        if let Some(builder) = current.as_mut() {
            builder.add(&entry.key, &entry.value)?;
        }
    }

    if let Some(builder) = current.take() {
        outputs.push(builder.finish()?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::InternalKey;

    fn meta(number: u64, size: u64, lo: &str, hi: &str) -> FileMeta {
        FileMeta {
            number,
            size,
            entries: 1,
            smallest: InternalKey::new(lo.as_bytes(), 1, ValueKind::Put).encode(),
            largest: InternalKey::new(hi.as_bytes(), 1, ValueKind::Put).encode(),
        }
    }

    fn version_with(files: Vec<(usize, FileMeta)>) -> Version {
        let mut edit = VersionEdit::default();
        for (level, m) in files {
            edit.add_file(level, m);
        }
        Version::empty().apply(&edit).unwrap()
    }

    #[test]
    fn level_budgets_grow_tenfold() {
        assert_eq!(max_bytes_for_level(1), 10 * 1024 * 1024);
        assert_eq!(max_bytes_for_level(2), 100 * 1024 * 1024);
        assert_eq!(max_bytes_for_level(3), 1000 * 1024 * 1024);
    }

    #[test]
    fn quiet_trees_need_no_compaction() {
        let v = version_with(vec![(0, meta(1, 10, "a", "b")), (1, meta(2, 10, "a", "z"))]);
        assert!(pick(&v, 4).is_none());
    }

    #[test]
    fn four_level_zero_files_trigger_a_merge_with_level_one() {
        let v = version_with(vec![
            (0, meta(1, 100, "a", "f")),
            (0, meta(2, 100, "c", "k")),
            (0, meta(3, 100, "x", "z")),
            (0, meta(4, 100, "b", "d")),
            (1, meta(5, 100, "a", "e")),
            (1, meta(6, 100, "m", "p")),
        ]);
        let plan = pick(&v, 4).expect("level 0 is full");
        assert_eq!(plan.level, 0);
        assert_eq!(plan.inputs.len(), 4);
        // Range a..z covers both level-1 files.
        let next: Vec<u64> = plan.next_inputs.iter().map(|f| f.number).collect();
        assert_eq!(next, vec![5, 6]);
    }

    #[test]
    fn overfull_deeper_level_picks_its_biggest_file() {
        let big = 8 * 1024 * 1024;
        let v = version_with(vec![
            (1, meta(1, big, "a", "c")),
            (1, meta(2, big + 4096, "d", "f")),
            (2, meta(3, 100, "e", "g")),
        ]);
        let plan = pick(&v, 4).expect("level 1 is over budget");
        assert_eq!(plan.level, 1);
        assert_eq!(plan.inputs[0].number, 2);
        assert_eq!(plan.next_inputs[0].number, 3);
    }
}
