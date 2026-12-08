//! One closed offset partition shared by declared acquisition branches.
//! Each branch has a separate monotone inverse law. This outer relaxation
//! does not identify a common resistance, exact offset, or internal state.
use crate::{
    iv_effective_geometry::EffectiveGeometry,
    iv_interval_partition::{partition_interval, CellTest, PartitionStatus},
    iv_inverse_offset_forward::{search_and_forward_inverse_offset, CurrentBound},
    iv_inverse_offset_search::{search_inverse_offset, InverseOffsetConfig, InverseOffsetEvidence},
    iv_inverse_series_audit::{closed, valid_geometry, InverseSeriesTrace},
    iv_sampled_first_attainment::{first_attainment_static, FirstAttainment},
};
use std::collections::HashSet;

pub struct OffsetTrajectoryBranch<'a> {
    pub id: &'a str,
    pub traces: &'a [InverseSeriesTrace],
    pub densities: &'a [f64],
    /// Voltage windows in registered acquisition order, not sorted by bias.
    pub query_v: &'a [[f64; 2]],
    pub threshold_a: f64,
}

#[derive(Clone, Debug)]
pub struct OffsetTrajectoryCell {
    pub delta_um: [f64; 2],
    pub status: PartitionStatus,
    pub depth: u8,
    /// First branch that certifies exclusion, if any. The remaining branches
    /// need not have a contradiction of their own.
    pub exclusion: Option<(usize, InverseOffsetEvidence)>,
}

#[derive(Clone, Debug)]
pub struct OffsetTrajectoryLeafBranch {
    pub current_a: Vec<CurrentBound>,
    pub event: FirstAttainment,
}

#[derive(Clone, Debug)]
pub struct OffsetTrajectoryLeaf {
    pub cell: usize,
    pub branches: Vec<OffsetTrajectoryLeafBranch>,
}

#[derive(Clone, Debug)]
pub struct OffsetTrajectory {
    pub cells: Vec<OffsetTrajectoryCell>,
    pub leaves: Vec<OffsetTrajectoryLeaf>,
}

const MAX_WORK: usize = 64_000_000;

/// Label-free prediction. Exclusion requires a whole-cell witness in at least
/// one observed training branch. Surviving leaves are reused for every branch
/// and knot. Null wings preserve lack of evidence. Event candidates are an
/// outer set even inside one leaf: its knot constraints need not be jointly
/// attained, and resistances may differ within the common prior.
pub fn search_inverse_offset_trajectory(
    branches: &[OffsetTrajectoryBranch<'_>],
    held: EffectiveGeometry,
    cfg: InverseOffsetConfig,
) -> Result<OffsetTrajectory, String> {
    if !(1..=16).contains(&branches.len()) || !valid_geometry(held)
        || !(1..=2048).contains(&cfg.max_leaves)
    {
        return Err("Invalid trajectory branch count, held geometry, or leaf budget".into());
    }
    let mut seen = HashSet::new();
    let mut work = 0usize;
    for b in branches {
        if b.id.trim().is_empty() || b.id.len() > 128 || !seen.insert(b.id)
            || !(1..=128).contains(&b.query_v.len())
            || b.query_v.iter().any(|&v| !closed(v))
            || !b.threshold_a.is_finite()
        {
            return Err("Invalid trajectory branch ID, voltage roster, or threshold".into());
        }
        let rows = b.traces.iter().fold(0usize, |n, t| n.saturating_add(t.samples.len()));
        let d = b.densities.len().saturating_add(1);
        // Whole-cell classification at most twice per leaf; terminal forward
        // evaluation may repeat an audit and build the inverse projection.
        work = work.saturating_add(
            rows.saturating_mul(d).saturating_mul(4)
                .saturating_add(d.saturating_mul(b.query_v.len())).saturating_add(b.query_v.len().saturating_pow(2)),
        );
    }
    if work.saturating_mul(cfg.max_leaves) > MAX_WORK {
        return Err("Trajectory exceeds the finite aggregate work budget".into());
    }
    let one = |delta_um| InverseOffsetConfig { delta_um, max_depth: 0, max_leaves: 1, ..cfg };
    // Validate every input branch even if an early branch excludes the root.
    // Reuse its exact root classification rather than dropping validation.
    let root: Vec<_> = branches.iter().map(|b| {
        search_inverse_offset(b.traces, b.densities, one(cfg.delta_um))
    }).collect::<Result<_, _>>()?;
    let root_exclusion = root.into_iter().enumerate().find_map(|(k, s)| {
        s.entirely_excluded.then(|| (k, s.cells.into_iter().next().unwrap().evidence))
    });
    let mut parent = Some(root_exclusion);
    let partition = partition_interval(cfg.delta_um, cfg.max_depth, cfg.max_leaves, |delta| {
        if let Some(result) = parent.take() {
            return Ok(if result.is_some() { CellTest::Excluded(result) } else { CellTest::Refine(None) });
        }
        for (k, b) in branches.iter().enumerate() {
            let s = search_inverse_offset(b.traces, b.densities, one(delta))?;
            if s.entirely_excluded {
                let evidence = s.cells.into_iter().next().unwrap().evidence;
                return Ok(CellTest::Excluded(Some((k, evidence))));
            }
        }
        Ok(CellTest::Refine(None))
    })?;
    let cells: Vec<_> = partition.into_iter().map(|p| OffsetTrajectoryCell {
        delta_um: p.bounds, status: p.status, depth: p.depth, exclusion: p.evidence,
    }).collect();
    let mut leaves = Vec::new();
    for (cell, p) in cells.iter().enumerate() {
        if p.status == PartitionStatus::Excluded {
            continue;
        }
        let mut out = Vec::with_capacity(branches.len());
        for b in branches {
            let (_, pred) = search_and_forward_inverse_offset(
                b.traces, b.densities, one(p.delta_um), held, b.query_v,
            )?;
            let current_a = pred.into_iter().map(|q| {
                if q.alternatives.len() == 1 && q.alternatives[0].cell == 0 {
                    Ok(q.alternatives[0].current_a)
                } else {
                    Err("Terminal trajectory classification and projection disagree")
                }
            }).collect::<Result<Vec<_>, _>>()?;
            let event = first_attainment_static(b.query_v, &current_a, b.threshold_a)?
                .ok_or("Forward current bounds contradict their registered static voltage order")?;
            out.push(OffsetTrajectoryLeafBranch { current_a, event });
        }
        leaves.push(OffsetTrajectoryLeaf { cell, branches: out });
    }
    Ok(OffsetTrajectory { cells, leaves })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_monotone_inverse::MonotoneSample;

    fn square(width: f64) -> EffectiveGeometry {
        EffectiveGeometry { area_um2: [width * width; 2], perimeter_um: [4. * width; 2] }
    }

    #[test]
    fn one_bad_branch_excludes_the_same_global_cell_but_not_input_validation() {
        let natural = |id: &str, w: f64| {
            let area = w * w;
            InverseSeriesTrace {
                id: id.into(), geometry: square(w),
                samples: (0..=8).map(|k| {
                    let j = f64::from(k) * 0.25;
                    MonotoneSample { voltage_v: [(1. + area) * j; 2], current_a: [area * j; 2] }
                }).collect(),
            }
        };
        let good = [natural("a", 2.), natural("b", 3.)];
        // Identical effective geometry cannot have a forced voltage
        // difference at the same jointly attained density for this branch.
        let mut bad = [natural("c", 2.), natural("d", 2.)];
        for knot in &mut bad[1].samples {
            for v in &mut knot.voltage_v { *v += 8.; }
        }
        let b = |id, traces| OffsetTrajectoryBranch {
            id, traces, densities: &[1.], query_v: &[[1., 1.]], threshold_a: 0.,
        };
        let cfg = InverseOffsetConfig { delta_um: [0., 0.], rs_ohm: [1., 1.], max_depth: 4, max_leaves: 16 };
        let good_run = search_inverse_offset_trajectory(&[b("valid", &good)], square(4.), cfg).unwrap();
        assert_eq!(good_run.leaves.len(), 1);
        let mixed = search_inverse_offset_trajectory(&[b("valid", &good), b("bad", &bad)], square(4.), cfg).unwrap();
        assert!(mixed.leaves.is_empty());
        assert_eq!(mixed.cells[0].status, PartitionStatus::Excluded);
        let cause = mixed.cells[0].exclusion.as_ref().unwrap();
        assert_eq!(cause.0, 1);
        assert!(!cause.1.witness.is_empty());
        // Exclusion of the first branch cannot mask the malformed second.
        assert!(search_inverse_offset_trajectory(&[b("bad", &bad), b("malformed", &good[..1])], square(4.), cfg).is_err());
        assert!(search_inverse_offset_trajectory(&[b("duplicate", &good), b("duplicate", &good)], square(4.), cfg).is_err());
    }
}
