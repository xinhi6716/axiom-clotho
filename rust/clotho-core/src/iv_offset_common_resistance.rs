//! Test a *shared* nonnegative series resistance across distinct static I–V
//! branches on one specified closed offset cell. Each branch may retain its
//! own intrinsic voltage–current-density law. This is an optional stronger
//! physical assumption than sharing a geometry offset alone.
//!
//! A contrary result is conditional on the specified training geometry,
//! existence of the registered inverse-density probes, and the monotone
//! measurement bounds. A nonempty intersection is necessary only: offsets
//! within one cell, errors and latent intrinsic laws may still be incompatible.

use crate::{
    iv_inverse_series_audit::{audit_inverse_series, closed, InverseSeriesRow, InverseSeriesTrace},
    iv_inverse_series_support::{intersect_series_support, SeriesBound, SeriesSupport},
    iv_rect_offset_domain::{rectangle_offset_domain, RectangleOffsetDomain},
};
use std::collections::HashSet;

/// Source data only. IDs are branch-local and no held or coupon outcome is needed.
pub struct ResistanceBranch<'a> {
    pub id: &'a str,
    pub traces: &'a [InverseSeriesTrace],
    pub densities: &'a [f64],
}

#[derive(Clone, Debug)]
pub struct BranchResistance {
    pub geometry: RectangleOffsetDomain,
    pub expected_rows: usize,
    pub usable_rows: usize,
    /// None means no applicable electrical rows, not an empty resistance set.
    pub support: Option<SeriesSupport>,
    /// Local row positions and matching row data, in the same order. For an
    /// exclusion these carry the obstructing rows, not a sample of the data.
    pub witness_indices: Vec<usize>,
    pub witness: Vec<InverseSeriesRow>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CommonResistance {
    /// No branch supplied an applicable electrical row. Nothing removes any
    /// resistance from the declared prior; this is not electrical evidence.
    NoEvidence,
    /// Closed outer intersection, retaining exact real ratios including ties.
    Outer { lower: SeriesBound, upper: SeriesBound },
    /// A single branch contradicts the shared prior even in isolation.
    ExcludedWithin { branch: usize, rows: Vec<usize> },
    /// Each branch individually intersects the prior, but the greatest
    /// lower endpoint is strictly above the least upper endpoint.
    ExcludedAcross {
        lower_branch: usize,
        upper_branch: usize,
        lower: SeriesBound,
        upper: SeriesBound,
    },
}

#[derive(Clone, Debug)]
pub struct CommonResistanceReport {
    /// Positional IDs match the input branch order.
    pub branches: Vec<BranchResistance>,
    pub common: CommonResistance,
}

fn summarize<'a>(
    reports: impl Iterator<Item = Option<&'a SeriesSupport>>, prior: [f64; 2],
) -> CommonResistance {
    // All supports here have already been intersected with this same prior
    // and their endpoints were created by the exact signed-ratio solver.
    let [mut lo, mut hi] = prior.map(|r| SeriesBound { numerator: r, denominator: 1.0 });
    let (mut lower_owner, mut upper_owner) = (None, None);
    let mut any = false;
    for (b, support) in reports.enumerate() {
        match support {
            None => (),
            Some(SeriesSupport::Contradiction { rows }) => {
                return CommonResistance::ExcludedWithin { branch: b, rows: rows.clone() };
            }
            Some(SeriesSupport::Feasible { lower, upper }) => {
                any = true;
                // SeriesBound compares real quotients, not rounded division.
                if *lower > lo {
                    lo = *lower;
                    lower_owner = Some(b);
                }
                if *upper < hi {
                    hi = *upper;
                    upper_owner = Some(b);
                }
            }
        }
    }
    if !any {
        CommonResistance::NoEvidence
    } else if lo > hi {
        // All nonempty branch ranges meet the prior. A strict gap must have
        // two distinct branch owners and neither active side is a prior edge.
        CommonResistance::ExcludedAcross {
            lower_branch: lower_owner.expect("gap must have a lower branch"),
            upper_branch: upper_owner.expect("gap must have an upper branch"),
            lower: lo,
            upper: hi,
        }
    } else {
        CommonResistance::Outer { lower: lo, upper: hi }
    }
}

/// At least one, at most 16 distinct branches. A missing inverse wing can
/// prevent a pair from informing R. Other fully bracketed pairs may still
/// constrain it. A branch with noncertified rectangular side lengths supplies
/// no *electrical* obstruction, even if its formal area is positive. All
/// branch inputs are validated before any exclusion is returned.
///
/// A singleton branch obstruction takes precedence over any two-branch gap.
/// Ties in an extremal branch or row select the earliest registered owner.
pub fn common_resistance_on_cell(
    branches: &[ResistanceBranch<'_>], delta_um: [f64; 2], rs_ohm: [f64; 2],
) -> Result<CommonResistanceReport, String> {
    if !(1..=16).contains(&branches.len()) || !closed(delta_um) || !closed(rs_ohm)
        || rs_ohm[0] < 0.0
    {
        return Err("Invalid common-resistance branch roster or parameter prior".into());
    }
    let mut seen = HashSet::new();
    let mut work = 0usize;
    for b in branches {
        if b.id.trim().is_empty() || b.id.len() > 128 || !seen.insert(b.id) {
            return Err("Invalid or duplicate common-resistance branch ID".into());
        }
        let samples = b.traces.iter().fold(0usize, |n, t| n.saturating_add(t.samples.len()));
        work = work.saturating_add(samples.saturating_mul(b.densities.len().saturating_add(1)));
    }
    if work > 24_000_000 {
        return Err("Common-resistance audit exceeds its combined work budget".into());
    }

    let mut out = Vec::with_capacity(branches.len());
    // Temporary rows are discarded once the branch witnesses have been found.
    let mut candidates = Vec::with_capacity(branches.len());
    for b in branches {
        // This also validates the late branches / knots on contradictory input.
        let audit = audit_inverse_series(b.traces, b.densities, delta_um, rs_ohm)?;
        let mut geometry = RectangleOffsetDomain::Certified;
        for t in b.traces {
            match rectangle_offset_domain(t.geometry.area_um2, t.geometry.perimeter_um, delta_um)? {
                RectangleOffsetDomain::Invalid => {
                    geometry = RectangleOffsetDomain::Invalid;
                    break;
                }
                RectangleOffsetDomain::Unresolved => geometry = RectangleOffsetDomain::Unresolved,
                RectangleOffsetDomain::Certified => (),
            }
        }
        let usable = geometry == RectangleOffsetDomain::Certified && !audit.rows.is_empty();
        out.push(BranchResistance {
            geometry,
            expected_rows: audit.expected_rows,
            usable_rows: if usable { audit.rows.len() } else { 0 },
            support: usable.then_some(audit.support),
            witness_indices: Vec::new(),
            witness: Vec::new(),
        });
        candidates.push(if usable { audit.rows } else { Vec::new() });
    }
    let common = summarize(out.iter().map(|v| v.support.as_ref()), rs_ohm);
    match &common {
        CommonResistance::ExcludedWithin { branch, rows } => {
            out[*branch].witness_indices.clone_from(rows);
            out[*branch].witness = rows.iter().map(|&i| candidates[*branch][i].clone()).collect();
        }
        CommonResistance::ExcludedAcross { lower_branch, upper_branch, lower, upper } => {
            // A branch endpoint strictly inside the prior is attained as a
            // lower/upper bound of at least one of its individual row supports.
            for (b, lower_side, end) in [(*lower_branch, true, lower), (*upper_branch, false, upper)] {
                let mut owner = None;
                for (i, row) in candidates[b].iter().enumerate() {
                    let range = intersect_series_support(std::slice::from_ref(&row.constraint), rs_ohm)?;
                    if let SeriesSupport::Feasible { lower, upper } = range {
                        if (if lower_side { &lower } else { &upper }) == end {
                            owner = Some((i, row.clone()));
                            break;
                        }
                    }
                }
                let (i, row) = owner.ok_or("Common-resistance extremal row invariant failed")?;
                out[b].witness_indices.push(i);
                out[b].witness.push(row);
            }
        }
        CommonResistance::NoEvidence | CommonResistance::Outer { .. } => (),
    }
    Ok(CommonResistanceReport { branches: out, common })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{iv_effective_geometry::EffectiveGeometry, iv_monotone_inverse::MonotoneSample};

    fn b(n: f64, d: f64) -> SeriesBound { SeriesBound { numerator: n, denominator: d } }
    fn inv(id: &str, width: f64, j: f64, r: f64) -> InverseSeriesTrace {
        let a = width * width;
        InverseSeriesTrace {
            id: id.into(),
            geometry: EffectiveGeometry { area_um2: [a; 2], perimeter_um: [4.0 * width; 2] },
            samples: [-1.0 / 32.0, 1.0 / 32.0].into_iter().map(|z| {
                let i = a*j + z;
                MonotoneSample { current_a: [i; 2], voltage_v: [i * (r + 10.0/a); 2] }
            }).collect(),
        }
    }
    fn branch<'a>(id: &'a str, t: &'a [InverseSeriesTrace], j: &'a [f64]) -> ResistanceBranch<'a> {
        ResistanceBranch { id, traces: t, densities: j }
    }

    #[test]
    fn two_signed_branches_separately_fit_but_one_common_r_does_not() {
        let pos = [inv("one", 1., 1., 1.), inv("four", 2., 1., 1.)];
        let neg = [inv("one", 1., -1., 2.), inv("four", 2., -1., 2.)];
        let s = common_resistance_on_cell(&[branch("p", &pos, &[1.]), branch("n", &neg, &[-1.])],
            [0.;2], [0.,3.]).unwrap();
        let ranges = [(b(163.,192.), b(221.,192.)), (b(117.,64.), b(139.,64.))];
        for (result, (lo, hi)) in s.branches.iter().zip(ranges) {
            assert_eq!(result.support, Some(SeriesSupport::Feasible { lower: lo, upper: hi }));
            assert_eq!((result.expected_rows,result.usable_rows), (1,1));
            assert_eq!(result.witness_indices, [0]);
            assert_eq!(result.witness.len(), 1);
        }
        assert_eq!(s.common, CommonResistance::ExcludedAcross {
            lower_branch:1, upper_branch:0, lower:b(117.,64.), upper:b(221.,192.),
        });
        let rows: Vec<_> = s.branches.iter().map(|x| x.witness[0].constraint).collect();
        assert_eq!(intersect_series_support(&rows, [0.,3.]).unwrap(),
                   SeriesSupport::Contradiction { rows: vec![0,1] });
        let control = [inv("one", 1., -1., 1.), inv("four", 2., -1., 1.)];
        assert_eq!(common_resistance_on_cell(&[branch("p",&pos,&[1.]),branch("n",&control,&[-1.])],
            [0.;2],[0.,3.]).unwrap().common,
            CommonResistance::Outer{lower:b(163.,192.),upper:b(221.,192.)});
    }

    #[test]
    fn exact_closed_touch_is_not_an_exclusion() {
        fn trace(id: &str, w: f64, voltage: [f64;2]) -> InverseSeriesTrace {
            let mut t = inv(id,w,1.,0.);
            for (s,v) in t.samples.iter_mut().zip(voltage) { s.voltage_v = [v;2]; }
            t
        }
        let a = [trace("a",1.,[0.,1.]),trace("b",2.,[1.,3.])]; // R in [0,1]
        let z = [trace("a",1.,[0.,1.]),trace("b",2.,[4.,6.])]; // R in [1,2]
        let r = common_resistance_on_cell(&[branch("a",&a,&[1.]),branch("z",&z,&[1.])],
            [0.;2],[0.,2.]).unwrap();
        assert_eq!(r.common, CommonResistance::Outer{lower:b(1.,1.),upper:b(1.,1.)});
        assert!(r.branches.iter().all(|x|x.witness.is_empty()));
    }

    #[test]
    fn missing_wings_and_nonphysical_rectangle_do_not_make_electrical_constraints() {
        let pos = [inv("a",1.,1.,1.),inv("b",2.,1.,1.)];
        let mut bad = pos.clone();
        bad[1].geometry.perimeter_um=[1.;2]; // no nominal rectangle of area four
        for (t,d,g) in [(&pos[..],100.,RectangleOffsetDomain::Certified),
                         (&bad[..],1.,RectangleOffsetDomain::Invalid)] {
            let r=common_resistance_on_cell(&[branch("x",t,&[d])],[0.;2],[0.,3.]).unwrap();
            assert_eq!(r.common,CommonResistance::NoEvidence);
            assert!(r.branches[0].support.is_none() && r.branches[0].witness.is_empty());
            assert_eq!(r.branches[0].geometry,g);
            assert_eq!((r.branches[0].usable_rows,r.branches[0].expected_rows),(0,1));
        }
        let mixed=common_resistance_on_cell(&[branch("infer",&pos,&[1.]),branch("missing",&bad,&[1.])],
            [0.;2],[0.,3.]).unwrap();
        assert_eq!(mixed.common,CommonResistance::Outer{lower:b(163.,192.),upper:b(221.,192.)});
        // One invalid subregion in a box must prevent an all-delta claim.
        let eroded=common_resistance_on_cell(&[branch("x",&pos,&[1.])],[-0.5,0.],[0.,3.]).unwrap();
        assert_eq!(eroded.branches[0].geometry,RectangleOffsetDomain::Unresolved);
        assert_eq!(eroded.common,CommonResistance::NoEvidence);
    }

    #[test]
    fn contradiction_is_not_a_shortcut_around_input_validation() {
        let mut bad = [inv("a",1.,1.,1.),inv("b",1.,1.,1.)];
        for s in &mut bad[1].samples { s.voltage_v = s.voltage_v.map(|x|x+40.); }
        let x = common_resistance_on_cell(&[branch("a",&bad,&[1.])],[0.;2],[0.,3.]).unwrap();
        assert_eq!(x.common,CommonResistance::ExcludedWithin{branch:0,rows:vec![0]});
        assert_eq!(x.branches[0].witness[0].constraint.coefficient,[0.;2]);
        assert!(common_resistance_on_cell(&[branch("a",&bad,&[1.]),branch("b",&bad,&[0.])],
            [0.;2],[0.,3.]).is_err());
        assert!(common_resistance_on_cell(&[branch("a",&bad,&[1.]),branch("a",&bad,&[1.])],
            [0.;2],[0.,3.]).is_err());
        assert!(common_resistance_on_cell(&[],[0.;2],[0.,3.]).is_err());
    }

    #[test]
    fn exact_extrema_survive_quotient_collisions_and_one_branch_supersedes_two() {
        let x=(1_u64<<52) as f64;
        let lo=b(x+2.,x+1.); let hi=b(x+1.,x);
        assert_eq!(lo.numerator/lo.denominator, hi.numerator/hi.denominator);
        let low=SeriesSupport::Feasible{lower:lo,upper:lo};
        let high=SeriesSupport::Feasible{lower:hi,upper:hi};
        let report=summarize([None,Some(&low),Some(&high),Some(&low)].into_iter(),[0.,3.]);
        assert_eq!(report,CommonResistance::ExcludedAcross {
            lower_branch:2,upper_branch:1,lower:hi,upper:lo,
        });
        let bad=SeriesSupport::Contradiction{rows:vec![2,5]};
        assert_eq!(summarize([Some(&low),Some(&high),Some(&bad)].into_iter(),[0.,3.]),
            CommonResistance::ExcludedWithin{branch:2,rows:vec![2,5]});
    }

    #[test]
    fn exhaustively_check_intersection_and_each_returned_exclusion_pair() {
        // Quarter-ohm lattice contains every bound. An explicit candidate
        // grid is independent of the extremal-interval implementation.
        let mut table=vec![None];
        for lo in 0..=5 { for hi in lo..=5 { table.push(Some((lo,hi))); } }
        let make=|r: Option<(i32,i32)>| r.map(|(a,c)|SeriesSupport::Feasible{
            lower:b(f64::from(a),4.),upper:b(f64::from(c),4.)});
        for a in &table { for c in &table { for d in &table {
            let bands=[*a,*c,*d];
            let supports=bands.map(make);
            let result=summarize(supports.iter().map(Option::as_ref),[0.,1.25]);
            if bands.iter().all(Option::is_none) {
                assert_eq!(result,CommonResistance::NoEvidence);continue;
            }
            let allowed:Vec<_>=(0..=5).filter(|q|bands.iter().flatten().all(|(l,h)| l<=q && q<=h)).collect();
            if allowed.is_empty() {
                let CommonResistance::ExcludedAcross{lower_branch,upper_branch,..}=result else{panic!()};
                assert!(bands[lower_branch].unwrap().0>bands[upper_branch].unwrap().1);
            } else {
                assert_eq!(result,CommonResistance::Outer{
                    lower:b(f64::from(allowed[0]),4.),upper:b(f64::from(*allowed.last().unwrap()),4.)});
            }
        } } }
        assert_eq!(table.len().pow(3),10_648);
    }
}
