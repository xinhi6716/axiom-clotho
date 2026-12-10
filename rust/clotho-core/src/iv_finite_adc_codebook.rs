//! Finite report codes can change the ranking of reference measurements.
//!
//! For code y and additive hard error [lo,hi], the analog preimage is
//! [y-hi,y-lo]. This module represents the *whole*, externally qualified
//! reporting relation, not merely advertised resolution or nominal code
//! centers. Every matching code is allowed at an overlap or tie. It does
//! not implement first-match, round-to-even, open boundaries, overload
//! flags, missing delivery, stochastic codes, or undocumented saturation.
//!
//! Check each union of closed preimages against the full reachable analog
//! range before using a finite code alphabet. On the convex pinned prior
//! each linear projection is an interval. Marginal coverage therefore
//! guarantees at least one joint code tuple for every path *if* all row
//! relations can be used jointly as declared. It does not guarantee that
//! an arbitrary tuple of individually possible codes has a common path.
//! Each tuple is instead solved on its original common increment vector.
//! Infeasible tuples stay marked, not joined into a hull. The reported
//! worst diameter is taken over all and only attainable tuples.

use crate::iv_finite_reference_fusion::{fuse_finite_references, Exact, FiniteReferenceRow};
use crate::iv_finite_reference_section::{condition_finite_references, ObservedReference};
use crate::iv_forest_rational::Rat;
use crate::iv_square_joint_exact_triplet::cf;

const MAX_BOOKS: usize = 4;
const MAX_CODES: usize = 32;
const MAX_TUPLES: usize = 128;

#[derive(Clone, Debug)]
pub struct AdcCodebook {
    /// Analog operator on the original path, and its additive code error.
    pub row: FiniteReferenceRow,
    /// All possible finite scalar reports; ordering is not a tie rule.
    pub codes: Vec<f64>,
}

#[derive(Debug)]
pub struct AdcCoverage {
    pub analog_range_cf: [Exact; 2],
    /// Present when no registered code covers this attainable analog value.
    pub gap_witness_cf: Option<Exact>,
}

#[derive(Debug)]
pub struct AdcSection {
    /// Physical row order. Code tuples are enumerated in numeric order.
    pub codes: Vec<f64>,
    /// None means this full tuple has no common original path.
    pub target_range_cf: Option<[Exact; 2]>,
    pub width_cf: Option<Exact>,
    /// Two original paths attaining the endpoints, not two independent row fits.
    pub increments_cf: Option<[Vec<Exact>; 2]>,
    pub errors_cf: Option<[Vec<Exact>; 2]>,
}

#[derive(Debug)]
pub struct AdcPlan {
    pub status: &'static str,
    pub coverage: Vec<AdcCoverage>,
    /// Same finite rows, capacities, additive error windows and pinned total;
    /// the only relaxation is permitting arbitrary real-valued reports.
    pub continuous_worst_width_cf: Option<Exact>,
    pub worst_width_cf: Option<Exact>,
    pub worst_codes: Vec<Vec<f64>>,
    pub sections: Vec<AdcSection>,
}

impl AdcPlan {
    /// Look up one complete registered report tuple; an impossible tuple
    /// has an explicit entry with no endpoints. Never substitute a nearest
    /// code or create values for a missing measurement.
    pub fn section_for_codes(&self, codes: &[f64]) -> Result<&AdcSection, String> {
        if self.status != "issued" {
            return Err("No qualified ADC design for an observed code tuple".into());
        }
        if codes.iter().any(|v| !v.is_finite()) {
            return Err("Nonfinite observed report code".into());
        }
        self.sections
            .iter()
            .find(|s| s.codes.as_slice() == codes)
            .ok_or_else(|| "Expected one registered numeric code for every row in order".into())
    }
}

fn hold(status: &'static str, coverage: Vec<AdcCoverage>) -> AdcPlan {
    AdcPlan {
        status,
        coverage,
        continuous_worst_width_cf: None,
        worst_width_cf: None,
        worst_codes: Vec::new(),
        sections: Vec::new(),
    }
}

fn z() -> Rat {
    Rat::from_i64(0)
}
fn r(x: f64) -> Rat {
    Rat::from_f64(x)
}

// Decode only canonical continued fractions produced by the exact section
// solver. No least-significant bits are dropped on the way to ranking.
pub(crate) fn from_section_cf(v: &Exact) -> Result<Rat, String> {
    let one = Rat::from_i64(1);
    let mut suffix: Option<Rat> = None;
    for term in v.1.iter().rev() {
        let mut q = z();
        if term.is_empty() {
            return Err("Empty internal CF quotient".into());
        }
        for b in term.bytes() {
            q = q.add(&q);
            match b {
                b'0' => {}
                b'1' => q = q.add(&one),
                _ => return Err("Invalid internal CF quotient".into()),
            }
        }
        if let Some(t) = suffix {
            if t <= z() {
                return Err("Invalid internal CF denominator".into());
            }
            q = q.add(&one.div(&t));
        }
        suffix = Some(q);
    }
    let val = suffix.ok_or("Missing internal section CF")?;
    Ok(if v.0 { z().sub(&val) } else { val })
}

// With x=d+c, 0<=x_i<=2c_i and sum x_i=sum c_i+delta. Filling x by
// ascending or descending coefficient attains exact linear extrema; this is
// a continuous fractional knapsack, not sampling or an interval-box bound.
pub(crate) fn analog_extrema(c: &[Rat], fill: &Rat, row: &FiniteReferenceRow) -> [Rat; 2] {
    let a: Vec<_> = row.coefficients.iter().map(|&x| r(x)).collect();
    let start = a
        .iter()
        .zip(c)
        .fold(r(row.raw_offset), |s, (a, c)| s.sub(&a.mul(c)));
    let mut indices: Vec<_> = (0..c.len()).collect();
    indices.sort_by(|&i, &j| a[i].cmp(&a[j]));
    std::array::from_fn(|side| {
        let mut remaining = fill.clone();
        let mut result = start.clone();
        for k in 0..indices.len() {
            let i = indices[if side == 0 { k } else { indices.len() - 1 - k }];
            let take = remaining.clone().min(c[i].add(&c[i]));
            result = result.add(&a[i].mul(&take));
            remaining = remaining.sub(&take);
            if remaining == z() {
                break;
            }
        }
        result
    })
}

// Matching rows all share their own fixed error window, so left endpoints
// of their code preimages are sorted in the same order as the numeric code.
pub(crate) fn missing(raw: &[Rat; 2], error: [f64; 2], sorted_codes: &[f64]) -> Option<Rat> {
    let mut right = raw[0].clone();
    let mut started = false;
    let lo = r(error[0]);
    let hi = r(error[1]);
    for &v in sorted_codes {
        let left = r(v).sub(&hi);
        let end = r(v).sub(&lo);
        if end < right {
            continue;
        }
        if left > right {
            if !started {
                return Some(right);
            }
            let limit = left.min(raw[1].clone());
            return Some(right.add(&limit).div(&Rat::from_i64(2)));
        }
        right = end;
        started = true;
        if right >= raw[1] {
            return None;
        }
    }
    Some(if started {
        right.add(&raw[1]).div(&Rat::from_i64(2))
    } else {
        right
    })
}

/// Sharp code-aware design over a nonempty, finite roster, with a worst
/// analog-report comparison drawn from exactly the same path and hard errors.
/// The qualification must cover independently admissible simultaneous hard
/// errors, complete numeric alphabets, the full closed relation, no omitted
/// hardware modes or drops, and eligibility of the prior before planning.
/// More than 4 books, 32 codes/book, 128 tuples, or 16 increments returns
/// HOLD; no partial optimum is emitted on a work limit or coverage gap.
pub fn design_adc_codebooks(
    caps: &[f64],
    end_change: f64,
    target: &[f64],
    target_offset: f64,
    books: &[AdcCodebook],
    qualified_exhaustive_closed_relation: bool,
) -> Result<AdcPlan, String> {
    let n = caps.len();
    if books.is_empty()
        || n == 0
        || n != target.len()
        || !end_change.is_finite()
        || !target_offset.is_finite()
        || caps.iter().any(|v| !v.is_finite() || *v < 0.)
        || target.iter().any(|v| !v.is_finite())
    {
        return Err("Invalid finite ADC prior, domain, or empty operator roster".into());
    }
    let mut sorted = Vec::with_capacity(books.len());
    let mut tuple_count = 1usize;
    for b in books {
        if b.row.coefficients.len() != n
            || b.row.coefficients.iter().any(|v| !v.is_finite())
            || !b.row.raw_offset.is_finite()
            || !b.row.error.iter().all(|v| v.is_finite())
            || b.row.error[0] > b.row.error[1]
            || b.codes.iter().any(|v| !v.is_finite())
        {
            return Err(
                "Malformed ADC coefficients, offsets, errors or alphanumeric code values".into(),
            );
        }
        let mut codes = b.codes.clone();
        codes.sort_by(|a, b| a.total_cmp(b));
        if codes.windows(2).any(|v| v[0] == v[1]) {
            return Err("ADC numeric code repeated within one row".into());
        }
        tuple_count = tuple_count.saturating_mul(codes.len());
        sorted.push(codes);
    }
    if !qualified_exhaustive_closed_relation {
        return Ok(hold("HOLD_UNQUALIFIED_CODE_RELATION", Vec::new()));
    }
    if n > 16
        || books.len() > MAX_BOOKS
        || tuple_count > MAX_TUPLES
        || sorted.iter().any(|v| v.len() > MAX_CODES)
    {
        return Ok(hold("HOLD_EXACT_WORK_LIMIT", Vec::new()));
    }
    let capacities: Vec<_> = caps.iter().map(|&x| r(x)).collect();
    let cap = capacities.iter().fold(z(), |a, b| a.add(b));
    let delta = r(end_change);
    if delta > cap || delta < z().sub(&cap) {
        return Ok(hold("INFEASIBLE_ENDPOINTS", Vec::new()));
    }
    let fill = cap.add(&delta);
    let coverage: Vec<_> = books
        .iter()
        .zip(&sorted)
        .map(|(b, codes)| {
            let hull = analog_extrema(&capacities, &fill, &b.row);
            let gap = missing(&hull, b.row.error, codes).map(|g| cf(&g));
            AdcCoverage {
                analog_range_cf: [cf(&hull[0]), cf(&hull[1])],
                gap_witness_cf: gap,
            }
        })
        .collect();
    if coverage.iter().any(|v| v.gap_witness_cf.is_some()) {
        return Ok(hold("HOLD_INCOMPLETE_CODEBOOK", coverage));
    }
    let rows: Vec<_> = books.iter().map(|b| b.row.clone()).collect();
    let analog = fuse_finite_references(caps, end_change, target, target_offset, &rows, true)?;
    let Some(analog_width)=analog.worst_width() else {return Ok(hold("HOLD_EXACT_WORK_LIMIT",coverage));};
    let mut sections = Vec::with_capacity(tuple_count);
    let mut maximum: Option<Rat> = None;
    let mut worst_codes = Vec::new();
    for ordinal in 0..tuple_count {
        let mut tuple = vec![0.; books.len()];
        let mut k = ordinal;
        for (i, codes) in sorted.iter().enumerate().rev() {
            tuple[i] = codes[k % codes.len()];
            k /= codes.len();
        }
        let obs: Vec<_> = rows
            .iter()
            .zip(&tuple)
            .map(|(row, &report)| ObservedReference {
                row: row.clone(),
                report,
            })
            .collect();
        let resp =
            condition_finite_references(caps, end_change, target, target_offset, &obs, true)?;
        match (resp.status, resp.incumbent) {
            ("EXACT_SECTION", Some(w)) => {
                let width = from_section_cf(&w.target_values[1])?
                    .sub(&from_section_cf(&w.target_values[0])?);
                if width < z() || width > analog_width.0 {
                    return Err("ADC width failed same-prior continuous relaxation check".into());
                }
                if maximum.as_ref().map_or(true, |m| width > *m) {
                    maximum = Some(width.clone());
                    worst_codes.clear();
                    worst_codes.push(tuple.clone());
                } else if maximum.as_ref() == Some(&width) {
                    worst_codes.push(tuple.clone());
                }
                sections.push(AdcSection {
                    codes: tuple,
                    target_range_cf: Some(w.target_values),
                    width_cf: Some(cf(&width)),
                    increments_cf: Some(w.increments),
                    errors_cf: Some(w.errors),
                });
            }
            ("INFEASIBLE_COMMON_REPORTS", None) => sections.push(AdcSection {
                codes: tuple,
                target_range_cf: None,
                width_cf: None,
                increments_cf: None,
                errors_cf: None,
            }),
            ("HOLD_EXACT_WORK_LIMIT", None) => return Ok(hold("HOLD_EXACT_WORK_LIMIT", coverage)),
            _ => return Err("Unexpected exact ADC section outcome".into()),
        }
    }
    let widest = maximum.ok_or("Covered nonempty path must admit a complete code tuple")?;
    Ok(AdcPlan {
        status: "issued",
        coverage,
        continuous_worst_width_cf: Some(analog_width.cf()),
        worst_width_cf: Some(cf(&widest)),
        worst_codes,
        sections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn book(codes: &[f64], error: [f64; 2]) -> AdcCodebook {
        AdcCodebook {
            row: FiniteReferenceRow {
                coefficients: vec![1., 0.],
                raw_offset: 0.5,
                error,
            },
            codes: codes.to_vec(),
        }
    }
    fn plan(books: &[AdcCodebook]) -> AdcPlan {
        design_adc_codebooks(&[0.5, 0.5], 0., &[1., 0.], 0.5, books, true).unwrap()
    }
    fn verify(p: &AdcPlan, books: &[AdcCodebook]) {
        for sec in &p.sections {
            let Some(paths)=&sec.increments_cf else {
                assert!(sec.target_range_cf.is_none() && sec.width_cf.is_none() && sec.errors_cf.is_none());continue;
            };
            let range = sec.target_range_cf.as_ref().unwrap();
            let errors = sec.errors_cf.as_ref().unwrap();
            for k in 0..2 {
                let d: Vec<_> = paths[k]
                    .iter()
                    .map(|x| from_section_cf(x).unwrap())
                    .collect();
                assert_eq!(d[0].add(&d[1]), z());
                assert!(d.iter().all(|v| v >= &r(-0.5) && v <= &r(0.5)));
                assert_eq!(from_section_cf(&range[k]).unwrap(), d[0].add(&r(0.5)));
                for (j, b) in books.iter().enumerate() {
                    let raw = d
                        .iter()
                        .zip(&b.row.coefficients)
                        .fold(r(b.row.raw_offset), |v, (d, a)| v.add(&d.mul(&r(*a))));
                    let e = from_section_cf(&errors[k][j]).unwrap();
                    assert!(e >= r(b.row.error[0]) && e <= r(b.row.error[1]));
                    assert_eq!(raw.add(&e), r(sec.codes[j]));
                }
            }
        }
    }
    #[test]
    fn full_coverage_codebooks_reverse_analog_ranking_and_joint_tuples_need_one_path() {
        let a = book(&[1., 0.], [-0.5, 0.5]);
        let b = book(&[0.5, 1.25, -0.25], [-0.375, 0.375]);
        let pa = plan(std::slice::from_ref(&a));
        let pb = plan(std::slice::from_ref(&b));
        assert_eq!(pa.worst_width_cf, Some(cf(&r(0.5))));
        assert_eq!(pa.continuous_worst_width_cf, Some(cf(&r(1.))));
        assert_eq!(pb.worst_width_cf, Some(cf(&r(0.75))));
        assert_eq!(pb.continuous_worst_width_cf, Some(cf(&r(0.75))));
        assert_eq!(pa.worst_codes, vec![vec![0.], vec![1.]]);
        let books = vec![a, b];
        let joint = plan(&books);
        assert_eq!(joint.status, "issued");
        assert_eq!(joint.sections.len(), 6);
        assert_eq!(
            joint
                .sections
                .iter()
                .filter(|s| s.target_range_cf.is_some())
                .count(),
            4
        );
        assert_eq!(joint.worst_width_cf, Some(cf(&r(0.375))));
        assert_eq!(joint.continuous_worst_width_cf, Some(cf(&r(0.75))));
        assert_eq!(joint.worst_codes, vec![vec![0., 0.5], vec![1., 0.5]]);
        assert_eq!(
            joint.section_for_codes(&[0., 0.5]).unwrap().target_range_cf,
            Some([cf(&r(0.125)), cf(&r(0.5))])
        );
        assert!(joint
            .section_for_codes(&[0., 1.25])
            .unwrap()
            .width_cf
            .is_none());
        assert!(joint.section_for_codes(&[1.]).is_err());
        assert!(joint.section_for_codes(&[0.01, 0.5]).is_err());
        assert!(joint
            .coverage
            .iter()
            .all(|c| c.analog_range_cf == [cf(&z()), cf(&r(1.))] && c.gap_witness_cf.is_none()));
        verify(&joint, &books);
    }
    #[test]
    fn strictly_between_adjacent_binary64_codes_is_an_attainable_uncovered_analog_input() {
        let next = f64::from_bits(1.0f64.to_bits() + 1);
        let ulp = next - 1.;
        let mut b = book(&[1., next], [0., 0.]);
        b.row.raw_offset = 1.;
        let p = design_adc_codebooks(&[ulp, ulp], ulp, &[1., 0.], 1., &[b], true).unwrap();
        assert_eq!(p.status, "HOLD_INCOMPLETE_CODEBOOK");
        assert_eq!(p.coverage[0].analog_range_cf, [cf(&r(1.)), cf(&r(next))]);
        let uncovered = from_section_cf(p.coverage[0].gap_witness_cf.as_ref().unwrap()).unwrap();
        assert!(uncovered > r(1.) && uncovered < r(next));
        assert_eq!(uncovered.bracket(), [Some(1.), Some(next)]);
        assert!(p.sections.is_empty() && p.worst_codes.is_empty() && p.worst_width_cf.is_none());
    }
    #[test]
    fn ties_and_asymmetric_code_errors_keep_all_attainable_endpoints() {
        let mut positive = book(&[0., 0.5], [-0.5, 0.]);
        let negative = book(&[0.5, 1.], [0., 0.5]);
        let joint = plan(&[positive.clone(), negative]);
        // The first row may be 0, the second 1, on the common raw tie alone.
        assert_eq!(
            joint.section_for_codes(&[0., 1.]).unwrap().target_range_cf,
            Some([cf(&r(0.5)), cf(&r(0.5))])
        );
        positive.row.coefficients = vec![0., 0.];
        let fixed = plan(&[positive]);
        assert_eq!(fixed.sections.len(), 2);
        assert!(fixed
            .sections
            .iter()
            .all(|s| s.width_cf == Some(cf(&r(1.)))));
        assert!(fixed.coverage[0].gap_witness_cf.is_none());
        let p = plan(&[book(&[], [-1., 1.])]);
        assert_eq!(p.status, "HOLD_INCOMPLETE_CODEBOOK");
        assert_eq!(p.coverage[0].gap_witness_cf, Some(cf(&z())));
        let g = plan(&[book(&[-1.], [-0.5, 0.5])]);
        assert_eq!(g.coverage[0].gap_witness_cf, Some(cf(&z())));
    }
    #[test]
    fn actual_pinned_analog_support_equals_original_exact_path_enumeration() {
        // Integer capacities and one integer sum give integral vertices.
        // Enumerate original feasible integer paths independently of the fill.
        let c = vec![r(0.), r(1.), r(2.), r(1.)];
        for delta in -4..=4 {
            let fill = r((delta + 4) as f64);
            for a in -1..=1 {
                for b in -1..=1 {
                    for h in -2..=2 {
                        let row = FiniteReferenceRow {
                            coefficients: vec![3., a as f64, b as f64, h as f64],
                            raw_offset: -0.25,
                            error: [-1., 0.],
                        };
                        let range = analog_extrema(&c, &fill, &row);
                        let mut all = vec![];
                        for i in -1..=1 {
                            for j in -2..=2 {
                                let k = delta - i - j;
                                if (-1..=1).contains(&k) {
                                    all.push(a * i + b * j + h * k);
                                }
                            }
                        }
                        all.sort();
                        assert_eq!(
                            range,
                            [
                                r(*all.first().unwrap() as f64 - 0.25),
                                r(*all.last().unwrap() as f64 - 0.25)
                            ]
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn invalid_gate_resource_limit_and_incompatible_pin_are_distinct() {
        let calc = |caps: &[f64], delta: f64, books: &[AdcCodebook], ok: bool| {
            design_adc_codebooks(caps, delta, &[1., 0.], 0., books, ok)
        };
        let b = book(&[0., 1.], [-1., 1.]);
        assert_eq!(
            calc(&[0.5, 0.5], 2., std::slice::from_ref(&b), true)
                .unwrap()
                .status,
            "INFEASIBLE_ENDPOINTS"
        );
        assert_eq!(
            calc(&[1., 1.], 0., std::slice::from_ref(&b), false)
                .unwrap()
                .status,
            "HOLD_UNQUALIFIED_CODE_RELATION"
        );
        assert!(calc(&[1., 1.], 0., &[book(&[0., -0.], [-1., 1.])], true).is_err());
        assert!(calc(&[1., 1.], 0., &[book(&[1., 2.], [1., -1.])], false).is_err());
        assert!(calc(&[1., 1.], 0., &[], true).is_err());
        let many = book(&(0..12).map(f64::from).collect::<Vec<_>>(), [-1., 1.]);
        let oversized = plan(&[many.clone(), many]);
        assert_eq!(oversized.status, "HOLD_EXACT_WORK_LIMIT");
        assert!(oversized.sections.is_empty() && oversized.worst_width_cf.is_none());
    }
}
