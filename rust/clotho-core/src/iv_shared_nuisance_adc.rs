//! Exact design over finite report codes with one common *pre-digitization*
//! nuisance. The model is y_i = B_i d + s_i eta + e_i. Given (d,eta),
//! any registered y_i with e_i in its closed residual band may be selected,
//! independently across rows. That Cartesian rule is an external qualification,
//! not a consequence of correlated readings or of a nominal ADC bit depth.
//!
//! The pinned prior and eta interval form a compact convex set. Its projection
//! onto analog row i is therefore the whole interval between its extrema,
//! not merely the endpoints. Verify complete coverage there by the code
//! preimages [y_i-e_hi,y_i-e_lo]; a hole anywhere invalidates the design.
//! This proves at least one simultaneous tuple exists for each original world.
//! To determine which tuples are actually possible, intersect their rows using
//! the SAME d and eta and retain the attainable target extremes and witnesses.
//! For comparison, only the equality of the row nuisances is relaxed: codes,
//! residuals, prior, target and per-row nuisance intervals remain unchanged.

use crate::{
    iv_finite_adc_codebook::{analog_extrema, from_section_cf, missing, AdcCoverage},
    iv_finite_reference_fusion::{Exact, FiniteReferenceRow},
    iv_finite_reference_section::{condition_finite_references, ObservedReference},
    iv_forest_rational::Rat,
    iv_fusion_shared_nuisance::{fuse_shared_nuisance, SharedNuisanceRow},
    iv_shared_nuisance_section::{condition_shared_nuisance, SharedNuisanceObservation},
    iv_square_joint_exact_triplet::cf,
};

#[derive(Clone, Debug)]
pub struct SharedAdcBook {
    pub row: SharedNuisanceRow,
    /// All decoded numeric reports. This is not a priority order.
    pub codes: Vec<f64>,
}

#[derive(Debug)]
pub struct SharedAdcSection {
    pub codes: Vec<f64>,
    /// All shared witness/width fields are absent iff this tuple is impossible.
    pub target_range_cf: Option<[Exact; 2]>,
    pub width_cf: Option<Exact>,
    pub increments_cf: Option<[Vec<Exact>; 2]>,
    pub nuisance_cf: Option<[Exact; 2]>,
    pub residuals_cf: Option<[Vec<Exact>; 2]>,
    /// Independent-offset relaxation FOR THESE SAME decoded reports. May be
    /// present even if there is no shared-nuisance witness.
    pub independent_offsets_target_range_cf: Option<[Exact; 2]>,
    pub independent_offsets_width_cf: Option<Exact>,
}

#[derive(Debug)]
pub struct SharedAdcPlan {
    pub status: &'static str,
    pub coverage: Vec<AdcCoverage>,
    pub sections: Vec<SharedAdcSection>,
    /// Maximum over attainable registered tuples, including all allowed ties.
    pub worst_width_cf: Option<Exact>,
    pub worst_codes: Vec<Vec<f64>>,
    /// Same codes, but a separate independent offset is allowed per row.
    pub independent_offsets_worst_width_cf: Option<Exact>,
    /// Same shared offset, but reports need not belong to the finite alphabet.
    pub continuous_shared_width_cf: Option<Exact>,
}

fn hold(status: &'static str, coverage: Vec<AdcCoverage>) -> SharedAdcPlan {
    SharedAdcPlan {
        status,
        coverage,
        sections: Vec::new(),
        worst_width_cf: None,
        worst_codes: Vec::new(),
        independent_offsets_worst_width_cf: None,
        continuous_shared_width_cf: None,
    }
}

impl SharedAdcPlan {
    /// Look up a whole tuple; never synthesize missing reports or a nearest code.
    pub fn section_for_codes(&self, codes: &[f64]) -> Result<&SharedAdcSection, String> {
        if self.status != "issued" {
            return Err("No issued shared ADC plan".into());
        }
        if codes.iter().any(|x| !x.is_finite()) {
            return Err("Nonfinite ADC code".into());
        }
        self.sections
            .iter()
            .find(|s| s.codes.as_slice() == codes)
            .ok_or_else(|| "Expected one registered numeric code per row in original order".into())
    }
}

fn r(v: f64) -> Rat {
    Rat::from_f64(v)
}

/// Sharp projection s*[eta_lo,eta_hi]; comparisons must respect the sign of s.
fn scaled_nuisance(s: f64, eta: [f64; 2]) -> [Rat; 2] {
    let s_exact = r(s);
    if s < 0.0 {
        [s_exact.mul(&r(eta[1])), s_exact.mul(&r(eta[0]))]
    } else {
        [s_exact.mul(&r(eta[0])), s_exact.mul(&r(eta[1]))]
    }
}

/// Only use binary64 bounds when bracket equality proves exact representation.
fn exact_f64(v: &Rat) -> Option<f64> {
    match v.bracket() {
        [Some(a), Some(b)] if a == b => Some(a),
        _ => None,
    }
}

// Compact exact marginalization is fast when both aggregate error endpoints
// are representable. Otherwise use one eta_i and a balancing -eta_i for EACH
// row. Balance and support constraints make this a lossless lifting, without
// rounding products or changing the pinned original increment sum.
struct IndependentDesign {
    caps: Vec<f64>,
    target: Vec<f64>,
    // Physical observations first (reports supplied by the caller); additional
    // structural rows use report zero. Errors follow y=analog+error.
    rows: Vec<FiniteReferenceRow>,
}
impl IndependentDesign {
    fn build(caps: &[f64], target: &[f64], eta: [f64; 2], books: &[SharedAdcBook]) -> Option<Self> {
        let compact: Option<Vec<_>> = books
            .iter()
            .map(|b| {
                let shifted = scaled_nuisance(b.row.sensitivity, eta);
                Some(FiniteReferenceRow {
                    coefficients: b.row.coefficients.clone(),
                    raw_offset: 0.,
                    error: [
                        exact_f64(&shifted[0].add(&r(b.row.residual[0])))?,
                        exact_f64(&shifted[1].add(&r(b.row.residual[1])))?,
                    ],
                })
            })
            .collect();
        if let Some(rows) = compact {
            return Some(Self {
                caps: caps.to_vec(),
                target: target.to_vec(),
                rows,
            });
        }
        let n = caps.len();
        let m = books.len();
        if n + 2 * m > 16 || 3 * m > 16 {
            return None;
        }
        let dim = n + 2 * m;
        let mut c = caps.to_vec();
        c.resize(dim, eta[0].abs().max(eta[1].abs()));
        let mut t = target.to_vec();
        t.resize(dim, 0.);
        let mut rows: Vec<_> = books
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let mut a = b.row.coefficients.clone();
                a.resize(dim, 0.);
                a[n + 2 * i] = b.row.sensitivity;
                FiniteReferenceRow {
                    coefficients: a,
                    raw_offset: 0.,
                    error: b.row.residual,
                }
            })
            .collect();
        for i in 0..m {
            let mut v = vec![0.; dim];
            v[n + 2 * i] = 1.;
            v[n + 2 * i + 1] = 1.;
            rows.push(FiniteReferenceRow {
                coefficients: v,
                raw_offset: 0.,
                error: [0., 0.],
            });
            let mut v = vec![0.; dim];
            v[n + 2 * i] = -1.;
            rows.push(FiniteReferenceRow {
                coefficients: v,
                raw_offset: 0.,
                error: eta,
            });
        }
        Some(Self {
            caps: c,
            target: t,
            rows,
        })
    }
    fn range(
        &self,
        delta: f64,
        codes: &[f64],
    ) -> Result<(&'static str, Option<[Exact; 2]>), String> {
        let rows: Vec<_> = self
            .rows
            .iter()
            .enumerate()
            .map(|(i, b)| ObservedReference {
                row: b.clone(),
                report: codes.get(i).copied().unwrap_or(0.),
            })
            .collect();
        let s = condition_finite_references(&self.caps, delta, &self.target, 0., &rows, true)?;
        Ok((s.status, s.incumbent.map(|w| w.target_values)))
    }
}

/// Exhaustive *pre-observation* worst target width. Numerical input values are
/// exact binary64 rationals. No inference of clipping, overload, tie behavior,
/// dropout, calibration validity, a probability law or a physical sensor model.
/// Limits: 14 original increments, 4 books, 32 codes/book, 128 full tuples.
/// The rare expanded independent comparator also needs n+2*m <= 16. No partial
/// maximum or optimum is reported on a gap, ineligible prior, or work limit.
pub fn design_shared_adc(
    caps: &[f64],
    end_change: f64,
    target: &[f64],
    nuisance: [f64; 2],
    books: &[SharedAdcBook],
    qualified_exhaustive_closed_relation: bool,
) -> Result<SharedAdcPlan, String> {
    let n = caps.len();
    let valid_band = |x: [f64; 2]| x[0].is_finite() && x[1].is_finite() && x[0] <= x[1];
    if n == 0
        || target.len() != n
        || books.is_empty()
        || !end_change.is_finite()
        || !valid_band(nuisance)
        || caps.iter().any(|v| !v.is_finite() || *v < 0.)
        || target.iter().any(|v| !v.is_finite())
    {
        return Err("Invalid shared ADC prior, target, nuisance, or empty row bank".into());
    }
    let mut sorted = Vec::with_capacity(books.len());
    let mut count = 1usize;
    for b in books {
        if b.row.coefficients.len() != n
            || b.row.coefficients.iter().any(|v| !v.is_finite())
            || !b.row.sensitivity.is_finite()
            || !valid_band(b.row.residual)
            || b.codes.iter().any(|v| !v.is_finite())
        {
            return Err("Malformed shared ADC row or numeric alphabet".into());
        }
        let mut row = b.codes.clone();
        row.sort_by(f64::total_cmp);
        if row.windows(2).any(|p| p[0] == p[1]) {
            return Err("Repeated ADC numeric code".into());
        }
        count = count.saturating_mul(row.len());
        sorted.push(row);
    }
    if !qualified_exhaustive_closed_relation {
        return Ok(hold("HOLD_UNQUALIFIED_CODE_RELATION", vec![]));
    }
    if n > 14 || books.len() > 4 || count > 128 || sorted.iter().any(|row| row.len() > 32) {
        return Ok(hold("HOLD_EXACT_WORK_LIMIT", vec![]));
    }
    let c: Vec<_> = caps.iter().copied().map(r).collect();
    let cap = c.iter().fold(r(0.), |acc, x| acc.add(x));
    if r(end_change.abs()) > cap {
        return Ok(hold("INFEASIBLE_ENDPOINTS", vec![]));
    }
    let fill = cap.add(&r(end_change));
    let coverage: Vec<_> = books
        .iter()
        .zip(&sorted)
        .map(|(b, row)| {
            let projection = FiniteReferenceRow {
                coefficients: b.row.coefficients.clone(),
                raw_offset: 0.,
                error: [0., 0.],
            };
            let original = analog_extrema(&c, &fill, &projection);
            let drift = scaled_nuisance(b.row.sensitivity, nuisance);
            let hull = [original[0].add(&drift[0]), original[1].add(&drift[1])];
            let gap = missing(&hull, b.row.residual, row).as_ref().map(cf);
            AdcCoverage {
                analog_range_cf: [cf(&hull[0]), cf(&hull[1])],
                gap_witness_cf: gap,
            }
        })
        .collect();
    if coverage.iter().any(|c| c.gap_witness_cf.is_some()) {
        return Ok(hold("HOLD_INCOMPLETE_CODEBOOK", coverage));
    }
    let rows: Vec<_> = books.iter().map(|b| b.row.clone()).collect();
    let continuous = fuse_shared_nuisance(caps, end_change, target, nuisance, &rows, true)?;
    let Some(analog)=continuous.worst_width() else {return Ok(hold("HOLD_EXACT_WORK_LIMIT",coverage));};
    // If <=1 row has a nonconstant drift, replication of eta makes no change.
    let same_model =
        nuisance[0] == nuisance[1] || rows.iter().filter(|r| r.sensitivity != 0.).count() <= 1;
    let comp = if same_model {
        None
    } else {
        match IndependentDesign::build(caps, target, nuisance, books) {
            Some(p) => Some(p),
            None => return Ok(hold("HOLD_EXACT_WORK_LIMIT", coverage)),
        }
    };
    let mut worst = None;
    let mut independent_worst = None;
    let mut worst_codes = Vec::new();
    let mut sections = Vec::with_capacity(count);
    for ordinal in 0..count {
        let mut j = ordinal;
        let mut codes = vec![0.; rows.len()];
        for (k, alphabet) in sorted.iter().enumerate().rev() {
            codes[k] = alphabet[j % alphabet.len()];
            j /= alphabet.len();
        }
        let observed: Vec<_> = rows
            .iter()
            .zip(&codes)
            .map(|(row, code)| SharedNuisanceObservation {
                row: row.clone(),
                report: *code,
            })
            .collect();
        let s = condition_shared_nuisance(caps, end_change, target, nuisance, &observed, true)?;
        let w = match (s.status, s.witness) {
            ("EXACT_SECTION", Some(w)) => Some(w),
            ("INFEASIBLE_COMMON_REPORTS", None) => None,
            ("HOLD_EXACT_WORK_LIMIT", None) => return Ok(hold("HOLD_EXACT_WORK_LIMIT", coverage)),
            _ => return Err("Unexpected shared ADC conditional section".into()),
        };
        let relaxed = if let Some(p) = &comp {
            match p.range(end_change, &codes)? {
                ("EXACT_SECTION", Some(x)) => Some(x),
                ("INFEASIBLE_COMMON_REPORTS", None) => None,
                ("HOLD_EXACT_WORK_LIMIT", None) => {
                    return Ok(hold("HOLD_EXACT_WORK_LIMIT", coverage))
                }
                _ => return Err("Unexpected independent-offset conditional section".into()),
            }
        } else {
            w.as_ref().map(|s| s.target_values.clone())
        };
        let decode_range = |x: &[Exact; 2]| -> Result<[Rat; 2], String> {
            Ok([from_section_cf(&x[0])?, from_section_cf(&x[1])?])
        };
        let rr = relaxed.as_ref().map(decode_range).transpose()?;
        let independent_width = rr.as_ref().map(|v| v[1].sub(&v[0]));
        if let Some(v) = &independent_width {
            if *v < r(0.) {
                return Err("Inverted independent ADC range".into());
            }
            if independent_worst.as_ref().map_or(true, |p| v > p) {
                independent_worst = Some(v.clone());
            }
        }
        let mut section = SharedAdcSection {
            codes,
            target_range_cf: None,
            width_cf: None,
            increments_cf: None,
            nuisance_cf: None,
            residuals_cf: None,
            independent_offsets_target_range_cf: relaxed,
            independent_offsets_width_cf: independent_width.as_ref().map(cf),
        };
        if let Some(w) = w {
            let sh = decode_range(&w.target_values)?;
            let width = sh[1].sub(&sh[0]);
            if width < r(0.)
                || width > analog.0
                || rr.as_ref().map_or(true, |v| sh[0] < v[0] || sh[1] > v[1])
            {
                return Err("Finite shared ADC section failed its exact relaxations".into());
            }
            if worst.as_ref().map_or(true, |p| &width > p) {
                worst = Some(width.clone());
                worst_codes.clear();
            }
            if worst.as_ref() == Some(&width) {
                worst_codes.push(section.codes.clone());
            }
            section.target_range_cf = Some(w.target_values);
            section.width_cf = Some(cf(&width));
            section.increments_cf = Some(w.increments);
            section.nuisance_cf = Some(w.nuisance);
            section.residuals_cf = Some(w.residuals);
        }
        sections.push(section);
    }
    let a = worst.ok_or("Covered shared ADC prior lacked a joint code tuple")?;
    let b = independent_worst.ok_or("Covered independent ADC prior lacked a code tuple")?;
    Ok(SharedAdcPlan {
        status: "issued",
        coverage,
        sections,
        worst_width_cf: Some(cf(&a)),
        worst_codes,
        independent_offsets_worst_width_cf: Some(cf(&b)),
        continuous_shared_width_cf: Some(analog.cf()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book(z: f64, s: f64, err: [f64; 2], codes: Vec<f64>) -> SharedAdcBook {
        SharedAdcBook {
            row: SharedNuisanceRow {
                coefficients: vec![z, 0.],
                sensitivity: s,
                residual: err,
            },
            codes,
        }
    }
    fn check(
        caps: &[f64],
        delta: f64,
        target: &[f64],
        eta: [f64; 2],
        rows: &[SharedAdcBook],
        p: &SharedAdcPlan,
    ) {
        let dz = |x: &Exact| from_section_cf(x).unwrap();
        for sec in &p.sections {
            let Some(d)=&sec.increments_cf else {
                assert!(sec.target_range_cf.is_none() && sec.width_cf.is_none()
                      && sec.nuisance_cf.is_none() && sec.residuals_cf.is_none());
                continue;
            };
            let range = sec.target_range_cf.as_ref().unwrap();
            let ns = sec.nuisance_cf.as_ref().unwrap();
            let er = sec.residuals_cf.as_ref().unwrap();
            let relaxed = sec.independent_offsets_target_range_cf.as_ref().unwrap();
            assert!(dz(&relaxed[0]) <= dz(&range[0]) && dz(&range[1]) <= dz(&relaxed[1]));
            assert_eq!(
                dz(&range[1]).sub(&dz(&range[0])),
                dz(sec.width_cf.as_ref().unwrap())
            );
            for a in 0..2 {
                let d: Vec<_> = d[a].iter().map(dz).collect();
                assert_eq!(d.len(), caps.len());
                assert_eq!(d.iter().fold(r(0.), |a, d| a.add(d)), r(delta));
                assert!(d.iter().zip(caps).all(|(x, v)| *x >= r(-v) && *x <= r(*v)));
                let dot = |v: &[f64]| {
                    v.iter()
                        .zip(&d)
                        .fold(r(0.), |s, (x, k)| s.add(&r(*x).mul(k)))
                };
                assert_eq!(dot(target), dz(&range[a]));
                let e = dz(&ns[a]);
                assert!(e >= r(eta[0]) && e <= r(eta[1]));
                assert_eq!(er[a].len(), rows.len());
                for (k, b) in rows.iter().enumerate() {
                    let eps = dz(&er[a][k]);
                    assert!(eps >= r(b.row.residual[0]) && eps <= r(b.row.residual[1]));
                    assert_eq!(
                        dot(&b.row.coefficients)
                            .add(&r(b.row.sensitivity).mul(&e))
                            .add(&eps),
                        r(sec.codes[k])
                    );
                    assert!(b.codes.contains(&sec.codes[k]));
                }
            }
        }
    }

    #[test]
    fn identical_converter_precision_two_rows_and_finite_codes_reverse_design_ranking() {
        let alphabet: Vec<_> = (-4..=4).rev().map(|i| i as f64 * 0.5).collect();
        let rows = [
            book(1., 1., [-0.25, 0.25], alphabet.clone()),
            book(-1., 1., [-0.25, 0.25], alphabet.clone()),
        ];
        let p = design_shared_adc(&[1., 1.], 0., &[1., 0.], [-1., 1.], &rows, true).unwrap();
        assert_eq!(p.status, "issued");
        assert_eq!(p.sections.len(), 81);
        for c in &p.coverage {
            assert_eq!(c.analog_range_cf, [cf(&r(-2.)), cf(&r(2.))]);
            assert!(c.gap_witness_cf.is_none());
        }
        assert_eq!(p.worst_width_cf, Some(cf(&r(0.5))));
        assert_eq!(p.independent_offsets_worst_width_cf, Some(cf(&r(2.))));
        let center = p.section_for_codes(&[0., 0.]).unwrap();
        assert_eq!(center.target_range_cf, Some([cf(&r(-0.25)), cf(&r(0.25))]));
        assert_eq!(
            center.independent_offsets_target_range_cf,
            Some([cf(&r(-1.)), cf(&r(1.))])
        );
        assert!(p.worst_codes.contains(&vec![0., 0.]));
        let impossible = p.section_for_codes(&[2., -2.]).unwrap();
        assert!(impossible.target_range_cf.is_none());
        assert_eq!(
            impossible.independent_offsets_target_range_cf,
            Some([cf(&r(0.75)), cf(&r(1.))])
        );
        assert!(p.section_for_codes(&[0.0]).is_err());
        assert!(p.section_for_codes(&[0., 0.1]).is_err());
        check(&[1., 1.], 0., &[1., 0.], [-1., 1.], &rows, &p);
        // Two zero-drift half-gain direct reports use the SAME ADC step,
        // residual, number of words, nominal alphabet, prior and target.
        let direct = book(0.5, 0., [-0.25, 0.25], alphabet);
        let q = design_shared_adc(
            &[1., 1.],
            0.,
            &[1., 0.],
            [-1., 1.],
            &[direct.clone(), direct],
            true,
        )
        .unwrap();
        assert_eq!(q.worst_width_cf, Some(cf(&r(1.))));
        assert_eq!(q.independent_offsets_worst_width_cf, q.worst_width_cf);
    }

    #[test]
    fn shifted_signed_drift_and_asymmetric_residuals_keep_original_endpoint_witnesses() {
        let rows = [
            book(1., -2., [0., 0.5], vec![-3., -2.5, -2., -1.5, -1., -0.5]),
            book(-1., 1., [-0.125, 0.375], vec![0.375, 0.875, 1.375, 1.875]),
        ];
        let p = design_shared_adc(&[0.5, 0.5], 0., &[1., 0.], [0.5, 1.5], &rows, true).unwrap();
        assert_eq!(p.status, "issued");
        assert_eq!(p.sections.len(), 24);
        assert_eq!(p.coverage[0].analog_range_cf, [cf(&r(-3.5)), cf(&r(-0.5))]);
        assert_eq!(p.coverage[1].analog_range_cf, [cf(&r(0.)), cf(&r(2.))]);
        assert!(p.sections.iter().any(|x| x.width_cf.is_none()));
        check(&[0.5, 0.5], 0., &[1., 0.], [0.5, 1.5], &rows, &p);
        let mut incomplete = rows.clone();
        incomplete[0].codes.remove(1);
        let g =
            design_shared_adc(&[0.5, 0.5], 0., &[1., 0.], [0.5, 1.5], &incomplete, true).unwrap();
        assert_eq!(g.status, "HOLD_INCOMPLETE_CODEBOOK");
        assert_eq!(g.coverage[0].gap_witness_cf, Some(cf(&r(-2.75))));
        assert!(
            g.coverage[1].gap_witness_cf.is_none()
                && g.sections.is_empty()
                && g.worst_width_cf.is_none()
                && g.independent_offsets_worst_width_cf.is_none()
                && g.continuous_shared_width_cf.is_none()
        );
    }

    #[test]
    fn nonrepresentable_independent_projection_does_not_round_to_qualify_next_code() {
        // 1.5*next(1) lies halfway between two consecutive values above 1.5.
        // Rounding its upper bound up would incorrectly admit the larger code.
        let eta = [1., f64::from_bits(1.0f64.to_bits() + 1)];
        let above = f64::from_bits(1.5f64.to_bits() + 2);
        let initial = SharedAdcBook {
            row: SharedNuisanceRow {
                coefficients: vec![0.],
                sensitivity: 1.5,
                residual: [-0.5, 0.],
            },
            codes: vec![1.5, above],
        };
        let rows = [initial.clone(), initial];
        assert!(exact_f64(&scaled_nuisance(1.5, eta)[1]).is_none());
        let p = design_shared_adc(&[0.], 0., &[1.], eta, &rows, true).unwrap();
        assert_eq!(p.status, "issued");
        assert_eq!(p.sections.len(), 4);
        for s in &p.sections {
            let valid = s.codes.iter().all(|&x| x == 1.5);
            assert_eq!(s.width_cf.is_some(), valid);
            assert_eq!(s.independent_offsets_width_cf.is_some(), valid);
        }
        check(&[0.], 0., &[1.], eta, &rows, &p);
    }

    #[test]
    fn edge_coverage_qualification_capacity_and_work_limits_are_not_partial_plans() {
        let row = book(0., -1., [0., 1.], vec![0.]);
        let plan = |books: &[SharedAdcBook], delta: f64, q: bool| {
            design_shared_adc(&[1., 1.], delta, &[1., 0.], [-1., 1.], books, q).unwrap()
        };
        let h = plan(std::slice::from_ref(&row), 0., true);
        assert_eq!(h.status, "HOLD_INCOMPLETE_CODEBOOK");
        assert!(h.coverage[0].gap_witness_cf.is_some());
        assert!(h.section_for_codes(&[0.]).is_err());
        assert_eq!(
            plan(std::slice::from_ref(&row), 3., true).status,
            "INFEASIBLE_ENDPOINTS"
        );
        assert_eq!(
            plan(std::slice::from_ref(&row), 0., false).status,
            "HOLD_UNQUALIFIED_CODE_RELATION"
        );
        let mut bad = row.clone();
        bad.codes = vec![0., -0.];
        assert!(design_shared_adc(&[1., 1.], 0., &[1., 0.], [-1., 1.], &[bad], false).is_err());
        let mut empty = row.clone();
        empty.codes.clear();
        assert_eq!(plan(&[empty], 0., true).status, "HOLD_INCOMPLETE_CODEBOOK");
        let mut large = row;
        large.codes = (0..12).map(f64::from).collect();
        let h = plan(&[large.clone(), large], 0., true);
        assert_eq!(h.status, "HOLD_EXACT_WORK_LIMIT");
        assert!(
            h.sections.is_empty()
                && h.independent_offsets_worst_width_cf.is_none()
                && h.worst_codes.is_empty()
        );
    }

    #[test]
    fn all_joint_choices_at_closed_ties_coexist_without_a_tie_break() {
        let a = SharedAdcBook {
            row: SharedNuisanceRow {
                coefficients: vec![0.],
                sensitivity: 1.,
                residual: [-0.5, 0.5],
            },
            codes: vec![0., 1.],
        };
        let p = design_shared_adc(&[0.], 0., &[1.], [0.5, 0.5], &[a.clone(), a], true).unwrap();
        assert_eq!(p.status, "issued");
        assert_eq!(p.worst_codes.len(), 4);
        for s in p.sections {
            assert_eq!(s.nuisance_cf, Some([cf(&r(0.5)), cf(&r(0.5))]));
        }
    }
}
