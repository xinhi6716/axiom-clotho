//! Sharp conditional target support from realized finite linear reference readings.
//!
//! The design is not refitted, and an absent row has no constraint. This
//! mathematical interface does not attest when a report was acquired or received.
use crate::{
    iv_finite_reference_fusion::{max_from_origin, FiniteReferenceRow},
    iv_forest_rational::Rat,
    iv_square_joint_exact_triplet::cf,
};

pub type ExactSectionValue = (bool, Vec<String>);
pub struct ObservedReference {
    pub row: FiniteReferenceRow,
    pub report: f64,
}
pub struct SectionWitness {
    pub target_values: [ExactSectionValue; 2],
    pub increments: [Vec<ExactSectionValue>; 2],
    pub errors: [Vec<ExactSectionValue>; 2],
}
pub struct ReferenceSection {
    pub status: &'static str,
    pub incumbent: Option<SectionWitness>,
}
fn exceptional(status: &'static str) -> ReferenceSection {
    ReferenceSection {
        status,
        incumbent: None,
    }
}
fn zero() -> Rat {
    Rat::from_i64(0)
}
fn dot(a: &[Rat], b: &[Rat]) -> Rat {
    a.iter()
        .zip(b)
        .fold(zero(), |acc, (x, y)| acc.add(&x.mul(y)))
}
fn reflect(a: &[Rat]) -> Vec<Rat> {
    a.iter().map(|x| zero().sub(x)).collect()
}

/// Low, then high attainable endpoints of the section; inconsistent full hard
/// bounds are reported without changing the original design. Parsed finite
/// values are exact dyadic numbers. Resource-limit HOLD is not infeasibility.
pub fn condition_finite_references(
    caps: &[f64],
    end_change: f64,
    target: &[f64],
    offset: f64,
    reports: &[ObservedReference],
    qualified: bool,
) -> Result<ReferenceSection, String> {
    let n = caps.len();
    if n == 0
        || n > 16
        || target.len() != n
        || reports.len() > 16
        || !end_change.is_finite()
        || !offset.is_finite()
        || caps.iter().any(|x| !x.is_finite() || *x < 0.0)
        || target.iter().any(|x| !x.is_finite())
        || reports.iter().any(|r| {
            !r.report.is_finite()
                || !r.row.raw_offset.is_finite()
                || r.row.coefficients.len() != n
                || r.row.coefficients.iter().any(|x| !x.is_finite())
                || r.row.error.iter().any(|x| !x.is_finite())
                || r.row.error[0] > r.row.error[1]
        })
    {
        return Err("Malformed finite-reference section geometry or observations".into());
    }
    if !qualified {
        return Ok(exceptional("HOLD_UNQUALIFIED"));
    }
    let rat = |x: &f64| Rat::from_f64(*x);
    let c = caps.iter().map(rat).collect::<Vec<_>>();
    let t = target.iter().map(rat).collect::<Vec<_>>();
    let off = Rat::from_f64(offset);
    let delta = Rat::from_f64(end_change);
    let ones = vec![Rat::from_i64(1); n];
    let capacity = dot(&ones, &c);
    if delta > capacity || delta < zero().sub(&capacity) {
        return Ok(exceptional("INFEASIBLE_ENDPOINTS"));
    }
    let doubles = c.iter().map(|v| v.add(v)).collect::<Vec<_>>();
    // x=d+c. Its natural domain is 0<=x<=2c; only endpoint and report
    // inequalities may have negative right-hand sides at the origin.
    let mut a = vec![ones.clone(), reflect(&ones)];
    let sum = delta.add(&capacity);
    let mut b = vec![sum.clone(), zero().sub(&sum)];
    let mut converted = Vec::new();
    for r in reports {
        let row = r.row.coefficients.iter().map(rat).collect::<Vec<_>>();
        let requested = Rat::from_f64(r.report).sub(&Rat::from_f64(r.row.raw_offset));
        let [lo, hi] = r.row.error.map(Rat::from_f64);
        let rhs = requested.add(&dot(&row, &c));
        a.push(row.clone());
        b.push(rhs.sub(&lo));
        a.push(reflect(&row));
        b.push(hi.sub(&rhs));
        converted.push((row, requested, lo, hi));
    }
    // Single artificial variable s in [0,T]. At s=0, x=0 is feasible. At
    // s=T the common violation allowance T-s vanishes on every soft row.
    let defect = b.iter().fold(zero(), |acc, x| acc.max(zero().sub(x)));
    let anchor = if defect == zero() {
        vec![zero(); n]
    } else {
        let mut rows = a
            .iter()
            .cloned()
            .map(|mut row| {
                row.push(Rat::from_i64(1));
                row
            })
            .collect::<Vec<_>>();
        let mut rhs = b.iter().map(|x| x.add(&defect)).collect::<Vec<_>>();
        for (i, cap) in doubles.iter().enumerate() {
            let mut row = vec![zero(); n + 1];
            row[i] = Rat::from_i64(1);
            rows.push(row);
            rhs.push(cap.clone());
        }
        let mut progress = vec![zero(); n + 1];
        progress[n] = Rat::from_i64(1);
        rows.push(progress.clone());
        rhs.push(defect.clone());
        let Some(p) = max_from_origin(&rows, &rhs, &progress)? else { return Ok(exceptional("HOLD_EXACT_WORK_LIMIT")); };
        if p.value < defect {
            return Ok(exceptional("INFEASIBLE_COMMON_REPORTS"));
        }
        p.variables[..n].to_vec()
    };
    // Optimize a translation around that feasible point. Every allowed
    // displacement has a representation x=anchor+p-q with p,q>=0;
    // the separate p/q caps keep the translated polytope bounded.
    let mut rows = Vec::new();
    let mut rhs = Vec::new();
    for (row, limit) in a.iter().zip(&b) {
        rows.push(row.iter().cloned().chain(reflect(row)).collect());
        rhs.push(limit.sub(&dot(row, &anchor)));
    }
    for i in 0..2 * n {
        let mut row = vec![zero(); 2 * n];
        row[i] = Rat::from_i64(1);
        rows.push(row);
        rhs.push(if i < n {
            doubles[i].sub(&anchor[i])
        } else {
            anchor[i - n].clone()
        });
    }
    let objective: Vec<_> = t.iter().cloned().chain(reflect(&t)).collect();
    let endpoint = |cost: &[Rat]| -> Result<Option<(Rat, Vec<Rat>, Vec<Rat>)>, String> {
        let Some(p) = max_from_origin(&rows, &rhs, cost)? else { return Ok(None); };
        let d = (0..n)
            .map(|i| {
                anchor[i]
                    .add(&p.variables[i])
                    .sub(&p.variables[i + n])
                    .sub(&c[i])
            })
            .collect::<Vec<_>>();
        if dot(&ones, &d) != delta || d.iter().zip(&c).any(|(d, c)| d > c || *d < zero().sub(c)) {
            return Err("Section certificate failed pinned path reconstruction".into());
        }
        let mut error = Vec::new();
        for (row, req, lo, hi) in &converted {
            let e = req.sub(&dot(row, &d));
            if e < *lo || e > *hi {
                return Err("Section certificate failed original report reconstruction".into());
            }
            error.push(e);
        }
        Ok(Some((off.add(&dot(&t, &d)), d, error)))
    };
    let Some(lo) = endpoint(&reflect(&objective))? else { return Ok(exceptional("HOLD_EXACT_WORK_LIMIT")); };
    let Some(hi) = endpoint(&objective)? else { return Ok(exceptional("HOLD_EXACT_WORK_LIMIT")); };
    if hi.0 < lo.0 {
        return Err("Section certificate reversed endpoints".into());
    }
    Ok(ReferenceSection {
        status: "EXACT_SECTION",
        incumbent: Some(SectionWitness {
            target_values: [cf(&lo.0), cf(&hi.0)],
            increments: [lo.1.iter().map(cf).collect(), hi.1.iter().map(cf).collect()],
            errors: [lo.2.iter().map(cf).collect(), hi.2.iter().map(cf).collect()],
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(
        coefficients: Vec<f64>,
        raw_offset: f64,
        error: [f64; 2],
        report: f64,
    ) -> ObservedReference {
        ObservedReference {
            row: FiniteReferenceRow {
                coefficients,
                raw_offset,
                error,
            },
            report,
        }
    }
    fn e(neg: bool, s: &[&str]) -> ExactSectionValue {
        (neg, s.iter().map(|x| x.to_string()).collect())
    }
    #[test]
    fn narrows_shifted_pinned_section_and_replays_bias() {
        let w = condition_finite_references(
            &[1., 1., 1.],
            1.,
            &[1., 0., 0.],
            -0.5,
            &[row(vec![0., 1., 0.], -2., [1., 1.5], 0.)],
            true,
        )
        .unwrap()
        .incumbent
        .unwrap();
        assert_eq!(
            w.target_values,
            [e(true, &["1", "10"]), e(false, &["0", "10"])]
        );
        assert_eq!(w.errors[0], vec![e(false, &["1"])]);
    }
    #[test]
    fn separate_feasibility_does_not_rescue_joint_contradiction() {
        let a = row(vec![1., 0.], 0., [0., 0.], 1.);
        let b = row(vec![0., 1.], 0., [0., 0.], 1.);
        assert!(
            condition_finite_references(&[1., 1.], 0., &[1., 0.], 0., &[a], true)
                .unwrap()
                .incumbent
                .is_some()
        );
        let a = row(vec![1., 0.], 0., [0., 0.], 1.);
        assert_eq!(
            condition_finite_references(&[1., 1.], 0., &[1., 0.], 0., &[a, b], true)
                .unwrap()
                .status,
            "INFEASIBLE_COMMON_REPORTS"
        );
    }
    #[test]
    fn zero_caps_and_impossible_endpoint_are_distinct() {
        let zero_support = condition_finite_references(&[0.], 0., &[5.], 1., &[], true).unwrap();
        assert_eq!(
            zero_support.incumbent.unwrap().target_values,
            [e(false, &["1"]), e(false, &["1"])]
        );
        assert_eq!(
            condition_finite_references(&[0.], 1., &[5.], 0., &[], true)
                .unwrap()
                .status,
            "INFEASIBLE_ENDPOINTS"
        );
    }
    #[test]
    fn attainable_fractions_not_rounded() {
        let w = condition_finite_references(
            &[1., 1.],
            0.,
            &[1., 0.],
            0.,
            &[row(vec![3., 0.], 0., [0., 0.], 1.)],
            true,
        )
        .unwrap()
        .incumbent
        .unwrap();
        assert_eq!(
            w.target_values,
            [e(false, &["0", "11"]), e(false, &["0", "11"])]
        );
    }
}
