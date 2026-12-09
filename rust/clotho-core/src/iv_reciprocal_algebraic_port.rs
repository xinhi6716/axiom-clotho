//! Predict the held all-on conductance of a steady, grounded, reciprocal
//! three-port. Three singleton and three pair readings use the same nonzero
//! voltage and reference, with idle ports **open**, not clamped. Readings
//! are exact binary64 points; displayed brackets are arithmetic rounding,
//! not measurement uncertainty or a range of different physical outcomes.
//!
//! The physical pair root in [`crate::iv_reciprocal_three_port`] may be
//! irrational. This solver handles rationals and all roots in one real
//! quadratic extension of the rationals, including different generators for
//! the same field. Distinct nonsquare classes produce an explicit abstention.
//! An admissible boundary response does not determine the interior wiring.

use crate::iv_forest_quadratic::{Quad, QuadField};
use crate::iv_forest_rational::Rat;

const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlgebraicReciprocalStatus {
    /// Exact positive definiteness, mutual admittances and ground shunts passed.
    Projected,
    /// A pair falls outside [max(single_i, single_j), single_i + single_j].
    IncompatiblePair,
    /// Arithmetic abstention, not a physical incompatibility or a prediction.
    UnrelatedMutualFields,
    /// A required principal block is singular or indefinite.
    NotPositiveDefinite,
    /// The inverse has a positive off-diagonal term or a negative row sum.
    NonPassiveAdmittance,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AlgebraicReciprocalForecast {
    pub status: AlgebraicReciprocalStatus,
    /// Directed binary64 readout of the unique all-on value, in siemens.
    /// An inner None means overflow on that side, not absence of a prediction.
    pub triple_s: Option<[Option<f64>; 2]>,
    /// Pair-local lower-root candidates in ohms, ordered AB, AC, BC. Even
    /// exact local roots may fail to describe a common passive system.
    pub mutual_ohm: [Option<[Option<f64>; 2]>; 3],
    /// A tree realization with strictly positive private leaf resistances.
    /// This is a property of the *effective map*, not of physical wiring.
    pub effective_tree_compatible: Option<bool>,
    /// A repeated minimum allows zero private resistances at branch points.
    pub mutual_minimum_repeated: Option<bool>,
    exact_total: Option<Quad>,
}

impl AlgebraicReciprocalForecast {
    /// Is the frozen exact point inside this closed, positive, finite band?
    /// None means no projected point, never a physical rejection or match.
    /// Neither adjacent displayed float is itself equal to an irrational.
    pub fn accepts_held_band(&self, held_s: [f64; 2]) -> Result<Option<bool>, String> {
        let [lo, hi] = held_s;
        if !lo.is_finite() || !hi.is_finite() || lo <= 0. || lo > hi {
            return Err("held conductance band must be finite, positive and ordered".into());
        }
        Ok(self.exact_total.as_ref().map(|q| {
            q >= &q.rational_like(Rat::from_f64(lo)) && q <= &q.rational_like(Rat::from_f64(hi))
        }))
    }
}

fn no_point(
    status: AlgebraicReciprocalStatus,
    mutual_ohm: [Option<[Option<f64>; 2]>; 3],
) -> AlgebraicReciprocalForecast {
    AlgebraicReciprocalForecast {
        status, mutual_ohm,
        triple_s: None, effective_tree_compatible: None, mutual_minimum_repeated: None,
        exact_total: None,
    }
}

/// `singles_s` = A, B, C; `pairs_s` = AB, AC, BC; inputs in siemens.
/// Only the six observed masks enter the fit, never the held ABC.
pub fn forecast_reciprocal_algebraic_three_port(
    singles_s: [f64; 3],
    pairs_s: [f64; 3],
) -> Result<AlgebraicReciprocalForecast, String> {
    use AlgebraicReciprocalStatus::*;
    if singles_s.iter().chain(pairs_s.iter()).any(|x| !x.is_finite() || *x <= 0.) {
        return Err("singleton and pair conductances must be finite and strictly positive".into());
    }
    let one = Rat::from_i64(1);
    let neg_one = Rat::from_i64(-1);
    let s = singles_s.map(Rat::from_f64);
    let p = pairs_s.map(Rat::from_f64);
    if PAIRS.iter().enumerate().any(|(k, &(i, j))| {
        p[k] < s[i] || p[k] < s[j] || p[k] > s[i].add(&s[j])
    }) {
        return Ok(no_point(IncompatiblePair, [None; 3]));
    }
    let diag = s.map(|s| one.div(&s));
    let w = p.map(|p| one.div(&p));
    let rad: [Rat; 3] = std::array::from_fn(|k| {
        let (i, j) = PAIRS[k];
        diag[i].sub(&w[k]).mul(&diag[j].sub(&w[k]))
    });
    // Use each pair's own field to expose its local root even if the
    // combined problem needs a multiquadratic extension.
    let local = |k: usize| -> Result<Quad, String> {
        Ok(QuadField::new(rad[k].clone())?.element(w[k].clone(), neg_one.clone()))
    };
    let mut mutual = [local(0)?, local(1)?, local(2)?];
    let bounds = std::array::from_fn(|k| Some(mutual[k].bracket()));
    if PAIRS.iter().enumerate().any(|(k, &(i,j))| diag[i] == w[k] && diag[j] == w[k]) {
        return Ok(no_point(NotPositiveDefinite, bounds));
    }
    if let Some(first) = mutual.iter().position(|x| x.as_rational().is_none()) {
        let basis = QuadField::new(rad[first].clone())?;
        for (k, m) in mutual.iter_mut().enumerate() {
            if m.as_rational().is_some() || rad[k] == rad[first] {
                continue;
            }
            // A positive nonsquare d' defines Q(sqrt(d)) exactly when d'/d
            // is a square in Q. Re-embed explicitly: no mixed-field Quad
            // arithmetic occurs, including when the held ticket must abstain.
            let Some(scale) = rad[k].div(&rad[first]).sqrt_exact() else {
                return Ok(no_point(UnrelatedMutualFields, bounds));
            };
            *m = basis.element(w[k].clone(), neg_one.mul(&scale));
        }
    }
    let [x,y,z] = &mutual;
    let [a,b,c] = diag.map(|q| x.rational_like(q));
    let unit = x.rational_like(one);
    let zero = x.rational_like(Rat::from_i64(0));
    // Schur complement after the positive pivot a. The unique candidate
    // Z is SPD exactly when B=b-x²/a>0 and D=BC-W²>0.
    let xa = x.div(&a);
    let ya = y.div(&a);
    let b_res = b.sub(&x.mul(&xa));
    let c_res = c.sub(&y.mul(&ya));
    let cross = z.sub(&x.mul(&ya));
    let det = b_res.mul(&c_res).sub(&cross.mul(&cross));
    if b_res <= zero || det <= zero {
        return Ok(no_point(NotPositiveDefinite, bounds));
    }
    // -Y_BC=W/D. -Y_AB and -Y_AC have the signs of xC-yW and yB-xW.
    // Driving all ports at unit voltage gives shunts I=Y1. In these
    // coordinates I_B=nb/D, I_C=nc/D and I_A=na/(aD).
    let u = unit.sub(&xa);
    let v = unit.sub(&ya);
    let nb = u.mul(&c_res).sub(&v.mul(&cross));
    let nc = v.mul(&b_res).sub(&u.mul(&cross));
    let na = det.sub(&x.mul(&nb)).sub(&y.mul(&nc));
    if cross < zero || x.mul(&c_res) < y.mul(&cross) || y.mul(&b_res) < x.mul(&cross)
        || nb < zero || nc < zero || na < zero
    {
        return Ok(no_point(NonPassiveAdmittance, bounds));
    }
    let total = na.div(&a).add(&nb).add(&nc).div(&det);
    let repeated_min = (x == y && x <= z) || (x == z && x <= y) || (y == z && y <= x);
    Ok(AlgebraicReciprocalForecast {
        status: Projected, triple_s: Some(total.bracket()), mutual_ohm: bounds,
        effective_tree_compatible: Some(repeated_min && &a > x && &a > y
            && &b > x && &b > z && &c > y && &c > z),
        mutual_minimum_repeated: Some(repeated_min),
        exact_total: Some(total),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use AlgebraicReciprocalStatus::*;

    fn run(s: [f64; 3], p: [f64; 3]) -> AlgebraicReciprocalForecast {
        forecast_reciprocal_algebraic_three_port(s, p).unwrap()
    }
    fn bits(r: &AlgebraicReciprocalForecast) -> [Option<u64>; 2] {
        r.triple_s.unwrap().map(|q| q.map(f64::to_bits))
    }
    fn permute(s: [f64; 3], p: [f64; 3], index: [usize; 3]) -> ([f64; 3], [f64; 3]) {
        let [x,y,z] = p;
        let pm = [[0.,x,y],[x,0.,z],[y,z,0.]];
        (index.map(|i| s[i]), PAIRS.map(|(i,j)| pm[index[i]][index[j]]))
    }
    const PERMUTATIONS: [[usize;3];6] = [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];

    #[test]
    fn finite_irrational_holdout_is_not_a_tree_or_a_float_tolerance() {
        // Direct symbolic inverse: G=(383+42 sqrt(6))/167. These are its
        // two adjacent binary64 endpoints, neither of which is the answer.
        let s=[1.,1.,2.]; let p=[1.75,2.5,2.5];
        for order in PERMUTATIONS {
            let (s,p)=permute(s,p,order);
            let result=run(s,p);
            assert_eq!(result.status,Projected);
            assert_eq!(result.mutual_minimum_repeated,Some(false));
            assert_eq!(result.effective_tree_compatible,Some(false));
            assert_eq!(bits(&result),[Some(0x4007468f09a34110),Some(0x4007468f09a34111)]);
            let [lo,hi]=result.triple_s.unwrap().map(Option::unwrap);
            assert_eq!(result.accepts_held_band([lo,hi]).unwrap(), Some(true));
            assert_eq!(result.accepts_held_band([lo,lo]).unwrap(), Some(false));
            assert_eq!(result.accepts_held_band([hi,hi]).unwrap(), Some(false));
        }
        let root_bounds = run(s,p).mutual_ohm[1].unwrap().map(|v| v.map(f64::to_bits));
        assert_eq!(root_bounds,[Some(0x3fc3d8b64657cae8),Some(0x3fc3d8b64657cae9)]);
        // The separately versioned rational-only API keeps abstaining.
        use crate::iv_reciprocal_three_port::{forecast_reciprocal_three_port,ReciprocalStatus};
        assert_eq!(forecast_reciprocal_three_port(s,p).unwrap().status,ReciprocalStatus::NonRationalMutual);
    }

    #[test]
    fn rational_square_ratios_are_not_mistaken_for_unrelated_fields() {
        // Q(sqrt(45/1444))=Q(sqrt(9/605))=Q(sqrt(5)); third radicand
        // 9/2500 has rational sqrt. Direct invert-and-sum gives
        // (11029-1170 sqrt(5))/1249, strictly between these adjacent floats.
        for order in PERMUTATIONS {
            let (s,p)=permute([1.,4.,5.],[4.75,5.5,6.25],order);
            let r=run(s,p);
            assert_eq!(r.status,Projected);
            assert_eq!(bits(&r),[Some(0x401af148b2346bcb),Some(0x401af148b2346bcc)]);
            assert_eq!(r.effective_tree_compatible,Some(false));
        }
    }

    #[test]
    fn unrelated_fields_hold_but_keep_local_candidates() {
        // sqrt(5/162) and sqrt(3/50) have nonsquare ratio. Do not compute
        // any matrix product in the wrong field or report a physical negative.
        for order in PERMUTATIONS {
            let (s,p)=permute([1.,1.,2.],[1.75,2.25,2.5],order);
            let r=run(s,p);
            assert_eq!(r.status,UnrelatedMutualFields);
            assert!(r.mutual_ohm.iter().all(Option::is_some));
            assert_eq!(r.triple_s,None);
            assert_eq!(r.effective_tree_compatible,None);
            assert_eq!(r.accepts_held_band([1.,8.]).unwrap(),None);
        }
        // Conclusive local failures take priority over field limits.
        assert_eq!(run([1.,1.,2.],[1.,2.25,2.5]).status,NotPositiveDefinite);
        let bad=run([1.,1.,2.],[2.25,2.25,2.5]);
        assert_eq!(bad.status,IncompatiblePair);
        assert_eq!(bad.mutual_ohm,[None;3]);
    }

    #[test]
    fn indefinite_and_two_inverse_sign_failures_with_algebraic_mutuals() {
        for (s,p,expect) in [
            // All principal pairs nonsingular; the three-port determinant
            // is 445/78408 - 5 sqrt(42)/4356 < 0.
            ([1.,2.,2.], [2.,2.75,2.25], NotPositiveDefinite),
            // All ground shunts positive, but a forbidden mutual conductance.
            ([1.,1.,2.], [1.25,2.5,3.], NonPassiveAdmittance),
            // All inverse offdiagonal signs valid, but I_A at unit drive < 0.
            ([1.,1.,2.], [1.5,2.,2.25], NonPassiveAdmittance),
        ] {
            for order in PERMUTATIONS {
                let (s,p)=permute(s,p,order);
                let r=run(s,p);
                assert_eq!(r.status,expect);
                assert!(r.mutual_ohm.iter().all(Option::is_some));
                assert_eq!(r.triple_s,None);
                assert_eq!(r.mutual_minimum_repeated,None);
            }
        }
    }

    #[test]
    fn admissible_zero_edges_can_cancel_all_radicals_in_the_held_value() {
        // B separate from A and C. G_ABC = G_B + G_AC = 1 + 9/4,
        // even though reconstructing the A--C mutual needs sqrt(10).
        let r=run([1.,1.,2.],[2.,2.25,3.]);
        assert_eq!(r.status,Projected);
        assert_eq!(r.triple_s,Some([Some(3.25);2]));
        assert_eq!(r.accepts_held_band([3.25;2]).unwrap(),Some(true));
        assert_eq!(r.effective_tree_compatible,Some(true));
    }

    #[test]
    fn rational_boundaries_and_extremes_agree_with_rational_mode() {
        use crate::iv_reciprocal_three_port::{forecast_reciprocal_three_port,ReciprocalStatus};
        let tiny=f64::from_bits(1);
        for (s,p) in [
            ([17480.,18354.,19320.],[22610.,22344.,21945.]),
            ([1.,0.5,1.],[1.,2.,1.5]), // zero ground / zero private leg allowed
            ([1.;3],[1.5;3]), // all mutuals rational non-dyadic
            ([tiny;3],[2.*tiny;3]),
            ([f64::MAX/2.;3],[f64::MAX;3]), // overflow of held value only
        ] {
            let r=run(s,p);
            let q=forecast_reciprocal_three_port(s,p).unwrap();
            assert_eq!(r.status,Projected);
            assert_eq!(q.status,ReciprocalStatus::Projected);
            assert_eq!(r.triple_s,q.triple_s);
            assert_eq!(r.mutual_ohm,q.mutual_ohm);
            assert_eq!(r.effective_tree_compatible,q.effective_tree_compatible);
            assert_eq!(r.mutual_minimum_repeated,q.mutual_minimum_repeated);
        }
    }

    #[test]
    fn malformed_readings_and_held_bands_do_not_decide_physical_status() {
        for bad in [0., -0., -1., f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert!(forecast_reciprocal_algebraic_three_port([1.,bad,1.],[2.;3]).is_err());
            assert!(forecast_reciprocal_algebraic_three_port([1.;3],[2.,bad,2.]).is_err());
        }
        let r=run([1.;3],[1.5;3]);
        for bad in [[0.,1.],[3.,2.],[1.,f64::INFINITY],[f64::NAN,1.],[1.,f64::NAN]] {
            assert!(r.accepts_held_band(bad).is_err());
        }
        let big=2_f64.powi(52);
        // big+1.5 rounds to big+2; no epsilon on the exact additive ceiling.
        assert_eq!(run([big,1.5,1.],[big+2.,big+1.,2.5]).status,IncompatiblePair);
    }
}
