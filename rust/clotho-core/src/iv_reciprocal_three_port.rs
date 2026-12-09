//! Recover the held all-on conductance of a grounded, reciprocal, linear
//! three-port from three singleton and three equal-voltage pair conductances.
//!
//! Each unused terminal is open (zero port current); each enabled terminal
//! is held at the same nonzero voltage relative to the same reference. The
//! six finite point readings must describe the *same* unchanged port map and
//! bias regime. The result is about the effective map at its boundary, not
//! an interior circuit diagram, a varying nonlinear system or a measurement
//! uncertainty interval.
//!
//! Let `V = Z I`, and `u=Z_ii, v=Z_jj, x=Z_ij, w=1/G_ij`. The pair
//! observation implies `(x-w)^2=(u-w)(v-w)`. A grounded resistor network
//! obeys `0 <= x <= min(u,v)` (driving-point maximum principle). The lower
//! root is the physical one: the upper root exceeds the smaller diagonal
//! when the diagonals differ and the radicand is positive; at equal diagonals
//! it gives a singular principal matrix. At zero radicand the roots coincide.
//! With a rational reconstructed Z, Sylvester's criterion and the exact
//! signs of `Y=Z^-1` certify whether the effective map is realizable by
//! nonnegative mutual and ground conductances. Then `G_ABC = 1^T Y 1`.

use crate::iv_forest_rational::Rat;

/// Order for all three pair slots: AB, AC, BC.
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReciprocalStatus {
    /// Rational port map passed the full passive-network certificate.
    Projected,
    /// At least one pair is below its larger singleton or above their exact sum.
    IncompatiblePair,
    /// At least one mutual requires an irrational square root. No output guess;
    /// this is an arithmetic abstention, not a physical incompatibility.
    NonRationalMutual,
    /// A required positive principal minor fails.
    NotPositiveDefinite,
    /// A positive-definite candidate has an inadmissible inverse: positive
    /// off-diagonal admittance or negative row sum (ground shunt).
    NonPassiveAdmittance,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReciprocalForecast {
    pub status: ReciprocalStatus,
    /// Tight directed binary64 endpoints; equal endpoints mean representable.
    /// An inner None denotes overflow on that side, not a missing prediction.
    pub triple_s: Option<[Option<f64>; 2]>,
    /// Certified rational *pair-local* lower-root candidates, in ohms. They
    /// need not be jointly realizable unless the status is Projected.
    pub mutual_ohm: [Option<[Option<f64>; 2]>; 3],
    /// The effective port map admits a rooted tree/forest with strictly
    /// positive private leaf resistances (same boundary family as the
    /// shared-lead forest). This is not a test of physical wiring.
    pub effective_tree_compatible: Option<bool>,
    /// At least two mutuals coincide at their minimum. On a certified
    /// map this allows a tree representation with *nonnegative* private
    /// resistances, including a measured port lying on a branch point.
    pub mutual_minimum_repeated: Option<bool>,
}

/// `singles_s` = [A,B,C], `pairs_s` = [AB,AC,BC], in siemens. No held
/// ABC reading, held-current anchor or fitted tolerance enters the call.
/// Nonpositive or nonfinite readings are malformed; finite contradictory
/// readings receive an explicit model status instead.
pub fn forecast_reciprocal_three_port(
    singles_s: [f64; 3],
    pairs_s: [f64; 3],
) -> Result<ReciprocalForecast, String> {
    if singles_s.iter().chain(pairs_s.iter()).any(|x| !x.is_finite() || *x <= 0.0) {
        return Err("singleton and pair conductances must be finite and strictly positive".into());
    }
    let s = singles_s.map(Rat::from_f64);
    let p = pairs_s.map(Rat::from_f64);
    let one = Rat::from_i64(1);
    let zero = Rat::from_i64(0);
    let diag = s.clone().map(|g| one.div(&g));
    let result = |status, mutual_ohm| ReciprocalForecast {
        status,
        triple_s: None,
        mutual_ohm,
        effective_tree_compatible: None,
        mutual_minimum_repeated: None,
    };
    // Check *all* local contradictions before any arithmetic abstention.
    for (k, &(i, j)) in PAIRS.iter().enumerate() {
        if p[k] < s[i] || p[k] < s[j] || p[k] > s[i].add(&s[j]) {
            return Ok(result(ReciprocalStatus::IncompatiblePair, [None; 3]));
        }
    }
    let mutual = std::array::from_fn::<_, 3, _>(|k| {
        let (i, j) = PAIRS[k];
        let w = one.div(&p[k]);
        let rad = diag[i].sub(&w).mul(&diag[j].sub(&w));
        rad.sqrt_exact().map(|r| w.sub(&r))
    });
    let bounds = std::array::from_fn(|i| mutual[i].as_ref().map(Rat::bracket));
    // An equal pair reading equal to two identical singletons forces a
    // singular 2-by-2 principal block, even if an unrelated root is irrational.
    if PAIRS.iter().enumerate().any(|(k, &(i, j))| p[k] == s[i] && p[k] == s[j]) {
        return Ok(result(ReciprocalStatus::NotPositiveDefinite, bounds));
    }
    let [Some(x), Some(y), Some(z)] = mutual else {
        return Ok(result(ReciprocalStatus::NonRationalMutual, bounds));
    };
    let [a, b, c] = &diag;
    // Symmetric adjugate, before division by the determinant.
    let c00 = b.mul(c).sub(&z.mul(&z));
    let c11 = a.mul(c).sub(&y.mul(&y));
    let c22 = a.mul(b).sub(&x.mul(&x));
    let c01 = y.mul(&z).sub(&x.mul(c));
    let c02 = x.mul(&z).sub(&y.mul(b));
    let c12 = x.mul(&y).sub(&z.mul(a));
    let det = a.mul(&c00).add(&x.mul(&c01)).add(&y.mul(&c02));
    if c22 <= zero || det <= zero {
        return Ok(result(ReciprocalStatus::NotPositiveDefinite, bounds));
    }
    let rows = [
        c00.add(&c01).add(&c02),
        c11.add(&c01).add(&c12),
        c22.add(&c02).add(&c12),
    ];
    if [&c01, &c02, &c12].iter().any(|s| **s > zero) || rows.iter().any(|s| *s < zero) {
        return Ok(result(ReciprocalStatus::NonPassiveAdmittance, bounds));
    }
    let total = rows[0].add(&rows[1]).add(&rows[2]).div(&det);
    let repeated_min = (x == y && x <= z) || (x == z && x <= y) || (y == z && y <= x);
    Ok(ReciprocalForecast {
        status: ReciprocalStatus::Projected,
        triple_s: Some(total.bracket()),
        mutual_ohm: bounds,
        effective_tree_compatible: Some(repeated_min && a > &x && a > &y
            && b > &x && b > &z && c > &y && c > &z),
        mutual_minimum_repeated: Some(repeated_min),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(s: [f64; 3], p: [f64; 3]) -> ReciprocalForecast {
        forecast_reciprocal_three_port(s, p).unwrap()
    }
    fn assert_reject(s: [f64; 3], p: [f64; 3], reason: ReciprocalStatus) {
        let r = run(s, p);
        assert_eq!(r.status, reason);
        assert_eq!(r.triple_s, None);
        assert_eq!(r.effective_tree_compatible, None);
        assert_eq!(r.mutual_minimum_repeated, None);
    }

    #[test]
    fn withheld_triangle_is_not_a_tree_and_is_port_permutation_invariant() {
        // Independent direct nodal result for this exact finite triangle.
        let s = [17480., 18354., 19320.];
        let p = [[0., 22610., 22344.], [22610., 0., 21945.], [22344., 21945., 0.]];
        for perm in [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]] {
            let [a,b,c] = perm;
            let r = run([s[a],s[b],s[c]], [p[a][b],p[a][c],p[b][c]]);
            assert_eq!(r.status, ReciprocalStatus::Projected);
            assert_eq!(r.triple_s, Some([Some(23940.); 2]));
            assert_eq!(r.effective_tree_compatible, Some(false));
            assert!(r.mutual_ohm.iter().all(Option::is_some));
        }
    }

    #[test]
    fn open_edges_and_zero_ground_row_are_admissible() {
        let independent = run([1., 2., 3.], [3., 4., 5.]);
        assert_eq!(independent.mutual_ohm, [Some([Some(0.); 2]); 3]);
        assert_eq!(independent.triple_s, Some([Some(6.); 2]));
        assert_eq!(independent.effective_tree_compatible, Some(true));
        // Port B reaches ground entirely through A. Pair AB == singleton A.
        let path = run([1., 0.5, 1.], [1., 2., 1.5]);
        assert_eq!(path.triple_s, Some([Some(2.); 2]));
        assert_eq!(path.mutual_ohm[0], Some([Some(1.); 2]));
        assert_eq!(path.mutual_minimum_repeated, Some(true));
        assert_eq!(path.effective_tree_compatible, Some(false));
    }

    #[test]
    fn equal_mutuals_do_not_rule_out_internal_cycles() {
        // Physical port graph: three 15 S ground shunts and three 15 S
        // inter-port edges. This six-edge circuit has cycles, but the port
        // response also admits a rooted tree.
        let q = run([30.; 3], [40.; 3]);
        assert_eq!(q.status, ReciprocalStatus::Projected);
        assert_eq!(q.effective_tree_compatible, Some(true));
        // Equal voltage at all ports gives zero inter-port current: 3*15 S.
        assert_eq!(q.triple_s, Some([Some(45.); 2]));
        assert_eq!(q.mutual_minimum_repeated, Some(true));
    }

    #[test]
    fn singular_and_two_different_inverse_passivity_failures() {
        assert_reject([1.,1.,1.], [1.,2.,2.], ReciprocalStatus::NotPositiveDefinite);
        // All principal pair blocks nonsingular but combined determinant negative.
        assert_reject([5.; 3], [10., 5.5, 5.5], ReciprocalStatus::NotPositiveDefinite);
        // Z proportional to [[1,0,1/2],[0,1,1/2],[1/2,1/2,1]]: inverse Y_AB>0.
        assert_reject([3.; 3], [6.,4.,4.], ReciprocalStatus::NonPassiveAdmittance);
        // Z proportional to [[2,1,2],[1,2,2],[2,2,4]]: inverse has valid
        // off-diagonal signs but its third row sums to a negative number.
        assert_reject([6.,6.,3.], [8.,6.,6.], ReciprocalStatus::NonPassiveAdmittance);
    }

    #[test]
    fn irrational_is_a_hold_not_an_approximate_projection_or_physical_rejection() {
        let r=run([1.,1.,2.], [1.5,2.5,2.5]);
        assert_eq!(r.status, ReciprocalStatus::NonRationalMutual);
        assert!(r.mutual_ohm[0].is_some());
        assert_eq!(r.mutual_ohm[1], None);
        assert_eq!(r.mutual_ohm[2], None);
        assert_eq!(r.triple_s, None);
        // AB shows impossibility independently of AC and BC.
        assert_reject([1.,1.,2.], [1.,2.5,2.5], ReciprocalStatus::NotPositiveDefinite);
        assert_reject([1.,1.,2.], [1.5,2.5,4.], ReciprocalStatus::IncompatiblePair);
    }

    #[test]
    fn pair_gate_uses_exact_addition_and_no_relative_tolerance() {
        let big=2f64.powi(52);
        // big+1.5 rounds to big+2 in binary64; the reading still exceeds
        // the exact additive ceiling by 0.5.
        assert_reject([big,1.5,1.], [big+2.,big+1.,2.5], ReciprocalStatus::IncompatiblePair);
        assert_reject([big,1.5,1.], [big-0.5,big+1.,2.5], ReciprocalStatus::IncompatiblePair);
    }

    #[test]
    fn exact_nonrepresentable_point_and_overflow_have_directed_bounds() {
        // Uniform singles/pairs give Z_ii=1, Z_ij=1/3 and total G=9/5.
        let rational = run([1.;3], [1.5;3]);
        let upper = 1.8_f64;
        assert_eq!(rational.triple_s, Some([Some(f64::from_bits(upper.to_bits()-1)), Some(upper)]));
        // Independent shunts: the input pairs are finite even though
        // their held all-on conductance exceeds binary64's finite range.
        let huge = run([f64::MAX/2.; 3], [f64::MAX; 3]);
        assert_eq!(huge.triple_s, Some([Some(f64::MAX), None]));
        let smallest = f64::from_bits(1);
        assert_eq!(run([smallest;3], [2.*smallest;3]).triple_s,Some([Some(3.*smallest);2]));
    }

    #[test]
    fn malformed_points_are_not_physical_decisions() {
        for bad in [0., -0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for k in 0..3 {
                let mut s=[1.;3];
                let mut p=[2.;3];
                s[k]=bad;
                assert!(forecast_reciprocal_three_port(s,[2.;3]).is_err());
                p[k]=bad;
                assert!(forecast_reciprocal_three_port([1.;3],p).is_err());
            }
        }
    }
}
