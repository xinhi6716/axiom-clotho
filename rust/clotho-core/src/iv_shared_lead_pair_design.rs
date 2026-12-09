//! Select the most discriminating held-pair read *before* observing any pair.
//!
//! Inputs are three closed boxes for positive, background-corrected single
//! terminal conductances (S) and an explicitly chosen reference resistance (Ω).
//! Given a stable ohmic branch and one identical passive series lead, a single
//! with terminal conductance a has local conductance a/(1-Ra). Summing two
//! local conductances and reapplying the common lead gives
//! p=(a+b-2Rab)/(1-R²ab). The other design hypothesis is the additive a+b.
//! These are conditional predictions, not estimates of R or a validation of the
//! read path. No held pair, target, or outcome is accepted by this interface.
use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use std::cmp::Ordering;

pub const DESIGN_SENSITIVITY_NOTE: &str = "Fixed-reference design only: bounds and ranking assume matched, stationary linear reads with one common passive series resistance. R is neither fitted nor independently measured here; rerun at other plausible R values. Suppression is a predicted effect size, not achieved detectability or accuracy.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairDesignStatus {
    /// At least one pair is admissible; a strictly positive reference is used.
    Ranked,
    /// Admissible pairs exist, but the reference makes both hypotheses identical.
    ZeroReference,
    /// No pair's whole input box satisfies the stated domain.
    NoAdmissiblePair,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairEligibility {
    Admitted,
    MissingSingle,
    NonpositiveSingle,
    /// An entire closed input box must lie strictly below the single's pole.
    ReferencePole,
}

/// Inner None denotes an outward bound beyond finite binary64 range. It does
/// not indicate that an admitted pair is missing. Outer None means not admitted.
pub type PairDesignBand = Option<[Option<f64>; 2]>;

#[derive(Clone, Debug, PartialEq)]
pub struct SharedLeadDesignPair {
    /// Canonical, zero-based single indices: [0,1], [0,2], [1,2].
    pub indices: [usize; 2],
    pub status: PairEligibility,
    /// Conditional common-lead prediction, in siemens.
    pub pair_s: PairDesignBand,
    /// Conditional nonnegative (a+b)-p gap, in absolute siemens, not percent.
    pub suppression_s: PairDesignBand,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SharedLeadPairDesign {
    pub status: PairDesignStatus,
    pub pairs: [SharedLeadDesignPair; 3],
    /// All exact maximizers of minimum suppression; empty for zero R/no safe pair.
    pub best_pairs: Vec<[usize; 2]>,
    pub sensitivity_note: &'static str,
}

struct Corner {
    pair: Z,
    gap: Z,
    den: Z,
}

// A, B and R are integer lattice encodings of a, b and r in units 1/U,
// U=2^1074. Corner numerators divided by den are likewise in units 1/U.
// u2=U²; x=U²-RA and y=U²-RB stay strictly positive on the qualified domain.
fn corner(a: &Z, b: &Z, r: &Z, u2: &Z, u4: &Z) -> Corner {
    let ra = r.mul(a);
    let rb = r.mul(b);
    let x = u2.sub(&ra);
    let y = u2.sub(&rb);
    Corner {
        pair: a.mul(&y).add(&b.mul(&x)).mul(u2),
        gap: ra.mul(b).mul(&x.add(&y)),
        den: u4.sub(&ra.mul(&rb)),
    }
}

/// Rank by largest *minimum* absolute positive suppression over each admissible
/// box, not by midpoint separation or upper bound. The ordering is conditional
/// on this fixed reference; box corners, sign, domain and ties are checked with
/// exact rational arithmetic for the supplied dyadic values. Rounding occurs
/// only on return, once per displayed endpoint.
///
/// On 0 ≤ Ra,Rb < 1, dp/da=(1-Rb)²/(1-R²ab)² lies in (0,1], since
/// 0 < 1-Rb ≤ 1-(Ra)(Rb). Thus both p and (a+b)-p are nondecreasing
/// in each input. Their exact lower and upper extrema are attained at the
/// common lower and upper corners of the input box, respectively. For R>0
/// and positive a,b, suppression is strictly positive, even when binary64
/// endpoints round to zero. If fewer than two singles qualify, NoAdmissiblePair
/// takes precedence over ZeroReference. A missing or ineligible single affects
/// only its pairs; a malformed supplied box is always an input error.
pub fn rank_shared_lead_pairs(
    singles_s: [Option<[f64; 2]>; 3],
    reference_ohm: f64,
) -> Result<SharedLeadPairDesign, String> {
    if !reference_ohm.is_finite() || reference_ohm < 0.0 {
        return Err("reference resistance must be finite and nonnegative (ohms)".into());
    }
    for (i, bounds) in singles_s.iter().enumerate() {
        if let Some([lo, hi]) = bounds {
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(format!("invalid single-conductance bounds at index {i}"));
            }
        }
    }

    let r = Z::lattice(reference_ohm);
    let u = Z::lattice(1.0);
    let u2 = u.mul(&u);
    let u4 = u2.mul(&u2);
    let boxes = singles_s.map(|v| v.map(|ab| ab.map(Z::lattice)));
    let mut best: Option<(Z, Z)> = None;
    let mut best_pairs = Vec::new();
    let mut any = false;

    let pairs = [[0, 1], [0, 2], [1, 2]].map(|indices| {
        let [i, j] = indices;
        let hold = |status| SharedLeadDesignPair {
            indices,
            status,
            pair_s: None,
            suppression_s: None,
        };
        let (Some(a), Some(b)) = (&boxes[i], &boxes[j]) else {
            return hold(PairEligibility::MissingSingle);
        };
        if a[0].cmp(&Z::default()) != Ordering::Greater
            || b[0].cmp(&Z::default()) != Ordering::Greater
        {
            return hold(PairEligibility::NonpositiveSingle);
        }
        // Verify r*hi < 1 separately for each single; the pair denominator
        // alone can be positive despite an unphysical individual branch.
        if r.mul(&a[1]).cmp(&u2) != Ordering::Less || r.mul(&b[1]).cmp(&u2) != Ordering::Less {
            return hold(PairEligibility::ReferencePole);
        }

        any = true;
        let low = corner(&a[0], &b[0], &r, &u2, &u4);
        let high = corner(&a[1], &b[1], &r, &u2, &u4);
        if reference_ohm > 0.0 {
            let order = best.as_ref().map_or(Ordering::Greater, |(num, den)| {
                low.gap.mul(den).cmp(&num.mul(&low.den))
            });
            match order {
                Ordering::Greater => {
                    best_pairs.clear();
                    best_pairs.push(indices);
                    best = Some((low.gap.clone(), low.den.clone()));
                }
                Ordering::Equal => best_pairs.push(indices),
                Ordering::Less => (),
            }
        }
        SharedLeadDesignPair {
            indices,
            status: PairEligibility::Admitted,
            pair_s: Some([
                outward_ratio(&low.pair, &low.den, true),
                outward_ratio(&high.pair, &high.den, false),
            ]),
            suppression_s: Some([
                outward_ratio(&low.gap, &low.den, true),
                outward_ratio(&high.gap, &high.den, false),
            ]),
        }
    });
    let status = if !any {
        PairDesignStatus::NoAdmissiblePair
    } else if reference_ohm == 0.0 {
        PairDesignStatus::ZeroReference
    } else {
        PairDesignStatus::Ranked
    };
    Ok(SharedLeadPairDesign {
        status,
        pairs,
        best_pairs,
        sensitivity_note: DESIGN_SENSITIVITY_NOTE,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pts(a: [f64; 3]) -> [Option<[f64; 2]>; 3] {
        a.map(|x| Some([x, x]))
    }
    // Independent reference for exact rational n/d at modest positive scale.
    // The candidates can be converted to a dyadic numerator/denominator in
    // i128, and the predecessor/successor of either bound must fail to enclose.
    fn cmp_fraction(x: f64, n: i128, d: i128) -> Ordering {
        assert!((0.00001..=4.0).contains(&x));
        let exponent = ((x.to_bits() >> 52) & 2047) as i32 - 1023 - 52;
        let mantissa = (x.to_bits() & ((1u64 << 52) - 1)) | (1u64 << 52);
        assert!(exponent < 0);
        (i128::from(mantissa) * d).cmp(&(n << -exponent))
    }
    fn tight(band: PairDesignBand, low: (i128, i128), high: (i128, i128)) {
        let [Some(lo), Some(hi)] = band.unwrap() else { panic!("unexpected open bound"); };
        assert_ne!(cmp_fraction(lo, low.0, low.1), Ordering::Greater);
        assert_eq!(cmp_fraction(f64::from_bits(lo.to_bits()+1), low.0, low.1), Ordering::Greater);
        assert_ne!(cmp_fraction(hi, high.0, high.1), Ordering::Less);
        assert_eq!(cmp_fraction(f64::from_bits(hi.to_bits()-1), high.0, high.1), Ordering::Less);
    }

    #[test]
    fn exact_corner_bands_and_order_against_small_integer_oracle() {
        // 72 box/reference scenarios, three pairs each; independent primitive
        // integer formulas and directed-neighbor checks for both output bands.
        let m = 32_i128;
        for r in [1_i128, 2, 3] {
            for i in 1..=4_i128 {
                for j in 1..=6_i128 {
                    let k = 8 - i;
                    let singles = [[i, i+1], [j, j+2], [k, k+3]];
                    let got = rank_shared_lead_pairs(
                        singles.map(|x| Some(x.map(|y| y as f64 / m as f64))),
                        r as f64,
                    ).unwrap();
                    assert_eq!(got.status, PairDesignStatus::Ranked);
                    let reference = |a: i128, b: i128| {
                        let d = m*m-r*r*a*b;
                        ((m*(a+b)-2*r*a*b, d), (r*a*b*(2*m-r*(a+b)), m*d))
                    };
                    let mut scores = vec![];
                    for p in &got.pairs {
                        let [u,v] = p.indices;
                        let (p0,g0) = reference(singles[u][0],singles[v][0]);
                        let (p1,g1) = reference(singles[u][1],singles[v][1]);
                        tight(p.pair_s,p0,p1);
                        tight(p.suppression_s,g0,g1);
                        scores.push((p.indices,g0));
                    }
                    let expected: Vec<_> = scores.iter().filter(|(_, (n, d))| {
                        scores.iter().all(|(_, (on, od))| n*od >= on*d)
                    }).map(|(pair,_)| *pair).collect();
                    assert_eq!(got.best_pairs, expected);
                }
            }
        }
    }

    #[test]
    fn interval_rank_uses_lower_instead_of_midpoint_all_exact_ties_retained() {
        let out = rank_shared_lead_pairs([Some([0.01,0.99]),Some([0.2,0.2]),Some([0.3,0.3])],1.0).unwrap();
        assert_eq!(out.best_pairs, vec![[1,2]]);
        let out = rank_shared_lead_pairs(pts([0.125,0.125,0.25]),1.0).unwrap();
        assert_eq!(out.best_pairs, vec![[0,2],[1,2]]);
        let out = rank_shared_lead_pairs(pts([0.125;3]),1.0).unwrap();
        assert_eq!(out.best_pairs, vec![[0,1],[0,2],[1,2]]);
    }

    #[test]
    fn held_single_does_not_cancel_an_independent_pair() {
        use PairEligibility::*;
        for (a, why) in [
            (None, MissingSingle),
            (Some([-0.01,0.4]), NonpositiveSingle),
            (Some([0.0,0.4]), NonpositiveSingle),
            (Some([0.1,1.0]), ReferencePole),
            (Some([2.0,2.0]), ReferencePole),
        ] {
            let o = rank_shared_lead_pairs([a,Some([0.125,0.25]),Some([0.25,0.5])],1.0).unwrap();
            assert_eq!(o.status, PairDesignStatus::Ranked);
            assert_eq!(o.pairs.iter().map(|x| x.status).collect::<Vec<_>>(),vec![why,why,Admitted]);
            assert_eq!(o.pairs[0].pair_s,None);
            assert_eq!(o.pairs[1].suppression_s,None);
            assert_eq!(o.best_pairs,vec![[1,2]]);
        }
    }

    #[test]
    fn null_reference_and_no_safe_pairs_are_distinct() {
        let out=rank_shared_lead_pairs(pts([0.125,0.25,0.5]),-0.0).unwrap();
        assert_eq!(out.status,PairDesignStatus::ZeroReference);
        assert!(out.best_pairs.is_empty());
        assert_eq!(out.pairs[0].pair_s,Some([Some(0.375);2]));
        assert!(out.pairs.iter().all(|p|p.suppression_s==Some([Some(0.0);2])));
        let no=rank_shared_lead_pairs([None,None,Some([0.5,0.5])],0.0).unwrap();
        assert_eq!(no.status,PairDesignStatus::NoAdmissiblePair);
        assert!(no.best_pairs.is_empty());
        let no=rank_shared_lead_pairs(pts([1.0,2.0,0.5]),1.0).unwrap();
        assert_eq!(no.status,PairDesignStatus::NoAdmissiblePair);
        assert!(no.pairs.iter().all(|p|p.status==PairEligibility::ReferencePole));
    }

    #[test]
    fn exact_gap_ranking_does_not_tie_when_every_binary64_band_is_identical() {
        let tiny = [1,2,3].map(f64::from_bits);
        let out = rank_shared_lead_pairs(pts(tiny),1.0).unwrap();
        assert!(out.pairs.iter().all(|p|p.suppression_s==Some([Some(0.0),Some(tiny[0])])));
        assert_eq!(out.best_pairs,vec![[1,2]]);
    }

    #[test]
    fn checks_product_exactly_even_when_f64_product_rounds_to_one() {
        let above_one=f64::from_bits(1.0_f64.to_bits()+1);
        let slightly_below=f64::from_bits(1.0_f64.to_bits()-2);
        // (1 + 2^-52)(1 - 2^-52) = 1 - 2^-104: admissible, though native
        // multiplication rounds to 1. One ULP above the pole is not admitted.
        assert_eq!(above_one*slightly_below,1.0);
        let above_pole=f64::from_bits(slightly_below.to_bits()+1);
        let out=rank_shared_lead_pairs(pts([slightly_below,slightly_below,above_pole]),above_one).unwrap();
        assert_eq!(out.best_pairs,vec![[0,1]]);
        assert_eq!(out.pairs[1].status,PairEligibility::ReferencePole);
        assert!(out.pairs[0].pair_s.unwrap().iter().all(Option::is_some));
    }

    #[test]
    fn overflow_in_output_is_not_domain_failure_or_infinite_input() {
        let out=rank_shared_lead_pairs(pts([f64::MAX;3]),0.0).unwrap();
        assert_eq!(out.pairs[0].pair_s,Some([Some(f64::MAX),None]));
        assert_eq!(out.pairs[0].status,PairEligibility::Admitted);
        assert_eq!(out.pairs[0].suppression_s,Some([Some(0.0);2]));
    }

    #[test]
    fn malformed_bounds_error_even_with_missing_neighbors() {
        for ab in [[1.0,0.5],[f64::NAN,1.0],[0.1,f64::INFINITY]] {
            assert!(rank_shared_lead_pairs([None,None,Some(ab)],0.0).is_err());
        }
        for r in [-1.0,f64::NAN,f64::INFINITY] {
            assert!(rank_shared_lead_pairs([None;3], r).is_err());
        }
    }
}
