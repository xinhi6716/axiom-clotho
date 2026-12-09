//! Two-bias necessary condition for a common rectangular lithographic offset.
//!
//! At each operating point use three *single* coupons: X=4×4, Y=2×8, Z=2×6.
//! For a shared isotropic miter offset δ, area density j and edge density k,
//! with fixed geometry units, X−Z = 4j and Y−X = 4(jδ+k). A constant
//! readout gain multiplies both contrasts; a geometry-independent additive
//! term, including a common per-island leakage, cancels. j, k, gain and
//! additive term may vary between the two operating points. Compare only
//! qualified same-state/sense-plane currents *within* each operating point.
//!
//! If k vanishes at both points, the two contrast vectors must be collinear.
//! Their determinant is 16(j₁k₂−j₂k₁) before gains; this function computes
//! its tight range directly in raw readout units. A strict sign excludes the
//! stipulated joint zero-edge family, not every physical pure-area explanation.
//! A zero determinant can also occur with nonzero proportional k/j. Nothing
//! here certifies the actual offset, identifies an edge sign, or fits a device.
use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CrossBiasStatus {
    StrictPositive,
    StrictNegative,
    /// The determinant can attain zero. This is not a model-fit certificate.
    ZeroCompatible,
    MissingReadings,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CrossBiasProjection {
    pub status: CrossBiasStatus,
    /// Outward enclosure in A². Outer None means incomplete input. Inner
    /// None means outward overflow, negative on the left or positive on the right.
    pub determinant_a2: Option<[Option<f64>; 2]>,
    /// Attaining raw corner masks for the exact min and max, before rounding.
    /// Bit 0..5 selects the upper endpoint of X1,Y1,Z1,X2,Y2,Z2 respectively.
    /// For ties, return the first attaining mask in increasing unsigned order.
    pub extremizer_masks: Option<[u8; 2]>,
    pub missing_ordinals: Vec<usize>,
}

fn contrasts(b: &[[Z; 2]; 3]) -> [(Z, Z); 8] {
    std::array::from_fn(|i| {
        let x = &b[0][i & 1];
        let y = &b[1][(i >> 1) & 1];
        let z = &b[2][(i >> 2) & 1];
        (x.sub(z), y.sub(x))
    })
}

/// Independent closed current boxes in A. Each row is X,Y,Z at one operating
/// point. Reuse each X in both contrasts: do not replace the four derived
/// contrasts by independent intervals. The determinant is affine in each
/// *raw* coordinate individually, so its extrema occur at the 64 vertices.
/// The continuous image of the box also contains all intermediate values.
/// If the supplied boxes enclose a more constrained joint error set, the
/// result is only an outer range for that set and need not be attainable there.
/// No division, implied lithography range, or density sign restriction is used.
pub fn project_cross_bias_edge(
    readings_a: [[Option<[f64; 2]>; 3]; 2],
) -> Result<CrossBiasProjection, String> {
    let mut missing = Vec::new();
    for (i, r) in readings_a.iter().flatten().enumerate() {
        match r {
            None => missing.push(i),
            Some([lo, hi]) if !lo.is_finite() || !hi.is_finite() || lo > hi => {
                return Err(format!("invalid cross-bias current interval at ordinal {i}"));
            }
            _ => {}
        }
    }
    if !missing.is_empty() {
        return Ok(CrossBiasProjection {
            status: CrossBiasStatus::MissingReadings,
            determinant_a2: None,
            extremizer_masks: None,
            missing_ordinals: missing,
        });
    }

    let [one, two] = readings_a.map(|row| {
        let raw = row.map(|r| r.expect("validated complete packet").map(Z::lattice));
        contrasts(&raw)
    });
    let eval = |mask: u8| {
        let (a, b) = &one[usize::from(mask & 7)];
        let (c, d) = &two[usize::from(mask >> 3)];
        a.mul(d).sub(&c.mul(b))
    };
    let mut lo = eval(0);
    let mut hi = lo.clone();
    let mut masks = [0, 0];
    for mask in 1_u8..64 {
        let e = eval(mask);
        if e.cmp(&lo) == Ordering::Less {
            lo = e;
            masks[0] = mask;
        } else if e.cmp(&hi) == Ordering::Greater {
            hi = e;
            masks[1] = mask;
        }
    }
    let zero = Z::default();
    let status = if lo.cmp(&zero) == Ordering::Greater {
        CrossBiasStatus::StrictPositive
    } else if hi.cmp(&zero) == Ordering::Less {
        CrossBiasStatus::StrictNegative
    } else {
        CrossBiasStatus::ZeroCompatible
    };
    // Numerators are on the squared (2^-2148) lattice, whereas outward_ratio
    // converts quotients in units of 2^-1074. Round exactly once per output.
    let den = Z::lattice(1.);
    Ok(CrossBiasProjection {
        status,
        determinant_a2: Some([outward_ratio(&lo, &den, true), outward_ratio(&hi, &den, false)]),
        extremizer_masks: Some(masks),
        missing_ordinals: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use CrossBiasStatus::*;

    fn dots(a: [f64; 3], b: [f64; 3]) -> [[Option<[f64; 2]>; 3]; 2] {
        [a, b].map(|r| r.map(|x| Some([x; 2])))
    }
    fn projected(a: [f64; 3], b: [f64; 3]) -> CrossBiasProjection {
        project_cross_bias_edge(dots(a,b)).unwrap()
    }
    fn box_around(a: [f64; 3], b: [f64; 3], eta: f64)
        -> [[Option<[f64; 2]>; 3]; 2] {
        [a, b].map(|r| r.map(|v| Some([v-eta,v+eta])))
    }

    #[test]
    fn frozen_two_bias_noise_threshold_and_signed_common_gain() {
        let p = projected([25.,27.,21.], [43.6,46.,35.6]);
        assert_eq!(p.status, StrictNegative);
        let literal = 4. * (46_f64 - 43.6) - 8. * 2.;
        assert_eq!(p.determinant_a2, Some([Some(literal); 2]));

        // Multiply rational decimal readouts by 205 so all centers, the
        // centered hard radius 205*(8/41)=40, and the equality are exact.
        let a = [5125.,5535.,4305.]; let b = [8938.,9430.,7298.];
        let q = |e| project_cross_bias_edge(box_around(a,b,e)).unwrap();
        let h = |c: CrossBiasProjection| c.determinant_a2.unwrap()[1].unwrap();
        assert_eq!(q(39.).status, StrictNegative);
        assert_eq!(q(40.).status, ZeroCompatible);
        assert_eq!(h(q(40.)), 0.);
        assert!(h(q(41.)) > 0.);

        let a = [3.,10.,-2.]; let b = [-2.,4.,3.];
        let raw = projected(a,b);
        let scaled = projected(a.map(|v| v*2.-38.), b.map(|v| v*4.+17.));
        let e = raw.determinant_a2.unwrap()[0].unwrap();
        assert_eq!((raw.status, scaled.status), (StrictPositive,StrictPositive));
        assert_eq!(scaled.determinant_a2,Some([Some(8.*e);2]));
        assert_eq!(projected(b,a).determinant_a2,Some([Some(-e);2]));
        // Merely negating one row changes sign but not rejection of zero.
        assert_eq!(projected(a,b.map(|x|-x)).status,StrictNegative);
    }

    #[test]
    fn shared_x_can_make_independent_contrasts_wrongly_inconclusive() {
        let mut v=dots([0.,1.,0.],[1.,0.,0.]);
        v[0][0]=Some([0.,2.]);
        // E = -X1-(1-X1) = -1. Treating the two copies independently
        // would give [-3,1] and spuriously admit zero.
        let q = project_cross_bias_edge(v).unwrap();
        assert_eq!(q.determinant_a2,Some([Some(-1.);2]));
        assert_eq!(q.status,StrictNegative);
        assert_eq!(q.extremizer_masks,Some([0,0]));
    }

    #[test]
    fn true_zero_edge_and_proportional_nonzero_edge_alias() {
        // Z/X/Y from j*A+q*P+b among single islands. The effective common
        // offset q/j is indistinguishable from a genuine edge k/j=constant.
        fn row(j:f64,q:f64,b:f64)->[f64;3] {
            [16.*j+16.*q+b,16.*j+20.*q+b,12.*j+16.*q+b]
        }
        for d in [-0.5,0.,0.25,1.] {
            for (j1,j2) in [(1.,2.),(-2.,1.),(0.,1.)] {
                let r1=row(j1,j1*d,5.); let r2=row(j2,j2*d,-7.);
                assert_eq!(projected(r1,r2).status,ZeroCompatible);
                assert_eq!(projected(r1,r2).determinant_a2,Some([Some(0.);2]));
            }
        }
        // Two zero area contrasts but two nonzero perimeter contrasts:
        // determinant zero alone does not imply any finite common delta.
        assert_eq!(projected([0.,1.,0.],[0.,2.,0.]).status,ZeroCompatible);
        // A changing lithographic bias or geometry-specific nuisance can
        // also create nonzero E: do not assign its sign to an edge coefficient.
        assert_eq!(projected(row(1.,0.,0.),row(1.,1.,0.)).status,StrictPositive);
    }

    #[test]
    fn underflow_overflow_and_cancellation_never_change_zero_decision() {
        let s=f64::from_bits(1);
        let q=projected([s,s,0.],[0.,s,0.]);
        assert_eq!(q.status,StrictPositive);
        assert_eq!(q.determinant_a2,Some([Some(0.),Some(s)]));
        let n=projected([0.,s,0.],[s,s,0.]);
        assert_eq!(n.status,StrictNegative);
        assert_eq!(n.determinant_a2,Some([Some(-s),Some(0.)]));
        let m=f64::MAX;
        let big=projected([m,m,-m],[-m,m,-m]);
        assert_eq!(big.status,StrictPositive);
        assert_eq!(big.determinant_a2,Some([Some(m),None]));
        let cancel=projected([m,-m,-m],[m,-m,-m]);
        assert_eq!(cancel.status,ZeroCompatible);
        assert_eq!(cancel.determinant_a2,Some([Some(0.);2]));
    }

    #[test]
    fn raw_corner_witnesses_match_independent_integer_lattice_oracle() {
        fn code(p: [i32; 6]) -> i32 {
            // Expanded alternating 3×3 determinant; not the implementation's
            // product of two pairwise differences.
            let [x,y,z,xx,yy,zz]=p;
            x*yy-y*xx + y*zz-z*yy + z*xx-x*zz
        }
        let mut rng=0x8972_7a6c_u32;
        let mut next=||{rng=rng.wrapping_mul(1664525).wrapping_add(1013904223); rng>>12};
        for _ in 0..160 {
            let b: [[i32;2];6]=std::array::from_fn(|_|{
                let low=(next()%23) as i32-11;
                [low, low+(next()%3) as i32]
            });
            let mut lo=i32::MAX; let mut hi=i32::MIN;
            // Includes all face interiors and integer grid points in each box.
            let n=b.iter().map(|r|r[1]-r[0]+1).product::<i32>();
            for ix in 0..n {
                let mut k=ix;
                let p=std::array::from_fn(|j| {
                    let len=b[j][1]-b[j][0]+1; let x=b[j][0]+k%len; k/=len; x
                });
                let e=code(p); lo=lo.min(e); hi=hi.max(e);
            }
            let bands=std::array::from_fn(|i|{
                std::array::from_fn(|j|Some(b[3*i+j].map(f64::from)))
            });
            let r=project_cross_bias_edge(bands).unwrap();
            assert_eq!(r.determinant_a2,Some([Some(f64::from(lo)),Some(f64::from(hi))]));
            let corners=r.extremizer_masks.unwrap().map(|mask|{
                code(std::array::from_fn(|j|b[j][usize::from(mask>>j & 1)]))
            });
            assert_eq!(corners,[lo,hi]);
        }
    }

    #[test]
    fn missing_roster_does_not_hide_invalid_present_bounds() {
        let mut v=dots([0.;3],[1.;3]);
        v[0][1]=None; v[1][2]=None;
        let r=project_cross_bias_edge(v).unwrap();
        assert_eq!(r.status,MissingReadings);
        assert_eq!(r.missing_ordinals,vec![1,5]);
        assert!(r.determinant_a2.is_none() && r.extremizer_masks.is_none());
        for bad in [[2.,1.],[f64::NAN,1.],[0.,f64::INFINITY]] {
            v[1][0]=Some(bad);
            assert!(project_cross_bias_edge(v).is_err());
        }
    }
}
