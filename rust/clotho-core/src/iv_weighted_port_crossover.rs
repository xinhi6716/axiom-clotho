//! Exact scheduled weighting of a two-port A/B crossover.
//!
//! Order: (A,P1), (B,P1), (B,P2), (A,P2). Let h1=t1-t0, h2=t3-t2.
//! The two signed within-port differences have common linear drift terms
//! -s*h1 and +s*h2. Positive weights α=h2/(h1+h2), β=h1/(h1+h2)
//! cancel those terms and any *fixed* additive offset on each port.
//! The estimand is α*d1+β*d2, not generally the equal-port mean. This
//! algebra does not verify the additive model, equal slopes, immutable
//! contacts, correct units/port assignment, or absence of read disturbance.

use crate::iv_affine_coupon_projection::{outward_ratio, Z};
use std::cmp::Ordering;

/// Positive outer durations of four finite, strictly increasing binary64
/// timestamps, held exactly in units of 2^-1074. The middle gap need not
/// equal either outer gap. Shifts, positive rescalings or middle-gap changes
/// are compatible only to the extent the *supplied* durations stay proportional.
#[derive(Clone, Debug)]
pub struct WeightedSchedule {
    h1: Z,
    h2: Z,
    den: Z,
}

impl WeightedSchedule {
    pub fn new(times: [f64; 4]) -> Result<Self, String> {
        if !times.iter().all(|t| t.is_finite()) || times.windows(2).any(|p| p[0] >= p[1]) {
            return Err("weighted crossover timestamps must be finite and strictly increasing".into());
        }
        let t = times.map(Z::lattice);
        let h1 = t[1].sub(&t[0]);
        let h2 = t[3].sub(&t[2]);
        let den = h1.add(&h2);
        Ok(Self { h1, h2, den })
    }

    /// Compare the exact ratios of the supplied dyadic timestamps, not a
    /// rounded weight, a rounded timestamp difference, or a tolerance.
    pub fn same_weights(&self, other: &Self) -> bool {
        self.h2.mul(&other.h1).cmp(&other.h2.mul(&self.h1)) == Ordering::Equal
    }

    /// Tight directed binary64 bounds for [α,β], each given as [lo,hi].
    /// These numbers are for display; use `same_weights` for compatibility.
    pub fn weight_bounds(&self) -> [[f64; 2]; 2] {
        let one = Z::lattice(1.0);
        [&self.h2, &self.h1].map(|h| {
            let n = h.mul(&one);
            [true,false].map(|lower| outward_ratio(&n, &self.den, lower)
                .expect("positive weights are bounded by one"))
        })
    }

    // Only the final quotient is rounded. Intermediate differences, sums,
    // products and cross-products of finite inputs can exceed f64::MAX.
    fn numerator(&self, d1: &Z, d2: &Z) -> Z {
        self.h2.mul(d1).add(&self.h1.mul(d2))
    }
}

/// Combine pre-existing **signed** current-contrast boxes [P1,P2] and a
/// post-combination additive residue bound (amperes). For each finite side
/// the result is a tight directed rounding over the supplied boxes, not
/// necessarily over the original physical feasible set: the boxes can be
/// outer approximations, and dependencies between ports may be discarded.
/// None in a lower/upper input wing means unbounded on that side and is never
/// substituted with zero. Output None can also indicate binary64 overflow.
pub fn weighted_port_contrast(
    schedule: &WeightedSchedule,
    ports: [[Option<f64>; 2]; 2],
    residue_a: [Option<f64>; 2],
) -> Result<[Option<f64>; 2], String> {
    for (i, w) in ports.iter().chain(std::iter::once(&residue_a)).enumerate() {
        if !w.iter().flatten().all(|v| v.is_finite())
            || matches!(*w,[Some(lo),Some(hi)] if lo>hi)
        {
            return Err(format!("invalid weighted contrast bounds (0=P1, 1=P2, 2=residue): {i}"));
        }
    }
    let wing = |k: usize| {
        let n = schedule.numerator(&Z::lattice(ports[0][k]?), &Z::lattice(ports[1][k]?));
        let n = n.add(&schedule.den.mul(&Z::lattice(residue_a[k]?)));
        outward_ratio(&n, &schedule.den, k == 0)
    };
    Ok([wing(0), wing(1)])
}

/// Observed α*(A1-B1)+β*(A2-B2) over four independently bounded current
/// readings in acquisition order. Does not estimate the slope, subtract a
/// guessed offset, assume the two port contrasts are equal, or add a model
/// residue to the observation. Missing *rows* belong to the caller's HOLD
/// path and cannot be represented as complete readings here.
pub fn weighted_port_observation(
    schedule: &WeightedSchedule,
    raw_a: [[f64; 2]; 4],
) -> Result<[Option<f64>; 2], String> {
    for (i,[lo,hi]) in raw_a.iter().enumerate() {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(format!("invalid weighted crossover reading at ordinal {i}"));
        }
    }
    let wing = |k: usize| {
        let d1 = Z::lattice(raw_a[0][k]).sub(&Z::lattice(raw_a[1][1-k]));
        let d2 = Z::lattice(raw_a[3][k]).sub(&Z::lattice(raw_a[2][1-k]));
        outward_ratio(&schedule.numerator(&d1, &d2), &schedule.den, k == 0)
    };
    Ok([wing(0), wing(1)])
}

#[cfg(test)]
mod tests {
    use super::*;
    type W = [Option<f64>;2];
    fn w(lo:f64, hi:f64) -> W { [Some(lo),Some(hi)] }
    fn p(x:f64) -> W { [Some(x);2] }
    fn sched(t:[f64;4]) -> WeightedSchedule { WeightedSchedule::new(t).unwrap() }
    fn obs(s:&WeightedSchedule, y:[f64;4]) -> W {
        weighted_port_observation(s, y.map(|x| [x;2])).unwrap()
    }
    fn contrast(s:&WeightedSchedule, d1:f64, d2:f64, r:f64) -> W {
        weighted_port_contrast(s,[p(d1),p(d2)],p(r)).unwrap()
    }
    fn up(x:f64) -> f64 {
        if x == 0. { f64::from_bits(1) }
        else { f64::from_bits(if x>0. {x.to_bits()+1} else {x.to_bits()-1}) }
    }
    fn down(x:f64) -> f64 { -up(-x) }

    #[test]
    fn common_affine_drift_and_fixed_port_offsets_cancel_but_independent_slopes_do_not() {
        let t = [-2.,0.,1.,7.];
        let s = sched(t);
        assert_eq!(s.weight_bounds(),[[0.75;2],[0.25;2]]);
        // Distinct physical contrasts +12 and -4, not averaged to +4.
        let baseline = [17.,5.,-6.,-10.];
        for slope in [-9.,0.,32.] {
            for (p1,p2) in [(-300.,2000.),(0.,0.),(32.,-100.)] {
                let readings=std::array::from_fn(|i| baseline[i]+slope*t[i]+if i<2 {p1} else {p2});
                assert_eq!(obs(&s,readings),p(8.));
            }
        }
        let unbalanced=std::array::from_fn(|i| baseline[i]+t[i]*if i<2 {1.} else {3.});
        assert_eq!(obs(&s,unbalanced),p(11.));
        assert_eq!(contrast(&s,12.,-4.,0.),p(8.));
    }

    #[test]
    fn schedule_replay_exactly_tests_ratios_even_when_both_display_boxes_match() {
        let s=sched([-2.,0.,1.,7.]);
        assert!(s.same_weights(&sched([-30.,-26.,100.,112.])));
        assert!(!s.same_weights(&sched([-30.,-26.,100.,up(112.)])));
        let m=f64::MAX;
        let q=f64::from_bits(1);
        let a=sched([-m,-q,0.,m]);
        let b=sched([-m,-2.*q,0.,m]);
        assert_eq!(a.weight_bounds(),b.weight_bounds());
        assert_eq!(a.weight_bounds(),[[0.5,up(0.5)],[down(0.5),0.5]]);
        assert!(!a.same_weights(&b) && !b.same_weights(&a));
        assert!(a.same_weights(&a));
        // The second *individual gap* overflows binary64, not just the sum.
        let huge=sched([-m,-m/2.,-m/4.,m]);
        assert!(huge.same_weights(&sched([-4.,-2.,-1.,4.])));
    }

    #[test]
    fn bound_arithmetic_handles_extreme_cancellation_underflow_and_range_overflow() {
        let q=f64::from_bits(1);
        let m=f64::MAX;
        let s=sched([-m,-q,q,m]);
        assert_eq!(s.weight_bounds(),[[0.5;2];2]);
        assert_eq!(obs(&s,[m,-m,m,-m]),p(0.));
        assert_eq!(obs(&s,[m,-m,-m,m]),[Some(m),None]);
        assert_eq!(obs(&s,[-m,m,m,-m]),[None,Some(-m)]);
        assert_eq!(contrast(&s,m,-m,q),p(q));
        assert_eq!(contrast(&s,q,0.,0.),w(0.,q));
        assert_eq!(contrast(&s,-q,0.,0.),w(-q,0.));
        assert_eq!(contrast(&s,m,m,m),[Some(m),None]);
        assert_eq!(contrast(&s,-m,-m,-m),[None,Some(-m)]);
        let extreme=sched([0.,q,2.*q,m]);
        assert_eq!(extreme.weight_bounds(),[[down(1.),1.],[0.,q]]);
        assert_eq!(obs(&extreme,[m,m,-m,-m]),p(0.));
        assert_eq!(contrast(&extreme,1.,0.,0.),w(down(1.),1.));
    }

    #[test]
    fn boxes_widen_and_residue_is_added_after_weighting() {
        let s=sched([-2.,0.,1.,3.]); // h1=h2=2
        let raw=[[8.,11.],[4.,7.],[-3.,-2.],[5.,8.]];
        assert_eq!(weighted_port_observation(&s,raw).unwrap(),w(4.,9.));
        assert_eq!(weighted_port_contrast(&s,[w(1.,7.),w(7.,11.)],w(-2.,9.)).unwrap(),w(2.,18.));
        for k in 0..2 {
            for idx in 0..3 {
                let mut boxes=[p(1.);3];
                boxes[idx][k]=None;
                let result=weighted_port_contrast(&s,[boxes[0],boxes[1]],boxes[2]).unwrap();
                assert_eq!(result[k],None);
                assert_eq!(result[1-k],Some(2.));
            }
        }
        assert_eq!(weighted_port_contrast(&s,[[None,None];2],p(99.)).unwrap(),[None,None]);
    }

    #[test]
    fn bad_present_evidence_is_not_hidden_by_an_open_wing() {
        for t in [[0.,1.,1.,3.],[0.,1.,3.,2.],[-0.,0.,1.,2.],[f64::NEG_INFINITY,1.,2.,3.],[0.,1.,2.,f64::NAN]] {
            assert!(WeightedSchedule::new(t).is_err());
        }
        let s=sched([0.,1.,2.,3.]);
        for bad in [[1.,0.],[0.,f64::INFINITY],[f64::NAN,0.]] {
            for i in 0..4 {
                let mut q=[[0.,1.];4];
                q[i]=bad;
                assert!(weighted_port_observation(&s,q).is_err());
            }
            for i in 0..3 {
                let mut b=[[None,None];3];
                b[i]=bad.map(Some);
                assert!(weighted_port_contrast(&s,[b[0],b[1]],b[2]).is_err());
            }
        }
    }

    // Independent i128 reference for small rationals. Binary64 rounding of
    // num/den is not itself used to decide which side a candidate lies on.
    fn cmp_small(x:f64, n:i64, d:i64) -> Ordering {
        assert!((1..=64).contains(&d) && n.abs()<4096 && x.abs()<4096.);
        if x == 0. || n == 0 || x.signum() != (n as f64).signum() {
            return x.partial_cmp(&(n as f64 / d as f64)).unwrap();
        }
        if x.abs()<1./128. { return 0.cmp(&n); }
        let b=x.abs().to_bits();
        let m=i128::from((b&((1u64<<52)-1)) | (1u64<<52));
        let k=1075-((b>>52)&0x7ff);
        ((if x<0. {-m} else {m})*i128::from(d)).cmp(&(i128::from(n)<<k))
    }
    fn tight(range:W, lo:i64, hi:i64, den:i64) {
        let (a,b)=(range[0].unwrap(),range[1].unwrap());
        assert_ne!(cmp_small(a,lo,den),Ordering::Greater);
        assert_eq!(cmp_small(up(a),lo,den),Ordering::Greater);
        assert_ne!(cmp_small(b,hi,den),Ordering::Less);
        assert_eq!(cmp_small(down(b),hi,den),Ordering::Less);
    }
    #[test]
    fn integer_corner_oracle_for_signed_observation_and_prediction_boxes() {
        for h1 in 1..=4_i64 { for h2 in 1..=5_i64 {
            let s=sched([-7,-7+h1,3,3+h2].map(|x| x as f64));
            let den=h1+h2;
            for i in -6..=6_i64 {
                let corners=[[i-1,i],[-i-2,-i+1],[3*i-2,3*i+4],[-5,-3]];
                let mut lo=i64::MAX;
                let mut hi=i64::MIN;
                for mask in 0..16 {
                    let at=|j:usize| corners[j][(mask>>j)&1_usize];
                    let n=h2*(at(0)-at(1))+h1*(at(3)-at(2));
                    lo=lo.min(n); hi=hi.max(n);
                }
                let raw=corners.map(|p| p.map(|x| x as f64));
                tight(weighted_port_observation(&s,raw).unwrap(),lo,hi,den);
                let ports=[corners[0],corners[1]];
                let res=[-3,2];
                let predicted=weighted_port_contrast(&s,ports.map(|v|v.map(|x|Some(x as f64))),res.map(|x|Some(x as f64))).unwrap();
                tight(predicted,h2*ports[0][0]+h1*ports[1][0]-3*den,
                    h2*ports[0][1]+h1*ports[1][1]+2*den,den);
            }
        }}
    }
}
