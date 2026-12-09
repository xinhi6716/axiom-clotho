//! Predict voltage at a withheld square side, or a signed contrast of two
//! withheld sides, at one independently matched actual density, branch and state.
//! The five drawn sizes must be equally spaced. We bound only the *oscillation*
//! D = ess sup f''' - ess inf f''' over the entire side span (or a certified
//! upper bound on D). A common cubic coefficient is completely unknown. Every
//! f with Lipschitz second derivative is allowed if it obeys this global bound.
//! D is not a local curvature estimate, and cannot be inferred from three or
//! four source ordinates: a single free cubic can interpolate any four.
//!
//! Write h for the positive spacing and C = V0 - 4 V1 + 6 V2 - 4 V3 + V4.
//! The **entire** five-value feasible set is |C| <= (2/3) D h³. In unit
//! coordinates the third-order Peano kernel is sum_i c_i (i-t)_+² / 2.
//! It is nonpositive up to t=2 and nonnegative thereafter; its four signed
//! segment integrals are -1/6, -1/2, 1/2, 1/6. The unknown common level of
//! f''' cancels and each sign has mass 2/3. Under scaling, the mass gains h³.
//! Conversely, for any proposed five values inside the strip, take
//! u = 3 C / (2 h³) and g(x) = u (x-x2)_+³ / 6. Subtracting g leaves five
//! values with zero fourth difference, hence one cubic matches all five.
//! Adding it back leaves the oscillation |u|, establishing sufficiency and
//! attainment for the stated class (not necessarily for continuous f''').
//!
//! Three observed sizes bound one contrast, not either missing voltage
//! individually: an arbitrary multiple of the cubic vanishing on the three
//! observed sizes moves either missing voltage while preserving this contrast.
//! Four observed sizes instead bound the absolute voltage of the missing size.
//! These are sharp closed identification intervals, not confidence intervals.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

const COEFF: [i32; 5] = [1, -4, 6, -4, 1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmoothFiveMode { Absolute, JointContrast }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmoothFiveStatus {
    Projected,
    UnqualifiedDensity,
    UnqualifiedOscillation,
}

/// For each exact endpoint, its adjacent binary64 neighbors. None is possible
/// on the outward side of an overflowing endpoint; the exact value stays finite.
#[derive(Clone, Debug, PartialEq)]
pub struct SmoothFiveBand {
    pub lower: [Option<f64>; 2],
    pub upper: [Option<f64>; 2],
}

#[derive(Clone, Debug)]
struct Band { lo: Rat, hi: Rat }

impl Band {
    fn parse(x: [f64; 2]) -> Result<Self, String> {
        if !x[0].is_finite() || !x[1].is_finite() || x[0] > x[1] {
            return Err("voltage bounds must be finite, ordered, and closed".into());
        }
        Ok(Self { lo: Rat::from_f64(x[0]), hi: Rat::from_f64(x[1]) })
    }

    fn zero() -> Self {
        let z = Rat::from_i64(0);
        Self { lo: z.clone(), hi: z }
    }

    fn display(&self) -> SmoothFiveBand {
        SmoothFiveBand { lower: self.lo.bracket(), upper: self.hi.bracket() }
    }

    fn add_scaled(&mut self, w: &Rat, b: &Self) {
        let (a, z) = if w.sign() == Ordering::Less { (&b.hi, &b.lo) } else { (&b.lo, &b.hi) };
        self.lo = self.lo.add(&w.mul(a));
        self.hi = self.hi.add(&w.mul(z));
    }
}

#[derive(Clone, Debug)]
pub struct SmoothFiveForecast {
    pub status: SmoothFiveStatus,
    pub mode: SmoothFiveMode,
    /// Ascending indices into the five issued square sizes, not external IDs.
    pub held_indices: Vec<usize>,
    /// Primitive signed integer coefficients of the issued quantity in the
    /// held-index order. The first coefficient is positive (one for Absolute).
    pub held_weights: Vec<i32>,
    pub quantity_v: Option<SmoothFiveBand>,
    /// Directed binary64 neighbors of B = (2/3) D h³, the unnormalized budget.
    pub fourth_difference_budget_v: Option<[Option<f64>; 2]>,
    /// B divided by the absolute normalization of the reported signed contrast.
    pub model_radius_v: Option<[Option<f64>; 2]>,
    /// Error amplification if *each* training voltage radius is one unit.
    pub uniform_source_voltage_gain: Option<[Option<f64>; 2]>,
    pub individual_marginals_unbounded: bool,
    scoring_weights: Vec<i32>,
    exact_quantity: Option<Band>,
}

impl SmoothFiveForecast {
    /// Score the simultaneous held-box observations in the original issued
    /// order. A single common function must allow the whole packet. The
    /// contrast is compared in exact arithmetic; rounded display neighbors,
    /// marginal overlap, and subsequently modified display fields do not count.
    pub fn score_held_bands(&self, held: &[[f64; 2]]) -> Result<Option<bool>, String> {
        if held.len() != self.scoring_weights.len() {
            return Err("one observed interval per issued held side, in issued order, is required".into());
        }
        let mut observed = Band::zero();
        for (&w, &x) in self.scoring_weights.iter().zip(held) {
            observed.add_scaled(&Rat::from_i64(i64::from(w)), &Band::parse(x)?);
        }
        Ok(self.exact_quantity.as_ref().map(|b| b.lo <= observed.hi && observed.lo <= b.hi))
    }
}

fn gcd(mut a: i32, mut b: i32) -> i32 {
    while b != 0 { let r = a % b; a = b; b = r; }
    a
}

/// A missing source slot means that physical size is held. At least three
/// sizes and at most four may supply training readings. Only one signed
/// actual-density coordinate is used, and no voltage from a held size enters.
/// Independent hard source bounds define a Cartesian box; correlations that
/// might further shrink the projection are not inferred. An absolute prior
/// on f''' is a different, potentially narrower model and is not silently used.
pub fn forecast_square_five_smooth(
    sides: [f64; 5],
    actual_density: f64,
    source_voltage_v: [Option<[f64; 2]>; 5],
    third_derivative_oscillation: Option<f64>,
    matched_density_branch_qualified: bool,
    independent_oscillation_qualified: bool,
) -> Result<SmoothFiveForecast, String> {
    if !actual_density.is_finite() {
        return Err("signed actual density must be finite".into());
    }
    if sides.iter().any(|&x| !x.is_finite() || x <= 0.0)
            || sides.windows(2).any(|s| s[0] >= s[1]) {
        return Err("five drawn square sides must be finite, positive, and strictly ascending".into());
    }
    let x = sides.map(Rat::from_f64);
    let h = x[1].sub(&x[0]);
    if x.windows(2).skip(1).any(|s| s[1].sub(&s[0]) != h) {
        return Err("the five square sides must be equally spaced exactly in the stated length unit".into());
    }
    if let Some(d) = third_derivative_oscillation {
        if !d.is_finite() || d < 0.0 {
            return Err("the global third-derivative oscillation limit must be finite and nonnegative".into());
        }
    }
    let source: Vec<_> = source_voltage_v.into_iter()
        .map(|v| v.map(Band::parse).transpose()).collect::<Result<_,_>>()?;
    let held: Vec<usize> = (0..5).filter(|&i| source[i].is_none()).collect();
    let mode = match held.len() {
        1 => SmoothFiveMode::Absolute,
        2 => SmoothFiveMode::JointContrast,
        _ => return Err("withhold exactly one or two of the five drawn sizes".into()),
    };
    let norm = held.iter().fold(0, |g, &i| gcd(g, COEFF[i].abs())) * COEFF[held[0]].signum();
    let weights: Vec<_> = held.iter().map(|&i| COEFF[i] / norm).collect();
    let status = if !matched_density_branch_qualified { SmoothFiveStatus::UnqualifiedDensity }
        else if third_derivative_oscillation.is_none() || !independent_oscillation_qualified {
            SmoothFiveStatus::UnqualifiedOscillation
        } else { SmoothFiveStatus::Projected };
    let mut f = SmoothFiveForecast {
        status, mode, held_indices: held, scoring_weights: weights.clone(), held_weights: weights,
        quantity_v: None, fourth_difference_budget_v: None, model_radius_v: None,
        uniform_source_voltage_gain: None, individual_marginals_unbounded: false, exact_quantity: None,
    };
    let Some(d) = third_derivative_oscillation else { return Ok(f); };
    if status != SmoothFiveStatus::Projected { return Ok(f); }
    let b = Rat::from_i64(2).mul(&Rat::from_f64(d)).mul(&h).mul(&h).mul(&h).div(&Rat::from_i64(3));
    let magnitude = Rat::from_i64(i64::from(norm.abs()));
    let normalization = Rat::from_i64(i64::from(norm));
    let radius = b.div(&magnitude);
    let mut support = Band { lo: Rat::from_i64(0).sub(&radius), hi: radius.clone() };
    let mut total_abs = 0_i64;
    for (i, src) in source.iter().enumerate() {
        if let Some(v) = src {
            total_abs += i64::from(COEFF[i].abs());
            let w = Rat::from_i64(-i64::from(COEFF[i])).div(&normalization);
            support.add_scaled(&w, v);
        }
    }
    f.fourth_difference_budget_v = Some(b.bracket());
    f.model_radius_v = Some(radius.bracket());
    f.uniform_source_voltage_gain = Some(Rat::from_i64(total_abs).div(&magnitude).bracket());
    f.quantity_v = Some(support.display());
    f.exact_quantity = Some(support);
    f.individual_marginals_unbounded = mode == SmoothFiveMode::JointContrast;
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(x: f64) -> [Option<f64>; 2] { [Some(x); 2] }
    fn p(x: f64) -> Option<[f64; 2]> { Some([x; 2]) }
    fn run(y: [Option<[f64;2]>;5], d: f64) -> SmoothFiveForecast {
        forecast_square_five_smooth([2.,3.,4.,5.,6.], -2., y, Some(d), true, true).unwrap()
    }

    #[test]
    fn paired_observation_bounded_while_either_absolute_voltage_stays_free() {
        let mut f = run([p(0.),p(0.),None,None,p(0.)],12.);
        assert_eq!(f.mode,SmoothFiveMode::JointContrast);
        assert_eq!((&f.held_indices,&f.held_weights),(&vec![2,3],&vec![3,-2]));
        assert!(f.individual_marginals_unbounded);
        let q=f.quantity_v.as_ref().unwrap();
        assert_eq!((q.lower,q.upper),(ep(-4.),ep(4.)));
        assert_eq!(f.fourth_difference_budget_v,Some(ep(8.)));
        // The witness may have an arbitrarily large common cubic component.
        for t in [-1048576.,0.,1048576.] {
            assert_eq!(f.score_held_bands(&[[-4.*t;2],[-6.*t;2]]).unwrap(),Some(true));
        }
        // Both are individually possible but their combination is not.
        assert_eq!(f.score_held_bands(&[[4.,4.],[-6.,-6.]]).unwrap(),Some(false));
        assert_eq!(f.score_held_bands(&[[2.;2],[1.;2]]).unwrap(),Some(true));
        // Closed equality vs an adjacent representable voltage just outside.
        assert_eq!(f.score_held_bands(&[[f64::from_bits(2.0_f64.to_bits()+1);2],[1.;2]]).unwrap(),Some(false));
        f.held_weights[0]=0; f.quantity_v=None; f.held_indices.clear();
        assert_eq!(f.score_held_bands(&[[4.;2],[-6.;2]]).unwrap(),Some(false));
    }

    #[test]
    fn absolute_four_source_noise_gain_depends_on_which_square_is_held() {
        let y=[Some([-1.,1.]);5];
        for i in 0..5 {
            let mut train=y; train[i]=None;
            let f=run(train,9.);
            assert_eq!(f.mode,SmoothFiveMode::Absolute);
            assert_eq!(f.held_weights,vec![1]);
            assert!(!f.individual_marginals_unbounded);
            let n=Rat::from_i64(i64::from(COEFF[i].abs()));
            let gain=Rat::from_i64(16-i64::from(COEFF[i].abs())).div(&n);
            assert_eq!(f.uniform_source_voltage_gain,Some(gain.bracket()));
            let rad=Rat::from_i64(6).div(&n);
            assert_eq!(f.model_radius_v,Some(rad.bracket()));
            assert_eq!(f.quantity_v.as_ref().unwrap().upper,gain.add(&rad).bracket());
        }
        let f=run([p(0.),p(0.),None,p(0.),p(0.)],3.);
        // The exact endpoint is 1/3, not its directed display neighbors.
        let hi=Rat::from_i64(1).div(&Rat::from_i64(3)).bracket();
        assert_eq!(f.quantity_v.as_ref().unwrap().upper,hi);
        assert_eq!(f.score_held_bands(&[[hi[1].unwrap();2]]).unwrap(),Some(false));
        assert_eq!(f.score_held_bands(&[[hi[0].unwrap();2]]).unwrap(),Some(true));
    }

    #[test]
    fn all_masks_recover_arbitrary_cubic_and_the_nonpolynomial_sharp_witness() {
        let coeffs=[[2.,-3.,1.,-4.],[-21.,4.,2.,0.],[3.,-1.,2.,256.]];
        for cm in coeffs {
            for jump in [-6.,0.,6.] {
                let sides=[2.,3.,4.,5.,6.];
                let y=sides.map(|x:f64| cm[0]+cm[1]*x+cm[2]*x*x+cm[3]*x*x*x
                        +(jump/6.)*(x-4.).max(0.).powi(3));
                // Jump is the full derivative oscillation. The fourth
                // difference of the hinge reaches the appropriate endpoint.
                let c: f64=COEFF.iter().zip(y).map(|(c,v)| f64::from(*c)*v).sum();
                assert_eq!(c,(2./3.)*jump);
                for mask in 1u32..32 {
                    if !(1..=2).contains(&mask.count_ones()) { continue; }
                    let f=run(std::array::from_fn(|i|(mask&(1<<i)==0).then_some([y[i];2])),jump.abs());
                    let held: Vec<_>=f.held_indices.iter().map(|&i|[y[i];2]).collect();
                    assert_eq!(f.score_held_bands(&held).unwrap(),Some(true));
                    let value: f64=f.held_weights.iter().zip(&held).map(|(w,v)|f64::from(*w)*v[0]).sum();
                    let q=f.quantity_v.as_ref().unwrap();
                    assert!(q.lower==ep(value)||q.upper==ep(value));
                    if jump != 0. {
                        let mut x=held;
                        let norm_sign=COEFF[f.held_indices[0]].signum() as f64;
                        x[0][0]+=jump.signum()*norm_sign;
                        x[0][1]=x[0][0];
                        assert_eq!(f.score_held_bands(&x).unwrap(),Some(false));
                    }
                }
            }
        }
    }

    #[test]
    fn hard_box_extrema_use_the_same_shared_polynomial_not_intersection_of_marginals() {
        let boxes = [[-2.,3.],[1.,2.],[-1.,4.],[0.,6.],[2.,5.]];
        for mask in 1u32..32 {
            if !(1..=2).contains(&mask.count_ones()) { continue; }
            for shift in [-20.,0.,17.] {
                let y=std::array::from_fn(|i| if mask&(1<<i)==0 {Some(boxes[i])} else {None});
                let f=run(y,1.5);
                let observed:Vec<_>=f.held_indices.iter().map(|&i|[boxes[i][0]+shift,boxes[i][1]+shift]).collect();
                let mut lo=f64::INFINITY;
                let mut hi=f64::NEG_INFINITY;
                for vertex in 0..32 {
                    let v: f64=(0..5).map(|i| {
                        let z=boxes[i][(vertex>>i)&1] + if mask&(1<<i)!=0 {shift} else {0.};
                        f64::from(COEFF[i])*z
                    }).sum();
                    lo=lo.min(v); hi=hi.max(v);
                }
                // h=1, D=1.5 -> B=1.
                assert_eq!(f.score_held_bands(&observed).unwrap(), Some(lo<=1. && hi>=-1.));
            }
        }
    }

    #[test]
    fn scaling_side_units_and_calibration_together_preserves_voltage_support() {
        let y=[Some([1.,2.]),None,p(-1.),p(2.),None];
        let first=run(y,12.);
        for scale in [0.25_f64,2.,1024.] {
            let sides=[2.,3.,4.,5.,6.].map(|l|l*scale+16.);
            let f=forecast_square_five_smooth(sides,-2.,y,Some(12./scale.powi(3)),true,true).unwrap();
            assert_eq!(f.quantity_v,first.quantity_v);
            assert_eq!(f.fourth_difference_budget_v,first.fourth_difference_budget_v);
        }
    }

    #[test]
    fn reject_unqualified_calibration_nonuniform_sizes_and_malformed_observations() {
        let s=[1.,2.,3.,4.,5.];
        let y=[None,p(1.),p(3.),p(4.),None];
        let opts=|d,a,b|forecast_square_five_smooth(s,0.,y,d,a,b).unwrap();
        for (d,a,b,status) in [(None,true,true,SmoothFiveStatus::UnqualifiedOscillation),
                (Some(0.),true,false,SmoothFiveStatus::UnqualifiedOscillation),
                (Some(0.),false,true,SmoothFiveStatus::UnqualifiedDensity)] {
            let f=opts(d,a,b);
            assert_eq!(f.status,status);
            assert!(f.quantity_v.is_none()&&!f.individual_marginals_unbounded);
            assert_eq!(f.score_held_bands(&[[0.,0.];2]).unwrap(),None);
            assert!(f.score_held_bands(&[[0.,0.]]).is_err());
            assert!(f.score_held_bands(&[[1.,-1.],[0.,0.]]).is_err());
        }
        let check=|s,j,y,d|forecast_square_five_smooth(s,j,y,d,false,false).is_err();
        for bad in [[2.,1.,3.,4.,5.],[1.,2.,3.,4.,4.],[0.,1.,2.,3.,4.],
                [1.,2.,3.,4.,f64::NAN],[1.,2.,3.,4.,f64::from_bits(5.0f64.to_bits()+1)]] {
            assert!(check(bad,1.,y,None));
        }
        for bad in [Some(f64::NAN),Some(f64::INFINITY),Some(-1.)] { assert!(check(s,1.,y,bad)); }
        assert!(check(s,f64::NAN,y,None));
        assert!(check(s,1.,[None;5],None));
        assert!(check(s,1.,[p(1.);5],None));
        assert!(check(s,1.,[None,p(1.),p(2.),p(3.),Some([2.,1.])],None));
    }

    #[test]
    fn directed_overflow_is_not_a_claim_of_mathematically_unbounded_absolute_voltage() {
        let z=2.0_f64.powi(600);
        let sides=[z,2.*z,3.*z,4.*z,5.*z];
        let f=forecast_square_five_smooth(sides,1.,[p(0.),p(0.),None,p(0.),p(0.)],Some(1.),true,true).unwrap();
        let q=f.quantity_v.as_ref().unwrap();
        assert_eq!(q.lower,[None,Some(-f64::MAX)]);
        assert_eq!(q.upper,[Some(f64::MAX),None]);
        assert!(!f.individual_marginals_unbounded);
        assert_eq!(f.score_held_bands(&[[f64::MAX;2]]).unwrap(),Some(true));
    }
}
