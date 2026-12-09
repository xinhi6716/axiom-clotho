//! Predict a previously unseen eighth drawn square at a second, nonzero,
//! independently attained current density. All sizes share a qualified path,
//! state, branch, length unit and terminal-voltage reference. Calibration and
//! query voltages must be exact observations, not midpoints of noisy readings.
//!
//! The conditional family is
//! V(L,J) = P_J(L) + β J² (L+a)^4 + κ J³ (L+a)^6,
//! where each density has its own arbitrary cubic P_J, and a=2δ is the
//! additive *side* shift, not the single-edge displacement δ. For positive
//! effective sides I=J(L+a)². Neither the sign of β or κ nor a particular
//! microscopic interpretation is imposed. Seven arbitrary point values fit
//! a sextic: the calibration alone does not verify this family.
//!
//! Let c4,c5,c6 be the top coefficients in *drawn* L at J0. Then
//! c6=κJ0³, c5=6ac6, c4=βJ0²+15a²c6. Four query source voltages identify
//! their own cubic after removing the transferred high terms. A perfectly flat
//! κ leaves a unidentified, but not the held voltage. A finite independently
//! qualified side-shift prior is mandatory: a nearly flat c6 cannot safely
//! be divided under uncertainty. No epsilon threshold classifies an exact c6.
//! Exact binary64 point inputs are interpreted as dyadic rationals; rounded
//! display neighbors are not themselves possible predictions unless equal.

use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;

/// IDs identify the shared series of source and held geometries, not the
/// individual physical devices. Matching strings cannot establish metrology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DensityContext {
    pub cohort_id: String,
    pub plane_id: String,
    pub branch_id: String,
    pub state_id: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityTransferRead {
    /// Positive drawn (not effective) side, in a common length unit.
    pub side: f64,
    /// Independently attained signed density; never infer from nominal area.
    pub attained_density: f64,
    /// Closed hard terminal-voltage band, in volts. Non-singletons cause HOLD.
    pub voltage: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensityTransferStatus {
    ForecastIdentified,
    ForecastFlatOffsetUnidentified,
    HoldUnqualified,
    HoldReferenceMismatch,
    HoldDensityRegistration,
    HoldNoOffsetPrior,
    HoldVoltageUncertainty,
    IncompatibleHighOrder,
    IncompatibleOffset,
}

impl DensityTransferStatus {
    pub fn as_str(self) -> &'static str {
        use DensityTransferStatus::*;
        match self {
            ForecastIdentified => "forecast_identified",
            ForecastFlatOffsetUnidentified => "forecast_flat_offset_unidentified",
            HoldUnqualified => "hold_unqualified",
            HoldReferenceMismatch => "hold_reference_mismatch",
            HoldDensityRegistration => "hold_density_registration",
            HoldNoOffsetPrior => "hold_no_offset_prior",
            HoldVoltageUncertainty => "hold_voltage_uncertainty",
            IncompatibleHighOrder => "incompatible_high_order",
            IncompatibleOffset => "incompatible_offset",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DensityTransferForecast {
    pub status: DensityTransferStatus,
    voltage: Option<Rat>,
    offset: Option<Rat>,
    beta: Option<Rat>,
    kappa: Option<Rat>,
}

impl DensityTransferForecast {
    fn empty(status: DensityTransferStatus) -> Self {
        Self { status, voltage: None, offset: None, beta: None, kappa: None }
    }

    /// Adjacent binary64 neighbors of the exact conditional voltage. An absent
    /// outer neighbor means binary64 overflow, not an infinite physical value.
    pub fn voltage(&self) -> Option<[Option<f64>; 2]> {
        self.voltage.as_ref().map(Rat::bracket)
    }
    /// Side shift a=2δ identified by the calibration; absent for flat κ.
    pub fn offset(&self) -> Option<[Option<f64>; 2]> {
        self.offset.as_ref().map(Rat::bracket)
    }
    pub fn beta(&self) -> Option<[Option<f64>; 2]> {
        self.beta.as_ref().map(Rat::bracket)
    }
    pub fn kappa(&self) -> Option<[Option<f64>; 2]> {
        self.kappa.as_ref().map(Rat::bracket)
    }
    /// Post-issuance test of whether an independently supplied closed held
    /// observation contains the exact predicted point, not a display neighbor.
    /// The caller must bind held identity, side, density, and units to issuance.
    pub fn overlaps(&self, observed: [f64; 2]) -> Result<Option<bool>, String> {
        check_band(observed)?;
        Ok(self.voltage.as_ref().map(|v|
            &Rat::from_f64(observed[0]) <= v && v <= &Rat::from_f64(observed[1])))
    }
}

fn check_band(v: [f64; 2]) -> Result<(), String> {
    if v[0].is_finite() && v[1].is_finite() && v[0] <= v[1] { Ok(()) }
    else { Err("expected a finite ordered closed interval".into()) }
}

fn zero() -> Rat { Rat::from_i64(0) }
fn sq(x: &Rat) -> Rat { x.mul(x) }
fn cube(x: &Rat) -> Rat { sq(x).mul(x) }

fn valid_id(s: &str) -> bool {
    !s.is_empty() && s == s.trim() && !s.chars().any(char::is_control)
}

/// Retain only the top three Newton coefficients. In the monomial basis,
/// c5=d5−d6 e1(x0..x5) and c4=d4−d5 e1(x0..x4)+d6 e2(x0..x5).
fn top_coefficients(x: &[Rat; 7], mut dd: [Rat; 7]) -> [Rat; 3] {
    let mut d = [zero(), zero(), zero()];
    for order in 1..=6 {
        for i in 0..(7 - order) {
            dd[i] = dd[i+1].sub(&dd[i]).div(&x[i+order].sub(&x[i]));
        }
        if order >= 4 { d[order-4] = dd[0].clone(); }
    }
    let mut e1 = zero();
    let mut e2 = zero();
    for xi in &x[..6] {
        e2 = e2.add(&e1.mul(xi));
        e1 = e1.add(xi);
    }
    let e1_first_five = e1.sub(&x[5]);
    [
        d[0].sub(&d[1].mul(&e1_first_five)).add(&d[2].mul(&e2)),
        d[1].sub(&d[2].mul(&e1)),
        d[2].clone(),
    ]
}

fn high(c: &[Rat; 3], x: &Rat) -> Rat {
    sq(&sq(x)).mul(&c[0].add(&x.mul(&c[1].add(&x.mul(&c[2])))))
}

/// The four cardinal weights multiply only query-source residuals. No
/// coefficient of the cubic fitted at J0 is transported to the query density.
fn predict(query: &[DensityTransferRead; 4], held: &Rat, high_coefs: &[Rat; 3]) -> Rat {
    let x = query.map(|r| Rat::from_f64(r.side));
    let mut pred = high(high_coefs, held);
    for i in 0..4 {
        let mut weight = Rat::from_i64(1);
        for j in 0..4 {
            if j != i {
                weight = weight.mul(&held.sub(&x[j])).div(&x[i].sub(&x[j]));
            }
        }
        let resid = Rat::from_f64(query[i].voltage[0]).sub(&high(high_coefs, &x[i]));
        pred = pred.add(&weight.mul(&resid));
    }
    pred
}

/// Calibration uses seven *distinct* drawn sizes at J0. Query uses four of
/// those same sizes at a distinct J* of the same polarity, with a genuinely
/// new held side. Input order is immaterial. The finite prior is in the same
/// length unit and bounds a=2δ, not δ. `qualified` attests independently
/// attained density and qualified applicability of the model, registration,
/// state, units, reference plane and prior over all issued coordinates. The
/// function cannot verify physical lineage, aliasing, or law validity itself.
///
/// A malformed, duplicated or held-bearing source design is an input error.
/// Unqualified, differently registered or uncertain observations produce no
/// finite answer. A contradictory exact calibration is distinct from HOLD.
#[allow(clippy::too_many_arguments)]
pub fn transfer_seven_square_density(
    cal_context: &DensityContext,
    query_context: &DensityContext,
    held_context: &DensityContext,
    calibration: &[DensityTransferRead; 7],
    query: &[DensityTransferRead; 4],
    held_side: f64,
    held_density: f64,
    offset_prior: Option<[f64; 2]>,
    qualified: bool,
) -> Result<DensityTransferForecast, String> {
    use DensityTransferStatus::*;
    let no = |s| Ok(DensityTransferForecast::empty(s));
    for c in [cal_context, query_context, held_context] {
        if [&c.cohort_id, &c.plane_id, &c.branch_id, &c.state_id]
            .iter().any(|s| !valid_id(s)) {
            return Err("cohort, plane, branch and state require nonempty canonical IDs".into());
        }
    }
    if !held_side.is_finite() || held_side <= 0.0 || !held_density.is_finite() {
        return Err("invalid held side or density".into());
    }
    if let Some(b) = offset_prior { check_band(b)?; }
    for roster in [calibration.as_slice(), query.as_slice()] {
        for (i, r) in roster.iter().enumerate() {
            check_band(r.voltage)?;
            if !r.side.is_finite() || r.side <= 0.0 || !r.attained_density.is_finite() {
                return Err("source side must be positive finite and density finite".into());
            }
            if r.side == held_side || roster[..i].iter().any(|p| p.side == r.side) {
                return Err("duplicate source side or held side present among sources".into());
            }
        }
    }
    if query.iter().any(|r| !calibration.iter().any(|c| c.side == r.side)) {
        return Err("query sources must be four distinct members of the seven-size calibration".into());
    }
    if !qualified { return no(HoldUnqualified); }
    if cal_context != query_context || cal_context != held_context {
        return no(HoldReferenceMismatch);
    }
    let j0 = calibration[0].attained_density;
    if j0 == 0.0 || held_density == 0.0 || j0 == held_density
        || j0.is_sign_negative() != held_density.is_sign_negative()
        || calibration.iter().any(|s| s.attained_density != j0)
        || query.iter().any(|s| s.attained_density != held_density) {
        return no(HoldDensityRegistration);
    }
    let Some(prior) = offset_prior else { return no(HoldNoOffsetPrior); };
    if calibration.iter().chain(query).any(|s| s.voltage[0] != s.voltage[1]) {
        return no(HoldVoltageUncertainty);
    }
    let x = calibration.map(|r| Rat::from_f64(r.side));
    let target = Rat::from_f64(held_side);
    let min_side = x.iter().chain(std::iter::once(&target)).min().unwrap();
    let prior = prior.map(Rat::from_f64);
    if min_side.add(&prior[1]).sign() != Ordering::Greater {
        return no(IncompatibleOffset);
    }
    let [c4, c5, c6] = top_coefficients(&x, calibration.map(|r| Rat::from_f64(r.voltage[0])));
    let j0 = Rat::from_f64(j0);
    let j = Rat::from_f64(held_density);
    let kappa = c6.div(&cube(&j0));
    let (status, offset, beta, a2_15) = if c6.sign() == Ordering::Equal {
        if c5.sign() != Ordering::Equal { return no(IncompatibleHighOrder); }
        // Choosing a would be arbitrary. Its quartic translation contributes
        // only terms of degree <=3, fitted anew at J*. The physical prior
        // already has at least one feasible positive effective geometry.
        (ForecastFlatOffsetUnidentified, None, c4.div(&sq(&j0)), zero())
    } else {
        let a = c5.div(&Rat::from_i64(6).mul(&c6));
        if a < prior[0] || a > prior[1] || min_side.add(&a).sign() != Ordering::Greater {
            return no(IncompatibleOffset);
        }
        let factor = Rat::from_i64(15).mul(&sq(&a));
        let b = c4.sub(&factor.mul(&c6)).div(&sq(&j0));
        (ForecastIdentified, Some(a), b, factor)
    };
    let new_c6 = kappa.mul(&cube(&j));
    let new_c5 = offset.as_ref().map_or_else(zero, |a| Rat::from_i64(6).mul(a).mul(&new_c6));
    let new_c4 = beta.mul(&sq(&j)).add(&a2_15.mul(&new_c6));
    let v = predict(query, &target, &[new_c4, new_c5, new_c6]);
    Ok(DensityTransferForecast {
        status, voltage: Some(v), offset, beta: Some(beta), kappa: Some(kappa),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use DensityTransferStatus::*;

    fn ctx() -> DensityContext {
        DensityContext {
            cohort_id: "common-series".into(), plane_id: "qualified-terminal-V".into(),
            branch_id: "out".into(), state_id: "registered-state".into(),
        }
    }
    const SIDES: [f64; 7] = [1., 2., 3., 4., 5., 6., 7.];
    fn read(side: f64, density: f64, v: f64) -> DensityTransferRead {
        DensityTransferRead { side, attained_density: density, voltage: [v; 2] }
    }
    fn panels(f: impl Fn(f64) -> f64, g: impl Fn(f64) -> f64, j0: f64, j: f64)
        -> ([DensityTransferRead; 7], [DensityTransferRead; 4]) {
        (SIDES.map(|x| read(x, j0, f(x))), [1., 2., 4., 7.].map(|x| read(x, j, g(x))))
    }
    fn issue(cal: &[DensityTransferRead; 7], query: &[DensityTransferRead; 4],
        held: f64, prior: Option<[f64; 2]>) -> DensityTransferForecast {
        let c = ctx();
        transfer_seven_square_density(&c, &c, &c, cal, query, held,
            query[0].attained_density, prior, true).unwrap()
    }
    fn bracket(v: f64) -> Option<[Option<f64>; 2]> { Some([Some(v); 2]) }

    #[test]
    fn independent_cubic_and_signed_density_transfer() {
        // Dyadic operations stay exactly representable in this panel. The
        // nuisance differs between the two densities; it need not even have
        // the same sign. True query voltage is generated outside the solver.
        for (a, b, k, j0, j) in [
            (0.25_f64, -0.125_f64, 0.03125_f64, -1.5_f64, -0.75_f64),
            (-0.5, 0.25, -0.0625, 0.5, 1.0),
            (0.5, 0., 0.0625, 1.0, 2.0),
        ] {
            let f = |x: f64| 17. - 2.*x*x + 3.*x.powi(3)
                + b*j0.powi(2)*(x+a).powi(4)+k*j0.powi(3)*(x+a).powi(6);
            let g = |x: f64| -3. + 4.*x - 12.*x.powi(3)
                + b*j.powi(2)*(x+a).powi(4)+k*j.powi(3)*(x+a).powi(6);
            let (mut cal, mut query) = panels(f, g, j0, j);
            for _ in 0..7 {
                let p = issue(&cal, &query, 3.5, Some([-0.5, 0.5]));
                assert_eq!(p.status, ForecastIdentified);
                assert_eq!(p.offset(), bracket(a));
                assert_eq!(p.beta(), bracket(b));
                assert_eq!(p.kappa(), bracket(k));
                assert_eq!(p.voltage(), bracket(g(3.5)));
                assert_eq!(p.overlaps([g(3.5); 2]), Ok(Some(true)));
                assert_eq!(p.overlaps([g(3.5)+0.125; 2]), Ok(Some(false)));
                cal.rotate_left(1); query.rotate_right(1);
            }
        }
    }

    #[test]
    fn flat_sextic_keeps_absolute_prediction_and_offset_unidentified() {
        let a = -0.25_f64;
        let b = -0.125_f64;
        let g = |x: f64| x - 7. + 8.*x.powi(3) + 4.*b*(x+a).powi(4);
        let (cal, q) = panels(|x| 15. + b*(x+a).powi(4), g, -1., -2.);
        let p = issue(&cal, &q, 0.625, Some([-3., 0.]));
        assert_eq!(p.status, ForecastFlatOffsetUnidentified);
        assert_eq!(p.offset(), None);
        assert_eq!(p.kappa(), bracket(0.));
        assert_eq!(p.beta(), bracket(b));
        assert_eq!(p.voltage(), bracket(g(0.625)));
        assert_eq!(issue(&cal,&q,0.625,Some([-3.,-0.625])).status, IncompatibleOffset);
        assert_eq!(issue(&cal,&q,0.625,None).status, HoldNoOffsetPrior);
    }

    #[test]
    fn rejects_pure_fifth_and_rules_out_unbounded_near_flat_offset() {
        let (cal, q) = panels(|x| x.powi(5), |_| 0., 1., 2.);
        assert_eq!(issue(&cal,&q,8.,Some([-1.,1.])).status, IncompatibleHighOrder);
        let eps = 2_f64.powi(-14);
        let (near, _) = panels(|x| eps*x.powi(5)+eps.powi(3)*x.powi(6), |_| 0., 1., 2.);
        let p = issue(&near,&q,8.,Some([-0.5,0.5]));
        assert_eq!(p.status, IncompatibleOffset);
        assert_eq!(p.overlaps([-f64::MAX, f64::MAX]), Ok(None));
        // A nonzero, however tiny, c6 with an admissible shift stays nonzero.
        let k = 2_f64.powi(-1000);
        let (tiny, four) = panels(|x| k*x.powi(6),|x| 8.*k*x.powi(6),1.,2.);
        let t = issue(&tiny,&four,8.,Some([0.,0.]));
        assert_eq!(t.status, ForecastIdentified);
        assert_eq!(t.kappa(), bracket(k));
        assert_eq!(t.voltage(), bracket(8.*k*8_f64.powi(6)));
    }

    #[test]
    fn one_exact_prediction_not_two_binary64_endpoints() {
        let (cal, q) = panels(|x| x.powi(6)+2.*x.powi(5)+x.powi(4), |_| 0., 1., 2.);
        let p = issue(&cal,&q,7.5,Some([0.,1.]));
        let third = Rat::from_i64(1).div(&Rat::from_i64(3));
        assert_eq!(p.offset(), Some(third.bracket()));
        assert_eq!(p.beta(), Some(Rat::from_i64(-2).mul(&third).bracket()));
        let [a, b] = p.voltage().unwrap().map(Option::unwrap);
        assert!(b > a);
        assert_eq!(p.overlaps([a,b]),Ok(Some(true)));
        assert_eq!(p.overlaps([a,a]),Ok(Some(false)));
        assert_eq!(p.overlaps([b,b]),Ok(Some(false)));
        assert!(p.overlaps([a, f64::INFINITY]).is_err());
    }

    #[test]
    fn near_size_extremes_do_not_turn_rounded_values_into_zeros() {
        // Arithmetic on L^6 can overflow even when the input panel is all
        // zero and the final exact V is zero. Do not compute powers in f64.
        let s = 2_f64.powi(980);
        let cal = SIDES.map(|x| read(s*x, 1., 0.));
        let q = [1.,2.,4.,7.].map(|x| read(s*x, 2., 0.));
        assert_eq!(issue(&cal,&q,8.*s,Some([0.,0.])).voltage(), bracket(0.));
    }

    #[test]
    fn uncertainty_registration_and_paths_never_convert_to_matches() {
        let (mut cal, mut q) = panels(|x| x.powi(6), |x| 8.*x.powi(6),1.,2.);
        let prior=Some([0.,0.]); let c=ctx();
        let direct = |p: &DensityContext, t: &DensityContext, j, ok| {
            transfer_seven_square_density(&c,p,t,&cal,&q,8.,j,prior,ok).unwrap().status
        };
        assert_eq!(direct(&c,&c,2.,false),HoldUnqualified);
        for changed in 0..4 {
            let mut other=ctx();
            match changed {0 => other.cohort_id.push('2'),1 => other.plane_id.push('2'),
                2 => other.branch_id.push('2'),_ => other.state_id.push('2')}
            assert_eq!(direct(&other,&c,2.,true), HoldReferenceMismatch);
            assert_eq!(direct(&c,&other,2.,true), HoldReferenceMismatch);
        }
        for j in [0., -2., 1., 0.5] { assert_eq!(direct(&c,&c,j,true), HoldDensityRegistration); }
        cal[4].attained_density=0.5;
        assert_eq!(issue(&cal,&q,8.,prior).status, HoldDensityRegistration);
        cal[4].attained_density=1.; q[3].voltage[0]-=0.5;
        assert_eq!(issue(&cal,&q,8.,prior).status, HoldVoltageUncertainty);
        q[3].voltage[0]=q[3].voltage[1]; cal[2].voltage[1]+=0.5;
        assert_eq!(issue(&cal,&q,8.,prior).status, HoldVoltageUncertainty);
        cal[2].voltage[1]=cal[2].voltage[0]; q[2].attained_density=-2.;
        assert_eq!(issue(&cal,&q,8.,prior).status, HoldDensityRegistration);
    }

    #[test]
    fn no_held_or_duplicate_sources_and_no_malformed_values() {
        let (cal,q) = panels(|x| x, |x| x, 1., 2.);
        let c=ctx();
        let is_err=|c:&DensityContext, a:&[_;7], b:&[_;4], held, prior| {
            transfer_seven_square_density(c,c,c,a,b,held,2.,prior,true).is_err()
        };
        let prior=Some([0.,0.]); let mut a=cal; let mut b=q;
        assert!(is_err(&c,&cal,&q,3.,prior));
        a[5]=a[2]; assert!(is_err(&c,&a,&q,8.,prior));
        b[1]=b[0]; assert!(is_err(&c,&cal,&b,8.,prior));
        b=q; b[1].side=1.5; assert!(is_err(&c,&cal,&b,8.,prior));
        a=cal; a[0].voltage=[2.,-1.]; assert!(is_err(&c,&a,&q,8.,prior));
        a=cal; a[0].attained_density=f64::NAN; assert!(is_err(&c,&a,&q,8.,prior));
        assert!(is_err(&c,&cal,&q,-1.,prior));
        let mut bad=ctx(); bad.plane_id=" ".into(); assert!(is_err(&bad,&cal,&q,8.,prior));
        assert!(is_err(&c,&cal,&q,8.,Some([1.,0.])));
    }
}
