//! Propagate the actual exposure laws of four voltage reads instead of
//! replacing a read by its centroid. For an additive, common time drift d
//! with absolutely continuous d' and bounded d'', the signed nuisance is
//! a sum of an offset, the initial slope times the first moment, and
//! integral K(u)d''(u)du, K(u)=sum_j w_j E[(T_j-u)_+]. No current or
//! nonlinear lead correction is integrated by this module: generally
//! E[r I+k I^3] != r E[I]+k E[I]^3. No state, gain or plane calibration,
//! current-to-voltage mapping, or clock accuracy is inferred here.
//!
//! For atomic exposure, K is piecewise linear; exact rational roots split
//! positive and negative triangles. Choosing the extremal allowed d'' a.e.
//! on each sign region attains either drift endpoint. For ordered ABBA
//! supports, the balanced outer distribution dominates the middle one in
//! convex order: K is nonnegative at and outside the two inner support
//! extremes, and is concave between the end of window 0 and the start of
//! window 3 (only negative interior masses). Its integral is the signed
//! second moment divided by two, NOT generally so for overlapping outers.
//! Exact aggregate support+mean bounds use Var(T) <= (m-l)(h-m); the minimum
//! and maximum are attained by an atom at m and a mixture of endpoints.
//! Shape uncertainty is independent across slots in this second calculation.
//!
//! An issue-time raw-voltage band additionally needs already-achieved prefix
//! averages, a fourth aperture guaranteed in advance and a separately
//! justified joint band on the drift-free voltage contrast. It is an outer
//! prediction, not a claim that fixed prefix values permit every trajectory
//! in the four-read unconditional contrast support, or a silicon result.
//!
//! Synthetic issue-time replay (time in seconds, voltage in volts):
//! ```
//! use clotho_core::iv_read_order_finite_aperture::{
//!     atomic_drift, Atom, Drift, Forecast, ObservedBand, Qualifications,
//! };
//! let exposures = [1.0, 2.0, 6.0, 7.0].map(|time| [Atom { time, mass: 1.0 }]);
//! let qualified = Qualifications {
//!     matched_state_and_sense_plane: true, exposures_valid: true,
//!     additive_drift_bound_valid: true,
//! };
//! let audit = atomic_drift(std::array::from_fn(|i| &exposures[i][..]),
//!     [1., -1., -1., 1.], Drift { initial_slope: None, curvature: [-1., 1.] },
//!     qualified).unwrap();
//! // At t=6, the third exposure has finished. The ideal contrast here is
//! // supplied independently as 10 V, not estimated using the hidden read.
//! let Forecast::Outer(prediction) = audit.issue_held_voltage(
//!     6., [2., 4., 3.], [10., 10.], true).unwrap() else { panic!() };
//! assert_eq!(prediction.endpoints(), [[Some(10.); 2], [Some(20.); 2]]);
//! // Only now reveal the observed hard band.
//! assert_eq!(prediction.relation([20.5, 21.]).unwrap(), ObservedBand::Disjoint);
//! ```
use crate::iv_forest_rational::Rat;
use std::cmp::Ordering;
use std::collections::BTreeMap;

fn z() -> Rat { Rat::from_i64(0) }
fn i(x: i64) -> Rat { Rat::from_i64(x) }
fn f(x: f64) -> Rat { Rat::from_f64(x) }
fn neg(x: &Rat) -> Rat { z().sub(x) }
fn half(x: &Rat) -> Rat { x.div(&i(2)) }

/// Every finite f64 input denotes exactly its IEEE value; for a result
/// endpoint the two adjacent displays enclose that endpoint (None = display
/// overflow on that side, never used to represent an unbounded model).
pub type Display = [Option<f64>; 2];

#[derive(Clone, Copy, Debug)]
pub struct Qualifications {
    /// Order-invariant state or matched independent resets, achieved voltage
    /// sense plane/setting and the same qualified additive drift sequence.
    pub matched_state_and_sense_plane: bool,
    /// True even at issue time only for measured prefix exposure and a
    /// guaranteed held exposure (durations, shapes/weights, common clock).
    pub exposures_valid: bool,
    /// Valid additive drift class; other errors are absent or independently
    /// included in the drift-free contrast bound before making a forecast.
    pub additive_drift_bound_valid: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Drift {
    /// Derivative at earliest support time. None = unrestricted.
    pub initial_slope: Option<[f64; 2]>,
    /// Almost-everywhere lower and upper bounds in voltage/time^2.
    pub curvature: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct ExactBand(Rat, Rat);
impl ExactBand {
    pub fn endpoints(&self) -> [Display; 2] { [self.0.bracket(), self.1.bracket()] }
    /// Compare a subsequently measured hard band in the SAME units/plane.
    /// Rounded display brackets do not turn an exact exclusion into a tie.
    pub fn relation(&self, observed: [f64; 2]) -> Result<ObservedBand, String> {
        let (l, h) = bound(observed)?;
        Ok(if h < self.0 || self.1 < l { ObservedBand::Disjoint }
            else if self.0 <= l && h <= self.1 { ObservedBand::Contained }
            else { ObservedBand::Partial })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservedBand { Disjoint, Contained, Partial }

#[derive(Clone, Copy, Debug)]
pub struct Atom {
    pub time: f64,
    /// Nonnegative count, quadrature weight, or mass. Renormalized *within*
    /// each read exactly; a zero mass is not part of its support.
    pub mass: f64,
}

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    /// All probability laws on the stated closed support with the given
    /// mean; uppers and lowers are sharp over independently variable laws.
    Unknown,
    /// A continuous uniform aperture (or a point if the endpoints coincide).
    Uniform,
    /// An independently certified central second moment, not a sample fit.
    KnownVariance(f64),
}
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub support: [f64; 2],
    pub mean: f64,
    pub shape: Shape,
}

#[derive(Clone, Debug)]
pub struct FiniteSupport {
    pub drift_voltage: ExactBand,
    /// For each admitted law, integral |K| in time^2 units. Single value
    /// for fixed atomic exposure, possibly an interval across unknown shapes.
    pub absolute_kernel_area: ExactBand,
    /// Signed integral K, retained to diagnose cancellation.
    pub signed_kernel_area: ExactBand,
    weights: [Rat; 4],
    prefix_end: Rat,
    held_start: Rat,
}
#[derive(Clone, Debug)]
pub enum Audit {
    Finite(FiniteSupport),
    Unbounded(&'static str),
    Hold(&'static str),
}
#[derive(Clone, Debug)]
pub enum Forecast {
    Outer(ExactBand),
    Hold(&'static str),
}
impl Audit {
    /// Select a frozen four-term ideal-contrast band (volts for dimensionless
    /// weights). Prefix entries are the three completed raw voltage averages,
    /// never fitted substitutes. No held voltage is used to create this band.
    /// End of prefix may equal issue time; held start must strictly follow it.
    pub fn issue_held_voltage(
        &self, issue_time: f64, prefix_voltage: [f64; 3],
        ideal_contrast: [f64; 2], independent_ideal_contrast: bool,
    ) -> Result<Forecast, String> {
        let (a, b) = bound(ideal_contrast)?;
        if !issue_time.is_finite() || !prefix_voltage.iter().all(|v| v.is_finite()) {
            return Err("issue time and achieved prefix voltages must be finite".into());
        }
        let support = match self {
            Self::Hold(reason) | Self::Unbounded(reason) => return Ok(Forecast::Hold(reason)),
            Self::Finite(s) => s,
        };
        if !independent_ideal_contrast { return Ok(Forecast::Hold("no independent ideal contrast bound")); }
        let held_w = &support.weights[3];
        if held_w == &z() { return Ok(Forecast::Hold("zero held contrast weight")); }
        let now = f(issue_time);
        if support.prefix_end > now || now >= support.held_start {
            return Ok(Forecast::Hold("issue must follow completed prefix and precede held exposure"));
        }
        let known = (0..3).fold(z(), |s, j| s.add(&support.weights[j].mul(&f(prefix_voltage[j]))));
        let x = a.add(&support.drift_voltage.0).sub(&known).div(held_w);
        let y = b.add(&support.drift_voltage.1).sub(&known).div(held_w);
        let band = if x <= y { ExactBand(x, y) } else { ExactBand(y, x) };
        Ok(Forecast::Outer(band))
    }
}

fn bound(v: [f64; 2]) -> Result<(Rat, Rat), String> {
    if !v.iter().all(|x| x.is_finite()) || v[0] > v[1] {
        return Err("require ordered finite lower and upper bounds".into());
    }
    Ok((f(v[0]), f(v[1])))
}
fn ready(q: Qualifications) -> Option<&'static str> {
    if !q.matched_state_and_sense_plane { Some("matched state and achieved sense plane not established") }
    else if !q.exposures_valid { Some("exposure laws or common clock not qualified") }
    else if !q.additive_drift_bound_valid { Some("additive drift class not qualified") }
    else { None }
}
fn products(a: &Rat, b: &Rat, c: &Rat, d: &Rat) -> ExactBand {
    let v = [a.mul(c), a.mul(d), b.mul(c), b.mul(d)];
    ExactBand(v.iter().min().unwrap().clone(), v.iter().max().unwrap().clone())
}
fn piece(h: &Rat, left: &Rat, right: &Rat, pos: &mut Rat, minus: &mut Rat) {
    // minus stores the *magnitude* of the negative area. Opposite signs:
    // crossing distance from left = h*|left|/(|left|+|right|).
    if left.sign() != Ordering::Less && right.sign() != Ordering::Less {
        *pos = pos.add(&half(&h.mul(&left.add(right))));
    } else if left.sign() != Ordering::Greater && right.sign() != Ordering::Greater {
        *minus = minus.sub(&half(&h.mul(&left.add(right))));
    } else {
        let (p, n) = if left > right { (left.clone(), neg(right)) } else { (right.clone(), neg(left)) };
        let factor = half(&h.div(&p.add(&n)));
        *pos = pos.add(&factor.mul(&p).mul(&p));
        *minus = minus.add(&factor.mul(&n).mul(&n));
    }
}

/// Fixed, actually sampled atomic exposure, not an unverified quadrature
/// approximation to an analog integrator. Distinct reads can overlap; this
/// does not automatically make the fourth read a prospective prediction.
pub fn atomic_drift(
    windows: [&[Atom]; 4], weights: [f64; 4], d: Drift, q: Qualifications,
) -> Result<Audit, String> {
    let (c0, c1) = bound(d.curvature)?;
    let slope = d.initial_slope.map(bound).transpose()?;
    if !weights.iter().all(|x| x.is_finite()) || weights.iter().all(|x| *x == 0.) {
        return Err("require finite nontrivial contrast weights".into());
    }
    let weights = weights.map(f);
    let mut masses = BTreeMap::<Rat, Rat>::new();
    let mut spans = Vec::with_capacity(4);
    for (j, xs) in windows.iter().enumerate() {
        if xs.len() > 256 { return Ok(Audit::Hold("maximum 256 atomic entries per aperture")); }
        if xs.is_empty() || xs.iter().any(|x| !x.time.is_finite() || !x.mass.is_finite() || x.mass < 0.) {
            return Err("each exposure requires finite timestamps and nonnegative finite masses".into());
        }
        let den = xs.iter().fold(z(), |s, x| s.add(&f(x.mass)));
        if den == z() { return Err("an exposure has no positive mass".into()); }
        let mut times = xs.iter().filter(|x| x.mass > 0.).map(|x| f(x.time));
        let first = times.next().unwrap();
        let span = times.fold((first.clone(), first), |(l, h), t|
            (l.min(t.clone()), h.max(t)));
        spans.push(span);
        for x in xs.iter().filter(|x| x.mass > 0.) {
            let a = weights[j].mul(&f(x.mass)).div(&den);
            let item = masses.entry(f(x.time)).or_insert_with(z);
            *item = item.add(&a);
        }
    }
    if let Some(reason) = ready(q) { return Ok(Audit::Hold(reason)); }
    if weights.iter().fold(z(), |s, w| s.add(w)) != z() {
        return Ok(Audit::Unbounded("unrestricted common offset"));
    }
    // Reverse recurrence: K(u)=K(v)+(v-u)*mass[t>=v] for adjacent knots.
    let mut knots = masses.into_iter().rev();
    let (mut last, mut active) = knots.next().unwrap();
    let (mut kernel, mut pos, mut minus) = (z(), z(), z());
    for (t, a) in knots {
        let dt = last.sub(&t);
        let next = kernel.add(&dt.mul(&active));
        piece(&dt, &next, &kernel, &mut pos, &mut minus);
        kernel = next;
        last = t;
        active = active.add(&a);
    }
    // K(t_min) exactly equals the first moment about that same epoch.
    let slope_contribution = match slope {
        Some((a, b)) => products(&kernel, &kernel, &a, &b),
        None if kernel == z() => ExactBand(z(), z()),
        None => return Ok(Audit::Unbounded("unrestricted initial slope does not cancel")),
    };
    let drift_voltage = ExactBand(
        slope_contribution.0.add(&c0.mul(&pos)).sub(&c1.mul(&minus)),
        slope_contribution.1.add(&c1.mul(&pos)).sub(&c0.mul(&minus)),
    );
    let a = pos.add(&minus); let s = pos.sub(&minus);
    Ok(Audit::Finite(FiniteSupport {
        drift_voltage, absolute_kernel_area: ExactBand(a.clone(), a),
        signed_kernel_area: ExactBand(s.clone(), s), weights,
        prefix_end: spans[..3].iter().map(|x| &x.1).max().unwrap().clone(),
        held_start: spans[3].0.clone(),
    }))
}

/// Four independent support+centroid laws in ABBA order (+,-,-,+);
/// middle apertures may overlap. A finite outer based solely on a signed
/// second moment is NOT used when the two outer windows intrude or the mean
/// balance fails. Actual atom timestamps can instead be passed to atomic_drift.
pub fn ordered_abba_drift(
    windows: [Window; 4], curvature: [f64; 2], q: Qualifications,
) -> Result<Audit, String> {
    let (c0, c1) = bound(curvature)?;
    let weights = [i(1), i(-1), i(-1), i(1)];
    let mut rows = vec![];
    for x in windows {
        let (l, h) = bound(x.support)?;
        if !x.mean.is_finite() { return Err("require finite time mean".into()); }
        let m = f(x.mean);
        if m < l || m > h { return Err("exposure mean outside support".into()); }
        let vmax = m.sub(&l).mul(&h.sub(&m));
        let var = match x.shape {
            Shape::Unknown => (z(), vmax),
            Shape::KnownVariance(v) => {
                if !v.is_finite() || v < 0. || f(v) > vmax {
                    return Err("variance incompatible with exposure mean and support".into());
                }
                (f(v), f(v))
            }
            Shape::Uniform => {
                if m != half(&l.add(&h)) { return Err("uniform exposure requires a midpoint mean".into()); }
                let width = h.sub(&l);
                let v = width.mul(&width).div(&i(12));
                (v.clone(), v)
            }
        };
        rows.push((l, h, m, var));
    }
    if let Some(reason) = ready(q) { return Ok(Audit::Hold(reason)); }
    if rows[0].2.add(&rows[3].2) != rows[1].2.add(&rows[2].2) {
        return Ok(Audit::Unbounded("unrestricted initial slope does not cancel"));
    }
    if (1..=2).any(|j| rows[0].1 > rows[j].0 || rows[j].1 > rows[3].0) {
        return Ok(Audit::Hold("overlapping outer supports; signed moment is not absolute kernel area"));
    }
    let (mut low, mut high) = (z(), z());
    for (j, (_, _, m, (a, b))) in rows.iter().enumerate() {
        let sq = m.mul(m);
        if j == 0 || j == 3 { low = low.add(&sq.add(a)); high = high.add(&sq.add(b)); }
        else { low = low.sub(&sq.add(b)); high = high.sub(&sq.add(a)); }
    }
    let (lo, hi) = (half(&low), half(&high));
    debug_assert!(lo >= z() && hi >= lo);
    let area = ExactBand(lo.clone(), hi.clone());
    Ok(Audit::Finite(FiniteSupport {
        drift_voltage: products(&lo, &hi, &c0, &c1),
        absolute_kernel_area: area.clone(), signed_kernel_area: area, weights,
        prefix_end: rows[..3].iter().map(|x| &x.1).max().unwrap().clone(),
        held_start: rows[3].0.clone(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    const W: [f64; 4] = [1., -1., -1., 1.];
    fn ok() -> Qualifications {
        Qualifications { matched_state_and_sense_plane: true, exposures_valid: true, additive_drift_bound_valid: true }
    }
    fn d() -> Drift { Drift { initial_slope: None, curvature: [-1., 1.] } }
    fn a(t: f64, mass: f64) -> Atom { Atom { time: t, mass } }
    fn one(t: f64) -> [Atom; 1] { [a(t, 1.)] }
    fn window(m: f64, w: f64, s: Shape) -> Window {
        Window { support: [m-w,m+w], mean: m, shape: s }
    }
    fn fine(a: Audit) -> FiniteSupport { match a { Audit::Finite(s) => s, _ => panic!("expected finite: {a:?}") } }
    fn outer(a: Forecast) -> ExactBand { match a { Forecast::Outer(s) => s, _ => panic!("expected band: {a:?}") } }
    fn equal(b: &ExactBand, l: Rat, h: Rat) { assert_eq!((&b.0,&b.1),(&l,&h)); }

    #[test]
    fn overlapping_true_kernel_and_primal_extremizer() {
        // A normalized 10:1 mixture has exact mean 1, not an approximation to 1/11.
        let s = atomic_drift([&one(0.), &[a(0.,10.),a(11.,1.)], &one(5.), &one(6.)], W, d(), ok()).unwrap();
        let Audit::Finite(ref r) = s else { panic!() };
        equal(&r.signed_kernel_area, z(), z());
        equal(&r.absolute_kernel_area, i(5).div(&i(2)), i(5).div(&i(2)));
        equal(&r.drift_voltage, f(-2.5), f(2.5));
        // Independent primal witness in exact rationals. d''=+1 to 11/2,
        // -1 after. A globally quadratic drift alone would give zero.
        let trajectory = |t: i64| {
            let t=i(t); let tail=t.sub(&f(5.5)).max(z());
            half(&t.mul(&t)).sub(&tail.mul(&tail))
        };
        let witness = trajectory(0).sub(&trajectory(0).mul(&i(10)).add(&trajectory(11)).div(&i(11)))
            .sub(&trajectory(5)).add(&trajectory(6));
        assert_eq!(witness, r.drift_voltage.1);
        for when in [5.,6.,11.,12.] {
            assert!(matches!(s.issue_held_voltage(when, [0.;3], [0.;2], true), Ok(Forecast::Hold(_))));
        }
        let unknown = [window(0.,0.,Shape::Unknown),
            Window {support:[0.,11.],mean:1.,shape:Shape::KnownVariance(10.)},
            window(5.,0.,Shape::Unknown),window(6.,0.,Shape::Unknown)];
        assert!(matches!(ordered_abba_drift(unknown, [-1.,1.], ok()), Ok(Audit::Hold(_))));
    }

    #[test]
    fn uniform_and_support_only_factors_are_different_exact_estimands() {
        let model = |o, n, s| [window(1.,o,s),window(2.,n,s),window(6.,n,s),window(7.,o,s)];
        for (outer, middle, numerator) in [(0.75,0.125,995),(0.125,0.75,925)] {
            let fixed=fine(ordered_abba_drift(model(outer,middle,Shape::Uniform),[-1.,1.],ok()).unwrap());
            let expected=i(numerator).div(&i(192));
            equal(&fixed.absolute_kernel_area, expected.clone(), expected);
        }
        let unknown=fine(ordered_abba_drift(model(0.75,0.125,Shape::Unknown),[-1.,1.],ok()).unwrap());
        equal(&unknown.absolute_kernel_area, i(319).div(&i(64)), i(89).div(&i(16)));
        // Two-point endpoint mixtures in each outer window with inner means
        // attain +89/16; swap roles to attain +319/64; no limit argument.
        let max=fine(atomic_drift([&[a(0.25,1.),a(1.75,1.)],&one(2.),&one(6.),&[a(6.25,1.),a(7.75,1.)]],W,d(),ok()).unwrap());
        let min=fine(atomic_drift([&one(1.),&[a(1.875,1.),a(2.125,1.)],&[a(5.875,1.),a(6.125,1.)],&one(7.)],W,d(),ok()).unwrap());
        assert_eq!(max.absolute_kernel_area.1, unknown.absolute_kernel_area.1);
        assert_eq!(min.absolute_kernel_area.0, unknown.absolute_kernel_area.0);
    }

    #[test]
    fn prereveal_raw_voltage_band_and_strict_issue_time() {
        let s=atomic_drift([&[a(1.,2.),a(88.,0.)],&one(2.),&one(6.),&one(7.)],W,d(),ok()).unwrap();
        // nominal 10, measured prefix 2-4-3=-5 -> held 15 +/-5.
        let y=outer(s.issue_held_voltage(6.,[2.,4.,3.],[10.;2],true).unwrap());
        equal(&y, i(10), i(20));
        for (obs, relation) in [([10.;2],ObservedBand::Contained),([20.,21.],ObservedBand::Partial),
            ([f64::from_bits(20f64.to_bits()+1),21.],ObservedBand::Disjoint)] {
            assert_eq!(y.relation(obs).unwrap(),relation);
        }
        for issue in [5.999,7.,70.] { assert!(matches!(s.issue_held_voltage(issue,[0.;3],[0.;2],true),Ok(Forecast::Hold(_)))); }
        assert!(matches!(s.issue_held_voltage(6.,[0.;3],[0.;2],false),Ok(Forecast::Hold(_))));
        let minus=W.map(|x| -x);
        let s=atomic_drift([&one(1.),&one(2.),&one(6.),&one(7.)],minus,d(),ok()).unwrap();
        let y=outer(s.issue_held_voltage(6.,[2.,4.,3.],[-10.;2],true).unwrap());
        equal(&y, i(10), i(20));
        let untouched=s.issue_held_voltage(6.,[f64::NAN,0.,0.],[0.;2],true);
        assert!(untouched.is_err());
    }

    #[test]
    fn asymmetric_curvature_and_initial_slope_over_nontrivial_kernel() {
        let shapes=[&one(0.)[..],&one(2.)[..],&one(4.)[..],&one(6.)[..]];
        let w=[1.,-3.,4.,-2.];
        // Signed first moment -2; signed second moment/2 = -10. Bounds for
        // a noncancelling first moment require a bounded initial derivative.
        let budget=Drift{initial_slope:Some([-2.,3.]),curvature:[-1.,4.]};
        let v=fine(atomic_drift(shapes,w,budget,ok()).unwrap());
        let slope=i(-2);
        let k = |t:i64| [0,2,4,6].into_iter().zip(w).fold(z(),|s,(t0,w)|s.add(&f(w).mul(&i((t0-t).max(0)))));
        let knots=[0,2,4,6];
        let mut pos=z(); let mut minus=z();
        for ts in knots.windows(2) {
            let kl=k(ts[0]); let kh=k(ts[1]);
            let dx=i(ts[1]-ts[0]);
            // independent branch with exact physical crossing coordinate.
            if kl.sign()!=Ordering::Equal && kh.sign()!=Ordering::Equal && kl.sign()!=kh.sign() {
                let crossing=i(ts[0]).sub(&kl.mul(&dx).div(&kh.sub(&kl)));
                for area in [half(&kl.mul(&crossing.sub(&i(ts[0])))),half(&kh.mul(&i(ts[1]).sub(&crossing)))] {
                    if area>=z() {pos=pos.add(&area)} else {minus=minus.sub(&area)}
                }
            } else {
                let area=half(&dx.mul(&kl.add(&kh)));
                if area>=z() {pos=pos.add(&area)} else {minus=minus.sub(&area)}
            }
        }
        equal(&v.drift_voltage,slope.mul(&i(3)).sub(&pos).sub(&i(4).mul(&minus)),
            slope.mul(&i(-2)).add(&i(4).mul(&pos)).add(&minus));
        assert!(matches!(atomic_drift(shapes,w,d(),ok()),Ok(Audit::Unbounded(_))));
        assert!(matches!(atomic_drift(shapes,[1.;4],d(),ok()),Ok(Audit::Unbounded(_))));
    }

    #[test]
    fn independent_fixed_slope_linear_drift_translation_and_time_dilation() {
        // Obtain first and second moment of the actual laws independently
        // from direct polynomial values, with asymmetrical weights and
        // overlapping supports; no kernel recurrence enters the check.
        for shift in [-9., 0., 31.] {
            for k in [0.25, 1., 4.] {
                for m in 1..=5 {
                    for n in 1..=5 {
                        let vals = [[(0,1),(3,m)],[(2,n),(1,2)],[(4,3),(0,m)],[(6,n),(2,1)]];
                        let atoms=vals.map(|pairs|pairs.map(|(x,w)|a(shift+k*f64::from(x),f64::from(w))));
                        let ws=[2.,-1.,2.,-3.];
                        let s=fine(atomic_drift(std::array::from_fn(|i|&atoms[i][..]),ws,
                            Drift{initial_slope:Some([1.5;2]),curvature:[-3.;2]},ok()).unwrap());
                        let mut expected=z();
                        for (pairs,weight) in vals.iter().zip(ws) {
                            let mut moment=z(); let mut total=z();
                            for &(x,w) in pairs {
                                let t=f(k).mul(&i(x.into())); let mass=i(w.into());
                                let poly=f(1.5).mul(&t).sub(&f(1.5).mul(&t).mul(&t));
                                moment=moment.add(&poly.mul(&mass)); total=total.add(&mass);
                            }
                            expected=expected.add(&f(weight).mul(&moment.div(&total)));
                        }
                        equal(&s.drift_voltage,expected.clone(),expected);
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_unqualified_and_nonidentifiable_are_distinct() {
        let shapes=[&one(0.)[..],&one(2.)[..],&one(4.)[..],&one(6.)[..]];
        for q in [Qualifications{exposures_valid:false,..ok()},Qualifications{matched_state_and_sense_plane:false,..ok()},
            Qualifications{additive_drift_bound_valid:false,..ok()}] {
            assert!(matches!(atomic_drift(shapes,W,d(),q),Ok(Audit::Hold(_))));
            assert!(matches!(ordered_abba_drift([window(0.,0.,Shape::Uniform);4],[-1.,1.],q),Ok(Audit::Hold(_))));
        }
        assert!(atomic_drift([&one(0.),&[a(1.,0.)],&one(2.),&one(3.)],W,d(),ok()).is_err());
        assert!(atomic_drift([&one(0.),&[a(1.,-1.)],&one(2.),&one(3.)],W,d(),ok()).is_err());
        let mut x=[window(0.,0.,Shape::Uniform),window(2.,0.,Shape::Uniform),
            window(4.,0.,Shape::Uniform),window(6.,0.,Shape::Uniform)];
        x[1].shape=Shape::KnownVariance(1.);
        assert!(ordered_abba_drift(x,[-1.,1.],ok()).is_err());
        x[1]=window(1.,0.,Shape::Unknown);
        assert!(matches!(ordered_abba_drift(x,[-1.,1.],ok()),Ok(Audit::Unbounded(_))));
        let s=atomic_drift([&one(0.),&one(0.),&one(0.),&one(0.)],W,d(),ok()).unwrap();
        equal(&fine(s).drift_voltage,z(),z());
    }

    #[test]
    fn independently_construct_both_extremal_time_trajectories_for_128_exposures() {
        // Independent primal oracle: build all exact kernel crossings by
        // direct sums, select extremal curvature on each interval, then
        // forward-integrate d and d' and average d AT THE ATOMS. This does
        // not use the reverse recurrence, area formula, or a dense grid.
        let mut seed=371u64;
        let mut rnd=|n:u64| { seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed>>24)%n };
        let mut crosses=0;
        for case in 0..128 {
            let ws=if case%2==0 { [1.,-1.,-1.,1.] } else { [4.,-3.,1.,-2.] };
            let xs:[[Atom;3];4]=std::array::from_fn(|_| std::array::from_fn(|_|a(rnd(13) as f64-5.,1.+rnd(5) as f64)));
            let db=Drift{initial_slope:Some([-2.,3.]),curvature:[-1.,4.]};
            let v=fine(atomic_drift(std::array::from_fn(|i|&xs[i][..]),ws,db,ok()).unwrap());
            let average=|eval:&dyn Fn(&Rat)->Rat| {
                xs.iter().zip(ws).fold(z(),|s,(atoms,w)| {
                    let num=atoms.iter().fold(z(),|n,a|n.add(&f(a.mass).mul(&eval(&f(a.time)))));
                    let den=atoms.iter().fold(z(),|n,a|n.add(&f(a.mass)));
                    s.add(&f(w).mul(&num.div(&den)))
                })
            };
            let k=|t:&Rat|average(&|a|a.sub(t).max(z()));
            let mut times:Vec<_>=xs.iter().flatten().map(|a|f(a.time)).collect();
            times.sort(); times.dedup();
            let start=times[0].clone();
            let mut cuts=times.clone();
            for pair in times.windows(2) {
                let kl=k(&pair[0]); let kr=k(&pair[1]);
                if kl.mul(&kr).sign()==Ordering::Less {
                    let dt=pair[1].sub(&pair[0]);
                    cuts.push(pair[0].sub(&kl.mul(&dt).div(&kr.sub(&kl))));
                    crosses+=1;
                }
            }
            cuts.sort();
            for upper in [false,true] {
                let mut velocity=if (k(&start)>=z())==upper {i(3)} else {i(-2)};
                let mut voltage=i(19); // deliberately nonzero nuisance offset
                let mut readings=BTreeMap::new();
                readings.insert(start.clone(),voltage.clone());
                for cs in cuts.windows(2) {
                    let (l,h)=(&cs[0],&cs[1]);
                    let curv=if (k(&half(&l.add(h)))>=z())==upper {i(4)} else {i(-1)};
                    let dt=h.sub(l);
                    voltage=voltage.add(&velocity.mul(&dt)).add(&half(&curv.mul(&dt).mul(&dt)));
                    velocity=velocity.add(&curv.mul(&dt));
                    readings.insert(h.clone(),voltage.clone());
                }
                let attained=average(&|x|readings[x].clone());
                assert_eq!(attained, if upper {v.drift_voltage.1.clone()} else {v.drift_voltage.0.clone()}, "case {case}, upper={upper}");
            }
        }
        assert!(crosses>=10, "expected genuine interior-root tests, only {crosses}");
    }

}
