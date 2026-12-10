//! Forecast the mean of a *future acquisition window* from two actually
//! received means on the same undisturbed scalar trace. A command timestamp,
//! integration endpoint, or nominal cadence is not a measured point value.
//!
//! Let m_i be the true window means, c_i their centroids, v_i their temporal
//! variances, h=c_2-c_1, tau=c_3-c_2, a=tau/h, b=1+a. For normalized
//! positive operators on ordered, nonoverlapping supports (touching is OK),
//! the functional L(f)=m_3-b*m_2+a*m_1 annihilates affine f. Its Peano
//! kernel is K(s)=L((t-s)_+). Before window 2 it equals a E[(s-T_1)_+];
//! after window 2 it is E[(T_3-s)_+]. Between the endpoints of window 2 it
//! is linear minus b times a convex function; both endpoint values are
//! nonnegative. Hence K >= 0 and integral K = L(t^2/2) exactly. For an
//! independent hard bound |z''|<=M the sharp radius is therefore
//! M*(tau*(h+tau)+v_3-b*v_2+a*v_1)/2. The comparison that converts each
//! window to a point independently changes -b*v_2 to +b*v_2. It uses the
//! same windows, errors and prior information; a naive point substitution
//! can be nonconservative and is NOT a baseline interval.
//!
//! Signed errors are report minus true mean with a declared Cartesian hard
//! support. Each endpoint is witnessed by a constant-curvature polynomial
//! through both extremizing means. Intermediate values follow by convexity.
//! Overlapping supports, unknown weighting, unknown clocks, and unrelated
//! traces are not justified by this result. No hardware parameters are fit.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};

fn i(x: i64) -> Rat {
    Rat::from_i64(x)
}
fn r(x: f64) -> Rat {
    Rat::from_f64(x)
}

#[derive(Clone, Debug)]
pub enum AcquisitionWindow {
    Point(f64),
    Boxcar {
        start_s: f64,
        end_s: f64,
    },
    /// Ordered distinct point samples with positive mass, normalized by
    /// their *exact* sum. Not a signed filter or a continuous interpolant.
    Discrete {
        samples: Vec<(f64, f64)>,
    },
}

impl AcquisitionWindow {
    pub fn support_s(&self) -> Result<[f64; 2], String> {
        match self {
            Self::Point(t) if t.is_finite() => Ok([*t, *t]),
            Self::Point(_) => Err("point time must be finite".into()),
            Self::Boxcar { start_s, end_s }
                if start_s.is_finite() && end_s.is_finite() && start_s < end_s =>
            {
                Ok([*start_s, *end_s])
            }
            Self::Boxcar { .. } => {
                Err("boxcar needs two finite, strictly ordered endpoints".into())
            }
            Self::Discrete { samples } => {
                if samples.is_empty()
                    || samples.len() > 128
                    || samples
                        .iter()
                        .any(|(t, w)| !t.is_finite() || !w.is_finite() || *w <= 0.0)
                    || samples.windows(2).any(|p| p[0].0 >= p[1].0)
                {
                    return Err("expected 1..=128 distinct ordered finite sample times and positive finite masses".into());
                }
                Ok([samples[0].0, samples[samples.len() - 1].0])
            }
        }
    }

    /// Exact temporal centroid and variance of a validated operator.
    pub(crate) fn moments(&self) -> (Rat, Rat) {
        match self {
            Self::Point(t) => (r(*t), i(0)),
            Self::Boxcar { start_s, end_s } => {
                let lo = r(*start_s);
                let hi = r(*end_s);
                let length = hi.sub(&lo);
                (lo.add(&hi).div(&i(2)), length.mul(&length).div(&i(12)))
            }
            Self::Discrete { samples } => {
                let origin = r(samples[0].0);
                let (mut mass, mut first, mut second) = (i(0), i(0), i(0));
                for (x, w) in samples {
                    let w = r(*w);
                    let x = r(*x).sub(&origin);
                    let wx = w.mul(&x);
                    mass = mass.add(&w);
                    first = first.add(&wx);
                    second = second.add(&wx.mul(&x));
                }
                let d = first.div(&mass);
                (origin.add(&d), second.div(&mass).sub(&d.mul(&d)))
            }
        }
    }
}

struct Geometry {
    cs: [Rat; 3],
    vs: [Rat; 3],
    h: Rat,
    a: Rat,
    b: Rat,
    peano: Rat,
    converted: Rat,
}
fn geometry(ws: &[AcquisitionWindow; 3]) -> Result<Option<Geometry>, String> {
    let bounds = [ws[0].support_s()?, ws[1].support_s()?, ws[2].support_s()?];
    if bounds[0][1] > bounds[1][0] || bounds[1][1] > bounds[2][0] {
        return Ok(None);
    }
    let [(c0, v0), (c1, v1), (c2, v2)] = [ws[0].moments(), ws[1].moments(), ws[2].moments()];
    let h = c1.sub(&c0);
    let tau = c2.sub(&c1);
    if h <= i(0) || tau <= i(0) {
        return Ok(None);
    }
    let a = tau.div(&h);
    let b = i(1).add(&a);
    let common = tau.mul(&tau.add(&h)).add(&v2).add(&a.mul(&v0));
    let middle = b.mul(&v1);
    let peano = common.sub(&middle).div(&i(2));
    let converted = common.add(&middle).div(&i(2));
    Ok(Some(Geometry {
        cs: [c0, c1, c2],
        vs: [v0, v1, v2],
        h,
        a,
        b,
        peano,
        converted,
    }))
}

fn noise_widths(cap: f64, e: [[f64; 2]; 2]) -> Result<(Rat, [[Rat; 2]; 2]), String> {
    if !cap.is_finite()
        || cap < 0.
        || e.iter()
            .any(|v| !v[0].is_finite() || !v[1].is_finite() || v[0] > v[1])
    {
        return Err(
            "finite, nonnegative curvature cap and ordered finite signed-error bands required"
                .into(),
        );
    }
    Ok((r(cap), e.map(|b| b.map(r))))
}

/// Exact, full prospective widths, [operator-aware, independent conversion].
/// For *planning* only; clocks, design eligibility, equal acquisition budget
/// and comparability of candidate reads are independently qualified by caller.
pub(crate) fn design_widths(
    windows: &[AcquisitionWindow; 3],
    cap: f64,
    errors: [[f64; 2]; 2],
) -> Result<[Rat; 2], String> {
    let g = geometry(windows)?
        .ok_or("ordered nonoverlapping windows and strictly ordered centroids required")?;
    let (m, es) = noise_widths(cap, errors)?;
    let nw =
        g.a.mul(&es[0][1].sub(&es[0][0]))
            .add(&g.b.mul(&es[1][1].sub(&es[1][0])));
    let double = m.mul(&i(2));
    Ok([
        nw.add(&double.mul(&g.peano)),
        nw.add(&double.mul(&g.converted)),
    ])
}

#[derive(Clone, Copy, Debug)]
pub struct ApertureClock {
    pub issue_at_s: f64,
    pub operators_available_at_s: Option<f64>,
    pub bounds_available_at_s: Option<f64>,
    pub received_at_s: [Option<f64>; 2],
    pub qualified_clock: bool,
    pub ordered_ties: bool,
    pub operators_qualified: bool,
    pub independent_bounds_qualified: bool,
}
impl ApertureClock {
    fn by(&self, a: f64, b: f64) -> bool {
        a < b || (self.ordered_ties && a == b)
    }

    /// Visibility metadata alone guards parsing of numerical payloads and
    /// future operator metadata. Neither counters nor digests expose them.
    pub fn metadata_hold(&self) -> Result<Option<&'static str>, String> {
        if !self.issue_at_s.is_finite()
            || self.received_at_s.iter().flatten().any(|x| !x.is_finite())
            || [self.operators_available_at_s, self.bounds_available_at_s]
                .iter()
                .flatten()
                .any(|x| !x.is_finite())
        {
            return Err("declared clock coordinates must be finite".into());
        }
        let status = if !self.qualified_clock {
            Some("unqualified_clock")
        } else if !self.operators_qualified {
            Some("unqualified_operators")
        } else if !self.independent_bounds_qualified {
            Some("unqualified_bounds")
        } else if !self
            .operators_available_at_s
            .map_or(false, |s| self.by(s, self.issue_at_s))
        {
            Some("operators_not_visible_at_issue")
        } else if !self
            .bounds_available_at_s
            .map_or(false, |s| self.by(s, self.issue_at_s))
        {
            Some("bounds_not_visible_at_issue")
        } else if !self
            .received_at_s
            .iter()
            .all(|t| t.map_or(false, |s| self.by(s, self.issue_at_s)))
        {
            Some("missing_or_late_receipt")
        } else {
            None
        };
        Ok(status)
    }

    /// Validate the *actual complete aperture*, not just the time centroid.
    /// A read cannot be delivered before its integration has ended.
    pub fn window_hold(&self, ws: &[AcquisitionWindow; 3]) -> Result<Option<&'static str>, String> {
        if let Some(s) = self.metadata_hold()? {
            return Ok(Some(s));
        }
        let b = [ws[0].support_s()?, ws[1].support_s()?, ws[2].support_s()?];
        if b[0][1] > b[1][0] || b[1][1] > b[2][0] {
            return Ok(Some("unordered_or_degenerate_operators"));
        }
        for j in 0..2 {
            if !self.by(b[j][1], self.received_at_s[j].ok_or("receipt required")?) {
                return Ok(Some("window_not_complete_at_receipt"));
            }
        }
        if self.issue_at_s >= b[2][0] {
            return Ok(Some("target_window_not_strictly_future"));
        }
        // For ordered positive measures, equal adjacent centroids require
        // both supports to be the very same singleton. This test uses only
        // physical support bounds; no exact moments or payloads are needed.
        if b[0][0] == b[1][1] || b[1][0] == b[2][1] {
            return Ok(Some("unordered_or_degenerate_operators"));
        }
        Ok(None)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApertureForecast {
    pub status: &'static str,
    pub centroids_cf: Option<[Exact; 3]>,
    pub variances_cf: Option<[Exact; 3]>,
    pub curvature_halfwidth_cf: Option<Exact>,
    pub support_cf: Option<[Exact; 2]>,
    pub width_cf: Option<Exact>,
    pub converted_baseline_support_cf: Option<[Exact; 2]>,
    pub converted_baseline_width_cf: Option<Exact>,
    /// [value at second centroid, derivative there, constant curvature].
    pub witnesses_cf: Option<[[Exact; 3]; 2]>,
}
impl ApertureForecast {
    fn hold(status: &'static str) -> Self {
        Self {
            status,
            centroids_cf: None,
            variances_cf: None,
            curvature_halfwidth_cf: None,
            support_cf: None,
            width_cf: None,
            converted_baseline_support_cf: None,
            converted_baseline_width_cf: None,
            witnesses_cf: None,
        }
    }
}

/// Sharp bounds for a *latent mean* under one common C² trace and externally
/// qualified hard assumptions. Actual target readings are not accepted here.
pub fn issue_aperture(
    clock: &ApertureClock,
    ws: Option<&[AcquisitionWindow; 3]>,
    cap: Option<f64>,
    readings: Option<[f64; 2]>,
    errors: Option<[[f64; 2]; 2]>,
) -> Result<ApertureForecast, String> {
    if let Some(reason) = clock.metadata_hold()? {
        return Ok(ApertureForecast::hold(reason));
    }
    let Some(ws)=ws else {return Ok(ApertureForecast::hold("missing_operators"));};
    if let Some(reason) = clock.window_hold(ws)? {
        return Ok(ApertureForecast::hold(reason));
    }
    let (Some(cap),Some(errors))=(cap,errors) else{return Ok(ApertureForecast::hold("missing_hard_bounds"));};
    let (m, es) = noise_widths(cap, errors)?;
    let Some(ys)=readings else{return Ok(ApertureForecast::hold("missing_readings"));};
    if ys.iter().any(|x| !x.is_finite()) {
        return Err("visible past means must be finite".into());
    }
    let ys = ys.map(r);
    let g = geometry(ws)?.ok_or("expected qualified window geometry")?;
    let rad = m.mul(&g.peano);
    let baseline_rad = m.mul(&g.converted);
    let lower = [ys[0].sub(&es[0][0]), ys[1].sub(&es[1][1])];
    let upper = [ys[0].sub(&es[0][1]), ys[1].sub(&es[1][0])];
    let extrapolate = |p: &[Rat; 2]| g.b.mul(&p[1]).sub(&g.a.mul(&p[0]));
    let lower_linear = extrapolate(&lower);
    let upper_linear = extrapolate(&upper);
    let interval = |rho: &Rat| {
        let lo = lower_linear.sub(rho);
        let hi = upper_linear.add(rho);
        ([cf(&lo), cf(&hi)], cf(&hi.sub(&lo)))
    };
    let witness = |p: &[Rat; 2], k: &Rat| {
        let q = p[1].sub(&k.mul(&g.vs[1]).div(&i(2)));
        let slope = q
            .add(&k.mul(&g.h.mul(&g.h).add(&g.vs[0])).div(&i(2)))
            .sub(&p[0])
            .div(&g.h);
        [cf(&q), cf(&slope), cf(k)]
    };
    let (support, w) = interval(&rad);
    let (bs, bw) = interval(&baseline_rad);
    Ok(ApertureForecast {
        status: "issued",
        centroids_cf: Some(std::array::from_fn(|j| cf(&g.cs[j]))),
        variances_cf: Some(std::array::from_fn(|j| cf(&g.vs[j]))),
        curvature_halfwidth_cf: Some(cf(&rad)),
        support_cf: Some(support),
        width_cf: Some(w),
        converted_baseline_support_cf: Some(bs),
        converted_baseline_width_cf: Some(bw),
        witnesses_cf: Some([witness(&lower, &i(0).sub(&m)), witness(&upper, &m)]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn q(n: i64, d: i64) -> Exact {
        cf(&i(n).div(&i(d)))
    }
    fn p(t: f64) -> AcquisitionWindow {
        AcquisitionWindow::Point(t)
    }
    fn boxcar(a: f64, b: f64) -> AcquisitionWindow {
        AcquisitionWindow::Boxcar {
            start_s: a,
            end_s: b,
        }
    }
    fn disc(xs: &[(f64, f64)]) -> AcquisitionWindow {
        AcquisitionWindow::Discrete {
            samples: xs.to_vec(),
        }
    }
    fn clock(ws: &[AcquisitionWindow; 3], issue: f64) -> ApertureClock {
        ApertureClock {
            issue_at_s: issue,
            operators_available_at_s: Some(-10.),
            bounds_available_at_s: Some(-10.),
            received_at_s: [
                Some(ws[0].support_s().unwrap()[1]),
                Some(ws[1].support_s().unwrap()[1]),
            ],
            qualified_clock: true,
            ordered_ties: true,
            operators_qualified: true,
            independent_bounds_qualified: true,
        }
    }
    fn forecast(ws: &[AcquisitionWindow; 3], at: f64, m: f64) -> ApertureForecast {
        issue_aperture(
            &clock(ws, at),
            Some(ws),
            Some(m),
            Some([2., 2.]),
            Some([[0., 0.]; 2]),
        )
        .unwrap()
    }
    #[test]
    fn equal_centroids_can_give_both_larger_and_smaller_radii_than_points() {
        let a = [boxcar(-1.5, -0.5), p(0.), p(0.75)];
        let b = [p(-1.), boxcar(-0.5, 0.5), p(0.75)];
        let c = [p(-1.), p(0.), p(0.75)];
        let (fa, fb, fc) = (
            forecast(&a, 0.60, 1.),
            forecast(&b, 0.60, 1.),
            forecast(&c, 0.60, 1.),
        );
        assert_eq!(fa.curvature_halfwidth_cf, Some(q(11, 16)));
        assert_eq!(fb.curvature_halfwidth_cf, Some(q(7, 12)));
        assert_eq!(fc.curvature_halfwidth_cf, Some(q(21, 32)));
        assert_eq!(fb.converted_baseline_width_cf, Some(q(35, 24)));
        assert_eq!(fb.width_cf, Some(q(7, 6)));
        assert_eq!(fb.support_cf, Some([q(17, 12), q(31, 12)]));
        let [sharp, baseline] = design_widths(&b, 1., [[0., 0.]; 2]).unwrap();
        assert_eq!(Some(cf(&sharp)), fb.width_cf);
        assert_eq!(Some(cf(&baseline)), fb.converted_baseline_width_cf);
    }
    #[test]
    fn positive_discrete_mass_normalizes_by_exact_sum_and_accepts_touching_support() {
        let a = [disc(&[(-2., 1.), (0., 3.)]), p(0.), p(1.)];
        let b = [disc(&[(-2., 2.), (0., 6.)]), p(0.), p(1.)];
        let clk = clock(&a, 0.25);
        let e = [[-0.25, 0.5], [0.125, 0.25]];
        let f = |w: &[AcquisitionWindow; 3]| {
            issue_aperture(&clk, Some(w), Some(0.), Some([1., 2.]), Some(e)).unwrap()
        };
        assert_eq!(f(&a), f(&b));
        let v = f(&a);
        assert_eq!(v.status, "issued");
        assert_eq!(v.centroids_cf, Some([q(-1, 2), q(0, 1), q(1, 1)]));
        assert_eq!(v.variances_cf, Some([q(3, 4), q(0, 1), q(0, 1)]));
        assert_eq!(v.support_cf, Some([q(11, 4), q(37, 8)]));
    }
    #[test]
    fn explicit_quadratics_recover_means_and_both_future_extrema() {
        // Two past point means chosen to match f=x^2/2. Future target is a
        // bona fide average, not its centroid; its mean is 7/6 for U[1,2].
        let ws = [p(-1.), p(0.), boxcar(1., 2.)];
        let clk = clock(&ws, 0.5);
        let f = issue_aperture(
            &clk,
            Some(&ws),
            Some(1.),
            Some([0.5, 0.]),
            Some([[0., 0.]; 2]),
        )
        .unwrap();
        assert_eq!(
            f.witnesses_cf,
            Some([[q(0, 1), q(-1, 1), q(-1, 1)], [q(0, 1), q(0, 1), q(1, 1)]])
        );
        assert_eq!(f.support_cf, Some([q(-8, 3), q(7, 6)]));
        // f=-x-x²/2: early mean 1/2, recent 0, future -3/2 - 7/6 = -8/3.
    }
    #[test]
    fn an_ordered_mean_is_not_an_ordered_support() {
        let c = clock(&[p(-1.), p(0.), p(1.)], 0.5);
        let cross = [p(-1.), disc(&[(-2., 1.), (0.25, 7.)]), p(1.)];
        assert_eq!(
            issue_aperture(&c, Some(&cross), None, None, None)
                .unwrap()
                .status,
            "unordered_or_degenerate_operators"
        );
        assert!(design_widths(&cross, 1., [[0., 0.]; 2]).is_err());
        let not_future = [p(-1.), p(0.), boxcar(0.25, 1.5)];
        assert_eq!(
            issue_aperture(&c, Some(&not_future), None, None, None)
                .unwrap()
                .status,
            "target_window_not_strictly_future"
        );
        let same_mean = [p(-1.), p(-1.), p(1.)];
        assert!(design_widths(&same_mean, 1., [[0., 0.]; 2]).is_err());
        assert_eq!(
            clock(&same_mean, 0.5).window_hold(&same_mean).unwrap(),
            Some("unordered_or_degenerate_operators")
        );
        let atom_and_point = [disc(&[(-1., 21.)]), p(-1.), p(1.)];
        assert_eq!(
            clock(&atom_and_point, 0.5)
                .window_hold(&atom_and_point)
                .unwrap(),
            Some("unordered_or_degenerate_operators")
        );
    }
    #[test]
    fn cannot_receive_an_incomplete_window_or_ignore_unknown_ties() {
        let ws = [p(-1.), boxcar(-0.25, 0.25), p(1.)];
        let mut clk = clock(&ws, 0.75);
        clk.received_at_s[1] = Some(0.);
        assert_eq!(
            clk.window_hold(&ws).unwrap(),
            Some("window_not_complete_at_receipt")
        );
        clk.received_at_s = [Some(-0.5), Some(0.25)];
        clk.ordered_ties = false;
        assert_eq!(
            clk.window_hold(&ws).unwrap(),
            Some("window_not_complete_at_receipt")
        );
        clk.received_at_s[1] = Some(0.5);
        assert_eq!(clk.window_hold(&ws).unwrap(), None);
        clk.bounds_available_at_s = Some(0.875);
        let f = issue_aperture(&clk, None, Some(f64::NAN), None, None).unwrap();
        assert_eq!(f.status, "bounds_not_visible_at_issue");
        assert!(f.witnesses_cf.is_none());
    }
    #[test]
    fn signed_filters_nonpositive_or_duplicate_masses_are_not_average_windows() {
        for bad in [
            vec![(0., 1.), (1., -0.1)],
            vec![(0., 0.)],
            vec![(0., 1.), (0., 1.)],
            vec![],
            vec![(f64::INFINITY, 1.)],
        ] {
            assert!(disc(&bad).support_s().is_err());
        }
        assert!(boxcar(2., 2.).support_s().is_err());
        let ws = [p(-1.), p(0.), p(1.)];
        assert!(design_widths(&ws, -1., [[0., 0.]; 2]).is_err());
        assert!(design_widths(&ws, 1., [[1., 0.], [0., 0.]]).is_err());
    }
}
