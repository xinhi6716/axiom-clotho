//! Sharp support for a future latent point or a raw report on a named plane.
//!
//! Both past reports have the same affine calibration error, reading minus
//! latent = offset + drift*(time - reference) + residual. Affine extrapolation
//! reproduces offset and drift at the target exactly. If that component is also
//! present at the target, it cancels in the raw forecast; a reset instead
//! requires an independently bounded replacement at the SAME reference.
//! No assumptions from a fitted path, receipt stamp, or measured future value.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
    iv_two_point_curvature::TwoPointClock, iv_two_point_shared_drift::SharedDriftBounds,
};
type Box64 = [f64; 2];
type Band = [Rat; 2];

/// A reset replaces the coefficient with an independent value, not a known
/// increment and not a new time origin. None means the reset is not bounded.
#[derive(Clone, Copy, Debug)]
pub enum TargetComponent {
    Shared,
    Reset(Option<Box64>),
}

/// Separate preissue evidence that the chosen future raw transfer, the
/// independent target residual bound and any reset bounds apply to the same
/// registered latent trace. This metadata does not qualify itself.
#[derive(Clone, Copy, Debug)]
pub struct RawPlaneQualification {
    pub independently_qualified: bool,
    pub model_available_at_s: Option<f64>,
}
impl RawPlaneQualification {
    /// This predicate uses metadata only. Invoke after the common clock gate.
    pub fn hold_reason(&self, clock: &TwoPointClock) -> Result<Option<&'static str>, String> {
        if self.model_available_at_s.map_or(false, |t| !t.is_finite()) {
            return Err("The supplied raw target model receipt must be finite".into());
        }
        if !self.independently_qualified {
            return Ok(Some("unqualified_target_plane"));
        }
        if !self.model_available_at_s.map_or(false, |t| {
            t < clock.issue_at_s || (clock.ordered_ties && t == clock.issue_at_s)
        }) {
            return Ok(Some("target_model_not_available_at_issue"));
        }
        Ok(None)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum FutureReportPlane {
    Latent,
    Raw {
        qualification: RawPlaneQualification,
        offset: TargetComponent,
        drift: TargetComponent,
        /// A signed error box independent of both past residuals, calibration
        /// terms and curvature; no target reading, expectation, or fit.
        residual: Option<Box64>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportPlaneWitness {
    /// Intercept and slope, at the registered reference time.
    pub past_calibration_cf: [Exact; 2],
    pub past_residuals_cf: [Exact; 2],
    pub target_calibration_cf: Option<[Exact; 2]>,
    pub target_residual_cf: Option<Exact>,
    pub latent_prefix_cf: [Exact; 2],
    pub latent_target_cf: Exact,
    /// At the second physical event, not at its receipt or at issue.
    pub latent_latest_slope_cf: Exact,
    pub curvature_cf: Exact,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportPlaneForecast {
    pub status: &'static str,
    pub support_cf: Option<[Exact; 2]>,
    pub width_cf: Option<Exact>,
    /// Exact comparator keeping the common calibration across the two past
    /// reads. Only releases the connection of shared components to the raw
    /// target (with unchanged marginal bounds). Absent for a latent target.
    pub target_unlinked_support_cf: Option<[Exact; 2]>,
    pub target_unlinked_width_cf: Option<Exact>,
    pub strict_link_gain: Option<bool>,
    /// Lower then upper; both endpoints are attained by quadratic paths.
    pub witnesses_cf: Option<[ReportPlaneWitness; 2]>,
}

fn hold(status: &'static str) -> ReportPlaneForecast {
    ReportPlaneForecast {
        status,
        support_cf: None,
        width_cf: None,
        target_unlinked_support_cf: None,
        target_unlinked_width_cf: None,
        strict_link_gain: None,
        witnesses_cf: None,
    }
}
fn signed_box(x: Box64) -> Result<Band, String> {
    if !x.iter().all(|v| v.is_finite()) || x[0] > x[1] {
        return Err("Expected finite ordered signed error bounds".into());
    }
    Ok(x.map(Rat::from_f64))
}

enum Component {
    Shared,
    Reset(Band),
}
struct Raw {
    offset: Component,
    drift: Component,
    residual: Band,
}

/// The same past calibration applies to the two reads in every regime.
/// Takes exact binary64 parameters and never defaults a missing box to zero.
pub fn forecast_two_point_report_plane(
    clock: &TwoPointClock,
    past: Option<&SharedDriftBounds>,
    readings: [Option<f64>; 2],
    target: &FutureReportPlane,
) -> Result<ReportPlaneForecast, String> {
    if let Some(reason) = clock.hold_reason()? {
        return Ok(hold(reason));
    }
    let components = match target {
        FutureReportPlane::Latent => None,
        FutureReportPlane::Raw {
            qualification,
            offset,
            drift,
            residual,
        } => {
            if let Some(reason) = qualification.hold_reason(clock)? {
                return Ok(hold(reason));
            }
            Some((offset, drift, residual))
        }
    };
    let Some(p) = past else {
        return Ok(hold("missing_hard_bounds"));
    };
    let raw = if let Some((offset, drift, residual)) = components {
        if matches!(offset, TargetComponent::Reset(None))
            || matches!(drift, TargetComponent::Reset(None))
        {
            return Ok(hold("missing_target_reset_bounds"));
        }
        let Some(residual) = residual else {
            return Ok(hold("missing_target_residual"));
        };
        let component = |x: &TargetComponent| match x {
            TargetComponent::Shared => Ok(Component::Shared),
            TargetComponent::Reset(Some(b)) => signed_box(*b).map(Component::Reset),
            TargetComponent::Reset(None) => Err("Missing target reset bounds".into()),
        };
        Some(Raw {
            offset: component(offset)?,
            drift: component(drift)?,
            residual: signed_box(*residual)?,
        })
    } else {
        None
    };
    if !p.reference_at_s.is_finite() || !p.curvature_cap.is_finite() || p.curvature_cap < 0. {
        return Err("Require a finite reference time and nonnegative finite curvature cap".into());
    }
    let offset = signed_box(p.offset)?;
    let drift = signed_box(p.drift)?;
    let residual0 = signed_box(p.residual[0])?;
    let residual1 = signed_box(p.residual[1])?;
    let [Some(y0), Some(y1)] = readings else {
        return Ok(hold("missing_point_reading"));
    };
    if !y0.is_finite() || !y1.is_finite() {
        return Err("Visible point readings must be finite".into());
    }

    let f = Rat::from_f64;
    let [t0, t1] = clock.event_at_s.map(f);
    let t = f(clock.target_at_s);
    let pivot = f(p.reference_at_s);
    let [x0, x1, xt] = [t0.sub(&pivot), t1.sub(&pivot), t.sub(&pivot)];
    let [h, tau] = [t1.sub(&t0), t.sub(&t1)];
    let [zero, one, two] = [0, 1, 2].map(Rat::from_i64);
    let m = f(p.curvature_cap);
    let [y0, y1] = [y0, y1].map(f);
    let endpoint = |upper: bool, linked: bool| {
        let choose = |k: &Rat, b: &Band| -> Rat {
            // Pick one original corner. If a coefficient vanishes either
            // corner is valid; prefer the lower deterministically.
            let j = usize::from((k > &zero && upper) || (k < &zero && !upper));
            b[j].clone()
        };
        // The coefficient in the latent extrapolation is minus its target
        // coefficient because affine extrapolation reproduces affine error.
        let select = |coef: &Rat, old: &Band, future: Option<&Component>| {
            let inverse = zero.sub(coef);
            match future {
                None => (choose(&inverse, old), None),
                Some(Component::Shared) if linked => (old[0].clone(), Some(old[0].clone())),
                Some(Component::Shared) => (choose(&inverse, old), Some(choose(coef, old))),
                Some(Component::Reset(new)) => (choose(&inverse, old), Some(choose(coef, new))),
            }
        };
        let (o, ot) = select(&one, &offset, raw.as_ref().map(|q| &q.offset));
        let (d, dt) = select(&xt, &drift, raw.as_ref().map(|q| &q.drift));
        // Signed past residual weights for z(T) are +tau/h and -(1+tau/h).
        // Only the signs are needed to choose the exact endpoint corners.
        let u0 = choose(&one, &residual0);
        let u1 = choose(&Rat::from_i64(-1), &residual1);
        let k = if upper { m.clone() } else { zero.sub(&m) };
        let z0 = y0.sub(&o.add(&d.mul(&x0)).add(&u0));
        let z1 = y1.sub(&o.add(&d.mul(&x1)).add(&u1));
        let slope = z1.sub(&z0).div(&h).add(&k.mul(&h).div(&two));
        let latent = z1
            .add(&slope.mul(&tau))
            .add(&k.mul(&tau).mul(&tau).div(&two));
        let ut = raw.as_ref().map(|q| choose(&one, &q.residual));
        let value = match (&ot, &dt, &ut) {
            (Some(ot), Some(dt), Some(ut)) => latent.add(&ot.add(&dt.mul(&xt)).add(ut)),
            _ => latent.clone(),
        };
        let witness = linked.then(|| ReportPlaneWitness {
            past_calibration_cf: [cf(&o), cf(&d)],
            past_residuals_cf: [cf(&u0), cf(&u1)],
            target_calibration_cf: ot.zip(dt).map(|(a, b)| [cf(&a), cf(&b)]),
            target_residual_cf: ut.as_ref().map(cf),
            latent_prefix_cf: [cf(&z0), cf(&z1)],
            latent_target_cf: cf(&latent),
            latent_latest_slope_cf: cf(&slope),
            curvature_cf: cf(&k),
        });
        (value, witness)
    };
    let (lo, wit_lo) = endpoint(false, true);
    let (hi, wit_hi) = endpoint(true, true);
    let width = hi.sub(&lo);
    let (unlinked, unlinked_width, gain) = if raw.is_some() {
        let a = endpoint(false, false).0;
        let b = endpoint(true, false).0;
        let outer_width = b.sub(&a);
        (
            Some([cf(&a), cf(&b)]),
            Some(cf(&outer_width)),
            Some(width < outer_width),
        )
    } else {
        (None, None, None)
    };
    Ok(ReportPlaneForecast {
        status: "issued",
        support_cf: Some([cf(&lo), cf(&hi)]),
        width_cf: Some(cf(&width)),
        target_unlinked_support_cf: unlinked,
        target_unlinked_width_cf: unlinked_width,
        strict_link_gain: gain,
        witnesses_cf: wit_lo.zip(wit_hi).map(|(a, b)| [a, b]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_two_point_shared_drift::forecast_two_point_shared_drift;

    fn clock() -> TwoPointClock {
        TwoPointClock {
            event_at_s: [0., 1.],
            available_at_s: [Some(0.25), Some(1.25)],
            issue_at_s: 1.5,
            target_at_s: 2.,
            bounds_available_at_s: Some(-1.),
            qualified_clock: true,
            ordered_ties: false,
            independent_bounds_qualified: true,
        }
    }
    fn past() -> SharedDriftBounds {
        SharedDriftBounds {
            reference_at_s: 0.,
            offset: [-1., 1.],
            drift: [-1., 1.],
            residual: [[0.; 2]; 2],
            curvature_cap: 0.,
        }
    }
    fn raw(
        offset: TargetComponent,
        drift: TargetComponent,
        residual: Option<Box64>,
    ) -> FutureReportPlane {
        FutureReportPlane::Raw {
            qualification: RawPlaneQualification {
                independently_qualified: true,
                model_available_at_s: Some(0.),
            },
            offset,
            drift,
            residual,
        }
    }
    fn ex(n: f64) -> Exact {
        cf(&Rat::from_f64(n))
    }
    fn point(p: &SharedDriftBounds, target: &FutureReportPlane) -> ReportPlaneForecast {
        forecast_two_point_report_plane(&clock(), Some(p), [Some(0.); 2], target).unwrap()
    }

    #[test]
    fn resets_are_distinct_from_shared_raw_and_latent() {
        let p = past();
        let latent = point(&p, &FutureReportPlane::Latent);
        assert_eq!(latent.support_cf, Some([-3., 3.].map(ex)));
        assert_eq!(
            latent.support_cf,
            forecast_two_point_shared_drift(&clock(), Some(&p), [Some(0.); 2])
                .unwrap()
                .support_cf,
        );
        assert_eq!(latent.target_unlinked_support_cf, None);
        let reset = TargetComponent::Reset(Some([-1., 1.]));
        let same = TargetComponent::Shared;
        for (offset, drift, a, gain) in [
            (same, same, 0., true),
            (reset, same, 2., true),
            (same, reset, 4., true),
            (reset, reset, 6., false),
        ] {
            let p = point(&p, &raw(offset, drift, Some([0.; 2])));
            assert_eq!(p.support_cf, Some([-a, a].map(ex)));
            assert_eq!(p.target_unlinked_support_cf, Some([-6., 6.].map(ex)));
            assert_eq!(p.strict_link_gain, Some(gain));
        }
    }
    #[test]
    fn signed_residuals_target_reference_and_reset_use_true_report_signs() {
        let mut p = past();
        p.reference_at_s = 3.; // Target displacement is -1.
        p.offset = [4., 5.];
        p.drift = [1., 2.];
        p.residual = [[1., 3.], [-4., -2.]];
        p.curvature_cap = 0.5;
        let same = TargetComponent::Shared;
        let p = point(
            &p,
            &raw(same, TargetComponent::Reset(Some([3., 4.])), Some([2., 5.])),
        );
        // For t0,t1,T=(0,1,2), raw = u0-2*u1+uT + d - d' + c.
        assert_eq!(p.support_cf, Some([3.5, 15.5].map(ex)));
        assert_eq!(p.target_unlinked_support_cf, Some([2.5, 16.5].map(ex)));
        let w = p.witnesses_cf.unwrap();
        assert_eq!(w[0].past_calibration_cf, [4., 1.].map(ex));
        assert_eq!(w[0].target_calibration_cf, Some([4., 4.].map(ex)));
        assert_eq!(w[0].past_residuals_cf, [1., -2.].map(ex));
        assert_eq!(w[0].target_residual_cf, Some(ex(2.)));
        assert_eq!(w[0].curvature_cf, ex(-0.5));
        assert_eq!(w[1].past_calibration_cf, [4., 2.].map(ex));
        assert_eq!(w[1].target_calibration_cf, Some([4., 3.].map(ex)));
        assert_eq!(w[1].curvature_cf, ex(0.5));
    }
    #[test]
    fn shared_raw_is_invariant_to_affine_nuisance_even_at_extreme_reference() {
        let mut p = past();
        p.offset = [-f64::MAX, f64::MAX];
        p.reference_at_s = -f64::MAX;
        p.drift = [-2., 2.];
        let same = TargetComponent::Shared;
        let p = point(&p, &raw(same, same, Some([2., 5.])));
        assert_eq!(p.support_cf, Some([2., 5.].map(ex)));
        assert_eq!(p.width_cf, Some(ex(3.)));
        assert_eq!(p.strict_link_gain, Some(true));
    }
    #[test]
    fn a_shared_drift_at_target_reference_can_leave_no_gain() {
        let mut p = past();
        p.reference_at_s = 2.;
        let q = point(
            &p,
            &raw(
                TargetComponent::Reset(Some([-2., 3.])),
                TargetComponent::Shared,
                Some([0.; 2]),
            ),
        );
        assert_eq!(q.support_cf, Some([-3., 4.].map(ex)));
        assert_eq!(q.target_unlinked_support_cf, q.support_cf);
        assert_eq!(q.strict_link_gain, Some(false));
    }
    #[test]
    fn unavailable_or_missing_raw_model_never_becomes_a_latent_issue() {
        let p = past();
        let same = TargetComponent::Shared;
        let raw_missing = point(&p, &raw(same, same, None));
        assert_eq!(raw_missing.status, "missing_target_residual");
        let reset_missing = point(&p, &raw(TargetComponent::Reset(None), same, Some([0.; 2])));
        assert_eq!(reset_missing.status, "missing_target_reset_bounds");
        let mut t = clock();
        t.issue_at_s = 1.25;
        let q = forecast_two_point_report_plane(
            &t,
            Some(&p),
            [Some(f64::NAN); 2],
            &raw(same, same, None),
        )
        .unwrap();
        assert_eq!(q.status, "point_not_available_at_issue");
        assert!(q.support_cf.is_none() && q.witnesses_cf.is_none());
        assert_eq!(raw_missing.witnesses_cf, None);
        assert_eq!(reset_missing.target_unlinked_support_cf, None);
    }
}
