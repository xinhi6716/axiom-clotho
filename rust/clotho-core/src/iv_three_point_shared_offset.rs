//! Sharp three-point C² forecast with one constant calibration offset.
//!
//! Past reports obey y_i=z(t_i)+o+u_i for one offset o in a hard closed
//! interval and Cartesian bounded residuals u_i, independent of o. In the
//! translated coordinate q=z+o the bounds on the three past points are
//! Cartesian and q''=z''. One exact box solve therefore suffices: the
//! reachable q trajectories and offset choices form a product. The latent
//! target is q(T)-o; a same-offset raw target is q(T)+u_T; a separately
//! reset raw target is q(T)-o+o_new+u_T. The latter uses a replacement
//! offset, not an increment or a copy linked to the old offset.
//!
//! All extra bands are finite, closed and independent in the specified
//! model. Their extremal choices are attained. They translate—not close—
//! the numerical limits from the underlying C² projection. Retain each
//! attainment flag; a limit at zero may still prove strict sign.

use crate::{
    iv_forest_rational::Rat,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
    iv_three_point_curvature::ThreePointClock,
    iv_three_point_error_box::{project_error_box, ErrorBoxProjection},
};

type Box64 = [f64; 2];
type Band = [Rat; 2];

/// Separate pre-issue proof that the declared raw report plane applies to
/// the future physical target, and that its independent payload bounds
/// were available. Not an observation of the future report itself.
#[derive(Clone, Copy, Debug)]
pub struct RawOffsetQualification {
    pub independently_qualified: bool,
    pub model_available_at_s: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub enum ThreePointOffsetTarget {
    Latent,
    SharedRaw {
        qualification: RawOffsetQualification,
        residual: Option<Box64>,
    },
    ResetRaw {
        qualification: RawOffsetQualification,
        residual: Option<Box64>,
        new_offset: Option<Box64>,
    },
}
impl ThreePointOffsetTarget {
    /// Invoke after the prefix clock and common offset qualification gates.
    pub fn hold_reason(&self, c: &ThreePointClock) -> Result<Option<&'static str>, String> {
        let q = match self {
            Self::Latent => return Ok(None),
            Self::SharedRaw { qualification, .. } | Self::ResetRaw { qualification, .. } => {
                qualification
            }
        };
        if q.model_available_at_s.is_some_and(|t| !t.is_finite()) {
            return Err("The supplied raw target-model receipt must be finite".into());
        }
        if !q.independently_qualified {
            return Ok(Some("unqualified_target_plane"));
        }
        if !q
            .model_available_at_s
            .is_some_and(|t| t < c.issue_at_s || (c.ordered_ties && t == c.issue_at_s))
        {
            return Ok(Some("target_model_not_available_at_issue"));
        }
        Ok(None)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ThreePointOffsetBounds {
    /// Independent hard cap on the absolute second time derivative.
    pub curvature_cap: f64,
    /// Offset of the same calibration chain; signed report minus latent.
    pub common_offset: Box64,
    /// Cartesian signed residuals *after* that one offset, not total error.
    pub signed_residuals: [Box64; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffsetSupport {
    pub support_cf: [Exact; 2],
    pub endpoints_attained: [bool; 2],
    pub width_cf: Exact,
    pub zero_in_support: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffsetConditioningWorld {
    pub past_offset_cf: Exact,
    pub past_residuals_cf: [Exact; 3],
    pub latent_past_cf: [Exact; 3],
    pub latent_limit_cf: Exact,
    pub target_offset_cf: Option<Exact>,
    pub target_residual_cf: Option<Exact>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreePointSharedOffsetForecast {
    pub status: &'static str,
    pub support: Option<OffsetSupport>,
    /// Relaxes all copies of the offset to independent choices in their
    /// exact original intervals, without releasing same-trace curvature.
    /// For latent and reset this drops only past dependence. For shared_raw
    /// it also releases the shared connection to the future report.
    pub independent_offset_status: Option<&'static str>,
    pub independent_offset: Option<OffsetSupport>,
    pub strict_width_gain_vs_independent_offsets: Option<bool>,
    pub strict_set_gain_vs_independent_offsets: Option<bool>,
    /// Only for shared_raw: all past points still have one common offset,
    /// but the raw target takes an independent copy of that SAME interval.
    pub target_unlinked: Option<OffsetSupport>,
    pub strict_target_link_gain: Option<bool>,
    /// Lower then upper. Each is a feasible prefix and choice of nuisance
    /// bounds; the future limit need not occur if its attainment is false.
    pub conditioning_worlds: Option<[OffsetConditioningWorld; 2]>,
}

fn hold(status: &'static str) -> ThreePointSharedOffsetForecast {
    ThreePointSharedOffsetForecast {
        status,
        support: None,
        independent_offset_status: None,
        independent_offset: None,
        strict_width_gain_vs_independent_offsets: None,
        strict_set_gain_vs_independent_offsets: None,
        target_unlinked: None,
        strict_target_link_gain: None,
        conditioning_worlds: None,
    }
}

fn signed(x: Box64) -> Result<Band, String> {
    if !x[0].is_finite() || !x[1].is_finite() || x[0] > x[1] {
        return Err("Require finite ordered signed error limits".into());
    }
    Ok(x.map(Rat::from_f64))
}

#[derive(Clone, Debug)]
struct Limits {
    values: Band,
    attained: [bool; 2],
}
impl Limits {
    fn encode(&self) -> OffsetSupport {
        let [lo, hi] = &self.values;
        let z = Rat::from_i64(0);
        let [la, ha] = self.attained;
        OffsetSupport {
            support_cf: self.values.clone().map(|x| cf(&x)),
            endpoints_attained: self.attained,
            width_cf: cf(&hi.sub(lo)),
            zero_in_support: (*lo < z || (la && *lo == z)) && (*hi > z || (ha && *hi == z)),
        }
    }

    fn shifted(&self, amount: &Band) -> Self {
        Self {
            values: [
                self.values[0].add(&amount[0]),
                self.values[1].add(&amount[1]),
            ],
            attained: self.attained,
        }
    }

    fn gain_vs(&self, outer: &Self) -> (bool, bool) {
        debug_assert!(self.values[0] >= outer.values[0] && self.values[1] <= outer.values[1]);
        debug_assert!(self.values[0] != outer.values[0] || !self.attained[0] || outer.attained[0]);
        debug_assert!(self.values[1] != outer.values[1] || !self.attained[1] || outer.attained[1]);
        let width = self.values[0] > outer.values[0] || self.values[1] < outer.values[1];
        (width, width || self.attained != outer.attained)
    }
}

enum RawBands {
    Shared { residual: Band },
    Reset { residual: Band, new_offset: Band },
}

fn sum(a: &Band, b: &Band) -> Band {
    [a[0].add(&b[0]), a[1].add(&b[1])]
}

fn subtract(a: &Band, b: &Band) -> Band {
    [a[0].sub(&b[1]), a[1].sub(&b[0])]
}

fn interval(row: &ErrorBoxProjection) -> Limits {
    Limits {
        values: row.bounds.clone(),
        attained: row.attained,
    }
}

/// Issue the chosen target plane. Offset qualification attests one constant
/// past offset and a full independent Cartesian residual product on an
/// unchanged trace. It neither assumes a probability distribution nor
/// estimates calibration, curvature or clocks from the point reports.
pub fn forecast_three_point_shared_offset(
    clock: &ThreePointClock,
    common_offset_qualified: bool,
    bounds: Option<&ThreePointOffsetBounds>,
    readings: [Option<f64>; 3],
    target: &ThreePointOffsetTarget,
) -> Result<ThreePointSharedOffsetForecast, String> {
    if let Some(reason) = clock.hold_reason()? {
        return Ok(hold(reason));
    }
    if !common_offset_qualified {
        return Ok(hold("unqualified_common_offset"));
    }
    if let Some(reason) = target.hold_reason(clock)? {
        return Ok(hold(reason));
    }
    let Some(bounds) = bounds else { return Ok(hold("missing_hard_bounds")); };
    let raw = match *target {
        ThreePointOffsetTarget::Latent => None,
        ThreePointOffsetTarget::SharedRaw {
            residual: Some(b), ..
        } => Some(RawBands::Shared {
            residual: signed(b)?,
        }),
        ThreePointOffsetTarget::ResetRaw {
            new_offset: None, ..
        } => return Ok(hold("missing_target_reset_bounds")),
        ThreePointOffsetTarget::ResetRaw {
            residual: Some(b),
            new_offset: Some(o),
            ..
        } => Some(RawBands::Reset {
            residual: signed(b)?,
            new_offset: signed(o)?,
        }),
        _ => return Ok(hold("missing_target_residual")),
    };
    let m = bounds.curvature_cap;
    if !m.is_finite() || m < 0. {
        return Err("Require a finite nonnegative hard curvature cap".into());
    }
    let offset = signed(bounds.common_offset)?;
    let [r0, r1, r2] = bounds.signed_residuals;
    let u = [signed(r0)?, signed(r1)?, signed(r2)?];
    let [Some(y0),Some(y1),Some(y2)] = readings else { return Ok(hold("missing_point_reading")); };
    if ![y0, y1, y2].iter().all(|x| x.is_finite()) {
        return Err("Visible point readings must be finite".into());
    }

    let r = Rat::from_f64;
    let [t0, t1, t2] = clock.event_at_s.map(r);
    let a = t1.sub(&t0);
    let b = t2.sub(&t1);
    let tau = r(clock.target_at_s).sub(&t2);
    let m = r(m);
    let y = [y0, y1, y2].map(r);
    let prefix: [Band; 3] = std::array::from_fn(|i| subtract(&[y[i].clone(), y[i].clone()], &u[i]));
    let p = match project_error_box(&prefix, &a, &b, &tau, &m) {
        Ok(p) => p,
        Err(reason) => return Ok(hold(reason)),
    };

    let base = interval(&p);
    // Choose offset and target errors on the same extremal world. Shared raw
    // can set either common offset: the trace translation cancels at target.
    let world = |i: usize| {
        let old = if matches!(&raw, Some(RawBands::Shared { .. })) {
            &offset[0]
        } else {
            &offset[1 - i]
        };
        let (new, rt) = match &raw {
            None => (None, None),
            Some(RawBands::Shared { residual }) => (Some(old), Some(&residual[i])),
            Some(RawBands::Reset {
                residual,
                new_offset,
            }) => (Some(&new_offset[i]), Some(&residual[i])),
        };
        let z = p.bounds[i].sub(old);
        let forecast = match (new, rt) {
            (Some(o), Some(u)) => z.add(o).add(u),
            _ => z.clone(),
        };
        let witness = OffsetConditioningWorld {
            past_offset_cf: cf(old),
            past_residuals_cf: std::array::from_fn(|k| cf(&y[k].sub(&p.worlds[i][k]))),
            latent_past_cf: std::array::from_fn(|k| cf(&p.worlds[i][k].sub(old))),
            latent_limit_cf: cf(&z),
            target_offset_cf: new.map(cf),
            target_residual_cf: rt.map(cf),
        };
        (forecast, witness)
    };
    let (lo, wlo) = world(0);
    let (hi, whi) = world(1);
    let support = Limits {
        values: [lo, hi],
        attained: p.attained,
    };

    let target_error = match &raw {
        None => None,
        Some(RawBands::Shared { residual }) => Some(sum(&offset, residual)),
        Some(RawBands::Reset {
            residual,
            new_offset,
        }) => Some(sum(new_offset, residual)),
    };
    let independent_past = prefix.map(|b| subtract(&b, &offset));
    let (outer_reason, independent, width_gain, set_gain) =
        match project_error_box(&independent_past, &a, &b, &tau, &m) {
            Ok(control) => {
                let outer = interval(&control);
                let outer = match &target_error {
                    Some(e) => outer.shifted(e),
                    None => outer,
                };
                let (width, set) = support.gain_vs(&outer);
                ("issued", Some(outer.encode()), Some(width), Some(set))
            }
            Err(reason) => (reason, None, None, None),
        };

    let target_unlinked = if let Some(RawBands::Shared { residual }) = &raw {
        let gap = subtract(&offset, &offset);
        Some(base.shifted(&sum(residual, &gap)))
    } else {
        None
    };
    let link_gain = target_unlinked.as_ref().map(|q| support.gain_vs(q).0);

    Ok(ThreePointSharedOffsetForecast {
        status: "issued",
        support: Some(support.encode()),
        independent_offset_status: Some(outer_reason),
        independent_offset: independent,
        strict_width_gain_vs_independent_offsets: width_gain,
        strict_set_gain_vs_independent_offsets: set_gain,
        target_unlinked: target_unlinked.as_ref().map(Limits::encode),
        strict_target_link_gain: link_gain,
        conditioning_worlds: Some([wlo, whi]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_three_point_error_box::forecast_three_point_error_box;

    fn clock() -> ThreePointClock {
        ThreePointClock {
            event_at_s: [-2., -1., 0.],
            available_at_s: [Some(-2.), Some(-1.), Some(0.)],
            issue_at_s: 0.,
            target_at_s: 1.,
            bounds_available_at_s: Some(-3.),
            qualified_clock: true,
            independent_bounds_qualified: true,
            ordered_ties: true,
        }
    }

    fn qualification() -> RawOffsetQualification {
        RawOffsetQualification {
            independently_qualified: true,
            model_available_at_s: Some(-3.),
        }
    }

    fn b(offset: Box64, residuals: [Box64; 3]) -> ThreePointOffsetBounds {
        ThreePointOffsetBounds {
            curvature_cap: 1.,
            common_offset: offset,
            signed_residuals: residuals,
        }
    }

    fn shared(r: Box64) -> ThreePointOffsetTarget {
        ThreePointOffsetTarget::SharedRaw {
            qualification: qualification(),
            residual: Some(r),
        }
    }

    fn reset(o: Box64, r: Box64) -> ThreePointOffsetTarget {
        ThreePointOffsetTarget::ResetRaw {
            qualification: qualification(),
            residual: Some(r),
            new_offset: Some(o),
        }
    }

    fn run(
        bounds: &ThreePointOffsetBounds,
        y: [f64; 3],
        target: ThreePointOffsetTarget,
    ) -> ThreePointSharedOffsetForecast {
        forecast_three_point_shared_offset(&clock(), true, Some(bounds), y.map(Some), &target)
            .unwrap()
    }

    fn exact(x: f64) -> Exact {
        cf(&Rat::from_f64(x))
    }

    #[test]
    fn three_raw_and_latent_planes_keep_offset_link_and_attainment_distinct() {
        let p = b([-0.5, 0.5], [[0.; 2]; 3]);
        let latent = run(&p, [1.; 3], ThreePointOffsetTarget::Latent);
        let raw = run(&p, [1.; 3], shared([0.; 2]));
        let new = run(&p, [1.; 3], reset([-0.5, 0.5], [0.; 2]));
        let l = latent.support.unwrap();
        let r = raw.support.unwrap();
        let n = new.support.unwrap();
        assert_eq!(l.support_cf, [-0.5, 2.5].map(exact));
        assert_eq!(r.support_cf, [0., 2.].map(exact));
        assert_eq!(n.support_cf, [-1., 3.].map(exact));
        assert_eq!(
            [
                l.endpoints_attained,
                r.endpoints_attained,
                n.endpoints_attained
            ],
            [[false; 2]; 3]
        );
        assert!(!r.zero_in_support);
        assert!(l.zero_in_support && n.zero_in_support);
        assert_eq!(
            latent.independent_offset.unwrap().support_cf,
            [-1.5, 3.5].map(exact)
        );
        assert_eq!(
            raw.independent_offset.unwrap().support_cf,
            [-2., 4.].map(exact)
        );
        assert_eq!(raw.target_unlinked, Some(n));
        assert_eq!(raw.strict_target_link_gain, Some(true));
        assert_eq!(new.strict_target_link_gain, None);
    }

    #[test]
    fn nonzero_residuals_preserve_open_zero_and_worlds_reconstruct_same_sensor() {
        // Each of the three residual boxes has nonzero width. The upper
        // boundary is real; the lower has infimum zero but is never zero.
        let p = b([-0.5, 0.5], [[-0.125, 0.], [0., 0.125], [-0.125, 0.]]);
        let out = run(&p, [1.; 3], shared([0., 0.125]));
        let s = out.support.unwrap();
        assert_eq!(s.support_cf, [0., 2.5].map(exact));
        assert_eq!(s.endpoints_attained, [false, true]);
        assert!(!s.zero_in_support);
        let [wl, wh] = out.conditioning_worlds.unwrap();
        assert_eq!(wh.past_offset_cf, exact(-0.5));
        assert_eq!(wh.target_offset_cf, Some(wh.past_offset_cf.clone()));
        assert_eq!(wh.latent_past_cf, [1.625, 1.375, 1.625].map(exact));
        assert_eq!(wh.past_residuals_cf, [-0.125, 0.125, -0.125].map(exact));
        assert_eq!(wh.latent_limit_cf, exact(2.875));
        assert_eq!(wh.target_residual_cf, Some(exact(0.125)));
        assert_eq!(wl.latent_past_cf, [1.5; 3].map(exact));
        assert_eq!(wl.past_residuals_cf, [0.; 3].map(exact));
        assert_eq!(wl.latent_limit_cf, exact(0.5));
    }

    #[test]
    fn infeasible_shared_trace_is_not_repaired_with_three_fictitious_offsets() {
        let mut p = b([-2., 2.], [[0.; 2]; 3]);
        p.curvature_cap = 0.;
        let y = [0., 1., 0.];
        let out = run(&p, y, ThreePointOffsetTarget::Latent);
        assert_eq!(out, hold("incompatible_error_box"));
        let fictitious = forecast_three_point_error_box(
            &clock(),
            true,
            Some(0.),
            y.map(Some),
            [Some([-2., 2.]); 3],
        )
        .unwrap();
        assert_eq!(fictitious.status, "issued");
    }

    #[test]
    fn irrational_outer_control_cannot_block_a_valid_exact_forecast() {
        let out = run(
            &b([-0.0625, 0.0625], [[0.; 2]; 3]),
            [-0.75, 0., 0.],
            ThreePointOffsetTarget::Latent,
        );
        assert_eq!(out.status, "issued");
        assert_eq!(
            out.support.unwrap().support_cf,
            [-1.0625, 0.8125].map(exact)
        );
        assert_eq!(
            out.independent_offset_status,
            Some("nonrational_exact_endpoint")
        );
        assert_eq!(out.independent_offset, None);
        assert_eq!(out.strict_width_gain_vs_independent_offsets, None);
    }

    #[test]
    fn huge_asymmetric_translation_never_rounds_or_overflows_before_cancellation() {
        let h = f64::MAX;
        let mut p = b([-h, -h], [[0.; 2]; 3]);
        p.curvature_cap = 0.;
        let out = run(&p, [h; 3], shared([0.; 2]));
        assert_eq!(out.support.unwrap().support_cf, [h, h].map(exact));
        assert_eq!(out.strict_target_link_gain, Some(false));
        let z = Rat::from_f64(h);
        let q = cf(&z.add(&z));
        assert_eq!(
            run(&p, [h; 3], ThreePointOffsetTarget::Latent)
                .support
                .unwrap()
                .support_cf,
            [q.clone(), q]
        );
    }

    #[test]
    fn rectangle_reduces_to_existing_solver_for_identically_zero_offset() {
        for y in [[1., 1., 1.], [-0.75, 0., 0.], [3., -1., 1.]] {
            let e = [[-0.125, 0.], [0., 0.125], [-0.125, 0.]];
            let a =
                forecast_three_point_error_box(&clock(), true, Some(1.), y.map(Some), e.map(Some))
                    .unwrap();
            let b = run(&b([0.; 2], e), y, ThreePointOffsetTarget::Latent);
            assert_eq!(b.status, a.status);
            if let Some(s) = b.support {
                assert_eq!(Some(s.support_cf), a.support_cf);
                assert_eq!(Some(s.endpoints_attained), a.endpoints_attained);
                assert_eq!(b.strict_set_gain_vs_independent_offsets, Some(false));
            }
        }
    }

    #[test]
    fn absent_or_late_target_and_independent_qualification_never_default_to_zero() {
        let no = ThreePointOffsetTarget::ResetRaw {
            qualification: qualification(),
            residual: None,
            new_offset: None,
        };
        assert_eq!(
            run(&b([0.; 2], [[0.; 2]; 3]), [0.; 3], no),
            hold("missing_target_reset_bounds")
        );
        let no = ThreePointOffsetTarget::SharedRaw {
            qualification: qualification(),
            residual: None,
        };
        assert_eq!(
            run(&b([0.; 2], [[0.; 2]; 3]), [0.; 3], no),
            hold("missing_target_residual")
        );
        let late = ThreePointOffsetTarget::SharedRaw {
            qualification: RawOffsetQualification {
                independently_qualified: true,
                model_available_at_s: Some(0.25),
            },
            residual: Some([f64::NAN; 2]),
        };
        assert_eq!(
            run(&b([1., -1.], [[0.; 2]; 3]), [f64::NAN; 3], late),
            hold("target_model_not_available_at_issue")
        );
        let bogus = b([1., -1.], [[0.; 2]; 3]);
        assert_eq!(
            forecast_three_point_shared_offset(&clock(), false, Some(&bogus), [None; 3], &late)
                .unwrap(),
            hold("unqualified_common_offset")
        );
    }
}
