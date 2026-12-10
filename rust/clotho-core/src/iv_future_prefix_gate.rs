//! A prospective point forecast with a prefix already known at planning and
//! an independently known right-end constraint (a value or hard interval).
//! No numerical midpoint is substituted for an interval. The right pin is not a future
//! measurement. Both arms use exactly the same prefix, physical target and
//! issue time. One registered optional probe has an additive hard error
//! interval, not a variance. Silence is declared noninformative.
//!
//! Write P for the cold reachable probe interval, Q for the target interval,
//! and v=L*(target_time-probe_time). A report y of x with error in [l,h]
//! permits precisely Q intersect [y-h-v, y-l+v], provided that P intersects
//! [y-h,y-l]. Indeed the three probe intervals P, [y-h,y-l], [q-v,q+v]
//! have a common point if every pair intersects. Each common (x,q) extends
//! the same given prefix to the right pin by piecewise linear interpolation.
//! Thus the sharp worst on-time width is min(width(Q), 2v+h-l). A witness
//! report is min(max(P)+h,min(Q)+v+h): its band begins at min(Q), or it
//! covers the entire right part when clipped. No centered bridge assumption.
//!
//! A point at or beyond the target is not a prospective calibration. The
//! plan can promise the on-time bound only under explicit delivery premises;
//! a late or missing actual report still returns the original cold support.
//! Clock order and that the stated future pin is an exogenous hard constraint
//! rather than a subsequently learned value remain external qualifications.

use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};

type Band = [Rat; 2];
pub type FutureWitness = [[Exact; 2]; 2];

fn f(x: f64) -> Rat {
    Rat::from_f64(x)
}
fn width(x: &Band) -> Rat {
    x[1].sub(&x[0])
}
fn encoded(x: &Band) -> [Exact; 2] {
    [cf(&x[0]), cf(&x[1])]
}
fn joined(a: &Band, b: &Band) -> Band {
    [
        a[0].clone().max(b[0].clone()),
        a[1].clone().min(b[1].clone()),
    ]
}
fn expanded(x: &Band, r: &Rat) -> Band {
    [x[0].sub(r), x[1].add(r)]
}
fn point(x: &Rat) -> Band {
    [x.clone(), x.clone()]
}
fn ordered(a: f64, b: f64, ties: bool) -> bool {
    a < b || (ties && a == b)
}
fn id_valid(s: &str) -> bool {
    !s.is_empty() && s.len() <= 160 && s.trim() == s && !s.chars().any(char::is_control)
}

/// All physical times refer to one registered common clock; null evidence
/// never means zero latency. The right pin must be available *as a prior*.
#[derive(Clone, Copy, Debug)]
pub struct FuturePrefixConfig {
    pub plan_at: f64,
    pub issue_at: f64,
    pub target_at: f64,
    pub endpoint_at: f64,
    pub endpoint_value: f64,
    pub endpoint_prior_available_at: Option<f64>,
    pub rate: Option<f64>,
    pub external_endpoint_prior: bool,
    pub assumptions_qualified: bool,
    pub qualified_clock: bool,
    pub ordered_ties: bool,
    pub noninformative_missing: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct PrefixPoint {
    pub event_at: f64,
    pub value: f64,
    pub available_at: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct FutureProbe {
    pub id: String,
    pub event_at: f64,
    /// y = x + error, inclusive. Asymmetry and a known offset are allowed.
    pub error: [f64; 2],
    pub latest_available_at: Option<f64>,
    pub may_drop: bool,
    /// Whether delivery timing is on the registered common clock.
    pub same_clock: bool,
}

#[derive(Clone, Debug)]
pub struct FutureProbeReceipt {
    pub id: String,
    pub event_at: f64,
    pub available_at: Option<f64>,
    pub same_clock: bool,
    pub report: f64,
}

#[derive(Clone, Debug)]
struct Geometry {
    p: Band,
    q: Band,
    v: Rat,
    error: Band,
    threshold: Option<Rat>,
    right: Band,
    target_to_right: Rat,
}
impl Geometry {
    fn project(&self, p: &Band) -> Band {
        joined(&self.q, &expanded(p, &self.v))
    }
    fn rights(&self, q: &Band) -> [Exact; 2] {
        std::array::from_fn(|i| {
            let possible = joined(&self.right, &expanded(&point(&q[i]), &self.target_to_right));
            debug_assert!(possible[0] <= possible[1]);
            cf(&possible[0])
        })
    }
    fn observations(&self, y: &Rat) -> Band {
        joined(&self.p, &[y.sub(&self.error[1]), y.sub(&self.error[0])])
    }
    /// Witnesses are actual (probe_value,target_value) for low then high
    /// target. All earlier knots and the later right pin stay unchanged.
    fn witness(&self, p: &Band, q: &Band) -> FutureWitness {
        std::array::from_fn(|i| {
            let joint = joined(p, &expanded(&point(&q[i]), &self.v));
            debug_assert!(joint[0] <= joint[1]);
            [cf(&joint[0]), cf(&q[i])]
        })
    }
}

#[derive(Clone, Debug)]
pub struct FuturePrefixPlan {
    status: &'static str,
    timing: &'static str,
    geometry: Option<Geometry>,
    conditional: Option<(Rat, Band)>,
    guaranteed: Option<Rat>,
    cfg: FuturePrefixConfig,
    probe: FutureProbe,
}

impl FuturePrefixPlan {
    pub fn status(&self) -> &'static str {
        self.status
    }
    pub fn arrival_status(&self) -> &'static str {
        self.timing
    }
    pub fn prior_cf(&self) -> Option<[Exact; 2]> {
        self.geometry.as_ref().map(|g| encoded(&g.q))
    }
    pub fn prior_width_cf(&self) -> Option<Exact> {
        self.geometry.as_ref().map(|g| cf(&width(&g.q)))
    }
    pub fn prior_paths_cf(&self) -> Option<FutureWitness> {
        self.geometry.as_ref().map(|g| g.witness(&g.p, &g.q))
    }
    /// Witness right-end value for each of the two prior target endpoints.
    pub fn prior_right_endpoints_cf(&self) -> Option<[Exact; 2]> {
        self.geometry.as_ref().map(|g| g.rights(&g.q))
    }
    /// Strict physical event threshold, conditional on a qualified on-time
    /// receipt. None if no event strictly before the target can guarantee gain.
    pub fn strict_event_after_cf(&self) -> Option<Exact> {
        self.geometry
            .as_ref()
            .and_then(|g| g.threshold.as_ref().map(cf))
    }
    pub fn on_time_width_cf(&self) -> Option<Exact> {
        self.conditional.as_ref().map(|(_, q)| cf(&width(q)))
    }
    pub fn guaranteed_width_cf(&self) -> Option<Exact> {
        self.guaranteed.as_ref().map(cf)
    }
    pub fn strict_guaranteed_gain(&self) -> Option<bool> {
        self.guaranteed
            .as_ref()
            .zip(self.geometry.as_ref())
            .map(|(w, g)| *w < width(&g.q))
    }
    /// A hypothetical common report attaining the worst conditional width,
    /// not a value that was used at planning or measured by an instrument.
    pub fn worst_report_cf(&self) -> Option<Exact> {
        self.conditional.as_ref().map(|(y, _)| cf(y))
    }
    pub fn worst_section_cf(&self) -> Option<[Exact; 2]> {
        self.conditional.as_ref().map(|(_, q)| encoded(q))
    }
    pub fn worst_right_endpoints_cf(&self) -> Option<[Exact; 2]> {
        self.geometry
            .as_ref()
            .zip(self.conditional.as_ref())
            .map(|(g, (_, q))| g.rights(q))
    }
    pub fn worst_paths_cf(&self) -> Option<FutureWitness> {
        self.geometry
            .as_ref()
            .zip(self.conditional.as_ref())
            .map(|(g, (y, q))| g.witness(&g.observations(y), q))
    }
    /// A held target, optionally using exactly the preregistered probe as of
    /// issue. It is still valid to *receive* an opportunistic on-time result
    /// even when delivery could not be guaranteed at planning.
    pub fn issue(&self, receipt: Option<FutureProbeReceipt>) -> Result<FuturePrefixIssue, String> {
        let Some(g)=&self.geometry else { return Ok(FuturePrefixIssue::none(self.status)); };
        let cold = || FuturePrefixIssue {
            status: "cold_no_qualified_receipt",
            support: Some(encoded(&g.q)),
            paths: Some(g.witness(&g.p, &g.q)),
            right: Some(g.rights(&g.q)),
        };
        let Some(r)=receipt else {return Ok(cold());};
        if r.id != self.probe.id || !r.event_at.is_finite() || r.event_at != self.probe.event_at {
            return Err("Receipt does not identify the registered probe and event".into());
        }
        if r.available_at.map_or(false, |t| {
            !t.is_finite() || (r.same_clock && self.probe.same_clock && t < r.event_at)
        }) {
            return Err("Invalid probe availability".into());
        }
        if self.conditional.is_none()
            || !r.same_clock
            || r.available_at.map_or(true, |t| {
                !ordered(r.event_at, t, self.cfg.ordered_ties)
                    || !ordered(t, self.cfg.issue_at, self.cfg.ordered_ties)
            })
        {
            return Ok(cold());
        }
        if !r.report.is_finite() {
            return Err("An admitted report must be finite".into());
        }
        let p = g.observations(&f(r.report));
        if p[0] > p[1] {
            return Ok(FuturePrefixIssue::none("incompatible_qualified_report"));
        }
        let q = g.project(&p);
        Ok(FuturePrefixIssue {
            status: "conditioned_before_target",
            support: Some(encoded(&q)),
            paths: Some(g.witness(&p, &q)),
            right: Some(g.rights(&q)),
        })
    }
}

#[derive(Clone, Debug)]
pub struct FuturePrefixIssue {
    status: &'static str,
    support: Option<[Exact; 2]>,
    paths: Option<FutureWitness>,
    right: Option<[Exact; 2]>,
}
impl FuturePrefixIssue {
    fn none(status: &'static str) -> Self {
        Self {
            status,
            support: None,
            paths: None,
            right: None,
        }
    }
    pub fn status(&self) -> &'static str {
        self.status
    }
    pub fn support_cf(&self) -> Option<[Exact; 2]> {
        self.support.clone()
    }
    pub fn paths_cf(&self) -> Option<FutureWitness> {
        self.paths.clone()
    }
    pub fn right_endpoints_cf(&self) -> Option<[Exact; 2]> {
        self.right.clone()
    }
}

/// State consists of a feasible already-known exact prefix, a hard Lipschitz
/// rate, and an independently pinned future endpoint. Earlier exact readings
/// cannot further narrow the target once the compatible last point is known;
/// they are nevertheless checked for visibility and physical consistency.
pub fn plan_future_prefix(
    cfg: FuturePrefixConfig,
    prefix: &[PrefixPoint],
    probe: FutureProbe,
) -> Result<FuturePrefixPlan, String> {
    plan_future_prefix_band(cfg, prefix, probe, [cfg.endpoint_value; 2])
}

/// Treat the *entire* independently known right-end interval as the constraint.
/// The legacy configuration's endpoint_value must be a finite representative
/// inside this interval for consistent metadata; it does not constrain the
/// physical path, the achieved width, or witnesses in this method.
pub fn plan_future_prefix_band(
    cfg: FuturePrefixConfig,
    prefix: &[PrefixPoint],
    probe: FutureProbe,
    endpoint_band: [f64; 2],
) -> Result<FuturePrefixPlan, String> {
    if prefix.is_empty()
        || prefix.len() > 256
        || !id_valid(&probe.id)
        || [
            cfg.plan_at,
            cfg.issue_at,
            cfg.target_at,
            cfg.endpoint_at,
            cfg.endpoint_value,
            probe.event_at,
            probe.error[0],
            probe.error[1],
        ]
        .iter()
        .any(|v| !v.is_finite())
        || endpoint_band.iter().any(|x| !x.is_finite())
        || endpoint_band[0] > cfg.endpoint_value
        || cfg.endpoint_value > endpoint_band[1]
        || cfg.plan_at > cfg.issue_at
        || cfg.endpoint_at <= cfg.target_at
        || cfg
            .endpoint_prior_available_at
            .map_or(false, |x| !x.is_finite())
        || cfg.rate.map_or(false, |x| !x.is_finite() || x < 0.)
        || probe.error[0] > probe.error[1]
        || probe.event_at < cfg.plan_at
        || probe.latest_available_at.map_or(false, |t| {
            !t.is_finite() || (probe.same_clock && t < probe.event_at)
        })
        || prefix.windows(2).any(|p| p[0].event_at >= p[1].event_at)
        || prefix.iter().any(|p| {
            !p.event_at.is_finite()
                || !p.value.is_finite()
                || p.available_at
                    .map_or(false, |t| !t.is_finite() || t < p.event_at)
        })
    {
        return Err(
            "Expected finite ordered prefix, forecast clock, right pin, and registered probe"
                .into(),
        );
    }
    let mut plan = FuturePrefixPlan {
        status: "unqualified_forward_model",
        timing: "unavailable",
        geometry: None,
        conditional: None,
        guaranteed: None,
        cfg,
        probe,
    };
    if !cfg.assumptions_qualified || !cfg.noninformative_missing || !cfg.qualified_clock {
        return Ok(plan);
    }
    if cfg.issue_at >= cfg.target_at || plan.probe.event_at >= cfg.target_at {
        plan.status = "not_strictly_before_target";
        return Ok(plan);
    }
    if !cfg.external_endpoint_prior
        || cfg
            .endpoint_prior_available_at
            .map_or(true, |t| !ordered(t, cfg.plan_at, cfg.ordered_ties))
    {
        plan.status = "right_endpoint_not_known_as_prior";
        return Ok(plan);
    }
    if prefix.iter().any(|p| {
        p.available_at.map_or(true, |t| {
            !ordered(p.event_at, t, cfg.ordered_ties) || !ordered(t, cfg.plan_at, cfg.ordered_ties)
        })
    }) {
        plan.status = "prefix_not_available_at_plan";
        return Ok(plan);
    }
    let Some(rate)=cfg.rate.map(f) else {plan.status="missing_rate";return Ok(plan);};
    let radius = |a: f64, b: f64| f(b).sub(&f(a)).mul(&rate);
    let viable = |a: f64, x: f64, b: f64, y: f64| {
        let d = f(x).sub(&f(y));
        let v = radius(a, b);
        d <= v && f(0.).sub(&d) <= v
    };
    let last = prefix.last().expect("nonempty prefix");
    let initial = point(&f(last.value));
    let right = endpoint_band.map(f);
    let feasible_right = joined(
        &right,
        &expanded(&initial, &radius(last.event_at, cfg.endpoint_at)),
    );
    if prefix
        .windows(2)
        .any(|p| !viable(p[0].event_at, p[0].value, p[1].event_at, p[1].value))
        || feasible_right[0] > feasible_right[1]
    {
        plan.status = "incompatible_pinned_path";
        return Ok(plan);
    }
    let support = |t: f64| {
        joined(
            &expanded(&initial, &radius(last.event_at, t)),
            &expanded(&right, &radius(t, cfg.endpoint_at)),
        )
    };
    let p = support(plan.probe.event_at);
    let q = support(cfg.target_at);
    let cold_width = width(&q);
    let e = plan.probe.error.map(f);
    let span = width(&e);
    let threshold = if rate > f(0.) && cold_width > span {
        Some(f(cfg.target_at).sub(&cold_width.sub(&span).div(&rate.add(&rate))))
    } else {
        None
    };
    let g = Geometry {
        p,
        q,
        v: radius(plan.probe.event_at, cfg.target_at),
        error: e,
        threshold,
        right,
        target_to_right: radius(cfg.target_at, cfg.endpoint_at),
    };
    plan.timing = if !plan.probe.same_clock {
        "foreign_receipt_clock"
    } else if !ordered(cfg.plan_at, plan.probe.event_at, cfg.ordered_ties)
        || !ordered(plan.probe.event_at, cfg.issue_at, cfg.ordered_ties)
    {
        "not_observable_by_issue"
    } else if plan.probe.may_drop {
        "may_drop"
    } else if plan.probe.latest_available_at.map_or(true, |t| {
        !ordered(plan.probe.event_at, t, cfg.ordered_ties)
            || !ordered(t, cfg.issue_at, cfg.ordered_ties)
    }) {
        "no_timely_delivery_bound"
    } else {
        "guaranteed_by_issue"
    };
    if plan.timing != "foreign_receipt_clock" && plan.timing != "not_observable_by_issue" {
        let y = g.p[1]
            .add(&g.error[1])
            .min(g.q[0].add(&g.v).add(&g.error[1]));
        let pp = g.observations(&y);
        let qq = g.project(&pp);
        if pp[0] > pp[1]
            || qq[0] > qq[1]
            || width(&qq) != cold_width.clone().min(g.v.add(&g.v).add(&span))
        {
            return Err("Failed exact worst-report reconstruction".into());
        }
        plan.conditional = Some((y, qq));
    }
    let guaranteed = if plan.timing == "guaranteed_by_issue" {
        width(&plan.conditional.as_ref().expect("on-time candidate").1)
    } else {
        cold_width.clone()
    };
    plan.status = if guaranteed < cold_width {
        "strict_guaranteed_gain"
    } else {
        "no_guaranteed_gain"
    };
    plan.guaranteed = Some(guaranteed);
    plan.geometry = Some(g);
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg() -> FuturePrefixConfig {
        FuturePrefixConfig {
            plan_at: 2.,
            issue_at: 2.875,
            target_at: 3.,
            endpoint_at: 4.,
            endpoint_value: 3.,
            endpoint_prior_available_at: Some(-1.),
            rate: Some(1.),
            external_endpoint_prior: true,
            assumptions_qualified: true,
            qualified_clock: true,
            ordered_ties: true,
            noninformative_missing: true,
        }
    }
    fn prefix() -> [PrefixPoint; 3] {
        [0., 1., 2.].map(|t| PrefixPoint {
            event_at: t,
            value: t,
            available_at: Some(t),
        })
    }
    fn op(t: f64, lo: f64, hi: f64) -> FutureProbe {
        FutureProbe {
            id: "cal".into(),
            event_at: t,
            error: [lo, hi],
            latest_available_at: Some(t),
            same_clock: true,
            may_drop: false,
        }
    }
    fn rec(t: f64, y: f64, arrival: Option<f64>) -> FutureProbeReceipt {
        FutureProbeReceipt {
            id: "cal".into(),
            event_at: t,
            report: y,
            available_at: arrival,
            same_clock: true,
        }
    }
    fn b(lo: f64, hi: f64) -> Option<[Exact; 2]> {
        Some([cf(&f(lo)), cf(&f(hi))])
    }
    #[test]
    fn genuine_time_gate_keeps_the_complete_prefix_constant() {
        let p = plan_future_prefix(cfg(), &prefix(), op(2.75, -0.0625, 0.0625)).unwrap();
        assert_eq!(p.prior_cf(), b(2., 3.));
        assert_eq!(p.status(), "strict_guaranteed_gain");
        assert_eq!(p.on_time_width_cf(), Some(cf(&f(0.625))));
        assert_eq!(p.guaranteed_width_cf(), p.on_time_width_cf());
        assert_eq!(p.strict_event_after_cf(), Some(cf(&f(2.5625))));
        assert_eq!(p.worst_report_cf(), Some(cf(&f(2.3125))));
        assert_eq!(p.worst_section_cf(), b(2., 2.625));
        let issued = p.issue(Some(rec(2.75, 2.3125, Some(2.8125)))).unwrap();
        assert_eq!(issued.support_cf(), p.worst_section_cf());
        assert_eq!(issued.paths_cf(), p.worst_paths_cf());
        assert_eq!(
            issued.paths_cf(),
            Some([[cf(&f(2.25)), cf(&f(2.))], [cf(&f(2.375)), cf(&f(2.625))]])
        );
        // Even the entire past supplied here has no stricter future support
        // than the final exact prefix knot. No such reduction for noisy pins.
        let single = plan_future_prefix(cfg(), &prefix()[2..], op(2.75, -0.0625, 0.0625)).unwrap();
        assert_eq!(
            (single.prior_cf(), single.worst_paths_cf()),
            (p.prior_cf(), p.worst_paths_cf())
        );
        for time in [2., 2.25, 2.5, 2.5625] {
            let early = plan_future_prefix(cfg(), &prefix(), op(time, -0.0625, 0.0625)).unwrap();
            assert_eq!(early.guaranteed_width_cf(), Some(cf(&f(1.))));
            assert_eq!(early.strict_guaranteed_gain(), Some(false));
        }
    }
    #[test]
    fn promised_vs_actual_receipt_and_signed_errors() {
        let mut probe = op(2.75, 0.25, 0.375);
        probe.may_drop = true;
        let p = plan_future_prefix(cfg(), &prefix(), probe).unwrap();
        assert_eq!(p.arrival_status(), "may_drop");
        assert_eq!(p.guaranteed_width_cf(), Some(cf(&f(1.))));
        assert_eq!(p.on_time_width_cf(), Some(cf(&f(0.625))));
        assert_eq!(p.worst_report_cf(), Some(cf(&f(2.625))));
        assert_eq!(
            p.issue(Some(rec(2.75, 2.625, Some(2.875))))
                .unwrap()
                .support_cf(),
            b(2., 2.625)
        );
        let orig = p.issue(None).unwrap();
        for y in [f64::NAN, f64::INFINITY, -1000., 1000.] {
            let mut foreign = rec(2.75, y, Some(1.));
            foreign.same_clock = false;
            for r in [foreign, rec(2.75, y, None), rec(2.75, y, Some(3.5))] {
                let x = p.issue(Some(r)).unwrap();
                assert_eq!(
                    (x.status(), x.support_cf(), x.paths_cf()),
                    (orig.status(), orig.support_cf(), orig.paths_cf())
                );
            }
        }
        let no = p.issue(Some(rec(2.75, 5., Some(2.8)))).unwrap();
        assert_eq!(no.status(), "incompatible_qualified_report");
        assert!(no.paths_cf().is_none());
        let mut wrong = rec(2.75, 2.625, Some(2.8));
        wrong.id = "other".into();
        assert!(p.issue(Some(wrong)).is_err());
    }
    #[test]
    fn no_future_measurements_no_retroactive_issues() {
        let mut c = cfg();
        c.issue_at = c.target_at;
        assert_eq!(
            plan_future_prefix(c, &prefix(), op(2.75, 0., 0.))
                .unwrap()
                .status(),
            "not_strictly_before_target"
        );
        assert_eq!(
            plan_future_prefix(cfg(), &prefix(), op(3., 0., 0.))
                .unwrap()
                .status(),
            "not_strictly_before_target"
        );
        let mut c = cfg();
        c.external_endpoint_prior = false;
        assert!(plan_future_prefix(c, &prefix(), op(2.75, 0., 0.))
            .unwrap()
            .prior_cf()
            .is_none());
        c = cfg();
        c.endpoint_prior_available_at = Some(4.);
        assert_eq!(
            plan_future_prefix(c, &prefix(), op(2.75, 0., 0.))
                .unwrap()
                .status(),
            "right_endpoint_not_known_as_prior"
        );
        let mut pp = prefix();
        pp[1].value = 1.5;
        assert_eq!(
            plan_future_prefix(cfg(), &pp, op(2.75, 0., 0.))
                .unwrap()
                .status(),
            "incompatible_pinned_path"
        );
        pp[1].available_at = Some(2.1);
        assert_eq!(
            plan_future_prefix(cfg(), &pp, op(2.75, 0., 0.))
                .unwrap()
                .status(),
            "prefix_not_available_at_plan"
        );
        let mut c = cfg();
        c.ordered_ties = false;
        assert_eq!(
            plan_future_prefix(c, &prefix(), op(2.75, 0., 0.))
                .unwrap()
                .status(),
            "prefix_not_available_at_plan"
        );
        let mut c = cfg();
        c.endpoint_value = 0.;
        c.rate = Some(0.);
        let pp = [PrefixPoint {
            event_at: 0.,
            value: 0.,
            available_at: Some(0.125),
        }];
        let p = plan_future_prefix(c, &pp, op(2.75, 0., 0.)).unwrap();
        assert_eq!(p.guaranteed_width_cf(), Some(cf(&f(0.))));
        assert_eq!(p.strict_event_after_cf(), None);
    }
    #[test]
    fn true_right_tolerance_does_not_consume_a_nominal_as_a_future_measurement() {
        let c = cfg();
        let p = plan_future_prefix_band(c, &prefix(), op(2.75, 0., 0.), [2.5, 3.5]).unwrap();
        assert_eq!(p.prior_cf(), b(1.5, 3.));
        assert_eq!(p.prior_right_endpoints_cf(), b(2.5, 2.5));
        let issue = p.issue(Some(rec(2.75, 2., Some(2.8125)))).unwrap();
        assert_eq!(issue.support_cf(), b(1.75, 2.25));
        assert_eq!(issue.right_endpoints_cf(), b(2.5, 2.5));
        let nominal = plan_future_prefix(c, &prefix(), op(2.75, 0., 0.)).unwrap();
        assert_eq!(
            nominal
                .issue(Some(rec(2.75, 2., Some(2.8125))))
                .unwrap()
                .support_cf(),
            b(2., 2.25)
        );
        let mut alternate = c;
        alternate.endpoint_value = 3.5;
        let same =
            plan_future_prefix_band(alternate, &prefix(), op(2.75, 0., 0.), [2.5, 3.5]).unwrap();
        assert_eq!(
            (p.worst_paths_cf(), p.worst_right_endpoints_cf()),
            (same.worst_paths_cf(), same.worst_right_endpoints_cf())
        );
        let wide = plan_future_prefix_band(c, &prefix(), op(2.75, 0., 0.), [-10., 10.]).unwrap();
        assert_eq!(wide.prior_cf(), b(1., 3.));
        // Distinct extremizers may need distinct right-end values.
        assert_eq!(wide.prior_right_endpoints_cf(), b(0., 2.));
        assert!(plan_future_prefix_band(c, &prefix(), op(2.75, 0., 0.), [3.5, 4.]).is_err());
    }
    #[test]
    fn exact_issues_match_original_two_value_enumeration() {
        // With integer times, rate, anchors, signed errors and reports, the
        // original (probe,target) strips have integer attainable extrema;
        // count and verify every feasible and infeasible held report here.
        let mut cases = 0;
        let mut strict = 0;
        for rate in 1..=2i32 {
            for right in [-4i32, -1, 0, 2, 5] {
                for t in [1i32, 2, 3, 4] {
                    for (el, eh) in [(-2i32, -1i32), (1, 1), (-1, 2)] {
                        let c = FuturePrefixConfig {
                            plan_at: 0.,
                            issue_at: 4.5,
                            target_at: 5.,
                            endpoint_at: 7.,
                            endpoint_value: right as f64,
                            endpoint_prior_available_at: Some(-1.),
                            rate: Some(rate as f64),
                            external_endpoint_prior: true,
                            assumptions_qualified: true,
                            qualified_clock: true,
                            ordered_ties: true,
                            noninformative_missing: true,
                        };
                        let pp = [PrefixPoint {
                            event_at: 0.,
                            value: 0.,
                            available_at: Some(0.),
                        }];
                        let p =
                            plan_future_prefix(c, &pp, op(t as f64, el as f64, eh as f64)).unwrap();
                        let mut worst = 0;
                        for y in -12..=12 {
                            let mut world = vec![];
                            for x in -rate * t..=rate * t {
                                if y - x < el || y - x > eh {
                                    continue;
                                }
                                for q in (x - rate * (5 - t))..=(x + rate * (5 - t)) {
                                    if (right - q).abs() <= 2 * rate {
                                        world.push((x, q));
                                    }
                                }
                            }
                            let issued =
                                p.issue(Some(rec(t as f64, y as f64, Some(4.25)))).unwrap();
                            if world.is_empty() {
                                assert_eq!(issued.status(), "incompatible_qualified_report");
                            } else {
                                let lo = world.iter().map(|p| p.1).min().unwrap();
                                let hi = world.iter().map(|p| p.1).max().unwrap();
                                assert_eq!(issued.support_cf(), b(lo as f64, hi as f64));
                                let w = issued.paths_cf().unwrap();
                                for (s, endpoint) in [lo, hi].iter().enumerate() {
                                    assert!(world.iter().any(|(x, q)| q == endpoint
                                        && w[s] == [cf(&f(*x as f64)), cf(&f(*q as f64))]));
                                }
                                worst = worst.max(hi - lo);
                            }
                            cases += 1;
                        }
                        assert_eq!(p.on_time_width_cf(), Some(cf(&f(worst as f64))));
                        strict += usize::from(p.strict_guaranteed_gain() == Some(true));
                    }
                }
            }
        }
        assert_eq!(cases, 3000);
        assert!(strict > 0);
    }
}
