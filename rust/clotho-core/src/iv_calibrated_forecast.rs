//! Apply a split-calibrated joint rate/right-end score to a *prospective*
//! query. The rank statement is a marginal statement about a new exchangeable
//! physical owner for the frozen protocol; it is not a hard Lipschitz law,
//! continuous-time regularity, an individual-device or conditional-on-receipt
//! guarantee. Repeats of a single owner are not new calibration owners.
//!
//! The link from score to target coverage is conditional on all required
//! prefix, probe, target and right-end knots being in the registered score
//! protocol (or on a separately justified path bound), on truthful external
//! clock/availability and bounded probe error, and on the held owner's joint
//! score being covered. A post-hoc right-end measurement is not a prior.
//! Knowing a calibration file exists at issue is insufficient: it, the base
//! rate, the prior band, and the prefix must be available *at planning*.
//!
//! The legacy bridge operates on finite binary64 inputs. Compute exact
//! calibrated limits, then use their narrowest outward binary64 enclosure.
//! Report both, so the bridge is sharp for its *issued enclosure*, never
//! advertised as sharp for the unrounded exact cutoff. The query itself has
//! no target outcome argument. The optional receipt is admitted only at issue.

use crate::{
    iv_future_prefix_gate::{plan_future_prefix_band, FuturePrefixConfig, FuturePrefixIssue,
        FuturePrefixPlan, FutureProbe, FutureProbeReceipt, FutureWitness, PrefixPoint},
    iv_joint_forecast_calibration::JointForecastCalibration,
    iv_short_clock_moments::Exact,
    iv_square_joint_exact_triplet::cf,
};

/// Text code for reporting the scope independently of any realized issue.
pub const COVERAGE_SCOPE: &str = "marginal_registered_joint_score_for_exchangeable_physical_owners";

#[derive(Clone, Debug)]
pub struct CalibratedForecastContext {
    /// Registered *physical* held owner; the fitted roster already checked
    /// string-disjointness from the design and calibration owner sets.
    pub held_owner: String,
    pub protocol_id: String,
    /// Provenance of the held owner's prospective base rate on the common clock.
    pub base_rate_available_at: Option<f64>,
    /// External attestation: physical aliases do not cross splits; owners are
    /// exchangeable (independent units, or a valid exchangeable design); base
    /// model, scales, complete scored knot roster and endpoint definition were
    /// frozen without calibration/held outcomes; query matches that protocol.
    /// A matching string alone cannot establish any of these statements.
    pub owner_protocol_qualified: bool,
}

#[derive(Clone, Debug)]
pub struct CalibratedForecastPlan {
    status: &'static str,
    evidence: &'static str,
    limits: Option<(f64, [f64; 2])>,
    exact: Option<(Exact, [Exact; 2])>,
    geometry: Option<FuturePrefixPlan>,
}

impl CalibratedForecastPlan {
    /// Planning result, not a statement that a timely report was received.
    pub fn status(&self) -> &'static str { self.status }
    /// Artifact evidence only; `finite_joint_owner_rank` alone never issues a
    /// forecast or establishes exchangeability of a proposed deployment.
    pub fn evidence_status(&self) -> &'static str { self.evidence }
    /// Binary64 outer limits passed to the bridge, if they were available.
    pub fn limits(&self) -> Option<(f64, [f64; 2])> { self.limits }
    /// Calibrated but *unrounded* bounds; may exist while a finite outer
    /// binary64 enclosure cannot be represented and no forecast is issued.
    pub fn limits_cf(&self) -> Option<(Exact, [Exact; 2])> { self.exact.clone() }
    /// Reachability/width claims of this object are conditional on the joint
    /// calibrated score event and the external probe/clock assumptions.
    pub fn geometry(&self) -> Option<&FuturePrefixPlan> { self.geometry.as_ref() }
    pub fn issue(&self, receipt: Option<FutureProbeReceipt>) -> Result<CalibratedForecastIssue, String> {
        let raw = self.geometry.as_ref().map(|g| g.issue(receipt)).transpose()?;
        let status = raw.as_ref().map_or(self.status, FuturePrefixIssue::status);
        Ok(CalibratedForecastIssue { status, raw })
    }
}

#[derive(Clone, Debug)]
pub struct CalibratedForecastIssue { status: &'static str, raw: Option<FuturePrefixIssue> }

impl CalibratedForecastIssue {
    pub fn status(&self) -> &'static str { self.status }
    pub fn support_cf(&self) -> Option<[Exact; 2]> {
        self.raw.as_ref().and_then(FuturePrefixIssue::support_cf)
    }
    pub fn paths_cf(&self) -> Option<FutureWitness> {
        self.raw.as_ref().and_then(FuturePrefixIssue::paths_cf)
    }
    pub fn right_endpoints_cf(&self) -> Option<[Exact; 2]> {
        self.raw.as_ref().and_then(FuturePrefixIssue::right_endpoints_cf)
    }
}

fn by(t: f64, as_of: f64, qualified_tie: bool) -> bool {
    t < as_of || (qualified_tie && t == as_of)
}

/// Same `prefix`, signed error model, physical target and issue clock for the
/// no-receipt and timely-receipt arms. `cfg.rate` is a **base** rate, not an
/// asserted universal limit. `base_right_band` must be a genuinely prospective
/// model band; `cfg.endpoint_value` is only metadata inside that *base* band.
/// `cfg.assumptions_qualified` attests nonstatistical forward premises, not
/// certainty of a learned bound; `cfg.qualified_clock` covers the artifact and
/// all baseline availability stamps as well as the underlying forecast clock.
pub fn plan_calibrated_forecast(
    cal: &JointForecastCalibration, ctx: &CalibratedForecastContext, cfg: FuturePrefixConfig,
    prefix: &[PrefixPoint], probe: FutureProbe, base_right_band: [f64; 2],
) -> Result<CalibratedForecastPlan, String> {
    let evidence = if !cal.is_qualified() { "unqualified_calibration_evidence" }
        else if !cal.is_finite() { "no_finite_joint_rank" } else { "finite_joint_owner_rank" };
    let hold = |status| CalibratedForecastPlan { status, evidence, exact:None, limits:None, geometry:None };
    if !cfg.plan_at.is_finite() || !cfg.issue_at.is_finite() || !cfg.target_at.is_finite()
        || !cfg.endpoint_at.is_finite() || !probe.event_at.is_finite()
        || cfg.plan_at > cfg.issue_at || cfg.endpoint_at <= cfg.target_at
        || probe.event_at < cfg.plan_at || prefix.is_empty() || prefix.len() > 256 {
        return Err("Expected finite ordered planning/issue/target/endpoint clocks and a nonempty bounded prefix".into());
    }
    if evidence != "finite_joint_owner_rank" { return Ok(hold(evidence)); }
    if ctx.protocol_id != cal.protocol_id() { return Ok(hold("protocol_mismatch")); }
    if !cal.is_registered_held_owner(&ctx.held_owner) { return Ok(hold("not_registered_held_owner")); }
    if !ctx.owner_protocol_qualified { return Ok(hold("unqualified_owner_protocol")); }
    if !cfg.qualified_clock { return Ok(hold("unqualified_forecast_clock")); }
    if !cfg.assumptions_qualified || !cfg.noninformative_missing { return Ok(hold("unqualified_forward_model")); }
    if cfg.issue_at >= cfg.target_at || probe.event_at >= cfg.target_at {
        return Ok(hold("not_strictly_before_target"));
    }
    if !by(cal.available_at(), cfg.plan_at, cfg.ordered_ties) {
        return Ok(hold("calibration_not_available_at_plan"));
    }
    if [ctx.base_rate_available_at, cfg.endpoint_prior_available_at].iter().flatten().any(|t| !t.is_finite()) {
        return Err("Any supplied base-parameter availability must be finite".into());
    }
    if !cfg.external_endpoint_prior || !cfg.endpoint_prior_available_at.map_or(false, |t| by(t, cfg.plan_at, cfg.ordered_ties)) {
        return Ok(hold("right_endpoint_not_known_as_prior"));
    }
    if !ctx.base_rate_available_at.map_or(false, |t| by(t, cfg.plan_at, cfg.ordered_ties)) {
        return Ok(hold("base_rate_not_available_at_plan"));
    }
    // Reject/mask on metadata before inspecting any prefix value or exposing
    // even a nuisance limit derived from a future input.
    for p in prefix {
        if !p.event_at.is_finite() || p.available_at.map_or(false, |t| !t.is_finite() || t < p.event_at) {
            return Err("Invalid timestamp for prefix evidence".into());
        }
        if !p.available_at.map_or(false, |t| by(p.event_at, t, cfg.ordered_ties) && by(t, cfg.plan_at, cfg.ordered_ties)) {
            return Ok(hold("prefix_not_available_at_plan"));
        }
    }
    let Some(base_rate) = cfg.rate else { return Ok(hold("missing_base_rate")); };
    if !base_rate.is_finite() || base_rate < 0. || !cfg.endpoint_value.is_finite()
        || !base_right_band.iter().all(|x| x.is_finite()) || base_right_band[0] > cfg.endpoint_value
        || cfg.endpoint_value > base_right_band[1] {
        return Err("Expected a nonnegative finite base rate and a finite ordered base band containing its nominal".into());
    }
    let (r, b) = cal.exact_limits(base_rate, base_right_band).map_err(str::to_owned)?;
    let mut plan = hold("unrepresentable_joint_limits");
    plan.exact = Some((cf(&r), [cf(&b[0]), cf(&b[1])]));
    let (Some(rate), Some(lo), Some(hi)) = (r.bracket()[1], b[0].bracket()[0], b[1].bracket()[1]) else {
        return Ok(plan); // Never clamp overflow to MAX or issue with infinite/NaN inputs.
    };
    plan.limits = Some((rate, [lo, hi]));
    let g = plan_future_prefix_band(FuturePrefixConfig { rate:Some(rate), ..cfg }, prefix, probe, [lo, hi])?;
    if g.strict_guaranteed_gain().is_some() {
        plan.status = "joint_calibrated_forecast_ready";
        plan.geometry = Some(g);
    } else {
        plan.status = g.status();
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{iv_forest_rational::Rat, iv_joint_forecast_calibration::{
        calibrate_joint_forecast, JointCalibrationEpisode, JointCalibrationSpec,
    }};

    fn joint(needed_rate: f64, edge: f64, scales:[f64;2], coverage:[u64;2], at:f64, qualified:bool) -> JointForecastCalibration {
        let design = vec!["training_device".to_string()];
        let held = vec!["new_device".to_string()];
        let roster: Vec<_> = (0..3).map(|i| (format!("cal{i}"),"sweep".to_string())).collect();
        let rows: Vec<_> = roster.iter().map(|(owner,id)| JointCalibrationEpisode {
            owner:owner.clone(), episode:id.clone(), base_rate:0., required_rate:needed_rate,
            right_band:[0.;2], observed_right:edge,
        }).collect();
        let s=JointCalibrationSpec { protocol_id:"frozen_grid".into(), rate_scale:scales[0], endpoint_scale:scales[1], coverage, available_at:at, evidence_qualified:qualified };
        calibrate_joint_forecast(&s,&design,&roster,&held,&rows).unwrap()
    }
    fn art()->JointForecastCalibration {joint(0.5,0.5,[1.,1.],[1,2],-2.,true)}
    fn ctx()->CalibratedForecastContext { CalibratedForecastContext { held_owner:"new_device".into(), protocol_id:"frozen_grid".into(), base_rate_available_at:Some(-1.),owner_protocol_qualified:true } }
    fn cfg()->FuturePrefixConfig { FuturePrefixConfig {
        plan_at:2.,issue_at:2.875,target_at:3.,endpoint_at:4.,endpoint_value:3.,endpoint_prior_available_at:Some(-1.),rate:Some(0.5),
        external_endpoint_prior:true, assumptions_qualified:true, qualified_clock:true, ordered_ties:true, noninformative_missing:true
    } }
    fn prefix()->[PrefixPoint;3] { [0.,1.,2.].map(|t| PrefixPoint { event_at:t, value:t, available_at:Some(t) }) }
    fn probe()->FutureProbe { FutureProbe { id:"p".into(),event_at:2.75,error:[-0.0625,0.0625],latest_available_at:Some(2.8125),may_drop:false,same_clock:true } }
    fn rec(y:f64, at:Option<f64>)->FutureProbeReceipt { FutureProbeReceipt {id:"p".into(),event_at:2.75,available_at:at,same_clock:true,report:y} }
    fn run(a:&JointForecastCalibration,c:&CalibratedForecastContext,f:FuturePrefixConfig)->CalibratedForecastPlan {plan_calibrated_forecast(a,c,f,&prefix(),probe(),[f.endpoint_value;2]).unwrap()}
    fn rat(a:i64,b:i64)->Rat {Rat::from_i64(a).div(&Rat::from_i64(b))}
    fn cfband(a:f64,b:f64)->Option<[Exact;2]> {Some([cf(&Rat::from_f64(a)), cf(&Rat::from_f64(b))])}

    #[test]
    fn two_arm_issue_uses_one_joint_artifact_and_one_visible_prefix() {
        let p=run(&art(),&ctx(),cfg());
        assert_eq!(p.status(),"joint_calibrated_forecast_ready");
        assert_eq!(p.evidence_status(),"finite_joint_owner_rank");
        assert_eq!(p.limits(),Some((1.,[2.5,3.5])));
        let g=p.geometry().unwrap();
        assert_eq!(g.prior_cf(),cfband(1.5,3.));
        assert_eq!(g.on_time_width_cf(),Some(cf(&rat(5,8))));
        let cold=p.issue(None).unwrap();
        assert_eq!(cold.support_cf(),g.prior_cf());
        assert_eq!(cold.status(),"cold_no_qualified_receipt");
        let y=p.issue(Some(rec(2.,Some(2.8125)))).unwrap();
        assert_eq!(y.status(),"conditioned_before_target");
        assert_eq!(y.support_cf(),cfband(1.6875,2.3125));
        assert!(y.right_endpoints_cf().is_some());
        for packet in [rec(f64::NAN,None),rec(-1e99,Some(3.0)),{let mut r=rec(f64::INFINITY, Some(-9.));r.same_clock=false;r}] {
            let got=p.issue(Some(packet)).unwrap();
            assert_eq!((got.status(),got.support_cf(),got.paths_cf(),got.right_endpoints_cf()),
                (cold.status(),cold.support_cf(),cold.paths_cf(),cold.right_endpoints_cf()));
        }
        // A real admitted incompatible report is not silently relabelled as a
        // successful cold forecast: the finite-rank event is not a hard law.
        let no=p.issue(Some(rec(99.,Some(2.8125)))).unwrap();
        assert_eq!(no.status(),"incompatible_qualified_report");
        assert_eq!(no.support_cf(),None);
        let mut wrong=rec(2.,Some(2.8125));wrong.id="other".into();assert!(p.issue(Some(wrong)).is_err());
    }

    #[test]
    fn one_third_outward_expansion_is_not_rounded_to_nearest() {
        let c=FuturePrefixConfig {rate:Some(0.),endpoint_value:0.,..cfg()};
        let p=run(&joint(1.,0.,[3.,1.],[1,2],-2.,true),&ctx(),c);
        let ceil=f64::from_bits((1.0f64/3.0).to_bits()+1);
        assert_eq!(p.limits(),Some((1.,[-ceil,ceil])));
        assert_eq!(p.limits_cf(),Some((cf(&rat(1,1)),[cf(&rat(-1,3)),cf(&rat(1,3))])));
        let p=run(&joint(0.,1.,[1.,3.],[1,2],-2.,true),&ctx(),c);
        assert_eq!(p.limits(),Some((ceil,[-1.,1.])));
        assert_eq!(p.limits_cf(),Some((cf(&rat(1,3)),[cf(&rat(-1,1)),cf(&rat(1,1))])));
        // A compatible prefix is still needed even if the rate/right cutoff
        // exists. No geometry is manufactured to turn a rare miss into a hit.
        assert_eq!(p.status(),"incompatible_pinned_path");
        assert!(p.issue(None).unwrap().support_cf().is_none());
    }

    #[test]
    fn provenance_rank_and_nominal_are_not_issued_physical_claims() {
        let a=art();let c=ctx();let f=cfg();
        let cases=[
            (CalibratedForecastContext{held_owner:"cal1".into(),..ctx()},f,"not_registered_held_owner"),
            (CalibratedForecastContext{held_owner:"training_device".into(),..ctx()},f,"not_registered_held_owner"),
            (CalibratedForecastContext{held_owner:"unregistered".into(),..ctx()},f,"not_registered_held_owner"),
            (CalibratedForecastContext{protocol_id:"other_grid".into(),..ctx()},f,"protocol_mismatch"),
            (CalibratedForecastContext{owner_protocol_qualified:false,..ctx()},f,"unqualified_owner_protocol"),
            (CalibratedForecastContext{base_rate_available_at:None,..ctx()},f,"base_rate_not_available_at_plan"),
            (CalibratedForecastContext{base_rate_available_at:Some(2.5),..ctx()},f,"base_rate_not_available_at_plan"),
            (ctx(),FuturePrefixConfig{qualified_clock:false,..f},"unqualified_forecast_clock"),
            (ctx(),FuturePrefixConfig{assumptions_qualified:false,..f},"unqualified_forward_model"),
            (ctx(),FuturePrefixConfig{noninformative_missing:false,..f},"unqualified_forward_model"),
            (ctx(),FuturePrefixConfig{external_endpoint_prior:false,..f},"right_endpoint_not_known_as_prior"),
            (ctx(),FuturePrefixConfig{endpoint_prior_available_at:Some(4.),..f},"right_endpoint_not_known_as_prior"),
            (ctx(),FuturePrefixConfig{issue_at:3.,..f},"not_strictly_before_target"),
            (ctx(),FuturePrefixConfig{rate:None,..f},"missing_base_rate"),
        ];
        for (cx,cf,reason) in cases {
            let p=run(&a,&cx,cf);assert_eq!(p.status(),reason);assert_eq!(p.evidence_status(),"finite_joint_owner_rank");
            assert!(p.limits().is_none()&&p.geometry().is_none());
            let y=p.issue(Some(rec(1e99,Some(2.8125)))).unwrap();assert_eq!((y.status(),y.support_cf()),(reason,None));
        }
        let small=run(&joint(0.5,0.5,[1.,1.],[9,10],-2.,true),&c,f);
        assert_eq!(small.status(),"no_finite_joint_rank");assert_eq!(small.evidence_status(),small.status());assert!(small.limits().is_none());
        let too_late=run(&joint(0.5,0.5,[1.,1.],[1,2],2.5,true),&c,f);
        assert_eq!(too_late.status(),"calibration_not_available_at_plan");
        assert!(too_late.issue(None).unwrap().support_cf().is_none());
        let tied=joint(0.5,0.5,[1.,1.],[1,2],2.,true);
        assert!(run(&tied,&c,f).geometry().is_some());
        assert_eq!(run(&tied,&c,FuturePrefixConfig{ordered_ties:false,..f}).status(),"calibration_not_available_at_plan");
        let mut pp=prefix();pp[0].available_at=Some(2.5);pp[0].value=f64::NAN;
        let p=plan_calibrated_forecast(&a,&c,f,&pp,probe(),[3.,3.]).unwrap();
        assert_eq!(p.status(),"prefix_not_available_at_plan");assert!(p.limits_cf().is_none());
        let p=plan_calibrated_forecast(&a,&c,FuturePrefixConfig{endpoint_prior_available_at:Some(4.),..f},&pp,probe(),[f64::NAN;2]).unwrap();
        assert_eq!(p.status(),"right_endpoint_not_known_as_prior");assert!(p.limits_cf().is_none());
        // The displayed nominal cannot rely on inflation to hide being outside
        // of the original predicted band.
        assert!(plan_calibrated_forecast(&a,&c,f,&prefix(),probe(),[2.5,2.75]).is_err());
    }

    #[test]
    fn nonrepresentable_radius_has_evidence_but_never_a_finite_forecast() {
        let a=art();let c=ctx();let f=cfg();
        for bad in [FuturePrefixConfig{rate:Some(f64::MAX),..f},
                    FuturePrefixConfig{endpoint_value:f64::MAX,..f},
                    FuturePrefixConfig{endpoint_value:-f64::MAX,..f}] {
            let p=run(&a,&c,bad);
            assert_eq!(p.evidence_status(),"finite_joint_owner_rank");assert_eq!(p.status(),"unrepresentable_joint_limits");
            assert!(p.limits_cf().is_some());assert!(p.limits().is_none());assert!(p.issue(None).unwrap().support_cf().is_none());
        }
    }
}
