//! Audit which registered measurements could actually have been used at issue.
//!
//! An acquisition window bounds the *whole* physical observation, not its
//! centroid. `available_at` is independent evidence that its result was
//! visible to this predictor (after integration, transfer and any reduction).
//! An acquisition timestamp or a timestamped file discovered later does not
//! by itself certify visibility. `None` means unknown, never zero lag.
//!
//! The caller freezes the roster, roles, targets and issue clock independently
//! of held values. A live record requires `end <= available <= issue`, and
//! `issue <= start` for **every** target. Endpoints are inclusive only if the
//! clock qualification resolves order at a tie. With unresolved quantization,
//! latency or cross-clock conversion, do not assert that qualification. There
//! is no rounding tolerance and no sorting by event time to infer release.
//! This contract audits supplied evidence; it cannot prove its provenance.
//!
//! A retrospective issue may use a later calibration with a qualified event
//! window even when publication was late, unknown or on another clock. It is
//! separately labelled, never upgrades to live, and must still exclude target
//! outcomes. Keeping a response hidden is not proof of a prospective forecast.

use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AvailabilityMode {
    Live,
    Retrospective,
}

#[derive(Clone, Copy, Debug)]
pub struct ClockInstant<'a> {
    pub clock_id: &'a str,
    pub at: f64,
}

/// Both endpoints are on the named clock. Equal endpoints denote a point.
#[derive(Clone, Copy, Debug)]
pub struct EventWindow<'a> {
    pub clock_id: &'a str,
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct TargetEvent<'a> {
    pub id: &'a str,
    pub event: EventWindow<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputRole {
    /// The predictor is not defined without this calibration/training record.
    Required,
    /// The model explicitly supports not using this observation. This choice
    /// must be registered before seeing any raw reading.
    Optional,
}

#[derive(Clone, Copy, Debug)]
pub struct InputEvent<'a> {
    pub id: &'a str,
    pub role: InputRole,
    pub event: EventWindow<'a>,
    pub available_at: Option<ClockInstant<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputTiming {
    ByIssue,
    AfterIssue,
    MissingAvailability,
    ForeignAvailabilityClock,
    ForeignEventClock,
}

impl InputTiming {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ByIssue => "by_issue",
            Self::AfterIssue => "after_issue",
            Self::MissingAvailability => "missing_availability",
            Self::ForeignAvailabilityClock => "foreign_availability_clock",
            Self::ForeignEventClock => "foreign_event_clock",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AvailabilityStatus {
    LivePrefix,
    RetrospectiveOnly,
    UnqualifiedClock,
    IncomparableTargetClock,
    IssueAfterTargetStart,
    RequiredInputUnavailable,
    NoAdmissibleInputs,
}

impl AvailabilityStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LivePrefix => "live_prefix",
            Self::RetrospectiveOnly => "retrospective_only",
            Self::UnqualifiedClock => "unqualified_clock",
            Self::IncomparableTargetClock => "incomparable_target_clock",
            Self::IssueAfterTargetStart => "issue_after_target_start",
            Self::RequiredInputUnavailable => "required_input_unavailable",
            Self::NoAdmissibleInputs => "no_admissible_inputs",
        }
    }
}

/// A row-local observation in original roster order. `ByIssue` describes
/// the supplied timestamps; it is not an issuance certificate. The full
/// contract can still hold because of clock qualification or another row.
#[derive(Clone, Debug)]
pub struct InputAudit {
    id: String,
    role: InputRole,
    timing: InputTiming,
}

impl InputAudit {
    pub fn id(&self) -> &str { &self.id }
    pub fn role(&self) -> InputRole { self.role }
    pub fn timing(&self) -> InputTiming { self.timing }
}

#[derive(Clone, Debug)]
pub struct AvailabilityAudit {
    status: AvailabilityStatus,
    rows: Vec<InputAudit>,
    selected: Vec<usize>,
}

impl AvailabilityAudit {
    pub fn status(&self) -> AvailabilityStatus { self.status }
    pub fn is_live(&self) -> bool { self.status == AvailabilityStatus::LivePrefix }
    pub fn inputs(&self) -> &[InputAudit] { &self.rows }
    /// Only usable rows, in *declared* order; every HOLD yields an empty list.
    pub fn selected_indices(&self) -> &[usize] { &self.selected }
}

fn valid_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 160 && s == s.trim() && !s.chars().any(char::is_control)
}

fn check_instant(s: ClockInstant<'_>) -> Result<(), String> {
    if !valid_name(s.clock_id) || !s.at.is_finite() {
        return Err("need a finite timestamp on a named clock".into());
    }
    Ok(())
}

fn check_window(w: EventWindow<'_>) -> Result<(), String> {
    if !valid_name(w.clock_id) || !w.start.is_finite() || !w.end.is_finite() || w.end < w.start {
        return Err("need a finite ordered acquisition window on a named clock".into());
    }
    Ok(())
}

/// Inspect metadata only. `clock_qualified` is an independent assertion about
/// the issue clock (units, comparability and tie resolution), not a result
/// inferred from sorted timestamps. Named foreign clocks are never converted.
/// A required source may consist of several raw events; supply *each* raw
/// record as required, not just the first timestamp of the combined source.
/// Include all measured inputs consumed by the downstream operator, including
/// any point anchors and training rows; the caller separately verifies that
/// roster's completeness and that windows cover the achieved measurements.
///
/// Malformed records (including availability before completion on the same
/// clock), duplicate IDs, and reuse of a held target's ID are errors even if
/// something else would have caused HOLD. All inputs and targets must have
/// distinct stable IDs. Bounds: at most 1,024 input records and 1–1,024 targets.
pub fn audit_availability(
    mode: AvailabilityMode,
    issue: ClockInstant<'_>,
    targets: &[TargetEvent<'_>],
    inputs: &[InputEvent<'_>],
    clock_qualified: bool,
) -> Result<AvailabilityAudit, String> {
    if targets.is_empty() || targets.len() > 1024 || inputs.len() > 1024 {
        return Err("need 1..=1024 target windows and at most 1024 input records".into());
    }
    check_instant(issue)?;
    let mut ids = BTreeSet::new();
    for t in targets {
        if !valid_name(t.id) || !ids.insert(t.id) {
            return Err("missing or repeated target acquisition ID".into());
        }
        check_window(t.event)?;
    }
    let mut rows = Vec::with_capacity(inputs.len());
    let mut selected = Vec::with_capacity(inputs.len());
    let mut required_gap = false;
    for (index, r) in inputs.iter().enumerate() {
        if !valid_name(r.id) || !ids.insert(r.id) {
            return Err("input acquisition IDs must be unique and disjoint from targets".into());
        }
        check_window(r.event)?;
        if let Some(a) = r.available_at {
            check_instant(a)?;
            if a.clock_id == r.event.clock_id && a.at < r.event.end {
                return Err("record cannot be available before its acquisition window closes".into());
            }
        }
        let timing = if r.event.clock_id != issue.clock_id {
            InputTiming::ForeignEventClock
        } else {
            match r.available_at {
                None => InputTiming::MissingAvailability,
                Some(a) if a.clock_id != issue.clock_id => InputTiming::ForeignAvailabilityClock,
                Some(a) if a.at > issue.at => InputTiming::AfterIssue,
                Some(_) => InputTiming::ByIssue,
            }
        };
        let eligible = match mode {
            AvailabilityMode::Live => timing == InputTiming::ByIssue,
            AvailabilityMode::Retrospective => timing != InputTiming::ForeignEventClock,
        };
        if eligible { selected.push(index); }
        else if r.role == InputRole::Required { required_gap = true; }
        rows.push(InputAudit { id: r.id.into(), role: r.role, timing });
    }
    let status = if !clock_qualified {
        AvailabilityStatus::UnqualifiedClock
    } else if targets.iter().any(|t| t.event.clock_id != issue.clock_id) {
        AvailabilityStatus::IncomparableTargetClock
    } else if mode == AvailabilityMode::Live && targets.iter().any(|t| issue.at > t.event.start) {
        AvailabilityStatus::IssueAfterTargetStart
    } else if required_gap {
        AvailabilityStatus::RequiredInputUnavailable
    } else if selected.is_empty() {
        AvailabilityStatus::NoAdmissibleInputs
    } else if mode == AvailabilityMode::Live {
        AvailabilityStatus::LivePrefix
    } else {
        AvailabilityStatus::RetrospectiveOnly
    };
    if !matches!(status, AvailabilityStatus::LivePrefix | AvailabilityStatus::RetrospectiveOnly) {
        selected.clear();
    }
    Ok(AvailabilityAudit { status, rows, selected })
}

#[cfg(test)]
mod tests {
    use super::*;
    use AvailabilityMode::{Live, Retrospective};
    use AvailabilityStatus::*;
    use InputRole::{Optional, Required};

    fn at(x: f64) -> ClockInstant<'static> { ClockInstant { clock_id: "dut-time", at: x } }
    fn window(a: f64, b: f64) -> EventWindow<'static> {
        EventWindow { clock_id: "dut-time", start: a, end: b }
    }
    fn target(id: &str, a: f64, b: f64) -> TargetEvent<'_> {
        TargetEvent { id, event: window(a,b) }
    }
    fn read(id: &str, role: InputRole, a: f64, b: f64, release: Option<f64>) -> InputEvent<'_> {
        InputEvent { id, role, event: window(a,b), available_at: release.map(at) }
    }

    #[test]
    fn a_registered_optional_late_result_is_not_in_the_live_information_set() {
        // First in event time, yet visible last. The useful prefix is not a
        // slice of the original list and cannot be obtained by event sorting.
        let src = [read("old buffered",Optional,-8.,-6.,Some(12.)),
            read("recent delivered",Required,2.,3.,Some(5.)),
            read("unknown",Optional,-9.,-8.,None),read("previous",Optional,0.,1.,Some(2.))];
        let t = [target("size",6.,8.),target("metal",7.,7.)];
        let live = audit_availability(Live,at(5.),&t,&src,true).unwrap();
        assert_eq!(live.status(),LivePrefix);
        assert!(live.is_live());
        assert_eq!(live.selected_indices(), &[1,3]);
        let rows: Vec<_> = live.inputs().iter().map(|r|(r.id(),r.timing().as_str())).collect();
        assert_eq!(rows, [("old buffered","after_issue"),("recent delivered","by_issue"),
            ("unknown","missing_availability"),("previous","by_issue")]);
        // An earlier issue has no complete model because a required row has
        // not arrived; it cannot fall back to the remaining optional input.
        let early = audit_availability(Live,at(4.),&t,&src,true).unwrap();
        assert_eq!(early.status(),RequiredInputUnavailable);
        assert!(early.selected_indices().is_empty());
        let retro = audit_availability(Retrospective,at(5.),&t,&src,true).unwrap();
        assert_eq!(retro.status(),RetrospectiveOnly);
        assert_eq!(retro.selected_indices(), &[0,1,2,3]);
        assert!(!retro.is_live());
    }

    #[test]
    fn availability_is_after_the_last_aperture_atom_not_a_centroid() {
        let t = [target("off",5.,7.)];
        // Midpoint -1 appears to precede issue; the window closes at +2.
        let later = [read("ref",Required,-4.,2.,Some(2.))];
        assert_eq!(audit_availability(Live,at(0.),&t,&later,true).unwrap().status(),RequiredInputUnavailable);
        let impossible = [read("ref",Required,-4.,2.,Some(-1.))];
        for mode in [Live,Retrospective] {
            assert!(audit_availability(mode,at(0.),&t,&impossible,false).is_err());
        }
    }

    #[test]
    fn held_target_windows_are_compared_by_earliest_start_in_any_order() {
        let src = [read("r",Required,-4.,-3.,Some(-1.))];
        let a=target("a",1.,9.); let b=target("b",0.,7.);
        for t in [[a,b],[b,a]] {
            assert_eq!(audit_availability(Live,at(0.5),&t,&src,true).unwrap().status(),IssueAfterTargetStart);
            assert_eq!(audit_availability(Live,at(-1.),&t,&src,true).unwrap().status(),LivePrefix);
            assert_eq!(audit_availability(Retrospective,at(0.5),&t,&src,true).unwrap().status(),RetrospectiveOnly);
        }
    }

    #[test]
    fn equality_is_inclusive_only_on_the_qualified_clock_without_an_epsilon() {
        let t = [target("held",0.,1.)];
        let at_zero = [read("pre",Required,-1.,-0.,Some(0.))];
        assert_eq!(audit_availability(Live,at(-0.),&t,&at_zero,true).unwrap().status(),LivePrefix);
        assert_eq!(audit_availability(Live,at(0.),&t,&at_zero,false).unwrap().status(),UnqualifiedClock);
        let tick = f64::from_bits(1);
        let later = [read("pre",Required,-1.,0.,Some(tick))];
        assert_eq!(audit_availability(Live,at(0.),&t,&later,true).unwrap().status(),RequiredInputUnavailable);
        assert_eq!(audit_availability(Live,at(tick),&t,&at_zero,true).unwrap().status(),IssueAfterTargetStart);
    }

    #[test]
    fn clock_mismatch_and_missing_timestamps_never_fabricate_a_live_record() {
        let t = [target("held",8.,9.)];
        let mut missing=read("missing",Required,0.,0.,None);
        let mut foreign=read("foreign event",Optional,0.,0.,Some(1.));
        foreign.event.clock_id="scope-B";
        let mut fm=read("logger",Optional,0.,1.,Some(2.));
        fm.available_at.as_mut().unwrap().clock_id="host";
        let req=read("known",Required,2.,3.,Some(4.));
        let src=[missing,foreign,fm,req];
        let live=audit_availability(Live,at(6.),&t,&src,true).unwrap();
        assert_eq!(live.status(),RequiredInputUnavailable);
        assert!(live.selected_indices().is_empty());
        assert_eq!(live.inputs()[1].timing(),InputTiming::ForeignEventClock);
        assert_eq!(live.inputs()[2].timing(),InputTiming::ForeignAvailabilityClock);
        missing.role=Optional;
        assert_eq!(audit_availability(Live,at(6.),&t,&[missing,foreign,fm,req],true).unwrap().selected_indices(),&[3]);
        assert_eq!(audit_availability(Retrospective,at(6.),&t,&src,true).unwrap().selected_indices(),&[0,2,3]);
        foreign.role=Required;
        assert_eq!(audit_availability(Retrospective,at(6.),&t,&[foreign],true).unwrap().status(),RequiredInputUnavailable);
        let mut foreign_target=t;
        foreign_target[0].event.clock_id="another";
        for mode in [Live,Retrospective] {
            assert_eq!(audit_availability(mode,at(6.),&foreign_target,&[req],true).unwrap().status(),IncomparableTargetClock);
        }
    }

    #[test]
    fn no_empty_forecast_no_hidden_target_alias_and_no_suppressed_parse_errors() {
        let t = [target("held",8.,9.)];
        let src=read("q",Optional,0.,1.,None);
        assert_eq!(audit_availability(Live,at(0.),&t,&[src],true).unwrap().status(),NoAdmissibleInputs);
        assert_eq!(audit_availability(Retrospective,at(0.),&t,&[],true).unwrap().status(),NoAdmissibleInputs);
        for mode in [Live,Retrospective] {
            assert!(audit_availability(mode,at(0.),&[],&[src],true).is_err());
            assert!(audit_availability(mode,at(0.),&[t[0],t[0]],&[src],false).is_err());
            assert!(audit_availability(mode,at(0.),&t,&[src,src],false).is_err());
            assert!(audit_availability(mode,at(0.),&t,&[read("held",Required,-2.,-1.,None)],false).is_err());
            assert!(audit_availability(mode,at(f64::INFINITY),&t,&[],false).is_err());
            for bad in [read("q",Optional,1.,0.,None),read("trailing ",Required,0.,0.,None),
                read("q",Required,0.,f64::NAN,None),read("q",Required,0.,0.,Some(f64::NAN))] {
                assert!(audit_availability(mode,at(12.),&t,&[bad],false).is_err());
            }
        }
    }

    #[test]
    fn exhaustive_integer_timing_control_for_one_required_record() {
        // Direct inequality reference, not row classifications produced by the implementation.
        let mut counts=[0;3];
        for end in -2..=2 { for release in -2..=4 { for issue in -2..=4 { for held in -2..=4 {
            let result=audit_availability(Live,at(issue as f64),&[target("t",held as f64,7.)],
                &[read("a",Required,-3.,end as f64,Some(release as f64))],true);
            if release<end { assert!(result.is_err());counts[0]+=1; }
            else {
                let out=result.unwrap();
                let admitted=release<=issue && issue<=held;
                assert_eq!(out.is_live(),admitted);
                assert_eq!(out.selected_indices().len(),usize::from(admitted));
                counts[if admitted {1} else {2}]+=1;
            }
        }}}}
        assert_eq!(counts.iter().sum::<usize>(),1715);
        assert!(counts.into_iter().all(|n| n>0));
    }
}
