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
    stamp: FrozenStamp,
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

/// The audited and the fetched record must be the *same revision*. Timestamps
/// compare bit-for-bit for identity (not with the time-order comparator).
/// Stamp binding does not attest raw bytes; use a content-addressed record ID
/// or verify the value against the acquisition log in the supplied reader.
#[derive(Clone, Debug)]
struct FrozenStamp {
    clock_id: String,
    start_bits: u64,
    end_bits: u64,
    availability: Option<(String, u64)>,
}

impl FrozenStamp {
    fn from_event(r: &InputEvent<'_>) -> Self {
        Self {
            clock_id: r.event.clock_id.into(),
            start_bits: r.event.start.to_bits(),
            end_bits: r.event.end.to_bits(),
            availability: r.available_at.map(|a| (a.clock_id.into(), a.at.to_bits())),
        }
    }

    fn matches(&self, r: &InputEvent<'_>) -> bool {
        self.clock_id == r.event.clock_id && self.start_bits == r.event.start.to_bits()
            && self.end_bits == r.event.end.to_bits()
            && match (&self.availability, r.available_at) {
                (None, None) => true,
                (Some((c, b)), Some(a)) => c == a.clock_id && *b == a.at.to_bits(),
                _ => false,
            }
    }
}

/// A source reader returns both the payload and its independently stored
/// provenance, not an unlabelled vector indexed by a post-hoc sort order.
#[derive(Clone, Debug)]
pub struct RecordedValue<'a, T> {
    pub event: InputEvent<'a>,
    pub value: T,
}

/// The consumer must explicitly handle historical replays. Each retained
/// value carries its original input ID and appears in the preregistered order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectedMeasurements<T> {
    Live(Vec<(String, T)>),
    Retrospective(Vec<(String, T)>),
}

impl AvailabilityAudit {
    /// Materialize an issued plan without ever requesting a withheld record's
    /// value (and without requesting **any** values on HOLD). The callback is
    /// keyed by ID, not position. A changed event window, visibility timestamp,
    /// role or identity aborts the whole result; the caller must not fit a new
    /// model from a partly loaded roster. External I/O performed by the reader
    /// is not reversible, so it should be a side-effect-free acquisition read.
    ///
    /// ID must identify a single immutable measurement vintage: if a source
    /// can silently rewrite payloads under an identical ID and stamp, check
    /// a separately obtained digest or use content-addressed IDs. Do not
    /// substitute *present-day* last revision for the version visible then.
    pub fn load_selected<'a, T, F>(&self, mut by_id: F) -> Result<SelectedMeasurements<T>, String>
    where
        F: FnMut(&str) -> Result<RecordedValue<'a, T>, String>,
    {
        let live = match self.status {
            AvailabilityStatus::LivePrefix => true,
            AvailabilityStatus::RetrospectiveOnly => false,
            _ => return Err("held availability audit: no measurements requested".into()),
        };
        let mut out = Vec::with_capacity(self.selected.len());
        for &i in &self.selected {
            let row = &self.rows[i];
            let recorded = by_id(&row.id)?;
            if row.id != recorded.event.id || row.role != recorded.event.role
                || !row.stamp.matches(&recorded.event)
            {
                return Err(format!("fetched record differs from audited identity or timing: {}", row.id));
            }
            out.push((row.id.clone(), recorded.value));
        }
        Ok(if live { SelectedMeasurements::Live(out) } else { SelectedMeasurements::Retrospective(out) })
    }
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
        rows.push(InputAudit { id: r.id.into(), role: r.role, timing, stamp: FrozenStamp::from_event(r) });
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

#[cfg(test)]
mod materialization_tests {
    use super::*;

    fn at(t: f64) -> ClockInstant<'static> { ClockInstant { clock_id:"one-clock", at:t } }
    fn win(t0: f64, t1: f64) -> EventWindow<'static> { EventWindow { clock_id:"one-clock",start:t0,end:t1 } }
    fn src(id: &'static str, end: f64, available: Option<f64>, role: InputRole) -> InputEvent<'static> {
        InputEvent { id,role,event:win(-10.,end),available_at:available.map(at) }
    }
    fn audit(mode: AvailabilityMode, events: &[InputEvent<'_>]) -> AvailabilityAudit {
        audit_availability(mode, at(2.), &[TargetEvent { id:"never request held", event:win(3.,5.) }], events, true).unwrap()
    }

    #[test]
    fn loads_selected_by_identity_only_and_keeps_historical_predictions_separate() {
        let rows = [src("not released",-3.,Some(4.),InputRole::Optional),
            src("second aperture",1.,Some(2.),InputRole::Required),
            src("first aperture",-4.,Some(0.),InputRole::Optional)];
        let values = [999,40,20];
        for (mode, expected) in [(AvailabilityMode::Live, vec![1,2]), (AvailabilityMode::Retrospective,vec![0,1,2])] {
            let mut calls = Vec::new();
            let loaded = audit(mode,&rows).load_selected(|id| {
                let i = rows.iter().position(|r|r.id==id).unwrap();
                calls.push(i);
                Ok(RecordedValue { event:rows[i],value:values[i] })
            }).unwrap();
            assert_eq!(calls,expected);
            let expected_values:Vec<_>=expected.iter().map(|&i|(rows[i].id.to_owned(),values[i])).collect();
            assert_eq!(loaded,match mode {
                AvailabilityMode::Live=> SelectedMeasurements::Live(expected_values),
                AvailabilityMode::Retrospective=> SelectedMeasurements::Retrospective(expected_values),
            });
        }
    }

    #[test]
    fn held_ticket_does_not_even_open_the_source_store() {
        let rows = [src("late required",-1.,None,InputRole::Required),src("ready",0.,Some(1.),InputRole::Optional)];
        let plan=audit(AvailabilityMode::Live,&rows);
        let fail=plan.load_selected::<i64,_>(|_|panic!("HOLD must not ask for values"));
        assert!(fail.is_err());
    }

    #[test]
    fn same_time_values_do_not_make_distinct_registrations_interchangeable() {
        let base = src("stored v1",-0.,Some(1.),InputRole::Required);
        let plan = audit(AvailabilityMode::Live,&[base]);
        let mut wrong_id=base; wrong_id.id="new revision";
        let mut wrong_role=base; wrong_role.role=InputRole::Optional;
        let mut shifted_open=base; shifted_open.event.start=-9.;
        let mut shifted_close=base; shifted_close.event.end=0.; // changed exact archived bits, same clock order
        let mut wrong_event_clock=base; wrong_event_clock.event.clock_id="scope2";
        let mut wrong_av_clock=base; wrong_av_clock.available_at.as_mut().unwrap().clock_id="scope2";
        let mut later=base; later.available_at=Some(at(4.));
        let mut missing=base; missing.available_at=None;
        for changed in [wrong_id,wrong_role,shifted_open,shifted_close,wrong_event_clock,wrong_av_clock,later,missing] {
            assert!(plan.load_selected(|_| Ok(RecordedValue {event:changed,value:17})).is_err());
        }
        assert_eq!(plan.load_selected(|_|Ok(RecordedValue{event:base,value:17})).unwrap(),
            SelectedMeasurements::Live(vec![("stored v1".into(),17)]));
    }

    #[test]
    fn changing_a_rejected_value_or_its_physical_order_cannot_change_live_inputs() {
        let first = src("known",1.,Some(2.),InputRole::Required);
        for (end,release) in [(-2.,None),(0.,Some(4.)),(20.,Some(30.))] {
            let late = src("unknown",end,release,InputRole::Optional);
            for rows in [[first,late],[late,first]] {
                let loaded=audit(AvailabilityMode::Live,&rows).load_selected(|id|{
                    assert_eq!(id,"known");
                    Ok(RecordedValue{event:first,value:7})
                }).unwrap();
                assert_eq!(loaded,SelectedMeasurements::Live(vec![("known".into(),7)]));
            }
        }
    }

    #[test]
    fn missing_a_selected_record_is_not_an_implicit_refit_on_the_remaining_rows() {
        let a=src("a",0.,Some(0.),InputRole::Required);
        let b=src("b",1.,Some(2.),InputRole::Optional);
        let plan=audit(AvailabilityMode::Live,&[a,b]);
        let mut calls=Vec::new();
        let result=plan.load_selected(|id|{
            calls.push(id.to_owned());
            if id=="a" { Ok(RecordedValue{event:a,value:1}) } else { Err("record no longer stored".to_owned()) }
        });
        assert_eq!(calls,["a","b"]);
        assert_eq!(result,Err("record no longer stored".into()));
    }
}
