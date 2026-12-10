//! Score a *fixed* finite population of forecast opportunities after their targets.
//! One registered offer per held physical owner, one joint protocol, a stratum
//! set before planning, and the same denominators for both issued arms. A cold
//! issued band is a forecast, not a timely probe reading. No archived issue,
//! an abstention, an incompatible timely read, and an unknown target are
//! different outcomes. None is a verified correct return. No policy is fitted.
//!
//! The caller attests physical-owner identity, ex-ante registration, actual
//! immutable issue documentation and a qualified common clock. Hashes alone
//! are not time attestations. These counts are empirical, not a guarantee for
//! a selected subset, future site, mixture, or new wafer.
use std::collections::{BTreeMap, BTreeSet};

use crate::iv_forest_rational::Rat;
use crate::iv_joint_forecast_calibration::decode_cf;
use crate::iv_short_clock_moments::Exact;

const CAP: usize = 4096;
fn id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 256 && s.trim() == s && !s.chars().any(char::is_control)
}
#[derive(Clone, Debug)]
pub struct Offer {
    pub owner_id: String,
    pub stratum: String,
    pub plan_at: f64,
    pub issue_at: f64,
    pub target_at: f64,
}
#[derive(Clone, Debug)]
pub struct Roster {
    offers: BTreeMap<String, Offer>,
}
impl Roster {
    /// Do not let filtering or omitted rows shrink the calibration's declared
    /// evaluation population. A stratum is an externally frozen design field.
    pub fn freeze(
        registered_held_owners: &[String],
        offers: Vec<Offer>,
        calibration_available_at: f64,
        frozen_at: f64,
        qualified: bool,
    ) -> Result<Self, &'static str> {
        if !qualified
            || !frozen_at.is_finite()
            || !calibration_available_at.is_finite()
            || frozen_at < calibration_available_at
            || offers.is_empty()
            || offers.len() > CAP
            || offers.len() != registered_held_owners.len()
        {
            return Err("qualified full held roster and already available calibration required");
        }
        let held: BTreeSet<_> = registered_held_owners.iter().map(String::as_str).collect();
        if held.len() != offers.len() {
            return Err("duplicate registered held owner");
        }
        let mut map = BTreeMap::new();
        for o in offers {
            if !id(&o.owner_id)
                || !id(&o.stratum)
                || !held.contains(o.owner_id.as_str())
                || ![o.plan_at, o.issue_at, o.target_at]
                    .iter()
                    .all(|t| t.is_finite())
                || !(frozen_at < o.plan_at && o.plan_at <= o.issue_at && o.issue_at < o.target_at)
            {
                return Err(
                    "offer requires a distinct held owner, frozen stratum and ordered clocks",
                );
            }
            if map.insert(o.owner_id.clone(), o).is_some() {
                return Err("duplicate offered owner");
            }
        }
        Ok(Self { offers: map })
    }
    pub fn offer(&self, owner: &str) -> Option<&Offer> {
        self.offers.get(owner)
    }
    pub fn ordered(&self) -> impl Iterator<Item = &Offer> {
        self.offers.values()
    }
}
/// Exact closed point supports from a replayed, pre-target issued artifact.
#[derive(Clone, Debug)]
pub enum Arm {
    Cold([Exact; 2]),
    Conditioned([Exact; 2]),
    NoSupport { incompatible_timely: bool },
}
#[derive(Clone, Debug)]
pub enum Archive {
    /// External dated record of a decision not to issue (not inferred from absence).
    Abstained { at: f64 },
    /// Exact bytes and owner/clock identity must already have been authenticated.
    /// 'at' is the original archive timestamp, not the later scoring timestamp.
    Forecast {
        at: f64,
        calibrated: Arm,
        nominal: Arm,
    },
}
#[derive(Clone, Debug)]
pub struct Target {
    pub at: f64,
    pub available_at: Option<f64>,
    pub same_clock: bool,
    pub qualified: bool,
    pub value: f64,
}
#[derive(Clone, Debug)]
pub struct Record {
    pub owner_id: String,
    pub archive: Option<Archive>,
    pub observation: Option<Target>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub offered: usize,
    pub known_targets: usize,
    pub issued: usize,
    pub timely_receipt_issued: usize,
    pub cold_issued: usize,
    pub correct: usize,
    pub wrong: usize,
    pub unverified_issued: usize,
    pub undocumented: usize,
    pub abstained: usize,
    pub late_archive: usize,
    pub held_without_support: usize,
    pub incompatible_timely_holds: usize,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pair {
    pub calibrated: Counts,
    pub nominal: Counts,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scores {
    pub overall: Pair,
    pub by_stratum: BTreeMap<String, Pair>,
}

/// The scorer's three useful ratios return their original integer counts; no
/// division by zero, and no conflation of availability with correctness.
impl Counts {
    pub fn correct_per_offered(&self) -> Option<[usize; 2]> {
        frac(self.correct, self.offered)
    }
    pub fn correct_per_issued(&self) -> Option<[usize; 2]> {
        frac(self.correct, self.issued)
    }
    pub fn verified_coverage(&self) -> Option<[usize; 2]> {
        frac(self.correct, self.correct + self.wrong)
    }
}
fn frac(a: usize, b: usize) -> Option<[usize; 2]> {
    if b == 0 {
        None
    } else {
        Some([a, b])
    }
}
fn signed(x: &Exact) -> Result<Rat, &'static str> {
    let r = decode_cf(&x.1)?;
    if x.0 && r == Rat::from_i64(0) {
        return Err("noncanonical negative zero support");
    }
    Ok(if x.0 { Rat::from_i64(0).sub(&r) } else { r })
}
#[derive(Clone, Copy)]
enum Verdict {
    Missing,
    Abstain,
    Late,
    Hold(bool),
    Issued { timely: bool, correct: Option<bool> },
}
fn classify(a: &Arm, y: Option<&Rat>) -> Result<Verdict, &'static str> {
    let b = match a {
        Arm::NoSupport {
            incompatible_timely,
        } => return Ok(Verdict::Hold(*incompatible_timely)),
        Arm::Cold(b) | Arm::Conditioned(b) => b,
    };
    let lo = signed(&b[0])?;
    let hi = signed(&b[1])?;
    if lo > hi {
        return Err("reversed issue support");
    }
    Ok(Verdict::Issued {
        timely: matches!(a, Arm::Conditioned(_)),
        correct: y.map(|v| &lo <= v && v <= &hi),
    })
}
fn observe(o: &Offer, t: Option<&Target>, score_at: f64) -> Result<Option<Rat>, &'static str> {
    let Some(t)=t else{return Ok(None)};
    if !t.at.is_finite()
        || t.at != o.target_at
        || t.available_at
            .map_or(false, |v| !v.is_finite() || (t.same_clock && v < t.at))
    {
        return Err("invalid target identity or availability");
    }
    if !t.qualified || !t.same_clock || !t.available_at.map_or(false, |v| v <= score_at) {
        return Ok(None); // Unavailable values never become hits or misses.
    }
    if !t.value.is_finite() {
        return Err("qualified visible target must be finite");
    }
    Ok(Some(Rat::from_f64(t.value)))
}
impl Counts {
    fn add(&mut self, v: Verdict, known: bool) {
        self.offered += 1;
        self.known_targets += usize::from(known);
        match v {
            Verdict::Missing => self.undocumented += 1,
            Verdict::Abstain => self.abstained += 1,
            Verdict::Late => self.late_archive += 1,
            Verdict::Hold(incompatible) => {
                self.held_without_support += 1;
                self.incompatible_timely_holds += usize::from(incompatible)
            }
            Verdict::Issued { timely, correct } => {
                self.issued += 1;
                if timely {
                    self.timely_receipt_issued += 1
                } else {
                    self.cold_issued += 1
                }
                match correct {
                    Some(true) => self.correct += 1,
                    Some(false) => self.wrong += 1,
                    None => self.unverified_issued += 1,
                }
            }
        }
    }
}
/// Join the supplied archive to the frozen roster by physical identity, never
/// the other way around. Missing rows remain opportunities. Strictly post-target.
/// This interface deliberately has no mutable forecast, training rows, or model.
pub fn score(
    roster: &Roster,
    records: &[Record],
    as_of: f64,
    archive_qualified: bool,
) -> Result<Scores, &'static str> {
    if !as_of.is_finite()
        || !archive_qualified
        || records.len() > roster.offers.len()
        || roster.ordered().any(|o| as_of <= o.target_at)
    {
        return Err("qualified archive and strictly post-target scoring time required");
    }
    let mut seen = BTreeMap::new();
    for r in records {
        if roster.offer(&r.owner_id).is_none() || seen.insert(r.owner_id.as_str(), r).is_some() {
            return Err("foreign or duplicate record");
        }
    }
    let mut out = Scores::default();
    for o in roster.ordered() {
        let r = seen.get(o.owner_id.as_str());
        let y = observe(o, r.and_then(|r| r.observation.as_ref()), as_of)?;
        let known = y.is_some();
        let (b, a) = match r.and_then(|r| r.archive.as_ref()) {
            None => (Verdict::Missing, Verdict::Missing),
            Some(Archive::Abstained { at }) => {
                if !at.is_finite() || *at < o.plan_at || *at > o.issue_at {
                    return Err("abstention must be documented between plan and deadline");
                }
                (Verdict::Abstain, Verdict::Abstain)
            }
            Some(Archive::Forecast {
                at,
                calibrated,
                nominal,
            }) => {
                if !at.is_finite() || *at < o.issue_at || *at > as_of {
                    return Err("invalid archive time relative to issued snapshot and audit");
                }
                if *at > o.issue_at {
                    // Conservative documentation test, NOT proof the real delivery was late.
                    (Verdict::Late, Verdict::Late)
                } else {
                    (
                        classify(calibrated, y.as_ref())?,
                        classify(nominal, y.as_ref())?,
                    )
                }
            }
        };
        for p in [
            &mut out.overall,
            out.by_stratum.entry(o.stratum.clone()).or_default(),
        ] {
            p.calibrated.add(b, known);
            p.nominal.add(a, known);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iv_square_joint_exact_triplet::cf;
    fn ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("d{i}")).collect()
    }
    fn offers(n: usize) -> Vec<Offer> {
        ids(n)
            .into_iter()
            .enumerate()
            .map(|(i, s)| Offer {
                owner_id: s,
                stratum: if i < 4 { "H" } else { "L" }.into(),
                plan_at: 1.,
                issue_at: 2.,
                target_at: 3.,
            })
            .collect()
    }
    fn roster(n: usize) -> Roster {
        Roster::freeze(&ids(n), offers(n), 0., 0.5, true).unwrap()
    }
    fn target(value: f64) -> Target {
        Target {
            at: 3.,
            available_at: Some(3.5),
            same_clock: true,
            qualified: true,
            value,
        }
    }
    fn band(lo: f64, hi: f64) -> [Exact; 2] {
        [cf(&Rat::from_f64(lo)), cf(&Rat::from_f64(hi))]
    }
    fn row(i: usize, a: Option<Archive>, t: Option<Target>) -> Record {
        Record {
            owner_id: format!("d{i}"),
            archive: a,
            observation: t,
        }
    }
    fn forecast(a: Arm, b: Arm) -> Option<Archive> {
        Some(Archive::Forecast {
            at: 2.,
            calibrated: a,
            nominal: b,
        })
    }
    #[test]
    fn selected_four_of_twenty_cannot_report_two_hits_as_half_the_population() {
        let r = roster(20);
        let arm = Arm::Cold(band(-0.5, 0.5));
        let mut rows: Vec<_> = (0..4)
            .map(|i| {
                row(
                    i,
                    forecast(arm.clone(), arm.clone()),
                    Some(target(if i < 2 { 0. } else { 1. })),
                )
            })
            .collect();
        rows.extend(
            (4..20).map(|i| row(i, Some(Archive::Abstained { at: 1.5 }), Some(target(0.)))),
        );
        let s = score(&r, &rows, 4., true).unwrap();
        let x = &s.overall.calibrated;
        assert_eq!(
            (
                x.offered,
                x.correct,
                x.wrong,
                x.issued,
                x.abstained,
                x.known_targets
            ),
            (20, 2, 2, 4, 16, 20)
        );
        assert_eq!(x.verified_coverage(), Some([2, 4]));
        assert_eq!(x.correct_per_offered(), Some([2, 20]));
        assert_eq!(s.by_stratum["L"].calibrated.verified_coverage(), None);
        rows.truncate(4);
        let x = score(&r, &rows, 4., true).unwrap();
        assert_eq!(x.overall.calibrated.undocumented, 16);
        assert_eq!(x.overall.calibrated.correct_per_offered(), Some([2, 20]));
    }
    #[test]
    fn cold_correct_conditioned_wrong_hidden_outcome_hold_late_and_missing_partition_the_population(
    ) {
        let r = roster(7);
        let cold = Arm::Cold(band(0., 1.));
        let cond = Arm::Conditioned(band(0., 0.5));
        let hold = Arm::NoSupport {
            incompatible_timely: true,
        };
        let late = Some(Archive::Forecast {
            at: 3.1,
            calibrated: cold.clone(),
            nominal: cold.clone(),
        });
        let rows = vec![
            row(0, forecast(cold.clone(), cond.clone()), Some(target(1.))),
            row(1, forecast(cond.clone(), cold.clone()), Some(target(0.75))),
            row(
                2,
                forecast(cond.clone(), cold.clone()),
                Some(Target {
                    available_at: Some(5.),
                    value: f64::NAN,
                    ..target(0.)
                }),
            ),
            row(3, forecast(hold, cold.clone()), Some(target(0.))),
            row(4, late, Some(target(0.))),
            row(5, Some(Archive::Abstained { at: 2. }), None),
        ];
        let x = score(&r, &rows, 4., true).unwrap();
        let b = x.overall.calibrated;
        assert_eq!(
            (
                b.offered,
                b.issued,
                b.cold_issued,
                b.timely_receipt_issued,
                b.known_targets
            ),
            (7, 3, 1, 2, 4)
        );
        assert_eq!(
            (
                b.correct,
                b.wrong,
                b.unverified_issued,
                b.incompatible_timely_holds
            ),
            (1, 1, 1, 1)
        );
        assert_eq!(
            (
                b.abstained,
                b.late_archive,
                b.undocumented,
                b.held_without_support
            ),
            (1, 1, 1, 1)
        );
        assert_eq!(x.overall.nominal.correct, 2);
        assert_eq!(b.correct_per_issued(), Some([1, 3]));
    }
    #[test]
    fn no_truncation_of_rational_endpoints_and_inclusive_closed_ties() {
        let one = Rat::from_i64(1);
        let three = Rat::from_i64(3);
        let c = cf(&one.div(&three));
        let q = Arm::Cold([c.clone(), c]);
        let r = roster(1);
        let near: f64 = 1.0 / 3.0;
        for v in [near, f64::from_bits(near.to_bits() + 1)] {
            let x = score(
                &r,
                &[row(0, forecast(q.clone(), q.clone()), Some(target(v)))],
                4.,
                true,
            )
            .unwrap();
            assert_eq!(x.overall.calibrated.wrong, 1);
        }
        let q = Arm::Cold(band(-0.5, -0.25));
        for v in [-0.5, -0.25] {
            assert_eq!(
                score(
                    &r,
                    &[row(0, forecast(q.clone(), q.clone()), Some(target(v)))],
                    4.,
                    true
                )
                .unwrap()
                .overall
                .calibrated
                .correct,
                1
            );
        }
    }
    #[test]
    fn refusals_for_omissions_foreign_aliases_unordered_clocks_and_early_feedback() {
        let r = roster(2);
        let mut o = offers(2);
        o[1].owner_id = "d0".into();
        assert!(Roster::freeze(&ids(2), o, 0., 0.5, true).is_err());
        assert!(Roster::freeze(&ids(3), offers(2), 0., 0.5, true).is_err());
        assert!(Roster::freeze(&ids(2), offers(2), 0., 1., true).is_err());
        assert!(score(&r, &[], 3., true).is_err());
        assert!(score(&r, &[], 4., false).is_err());
        assert!(score(&r, &[row(3, None, None)], 4., true).is_err());
        assert!(score(&r, &[row(0, None, None), row(0, None, None)], 4., true).is_err());
        assert!(score(
            &r,
            &[row(
                0,
                None,
                Some(Target {
                    at: 2.99,
                    ..target(0.)
                })
            )],
            4.,
            true
        )
        .is_err());
        assert!(score(
            &r,
            &[row(
                0,
                None,
                Some(Target {
                    available_at: Some(2.),
                    ..target(0.)
                })
            )],
            4.,
            true
        )
        .is_err());
        assert!(score(
            &r,
            &[row(0, Some(Archive::Abstained { at: 3. }), None)],
            4.,
            true
        )
        .is_err());
        let x = score(
            &r,
            &[row(
                0,
                None,
                Some(Target {
                    same_clock: false,
                    value: f64::NAN,
                    ..target(0.)
                }),
            )],
            4.,
            true,
        )
        .unwrap();
        assert_eq!(x.overall.calibrated.known_targets, 0);
    }
}
