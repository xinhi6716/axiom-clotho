//! Evaluate first acquired threshold-hit sets on an explicitly enrolled roster.
//!
//! A missing prediction is not an observed miss or a covered outcome. For the
//! size statistic alone, charge it the full possible outcome count (including
//! no hit), so omitting a difficult case cannot improve that device's score.
//! A singleton set issues a decision, including a singleton no-hit decision.
//! Counts are descriptive; observed wrong/issued is not a conditional
//! coverage guarantee.

use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitOutcome {
    Acquired(usize),
    Never,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertificateSupport {
    /// Zero-based acquisition indices, strictly increasing.
    pub acquired_indices: Vec<usize>,
    pub no_hit: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertificateRow {
    pub group_id: String,
    pub device_id: String,
    /// An event ID scoped to this physical device (e.g., a branch or sweep).
    pub event_id: String,
    pub sample_count: usize,
    pub support: Option<CertificateSupport>,
    pub observed: Option<HitOutcome>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CertificateSkill {
    pub groups: usize,
    pub devices: usize,
    pub rows: usize,
    pub missing_forecasts: usize,
    pub missing_observations: usize,
    /// Equal weight per device; then equal weight per enrolled event on it.
    pub device_equal_mean_support_size: f64,
    pub issued: usize,
    pub issued_without_observation: usize,
    /// Verified (not imputed) errors among all enrolled rows. An upper bound
    /// on the actual count adds `issued_without_observation`.
    pub wrong_and_issued: usize,
    pub group_joint_covered: usize,
    /// At least one observed outcome outside its available forecast.
    pub group_known_missed: usize,
    /// No known miss, but at least one forecast or observation missing.
    pub group_unresolved: usize,
    /// Groups with missing evidence, possibly including a known miss.
    pub group_with_missing_evidence: usize,
}

pub fn evaluate_certificates(rows: &[CertificateRow]) -> Result<CertificateSkill, String> {
    if rows.is_empty() {
        return Err("empty enrolled certificate roster".into());
    }

    const EMPTY: (bool, bool) = (false, false);
    let mut groups = BTreeMap::new();
    let mut devices = BTreeMap::new();
    let mut keys = BTreeSet::new();
    let mut out = CertificateSkill {
        groups: 0,
        devices: 0,
        rows: rows.len(),
        missing_forecasts: 0,
        missing_observations: 0,
        device_equal_mean_support_size: 0.0,
        issued: 0,
        issued_without_observation: 0,
        wrong_and_issued: 0,
        group_joint_covered: 0,
        group_known_missed: 0,
        group_unresolved: 0,
        group_with_missing_evidence: 0,
    };

    for row in rows {
        let group_id = row.group_id.as_str();
        let device_id = row.device_id.as_str();
        let event_id = row.event_id.as_str();
        if group_id.is_empty() || device_id.is_empty() || event_id.is_empty() {
            return Err("empty group, device, or event ID".into());
        }
        if !keys.insert((device_id, event_id)) {
            return Err("duplicate device/event ID".into());
        }
        let (device_group, device_sizes) = devices
            .entry(device_id)
            .or_insert_with(|| (group_id, BTreeMap::new()));
        if *device_group != group_id {
            return Err("device spans multiple evaluation groups".into());
        }
        let full_size = row
            .sample_count
            .checked_add(1)
            .filter(|_| row.sample_count > 0)
            .ok_or("invalid acquisition count")?;

        let support_size = if let Some(support) = &row.support {
            let indices = &support.acquired_indices;
            if indices.windows(2).any(|w| w[0] >= w[1])
                || indices.last().is_some_and(|&i| i >= row.sample_count)
                || (indices.is_empty() && !support.no_hit)
            {
                return Err("invalid acquired-hit support".into());
            }
            indices.len() + usize::from(support.no_hit)
        } else {
            full_size
        };
        if matches!(row.observed, Some(HitOutcome::Acquired(i)) if i >= row.sample_count) {
            return Err("observed acquisition index outside roster".into());
        }
        device_sizes.insert(event_id, support_size);

        let (missed, missing) = groups.entry(group_id).or_insert(EMPTY);
        out.missing_forecasts += usize::from(row.support.is_none());
        out.missing_observations += usize::from(row.observed.is_none());
        *missing |= row.support.is_none() || row.observed.is_none();
        let issued = row.support.is_some() && support_size == 1;
        out.issued += usize::from(issued);
        out.issued_without_observation += usize::from(issued && row.observed.is_none());
        if let (Some(support), Some(observed)) = (&row.support, row.observed) {
            let contained = match observed {
                HitOutcome::Acquired(i) => support.acquired_indices.binary_search(&i).is_ok(),
                HitOutcome::Never => support.no_hit,
            };
            *missed |= !contained;
            out.wrong_and_issued += usize::from(!contained && issued);
        }
    }

    for (missed, missing) in groups.values().copied() {
        out.group_with_missing_evidence += usize::from(missing);
        match (missed, missing) {
            (true, _) => out.group_known_missed += 1,
            (false, true) => out.group_unresolved += 1,
            (false, false) => out.group_joint_covered += 1,
        }
    }
    out.groups = groups.len();
    out.devices = devices.len();
    let total: f64 = devices
        .values()
        .map(|(_, sizes)| sizes.values().map(|&v| v as f64).sum::<f64>() / sizes.len() as f64)
        .sum();
    out.device_equal_mean_support_size = total / out.devices as f64;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn support(indices: &[usize], no_hit: bool) -> CertificateSupport {
        CertificateSupport {
            acquired_indices: indices.to_vec(),
            no_hit,
        }
    }

    fn row(
        group: &str,
        device: &str,
        event: &str,
        prediction: Option<CertificateSupport>,
        observed: Option<HitOutcome>,
    ) -> CertificateRow {
        CertificateRow {
            group_id: group.into(),
            device_id: device.into(),
            event_id: event.into(),
            sample_count: 4,
            support: prediction,
            observed,
        }
    }

    #[test]
    fn enrolled_denominators_distinguish_known_miss_and_missing() {
        use HitOutcome::{Acquired, Never};
        let mut rows = vec![
            row("covered", "A", "+", Some(support(&[0], false)), Some(Acquired(0))),
            row("covered", "A", "-", Some(support(&[1, 2], true)), Some(Never)),
            row("missed", "B", "+", Some(support(&[], true)), Some(Acquired(0))),
            row("missed", "B", "-", None, Some(Never)),
            row("unresolved", "C", "+", Some(support(&[3], false)), None),
            row("unresolved", "D", "+", None, Some(Never)),
        ];
        let got = evaluate_certificates(&rows).unwrap();
        assert_eq!(
            got,
            CertificateSkill {
                groups: 3,
                devices: 4,
                rows: 6,
                missing_forecasts: 2,
                missing_observations: 1,
                device_equal_mean_support_size: (2.0 + 3.0 + 1.0 + 5.0) / 4.0,
                issued: 3,
                issued_without_observation: 1,
                wrong_and_issued: 1,
                group_joint_covered: 1,
                group_known_missed: 1,
                group_unresolved: 1,
                group_with_missing_evidence: 2,
            }
        );
        rows.reverse();
        assert_eq!(evaluate_certificates(&rows).unwrap(), got);
    }

    #[test]
    fn multicandidate_miss_is_not_wrong_and_issued() {
        let r = row("g", "x", "e", Some(support(&[0, 3], false)), Some(HitOutcome::Never));
        let got = evaluate_certificates(&[r]).unwrap();
        assert_eq!(got.group_known_missed, 1);
        assert_eq!(got.wrong_and_issued, 0);
        assert_eq!(got.issued, 0);
    }

    #[test]
    fn unknown_forecast_does_not_count_as_coverage_or_decision() {
        let r = row("g", "x", "e", None, None);
        let got = evaluate_certificates(&[r]).unwrap();
        assert_eq!(got.device_equal_mean_support_size, 5.0);
        assert_eq!(got.group_unresolved, 1);
        assert_eq!(got.group_joint_covered, 0);
        assert_eq!(got.group_known_missed, 0);
        assert_eq!(got.issued, 0);
    }

    #[test]
    fn no_hit_can_be_issued_and_covered() {
        let r = row("g", "x", "e", Some(support(&[], true)), Some(HitOutcome::Never));
        let got = evaluate_certificates(&[r]).unwrap();
        assert_eq!(got.issued, 1);
        assert_eq!(got.group_joint_covered, 1);
        assert_eq!(got.wrong_and_issued, 0);
    }

    #[test]
    fn rejects_invalid_roster_or_evidence() {
        let valid = row("g", "d", "e", Some(support(&[0], false)), None);
        let other = row("u", "d", "f", None, None);
        assert!(evaluate_certificates(&[]).is_err());
        assert!(evaluate_certificates(&[valid.clone(), valid.clone()]).is_err());
        assert!(evaluate_certificates(&[valid.clone(), other]).is_err());
        for invalid in [
            CertificateRow { group_id: "".into(), ..valid.clone() },
            CertificateRow { device_id: "".into(), ..valid.clone() },
            CertificateRow { event_id: "".into(), ..valid.clone() },
            CertificateRow { support: Some(support(&[], false)), ..valid.clone() },
            CertificateRow { support: Some(support(&[1, 1], true)), ..valid.clone() },
            CertificateRow { support: Some(support(&[3, 2], true)), ..valid.clone() },
            CertificateRow { support: Some(support(&[4], true)), ..valid.clone() },
            CertificateRow { sample_count: 0, ..valid.clone() },
            CertificateRow { sample_count: usize::MAX, ..valid.clone() },
            CertificateRow { observed: Some(HitOutcome::Acquired(4)), ..valid.clone() },
        ] {
            assert!(evaluate_certificates(&[invalid]).is_err());
        }
    }
}
