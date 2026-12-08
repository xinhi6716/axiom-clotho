//! Paired audit of the first acquired current at or above a positive threshold.
//! This is a discrete, signed observed-knot endpoint, not an interpolated voltage
//! or a physical switching label. Predicted and observed streams share a roster.

use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryEndpoint {
    /// Zero-based ordinal within the declared acquisition-order branch.
    Hit(usize),
    NoHit,
    /// An unavailable value could change the first hit or no-hit decision.
    Hold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryEndpointStatus {
    SameHit,
    BothNoHit,
    PredictedEarly,
    PredictedLate,
    FalseHit,
    Miss,
    Hold,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeometryEndpointPair {
    pub branch: String,
    pub predicted: GeometryEndpoint,
    pub observed: GeometryEndpoint,
    pub status: GeometryEndpointStatus,
}

fn first(values: &[Option<f64>], threshold: f64) -> GeometryEndpoint {
    for (i, x) in values.iter().enumerate() {
        match x {
            None => return GeometryEndpoint::Hold,
            Some(x) if *x >= threshold => return GeometryEndpoint::Hit(i),
            Some(_) => {}
        }
    }
    GeometryEndpoint::NoHit
}

fn compare(predicted: GeometryEndpoint, observed: GeometryEndpoint) -> GeometryEndpointStatus {
    use GeometryEndpoint::{Hit, NoHit};
    use GeometryEndpointStatus as S;
    match (predicted, observed) {
        (GeometryEndpoint::Hold, _) | (_, GeometryEndpoint::Hold) => S::Hold,
        (Hit(p), Hit(o)) if p == o => S::SameHit,
        (Hit(p), Hit(o)) if p < o => S::PredictedEarly,
        (Hit(_), Hit(_)) => S::PredictedLate,
        (Hit(_), NoHit) => S::FalseHit,
        (NoHit, Hit(_)) => S::Miss,
        (NoHit, NoHit) => S::BothNoHit,
    }
}

/// Each nonblank branch must be a single contiguous run. Nothing is reordered.
/// Nonfinite currents are malformed, including values after a known first hit.
pub fn paired_geometry_endpoints(
    branches: &[String],
    predicted: &[Option<f64>],
    observed: &[Option<f64>],
    threshold: f64,
) -> Result<Vec<GeometryEndpointPair>, String> {
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err("Geometry endpoint threshold must be finite and positive".into());
    }
    if branches.is_empty() || predicted.len() != branches.len() || observed.len() != branches.len()
    {
        return Err("Geometry endpoint streams must share a nonempty knot roster".into());
    }
    if predicted.iter().chain(observed).flatten().any(|x| !x.is_finite()) {
        return Err("Geometry endpoint currents must be finite when available".into());
    }

    let mut seen = BTreeSet::new();
    let mut start = 0;
    let mut result = Vec::new();
    while start < branches.len() {
        let branch = &branches[start];
        if branch.trim().is_empty() || !seen.insert(branch.as_str()) {
            return Err("Geometry endpoint branches must be nonblank contiguous runs".into());
        }
        let mut end = start + 1;
        while end < branches.len() && &branches[end] == branch {
            end += 1;
        }
        let predicted = first(&predicted[start..end], threshold);
        let observed = first(&observed[start..end], threshold);
        result.push(GeometryEndpointPair {
            branch: branch.clone(),
            predicted,
            observed,
            status: compare(predicted, observed),
        });
        start = end;
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeometryEndpointCounts {
    pub same_hit: usize,
    pub both_no_hit: usize,
    pub predicted_early: usize,
    pub predicted_late: usize,
    pub false_hit: usize,
    pub miss: usize,
    pub hold: usize,
}

impl GeometryEndpointCounts {
    pub fn declared(self) -> usize {
        self.same_hit + self.both_no_hit + self.predicted_early + self.predicted_late
            + self.false_hit + self.miss + self.hold
    }

    pub fn evaluable(self) -> usize {
        self.declared() - self.hold
    }

    /// Both-no-hit cases must not inflate observed-event hit accuracy.
    pub fn evaluable_observed_hits(self) -> usize {
        self.same_hit + self.predicted_early + self.predicted_late + self.miss
    }
}

/// Summarize declared paired cases; HOLD is never credited as a match.
/// For multiple devices, call separately for each acquisition roster.
pub fn summarize_geometry_endpoints(
    pairs: &[GeometryEndpointPair],
) -> Result<GeometryEndpointCounts, String> {
    if pairs.is_empty() {
        return Err("Geometry endpoint summary requires declared branches".into());
    }
    let mut counts = GeometryEndpointCounts::default();
    let mut seen = BTreeSet::new();
    for pair in pairs {
        if pair.branch.trim().is_empty() || !seen.insert(pair.branch.as_str())
            || pair.status != compare(pair.predicted, pair.observed)
        {
            return Err("Duplicate, blank, or inconsistent geometry endpoint result".into());
        }
        match pair.status {
            GeometryEndpointStatus::SameHit => counts.same_hit += 1,
            GeometryEndpointStatus::BothNoHit => counts.both_no_hit += 1,
            GeometryEndpointStatus::PredictedEarly => counts.predicted_early += 1,
            GeometryEndpointStatus::PredictedLate => counts.predicted_late += 1,
            GeometryEndpointStatus::FalseHit => counts.false_hit += 1,
            GeometryEndpointStatus::Miss => counts.miss += 1,
            GeometryEndpointStatus::Hold => counts.hold += 1,
        }
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use GeometryEndpoint::*;
    use GeometryEndpointStatus as S;

    fn names(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|x| (*x).into()).collect()
    }

    #[test]
    fn categories_and_denominators_do_not_count_quiet_branch_as_event() {
        let b = names(&["z", "z", "a", "a", "x", "x", "e", "e", "f", "f", "m", "m", "h", "h"]);
        let p = [Some(10.), None, Some(-100.), Some(0.), Some(10.), Some(10.), Some(9.), Some(10.),
                 Some(10.), None, Some(0.), Some(0.), None, Some(11.)];
        let o = [Some(10.), None, Some(-20.), Some(9.), Some(0.), Some(10.), Some(9.), Some(0.),
                 Some(0.), Some(9.), Some(0.), Some(10.), Some(11.), None];
        let out = paired_geometry_endpoints(&b, &p, &o, 10.).unwrap();
        assert_eq!(out[0].predicted, Hit(0));
        assert_eq!(out[1].observed, NoHit);
        assert_eq!(out[2].observed, Hit(1));
        assert_eq!(out[6].predicted, Hold);
        // Use a distinct known-hit branch for late, replacing its first known observed value.
        assert_eq!(out.iter().map(|p| p.status).collect::<Vec<_>>(),
                   [S::SameHit, S::BothNoHit, S::PredictedEarly, S::FalseHit, S::FalseHit, S::Miss, S::Hold]);
        let c = summarize_geometry_endpoints(&out).unwrap();
        assert_eq!((c.declared(), c.evaluable(), c.evaluable_observed_hits()), (7, 6, 3));
        let mut late_observed = o;
        late_observed[6] = Some(10.);
        let out = paired_geometry_endpoints(&b, &p, &late_observed, 10.).unwrap();
        assert_eq!(out[3].status, S::PredictedLate);
        assert_eq!(out[3].predicted, Hit(1));
    }

    #[test]
    fn unavailable_before_first_known_hit_or_in_quiet_branch_is_hold() {
        let b = names(&["r", "r", "r", "l", "l", "l", "s", "s", "s"]);
        let p = [None, Some(0.), Some(1.), Some(1.), None, Some(0.), Some(0.), Some(0.), None];
        let o = [Some(0.), Some(0.), Some(1.), Some(1.), Some(0.), None, Some(0.), Some(0.), Some(0.)];
        let out = paired_geometry_endpoints(&b, &p, &o, 1.).unwrap();
        assert_eq!(out[0].status, S::Hold);
        assert_eq!(out[1].status, S::SameHit);
        assert_eq!(out[2].status, S::Hold);
    }

    #[test]
    fn adjacent_float_below_threshold_is_not_a_hit() {
        let b = names(&["r", "r"]);
        let previous = f64::from_bits(1.0f64.to_bits() - 1);
        let out = paired_geometry_endpoints(&b, &[Some(previous), Some(1.)], &[Some(1.), None], 1.).unwrap();
        assert_eq!(out[0].status, S::PredictedLate);
    }

    #[test]
    fn rejects_bad_rosters_thresholds_currents_and_inconsistent_summaries() {
        let v = [Some(1.), Some(0.), Some(-0.)];
        for b in [names(&["a", "b", "a"]), names(&["a", " ", "b"]), names(&["a", "b"]), vec![]] {
            assert!(paired_geometry_endpoints(&b, &v, &v, 1.).is_err());
        }
        let b = names(&["a", "a", "b"]);
        for threshold in [0., -0., -1., f64::NAN, f64::INFINITY] {
            assert!(paired_geometry_endpoints(&b, &v, &v, threshold).is_err());
        }
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(paired_geometry_endpoints(&b, &v, &[Some(1.), Some(x), Some(0.)], 1.).is_err());
        }
        let mut paired = paired_geometry_endpoints(&b, &v, &v, 1.).unwrap();
        assert!(summarize_geometry_endpoints(&[]).is_err());
        paired[0].status = S::Hold;
        assert!(summarize_geometry_endpoints(&paired).is_err());
    }
}
