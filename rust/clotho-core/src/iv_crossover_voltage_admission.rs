//! Does the voltage actually delivered during each crossover read lie in the
//! domain of the forecast issued for that read? This gate uses no currents,
//! model scores, target labels, or nominal commands. It neither widens a
//! forecast after observing the result nor interprets HOLD as a contradiction.
//!
//! Voltages are signed volts in the declared sensing plane and polarity.
//! The caller binds plane IDs to physical sense points and supplies a valid
//! **full-read-aperture** measurement envelope, including its uncertainty.
//! Two endpoint samples, a setpoint or a voltage average need not enclose the
//! intervening waveform. No bounds are inferred from any of them here.

/// A distinct occurrence in a frozen four- or six-read design. Repeated
/// treatments or ports use different read IDs, but may use the same plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegisteredVoltageRead<'a> {
    pub id: &'a str,
    pub sense_plane: &'a str,
    pub voltage_v: [f64; 2],
}

/// Achieved voltage over the *same aperture as the current read*. Use None
/// when only the command, a spot sample, or an unqualified trace is available.
/// A measured point [v,v] claims an actual zero-width voltage envelope; it is
/// not a shorthand for an unknown uncertainty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeliveredVoltageRead<'a> {
    pub id: &'a str,
    pub sense_plane: Option<&'a str>,
    pub voltage_v: Option<[f64; 2]>,
}

/// Times are seconds in the same identified clock, origin and reference
/// convention. An instrument start timestamp by itself is not an aperture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadTimeWindow<'a> {
    pub clock: &'a str,
    pub time_s: [f64; 2],
}

/// A caller-certified voltage envelope covering *all* times in `covered`.
/// A gapped trace may not be represented by its two extreme timestamps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasuredVoltageEnvelope<'a> {
    pub covered: ReadTimeWindow<'a>,
    pub voltage_v: [f64; 2],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VoltagePlaneStatus {
    Match,
    Missing,
    Mismatch,
}

/// Numeric relation only; even Contained is unusable without a matching plane.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VoltageWindowRelation {
    Missing,
    /// The entire achieved band lies in the closed registered band. Equality
    /// and a measured singleton exactly on a boundary are both admitted.
    Contained,
    /// Not contained; the two closed sets intersect at exactly one point.
    TouchesOutside,
    /// Not contained; the sets share an interval of positive width. Includes
    /// the case where the achieved band covers and exceeds the forecast band.
    PartialOverlap,
    Disjoint,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VoltageReadAdmission {
    pub id: String,
    /// Distinguishes an omitted record from an explicit record with no evidence.
    pub reported: bool,
    pub plane: VoltagePlaneStatus,
    pub relation: VoltageWindowRelation,
    pub admitted: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CrossoverVoltageAdmission {
    /// Conjunction over the *complete frozen* roster, not just reported reads.
    pub admitted: bool,
    pub reads: Vec<VoltageReadAdmission>,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id.trim() == id && !id.chars().any(char::is_control)
}

fn valid_band([lo, hi]: [f64; 2]) -> bool {
    lo.is_finite() && hi.is_finite() && lo <= hi
}

fn contains(outer: [f64; 2], inner: [f64; 2]) -> bool {
    outer[0] <= inner[0] && inner[1] <= outer[1]
}

/// Optionally qualify an actual measured voltage envelope against a current
/// aperture. Covers the closed interval or returns None: no interpolation,
/// clock alignment, midpoint substitution, or stitching of partial evidence.
/// Invalid supplied fields are errors, even if the other record is absent.
pub fn voltage_over_read_aperture(
    read: Option<ReadTimeWindow<'_>>,
    measured: Option<MeasuredVoltageEnvelope<'_>>,
) -> Result<Option<[f64; 2]>, String> {
    for window in [read, measured.map(|m| m.covered)].into_iter().flatten() {
        if !valid_id(window.clock) || !valid_band(window.time_s) {
            return Err("Invalid clock ID or time interval for crossover voltage aperture".into());
        }
    }
    if matches!(measured, Some(m) if !valid_band(m.voltage_v)) {
        return Err("Invalid measured voltage envelope for crossover aperture".into());
    }
    Ok(match (read, measured) {
        (Some(r), Some(m)) if r.clock == m.covered.clock && contains(m.covered.time_s, r.time_s) => {
            Some(m.voltage_v)
        }
        _ => None,
    })
}

fn numeric_relation(registered: [f64; 2], measured: [f64; 2]) -> VoltageWindowRelation {
    use VoltageWindowRelation::*;
    if contains(registered, measured) {
        Contained
    } else {
        // Comparisons only. MAX - (-MAX) would overflow, and computing a
        // midpoint can round across a boundary even for adjacent floats.
        let lo = registered[0].max(measured[0]);
        let hi = registered[1].min(measured[1]);
        if lo > hi {
            Disjoint
        } else if lo == hi {
            TouchesOutside
        } else {
            PartialOverlap
        }
    }
}

/// Compare matching read IDs in acquisition order. Report all positions and
/// both issue axes (plane and achieved band), even when earlier positions
/// failed. The reported IDs can be an ordered subsequence: omitted positions
/// are explicit HOLDs. Duplicate, foreign or reordered IDs, malformed fields,
/// and a frozen roster of any length other than 4 or 6 are structural errors.
/// No identity is invented or deduced from adjacent reads, port names or
/// numerical similarity. "Admitted" is conditional on the supplied evidence;
/// it cannot certify the original lab setup or the forecasting model.
pub fn admit_crossover_voltage(
    registered: &[RegisteredVoltageRead<'_>],
    delivered: &[DeliveredVoltageRead<'_>],
) -> Result<CrossoverVoltageAdmission, String> {
    if !matches!(registered.len(), 4 | 6) || delivered.len() > registered.len() {
        return Err("Expected a four- or six-read frozen roster and at most that many reports".into());
    }
    for (i, r) in registered.iter().enumerate() {
        if !valid_id(r.id) || !valid_id(r.sense_plane) || !valid_band(r.voltage_v) {
            return Err(format!("Invalid frozen read ID, sensing plane or voltage band at ordinal {i}"));
        }
        if registered[..i].iter().any(|earlier| earlier.id == r.id) {
            return Err(format!("Duplicate frozen crossover read ID at ordinal {i}"));
        }
    }
    // The roster is bounded to six. A forward search both binds by ID and
    // rejects aliases/duplicates/reordering without guessing missing records.
    let mut matched = vec![None; registered.len()];
    let mut start = 0;
    for d in delivered {
        if !valid_id(d.id)
            || matches!(d.sense_plane, Some(p) if !valid_id(p))
            || matches!(d.voltage_v, Some(b) if !valid_band(b))
        {
            return Err("Invalid reported read ID, sensing plane or measured voltage band".into());
        }
        let offset = registered[start..].iter().position(|r| r.id == d.id)
            .ok_or_else(|| format!("Foreign, repeated or out-of-order reported read ID: {}", d.id))?;
        let i = start + offset;
        matched[i] = Some(d);
        start = i + 1;
    }
    let reads: Vec<_> = registered.iter().zip(matched).map(|(r, d)| {
        let plane = match d.and_then(|x| x.sense_plane) {
            None => VoltagePlaneStatus::Missing,
            Some(p) if p == r.sense_plane => VoltagePlaneStatus::Match,
            Some(_) => VoltagePlaneStatus::Mismatch,
        };
        let relation = d.and_then(|x| x.voltage_v)
            .map_or(VoltageWindowRelation::Missing, |m| numeric_relation(r.voltage_v, m));
        VoltageReadAdmission {
            id: r.id.to_owned(),
            reported: d.is_some(),
            plane,
            relation,
            admitted: plane == VoltagePlaneStatus::Match && relation == VoltageWindowRelation::Contained,
        }
    }).collect();
    Ok(CrossoverVoltageAdmission { admitted: reads.iter().all(|r| r.admitted), reads })
}

#[cfg(test)]
mod tests {
    use super::*;
    use VoltagePlaneStatus as P;
    use VoltageWindowRelation as W;

    const IDS: [&str; 6] = ["r0", "r1", "r2", "r3", "r4", "r5"];

    fn registered(id: &str) -> RegisteredVoltageRead<'_> {
        RegisteredVoltageRead { id, sense_plane: "dut/top-minus-bottom", voltage_v: [1.0, 2.0] }
    }
    fn delivered(id: &str) -> DeliveredVoltageRead<'_> {
        DeliveredVoltageRead { id, sense_plane: Some("dut/top-minus-bottom"), voltage_v: Some([1.0, 2.0]) }
    }

    #[test]
    fn freezes_individual_windows_and_planes_for_all_four_or_six_reads() {
        for n in [4, 6] {
            let mut r = IDS.map(registered);
            let mut d = IDS.map(delivered);
            for i in 0..n {
                let x = i as f64;
                r[i].voltage_v = [x, x + 1.0];
                r[i].sense_plane = if i % 2 == 0 { "pad/p1" } else { "pad/p2" };
                d[i].sense_plane = Some(r[i].sense_plane);
                d[i].voltage_v = Some(match i % 3 {
                    0 => [x, x], 1 => [x + 1.0, x + 1.0], _ => [x, x + 1.0],
                });
            }
            let q = admit_crossover_voltage(&r[..n], &d[..n]).unwrap();
            assert!(q.admitted);
            assert!(q.reads.iter().all(|x| x.reported && x.admitted && x.plane == P::Match && x.relation == W::Contained));
            // The next plane is real in the same packet, but not at this read.
            d[0].sense_plane = d[1].sense_plane;
            d[n-1].voltage_v = d[0].voltage_v;
            let q = admit_crossover_voltage(&r[..n], &d[..n]).unwrap();
            assert!(!q.admitted && q.reads[0].plane == P::Mismatch && !q.reads[n-1].admitted);
        }
    }

    #[test]
    fn preserves_omitted_rows_nulls_and_all_concurrent_reasons() {
        let r = IDS.map(registered);
        let mut d = IDS.map(delivered);
        d[0].sense_plane = Some("remote/cable"); // contained, different plane
        d[1].voltage_v = Some([2.0, 4.0]); // exterior with one common point
        d[1].sense_plane = None;
        d[2].voltage_v = Some([1.5, 2.5]); // partial, not admitted
        d[3].voltage_v = Some([-1.0, 0.0]); // no common point
        d[4].voltage_v = None; // missing even though the plane is known
        let q = admit_crossover_voltage(&r, &d[..5]).unwrap();
        assert!(!q.admitted);
        let audit: Vec<_> = q.reads.iter().map(|x| (x.reported,x.plane,x.relation,x.admitted)).collect();
        assert_eq!(audit, [
            (true,P::Mismatch,W::Contained,false), (true,P::Missing,W::TouchesOutside,false),
            (true,P::Match,W::PartialOverlap,false), (true,P::Match,W::Disjoint,false),
            (true,P::Match,W::Missing,false), (false,P::Missing,W::Missing,false),
        ]);
        // An explicitly present but entirely unknown record is different
        // from an omitted slot. Neither may borrow its neighbor's evidence.
        d[1].voltage_v = None;
        let q = admit_crossover_voltage(&r[..4], &[d[1],d[3]]).unwrap();
        assert_eq!(q.reads.iter().map(|x| (x.id.as_str(),x.reported)).collect::<Vec<_>>(),
                   [("r0",false),("r1",true),("r2",false),("r3",true)]);
        assert_eq!((q.reads[1].plane,q.reads[1].relation), (P::Missing,W::Missing));
        assert!(!admit_crossover_voltage(&r,&[]).unwrap().admitted);
    }

    #[test]
    fn exhaustive_closed_interval_classes_match_membership_on_a_doubled_grid() {
        // Every integer endpoint has a half-step probe on either side; the
        // number of common probe points distinguishes a singleton intersection
        // from one with positive width without repeating the endpoint algorithm.
        let mut counts = [0usize; 4];
        for a in -4..=4 { for b in a..=4 { for c in -4..=4 { for d in c..=4 {
            let mut outside = false;
            let mut common = 0usize;
            for t in (2*c)..=(2*d) {
                if (2*a..=2*b).contains(&t) { common += 1; } else { outside = true; }
            }
            let (class, index) = if !outside { (W::Contained,0) }
                else { match common { 0 => (W::Disjoint,1), 1 => (W::TouchesOutside,2), _ => (W::PartialOverlap,3) } };
            counts[index] += 1;
            assert_eq!(numeric_relation([a as f64,b as f64],[c as f64,d as f64]), class);
        }}}}
        assert_eq!(counts.iter().sum::<usize>(), 2025);
        assert!(counts.iter().all(|n| *n > 0));
    }

    #[test]
    fn adjacent_floats_signed_zero_subnormals_and_extremes_are_not_rounded() {
        let m = f64::MAX;
        let prev = f64::from_bits(m.to_bits()-1);
        let u = f64::from_bits(1);
        let above_one = f64::from_bits(1.0f64.to_bits()+1);
        for (r,d,want) in [
            ([-m,m],[-m,m],W::Contained),
            ([prev,m],[m,m],W::Contained),
            ([-m,-m],[m,m],W::Disjoint),
            ([-m,-prev],[-prev,m],W::TouchesOutside),
            ([prev,m],[-m,m],W::PartialOverlap),
            ([0.0,-0.0],[-0.0,0.0],W::Contained),
            ([-0.0,0.0],[-u,u],W::TouchesOutside),
            ([1.0,1.0],[above_one,above_one],W::Disjoint),
        ] { assert_eq!(numeric_relation(r,d),want); }
    }

    #[test]
    fn invalid_bands_ids_and_reports_are_errors_even_after_prior_hold() {
        let r = IDS.map(registered);
        let d = IDS.map(delivered);
        for n in [0,1,2,3,5] { assert!(admit_crossover_voltage(&r[..n], &[]).is_err()); }
        assert!(admit_crossover_voltage(&r[..4], &d[..5]).is_err());
        let mut dup = r;
        dup[3].id = dup[0].id;
        assert!(admit_crossover_voltage(&dup, &[]).is_err());
        for pair in [[d[1],d[0]], [d[0],d[0]], [d[0],delivered("foreign")]] {
            assert!(admit_crossover_voltage(&r,&pair).is_err());
        }
        for invalid_id in ["", "  ", "p ", "\np", "pre\0mid"] {
            let mut bad = r;
            bad[3].sense_plane = invalid_id;
            assert!(admit_crossover_voltage(&bad,&[]).is_err());
            bad = r;
            bad[3].id = invalid_id;
            assert!(admit_crossover_voltage(&bad,&[]).is_err());
            let mut obs = d;
            obs[5].sense_plane = Some(invalid_id);
            assert!(admit_crossover_voltage(&r,&obs).is_err());
        }
        for invalid in [[2.0,1.0],[f64::NAN,1.0],[-1.0,f64::INFINITY],[f64::NEG_INFINITY,1.0]] {
            let mut bad = r;
            bad[5].voltage_v = invalid;
            assert!(admit_crossover_voltage(&bad,&[]).is_err());
            let mut obs = d;
            obs[0].voltage_v = None;
            obs[5].sense_plane = None;
            obs[5].voltage_v = Some(invalid);
            assert!(admit_crossover_voltage(&r,&obs).is_err());
        }
    }

    #[test]
    fn clipped_spot_unknown_apertures_and_wrong_clocks_cannot_launder_a_voltage() {
        let read = ReadTimeWindow { clock:"smu/trigger-epoch",time_s:[1.0,2.0] };
        let envelope = |time_s| MeasuredVoltageEnvelope {
            covered:ReadTimeWindow { time_s, ..read },voltage_v:[0.099,0.101],
        };
        for good in [[1.0,2.0],[-f64::MAX,f64::MAX]] {
            let m = envelope(good);
            assert_eq!(voltage_over_read_aperture(Some(read),Some(m)).unwrap(),Some(m.voltage_v));
        }
        for partial in [[1.0,1.0],[1.0,1.5],[2.0,3.0],[1.5,2.5],[5.0,8.0]] {
            assert_eq!(voltage_over_read_aperture(Some(read),Some(envelope(partial))).unwrap(),None);
        }
        let mut m = envelope([1.0,2.0]);
        m.covered.clock = "different/origin";
        assert_eq!(voltage_over_read_aperture(Some(read),Some(m)).unwrap(),None);
        assert_eq!(voltage_over_read_aperture(None,Some(m)).unwrap(),None);
        assert_eq!(voltage_over_read_aperture(Some(read),None).unwrap(),None);
        // A nominal 0.100-V command or a current reading provides no voltage
        // envelope. If this is the only evidence for one row, keep every row
        // in view but do not admit the packet.
        let r = IDS.map(registered);
        let mut d = IDS.map(delivered);
        d[1].voltage_v = voltage_over_read_aperture(Some(read), None).unwrap();
        let q = admit_crossover_voltage(&r[..4],&d[..4]).unwrap();
        assert!(!q.admitted);
        assert_eq!((q.reads[1].plane,q.reads[1].relation),(P::Match,W::Missing));
        let invalid = MeasuredVoltageEnvelope { voltage_v:[f64::NAN,1.0], ..m };
        assert!(voltage_over_read_aperture(None,Some(invalid)).is_err());
        assert!(voltage_over_read_aperture(Some(ReadTimeWindow { time_s:[2.0,1.0], ..read }), None).is_err());
    }
}
