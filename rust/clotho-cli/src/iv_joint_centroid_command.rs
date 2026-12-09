//! Diagnostic only: exact common time/voltage centroids for ABBA read points.
use super::{create_file, repeat_endpoint_command::read_json, required, Result};
use clotho_core::iv_joint_crossover_centroid::{certify_joint_centroid, JointCentroidStatus};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    schema: String,
    common_clock_and_plane: bool,
    time_s: [f64; 4],
    voltage_v: [f64; 4],
    registered_center: Option<[f64; 2]>,
    minimum_weight: f64,
    readings_a: [Option<[f64; 2]>; 4],
}

fn audit(p: Packet) -> Result<Value> {
    if p.schema != "clotho.iv-joint-centroid.v1" {
        return Err("Unknown joint centroid schema".into());
    }
    if !p.time_s.iter().chain(&p.voltage_v).all(|x| x.is_finite())
        || p.time_s.windows(2).any(|w| w[0] >= w[1])
        || p.registered_center.iter().flatten().any(|x| !x.is_finite())
        || !(0.0..=0.5).contains(&p.minimum_weight)
        || p.readings_a.iter().flatten().any(|&[l, h]| !l.is_finite() || !h.is_finite() || l > h)
    {
        return Err("Invalid joint centroid time, voltage, weight floor, or reading bounds".into());
    }
    let missing: Vec<_> = p.readings_a.iter().enumerate().filter_map(|(i, r)| r.is_none().then_some(i)).collect();
    let (status, time, voltage, weights, radius, contrast) = if p.common_clock_and_plane {
        let g = certify_joint_centroid(p.time_s, p.voltage_v, p.registered_center, p.minimum_weight)?;
        let status = match g.status {
            JointCentroidStatus::Unique => "unique",
            JointCentroidStatus::Registered => "registered",
            JointCentroidStatus::Disjoint => "disjoint",
            JointCentroidStatus::RegistrationRequired => "registration_required",
            JointCentroidStatus::RegisteredAnchorMiss => "registered_anchor_miss",
            JointCentroidStatus::WeightFloor => "weight_floor",
        };
        (status, g.time(), g.voltage(), g.weights(), g.adaptive_voltage_radius(), g.contrast(p.readings_a)?)
    } else {
        ("hold_clock_or_plane", None, None, None, None, None)
    };
    let mode = match status {
        "unique" => "adaptive_geometry_only",
        "registered" => "caller_registered_center",
        _ => "not_admitted",
    };
    Ok(json!({
        "schema": "clotho.iv-joint-centroid-audit.v1",
        "status": status, "contrast_mode": mode, "read_order": ["a", "b", "b", "a"],
        "time_s": time, "voltage_v": voltage, "weights": weights,
        "adaptive_voltage_radius_v": radius, "missing_current_ordinals": missing,
        "contrast_a": contrast,
        "scope": "Uses attested common clock and sense plane, effective time and achieved voltage point values, not commands or voltage envelopes. Contrast A minus B cancels only a common affine function of time and voltage. Switching offsets, changing gains, separate slopes, or curvature can survive this contrast. The adaptive radius concerns existence of some admissible shared center under voltage perturbations, not the registered center, unchanged weights or prediction validity. Caller registration is not proven by this report. No actual sensor metrology or perturbation response is inferred."
    }))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unknown joint centroid option".into());
    }
    let value = audit(read_json(Path::new(required(opts, "--input")?))?)?;
    create_file(Path::new(required(opts, "--out")?), &serde_json::to_vec(&value)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet() -> Packet {
        Packet {
            schema: "clotho.iv-joint-centroid.v1".into(),
            common_clock_and_plane: true,
            time_s: [0.0, 1.0, 2.0, 3.0],
            voltage_v: [98.0, 99.0, 101.0, 102.0],
            registered_center: Some([1.5, 100.0]),
            minimum_weight: 0.0,
            readings_a: [Some([3.0; 2]), Some([3.0; 2]), Some([5.0; 2]), Some([9.0; 2])],
        }
    }

    #[test]
    fn no_adaptive_fallback_when_the_registered_voltage_is_missed() {
        let q = audit(packet()).unwrap();
        assert_eq!(q["status"], "registered");
        assert_eq!(q["contrast_a"], json!([2.0, 2.0]));
        let mut p = packet();
        p.voltage_v[2] = 103.0;
        let miss = audit(p).unwrap();
        assert_eq!(miss["status"], "registered_anchor_miss");
        assert!(miss["contrast_a"].is_null());
        assert!(miss["weights"].is_null());
        let mut p = packet();
        p.voltage_v[2] = 103.0;
        p.registered_center = None;
        let alt = audit(p).unwrap();
        assert_eq!(alt["contrast_mode"], "adaptive_geometry_only");
        assert_eq!(alt["time_s"], json!([1.125, 1.125]));
        assert_eq!(alt["voltage_v"], json!([99.5, 99.5]));
    }

    #[test]
    fn withheld_context_has_no_projected_contrast_or_weights() {
        let mut p = packet();
        p.common_clock_and_plane = false;
        p.readings_a[1] = None;
        let q = audit(p).unwrap();
        assert_eq!(q["status"], "hold_clock_or_plane");
        assert_eq!(q["missing_current_ordinals"], json!([1]));
        assert!(q["adaptive_voltage_radius_v"].is_null());
        assert!(q["contrast_a"].is_null());
        assert!(q["weights"].is_null());
        let mut bad = packet();
        bad.common_clock_and_plane = false;
        bad.readings_a[0] = Some([2.0, 1.0]);
        assert!(audit(bad).is_err());
    }
}
