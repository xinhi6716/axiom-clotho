//! Issue a sharp latent-point forecast from three previously received points.
use super::{create_file, iv_square_transfer_command::valid_id, required, Result};
use clotho_core::iv_three_point_curvature::{forecast_three_point_curvature, ThreePointClock};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, fs::File, io::Read, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    issue_at_s: Box<RawValue>,
    target_at_s: Box<RawValue>,
    curvature_cap: Option<Box<RawValue>>,
    bounds_available_at_s: Option<Box<RawValue>>,
    independent_bounds_qualified: bool,
    qualified_clock: bool,
    ordered_ties: bool,
    exact_points_qualified: bool,
    points: [Point; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    event_at_s: Box<RawValue>,
    available_at_s: Option<Box<RawValue>>,
    reading: Option<Box<RawValue>>,
}

/// A value whose numeric meaning is interpreted only after eligibility.
pub(super) type RawValue = Value;

pub(super) fn number(raw: &RawValue) -> Result<f64> {
    raw.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| "Expected a finite binary64 number".into())
}

/// Transport only: preserve *all* ordinary finite numeric and quoted bytes.
/// Serde first checks the original complete JSON grammar with IgnoredAny,
/// which does not round the numbers; an invalid number, unquoted object key
/// or trailing input must never become valid after substitution. A second,
/// quote/escape-aware pass replaces only syntactically valid nonrepresentable
/// numeric tokens (nonzero underflow or overflow) with an inert JSON object.
/// It is neither a number nor a string, so eligible numeric and string fields
/// reject it. Original object keys are validated before this transformation; unavailable payloads
/// cannot affect the issued result through an out-of-range numeral. This
/// local transform does not change the serde feature set or other commands.
pub(super) fn canonical_query_bytes(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.len() > 1024 * 1024 {
        return Err("Query exceeds 1 MiB".into());
    }
    serde_json::from_slice::<serde::de::IgnoredAny>(bytes)?;
    let mut out = Vec::with_capacity(bytes.len());
    let (mut start, mut i) = (0, 0);
    while i < bytes.len() {
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                i += 1;
                if c == b'\\' {
                    i += 1;
                } else if c == b'"' {
                    break;
                }
            }
        } else if bytes[i] == b'-' || bytes[i].is_ascii_digit() {
            let at = i;
            while i < bytes.len()
                && matches!(bytes[i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
            {
                i += 1;
            }
            // IgnoredAny already validated JSON number grammar and UTF-8.
            let token = std::str::from_utf8(&bytes[at..i])?;
            let from_wire = token.parse::<f64>();
            let mantissa_nonzero = token
                .split(['e', 'E'])
                .next()
                .unwrap_or("")
                .bytes()
                .any(|c| matches!(c, b'1'..=b'9'));
            if !matches!(from_wire, Ok(n) if n.is_finite() && (n!=0.0 || !mantissa_nonzero)) {
                out.extend_from_slice(&bytes[start..at]);
                out.extend_from_slice(br#"{"\u0000":null}"#);
                start = i;
            }
        } else {
            i += 1;
        }
    }
    out.extend_from_slice(&bytes[start..]);
    Ok(out)
}

fn maybe(raw: Option<&RawValue>) -> Result<Option<f64>> {
    raw.map(number).transpose()
}

/// Read a bounded query and isolate binary64 transport failures before evaluating payloads.
pub(super) fn read_query_bytes(path: &Path) -> Result<Vec<u8>> {
    canonical_query_bytes(&read_bounded_bytes(path)?)
}

/// Preserve exact on-disk bytes when checking a frozen issue.
pub(super) fn read_bounded_bytes(path: &Path) -> Result<Vec<u8>> {
    const MAX: u64 = 1024 * 1024;
    if !path.metadata()?.is_file() {
        return Err("Query must be a regular file".into());
    }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err("Query must be a regular file".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX {
        return Err("Query exceeds 1 MiB".into());
    }
    Ok(bytes)
}

fn coordinates(p: &Point) -> Result<(f64, Option<f64>)> {
    Ok((number(&p.event_at_s)?, maybe(p.available_at_s.as_deref())?))
}

pub(super) struct ThreePointInput {
    pub case_id: String,
    pub signal_unit: String,
    pub clock: ThreePointClock,
    pub exact_points_qualified: bool,
    pub curvature_cap: Option<f64>,
    pub readings: [Option<f64>; 3],
}

pub(super) fn read_input(path: &Path) -> Result<ThreePointInput> {
    decode_input(serde_json::from_slice(&read_query_bytes(path)?)?)
}

fn decode_input(q: Query) -> Result<ThreePointInput> {
    if q.schema != "clotho.iv-three-point-curvature-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Expected three-point curvature schema, valid case ID and A or V".into());
    }
    let [p0, p1, p2] = q.points;
    let times = [coordinates(&p0)?, coordinates(&p1)?, coordinates(&p2)?];
    let clock = ThreePointClock {
        event_at_s: times.map(|v| v.0),
        available_at_s: times.map(|v| v.1),
        issue_at_s: number(&q.issue_at_s)?,
        target_at_s: number(&q.target_at_s)?,
        bounds_available_at_s: maybe(q.bounds_available_at_s.as_deref())?,
        independent_bounds_qualified: q.independent_bounds_qualified,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
    };
    // No numerical payload is used, reported, or allowed to affect a HOLD
    // for failed clock or exact-point validity.
    let (curvature_cap, readings) = if clock.hold_reason()?.is_none() && q.exact_points_qualified {
        (
            maybe(q.curvature_cap.as_deref())?,
            [
                maybe(p0.reading.as_deref())?,
                maybe(p1.reading.as_deref())?,
                maybe(p2.reading.as_deref())?,
            ],
        )
    } else {
        (None, [None; 3])
    };
    Ok(ThreePointInput {
        case_id: q.case_id,
        signal_unit: q.signal_unit,
        clock,
        exact_points_qualified: q.exact_points_qualified,
        curvature_cap,
        readings,
    })
}

fn issue(q: ThreePointInput) -> Result<Value> {
    let out = forecast_three_point_curvature(
        &q.clock,
        q.exact_points_qualified,
        q.curvature_cap,
        q.readings,
    )?;
    Ok(json!({
        "schema": "clotho.iv-three-point-curvature-issued.v1",
        "case_id": q.case_id, "signal_unit": q.signal_unit,
        "issue_at_s": q.clock.issue_at_s, "target_at_s": q.clock.target_at_s,
        "status": out.status, "support_cf": out.support_cf,
        "endpoints_attained": out.endpoints_attained, "width_cf": out.width_cf,
        "latest_pair_hull_cf": out.latest_pair_hull_cf,
        "all_pairs_intersection_cf": out.all_pairs_intersection_cf,
        "strict_width_gain_vs_all_pairs": out.strict_width_gain_vs_all_pairs,
        "strict_set_gain_vs_all_pairs": out.strict_set_gain_vs_all_pairs,
        "zero_in_support": out.zero_in_support,
        "scope": "Conditional latent point on one qualified undisturbed C2 trace, using three received exact point values and an independent hard curvature bound in signal units/s^2. Pairwise controls are closed. False endpoint flags exclude equality; exclusion of zero need not imply a uniform margin. Rational CF transport only; no claim of device validation, noise accuracy, or prediction coverage."
    }))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected three-point curvature option".into());
    }
    let query = read_input(Path::new(required(opts, "--input")?))?;
    let encoded = serde_json::to_vec(&issue(query)?)?;
    create_file(Path::new(required(opts, "--out")?), &encoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> Value {
        json!({
            "schema":"clotho.iv-three-point-curvature-query.v1",
            "case_id":"synthetic-topology", "signal_unit":"A",
            "issue_at_s":0.25, "target_at_s":1, "curvature_cap":1,
            "bounds_available_at_s":-5, "independent_bounds_qualified":true,
            "qualified_clock":true, "ordered_ties":false, "exact_points_qualified":true,
            "points":[
                {"event_at_s":-2,"available_at_s":-1.75,"reading":1},
                {"event_at_s":-1,"available_at_s":-0.75,"reading":1},
                {"event_at_s":0,"available_at_s":0.125,"reading":1}
            ]
        })
    }
    fn raw(bytes: &[u8]) -> Result<Value> {
        issue(decode_input(serde_json::from_slice(
            &canonical_query_bytes(bytes)?,
        )?)?)
    }
    fn go(q: &Value) -> Result<Value> {
        raw(&serde_json::to_vec(q)?)
    }
    #[test]
    fn usable_issue_includes_strong_two_point_controls_and_topology() {
        let v = go(&example()).unwrap();
        assert_eq!(v["schema"], "clotho.iv-three-point-curvature-issued.v1");
        assert_eq!(v["status"], "issued");
        assert_eq!(v["support_cf"], v["latest_pair_hull_cf"]);
        assert_eq!(v["latest_pair_hull_cf"], v["all_pairs_intersection_cf"]);
        assert_eq!(v["endpoints_attained"], json!([false, false]));
        assert_eq!(v["zero_in_support"], false);
        assert_eq!(v["strict_set_gain_vs_all_pairs"], true);
        assert_eq!(v["strict_width_gain_vs_all_pairs"], false);
    }
    #[test]
    fn ignores_ineligible_payloads_including_out_of_binary64_json_numbers() {
        for (key, value, status) in [
            (
                "exact_points_qualified",
                json!(false),
                "unqualified_exact_points",
            ),
            ("qualified_clock", json!(false), "unqualified_clock"),
            (
                "independent_bounds_qualified",
                json!(false),
                "unqualified_bounds",
            ),
            (
                "bounds_available_at_s",
                json!(0.5),
                "bounds_not_available_at_issue",
            ),
            ("target_at_s", json!(0.25), "not_strictly_before_target"),
        ] {
            let mut q = example();
            q[key] = value;
            let baseline = go(&q).unwrap();
            assert_eq!(baseline["status"], status);
            for field in [
                "support_cf",
                "endpoints_attained",
                "width_cf",
                "all_pairs_intersection_cf",
                "zero_in_support",
            ] {
                assert!(baseline[field].is_null());
            }
            q["points"][0]["reading"] = json!({"opaque":["private",5]});
            q["points"][1]["reading"] = json!("HUGE");
            q["points"][2]["reading"] = json!("TINY");
            q["curvature_cap"] = json!("HUGE");
            let wire = q
                .to_string()
                .replace("\"HUGE\"", "3e9999")
                .replace("\"TINY\"", "1e-9999");
            assert_eq!(raw(wire.as_bytes()).unwrap(), baseline);
        }
    }
    #[test]
    fn all_three_read_receipts_must_be_known_and_arrived_or_verified_ordered_ties() {
        for i in 0..3 {
            let mut q = example();
            q["points"][i]["available_at_s"] = Value::Null;
            q["points"][i]["reading"] = json!({"secret":"opaque"});
            assert_eq!(go(&q).unwrap()["status"], "point_not_available_at_issue");
            q["points"][i]["available_at_s"] = json!(0.5);
            assert_eq!(go(&q).unwrap()["status"], "point_not_available_at_issue");
        }
        let mut q = example();
        q["points"][2]["available_at_s"] = json!(0.25);
        assert_eq!(go(&q).unwrap()["status"], "point_not_available_at_issue");
        q["ordered_ties"] = json!(true);
        assert_eq!(go(&q).unwrap()["status"], "issued");
        q["points"][1]["available_at_s"] = json!(-1.25);
        assert!(go(&q).is_err()); // physical receipt before its own event
        let mut q = example();
        q["points"][0]["available_at_s"] = json!(0.18);
        assert_eq!(go(&q).unwrap()["status"], "issued"); // delivery reordering is legal
    }
    #[test]
    fn rejects_target_fields_duplicates_invalid_clocks_and_unrepresentable_visible_scalars() {
        let mut q = example();
        q["target_reading"] = json!(999);
        assert!(go(&q).is_err());
        let mut q = example();
        q["points"][0]["signed_error"] = json!([-0.2, 0.2]);
        assert!(go(&q).is_err());
        let mut q = example();
        q["points"][0]["event_at_s"] = json!(-1);
        assert!(go(&q).is_err());
        let mut q = example();
        q["curvature_cap"] = json!(-1.);
        assert!(go(&q).is_err());
        for location in ["points", "issue_at_s", "curvature_cap"] {
            let mut q = example();
            if location == "points" {
                q["points"][0]["reading"] = json!("OPAQUE");
            } else {
                q[location] = json!("OPAQUE");
            }
            for raw_token in ["1e-9999", "-2e9999", "\"SECRET-NONNUMERIC\""] {
                let wire = q.to_string().replace("\"OPAQUE\"", raw_token);
                let err = raw(wire.as_bytes()).unwrap_err().to_string();
                assert!(!err.contains("SECRET"));
            }
        }
        let wire = example().to_string().replace(
            "\"issue_at_s\":0.25",
            "\"issue_at_s\":0.25,\"issue_at_s\":0.25",
        );
        assert!(raw(wire.as_bytes()).is_err());
    }
    #[test]
    fn scoped_transport_preserves_quoted_data_and_rejects_malformed_original_grammar() {
        let literal =
            br#"{ "keep" : ["1e9999", "-1e-9999", "quoted \"3e9999\"", 0.0, -0, 8.125, 4e-324] }"#;
        assert_eq!(canonical_query_bytes(literal).unwrap(), literal);
        let two = br#"{ "a" : [-1e-9999, [1e+9999], "1e+9999"] }"#;
        assert_eq!(
            canonical_query_bytes(two).unwrap(),
            br#"{ "a" : [{"\u0000":null}, [{"\u0000":null}], "1e+9999"] }"#
        );
        for bad in [
            r#"{1e9999:0}"#,
            r#"[{1e-9999:0}]"#,
            r#"[01e-9999]"#,
            r#"[1.e9999]"#,
            r#"[1e+]"#,
            r#"[1e999] 2"#,
            r#"[1e999,]"#,
            r#""bad\q""#,
        ] {
            assert!(canonical_query_bytes(bad.as_bytes()).is_err(), "{bad}");
        }
        let mut baseline = example();
        baseline["qualified_clock"] = json!(false);
        for field in [
            "case_id",
            "issue_at_s",
            "target_at_s",
            "bounds_available_at_s",
        ] {
            let mut q = baseline.clone();
            q[field] = json!("INVALID_TIME");
            for bad in ["1e-9999", "1e9999"] {
                let wire = q.to_string().replace("\"INVALID_TIME\"", bad);
                assert!(raw(wire.as_bytes()).is_err());
            }
        }
    }
    #[test]
    fn missing_data_incompatibility_and_irrational_support_yield_no_partial_prediction() {
        let mut q = example();
        q["points"][1]["reading"] = Value::Null;
        assert_eq!(go(&q).unwrap()["status"], "missing_point_reading");
        let mut q = example();
        q["curvature_cap"] = Value::Null;
        assert_eq!(go(&q).unwrap()["status"], "missing_hard_bounds");
        let mut q = example();
        q["points"][2]["reading"] = json!(1.5);
        let v = go(&q).unwrap();
        assert_eq!(v["status"], "nonrational_exact_endpoint");
        assert!(v["latest_pair_hull_cf"].is_null());
        q["points"][2]["reading"] = json!(3.);
        assert_eq!(go(&q).unwrap()["status"], "incompatible_exact_points");
    }
}
