//! Issue a three-point forecast with exactly one shared, calibrated offset.
use super::{
    create_file,
    iv_square_transfer_command::valid_id,
    iv_three_point_curvature_command::{number, read_query_bytes},
    required, Result,
};
use clotho_core::{
    iv_three_point_curvature::ThreePointClock,
    iv_three_point_shared_offset::{
        forecast_three_point_shared_offset, OffsetConditioningWorld, OffsetSupport,
        RawOffsetQualification, ThreePointOffsetBounds, ThreePointOffsetTarget,
    },
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    schema: String,
    case_id: String,
    signal_unit: String,
    issue_at_s: Value,
    target_at_s: Value,
    curvature_cap: Option<Value>,
    common_offset: Option<Value>,
    bounds_available_at_s: Option<Value>,
    independent_bounds_qualified: bool,
    common_offset_qualified: bool,
    qualified_clock: bool,
    ordered_ties: bool,
    points: [Point; 3],
    target_plane: Plane,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    event_at_s: Value,
    available_at_s: Option<Value>,
    reading: Option<Value>,
    residual: Option<Value>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Plane {
    Latent {},
    SharedRaw {
        independently_qualified: bool,
        model_available_at_s: Option<Value>,
        residual: Option<Value>,
    },
    ResetRaw {
        independently_qualified: bool,
        model_available_at_s: Option<Value>,
        residual: Option<Value>,
        new_offset: Option<Value>,
    },
}

fn optional(raw: Option<&Value>) -> Result<Option<f64>> {
    raw.map(number).transpose()
}
fn box64(raw: Option<&Value>) -> Result<Option<[f64; 2]>> {
    let Some(raw) = raw else { return Ok(None); };
    let r = raw
        .as_array()
        .filter(|r| r.len() == 2)
        .ok_or("A signed bound must contain two finite numbers")?;
    Ok(Some([number(&r[0])?, number(&r[1])?]))
}

impl Plane {
    fn id(&self) -> &'static str {
        match self {
            Self::Latent {} => "latent",
            Self::SharedRaw { .. } => "shared_raw",
            Self::ResetRaw { .. } => "reset_raw",
        }
    }

    fn model(&self, with_payload: bool) -> Result<ThreePointOffsetTarget> {
        let read = |v: &Option<Value>| {
            if with_payload {
                box64(v.as_ref())
            } else {
                Ok(None)
            }
        };
        let qualify = |good: bool, at: Option<&Value>| -> Result<RawOffsetQualification> {
            Ok(RawOffsetQualification {
                independently_qualified: good,
                model_available_at_s: optional(at)?,
            })
        };
        match self {
            Self::Latent {} => Ok(ThreePointOffsetTarget::Latent),
            Self::SharedRaw {
                independently_qualified,
                model_available_at_s,
                residual,
            } => Ok(ThreePointOffsetTarget::SharedRaw {
                qualification: qualify(*independently_qualified, model_available_at_s.as_ref())?,
                residual: read(residual)?,
            }),
            Self::ResetRaw {
                independently_qualified,
                model_available_at_s,
                residual,
                new_offset,
            } => Ok(ThreePointOffsetTarget::ResetRaw {
                qualification: qualify(*independently_qualified, model_available_at_s.as_ref())?,
                residual: read(residual)?,
                new_offset: read(new_offset)?,
            }),
        }
    }
}

fn band(s: &OffsetSupport) -> Value {
    json!({
        "support_cf":s.support_cf, "endpoints_attained":s.endpoints_attained,
        "width_cf":s.width_cf, "zero_in_support":s.zero_in_support
    })
}

fn world(w: &OffsetConditioningWorld) -> Value {
    json!({
        "past_offset_cf":w.past_offset_cf, "past_residuals_cf":w.past_residuals_cf,
        "latent_past_cf":w.latent_past_cf, "latent_limit_cf":w.latent_limit_cf,
        "target_offset_cf":w.target_offset_cf, "target_residual_cf":w.target_residual_cf
    })
}

fn issue(q: Query) -> Result<Value> {
    if q.schema != "clotho.iv-three-point-shared-offset-query.v1"
        || !valid_id(&q.case_id)
        || !matches!(q.signal_unit.as_str(), "A" | "V")
    {
        return Err("Require three-point shared-offset schema, valid case ID, and A or V".into());
    }
    let [p0, p1, p2] = &q.points;
    let clock = ThreePointClock {
        event_at_s: [
            number(&p0.event_at_s)?,
            number(&p1.event_at_s)?,
            number(&p2.event_at_s)?,
        ],
        available_at_s: [
            optional(p0.available_at_s.as_ref())?,
            optional(p1.available_at_s.as_ref())?,
            optional(p2.available_at_s.as_ref())?,
        ],
        issue_at_s: number(&q.issue_at_s)?,
        target_at_s: number(&q.target_at_s)?,
        bounds_available_at_s: optional(q.bounds_available_at_s.as_ref())?,
        independent_bounds_qualified: q.independent_bounds_qualified,
        qualified_clock: q.qualified_clock,
        ordered_ties: q.ordered_ties,
    };
    let out = if clock.hold_reason()?.is_some() || !q.common_offset_qualified {
        forecast_three_point_shared_offset(
            &clock,
            q.common_offset_qualified,
            None,
            [None; 3],
            &ThreePointOffsetTarget::Latent,
        )?
    } else {
        let metadata = q.target_plane.model(false)?;
        if metadata.hold_reason(&clock)?.is_some() {
            // A late or unqualified raw model must not let any signal payload
            // change the status or expose data, even if some other reads are early.
            forecast_three_point_shared_offset(&clock, true, None, [None; 3], &metadata)?
        } else {
            let residuals = [
                box64(p0.residual.as_ref())?,
                box64(p1.residual.as_ref())?,
                box64(p2.residual.as_ref())?,
            ];
            let bounds = match (
                optional(q.curvature_cap.as_ref())?,
                box64(q.common_offset.as_ref())?,
                residuals,
            ) {
                (Some(curvature_cap), Some(common_offset), [Some(r0), Some(r1), Some(r2)]) => {
                    Some(ThreePointOffsetBounds {
                        curvature_cap,
                        common_offset,
                        signed_residuals: [r0, r1, r2],
                    })
                }
                _ => None,
            };
            forecast_three_point_shared_offset(
                &clock,
                true,
                bounds.as_ref(),
                [
                    optional(p0.reading.as_ref())?,
                    optional(p1.reading.as_ref())?,
                    optional(p2.reading.as_ref())?,
                ],
                &q.target_plane.model(true)?,
            )?
        }
    };
    Ok(json!({
        "schema":"clotho.iv-three-point-shared-offset-issued.v1",
        "case_id":q.case_id, "signal_unit":q.signal_unit,
        "issue_at_s":clock.issue_at_s, "target_at_s":clock.target_at_s,
        "target_plane":q.target_plane.id(),
        "status":out.status,
        "support_cf":out.support.as_ref().map(|s|&s.support_cf),
        "endpoints_attained":out.support.as_ref().map(|s|s.endpoints_attained),
        "width_cf":out.support.as_ref().map(|s|&s.width_cf),
        "zero_in_support":out.support.as_ref().map(|s|s.zero_in_support),
        "conditioning_worlds":out.conditioning_worlds.as_ref().map(|w|[world(&w[0]),world(&w[1])]),
        "independent_offset_status":out.independent_offset_status,
        "independent_offset_control":out.independent_offset.as_ref().map(band),
        "strict_width_gain_vs_independent_offsets":out.strict_width_gain_vs_independent_offsets,
        "strict_set_gain_vs_independent_offsets":out.strict_set_gain_vs_independent_offsets,
        "target_unlinked_control":out.target_unlinked.as_ref().map(band),
        "strict_target_link_gain":out.strict_target_link_gain,
        "scope":"Conditional support on one unchanged C2 trace with an independently qualified hard curvature cap, signed constant past offset and independent closed residual boxes. Shared raw cancels only the same offset; reset raw has an independently bounded replacement. No aperture, drifting offset, measured target, population coverage or hardware accuracy claim. Conditioning worlds give valid pasts and future limits, not equality witnesses at open limits. Exact values use signed binary continued fractions."
    }))
}

pub(super) fn run(opts: &HashMap<String, String>) -> Result<()> {
    if opts.keys().any(|k| k != "--input" && k != "--out") {
        return Err("Unexpected shared-offset option".into());
    }
    let query = read_query_bytes(Path::new(required(opts, "--input")?))?;
    let out = serde_json::to_vec(&issue(serde_json::from_slice(&query)?)?)?;
    create_file(Path::new(required(opts, "--out")?), &out)
}

#[cfg(test)]
mod tests {
    use super::super::iv_three_point_curvature_command::canonical_query_bytes;
    use super::*;

    fn base() -> Value {
        json!({"schema":"clotho.iv-three-point-shared-offset-query.v1","case_id":"pt","signal_unit":"V",
            "issue_at_s":0., "target_at_s":1., "curvature_cap":1.,"bounds_available_at_s":-4.,
            "common_offset":[-0.5,0.5],"common_offset_qualified":true,"independent_bounds_qualified":true,
            "qualified_clock":true,"ordered_ties":true,
            "points":[{"event_at_s":-2.,"available_at_s":-2.,"reading":1.,"residual":[0.,0.]},
                      {"event_at_s":-1.,"available_at_s":-1.,"reading":1.,"residual":[0.,0.]},
                      {"event_at_s":0.,"available_at_s":0.,"reading":1.,"residual":[0.,0.]}],
            "target_plane":{"kind":"shared_raw","independently_qualified":true,
                            "model_available_at_s":-4.,"residual":[0.,0.]}})
    }
    fn wire(s: &str) -> Result<Value> {
        issue(serde_json::from_slice(&canonical_query_bytes(
            s.as_bytes(),
        )?)?)
    }
    fn go(v: Value) -> Result<Value> {
        wire(&serde_json::to_string(&v)?)
    }
    #[test]
    fn same_schema_makes_raw_and_latent_choices_explicit() {
        let mut q = base();
        let o = go(q.clone()).unwrap();
        assert_eq!(o["status"], "issued");
        assert_eq!(o["target_plane"], "shared_raw");
        assert_eq!(o["endpoints_attained"], json!([false, false]));
        assert_eq!(o["zero_in_support"], false);
        assert_eq!(o["strict_target_link_gain"], true);
        assert_eq!(o["target_unlinked_control"]["zero_in_support"], true);
        q["target_plane"]["kind"] = json!("reset_raw");
        assert_eq!(
            go(q.clone()).unwrap()["status"],
            "missing_target_reset_bounds"
        );
        q["target_plane"]["new_offset"] = json!([-0.5, 0.5]);
        let reset = go(q.clone()).unwrap();
        assert_eq!(
            reset["support_cf"],
            o["target_unlinked_control"]["support_cf"]
        );
        assert!(reset["target_unlinked_control"].is_null());
        q["target_plane"] = json!({"kind":"latent"});
        let l = go(q.clone()).unwrap();
        assert_eq!(l["status"], "issued");
        assert_eq!(l["zero_in_support"], true);
        q["target_plane"]["residual"] = json!([0., 0.]);
        assert!(
            go(q).is_err(),
            "latent query must not have an unlabelled future error"
        );
    }
    #[test]
    fn visible_number_or_bad_input_cannot_override_frozen_schema() {
        let mut q = base();
        for (k, v) in [("reading", json!(123)), ("new_offset", json!([0., 0.]))] {
            let mut bad = q.clone();
            bad["target_plane"][k] = v;
            assert!(go(bad).is_err());
        }
        q["points"][0]["error"] = json!([0., 0.]);
        assert!(go(q).is_err());
        let mut q = base();
        q["target_reading"] = json!(0.);
        assert!(go(q).is_err());
        let mut q = base();
        q["common_offset"] = json!("REPLACE");
        let s = serde_json::to_string(&q)
            .unwrap()
            .replace("\"REPLACE\"", "1e9999");
        assert!(wire(&s).is_err());
    }
    #[test]
    fn unavailable_prefix_or_future_model_cannot_partially_release_values() {
        for mode in 0..4 {
            let mut q = base();
            match mode {
                0 => q["points"][0]["available_at_s"] = json!(0.5),
                1 => q["target_plane"]["model_available_at_s"] = json!(0.5),
                2 => q["target_plane"]["independently_qualified"] = json!(false),
                _ => q["common_offset_qualified"] = json!(false),
            }
            let base = go(q.clone()).unwrap();
            for key in [
                "support_cf",
                "endpoints_attained",
                "width_cf",
                "conditioning_worlds",
                "independent_offset_status",
                "independent_offset_control",
                "target_unlinked_control",
            ] {
                assert!(base[key].is_null());
            }
            q["curvature_cap"] = json!("REPLACE");
            q["common_offset"] = json!([1., "REPLACE"]);
            q["points"][2]["reading"] = json!("REPLACE");
            q["target_plane"]["residual"] = json!({"nested":"REPLACE"});
            let changed = serde_json::to_string(&q)
                .unwrap()
                .replace("\"REPLACE\"", "-1e-9999");
            assert_eq!(wire(&changed).unwrap(), base);
        }
    }
    #[test]
    fn equal_target_model_and_issue_clock_requires_certified_order() {
        let mut q = base();
        q["issue_at_s"] = json!(0.25);
        q["target_plane"]["model_available_at_s"] = json!(0.25);
        for (i, t) in [-1.875, -0.875, 0.125].iter().enumerate() {
            q["points"][i]["available_at_s"] = json!(t);
        }
        q["ordered_ties"] = json!(false);
        assert_eq!(
            go(q.clone()).unwrap()["status"],
            "target_model_not_available_at_issue"
        );
        q["ordered_ties"] = json!(true);
        assert_eq!(go(q).unwrap()["status"], "issued");
    }
}
