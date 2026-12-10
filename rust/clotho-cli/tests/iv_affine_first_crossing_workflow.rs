use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn query() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-affine-first-crossing/query.json"
    ))
    .unwrap()
}
fn band(lo: i64, hi: i64) -> Value {
    json!([[lo, 1], [hi, 1]])
}
fn row(id: &str, x: i64, y: i64) -> Value {
    json!({"id":id,"voltage":[0,1],"acquired_tick":5,"received_tick":7,"reference":band(x,x),
           "latent":band(0,0),"device":band(y,y)})
}
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-affine-cross-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, v: &Value, tag: &str) -> Option<Value> {
        let input = self.0.join(format!("{tag}.in"));
        let out = self.0.join(format!("{tag}.out"));
        fs::write(&input, serde_json::to_vec(v).unwrap()).unwrap();
        let s = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-affine-first-crossing")
            .arg("--input")
            .arg(input)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        if s.status.success() {
            Some(serde_json::from_slice(&fs::read(out).unwrap()).unwrap())
        } else {
            assert!(!out.exists());
            None
        }
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn possible(z: &Value, first: Value, never: bool, ind: Value, independent_never: bool) {
    assert_eq!(z["status"], "predicted");
    assert_eq!(z["first_indices"], first);
    assert_eq!(z["never_possible"], never);
    assert_eq!(z["independent_first_indices"], ind);
    assert_eq!(z["independent_never_possible"], independent_never);
    let mut labels = first.as_array().unwrap().clone();
    if never {
        labels.push(Value::Null);
    }
    assert_eq!(
        z["witnesses"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w["first_index"].clone())
            .collect::<Vec<_>>(),
        labels
    );
}
#[test]
fn exact_noncontiguous_first_indices_not_a_bracket_and_ties_are_hits() {
    let d = Dir::new();
    let z = d.run(&query(), "gaps").unwrap();
    possible(&z, json!([0, 2]), false, json!([0, 1, 2]), false);
    assert_eq!(z["knot_order"][2]["id"], "K2");
    assert_eq!(z["knot_order"][0]["voltage"], z["knot_order"][2]["voltage"]); // distinct event
    assert_eq!(
        z["witnesses"][0]["gain_cf"],
        json!([false, ["1", "1", "11"]])
    ); // 7/4
    assert_eq!(z["witnesses"][1]["gain_cf"], json!([false, ["1", "100"]])); // 5/4
}
#[test]
fn no_joint_never_despite_individual_misses_and_signed_reference() {
    let d = Dir::new();
    let mut t = query();
    t["knots"].as_array_mut().unwrap().truncate(2);
    t["knots"][1]["reference"] = band(-1, -1);
    t["knots"][1]["latent"] = band(3, 3);
    let z = d.run(&t, "opposed").unwrap();
    possible(&z, json!([0, 1]), false, json!([0, 1]), true);
}
#[test]
fn open_gain_prefix_can_be_nonempty_only_away_from_all_vertices() {
    let d = Dir::new();
    let mut t = query();
    t["calibrated_gain"] = band(1, 3);
    t["threshold"] = json!([2, 1]);
    for (i, (r, l)) in [(-1, 3), (1, -1), (0, 2)].iter().copied().enumerate() {
        t["knots"][i]["reference"] = band(r, r);
        t["knots"][i]["latent"] = band(l, l);
    }
    let z = d.run(&t, "interior").unwrap();
    possible(&z, json!([0, 1, 2]), false, json!([0, 1, 2]), false);
    // First at 0 requires g=1, first at 1 requires g=3; their strictly open complement
    // supplies the later event. A vertex-only truth table would lose the last index.
    for (w, g) in z["witnesses"]
        .as_array()
        .unwrap()
        .iter()
        .zip(["1", "11", "10"])
    {
        assert_eq!(w["gain_cf"], json!([false, [g]]));
    }
    t["calibrated_gain"] = band(1, 1);
    possible(
        &d.run(&t, "singleton").unwrap(),
        json!([0]),
        false,
        json!([0]),
        false,
    );
}
#[test]
fn fitted_calibration_line_is_not_decoupled_and_an_empty_region_is_not_never() {
    let d = Dir::new();
    let mut t = query();
    t["calibrated_offset"] = band(-1, 0);
    t["threshold"] = json!([1, 1]);
    t["knots"].as_array_mut().unwrap().truncate(2);
    t["rows"] = json!([row("old-r", 1, 1)]); // b=1-g
    possible(
        &d.run(&t, "line").unwrap(),
        json!([0]),
        false,
        json!([0]),
        false,
    );
    t["rows"] = json!([]);
    possible(
        &d.run(&t, "free").unwrap(),
        json!([0]),
        true,
        json!([0, 1]),
        true,
    );
    t["rows"] = json!([row("old-r", 1, 1), row("old-s", 1, 2)]);
    let z = d.run(&t, "badregion").unwrap();
    assert_eq!(z["status"], "incompatible");
    assert!(
        z["never_possible"].is_null() && z["first_indices"].is_null() && z["witnesses"].is_null()
    );
}
#[test]
fn overlapping_boxes_allow_different_reports_at_same_nuisance_and_exact_near_tie() {
    let d = Dir::new();
    let mut t = query();
    t["knots"].as_array_mut().unwrap().truncate(2);
    t["calibrated_gain"] = band(1, 1);
    for k in t["knots"].as_array_mut().unwrap() {
        k["reference"] = band(-1, 1);
        k["latent"] = band(-1, 1);
    }
    possible(
        &d.run(&t, "box").unwrap(),
        json!([0, 1]),
        true,
        json!([0, 1]),
        true,
    );
    let n = 1_i64 << 53;
    t["threshold"] = json!([n + 1, n]);
    t["knots"][0]["reference"] = band(1, 1);
    t["knots"][0]["latent"] = band(0, 0);
    t["knots"][1]["reference"] = json!([[n + 1, n], [n + 1, n]]);
    t["knots"][1]["latent"] = band(0, 0);
    possible(
        &d.run(&t, "tiny").unwrap(),
        json!([1]),
        false,
        json!([1]),
        false,
    );
    t["threshold"] = json!([n + 2, n]);
    possible(
        &d.run(&t, "allmiss").unwrap(),
        json!([]),
        true,
        json!([]),
        true,
    );
}
#[test]
fn unqualified_missing_late_or_disordered_is_hold_not_a_numeric_prediction() {
    let d = Dir::new();
    let hold = |v: &Value, tag: &str, reason: &str| {
        let z = d.run(v, tag).unwrap();
        assert_eq!(z["status"], "hold");
        assert_eq!(z["reason"], reason);
        for f in [
            "first_indices",
            "never_possible",
            "independent_first_indices",
            "independent_never_possible",
            "witnesses",
        ] {
            assert!(z[f].is_null());
        }
    };
    for f in [
        "same_transfer_qualified",
        "independent_calibration_qualified",
        "joint_hard_boxes_qualified",
        "registered_ordered_grid_qualified",
        "matched_voltages_qualified",
    ] {
        let mut t = query();
        t[f] = json!(false);
        t["rows"] = json!("not eligible to parse");
        hold(&t, f, "unqualified_comparison");
    }
    for f in [
        "calibrated_gain",
        "calibrated_offset",
        "threshold",
        "rows",
        "knots",
        "calibration_ready_tick",
        "grid_ready_tick",
        "issue_tick",
    ] {
        let mut t = query();
        t.as_object_mut().unwrap().remove(f);
        hold(&t, f, "missing_qualified_packet");
    }
    let mut t = query();
    t["knots"][2]["target_tick"] = json!(22);
    hold(&t, "repeat_time", "ineligible_timing");
    t = query();
    t["knots"][1]["available_tick"] = json!(20);
    hold(&t, "late_box", "ineligible_timing");
    t = query();
    t["knots"][0]["target_tick"] = json!(20);
    hold(&t, "future_is_present", "ineligible_timing");
    t = query();
    t["grid_ready_tick"] = json!(20);
    hold(&t, "future_grid", "ineligible_timing");
    t = query();
    t["rows"] = json!([row("p", 1, 1)]);
    t["rows"][0]["received_tick"] = json!(20);
    hold(&t, "late_prior", "ineligible_timing");
    t["rows"][0]["received_tick"] = json!(4);
    hold(&t, "prior_reverse", "ineligible_timing");
    t["knots"] = json!([]);
    hold(&t, "empty", "empty_registered_grid");
}
#[test]
fn active_schema_rejects_held_labels_aliased_records_bad_boxes_and_untrusted_gain() {
    let d = Dir::new();
    let mut t = query();
    t["knots"][0]["device"] = band(1, 1);
    assert!(d.run(&t, "leak").is_none());
    t = query();
    t["observed_first_index"] = json!(2);
    assert!(d.run(&t, "targetlabel").is_none());
    t = query();
    t["rows"] = json!([row("K0", 1, 1)]);
    assert!(d.run(&t, "reused").is_none());
    t = query();
    t["knots"][1]["id"] = json!("K0");
    assert!(d.run(&t, "repeated").is_none());
    t = query();
    t["calibrated_gain"] = band(0, 2);
    assert!(d.run(&t, "badgain").is_none());
    t = query();
    t["knots"][2]["reference"] = band(1, -1);
    assert!(d.run(&t, "badrange").is_none());
    t = query();
    t["threshold"] = json!([1, 0]);
    assert!(d.run(&t, "badfrac").is_none());
    t = query();
    t["knots"][2]["voltage"] = json!([1, -1]);
    assert!(d.run(&t, "badvolt").is_none());
}
