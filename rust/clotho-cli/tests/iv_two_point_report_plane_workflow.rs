//! Black-box CLI: explicit raw transfer, target residual, qualification,
//! and no fallback to a more favorable latent result.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-report-plane-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn launch(&self, query: &Value, name: &str) -> Option<Value> {
        let q = self.0.join(format!("{name}.in"));
        let out = self.0.join(format!("{name}.out"));
        fs::write(&q, serde_json::to_vec(query).unwrap()).unwrap();
        let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .args(["issue-iv-two-point-report-plane", "--input"])
            .arg(q)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        if !r.status.success() {
            assert!(!out.exists());
            return None;
        }
        Some(serde_json::from_slice(&fs::read(out).unwrap()).unwrap())
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn q() -> Value {
    json!({
        "schema":"clotho.iv-two-point-report-plane-query.v1", "case_id":"future-point",
        "signal_unit":"A", "issue_at_s":1.5, "target_at_s":2, "bounds_available_at_s":-1,
        "qualified_clock":true, "ordered_ties":false, "independent_bounds_qualified":true,
        "reference_at_s":0, "offset":[-1,1], "drift":[-1,1], "curvature_cap":0,
        "points":[{"event_at_s":0,"available_at_s":0.25,"reading":0,"residual":[0,0]},
                  {"event_at_s":1,"available_at_s":1.25,"reading":0,"residual":[0,0]}],
        "target":{"mode":"raw_same_plane", "qualified":true, "model_available_at_s":0, "residual":[0,0]}
    })
}
fn integer(v: i64) -> Value {
    json!([v.is_negative(), [format!("{:b}", v.unsigned_abs())]])
}
fn band(x: i64, y: i64) -> Value {
    json!([integer(x), integer(y)])
}

#[test]
fn exact_output_separates_five_regimes_including_both_resets() {
    let s = Scratch::new();
    for (mode, h) in [
        ("latent", 3),
        ("raw_same_plane", 0),
        ("raw_reset_offset", 2),
        ("raw_reset_drift", 4),
        ("raw_reset_both", 6),
    ] {
        let mut x = q();
        x["target"]["mode"] = json!(mode);
        if mode == "latent" {
            x["target"] = json!({"mode":"latent"});
        }
        if matches!(mode, "raw_reset_offset" | "raw_reset_both") {
            x["target"]["offset"] = json!([-1, 1]);
        }
        if matches!(mode, "raw_reset_drift" | "raw_reset_both") {
            x["target"]["drift"] = json!([-1, 1]);
        }
        let p = s.launch(&x, mode).unwrap();
        assert_eq!(p["target_mode"], mode);
        assert_eq!(p["status"], "issued");
        assert_eq!(p["support_cf"], band(-h, h));
        assert_eq!(p["width_cf"], integer(2 * h));
        if mode == "latent" {
            assert!(p["target_unlinked_support_cf"].is_null());
            assert!(p["witnesses_cf"][0]["target_calibration_cf"].is_null());
        } else {
            assert_eq!(p["target_unlinked_support_cf"], band(-6, 6));
            assert_eq!(p["strict_link_gain"], h < 6);
            assert_eq!(p["witnesses_cf"][0]["target_residual_cf"], integer(0));
        }
    }
}

#[test]
fn late_model_and_late_measurements_do_not_leak_unparsed_numeric_payloads() {
    let s = Scratch::new();
    let mut x = q();
    x["target"]["model_available_at_s"] = json!(1.5);
    let late = s.launch(&x, "late").unwrap();
    assert_eq!(late["status"], "target_model_not_available_at_issue");
    x["points"][1]["reading"] = json!("private");
    x["offset"] = json!({ "unavailable":true });
    x["target"]["residual"] = json!({ "unavailable":true });
    assert_eq!(late, s.launch(&x, "mutated_late").unwrap());
    for key in [
        "witnesses_cf",
        "support_cf",
        "width_cf",
        "target_unlinked_support_cf",
        "target_unlinked_width_cf",
        "strict_link_gain",
        "witness_origin_at_s",
    ] {
        assert!(late[key].is_null());
    }
    x["points"][1]["available_at_s"] = json!(1.6);
    let late = s.launch(&x, "late_prefix").unwrap();
    assert_eq!(late["status"], "point_not_available_at_issue");
    assert_eq!(late["target_mode"], "raw_same_plane");
    assert!(late["support_cf"].is_null());
}
#[test]
fn missing_replacements_never_fall_back_to_shared_or_latent() {
    let s = Scratch::new();
    let mut x = q();
    x["target"]["mode"] = json!("raw_reset_both");
    x["target"]["offset"] = json!([0, 0]);
    let p = s.launch(&x, "missing_reset").unwrap();
    assert_eq!(p["status"], "missing_target_reset_bounds");
    assert!(p["support_cf"].is_null() && p["witnesses_cf"].is_null());
    x["target"]["drift"] = json!([1, -1]);
    assert!(s.launch(&x, "reversed_drift").is_none());
    x["target"]["mode"] = json!("raw_same_plane");
    assert!(s.launch(&x, "forbidden_reset").is_none());
    let mut x = q();
    x["target"].as_object_mut().unwrap().remove("residual");
    let p = s.launch(&x, "missing_residual").unwrap();
    assert_eq!(p["status"], "missing_target_residual");
    x["target"]["qualified"] = json!(false);
    assert_eq!(
        s.launch(&x, "unqualified").unwrap()["status"],
        "unqualified_target_plane"
    );
    x["target"]["future_reading"] = json!(1);
    assert!(s.launch(&x, "future_value").is_none());
}
