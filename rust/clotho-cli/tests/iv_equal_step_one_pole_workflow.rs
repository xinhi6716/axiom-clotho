//! Exercise the actual disk and command contract; no simulated device claims.
use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};
struct Work(PathBuf);
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Work {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("clotho-pole4-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn run(&self, q: &Value) -> bool {
        let input = self.0.join("request.json");
        fs::write(&input, serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("audit-iv-equal-step-one-pole")
            .arg("--input")
            .arg(input)
            .arg("--out")
            .arg(self.0.join("answer.json"))
            .output()
            .unwrap()
            .status
            .success()
    }
    fn output(&self) -> Value {
        serde_json::from_slice(&fs::read(self.0.join("answer.json")).unwrap()).unwrap()
    }
}
fn query() -> Value {
    json!({"schema":"clotho.iv-equal-step-one-pole-query.v1","case_id":"four-comparison","signal_unit":"A",
    "qualified":true,"event_s":[[0,1],[1,1],[2,1],[3,1]],"curvature_cap":[1,8],"rate_band":[[1,4],[3,4]],
    "readings":[[14,1],[15,1],[17,1],[39,2]],"error_bounds": ([[[0,1],[0,1]];4])})
}
#[test]
fn opposing_exclusions_exact_interior_witness_and_no_clobber() {
    let w = Work::new("main");
    let q = query();
    assert!(w.run(&q));
    let out = w.output();
    assert_eq!(out["schema"], "clotho.iv-equal-step-one-pole-audit.v1");
    assert_eq!(out["status"], "compatible");
    assert_eq!(out["endpoint_sides"], json!(["above", "below"]));
    let c = &out["joint_rate_set"][0];
    assert_eq!(c["lower"]["root_sign"], 1);
    assert_eq!(c["upper"]["root_sign"], 1);
    assert_eq!(c["lower_attained"], false);
    assert_eq!(c["upper_attained"], false);
    assert_eq!(
        out["joint_rate_witness"],
        json!({"offset_cf":[false,["0","10"]],"root_sign":0,"radicand_cf":[false,["0"]]})
    );
    let bytes = fs::read(w.0.join("answer.json")).unwrap();
    let mut change = q;
    change["readings"][3] = json!([150, 3]);
    assert!(!w.run(&change));
    assert_eq!(fs::read(w.0.join("answer.json")).unwrap(), bytes);
}
#[test]
fn scope_hold_and_invalid_clock_do_not_open_report_payload() {
    let w = Work::new("hold");
    let mut q = query();
    q["qualified"] = json!(false);
    q["event_s"] = json!("opaque");
    q["readings"] = json!({"secret_outcome":"NOT_TO_BE_ECHOED"});
    q["error_bounds"] = json!("opaque");
    q["rate_band"] = json!(null);
    assert!(w.run(&q));
    let out = w.output();
    assert_eq!(out["status"], "unqualified_packet");
    assert!(
        out["joint_rate_set"].is_null()
            && out["independent_rate_set"].is_null()
            && out["endpoint_sides"].is_null()
    );
    assert!(!out.to_string().contains("NOT_TO_BE_ECHOED"));
    fs::remove_file(w.0.join("answer.json")).unwrap();
    q["qualified"] = json!(true);
    q["event_s"] = json!([[0, 1], [1, 1], [21, 10], [3, 1]]);
    assert!(w.run(&q));
    let out = w.output();
    assert_eq!(out["status"], "nonpositive_or_unequal_event_spacing");
    assert!(out["joint_rate_witness"].is_null() && out["independent_rate_witness"].is_null());
    assert!(!out.to_string().contains("NOT_TO_BE_ECHOED"));
}
#[test]
fn malformed_fraction_reversed_error_unknown_field_no_partial_file() {
    let w = Work::new("bad");
    for (key, value) in [
        ("target", json!(17)),
        ("signal_unit", json!("ohm")),
        ("curvature_cap", json!([0.0, 1])),
        ("curvature_cap", json!([1, 0])),
        ("curvature_cap", json!(0.25)),
        ("rate_band", json!([[0, 1], [1, 2]])),
        ("readings", json!([1, 2, 3, 4])),
        (
            "error_bounds",
            json!([
                [[1, 1], [0, 1]],
                [[0, 1], [0, 1]],
                [[0, 1], [0, 1]],
                [[0, 1], [0, 1]]
            ]),
        ),
    ] {
        let mut q = query();
        q[key] = value;
        assert!(!w.run(&q), "{key}");
        assert!(!w.0.join("answer.json").exists());
    }
}
