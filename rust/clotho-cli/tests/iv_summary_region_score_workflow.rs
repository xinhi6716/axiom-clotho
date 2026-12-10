use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const ISSUE: &str = "freeze-iv-summary-region";
const SCORE: &str = "score-iv-summary-region";
const PLAN: &str = include_str!("../../../examples/summary-region-score/plan.json");
const HELD: &str = include_str!("../../../examples/summary-region-score/held.json");
const SEAL: &str = include_str!("../../../examples/affine-curve-score/seal.template.json");
const RECEIPT: &str = include_str!("../../../examples/affine-curve-score/receipt.template.json");
fn parse(s: &str) -> Value {
    serde_json::from_str(s).unwrap()
}
fn digest(bytes: &[u8]) -> Value {
    json!(format!("{:x}", Sha256::digest(bytes)))
}
struct Batch(PathBuf);
impl Batch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-summary-joint-score-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn write(&self, p: &str, v: &Value) {
        fs::write(self.0.join(p), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn bytes(&self, p: &str) -> Vec<u8> {
        fs::read(self.0.join(p)).unwrap()
    }
    fn get(&self, p: &str) -> Value {
        serde_json::from_slice(&self.bytes(p)).unwrap()
    }
    fn run(&self, args: &[&str]) -> bool {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn freeze(&self, q: &Value) -> bool {
        self.write("q", q);
        self.run(&[ISSUE, "--input", "q", "--out", "f"])
    }
    fn seal(&self) -> Value {
        let mut s = parse(SEAL);
        s["prediction_sha256"] = digest(&self.bytes("f"));
        s
    }
    fn docs(&self, s: &Value, h: &Value) -> Value {
        self.write("s", s);
        self.write("h", h);
        let mut r = parse(RECEIPT);
        r["held_sha256"] = digest(&self.bytes("h"));
        r
    }
    fn judge(&self, r: &Value, out: &str) -> bool {
        self.write("r", r);
        self.run(&[
            SCORE,
            "--prediction",
            "f",
            "--seal",
            "s",
            "--input",
            "h",
            "--receipt",
            "r",
            "--out",
            out,
        ])
    }
    fn score(&self, s: &Value, h: &Value, out: &str) -> Value {
        let r = self.docs(s, h);
        assert!(self.judge(&r, out));
        self.get(out)
    }
}
impl Drop for Batch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn counts(v: &Value, scored: bool) {
    assert_eq!(v["registered_summary_pairs"], 1);
    assert_eq!(v["registered_knots"], 2);
    assert_eq!(v["scored_summary_pairs"], usize::from(scored));
    assert_eq!(v["unscored_summary_pairs"], usize::from(!scored));
    assert_eq!(v["scored_knots"], if scored { 2 } else { 0 });
    assert_eq!(v["unscored_knots"], if scored { 0 } else { 2 });
}
fn set_w(p: &mut Value, i: usize, a: i64, b: i64) {
    p["weights"][i]["pair"] = json!([[a, 1], [b, 1]]);
}
fn box_at(h: &mut Value, i: usize, a: i64, b: i64) {
    h["rows"][i]["device"] = json!([[a, 1], [b, 1]]);
}
#[test]
fn axis_hit_is_not_a_joint_hit_and_endpoint_tangency_is_closed() {
    let t = Batch::new();
    assert!(t.freeze(&parse(PLAN)));
    assert_eq!(t.get("f")["forecast"]["dimension"], 1);
    let s = t.seal();
    let mut h = parse(HELD);
    let bad = t.score(&s, &h, "off-line");
    assert_eq!(bad["status"], "joint_incompatible");
    assert_eq!(bad["axis_compatible"], json!([true, true]));
    assert!(bad["joint"]["overlap_point_cf"].is_null());
    counts(&bad, true);
    box_at(&mut h, 0, 2, 3);
    box_at(&mut h, 1, 2, 3);
    let hit = t.score(&s, &h, "corner");
    assert_eq!(hit["status"], "joint_compatible");
    assert_eq!(
        hit["joint"]["overlap_point_cf"],
        json!([[false, ["10"]], [false, ["10"]]])
    );
    counts(&hit, true);
}
#[test]
fn overlapping_weights_preserve_uncertain_held_generator_in_both_coordinates() {
    // Prediction (g,2g), 1<=g<=2.  Held (d,d), 1<=d<=2.
    // Rectangles touch at y=2 but only at incompatible x.
    let t = Batch::new();
    let mut p = parse(PLAN);
    set_w(&mut p, 0, 1, 1);
    assert!(t.freeze(&p));
    let s = t.seal();
    let mut h = parse(HELD);
    box_at(&mut h, 0, 1, 2);
    box_at(&mut h, 1, 0, 0);
    let v = t.score(&s, &h, "disjoint-lines");
    assert_eq!(v["status"], "joint_incompatible");
    assert_eq!(v["axis_compatible"], json!([true, true]));
    assert_eq!(v["joint"]["held_vertices_cf"].as_array().unwrap().len(), 2);
    // d2=1 permits (1,2) on the shared endpoint.
    box_at(&mut h, 1, 1, 1);
    let v = t.score(&s, &h, "touch");
    assert_eq!(v["status"], "joint_compatible");
    assert_eq!(
        v["joint"]["overlap_point_cf"],
        json!([[false, ["1"]], [false, ["10"]]])
    );
}
#[test]
fn summary_compatibility_is_not_whole_curve_compatibility_and_zero_map_is_legal() {
    for zero in [false, true] {
        let t = Batch::new();
        let mut p = parse(PLAN);
        let w = i64::from(!zero);
        set_w(&mut p, 0, w, -w);
        set_w(&mut p, 1, w, -w);
        assert!(t.freeze(&p));
        let s = t.seal();
        let mut h = parse(HELD);
        box_at(&mut h, 0, -1, -1);
        box_at(&mut h, 1, 4, 4);
        let out = t.score(&s, &h, "compressed");
        assert_eq!(out["status"], "joint_compatible");
        assert_eq!(
            t.get("f")["forecast"]["dimension"],
            if zero { 0 } else { 1 }
        );
        if zero {
            assert_eq!(
                out["joint"]["overlap_point_cf"],
                json!([[false, ["0"]], [false, ["0"]]])
            );
        }
        // Both raw D's fall outside the raw support [1,2]; only their sum
        // and its negative are claimed by this issue.
    }
}
#[test]
fn provenance_order_denominators_and_sha_refusal() {
    let t = Batch::new();
    assert!(t.freeze(&parse(PLAN)));
    let s = t.seal();
    for (i, status) in [
        "hold_roster",
        "hold_identity",
        "hold_chronology",
        "hold_unqualified_attestation",
        "hold_missing_held_box",
    ]
    .iter()
    .enumerate()
    {
        let mut h = parse(HELD);
        match i {
            0 => {
                h["rows"].as_array_mut().unwrap().swap(0, 1);
            }
            1 => h["identity"]["route"] = json!("other"),
            2 => h["rows"][0]["acquired"] = json!([17, 20]),
            3 => h["recorder"] = json!("registry"),
            _ => h["rows"][1]["device"] = Value::Null,
        }
        let v = t.score(&s, &h, &format!("h{i}"));
        assert_eq!(v["status"], *status);
        counts(&v, false);
        assert!(v["axis_compatible"].is_null() && v["joint"].is_null());
    }
    assert!(t.run(&[
        SCORE,
        "--prediction",
        "f",
        "--seal",
        "s",
        "--out",
        "missing"
    ]));
    counts(&t.get("missing"), false);
    let mut h = parse(HELD);
    h["weights"] = json!([]);
    let r = t.docs(&s, &h);
    assert!(!t.judge(&r, "post-hoc"));
    assert!(!t.0.join("post-hoc").exists());
    let h = parse(HELD);
    let r = t.docs(&s, &h);
    let mut f = t.get("f");
    f["forecast"]["dimension"] = json!(2);
    t.write("f", &f);
    assert!(!t.judge(&r, "changed"));
    t.write("s", &t.seal());
    assert!(!t.judge(&r, "resealed"));
    assert!(!t.0.join("resealed").exists());
}
#[test]
fn valid_held_values_cannot_rescue_unqualified_or_late_registration() {
    for (i, status) in [
        "hold_weight_registration",
        "hold_unqualified_weights",
        "hold_summary_branch",
        "hold_summary_branch",
        "hold_summary_branch",
    ]
    .iter()
    .enumerate()
    {
        let t = Batch::new();
        let mut p = parse(PLAN);
        match i {
            0 => p["weights_registered"] = json!([-1, 0]),
            1 => p["registered_weights_qualified"] = json!(false),
            2 => p["curve_plan"]["knots"][1]["key"]["branch"] = json!("back"),
            3 => p["curve_plan"]["knots"][1]["key"]["voltage"] = json!([3, 3]),
            _ => p["curve_plan"]["knots"][1]["key"]["voltage"] = json!([1, 2]),
        }
        assert!(t.freeze(&p));
        let out = t.score(&t.seal(), &parse(HELD), "o");
        assert_eq!(out["status"], *status);
        counts(&out, false);
        assert!(t.get("f")["forecast"].is_null());
    }
    for i in 0..3 {
        let t = Batch::new();
        let mut p = parse(PLAN);
        match i {
            0 => p["weights"][0]["knot_id"] = json!("h1"),
            1 => p["weights"][0]["pair"][0] = json!([3, 0]),
            _ => p["curve_plan"]["knots"][1]["device"] = json!([[2, 1], [2, 1]]),
        }
        assert!(!t.freeze(&p));
        assert!(!t.0.join("f").exists());
    }
}
