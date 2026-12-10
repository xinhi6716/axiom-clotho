use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const ISSUE: &str = "freeze-iv-affine-curve";
const SCORE: &str = "score-iv-affine-curve";
const PLAN: &str = include_str!("../../../examples/affine-curve-score/plan.json");
const HELD: &str = include_str!("../../../examples/affine-curve-score/held.json");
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
            "clotho-affine-joint-score-{}-{}",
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
    assert_eq!(v["registered_curves"], 1);
    assert_eq!(v["registered_knots"], 2);
    assert_eq!(v["scored_curves"], usize::from(scored));
    assert_eq!(v["unscored_curves"], usize::from(!scored));
    assert_eq!(v["scored_knots"], if scored { 2 } else { 0 });
    assert_eq!(v["unscored_knots"], if scored { 0 } else { 2 });
}
#[test]
fn full_curve_rejects_frankenstein_without_penalizing_any_per_knot_marginal() {
    let t = Batch::new();
    assert!(t.freeze(&parse(PLAN)));
    let s = t.seal();
    let mut h = parse(HELD);
    let v = t.score(&s, &h, "bad");
    assert_eq!(v["status"], "joint_incompatible");
    assert_eq!(v["marginal_compatible"], json!([true, true]));
    assert!(v["joint"].is_null());
    counts(&v, true);
    h["rows"][0]["device"] = json!([[2, 1], [2, 1]]);
    h["rows"][1]["key"]["voltage"] = json!([6, 6]);
    let v = t.score(&s, &h, "good");
    assert_eq!(v["status"], "joint_compatible");
    assert_eq!(v["joint"]["gain_cf"], json!([false, ["10"]]));
    assert_eq!(v["joint"]["offset_cf"], json!([false, ["0"]]));
    counts(&v, true);
    h["rows"][1]["device"] = json!([[-2, 1], [-1, 1]]);
    let v = t.score(&s, &h, "one-miss");
    assert_eq!(v["marginal_compatible"], json!([true, false]));
    assert_eq!(v["status"], "joint_incompatible");
}
#[test]
fn coupled_signed_offset_prior_excludes_false_curve_despite_rational_shared_boundary() {
    let t = Batch::new();
    let mut p = parse(PLAN);
    p["offset"] = json!([[-2, 1], [-1, 1]]);
    for row in p["past"].as_array_mut().unwrap() {
        row["reference"] = json!([[1, 1], [1, 1]]);
    }
    p["knots"][0]["reference"] = json!([[2, 1], [2, 1]]);
    p["knots"][1]["reference"] = json!([[-1, 1], [-1, 1]]);
    assert!(t.freeze(&p));
    let s = t.seal();
    let mut h = parse(HELD);
    h["rows"][1]["device"] = json!([[-4, 1], [-4, 1]]);
    let v = t.score(&s, &h, "reject");
    assert_eq!(v["status"], "joint_incompatible");
    assert_eq!(v["marginal_compatible"], json!([true, true]));
    h["rows"][0]["device"] = json!([[3, 2], [3, 2]]);
    h["rows"][1]["device"] = json!([[-3, 1], [-3, 1]]);
    let v = t.score(&s, &h, "rational");
    assert_eq!(v["status"], "joint_compatible");
    assert_eq!(v["joint"]["gain_cf"], json!([false, ["1", "10"]]));
    assert_eq!(v["joint"]["offset_cf"], json!([true, ["1", "10"]]));
}
#[test]
fn missing_roster_unmatched_identity_and_unqualified_held_preserve_denominators() {
    let t = Batch::new();
    assert!(t.freeze(&parse(PLAN)));
    let s = t.seal();
    for (i, status) in [
        "hold_roster",
        "hold_roster",
        "hold_roster",
        "hold_roster",
        "hold_identity",
        "hold_identity",
        "hold_unqualified_observation",
        "hold_unqualified_attestation",
        "hold_missing_held_box",
        "hold_roster",
    ]
    .iter()
    .enumerate()
    {
        let mut h = parse(HELD);
        match i {
            0 => {
                h["rows"].as_array_mut().unwrap().pop();
            }
            1 => {
                h["rows"].as_array_mut().unwrap().swap(0, 1);
            }
            2 => h["rows"][1]["key"]["branch"] = json!("out"),
            3 => h["rows"][1]["key"]["grid_tick"] = json!(6),
            4 => h["identity"]["route"] = json!("different-route"),
            5 => h["identity"]["grid_clock"] = json!("different-grid"),
            6 => h["rows"][1]["qualified"] = json!(false),
            7 => h["recorder"] = json!("registry"),
            8 => h["rows"][1]["device"] = Value::Null,
            _ => h["rows"][1]["key"] = h["rows"][0]["key"].clone(),
        }
        if i != 8 {
            h["rows"][0]["device"] = json!("ineligible measurement, never decoded");
        }
        let v = t.score(&s, &h, &format!("o{i}"));
        assert_eq!(v["status"], *status);
        counts(&v, false);
        assert!(v["marginal_compatible"].is_null() && v["joint"].is_null());
    }
    for (i, args) in [vec![], vec!["--input", "h"], vec!["--receipt", "r"]]
        .iter()
        .enumerate()
    {
        let name = format!("none{i}");
        let mut a = vec![SCORE, "--prediction", "f", "--seal", "s", "--out", &name];
        a.extend(args);
        assert!(t.run(&a));
        let v = t.get(&name);
        assert_eq!(v["status"], "hold_missing_held_artifact");
        counts(&v, false);
    }
}
#[test]
fn strict_chronology_and_prior_failures_are_not_a_model_miss() {
    for i in 0..8 {
        let t = Batch::new();
        let mut p = parse(PLAN);
        let mut h = parse(HELD);
        match i {
            0 => p["past"][2]["available"] = json!([14, 16]),
            1 => p["knots"][1]["available"] = json!([16, 17]),
            2 => h["rows"][0]["acquired"] = json!([17, 21]),
            3 => h["rows"][1]["available"] = json!([25, 27]),
            4 => h["rows"][1]["acquired"] = json!([21, 24]),
            5 => h["rows"][1]["available"] = json!([27, 28]),
            6 => p["past"][1]["device"] = json!([[1, 1], [1, 1]]),
            _ => p["past"][1]["qualified"] = json!(false),
        }
        assert!(t.freeze(&p));
        let v = t.score(&t.seal(), &h, "o");
        assert_eq!(
            v["status"],
            match i {
                6 => "hold_prior_incompatible",
                7 => "hold_unqualified_plan",
                _ => "hold_chronology",
            }
        );
        counts(&v, false);
    }
}
#[test]
fn exact_bytes_independent_seal_and_held_digest_or_error_before_writing() {
    let t = Batch::new();
    let p = parse(PLAN);
    assert!(t.freeze(&p));
    let s = t.seal();
    let h = parse(HELD);
    let mut r = t.docs(&s, &h);
    let mut formatted = t.bytes("f");
    formatted.push(b'\n');
    fs::write(t.0.join("f"), &formatted).unwrap();
    assert!(!t.judge(&r, "forged"));
    t.write("s", &t.seal());
    assert!(!t.judge(&r, "rewritten"));
    assert!(!t.0.join("rewritten").exists());
    formatted.pop();
    fs::write(t.0.join("f"), &formatted).unwrap();
    t.write("s", &s);
    r["held_sha256"] = json!("unlinked");
    assert!(!t.judge(&r, "bad-receipt"));
    assert!(!t.0.join("bad-receipt").exists());
    r = t.docs(&s, &h);
    let mut extra = t.bytes("h");
    extra.push(b' ');
    fs::write(t.0.join("h"), extra).unwrap();
    assert!(!t.judge(&r, "edited-held"));
    assert!(!t.0.join("edited-held").exists());
    let bad = Batch::new();
    let mut q = p.clone();
    q["knots"][0]["device"] = json!([[9, 1], [9, 1]]);
    assert!(!bad.freeze(&q));
    assert!(!bad.0.join("f").exists());
    let mut h2 = h;
    h2["rows"][1]["device"] = json!([[1, 0], [3, 1]]);
    let r = t.docs(&s, &h2);
    assert!(!t.judge(&r, "bad-box"));
    assert!(!t.0.join("bad-box").exists());
}
