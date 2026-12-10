//! True CLI, separate byte-bound registration and held evidence. No model fitting.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-iv-lot-transfer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, r: &Value, h: &Value, tag: &str, correct_digest: bool) -> Option<Value> {
        let mr = self.0.join(format!("{tag}.reg"));
        let ev = self.0.join(format!("{tag}.held"));
        let out = self.0.join(format!("{tag}.out"));
        let reg = serde_json::to_vec(r).unwrap();
        fs::write(&mr, &reg).unwrap();
        let mut h = h.clone();
        if correct_digest {
            h["registration_sha256"] = json!(format!("{:x}", Sha256::digest(&reg)));
        }
        fs::write(&ev, serde_json::to_vec(&h).unwrap()).unwrap();
        let s = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("score-iv-held-lot-transfer")
            .arg("--manifest")
            .arg(mr)
            .arg("--input")
            .arg(ev)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        if !s.status.success() {
            assert!(!out.exists());
            return None;
        }
        Some(serde_json::from_slice(&fs::read(out).unwrap()).unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn base(ns: &[usize]) -> (Value, Value) {
    let mut lots = vec![];
    let mut rows = vec![];
    for (i, &n) in ns.iter().enumerate() {
        let lot = format!("L{i}");
        let mut ids = vec![];
        for j in 0..n {
            let id = format!("L{i}/D{j}");
            ids.push(id.clone());
            rows.push(json!({"lot_id":lot,"owner_id":id,"common_complete_curve_qualified":true,
            "candidate":{"raw_mae_a":[18,1],"asinh_mae":[1,2]},"baseline":{"raw_mae_a":[20,1],"asinh_mae":[1,2]}}));
        }
        lots.push(json!({"lot_id":lot,"owner_ids":ids}));
    }
    (
        json!({"schema":"clotho.iv-held-lot-registration.v1","candidate_id":"two","baseline_id":"half","information_set_id":"IV1","knot_mask_id":"IV2.mask",
        "asinh_scale_a":[1,1000],"loss_denominators":[10000000,10000000],"comparison_and_roster_frozen_before_labels":true,
        "disjoint_held_owners_and_lots":true,"independent_fair_lot_signs_under_null":true,"lots":lots}),
        json!({"schema":"clotho.iv-held-lot-losses.v1","registration_sha256":"wrong","rows":rows}),
    )
}
#[test]
fn strict_margin_signs_and_transformed_guard_are_separate() {
    let d = Temp::new();
    let (r, mut h) = base(&[1; 6]);
    let s = d.run(&r, &h, "pass", true).unwrap();
    assert_eq!(s["gate_pass"], true);
    assert_eq!(s["sign_p"], json!({"numerator":"1","denominator":"64"}));
    for row in h["rows"].as_array_mut().unwrap() {
        row["candidate"]["raw_mae_a"] = json!([19, 1]);
    }
    let at = d.run(&r, &h, "equal", true).unwrap();
    assert_eq!(at["gate_pass"], false);
    assert_eq!(at["raw_strict_five_percent"], false);
    assert_eq!(at["raw_sign_wins"], 6);
    h["rows"][5]["candidate"]["raw_mae_a"] = json!([189999999, 10000000]);
    let just = d.run(&r, &h, "just", true).unwrap();
    assert_eq!(just["gate_pass"], true);
    h["rows"][0]["candidate"]["asinh_mae"] = json!([5000001, 10000000]);
    let trade = d.run(&r, &h, "trade", true).unwrap();
    assert_eq!(trade["raw_strict_five_percent"], true);
    assert_eq!(trade["asinh_nondegradation"], false);
    assert_eq!(trade["gate_pass"], false);
}
#[test]
fn equal_lots_are_not_pooled_owners() {
    let d = Temp::new();
    let (r, mut h) = base(&[8, 1]);
    for (i, row) in h["rows"].as_array_mut().unwrap().iter_mut().enumerate() {
        row["candidate"]["raw_mae_a"] = json!([if i < 8 { 0 } else { 3 }, 1]);
        row["baseline"]["raw_mae_a"] = json!([1, 1]);
    }
    let s = d.run(&r, &h, "reversal", true).unwrap();
    assert_eq!(s["equal_lot_means_cf"][0], json!([false, ["1", "10"]])); // 1+1/2, not 3/9
    assert_eq!(
        (s["raw_sign_wins"].as_u64(), s["raw_sign_losses"].as_u64()),
        (Some(1), Some(1))
    );
    assert_eq!(s["gate_pass"], false);
    assert_eq!(s["sign_p"], json!({"numerator":"3","denominator":"4"}));
}
#[test]
fn immutable_roster_qualification_and_ties_control_inference() {
    let d = Temp::new();
    let (mut r, mut h) = base(&[1; 6]);
    let original = h.clone();
    h["rows"].as_array_mut().unwrap().pop();
    h["rows"][1]["common_complete_curve_qualified"] = json!(false);
    h["rows"][1]["candidate"] = Value::Null;
    h["rows"][1]["baseline"] = Value::Null;
    let s = d.run(&r, &h, "incomplete", true).unwrap();
    assert_eq!(s["offered_lots"], 6);
    assert_eq!(s["complete_lots"], 4);
    assert_eq!(s["raw_sign_wins"], 4);
    assert_eq!(s["rows"][1]["raw_comparison"], "incomplete");
    for k in [
        "equal_lot_means_cf",
        "sign_p",
        "gate_pass",
        "descriptive_pass",
        "raw_strict_five_percent",
    ] {
        assert!(s[k].is_null());
    }
    r["independent_fair_lot_signs_under_null"] = json!(false);
    let s = d.run(&r, &original, "not-independent", true).unwrap();
    assert_eq!(s["descriptive_pass"], true);
    assert!(s["gate_pass"].is_null());
    assert!(s["sign_p"].is_null());
    r["independent_fair_lot_signs_under_null"] = json!(true);
    let mut ties = original.clone();
    for row in ties["rows"].as_array_mut().unwrap() {
        row["candidate"] = row["baseline"].clone();
    }
    let s = d.run(&r, &ties, "all-tie", true).unwrap();
    assert_eq!(s["raw_sign_ties"], 6);
    assert!(s["sign_p"].is_null());
    ties["rows"][0]["candidate"]["raw_mae_a"] = json!([0, 1]);
    let s = d.run(&r, &ties, "some-tie", true).unwrap();
    assert_eq!(s["raw_sign_ties"], 5);
    assert_eq!(s["raw_sign_wins"], 1);
    assert_eq!(s["sign_p"], json!({"numerator":"1","denominator":"2"}));
}
#[test]
fn wrong_packet_off_lattice_duplicate_split_and_missing_arm_are_errors() {
    let d = Temp::new();
    let (r, h) = base(&[2, 1]);
    assert!(d.run(&r, &h, "digest", false).is_none());
    let mut x = r.clone();
    x["lots"][1]["owner_ids"][0] = x["lots"][0]["owner_ids"][0].clone();
    assert!(d.run(&x, &h, "owner-crossing", true).is_none());
    let mut x = r.clone();
    x["disjoint_held_owners_and_lots"] = json!(false);
    assert!(d.run(&x, &h, "not-held", true).is_none());
    let mut x = r.clone();
    x["comparison_and_roster_frozen_before_labels"] = json!(false);
    assert!(d.run(&x, &h, "after", true).is_none());
    let mut x = r.clone();
    x["candidate_id"] = x["baseline_id"].clone();
    assert!(d.run(&x, &h, "same-arm", true).is_none());
    for (field, v) in [
        ("raw_mae_a", json!([1, 3])),
        ("asinh_mae", json!([-1, 1])),
        ("raw_mae_a", json!([7, 0])),
    ] {
        let mut x = h.clone();
        x["rows"][0]["candidate"][field] = v.clone();
        assert!(d
            .run(&r, &x, &format!("invalid{field}{}", v[0]), true)
            .is_none());
    }
    let mut x = h.clone();
    x["rows"][0]["common_complete_curve_qualified"] = json!(false);
    assert!(d.run(&r, &x, "imputed", true).is_none());
    let mut x = h.clone();
    x["rows"][0]["candidate"] = Value::Null;
    assert!(d.run(&r, &x, "half-pair", true).is_none());
    let mut x = h.clone();
    x["rows"][1] = x["rows"][0].clone();
    assert!(d.run(&r, &x, "duplicate", true).is_none());
    let mut x = h.clone();
    x["rows"][1]["lot_id"] = json!("alien");
    assert!(d.run(&r, &x, "wrong-lot", true).is_none());
    let mut x = h.clone();
    x["rows"][0]["owner_id"] = json!("alien");
    assert!(d.run(&r, &x, "unknown", true).is_none());
    let mut x = h.clone();
    x["choose_after_seeing_test"] = json!(true);
    assert!(d.run(&r, &x, "injection", true).is_none());
}

#[test]
fn local_joint_margin_probability_has_a_separate_null_and_all_offered_lots() {
    let d = Temp::new();
    let (mut r, mut h) = base(&[1; 6]);
    // One large improvement carries the aggregate. All six have a raw sign
    // win, but five are exactly 5% smaller, not *strictly* material.
    for pair in h["rows"].as_array_mut().unwrap() {
        pair["candidate"]["raw_mae_a"] = json!([19, 1]);
    }
    h["rows"][0]["candidate"]["raw_mae_a"] = json!([0, 1]);
    let default = d.run(&r, &h, "joint-undeclared", true).unwrap();
    assert_eq!(default["gate_pass"], true);
    assert_eq!(default["raw_sign_wins"], 6);
    assert_eq!(default["joint_material_lot_wins"], 1);
    assert_eq!(default["joint_material_lot_wins_denominator"], 6);
    assert!(default["joint_margin_p"].is_null());
    assert!(default["joint_margin_pass"].is_null());
    r["independent_material_success_at_most_half_under_null"] = json!(true);
    let both = d.run(&r, &h, "both", true).unwrap();
    assert_eq!(both["gate_pass"], true);
    assert_eq!(
        both["joint_margin_p"],
        json!({"numerator":"63","denominator":"64"})
    );
    assert_eq!(both["joint_margin_pass"], false);
    r["independent_fair_lot_signs_under_null"] = json!(false);
    for pair in h["rows"].as_array_mut().unwrap() {
        pair["candidate"]["raw_mae_a"] = json!([18, 1]);
    }
    let local = d.run(&r, &h, "joint-only", true).unwrap();
    assert!(local["sign_p"].is_null());
    assert!(local["gate_pass"].is_null());
    assert_eq!(local["joint_margin_pass"], true);
    assert_eq!(
        local["joint_margin_p"],
        json!({"numerator":"1","denominator":"64"})
    );
    h["rows"][0]["candidate"]["asinh_mae"] = json!([3, 4]); // raw win, but harms transformed scale.
    h["rows"][1]["baseline"]["raw_mae_a"] = json!([0, 1]);
    h["rows"][1]["candidate"]["raw_mae_a"] = json!([0, 1]); // zero baseline and a tie.
    let guarded = d.run(&r, &h, "joint-guarded", true).unwrap();
    assert_eq!(guarded["joint_material_lot_wins"], 4);
    assert_eq!(guarded["raw_sign_ties"], 1);
    assert_eq!(
        guarded["joint_margin_p"],
        json!({"numerator":"11","denominator":"32"})
    );
    assert_eq!(guarded["rows"][0]["material_margin_win"], false);
    h["rows"].as_array_mut().unwrap().pop();
    let missing = d.run(&r, &h, "joint-missing", true).unwrap();
    assert_eq!(missing["joint_material_lot_wins"], 3);
    assert_eq!(missing["joint_material_lot_wins_denominator"], 6);
    assert!(missing["rows"][5]["material_margin_win"].is_null());
    assert!(missing["joint_margin_p"].is_null());
}
