use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};
const CMD: &str = "calibrate-iv-paired-mode-band";
const P: &[u8] = include_bytes!("../../../examples/iv-paired-mode-band/plan.json");
const C: &[u8] = include_bytes!("../../../examples/iv-paired-mode-band/calibration.json");
fn hash(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn tag(h: &mut Sha256, s: &str) {
    h.update((s.len() as u32).to_be_bytes());
    h.update(s.as_bytes());
}
// Independent encoding of the simulated lab's immutable forecast digest.
fn reseal(p: &Value, c: &mut Value, bytes: &[u8]) {
    let hp = hash(bytes);
    c["plan_sha256"] = json!(hp);
    for i in 0..c["prediction_seals"].as_array().unwrap().len() {
        let id = c["prediction_seals"][i]["owner"].as_str().unwrap();
        let mut h = Sha256::new();
        h.update(b"clotho.iv-paired-mode-owner-predictions.v1\0");
        tag(&mut h, &hp);
        tag(&mut h, id);
        for m in p["modes"].as_array().unwrap() {
            let r = c["rows"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["owner"] == id && r["mode"] == *m)
                .unwrap();
            tag(&mut h, m.as_str().unwrap());
            h.update(r["issued_tick"].as_i64().unwrap().to_be_bytes());
            let xs = r["predicted_a"].as_array().unwrap();
            h.update((xs.len() as u32).to_be_bytes());
            for x in xs {
                h.update(x.as_f64().unwrap().to_bits().to_be_bytes());
            }
        }
        c["prediction_seals"][i]["predictions_sha256"] = json!(format!("{:x}", h.finalize()));
    }
}
fn run(d: &Path, name: &str, plan: &[u8], c: &Value, ok: bool) -> Value {
    let p = d.join("p");
    let f = d.join("c");
    let out = d.join(name);
    fs::write(&p, plan).unwrap();
    fs::write(&f, serde_json::to_vec(c).unwrap()).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg(CMD)
        .arg("--plan")
        .arg(&p)
        .arg("--input")
        .arg(&f)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(
        r.status.success(),
        ok,
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
    fs::read(out)
        .ok()
        .map(|b| serde_json::from_slice(&b).unwrap())
        .unwrap_or(Value::Null)
}
#[test]
fn paired_operating_rank_missingness_acquisition_and_issue_integrity() {
    let d = std::env::temp_dir().join(format!("clotho-paired-mode-cal-{}", std::process::id()));
    fs::create_dir(&d).unwrap();
    let mut p: Value = serde_json::from_slice(P).unwrap();
    let c: Value = serde_json::from_slice(C).unwrap();
    let out = run(&d, "ok", P, &c, true);
    assert_eq!(out["status"], "calibrated");
    assert_eq!(out["joint"]["order_rank"], 9);
    assert_eq!(out["joint"]["radius_cf"], json!([false, ["1001"]]));
    assert_eq!(out["bonferroni"]["gentle"]["order_rank"], 10);
    assert!(out["bonferroni"]["gentle"]["radius_cf"].is_null());
    assert_eq!(out["separate"]["gentle"]["order_rank"], 9);
    let mut shuffled = c.clone();
    shuffled["rows"].as_array_mut().unwrap().reverse();
    shuffled["rows"][0]["repeats"]
        .as_array_mut()
        .unwrap()
        .reverse();
    let s = run(&d, "permuted", P, &shuffled, true);
    for k in ["owner_scores", "joint", "bonferroni", "separate"] {
        assert_eq!(out[k], s[k]);
    }
    // Registered owner is kept when final mode is missing, even though eight complete remain.
    let mut partial = c.clone();
    partial["rows"].as_array_mut().unwrap().pop();
    let h = run(&d, "absent", P, &partial, true);
    assert_eq!(h["registered_owners"], 9);
    assert_eq!(h["fully_observed_owners"], 8);
    assert!(h["joint"].is_null());
    assert_eq!(h["owner_scores"][8]["missing_modes"], json!(["fast"]));
    for i in 0..7 {
        let mut bad = c.clone();
        match i {
            0 => bad["rows"][1]["repeats"][0]["curve_a"] = Value::Null,
            1 => bad["rows"][1]["repeats"][1]["curve_a"] = json!([0, 0, 0]),
            2 => bad["rows"][1]["repeats"][1]["tick"] = json!(20),
            3 => bad["prediction_seals"][0]["recorded_tick"] = json!(10),
            4 => bad["rows"][1]["issued_tick"] = json!(15), // still before its own sweep, after the first mode
            5 => {
                bad["prediction_seals"].as_array_mut().unwrap().pop();
            }
            _ => bad["unchanged_paired_sequence_exchangeability_qualified"] = json!(false),
        }
        let report = run(&d, &format!("hold-{i}"), P, &bad, true);
        assert!(report["joint"].is_null());
        assert_eq!(report["registered_owners"], 9);
    }
    for i in 0..5 {
        let mut bad = c.clone();
        match i {
            0 => bad["rows"][0]["owner"] = json!("fit1"),
            1 => bad["rows"][0]["mode"] = json!("fast"),
            2 => bad["rows"][0]["predicted_a"][0] = json!(0.5),
            3 => bad["rows"][0]["repeats"][1]["id"] = json!("pass1"),
            _ => bad["plan_sha256"] = json!("0".repeat(64)),
        }
        assert!(run(&d, &format!("error-{i}"), P, &bad, false).is_null());
    }
    // Eight legitimately *registered* devices: complete but an unavailable rank, not a cohort HOLD.
    p["calibration_owners"].as_array_mut().unwrap().pop();
    let mut small = c.clone();
    small["rows"].as_array_mut().unwrap().truncate(16);
    small["prediction_seals"].as_array_mut().unwrap().pop();
    let pb = serde_json::to_vec(&p).unwrap();
    reseal(&p, &mut small, &pb);
    let e = run(&d, "eight", &pb, &small, true);
    assert_eq!(e["status"], "calibrated");
    assert_eq!(e["joint"]["order_rank"], 9);
    assert_eq!(e["joint"]["status"], "hold_missing_finite_rank");
    assert!(e["joint"]["radius_cf"].is_null());
    let bytes = fs::read(d.join("ok")).unwrap();
    assert_eq!(run(&d, "ok", P, &c, false), out);
    assert_eq!(fs::read(d.join("ok")).unwrap(), bytes);
    fs::remove_dir_all(&d).unwrap();
}
