//! End-to-end tests use the same public five-read fixtures as the fixed-arm command.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
struct Tmp(PathBuf);
static NEXT: AtomicUsize = AtomicUsize::new(0);
impl Tmp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-oof-ref-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn put(&self, k: &str, v: &Value) {
        fs::write(self.0.join(k), serde_json::to_vec(v).unwrap()).unwrap();
    }
    fn get(&self, k: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(k)).unwrap()).unwrap()
    }
    fn go(&self, fit: bool, out: &str) -> bool {
        let mut c = Command::new(env!("CARGO_BIN_EXE_clotho"));
        c.current_dir(&self.0);
        if fit {
            c.args(["fit-iv-paired-reference-oof-blend", "--input", "train"]);
        } else {
            c.args([
                "predict-iv-paired-reference-oof-blend",
                "--input",
                "query",
                "--artifact",
                "model",
            ]);
        }
        c.args(["--out", out]).output().unwrap().status.success()
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn packet() -> (Value, Value) {
    let mut f: Value = serde_json::from_str(include_str!(
        "../../../examples/paired-reference-ridge/synthetic-train.json"
    ))
    .unwrap();
    let mut q: Value = serde_json::from_str(include_str!(
        "../../../examples/paired-reference-ridge/synthetic-query.json"
    ))
    .unwrap();
    f["schema"] = json!("clotho.iv-paired-reference-oof-blend-fit.v1");
    q["schema"] = json!("clotho.iv-paired-reference-oof-blend-query.v1");
    (f, q)
}
fn decoded(cf: &Value) -> f64 {
    let t = cf[1].as_array().unwrap();
    let mut x = 0.0;
    for v in t.iter().rev() {
        let a = v
            .as_str()
            .unwrap()
            .bytes()
            .fold(0., |n, b| n * 2. + f64::from(b - b'0'));
        x = if x == 0.0 { a } else { a + 1. / x };
    }
    if cf[0] == true {
        -x
    } else {
        x
    }
}

#[test]
fn structural_prior_hit_wrong_and_interior_test_on_same_five_held_inputs() {
    let (orig, query) = packet();
    for k in [1.0, 0.0, 0.25] {
        let d = Tmp::new();
        let mut f = orig.clone();
        // Original synthetic labels equal calibrated affine forecast minus 6.5.
        for r in f["rows"].as_array_mut().unwrap() {
            let a = r["h2_later"]["current_a"].as_f64().unwrap() + 6.5;
            r["h2_later"]["current_a"] = json!(-6.5 + k * a);
        }
        d.put("train", &f);
        d.put("query", &query);
        assert!(d.go(true, "model"));
        let m = d.get("model");
        assert!(
            !m.to_string().contains("synth-train")
                && !m.to_string().contains("h2_later")
                && m.get("rows").is_none()
        );
        assert_eq!(m["training_owner_count"], 4);
        let w = decoded(&m["direct_weight_cf"]);
        assert!((w - (1. - k)).abs() < 1e-13);
        let s = &m["oof"];
        let worst = decoded(&s["worst_owner_mae_cf"]);
        let endpoints = s["direct_hybrid_worst_owner_mae_cf"].as_array().unwrap();
        assert!(worst <= decoded(&endpoints[0]) && worst <= decoded(&endpoints[1]));
        f["rows"].as_array_mut().unwrap().reverse();
        d.put("train", &f);
        assert!(d.go(true, "reordered"));
        assert_eq!(
            fs::read(d.0.join("model")).unwrap(),
            fs::read(d.0.join("reordered")).unwrap()
        );
        fs::remove_file(d.0.join("train")).unwrap();
        assert!(d.go(false, "result"));
        assert!(!d.go(false, "result"));
        let out = d.get("result");
        let p = &out["rows"][0]["prediction_a"];
        assert_eq!(p["affine_reference"], -17.);
        let b = &p["oof_blend_binary64_outward"];
        let exact = decoded(&p["oof_blend_cf"]);
        let truth = -6.5 - 17. * k;
        let delta = (b[0].as_f64().unwrap() - truth)
            .abs()
            .max((b[1].as_f64().unwrap() - truth).abs());
        assert!(delta < 1e-12 && (exact - truth).abs() < 1e-12);
        if k == 0.25 {
            assert!((p["direct_ridge"].as_f64().unwrap() - truth).abs() > 1.);
            assert!((p["reference_plus_ridge"].as_f64().unwrap() - truth).abs() > 1.);
        }
    }
}
#[test]
fn disallows_overlaps_aliases_identified_by_the_same_id_invalid_artifacts_and_oversize() {
    let (f, q) = packet();
    let d = Tmp::new();
    let id = f["rows"][0]["visible"]["owner"].clone();
    let mut overlap = f.clone();
    overlap["held_owners"][0] = id.clone();
    let mut repeated = f.clone();
    repeated["rows"][1]["visible"]["owner"] = id;
    let mut few = f.clone();
    few["rows"].as_array_mut().unwrap().truncate(2);
    let mut many = f.clone();
    for i in 0..9 {
        let mut r = f["rows"][0].clone();
        r["visible"]["owner"] = json!(format!("new{i}"));
        many["rows"].as_array_mut().unwrap().push(r);
    }
    for bad in [overlap, repeated, few, many] {
        d.put("train", &bad);
        assert!(!d.go(true, "bad") && !d.0.join("bad").exists());
    }
    d.put("train", &f);
    assert!(d.go(true, "model"));
    let model = d.get("model");
    let mut hold = q.clone();
    hold["rows"][0]["h2_prefix"][0]["received"] = json!(100);
    d.put("query", &hold);
    assert!(d.go(false, "hold"));
    assert_eq!(d.get("hold")["rows"][0]["status"], "hold");
    assert!(d.get("hold")["rows"][0]["prediction_a"].is_null());
    for (ptr, value) in [
        ("/direct_weight_cf", json!([false, ["01"]])),
        ("/oof/worst_owner_mae_cf", json!([true, ["1"]])),
        ("/training_owner_count", json!(2)),
    ] {
        let mut bad = model.clone();
        *bad.pointer_mut(ptr).unwrap() = value;
        d.put("model", &bad);
        assert!(!d.go(false, "bad") && !d.0.join("bad").exists()); // all HOLD does not skip validation
    }
    d.put("model", &model);
    let mut leak = q.clone();
    leak["rows"][0]["h2_later"] = json!({"current_a":-23.5});
    let mut unknown = q.clone();
    unknown["rows"][0]["owner"] = json!("unregistered");
    let mut foreign = q.clone();
    foreign["spec"]["plane_id"] = json!("elsewhere");
    for bad in [leak, unknown, foreign] {
        d.put("query", &bad);
        assert!(!d.go(false, "bad") && !d.0.join("bad").exists());
    }
    let mut raw = serde_json::to_vec(&q).unwrap();
    raw.resize(1024 * 1024 + 1, b' ');
    fs::write(d.0.join("query"), raw).unwrap();
    assert!(!d.go(false, "bad") && !d.0.join("bad").exists());
}
