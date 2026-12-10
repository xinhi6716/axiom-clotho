use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command};
const P: &[u8] = include_bytes!("../../../examples/shared-plane-interval-loss/synthetic-plan.json");
const H: &[u8] = include_bytes!("../../../examples/shared-plane-interval-loss/synthetic-held.json");
const S: &[u8] = include_bytes!("../../../examples/shared-plane-interval-loss/synthetic-seal.json");
const R: &[u8] =
    include_bytes!("../../../examples/shared-plane-interval-loss/synthetic-receipt.json");
struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let d = Self(std::env::temp_dir().join(format!(
            "clotho-shared-plane-{}-{}",
            std::process::id(),
            name
        )));
        fs::create_dir(&d.0).unwrap();
        d.write("p", P);
        d.write("s", S);
        d.write("h", H);
        d.write("r", R);
        d
    }
    fn write(&self, k: &str, b: &[u8]) {
        fs::write(self.0.join(k), b).unwrap()
    }
    fn read(&self, k: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(k)).unwrap()).unwrap()
    }
    fn patch(&self, k: &str, v: &Value) {
        self.write(k, &serde_json::to_vec(v).unwrap());
    }
    fn seal(&self, k: &str, other: &str, field: &str) {
        let mut v = self.read(other);
        v[field] = json!(format!(
            "{:x}",
            Sha256::digest(fs::read(self.0.join(k)).unwrap())
        ));
        self.patch(other, &v);
    }
    fn run(&self, out: &str) -> bool {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("score-iv-shared-plane-interval-loss")
            .arg("--plan")
            .arg(self.0.join("p"))
            .arg("--seal")
            .arg(self.0.join("s"))
            .arg("--held")
            .arg(self.0.join("h"))
            .arg("--receipt")
            .arg(self.0.join("r"))
            .arg("--out")
            .arg(self.0.join(out))
            .output()
            .unwrap()
            .status
            .success()
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn interior_witness_and_boundaries_no_clobber_and_bytes_bound() {
    let d = Dir::new("bound");
    assert!(d.run("o"));
    let v = d.read("o");
    assert_eq!(v["status"], "scored");
    assert_eq!(v["decision"], "both_signs");
    assert_eq!(v["vertex_count"], 9);
    let m = json!([true, ["10"]]);
    let p = json!([false, ["10"]]);
    let z = json!([false, ["0"]]);
    assert_eq!(v["corners_advantage_cf"], json!([m, m]));
    assert_eq!(v["boundary_advantage_cf"], json!([m, z]));
    assert_eq!(v["coupled_advantage_cf"], json!([m, p]));
    assert_eq!(v["witnesses"][1]["gain_cf"], p);
    assert_eq!(v["witnesses"][1]["offset_cf"], z);
    assert_eq!(v["witnesses"][1]["truths_cf"], json!([z, z]));
    assert!(!d.run("o"));
    assert_eq!(d.read("o"), v);
    for (which, base) in [("p", P), ("h", H)] {
        let mut changed = base.to_vec();
        changed.push(b' ');
        d.write(which, &changed);
        assert!(!d.run("bad"));
        assert!(!d.0.join("bad").exists());
        d.write(which, base);
    }
}
#[test]
fn fail_closed_roster_chronology_and_qualifiers() {
    let d = Dir::new("eligibility");
    for (i, (file, pointer, value, why)) in [
        ("s", "/issued", json!(20), "hold_issue_chronology"),
        ("p", "/law_registered", json!(10), "hold_issue_chronology"),
        (
            "p",
            "/shared_law_qualified",
            json!(false),
            "hold_unqualified_issue",
        ),
        ("s", "/independent", json!(false), "hold_unqualified_issue"),
        ("h", "/route", json!("other"), "hold_identity"),
        ("h", "/rows/1/device", json!("dev0"), "hold_roster"),
        (
            "h",
            "/rows/0/qualified",
            json!(false),
            "hold_unqualified_anchor",
        ),
        ("h", "/rows/0/anchor", Value::Null, "hold_missing_anchor"),
        ("h", "/rows/0/acquired", json!(19), "hold_held_chronology"),
        ("r", "/logged", json!(23), "hold_held_chronology"),
        (
            "r",
            "/attestor",
            json!("recorder"),
            "hold_unqualified_receipt",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        d.write("p", P);
        d.write("s", S);
        d.write("h", H);
        d.write("r", R);
        let mut v = d.read(file);
        *v.pointer_mut(pointer).unwrap() = value;
        d.patch(file, &v);
        if file == "h" {
            d.seal("h", "r", "held_sha256");
        }
        if file == "p" {
            d.seal("p", "s", "plan_sha256");
        }
        let out = format!("out{i}");
        assert!(d.run(&out));
        let r = d.read(&out);
        assert_eq!(r["status"], why);
        assert_eq!(r["registered_rows"], 2);
        assert_eq!(r["scored_rows"], 0);
        assert!(r["coupled_advantage_cf"].is_null());
    }
}
#[test]
fn shuffled_held_roster_and_rejected_mixed_or_leaking_laws() {
    let d = Dir::new("dims");
    let mut h = d.read("h");
    h["rows"].as_array_mut().unwrap().reverse();
    d.patch("h", &h);
    d.seal("h", "r", "held_sha256");
    assert!(d.run("ok"));
    assert_eq!(d.read("ok")["row_ids"], json!(["row0", "row1"]));
    let cases = [
        ("/rows/0", "loading", json!([1, 1])),
        ("/rows/0", "loading", Value::Null),
        ("/rows/0", "gain_loading", Value::Null),
        ("/rows/0", "extra_truth", json!([1, 1])),
        ("", "gain", json!([[0, 1], [1, 1]])),
        ("", "gain", Value::Null),
        ("/rows/0", "baseline", json!([[1, 1], [0, 1]])),
    ];
    for (i, (path, field, value)) in cases.into_iter().enumerate() {
        let mut p: Value = serde_json::from_slice(P).unwrap();
        p.pointer_mut(path).unwrap()[field] = value;
        d.patch("p", &p);
        d.seal("p", "s", "plan_sha256");
        let name = format!("bad{i}");
        assert!(!d.run(&name));
        assert!(!d.0.join(name).exists());
    }
}

#[test]
fn malformed_frozen_prior_is_rejected_without_requesting_any_held_artifact() {
    let d = Dir::new("preflight");
    let run = |name: &str| {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("score-iv-shared-plane-interval-loss")
            .arg("--plan")
            .arg(d.0.join("p"))
            .arg("--seal")
            .arg(d.0.join("s"))
            .arg("--out")
            .arg(d.0.join(name))
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(run("hold"));
    let h = d.read("hold");
    assert_eq!(h["status"], "hold_missing_held_artifact");
    assert_eq!(h["scored_rows"], 0);
    assert!(h["held_sha256"].is_null());
    let mut p = d.read("p");
    p["rows"][0]["gain_loading"] = json!([1, 0]);
    d.patch("p", &p);
    d.seal("p", "s", "plan_sha256");
    assert!(!run("bad"));
    assert!(!d.0.join("bad").exists());
}
