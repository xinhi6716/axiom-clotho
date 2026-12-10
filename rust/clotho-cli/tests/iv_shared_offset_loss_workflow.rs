use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command};
const P: &[u8] =
    include_bytes!("../../../examples/shared-offset-interval-loss/synthetic-plan.json");
const H: &[u8] =
    include_bytes!("../../../examples/shared-offset-interval-loss/synthetic-held.json");
const S: &[u8] =
    include_bytes!("../../../examples/shared-offset-interval-loss/synthetic-seal.json");
const R: &[u8] =
    include_bytes!("../../../examples/shared-offset-interval-loss/synthetic-receipt.json");
struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let d = Self(std::env::temp_dir().join(format!(
            "clotho-shared-offset-{}-{}",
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
            .arg("score-iv-shared-offset-interval-loss")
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
fn exact_tie_despite_marginals_no_clobber_and_bytes_bound() {
    let d = Dir::new("bound");
    assert!(d.run("o"));
    let v = d.read("o");
    assert_eq!(v["status"], "scored");
    assert_eq!(v["decision"], "tie_only");
    assert_eq!(
        v["coupled_advantage_cf"],
        json!([[false, ["0"]], [false, ["0"]]])
    );
    assert_eq!(
        v["independent_advantage_cf"],
        json!([[true, ["1100"]], [false, ["1100"]]])
    );
    assert_eq!(
        v["witnesses"][0]["truths_cf"],
        json!([[true, ["10"]], [true, ["10"]]])
    );
    assert!(!d.run("o"));
    assert_eq!(d.read("o"), v);
    let mut p = P.to_vec();
    p.push(b' ');
    d.write("p", &p);
    assert!(!d.run("bad"));
    assert!(!d.0.join("bad").exists());
    d.write("p", P);
    let mut h = H.to_vec();
    h.push(b' ');
    d.write("h", &h);
    assert!(!d.run("changed"));
    assert!(!d.0.join("changed").exists());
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
fn inverted_signed_loading_and_ordered_matching() {
    let d = Dir::new("sign");
    let mut p = d.read("p");
    p["rows"][1]["loading"] = json!([-1, 1]);
    d.patch("p", &p);
    d.seal("p", "s", "plan_sha256");
    let mut h = d.read("h");
    h["rows"].as_array_mut().unwrap().reverse();
    d.patch("h", &h);
    d.seal("h", "r", "held_sha256");
    assert!(d.run("scored"));
    let v = d.read("scored");
    assert_eq!(v["decision"], "both_signs");
    assert_eq!(v["coupled_advantage_cf"], v["independent_advantage_cf"]);
    p["rows"][1]["extra_truth"] = json!([0, 1]);
    d.patch("p", &p);
    d.seal("p", "s", "plan_sha256");
    assert!(!d.run("refused"));
    assert!(!d.0.join("refused").exists());
}
