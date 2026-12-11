use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, process::Command};
const P: &[u8] = include_bytes!("../../../examples/shared-plane-square-loss/synthetic-plan.json");
const H: &[u8] = include_bytes!("../../../examples/shared-plane-square-loss/synthetic-held.json");
const S: &[u8] = include_bytes!("../../../examples/shared-plane-square-loss/synthetic-seal.json");
const R: &[u8] =
    include_bytes!("../../../examples/shared-plane-square-loss/synthetic-receipt.json");
struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let d = Self(std::env::temp_dir().join(format!(
            "clotho-shared-square-{}-{}",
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
            .arg("score-iv-shared-plane-square-loss")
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
fn exact_shared_advantage_and_held_seal() {
    let d = Dir::new("bound");
    assert!(d.run("o"));
    let v = d.read("o");
    assert_eq!(v["status"], "scored");
    assert_eq!(v["decision"], "candidate_strict");
    assert_eq!(v["loss_unit"], "uA^2");
    assert_eq!(
        v["coupled_advantage_cf"],
        json!([[false, ["11"]], [false, ["11"]]])
    );
    assert_eq!(
        v["independent_advantage_cf"],
        json!([[true, ["101"]], [false, ["1011"]]])
    );
    assert!(!d.run("o"));
    assert_eq!(d.read("o"), v);
    let mut h = d.read("h");
    h["rows"][0]["acquired"] = json!(19);
    d.patch("h", &h);
    assert!(!d.run("bad"));
    assert!(!d.0.join("bad").exists());
    d.seal("h", "r", "held_sha256");
    assert!(d.run("late"));
    assert_eq!(d.read("late")["status"], "hold_held_chronology");
}

#[test]
fn invalid_plan_rejected_before_requiring_held_file() {
    let d = Dir::new("registration");
    let mut p = d.read("p");
    p["rows"][0]["candidate"][1] = json!([2, 1]);
    d.patch("p", &p);
    d.seal("p", "s", "plan_sha256");
    fs::remove_file(d.0.join("h")).unwrap();
    let check = Command::new(env!("CARGO_BIN_EXE_clotho"))
        .arg("score-iv-shared-plane-square-loss")
        .arg("--plan")
        .arg(d.0.join("p"))
        .arg("--seal")
        .arg(d.0.join("s"))
        .arg("--held")
        .arg(d.0.join("h"))
        .arg("--out")
        .arg(d.0.join("o"))
        .output()
        .unwrap();
    assert!(!check.status.success());
    assert!(String::from_utf8_lossy(&check.stderr).contains("singleton"));
    assert!(!d.0.join("o").exists());
}
