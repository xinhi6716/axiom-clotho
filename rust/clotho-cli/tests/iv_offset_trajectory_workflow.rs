use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "clotho-trajectory-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn put(&self, name: &str, x: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(x).unwrap()).unwrap();
    }
    fn get(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }
    fn sha(&self) -> String {
        format!("{:x}", Sha256::digest(fs::read(self.0.join("issued")).unwrap()))
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0).args(args).output().unwrap()
    }
    fn issue(&self) -> Output {
        self.run(&["predict-iv-offset-trajectory", "--input", "query", "--out", "issued"])
    }
    fn score(&self, out: &str) -> Output {
        self.run(&["score-iv-offset-trajectory", "--prediction", "issued", "--input", "held", "--out", out])
    }
}
impl Drop for Temp {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn source() -> Value {
    let traces: Vec<_> = [2., 3.].into_iter().enumerate().map(|(k, width)| {
        let area = width * width;
        let perimeter = 4. * width;
        let samples: Vec<_> = (-16..=16).map(|j| {
            let density = f64::from(j) * 0.25;
            let v = (1. + area) * density;
            let i = area * density;
            json!({"voltage_v":[v,v],"current_a":[i,i]})
        }).collect();
        json!({"id":format!("t{k}"),"area_um2":[area,area],"perimeter_um":[perimeter,perimeter],"samples":samples})
    }).collect();
    json!({
        "schema":"clotho.iv-offset-trajectory-request.v1","delta_um":[0.,0.],"rs_ohm":[1.,1.],
        "max_depth":2,"max_leaves":4,"holdout":{"area_um2":[4.,4.],"perimeter_um":[8.,8.]},
        "branches":[{"id":"fixed","densities_a_per_um2":[-1.,-0.5,0.5,1.],"traces":traces,
           "query_voltage_v":[[0.,0.],[0.,0.]],"threshold_a":0.}]
    })
}

#[test]
fn repeated_fixed_voltage_cannot_first_attain_on_its_second_visit() {
    let tmp = Temp::new();
    tmp.put("query", &source());
    let out = tmp.issue();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let issued = tmp.get("issued");
    assert_eq!(issued["leaves"][0]["branches"][0]["candidate_ordinals"], json!([0]));
    assert_eq!(issued["leaves"][0]["branches"][0]["no_hit_possible"], true);
    let mut held = json!({"schema":"clotho.iv-offset-trajectory-score-request.v1","prediction_sha256":tmp.sha(),
                           "branches":[{"id":"fixed","observed_a":[null,null],"event":1}]});
    tmp.put("held", &held);
    assert!(tmp.score("reject").status.success());
    let report = tmp.get("reject");
    assert_eq!(report["event"]["status"], "excluded_by_branch");
    assert_eq!(report["combined"]["status"], "excluded_by_joint");
    assert_eq!(report["current"]["status"], "unscored");
    held["branches"][0]["event"] = json!(0);
    held["branches"][0]["observed_a"] = json!([[0.,0.],[0.,0.]]);
    tmp.put("held", &held);
    assert!(tmp.score("pass").status.success());
    assert_eq!(tmp.get("pass")["combined"]["common_cells"], json!([0]));
}

#[test]
fn combined_uses_cross_knot_order_and_keeps_the_original_issue_immutable() {
    let tmp = Temp::new();
    tmp.put("query", &source());
    assert!(tmp.issue().status.success());
    let digest = tmp.sha();
    let mut held = json!({"schema":"clotho.iv-offset-trajectory-score-request.v1","prediction_sha256":digest,
                           "branches":[{"id":"fixed","observed_a":[[0.,0.],[0.5,0.5]],"event":0}]});
    tmp.put("held", &held);
    let out = tmp.score("observed");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report = tmp.get("observed");
    assert_eq!(report["current"]["status"], "common_leaf_not_excluded");
    assert_eq!(report["event"]["status"], "common_leaf_not_excluded");
    assert_eq!(report["combined"]["status"], "excluded_by_joint");
    let original = fs::read(tmp.0.join("observed")).unwrap();
    assert!(!tmp.score("observed").status.success());
    assert_eq!(fs::read(tmp.0.join("observed")).unwrap(), original);
    assert_eq!(tmp.sha(), digest);
    held["prediction_sha256"] = json!("0".repeat(64));
    tmp.put("held", &held);
    assert!(!tmp.score("wrong-digest").status.success());
    assert!(!tmp.0.join("wrong-digest").exists());
}

#[test]
fn rejects_held_labels_before_prediction_and_invented_issued_events_at_score_time() {
    let tmp = Temp::new();
    let mut q = source();
    q["branches"][0]["observed_a"] = json!([[1.,1.],[1.,1.]]);
    tmp.put("query", &q);
    assert!(!tmp.issue().status.success());
    assert!(!tmp.0.join("issued").exists());
    tmp.put("query", &source());
    assert!(tmp.issue().status.success());
    let mut artifact = tmp.get("issued");
    artifact["leaves"][0]["branches"][0]["candidate_ordinals"] = json!([0,1]);
    tmp.put("issued", &artifact);
    tmp.put("held", &json!({
        "schema":"clotho.iv-offset-trajectory-score-request.v1","prediction_sha256":tmp.sha(),
        "branches":[{"id":"fixed","observed_a":[null,null],"event":1}]
    }));
    assert!(!tmp.score("bad-artifact").status.success());
    assert!(!tmp.0.join("bad-artifact").exists());
}
