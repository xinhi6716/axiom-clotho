use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static CASE: AtomicUsize = AtomicUsize::new(0);
struct Folder(PathBuf);
impl Folder {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "clotho-native-group-max-{}-{}", std::process::id(), CASE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn invoke(&self, input: &str, accept: &str) -> Output {
        let request = self.0.join("manifest.json");
        fs::write(&request, input).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("group-max-intervals")
            .arg("--manifest").arg(&request)
            .arg("--out").arg(self.0.join("result.json"))
            .args(["--exact-binary64", accept])
            .output().unwrap()
    }
    fn result(&self) -> Value {
        serde_json::from_slice(&fs::read(self.0.join("result.json")).unwrap()).unwrap()
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn manifest() -> Value {
    json!({
        "schema_version":"clotho.group-max-request.v1",
        "coverage":[2,3],
        "calibration_roster":[["a","r1"],["a","r2"],["b","r1"]],
        "calibration_rows":[["b","r1",1.0,0.0],["a","r2",1.0,0.0],["a","r1",0.0,0.0]],
        "query_roster":[["z","row2"],["z","row1"]],
        "query_centers":[["z","row1",-1.0],["z","row2",1.0]]
    })
}

#[test]
fn finite_exact_endpoints_and_frozen_roster_order() {
    let folder = Folder::new();
    let out = folder.invoke(&manifest().to_string(), "true");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report = folder.result();
    let midpoint = 2.0f64.powi(-53);
    assert_eq!(report, json!({
        "schema_version":"clotho.group-max-exact-binary64.v1",
        "status":"finite", "groups":2,"rank":2,"radius":1.0,
        "intervals":[
            {"group":"z","row":"row2","lower":-midpoint,"upper":2.0},
            {"group":"z","row":"row1","lower":-2.0,"upper":midpoint}
        ],
        "fit_performed":false,"provenance_verified":false,"coverage_assumptions_verified":false
    }));
    let bytes_before = fs::read(folder.0.join("result.json")).unwrap();
    let rerun = folder.invoke(&manifest().to_string(), "true");
    assert!(!rerun.status.success());
    assert_eq!(bytes_before, fs::read(folder.0.join("result.json")).unwrap());
    #[cfg(unix)] {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(fs::metadata(folder.0.join("result.json")).unwrap().permissions().mode() & 0o777, 0o600);
    }
}

#[test]
fn largest_radius_keeps_both_finite_binary64_endpoints() {
    let folder = Folder::new();
    let mut input = manifest();
    input["calibration_rows"][0][2] = json!(f64::MAX);
    let out = folder.invoke(&input.to_string(), "true");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let report = folder.result();
    assert_eq!(report["radius"].as_f64().unwrap().to_bits(), f64::MAX.to_bits());
    assert_eq!(report["intervals"][0]["lower"].as_f64().unwrap().to_bits(), (-f64::MAX).to_bits());
    assert_eq!(report["intervals"][0]["upper"].as_f64().unwrap().to_bits(), f64::MAX.to_bits());
}

#[test]
fn insufficient_rank_validates_query_and_emits_no_phantom_intervals() {
    let folder = Folder::new();
    let mut input = manifest();
    input["coverage"] = json!([3,4]);
    let out = folder.invoke(&input.to_string(), "true");
    assert!(out.status.success());
    let report = folder.result();
    assert_eq!(report["status"], "insufficient_finite");
    assert_eq!(report["rank"], 3);
    assert!(report.get("radius").is_none());
    assert!(report.get("intervals").is_none());
    input["query_centers"][0][1] = json!("row2");
    let invalid = Folder::new();
    let out = invalid.invoke(&input.to_string(), "true");
    assert!(String::from_utf8_lossy(&out.stderr).contains("QueryRosterMismatch"));
    assert!(!invalid.0.join("result.json").exists());
}

#[test]
fn strict_manifest_rejects_leaking_fields_overlap_and_underflow() {
    let input = manifest();
    let baseline = input.to_string();
    let mut bad = Vec::new();
    let mut unknown = input.clone();
    unknown["observed_queries"] = json!([4.0,2.0]);
    bad.push(unknown.to_string());
    let mut overlap = input.clone();
    overlap["query_roster"] = json!([["a","r2"]]);
    overlap["query_centers"] = json!([["a","r2",1.0]]);
    bad.push(overlap.to_string());
    bad.push(baseline.replacen("1.0", "1e-999", 1));
    bad.push(baseline.replacen("\"coverage\":", "\"coverage\":[2,3],\"coverage\":", 1));
    bad.push("[]".into());
    for case in bad {
        let folder = Folder::new();
        let out = folder.invoke(&case, "true");
        assert!(!out.status.success(), "{case}");
        assert!(!folder.0.join("result.json").exists());
    }
    let folder = Folder::new();
    let out = folder.invoke(&baseline, "false");
    assert!(!out.status.success());
    assert!(!folder.0.join("result.json").exists());
}
