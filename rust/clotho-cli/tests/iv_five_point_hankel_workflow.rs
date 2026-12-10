use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-five-hankel-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, p: &Value) -> bool {
        fs::write(self.0.join("in.json"), serde_json::to_vec(p).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([
                "audit-iv-five-point-hankel",
                "--input",
                "in.json",
                "--out",
                "out.json",
            ])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn out(&self) -> Option<Value> {
        fs::read(self.0.join("out.json"))
            .ok()
            .map(|v| serde_json::from_slice(&v).unwrap())
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn packet() -> Value {
    json!({"schema":"clotho.iv-five-point-hankel-query.v1","case_id":"synthetic","signal_unit":"A",
       "affine_latent_independently_qualified":true,"attained_point_samples_qualified":true,
       "simultaneous_error_qualified":true,"common_undisturbed_path_qualified":true,
       "point_times_s":[[-5,7],[-3,7],[-1,7],[1,7],[3,7]],
       "readings":[[2,1],[1,1],[5,8],[7,16],[41,128]],
       "report_minus_truth":vec![[[-1,1000],[1,1000]];5]})
}
#[test]
fn cli_certifies_and_refuses_overwrite() {
    let d = Dir::new();
    let p = packet();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["schema"], "clotho.iv-five-point-hankel-audited.v1");
    assert_eq!(v["status"], "positive_rank_one_excluded");
    assert_eq!(
        v["determinant_cf"],
        json!([false, ["0", "1110001", "1", "11", "10"]])
    );
    assert_eq!(v["determinant_unit"], "A^2");
    assert_eq!(v["determinant_support_kind"], "conservative_outer");
    assert!(!d.run(&p));
    assert_eq!(d.out().unwrap(), v);
}
#[test]
fn cli_holds_before_reading_unqualified_payload_and_checks_each_gate() {
    for fld in [
        "affine_latent_independently_qualified",
        "attained_point_samples_qualified",
        "common_undisturbed_path_qualified",
        "simultaneous_error_qualified",
    ] {
        let d = Dir::new();
        let mut p = packet();
        p[fld] = json!(false);
        p["point_times_s"] = json!("not_numeric");
        p["readings"] = json!("withheld");
        assert!(d.run(&p));
        let v = d.out().unwrap();
        assert!(v["status"].as_str().unwrap().starts_with("hold_"));
        assert!(v["determinant_cf"].is_null() && v["determinant_support_outer_cf"].is_null());
        assert!(v["determinant_support_kind"].is_null());
    }
    let d = Dir::new();
    let mut p = packet();
    p["point_times_s"][3] = json!([3, 7]);
    p["readings"] = json!("unconsumed");
    assert!(d.run(&p));
    assert_eq!(
        d.out().unwrap()["status"],
        "hold_nonuniform_or_unordered_attained_times"
    );
}
#[test]
fn cli_rejects_unknown_fields_floats_bad_fractions_or_reversed_boxes_before_publication() {
    for i in 0..5 {
        let mut p = packet();
        match i {
            0 => p["unsupported"] = json!(0),
            1 => p["signal_unit"] = json!("mA"),
            2 => p["readings"][3] = json!([0.7, 1]),
            3 => p["point_times_s"][2] = json!([3, 0]),
            _ => p["report_minus_truth"][0] = json!([[1, 2], [-9, 3]]),
        };
        let d = Dir::new();
        assert!(!d.run(&p));
        assert!(d.out().is_none());
    }
}

#[test]
fn cli_distinguishes_exact_sparse_box_from_a_conservative_outer() {
    let mut p = packet();
    p["readings"] = json!([[0, 1], [0, 1], [2, 1], [0, 1], [0, 1]]);
    p["report_minus_truth"] = json!(vec![[[0, 1], [0, 1]]; 5]);
    p["report_minus_truth"][2] = json!([[-1, 1], [1, 1]]);
    let d = Dir::new();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["status"], "negative_rank_one_excluded");
    assert_eq!(v["determinant_support_kind"], "exact_one_varying_read");
    assert_eq!(
        v["determinant_support_outer_cf"],
        json!([[true, ["11011"]], [true, ["11"]]])
    );
    p["readings"][2] = json!([1, 2]);
    let d = Dir::new();
    assert!(d.run(&p));
    let v = d.out().unwrap();
    assert_eq!(v["status"], "zero_not_excluded");
    assert_eq!(
        v["determinant_support_outer_cf"],
        json!([[true, ["110", "1", "11"]], [false, ["0"]]])
    );
}
