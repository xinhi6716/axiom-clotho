use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};
const EX: &str = include_str!("../../../examples/calibrated-summary-region/shared-line.json");
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static I: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-summary-region-{}-{}",
            std::process::id(),
            I.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, v: &Value, name: &str) -> bool {
        fs::write(self.0.join("q"), v.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([
                "predict-iv-calibrated-summary-region",
                "--input",
                "q",
                "--out",
                name,
            ])
            .output()
            .unwrap()
            .status
            .success()
    }
    fn read(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn pts(v: &Value) -> Vec<[i64; 2]> {
    v["certificate"]["vertices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| {
            std::array::from_fn(|i| {
                let x = &w["coords_cf"][i];
                let a = x[1].as_array().unwrap();
                assert_eq!(a.len(), 1);
                let k = i64::from_str_radix(a[0].as_str().unwrap(), 2).unwrap();
                if x[0] == true {
                    -k
                } else {
                    k
                }
            })
        })
        .collect()
}
#[test]
fn common_gain_line_does_not_fill_the_axis_bounding_rectangle() {
    let t = Temp::new();
    let q: Value = serde_json::from_str(EX).unwrap();
    assert!(t.run(&q, "line"));
    let a = t.read("line");
    assert_eq!(a["status"], "predicted");
    assert_eq!(a["certificate"]["dimension"], 1);
    assert_eq!(pts(&a), vec![[1, 1], [2, 2]]);
    assert_eq!(
        a["certificate"]["axis_bounds_cf"],
        json!([
            [[false, ["1"]], [false, ["10"]]],
            [[false, ["1"]], [false, ["10"]]]
        ])
    );
    assert!(!t.run(&q, "line"));
    assert_eq!(t.read("line"), a);
}
#[test]
fn hexagon_and_zero_generator_are_not_bounding_rectangles() {
    let t = Temp::new();
    let mut q: Value = serde_json::from_str(EX).unwrap();
    q["gain"] = json!([[1, 1], [1, 1]]);
    q["knots"][0]["reference"] = json!([[0, 1], [1, 1]]);
    q["knots"][1]["reference"] = json!([[0, 1], [1, 1]]);
    q["knots"].as_array_mut().unwrap().push(json!({"id":"v3","voltage":[3,1],"reference":[[0,1],[1,1]],"latent":[[0,1],[0,1]],"weights":[[1,1],[1,1]]}));
    assert!(t.run(&q, "hex"));
    assert_eq!(t.read("hex")["certificate"]["dimension"], 2);
    assert_eq!(
        pts(&t.read("hex")),
        vec![[0, 0], [1, 0], [2, 1], [2, 2], [1, 2], [0, 1]]
    );
    for row in q["knots"].as_array_mut().unwrap() {
        row["weights"] = json!([[0, 1], [0, 1]]);
    }
    assert!(t.run(&q, "point"));
    assert_eq!(pts(&t.read("point")), vec![[0, 0]]);
}
#[test]
fn calibrated_boundary_and_ineligible_or_leaking_rows_are_distinguished() {
    let t = Temp::new();
    let mut q: Value = serde_json::from_str(EX).unwrap();
    q["calibration"] = json!([{"id":"a","voltage":[0,1],"received_tick":3,"device":[[2,1],[2,1]],"reference":[[1,1],[1,1]],"latent":[[0,1],[0,1]]}]);
    assert!(t.run(&q, "touch"));
    assert_eq!(pts(&t.read("touch")), vec![[2, 2]]);
    q["calibration"][0]["device"] = json!([[3, 1], [3, 1]]);
    assert!(t.run(&q, "bad_prior"));
    assert_eq!(t.read("bad_prior")["status"], "calibration_incompatible");
    q["calibration"][0]["received_tick"] = json!(5);
    assert!(t.run(&q, "late"));
    assert_eq!(t.read("late")["status"], "hold_timing");
    q["calibration"] = json!([]);
    q["knots"][1]["device"] = json!([[2, 1], [2, 1]]);
    assert!(!t.run(&q, "held"));
    assert!(!t.0.join("held").exists());
}
