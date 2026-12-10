use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../examples/iv-monotone-branch/query.json"
    ))
    .unwrap()
}
fn band(l: i64, u: i64) -> Value {
    json!([[l, 1], [u, 1]])
}
fn cf(n: i64) -> Value {
    json!([n < 0, [format!("{:b}", n.unsigned_abs())]])
}
struct Dir(PathBuf);
impl Dir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "monotone-branch-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn run(&self, t: &Value, tag: &str) -> Option<Value> {
        let input = self.0.join(format!("{tag}.in"));
        let out = self.0.join(format!("{tag}.out"));
        fs::write(&input, serde_json::to_vec(t).unwrap()).unwrap();
        let x = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg("predict-iv-monotone-branch")
            .arg("--input")
            .arg(input)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        if !x.status.success() {
            assert!(!out.exists());
            None
        } else {
            Some(serde_json::from_slice(&fs::read(out).unwrap()).unwrap())
        }
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn signed_nonadjacent_constraint_clips_gain_and_preserves_offset_correlation() {
    let d = Dir::new();
    let t = fixture();
    let z = d.run(&t, "clip").unwrap();
    let half = json!([false, ["0", "10"]]);
    let three_halves = json!([false, ["1", "10"]]);
    assert_eq!(z["status"], "feasible");
    assert_eq!(z["calibrated_gain_cf"], json!([cf(1), cf(3)]));
    assert_eq!(z["adjacent_gain_cf"], z["calibrated_gain_cf"]);
    assert_eq!(z["gain_cf"], json!([cf(1), three_halves]));
    assert_eq!(
        z["offset_lower_lines"][0],
        json!({"intercept_cf":cf(-2),"slope_cf":cf(0)})
    );
    assert_eq!(
        z["offset_upper_lines"][0],
        json!({"intercept_cf":cf(0),"slope_cf":cf(0)})
    );
    for side in ["offset_lower_lines", "offset_upper_lines"] {
        for i in 1..=3 {
            assert_eq!(z[side][i], json!({"intercept_cf":cf(1),"slope_cf":cf(-1)}));
        }
    }
    for (j, w) in z["witnesses"].as_array().unwrap().iter().enumerate() {
        assert_eq!(w["knots"][0]["device_cf"], cf(0));
        assert_eq!(w["knots"][1]["device_cf"], cf(0));
        assert_eq!(w["knots"][2]["device_cf"], cf((1 - j) as i64));
        assert_eq!(w["knots"][0]["latent_cf"], cf(-1));
        assert_eq!(w["knots"][2]["reference_cf"], cf(-1));
        for (i, row) in w["rows"].as_array().unwrap().iter().enumerate() {
            assert_eq!(row["id"], t["rows"][i]["id"]);
            assert_eq!(row["device_cf"], cf(1));
            assert_eq!(row["latent_cf"], cf(0));
            assert_eq!(row["reference_cf"], cf(1));
        }
    }
    assert_eq!(z["witnesses"][1]["gain_cf"], three_halves);
    assert_eq!(z["witnesses"][1]["offset_cf"], json!([true, ["0", "10"]]));
    assert_eq!(z["witnesses"][1]["knots"][1]["latent_cf"], half);
    let mut endpoint = t.clone();
    endpoint["calibrated_gain"] = json!([[3, 2], [7, 4]]);
    let z = d.run(&endpoint, "singleton").unwrap();
    assert_eq!(z["gain_cf"], json!([three_halves, three_halves]));
}
#[test]
fn local_neighbors_can_both_pass_without_any_monotone_curve() {
    let d = Dir::new();
    let mut t = fixture();
    for (k, (lo, hi)) in [(1, 1), (0, 2), (0, 0)].iter().copied().enumerate() {
        t["knots"][k]["reference"] = band(0, 0);
        t["knots"][k]["latent"] = band(lo, hi);
    }
    let z = d.run(&t, "global").unwrap();
    assert_eq!(z["status"], "incompatible_shape");
    assert_eq!(z["adjacent_gain_cf"], json!([cf(1), cf(3)]));
    assert!(
        z["witnesses"].is_null() && z["gain_cf"].is_null() && z["offset_lower_lines"].is_null()
    );
    t["rows"][2]["device"] = band(-7, -7);
    let z = d.run(&t, "prior").unwrap();
    assert_eq!(z["status"], "incompatible_calibration");
    assert!(z["adjacent_gain_cf"].is_null() && z["calibrated_gain_cf"].is_null());
}
#[test]
fn complete_integer_selection_grid_at_fixed_gain_and_offset() {
    let d = Dir::new();
    let mut t = fixture();
    t["calibrated_gain"] = band(1, 1);
    t["calibrated_offset"] = band(0, 0);
    for k in t["knots"].as_array_mut().unwrap() {
        k["reference"] = band(0, 0);
    }
    let intervals = [(-1, -1), (-1, 0), (-1, 1), (0, 0), (0, 1), (1, 1)];
    let mut count = 0;
    for a in intervals {
        for b in intervals {
            for c in intervals {
                for (i, p) in [a, b, c].iter().enumerate() {
                    t["knots"][i]["latent"] = band(p.0, p.1);
                }
                // Every real ordered completion rounds down to an integer ordered completion with the same integer bounds.
                let exists =
                    (a.0..=a.1).any(|x| (b.0..=b.1).any(|y| (c.0..=c.1).any(|z| x <= y && y <= z)));
                let local = (a.0..=a.1).any(|x| (b.0..=b.1).any(|y| x <= y))
                    && (b.0..=b.1).any(|y| (c.0..=c.1).any(|z| y <= z));
                let z = d.run(&t, &format!("grid{count}")).unwrap();
                count += 1;
                assert_eq!(z["status"] == "feasible", exists);
                assert_eq!(!z["adjacent_gain_cf"].is_null(), local);
            }
        }
    }
    assert_eq!(count, 216);
}
#[test]
fn temporal_guards_and_rejection_of_unregistered_outcomes() {
    let d = Dir::new();
    for (f, v) in [
        ("target_tick", json!(16)),
        ("single_branch_nondecreasing_prespecified", json!(false)),
        ("calibrated_gain", Value::Null),
    ] {
        let mut t = fixture();
        t[f] = v;
        let z = d.run(&t, f).unwrap();
        assert_eq!(z["status"], "hold");
        assert!(z["witnesses"].is_null() && z["calibrated_gain_cf"].is_null());
    }
    let mut t = fixture();
    t["knots"][1]["available_tick"] = json!(16);
    assert_eq!(d.run(&t, "late").unwrap()["status"], "hold");
    let mut t = fixture();
    t["single_branch_nondecreasing_prespecified"] = json!(false);
    t["knots"] = json!("not active");
    assert_eq!(d.run(&t, "masked").unwrap()["status"], "hold");
    let mut t = fixture();
    t["knots"][0]["device"] = band(0, 0);
    assert!(d.run(&t, "leak").is_none());
    let mut t = fixture();
    t["knots"][1]["voltage"] = json!([0, 2]);
    assert!(d.run(&t, "alias").is_none());
    let mut t = fixture();
    t["knots"].as_array_mut().unwrap().swap(0, 1);
    assert!(d.run(&t, "order").is_none());
    let mut t = fixture();
    t["knots"][1]["id"] = json!("prior0");
    assert!(d.run(&t, "id").is_none());
    let mut t = fixture();
    t["knots"][2]["latent"][0] = json!([0, 0]);
    assert!(d.run(&t, "den").is_none());
    let mut t = fixture();
    t["calibrated_gain"] = band(0, 1);
    assert!(d.run(&t, "gain").is_none());
}
