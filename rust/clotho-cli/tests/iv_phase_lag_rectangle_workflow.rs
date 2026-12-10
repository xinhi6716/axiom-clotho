use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const FIXTURE: &str = include_str!("../../../examples/iv-phase-lag-rectangle/synthetic-menu.json");
const NAMES: [&str; 4] = ["near_outward", "near_return", "far_outward", "far_return"];

struct T(PathBuf);
impl T {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "clotho-phase-lag-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn command(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args([
                "plan-iv-phase-lag-rectangle",
                "--input",
                "plan",
                "--out",
                "report",
            ])
            .output()
            .unwrap()
    }
    fn read(&self, input: &Value) -> Value {
        let bytes = serde_json::to_vec(input).unwrap();
        fs::write(self.0.join("plan"), &bytes).unwrap();
        let x = self.command();
        assert!(x.status.success(), "{}", String::from_utf8_lossy(&x.stderr));
        let v: Value = serde_json::from_slice(&fs::read(self.0.join("report")).unwrap()).unwrap();
        assert_eq!(v["source_sha256"], format!("{:x}", Sha256::digest(&bytes)));
        v
    }
    fn reject(&self, input: &Value) {
        fs::write(self.0.join("plan"), serde_json::to_vec(input).unwrap()).unwrap();
        assert!(!self.command().status.success());
        assert!(!self.0.join("report").exists());
    }
}
impl Drop for T {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn fixture() -> Value {
    serde_json::from_str(FIXTURE).unwrap()
}
fn rows(z: &Value, r: usize) -> &Vec<Value> {
    z["rectangles"][r]["rows"].as_array().unwrap()
}
fn prune_b(x: &mut Value) {
    x["episodes"].as_array_mut().unwrap().remove(1);
}
fn point_mut(x: &mut Value, i: usize, k: u64) -> &mut Value {
    x["episodes"][i]["points"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["ordinal"] == k)
        .unwrap()
}

#[test]
fn witness_equal_current_masks_one_owner_and_create_new() {
    let t = T::new();
    let x = fixture();
    let z = t.read(&x);
    assert_eq!(z["status"], "eligible_exact_rectangles");
    assert_eq!(z["max_disjoint_rectangles"], 1);
    assert_eq!(z["cell_names"], json!(NAMES));
    assert_eq!(z["marginal_trace_counts"], json!([2, 1, 1, 1]));
    assert_eq!(z["currents_per_episode_if_executed"], 2);
    for (i, r) in rows(&z, 0).iter().enumerate() {
        assert_eq!(r["cell"], NAMES[i]);
        assert_eq!(r["trace_id"], ["b", "d", "a", "c"][i]);
        assert_eq!(
            r["read_ordinals"],
            if i < 2 { json!([2, 8]) } else { json!([2, 4]) }
        );
        assert_eq!(
            r["target_tick"].as_i64().unwrap() - r["probe_tick"].as_i64().unwrap(),
            r["lag_ticks"].as_i64().unwrap()
        );
    }
    // Same fit and qualified coordinates if roster is permuted; digest intentionally changes.
    let mut p = x;
    p["episodes"].as_array_mut().unwrap().reverse();
    let z2 = T::new().read(&p);
    assert_eq!(z["rectangles"], z2["rectangles"]);
    let original = fs::read(t.0.join("report")).unwrap();
    assert!(!t.command().status.success());
    assert_eq!(original, fs::read(t.0.join("report")).unwrap());
}

#[test]
fn individually_populated_cells_have_joint_alias_and_certificate() {
    let mut x = fixture();
    prune_b(&mut x);
    let z = T::new().read(&x);
    assert_eq!(z["status"], "hold_no_disjoint_rectangle");
    assert_eq!(z["max_disjoint_rectangles"], 0);
    assert_eq!(z["rectangles"], json!([]));
    assert_eq!(z["marginal_trace_counts"], json!([1, 1, 1, 1]));
    let h = &z["next_rectangle_obstruction"];
    assert_eq!(h["cell_mask"], 5);
    assert_eq!(h["needed_distinct_traces"], 2);
    assert_eq!(h["available_distinct_traces"], 1);
    assert_eq!(h["eligible_neighbor_trace_ids"], json!(["a"]));
}

#[test]
fn phase_locked_path_cannot_identify_matched_phase_contrast() {
    let mut x = fixture();
    // Exactly the SAME deterministic attained trace in all six episodes: far outward, near return.
    point_mut(&mut x, 0, 7)["uv"] = json!(1100000);
    let proto = x["episodes"][0].clone();
    x["episodes"] = json!((0..6)
        .map(|i| {
            let mut e = proto.clone();
            e["trace_id"] = json!(format!("e{i}"));
            e
        })
        .collect::<Vec<_>>());
    let z = T::new().read(&x);
    assert_eq!(z["status"], "hold_no_disjoint_rectangle");
    assert_eq!(z["marginal_trace_counts"], json!([0, 6, 6, 0]));
    assert_eq!(
        z["next_rectangle_obstruction"]["cells"],
        json!(["near_outward"])
    );
}

#[test]
fn exactly_matched_signed_magnitude_is_polarity_symmetric() {
    let mut x = fixture();
    for key in ["anchor_uv", "probe_uv"] {
        x[key] = json!(-x[key].as_i64().unwrap());
    }
    for e in x["episodes"].as_array_mut().unwrap() {
        for p in e["points"].as_array_mut().unwrap() {
            p["uv"] = json!(-p["uv"].as_i64().unwrap());
        }
    }
    let z = T::new().read(&x);
    assert_eq!(z["rectangles"], T::new().read(&fixture())["rectangles"]);
    // The predecessor may approach from zero, but crossing from the opposite sign is ambiguous.
    point_mut(&mut x, 1, 7)["uv"] = json!(0);
    assert_eq!(T::new().read(&x)["max_disjoint_rectangles"], 1);
    point_mut(&mut x, 1, 7)["uv"] = json!(1);
    assert_eq!(T::new().read(&x)["max_disjoint_rectangles"], 0);
}

#[test]
fn no_interpolation_no_timestamp_tolerance_no_plateau_or_future_metadata() {
    for method in 0..9 {
        let mut x = fixture();
        let expected = match method {
            0 => {
                point_mut(&mut x, 1, 8)["uv"] = json!(1_000_001);
                "probe_order_or_signed_voltage_mismatch"
            }
            1 => {
                let p = point_mut(&mut x, 1, 8);
                p["tick"] = json!(17);
                p["available_tick"] = json!(17);
                "no_exact_acquisition_tick"
            }
            2 => {
                point_mut(&mut x, 1, 7)["uv"] = json!(1_000_000);
                "attained_plateau"
            }
            3 => {
                point_mut(&mut x, 1, 7)["available_tick"] = json!(18);
                "metadata_unavailable_before_issue"
            }
            4 => {
                point_mut(&mut x, 1, 8)["available_tick"] = Value::Null;
                "metadata_unavailable_before_issue"
            }
            5 => {
                x["episodes"][1]["points"].as_array_mut().unwrap().remove(2);
                "missing_immediate_predecessor"
            }
            6 => {
                point_mut(&mut x, 1, 2)["uv"] = json!(499999);
                "anchor_signed_coordinate_or_lag_mismatch"
            }
            7 => {
                point_mut(&mut x, 1, 1)["uv"] = json!(600000);
                "anchor_phase_mismatch"
            }
            _ => {
                point_mut(&mut x, 1, 2)["available_tick"] = json!(19);
                "metadata_unavailable_before_issue"
            }
        };
        let z = T::new().read(&x);
        assert_eq!(z["max_disjoint_rectangles"], 0, "method {method}");
        assert_eq!(
            z["episode_support"][1]["lag_diagnostics"][0]["hold"], expected,
            "method {method}"
        );
    }
}

#[test]
fn paths_and_predeclared_clocks_fail_closed() {
    for method in 0..15 {
        let mut x = fixture();
        match method {
            0 => x["current_a"] = json!(0.0),
            1 => x["episodes"][1]["target_current_a"] = json!(1.1),
            2 => point_mut(&mut x, 1, 7)["current_a"] = json!(1.2),
            3 => x["episodes"][1]["trace_id"] = json!("a"),
            4 => x["episodes"][1]["registered_tick"] = json!(7),
            5 => point_mut(&mut x, 1, 8)["tick"] = json!(18),
            6 => point_mut(&mut x, 1, 7)["tick"] = json!(16),
            7 => point_mut(&mut x, 1, 8)["ordinal"] = json!(20),
            8 => x["lag_ticks"] = json!([4, 4]),
            9 => x["anchor_lag_ticks"] = json!(7),
            10 => point_mut(&mut x, 1, 7)["available_tick"] = json!(14),
            11 => x["episodes"][1]["target_tick"] = json!(i64::MIN + 1),
            12 => x["probe_uv"] = json!(0),
            13 => x["tick_ps"] = json!(0),
            _ => x["episodes"][1]["trace_id"] = json!(" bad "),
        }
        T::new().reject(&x);
    }
    for key in [
        "qualified_same_block_and_clock",
        "frozen_outcome_blind_roster",
    ] {
        let mut x = fixture();
        x[key] = json!(false);
        let z = T::new().read(&x);
        assert_eq!(z["status"], "hold_unqualified");
        assert_eq!(z["rectangles"], json!([]));
        assert!(z["max_disjoint_rectangles"].is_null());
        assert!(z.get("episode_support").is_none());
    }
}

#[test]
fn multi_rectangle_no_reuse_despite_overlapping_feasible_cells() {
    let mut x = fixture();
    let old = x["episodes"].as_array().unwrap().clone();
    for v in ["x", "y", "z"] {
        for e in &old {
            let mut c = e.clone();
            c["trace_id"] = json!(format!("{}{}", v, c["trace_id"].as_str().unwrap()));
            x["episodes"].as_array_mut().unwrap().push(c);
        }
    }
    let z = T::new().read(&x);
    assert_eq!(z["max_disjoint_rectangles"], 4);
    let mut unique = BTreeSet::new();
    for k in 0..4 {
        for r in rows(&z, k) {
            assert!(unique.insert(r["trace_id"].as_str().unwrap()));
        }
    }
    assert_eq!(unique.len(), 16);
}

// Oracle independent of Hall: enumerate the attainable four occupancy counts while assigning
// NONE or a single eligible cell to each episode. Use it on arbitrary outcome-free menus.
fn oracle(masks: &[u8]) -> usize {
    let mut states = BTreeSet::from([[0usize; 4]]);
    for &m in masks {
        let old = states.clone();
        for p in old {
            for c in 0..4 {
                if m & (1 << c) != 0 {
                    let mut q = p;
                    q[c] += 1;
                    states.insert(q);
                }
            }
        }
    }
    states
        .iter()
        .map(|p| *p.iter().min().unwrap())
        .max()
        .unwrap()
}
fn from_masks(masks: &[u8]) -> Value {
    let mut x = fixture();
    let proto = x["episodes"][0].clone();
    x["episodes"] = json!(masks
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            let mut e = proto.clone();
            e["trace_id"] = json!(format!("t{i}"));
            e["points"].as_array_mut().unwrap().retain(|p| {
                let k = p["ordinal"].as_u64().unwrap();
                k <= 2 || ((k == 3 || k == 4) && m & 12 != 0) || ((k == 7 || k == 8) && m & 3 != 0)
            });
            for p in e["points"].as_array_mut().unwrap() {
                let k = p["ordinal"].as_u64().unwrap();
                if k == 3 && m & 8 != 0 || k == 7 && m & 2 != 0 {
                    p["uv"] = json!(1_100_000);
                }
            }
            e
        })
        .collect::<Vec<_>>());
    x
}

#[test]
fn native_cli_random_support_compared_to_integer_assignment_oracle() {
    let valid = [0u8, 1, 2, 4, 5, 6, 8, 9, 10];
    let mut seed = 91815593u32;
    for _ in 0..120 {
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        let n = 1 + next() as usize % 13;
        let masks = (0..n)
            .map(|_| valid[(next() as usize) % valid.len()])
            .collect::<Vec<_>>();
        let z = T::new().read(&from_masks(&masks));
        let expected = oracle(&masks);
        assert_eq!(z["max_disjoint_rectangles"], expected);
        let ob = &z["next_rectangle_obstruction"];
        let subset = ob["cell_mask"].as_u64().unwrap() as u8;
        let neighbors = (0..n)
            .filter(|&i| masks[i] & subset != 0)
            .collect::<Vec<_>>();
        assert!(neighbors.len() < (expected + 1) * subset.count_ones() as usize);
        assert_eq!(ob["available_distinct_traces"], neighbors.len());
        let mut seen = BTreeSet::new();
        for r in 0..expected {
            for (c, entry) in rows(&z, r).iter().enumerate() {
                let i: usize = entry["trace_id"].as_str().unwrap()[1..].parse().unwrap();
                assert!(seen.insert(i));
                assert_ne!(masks[i] & (1 << c), 0);
            }
        }
    }
}
