use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const PLAN: &str = include_str!("../../../examples/iv-fixed-waveform-replay/synthetic-plan.json");
const HEADER: &str =
    "source_id,waveform_id,regime_id,owner_id,trace_id,ordinal,attained_v,current_a\n";
const VOLTS: [&str; 7] = ["-1", ".5", "1", ".5", "0", "-1", "-2"];
struct T(PathBuf);
impl T {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-fixed-replay-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        let t = Self(p);
        t.put("plan", PLAN);
        t
    }
    fn put(&self, n: &str, b: impl AsRef<[u8]>) {
        fs::write(self.0.join(n), b).unwrap();
    }
    fn get(&self, n: &str) -> String {
        fs::read_to_string(self.0.join(n)).unwrap()
    }
    fn run(&self, args: &[&str]) -> bool {
        Command::new(env!("CARGO_BIN_EXE_clotho"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
            .status
            .success()
    }
    fn p(&self, arm: &str, split: &str, out: &str) -> bool {
        self.run(&[
            "extract-iv-fixed-prefix",
            "--plan",
            "plan",
            "--arm",
            arm,
            "--csv",
            "raw",
            "--split",
            split,
            "--out",
            out,
        ])
    }
    fn y(&self, split: &str, out: &str) -> bool {
        self.run(&[
            "extract-iv-fixed-targets",
            "--plan",
            "plan",
            "--csv",
            "raw",
            "--split",
            split,
            "--out",
            out,
        ])
    }
    fn rows(&self, n: &str) -> Vec<csv::StringRecord> {
        csv::Reader::from_path(self.0.join(n))
            .unwrap()
            .records()
            .map(|r| r.unwrap())
            .collect()
    }
}
impl Drop for T {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn line(t: &str, k: usize, v: &str, c: &str) -> String {
    format!(
        "synthetic-archive-v1,recorded-sweep-1,fixture-A,{},{},{},{},{}\n",
        &t[..3],
        t,
        k,
        v,
        c
    )
}
fn samples(t: &str, first: usize, vals: &[&str]) -> String {
    vals.iter()
        .enumerate()
        .map(|(i, c)| line(t, first + i, VOLTS[first + i - 1], c))
        .collect()
}
fn raw(blocks: &[String]) -> String {
    format!("{HEADER}{}", blocks.concat())
}

#[test]
fn ordinal_not_nearest_voltage_and_hidden_invariance() {
    let t = T::new();
    let a = samples("D03-a", 1, &["-2", "1", "88", "3"]);
    let b = samples("D03-b", 1, &["5", "-1", "77", ""]);
    t.put("raw", raw(&[a, b]));
    assert!(t.p("outward", "held", "x"));
    assert!(t.p("return", "held", "z"));
    let x = t.rows("x");
    let z = t.rows("z");
    assert_eq!(x.len(), 2);
    assert_eq!(x[0][0], format!("{:x}", Sha256::digest(PLAN.as_bytes())));
    assert_eq!(
        x[0].iter().skip(5).collect::<Vec<_>>(),
        ["issued", "-2", "1"]
    );
    assert_eq!(
        z[0].iter().skip(5).collect::<Vec<_>>(),
        ["issued", "1", "3"]
    );
    assert_eq!(
        x[1].iter().skip(5).collect::<Vec<_>>(),
        ["issued", "5", "-1"]
    );
    assert_eq!(
        z[1].iter().skip(5).collect::<Vec<_>>(),
        ["missing_read", "", ""]
    );
    assert!(!t.get("x").contains("target"));
    assert!(!t.get("x").contains("read_4_a"));
    // The hidden current parser must not influence either data availability or output bytes.
    t.put(
        "raw",
        raw(&[
            samples("D03-a", 1, &["-2", "1", "not seen", ""]),
            samples("D03-b", 1, &["5", "-1", "1e-999", "999999"]),
        ]),
    );
    assert!(t.p("outward", "held", "same"));
    assert_eq!(t.get("x"), t.get("same"));
    assert!(!t.p("outward", "held", "x"));
    assert_eq!(t.get("x"), t.get("same"));
}

#[test]
fn all_offered_traces_remain_and_post_target_failure_does_not_select_labels() {
    let t = T::new();
    t.put("raw", raw(&[samples("D03-a", 1, &["0", "0", "0", "0"])]));
    assert!(t.p("return", "held", "x"));
    let x = t.rows("x");
    assert_eq!(&x[0][5], "issued");
    assert_eq!(&x[0][6], "0");
    assert_eq!(
        x[1].iter().skip(5).collect::<Vec<_>>(),
        ["missing_ordinal", "", ""]
    );
    t.put(
        "raw",
        raw(&[
            samples("D03-a", 5, &["hidden", "-7"]),
            line("D03-a", 7, "2", "ignore"),
            samples("D03-b", 5, &["ignore", "", "ignore"]),
        ]),
    );
    assert!(t.y("held", "y"));
    let y = t.rows("y");
    assert_eq!(
        y[0].iter().skip(4).collect::<Vec<_>>(),
        ["observed", "voltage_unqualified", "-7"]
    );
    assert_eq!(
        y[1].iter().skip(4).collect::<Vec<_>>(),
        ["missing_read", "qualified", ""]
    );
    t.put(
        "raw",
        raw(&[
            line("D03-a", 6, "-1", "-7"),
            line("D03-b", 5, "0", ""),
            line("D03-b", 6, "1", "812"),
            line("D03-b", 7, "-2", ""),
        ]),
    );
    assert!(t.y("held", "z"));
    let z = t.rows("z");
    assert_eq!(
        z[0].iter().skip(4).collect::<Vec<_>>(),
        ["missing_ordinal", "missing_ordinal", ""]
    );
    assert_eq!(
        z[1].iter().skip(4).collect::<Vec<_>>(),
        ["voltage_unqualified", "voltage_unqualified", ""]
    );
    t.put(
        "raw",
        raw(&[
            line("D03-a", 1, "-1", "7"),
            line("D03-a", 2, "", "1"),
            samples("D03-a", 3, &["hidden", "1"]),
        ]),
    );
    assert!(t.p("outward", "held", "m"));
    assert_eq!(
        t.rows("m")[0].iter().skip(5).collect::<Vec<_>>(),
        ["voltage_unqualified", "", ""]
    );
}

#[test]
fn no_early_target_foreign_owner_cross_split_or_bad_registration() {
    let t = T::new();
    let clean = raw(&[samples("D03-a", 1, &["1", "2", "3", "4"])]);
    for bad in [
        format!("{clean}{}", line("D03-a", 6, "-1", "leak")),
        format!("{clean}{}", line("D03-a", 4, ".5", "4")),
        clean.replace("D03,D03-a", "D01,D03-a"),
        clean.replace("D03,D03-a", "D01,D01-a"),
        clean.replace("fixture-A", "fixture-B"),
        clean.replace("recorded-sweep-1", "other"),
        clean.replace("source_id,", "target_a,source_id,"),
        clean.replace("D03-a,1,-1,1", "D03-a,1,-1,1e-999"),
        clean.replace("D03-a,2,.5,2", "D03-a,2,.5,NaN"),
        clean.replace("D03-a,2,.5,2", "D03-a,2,Infinity,2"),
    ] {
        t.put("raw", bad);
        assert!(!t.p("outward", "held", "no"));
        assert!(!t.0.join("no").exists());
    }
    t.put("raw", &clean);
    assert!(!t.y("held", "no"));
    assert!(!t.p("bogus", "held", "no"));
    assert!(!t.p("return", "train", "no"));
    let base: Value = serde_json::from_str(PLAN).unwrap();
    for (ptr, v) in [
        ("/arms/0/read_ordinals", json!([2, 4])),
        ("/arms/0/read_ordinals", json!([1])),
        ("/arms/0/read_ordinals", json!([1, 6])),
        ("/arms/0/read_ordinals", json!([1, 1])),
        ("/arms/0/read_ordinals", json!([2, 1])),
        ("/arms/0/read_ordinals", json!([0, 1])),
        ("/owners/2/owner_id", json!("D01")),
        ("/owners/1/trace_ids", json!(["D03-a"])),
        ("/target_ordinal", json!(4)),
        ("/voltage_bands_v/0", json!([-1, 1])),
        ("/voltage_bands_v/5", json!([-1, 1])),
    ] {
        let mut p = base.clone();
        *p.pointer_mut(ptr).unwrap() = v;
        t.put("plan", p.to_string());
        assert!(!t.p("outward", "held", "no"));
        assert!(!t.0.join("no").exists());
    }
    t.put("plan", PLAN);
    t.put("no", "CANARY");
    assert!(!t.p("return", "held", "no"));
    assert_eq!(t.get("no"), "CANARY");
}

#[test]
fn extracted_held_csv_runs_in_row_free_ridge_without_opening_held_suffix() {
    let t = T::new();
    t.put(
        "raw",
        raw(&[
            samples("D01-a", 1, &["-2", "1", "5", "3"]),
            samples("D02-a", 1, &["-4", "2", "10", "6"]),
        ]),
    );
    assert!(t.p("outward", "train", "train-x"));
    t.put(
        "raw",
        raw(&[
            samples("D01-a", 5, &["", "-3", ""]),
            samples("D02-a", 5, &["", "-6", ""]),
        ]),
    );
    assert!(t.y("train", "train-y"));
    let x = t.rows("train-x");
    let y = t.rows("train-y");
    let mut joined = "read_1_a,read_2_a,target_a\n".to_string();
    for (a, b) in x.iter().zip(y.iter()) {
        assert!(a.iter().take(4).eq(b.iter().take(4)));
        assert_eq!(&a[5], "issued");
        assert_eq!(&b[4], "observed");
        joined.push_str(&format!("{},{},{}\n", &a[6], &a[7], &b[6]));
    }
    t.put("train.csv", joined);
    assert!(t.run(&[
        "fit",
        "--csv",
        "train.csv",
        "--features",
        "read_1_a,read_2_a",
        "--target",
        "target_a",
        "--model",
        "ridge",
        "--alpha",
        "1",
        "--ridge-inference",
        "true",
        "--out",
        "ridge.json"
    ]));
    for n in ["train.csv", "train-x", "train-y", "raw"] {
        fs::remove_file(t.0.join(n)).unwrap();
    }
    t.put(
        "raw",
        raw(&[
            samples("D03-a", 1, &["-2", "1", "huge hidden", ""]),
            samples("D03-b", 1, &["-4", "2", "", ""]),
        ]),
    );
    assert!(t.p("outward", "held", "held-x"));
    assert!(t.run(&[
        "predict",
        "--artifact",
        "ridge.json",
        "--ridge-inference",
        "true",
        "--csv",
        "held-x",
        "--out",
        "pred"
    ]));
    let z = t.rows("pred");
    assert_eq!(z.len(), 2);
    let v = z
        .iter()
        .map(|r| r[1].parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert!(v[0] < -3.0 && v[0] > -4.5 && v[1] < -4.5 && v[1] > -6.0);
}
