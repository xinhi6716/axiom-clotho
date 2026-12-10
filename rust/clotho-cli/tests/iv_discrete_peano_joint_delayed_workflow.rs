//! Black-box cases for the same-trace, post-target contrast protocol.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

static ID: AtomicUsize = AtomicUsize::new(0);
fn next() -> usize {
    ID.fetch_add(1, Ordering::Relaxed)
}
struct TestDir(PathBuf);
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl TestDir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-contrast-score-{}-{}",
            std::process::id(),
            next()
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn file(&self, raw: &[u8]) -> PathBuf {
        let p = self.0.join(format!("{}.json", next()));
        fs::write(&p, raw).unwrap();
        p
    }
    fn run(&self, cmd: &str, paths: &[(&str, &Path)], extra: &[&str]) -> Option<Vec<u8>> {
        let out = self.0.join(format!("{}-out.json", next()));
        let mut cl = Command::new(env!("CARGO_BIN_EXE_clotho"));
        cl.arg(cmd);
        for (k, p) in paths {
            cl.arg(k).arg(p);
        }
        let run = cl.args(extra).arg("--out").arg(&out).output().unwrap();
        if run.status.success() {
            Some(fs::read(out).unwrap())
        } else {
            assert!(!out.exists());
            None
        }
    }
    fn issue(&self, q: &[u8], bound: bool) -> Option<Vec<u8>> {
        self.run(
            "issue-iv-discrete-peano-contrast",
            &[("--input", &self.file(q))],
            if bound {
                &["--bind-query", "true"]
            } else {
                &[]
            },
        )
    }
    fn score_raw(&self, q: &[u8], f: &[u8], o: &[u8]) -> Option<Value> {
        self.run(
            "score-iv-discrete-peano-contrast",
            &[
                ("--query", &self.file(q)),
                ("--prediction", &self.file(f)),
                ("--input", &self.file(o)),
            ],
            &[],
        )
        .map(|r| serde_json::from_slice(&r).unwrap())
    }
    fn score(&self, q: &[u8], f: &[u8], o: &Value) -> Option<Value> {
        self.score_raw(q, f, &encode(o))
    }
}
fn encode(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap()
}
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn point(t: f64) -> Value {
    json!({"kind":"point","at_s":t})
}
fn query() -> Value {
    json!({"schema":"clotho.iv-discrete-peano-contrast-query.v1","case_id":"synthetic-pair","signal_unit":"V",
        "issue_at_s":0.5,"operators_available_at_s":-3,"bounds_available_at_s":-3,"received_at_s":[-0.75,0.25],
        "qualified_clock":true,"ordered_ties":true,"operators_qualified":true,"independent_bounds_qualified":true,
        "windows":[point(-1.),point(0.),point(1.),point(2.)],
        "curvature_cap":1,"readings":[0,0],"errors":[[0,0],[0,0]]})
}
fn obs(q: &[u8], f: &[u8]) -> Value {
    let query: Value = serde_json::from_slice(q).unwrap();
    json!({"schema":"clotho.iv-discrete-peano-contrast-observed.v1","case_id":query["case_id"],
        "signal_unit":query["signal_unit"],"query_sha256":sha(q),"prediction_sha256":sha(f),
        "target_windows":[query["windows"][2],query["windows"][3]],"received_at_s":[8,9],"score_at_s":10,
        "same_trace_qualified":true,"clock_qualified":true,
        "evidence":{"kind":"latent_hard_pair","qualified":true,"bands":[[-1,-1],[2,2]]}})
}
fn hold(s: &Value, why: &str) {
    assert_eq!(s["status"], "hold");
    assert_eq!(s["reason"], why);
    for k in [
        "relation",
        "independent_relation",
        "incremental_contradiction",
        "observed_difference_cf",
        "submitted_pair_cf",
        "reported_difference_cf",
        "error_difference_cf",
        "observation_sha256",
    ] {
        assert!(s[k].is_null(), "{k}");
    }
}

#[test]
fn two_individually_possible_reads_exclude_one_trace_and_raw_difference_remains_intact() {
    let t = TestDir::new();
    let q = encode(&query());
    let f = t.issue(&q, true).unwrap();
    let source: Value = serde_json::from_slice(&f).unwrap();
    assert_eq!(
        source["schema"],
        "clotho.iv-discrete-peano-contrast-issued.v2"
    );
    assert_eq!(source["query_sha256"], sha(&q));
    let mut o = obs(&q, &f);
    let s = t.score(&q, &f, &o).unwrap();
    assert_eq!(
        s["observed_difference_cf"],
        json!([[false, ["11"]], [false, ["11"]]])
    );
    assert_eq!(s["relation"], "above_support");
    assert_eq!(s["independent_relation"], "inside_support");
    assert_eq!(s["incremental_contradiction"], true);
    assert_eq!(s["observation_sha256"], sha(&encode(&o)));
    o["evidence"]["bands"] = json!([[-1, 1], [-3, 3]]);
    let s = t.score(&q, &f, &o).unwrap();
    assert_eq!(
        s["observed_difference_cf"],
        source["independent_difference_cf"]
    );
    assert_eq!(s["relation"], "overlaps_support");
    assert_eq!(s["incremental_contradiction"], false);
    assert_eq!(s["evidence_kind"], "latent_hard_pair");
}

#[test]
fn overlap_topology_is_exact_at_both_open_limits() {
    let t = TestDir::new();
    let mut source = query();
    source["windows"][2] = json!({"kind":"discrete","samples":[[1,1],[5,1]]});
    source["windows"][3] = point(3.5);
    let q = encode(&source);
    let f = t.issue(&q, true).unwrap();
    let mut o = obs(&q, &f);
    // Arrival order can reverse when the lower-centroid acquisition ends later.
    o["received_at_s"] = json!([5.25, 3.75]);
    for (late, wanted) in [
        ([-2.125, -2.125], "below_support"),
        ([2.125, 2.125], "above_support"),
        ([-2.125, -2.], "overlaps_support"),
        ([2., 2.125], "overlaps_support"),
        ([-2., 2.], "inside_support"),
    ] {
        o["evidence"]["bands"] = json!([[0, 0], late]);
        let s = t.score(&q, &f, &o).unwrap();
        assert_eq!(s["status"], "scored");
        assert_eq!(s["relation"], wanted);
        assert_eq!(s["forecast_endpoints_included"], json!([false, false]));
        assert_eq!(s["independent_endpoints_included"], json!([true, true]));
    }
    let mut a = obs(&q, &f);
    a["evidence"]["bands"] = json!([
        [[true, ["0", "11"]], [true, ["0", "11"]]],
        [
            [false, ["1", "1", "11", "1", "100"]],
            [false, ["1", "1", "11", "1", "100"]]
        ]
    ]);
    // -1/3, +1+1/(1+1/(3+1/(1+1/4))) = +43/24, hence the exact open +17/8.
    assert_eq!(t.score(&q, &f, &a).unwrap()["relation"], "above_support");
}

#[test]
fn joint_error_qualification_is_required_and_subtracted_in_the_right_direction() {
    let t = TestDir::new();
    let q = encode(&query());
    let f = t.issue(&q, true).unwrap();
    let mut o = obs(&q, &f);
    o["evidence"] = json!({"kind":"reported_pair_with_joint_error","qualified":true,
        "bands":[[100,100],[103,103]]});
    hold(
        &t.score(&q, &f, &o).unwrap(),
        "unqualified_joint_error_difference",
    );
    o["evidence"]["error_difference_qualified"] = json!(true);
    hold(
        &t.score(&q, &f, &o).unwrap(),
        "missing_joint_error_availability",
    );
    o["evidence"]["error_available_at_s"] = json!(11);
    o["evidence"]["error_difference"] = json!("not available");
    hold(
        &t.score(&q, &f, &o).unwrap(),
        "joint_error_not_available_at_score",
    );
    o["evidence"]["error_available_at_s"] = json!(9.5);
    assert!(t.score(&q, &f, &o).is_none()); // now a malformed qualified bound fails
    o["evidence"]["error_difference"] = Value::Null;
    hold(
        &t.score(&q, &f, &o).unwrap(),
        "missing_joint_error_difference",
    );
    o["evidence"]["error_difference"] = json!([1, 1]);
    let s = t.score(&q, &f, &o).unwrap();
    assert_eq!(
        s["reported_difference_cf"],
        json!([[false, ["11"]], [false, ["11"]]])
    );
    assert_eq!(
        s["error_difference_cf"],
        json!([[false, ["1"]], [false, ["1"]]])
    );
    assert_eq!(
        s["observed_difference_cf"],
        json!([[false, ["10"]], [false, ["10"]]])
    );
    assert_eq!(s["relation"], "inside_support");
    o["evidence"]["error_difference"] = json!([-1, 0]);
    assert_eq!(t.score(&q, &f, &o).unwrap()["relation"], "above_support");
    o["evidence"]["error_difference"] = json!([0, 3]);
    assert_eq!(t.score(&q, &f, &o).unwrap()["relation"], "overlaps_support");
}

#[test]
fn exact_ex_ante_pair_identity_beats_post_hoc_hashing_and_equality_of_moments() {
    let t = TestDir::new();
    let mut a = query();
    a["issue_at_s"] = json!(1.25);
    a["received_at_s"] = json!([0.25, 1.125]);
    a["windows"] =
        json!([point(0.),point(1.),{"kind":"discrete","samples":[[2,1],[4,1]]},point(6.)]);
    let mut b = a.clone();
    b["windows"][2] = json!({"kind":"discrete","samples":[[2.5,4],[5,1]]});
    let (qa, qb) = (encode(&a), encode(&b));
    let (legacy_a, legacy_b) = (t.issue(&qa, false).unwrap(), t.issue(&qb, false).unwrap());
    assert_eq!(legacy_a, legacy_b);
    hold(
        &t.score(&qa, &legacy_a, &obs(&qa, &legacy_a)).unwrap(),
        "legacy_issue_without_query_commitment",
    );
    let (f, b_f) = (t.issue(&qa, true).unwrap(), t.issue(&qb, true).unwrap());
    assert_ne!(f, b_f);
    assert!(t.score(&qb, &f, &obs(&qb, &f)).is_none());
    let mut o = obs(&qa, &f);
    o["target_windows"].as_array_mut().unwrap().swap(0, 1);
    assert!(t.score(&qa, &f, &o).is_none());
    o["target_windows"][0] = b["windows"][2].clone();
    o["target_windows"][1] = a["windows"][3].clone();
    assert!(t.score(&qa, &f, &o).is_none());
    o["target_windows"][0] = json!({"kind":"discrete","samples":[[2,3],[4,3]]});
    assert_eq!(t.score(&qa, &f, &o).unwrap()["status"], "scored");
    o["target_windows"][1] = point(6.125);
    assert!(t.score(&qa, &f, &o).is_none());
    let mut x: Value = serde_json::from_slice(&f).unwrap();
    x["endpoints_included"] = json!([false, true]);
    let x = encode(&x);
    assert!(t.score(&qa, &x, &obs(&qa, &x)).is_none());
    let mut with_space = qa.clone();
    with_space.push(b' ');
    assert!(t.score(&with_space, &f, &obs(&with_space, &f)).is_none());
}

#[test]
fn both_receipts_and_external_attestations_precede_payload_interpretation() {
    let t = TestDir::new();
    let mut a = query();
    for source_ties in [true, false] {
        a["ordered_ties"] = json!(source_ties);
        let q = encode(&a);
        let f = t.issue(&q, true).unwrap();
        for (key, v, why) in [
            (
                "same_trace_qualified",
                json!(false),
                "unqualified_common_trace",
            ),
            ("clock_qualified", json!(false), "unqualified_delayed_clock"),
            (
                "target_windows",
                json!([point(1.), null]),
                "missing_one_or_both_target_operators",
            ),
            (
                "received_at_s",
                json!([8, null]),
                "missing_one_or_both_target_receipts",
            ),
            (
                "received_at_s",
                json!([null, 9]),
                "missing_one_or_both_target_receipts",
            ),
            (
                "received_at_s",
                json!([1.5, 1.75]),
                "target_window_not_complete_at_receipt",
            ),
            (
                "received_at_s",
                json!([11, 9]),
                "target_not_available_at_score",
            ),
        ] {
            let mut o = obs(&q, &f);
            o[key] = v;
            o["evidence"]["bands"] = json!("PAYLOAD_REDACTED");
            let raw = String::from_utf8(encode(&o))
                .unwrap()
                .replace("\"PAYLOAD_REDACTED\"", "[[-1e999,1e-999],1e999]");
            hold(&t.score_raw(&q, &f, raw.as_bytes()).unwrap(), why);
        }
        let mut o = obs(&q, &f);
        o["received_at_s"] = json!([1., 10.]);
        hold(
            &t.score(&q, &f, &o).unwrap(),
            "target_window_not_complete_at_receipt",
        );
        o["ordered_ties"] = json!(true);
        if source_ties {
            assert_eq!(t.score(&q, &f, &o).unwrap()["status"], "scored");
        } else {
            hold(
                &t.score(&q, &f, &o).unwrap(),
                "target_window_not_complete_at_receipt",
            );
        }
    }
}
#[test]
fn missing_or_malformed_qualified_bands_are_not_credited() {
    let t = TestDir::new();
    let a = query();
    let q = encode(&a);
    let f = t.issue(&q, true).unwrap();
    let mut o = obs(&q, &f);
    o["evidence"]["qualified"] = json!(false);
    o["evidence"]["bands"] = json!("PAYLOAD_REDACTED");
    let raw = String::from_utf8(encode(&o))
        .unwrap()
        .replace("\"PAYLOAD_REDACTED\"", "[[-1e999,1e-999],1e999]");
    hold(
        &t.score_raw(&q, &f, raw.as_bytes()).unwrap(),
        "unqualified_hard_pair",
    );
    let good = obs(&q, &f);
    o = good.clone();
    o["evidence"] = Value::Null;
    hold(
        &t.score(&q, &f, &o).unwrap(),
        "missing_hard_pair_declaration",
    );
    o = good.clone();
    o["evidence"]["bands"] = json!([null, [1, 1]]);
    hold(&t.score(&q, &f, &o).unwrap(), "missing_hard_pair");
    for band in [
        json!([[1, 0], [1, 1]]),
        json!([[0, 1]]),
        json!([[[true, ["0"]], [false, ["1"]]], [1, 1]]),
        json!([{}, [0, 1]]),
    ] {
        let mut o = good.clone();
        o["evidence"]["bands"] = band;
        assert!(t.score(&q, &f, &o).is_none());
    }
    for (k, v) in [
        ("case_id", json!("wrong-case")),
        ("signal_unit", json!("A")),
        ("query_sha256", json!("no")),
    ] {
        let mut o = good.clone();
        o[k] = v;
        assert!(t.score(&q, &f, &o).is_none());
    }
    let mut leaking = a.clone();
    leaking["future_readings"] = json!([1, 1]);
    assert!(t.issue(&encode(&leaking), true).is_none());
    let dup = String::from_utf8(q.clone())
        .unwrap()
        .replace("\"at_s\":2.0", "\"at_s\":3,\"at_s\":2.0");
    assert!(t.issue(dup.as_bytes(), true).is_none());
    let mut out = a;
    out["received_at_s"][1] = json!(1.);
    let x = encode(&out);
    let f = t.issue(&x, true).unwrap();
    assert!(serde_json::from_slice::<Value>(&f).unwrap()["query_sha256"].is_null());
    hold(
        &t.score(&x, &f, &obs(&x, &f)).unwrap(),
        "source_was_not_issued",
    );
}
