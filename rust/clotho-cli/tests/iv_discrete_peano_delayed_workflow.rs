//! Synthetic black-box tests; no measurement, hardware, or archive timestamps.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);
fn next() -> usize {
    NEXT.fetch_add(1, Ordering::Relaxed)
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "clotho-discrete-delayed-{}-{}",
            std::process::id(),
            next()
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn raw(&self, b: &[u8]) -> PathBuf {
        let p = self.0.join(format!("{}.json", next()));
        fs::write(&p, b).unwrap();
        p
    }
    fn cli(&self, cmd: &str, args: &[(&str, &Path)], extra: &[&str]) -> Option<Vec<u8>> {
        let out = self.0.join(format!("{}-out.json", next()));
        let mut a = Vec::<OsString>::new();
        for (k, v) in args {
            a.push((*k).into());
            a.push(v.as_os_str().into());
        }
        a.extend(extra.iter().map(OsString::from));
        let output = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg(cmd)
            .args(a)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        if !output.status.success() {
            assert!(!out.exists());
            return None;
        }
        Some(fs::read(&out).unwrap())
    }
    fn issue(&self, q: &[u8], bound: bool) -> Option<Vec<u8>> {
        let q = self.raw(q);
        self.cli(
            "issue-iv-discrete-peano",
            &[("--input", &q)],
            if bound {
                &["--bind-query", "true"]
            } else {
                &[]
            },
        )
    }
    fn score(&self, q: &[u8], p: &[u8], o: &Value) -> Option<Value> {
        let (q, p, o) = (self.raw(q), self.raw(p), self.raw(&bytes(o)));
        self.cli(
            "score-iv-discrete-peano",
            &[("--query", &q), ("--prediction", &p), ("--input", &o)],
            &[],
        )
        .map(|v| serde_json::from_slice(&v).unwrap())
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn bytes(v: &Value) -> Vec<u8> {
    serde_json::to_vec(v).unwrap()
}
fn h(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn p(x: f64) -> Value {
    json!({"kind":"point","at_s":x})
}
fn q() -> Value {
    json!({"schema":"clotho.iv-discrete-peano-query.v1","case_id":"synthetic-a","signal_unit":"A",
        "issue_at_s":2.5,"operators_available_at_s":-3,"bounds_available_at_s":-3,"received_at_s":[0.75,2.125],
        "qualified_clock":true,"ordered_ties":true,"operators_qualified":true,"independent_bounds_qualified":true,
        "windows":[{"kind":"discrete","samples":[[-0.5,1],[0.5,1]]},
            {"kind":"discrete","samples":[[-1,1],[1.5,4]]},{"kind":"point","at_s":3}],
        "curvature_cap":1,"readings":[0,0],"errors":[[0,0],[0,0]]})
}
fn obs(q: &[u8], pred: &[u8]) -> Value {
    let v: Value = serde_json::from_slice(q).unwrap();
    json!({"schema":"clotho.iv-discrete-peano-observed.v1","case_id":v["case_id"],
           "signal_unit":v["signal_unit"],"query_sha256":h(q),"prediction_sha256":h(pred),
           "target_window":v["windows"][2],"same_trace_qualified":true,"clock_qualified":true,
           "hard_band_qualified":true,"received_at_s":6,"score_at_s":7,"observed_band":[0,0]})
}
#[test]
fn distinguishes_open_contact_closed_contact_and_partial_overlap_without_clipping() {
    let t = Temp::new();
    for (mut v, edge, open) in [(q(), 2.125, true), (q(), 1.75, false)] {
        if !open {
            v["windows"][1] = json!({"kind":"discrete","samples":[[0,1],[2,1]]});
        }
        let q = bytes(&v);
        let f = t.issue(&q, true).unwrap();
        let forecast: Value = serde_json::from_slice(&f).unwrap();
        assert_eq!(forecast["schema"], "clotho.iv-discrete-peano-issued.v2");
        assert_eq!(forecast["query_sha256"], h(&q));
        for (band, want) in [
            (
                [-edge, -edge],
                if open {
                    "below_support"
                } else {
                    "inside_support"
                },
            ),
            (
                [edge, edge],
                if open {
                    "above_support"
                } else {
                    "inside_support"
                },
            ),
            (
                [-99., -edge],
                if open {
                    "below_support"
                } else {
                    "overlaps_support"
                },
            ),
            (
                [edge, 99.],
                if open {
                    "above_support"
                } else {
                    "overlaps_support"
                },
            ),
            ([-99., 99.], "overlaps_support"),
            ([0., 0.], "inside_support"),
        ] {
            let mut o = obs(&q, &f);
            o["observed_band"] = json!(band);
            let s = t.score(&q, &f, &o).unwrap();
            assert_eq!(s["status"], "scored");
            assert_eq!(s["relation"], want);
            assert_eq!(s["endpoints_included"], json!([!open, !open]));
            assert_eq!(s["support_cf"], forecast["support_cf"]);
            assert_eq!(s["observation_sha256"], h(&bytes(&o)));
            if band == [-99., 99.] {
                assert_eq!(
                    s["observed_band_cf"],
                    json!([[true, ["1100011"]], [false, ["1100011"]]])
                );
            }
        }
    }
}
#[test]
fn equal_moment_future_substitution_cannot_reuse_a_bound_issue() {
    let t = Temp::new();
    let mut a = q();
    a["windows"] = json!([p(0.),p(1.),{"kind":"discrete","samples":[[2,1],[4,1]]}]);
    a["issue_at_s"] = json!(1.25);
    a["received_at_s"] = json!([0.25, 1.125]);
    let mut b = a.clone();
    b["windows"][2] = json!({"kind":"discrete","samples":[[2.5,4],[5,1]]});
    let (qa, qb) = (bytes(&a), bytes(&b));
    let (f1a, f1b) = (t.issue(&qa, false).unwrap(), t.issue(&qb, false).unwrap());
    assert_eq!(f1a, f1b); // same centroids, kernel areas, support and attainment
    let s = t.score(&qa, &f1a, &obs(&qa, &f1a)).unwrap();
    assert_eq!(s["status"], "hold");
    assert_eq!(s["reason"], "legacy_issue_without_query_commitment");
    let (fa, fb) = (t.issue(&qa, true).unwrap(), t.issue(&qb, true).unwrap());
    assert_ne!(fa, fb);
    assert!(t.score(&qb, &fa, &obs(&qb, &fa)).is_none()); // even if observer refreshes its hashes
    let mut wrong = obs(&qa, &fa);
    wrong["target_window"] = b["windows"][2].clone();
    assert!(t.score(&qa, &fa, &wrong).is_none()); // even if q & forecast hashes match
    wrong["target_window"] = json!({"kind":"discrete","samples":[[2,7],[4,7]]});
    assert_eq!(
        t.score(&qa, &fa, &wrong).unwrap()["relation"],
        "inside_support"
    );
    wrong["received_at_s"] = json!(3.5); // after the centroid, before the last atom!
    assert_eq!(
        t.score(&qa, &fa, &wrong).unwrap()["reason"],
        "target_window_not_complete_at_receipt"
    );
    wrong["received_at_s"] = json!(6);
    wrong["target_window"] = p(3.);
    assert!(t.score(&qa, &fa, &wrong).is_none());
}
#[test]
fn refuses_rehashed_edited_artifact_whitespace_substitution_and_identity_changes() {
    let t = Temp::new();
    let q = bytes(&q());
    let f = t.issue(&q, true).unwrap();
    let mut forged: Value = serde_json::from_slice(&f).unwrap();
    forged["endpoints_included"] = json!([true, true]);
    let edited = bytes(&forged);
    assert!(t.score(&q, &edited, &obs(&q, &edited)).is_none());
    let mut newline = f.clone();
    newline.push(b'\n');
    assert!(t.score(&q, &newline, &obs(&q, &newline)).is_none());
    let mut changed = q.clone();
    changed.push(b' ');
    assert!(t.score(&changed, &f, &obs(&changed, &f)).is_none());
    for (key, v) in [
        ("query_sha256", json!("0".repeat(64))),
        ("prediction_sha256", json!("0".repeat(64))),
        ("case_id", json!("another-trace")),
        ("signal_unit", json!("V")),
        ("unknown", json!(3)),
    ] {
        let mut o = obs(&q, &f);
        o[key] = v;
        assert!(t.score(&q, &f, &o).is_none());
    }
}
#[test]
fn no_numeric_score_on_unqualified_or_early_packet_and_ties_are_not_implied() {
    let t = Temp::new();
    let mut raw = q();
    for old_ties in [true, false] {
        raw["ordered_ties"] = json!(old_ties);
        let q = bytes(&raw);
        let f = t.issue(&q, true).unwrap();
        for (key, v, why) in [
            (
                "same_trace_qualified",
                json!(false),
                "unqualified_trace_identity",
            ),
            ("clock_qualified", json!(false), "unqualified_delayed_clock"),
            ("hard_band_qualified", json!(false), "unqualified_hard_band"),
            ("target_window", Value::Null, "missing_target_operator"),
            ("received_at_s", Value::Null, "missing_target_receipt"),
            (
                "received_at_s",
                json!(2.875),
                "target_window_not_complete_at_receipt",
            ),
            (
                "received_at_s",
                json!(7.25),
                "target_not_available_at_score",
            ),
        ] {
            let mut o = obs(&q, &f);
            o[key] = v;
            o["observed_band"] = json!({"not":"permitted numerically"});
            let s = t.score(&q, &f, &o).unwrap();
            assert_eq!(s["status"], "hold");
            assert_eq!(s["reason"], why);
            for k in [
                "relation",
                "observed_band_cf",
                "support_cf",
                "endpoints_included",
                "observation_sha256",
            ] {
                assert!(s[k].is_null());
            }
        }
        let mut tie = obs(&q, &f);
        tie["received_at_s"] = json!(3.);
        tie["score_at_s"] = json!(3.);
        assert_eq!(t.score(&q, &f, &tie).unwrap()["status"], "hold");
        tie["ordered_ties"] = json!(true);
        assert_eq!(
            t.score(&q, &f, &tie).unwrap()["status"],
            if old_ties { "scored" } else { "hold" }
        );
    }
}
#[test]
fn as_of_hold_does_not_hash_or_echo_hidden_issuer_numbers_and_target_leak_is_rejected() {
    let t = Temp::new();
    let mut a = q();
    a["received_at_s"][1] = json!(3.);
    a["readings"] = json!({"secret":"do not decode"});
    let b1 = bytes(&a);
    let f1 = t.issue(&b1, true).unwrap();
    a["readings"] = json!([9876, 54321]);
    let b2 = bytes(&a);
    let f2 = t.issue(&b2, true).unwrap();
    assert_eq!(f1, f2);
    let v: Value = serde_json::from_slice(&f1).unwrap();
    assert!(v["query_sha256"].is_null());
    let s = t.score(&b2, &f2, &obs(&b2, &f2)).unwrap();
    assert_eq!(s["status"], "hold");
    assert_eq!(s["reason"], "source_was_not_issued");
    let mut leaking = q();
    leaking["observed_band"] = json!([0, 0]);
    assert!(t.issue(&bytes(&leaking), true).is_none());
    let raw = String::from_utf8(bytes(&q()))
        .unwrap()
        .replace("\"at_s\":3", "\"at_s\":4,\"at_s\":3");
    assert!(t.issue(raw.as_bytes(), true).is_none());
}
#[test]
fn nondyadic_exact_held_input_and_malformed_or_two_encodings() {
    let t = Temp::new();
    let mut a = q();
    // With M=0 the extrapolated latent value is exactly 1/3. No f64 stores this point.
    a["windows"] = json!([p(0.), p(3.), p(4.)]);
    a["readings"] = json!([1., 0.5]);
    a["curvature_cap"] = json!(0);
    a["issue_at_s"] = json!(3.5);
    a["received_at_s"] = json!([0.25, 3.25]);
    let q = bytes(&a);
    let f = t.issue(&q, true).unwrap();
    let mut o = obs(&q, &f);
    o.as_object_mut().unwrap().remove("observed_band");
    o["observed_band_cf"] = json!([[false, ["0", "11"]], [false, ["0", "11"]]]);
    assert_eq!(t.score(&q, &f, &o).unwrap()["relation"], "inside_support");
    o["observed_band"] = json!([0., 0.]);
    assert!(t.score(&q, &f, &o).is_none());
    o.as_object_mut().unwrap().remove("observed_band_cf");
    let lower = 1.0f64 / 3.;
    o["observed_band"] = json!([lower, lower]);
    assert_eq!(t.score(&q, &f, &o).unwrap()["relation"], "below_support");
    let upper = f64::from_bits(lower.to_bits() + 1);
    o["observed_band"] = json!([lower, upper]);
    assert_eq!(t.score(&q, &f, &o).unwrap()["relation"], "overlaps_support");
    o["observed_band"] = json!([upper, lower]);
    assert!(t.score(&q, &f, &o).is_none());
    o.as_object_mut().unwrap().remove("observed_band");
    assert_eq!(t.score(&q, &f, &o).unwrap()["reason"], "missing_hard_band");
    for x in [
        json!([[true, ["0"]], [false, ["1"]]]),
        json!([[false, ["0", "1"]], [false, ["1"]]]),
        json!([]),
    ] {
        o["observed_band_cf"] = x;
        assert!(t.score(&q, &f, &o).is_none());
    }
}
