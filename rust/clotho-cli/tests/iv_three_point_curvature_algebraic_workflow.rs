use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const BIN: &str = env!("CARGO_BIN_EXE_clotho");
const ISSUE: &str = "issue-iv-three-point-curvature-algebraic";
const SCORE: &str = "score-iv-three-point-curvature-algebraic";

struct Work(PathBuf);
impl Work {
    fn new() -> Self {
        static NUM: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-algebraic-three-{}-{}",
            std::process::id(),
            NUM.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn put(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let p = self.path(name);
        fs::write(&p, contents).unwrap();
        p
    }
    fn body(&self, name: &str, q: &Value) -> PathBuf {
        self.put(name, serde_json::to_vec(q).unwrap())
    }
    fn object(&self, name: &str) -> Value {
        serde_json::from_slice(&fs::read(self.path(name)).unwrap()).unwrap()
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn result(args: &[&str], files: &[(&str, &Path)]) -> Output {
    let mut c = Command::new(BIN);
    c.args(args);
    for (key, name) in files {
        c.arg(key).arg(name);
    }
    c.output().unwrap()
}
fn ok(o: Output) {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
}
fn bad(o: Output, unwritten: &Path) {
    assert!(!o.status.success());
    assert!(!unwritten.exists());
}
fn issue(cmd: &str, q: &Path, out: &Path) -> Output {
    result(&[cmd], &[("--input", q), ("--out", out)])
}
fn score(q: &Path, frozen: &Path, held: &Path, out: &Path) -> Output {
    result(
        &[SCORE],
        &[
            ("--input", q),
            ("--issued", frozen),
            ("--observed", held),
            ("--out", out),
        ],
    )
}
fn example() -> Value {
    json!({"schema":"clotho.iv-three-point-curvature-query.v1","case_id":"near-root",
    "signal_unit":"A","issue_at_s":0.25,"target_at_s":1,"curvature_cap":1,
    "bounds_available_at_s":-3,"independent_bounds_qualified":true,
    "qualified_clock":true,"ordered_ties":false,"exact_points_qualified":true,
    "points":[
      {"event_at_s":-2,"available_at_s":-1.75,"reading":-0.5},
      {"event_at_s":-1,"available_at_s":-0.75,"reading":0},
      {"event_at_s":0,"available_at_s":0.125,"reading":0}
    ]})
}
fn observation(frozen: &Path) -> Value {
    let sha = format!("{:x}", Sha256::digest(fs::read(frozen).unwrap()));
    json!({"schema":"clotho.iv-three-point-curvature-algebraic-observed.v1","case_id":"near-root",
        "signal_unit":"A","target_at_s":1,"issued_sha256":sha,
        "qualified_held_latent_band":true,"available_at_s":1.125,"score_at_s":1.25,
        "ordered_ties":false,"latent_band":[0,0]})
}

#[test]
fn public_native_routes_keep_legacy_hold_and_score_both_sides_of_one_irrational_ulp() {
    let w = Work::new();
    let q = w.body("q.json", &example());
    let f = w.path("frozen.json");
    ok(issue(
        "issue-iv-three-point-curvature",
        &q,
        &w.path("legacy.json"),
    ));
    assert_eq!(
        w.object("legacy.json")["status"],
        "nonrational_exact_endpoint"
    );
    ok(issue(ISSUE, &q, &f));
    let forecast = w.object("frozen.json");
    assert_eq!(forecast["status"], "issued");
    assert_eq!(forecast["endpoints_attained"], json!([true, false]));
    assert_eq!(
        forecast["support_a_sqrt_r"],
        json!([
            {"a_cf":[true,["1"]],"sqrt_sign":0,"radicand_cf":[false,["0"]]},
            {"a_cf":[true,["0","10"]],"sqrt_sign":1,"radicand_cf":[false,["10"]]}
        ])
    );
    let l = f64::from_bits(0x3fed_413c_ccfe_7799);
    let r = f64::from_bits(0x3fed_413c_ccfe_779a);
    let mut o = observation(&f);
    for (i, (band, want)) in [
        ([l, l], "contained_in_support"),
        ([r, r], "above_support"),
        ([l, r], "overlaps_support"),
        ([-1., -1.], "contained_in_support"),
        ([-2., -1.], "overlaps_support"),
        ([-2., -1.25], "below_support"),
    ]
    .iter()
    .enumerate()
    {
        o["latent_band"] = json!(band);
        let name = format!("score{i}.json");
        ok(score(&q, &f, &w.body("held.json", &o), &w.path(&name)));
        let s = w.object(&name);
        assert_eq!(s["status"], "scored");
        assert_eq!(s["relation"], *want);
    }
    let old = fs::read(&f).unwrap();
    assert!(!issue(ISSUE, &q, &f).status.success());
    assert_eq!(fs::read(&f).unwrap(), old);
}

#[test]
fn freeze_binds_source_result_and_observation_even_if_support_does_not_change() {
    let w = Work::new();
    let mut v = example();
    v["points"][0] = json!({"event_at_s":-4,"available_at_s":-3.75,"reading":0});
    let q = w.body("q.json", &v);
    let f = w.path("frozen.json");
    ok(issue(ISSUE, &q, &f));
    let h = w.body("held.json", &observation(&f));
    let pretty = w.put("pretty.json", serde_json::to_vec_pretty(&v).unwrap());
    ok(score(&pretty, &f, &h, &w.path("same_content.json")));
    v["points"][0]["reading"] = json!(0.5);
    let alt = w.body("alt.json", &v);
    ok(issue(ISSUE, &alt, &w.path("alt_issue.json")));
    let a = w.object("frozen.json");
    let b = w.object("alt_issue.json");
    assert_eq!(a["support_a_sqrt_r"], b["support_a_sqrt_r"]);
    assert_eq!(a["endpoints_attained"], b["endpoints_attained"]);
    assert_ne!(a["source_sha256"], b["source_sha256"]);
    bad(
        score(&alt, &f, &h, &w.path("wrong_source.json")),
        &w.path("wrong_source.json"),
    );
    let mut edit = a.clone();
    edit["endpoints_attained"] = json!([false, true]);
    let edited = w.body("edited.json", &edit);
    let changed = w.body("matching_digest_edit.json", &observation(&edited));
    bad(
        score(&q, &edited, &changed, &w.path("edit.json")),
        &w.path("edit.json"),
    );
    let valid = observation(&f);
    for (key, value) in [
        ("case_id", json!("wrong")),
        ("signal_unit", json!("V")),
        ("target_at_s", json!(1.125)),
        ("issued_sha256", json!("not-the-hash")),
    ] {
        let mut other = valid.clone();
        other[key] = value;
        bad(
            score(
                &q,
                &f,
                &w.body("bad_held.json", &other),
                &w.path("rejected.json"),
            ),
            &w.path("rejected.json"),
        );
    }
}

#[test]
fn qualification_and_clock_holds_do_not_consume_opaque_payloads() {
    let w = Work::new();
    let mut v = example();
    let q = w.body("q.json", &v);
    let f = w.path("frozen.json");
    ok(issue(ISSUE, &q, &f));
    let mut o = observation(&f);
    // An observation still in transit cannot be scored even if a supplied
    // target value would otherwise produce a numeric result.
    o["available_at_s"] = json!(1.5);
    ok(score(
        &q,
        &f,
        &w.body("held.json", &o),
        &w.path("late.json"),
    ));
    let late = w.object("late.json");
    assert_eq!(late["status"], "held_not_available_at_score");
    assert!(late["relation"].is_null());
    o["latent_band"] = json!("OPAQUE");
    for (i, raw) in ["-1e-999", "[1e999,2.25]", "{\"not\":[4.2]}"]
        .iter()
        .enumerate()
    {
        let wire = serde_json::to_string(&o)
            .unwrap()
            .replace("\"OPAQUE\"", raw);
        let name = format!("late{i}.json");
        ok(score(&q, &f, &w.put("opaque.json", wire), &w.path(&name)));
        assert_eq!(
            fs::read(w.path(&name)).unwrap(),
            fs::read(w.path("late.json")).unwrap()
        );
    }
    o["available_at_s"] = json!(1);
    o["score_at_s"] = json!(1);
    o["latent_band"] = json!([0, 0]);
    ok(score(
        &q,
        &f,
        &w.body("held.json", &o),
        &w.path("tie_not_proved.json"),
    ));
    assert_eq!(
        w.object("tie_not_proved.json")["status"],
        "held_not_available_at_score"
    );
    o["ordered_ties"] = json!(true);
    ok(score(
        &q,
        &f,
        &w.body("held.json", &o),
        &w.path("tie_proved.json"),
    ));
    assert_eq!(w.object("tie_proved.json")["status"], "scored");
    o["latent_band"] = json!("OPAQUE");
    let wire = serde_json::to_string(&o)
        .unwrap()
        .replace("\"OPAQUE\"", "[0,1e-999]");
    bad(
        score(
            &q,
            &f,
            &w.put("opaque.json", wire),
            &w.path("visible_bad.json"),
        ),
        &w.path("visible_bad.json"),
    );

    v["points"][1]["available_at_s"] = json!(0.5);
    ok(issue(
        ISSUE,
        &w.body("q_late.json", &v),
        &w.path("f_late.json"),
    ));
    let hold = w.object("f_late.json");
    assert_eq!(hold["status"], "point_not_available_at_issue");
    assert!(hold["source_sha256"].is_null() && hold["support_a_sqrt_r"].is_null());
    v["points"][1]["reading"] = json!("OPAQUE");
    let wire = serde_json::to_string(&v)
        .unwrap()
        .replace("\"OPAQUE\"", "1e999");
    let q_late = w.put("q_late_changed.json", wire);
    ok(issue(ISSUE, &q_late, &w.path("f_late_changed.json")));
    assert_eq!(
        fs::read(w.path("f_late_changed.json")).unwrap(),
        fs::read(w.path("f_late.json")).unwrap()
    );
    let held = w.body("held_late.json", &observation(&w.path("f_late.json")));
    ok(score(
        &q_late,
        &w.path("f_late.json"),
        &held,
        &w.path("s_no_issue.json"),
    ));
    assert_eq!(w.object("s_no_issue.json")["status"], "no_issued_support");

    let mut v = example();
    v["latent_band"] = json!([0, 0]);
    bad(
        issue(
            ISSUE,
            &w.body("cheating_query.json", &v),
            &w.path("should_not_issue.json"),
        ),
        &w.path("should_not_issue.json"),
    );
}
