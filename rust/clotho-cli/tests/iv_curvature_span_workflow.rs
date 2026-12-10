//! Native black-box check: a label-free schedule must select a span whose
//! guaranteed width equals the later exact signed-error forecast when applied.
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "clotho-curvature-span-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
    fn run(&self, verb: &str, input: &Value, file: &str) -> Option<Value> {
        let q = self.0.join(format!("{file}.in"));
        let out = self.0.join(format!("{file}.out"));
        fs::write(&q, serde_json::to_vec(input).unwrap()).unwrap();
        let status = Command::new(env!("CARGO_BIN_EXE_clotho"))
            .arg(verb)
            .arg("--input")
            .arg(q)
            .arg("--out")
            .arg(&out)
            .output()
            .unwrap();
        if !status.status.success() {
            assert!(!out.exists());
            return None;
        }
        Some(serde_json::from_slice(&fs::read(out).unwrap()).unwrap())
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn design() -> Value {
    json!({
        "schema":"clotho.iv-curvature-span-design.v1",
        "signal_unit":"A", "design_at_s":-2, "issue_at_s":0.125, "target_at_s":0.25,
        "recent_event_s":0, "recent_receipt_by_s":0, "recent_error":[-0.0625,0.0625],
        "curvature_cap":1, "bounds_available_at_s":-3,
        "independent_bounds_and_receipt_guarantees_qualified":true,
        "fixed_baseline":"short", "candidates":[
            {"id":"short","earlier_event_s":-0.25,"earlier_receipt_by_s":-0.25,"earlier_error":[-0.0625,0.0625]},
            {"id":"middle","earlier_event_s":-0.50,"earlier_receipt_by_s":-0.50,"earlier_error":[-0.0625,0.0625]},
            {"id":"long","earlier_event_s":-1,"earlier_receipt_by_s":-1,"earlier_error":[-0.0625,0.0625]}
        ]
    })
}

#[test]
fn two_read_span_choice_rejects_at_deadline_and_future_values() {
    let dir = Scratch::new();
    let mut q = design();
    let nominal = dir.run("plan-iv-curvature-span", &q, "nominal").unwrap();
    assert_eq!(nominal["selected"], "middle");
    assert_eq!(
        nominal["rows"][1]["timely_width_cf"],
        json!(["0", "10", "11", "10"])
    ); // 7/16
    assert_eq!(nominal["strict_gain_over_fixed"], true);

    let readings = json!({
        "schema":"clotho.iv-two-point-curvature-query.v1",
        "case_id":"span-middle", "signal_unit":"A",
        "issue_at_s":0.125, "target_at_s":0.25,
        "curvature_cap":1, "bounds_available_at_s":-3,
        "independent_bounds_qualified":true, "qualified_clock":true, "ordered_ties":true,
        "points":[
            {"event_at_s":-0.50,"available_at_s":-0.50,"reading":0.75,"error":[-0.0625,0.0625]},
            {"event_at_s":0,"available_at_s":0,"reading":1,"error":[-0.0625,0.0625]}
        ]
    });
    let natural = dir
        .run("issue-iv-two-point-curvature", &readings, "issued")
        .unwrap();
    assert_eq!(natural["status"], "issued");
    assert_eq!(
        natural["width_cf"][1],
        nominal["rows"][1]["timely_width_cf"]
    );

    // The identical physical span is worse if its worst receipt reaches issue.
    q["candidates"][1]["earlier_receipt_by_s"] = json!(0.125);
    let delayed = dir.run("plan-iv-curvature-span", &q, "delayed").unwrap();
    assert_eq!(delayed["selected"], "long");
    assert_eq!(delayed["rows"][1]["timely_width_cf"], Value::Null);
    assert_eq!(delayed["strict_gain_over_fixed"], false);

    // It is a registered operator list, not an input to rank on readings/outcomes.
    q["candidates"][1]["reading"] = json!(0.1);
    assert!(dir.run("plan-iv-curvature-span", &q, "injected").is_none());
}

#[test]
fn calibration_replays_equal_nominal_error_on_one_held_roster() {
    let dir = Scratch::new();
    let pair = |id: &str, required: usize, endpoint: usize| {
        json!({
            "owner":id,"episode":"a","base_rate":0,"required_rate":required,
            "right_band":[0,0],"observed_right":endpoint
        })
    };
    let mut rows = vec![];
    let mut roster = vec![];
    for k in 1..=19 {
        let n = format!("c{k}");
        rows.push(pair(&n, k, 1));
        roster.push(json!([n, "a"]));
    }
    let mut q = json!({
        "schema":"clotho.iv-owner-calibration-comparison-query.v1",
        "spec":{"protocol_id":"frozen", "rate_scale":1, "endpoint_scale":1,
            "coverage":[9,10], "available_at":0, "evidence_qualified":true},
        "design_owners":["upstream-design"],"calibration_roster":roster,
        "held_owners":["left","right"],"episodes":rows,"rate_error_share":[1,2],
        "held_roster":[["left","a"],["right","a"]],"held_labels_qualified":true,
        "held_episodes":[pair("left",19,1),pair("right",1,2)]
    });
    let x = dir
        .run("compare-iv-owner-calibration", &q, "paired")
        .unwrap();
    assert_eq!(x["ranks"], json!([18, 19, 19]));
    assert_eq!(x["held"]["covered"], json!([1, 1]));
    assert_eq!(x["held"]["cells"], json!([0, 1, 1, 0]));
    q["held_episodes"].as_array_mut().unwrap().pop();
    assert!(dir
        .run("compare-iv-owner-calibration", &q, "omitted_owner")
        .is_none());
}
