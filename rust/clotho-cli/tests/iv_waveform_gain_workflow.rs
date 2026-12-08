use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command, sync::atomic::{AtomicUsize,Ordering}};

static SEQ:AtomicUsize = AtomicUsize::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("clotho-gain-{}-{}",std::process::id(),SEQ.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn call(&self, input:Value, name:&str) -> Option<Value> {
        fs::write(self.0.join("input"),serde_json::to_vec(&input).unwrap()).unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0)
            .args(["iv-waveform-gain","--input","input","--output",name]).output().unwrap();
        if !o.status.success() { return None; }
        Some(serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap())
    }
}
impl Drop for Scratch { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

fn row(branch:&str, ordinal:u64, anchor:f64, band:Option<[f64;2]>) -> Value {
    json!({"branch":branch,"ordinal":ordinal,"anchor_a":anchor,
        "band":band.map(|b| json!({"lower_a":b[0],"upper_a":b[1]}))})
}
fn case(id:&str, group:&str, rows:Vec<Value>) -> Value {
    json!({"case_id":id,"group_id":group,"prior_lower":1.0,"prior_upper":3.0,"rows":rows})
}
fn q(cases:Vec<Value>) -> Value { json!({"schema_version":1,"cases":cases}) }

#[test]
fn exact_cross_branch_witness_separates_same_endpoint_from_full_signed_waveform() {
    let p = Scratch::new();
    let r = p.call(q(vec![case("a","g",vec![
        row("up",1,2.0,Some([3.0,5.0])), row("up",2,8.0,Some([15.0,16.0])),
        row("down",1,-2.0,Some([-5.0,-3.0])), row("down",2,-8.0,Some([-18.0,-17.0])),
    ])]), "checked").unwrap();
    let x=&r["cases"][0];
    assert_eq!(x["status"],"feasible_per_branch_only");
    assert_eq!(x["shared"]["kind"],"disjoint");
    assert_eq!(x["shared"]["lower"],json!({"numerator":17.0,"denominator":8.0,
        "source":{"kind":"knot","knot":{"branch":"down","ordinal":2}}}));
    assert_eq!(x["shared"]["upper"],json!({"numerator":16.0,"denominator":8.0,
        "source":{"kind":"knot","knot":{"branch":"up","ordinal":2}}}));
    assert_eq!(x["per_knot_conflicts"],0);
    assert_eq!(r["macro_fractions"]["feasible_per_branch_only"],1.0);
}

#[test]
fn partial_and_hard_contradiction_are_not_compatible_and_groups_include_hold() {
    let p = Scratch::new();
    let cases = vec![
        case("a","x",vec![row("z",14,0.0,Some([-1.0,1.0])),row("z",15,1.0,None)]),
        case("b","x",vec![row("z",1,1.0,Some([2.0,2.0])),row("w",2,-1.0,Some([-2.0,-2.0]))]),
        case("c","y",vec![row("z",0,-1.0,Some([0.0,2.0])),row("w",3,5.0,None)]),
    ];
    let v=p.call(q(cases), "result").unwrap();
    assert_eq!(v["cases"][0]["status"],"hold_missing");
    assert_eq!(v["cases"][0]["support"][0],json!({"branch":"z","expected_knots":2,"observed_knots":1,
        "missing_knots":1,"zero_anchor_knots":1,"nonzero_anchor_knots":0}));
    assert_eq!(v["cases"][1]["status"],"feasible_shared");
    assert_eq!(v["cases"][2]["status"],"infeasible_even_independent");
    assert_eq!(v["cases"][2]["per_knot_conflicts"],1);
    assert_eq!(v["cases"][2]["first_per_knot_conflict"]["intersection"]["kind"],"impossible_knot");
    assert_eq!(v["macro_fractions"]["hold_missing"],0.25);
    assert_eq!(v["macro_fractions"]["feasible_shared"],0.25);
    assert_eq!(v["macro_fractions"]["infeasible_even_independent"],0.5);
}

#[test]
fn malformed_or_duplicate_input_does_not_publish_or_overwrite() {
    let p = Scratch::new();
    let a = case("a","x",vec![row("b",1,2.0,Some([2.0,2.0]))]);
    let mut unknown = a.clone();
    unknown["rows"][0]["interpolate"] = json!(true);
    let mut reversed = a.clone(); reversed["prior_lower"] = json!(4.0);
    let mut invalid = a.clone(); invalid["rows"][0]["band"]["lower_a"] = json!(3.0);
    let mut duplicate_knot = a.clone();
    duplicate_knot["rows"].as_array_mut().unwrap().push(a["rows"][0].clone());
    for bad in [q(vec![a.clone(),a.clone()]),q(vec![unknown]),q(vec![reversed]),q(vec![invalid]),q(vec![duplicate_knot])] {
        assert!(p.call(bad,"new").is_none());
        assert!(!p.0.join("new").exists());
    }
    assert!(p.call(q(vec![a.clone()]),"new").is_some());
    let bytes=fs::read(p.0.join("new")).unwrap();
    assert!(p.call(q(vec![a]),"new").is_none());
    assert_eq!(fs::read(p.0.join("new")).unwrap(),bytes);
}
