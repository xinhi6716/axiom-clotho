use serde_json::{json,Value};
use std::{fs,path::PathBuf,process::Command,sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new()->Self {
        let dir=std::env::temp_dir().join(format!("clotho-geometry-families-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn call(&self,q:&Value)->bool {
        fs::write(self.0.join("q"),serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0)
            .args(["compare-iv-geometry-families","--input","q","--out","r"])
            .output().unwrap().status.success()
    }
    fn read(&self)->Value { serde_json::from_slice(&fs::read(self.0.join("r")).unwrap()).unwrap() }
}
impl Drop for Scratch { fn drop(&mut self) { let _=fs::remove_dir_all(&self.0); } }

fn query(d:f64)->Value {
    json!({"schema":"clotho.iv-geometry-families-request.v1","low_diameter_um":1.0,
        "high_diameter_um":2.0,"query_diameter_um":d,
        "knots":[{"branch":"up","voltage_v":0.1,"low_a":1.0,"high_a":3.0},
                 {"branch":"up","voltage_v":0.2,"low_a":2.0,"high_a":6.0},
                 {"branch":"back","voltage_v":0.1,"low_a":-1.0,"high_a":2.0}]})
}

#[test]
fn comparison_separates_signed_predictions_from_inapplicability() {
    let s=Scratch::new();
    assert!(s.call(&query(4.0)));
    let out=s.read();
    assert_eq!(out["schema"],"clotho.iv-geometry-families-report.v1");
    for (index,factor) in [(0,1.),(1,2.)] {
        let k=&out["knots"][index];
        assert!((k["power_a"].as_f64().unwrap()-factor*9.).abs()<1e-12);
        assert!((k["periarea_a"].as_f64().unwrap()-factor*10.).abs()<1e-12);
        assert_eq!(k["affine_a"],Value::Null);
    }
    assert_eq!(out["knots"][2]["p1_a"],Value::Null);
    assert_eq!(out["knots"][2]["periarea_a"],Value::Null);
    assert!(out.get("crossing").is_none());
    assert!(!s.call(&query(1.5))); // no overwrite
    let inside=Scratch::new();
    assert!(inside.call(&query(2.)));
    assert_eq!(inside.read()["knots"][2]["affine_a"],2.0);
}

#[test]
fn rejects_outcome_and_misaligned_grids_before_writing() {
    let s=Scratch::new();
    let mut q=query(2.);
    q["knots"][0]["observed_a"]=json!(7.0);
    assert!(!s.call(&q));
    q=query(2.);
    q["knots"][1]["voltage_v"]=q["knots"][0]["voltage_v"].clone();
    assert!(!s.call(&q));
    assert!(!s.0.join("r").exists());
}

#[test]
fn endpoint_disagreement_and_unknown_have_distinct_reports() {
    let s=Scratch::new();
    let mut q=query(4.);
    q["crossing"]=json!({"threshold_a":9.5,"arms":["power","periarea","affine"]});
    assert!(s.call(&q));
    let c=s.read();
    let a=&c["crossing"]["branches"][0];
    assert_eq!(a["result"]["kind"],"disagreement");
    assert_eq!(a["arms"][0]["endpoint"],json!({"kind":"hit","ordinal":1}));
    assert_eq!(a["arms"][1]["endpoint"],json!({"kind":"hit","ordinal":0}));
    assert_eq!(a["arms"][2]["endpoint"],json!({"kind":"hold"}));
    assert_eq!(c["crossing"]["branches"][1]["result"]["kind"],"unresolved");

    let s=Scratch::new();
    q["crossing"]=json!({"threshold_a":8.,"arms":["power","periarea"]});
    assert!(s.call(&q));
    assert_eq!(s.read()["crossing"]["branches"][0]["result"],
        json!({"kind":"agreement","endpoint":{"kind":"hit","ordinal":0}}));
    let s=Scratch::new();
    q["crossing"]=json!({"threshold_a":9.5,"arms":["power","power"]});
    assert!(!s.call(&q));
    assert!(!s.0.join("r").exists());
}
