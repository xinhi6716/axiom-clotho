use serde_json::{json,Value};
use std::{fs,path::PathBuf,process::Command,sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new()->Self {
        let p=std::env::temp_dir().join(format!("clotho-iv-inverse-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();Self(p)
    }
    fn call(&self,q:&Value)->bool {
        fs::write(self.0.join("q"),serde_json::to_vec(q).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0)
            .args(["audit-iv-inverse-series","--input","q","--out","r"]).output().unwrap().status.success()
    }
    fn read(&self)->Value{serde_json::from_slice(&fs::read(self.0.join("r")).unwrap()).unwrap()}
}
impl Drop for Scratch {fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}

fn trace(id:&str,a:f64,bias:f64)->Value {
    let v:Vec<_>=[-2.,-1.,0.,1.,2.].into_iter().map(|j| {
        let x=j*a;let v=j+3.*x+bias;
        json!({"voltage_v":[v,v],"current_a":[x,x]})
    }).collect();
    json!({"id":id,"area_um2":[a,a],"perimeter_um":[12.,12.],"samples":v})
}
fn request()->Value{
    json!({"schema":"clotho.iv-inverse-series-request.v1","branch":"static_out",
        "delta_um":[0.,0.],"rs_ohm":[3.,3.],"densities_a_per_um2":[-1.,1.],
        "traces":[trace("a",2.,0.),trace("b",4.,0.),trace("c",8.,0.)],
        "holdout":{"area_um2":[10.,10.],"perimeter_um":[18.,18.]}})
}

#[test]
fn signed_held_inverse_projection_contains_true_values_without_holdout_labels(){
    let s=Scratch::new();
    let q=request();
    assert!(s.call(&q));
    let r=s.read();
    assert_eq!(r["schema"],"clotho.iv-inverse-series-report.v1");
    assert_eq!(r["disposition"],"outer_compatible");
    assert_eq!(r["expected_rows"],6);
    assert_eq!(r["rows"].as_array().unwrap().len(),6);
    for (i,expected) in [(0,-31.),(1,31.)] {
        let p=&r["holdout_projection"][i];
        assert_eq!(p["status"],"bounded");
        assert_eq!(p["source_brackets"],3);
        let lo=p["voltage_v"][0].as_f64().unwrap();let hi=p["voltage_v"][1].as_f64().unwrap();
        assert!(lo<=expected && expected<=hi);
    }
    assert!(!s.call(&q)); // never overwrite the original prediction
}

#[test]
fn separately_report_incompatibility_and_out_of_support(){
    let mut q=request();
    q["traces"]=json!([trace("a",2.,0.),trace("b",2.,80.)]);
    let no=Scratch::new();
    assert!(no.call(&q));
    let n=no.read();
    assert_eq!(n["disposition"],"excluded");
    assert_eq!(n["contradiction_rows"].as_array().unwrap().len(),1);
    assert_eq!(n["holdout_projection"][0]["status"],"training_excluded");
    q["densities_a_per_um2"]=json!([8.]);
    let h=Scratch::new();
    assert!(h.call(&q));
    let r=h.read();
    assert_eq!(r["disposition"],"hold");
    assert_eq!(r["rows"],json!([]));
    assert_eq!(r["holdout_projection"][0]["voltage_v"],Value::Null);
}

#[test]
fn rejects_missing_training_or_a_labeled_held_geometry_before_write(){
    let s=Scratch::new();
    let mut q=request();
    q["holdout"]["samples"]=q["traces"][1]["samples"].clone();
    assert!(!s.call(&q));
    q=request();
    q["traces"][1]["id"]=q["traces"][0]["id"].clone();
    assert!(!s.call(&q));
    q=request();
    q["traces"][0]["samples"][1]["voltage_v"]=json!([1.,-1.]);
    assert!(!s.call(&q));
    assert!(!s.0.join("r").exists());
}
