use serde_json::{json,Value};
use std::{fs,path::PathBuf,process::Command,sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new()->Self {
        let dir=std::env::temp_dir().join(format!("clotho-factorial-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&dir).unwrap();Self(dir)
    }
    fn put(&self,n:&str,v:&Value){fs::write(self.0.join(n),serde_json::to_vec(v).unwrap()).unwrap();}
    fn get(&self,n:&str)->Value{serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()}
    fn call(&self,args:&[&str])->bool {
        Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0).args(args).output().unwrap().status.success()
    }
}
impl Drop for Scratch { fn drop(&mut self){let _=fs::remove_dir_all(&self.0);} }

fn request()->Value{
    json!({"schema":"clotho.iv-factorial-predict-request.v1","held_cell":3,
        "design":{"areas_um2":[84.,100.],"perimeters_um":[40.,50.],"area_tol_um2":0.125,"perimeter_tol_um":0.25},
        "cells":[{"corner":3,"area_um2":100.,"perimeter_um":50.},{"corner":1,"area_um2":84.,"perimeter_um":50.},
                 {"corner":2,"area_um2":100.,"perimeter_um":40.},{"corner":0,"area_um2":84.,"perimeter_um":40.}],
        "knots":[{"branch":"u","voltage_v":0.1,"currents_a":[1.,3.,6.,null],"errors_a":[0.125,0.25,0.5,null]},
                 {"branch":"u","voltage_v":0.2,"currents_a":[-2.,-4.,-8.,null],"errors_a":[0.,0.,0.,null]}]})
}

#[test]
fn predicts_signed_curve_and_conditional_errors_without_held_answers(){
    let s=Scratch::new();s.put("q",&request());
    assert!(s.call(&["predict-iv-factorial-corner","--input","q","--out","p"]));
    let p=s.get("p");
    assert_eq!(p["schema"],"clotho.iv-factorial-prediction.v1");
    assert_eq!(p["held_cell"],3);
    let k=&p["knots"][0];
    assert_eq!(k["additive"],json!({"center_a":8.,"radius_a":0.875}));
    assert_eq!(k["area_only"],json!({"center_a":6.,"radius_a":0.5}));
    assert_eq!(k["perimeter_only"],json!({"center_a":3.,"radius_a":0.25}));
    assert_eq!(p["knots"][1]["additive"]["center_a"],-10.);
}

#[test]
fn refuses_modified_geometry_labels_or_held_twin_current_before_write(){
    let s=Scratch::new();
    let mut q=request();
    q["cells"][1]["corner"]=json!(2);
    s.put("q",&q);
    assert!(!s.call(&["predict-iv-factorial-corner","--input","q","--out","p"]));
    q=request();q["knots"][0]["currents_a"][3]=json!(8.);
    s.put("q",&q);
    assert!(!s.call(&["predict-iv-factorial-corner","--input","q","--out","p"]));
    assert!(!s.0.join("p").exists());
}

#[test]
fn score_pairs_exact_held_knots_and_treats_touch_as_compatibility() {
    let s=Scratch::new();s.put("q",&request());
    assert!(s.call(&["predict-iv-factorial-corner","--input","q","--out","p"]));
    let o=json!({"schema":"clotho.iv-factorial-observed.v1","held_cell":3,
        "knots":[{"branch":"u","voltage_v":0.1,"observed":{"center_a":9.0,"radius_a":0.125}},
                 {"branch":"u","voltage_v":0.2,"observed":{"center_a":-10.5,"radius_a":0.25}}]});
    s.put("o",&o);
    let call=|dest|s.call(&["score-iv-factorial-corner","--prediction","p","--input","o","--out",dest]);
    assert!(call("s"));
    let issued=s.get("s");
    assert_eq!(issued["paired_knots"],2);
    assert_eq!(issued["knots"][0]["additive"],"overlap_or_touch");
    assert_eq!(issued["knots"][0]["area_only"],"observed_above");
    assert_eq!(issued["knots"][1]["additive"],"observed_below");
    let mut bad=o.clone();bad["knots"][0]["voltage_v"]=json!(0.10000000000000002);s.put("o",&bad);
    assert!(!call("bad"));
    bad=o.clone();bad["held_cell"]=json!(2);s.put("o",&bad);assert!(!call("bad"));
    bad=o;bad["knots"][1]["observed"]["radius_a"]=json!(-0.25);s.put("o",&bad);assert!(!call("bad"));
    assert!(!s.0.join("bad").exists());
}
