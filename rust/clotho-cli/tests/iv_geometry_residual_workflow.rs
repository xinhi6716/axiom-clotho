use serde_json::{json,Value};
use std::{fs,path::PathBuf,process::Command,sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new()->Self{
        let p=std::env::temp_dir().join(format!("clotho-midpoint-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();Self(p)
    }
    fn json(&self,name:&str,v:Value){fs::write(self.0.join(name),serde_json::to_vec(&v).unwrap()).unwrap();}
    fn read(&self,name:&str)->Value{serde_json::from_slice(&fs::read(self.0.join(name)).unwrap()).unwrap()}
    fn call(&self,args:&[&str])->bool {
        Command::new(env!("CARGO_BIN_EXE_clotho")).args(args).current_dir(&self.0).output().unwrap().status.success()
    }
}
impl Drop for Scratch{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
const FIT:&str="fit-iv-geometry-residual";
const PREDICT:&str="predict-iv-geometry-residual";
const SCORE:&str="score-iv-geometry-residual";

fn train()->Value{
    json!({"schema_version":1,"branches":["up","up","up","down","down"],"low_diameter":1.0,"high_diameter":4.0,
        "low_a":[4e-6,1e-6,4e-6,-2e-6,-2e-6],"high_a":[4e-6,16e-6,4e-6,-8e-6,4e-6]})
}

#[test]
fn deployment_reads_coefficients_without_training_or_endpoint_labels() {
    let s=Scratch::new();
    s.json("train",train());
    assert!(s.call(&[FIT,"--input","train","--out","model"]));
    let m=s.read("model");
    for k in ["low_a","high_a","low_diameter","high_diameter","observed","training_rows"]{
        assert!(m.get(k).is_none());
    }
    assert_eq!(m["coefficients"][4],json!({"kind":"fallback","current_a":1e-6}));
    fs::remove_file(s.0.join("train")).unwrap();
    s.json("query",json!({"schema_version":1,"diameter":8.0}));
    assert!(s.call(&[PREDICT,"--artifact","model","--input","query","--out","prediction"]));
    let p=s.read("prediction");
    assert_eq!(p["arms"][1]["name"],"raw");
    assert_eq!(p["arms"][2]["name"],"smooth");
    let raw=p["arms"][1]["current_a"].clone();
    let smooth=p["arms"][2]["current_a"].clone();
    assert!(raw[1].as_f64().unwrap()>32e-6 && smooth[1].as_f64().unwrap()<32e-6);
    assert!(smooth[3].as_f64().unwrap()<0.0);
    let score=|prediction|json!({"schema_version":1,"branches":p["branches"],"prediction":prediction,
        "observed":[4e-6,64e-6,4e-6,-16e-6,null],"threshold_a":32e-6});
    s.json("rawscore",score(raw));s.json("smoothscore",score(smooth));
    assert!(s.call(&[SCORE,"--input","rawscore","--out","r"]));
    assert!(s.call(&[SCORE,"--input","smoothscore","--out","v"]));
    assert_eq!(s.read("r")["pairs"][0]["status"],"same_hit");
    assert_eq!(s.read("r")["pairs"][1]["status"],"hold");
    assert_eq!(s.read("v")["pairs"][0]["status"],"miss");
    assert_eq!(s.read("v")["counts"]["declared"],2);
    assert_eq!(s.read("v")["counts"]["evaluable_observed_hits"],1);
}

#[test]
fn rejects_malformed_saved_artifact_and_outcome_bearing_prediction_query() {
    let s=Scratch::new();s.json("train",train());
    assert!(s.call(&[FIT,"--input","train","--out","model"]));
    let mut tampered=s.read("model");
    tampered["coefficients"][0]["clipped"]=json!(true);
    s.json("bad_model",tampered);
    s.json("query",json!({"schema_version":1,"diameter":8.0}));
    assert!(!s.call(&[PREDICT,"--artifact","bad_model","--input","query","--out","unsafe"]));
    assert!(!s.0.join("unsafe").exists());
    let mut wrong_arm=s.read("model");
    wrong_arm["coefficients"][0]["smooth_exponent"]=json!(2.0);
    s.json("wrong_arm",wrong_arm);
    assert!(!s.call(&[PREDICT,"--artifact","wrong_arm","--input","query","--out","unsafe"]));
    assert!(!s.0.join("unsafe").exists());
    s.json("labeled",json!({"schema_version":1,"diameter":8.0,"observed":[1.0]}));
    assert!(!s.call(&[PREDICT,"--artifact","model","--input","labeled","--out","unsafe"]));
    assert!(!s.0.join("unsafe").exists());
    assert!(!s.call(&[FIT,"--input","train","--out","model"]));
}
