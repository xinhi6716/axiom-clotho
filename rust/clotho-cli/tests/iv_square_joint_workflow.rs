use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{path::{Path,PathBuf},process::{Command,Output}};

struct Temp(PathBuf);
impl Temp{
    fn make()->Self{
        let t=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p=std::env::temp_dir().join(format!("clotho-registered-square-{}-{t}",std::process::id()));
        std::fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp{fn drop(&mut self){let _=std::fs::remove_dir_all(&self.0);}}

const PREDICT:&str="predict-iv-fourth-square-fixed-current-joint";
const SCORE:&str="score-iv-fourth-square-fixed-current-joint";

fn run(dir:&Path,args:&[&str])->Output {
    Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(dir).args(args).output().unwrap()
}
fn write(dir:&Path,p:&str,v:&Value){std::fs::write(dir.join(p),serde_json::to_vec(v).unwrap()).unwrap();}
fn read(dir:&Path,p:&str)->Value {serde_json::from_slice(&std::fs::read(dir.join(p)).unwrap()).unwrap()}

#[test]
fn signed_roster_and_canonical_bytes_are_required_and_same_offset_has_a_real_effect(){
    let dir=Temp::make();let d=&dir.0;
    let q=json!({"schema":"clotho.iv-fourth-square-fixed-current-joint-query.v1","case_id":"one-offset",
        "common_qualified_path":true,"held_side":3,"delta":[0,0.5],
        "targets":[{"id":"a","current_a":9},{"id":"b","current_a":16}],
        "sweeps":[{"side":1,"current_a":[0,32],"voltage_v":[0,32],"interpolate":[true]},
            {"side":2,"current_a":[0,32],"voltage_v":[0,64],"interpolate":[true]},
            {"side":4,"current_a":[0,32],"voltage_v":[0,32],"interpolate":[true]}]});
    write(d,"query",&q);
    let r=run(d,&[PREDICT,"--input","query","--out","issued"]);
    assert!(r.status.success(),"{:?}",r);
    assert_eq!(read(d,"issued")["forecast"]["status"],"registered_for_joint_test");
    let b=std::fs::read(d.join("issued")).unwrap();
    let mut h=json!({"schema":"clotho.iv-fourth-square-fixed-current-joint-observed.v1","prediction_sha256":format!("{:x}",Sha256::digest(&b)),
        "case_id":"one-offset","held_side":3,"common_qualified_path":true,
        "readings":[{"id":"a","current_a":9,"voltage_v":[13,13]},{"id":"b","current_a":16,"voltage_v":[25,25]}]});
    write(d,"held",&h);
    let r=run(d,&[SCORE,"--input","held","--prediction","issued","--out","score"]);
    assert!(r.status.success(),"{:?}",r);
    assert_eq!(read(d,"score")["score"]["relation"],"excluded");
    h["readings"][1]["voltage_v"]=json!([23,24]);
    write(d,"held",&h);
    let r=run(d,&[SCORE,"--input","held","--prediction","issued","--out","witness"]);
    assert!(r.status.success(),"{:?}",r);
    assert_eq!(read(d,"witness")["score"]["witnessed_delta"][0]["lower"],json!([0.0,0.0]));
    h["common_qualified_path"]=json!(false);
    write(d,"held",&h);
    let r=run(d,&[SCORE,"--input","held","--prediction","issued","--out","unqualified"]);
    assert!(r.status.success(),"{:?}",r);
    assert_eq!(read(d,"unqualified")["score"]["relation"],"hold_path");
    h["readings"].as_array_mut().unwrap().swap(0,1);
    write(d,"held",&h);
    let r=run(d,&[SCORE,"--input","held","--prediction","issued","--out","reordered"]);
    assert!(!r.status.success()&&!d.join("reordered").exists());
    h["readings"].as_array_mut().unwrap().swap(0,1);
    let mut forged=read(d,"issued");forged["forecast"]["status"]=json!("edited");
    write(d,"forged",&forged);
    h["prediction_sha256"]=json!(format!("{:x}",Sha256::digest(std::fs::read(d.join("forged")).unwrap())));
    write(d,"held",&h);
    let r=run(d,&[SCORE,"--input","held","--prediction","forged","--out","tampered"]);
    assert!(!r.status.success()&&!d.join("tampered").exists());
    let mut leak=q;leak["held_voltage_v"]=json!([13,25]);write(d,"leak",&leak);
    let r=run(d,&[PREDICT,"--input","leak","--out","leaked"]);
    assert!(!r.status.success()&&!d.join("leaked").exists());
    let original=std::fs::read_to_string(d.join("query")).unwrap();
    let ambiguous=original.replacen("\"held_side\":3", "\"held_side\":4,\"held_side\":3",1);
    assert_ne!(ambiguous,original);
    std::fs::write(d.join("duplicate"),ambiguous).unwrap();
    let r=run(d,&[PREDICT,"--input","duplicate","--out","duplicate_output"]);
    assert!(!r.status.success()&&!d.join("duplicate_output").exists());
}
