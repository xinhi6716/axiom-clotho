use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::{Path,PathBuf},process::Command,sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp{
    fn new()->Self{
        let n=NEXT.fetch_add(1,Ordering::Relaxed);
        let t=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p=std::env::temp_dir().join(format!("clotho-square-next-{}-{t}-{n}",std::process::id()));
        fs::create_dir(&p).unwrap();Self(p)
    }
    fn path(&self)->&Path{&self.0}
}
impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}

fn write(p:&Path,v:&Value){fs::write(p,serde_json::to_vec(v).unwrap()).unwrap();}
fn call(args:&[&str])->std::process::Output{Command::new(env!("CARGO_BIN_EXE_clotho")).args(args).output().unwrap()}
fn text(p:&Path)->&str{p.to_str().unwrap()}

#[test]
fn relative_bridge_plan_is_center_free_and_delayed_observation_is_bound_to_the_issue(){
    let t=Temp::new();
    let query=t.path().join("query");
    let issue=t.path().join("issue");
    let observed=t.path().join("observed");
    let scored=t.path().join("scored");
    let mut q=json!({"schema":"clotho.iv-square-preheld-bridge-query.v1","case_id":"case",
        "config":{"sides":[1,2,3,4,5],"actual_density":1,"has_reference":false,"qualified":true,
        "edges":[{"from":0,"to":1,"voltage_v":[0,0]},{"from":1,"to":2,"voltage_v":[0,0]},
                 {"from":3,"to":4,"voltage_v":[0,0]}],
        "candidates":[{"id":"looser","from":0,"to":4,"max_width_v":2,"qualified":true},
                      {"id":"best","from":2,"to":3,"max_width_v":1,"qualified":true}]}});
    q["config"]["candidates"][1]["future_center_v"]=json!(2);
    write(&query,&q);
    let args=["predict-iv-square-preheld-bridge","--input",text(&query),"--out",text(&issue)];
    assert!(!call(&args).status.success()&&!issue.exists());
    q["config"]["candidates"][1].as_object_mut().unwrap().remove("future_center_v");
    write(&query,&q);
    let out=call(&args);
    assert!(out.status.success(), "{:?}",out);
    let bytes=fs::read(&issue).unwrap();
    let issuing:Value=serde_json::from_slice(&bytes).unwrap();
    assert_eq!(issuing["forecast"]["selected_id"],"best");
    let mut h=json!({"schema":"clotho.iv-square-preheld-bridge-observed.v1","case_id":"case","qualified":true,
        "prediction_sha256":format!("{:x}",Sha256::digest(&bytes)),
        "observation":{"sides":[1,2,3,4,5],"actual_density":1,"bridge_id":"looser","difference_v":[2,3],"contrast_v":[-7,-7]}});
    write(&observed,&h);
    let score=["score-iv-square-preheld-bridge","--prediction",text(&issue),"--input",text(&observed),"--out",text(&scored)];
    assert!(!call(&score).status.success()&&!scored.exists());
    h["observation"]["bridge_id"]=json!("best");write(&observed,&h);
    let out=call(&score);
    assert!(out.status.success(), "{:?}",out);
    let v:Value=serde_json::from_slice(&fs::read(&scored).unwrap()).unwrap();
    assert_eq!(v["score"]["relation"],"intersects_support");
    assert!(!call(&score).status.success());
}

#[test]
fn shared_short_retains_the_hole_and_refuses_another_frequency(){
    let t=Temp::new();
    let q=t.path().join("q");let i=t.path().join("i");let h=t.path().join("h");let o=t.path().join("o");
    write(&q,&json!({"schema":"clotho.iv-square-short-finite-query.v1","case_id":"short","config":{
        "source_sides":[1,2,4],"source_measured":[12,25,38],"short_prior":[51,103],
        "calibrations":[{"side":3,"band":[32.984375,33.015625]}],"held_sides":[5],"frequency_hz":1000,
        "qualified_real_common_plane":true}}));
    let out=call(&["predict-iv-square-short-finite","--input",text(&q),"--out",text(&i)]);
    assert!(out.status.success(),"{:?}",out);
    let issued=fs::read(&i).unwrap();
    let mut obs=json!({"schema":"clotho.iv-square-short-finite-observed.v1","case_id":"short",
        "qualified":true,"prediction_sha256":format!("{:x}",Sha256::digest(&issued)),
        "observation":{"frequency_hz":999,"held_sides":[5],"bands":[[41.125,41.125]]}});
    write(&h,&obs);
    let cmd=["score-iv-square-short-finite","--prediction",text(&i),"--input",text(&h),"--out",text(&o)];
    assert!(!call(&cmd).status.success()&&!o.exists());
    obs["observation"]["frequency_hz"]=json!(1000);write(&h,&obs);
    let out=call(&cmd);
    assert!(out.status.success(),"{:?}",out);
    let v:Value=serde_json::from_slice(&fs::read(&o).unwrap()).unwrap();
    assert_eq!(v["score"]["relation"],"outside_support");
}
