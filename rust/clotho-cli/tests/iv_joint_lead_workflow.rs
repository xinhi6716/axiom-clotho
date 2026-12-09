use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::{Path,PathBuf},process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp{
    fn new()->Self{
        let n=NEXT.fetch_add(1,Ordering::Relaxed);
        let t=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p=std::env::temp_dir().join(format!("clotho-joint-lead-{}-{t}-{n}",std::process::id()));
        fs::create_dir(&p).unwrap();Self(p)
    }
}
impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn run(d:&Path,cmd:&str,args:&[&str])->Output{
    Command::new(env!("CARGO_BIN_EXE_clotho")).arg(cmd).args(args).current_dir(d).output().unwrap()
}
fn put(d:&Path,p:&str,v:&Value){fs::write(d.join(p),serde_json::to_vec(v).unwrap()).unwrap();}
fn get(d:&Path,p:&str)->Value{serde_json::from_slice(&fs::read(d.join(p)).unwrap()).unwrap()}
fn fingerprint(d:&Path)->String{format!("{:x}",Sha256::digest(fs::read(d.join("p")).unwrap()))}
fn ok(o:Output){assert!(o.status.success(),"{:?}",o);}
fn schema(stem:&str,suffix:&str)->String{format!("clotho.iv-joint-lead-{stem}-{suffix}.v1")}
fn plane()->Value{json!({"cohort_id":"A","plane_id":"electrode","state_id":"s1","branch_id":"outward"})}
fn issue(d:&Path,stem:&str,config:Value)->Output{
    put(d,"q",&json!({"schema":schema(stem,"query"),"case_id":"case","plane":plane(),"config":config}));
    run(d,&format!("prepare-iv-joint-lead-{stem}"),&["--input","q","--out","p"])
}
fn score(d:&Path,stem:&str,h:&Value,out:&str)->Output{
    put(d,"h",h);
    run(d,&format!("score-iv-joint-lead-{stem}"),&["--input","h","--prediction","p","--out",out])
}
fn obs(d:&Path,stem:&str,x:Value)->Value{
    json!({"schema":schema(stem,"observed"),"case_id":"case","plane":plane(),"prediction_sha256":fingerprint(d),"qualified":true,"observation":x})
}
fn sweeps()->Vec<Value>{
    (1..=3).map(|side|json!({"side":side,"current_a":[0,1],"port_v":[0,1],"slope_bounds":[[0.5,1.5]]})).collect()
}
#[test]
fn pair_input_is_label_free_and_matches_one_trajectory(){
    let t=Temp::new();let d=&t.0;
    let mut cfg=json!({"sweeps":sweeps(),"held_side":4,"port_v":[0.375,0.625],"r_ohm":0,"k_v_per_a3":0,
        "qualified_current_a":[-2,2],"qualified":true});
    cfg["current_a"]=json!([0.375,0.625]);
    assert!(!issue(d,"pair",cfg.clone()).status.success());
    assert!(!d.join("p").exists());
    cfg.as_object_mut().unwrap().remove("current_a");
    ok(issue(d,"pair",cfg));
    let mut h=obs(d,"pair",json!({"held_side":4,"port_v":[0.375,0.625],"current_a":[0.375,0.625]}));
    h["plane"]["state_id"]=json!("wrong");
    assert!(!score(d,"pair",&h,"wrong").status.success()&&!d.join("wrong").exists());
    h["plane"]=plane();
    ok(score(d,"pair",&h,"ok"));
    assert_eq!(get(d,"ok")["score"]["status"],"compatible");
    h["observation"]["current_a"]=json!([0.125,1.5]);
    ok(score(d,"pair",&h,"mixed"));
    assert_eq!(get(d,"mixed")["score"]["status"],"marginal_pass_joint_fail");
    assert!(!score(d,"pair",&h,"ok").status.success());
}
#[test]
fn fixture_controls_and_source_secants_intersect_exactly(){
    let t=Temp::new();let d=&t.0;
    let c=json!({"r_ohm":[0,2],"k_v_per_a3":[0,1],"qualified":true,
        "controls":[{"kind":"parallel","id":"array","side":1,"copies":2,"current_a":[1,1],"voltage_v":[1,1],"qualified":true},
        {"kind":"metal_short","id":"short","current_a":[1,1],"voltage_v":[1,1],"qualified":true}]});
    ok(issue(d,"fixture",c.clone()));
    let h=obs(d,"fixture",json!({"current_a":[2,2],"voltage_v":[2,2]}));
    ok(score(d,"fixture",&h,"drop"));
    assert_eq!(get(d,"drop")["score"]["relation"],"intersects_support");
    fs::remove_file(d.join("p")).unwrap();
    ok(issue(d,"secants",json!({"r_ohm":[0,2],"k_v_per_a3":[0,1],"qualified":true,"fixture":c,
        "edges":[{"port_v":[0,2],"current_a":[0,1],"increasing_local":true,"slope_bounds":[1,1]}]})));
    let mut h=obs(d,"secants",json!({"r_ohm":1,"k_v_per_a3":0}));
    ok(score(d,"secants",&h,"candidate"));
    assert_eq!(get(d,"candidate")["score"]["relation"],"intersects_support");
    h["observation"]=json!({"r_ohm":0,"k_v_per_a3":1});
    ok(score(d,"secants",&h,"negative"));
    assert_eq!(get(d,"negative")["score"]["relation"],"outside_support");
}

#[test]
fn outer_does_not_confuse_a_surviving_rational_point_with_a_binary_witness(){
    let t=Temp::new();let d=&t.0;
    let roster=(1..=3).map(|side|json!({"side":side,"current_a":[-1,1],"port_v":[-2,2],"slope_bounds":[[1,1]]})).collect::<Vec<_>>();
    // For this frozen acquisition and exact held pair, the only feasible lead
    // is r=1/3 and k=2/3, neither representable as binary64.
    ok(issue(d,"outer",json!({"sweeps":roster,"held_side":4,"port_v":[0.34375,0.75],"r_ohm":[0,1],
        "k_v_per_a3":[0,1],"qualified":true,"split_budget":32,"witness_candidate":{
            "r_ohm":1.0/3.0,"k_v_per_a3":2.0/3.0,"qualified_current_a":[-1,1]}})));
    let h=obs(d,"outer",json!({"held_side":4,"port_v":[0.34375,0.75],"current_a":[0.25,0.5]}));
    ok(score(d,"outer",&h,"rational"));
    let v=get(d,"rational");
    assert_eq!(v["score"]["status"],"hold");
    assert!(v["score"]["exact_candidate"].is_null());
}

#[test]
fn exact_candidate_can_certify_an_outer_result_but_needs_qualification(){
    let t=Temp::new();let d=&t.0;
    ok(issue(d,"outer",json!({"sweeps":sweeps(),"held_side":4,"port_v":[0.375,0.625],"r_ohm":[0,0.0625],
        "k_v_per_a3":[0,0.0625],"qualified":true,"split_budget":12,"witness_candidate":{
            "r_ohm":0,"k_v_per_a3":0,"qualified_current_a":[-1,1]}})));
    let mut h=obs(d,"outer",json!({"held_side":4,"port_v":[0.375,0.625],"current_a":[0.375,0.625]}));
    ok(score(d,"outer",&h,"witness"));
    assert_eq!(get(d,"witness")["score"]["status"],"compatible");
    assert_eq!(get(d,"witness")["score"]["exact_candidate"]["pair"]["status"],"compatible");
    h["qualified"]=json!(false);
    ok(score(d,"outer",&h,"unqualified"));
    assert_eq!(get(d,"unqualified")["score"]["status"],"hold");
    assert!(get(d,"unqualified")["score"]["exact_candidate"].is_null());
}

#[test]
fn delayed_standards_cannot_choose_distinct_leads_for_each_current(){
    let t=Temp::new();let d=&t.0;
    ok(issue(d,"fixture",json!({"r_ohm":[0,1],"k_v_per_a3":[0,1],"controls":[],"qualified":true})));
    let a=json!({"current_a":[1,1],"voltage_v":[0,0]});
    let b=json!({"current_a":[2,2],"voltage_v":[1,1]});
    for (i,row) in [a.clone(),b.clone()].into_iter().enumerate(){
        let h=obs(d,"fixture",row);let out=format!("m{i}");ok(score(d,"fixture",&h,&out));
        assert_eq!(get(d,&out)["score"]["relation"],"intersects_support");
    }
    let h=obs(d,"fixture",json!({"points":[a,b]}));
    ok(score(d,"fixture",&h,"joint"));
    assert_eq!(get(d,"joint")["score"]["relation"],"outside_support");
}

#[test]
fn stable_lead_issues_without_labels_then_recovers_nonbinary_shared_witness() {
    let t=Temp::new(); let d=&t.0;
    let roster=(1..=3).map(|side|json!({"side":side,"current_a":[-1,1],"port_v":[-2,2],"slope_bounds":[[1,1]]})).collect::<Vec<_>>();
    let mut cfg=json!({"sweeps":roster,"held_side":4,"port_v":[0.34375,0.75],
        "fixture":{"r_ohm":[0,1],"k_v_per_a3":[0,1],"controls":[],"qualified":true},
        "qualified_current_a":[-1,1],"qualified":true});
    cfg["witness_candidate"]=json!({"r_ohm":1.0/3.0,"k_v_per_a3":2.0/3.0});
    assert!(!issue(d,"stable",cfg.clone()).status.success()&&!d.join("p").exists());
    cfg.as_object_mut().unwrap().remove("witness_candidate");
    ok(issue(d,"stable",cfg));
    let mut h=obs(d,"stable",json!({"held_side":4,"port_v":[0.34375,0.75],"current_a":[0.25,0.5]}));
    ok(score(d,"stable",&h,"exact"));
    let v=get(d,"exact");
    assert_eq!(v["score"]["status"],"compatible");
    assert_eq!(v["score"]["exact_lead_witness_signed_cf_binary"],json!([[false,["0","11"]],[false,["0","1","10"]]]));
    assert_eq!(v["score"]["pair"]["status"],"compatible");
    h["qualified"]=json!(false);
    ok(score(d,"stable",&h,"hold"));
    assert_eq!(get(d,"hold")["score"]["status"],"hold");
    assert!(get(d,"hold")["score"]["exact_lead_witness_signed_cf_binary"].is_null());
    h["observation"]["port_v"][1]=json!(0.7500000000000001);
    assert!(!score(d,"stable",&h,"wrong").status.success()&&!d.join("wrong").exists());
}
#[test]
fn every_two_points_can_pass_but_one_three_point_packet_fails() {
    let t=Temp::new(); let d=&t.0;
    let cfg=json!({"sweeps":[
        {"side":1,"current_a":[0,3],"port_v":[0,4],"slope_bounds":[[0,3]]},
        {"side":2,"current_a":[0,0],"port_v":[0,4],"slope_bounds":[[0,0]]},
        {"side":3,"current_a":[0,3],"port_v":[0,4],"slope_bounds":[[0,1]]}],
        "held_side":4,"port_v":[1,2,3],"r_ohm":0,"k_v_per_a3":0,
        "qualified_current_a":[0,12],"qualified":true});
    ok(issue(d,"triplet",cfg));
    let mut h=obs(d,"triplet",json!({"held_side":4,"port_v":[1,2,3],"current_a":[6,6,12]}));
    ok(score(d,"triplet",&h,"joint_fail"));
    let f=get(d,"joint_fail");
    assert_eq!(f["score"]["status"],"pairwise_pass_joint_fail");
    assert_eq!(f["score"]["pair_pass"],json!([true,true,true]));
    assert_eq!(f["score"]["cut"]["bins"],json!([true,false,true,false]));
    assert_eq!(f["score"]["cut"]["required_signed_cf_binary"],json!([false,["1100"]]));
    assert_eq!(f["score"]["cut"]["attainable_upper_signed_cf_binary"],json!([false,["1001"]]));
    assert!(f["score"]["exact_witness_signed_cf_binary"].is_null());
    h["observation"]["current_a"][2]=json!(9);
    ok(score(d,"triplet",&h,"joint_pass"));
    let f=get(d,"joint_pass");
    assert_eq!(f["score"]["status"],"compatible");
    assert!(f["score"]["exact_witness_signed_cf_binary"].is_array());
    let original=fs::read(d.join("joint_pass")).unwrap();
    assert!(!score(d,"triplet",&h,"joint_pass").status.success());
    assert_eq!(fs::read(d.join("joint_pass")).unwrap(),original);
    h["prediction_sha256"]=json!("a".repeat(64));
    assert!(!score(d,"triplet",&h,"not_bound").status.success()&&!d.join("not_bound").exists());
}
