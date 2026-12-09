use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::{Path,PathBuf},process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};

static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new()->Self{
        let n=NEXT.fetch_add(1,Ordering::Relaxed);
        let t=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p=std::env::temp_dir().join(format!("clotho-square-geometry-{}-{t}-{n}",std::process::id()));
        fs::create_dir(&p).unwrap();Self(p)
    }
}
impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn run(dir:&Path,action:&str,stem:&str,args:&[&str])->Output{
    Command::new(env!("CARGO_BIN_EXE_clotho")).arg(format!("{action}-iv-square-{stem}")).args(args).current_dir(dir).output().unwrap()
}
fn write(d:&Path,p:&str,v:&Value){fs::write(d.join(p),serde_json::to_vec(v).unwrap()).unwrap();}
fn read(d:&Path,p:&str)->Value {serde_json::from_slice(&fs::read(d.join(p)).unwrap()).unwrap()}
fn schema(stem:&str,t:&str)->String{format!("clotho.iv-square-{stem}-{t}.v1")}
fn issue(d:&Path,stem:&str,c:Value)->String{
    write(d,"query",&json!({"schema":schema(stem,"query"),"case_id":"fixed","config":c}));
    let r=run(d,"predict",stem,&["--input","query","--out","issued"]);
    assert!(r.status.success(),"{:?}",r);
    format!("{:x}",Sha256::digest(fs::read(d.join("issued")).unwrap()))
}
fn raw_score(d:&Path,stem:&str,hash:&str,out:&str,obs:Value,qualified:bool)->Output{
    write(d,"held",&json!({"schema":schema(stem,"observed"),"case_id":"fixed","prediction_sha256":hash,
        "qualified":qualified,"observation":obs}));
    run(d,"score",stem,&["--input","held","--prediction","issued","--out",out])
}
fn relation(d:&Path,stem:&str,hash:&str,out:&str,obs:Value,expected:&str){
    let r=raw_score(d,stem,hash,out,obs,true);
    assert!(r.status.success(),"{:?}",r);
    assert_eq!(read(d,out)["score"]["relation"],expected);
}

#[test]
fn smooth_five_requires_the_registered_pair_and_preserves_a_joint_constraint(){
    let t=Temp::new();let d=&t.0;let stem="smooth-five";
    let hash=issue(d,stem,json!({"sides":[2,3,4,5,6],"actual_density":-1,"source_voltage_v":[[0,0],[0,0],null,null,[0,0]],
        "third_derivative_oscillation":12,"matched_density_branch_qualified":true,"independent_oscillation_qualified":true}));
    let f=read(d,"issued");
    assert_eq!(f["forecast"]["held_weights"],json!([3,-2]));
    assert_eq!(f["forecast"]["individual_marginals_unbounded"],true);
    let obs=|x|json!({"actual_density":-1,"readings":[{"index":2,"side":4,"voltage_v":[x,x]},{"index":3,"side":5,"voltage_v":[0,0]}]});
    relation(d,stem,&hash,"inside",obs(1),"intersects_support");
    relation(d,stem,&hash,"outside",obs(2),"outside_support");
    let mut reversed=obs(1);reversed["readings"].as_array_mut().unwrap().reverse();
    assert!(!raw_score(d,stem,&hash,"reversed",reversed,true).status.success());
    assert!(!d.join("reversed").exists());
    let r=raw_score(d,stem,&hash,"hold",obs(2),false);
    assert!(r.status.success());
    assert_eq!(read(d,"hold")["score"]["relation"],"hold");
    let mut q=read(d,"query");q["config"]["held_voltage_v"]=json!([1,2]);write(d,"leak",&q);
    assert!(!run(d,"predict",stem,&["--input","leak","--out","leaked"]).status.success());
    let mut forged=read(d,"issued");forged["forecast"]["individual_marginals_unbounded"]=json!(false);
    write(d,"issued",&forged);
    let rehash=format!("{:x}",Sha256::digest(fs::read(d.join("issued")).unwrap()));
    assert!(!raw_score(d,stem,&rehash,"forged",obs(1),true).status.success());
}

#[test]
fn bounded_current_registration_uses_the_exact_irrational_offset_not_neighbors(){
    let t=Temp::new();let d=&t.0;let stem="registered-current";
    let hash=issue(d,stem,json!({"sides":[1,2],"delta":[0,1],"events":[
        {"id":"lower","sign":"positive","current_a":[[1,2],[-1,2]],"independently_matched":true},
        {"id":"upper","sign":"positive","current_a":[[-1,1],[2,4]],"independently_matched":true}],
        "held_target":{"held_side":3,"actual_current_a":1,"source_affine":null,"common_linear_path":false}}));
    let f=read(d,"issued");
    assert_eq!(f["forecast"]["status"],"identified");
    for (i,x) in f["forecast"]["delta"]["lower"].as_array().unwrap().iter().enumerate(){
        relation(d,stem,&hash,&format!("offset{i}"),json!({"quantity":"offset","offset":x}),"outside_support");
    }
    relation(d,stem,&hash,"density",json!({"quantity":"density","held_side":3,"actual_current_a":1,
        "density_a_per_side_squared":[0.05,0.06]}),"intersects_support");
}

#[test]
fn lead_and_contact_publish_calibrated_quantities_and_hold_bad_identity(){
    let t=Temp::new();let d=&t.0;let stem="peano-lead";
    let hash=issue(d,stem,json!({"train_sides":[1,2,3],"held_side":4,"train_current_a":[1,4,9],"held_current_a":16,
        "train_voltage_v":[[1,1],[4,4],[9,9]],"calibrated_current_a":[1,16],"curvature_v_per_a2":[0,1],"slope_anchor":null,"qualified":true}));
    assert_eq!(read(d,"issued")["forecast"]["lead_correction_v"],json!([-6.75,36.75]));
    relation(d,stem,&hash,"lead_inside",json!({"held_side":4,"held_current_a":16,"voltage_v":[16,16]}),"intersects_support");
    relation(d,stem,&hash,"lead_joint_inconsistent",json!({"held_side":4,"held_current_a":16,"voltage_v":[17,17],"lead_correction_v":[0,0]}),"outside_support");
    assert!(!raw_score(d,stem,&hash,"current_mismatch",json!({"held_side":4,"held_current_a":-16,"voltage_v":[16,16]}),true).status.success());

    let t=Temp::new();let d=&t.0;let stem="contact-crowding";
    let hash=issue(d,stem,json!({"train_sides":[2,3,6],"held_sides":[4,5],"front_ohm":[[18018,18018],[12545,12545],[8192,8192]],
        "actual_geometry_qualified":true,"common_front_path_qualified":true,"max_bisections":128}));
    assert_eq!(read(d,"issued")["forecast"]["status"],"projected");
    relation(d,stem,&hash,"contact_inside",json!({"held_sides":[4,5],"quantity":"r4","resistance_ohm":[10285,10286]}),"intersects_support");
    relation(d,stem,&hash,"contact_outside",json!({"held_sides":[4,5],"quantity":"r4","resistance_ohm":[1,2]}),"outside_support");
}

#[test]
fn calibrated_current_transfers_voltage_only_where_every_frozen_source_covers(){
    let stem="registered-current";
    let c=json!({"sides":[1,2,4],"delta":[0,0.5],"events":[
        {"id":"source-density-calibration","sign":"positive","current_a":[[2.25,2.25],[6.25,6.25],[20.25,20.25]],"independently_matched":true}],
        "held_target":{"held_side":3,"actual_current_a":12.25,"source_affine":[
            {"side":1,"current_a":[0,32],"voltage_v":[0,32]},
            {"side":2,"current_a":[0,32],"voltage_v":[0,32]},
            {"side":4,"current_a":[32,0],"voltage_v":[32,0]}],"common_linear_path":true}});
    let t=Temp::new();let d=&t.0;
    let hash=issue(d,stem,c.clone());
    let f=read(d,"issued");
    assert_eq!(f["forecast"]["status"],"identified");
    assert_eq!(f["forecast"]["held"]["voltage_v"]["lower"],json!([12.25,12.25]));
    let o=json!({"quantity":"voltage","held_side":3,"actual_current_a":12.25,"voltage_v":[12.25,12.25]});
    relation(d,stem,&hash,"point",o.clone(),"intersects_support");
    let t=Temp::new();let d=&t.0;
    let mut partial=c;
    partial["held_target"]["source_affine"][2]["current_a"]=json!([4,0]);
    partial["held_target"]["source_affine"][2]["voltage_v"]=json!([4,0]);
    let hash=issue(d,stem,partial);
    assert_eq!(read(d,"issued")["forecast"]["held"]["voltage_status"],"hold");
    relation(d,stem,&hash,"out_of_domain",o,"hold");
}
