use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::{Path,PathBuf},process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp{
    fn new()->Self{
        let n=NEXT.fetch_add(1,Ordering::Relaxed);
        let t=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p=std::env::temp_dir().join(format!("clotho-square-frozen-{}-{t}-{n}",std::process::id()));
        fs::create_dir(&p).unwrap();Self(p)
    }
}
impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn run(dir:&Path,name:&str,args:&[&str])->Output{
    Command::new(env!("CARGO_BIN_EXE_clotho")).arg(name).args(args).current_dir(dir).output().unwrap()
}
fn check(x:Output)->Output{assert!(x.status.success(),"{:?}",x);x}
fn put(d:&Path,p:&str,v:&Value){fs::write(d.join(p),serde_json::to_vec(v).unwrap()).unwrap();}
fn get(d:&Path,p:&str)->Value {serde_json::from_slice(&fs::read(d.join(p)).unwrap()).unwrap()}
fn sha(d:&Path,p:&str)->String {format!("{:x}",Sha256::digest(fs::read(d.join(p)).unwrap()))}
fn schema(stem:&str,k:&str)->String {format!("clotho.iv-square-{stem}-{k}.v1")}
fn issue(d:&Path,s:&str,c:Value){
    put(d,"q",&json!({"schema":schema(s,"query"),"case_id":"fixed","config":c}));
    check(run(d,&format!("predict-iv-square-{s}"),&["--input","q","--out","p"]));
}
fn score(d:&Path,s:&str,o:Value,out:&str)->Output{
    put(d,"h",&json!({"schema":schema(s,"observed"),"case_id":"fixed","prediction_sha256":sha(d,"p"),"qualified":true,"observation":o}));
    run(d,&format!("score-iv-square-{s}"),&["--input","h","--prediction","p","--out",out])
}

#[test]
fn relative_graph_has_an_exact_bounded_contrast_without_absolute_level(){
    let t=Temp::new();let d=&t.0;let s="relative-contrast";
    let mut edges=(0..4).map(|i|json!({"from":i,"to":i+1,"voltage_v":[-1,1]})).collect::<Vec<_>>();
    edges.push(json!({"from":0,"to":3,"voltage_v":[0,0]}));
    edges.push(json!({"from":1,"to":4,"voltage_v":[0,0]}));
    issue(d,s,json!({"sides":[1,2,3,4,5],"actual_density":-1,"has_reference":false,"edges":edges,"qualified":true,
        "loss":{"center_v":[1,1],"scale_v":2,"independent_scale_qualified":true}}));
    let p=get(d,"p");
    assert_eq!(p["forecast"]["status"],"bounded");
    assert_eq!(p["forecast"]["outward_contrast_enclosure"],json!([-6.,6.]));
    assert_eq!(p["forecast"]["relative_only_loss"]["normalized_bracket"],json!([3.5,3.5]));
    let h=|j,b|json!({"sides":[1,2,3,4,5],"actual_density":j,"contrast_v":b});
    check(score(d,s,h(-1,[6,7]),"boundary_touch"));
    let h1=get(d,"boundary_touch");
    assert_eq!(h1["score"]["relation"],"intersects_support");
    assert_eq!(h1["score"]["observed_contained"],false);
    check(score(d,s,h(-1,[7,7]),"out"));
    assert_eq!(get(d,"out")["score"]["relation"],"outside_support");
    assert!(!score(d,s,h(1,[0,0]),"wrong_density").status.success());
}

#[test]
fn training_only_shrinkage_writes_a_reusable_ordinary_model(){
    let t=Temp::new();let d=&t.0;
    let cases=[(-1.,1.),(0.,-2.),(1.,1.)];
    let tr=cases.into_iter().enumerate().map(|(i,(p,y))|json!({"owner_id":format!("train{i}"),
        "process":p,"densities":[-1,1],"voltage_v":[[0.,0.,y,0.,0.],[0.,0.,y,0.,0.]],"matched_density_branch_qualified":true})).collect::<Vec<_>>();
    put(d,"train",&json!({"schema":"clotho.iv-square-quotient-shrunk-train.v1","sides":[1,2,3,4,5],
        "density_grid":[-1,1],"ridge":0,"lots":tr}));
    let receipt:Value=serde_json::from_slice(&check(run(d,"fit-iv-square-quotient-shrunk",
        &["--input","train","--out","fitted"])).stdout).unwrap();
    assert_eq!(receipt["status"],"zero_boundary");
    assert_eq!(receipt["gate"],json!(0.0));
    assert_eq!(receipt["model_sha256"],sha(d,"fitted"));
    assert_eq!(get(d,"fitted")["artifact"]["coefficients"],json!([0.,0.,0.,0.]));
    fs::remove_file(d.join("train")).unwrap();
    let vr=[Some([0,0]),Some([0,0]),None,Some([0,0]),Some([0,0])];
    put(d,"future",&json!({"schema":"clotho.iv-square-quotient-query.v1","case_id":"future","owner_id":"hold",
        "process":0,"matched_density_branch_qualified":true,"rows":[{"density":-1,"source_voltage_v":vr},{"density":1,"source_voltage_v":vr}]}));
    check(run(d,"predict-iv-square-quotient",&["--model","fitted","--input","future","--out","restored"]));
    assert_eq!(get(d,"restored")["fitted_rows"][0]["predicted_raw_contrast_v"],json!([0.,0.]));
}

#[test]
fn slope_envelopes_keep_achieved_port_support_and_do_not_force_straight_line(){
    let t=Temp::new();let d=&t.0;let s="port-derivative";
    let arm=|side|json!({"side":side,"current_a":[0,1],"port_v":[0,2],"slope_bounds":[[0.5,1.5]]});
    issue(d,s,json!({"sweeps":[arm(1),arm(2),arm(4)],"held_side":3,"query_port_v":[1,3],
        "series_ohm":1,"lead_cubic":0,"qualified_current_a":[0,2],"assumptions_qualified":true,"max_bisections":64}));
    let p=get(d,"p");
    assert_eq!(p["forecast"]["status"],"projected");
    let x=&p["forecast"]["points"][0]["current_a"];
    assert!((x[0].as_f64().unwrap()-6./17.).abs()<1e-14);
    assert!((x[1].as_f64().unwrap()-11./17.).abs()<1e-14);
    let h=|a,b|json!({"held_side":3,"readings":[
        {"index":0,"port_v":1,"current_a":[a,a]},{"index":1,"port_v":3,"current_a":[b,b]}]});
    check(score(d,s,h(0.4,1.),"held"));
    assert_eq!(get(d,"held")["score"]["readings"][0]["relation"],"intersects_support");
    assert_eq!(get(d,"held")["score"]["readings"][1]["relation"],"hold");
    check(score(d,s,h(0.65,1.),"outside"));
    assert_eq!(get(d,"outside")["score"]["readings"][0]["relation"],"outside_support");
}

#[test]
fn one_fourth_reference_can_leave_two_real_shared_shorts_for_the_fifth(){
    let t=Temp::new();let d=&t.0;let s="short-uncertain";
    issue(d,s,json!({"train_sides":[1,2,4],"source_measured":[[12,0],[25,0],[38,0]],
        "short":{"center":[77,0],"radius":26},"held_sides":[5],"frequency_hz":1000,
        "calibration":{"side":3,"measured":[33,0]},"qualified":true}));
    let p=get(d,"p");
    assert_eq!(p["forecast"]["status"],"issued");
    assert_eq!(p["forecast"]["short_candidates"].as_array().unwrap().len(),2);
    assert_eq!(p["forecast"]["points"][0]["finite_values"].as_array().unwrap().len(),2);
    let h=|v,f|json!({"frequency_hz":f,"readings":[{"index":0,"held_side":5,"measured":[v,0.]}]});
    check(score(d,s,h(41.25,1000),"accepted"));
    assert_eq!(get(d,"accepted")["score"]["relation"],"intersects_support");
    check(score(d,s,h(457./11.,1000),"false_midpoint"));
    assert_eq!(get(d,"false_midpoint")["score"]["relation"],"outside_support");
    assert!(!score(d,s,h(41.25,1001),"wrong_frequency").status.success());
}
