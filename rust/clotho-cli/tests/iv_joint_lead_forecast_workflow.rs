use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::{Path,PathBuf},process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};

static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new()->Self {
        let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let p=std::env::temp_dir().join(format!("clotho-joint-forecast-{}-{nonce}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();Self(p)
    }
}
impl Drop for Temp {fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn input(d:&Path,p:&str,v:&Value){fs::write(d.join(p),serde_json::to_vec(v).unwrap()).unwrap();}
fn output(d:&Path,p:&str)->Value{serde_json::from_slice(&fs::read(d.join(p)).unwrap()).unwrap()}
fn run(d:&Path,cmd:&str,args:&[&str])->Output{
    Command::new(env!("CARGO_BIN_EXE_clotho")).arg(cmd).args(args).current_dir(d).output().unwrap()
}
fn ok(o:Output){assert!(o.status.success(),"{o:?}");}
fn schema(m:&str,s:&str)->String{format!("clotho.iv-joint-lead-{m}-forecast-{s}.v1")}
fn plane()->Value{json!({"cohort_id":"c1","plant":"not-a-legal-field","plane_id":"p0","state_id":"s1","branch_id":"return"})}
fn valid_plane()->Value { let mut p=plane();p.as_object_mut().unwrap().remove("plant");p }
fn query(m:&str,config:Value)->Value{json!({"schema":schema(m,"query"),"case_id":"trial","plane":valid_plane(),"config":config})}
fn issue(d:&Path,m:&str,q:&Value)->Output{
    input(d,"q",q);
    run(d,&format!("predict-iv-joint-lead-{m}"),&["--input","q","--out","p"])
}
fn held(d:&Path,m:&str,v:f64,i:[f64;2])->Value{
    json!({"schema":schema(m,"observed"),"case_id":"trial","plane":valid_plane(),
        "prediction_sha256":sha(&fs::read(d.join("p")).unwrap()),"qualified":true,
        "observation":{"query_v":v,"current_a":i}})
}
fn sha(raw:&[u8])->String {format!("{:x}",Sha256::digest(raw))}
fn score(d:&Path,m:&str,h:&Value,o:&str)->Output{
    input(d,"h",h);
    run(d,&format!("score-iv-joint-lead-{m}"),&["--input","h","--prediction","p","--out",o])
}
fn reg_config()->Value{json!({"sweeps":[
    {"side":1,"current_a":[0,3],"port_v":[0,4],"slope_bounds":[[0,3]]},
    {"side":2,"current_a":[0,0],"port_v":[0,4],"slope_bounds":[[0,0]]},
    {"side":3,"current_a":[0,3],"port_v":[0,4],"slope_bounds":[[0,1]]}],
    "held_side":4,"prefix_port_v":[1,2],"prefix_current_a":[6,6],"query_local_v":3,
    "r_ohm":0,"k_v_per_a3":0,"qualified_current_a":[0,12],"qualified":true})}
fn term_config()->Value{json!({"terminal_v":10,"local_v":[2,4],"lower_a":[6,12],"upper_a":[6,12],
    "r_ohm":0.125,"k_v_per_a3":0.015625,"qualified":true,"local_window_attested":false,"strip_attainable":true})}

#[test]
fn sharp_registered_prediction_precedes_the_held_current() {
    let t=Temp::new();let d=&t.0;
    let mut q=query("registered",reg_config());
    q["config"]["query_current_a"]=json!(9);
    assert!(!issue(d,"registered",&q).status.success()&&!d.join("p").exists());
    q["config"].as_object_mut().unwrap().remove("query_current_a");
    ok(issue(d,"registered",&q));
    let p=output(d,"p");
    assert_eq!(p["result"]["status"],"predicted");
    assert_eq!(p["result"]["current_a"],json!([[9.,9.],[9.,9.]]));
    assert_eq!(p["result"]["exact_endpoint_signed_cf_binary"],json!([[false,["1001"]],[false,["1001"]]]));
    assert!(p["result"]["exact_source_witness_signed_cf_binary"].is_array());
    let mut h=held(d,"registered",3.,[9.,9.]);
    ok(score(d,"registered",&h,"yes"));
    assert_eq!(output(d,"yes")["score"]["relation"],"intersects_support");
    h["observation"]["current_a"]=json!([9.001,12.]);
    ok(score(d,"registered",&h,"no"));
    assert_eq!(output(d,"no")["score"]["relation"],"outside_support");
    h["qualified"]=json!(false);
    ok(score(d,"registered",&h,"unknown"));
    assert_eq!(output(d,"unknown")["score"]["relation"],"hold");
}

#[test]
fn terminal_freezing_rejects_packet_equivocation_and_isolates_an_irrational_root() {
    let t=Temp::new();let d=&t.0;
    let q=query("terminal",term_config());
    ok(issue(d,"terminal",&q));
    let p=output(d,"p");
    let l=p["result"]["lower_a"][0].as_f64().unwrap();
    let u=p["result"]["upper_a"][1].as_f64().unwrap();
    assert!(7.49052<l && l<u && u<7.49053);
    let mut h=held(d,"terminal",10.,[l,u]);
    ok(score(d,"terminal",&h,"wide"));
    let broad=output(d,"wide")["score"]["relation"].clone();
    assert_eq!(p["result"]["status"],"attainable_interval");
    assert_eq!(broad,"intersects_attainable");
    h["observation"]["current_a"]=json!([l,l]);
    ok(score(d,"terminal",&h,"rounded"));
    assert_eq!(output(d,"rounded")["score"]["relation"],"disjoint");
    h["observation"]["current_a"]=json!([l,u]);
    let original=fs::read(d.join("wide")).unwrap();
    assert!(!score(d,"terminal",&h,"wide").status.success());
    assert_eq!(fs::read(d.join("wide")).unwrap(),original);
    h["observation"]["query_v"]=json!(10.000000000000002);
    assert!(!score(d,"terminal",&h,"shifted").status.success()&&!d.join("shifted").exists());
    h["observation"]["query_v"]=json!(10.);
    h["plane"]=plane();
    assert!(!score(d,"terminal",&h,"field").status.success());
    h["plane"]=valid_plane();
    let mut p=p; p["result"]["lower_a"]=json!([0,1]);input(d,"p",&p);
    h["prediction_sha256"]=json!(sha(&fs::read(d.join("p")).unwrap()));
    assert!(!score(d,"terminal",&h,"edited").status.success()&&!d.join("edited").exists());
}
