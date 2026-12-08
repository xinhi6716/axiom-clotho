use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);

struct Temp(PathBuf);
impl Temp{
    fn new()->Self{
        let p=std::env::temp_dir().join(format!("clotho-crossover-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();Self(p)
    }
    fn put(&self,n:&str,v:&Value){fs::write(self.0.join(n),serde_json::to_vec(v).unwrap()).unwrap()}
    fn get(&self,n:&str)->Value{serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()}
    fn sha(&self)->String{format!("{:x}",Sha256::digest(fs::read(self.0.join("issued")).unwrap()))}
    fn run(&self,args:&[&str])->Output{Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0).args(args).output().unwrap()}
    fn issue(&self)->Output{self.run(&["plan-iv-port-crossover","--input","query","--out","issued"])}
    fn condition(&self,n:&str)->Output{self.run(&["condition-iv-port-crossover","--input","held","--prediction","issued","--out",n])}
}
impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn yes(r:Output){assert!(r.status.success(),"{}",String::from_utf8_lossy(&r.stderr));}

fn plan()->Value{
    let vertex=|i,a:f64,target:[f64;2]| {
        let p=json!({"active_a":[a,a],"reference_a":[10.,10.],"gain":[1.,1.]});
        json!({"cell":i,"ports":[p,p],"target_a":[target]})
    };
    json!({"schema":"clotho.iv-port-crossover-plan.v1","target_id":"held","active_id":"active",
        "reference_id":"reference","ports":["port1","port2"],"voltage_v":[0.1,0.1],
        "target_voltage_v":[[0.2,0.2]],"criterion_target_ordinal":0,
        "error_a":0.1,"residue_a":[0.,0.],"cells":[vertex(19,10.,[-1.,0.]),vertex(31,9.,[1.,2.])]})
}
fn observed(d:&str)->Value{
    json!({"schema":"clotho.iv-port-crossover-observation.v1","prediction_sha256":d,"reads":[
        {"device":"active","port":"port1","time":0.,"reading_a":[1033.,1033.]},
        {"device":"reference","port":"port1","time":1.,"reading_a":[1036.,1036.]},
        {"device":"reference","port":"port2","time":4.,"reading_a":[-2030.,-2030.]},
        {"device":"active","port":"port2","time":5.,"reading_a":[-2029.,-2029.]}]})
}

#[test]
fn crossed_ports_cancel_fixed_offsets_and_time_centroid_gate_prevents_false_conditioning(){
    let t=Temp::new();t.put("query",&plan());yes(t.issue());
    let d=t.sha();let mut h=observed(&d);
    t.put("held",&h);yes(t.condition("balanced"));
    let v=t.get("balanced");
    assert_eq!(v["observed_contrast_a"],json!([-1.,-1.]));
    assert_eq!(v["surviving_cells"],json!([31]));
    assert_eq!(v["conditioned_target"][0]["current_union_a"],json!([[1.,2.]]));
    let old=fs::read(t.0.join("balanced")).unwrap();
    assert!(!t.condition("balanced").status.success());
    assert_eq!(fs::read(t.0.join("balanced")).unwrap(),old);
    h["reads"][3]["time"]=json!(f64::from_bits(5_f64.to_bits()+1));
    t.put("held",&h);yes(t.condition("hold"));
    let v=t.get("hold");
    assert_eq!(v["observation_status"],"hold_unbalanced_times");
    assert_eq!(v["conditioned_target"],v["prior_target"]);
    assert_eq!(v["surviving_cells"],json!([19,31]));
    h["reads"][3]["reading_a"]=Value::Null;
    t.put("held",&h);yes(t.condition("missing"));
    assert_eq!(t.get("missing")["missing_ordinals"],json!([3]));
    assert_eq!(t.sha(),d);
}
#[test]
fn roles_target_leakage_and_rebound_tampering_do_not_create_output(){
    let t=Temp::new();let mut q=plan();q["target_observed_a"]=json!([[1.,2.]]);
    t.put("query",&q);assert!(!t.issue().status.success());assert!(!t.0.join("issued").exists());
    t.put("query",&plan());yes(t.issue());let mut h=observed(&t.sha());
    h["reads"][2]["port"]=json!("port1");t.put("held",&h);
    assert!(!t.condition("role-swapped").status.success());assert!(!t.0.join("role-swapped").exists());
    let mut a=t.get("issued");a["contrasts"][0]=json!([1.,1.]);t.put("issued",&a);
    t.put("held",&observed(&t.sha()));
    assert!(!t.condition("certificate-tampered").status.success());assert!(!t.0.join("certificate-tampered").exists());
}
#[test]
fn raw_single_port_affine_can_audit_irregular_time_or_falsify_a_plausible_average(){
    let t=Temp::new();
    let mut q=json!({"schema":"clotho.iv-affine-coupon-request.v1","times":[0.,1.,2.,5.],
                     "readings_a":[[12.,12.],[10.,10.],[13.,13.],[27.,27.]]});
    t.put("raw",&q);yes(t.run(&["audit-iv-affine-coupon","--input","raw","--out","projected"]));
    assert_eq!(t.get("projected")["contrast_a"],json!([5.,5.]));
    q["times"]=json!([0.,1.,2.,3.]);q["readings_a"]=json!([[0.,0.],[0.,0.],[1.,1.],[1.,1.]]);
    t.put("raw",&q);yes(t.run(&["audit-iv-affine-coupon","--input","raw","--out","contradicted"]));
    assert_eq!(t.get("contradicted")["status"],"contradiction");
    assert!(t.get("contradicted")["contrast_a"].is_null());
}
#[test]
fn calibrated_lower_slope_restores_information_when_residual_overlaps_zero(){
    let t=Temp::new();
    let mut q=json!({"schema":"clotho.iv-noisy-probe-request.v1","prior_current_a":[-1.,1.],
                     "reached_current_a":0.,"residual_v":[-0.0625,0.0625],"min_secant_ohm":1.});
    t.put("read",&q);yes(t.run(&["condition-iv-noisy-probe","--input","read","--out","shrunk"]));
    assert_eq!(t.get("shrunk")["outer_current_a"],json!([-0.0625,0.0625]));
    q["residual_v"]=Value::Null;t.put("read",&q);
    yes(t.run(&["condition-iv-noisy-probe","--input","read","--out","unseen"]));
    assert_eq!(t.get("unseen")["status"],"no_observation");
    assert_eq!(t.get("unseen")["outer_current_a"],json!([-1.,1.]));
}
