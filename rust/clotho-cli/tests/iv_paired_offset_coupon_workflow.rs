use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new()->Self {
        let d=std::env::temp_dir().join(format!("clotho-paired-coupon-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&d).unwrap(); Self(d)
    }
    fn put(&self,n:&str,v:&Value){fs::write(self.0.join(n),serde_json::to_vec(v).unwrap()).unwrap();}
    fn get(&self,n:&str)->Value{serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()}
    fn sha(&self)->String{format!("{:x}",Sha256::digest(fs::read(self.0.join("issued")).unwrap()))}
    fn run(&self,args:&[&str])->Output{Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0).args(args).output().unwrap()}
    fn plan(&self)->Output{self.run(&["plan-iv-paired-offset-coupon","--input","plan","--out","issued"])}
    fn condition(&self,n:&str)->Output{self.run(&["condition-iv-paired-offset-coupon","--prediction","issued","--input","observation","--out",n])}
}
impl Drop for Temp { fn drop(&mut self){let _=fs::remove_dir_all(&self.0);} }
fn yes(o:Output){assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));}

fn plan()->Value {
    let ds:Vec<_>=[1.,2.].into_iter().enumerate().map(|(n,w)| {
        let a=w*w;let p=4.*w;
        let rows:Vec<_>=(-32..=32).map(|j| {
            let d=f64::from(j)/16.;let x=a*d;let v=(1.+a)*d;
            json!({"voltage_v":[v,v],"current_a":[x,x]})
        }).collect();
        json!({"id":format!("source{n}"),"area_um2":[a,a],"perimeter_um":[p,p],"samples":rows})
    }).collect();
    let dev=|i:&str,a:f64,p:f64|json!({"id":i,"area_um2":[a,a],"perimeter_um":[p,p],"query_voltage_v":[[0.,0.]]});
    json!({
        "schema":"clotho.iv-paired-offset-coupon-plan.v1","delta_um":[0.,0.],"rs_ohm":[1.,1.],
        "max_depth":2,"max_leaves":4,"densities_a_per_um2":[-1.,-0.5,0.5,1.],
        "traces":ds,"target":dev("target",16.,16.),"coupons":[dev("signal",4.,8.),dev("reference",9.,12.)],
        "pairs":[{"id":"pair","active":"signal","reference":"reference"}],
        "gain":[0.875,1.125],"residue_a":[-0.125,0.125],"error_a":0.25,"criterion_target_ordinal":0
    })
}
fn data(digest:&str)->Value {
    json!({"schema":"clotho.iv-paired-offset-coupon-observation.v1","prediction_sha256":digest,"pair_id":"pair",
           "abba":{"times":[0.,1.,4.,5.],"readings_a":[[1024.,1024.],[1026.,1026.],[1032.,1032.],[1034.,1034.]]}})
}

#[test]
fn balanced_affine_drift_cancels_but_unbalanced_or_missing_data_does_not_condition() {
    let t=Temp::new();
    t.put("plan",&plan());yes(t.plan());
    let d=t.sha();
    let mut obs=data(&d);
    t.put("observation",&obs);yes(t.condition("balanced"));
    let r=t.get("balanced");
    assert_eq!(r["observation_status"],"balanced_abba");
    assert_eq!(r["observed_contrast_a"],json!([0.,0.]));
    assert_eq!(r["surviving_cells"],json!([0]));
    assert_eq!(r["status"],"retained_finite_contrast");
    obs["abba"]["times"][3]=json!(5.01);
    t.put("observation",&obs);yes(t.condition("time-hold"));
    let r=t.get("time-hold");
    assert_eq!(r["observation_status"],"hold_unbalanced_abba_times");
    assert_eq!(r["status"],"unobserved");
    assert_eq!(r["prior_target"],r["conditioned_target"]);
    obs["abba"]["readings_a"][1]=Value::Null;
    t.put("observation",&obs);yes(t.condition("missing-hold"));
    let r=t.get("missing-hold");
    assert_eq!(r["observation_status"],"hold_missing_abba_readings");
    assert_eq!(r["missing_abba_ordinals"],json!([1]));
    assert_eq!(r["prior_target"],r["conditioned_target"]);
    assert_eq!(t.sha(),d);
}

#[test]
fn training_and_observation_schemas_protect_target_roles_frozen_bytes_and_output() {
    let t=Temp::new();
    let mut wrong=plan();
    wrong["target"]["current_a"]=json!([0.,0.]);
    t.put("plan",&wrong);assert!(!t.plan().status.success());
    assert!(!t.0.join("issued").exists());
    t.put("plan",&plan());yes(t.plan());
    let d=t.sha();
    let mut h=data(&d);
    h["contrast_a"]=json!([0.,0.]);
    t.put("observation",&h);assert!(!t.condition("conflict").status.success());
    assert!(!t.0.join("conflict").exists());
    h["abba"]=Value::Null;
    t.put("observation",&h);yes(t.condition("frozen"));
    let saved=fs::read(t.0.join("frozen")).unwrap();
    assert!(!t.condition("frozen").status.success());
    assert_eq!(fs::read(t.0.join("frozen")).unwrap(),saved);
    let mut p=t.get("issued");
    p["leaves"][0]["contrast_a"]=json!([1.,1.]);
    t.put("issued",&p);
    // A correctly re-bound but altered file still fails its local consistency.
    h["prediction_sha256"]=json!(t.sha()); t.put("observation",&h);
    assert!(!t.condition("tampered").status.success());
    assert!(!t.0.join("tampered").exists());
}

#[test]
fn density_ranking_targets_remaining_current_not_the_donor_grid_center() {
    let t=Temp::new();
    let q=json!({
        "schema":"clotho.iv-inverse-density-probe-request.v1","target_voltage_v":0.1,
        "prior_current_a":[1810./64.,1836./64.],"fixed_effective_area_um2":36.,
        "candidates":[{"id":"density-grid-center","density_a_per_um2":101./128.},
                      {"id":"target-centered","density_a_per_um2":1823./2304.}],
    });
    t.put("density",&q);
    yes(t.run(&["rank-iv-inverse-density-probes","--input","density","--out","ranking"]));
    let p=t.get("ranking");
    assert_eq!(p["best_ids"],json!(["target-centered"]));
    assert_eq!(p["ranked"][0]["exact_bisector"],false);
    assert_eq!(p["ranked"][1]["worst_width_a"],json!([9./32.,9./32.]));
}
