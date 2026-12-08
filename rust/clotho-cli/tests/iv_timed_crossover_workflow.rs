use serde_json::{json,Value};
use sha2::{Digest,Sha256};
use std::{fs,path::PathBuf,process::{Command,Output},sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp{
    fn new()->Self{
        let p=std::env::temp_dir().join(format!("clotho-timed-crossover-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();Self(p)
    }
    fn put(&self,n:&str,v:&Value){fs::write(self.0.join(n),serde_json::to_vec(v).unwrap()).unwrap()}
    fn get(&self,n:&str)->Value{serde_json::from_slice(&fs::read(self.0.join(n)).unwrap()).unwrap()}
    fn sha(&self)->String{format!("{:x}",Sha256::digest(fs::read(self.0.join("issued")).unwrap()))}
    fn run(&self,a:&[&str])->Output{Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0).args(a).output().unwrap()}
    fn plan(&self)->Output{self.run(&["plan-iv-timed-port-crossover","--input","q","--out","issued"])}
    fn cond(&self,n:&str)->Output{self.run(&["condition-iv-timed-port-crossover","--input","held","--prediction","issued","--out",n])}
}
impl Drop for Temp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
fn yes(o:Output){assert!(o.status.success(),"{}",String::from_utf8_lossy(&o.stderr));}
fn roles(six:bool)->Vec<(&'static str,&'static str)>{
    if six{vec![("A","P1"),("B","P1"),("A","P1"),("B","P2"),("A","P2"),("B","P2")]}
    else{vec![("A","P1"),("B","P1"),("B","P2"),("A","P2")]}
}
fn plan(six:bool)->Value{
    let regs:Vec<_>=roles(six).iter().enumerate().map(|(i,(d,p))| json!({
        "id":format!("read{i}"),"device":d,"port":p,"sense_plane":"device-terminal","voltage_v":[0.098,0.102]
    })).collect();
    let c=|id,a:f64,held:[f64;2]|{
        let p=json!({"active_a":[a,a],"reference_a":[10.,10.],"gain":[1.,1.]});
        json!({"cell":id,"ports":[p,p],"target_a":[held]})
    };
    json!({"schema":"clotho.iv-timed-port-crossover-plan.v1","protocol":if six{"independent_six"}else{"weighted_four"},
        "effective_times":if six{Value::Null}else{json!([0.,1.,4.,6.])},"active_id":"A","reference_id":"B","target_id":"held",
        "ports":["P1","P2"],"registered_reads":regs,"target_voltage_v":[[0.1,0.1]],"criterion_target_ordinal":0,
        "error_a":0.1,"residue_a":[0.,0.],"cells":[c(7,10.,[-3.,-2.]),c(23,9.,[3.,4.])]})
}
fn observed(d:&str,six:bool)->Value{
    let (times,rates)=if six{(vec![0.,1.,4.,6.,8.,13.],[-2.,5.])}
                       else{(vec![8.,10.,16.,20.],[3.,3.])};
    let reads:Vec<_>=roles(six).iter().enumerate().map(|(i,(a,p))|{
        let k=usize::from(*p=="P2");let t=times[i];
        let y=(if *a=="A"{9.}else{10.})+[1024.,-2048.][k]+rates[k]*t;
        json!({"id":format!("read{i}"),"device":a,"port":p,"effective_time":t,
            "reading_a":[y,y],"sense_plane":"device-terminal","delivered_v":[0.099,0.101]})
    }).collect();
    json!({"schema":"clotho.iv-timed-port-crossover-observation.v1","prediction_sha256":d,"reads":reads})
}

#[test]
fn shifted_and_scaled_unequal_timing_matches_frozen_weights_but_a_changed_ratio_holds(){
    let t=Temp::new();t.put("q",&plan(false));yes(t.plan());
    let d=t.sha();let mut r=observed(&d,false);t.put("held",&r);yes(t.cond("chosen"));
    let a=t.get("chosen");
    assert_eq!(a["exact_four_weight_match"],true);
    assert_eq!(a["observed_contrast_a"],json!([-1.,-1.]));
    assert_eq!(a["surviving_cells"],json!([23]));
    assert_eq!(a["conditioned_target"][0]["current_union_a"],json!([[3.,4.]]));
    for (i,clock) in [(0,"digitizer-one"),(3,"digitizer-two")] {
        let m=r["reads"][i]["effective_time"].as_f64().unwrap();
        r["reads"][i]["current_aperture"]=json!({"clock":clock,"time_s":[m,m+0.25]});
        r["reads"][i]["voltage_coverage"]=json!({"clock":clock,"time_s":[m,m+0.25]});
    }
    t.put("held",&r);yes(t.cond("mixed-clocks"));
    let u=t.get("mixed-clocks");
    assert_eq!(u["voltage_admission"]["admitted"],true);
    assert_eq!(u["observation_status"],"hold_clock_mismatch");
    assert_eq!(u["acquisition_clock_consistent"],false);
    assert_eq!(u["prior_target"],u["conditioned_target"]);
    r=observed(&d,false);
    let bytes=fs::read(t.0.join("chosen")).unwrap();
    assert!(!t.cond("chosen").status.success());
    assert_eq!(fs::read(t.0.join("chosen")).unwrap(),bytes);
    r["reads"][3]["effective_time"]=json!(20.0001);t.put("held",&r);yes(t.cond("timing-hold"));
    let u=t.get("timing-hold");assert_eq!(u["observation_status"],"hold_time_weights");
    assert_eq!(u["prior_target"],u["conditioned_target"]);assert_eq!(t.sha(),d);
}

#[test]
fn six_reads_cancel_different_affine_slopes_but_do_not_infer_voltage_coverage(){
    let t=Temp::new();t.put("q",&plan(true));yes(t.plan());
    let mut r=observed(&t.sha(),true);
    r["reads"][0]["current_aperture"]=json!({"clock":"same","time_s":[0.,0.25]});
    r["reads"][0]["voltage_coverage"]=json!({"clock":"same","time_s":[0.,0.5]});
    t.put("held",&r);yes(t.cond("six"));
    let a=t.get("six");assert_eq!(a["observed_contrast_a"],json!([-1.,-1.]));
    assert_eq!(a["surviving_cells"],json!([23]));
    r["reads"][0]["voltage_coverage"]["time_s"]=json!([0.,0.125]);
    r["reads"][1]["delivered_v"]=json!([0.102,0.103]);
    r["reads"][2]["sense_plane"]=json!("source-before-cable");
    r["reads"][4]["delivered_v"]=Value::Null;
    t.put("held",&r);yes(t.cond("held-voltage"));
    let a=t.get("held-voltage");
    assert_eq!(a["observation_status"],"hold_voltage_admission");
    assert_eq!(a["voltage_admission"]["reads"][0]["relation"],"missing");
    assert_eq!(a["voltage_admission"]["reads"][1]["relation"],"touches_outside");
    assert_eq!(a["voltage_admission"]["reads"][2]["plane"],"mismatch");
    assert_eq!(a["voltage_admission"]["reads"][4]["relation"],"missing");
    assert_eq!(a["prior_target"],a["conditioned_target"]);
}

#[test]
fn rehashed_wrong_artifact_and_target_label_and_wrong_roles_leave_no_output(){
    let t=Temp::new();let mut p=plan(false);p["target_labels"]=json!([0.]);
    t.put("q",&p);assert!(!t.plan().status.success());assert!(!t.0.join("issued").exists());
    t.put("q",&plan(false));yes(t.plan());
    let mut r=observed(&t.sha(),false);r["reads"][0]["port"]=json!("P2");t.put("held",&r);
    assert!(!t.cond("wrong-port").status.success());assert!(!t.0.join("wrong-port").exists());
    let mut cert=t.get("issued");cert["forecast_weight_bounds"]=json!([[0.5,0.5],[0.5,0.5]]);
    t.put("issued",&cert);t.put("held",&observed(&t.sha(),false));
    assert!(!t.cond("wrong-cert").status.success());assert!(!t.0.join("wrong-cert").exists());
}
