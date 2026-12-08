use serde_json::{json,Value};
use std::{fs,path::PathBuf,process::Command,sync::atomic::{AtomicUsize,Ordering}};
static NEXT:AtomicUsize=AtomicUsize::new(0);
struct Tmp(PathBuf);
impl Tmp{
    fn new()->Self{
        let p=std::env::temp_dir().join(format!("clotho-offset-cover-{}-{}",std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
        fs::create_dir(&p).unwrap();Self(p)
    }
    fn call(&self,x:&Value)->bool{
        fs::write(self.0.join("q"),serde_json::to_vec(x).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_clotho")).current_dir(&self.0)
            .args(["search-iv-inverse-offset","--input","q","--out","r"]).output().unwrap().status.success()
    }
    fn result(&self)->Value{serde_json::from_slice(&fs::read(self.0.join("r")).unwrap()).unwrap()}
}
impl Drop for Tmp{fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}

fn conflict(d:u8,l:usize)->Value{
    let j=2.0_f64.powi(-20);let dv=2.0_f64.powi(-10);
    let traces:Vec<_>=[(24.,0.),(26.,0.5),(30.,4.5)].into_iter().enumerate().map(|(i,(p,c))|{
        let v=0.125+dv*c;
        json!({"id":i.to_string(),"area_um2":[36.,36.],"perimeter_um":[p,p],
            "samples":[{"voltage_v":[v,v],"current_a":[20.*j,20.*j]},
                       {"voltage_v":[v+dv/16.,v+dv/16.],"current_a":[80.*j,80.*j]}]})
    }).collect();
    json!({"schema":"clotho.iv-inverse-offset-request.v1","branch":"positive",
        "delta_um":[0.,1.],"rs_ohm":[1024.,1024.],"max_depth":d,"max_leaves":l,
        "densities_a_per_um2":[j],"traces":traces})
}

#[test]
fn strict_certificates_cover_both_children_and_budget_does_not_assume_a_fit(){
    let one=Tmp::new();assert!(one.call(&conflict(1,1)));
    assert_eq!(one.result()["disposition"],"outer_unresolved");
    assert_eq!(one.result()["cells"][0]["status"],"budget_limit");
    let two=Tmp::new();assert!(two.call(&conflict(1,2)));
    let r=two.result();
    assert_eq!(r["schema"],"clotho.iv-inverse-offset-report.v1");
    assert_eq!(r["disposition"],"excluded");
    assert_eq!(r["cells"][0]["delta_um"],json!([0.,0.5]));
    assert_eq!(r["cells"][1]["delta_um"],json!([0.5,1.]));
    for v in r["cells"].as_array().unwrap(){
        assert_eq!(v["status"],"excluded");
        assert_eq!(v["geometry"],"certified");
        assert_eq!(v["witness"].as_array().unwrap().len(),1);
    }
}

#[test]
fn two_islands_from_same_area_cannot_be_reported_as_a_single_offset(){
    let mut q=conflict(4,16);
    q["densities_a_per_um2"]=json!([1.]);
    let t=|id:&str,vs:[f64;6]| {
        let x:Vec<_>=[2.,6.,8.,10.,12.,18.].into_iter().zip(vs).map(|(i,v)|
            json!({"voltage_v":[v,v],"current_a":[i,i]})).collect();
        json!({"id":id,"area_um2":[4.,4.],"perimeter_um":[8.,8.],"samples":x})
    };
    q["traces"]=json!([t("a",[1.,2.,3.,4.,8.,9.]),t("b",[1.,2.,5.,6.,8.,9.])]);
    let x=Tmp::new();assert!(x.call(&q));let r=x.result();
    let cells=r["cells"].as_array().unwrap();
    let removed:Vec<_>=cells.iter().filter(|c|c["status"]=="excluded").map(|c|c["delta_um"].clone()).collect();
    assert_eq!(removed,vec![json!([7./16.,8./16.]),json!([8./16.,9./16.])]);
    assert_eq!(r["disposition"],"outer_unresolved");
}

#[test]
fn no_label_in_held_prediction_and_no_band_for_incompatible_training(){
    let mut q=conflict(1,2);
    q["holdout"]=json!({"area_um2":[64.,64.],"perimeter_um":[32.,32.]});
    q["query_voltage_v"]=json!([[0.15,0.15]]);
    let a=Tmp::new();assert!(a.call(&q));
    let r=a.result();
    assert_eq!(r["forward"][0]["current_union_a"],json!([]));
    assert_eq!(r["forward"][0]["current_hull_a"],Value::Null);
    let b=Tmp::new();q["holdout"]["current_a"]=json!([0.,1.]);
    assert!(!b.call(&q));assert!(!b.0.join("r").exists());
}
